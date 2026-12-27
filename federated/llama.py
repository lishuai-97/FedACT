"""Client updates and per-client state for federated Llama training."""

import os
from contextlib import nullcontext

import torch
from torch.amp import autocast
from torch.utils.data import DataLoader
from transformers import Trainer, TrainerCallback, TrainingArguments

from dataset.c4 import CausalCollator, MaterializedSliceDataset, get_data_loader
from federated import LLM_MOMENT_METHODS
from models import apply_lora, build_llama_model
from optimizers import FedACT, FedACTC
from optimizers.baselines import (
    LLM_ADAMW_BETAS,
    LLM_ADAMW_EPS,
    LLM_ADAMW_WEIGHT_DECAY,
    llama_adam,
    llama_adamw,
    llama_fedlada,
    llama_sgd,
)


class LossTrackingCallback(TrainerCallback):
    def __init__(self):
        self.losses = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if "loss" in logs:
            self.losses.append(logs["loss"])
            print(f"[Info] Step {state.global_step}, Loss: {logs['loss']}")

    def get_average_loss(self):
        return sum(self.losses) / len(self.losses) if self.losses else None


def restore_accelerate_forward(model):
    original_forward = getattr(model, "_original_forward", None)
    if original_forward is not None:
        model.forward = original_forward
        try:
            delattr(model, "_original_forward")
        except AttributeError:
            pass


class DataWorker:
    def __init__(self, args, config, tokenizer, device, use_bf16=False, use_fp16=False):
        self.args = args
        self.tokenizer = tokenizer
        self.device = device
        self.use_bf16 = use_bf16
        self.use_fp16 = use_fp16
        self.model = build_llama_model(config)
        if args.lora == 1:
            self.model = apply_lora(self.model, args.lora_rank)
        self.optimizer = llama_adamw(self.model.parameters(), args.lr)

        self.client_iters = {}  # client_id -> iterator
        self.client_ds = {}

    def _get_client_iter(self, client_id):
        if client_id not in self.client_iters:
            ds = get_data_loader(client_id, self.args, self.tokenizer)
            self.client_ds[client_id] = ds
            self.client_iters[client_id] = iter(ds)
        return self.client_iters[client_id]

    def get_param_name(self, param):
        for name, p in self.model.named_parameters():
            if p is param:
                return name
        return None

    def _build_train_slice(self, index):
        # Preserve the original two-slice prefetch and per-worker client iterators.
        it = self._get_client_iter(index)
        target_steps = int(self.args.local_steps)
        micro_bs = int(self.args.batch_size)
        grad_acc = int(self.args.gradient_accumulation_steps)
        need_samples = target_steps * micro_bs * grad_acc
        train_slice = MaterializedSliceDataset(it, need_samples * 2)
        max_steps_possible = len(train_slice) // (micro_bs * grad_acc)
        real_max_steps = min(target_steps, max_steps_possible)
        return train_slice, real_max_steps, micro_bs, grad_acc

    def _init_global_adam_state(self, optimizer, momen_v, step):
        for group in optimizer.param_groups:
            for p in group["params"]:
                param_name = self.get_param_name(p)
                state = optimizer.state[p]
                state["step"] = step.clone().detach().to(self.device)
                state["exp_avg"] = torch.zeros_like(p.data, device=self.device)
                if param_name not in momen_v:
                    momen_v[param_name] = torch.zeros_like(p.data).cpu()
                state["exp_avg_sq"] = momen_v[param_name].clone().detach().to(self.device)

    def _init_global_moments(self, momen_m, momen_v):
        if momen_m == {}:
            momen_m = {k: torch.zeros_like(v).cpu() for k, v in self.model.state_dict().items()}
        if momen_v == {}:
            momen_v = {k: torch.zeros_like(v).cpu() for k, v in self.model.state_dict().items()}
        for name, param in self.model.named_parameters():
            if name not in momen_m:
                momen_m[name] = torch.zeros_like(param.data).cpu()
            if name not in momen_v:
                momen_v[name] = torch.zeros_like(param.data).cpu()
            momen_m[name] = momen_m[name].to(self.device)
        return momen_m, momen_v

    def _run_manual_llm_train(
        self,
        train_slice,
        optimizer,
        real_max_steps,
        micro_bs,
        grad_acc,
        shared_state,
        index,
        step_fn,
        correction_fn=None,
        extra_loss_fn=None,
        grad_correction_fn=None,
    ):
        if real_max_steps <= 0:
            return 0, None

        self.model.train()
        self.model.zero_grad(set_to_none=True)
        collator = CausalCollator(pad_token_id=self.tokenizer.pad_token_id)
        data_loader = DataLoader(
            train_slice, batch_size=micro_bs, shuffle=False, collate_fn=collator, num_workers=0
        )
        amp_enabled = bool(self.use_bf16 and self.device.type == "cuda")
        actual_steps = 0
        micro_steps = 0
        loss_sum = 0.0
        loss_count = 0

        for batch in data_loader:
            if actual_steps >= real_max_steps:
                break

            batch = {k: v.to(self.device) for k, v in batch.items()}
            amp_ctx = autocast("cuda", dtype=torch.bfloat16) if amp_enabled else nullcontext()
            with amp_ctx:
                output = self.model(**batch, use_cache=False)
                loss = output.loss
                if extra_loss_fn is not None:
                    loss = loss + extra_loss_fn()

            raw_loss = float(loss.detach().cpu())
            (loss / grad_acc).backward()
            loss_sum += raw_loss
            loss_count += 1
            micro_steps += 1

            if micro_steps % grad_acc == 0:
                if grad_correction_fn is not None:
                    grad_correction_fn()
                torch.nn.utils.clip_grad_norm_(
                    parameters=[p for p in self.model.parameters() if p.requires_grad], max_norm=1.0
                )
                step_fn()
                if correction_fn is not None:
                    correction_fn()
                optimizer.zero_grad(set_to_none=True)
                actual_steps += 1

        if shared_state is not None and actual_steps > 0:
            consumed_samples = actual_steps * micro_bs * grad_acc
            shared_state.inc_offset.remote(index, consumed_samples)

        avg_train_loss = loss_sum / loss_count if loss_count else None
        return actual_steps, avg_train_loss

    def _delta(self, weights):
        return {k: v.detach().cpu() - weights[k] for k, v in self.model.state_dict().items()}

    def _trainable_params(self):
        return (p for p in self.model.parameters() if p.requires_grad)

    def _update_adaptive(
        self, weights, index, momen_m, momen_v, lr, step, shared_state, act_cls=None, fedlada=False
    ):
        """Share the server moments and training loop across the adaptive methods."""
        self.model.load_state_dict(weights)
        self.model.to(self.device)
        train_slice, real_max_steps, micro_bs, grad_acc = self._build_train_slice(index)
        if real_max_steps <= 0:
            zero_delta = {k: torch.zeros_like(v).cpu() for k, v in weights.items()}
            return zero_delta, momen_v, 0, None

        gamma = self.args.gamma
        momen_m, momen_v = self._init_global_moments(momen_m, momen_v)
        effective_lr = lr * (1 - gamma) if fedlada or self.args.scale_lr else lr
        if act_cls is not None:
            optimizer = act_cls(
                self._trainable_params(),
                lr=effective_lr,
                betas=LLM_ADAMW_BETAS,
                eps=LLM_ADAMW_EPS,
                weight_decay=LLM_ADAMW_WEIGHT_DECAY,
                alpha=self.args.scale_up,
                gamma=self.args.scale_down,
            )
        elif fedlada:
            optimizer = llama_fedlada(self._trainable_params(), effective_lr)
        else:
            optimizer = llama_adamw(self._trainable_params(), effective_lr)
        self.optimizer = optimizer
        self._init_global_adam_state(optimizer, momen_v, step)

        # FedACT scores the corrected direction. Dense baselines add the correction after step().
        if act_cls is not None:
            param_name_map = {p: n for n, p in self.model.named_parameters() if p.requires_grad}
            global_corr_dict = {n: momen_m[n] for n in param_name_map.values()}

            def step_fn():
                optimizer.step(
                    global_corr_dict=global_corr_dict,
                    param_name_map=param_name_map,
                    corr_scale=gamma * lr / max(1, int(self.args.local_steps)),
                )

            correction_fn = None
        else:
            step_fn = optimizer.step

            def correction_fn():
                with torch.no_grad():
                    for name, p in self.model.named_parameters():
                        if p.requires_grad:
                            p.data.add_(momen_m[name], alpha=gamma * lr / max(1, int(self.args.local_steps)))

        actual_steps, avg_train_loss = self._run_manual_llm_train(
            train_slice,
            optimizer,
            real_max_steps,
            micro_bs,
            grad_acc,
            shared_state,
            index,
            step_fn,
            correction_fn=correction_fn,
        )

        for group in optimizer.param_groups:
            for p in group["params"]:
                param_name = self.get_param_name(p)
                state = optimizer.state.get(p, None)
                if state is not None and "exp_avg_sq" in state:
                    momen_v[param_name] = state["exp_avg_sq"].clone().detach().cpu()

        delta_w = self._delta(weights)
        print(f"[Info] Average Training Loss: {avg_train_loss}")
        return delta_w, momen_v, actual_steps, avg_train_loss

    def update_FedAdamW(self, weights, E, index, momen_m, momen_v, lr, step, shared_state=None):
        return self._update_adaptive(weights, index, momen_m, momen_v, lr, step, shared_state)

    def update_FedLADA(self, weights, E, index, momen_m, momen_v, lr, step, shared_state=None):
        return self._update_adaptive(weights, index, momen_m, momen_v, lr, step, shared_state, fedlada=True)

    def update_FedACT(self, weights, E, index, momen_m, momen_v, lr, step, shared_state=None):
        return self._update_adaptive(weights, index, momen_m, momen_v, lr, step, shared_state, act_cls=FedACT)

    def update_FedACT_C(self, weights, E, index, momen_m, momen_v, lr, step, shared_state=None):
        return self._update_adaptive(
            weights, index, momen_m, momen_v, lr, step, shared_state, act_cls=FedACTC
        )

    def update_SCAFFOLD(self, weights, E, index, ps_c, lr, shared_state=None):
        self.model.load_state_dict(weights)
        self.model.to(self.device)
        train_slice, real_max_steps, micro_bs, grad_acc = self._build_train_slice(index)
        if real_max_steps <= 0:
            zero_delta = {k: torch.zeros_like(v).cpu() for k, v in weights.items()}
            zero_ci = {
                name: torch.zeros_like(p.data).cpu()
                for name, p in self.model.named_parameters()
                if p.requires_grad
            }
            return zero_delta, zero_ci, None

        if ps_c is None:
            ps_c = {}

        server_c = {}
        old_ci = {}
        if shared_state is not None:
            import ray

            old_ci = ray.get(shared_state.get_ci_dict.remote(index))
        if old_ci is None:
            old_ci = {}

        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            server_c[name] = ps_c.get(name, torch.zeros_like(p.data).cpu()).clone().detach().to(self.device)
            old_ci[name] = old_ci.get(name, torch.zeros_like(p.data).cpu()).clone().detach().cpu()

        client_ci = {name: ci.to(self.device) for name, ci in old_ci.items()}
        optimizer = llama_adamw(self._trainable_params(), lr)
        self.optimizer = optimizer

        def correction_fn():
            with torch.no_grad():
                for name, p in self.model.named_parameters():
                    if p.requires_grad:
                        p.data.add_(client_ci[name] - server_c[name], alpha=lr)

        actual_steps, avg_train_loss = self._run_manual_llm_train(
            train_slice,
            optimizer,
            real_max_steps,
            micro_bs,
            grad_acc,
            shared_state,
            index,
            optimizer.step,
            correction_fn=correction_fn,
        )

        denom = max(1, int(actual_steps)) * (lr if lr != 0 else 1e-12)
        new_ci = {}
        send_ci = {}
        with torch.no_grad():
            for name, p in self.model.named_parameters():
                if not p.requires_grad:
                    continue
                p_cpu = p.detach().cpu()
                weight_cpu = weights[name].detach().cpu()
                server_c_cpu = server_c[name].detach().cpu()
                old_ci_cpu = old_ci[name].detach().cpu()
                new_ci[name] = (weight_cpu - p_cpu) / denom + old_ci_cpu - server_c_cpu
                send_ci[name] = new_ci[name] - old_ci_cpu

        if shared_state is not None:
            shared_state.set_ci_dict.remote(index, new_ci)

        delta_w = self._delta(weights)
        print(f"[Info] Average Training Loss: {avg_train_loss}")
        return delta_w, send_ci, avg_train_loss

    def update_FedProx(self, weights, E, index, lr, shared_state=None):
        self.model.load_state_dict(weights)
        self.model.to(self.device)
        train_slice, real_max_steps, micro_bs, grad_acc = self._build_train_slice(index)
        if real_max_steps <= 0:
            zero_delta = {k: torch.zeros_like(v).cpu() for k, v in weights.items()}
            return zero_delta, None

        reference_weights = {
            name: weights[name].detach().to(self.device)
            for name, p in self.model.named_parameters()
            if p.requires_grad
        }
        optimizer = llama_adamw(self._trainable_params(), lr)
        self.optimizer = optimizer

        def extra_loss_fn():
            prox_loss = torch.zeros((), device=self.device)
            alpha = 0.01
            for name, p in self.model.named_parameters():
                if p.requires_grad:
                    diff = p - reference_weights[name]
                    prox_loss = prox_loss + alpha / 2 * torch.sum(diff * diff)
            return prox_loss

        actual_steps, avg_train_loss = self._run_manual_llm_train(
            train_slice,
            optimizer,
            real_max_steps,
            micro_bs,
            grad_acc,
            shared_state,
            index,
            optimizer.step,
            extra_loss_fn=extra_loss_fn,
        )
        delta_w = self._delta(weights)
        print(f"[Info] Average Training Loss: {avg_train_loss}")
        return delta_w, avg_train_loss

    def _update_trainer(self, weights, index, lr, shared_state, *, lora_only=False, optimizer_factory=None):
        self.model.load_state_dict(weights)
        self.model.to(self.device)
        if lora_only:
            before_lora = {
                k: v.detach().cpu().clone()
                for k, v in self.model.state_dict().items()
                if "lora_A" in k or "lora_B" in k
            }
        train_slice, real_max_steps, micro_bs, grad_acc = self._build_train_slice(index)
        if real_max_steps <= 0:
            zero_delta = {k: torch.zeros_like(v).cpu() for k, v in weights.items()}
            return zero_delta, None

        training_args = TrainingArguments(
            output_dir=os.path.join(self.args.run_dir, "hf_trainer"),
            disable_tqdm=True,
            per_device_train_batch_size=micro_bs,
            gradient_accumulation_steps=grad_acc,
            learning_rate=lr,
            weight_decay=0.01,
            warmup_steps=0,
            max_steps=real_max_steps,
            lr_scheduler_type="constant",
            logging_steps=self.args.logging_steps,
            save_strategy="no",
            eval_strategy="no",
            bf16=self.use_bf16,
            fp16=self.use_fp16,
            optim="adamw_torch",
            adam_beta1=0.9,
            adam_beta2=0.99,
            adam_epsilon=1e-8,
            max_grad_norm=1.0,
            report_to="none",
            remove_unused_columns=False,
            dataloader_num_workers=0,
        )
        collator = CausalCollator(pad_token_id=self.tokenizer.pad_token_id)

        loss_tracking_callback = LossTrackingCallback()

        # LocalAdam and SGD start fresh each round. Trainer builds AdamW for the other methods.
        optimizer = optimizer_factory(self.model.parameters(), lr) if optimizer_factory else None
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_slice,
            data_collator=collator,
            processing_class=self.tokenizer,
            callbacks=[loss_tracking_callback],
            optimizers=(optimizer, None),
        )

        if optimizer is None and trainer.optimizer is not None:
            trainer.optimizer.state = {}

        try:
            trainer.train()
        finally:
            restore_accelerate_forward(self.model)

        consumed_samples = (
            training_args.max_steps
            * training_args.gradient_accumulation_steps
            * training_args.per_device_train_batch_size
        )
        if shared_state is not None:
            shared_state.inc_offset.remote(index, consumed_samples)

        avg_train_loss = loss_tracking_callback.get_average_loss()

        if lora_only:
            delta_w = {
                k: v.detach().cpu() - before_lora[k]
                for k, v in self.model.state_dict().items()
                if "lora_A" in k or "lora_B" in k
            }
        else:
            delta_w = {k: v.cpu() - weights[k] for k, v in self.model.state_dict().items()}
        print(f"[Info] Average Training Loss: {avg_train_loss}")
        return delta_w, avg_train_loss

    def update_FedIT(self, weights, E, index, lr, shared_state=None):
        return self._update_trainer(weights, index, lr, shared_state, lora_only=True)

    def update_LocalAdam(self, weights, E, index, lr, shared_state=None):
        return self._update_trainer(weights, index, lr, shared_state, optimizer_factory=llama_adam)

    def update_LocalAdamW(self, weights, E, index, lr, shared_state=None):
        return self._update_trainer(weights, index, lr, shared_state)

    def update_FedAvg(self, weights, E, index, lr, shared_state=None):
        return self._update_trainer(weights, index, lr, shared_state, optimizer_factory=llama_sgd)

    def update_func(self, alg, weights, E, index, lr, ps_c=None, v=None, step=None, shared_state=None):
        restore_accelerate_forward(self.model)
        update = {
            "FedAvg": self.update_FedAvg,
            "FedAdam": self.update_FedAvg,
            "LocalAdam": self.update_LocalAdam,
            "LocalAdamW": self.update_LocalAdamW,
            "SCAFFOLD": self.update_SCAFFOLD,
            "FedProx": self.update_FedProx,
            "FedLADA": self.update_FedLADA,
            "FedAdamW": self.update_FedAdamW,
            "FedACT": self.update_FedACT,
            "FedACT-C": self.update_FedACT_C,
            "FedIT": self.update_FedIT,
        }[alg]
        if alg in LLM_MOMENT_METHODS:
            return update(weights, E, index, ps_c, v, lr, step, shared_state)
        if alg == "SCAFFOLD":
            return update(weights, E, index, ps_c, lr, shared_state)
        return update(weights, E, index, lr, shared_state)


class SharedClientState:
    def __init__(self, num_clients: int):
        self.offset = {i: 0 for i in range(num_clients)}
        self.ci_dict = {}

    def get_offset(self, client_id: int) -> int:
        return int(self.offset.get(client_id, 0))

    def inc_offset(self, client_id: int, delta: int):
        self.offset[client_id] = int(self.offset.get(client_id, 0)) + int(delta)
        return self.offset[client_id]

    def get_ci_dict(self, client_id: int):
        return self.ci_dict.get(client_id, {})

    def set_ci_dict(self, client_id: int, ci):
        self.ci_dict[client_id] = {k: v.detach().cpu().clone() for k, v in ci.items()}
        return True
