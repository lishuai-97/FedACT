"""Vision data, client training, and update diagnostics for federated experiments."""

import gc
import math
import os
import pickle

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, SubsetRandomSampler, random_split
from torchvision import datasets, transforms

from dataset.partition import data_from_dirichlet
from dataset.tiny_imagenet import TinyImageNetDataset
from federated import VISION_MOMENT_METHODS
from models import NUM_CLASSES, build_vision_model
from optimizers import FedACT, FedACTC, FedACTLocal, FedACTCLocal
from optimizers.baselines import vision_optimizer


def build_dataset(args, train, download=False):
    # Evaluation keeps random cropping and CIFAR normalization on all three datasets.
    imagenet = args.dataset == "imagenet"
    steps = [transforms.RandomCrop(64 if imagenet else 32, padding=4)]
    if train:
        steps.append(transforms.RandomHorizontalFlip())
    steps.append(transforms.ToTensor())
    if train and imagenet:
        steps.append(transforms.Normalize((0.4802, 0.4481, 0.3975), (0.2302, 0.2265, 0.2262)))
    else:
        steps.append(transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)))
    transform = transforms.Compose(steps)
    if imagenet:
        return TinyImageNetDataset(
            root=os.path.join(args.data_dir, "tiny-imagenet-200"),
            split="train" if train else "test",
            transform=transform,
        )
    dataset = datasets.CIFAR10 if args.dataset == "CIFAR10" else datasets.cifar.CIFAR100
    return dataset(args.data_dir, train=train, download=download, transform=transform)


def build_train_data(args):
    """Prepare the shared dataset, or deterministic per-client subsets for IID data."""
    dataset = build_dataset(args, train=True, download=True)
    if args.dirichlet_alpha != 1:
        return dataset
    print(f"Dataset total size: {len(dataset)}")
    size, remainder = divmod(len(dataset), args.num_clients)
    sizes = [size] * (args.num_clients - 1) + [size + remainder]
    return random_split(dataset, sizes, generator=torch.Generator().manual_seed(42))


def load_client_indices(args, logger):
    if args.dirichlet_alpha == 1:
        return None  # IID clients already have their own subsets.

    name = args.dataset
    alpha = args.dirichlet_alpha
    clients = args.num_clients
    folder = os.path.join(args.data_dir, "partitions", name)
    os.makedirs(folder, exist_ok=True)
    filename = os.path.join(folder, f"clients-{clients}-alpha-{alpha}.pkl")
    if os.path.exists(filename):
        logger.info(f"Loading client partition: {filename}")
        with open(filename, "rb") as handle:
            return pickle.load(handle)

    samples = int((100000 if name == "imagenet" else 50000) / clients)
    data_idx, _ = data_from_dirichlet(name, alpha, NUM_CLASSES[name], clients, samples, data_dir=args.data_dir)
    with open(filename, "wb") as handle:
        pickle.dump(data_idx, handle)
    logger.info(f"Saved client partition: {filename}")
    return data_idx


def get_data_loader(args, train_data, data_idx, pid):
    if args.dirichlet_alpha == 1:
        return DataLoader(train_data[pid], batch_size=args.batch_size, shuffle=True)
    return DataLoader(
        train_data,
        batch_size=args.batch_size,
        sampler=SubsetRandomSampler(data_idx[pid]),
        num_workers=0,
        generator=torch.Generator().manual_seed(42),
    )


def build_eval_loaders(args):
    test = DataLoader(build_dataset(args, train=False), batch_size=200, shuffle=False, num_workers=4)
    subset = Subset(build_dataset(args, train=True), range(1000))
    train = DataLoader(subset, batch_size=200, shuffle=False, num_workers=4)
    return test, train


class DataWorker:
    """A local client. The driver wraps this class as a Ray actor at launch."""

    def __init__(self, args, data_idx, train_data, device):
        self.args = args
        self.device = device
        self.model = build_vision_model(args).to(device)
        self.criterion = nn.CrossEntropyLoss()
        self.data_idx = data_idx
        self.train_data = train_data
        self.ci = {}
        self.loss = 0

    def data_id_loader(self, index):
        self.data_iterator = get_data_loader(self.args, self.train_data, self.data_idx, index)

    def get_param_name(self, param):
        for name, p in self.model.named_parameters():
            if p is param:
                return name
        return None

    def _start_client(self, weights, index, train_head=True):
        self.model.load_state_dict(weights)
        self.model.to(self.device)
        self.data_id_loader(index)
        if train_head:
            for name, p in self.model.named_parameters():
                if "classifier" in name or "head" in name:
                    p.requires_grad = True

    def _train(self, E, step_fn, track_loss=True):
        """Run the same local batches and gradient clipping for the AdamW and FedAvg variants."""
        step = 0
        self.loss = 0
        for _ in range(E):
            for data, target in self.data_iterator:
                if step >= self.args.local_steps:
                    break
                step += 1
                data = data.to(self.device)
                target = target.to(self.device)
                self.model.zero_grad()
                output = self.model(data)
                loss = self.criterion(output, target)
                if track_loss:
                    self.loss += loss.item() / self.args.local_steps
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters=self.model.parameters(), max_norm=10)
                step_fn()
        return step

    def _delta(self, weights):
        return {k: v.cpu() - weights[k] for k, v in self.model.state_dict().items()}

    def update_FedAvg(self, weights, E, index, lr):
        self._start_client(weights, index)
        params = filter(lambda p: p.requires_grad, self.model.parameters())
        self.optimizer = vision_optimizer(self.args.alg, params, lr, self.args)
        self._train(E, self.optimizer.step)
        return self._delta(weights)

    def update_LocalAdam(self, weights, E, index, lr):
        self._start_client(weights, index, train_head=False)
        self.optimizer = vision_optimizer("LocalAdam", self.model.parameters(), lr, self.args)
        self._train(E, self.optimizer.step, track_loss=False)
        return self._delta(weights)

    def update_LocalAdamW(self, weights, E, index, lr):
        self._start_client(weights, index)
        params = filter(lambda p: p.requires_grad, self.model.parameters())
        self.optimizer = vision_optimizer("LocalAdamW", params, lr, self.args)
        self._train(E, self.optimizer.step)
        delta_w = self._delta(weights)
        if index % 10 == 0:
            norm = sum(torch.norm(delta_w[k], p=2) for k, _ in self.model.named_parameters())
            print(index, "norm:", norm, "loss:", self.loss)
        return delta_w

    def _update_adamw(self, weights, E, index, momen_m, momen_v, lr, step, optimizer_cls, global_aware):
        """Share the FedAdamW state protocol across the local and global trust rules."""
        self._start_client(weights, index)
        args = self.args
        gamma = args.gamma
        if not momen_m:
            momen_m = {k: torch.zeros_like(v) for k, v in self.model.state_dict().items()}
        if not momen_v:
            momen_v = {k: torch.zeros_like(v) for k, v in self.model.state_dict().items()}
        for name, p in self.model.named_parameters():
            momen_m[name] = momen_m[name].to(self.device)

        names = {p: name for name, p in self.model.named_parameters() if p.requires_grad}
        corrections = {name: momen_m[name] for name in names.values()}
        local_lr = lr * (1 - gamma) if args.scale_lr else lr
        if optimizer_cls is None:
            self.optimizer = vision_optimizer("FedAdamW", list(names), local_lr, args)
        else:
            self.optimizer = optimizer_cls(
                list(names),
                lr=local_lr,
                betas=(args.beta1, args.beta2),
                eps=args.eps,
                weight_decay=args.weight_decay,
                alpha=args.scale_up,
                gamma=args.scale_down,
            )
        for p, name in names.items():
            state = self.optimizer.state[p]
            state["step"] = step.to(self.device)
            state["exp_avg"] = torch.zeros_like(p.data).to(self.device)
            state["exp_avg_sq"] = momen_v[name].clone().detach().to(self.device)

        def step_fn():
            corr_scale = gamma * lr / args.local_steps
            if global_aware:
                # FedACT ranks the corrected direction inside the optimizer.
                self.optimizer.step(global_corr_dict=corrections, param_name_map=names, corr_scale=corr_scale)
            else:
                # FedAdamW and its local controls apply the dense correction afterwards.
                self.optimizer.step()
                for p, name in names.items():
                    p.data.add_(momen_m[name].mul(corr_scale))

        local_steps = self._train(E, step_fn)
        for p, name in names.items():
            momen_v[name] = self.optimizer.state[p]["exp_avg_sq"].clone().detach().to("cpu")
        return self._delta(weights), momen_v, local_steps

    def update_FedACT(self, weights, E, index, momen_m, momen_v, lr, step):
        return self._update_adamw(weights, E, index, momen_m, momen_v, lr, step, FedACT, True)

    def update_FedACT_C(self, weights, E, index, momen_m, momen_v, lr, step):
        return self._update_adamw(weights, E, index, momen_m, momen_v, lr, step, FedACTC, True)

    def update_FedAdamW(self, weights, E, index, momen_m, momen_v, lr, step):
        return self._update_adamw(weights, E, index, momen_m, momen_v, lr, step, None, False)

    def update_FedACT_Local(self, weights, E, index, momen_m, momen_v, lr, step):
        return self._update_adamw(weights, E, index, momen_m, momen_v, lr, step, FedACTLocal, False)

    def update_FedACT_C_Local(self, weights, E, index, momen_m, momen_v, lr, step):
        return self._update_adamw(weights, E, index, momen_m, momen_v, lr, step, FedACTCLocal, False)

    def update_FedLADA(self, weights, E, index, momen_m, momen_v, lr, step):
        self._start_client(weights, index)
        if momen_m == {}:
            momen_m = {k: torch.zeros_like(v) for k, v in self.model.state_dict().items()}
        momen_m2 = {k: torch.zeros_like(v) for k, v in self.model.named_parameters()}
        for k, v in self.model.named_parameters():
            momen_m[k] = momen_m[k].to(self.device)
        params = filter(lambda p: p.requires_grad, self.model.parameters())
        self.optimizer = vision_optimizer("FedLADA", params, lr * (1 - self.args.gamma), self.args)
        for group in self.optimizer.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                param_name = self.get_param_name(p)
                self.optimizer.state[p]["step"] = step.to(self.device)
                self.optimizer.state[p]["exp_avg"] = momen_m2[param_name].clone().detach().to(self.device)
                self.optimizer.state[p]["exp_avg_sq"] = momen_v[param_name].clone().detach().to(self.device)

        def step_fn():
            self.optimizer.step()
            for n, p in self.model.named_parameters():
                if p.requires_grad:
                    p.data.add_(momen_m[n].mul(self.args.gamma * lr / self.args.local_steps))

        step = self._train(E, step_fn, track_loss=False)
        for group in self.optimizer.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                param_name = self.get_param_name(p)
                momen_v[param_name] = self.optimizer.state[p]["exp_avg_sq"].clone().detach().to("cpu")
        return self._delta(weights), momen_v, step

    def update_SCAFFOLD(self, weights, E, index, ps_c, lr):
        self.model.load_state_dict(weights)
        self.model.to(self.device)
        if self.ci == {}:
            self.ci = {k: torch.zeros_like(v, device="cpu") for k, v in self.model.named_parameters()}
        if ps_c == {}:
            ps_c = {k: torch.zeros_like(v, device="cpu") for k, v in self.model.named_parameters()}

        self.data_id_loader(index)
        self.optimizer = vision_optimizer("SCAFFOLD", self.model.parameters(), lr, self.args)
        with torch.no_grad():
            for k in ps_c:
                ps_c[k] = ps_c[k].to(self.device)
                self.ci[k] = self.ci[k].to(self.device)
                weights[k] = weights[k].to(self.device)

        step = 0
        self.loss = 0
        for _ in range(E):
            for data, target in self.data_iterator:
                if step >= self.args.local_steps:
                    break
                step += 1
                data = data.to(self.device)
                target = target.to(self.device)
                self.model.zero_grad()
                output = self.model(data)
                lg_loss = 0
                loss_c = self.criterion(output, target)
                for n, p in self.model.named_parameters():
                    lossh = (p * (-self.ci[n] + ps_c[n])).sum()
                    lg_loss += lossh.item()
                loss = loss_c + lg_loss
                loss.backward()
                self.optimizer.step()

        send_ci = {}
        ci = {}
        with torch.no_grad():
            for k, v in self.model.named_parameters():
                v_cpu = v.detach().to("cpu")
                ps_c[k] = ps_c[k].to("cpu")
                self.ci[k] = self.ci[k].to("cpu")
                weights[k] = weights[k].to("cpu")
                ci[k] = self.ci[k]
                self.ci[k] = (weights[k] - v_cpu) / (self.args.local_steps * lr) + ci[k] - ps_c[k]

        for k, v in self.model.named_parameters():
            send_ci[k] = -ci[k] + self.ci[k]
        delta_w = self._delta(weights)
        del data, target, output, loss, ci
        gc.collect()
        torch.cuda.empty_cache()
        return delta_w, send_ci

    def update_FedProx(self, weights, E, index, lr):
        self.model.load_state_dict(weights)
        self.model.to(self.device)
        reference_weights = {k: v.detach().to(self.device) for k, v in weights.items()}
        self.data_id_loader(index)
        self.optimizer = vision_optimizer("FedProx", self.model.parameters(), lr, self.args)
        self.loss = 0
        step = 0
        for _ in range(E):
            for data, target in self.data_iterator:
                if step >= self.args.local_steps:
                    break
                step += 1
                data = data.to(self.device)
                target = target.to(self.device)
                self.model.zero_grad()
                output = self.model(data)
                ce_loss = self.criterion(output, target)
                prox_loss = torch.zeros((), device=self.device)
                alpha = 0.01
                for n, p in self.model.named_parameters():
                    prox_loss = prox_loss + alpha / 2 * torch.sum(
                        (p - reference_weights[n]) * (p - reference_weights[n])
                    )
                loss = ce_loss + prox_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters=self.model.parameters(), max_norm=10)
                self.optimizer.step()
                self.loss += loss.item() / self.args.local_steps
        delta_w = {}
        for k, v in self.model.state_dict().items():
            delta_w[k] = v.detach().cpu() - weights[k].detach().cpu()
        return delta_w

    def update_func(
        self, alg, weights, E, index, lr, ps_c=None, v=None, step=None, shared_state=None, ci=None
    ):
        methods = {
            "FedAvg": self.update_FedAvg,
            "SCAFFOLD": self.update_SCAFFOLD,
            "FedAdam": self.update_FedAvg,
            "LocalAdamW": self.update_LocalAdamW,
            "LocalAdam": self.update_LocalAdam,
            "FedLADA": self.update_FedLADA,
            "FedAdamW": self.update_FedAdamW,
            "FedACT-Local": self.update_FedACT_Local,
            "FedACT-C-Local": self.update_FedACT_C_Local,
            "FedACT": self.update_FedACT,
            "FedACT-C": self.update_FedACT_C,
            "FedProx": self.update_FedProx,
        }
        update = methods[alg]
        if alg in VISION_MOMENT_METHODS:
            return update(weights, E, index, ps_c, v, lr, step)
        if alg == "SCAFFOLD":
            return update(weights, E, index, ps_c, lr)
        return update(weights, E, index, lr)


@torch.no_grad()
def compute_mean_delta(delta_w_list):
    if not delta_w_list:
        raise ValueError("compute_mean_delta requires a non-empty delta_w_list")

    reference_keys = set(delta_w_list[0].keys())
    for client_idx, delta_w in enumerate(delta_w_list[1:], start=1):
        client_keys = set(delta_w.keys())
        if client_keys != reference_keys:
            missing_keys = sorted(reference_keys - client_keys)
            extra_keys = sorted(client_keys - reference_keys)
            raise ValueError(
                "Update disagreement delta_w key mismatch at client {}: "
                "missing keys {}, extra keys {}".format(client_idx, missing_keys[:10], extra_keys[:10])
            )

    is_floating_key = {}
    for k, value in delta_w_list[0].items():
        is_floating_key[k] = torch.is_tensor(value) and torch.is_floating_point(value)
    for client_idx, delta_w in enumerate(delta_w_list[1:], start=1):
        for k in reference_keys:
            value = delta_w[k]
            is_floating = torch.is_tensor(value) and torch.is_floating_point(value)
            if is_floating != is_floating_key[k]:
                raise ValueError(
                    "Update diagnostic key '{}' has inconsistent floating status "
                    "between client 0 and client {}".format(k, client_idx)
                )

    floating_keys = [k for k, is_floating in is_floating_key.items() if is_floating]
    if not floating_keys:
        return floating_keys, {}

    num_clients = len(delta_w_list)
    mean_delta = {}
    for k in floating_keys:
        mean_value = None
        for delta_w in delta_w_list:
            value = delta_w[k].detach().cpu().float()
            if mean_value is None:
                mean_value = value / num_clients
            else:
                mean_value = mean_value + value / num_clients
        mean_delta[k] = mean_value

    return floating_keys, mean_delta


@torch.no_grad()
def compute_update_disagreement(delta_w_list, floating_keys=None, mean_delta=None):
    if floating_keys is None or mean_delta is None:
        floating_keys, mean_delta = compute_mean_delta(delta_w_list)
    if not floating_keys:
        return 0.0

    num_clients = len(delta_w_list)
    total_sq_dist = 0.0
    for delta_w in delta_w_list:
        sq_dist = 0.0
        for k in floating_keys:
            value = delta_w[k].detach().cpu().float()
            diff = value - mean_delta[k]
            sq_dist += float((diff * diff).sum().item())
        total_sq_dist += sq_dist

    return float(total_sq_dist / num_clients)


@torch.no_grad()
def compute_direction_consistency(delta_w_list, floating_keys=None, mean_delta=None, eps=1e-12):
    if floating_keys is None or mean_delta is None:
        floating_keys, mean_delta = compute_mean_delta(delta_w_list)
    if not floating_keys:
        return 0.0

    mean_norm_sq = 0.0
    for k in floating_keys:
        mean_value = mean_delta[k]
        mean_norm_sq += float((mean_value * mean_value).sum().item())
    mean_norm = math.sqrt(mean_norm_sq)

    total_cos = 0.0
    for delta_w in delta_w_list:
        dot = 0.0
        norm_sq = 0.0
        for k in floating_keys:
            value = delta_w[k].detach().cpu().float()
            dot += float((value * mean_delta[k]).sum().item())
            norm_sq += float((value * value).sum().item())
        norm = math.sqrt(norm_sq)
        total_cos += dot / (norm * mean_norm + eps)

    return float(total_cos / len(delta_w_list))


@torch.no_grad()
def compute_update_diagnostics(delta_w_list):
    floating_keys, mean_delta = compute_mean_delta(delta_w_list)
    return {
        "update_disagreement": compute_update_disagreement(delta_w_list, floating_keys, mean_delta),
        "direction_consistency": compute_direction_consistency(delta_w_list, floating_keys, mean_delta),
    }
