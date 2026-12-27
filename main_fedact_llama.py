"""Federated Llama pre-training on C4."""

import gc
import math
import os
import time

from federated import (
    LLM_MOMENT_METHODS,
    configure_gpus,
    experiment_parser,
    parse_experiment,
    set_random_seed,
    setup_run,
)
from models import MODEL_SIZES, apply_lora, build_llama_config, build_llama_model


def parse_args(argv=None):
    parser = experiment_parser(__doc__, extra_methods=("FedIT",), scale_up=2.0)
    parser.add_argument("--model", default="llama_60M", choices=MODEL_SIZES)
    parser.add_argument("--dataset", required=True, choices=("C4",))
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2, help="micro-batch size per device")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.01, help="client learning rate")
    parser.add_argument("--lr-decay", type=float, default=0.99, help="2 for cosine, otherwise a multiplier")
    parser.add_argument("--gamma", type=float, default=0.9, help="global correction coefficient")
    parser.add_argument("--lora", type=int, default=0, choices=(0, 1), help="enable LoRA fine-tuning with 1")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--gpus-per-worker", type=float, default=0.5)
    parser.add_argument("--parallelism", type=int, default=1)
    parser.add_argument("--ray-tmpdir", default="./tmp/ray")
    parser.add_argument("--tokenizer-name-or-path", default="hf-internal-testing/llama-tokenizer")
    parser.add_argument("--c4-train-glob", default="./data/c4/en/c4-train.*.json.gz")
    parser.add_argument("--c4-val-glob", default="./data/c4/en/c4-validation.*.json.gz")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--map-batch-size", type=int, default=1000)
    parser.add_argument("--take-text-samples", type=int, default=0)
    parser.add_argument("--logging-steps", type=int, default=50)
    parser.add_argument("--eval-max-batches", type=int, default=50)
    parser.add_argument("--eval-batch-size", type=int, default=2)
    args = parse_experiment(parser, argv)
    if args.seq_len < 2:
        parser.error("--seq-len must be at least 2 for next-token prediction")
    if args.eval_max_batches < 0:
        parser.error("--eval-max-batches must be nonnegative (0 evaluates all batches)")
    return args


def setup_logging(args):
    from optimizers.baselines import LLM_ADAMW_WEIGHT_DECAY, LLM_FEDLADA_WEIGHT_DECAY

    selected = int(args.num_clients * args.selection)
    decay = LLM_FEDLADA_WEIGHT_DECAY if args.alg == "FedLADA" else LLM_ADAMW_WEIGHT_DECAY
    config = [
        ("Seq Length", args.seq_len),
        ("Micro Batch Size", args.batch_size),
        ("Gradient Accum Steps", args.gradient_accumulation_steps),
        ("Selected Clients", selected),
        ("Effective Global Batch Size", args.batch_size * args.gradient_accumulation_steps * selected),
        ("Weight Decay", decay),
        ("LoRA", args.lora == 1),
    ]
    return setup_run(args, config, __name__)


def main(argv=None):
    args = parse_args(argv)
    n = int(args.num_clients * args.selection)
    num_gpus = configure_gpus(args, n)
    print(f"[Info] Enable LoRA fine-tuning: {'Yes' if args.lora == 1 else 'No'}")

    import numpy as np
    import ray
    import torch

    from dataset.c4 import CausalCollator, compute_ppl_on_streaming_dataset, get_eval_dataset_c4, prepare_c4
    from federated.aggregation import (
        aggregate_llama_avg,
        aggregate_llama_fedadam,
        aggregate_llama_adaptive,
        aggregate_llama_scaffold,
        print_eval_result,
        print_round_line,
        print_round_time,
        print_round_value,
    )
    from federated.llama import DataWorker, SharedClientState

    device = torch.device("cuda" if num_gpus else "cpu")
    print(f"[Info] Device: {device}")

    # Configure Ray to use a writable temporary directory.
    ray_tmpdir = args.ray_tmpdir
    os.environ["RAY_TMPDIR"] = ray_tmpdir
    print(f"[Info] Ray temp dir set to: {os.environ['RAY_TMPDIR']}")
    os.environ["TMPDIR"] = os.environ["RAY_TMPDIR"]  # Some dependencies read TMPDIR directly.
    os.makedirs(os.environ["RAY_TMPDIR"], exist_ok=True)

    # Configure the remaining runtime environment.
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    print(f"[Info] Tokenizers parallelism: {os.environ['TOKENIZERS_PARALLELISM']}")

    print(f"[Info] Dataset: {args.dataset}")

    print(f"[Info] Model architecture: {args.model}")

    tokenizer = prepare_c4(args)
    config = build_llama_config(args.model, len(tokenizer), args.seq_len)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    use_fp16 = device.type == "cuda" and not use_bf16

    set_random_seed()
    num_clients = args.num_clients
    lr = args.lr
    alg = args.alg
    selection = args.selection
    logger, writer = setup_logging(args)
    ray.init(ignore_reinit_error=True, num_gpus=num_gpus, _temp_dir=ray_tmpdir)
    shared_state = ray.remote(SharedClientState).remote(num_clients)
    worker_cls = ray.remote(num_gpus=args.gpus_per_worker)(DataWorker)
    workers = [
        worker_cls.remote(args, config, tokenizer, device, use_bf16, use_fp16)
        for _ in range(n)
    ]
    model = build_llama_model(config).to("cpu")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"[Info] Total parameters: {total_params:,}")
    logger.info(f"[Info] Trainable parameters: {trainable_params:,}")

    if args.lora == 1:
        model = apply_lora(model, args.lora_rank)
    current_weights = model.state_dict()
    start = time.time()
    momen_m, momen_v, ps_c = {}, {}, {}
    eval_ds = get_eval_dataset_c4(args, tokenizer)
    collator_eval = CausalCollator(pad_token_id=tokenizer.pad_token_id)
    step = torch.tensor([0], dtype=torch.float32, device="cpu")

    for epochidx in range(args.rounds):
        start_time1 = time.time()
        lr = lr * args.lr_decay
        if args.lr_decay == 2:
            lr = 0.5 * args.lr * (1 + math.cos(math.pi * epochidx / args.rounds))

        index = np.arange(num_clients)
        np.random.shuffle(index)
        index = np.sort(index[:n])
        chunk_size = max(1, int(n / args.parallelism))
        if alg in LLM_MOMENT_METHODS:
            state = (momen_m, momen_v, step, shared_state)
        elif alg == "SCAFFOLD":
            state = (ps_c, None, None, shared_state)
        else:
            state = ()

        futures = []
        for i in range(0, n, chunk_size):
            clients = index[i : i + chunk_size]
            worker_sel = workers[i : i + chunk_size] if state else workers
            futures.extend(
                worker.update_func.remote(alg, current_weights, args.local_steps, idx, lr, *state)
                for worker, idx in zip(worker_sel, clients)
            )
        results = ray.get(futures)
        print_round_time(epochidx, "local update time", time.time() - start_time1)
        if alg in LLM_MOMENT_METHODS:
            current_weights, momen_m, momen_v, local_steps, average_loss = aggregate_llama_adaptive(
                num_clients, results, model, momen_m, lr, round_idx=epochidx, selection=selection
            )
            if local_steps:
                step.add_(int(round(sum(local_steps) / len(local_steps))))
            print_round_value(epochidx, "adam state step", step.item(), precision=0)
        elif alg == "SCAFFOLD":
            current_weights, ps_c, average_loss = aggregate_llama_scaffold(
                num_clients, results, model, ps_c, round_idx=epochidx, selection=selection
            )
        elif alg == "FedAdam":
            current_weights, momen_m, momen_v, average_loss = aggregate_llama_fedadam(
                num_clients, results, model, momen_m, momen_v, args, round_idx=epochidx
            )
        else:
            current_weights, average_loss = aggregate_llama_avg(
                num_clients, results, model, round_idx=epochidx, selection=selection
            )

        end_time1 = time.time()
        print_round_time(epochidx, "round train total", end_time1 - start_time1)

        start_time1 = time.time()
        print_round_line(epochidx, "eval prep", "start")
        model.to("cpu")
        torch.cuda.empty_cache()
        end_time1 = time.time()
        print_round_time(epochidx, "eval prep time", end_time1 - start_time1)
        print_round_line(epochidx, "global eval", "start")
        avg_nll, ppl, ntok, nb = compute_ppl_on_streaming_dataset(
            model=model,
            eval_ds=eval_ds,
            collator=collator_eval,
            device=device,
            max_batches=args.eval_max_batches,
            batch_size=args.eval_batch_size,
        )

        print_eval_result(epochidx, avg_nll, ppl, ntok, nb)

        writer.add_scalar("eval/avg_nll", avg_nll, epochidx)
        writer.add_scalar("eval/ppl", ppl, epochidx)
        logger.info(
            f"Iter {epochidx}: global eval avg_nll: {avg_nll:.6f}, "
            f"ppl: {ppl:.6f}, tokens: {ntok}, batches: {nb}"
        )
        model.to("cpu")
        torch.cuda.empty_cache()

        writer.add_scalar("train/loss", average_loss, epochidx)
        logger.info(
            "Iter {}: ppl: {:.2f}, train loss: {:.5f}, val loss: {:.5f}, "
            "algorithm: {}, lr: {:.7f}, model: {}, gpus: {}, "
            "gamma: {}, dataset: {}".format(
                epochidx,
                ppl,
                average_loss,
                avg_nll,
                args.alg,
                lr,
                args.model,
                args.gpus,
                args.gamma,
                args.dataset,
            )
        )

        if np.isnan(average_loss):
            logger.info("nan~~")
            break

    endtime = time.time()
    logger.info(f"Time passed: {endtime - start:.2f}s")

    writer.close()
    logger.info("Tensorboard writer closed.")
    if ray.is_initialized():
        for actor_handle in workers + [shared_state]:
            try:
                ray.kill(actor_handle, no_restart=True)
            except Exception as exc:
                logger.warning(f"Failed to kill Ray actor during cleanup: {exc}")
        actor_handle = worker_sel = workers = shared_state = state = None
        gc.collect()
        ray.shutdown()


if __name__ == "__main__":
    main()
