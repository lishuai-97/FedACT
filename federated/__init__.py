"""Shared experiment settings for the two federated training entry points."""

import argparse
import logging
import math
import os
import random
import tempfile
import time

SEED = 42
METHODS = (
    "FedAvg",
    "FedProx",
    "SCAFFOLD",
    "LocalAdam",
    "FedAdam",
    "FedLADA",
    "LocalAdamW",
    "FedAdamW",
    "FedACT",
    "FedACT-C",
)
LOCAL_CONTROLS = ("FedACT-Local", "FedACT-C-Local")
# FedAdam keeps moments on the server only. These methods send them to clients.
LLM_MOMENT_METHODS = ("FedAdamW", "FedACT", "FedACT-C", "FedLADA")
VISION_MOMENT_METHODS = LLM_MOMENT_METHODS + LOCAL_CONTROLS


def experiment_parser(description, *, extra_methods, scale_up):
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)
    parser.add_argument("--alg", choices=METHODS + extra_methods, required=True)
    parser.add_argument("--num-clients", type=int, default=100)
    parser.add_argument("--selection", type=float, default=0.1, help="fraction of clients per round")
    parser.add_argument("--local-steps", type=int, default=50, help="maximum optimizer steps per client")
    parser.add_argument("--scale-up", type=float, default=scale_up, help="factor on selected coordinates")
    parser.add_argument("--scale-down", type=float, default=0.5, help="factor on remaining coordinates")
    parser.add_argument("--scale-lr", action="store_true", help="scale local learning rate by 1 - gamma")
    parser.add_argument("--server-lr", type=float, default=0.01, help="FedAdam server learning rate")
    parser.add_argument("--results-dir", default="./results")
    return parser


def parse_experiment(parser, argv):
    args = parser.parse_args(argv)
    positive = {
        "num_clients", "rounds", "batch_size", "local_steps", "parallelism", "lr",
        "local_epochs", "eval_every", "dirichlet_alpha", "gradient_accumulation_steps",
        "map_batch_size", "logging_steps", "eval_batch_size", "lora_rank",
    }
    for name, value in vars(args).items():
        flag = "--" + name.replace("_", "-")
        if isinstance(value, float) and not math.isfinite(value):
            parser.error(f"{flag} must be finite")
        if name in positive and value <= 0:
            parser.error(f"{flag} must be positive")
        if name in {"server_lr", "weight_decay", "eps", "take_text_samples"} and value < 0:
            parser.error(f"{flag} must be nonnegative")
    if not 0 < args.selection <= 1 or args.num_clients * args.selection < 1:
        parser.error("--selection must be in (0, 1] and select at least one client")
    share = args.gpus_per_worker
    if share < 0 or (share > 1 and not share.is_integer()):
        parser.error("--gpus-per-worker must be nonnegative and integral above 1")
    ids = [gpu.strip() for gpu in args.gpus.split(",")]
    if share and (not all(ids) or len(ids) != len(set(ids))):
        parser.error("--gpus must list distinct, nonempty GPU IDs")
    args.gpus = ",".join(ids)

    parts = [args.dataset, args.model]
    if hasattr(args, "dirichlet_alpha"):
        parts.append(f"alpha-{args.dirichlet_alpha}")
    args.experiment = "/".join([*parts, args.alg])
    args.run_dir = os.path.join(args.results_dir, args.experiment)
    return args


def configure_gpus(args, workers):
    """Check that all resident Ray workers fit before loading data or starting Ray."""
    share = args.gpus_per_worker
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus if share else ""
    if not share:
        return 0

    count = len(args.gpus.split(","))
    # A fractional GPU request must fit on one device.
    capacity = count * int(1 / share) if share <= 1 else count // int(share)
    if workers > capacity:
        raise SystemExit(
            f"Cannot schedule {workers} Ray workers at {share:g} GPU per worker on {count} GPU(s) "
            f"(capacity {capacity}). Check --gpus and --gpus-per-worker."
        )
    import torch

    visible = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if visible != count:
        raise SystemExit(f"--gpus {args.gpus} requests {count} GPU(s), but CUDA sees {visible}.")
    return count


def set_random_seed(seed=SEED):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def setup_run(args, config, logger_name):
    """Keep driver logs and TensorBoard output in the configured experiment directory."""
    from tensorboardX import SummaryWriter

    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)
    logger.propagate = False
    os.makedirs(args.run_dir, exist_ok=True)
    args.run_dir = tempfile.mkdtemp(prefix=time.strftime("%Y%m%d-%H%M%S-"), dir=args.run_dir)
    path = os.path.join(args.run_dir, "output.log")
    formatter = logging.Formatter("%(asctime)s [%(name)s - %(levelname)s] %(message)s")
    for handler in (logging.FileHandler(path), logging.StreamHandler()):
        handler.setLevel(logging.INFO)
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    config = [
        ("Experiment", args.experiment),
        ("Algorithm", args.alg),
        ("Model", args.model),
        ("Dataset", args.dataset),
        ("Seed", SEED),
        ("Clients", args.num_clients),
        ("Selection", args.selection),
        ("Rounds", args.rounds),
        ("Local Steps", args.local_steps),
        ("LR", args.lr),
        ("Gamma", args.gamma),
        ("Scale LR", args.scale_lr),
        *config,
    ]
    if args.alg in ("FedACT", "FedACT-C") + LOCAL_CONTROLS:
        config.extend([("Scale Up", args.scale_up), ("Scale Down", args.scale_down)])
    if args.alg == "FedAdam":
        config.append(("Server LR", args.server_lr))
    rows = [f"{key} {'.' * max(2, 36 - len(key))} {value}" for key, value in config]
    header = " arguments "
    width = max(len(header) + 4, max(map(len, rows)))
    logger.info(header.center(width, "-"))
    for row in rows:
        logger.info(row)
    logger.info("-" * width)

    writer = SummaryWriter(log_dir=args.run_dir)
    logger.info(f"Results directory: {args.run_dir}")
    return logger, writer
