"""Federated vision experiments on CIFAR and Tiny-ImageNet."""

import gc
import math
import time

from federated import (
    LOCAL_CONTROLS,
    VISION_MOMENT_METHODS,
    configure_gpus,
    experiment_parser,
    parse_experiment,
    set_random_seed,
    setup_run,
)
from models import NUM_CLASSES, build_vision_model

UPDATE_DISAGREEMENT_ALGS = {"LocalAdamW", "FedAdamW", "FedACT", "FedACT-C"}


def parse_args(argv=None):
    parser = experiment_parser(__doc__, extra_methods=LOCAL_CONTROLS, scale_up=1.5)
    parser.add_argument("--model", choices=("resnet18", "deit_tiny", "swin_tiny_lite"), required=True)
    parser.add_argument("--dataset", default="CIFAR100", choices=NUM_CLASSES)
    parser.add_argument("--data-dir", default="./data", help="vision datasets and client partitions")
    parser.add_argument("--dirichlet-alpha", type=float, default=0.1)
    parser.add_argument("--rounds", type=int, default=1001)
    parser.add_argument("--local-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--lr", type=float, default=0.1, help="client learning rate")
    parser.add_argument("--avg-lr", type=float, default=1.0, help="server multiplier for averaged updates")
    parser.add_argument("--gamma", type=float, default=0.85, help="global correction coefficient")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--normalization", default="BN", choices=("BN", "GN"), help="ResNet-18 normalization")
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--gpus-per-worker", type=float, default=1)
    parser.add_argument("--parallelism", type=float, default=1)
    parser.add_argument("--eval-every", type=int, default=10, help="rounds between evaluations")
    parser.add_argument("--track-update-diagnostics", action="store_true")
    args = parse_experiment(parser, argv)
    if not (0 <= args.beta1 < 1 and 0 <= args.beta2 < 1):
        parser.error("--beta1 and --beta2 must be in [0, 1)")
    if args.parallelism > int(args.num_clients * args.selection):
        parser.error("--parallelism cannot exceed the number of selected clients")
    return args


def evaluate(model, test_loader, train_loader, device):
    """Evaluates the accuracy of the model on a validation dataset."""
    import torch

    model.to(device)
    criterion = torch.nn.CrossEntropyLoss()
    model.eval()
    correct = 0
    total = 0
    test_loss = 0
    train_loss = 0
    with torch.no_grad():
        for data, target in test_loader:
            data = data.to(device)
            target = target.to(device)
            outputs = model(data)
            _, predicted = torch.max(outputs.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
            test_loss += criterion(outputs, target)

        for data, target in train_loader:
            data_train = data.to(device)
            target_train = target.to(device)
            outputs_train = model(data_train)
            train_loss += criterion(outputs_train, target_train)
    torch.cuda.empty_cache()
    return 100.0 * correct / total, test_loss / len(test_loader), train_loss / len(train_loader)


def log_diagnostics(deltas, epochidx, args, logger, writer):
    from federated.vision import compute_update_diagnostics

    if args.track_update_diagnostics and args.alg in UPDATE_DISAGREEMENT_ALGS:
        for metric, value in compute_update_diagnostics(deltas).items():
            logger.info(f"Round {epochidx} | {metric}: {value:.6f}")
            writer.add_scalar(f"train/{metric}", value, epochidx)


def setup_logging(args):
    config = [
        ("Dirichlet Alpha", args.dirichlet_alpha),
        ("Batch Size", args.batch_size),
        ("Local Epochs", args.local_epochs),
        ("Weight Decay", args.weight_decay),
    ]
    return setup_run(args, config, __name__)


def main(argv=None):
    args = parse_args(argv)
    num_workers = int(args.num_clients * args.selection / args.parallelism)
    num_gpus = configure_gpus(args, num_workers)

    import numpy as np
    import ray
    import torch

    from federated.aggregation import (
        aggregate_vision_fedadam,
        aggregate_vision_avg,
        aggregate_vision_adaptive,
        aggregate_vision_scaffold,
    )
    from federated.vision import DataWorker, build_eval_loaders, build_train_data, load_client_indices

    device = torch.device("cuda" if num_gpus else "cpu")

    train_data = build_train_data(args)
    step = torch.tensor([0], dtype=torch.float32, device="cpu")
    set_random_seed()
    logger, writer = setup_logging(args)
    data_idx = load_client_indices(args, logger)

    alg, num_clients = args.alg, args.num_clients
    n = int(num_clients * args.selection)
    chunk = int(n / args.parallelism)
    ray.init(ignore_reinit_error=True, num_gpus=num_gpus)
    model = build_vision_model(args).to("cpu")
    worker_cls = ray.remote(num_gpus=args.gpus_per_worker)(DataWorker)
    train_ref = ray.put(train_data)
    workers = [worker_cls.remote(args, data_idx, train_ref, device) for _ in range(num_workers)]
    test_loader, train_loader = build_eval_loaders(args)

    current_weights = model.state_dict()
    start = time.time()
    best_acc = 0
    no_improve = 0
    model = model.to(device)
    ps_c = {}
    m, v = {}, {}
    momen_m, momen_v = {}, {}

    for epochidx in range(args.rounds):
        index = np.arange(num_clients)
        np.random.shuffle(index)
        index = index[:n]
        start_time1 = time.time()
        lr = 0.5 * args.lr * (1 + math.cos(math.pi * epochidx / args.rounds))

        if alg in VISION_MOMENT_METHODS:
            futures = []
            for i in range(0, n, chunk):
                futures.extend(
                    worker.update_func.remote(alg, current_weights, args.local_epochs, idx, lr, ps_c=m, v=v, step=step)
                    for worker, idx in zip(workers, index[i : i + chunk])
                )
            results = ray.get(futures)
            del futures
            log_diagnostics([result[0] for result in results], epochidx, args, logger, writer)
            current_weights, m, v, local_steps = aggregate_vision_adaptive(
                num_clients, results, model, m, args, lr
            )
            model.load_state_dict(current_weights)
            del results
            actual_local_steps = int(round(sum(local_steps) / len(local_steps))) if local_steps else args.local_steps
            step.add_(actual_local_steps)
            logger.info(
                f"Round {epochidx:<4} Adam state step advanced by {actual_local_steps:g} "
                f"(local steps min/max: {min(local_steps) if local_steps else actual_local_steps}/"
                f"{max(local_steps) if local_steps else actual_local_steps}, total: {step.item():g})"
            )
        elif alg == "SCAFFOLD":
            futures = []
            for i in range(0, n, chunk):
                futures.extend(
                    worker.update_func.remote(alg, current_weights, args.local_epochs, idx, lr, ps_c=ps_c)
                    for worker, idx in zip(workers, index[i : i + chunk])
                )
            results = ray.get(futures)
            del futures
            current_weights, ps_c = aggregate_vision_scaffold(num_clients, results, model, ps_c, args)
            model.load_state_dict(current_weights)
            del results
        else:
            for i in range(0, n, chunk):
                weights_ref = current_weights if alg == "FedAdam" else ray.put(current_weights)
                futures = [
                    worker.update_func.remote(alg, weights_ref, args.local_epochs, idx, lr)
                    for worker, idx in zip(workers, index[i : i + chunk])
                ]
            weights = ray.get(futures)
            del futures
            if alg == "FedAdam":
                current_weights, momen_m, momen_v = aggregate_vision_fedadam(
                    num_clients, weights, model, momen_m, momen_v, args
                )
            else:
                log_diagnostics(weights, epochidx, args, logger, writer)
                current_weights = aggregate_vision_avg(num_clients, weights, model, args)
            model.load_state_dict(current_weights)
            del weights

        end_time1 = time.time()
        logger.info(f"Round {epochidx:<4} time cost: {end_time1 - start_time1:.2f}s")

        if epochidx % args.eval_every == 0:
            start_time1 = time.time()
            logger.info("Testing...")
            accuracy, test_loss, train_loss = evaluate(model, test_loader, train_loader, device)
            end_time1 = time.time()
            logger.info(f"Test  {epochidx:<4} time cost: {end_time1 - start_time1:.2f}s")
            test_loss = test_loss.to("cpu")
            loss_train_median = train_loss.to("cpu")
            if accuracy > best_acc:
                best_acc = accuracy
                no_improve = 0
            else:
                no_improve += 1
                if no_improve == 1000:
                    break

            writer.add_scalar("accuracy", accuracy, epochidx * args.local_epochs)
            writer.add_scalar("loss median", loss_train_median, epochidx * args.local_epochs)
            logger.info(
                "Round {:<4} test accuracy: {:.2f}, train loss: {:.5f}, test loss: {:.5f}, no improve: {}, algorithm: {}, lr: {:.7f}, model: {}, gpus: {}, gamma: {}, weight_decay: {}, dirichlet_alpha: {}, dataset: {}".format(
                    epochidx,
                    accuracy,
                    loss_train_median,
                    test_loss,
                    no_improve,
                    args.alg,
                    lr,
                    args.model,
                    args.gpus,
                    args.gamma,
                    args.weight_decay,
                    args.dirichlet_alpha,
                    args.dataset,
                )
            )

            if np.isnan(loss_train_median):
                logger.info("nan~~")
                break

    logger.info("Final accuracy: {:.2f}.".format(accuracy))
    logger.info("Best accuracy: {:.2f}.".format(best_acc))
    endtime = time.time()
    logger.info(f"Time passed: {endtime - start:.2f}s")

    writer.close()
    logger.info("TensorBoard writer closed.")

    workers = []
    gc.collect()
    ray.shutdown()


if __name__ == "__main__":
    main()
