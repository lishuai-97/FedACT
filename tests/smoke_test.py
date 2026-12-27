"""Check optimizer updates and optionally test DeiT-Tiny and Llama on synthetic data."""

import argparse
import ast
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset.c4 import CausalCollator, compute_ppl_on_streaming_dataset
from federated import METHODS, configure_gpus
from federated.aggregation import (
    aggregate_llama_adaptive,
    aggregate_llama_avg,
    aggregate_llama_fedadam,
    aggregate_llama_scaffold,
    aggregate_vision_adaptive,
)
from optimizers import FedACT, FedACTC
from optimizers.baselines import llama_adam

ROOT = Path(__file__).resolve().parents[1]


def check_public_dispatch():
    """Inspect the two dispatch tables without starting Ray or opening the datasets."""
    for name in ("vision.py", "llama.py"):
        tree = ast.parse((ROOT / "federated" / name).read_text(encoding="utf-8"))
        dispatch = next(
            n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "update_func"
        )
        methods = {
            key.value: value.attr
            for table in ast.walk(dispatch)
            if isinstance(table, ast.Dict)
            for key, value in zip(table.keys, table.values)
            if isinstance(key, ast.Constant) and isinstance(value, ast.Attribute)
        }
        for alg in METHODS:
            client = "FedAvg" if alg == "FedAdam" else alg.replace("-", "_")
            assert methods[alg] == f"update_{client}", (name, alg)


def check_vision_aggregation():
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.ones(1))
    updates = [
        ({"weight": torch.tensor([delta])}, {"weight": torch.tensor([v])}, steps)
        for delta, v, steps in [(1.0, 2.0, 2), (3.0, 6.0, 3)]
    ]
    args = SimpleNamespace(selection=0.5)
    weights, m, v, steps = aggregate_vision_adaptive(4, updates, model, {}, args, lr=0.5)
    assert weights["weight"].item() == 3 and steps == [2, 3]
    assert m["weight"].item() == 4 and v["weight"].item() == 4


def check_c4_evaluation():
    class UniformModel(torch.nn.Module):
        def forward(self, input_ids, **kwargs):
            return SimpleNamespace(logits=torch.zeros(*input_ids.shape, 2))

    def evaluate(rows, limit=1):
        return compute_ppl_on_streaming_dataset(
            UniformModel(), rows, CausalCollator(pad_token_id=0), "cpu", max_batches=limit, batch_size=1
        )

    row = {"input_ids": [1, 1], "labels": [1, 1], "attention_mask": [1, 1]}
    for rows in ([], [dict(row, labels=[1, -100])]):
        with TestCase().assertRaisesRegex(ValueError, "no valid target tokens"):
            evaluate(rows)
    for limit, count in ((1, 1), (0, 2)):
        _, ppl, tokens, batches = evaluate([row, row], limit)
        assert math.isclose(ppl, 2, rel_tol=1e-6) and tokens == batches == count


@patch.dict("os.environ")
@patch.object(torch.cuda, "is_available", lambda: True)
@patch.object(torch.cuda, "device_count", lambda: 1)
def check_gpu_capacity():
    args = SimpleNamespace(gpus="0", gpus_per_worker=0.1)
    assert configure_gpus(args, 10) == 1
    args.gpus_per_worker = 1
    with TestCase().assertRaisesRegex(SystemExit, "Cannot schedule"):
        configure_gpus(args, 4)
    args.gpus = "0,1,2,3"
    with TestCase().assertRaisesRegex(SystemExit, "CUDA sees 1"):
        configure_gpus(args, 4)


def check_llama_baselines():
    """All four server paths must apply each tied parameter update once."""
    model = torch.nn.Module()
    model.embedding = torch.nn.Parameter(torch.zeros(2))
    model.head = model.embedding
    assert isinstance(llama_adam(model.parameters(), 3e-4), torch.optim.Adam)

    def client(delta):
        return {"embedding": delta, "head": delta}, 1.0

    updates = [client(torch.tensor([0.2, -0.4])), client(torch.tensor([0.4, 0.2]))]
    mean = torch.tensor([0.3, -0.1])
    aggregate_llama_avg(4, updates, model, selection=0.5)
    torch.testing.assert_close(model.embedding, mean)

    scaffold = [(delta, {}, loss) for delta, loss in updates]
    aggregate_llama_scaffold(4, scaffold, model, {}, selection=0.5)
    torch.testing.assert_close(model.embedding, 2 * mean)

    adaptive = [(delta, {}, 1, loss) for delta, loss in updates]
    aggregate_llama_adaptive(4, adaptive, model, {}, 0.01, selection=0.5)
    torch.testing.assert_close(model.embedding, 3 * mean)
    assert model.head is model.embedding

    args = SimpleNamespace(selection=0.5, server_lr=0.01)
    m, v = {}, {}
    expected = 3 * mean
    for step in (1, 2):
        _, m, v, _ = aggregate_llama_fedadam(4, updates, model, m, v, args)
        first = (1 - 0.9**step) * mean
        second = (1 - 0.98**step) * mean.square()
        expected = expected + args.server_lr * first / (second.sqrt() + 0.01)
        torch.testing.assert_close(model.embedding, expected)


def deterministic_mask_check(device: torch.device) -> None:
    def run(optimizer_cls, **kwargs):
        parameter = torch.nn.Parameter(torch.zeros(4, device=device))
        parameter.grad = torch.tensor([1.0, 2.0, -3.0, -4.0], device=device)
        optimizer = optimizer_cls(
            [parameter],
            lr=1.0,
            betas=(0.0, 0.0),
            eps=0.0,
            weight_decay=0.0,
            correct_bias=False,
            alpha=2.0,
            gamma=0.1,
            **kwargs,
        )
        correction = {"weight": torch.tensor([0.0, 2.0, 0.0, 2.0], device=device)}
        optimizer.step(global_corr_dict=correction, param_name_map={parameter: "weight"}, corr_scale=1.0)
        return parameter.detach()

    topk_output = run(FedACT, mask_ratio=0.5)
    sign_output = run(FedACTC)
    expected_topk = torch.tensor([-0.1, 0.1, 2.0, 6.0], device=device)
    expected_sign = torch.tensor([-2.0, 0.1, 2.0, 6.0], device=device)

    assert torch.allclose(topk_output, expected_topk)
    assert torch.allclose(sign_output, expected_sign)
    assert not torch.equal(topk_output, sign_output)


def check_round_transition(device):
    """Check the second round after resetting only the first moment."""
    for cls in (FedACT, FedACTC):
        p = torch.nn.Parameter(torch.zeros(4, device=device))
        opt = cls([p], lr=1e-3, alpha=2, gamma=0.5)
        state = opt.state[p]
        state.update(
            step=torch.tensor([50.0], device=device),
            exp_avg=torch.zeros_like(p),
            exp_avg_sq=torch.full_like(p, 0.01),
        )
        p.grad = torch.tensor([1.0, -2.0, 3.0, -4.0], device=device)
        correction = torch.tensor([0.0, -2.0, 4.0, -1.0], device=device)
        opt.step(global_corr_dict={"p": correction}, param_name_map={p: "p"}, corr_scale=1e-3)
        size = 1e-3 * (1 - 0.999**51) ** 0.5 / (1 - 0.9**51)
        v = 0.999 * 0.01 + 0.001 * p.grad.square()
        update = size * (0.1 * p.grad) / (v.sqrt() + 1e-8) - 1e-3 * correction
        score = update * p.grad
        if cls is FedACT:
            mask = torch.full_like(p, 0.5)
            mask[score.topk(2).indices] = 2
        else:
            mask = torch.where(score >= 0, 2.0, 0.5)
        assert state["step"] == 51
        torch.testing.assert_close(state["exp_avg_sq"], v)
        torch.testing.assert_close(p, -mask * update, atol=1e-8, rtol=1e-5)


def tiny_training_check(device: torch.device, optimizer_cls, **kwargs) -> None:
    model = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.GELU(), torch.nn.Linear(32, 4)).to(device)
    optimizer = optimizer_cls(
        model.parameters(),
        lr=3e-4,
        weight_decay=0.01,
        alpha=2.0,
        gamma=0.5,
        **kwargs,
    )
    inputs = torch.randn(32, 16, device=device)
    targets = torch.randint(0, 4, (32,), device=device)
    loss = torch.nn.functional.cross_entropy(model(inputs), targets)
    loss.backward()

    param_name_map = {parameter: name for name, parameter in model.named_parameters()}
    corrections = {
        name: torch.randn_like(parameter, memory_format=torch.preserve_format) * 1e-6
        for name, parameter in model.named_parameters()
    }
    optimizer.step(global_corr_dict=corrections, param_name_map=param_name_map, corr_scale=0.5)

    assert torch.isfinite(loss)
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())


def vit_training_check(device: torch.device) -> None:
    from models.vit import deit_tiny

    model = deit_tiny(num_classes=100, img_size=32).to(device)
    optimizer = FedACT(model.parameters(), lr=3e-4, weight_decay=0.01, alpha=2.0, gamma=0.5)
    inputs = torch.randn(2, 3, 32, 32, device=device)
    targets = torch.randint(0, 100, (2,), device=device)
    loss = torch.nn.functional.cross_entropy(model(inputs), targets)
    loss.backward()
    optimizer.step()

    assert torch.isfinite(loss)
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
    print(f"DeiT-Tiny training step: PASS (loss={loss.item():.4f})")


def llama_training_check(device: torch.device, repo_root: Path) -> None:
    from transformers import AutoTokenizer
    from models import build_llama_config, build_llama_model

    tokenizer_path = repo_root / "model_weight" / "tokenizers" / "llama-tokenizer"
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, use_fast=True, local_files_only=True)
    config = build_llama_config("llama_60M", len(tokenizer), 1024)
    model = build_llama_model(config).to(device)
    assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
    optimizer = FedACTC(model.parameters(), lr=3e-4, weight_decay=0.01, alpha=2.0, gamma=0.5)
    encoded = tokenizer(
        "Federated adaptive optimization CUDA smoke test.", return_tensors="pt", add_special_tokens=True
    )
    input_ids = encoded["input_ids"].to(device)
    output = model(input_ids=input_ids, labels=input_ids)
    output.loss.backward()
    optimizer.step()

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    assert 57_000_000 < parameter_count < 60_000_000
    assert torch.isfinite(output.loss)
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
    print(
        f"Llama training step: PASS (parameters={parameter_count / 1e6:.2f}M, loss={output.loss.item():.4f})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--device", default="cuda:0", help="Device for the checks, e.g. cpu or cuda:0.")
    parser.add_argument(
        "--full-models",
        action="store_true",
        help="Also test the repository's DeiT-Tiny and 60M Llama implementations.",
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu for a local check.")
    torch.manual_seed(42)

    check_public_dispatch()
    check_vision_aggregation()
    check_c4_evaluation()
    check_gpu_capacity()
    check_llama_baselines()
    deterministic_mask_check(device)
    check_round_transition(device)
    tiny_training_check(device, FedACT, mask_ratio=0.5)
    tiny_training_check(device, FedACTC)
    if args.full_models:
        vit_training_check(device)
        llama_training_check(device, ROOT)

    if device.type == "cuda":
        allocated_mib = torch.cuda.max_memory_allocated(device) / (1024**2)
        print(f"Peak allocated CUDA memory: {allocated_mib:.1f} MiB")
    print(f"FedACT and baseline checks passed on {device}")


if __name__ == "__main__":
    main()
