"""C4 shard selection, tokenization, batching and streaming evaluation."""

import glob
import itertools
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, List

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


def prepare_c4(args):
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name_or_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Check the training shards before launching workers.
    load_dataset("json", data_files={"train": args.c4_train_glob}, split="train", streaming=True)

    tokenizer.model_max_length = 10**9  # Suppress irrelevant maximum-length warnings.
    return tokenizer


@dataclass
class CausalCollator:
    pad_token_id: int

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        input_ids = torch.tensor([f["input_ids"] for f in features], dtype=torch.long)
        attention_mask = torch.tensor([f["attention_mask"] for f in features], dtype=torch.long)
        labels = torch.tensor([f["labels"] for f in features], dtype=torch.long)

        labels = labels.masked_fill(input_ids.eq(self.pad_token_id), -100)
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


@lru_cache(maxsize=1)
def _get_c4_train_files(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files matched: {pattern}")
    return files


def _get_all_columns(ds, fallback_text_col=None):
    """
    Obtain all column names without consuming samples whenever possible. These
    names are used by ``remove_columns`` to discard fields such as timestamp and URL.
    """
    cols = getattr(ds, "column_names", None)
    if cols:
        return list(cols)

    feats = getattr(ds, "features", None)
    if feats:
        return list(feats.keys())

    # As a last resort, consume one sample only when metadata is unavailable.
    try:
        sample = next(iter(ds))
        return list(sample.keys())
    except Exception:
        if fallback_text_col is None:
            raise
        return [fallback_text_col]


def _pack_c4(dataset, args, tokenizer, *, training):
    """Append EOS per text, then form blocks within each batch of 64 texts."""
    eos_id = tokenizer.eos_token_id
    seq_len = args.seq_len
    text_col = args.text_column

    options = {"truncation": False} if training else {}

    def tokenize_batch(examples):
        out = tokenizer(examples[text_col], add_special_tokens=False, return_attention_mask=False, **options)
        out["input_ids"] = [ids + [eos_id] for ids in out["input_ids"]]
        return out

    def group_texts(examples):
        concatenated = list(itertools.chain.from_iterable(examples["input_ids"]))
        total_len = (len(concatenated) // seq_len) * seq_len
        if total_len == 0:
            return {"input_ids": [], "labels": [], "attention_mask": []}

        concatenated = concatenated[:total_len]
        blocks = [concatenated[i : i + seq_len] for i in range(0, total_len, seq_len)]
        return {
            "input_ids": blocks,
            "labels": blocks.copy(),
            "attention_mask": [[1] * seq_len for _ in range(len(blocks))],
        }

    columns = _get_all_columns(dataset, fallback_text_col=text_col if training else None)
    tokens = dataset.map(tokenize_batch, batched=True, batch_size=args.map_batch_size, remove_columns=columns)
    return tokens.map(group_texts, batched=True, batch_size=64)


def get_data_loader(index, args, tokenizer):
    """Stream one client's shards and pack each batch into fixed-length blocks."""
    from datasets import load_dataset

    files = _get_c4_train_files(args.c4_train_glob)
    client_files = files[index :: args.num_clients]
    if len(client_files) == 0:
        client_files = [files[index % len(files)]]

    train_ds = load_dataset("json", data_files={"train": client_files}, split="train", streaming=True)

    if args.take_text_samples and args.take_text_samples > 0:
        train_ds = train_ds.take(args.take_text_samples)
    return _pack_c4(train_ds, args, tokenizer, training=True)


def get_eval_dataset_c4(args, tokenizer):
    from datasets import load_dataset

    val_ds = load_dataset(
        "json", data_files={"validation": args.c4_val_glob}, split="validation", streaming=True
    )
    try:
        return _pack_c4(val_ds, args, tokenizer, training=False)
    except StopIteration as exc:
        raise ValueError("C4 validation data is empty. Check --c4-val-glob.") from exc


@torch.no_grad()
def compute_ppl_on_streaming_dataset(model, eval_ds, collator, device, max_batches=50, batch_size=2):
    model.eval()
    model.to(device)

    loader = DataLoader(eval_ds, batch_size=batch_size, collate_fn=collator)

    total_nll = 0.0
    total_tokens = 0
    n_batches = 0

    for n_batches, batch in enumerate(itertools.islice(loader, max_batches or None), start=1):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch.get("attention_mask", None)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
        labels = batch["labels"].to(device)

        out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        logits = out.logits  # [B, T, V]

        # causal shift
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()

        mask = shift_labels != -100
        token_count = mask.sum().item()
        if token_count == 0:
            continue

        loss_per_token = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="none",
            ignore_index=-100,
        ).view_as(shift_labels)

        batch_nll = (loss_per_token * mask).sum().item()
        total_nll += batch_nll
        total_tokens += token_count

    if total_tokens == 0:
        raise ValueError("C4 evaluation found no valid target tokens. Check the validation shards and --seq-len.")
    avg_nll = total_nll / total_tokens
    ppl = math.exp(avg_nll)

    return avg_nll, ppl, total_tokens, n_batches


class MaterializedSliceDataset(Dataset):
    """
    Materialize ``n`` samples from an iterator as an indexable Dataset that is
    compatible with Hugging Face Trainer/Accelerate. Each sample must contain
    ``input_ids``, ``labels``, and ``attention_mask``.
    """

    def __init__(self, it, n: int, max_tries_mul: int = 20):
        super().__init__()
        n = int(n)
        data = []
        tries = 0
        max_tries = n * max_tries_mul

        while len(data) < n and tries < max_tries:
            tries += 1
            try:
                ex = next(it)
            except StopIteration:
                break

            if not isinstance(ex, dict):
                continue
            ids = ex.get("input_ids", None)
            if ids is None or len(ids) == 0:
                continue

            data.append(ex)

        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx: int):
        return self.data[idx]
