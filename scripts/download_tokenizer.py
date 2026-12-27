#!/usr/bin/env python3
"""Download the Llama tokenizer once and verify local loading."""

import argparse
from pathlib import Path

from transformers import AutoTokenizer


def parse_args():
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description="Download a Hugging Face tokenizer and save it for local-only loading."
    )
    parser.add_argument(
        "--repo-id",
        default="hf-internal-testing/llama-tokenizer",
        help="Hugging Face tokenizer repo id or remote path.",
    )
    parser.add_argument(
        "--local-dir",
        default="model_weight/tokenizers/llama-tokenizer",
        help="Directory where the tokenizer files will be saved.",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional Hugging Face revision, branch, tag, or commit.",
    )
    parser.add_argument(
        "--use-fast",
        type=int,
        choices=(0, 1),
        default=1,
        help="Whether to load the fast tokenizer when available: 1=true, 0=false.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Pass trust_remote_code=True to AutoTokenizer.from_pretrained.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    local_dir = Path(args.local_dir).expanduser().resolve()
    local_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Download] repo_id: {args.repo_id}")
    print(f"[Download] local_dir: {local_dir}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.repo_id,
        revision=args.revision,
        use_fast=bool(args.use_fast),
        trust_remote_code=args.trust_remote_code,
    )
    tokenizer.save_pretrained(local_dir)

    local_tokenizer = AutoTokenizer.from_pretrained(
        local_dir,
        use_fast=bool(args.use_fast),
        local_files_only=True,
        trust_remote_code=args.trust_remote_code,
    )

    print("[OK] tokenizer saved and loaded from local files only.")
    print(f"[OK] vocab_size: {len(local_tokenizer)}")
    print(f"[OK] eos_token: {local_tokenizer.eos_token!r}, pad_token: {local_tokenizer.pad_token!r}")
    print(f"[Use] --tokenizer-name-or-path {local_dir}")


if __name__ == "__main__":
    main()
