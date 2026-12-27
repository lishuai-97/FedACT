#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${project_dir}"

if (( $# > 1 )); then
    echo "Expected a single algorithm name" >&2
    exit 2
fi
alg="${1:-FedACT}"
model="${MODEL_NAME:-llama_60M}"
tokenizer_dir="${TOKENIZER_DIR:-./model_weight/tokenizers/llama-tokenizer}"

case "$model" in
    llama_60M)  rounds=101; batch_size=64; accumulation=1 ;;
    llama_130M) rounds=201; batch_size=64; accumulation=1 ;;
    llama_250M) rounds=401; batch_size=32; accumulation=2 ;;
    *) echo "Unsupported model: $model" >&2; exit 2 ;;
esac

case "$alg" in
    FedLADA) lr=3e-3 ;;
    FedAvg|FedProx|SCAFFOLD|LocalAdam|FedAdam|LocalAdamW|FedAdamW|FedACT|FedACT-C) lr=3e-4 ;;
    *) echo "Unsupported algorithm: $alg" >&2; exit 2 ;;
esac

cmd=(
    "${PYTHON_BIN:-python3}" main_fedact_llama.py
    --alg "$alg"
    --model "$model"
    --dataset C4
    --rounds "$rounds"
    --num-clients 20
    --selection 0.2
    --local-steps 50
    --batch-size "$batch_size"
    --gradient-accumulation-steps "$accumulation"
    --seq-len 1024
    --lr "$lr"
    --lr-decay 2
    --gamma 0.5
    --scale-up 2.0
    --scale-down 0.5
    --gpus "${GPU_IDS:-0,1,2,3}"
    --gpus-per-worker "${GPUS_PER_WORKER:-1}"
    --tokenizer-name-or-path "$tokenizer_dir"
    --c4-train-glob "${C4_TRAIN_GLOB:-./data/c4/en/c4-train.*.json.gz}"
    --c4-val-glob "${C4_VAL_GLOB:-./data/c4/en/c4-validation.*.json.gz}"
    --ray-tmpdir "${RAY_TMPDIR:-${TMPDIR:-/tmp}/fedact_ray}"
    --results-dir "${RESULTS_DIR:-./results}"
)

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    printf '%q ' "${cmd[@]}"
    printf '\n'
    exit 0
fi

if [[ ! -f "${tokenizer_dir}/tokenizer.json" && ! -f "${tokenizer_dir}/tokenizer.model" ]]; then
    echo "Tokenizer not found in ${tokenizer_dir}" >&2
    echo "Run scripts/download_tokenizer.py or set TOKENIZER_DIR." >&2
    exit 1
fi

exec "${cmd[@]}"
