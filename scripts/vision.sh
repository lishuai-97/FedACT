#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${project_dir}"

model="$1"
shift
case "$model" in
    resnet18|deit_tiny|swin_tiny_lite) ;;
    *) echo "Unsupported model: $model" >&2; exit 2 ;;
esac

if (( $# > 1 )); then
    echo "Expected a single algorithm name" >&2
    exit 2
fi
alg="${1:-FedACT}"
dataset="${DATASET:-CIFAR100}"
case "$dataset" in
    CIFAR10|CIFAR100|imagenet) ;;
    *) echo "Unsupported dataset: $dataset" >&2; exit 2 ;;
esac

case "$alg" in
    FedAvg|SCAFFOLD|FedProx|FedAdam)
        lr=1e-1
        weight_decay=0.001
        ;;
    LocalAdam|FedLADA)
        lr=3e-4
        weight_decay=0.001
        ;;
    LocalAdamW|FedAdamW|FedACT|FedACT-C)
        lr=3e-4
        weight_decay=0.01
        ;;
    *) echo "Unsupported algorithm: $alg" >&2; exit 2 ;;
esac

cmd=(
    "${PYTHON_BIN:-python3}" main_fedact_vision.py
    --alg "$alg"
    --model "$model"
    --dataset "$dataset"
    --dirichlet-alpha "${DIRICHLET_ALPHA:-0.6}"
    --rounds "${ROUNDS:-301}"
    --num-clients "${NUM_CLIENTS:-100}"
    --selection 0.1
    --local-epochs 5
    --local-steps "${LOCAL_STEPS:-50}"
    --batch-size "${BATCH_SIZE:-50}"
    --lr "$lr"
    --weight-decay "$weight_decay"
    --gamma "${GAMMA:-0.5}"
    --scale-up 2.0
    --scale-down 0.5
    --gpus "${GPU_IDS:-0}"
    --gpus-per-worker "${GPUS_PER_WORKER:-0.1}"
    --eval-every "${EVAL_EVERY:-10}"
    --results-dir "${RESULTS_DIR:-./results}"
)
if [[ "$model" != resnet18 && ( "$alg" == FedACT || "$alg" == FedACT-C ) ]]; then
    cmd+=(--scale-lr)
fi

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    printf '%q ' "${cmd[@]}"
    printf '\n'
    exit 0
fi

exec "${cmd[@]}"
