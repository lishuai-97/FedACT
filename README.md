<div align="center">

# FedACT

### Federated Adaptive Coordinate Trust Modulation for Robust Transformer Training under Data Heterogeneity

[![Paper](https://img.shields.io/badge/AAAI%202027-Paper-red)](https://arxiv.org/abs/2607.03763)
[![Python](https://img.shields.io/badge/Python-3.8-yellow)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4.1-orange)](https://pytorch.org/)

</div>

---

## 🎬 Overview

In federated Transformer training, a server correction can improve a client's overall update while leaving some coordinates poorly aligned with its local gradient. We call this **coordinate trust mismatch**.

**FedACT** adjusts the step size of each coordinate according to this alignment. This repository provides PyTorch implementations of **FedACT** and **FedACT-C** for federated image classification and Llama pre-training, built on [FedAdamW](https://arxiv.org/abs/2510.27486).

## 📖 Method

For each parameter tensor, let $u$ be the globally corrected AdamW direction and $g$ the local gradient. Both methods compute a coordinate-wise trust score

```math
s = u \odot g
```

| Method | Coordinates selected for amplification |
| --- | --- |
| **FedACT** | The top 50% of scores within each tensor |
| **FedACT-C** | All coordinates with $s_j \geq 0$ |

The default scripts multiply selected coordinates by 2 and the rest by 0.5. See [optimizers/fedact.py](optimizers/fedact.py) for both implementations.

---

## 🚀 Quick Start

### Environment Setup

Install Python 3.8, PyTorch 2.4.1 and torchvision 0.19.1 with CUDA 12.4.

```bash
python3.8 -m venv .venv
source .venv/bin/activate

pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python tests/smoke_test.py --device cpu
```

### Image Classification

The default dataset is CIFAR-100. Both CIFAR datasets download automatically. For Tiny ImageNet, extract the dataset to `data/tiny-imagenet-200/`.

```bash
# ViT-Tiny
bash scripts/run_vit.sh FedACT

# Swin-Lite
DATASET=CIFAR10 DIRICHLET_ALPHA=0.1 bash scripts/run_swin.sh FedACT-C

# ResNet-18
DATASET=imagenet bash scripts/run_cnn.sh FedAdamW
```

### Llama Pre-training

Place the C4-en shards (`c4-train.*.json.gz` and `c4-validation.*.json.gz`) in `data/c4/en/`. The Llama tokenizer is included. The launcher defaults to four GPUs.

```bash
# Llama2-60M
bash scripts/run_llama.sh FedACT

# Llama2-130M
MODEL_NAME=llama_130M bash scripts/run_llama.sh FedACT-C

# Llama2-250M
MODEL_NAME=llama_250M bash scripts/run_llama.sh FedAdamW
```

### Baselines and Logs

All four launchers also support `FedAvg`, `FedProx`, `SCAFFOLD`, `LocalAdam`, `FedAdam`, `FedLADA`, `LocalAdamW` and `FedAdamW`.

Use `DRY_RUN=1` to inspect the full command. Each run saves its logs and TensorBoard events in a separate directory under `results/`.

---

## 📚 Citation

If you find this work useful, please cite our paper.

```bibtex
@misc{li2026fedact,
  title={FedACT: Federated Adaptive Coordinate Trust Modulation for Robust Transformer Training under Data Heterogeneity},
  author={Shuai Li and Qinglin Wang and Ping Luo and Jiahuan Wang and Hongyang Hu and Haotian Mo and Yigui Feng and Ziang Liu and Qisong Xiao and Tao Sun},
  year={2026},
  eprint={2607.03763},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2607.03763}
}
```

## 🙏 Acknowledgments

We thank the authors of [FedAdamW](https://github.com/junkangLiu0/FedAdamW) for releasing the code we adapted for this project.
