"""Build the original per-task client optimizers using the scheduled local LR."""

from torch.optim import SGD, Adam, AdamW

LLM_ADAMW_BETAS = (0.9, 0.99)
LLM_ADAMW_EPS = 1e-8
LLM_ADAMW_WEIGHT_DECAY = 0.01
LLM_FEDLADA_WEIGHT_DECAY = 0.0


def vision_optimizer(method, params, lr, args):
    if method in {"FedAvg", "FedAdam", "SCAFFOLD", "FedProx"}:
        return SGD(params, lr=lr, weight_decay=0.001)
    if method == "LocalAdam":
        return Adam(params, lr=lr, weight_decay=args.weight_decay)
    if method == "FedLADA":
        return Adam(params, lr=lr, weight_decay=0.001)
    if method == "LocalAdamW":
        return AdamW(params, lr=lr, betas=(args.beta1, args.beta2), eps=1e-8, weight_decay=0.01)
    if method == "FedAdamW":
        return AdamW(params, lr=lr, betas=(args.beta1, args.beta2), eps=args.eps, weight_decay=args.weight_decay)
    raise ValueError(f"Unsupported vision baseline: {method}")


def llama_adamw(params, lr):
    return AdamW(params, lr=lr, betas=LLM_ADAMW_BETAS, eps=LLM_ADAMW_EPS, weight_decay=LLM_ADAMW_WEIGHT_DECAY)


def llama_adam(params, lr):
    """Fresh client Adam with the same hyperparameters as local Llama AdamW."""
    return Adam(params, lr=lr, betas=LLM_ADAMW_BETAS, eps=LLM_ADAMW_EPS, weight_decay=LLM_ADAMW_WEIGHT_DECAY)


def llama_fedlada(params, lr):
    return Adam(
        params, lr=lr, betas=LLM_ADAMW_BETAS, eps=LLM_ADAMW_EPS, weight_decay=LLM_FEDLADA_WEIGHT_DECAY
    )


def llama_sgd(params, lr):
    return SGD(params, lr=lr, momentum=0.0, weight_decay=0.01, nesterov=False)
