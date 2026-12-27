"""PyTorch FedACT (Top-k) and FedACT-C (sign), with local-only controls."""

import math
from typing import Callable, Dict, Iterable, Optional, Tuple

import torch
from torch import nn
from torch.optim import Optimizer
from transformers.utils.versions import require_version


def topk_mask(update, grad, mask_ratio=0.5, alpha=2.0, gamma=0.1):
    """Amplify the top floor(mask_ratio * numel) scores within this tensor."""
    scores = (update * grad).flatten()
    indices = torch.topk(scores, int(mask_ratio * grad.numel())).indices
    mask = torch.full_like(scores, gamma)
    mask[indices] = alpha
    return mask.reshape_as(grad)


def _adam_direction(p, state, group):
    """Apply decoupled weight decay and update the FedAdamW moments."""
    grad = p.grad
    if "step" not in state:
        state["step"] = 0
    elif torch.is_tensor(state["step"]):
        state["step"] = int(state["step"].item())
    if "exp_avg" not in state:
        state["exp_avg"] = torch.zeros_like(grad)
        state["exp_avg_sq"] = torch.zeros_like(grad)

    m, v = state["exp_avg"], state["exp_avg_sq"]
    beta1, beta2 = group["betas"]
    state["step"] += 1
    step = float(state["step"])

    if group["weight_decay"] > 0.0:
        p.add_(p, alpha=-group["lr"] * group["weight_decay"])
    m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
    v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
    denom = v.sqrt().add_(group["eps"])

    # Both bias corrections use the step counter supplied by the server.
    size = group["lr"]
    if group["correct_bias"]:
        size = float(size * math.sqrt(1.0 - beta2**step) / (1.0 - beta1**step))
    return m / denom, size


class _ModulatedAdamW(Optimizer):
    def __init__(self, params, lr, betas, eps, weight_decay, correct_bias, **options):
        require_version("torch>=1.5.0")
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr} - should be >= 0.0")
        for beta in (betas[0], betas[1]):
            if not 0.0 <= beta < 1.0:
                raise ValueError(f"Invalid beta parameter: {beta} - should be in [0.0, 1.0)")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps} - should be >= 0.0")
        defaults = dict(
            lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, correct_bias=correct_bias, **options
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def _update(self, closure, corrections=None, names=None, corr_scale=1.0):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                direction, step_size = _adam_direction(p, self.state[p], group)

                if corrections is not None:
                    name = names.get(p)
                    if name is not None and name in corrections:
                        corr = corrections[name]
                        if corr.device != p.device:
                            corr = corr.to(p.device)
                    else:
                        corr = torch.zeros_like(p.data)
                    # Fold the dense server correction into the direction before scoring.
                    scale = 0.0 if step_size == 0 else corr_scale / step_size
                    direction = direction - scale * corr

                mask = self._mask(direction, p.grad, group)
                p.add_(direction * mask, alpha=-step_size)
        return loss

    def step(self, closure: Callable = None):
        return self._update(closure)


class FedACTLocal(_ModulatedAdamW):
    """Local Top-k control. The caller adds the server correction separately."""

    def __init__(
        self,
        params: Iterable[nn.parameter.Parameter],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        correct_bias: bool = True,
        mask_ratio=0.5,
        alpha=2.0,
        gamma=0.1,
    ):
        super().__init__(
            params,
            lr,
            betas,
            eps,
            weight_decay,
            correct_bias,
            mask_ratio=mask_ratio,
            alpha=alpha,
            gamma=gamma,
        )
        self.init_lr = lr

    @staticmethod
    def _mask(direction, grad, group):
        return topk_mask(direction, grad, group["mask_ratio"], group["alpha"], group["gamma"])


class FedACTCLocal(_ModulatedAdamW):
    """Local sign control. Zero scores receive the amplification factor."""

    def __init__(
        self,
        params: Iterable[nn.parameter.Parameter],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-6,
        weight_decay: float = 0.0,
        correct_bias: bool = True,
        alpha: float = 2.0,
        gamma: float = 0.1,
    ):
        super().__init__(
            params,
            lr,
            betas,
            eps,
            weight_decay,
            correct_bias,
            alpha=alpha,
            gamma=gamma,
        )

    @staticmethod
    def _mask(direction, grad, group):
        aligned = (direction * grad >= 0).float()
        return aligned * group["alpha"] + (1.0 - aligned) * group["gamma"]


class _GlobalStep:
    def step(
        self,
        closure: Callable = None,
        global_corr_dict: Optional[Dict[str, torch.Tensor]] = None,
        param_name_map: Optional[Dict[torch.nn.Parameter, str]] = None,
        corr_scale: float = 1.0,
    ):
        corrections = {} if global_corr_dict is None else global_corr_dict
        names = {} if param_name_map is None else param_name_map
        return self._update(closure, corrections, names, corr_scale)


class FedACT(_GlobalStep, FedACTLocal):
    """FedACT ranks coordinates by the corrected direction times the gradient."""


class FedACTC(_GlobalStep, FedACTCLocal):
    """FedACT-C amplifies coordinates whose corrected score is nonnegative."""
