"""Hybrid Muon/AdamW optimizer (aligned with ETH Zurich RSL's official AME-2 implementation)."""
from __future__ import annotations

import math
from collections.abc import Iterable

import torch
from torch import Tensor
from torch.optim.optimizer import Optimizer

_EPS = 1e-7
_NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)


def _zeropower_via_newtonschulz(update: Tensor, ns_steps: int) -> Tensor:
    """Quintic Newton-Schulz orthogonalization (bfloat16 on CUDA, float32 on CPU)."""
    a, b, c = _NS_COEFFICIENTS
    ortho = update.bfloat16() if update.is_cuda else update.float()
    transposed = update.size(0) > update.size(1)
    if transposed:
        ortho = ortho.T
    ortho = ortho / ortho.norm().clamp(min=_EPS)
    for _ in range(ns_steps):
        gram = ortho @ ortho.T
        gram_update = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        ortho = torch.addmm(ortho, gram_update, ortho, beta=a)
    if transposed:
        ortho = ortho.T
    return ortho


class Muon(Optimizer):
    """Hybrid Muon (ndim >= 2 weight matrices) + AdamW (ndim < 2 vectors/scalars) optimizer.

    Uses RMS-matched scaling ``0.2 * lr * sqrt(max(rows, cols))`` so a single Adam-scale
    learning rate drives both parameter groups transparently under adaptive KL scheduling.
    """

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        adamw_betas: tuple[float, float] = (0.9, 0.999),
        adamw_eps: float = 1e-8,
    ) -> None:
        params = list(params)
        if any(isinstance(p, dict) for p in params):
            raise TypeError("Muon expects a flat iterable of tensors; param-group dicts are not supported.")
        muon_params = [p for p in params if p.ndim >= 2]
        adamw_params = [p for p in params if p.ndim < 2]
        defaults = {
            "lr": lr,
            "weight_decay": weight_decay,
            "momentum": momentum,
            "nesterov": nesterov,
            "ns_steps": ns_steps,
            "adamw_betas": adamw_betas,
            "adamw_eps": adamw_eps,
        }
        param_groups = []
        if muon_params:
            param_groups.append({"params": muon_params, "use_muon": True})
        if adamw_params:
            param_groups.append({"params": adamw_params, "use_muon": False})
        if not param_groups:
            raise ValueError("Muon got an empty parameter list.")
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            if group["use_muon"]:
                self._muon_step(group)
            else:
                self._adamw_step(group)
        return loss

    def _muon_step(self, group: dict) -> None:
        lr = group["lr"]
        weight_decay = group["weight_decay"]
        momentum = group["momentum"]
        for p in group["params"]:
            if p.grad is None:
                continue
            grad = p.grad.reshape(p.grad.size(0), -1) if p.grad.ndim > 2 else p.grad
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(grad)
            buf = state["momentum_buffer"]
            buf.lerp_(grad, 1.0 - momentum)
            update = grad.lerp(buf, momentum) if group["nesterov"] else buf
            update = _zeropower_via_newtonschulz(update, group["ns_steps"])
            adjusted_lr = 0.2 * lr * math.sqrt(max(update.size(0), update.size(1)))
            if weight_decay != 0.0:
                p.mul_(1.0 - lr * weight_decay)
            p.add_(update.reshape(p.shape).to(dtype=p.dtype), alpha=-adjusted_lr)

    def _adamw_step(self, group: dict) -> None:
        lr = group["lr"]
        weight_decay = group["weight_decay"]
        beta1, beta2 = group["adamw_betas"]
        eps = group["adamw_eps"]
        for p in group["params"]:
            if p.grad is None:
                continue
            grad = p.grad
            state = self.state[p]
            if "exp_avg" not in state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
            state["step"] += 1
            exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
            exp_avg.lerp_(grad, 1.0 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
            bias_correction1 = 1.0 - beta1 ** state["step"]
            bias_correction2 = 1.0 - beta2 ** state["step"]
            denom = (exp_avg_sq / bias_correction2).sqrt_().add_(eps)
            if weight_decay != 0.0:
                p.mul_(1.0 - lr * weight_decay)
            p.addcdiv_(exp_avg, denom, value=-lr / bias_correction1)
