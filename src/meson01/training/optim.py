"""Optimizer + learning-rate schedule (openpi defaults: AdamW b=(0.9, 0.95), wd=1e-10, warmup + cosine)."""

from __future__ import annotations

import math

import torch
from torch import nn


def make_optimizer(
    model: nn.Module,
    lr: float = 2.5e-5,
    weight_decay: float = 1e-10,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
) -> torch.optim.AdamW:
    """AdamW over all trainable params. Norm weights / biases / 1-D params get no weight decay."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim < 2 else decay).append(p)
    groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    groups = [g for g in groups if g["params"]]
    kwargs = {}
    if any(p.is_cuda for g in groups for p in g["params"]):
        kwargs["fused"] = True
    return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps, **kwargs)


def warmup_cosine_factor(step: int, warmup_steps: int, decay_steps: int, end_ratio: float = 0.1) -> float:
    """Multiplier of the peak LR at ``step``: linear warmup (from 1/(warmup+1)) then cosine to ``end_ratio``.

    Mirrors openpi's ``CosineDecaySchedule`` (peak 2.5e-5 → 2.5e-6, i.e. end_ratio 0.1).
    """
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / (warmup_steps + 1)
    span = max(1, decay_steps - warmup_steps)
    progress = min(1.0, (step - warmup_steps) / span)
    return end_ratio + (1.0 - end_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def make_scheduler(
    optimizer: torch.optim.Optimizer, warmup_steps: int, decay_steps: int, end_ratio: float = 0.1
) -> torch.optim.lr_scheduler.LambdaLR:
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: warmup_cosine_factor(s, warmup_steps, decay_steps, end_ratio)
    )
