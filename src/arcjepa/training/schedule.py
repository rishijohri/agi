"""Learning-rate schedule: linear warmup then cosine decay (V-JEPA 2 style).

Addresses the iteration-01 finding that training used a flat LR after warmup.
"""
from __future__ import annotations

import math


def lr_at(step: int, base: float, warmup: int, total: int, min_ratio: float = 0.1) -> float:
    """Linear warmup to ``base`` over ``warmup`` steps, then cosine-decay to
    ``base * min_ratio`` by ``total`` steps."""
    if warmup > 0 and step < warmup:
        return base * (step + 1) / warmup
    if total <= warmup:
        return base
    progress = min(1.0, max(0.0, (step - warmup) / max(1, total - warmup)))
    return base * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def apply_lr(optimizer, lr: float) -> None:
    for g in optimizer.param_groups:
        g["lr"] = lr


def wd_at(step: int, base: float, final: float, total: int) -> float:
    """Cosine weight-decay schedule base -> final over ``total`` steps (I-JEPA uses 0.04 -> 0.4).
    If ``final`` <= 0 the decay is disabled and ``base`` is returned (constant wd)."""
    if final <= 0.0 or total <= 0:
        return base
    progress = min(1.0, max(0.0, step / total))
    return final + (base - final) * 0.5 * (1.0 + math.cos(math.pi * progress))


def apply_wd(optimizer, wd: float) -> None:
    for g in optimizer.param_groups:
        g["weight_decay"] = wd
