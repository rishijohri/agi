"""EMA target-encoder updates (the primary JEPA anti-collapse mechanism)."""
from __future__ import annotations

import torch
import torch.nn as nn


@torch.no_grad()
def update_ema(online: nn.Module, target: nn.Module, momentum: float) -> None:
    """target = momentum * target + (1 - momentum) * online, for params and buffers."""
    for po, pt in zip(online.parameters(), target.parameters()):
        pt.mul_(momentum).add_(po.detach(), alpha=1.0 - momentum)
    for bo, bt in zip(online.buffers(), target.buffers()):
        bt.copy_(bo)


def ema_momentum(step: int, total_steps: int, base: float, final: float) -> float:
    """Linear schedule base -> final over training (I-JEPA 0.996->1.0, V-JEPA 0.998->1.0)."""
    if total_steps <= 0:
        return base
    frac = min(1.0, step / total_steps)
    return base + (final - base) * frac
