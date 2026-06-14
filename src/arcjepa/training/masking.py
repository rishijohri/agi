"""Masking strategies for JEPA pretraining.

- I-JEPA spatial multi-block: several small target blocks + one large context block, with
  target patches removed from the context (forces non-trivial prediction).
- V-JEPA tube mask: the same spatial mask applied across all frames of a clip.

Masks are sampled once per batch (shared across the batch, like I-JEPA's mask collator) so
context size K and target size M are fixed -> easy batching.
"""
from __future__ import annotations

import math
import random
import torch

from ..config import MaskingConfig


def _sample_block(gh: int, gw: int, scale: tuple[float, float],
                  aspect: tuple[float, float]) -> set[int]:
    area = random.uniform(*scale) * gh * gw
    r = random.uniform(*aspect)                       # aspect = h/w
    h = max(1, min(gh, int(round(math.sqrt(area * r)))))
    w = max(1, min(gw, int(round(math.sqrt(area / r)))))
    top = random.randint(0, gh - h)
    left = random.randint(0, gw - w)
    return {(top + i) * gw + (left + j) for i in range(h) for j in range(w)}


def make_jepa_masks(gh: int, gw: int, cfg: MaskingConfig, batch_size: int,
                    device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (context_index [B,K], target_index [B,M]) of patch indices.

    Retries until context is non-empty after removing target overlap.
    """
    for _ in range(50):
        targets: set[int] = set()
        for _ in range(cfg.num_target_blocks):
            targets |= _sample_block(gh, gw, cfg.target_scale, cfg.target_aspect)
        context = _sample_block(gh, gw, cfg.context_scale, (1.0, 1.0))  # unit aspect (I-JEPA)
        context -= targets                            # remove overlap (I-JEPA)
        if context and targets:
            break
    else:
        raise RuntimeError("failed to sample valid JEPA masks; check MaskingConfig scales")

    ctx = torch.tensor(sorted(context), dtype=torch.long, device=device)
    tgt = torch.tensor(sorted(targets), dtype=torch.long, device=device)
    return ctx.unsqueeze(0).expand(batch_size, -1), tgt.unsqueeze(0).expand(batch_size, -1)


def make_tube_mask(num_patches: int, ratio: float, batch_size: int,
                   device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """V-JEPA tube mask: keep ``(1-ratio)`` of patch positions as context, the rest as
    targets — identical across all frames of the clip. Returns (context_index, target_index)."""
    keep = max(1, int(round((1.0 - ratio) * num_patches)))
    perm = torch.randperm(num_patches, device=device)
    ctx, tgt = perm[:keep].sort().values, perm[keep:].sort().values
    return ctx.unsqueeze(0).expand(batch_size, -1), tgt.unsqueeze(0).expand(batch_size, -1)
