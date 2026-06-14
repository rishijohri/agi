"""Eval-only decoder: latent patch tokens -> per-cell color logits.

Per PLAN §2, this is used for diagnostics (per-cell / whole-grid exact-match) and
interpretability. Detach the latent before feeding it here during world-model training so
the decoder does NOT shape the representation (preserve the JEPA latent-prediction objective).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..config import GridConfig


class GridDecoder(nn.Module):
    def __init__(self, grid: GridConfig, enc_dim: int):
        super().__init__()
        self.cfg = grid
        p = grid.patch_size
        self.grid_h = grid.height // p
        self.grid_w = grid.width // p
        self.p = p
        self.proj = nn.Sequential(
            nn.LayerNorm(enc_dim), nn.Linear(enc_dim, enc_dim), nn.GELU(),
            nn.Linear(enc_dim, p * p * grid.num_colors),
        )

    def forward(self, patch_latents: torch.Tensor) -> torch.Tensor:
        """patch_latents [B, N, enc_dim] -> color logits [B, H, W, num_colors]."""
        B = patch_latents.size(0)
        p, C = self.p, self.cfg.num_colors
        x = self.proj(patch_latents)                                  # [B, N, p*p*C]
        x = x.reshape(B, self.grid_h, self.grid_w, p, p, C)
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(B, self.grid_h * p, self.grid_w * p, C)
        return x  # [B, H, W, num_colors]
