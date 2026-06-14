"""Turn a discrete 64x64x16-color grid into a sequence of patch tokens.

Unlike natural-image ViTs (continuous RGB), ARC grids are categorical: we embed each
cell's color index, then patchify. Fine patch sizes preserve small/single-cell objects
(important for ARC) at the cost of more tokens.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..config import GridConfig
from .transformer import sincos_2d_pos_embed


class GridTokenizer(nn.Module):
    def __init__(self, grid: GridConfig, dim: int):
        super().__init__()
        self.cfg = grid
        self.dim = dim
        p = grid.patch_size
        self.grid_h = grid.height // p
        self.grid_w = grid.width // p
        self.num_patches = self.grid_h * self.grid_w

        # per-cell color embedding (+1 row for pad), then a linear over the flattened patch
        self.color_embed = nn.Embedding(grid.vocab_size, dim, padding_idx=grid.pad_index)
        self.patch_proj = nn.Linear(dim * p * p, dim)

        pos = sincos_2d_pos_embed(dim, self.grid_h, self.grid_w)
        self.register_buffer("pos_embed", pos.unsqueeze(0), persistent=False)  # [1, N, dim]
        self.state_token = nn.Parameter(torch.zeros(1, 1, dim))  # summary token for heads
        nn.init.normal_(self.state_token, std=0.02)

    def forward(self, grid: torch.Tensor, add_state_token: bool = False) -> torch.Tensor:
        """grid: int64 [B, H, W] -> tokens [B, N(+1), dim]."""
        B, H, W = grid.shape
        p = self.cfg.patch_size
        emb = self.color_embed(grid)                       # [B, H, W, dim]
        # fold into patches: [B, gh, gw, p, p, dim] -> [B, gh*gw, p*p*dim]
        emb = emb.reshape(B, self.grid_h, p, self.grid_w, p, self.dim)
        emb = emb.permute(0, 1, 3, 2, 4, 5).reshape(B, self.num_patches, p * p * self.dim)
        tokens = self.patch_proj(emb) + self.pos_embed     # [B, N, dim]
        if add_state_token:
            st = self.state_token.expand(B, -1, -1)
            tokens = torch.cat([st, tokens], dim=1)        # [B, N+1, dim]
        return tokens
