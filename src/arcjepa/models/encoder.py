"""ViT encoder over grid tokens. Used as both the online encoder and (via EMA) the target.

For JEPA, the context encoder sees a *subset* of patches (masking happens upstream in the
training loop by selecting token indices); for downstream/eval we encode the full grid.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..config import EncoderConfig, GridConfig
from .grid_tokenizer import GridTokenizer
from .transformer import Transformer


class GridEncoder(nn.Module):
    def __init__(self, grid: GridConfig, cfg: EncoderConfig):
        super().__init__()
        self.tokenizer = GridTokenizer(grid, cfg.dim)
        self.transformer = Transformer(cfg.dim, cfg.depth, cfg.heads, cfg.mlp_ratio, cfg.dropout)
        self.dim = cfg.dim
        self.num_patches = self.tokenizer.num_patches

    def forward(self, grid: torch.Tensor, token_index: torch.Tensor | None = None,
                add_state_token: bool = False) -> torch.Tensor:
        """grid [B,H,W] -> patch embeddings [B, N(+1), dim].

        ``token_index`` (optional, [B, K]) selects a subset of patch tokens (JEPA context
        masking) *before* the transformer.
        """
        tokens = self.tokenizer(grid, add_state_token=add_state_token)
        if token_index is not None:
            offset = 1 if add_state_token else 0
            idx = token_index + offset
            if add_state_token:
                st = tokens[:, :1]
                gathered = torch.gather(
                    tokens, 1, idx.unsqueeze(-1).expand(-1, -1, tokens.size(-1)))
                tokens = torch.cat([st, gathered], dim=1)
            else:
                tokens = torch.gather(
                    tokens, 1, idx.unsqueeze(-1).expand(-1, -1, tokens.size(-1)))
        return self.transformer(tokens)

    @torch.no_grad()
    def encode_pooled(self, grid: torch.Tensor) -> torch.Tensor:
        """Mean-pooled embedding [B, dim] — convenient for kNN / probes / novelty hashing."""
        return self.forward(grid).mean(dim=1)
