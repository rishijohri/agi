"""Predictors.

- ``JEPAPredictor``: narrow transformer that predicts target patch representations from
  context patch representations + learnable mask tokens at target positions (I-/V-JEPA).
- ``ActionEmbedding`` + ``ActionConditionedPredictor``: the world-model dynamics — a
  block-causal transformer that predicts the next frame's latent given current latent +
  action (V-JEPA 2-AC style).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..config import ActionConfig, PredictorConfig, WorldModelConfig
from .transformer import Transformer


class JEPAPredictor(nn.Module):
    """Predict target-block reps from context reps. Operates in a *narrow* predictor dim."""

    def __init__(self, enc_dim: int, num_patches: int, cfg: PredictorConfig):
        super().__init__()
        self.num_patches = num_patches
        self.in_proj = nn.Linear(enc_dim, cfg.dim)
        self.out_proj = nn.Linear(cfg.dim, enc_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, cfg.dim))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, cfg.dim))
        self.transformer = Transformer(cfg.dim, cfg.depth, cfg.heads, cfg.mlp_ratio, cfg.dropout)
        nn.init.normal_(self.pos_embed, std=0.02)
        nn.init.normal_(self.mask_token, std=0.02)

    def forward(self, context_repr: torch.Tensor, context_index: torch.Tensor,
                target_index: torch.Tensor) -> torch.Tensor:
        """context_repr [B,K,enc_dim], context_index [B,K], target_index [B,M]
        -> predicted target reps [B, M, enc_dim]."""
        B, K, _ = context_repr.shape
        M = target_index.size(1)
        ctx = self.in_proj(context_repr)
        ctx = ctx + self._gather_pos(context_index, B)
        masks = self.mask_token.expand(B, M, -1) + self._gather_pos(target_index, B)
        x = torch.cat([ctx, masks], dim=1)
        x = self.transformer(x)
        pred = x[:, K:]                          # the target slots
        return self.out_proj(pred)

    def _gather_pos(self, index: torch.Tensor, B: int) -> torch.Tensor:
        pos = self.pos_embed.expand(B, -1, -1)   # [B, N, dim]
        return torch.gather(pos, 1, index.unsqueeze(-1).expand(-1, -1, pos.size(-1)))


class ActionEmbedding(nn.Module):
    """Embed a (kind, x, y) action into a single token of width ``dim``."""

    def __init__(self, action: ActionConfig, dim: int):
        super().__init__()
        self.kind_embed = nn.Embedding(action.num_action_types, dim)
        self.x_embed = nn.Embedding(action.coord_range, dim // 2)
        self.y_embed = nn.Embedding(action.coord_range, dim // 2)
        self.coord_gate = nn.Parameter(torch.zeros(1))  # learned blend of coord info

    def forward(self, kind: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
        """kind [B,T] int64; xy [B,T,2] int64 (-1 if not a click) -> [B, T, dim]."""
        tok = self.kind_embed(kind)
        is_click = (xy[..., 0] >= 0).float().unsqueeze(-1)
        xy_clamped = xy.clamp(min=0)
        coord = torch.cat([self.x_embed(xy_clamped[..., 0]),
                           self.y_embed(xy_clamped[..., 1])], dim=-1)
        return tok + torch.tanh(self.coord_gate) * is_click * coord


class ActionConditionedPredictor(nn.Module):
    """Block-causal latent dynamics: given frame latents + actions over T steps, predict the
    next-frame latent at each step. Tokens at step t attend to all tokens at steps <= t.
    """

    def __init__(self, enc_dim: int, num_patches: int, action: ActionConfig,
                 cfg: WorldModelConfig):
        super().__init__()
        self.enc_dim = enc_dim
        self.N = num_patches
        self.tokens_per_step = num_patches + 1  # frame patches + 1 action token
        self.in_proj = nn.Linear(enc_dim, cfg.dim)
        self.out_proj = nn.Linear(cfg.dim, enc_dim)
        self.action_embed = ActionEmbedding(action, cfg.dim)
        self.patch_pos = nn.Parameter(torch.zeros(1, num_patches, cfg.dim))
        self.step_pos = nn.Parameter(torch.zeros(1, cfg.max_context, cfg.dim))
        self.transformer = Transformer(cfg.dim, cfg.depth, cfg.heads, cfg.mlp_ratio, cfg.dropout)
        nn.init.normal_(self.patch_pos, std=0.02)
        nn.init.normal_(self.step_pos, std=0.02)

    def _block_causal_mask(self, T: int, device: torch.device) -> torch.Tensor:
        """[T*tps, T*tps] additive mask; step t sees steps <= t (block-causal)."""
        tps = self.tokens_per_step
        steps = torch.arange(T, device=device).repeat_interleave(tps)
        allowed = steps[None, :] <= steps[:, None]      # [L, L] bool
        mask = torch.zeros(T * tps, T * tps, device=device)
        mask.masked_fill_(~allowed, float("-inf"))
        return mask

    def forward(self, frame_latents: torch.Tensor, action_kind: torch.Tensor,
                action_xy: torch.Tensor) -> torch.Tensor:
        """frame_latents [B,T,N,enc_dim], action_kind [B,T], action_xy [B,T,2]
        -> predicted next-frame latents [B, T, N, enc_dim]."""
        B, T, N, _ = frame_latents.shape
        x = self.in_proj(frame_latents) + self.patch_pos[:, None]      # [B,T,N,dim]
        x = x + self.step_pos[:, :T, None, :]
        act = self.action_embed(action_kind, action_xy).unsqueeze(2)   # [B,T,1,dim]
        x = torch.cat([x, act], dim=2)                                 # [B,T,N+1,dim]
        x = x.reshape(B, T * self.tokens_per_step, -1)
        x = self.transformer(x, attn_mask=self._block_causal_mask(T, x.device))
        x = x.reshape(B, T, self.tokens_per_step, -1)[:, :, :N]        # drop action slot
        return self.out_proj(x)
