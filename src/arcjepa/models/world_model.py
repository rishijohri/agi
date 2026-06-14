"""The full JEPA world model: encoder (+EMA target), JEPA predictor, action-conditioned
dynamics predictor, prediction heads, and an eval-only decoder.

This module ties the pieces together and exposes the methods training loops and planners
use: ``encode`` / ``target_encode`` / ``jepa_predict`` / ``imagine`` / ``head_outputs``.
"""
from __future__ import annotations

import copy
import torch
import torch.nn as nn

from ..config import Config
from .encoder import GridEncoder
from .predictor import JEPAPredictor, ActionConditionedPredictor
from .heads import PredictionHeads
from .decoder import GridDecoder


class WorldModel(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.encoder = GridEncoder(cfg.grid, cfg.encoder)
        N = self.encoder.num_patches
        enc_dim = cfg.encoder.dim

        # EMA target encoder (BYOL/JEPA-style anti-collapse). Updated by training/ema.py.
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        self.jepa_predictor = JEPAPredictor(enc_dim, N, cfg.predictor)
        self.dynamics = ActionConditionedPredictor(enc_dim, N, cfg.action, cfg.world_model)
        self.heads = PredictionHeads(enc_dim, cfg.action.num_action_types)
        self.decoder = GridDecoder(cfg.grid, enc_dim) if cfg.world_model.use_decoder else None

    # --- perception ---------------------------------------------------------
    def encode(self, grids: torch.Tensor, token_index: torch.Tensor | None = None) -> torch.Tensor:
        """[B,H,W] -> [B, K|N, enc_dim] (online encoder)."""
        return self.encoder(grids, token_index=token_index)

    @torch.no_grad()
    def target_encode(self, grids: torch.Tensor) -> torch.Tensor:
        """[B,H,W] -> [B, N, enc_dim] (EMA target encoder, no grad) — the JEPA prediction target."""
        return self.target_encoder(grids)

    def encode_seq(self, grids: torch.Tensor) -> torch.Tensor:
        """[B,T,H,W] -> [B,T,N,enc_dim]."""
        B, T, H, W = grids.shape
        z = self.encode(grids.reshape(B * T, H, W))
        return z.reshape(B, T, z.size(1), z.size(2))

    def pool(self, patch_latents: torch.Tensor) -> torch.Tensor:
        """Mean-pool patch tokens -> per-frame latent [..., enc_dim] for the heads."""
        return patch_latents.mean(dim=-2)

    def encode_pooled_grid(self, grid: torch.Tensor) -> torch.Tensor:
        """[B,H,W] -> pooled per-frame latent [B, enc_dim] (for novelty / kNN / probes)."""
        return self.pool(self.encode(grid))

    # --- JEPA self-supervised prediction ------------------------------------
    def jepa_predict(self, context_repr: torch.Tensor, context_index: torch.Tensor,
                     target_index: torch.Tensor) -> torch.Tensor:
        return self.jepa_predictor(context_repr, context_index, target_index)

    # --- dynamics / world model ---------------------------------------------
    def dynamics_predict(self, frame_latents: torch.Tensor, action_kind: torch.Tensor,
                         action_xy: torch.Tensor) -> torch.Tensor:
        """Teacher-forced next-latent predictions over a sequence (training).
        [B,T,N,enc] + actions -> [B,T,N,enc]."""
        return self.dynamics(frame_latents, action_kind, action_xy)

    def step_latent(self, latent: torch.Tensor, action_kind: torch.Tensor,
                    action_xy: torch.Tensor) -> torch.Tensor:
        """Single-step latent transition (Markov use for tree search).
        latent [B,N,enc], action_kind [B], action_xy [B,2] -> next latent [B,N,enc]."""
        return self.imagine(latent, action_kind.unsqueeze(1), action_xy.unsqueeze(1))[:, 0]

    def imagine(self, init_latent: torch.Tensor, action_kind: torch.Tensor,
                action_xy: torch.Tensor) -> torch.Tensor:
        """Autoregressive latent rollout for planning.
        init_latent [B,N,enc]; actions [B,H] / [B,H,2] -> predicted latents [B,H,N,enc]."""
        B, H = action_kind.shape
        latents = init_latent.unsqueeze(1)                 # [B,1,N,enc]
        preds = []
        for t in range(H):
            kinds = action_kind[:, : t + 1]
            xys = action_xy[:, : t + 1]
            out = self.dynamics(latents, kinds, xys)       # [B, t+1, N, enc]
            nxt = out[:, -1]                               # predicted latent at step t+1
            preds.append(nxt)
            latents = torch.cat([latents, nxt.unsqueeze(1)], dim=1)
            if latents.size(1) > self.cfg.world_model.max_context:
                latents = latents[:, -self.cfg.world_model.max_context :]
        return torch.stack(preds, dim=1)                   # [B,H,N,enc]

    # --- heads / decode -----------------------------------------------------
    def head_outputs(self, patch_latents: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.heads(self.pool(patch_latents))

    def decode(self, patch_latents: torch.Tensor) -> torch.Tensor:
        if self.decoder is None:
            raise RuntimeError("decoder disabled (cfg.world_model.use_decoder=False)")
        return self.decoder(patch_latents)
