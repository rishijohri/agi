"""Intrinsic motivation for exploration (PLAN §3.4).

Before any extrinsic reward is observed, the agent must explore to build its world model.
Three complementary drives:
- novelty (count/distance over a memory of visited latents),
- model disagreement (MC-dropout variance of the dynamics prediction),
- prediction-error curiosity (used post-hoc on real transitions to reward surprising states).

These return per-state/per-rollout scalar bonuses the planner adds to value.
"""
from __future__ import annotations

import torch


class NoveltyMemory:
    """Distance-based novelty over pooled latents. Novelty = distance to nearest memory."""

    def __init__(self, dim: int, capacity: int = 50_000, device: str = "cpu"):
        self.capacity = capacity
        self._mem = torch.empty(0, dim, device=device)

    @torch.no_grad()
    def add(self, pooled_latents: torch.Tensor) -> None:
        self._mem = torch.cat([self._mem, pooled_latents.detach().to(self._mem.device)], dim=0)
        if self._mem.size(0) > self.capacity:
            self._mem = self._mem[-self.capacity :]

    @torch.no_grad()
    def novelty(self, pooled_latents: torch.Tensor) -> torch.Tensor:
        """[B, dim] -> [B] nearest-neighbour distance (higher = more novel)."""
        if self._mem.size(0) == 0:
            return torch.ones(pooled_latents.size(0), device=pooled_latents.device)
        d = torch.cdist(pooled_latents, self._mem.to(pooled_latents.device))  # [B, M]
        return d.min(dim=1).values


@torch.no_grad()
def disagreement_bonus(model, frame_latents: torch.Tensor, action_kind: torch.Tensor,
                       action_xy: torch.Tensor, num_samples: int = 5) -> torch.Tensor:
    """MC-dropout variance of next-latent prediction (epistemic uncertainty -> explore).
    frame_latents [B,T,N,enc] -> [B] bonus. Requires dropout>0 in the dynamics predictor.
    """
    was_training = model.dynamics.training
    model.dynamics.train()  # enable dropout
    preds = torch.stack([
        model.dynamics_predict(frame_latents, action_kind, action_xy)
        for _ in range(num_samples)
    ], dim=0)  # [S,B,T,N,enc]
    model.dynamics.train(was_training)
    return preds.var(dim=0).mean(dim=(1, 2, 3))  # [B]


@torch.no_grad()
def prediction_error_curiosity(model, grid: torch.Tensor, next_grid: torch.Tensor,
                               action_kind: torch.Tensor, action_xy: torch.Tensor) -> torch.Tensor:
    """Curiosity bonus on a REAL transition: ||pred_next - target_next||.  Grids [B,H,W]."""
    z = model.encode(grid).unsqueeze(1)                         # [B,1,N,enc]
    pred = model.dynamics_predict(z, action_kind.unsqueeze(1), action_xy.unsqueeze(1))[:, 0]
    tgt = model.target_encode(next_grid)
    return (pred - tgt).abs().mean(dim=(1, 2))                  # [B]
