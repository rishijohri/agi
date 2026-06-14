"""Prediction heads on top of a (pooled) latent state.

- reward: predicts Δlevels_completed (+ shaping). Two-hot / symlog optional later (DreamerV3).
- value: bootstrapped return estimate (for planning + actor-critic).
- termination: P(GAME_OVER or WIN) — episode end.
- action_effect: given a state + action, will the frame change? (cheap exploration prior).
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _mlp(in_dim: int, hidden: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, out_dim))


class PredictionHeads(nn.Module):
    def __init__(self, dim: int, num_action_types: int, hidden: int | None = None):
        super().__init__()
        hidden = hidden or dim
        self.reward = _mlp(dim, hidden, 1)
        self.value = _mlp(dim, hidden, 1)
        self.termination = _mlp(dim, hidden, 1)            # logit
        self.action_effect = _mlp(dim, hidden, num_action_types)  # logit per action type
        self.policy = _mlp(dim, hidden, num_action_types)  # prior over action types (MCTS prior)

    def forward(self, latent: torch.Tensor) -> dict[str, torch.Tensor]:
        """latent [..., dim] (pooled per frame) -> dict of head outputs."""
        return {
            "reward": self.reward(latent).squeeze(-1),
            "value": self.value(latent).squeeze(-1),
            "termination_logit": self.termination(latent).squeeze(-1),
            "action_effect_logit": self.action_effect(latent),
            "policy_logits": self.policy(latent),
        }
