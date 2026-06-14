"""Frame-change heuristic baseline (PLAN Phase 0).

Inspired by the top ARC-AGI-3 preview agent (StochasticGoose): prefer actions that *change*
the frame. Tracks an empirical estimate of P(change | action_kind) and samples toward
effective actions, with epsilon exploration. A strong, model-free floor to beat.
"""
from __future__ import annotations

import numpy as np

from ..config import ActionConfig
from ..env.types import Action, Frame, Transition
from .base_agent import Agent


class FrameChangeAgent(Agent):
    def __init__(self, action: ActionConfig, epsilon: float = 0.2, seed: int = 0):
        self.action_cfg = action
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)
        self.click_index = (action.num_simple_actions + int(action.has_undo)
                            if action.has_click else -1)
        A = action.num_action_types
        self._changes = np.ones(A)   # Beta(1,1) priors -> optimistic
        self._tries = np.ones(A) * 2

    def reset(self, game_id: str | None = None) -> None:
        A = self.action_cfg.num_action_types
        self._changes = np.ones(A)
        self._tries = np.ones(A) * 2

    def act(self, frame: Frame) -> Action:
        p_change = self._changes / self._tries
        if self.rng.random() < self.epsilon:
            kind = int(self.rng.integers(self.action_cfg.num_action_types))
        else:
            kind = int(np.argmax(p_change + self.rng.normal(0, 0.05, p_change.shape)))
        if kind == self.click_index:
            return Action(kind=kind,
                          x=int(self.rng.integers(self.action_cfg.coord_range)),
                          y=int(self.rng.integers(self.action_cfg.coord_range)))
        return Action(kind=kind)

    def observe(self, transition: Transition) -> None:
        k = transition.action.kind
        self._tries[k] += 1
        if transition.changed:
            self._changes[k] += 1
