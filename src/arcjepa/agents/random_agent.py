"""Random baseline (PLAN Phase 0) — establishes the score floor and validates the loop/RHAE."""
from __future__ import annotations

import numpy as np

from ..config import ActionConfig
from ..env.types import Action, Frame
from .base_agent import Agent


class RandomAgent(Agent):
    def __init__(self, action: ActionConfig, seed: int = 0):
        self.action_cfg = action
        self.rng = np.random.default_rng(seed)
        self.click_index = (action.num_simple_actions + int(action.has_undo)
                            if action.has_click else -1)

    def act(self, frame: Frame) -> Action:
        kinds = list(frame.available_actions) or list(range(self.action_cfg.num_action_types))
        kind = int(self.rng.choice(kinds))
        if kind == self.click_index:
            return Action(kind=kind,
                          x=int(self.rng.integers(self.action_cfg.coord_range)),
                          y=int(self.rng.integers(self.action_cfg.coord_range)))
        return Action(kind=kind)
