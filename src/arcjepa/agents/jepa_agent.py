"""The JEPA world-model agent (PLAN §3): encode -> plan in latent space -> act, with a
novelty memory for exploration and reversible per-game test-time adaptation (LoRA).

Planner is selectable: ``"cem"`` (CEM-MPC) or ``"mcts"`` (latent MuZero-style search).
Adaptation persists across levels of the *same* game and resets when the game changes
(controls/dynamics are consistent within a game in ARC-AGI-3).
"""
from __future__ import annotations

import torch

from ..config import Config
from ..env.types import Action, Frame, Transition
from ..models.world_model import WorldModel
from ..planning.cem_mpc import CEMPlanner
from ..planning.mcts import MCTSPlanner
from ..planning.actor_critic import Actor, ACPlanner
from ..planning.intrinsic import NoveltyMemory, prediction_error_curiosity
from ..adaptation.ttt import inject_lora, reset_lora, adapt_to_game
from .base_agent import Agent


class JEPAAgent(Agent):
    def __init__(self, model: WorldModel, cfg: Config, device: torch.device,
                 planner: str = "cem", actor: Actor | None = None):
        self.cfg = cfg
        self.device = device
        # inject LoRA BEFORE moving to device so adapter params land on the right device
        if cfg.tta.enabled:
            inject_lora(model.dynamics, cfg.tta.lora_rank)
        self.model = model.to(device).eval()
        self.novelty = NoveltyMemory(cfg.encoder.dim, device=str(device))
        if planner == "ac":
            actor = (actor or Actor(cfg.encoder.dim, cfg.action)).to(device)
            self.planner = ACPlanner(self.model, actor, cfg.plan, cfg.action, self.novelty)
        else:
            self.planner = {"cem": CEMPlanner, "mcts": MCTSPlanner}[planner](
                self.model, cfg.plan, cfg.action, self.novelty)
        self._game_id: str | None = None
        self._game_transitions: list[Transition] = []
        self.curiosity_total: float = 0.0     # accumulated prediction-error curiosity (exploration signal)

    def reset(self, game_id: str | None = None) -> None:
        if game_id != self._game_id:                 # new game -> forget per-game state
            if self.cfg.tta.enabled:
                reset_lora(self.model.dynamics)
            self.novelty = NoveltyMemory(self.cfg.encoder.dim, device=str(self.device))
            self.planner.novelty = self.novelty
            if hasattr(self.planner, "goal"):
                self.planner.goal = None       # forget the per-game self-generated goal
            self._game_transitions = []
            self.curiosity_total = 0.0
            self._game_id = game_id

    def _grid_tensor(self, frame: Frame) -> torch.Tensor:
        return torch.as_tensor(frame.grid, dtype=torch.long, device=self.device).unsqueeze(0)

    @torch.no_grad()
    def act(self, frame: Frame) -> Action:
        return self.planner.plan(self._grid_tensor(frame), frame.available_actions or None)

    @torch.no_grad()
    def observe(self, transition: Transition) -> None:
        self._game_transitions.append(transition)
        nxt_pooled = self.model.encode_pooled_grid(self._grid_tensor(transition.next_frame))
        self.novelty.add(nxt_pooled)
        # self-generated goal: a level-completing frame is a known-good state to steer back toward
        if transition.reward > 0 and self.cfg.plan.goal_weight > 0 and hasattr(self.planner, "goal"):
            self.planner.goal = nxt_pooled[0]
        # prediction-error curiosity on the real transition (surprise -> exploration signal)
        if self.cfg.plan.curiosity_weight > 0:
            ax = transition.action.x if transition.action.x is not None else -1
            ay = transition.action.y if transition.action.y is not None else -1
            cur = prediction_error_curiosity(
                self.model, self._grid_tensor(transition.frame),
                self._grid_tensor(transition.next_frame),
                torch.tensor([transition.action.kind], device=self.device),
                torch.tensor([[ax, ay]], device=self.device))
            self.curiosity_total += self.cfg.plan.curiosity_weight * float(cur.mean())

    def adapt(self) -> dict:
        """Run per-game test-time adaptation on the experience gathered so far this game."""
        if not self.cfg.tta.enabled or not self._game_transitions:
            return {}
        return adapt_to_game(self.model, self._game_transitions, self.cfg.tta, self.device)
