"""``JepaArcPolicy`` — the decision core used by the Kaggle submission agent.

It owns the trained world model + planner (default the fast amortized actor, ~9 ms/action so it
fits the offline runtime budget; CEM/MCTS are far too slow at ~16 s/action) and translates the
official ``arcengine`` action ids <-> our internal action kinds. It is deliberately decoupled
from the ``agents.agent.Agent`` base class (only available inside the Kaggle kernel) so it can be
unit-tested locally against real game frames. The notebook's thin ``MyAgent(Agent)`` just wires
this into ``choose_action`` / ``is_done``.

No fallback to an untrained model: construction requires a real world-model checkpoint (and an
actor checkpoint for the ``ac`` planner), mirroring scripts/eval_real.py.
"""
from __future__ import annotations

import os

import numpy as np
import torch

from ..config import Config
from ..env.types import Action, Frame, GameState
from ..models.world_model import WorldModel
from ..agents import JEPAAgent
from ..utils import get_device

# RESET is action id 0 and is issued by the agent loop, not chosen by the policy.
RESET_ID = 0


class JepaArcPolicy:
    def __init__(self, world_model_path: str, actor_path: str | None = None,
                 planner: str = "ac", device: str = "auto"):
        if not os.path.exists(world_model_path):
            raise FileNotFoundError(
                f"world-model checkpoint not found: {world_model_path}. The submission needs the "
                "trained weights (attach the checkpoint Kaggle dataset). Refusing to run untrained."
            )
        state = torch.load(world_model_path, map_location="cpu")
        self.cfg: Config = Config.from_dict(state["config"])
        model = WorldModel(self.cfg)
        model.load_state_dict(state["model"], strict=False)
        self.device = get_device(self.cfg.device if device == "auto" else device)

        actor = None
        if planner == "ac":
            if not actor_path or not os.path.exists(actor_path):
                raise FileNotFoundError(
                    f"planner='ac' needs an actor checkpoint, got {actor_path!r}. Train stage 'ac'."
                )
            from ..planning.actor_critic import Actor
            actor = Actor(self.cfg.encoder.dim, self.cfg.action)
            actor.load_state_dict(torch.load(actor_path, map_location="cpu")["model"])
            actor = actor.to(self.device)

        self.agent = JEPAAgent(model, self.cfg, self.device, planner=planner, actor=actor)
        a = self.cfg.action
        self._click_index = a.num_simple_actions + int(a.has_undo)   # internal kind for ACTION6
        self._action7_index = a.num_simple_actions                   # internal kind for ACTION7
        self._num_colors = self.cfg.grid.num_colors
        self.adapt_every = int(self.cfg.tta.adapt_every) if self.cfg.tta.enabled else 0
        self._steps = 0

    def reset(self, game_id: str) -> None:
        self.agent.reset(game_id)
        self._steps = 0

    # --- id <-> kind mapping (mirrors env/arc_env.py) -----------------------
    def _ids_to_kinds(self, available_ids) -> tuple[int, ...]:
        kinds = []
        for a in available_ids or ():
            aid = int(a.value) if hasattr(a, "value") else int(a)
            if aid == 6:
                kinds.append(self._click_index)
            elif aid == 7:
                kinds.append(self._action7_index)
            elif 1 <= aid <= 5:
                kinds.append(aid - 1)
        return tuple(kinds)

    def _kind_to_id(self, action: Action) -> tuple[int, int | None, int | None]:
        if action.is_click() and action.kind == self._click_index:
            return 6, int(action.x), int(action.y)
        if action.kind == self._action7_index:
            return 7, None, None
        return int(action.kind) + 1, None, None      # kinds 0..4 -> ACTION1..5

    def _id_to_kind(self, action_id: int) -> int:
        if action_id == 6:
            return self._click_index
        if action_id == 7:
            return self._action7_index
        return int(action_id) - 1                     # ACTION1..5 -> kinds 0..4

    # --- decision -----------------------------------------------------------
    def act(self, grid: np.ndarray, available_ids, levels_completed: int = 0,
            state: str = "NOT_FINISHED") -> tuple[int, int | None, int | None]:
        """Map a real frame to the next (action_id, x, y). ``grid`` is the latest 64x64 frame."""
        g = np.asarray(grid, dtype=np.int64)
        if g.ndim == 3:
            g = g[-1]
        np.clip(g, 0, self._num_colors - 1, out=g)
        kinds = self._ids_to_kinds(available_ids)
        frame = Frame(grid=g, state=GameState.NOT_FINISHED, levels_completed=levels_completed,
                      available_actions=kinds)
        action = self.agent.act(frame)
        return self._kind_to_id(action)

    def observe(self, prev_grid, action_id: int, x, y, next_grid, reward: float,
                done: bool, allow_adapt: bool = True) -> None:
        """Feed the real transition into the inner agent (novelty / self-goal / TTA buffer) and run
        per-game LoRA test-time adaptation every ``tta.adapt_every`` actions — the generalization
        mechanism (TTT, Akyürek 2025). This is what makes the submission *adaptive*, not act-only."""
        from ..env.types import Frame, Action, Transition, GameState
        pg = np.asarray(prev_grid, dtype=np.int64)
        ng = np.asarray(next_grid, dtype=np.int64)
        if pg.ndim == 3:
            pg = pg[-1]
        if ng.ndim == 3:
            ng = ng[-1]
        np.clip(pg, 0, self._num_colors - 1, out=pg)
        np.clip(ng, 0, self._num_colors - 1, out=ng)
        kind = self._id_to_kind(action_id)
        act = Action(kind=kind, x=int(x), y=int(y)) if action_id == 6 and x is not None \
            else Action(kind=kind)
        tr = Transition(
            frame=Frame(grid=pg), action=act,
            next_frame=Frame(grid=ng, state=GameState.WIN if done else GameState.NOT_FINISHED),
            reward=float(reward), done=bool(done), changed=not np.array_equal(pg, ng))
        self.agent.observe(tr)
        self._steps += 1
        if allow_adapt and self.adapt_every > 0 and self._steps % self.adapt_every == 0:
            self.agent.adapt()
