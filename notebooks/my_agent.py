"""MyAgent — the ARC-AGI-3-Agents adapter for our JEPA world-model policy.

This is copied into ``ARC-AGI-3-Agents/agents/templates/my_agent.py`` by the submission
notebook and run via ``main.py --agent myagent`` against the competition gateway. It is a thin
wrapper over ``arcjepa.submission.JepaArcPolicy`` (the trained world model + fast actor planner),
so the heavy logic stays version-controlled and unit-tested in the package.

Offline-safe: it auto-discovers the attached ``arcjepa`` source and the checkpoint dataset under
/kaggle/input. If the weights are missing it raises (no fake/untrained run).
"""
from __future__ import annotations

import os
import sys
import time
import traceback
from typing import Any

import numpy as np


def _find_under_input(*needles: str) -> str | None:
    """Find the first directory under /kaggle/input that contains all of ``needles``."""
    roots = ["/kaggle/input"]
    for root in roots:
        if not os.path.isdir(root):
            continue
        for dirpath, _dirs, files in os.walk(root):
            entries = set(files)
            if all(n in entries or os.path.isdir(os.path.join(dirpath, n)) for n in needles):
                return dirpath
    return None


# --- locate the arcjepa source (attached as a Kaggle dataset) + add to path ---
_src = os.environ.get("ARCJEPA_SRC")
if not _src:
    pkg = _find_under_input("arcjepa")          # a dir containing the arcjepa/ package
    _src = pkg if pkg else None
if _src and _src not in sys.path:
    sys.path.insert(0, _src)

from agents.agent import Agent  # noqa: E402  (provided by the ARC-AGI-3-Agents framework)
from arcengine import GameAction, GameState  # noqa: E402
from arcjepa.submission.policy import JepaArcPolicy  # noqa: E402


def _locate_checkpoints() -> tuple[str, str]:
    ckpt_dir = os.environ.get("ARCJEPA_CKPT_DIR") or _find_under_input("world_model.pt")
    if not ckpt_dir:
        raise FileNotFoundError(
            "Could not find world_model.pt under /kaggle/input — attach the trained-weights "
            "dataset (or set ARCJEPA_CKPT_DIR). Refusing to run an untrained model."
        )
    wm = os.path.join(ckpt_dir, "world_model.pt")
    ac = os.path.join(ckpt_dir, "actor_critic.pt")
    return wm, (ac if os.path.exists(ac) else None)


_WM, _AC = _locate_checkpoints()
# the fast amortized actor (~9 ms/action) keeps us well under the runtime budget
POLICY = JepaArcPolicy(_WM, _AC, planner="ac" if _AC else "cem")
_TIME_LIMIT_S = float(os.environ.get("ARCJEPA_TIME_LIMIT_S", 8 * 3600 - 600))


class MyAgent(Agent):
    """ARC-AGI-3 agent backed by the JEPA world model + actor planner."""

    MAX_ACTIONS = float("inf")    # rely on WIN / time budget, not a fixed action cap

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._t0 = time.time()
        self._gid = self.game_id
        self._prev = None        # (prev_grid, action_id, x, y, levels) for forming transitions
        POLICY.reset(self.game_id)

    def is_done(self, frames, latest_frame) -> bool:
        try:
            return latest_frame.state is GameState.WIN or (time.time() - self._t0) > _TIME_LIMIT_S
        except Exception:
            return True

    def choose_action(self, frames, latest_frame) -> GameAction:
        try:
            if self._gid != self.game_id:        # new game in the swarm -> reset per-game state
                POLICY.reset(self.game_id)
                self._gid = self.game_id
                self._prev = None
            grid = np.array(latest_frame.frame)
            # close the loop on the previous action: feed the real transition to the policy
            # (novelty / self-goal / TTA buffer) and let it run per-game TTA periodically.
            if self._prev is not None:
                pg, paid, px, py, plevels = self._prev
                reward = float(int(latest_frame.levels_completed) - plevels)
                done = latest_frame.state in (GameState.WIN, GameState.GAME_OVER)
                allow_adapt = (time.time() - self._t0) < (_TIME_LIMIT_S - 120)
                POLICY.observe(pg, paid, px, py, grid, reward, done, allow_adapt=allow_adapt)
            if latest_frame.state in (GameState.NOT_PLAYED, GameState.GAME_OVER):
                self._prev = None
                action = GameAction.RESET
                action.reasoning = "start / restart game"
                return action
            avail = getattr(latest_frame, "available_actions", None)
            aid, x, y = POLICY.act(grid, avail, int(latest_frame.levels_completed))
            self._prev = (grid, aid, x, y, int(latest_frame.levels_completed))
            action = GameAction.from_id(aid)
            if aid == 6 and x is not None:
                action.set_data({"x": int(x), "y": int(y)})
            action.reasoning = f"jepa:{action.name}"
            return action
        except Exception as e:        # robustness guard (keep the run alive), not a score fallback
            traceback.print_exc()
            avail = getattr(latest_frame, "available_actions", None) or [1]
            aid = int(avail[0].value if hasattr(avail[0], "value") else avail[0])
            act = GameAction.from_id(aid if aid != 0 else 1)
            act.reasoning = f"error-guard: {e}"
            return act
