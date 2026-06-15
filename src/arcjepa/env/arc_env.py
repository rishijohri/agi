"""Real ARC-AGI-3 environment, bound to the official ``arc_agi`` + ``arcengine`` SDK.

This is the ONLY place in the codebase that touches the SDK; everything else speaks the
SDK-agnostic ``Frame`` / ``Action`` types (env/types.py).

Verified against the competition wheels (``arc_agi`` 0.9.8 / ``arcengine`` 0.9.3, bundled in
the Kaggle dataset ``arc_agi_3_wheels``):

* Offline play uses ``arc_agi.Arcade(operation_mode=OFFLINE)`` which scans ``environment_files``
  for ``metadata.json`` and dynamically loads each game's ``ARCBaseGame`` subclass — **no
  network, no API key** (~2000 FPS). ``make(game_id)`` returns a ``LocalEnvironmentWrapper``
  that auto-resets; ``.observation_space`` is the current frame, ``.step(GameAction, data,
  reasoning)`` advances it. Both return ``FrameDataRaw``.
* ``FrameDataRaw.frame`` is a *stack* of 64x64 grids (colors 0-15); the latest is ``frame[-1]``.
* Actions are ``GameAction``: RESET(0), ACTION1..5, ACTION6 (click, ``set_data({"x","y"})``),
  ACTION7. ``available_actions`` arrives as raw ints. RESET starts / restarts a game.
* The official score is tracked on the ``Arcade`` scorecard as you step and computed by the
  SDK's ``EnvironmentScoreCalculator`` (RHAE^2 * 100, capped 115, level-weighted) — see
  metrics/official_score.py. We never fabricate a score.

There is **no synthetic fallback here**: if the SDK or the game files are missing, construction
raises. Offline development against fake data lives in ``MockArcEnv`` (test-only) and the
procedural generator (env/synthetic.py), both of which must be selected explicitly.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from ..config import ActionConfig, GridConfig
from .types import Action, Frame, GameState

# Default location of the public game files (downloaded from the Kaggle competition data).
# Override with the ARC_ENVIRONMENTS_DIR env var or the ``environments_dir`` argument.
DEFAULT_ENVIRONMENTS_DIR = "data/competition/environment_files"


@runtime_checkable
class Env(Protocol):
    def reset(self, game_id: str | None = None, level: int = 0) -> Frame: ...
    def step(self, action: Action) -> Frame: ...
    @property
    def available_games(self) -> list[str]: ...


# arcengine.GameState member name -> our SDK-agnostic GameState
_STATE_MAP = {
    "NOT_PLAYED": GameState.NOT_PLAYED, "NOT_FINISHED": GameState.NOT_FINISHED,
    "WIN": GameState.WIN, "GAME_OVER": GameState.GAME_OVER,
}


def _resolve_environments_dir(environments_dir: str | None) -> str:
    """Find the directory holding the per-game ``metadata.json`` files."""
    cand = environments_dir or os.environ.get("ARC_ENVIRONMENTS_DIR") or DEFAULT_ENVIRONMENTS_DIR
    p = Path(cand)
    if p.is_dir() and any(p.rglob("metadata.json")):
        return str(p)
    # Common Kaggle mount location for the competition data.
    for alt in (
        Path("/kaggle/input/competitions/arc-prize-2026-arc-agi-3/environment_files"),
        Path("/kaggle/input/arc-prize-2026-arc-agi-3/environment_files"),
        Path("environment_files"),
    ):
        if alt.is_dir() and any(alt.rglob("metadata.json")):
            return str(alt)
    raise FileNotFoundError(
        f"No ARC-AGI-3 game files found (looked under {cand!r}). Download the competition data "
        "(kaggle competitions download -c arc-prize-2026-arc-agi-3) or pass environments_dir / "
        "set ARC_ENVIRONMENTS_DIR. For dependency-free offline tests use MockArcEnv or the "
        "synthetic generator explicitly."
    )


class ArcEnv:
    """Real ARC-AGI-3 environment.

    A *game* is played as one continuous episode: RESET once, then act through the levels —
    ``levels_completed`` increments as each level is cleared and ``state`` becomes ``WIN`` only
    when the final level is done. ``reset(game_id)`` (re)loads a game and returns its first
    frame; the ``level`` argument is accepted for interface parity but ignored (the real engine
    can only RESET to the start, it cannot jump to an arbitrary level).
    """

    def __init__(
        self,
        grid: GridConfig,
        action: ActionConfig,
        environments_dir: str | None = None,
        operation_mode: str = "offline",
        api_key: str | None = None,
        game_ids: list[str] | None = None,
        scorecard_tags: list[str] | None = None,
        seed: int = 0,
    ) -> None:
        self.grid_cfg = grid
        self.action_cfg = action
        self.operation_mode = operation_mode
        self._seed = seed
        # internal action-kind layout (see env/types.py): 0..4 -> ACTION1..5,
        # action7_index -> ACTION7, click_index -> ACTION6(x,y)
        self._action7_index = action.num_simple_actions  # kind 5 (the old "undo" slot)
        self._click_index = action.num_simple_actions + int(action.has_undo)  # kind 6

        try:
            from arc_agi import Arcade, OperationMode
            from arcengine import GameAction  # noqa: F401  (validate the engine is importable)
        except ImportError as e:  # pragma: no cover - requires the SDK wheels
            raise ImportError(
                "The ARC-AGI-3 SDK is not installed. Install it from the competition wheels:\n"
                "  pip install --no-index --no-deps --find-links "
                "data/competition/arc_agi_3_wheels arcengine arc-agi\n"
                "(plus matplotlib+flask for arc_agi). See kaggle/README.md."
            ) from e

        mode = OperationMode(operation_mode.lower())
        kwargs: dict[str, Any] = {"operation_mode": mode}
        if mode == OperationMode.OFFLINE:
            kwargs["environments_dir"] = _resolve_environments_dir(environments_dir)
        else:
            kwargs["arc_api_key"] = api_key or os.environ.get("ARC_API_KEY", "")
            if environments_dir is not None:
                kwargs["environments_dir"] = environments_dir
        self._arcade = Arcade(**kwargs)

        scanned = sorted({e.game_id.split("-", 1)[0] for e in self._arcade.get_environments()})
        if not scanned and mode == OperationMode.OFFLINE:
            raise RuntimeError(
                "Arcade(OFFLINE) found 0 games — check the environment_files directory."
            )
        self._all_games = scanned
        self._game_ids = game_ids
        self._card_id = self._arcade.open_scorecard(tags=scorecard_tags or ["arcjepa"])
        self._wrapper = None
        self._game_id = ""

    # --- env protocol -------------------------------------------------------
    @property
    def available_games(self) -> list[str]:
        return list(self._game_ids) if self._game_ids is not None else list(self._all_games)

    def reset(self, game_id: str | None = None, level: int = 0) -> Frame:
        gid = game_id or self._game_id
        if not gid:
            raise ValueError("ArcEnv.reset requires a game_id (e.g. 'ls20').")
        self._game_id = gid
        wrapper = self._arcade.make(gid, seed=self._seed, scorecard_id=self._card_id)
        if wrapper is None:
            raise RuntimeError(
                f"Arcade.make({gid!r}) returned None — game not found in "
                f"{self.operation_mode} mode. Available: {self.available_games}"
            )
        self._wrapper = wrapper
        return self._to_frame(self._require_obs())

    def step(self, action: Action) -> Frame:
        if self._wrapper is None:
            raise RuntimeError("ArcEnv.step called before reset().")
        ga, data = self._to_game_action(action)
        raw = self._wrapper.step(ga, data=data, reasoning={})
        if raw is None:
            raise RuntimeError(f"Environment step returned None for action {action!r}.")
        return self._to_frame(raw)

    def send_reset(self) -> Frame:
        """Emit a RESET action (restart the game after GAME_OVER). Counts as one action."""
        if self._wrapper is None:
            raise RuntimeError("ArcEnv.send_reset called before reset().")
        from arcengine import GameAction
        raw = self._wrapper.step(GameAction.RESET, data={}, reasoning={})
        if raw is None:
            raise RuntimeError("RESET step returned None.")
        return self._to_frame(raw)

    # --- scoring ------------------------------------------------------------
    def close_scorecard(self):
        """Close and return the official ``EnvironmentScorecard`` (real competition scoring)."""
        return self._arcade.close_scorecard(self._card_id)

    def environment_info(self, game_id: str):
        """The ``EnvironmentInfo`` (incl. human ``baseline_actions``) for a game id."""
        base = game_id.split("-", 1)[0]
        for e in self._arcade.get_environments():
            if e.game_id.split("-", 1)[0] == base:
                return e
        return None

    # --- mapping (SDK <-> our types) ---------------------------------------
    def _to_game_action(self, action: Action):
        from arcengine import GameAction
        if action.is_click() and action.kind == self._click_index:
            return GameAction.ACTION6, {"x": int(action.x), "y": int(action.y)}
        if action.kind == self._action7_index and self.action_cfg.has_undo:
            return GameAction.ACTION7, {}
        if 0 <= action.kind < self.action_cfg.num_simple_actions:
            return GameAction.from_id(action.kind + 1), {}
        # Unknown kind -> fall back to the first simple action (should not happen).
        return GameAction.ACTION1, {}

    def _avail_to_kinds(self, avail) -> tuple[int, ...]:
        kinds: list[int] = []
        for a in avail or ():
            aid = a.value if hasattr(a, "value") else int(a)
            if aid == 6:
                kinds.append(self._click_index)
            elif aid == 7:
                kinds.append(self._action7_index)
            elif 1 <= aid <= 5:
                kinds.append(aid - 1)
            # aid == 0 (RESET) is not an agent action-kind; skip it.
        return tuple(kinds)

    def _require_obs(self):
        raw = self._wrapper.observation_space
        if raw is None:
            raise RuntimeError("Environment observation_space is None after reset.")
        return raw

    def _to_frame(self, raw) -> Frame:
        arr = np.asarray(raw.frame, dtype=np.int64)
        grid = arr[-1] if arr.ndim == 3 else arr
        # observations are already composited to 0..15, but clamp defensively for the tokenizer.
        np.clip(grid, 0, self.grid_cfg.num_colors - 1, out=grid)
        state_name = raw.state.name if hasattr(raw.state, "name") else str(raw.state)
        return Frame(
            grid=grid,
            state=_STATE_MAP.get(state_name.upper(), GameState.NOT_FINISHED),
            levels_completed=int(getattr(raw, "levels_completed", 0) or 0),
            win_levels=int(getattr(raw, "win_levels", 0) or 0),
            available_actions=self._avail_to_kinds(getattr(raw, "available_actions", ()) or ()),
            game_id=str(getattr(raw, "game_id", "") or self._game_id),
        )


class MockArcEnv:
    """Deterministic dependency-free toy game for unit tests ONLY (never a real run).

    Dynamics: an 'agent' cell moves on a grid; ACTION1..4 = up/down/left/right; reaching a
    fixed 'goal' wins the level. ACTION6 click teleports the agent to (x, y). Enough to exercise
    the full loop / world model / scoring plumbing without the SDK or any game files.
    """

    def __init__(self, grid: GridConfig | None = None, action: ActionConfig | None = None,
                 seed: int = 0):
        self.grid_cfg = grid or GridConfig()
        self.action_cfg = action or ActionConfig()
        self._rng = np.random.default_rng(seed)
        self._H = self.grid_cfg.height
        self._W = self.grid_cfg.width
        self._agent = (0, 0)
        self._goal = (self._H - 1, self._W - 1)
        self._levels = 0
        self._steps = 0
        self._game_id = "mock00"

    @property
    def available_games(self) -> list[str]:
        return ["mock00"]

    def _render(self, state: GameState = GameState.NOT_FINISHED) -> Frame:
        g = np.zeros((self._H, self._W), dtype=np.int64)
        g[self._goal] = 3
        g[self._agent] = 1
        return Frame(
            grid=g, state=state, levels_completed=self._levels, win_levels=3,
            available_actions=tuple(range(self.action_cfg.num_action_types)),
            game_id=self._game_id,
        )

    def reset(self, game_id: str | None = None, level: int = 0) -> Frame:
        self._agent = (int(self._rng.integers(self._H)), int(self._rng.integers(self._W)))
        self._steps = 0
        return self._render(GameState.NOT_PLAYED)

    def step(self, action: Action) -> Frame:
        self._steps += 1
        r, c = self._agent
        if action.is_click():
            r = int(np.clip(action.y, 0, self._H - 1))
            c = int(np.clip(action.x, 0, self._W - 1))
        elif action.kind == 0:  r = max(0, r - 1)
        elif action.kind == 1:  r = min(self._H - 1, r + 1)
        elif action.kind == 2:  c = max(0, c - 1)
        elif action.kind == 3:  c = min(self._W - 1, c + 1)
        self._agent = (r, c)
        if self._agent == self._goal:
            self._levels += 1
            state = GameState.WIN
        else:
            state = GameState.NOT_FINISHED
        return self._render(state)


def make_env(grid: GridConfig, action: ActionConfig, mock: bool = False,
             environments_dir: str | None = None, operation_mode: str = "offline",
             api_key: str | None = None, **kwargs) -> Env:
    """Build an environment. ``mock=True`` (tests only) returns the dependency-free toy env;
    otherwise a real ``ArcEnv`` bound to the SDK. There is no silent fallback between them."""
    if mock:
        return MockArcEnv(grid, action)
    return ArcEnv(grid, action, environments_dir=environments_dir,
                  operation_mode=operation_mode, api_key=api_key, **kwargs)
