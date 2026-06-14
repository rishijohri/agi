"""Adapter around the ARC-AGI-3 SDK + a dependency-free MockArcEnv for offline dev.

The rest of the codebase talks only to the ``Env`` protocol below, so swapping the real
SDK in is a one-file change. Verify SDK class/method names against
github.com/arcprize/ARC-AGI-3-Agents before wiring ``ArcEnv`` (PLAN §10).
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable
import numpy as np

from ..config import ActionConfig, GridConfig
from .types import Action, Frame, GameState


@runtime_checkable
class Env(Protocol):
    def reset(self, game_id: str | None = None, level: int = 0) -> Frame: ...
    def step(self, action: Action) -> Frame: ...
    @property
    def available_games(self) -> list[str]: ...


_STATE_MAP = {
    "NOT_PLAYED": GameState.NOT_PLAYED, "NOT_FINISHED": GameState.NOT_FINISHED,
    "WIN": GameState.WIN, "GAME_OVER": GameState.GAME_OVER,
}


class _ArcSDKClient:
    """Adapts the official ``arc-agi`` SDK to the small client interface ArcEnv needs.

    ⚠️ Confirm the exact SDK symbols against github.com/arcprize/ARC-AGI-3-Agents before the
    competition (PLAN §10). Construction is the only part that needs the package + network;
    the FrameData<->Frame mapping lives in ArcEnv and is unit-tested with a fake client.
    """

    def __init__(self, api_key: str | None = None):
        import os
        try:
            import arc_agi  # type: ignore
        except ImportError as e:  # pragma: no cover - requires the SDK
            raise ImportError(
                "arc-agi SDK not installed. `pip install arc-agi`, set ARC_API_KEY, or pass "
                "a custom client= to ArcEnv (see MockArcEnv / tests for the interface)."
            ) from e
        self._arcade = arc_agi.Arcade(api_key=api_key or os.environ.get("ARC_API_KEY"))
        self._game = None

    def available_games(self) -> list[str]:  # pragma: no cover - requires the SDK
        return list(self._arcade.list_games())

    def reset(self, game_id: str | None = None) -> dict:  # pragma: no cover
        self._game = self._arcade.make(game_id)
        return _as_dict(self._game.reset())

    def step(self, action_name: str, data: dict | None) -> dict:  # pragma: no cover
        return _as_dict(self._game.action(action_name, data))


def _as_dict(frame_data) -> dict:
    """Coerce an SDK FrameData object (or dict) into a plain dict."""
    if isinstance(frame_data, dict):
        return frame_data
    if hasattr(frame_data, "__dict__"):
        return dict(frame_data.__dict__)
    return dict(frame_data)  # last resort (mapping-like)


class ArcEnv:
    """Real ARC-AGI-3 environment via the SDK (or any injected ``client``).

    The ``client`` only needs three methods: ``reset(game_id) -> FrameData(dict)``,
    ``step(action_name, data) -> FrameData(dict)``, and ``available_games() -> list[str]``.
    Defaults to the live ``arc-agi`` SDK; inject a fake for offline tests.
    """

    def __init__(self, grid: GridConfig, action: ActionConfig, client=None,
                 api_key: str | None = None, game_ids: list[str] | None = None):
        self.grid_cfg = grid
        self.action_cfg = action
        self._client = client if client is not None else _ArcSDKClient(api_key)
        self._game_ids = game_ids
        self._game_id = ""
        self._undo_index = action.num_simple_actions
        self._click_index = action.num_simple_actions + int(action.has_undo)

    @property
    def available_games(self) -> list[str]:
        return self._game_ids if self._game_ids is not None else self._client.available_games()

    def reset(self, game_id: str | None = None, level: int = 0) -> Frame:
        self._game_id = game_id or self._game_id
        return self._to_frame(self._client.reset(game_id))

    def step(self, action: Action) -> Frame:
        name, data = self._action_payload(action)
        return self._to_frame(self._client.step(name, data))

    # --- mapping (unit-tested) ---------------------------------------------
    def _action_payload(self, action: Action) -> tuple[str, dict | None]:
        a = self.action_cfg
        if a.has_click and action.kind == self._click_index and action.is_click():
            return "ACTION6", {"x": int(action.x), "y": int(action.y)}
        if a.has_undo and action.kind == self._undo_index:
            return "ACTION7", None
        if action.kind < a.num_simple_actions:
            return f"ACTION{action.kind + 1}", None
        return "ACTION1", None

    def _avail_to_kinds(self, avail) -> tuple[int, ...]:
        kinds: list[int] = []
        for x in avail or ():
            if isinstance(x, str):
                u = x.upper()
                if u == "ACTION6":
                    kinds.append(self._click_index)
                elif u == "ACTION7":
                    kinds.append(self._undo_index)
                elif u.startswith("ACTION"):
                    kinds.append(int(u[len("ACTION"):]) - 1)
            else:
                kinds.append(int(x))
        return tuple(kinds)

    def _to_frame(self, fd: dict) -> Frame:
        raw = fd.get("frame", fd.get("grid"))
        grid = np.asarray(raw, dtype=np.int64)
        if grid.ndim == 3:           # a stack of frames -> use the latest
            grid = grid[-1]
        state = _STATE_MAP.get(str(fd.get("state", "")).upper(), GameState.NOT_FINISHED)
        return Frame(
            grid=grid, state=state,
            levels_completed=int(fd.get("levels_completed", fd.get("score", 0))),
            win_levels=int(fd.get("win_levels", fd.get("win_score", 0))),
            available_actions=self._avail_to_kinds(fd.get("available_actions", ())),
            game_id=str(fd.get("game_id", self._game_id)),
        )


class MockArcEnv:
    """A deterministic toy grid-game for end-to-end testing without the SDK or network.

    Dynamics: a single 'agent' cell moves on a grid; ACTION1..4 = up/down/left/right,
    reaching a fixed 'goal' cell wins the level. ACTION6 click teleports the agent to (x,y).
    Enough to exercise the full loop, the world model, and the RHAE metric end-to-end.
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
        g[self._goal] = 3            # goal color
        g[self._agent] = 1           # agent color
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
        elif action.kind == 0:  r = max(0, r - 1)          # up
        elif action.kind == 1:  r = min(self._H - 1, r + 1)  # down
        elif action.kind == 2:  c = max(0, c - 1)          # left
        elif action.kind == 3:  c = min(self._W - 1, c + 1)  # right
        # kind == 4 (ACTION5) / undo: no-op in the mock
        self._agent = (r, c)
        if self._agent == self._goal:
            self._levels += 1
            state = GameState.WIN
        else:
            state = GameState.NOT_FINISHED
        return self._render(state)


def make_env(grid: GridConfig, action: ActionConfig, mock: bool = True,
             api_key: str | None = None) -> Env:
    return MockArcEnv(grid, action) if mock else ArcEnv(grid, action, api_key=api_key)
