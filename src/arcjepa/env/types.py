"""Core data types for the ARC-AGI-3 interaction loop.

Kept SDK-agnostic so the rest of the codebase never imports the SDK directly — the
``ArcEnv`` adapter (arc_env.py) is the only place that touches it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
import numpy as np


class GameState(IntEnum):
    """Frame state enum. Verify exact members against the SDK (PLAN §1.1)."""
    NOT_PLAYED = 0
    NOT_FINISHED = 1   # in progress
    WIN = 2
    GAME_OVER = 3


@dataclass(frozen=True)
class Action:
    """A single emitted game action.

    ``kind`` indexes into the action-type table (see ActionConfig.num_action_types):
    0..4 = ACTION1..5, then optional undo, then optional click. ``x``/``y`` are only
    meaningful for the click action (ACTION6), in [0, 63].
    """
    kind: int
    x: int | None = None
    y: int | None = None

    def is_click(self) -> bool:
        return self.x is not None and self.y is not None


@dataclass
class Frame:
    """An observation: a 64x64 grid of color indices [0, 15], plus progress signals."""
    grid: np.ndarray                       # int array [H, W], values in [0, num_colors)
    state: GameState = GameState.NOT_FINISHED
    levels_completed: int = 0
    win_levels: int = 0
    available_actions: tuple[int, ...] = ()
    game_id: str = ""

    def __post_init__(self) -> None:
        if self.grid.dtype != np.int64:
            self.grid = self.grid.astype(np.int64)


@dataclass
class Transition:
    """One (s, a, r, s', done) tuple plus bookkeeping for the world model + RHAE metric."""
    frame: Frame
    action: Action
    next_frame: Frame
    reward: float                          # e.g. Δlevels_completed (+ shaping)
    done: bool
    changed: bool = False                  # did the frame change? (action-effect signal)
    game_id: str = ""
    level: int = 0


@dataclass
class EpisodeResult:
    """Summary of one game/level run — feeds the RHAE + sample-efficiency metrics."""
    game_id: str
    level: int
    solved: bool
    actions_used: int
    transitions: list[Transition] = field(default_factory=list)


@dataclass
class GameResult:
    """Summary of one full *game* played continuously (real ARC-AGI-3 semantics: RESET once,
    then play through the levels). ``level_action_marks`` records (levels_completed, cumulative
    actions) at each level transition — exactly what the official scorer needs per level."""
    game_id: str
    won: bool
    actions_used: int
    levels_completed: int
    resets: int = 0
    level_action_marks: list[tuple[int, int]] = field(default_factory=list)
    transitions: list[Transition] = field(default_factory=list)

    def level_actions(self) -> list[int]:
        """Actions spent on each *completed* level, derived from the transition marks."""
        out: list[int] = []
        prev = 0
        for _lvl, cum in self.level_action_marks:
            out.append(cum - prev)
            prev = cum
        return out
