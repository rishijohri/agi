"""Procedural ARC-AGI-3-like game generator (PLAN Phase 1).

The uncapped-pretraining data engine for the JEPA bet. Generates a diverse distribution of
turn-based grid games with **known dynamics**, so we can (a) collect unlimited trajectories
for JEPA + world-model training, (b) train and measure generalization via held-out game
families, and (c) get **oracle action counts** that serve as synthetic "human baselines" for
RHAE offline (no real human data needed).

Design choices that mirror real ARC-AGI-3:
- **No control hints**: each game instance applies a random permutation of ACTION1..5 -> the
  semantic moves (up/down/left/right/interact), so a model can't memorize "ACTION1 = up".
- **No goal told**: the win condition is implicit in the dynamics; the agent must infer it.
- **Difficulty levels**: ``level`` scales grid size / object count.
- **64x64 / 16-color frames**: a small logical grid is block-rendered to the full frame.

Families: nav, collect, push (sokoban-lite), keydoor, gravity (env-driven dynamics),
toggle (uses ACTION6 clicks). ``gravity`` is held out as the OOD family by default.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
import copy
import zlib

import numpy as np

from ..config import ActionConfig, GridConfig
from .types import Action, Frame, GameState

# --- palette (indices into the 16-color space) ------------------------------
BG, AGENT, ITEM, GOAL, BOX, WALL, KEY, DOOR, HAZARD, ON, OFF, CURSOR = (
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)

# --- semantic actions (the 5 simple actions map to a permutation of these) ---
SEMANTICS = ("up", "down", "left", "right", "interact")
MOVES = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}

NUM_LEVELS = 8


# ===========================================================================
# rendering + geometry
# ===========================================================================
def layout(L: int, size: int = 64) -> tuple[int, int]:
    scale = max(1, size // L)
    off = (size - L * scale) // 2
    return scale, off


def blit(logical: np.ndarray, size: int = 64) -> np.ndarray:
    """Block-upsample a square logical grid into a ``size``x``size`` frame, centered."""
    L = logical.shape[0]
    scale, off = layout(L, size)
    out = np.zeros((size, size), dtype=np.int64)
    big = np.kron(logical, np.ones((scale, scale), dtype=np.int64))
    out[off:off + L * scale, off:off + L * scale] = big
    return out


def click_to_cell(x: int, y: int, L: int, size: int = 64) -> tuple[int, int] | None:
    scale, off = layout(L, size)
    c, r = (x - off) // scale, (y - off) // scale
    return (int(r), int(c)) if 0 <= r < L and 0 <= c < L else None


def cell_to_click(r: int, c: int, L: int, size: int = 64) -> tuple[int, int]:
    """Pixel center of a logical cell (for an oracle that clicks)."""
    scale, off = layout(L, size)
    return off + c * scale + scale // 2, off + r * scale + scale // 2  # (x, y)


# ===========================================================================
# search helpers (oracles)
# ===========================================================================
def _bfs(walls: set, start: tuple, goal: tuple, L: int) -> int | None:
    q = deque([(start, 0)])
    seen = {start}
    while q:
        (r, c), d = q.popleft()
        if (r, c) == goal:
            return d
        for dr, dc in MOVES.values():
            nr, nc = r + dr, c + dc
            if 0 <= nr < L and 0 <= nc < L and (nr, nc) not in walls and (nr, nc) not in seen:
                seen.add((nr, nc))
                q.append(((nr, nc), d + 1))
    return None


def _push_solve(L: int, walls: set, agent: tuple, box: tuple, target: tuple) -> int | None:
    start = (agent, box)
    q = deque([(start, 0)])
    seen = {start}
    while q:
        (ag, bx), d = q.popleft()
        if bx == target:
            return d
        for dr, dc in MOVES.values():
            nr, nc = ag[0] + dr, ag[1] + dc
            if not (0 <= nr < L and 0 <= nc < L) or (nr, nc) in walls:
                continue
            if (nr, nc) == bx:
                br, bc = bx[0] + dr, bx[1] + dc
                if not (0 <= br < L and 0 <= bc < L) or (br, bc) in walls:
                    continue
                ns = ((nr, nc), (br, bc))
            else:
                ns = ((nr, nc), bx)
            if ns not in seen:
                seen.add(ns)
                q.append((ns, d + 1))
    return None


def _sample_distinct(rng: np.random.Generator, pool: list, k: int) -> list:
    idx = rng.permutation(len(pool))[:k]
    return [pool[i] for i in idx]


# ===========================================================================
# game families
# ===========================================================================
class GameFamily(ABC):
    name = "base"
    uses_click = False

    def __init__(self) -> None:
        self.state: dict = {}
        self._undo: list[dict] = []

    @abstractmethod
    def setup(self, level: int, rng: np.random.Generator) -> None: ...

    @abstractmethod
    def step_semantic(self, semantic: str | None, click: tuple[int, int] | None) -> None: ...

    @abstractmethod
    def solved(self) -> bool: ...

    def failed(self) -> bool:
        return bool(self.state.get("failed", False))

    @abstractmethod
    def _logical(self) -> np.ndarray: ...

    def render(self, size: int = 64) -> np.ndarray:
        return blit(self._logical(), size)

    def optimal_length(self) -> int | None:
        return self.state.get("optimal")

    # generic undo via state snapshots (powers ACTION7 for every family)
    def snapshot(self) -> None:
        self._undo.append(copy.deepcopy(self.state))

    def undo(self) -> None:
        if self._undo:
            self.state = self._undo.pop()


def _move(pos: tuple, semantic: str, L: int, blocked: set) -> tuple:
    dr, dc = MOVES[semantic]
    nr, nc = pos[0] + dr, pos[1] + dc
    if 0 <= nr < L and 0 <= nc < L and (nr, nc) not in blocked:
        return (nr, nc)
    return pos


class NavGoal(GameFamily):
    name = "nav"

    def setup(self, level, rng):
        L = 6 + level
        d = min(0.22, 0.03 * level)
        for _ in range(200):
            walls = {(r, c) for r in range(L) for c in range(L) if rng.random() < d}
            free = [(r, c) for r in range(L) for c in range(L) if (r, c) not in walls]
            if len(free) < 2:
                continue
            a, g = _sample_distinct(rng, free, 2)
            dist = _bfs(walls, a, g, L)
            if dist:
                self.state = dict(L=L, walls=walls, agent=a, goal=g, optimal=dist)
                return
        self.state = dict(L=L, walls=set(), agent=(0, 0), goal=(0, L - 1), optimal=L - 1)

    def step_semantic(self, semantic, click):
        if semantic in MOVES:
            self.state["agent"] = _move(self.state["agent"], semantic, self.state["L"],
                                        self.state["walls"])

    def solved(self):
        return self.state["agent"] == self.state["goal"]

    def _logical(self):
        L = self.state["L"]
        g = np.zeros((L, L), dtype=np.int64)
        for (r, c) in self.state["walls"]:
            g[r, c] = WALL
        g[self.state["goal"]] = GOAL
        g[self.state["agent"]] = AGENT
        return g


class Collect(GameFamily):
    name = "collect"

    def setup(self, level, rng):
        L = 7 + level
        k = 2 + level
        cells = [(r, c) for r in range(L) for c in range(L)]
        picks = _sample_distinct(rng, cells, k + 1)
        agent, items = picks[0], set(picks[1:])
        # greedy nearest-neighbour tour length (Manhattan, no walls) = oracle baseline
        pos, total, rem = agent, 0, list(items)
        while rem:
            d, i = min((abs(pos[0] - it[0]) + abs(pos[1] - it[1]), j) for j, it in enumerate(rem))
            total += d
            pos = rem.pop(i)
        self.state = dict(L=L, agent=agent, items=items, optimal=total)

    def step_semantic(self, semantic, click):
        if semantic in MOVES:
            self.state["agent"] = _move(self.state["agent"], semantic, self.state["L"], set())
            self.state["items"].discard(self.state["agent"])

    def solved(self):
        return len(self.state["items"]) == 0

    def _logical(self):
        L = self.state["L"]
        g = np.zeros((L, L), dtype=np.int64)
        for (r, c) in self.state["items"]:
            g[r, c] = ITEM
        g[self.state["agent"]] = AGENT
        return g


class Push(GameFamily):
    name = "push"

    def setup(self, level, rng):
        L = 5 + level // 2
        for _ in range(300):
            walls = {(r, c) for r in range(L) for c in range(L) if rng.random() < 0.05}
            free = [(r, c) for r in range(L) for c in range(L) if (r, c) not in walls]
            if len(free) < 3:
                continue
            agent, box, target = _sample_distinct(rng, free, 3)
            dist = _push_solve(L, walls, agent, box, target)
            if dist:
                self.state = dict(L=L, walls=walls, agent=agent, box=box, target=target,
                                  optimal=dist)
                return
        self.state = dict(L=L, walls=set(), agent=(0, 0), box=(0, 1), target=(0, 2),
                          optimal=2)

    def step_semantic(self, semantic, click):
        if semantic not in MOVES:
            return
        dr, dc = MOVES[semantic]
        ag, bx = self.state["agent"], self.state["box"]
        walls, L = self.state["walls"], self.state["L"]
        nr, nc = ag[0] + dr, ag[1] + dc
        if not (0 <= nr < L and 0 <= nc < L) or (nr, nc) in walls:
            return
        if (nr, nc) == bx:
            br, bc = bx[0] + dr, bx[1] + dc
            if not (0 <= br < L and 0 <= bc < L) or (br, bc) in walls:
                return
            self.state["box"] = (br, bc)
        self.state["agent"] = (nr, nc)

    def solved(self):
        return self.state["box"] == self.state["target"]

    def _logical(self):
        L = self.state["L"]
        g = np.zeros((L, L), dtype=np.int64)
        for (r, c) in self.state["walls"]:
            g[r, c] = WALL
        g[self.state["target"]] = GOAL
        g[self.state["box"]] = BOX
        g[self.state["agent"]] = AGENT
        return g


class KeyDoor(GameFamily):
    name = "keydoor"

    def setup(self, level, rng):
        L = 7 + level
        for _ in range(200):
            walls = {(r, c) for r in range(L) for c in range(L) if rng.random() < 0.08}
            free = [(r, c) for r in range(L) for c in range(L) if (r, c) not in walls]
            if len(free) < 3:
                continue
            agent, key, door = _sample_distinct(rng, free, 3)
            d1 = _bfs(walls, agent, key, L)
            d2 = _bfs(walls, key, door, L)
            if d1 and d2:
                self.state = dict(L=L, walls=walls, agent=agent, key=key, door=door,
                                  has_key=False, optimal=d1 + d2)
                return
        self.state = dict(L=L, walls=set(), agent=(0, 0), key=(0, 1), door=(0, 2),
                          has_key=False, optimal=2)

    def step_semantic(self, semantic, click):
        if semantic not in MOVES:
            return
        blocked = set(self.state["walls"])
        if not self.state["has_key"]:
            blocked.add(self.state["door"])
        self.state["agent"] = _move(self.state["agent"], semantic, self.state["L"], blocked)
        if self.state["agent"] == self.state["key"]:
            self.state["has_key"] = True

    def solved(self):
        return self.state["agent"] == self.state["door"] and self.state["has_key"]

    def _logical(self):
        L = self.state["L"]
        g = np.zeros((L, L), dtype=np.int64)
        for (r, c) in self.state["walls"]:
            g[r, c] = WALL
        g[self.state["door"]] = DOOR
        if not self.state["has_key"]:
            g[self.state["key"]] = KEY
        g[self.state["agent"]] = AGENT
        return g


class Gravity(GameFamily):
    name = "gravity"

    def setup(self, level, rng):
        L = 6 + level
        for _ in range(200):
            c0 = int(rng.integers(L))
            gc = int(rng.integers(L))
            hazards = {(r, int(rng.integers(L))) for r in range(1, L - 1)
                       if rng.random() < 0.4}
            # DP reachability: from (0,c0) falling one row/step, choosing dc in {-1,0,1}
            reach = {c0}
            ok = (0, c0) not in hazards
            for r in range(1, L):
                nxt = set()
                for c in reach:
                    for dc in (-1, 0, 1):
                        nc = c + dc
                        if 0 <= nc < L and (r, nc) not in hazards:
                            nxt.add(nc)
                reach = nxt
                if not reach:
                    ok = False
                    break
            if ok and gc in reach and (L - 1, gc) not in hazards:
                self.state = dict(L=L, agent=(0, c0), goal=(L - 1, gc), hazards=hazards,
                                  failed=False, optimal=L - 1)
                return
        self.state = dict(L=L, agent=(0, 0), goal=(L - 1, 0), hazards=set(),
                          failed=False, optimal=L - 1)

    def step_semantic(self, semantic, click):
        if self.solved() or self.state["failed"]:
            return
        r, c = self.state["agent"]
        L = self.state["L"]
        dc = -1 if semantic == "left" else 1 if semantic == "right" else 0
        c = min(L - 1, max(0, c + dc))
        r = r + 1                              # mandatory fall (environment dynamics)
        self.state["agent"] = (r, c)
        if (r, c) in self.state["hazards"]:
            self.state["failed"] = True
        elif r == L - 1 and (r, c) != self.state["goal"]:
            self.state["failed"] = True

    def solved(self):
        return self.state["agent"] == self.state["goal"]

    def _logical(self):
        L = self.state["L"]
        g = np.zeros((L, L), dtype=np.int64)
        for (r, c) in self.state["hazards"]:
            g[r, c] = HAZARD
        g[self.state["goal"]] = GOAL
        ar, ac = self.state["agent"]
        if 0 <= ar < L:
            g[ar, ac] = AGENT
        return g


class Toggle(GameFamily):
    name = "toggle"
    uses_click = True

    def setup(self, level, rng):
        L = 4 + level // 2
        target = np.ones((L, L), dtype=np.int64)        # implicit goal: "make everything ON"
        cells = target.copy()
        k = 2 + level
        flips = _sample_distinct(rng, [(r, c) for r in range(L) for c in range(L)],
                                 min(k, L * L))
        for (r, c) in flips:
            cells[r, c] = 0
        self.state = dict(L=L, cells=cells, target=target, optimal=len(flips))

    def step_semantic(self, semantic, click):
        if click is None:
            return
        cell = click_to_cell(click[0], click[1], self.state["L"])
        if cell is not None:
            r, c = cell
            self.state["cells"][r, c] ^= 1

    def solved(self):
        return bool((self.state["cells"] == self.state["target"]).all())

    def _logical(self):
        cells = self.state["cells"]
        return np.where(cells == 1, ON, OFF).astype(np.int64)


FAMILIES: dict[str, type[GameFamily]] = {
    f.name: f for f in (NavGoal, Collect, Push, KeyDoor, Gravity, Toggle)
}

# Default generalization split: hold out an entire family (gravity) as OOD.
TRAIN_FAMILIES = ["nav", "collect", "push", "keydoor", "toggle"]
HELDOUT_FAMILIES = ["gravity"]


# ===========================================================================
# environment wrapper (implements env.arc_env.Env)
# ===========================================================================
def _seed(s: str) -> int:
    return zlib.crc32(s.encode()) & 0xFFFFFFFF


class SyntheticArcEnv:
    """One level per episode (clean dynamics trajectories + clean per-level RHAE).

    A "game" is identified by ``"<family>-<seed>"``; its control permutation is fixed across
    levels (like real ARC-AGI-3), while each level re-seeds the layout.
    """

    def __init__(self, grid: GridConfig, action: ActionConfig, game_ids: list[str],
                 cap_mult: int = 6, min_cap: int = 40):
        self.grid_cfg = grid
        self.action_cfg = action
        self._game_ids = list(game_ids)
        self.cap_mult = cap_mult
        self.min_cap = min_cap
        self._undo_index = action.num_simple_actions
        self._click_index = action.num_simple_actions + int(action.has_undo)
        self._fam: GameFamily | None = None
        self._game_id = ""
        self._perm = np.arange(action.num_simple_actions)
        self._level = 0
        self._steps = 0
        self._levels = 0
        self._cap = min_cap

    @property
    def available_games(self) -> list[str]:
        return self._game_ids

    def reset(self, game_id: str | None = None, level: int = 0) -> Frame:
        gid = game_id or self._game_ids[0]
        fam = FAMILIES[gid.split("-")[0]]()
        self._perm = np.random.default_rng(_seed(gid)).permutation(
            self.action_cfg.num_simple_actions)
        fam.setup(level, np.random.default_rng(_seed(f"{gid}|{level}")))
        self._fam = fam
        self._game_id = gid
        self._level = level
        self._steps = 0
        self._levels = 0
        self._cap = max(self.min_cap, self.cap_mult * (fam.optimal_length() or 10))
        return self._frame(GameState.NOT_PLAYED)

    def step(self, action: Action) -> Frame:
        fam = self._fam
        assert fam is not None, "call reset() first"
        if self.action_cfg.has_undo and action.kind == self._undo_index:
            fam.undo()
        else:
            fam.snapshot()
            semantic, click = self._decode(action)
            fam.step_semantic(semantic, click)
            self._steps += 1
        if fam.solved():
            self._levels = 1
            return self._frame(GameState.WIN)
        if fam.failed() or self._steps >= self._cap:
            return self._frame(GameState.GAME_OVER)
        return self._frame(GameState.NOT_FINISHED)

    def _decode(self, action: Action) -> tuple[str | None, tuple[int, int] | None]:
        if action.is_click() and self.action_cfg.has_click and action.kind == self._click_index:
            return None, (action.x, action.y)
        if action.kind < self.action_cfg.num_simple_actions:
            return SEMANTICS[self._perm[action.kind]], None
        return None, None

    def _frame(self, state: GameState) -> Frame:
        return Frame(
            grid=self._fam.render(self.grid_cfg.height), state=state,
            levels_completed=self._levels, win_levels=1,
            available_actions=tuple(range(self.action_cfg.num_action_types)),
            game_id=self._game_id,
        )

    # inverse permutation: semantic -> raw action kind (for oracle agents / tests)
    def kind_for_semantic(self, semantic: str) -> int:
        return int(list(self._perm).index(SEMANTICS.index(semantic)))


# ===========================================================================
# splits, baselines, factory
# ===========================================================================
def make_game_ids(families: list[str], n: int, seed_lo: int = 0) -> list[str]:
    return [f"{fam}-{(seed_lo + i) % 1_000_000:06d}" for fam in families for i in range(n)]


def default_splits(n_train: int = 200, n_eval: int = 40) -> dict[str, list[str]]:
    return {
        "train": make_game_ids(TRAIN_FAMILIES, n_train, 0),
        "eval_iid": make_game_ids(TRAIN_FAMILIES, n_eval, 900_000),  # seen families, unseen seeds
        "eval_ood": make_game_ids(HELDOUT_FAMILIES, n_eval, 0),       # unseen family (mechanics)
    }


def make_synthetic_env(grid: GridConfig, action: ActionConfig, split: str = "train",
                       **kw) -> SyntheticArcEnv:
    return SyntheticArcEnv(grid, action, default_splits(**kw)[split])


def human_baselines(grid: GridConfig, action: ActionConfig, game_ids: list[str],
                    num_levels: int = NUM_LEVELS) -> dict[tuple[str, int], int]:
    """Oracle action counts as synthetic 'human baselines' for RHAE (metrics.agent)."""
    env = SyntheticArcEnv(grid, action, game_ids)
    hb: dict[tuple[str, int], int] = {}
    for gid in game_ids:
        for lvl in range(num_levels):
            env.reset(gid, level=lvl)
            opt = env._fam.optimal_length()
            if opt is not None:
                hb[(gid, lvl)] = int(opt)
    return hb


__all__ = [
    "SyntheticArcEnv", "make_synthetic_env", "default_splits", "make_game_ids",
    "human_baselines", "FAMILIES", "TRAIN_FAMILIES", "HELDOUT_FAMILIES", "NUM_LEVELS",
    "GameFamily", "layout", "blit", "click_to_cell", "cell_to_click",
]
