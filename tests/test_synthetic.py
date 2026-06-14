from collections import deque

import numpy as np

from arcjepa.config import GridConfig, ActionConfig
from arcjepa.env.types import Action
from arcjepa.env import synthetic as S
from arcjepa.agents import run_episode, Agent
from arcjepa.env.types import GameState


GRID = GridConfig()
ACT = ActionConfig()
ALL = S.TRAIN_FAMILIES + S.HELDOUT_FAMILIES


def test_all_families_render_and_have_oracle():
    for fam in ALL:
        env = S.SyntheticArcEnv(GRID, ACT, [f"{fam}-000001"])
        for level in range(S.NUM_LEVELS):
            f = env.reset(f"{fam}-000001", level=level)
            assert f.grid.shape == (GRID.height, GRID.width)
            assert f.grid.min() >= 0 and f.grid.max() < GRID.num_colors
            opt = env._fam.optimal_length()
            assert opt is None or (isinstance(opt, int) and opt >= 1), fam


def test_determinism_and_permutation():
    env = S.SyntheticArcEnv(GRID, ACT, ["nav-000007"])
    g1 = env.reset("nav-000007", level=3).grid
    g2 = env.reset("nav-000007", level=3).grid
    assert np.array_equal(g1, g2)
    # the 5 simple actions form a permutation of the 5 semantics
    kinds = sorted(env.kind_for_semantic(s) for s in S.SEMANTICS)
    assert kinds == [0, 1, 2, 3, 4]


def _dist_from(goal, walls, L):
    dist = {goal: 0}
    q = deque([goal])
    while q:
        r, c = q.popleft()
        for dr, dc in S.MOVES.values():
            nr, nc = r + dr, c + dc
            if 0 <= nr < L and 0 <= nc < L and (nr, nc) not in walls and (nr, nc) not in dist:
                dist[(nr, nc)] = dist[(r, c)] + 1
                q.append((nr, nc))
    return dist


def test_nav_oracle_solves_in_optimal_actions():
    env = S.SyntheticArcEnv(GRID, ACT, ["nav-000002"])
    env.reset("nav-000002", level=4)
    st = env._fam.state
    L, walls, goal = st["L"], st["walls"], st["goal"]
    optimal = st["optimal"]
    dist = _dist_from(goal, walls, L)

    steps, last = 0, None
    for _ in range(optimal + 5):
        cur = env._fam.state["agent"]
        if cur == goal:
            break
        # step to a neighbour strictly closer to the goal
        for sem, (dr, dc) in S.MOVES.items():
            nb = (cur[0] + dr, cur[1] + dc)
            if dist.get(nb, 1e9) == dist[cur] - 1:
                last = env.step(Action(kind=env.kind_for_semantic(sem)))
                steps += 1
                break
    assert last is not None and last.state == GameState.WIN
    assert steps == optimal                      # oracle hits the BFS optimum


def test_toggle_oracle_solves_with_clicks():
    env = S.SyntheticArcEnv(GRID, ACT, ["toggle-000003"])
    env.reset("toggle-000003", level=5)
    st = env._fam.state
    L, cells, target = st["L"], st["cells"], st["target"]
    optimal = st["optimal"]
    click_index = ACT.num_simple_actions + int(ACT.has_undo)

    mism = [(r, c) for r in range(L) for c in range(L) if cells[r, c] != target[r, c]]
    last = None
    for (r, c) in mism:
        x, y = S.cell_to_click(r, c, L)
        last = env.step(Action(kind=click_index, x=x, y=y))
    assert last is not None and last.state == GameState.WIN
    assert len(mism) == optimal


def test_splits_are_disjoint_and_ood_is_unseen_family():
    sp = S.default_splits(n_train=20, n_eval=5)
    train, iid, ood = set(sp["train"]), set(sp["eval_iid"]), set(sp["eval_ood"])
    assert train.isdisjoint(iid)                 # unseen seeds
    assert train.isdisjoint(ood)
    ood_fams = {g.split("-")[0] for g in ood}
    train_fams = {g.split("-")[0] for g in train}
    assert ood_fams.isdisjoint(train_fams)       # OOD = genuinely new mechanics


def test_human_baselines_positive():
    ids = S.make_game_ids(["nav", "collect"], 2, 0)
    hb = S.human_baselines(GRID, ACT, ids, num_levels=3)
    assert len(hb) == len(ids) * 3
    assert all(v >= 1 for v in hb.values())


def test_runs_with_run_episode():
    env = S.SyntheticArcEnv(GRID, ACT, ["collect-000001"])

    class _Rand(Agent):
        def __init__(self): self.rng = np.random.default_rng(0)
        def act(self, frame): return Action(kind=int(self.rng.integers(ACT.num_simple_actions)))

    res = run_episode(env, _Rand(), game_id="collect-000001", max_actions=30, level=0)
    assert res.actions_used >= 1 and len(res.transitions) == res.actions_used
