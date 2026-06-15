"""Continuous game loop (run_game) + official RHAE scoring.

run_game is tested against the dependency-free MockArcEnv; the SDK score formula is tested
against the real ``arc_agi`` calculator when present (skips otherwise)."""
import pytest

from arcjepa.config import GridConfig, ActionConfig
from arcjepa.env.arc_env import MockArcEnv
from arcjepa.env.types import GameResult
from arcjepa.agents.base_agent import run_game
from arcjepa.agents.random_agent import RandomAgent


def test_run_game_is_continuous_and_bounded():
    env = MockArcEnv(GridConfig(), ActionConfig())
    res = run_game(env, RandomAgent(ActionConfig(), seed=0), "mock00", max_actions=40)
    assert isinstance(res, GameResult)
    assert res.game_id == "mock00"
    assert res.actions_used <= 40 + 1          # +1 possible RESET on GAME_OVER
    assert isinstance(res.level_actions(), list)


def test_run_game_records_level_marks():
    # MockArcEnv WINs when the agent reaches the goal; clicking the goal does it in one move.
    env = MockArcEnv(GridConfig(), ActionConfig())
    f = env.reset("mock00")
    res = run_game(env, RandomAgent(ActionConfig(), seed=3), "mock00", max_actions=30)
    # marks (if any) are (levels_completed, cumulative_actions) and monotonic in actions
    cums = [c for _lvl, c in res.level_action_marks]
    assert cums == sorted(cums)


def test_official_rhae_formula():
    pytest.importorskip("arc_agi")
    from arcjepa.metrics.official_score import score_game
    assert abs(score_game([10], [10], [True])["score"] - 100.0) < 1e-6   # human parity
    assert abs(score_game([10], [20], [True])["score"] - 25.0) < 1e-6    # 2x slower -> 0.5^2
    assert score_game([10], [20], [False])["score"] == 0.0               # not completed -> 0
