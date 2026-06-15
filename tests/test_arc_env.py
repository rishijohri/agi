"""Real ARC-AGI-3 SDK binding (offline). Exercises the actual arc_agi/arcengine path against
the downloaded public game files. Skips cleanly if the SDK wheels or game files are absent
(e.g. CI without the competition data)."""
import glob
import os

import pytest

from arcjepa.config import GridConfig, ActionConfig
from arcjepa.env.types import Action, GameState

pytest.importorskip("arcengine")
pytest.importorskip("arc_agi")

GRID = GridConfig()
ACT = ActionConfig()


def _env_dir():
    for c in (os.environ.get("ARC_ENVIRONMENTS_DIR"),
              "data/competition/environment_files", "environment_files"):
        if c and os.path.isdir(c) and glob.glob(os.path.join(c, "**", "metadata.json"),
                                                 recursive=True):
            return c
    return None


ENV_DIR = _env_dir()
pytestmark = pytest.mark.skipif(ENV_DIR is None, reason="ARC-AGI-3 game files not downloaded")


def _make():
    from arcjepa.env.arc_env import ArcEnv
    return ArcEnv(GRID, ACT, environments_dir=ENV_DIR, scorecard_tags=["pytest"])


def test_lists_real_games():
    games = _make().available_games
    assert len(games) >= 20 and "ls20" in games


def test_reset_returns_valid_frame():
    f = _make().reset("ls20")
    assert f.grid.shape == (GRID.height, GRID.width)
    assert 0 <= int(f.grid.min()) and int(f.grid.max()) < GRID.num_colors
    assert f.state in (GameState.NOT_PLAYED, GameState.NOT_FINISHED)
    assert f.win_levels >= 1
    assert all(0 <= k < ACT.num_action_types for k in f.available_actions)


def test_action_kind_to_gameaction_mapping():
    from arcengine import GameAction
    env = _make(); env.reset("ls20")
    ga, data = env._to_game_action(Action(kind=0))
    assert ga == GameAction.ACTION1 and data == {}
    click = ACT.num_simple_actions + int(ACT.has_undo)
    ga, data = env._to_game_action(Action(kind=click, x=5, y=7))
    assert ga == GameAction.ACTION6 and data == {"x": 5, "y": 7}
    ga, _ = env._to_game_action(Action(kind=ACT.num_simple_actions))   # the ACTION7 slot
    assert ga == GameAction.ACTION7


def test_available_ints_map_to_kinds():
    env = _make()
    click = ACT.num_simple_actions + int(ACT.has_undo)   # ACTION6
    undo = ACT.num_simple_actions                         # ACTION7 slot
    assert env._avail_to_kinds([1, 2, 6, 7]) == (0, 1, click, undo)
    assert env._avail_to_kinds([0]) == ()                 # RESET is not an agent action-kind


def test_step_and_official_scorecard():
    env = _make(); env.reset("ls20")
    f = env.step(Action(kind=0))
    assert f.grid.shape == (GRID.height, GRID.width)
    for _ in range(5):
        f = env.step(Action(kind=0))
    sc = env.close_scorecard()
    assert sc is not None and sc.total_actions >= 6
    # random/no-progress play wins nothing -> a real, honest zero (not a fabricated score)
    assert sc.score >= 0.0
