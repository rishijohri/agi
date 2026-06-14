"""ArcEnv FrameData<->Frame mapping, tested with a fake SDK client (no SDK needed)."""
import numpy as np

from arcjepa.config import GridConfig, ActionConfig
from arcjepa.env.arc_env import ArcEnv
from arcjepa.env.types import Action, GameState
from arcjepa.agents import RandomAgent, run_episode


GRID = GridConfig()
ACT = ActionConfig()


class FakeClient:
    """Mimics the SDK: a goal-reaching toy that returns FrameData-style dicts."""
    def __init__(self):
        self.steps = 0

    def available_games(self):
        return ["fake-1"]

    def _frame(self, state="NOT_FINISHED", levels=0):
        g = np.zeros((GRID.height, GRID.width), dtype=int)
        g[0, 0] = 1
        return {"grid": g.tolist(), "state": state, "levels_completed": levels,
                "win_levels": 1, "available_actions": ["ACTION1", "ACTION6", "ACTION7"],
                "game_id": "fake-1"}

    def reset(self, game_id=None):
        self.steps = 0
        return self._frame("NOT_PLAYED")

    def step(self, action_name, data):
        self.steps += 1
        return self._frame("WIN", levels=1) if self.steps >= 3 else self._frame()


def test_frame_mapping():
    env = ArcEnv(GRID, ACT, client=FakeClient())
    f = env.reset("fake-1")
    assert f.grid.shape == (GRID.height, GRID.width)
    assert f.state == GameState.NOT_PLAYED
    assert f.win_levels == 1
    # available_actions strings mapped to integer kinds
    click_index = ACT.num_simple_actions + int(ACT.has_undo)
    undo_index = ACT.num_simple_actions
    assert f.available_actions == (0, click_index, undo_index)


def test_action_payload_mapping():
    env = ArcEnv(GRID, ACT, client=FakeClient())
    assert env._action_payload(Action(kind=0)) == ("ACTION1", None)
    assert env._action_payload(Action(kind=ACT.num_simple_actions)) == ("ACTION7", None)
    click_index = ACT.num_simple_actions + int(ACT.has_undo)
    name, data = env._action_payload(Action(kind=click_index, x=5, y=7))
    assert name == "ACTION6" and data == {"x": 5, "y": 7}


def test_runs_through_run_episode():
    env = ArcEnv(GRID, ACT, client=FakeClient())
    res = run_episode(env, RandomAgent(ACT), game_id="fake-1", max_actions=10)
    assert res.solved and res.actions_used == 3       # fake client wins on the 3rd step
