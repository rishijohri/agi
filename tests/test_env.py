from arcjepa.env.arc_env import MockArcEnv
from arcjepa.env.replay_buffer import ReplayBuffer
from arcjepa.agents import RandomAgent, FrameChangeAgent, run_episode


def test_mock_env_loop(tiny_cfg):
    env = MockArcEnv(tiny_cfg.grid, tiny_cfg.action)
    agent = RandomAgent(tiny_cfg.action)
    res = run_episode(env, agent, game_id="mock00", max_actions=50)
    assert res.actions_used >= 1
    assert len(res.transitions) == res.actions_used
    assert res.transitions[0].frame.grid.shape == (tiny_cfg.grid.height, tiny_cfg.grid.width)


def test_frame_change_agent_learns(tiny_cfg):
    env = MockArcEnv(tiny_cfg.grid, tiny_cfg.action)
    agent = FrameChangeAgent(tiny_cfg.action, epsilon=0.1)
    res = run_episode(env, agent, game_id="mock00", max_actions=100)
    # the agent should have updated its change estimates
    assert agent._tries.sum() > agent._tries.shape[0] * 2


def test_replay_buffer_sampling(tiny_cfg):
    env = MockArcEnv(tiny_cfg.grid, tiny_cfg.action)
    agent = RandomAgent(tiny_cfg.action)
    buf = ReplayBuffer()
    for _ in range(5):
        buf.add_episode(run_episode(env, agent, "mock00", max_actions=20).transitions)
    batch = buf.sample_sequences(batch_size=4, seq_len=tiny_cfg.world_model.max_context)
    T = tiny_cfg.world_model.max_context
    assert batch["grids"].shape[:2] == (4, T)
    assert batch["action_kind"].shape == (4, T)
    assert batch["action_xy"].shape == (4, T, 2)
