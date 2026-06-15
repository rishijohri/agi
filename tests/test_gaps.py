"""Tests for the gap implementations (iteration-03b) + previously-untested modules:
intrinsics, engineering, logging, checkpoint, schedules, two-hot critic, disk replay, tube
masking, self-goals, and MCTS coordinate refinement."""
import math

import numpy as np
import torch

from arcjepa.config import GridConfig, ActionConfig
from arcjepa.env.arc_env import MockArcEnv
from arcjepa.env.replay_buffer import ReplayBuffer
from arcjepa.agents.base_agent import run_game
from arcjepa.agents.random_agent import RandomAgent
from arcjepa.models.world_model import WorldModel


# --- schedules (P3) ---------------------------------------------------------
def test_wd_schedule():
    from arcjepa.training.schedule import wd_at
    assert abs(wd_at(0, 0.05, 0.4, 100) - 0.05) < 1e-6      # starts at base
    assert abs(wd_at(100, 0.05, 0.4, 100) - 0.4) < 1e-6     # ends at final
    assert 0.05 < wd_at(50, 0.05, 0.4, 100) < 0.4           # monotone in between
    assert wd_at(50, 0.05, 0.0, 100) == 0.05                # final<=0 disables (constant)


# --- intrinsics (A3) --------------------------------------------------------
def test_novelty_memory():
    from arcjepa.planning.intrinsic import NoveltyMemory
    mem = NoveltyMemory(dim=4)
    z = torch.randn(3, 4)
    assert mem.novelty(z).shape == (3,)            # empty memory -> ones
    mem.add(z)
    assert float(mem.novelty(z).max()) < 1e-3      # exact members have ~0 novelty


def test_disagreement_and_curiosity(tiny_cfg):
    from arcjepa.planning.intrinsic import disagreement_bonus, prediction_error_curiosity
    tiny_cfg.world_model.dropout = 0.2             # dropout needed for MC-disagreement
    model = WorldModel(tiny_cfg).eval()
    H, W = tiny_cfg.grid.height, tiny_cfg.grid.width
    grid = torch.randint(0, tiny_cfg.grid.num_colors, (1, H, W))
    nxt = torch.randint(0, tiny_cfg.grid.num_colors, (1, H, W))
    z = model.encode(grid).unsqueeze(1)            # [1,1,N,enc]
    dis = disagreement_bonus(model, z, torch.zeros(1, 1, dtype=torch.long),
                             torch.full((1, 1, 2), -1), num_samples=3)
    assert dis.shape == (1,) and float(dis) >= 0.0
    cur = prediction_error_curiosity(model, grid, nxt, torch.zeros(1, dtype=torch.long),
                                     torch.full((1, 2), -1))
    assert cur.shape == (1,) and math.isfinite(float(cur))


# --- two-hot symlog critic (P2) ---------------------------------------------
def test_two_hot_critic():
    from arcjepa.planning.actor_critic import TwoHotCritic, build_critic, Critic
    c = TwoHotCritic(enc_dim=8, num_bins=11, vmax=20.0)
    pooled = torch.randn(5, 8)
    assert c.value(pooled).shape == (5,)
    th = c._two_hot(torch.tensor([0.0, 3.0, -50.0]))
    assert torch.allclose(th.sum(-1), torch.ones(3), atol=1e-5)   # valid distribution
    assert math.isfinite(float(c.loss(pooled, torch.randn(5)).detach()))
    # factory: bins>0 -> two-hot, else scalar
    from arcjepa.config import PlanConfig
    assert isinstance(build_critic(8, PlanConfig(value_bins=11)), TwoHotCritic)
    assert isinstance(build_critic(8, PlanConfig(value_bins=0)), Critic)


def test_actor_critic_train_smoke(tiny_cfg):
    from arcjepa.planning.actor_critic import Actor, build_critic, train_actor_critic
    tiny_cfg.plan.value_bins = 11                  # exercise the two-hot + target-critic path
    model = WorldModel(tiny_cfg).eval()
    actor = Actor(tiny_cfg.encoder.dim, tiny_cfg.action)
    critic = build_critic(tiny_cfg.encoder.dim, tiny_cfg.plan)
    grid = torch.randint(0, tiny_cfg.grid.num_colors, (4, tiny_cfg.grid.height, tiny_cfg.grid.width))
    init = model.encode(grid)
    out = train_actor_critic(model, actor, critic, lambda: init, tiny_cfg.plan, steps=2)
    assert math.isfinite(out["critic_loss"]) and math.isfinite(out["actor_loss"])


# --- self-goal + disagreement in CEM (P1 + A3) ------------------------------
def test_cem_with_goal_and_disagreement(tiny_cfg):
    from arcjepa.planning.cem_mpc import CEMPlanner
    tiny_cfg.world_model.dropout = 0.1
    tiny_cfg.plan.goal_weight = 0.5
    tiny_cfg.plan.disagreement_weight = 0.1
    model = WorldModel(tiny_cfg).eval()
    planner = CEMPlanner(model, tiny_cfg.plan, tiny_cfg.action)
    planner.goal = torch.randn(tiny_cfg.encoder.dim)
    grid = torch.randint(0, tiny_cfg.grid.num_colors, (1, tiny_cfg.grid.height, tiny_cfg.grid.width))
    action = planner.plan(grid, available=(0, 1, 2))
    assert action.kind in (0, 1, 2)                # masking respected


# --- MCTS coordinate refinement (P4) ----------------------------------------
def test_mcts_coord_refine_smoke(tiny_cfg):
    from arcjepa.planning.mcts import MCTSPlanner
    tiny_cfg.plan.coord_refine_iters = 2
    tiny_cfg.plan.mcts_simulations = 8
    model = WorldModel(tiny_cfg).eval()
    planner = MCTSPlanner(model, tiny_cfg.plan, tiny_cfg.action)
    grid = torch.randint(0, tiny_cfg.grid.num_colors, (1, tiny_cfg.grid.height, tiny_cfg.grid.width))
    action = planner.plan(grid)
    assert 0 <= action.kind < tiny_cfg.action.num_action_types
    if action.is_click():
        assert 0 <= action.x < tiny_cfg.action.coord_range


# --- tube masking (U1) ------------------------------------------------------
def test_tube_mask():
    from arcjepa.training.masking import make_tube_mask
    ctx, tgt = make_tube_mask(64, 0.9, batch_size=4, device=torch.device("cpu"))
    assert ctx.shape[0] == 4 and tgt.shape[0] == 4
    assert ctx.shape[1] + tgt.shape[1] == 64       # context + targets partition the patches


# --- disk-backed replay (R1) ------------------------------------------------
def test_replay_save_load(tmp_path):
    env = MockArcEnv(GridConfig(), ActionConfig())
    buf = ReplayBuffer()
    for _ in range(3):
        buf.add_episode(run_game(env, RandomAgent(ActionConfig(), seed=1), "mock00",
                                 max_actions=12).transitions)
    p = str(tmp_path / "buf.npz")
    buf.save(p)
    loaded = ReplayBuffer.load(p)
    assert loaded.num_episodes == buf.num_episodes and len(loaded) == len(buf)
    b = loaded.sample_sequences(2, 4)
    assert b["grids"].shape == (2, 4, GridConfig().height, GridConfig().width)


# --- engineering metrics (R2: U3 helpers) -----------------------------------
def test_engineering_metrics(tiny_cfg):
    from arcjepa.metrics.engineering import count_parameters, measure_action_latency, peak_memory_mb
    model = WorldModel(tiny_cfg).eval()
    assert count_parameters(model)["params_total"] > 0
    grid = torch.randint(0, tiny_cfg.grid.num_colors, (1, tiny_cfg.grid.height, tiny_cfg.grid.width))
    from arcjepa.planning.cem_mpc import CEMPlanner
    planner = CEMPlanner(model, tiny_cfg.plan, tiny_cfg.action)
    lat = measure_action_latency(planner.plan, grid, repeats=2, warmup=1)
    assert any(math.isfinite(v) for v in lat.values())
    assert peak_memory_mb(torch.device("cpu")) >= 0.0


# --- logging + checkpoint (R2) ----------------------------------------------
def test_logger_and_checkpoint(tmp_path, tiny_cfg):
    from arcjepa.utils import Logger, save_checkpoint, load_checkpoint
    logger = Logger(str(tmp_path / "run"), use_wandb=False)
    logger.log(0, {"loss": 1.0})
    logger.log(1, {"loss": 0.5})
    logger.close()
    model = WorldModel(tiny_cfg)
    path = str(tmp_path / "ckpt.pt")
    save_checkpoint(model, tiny_cfg, path, note="hi")
    state = load_checkpoint(path)
    assert "model" in state and "config" in state and state.get("note") == "hi"
