"""Tests for the iteration-04 code-review fixes:
F1 submission TTA/observe, F2 ACPlanner world-model lookahead, F3a value-head training,
F3b actor behavior-cloning."""
import math

import numpy as np
import torch

from arcjepa.models.world_model import WorldModel
from arcjepa.utils import save_checkpoint


# --- F3a: value head is trained on real returns -----------------------------
def test_value_head_is_trained(tiny_cfg):
    from arcjepa.training.world_model_train import world_model_step, _synthetic_sequence_batch
    model = WorldModel(tiny_cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = _synthetic_sequence_batch(tiny_cfg, np.random.default_rng(0), tiny_cfg.world_model.max_context)
    out = world_model_step(model, batch, tiny_cfg, opt, step=0)
    assert "value_loss" in out and math.isfinite(out["value_loss"])


def test_lambda_returns_shape():
    from arcjepa.training.world_model_train import _lambda_returns
    reward = torch.zeros(2, 4); reward[:, 2] = 1.0
    val = torch.zeros(2, 4); cont = torch.ones(2, 4)
    g = _lambda_returns(reward, val, cont, 0.99, 0.95)
    assert g.shape == (2, 4) and float(g[:, 0].mean()) > 0   # reward propagates back


# --- F2: ACPlanner consults the world model online --------------------------
def test_acplanner_lookahead(tiny_cfg):
    from arcjepa.planning.actor_critic import Actor, ACPlanner
    tiny_cfg.plan.lookahead_samples = 4
    model = WorldModel(tiny_cfg).eval()
    actor = Actor(tiny_cfg.encoder.dim, tiny_cfg.action)
    planner = ACPlanner(model, actor, tiny_cfg.plan, tiny_cfg.action)
    grid = torch.randint(0, tiny_cfg.grid.num_colors, (1, tiny_cfg.grid.height, tiny_cfg.grid.width))
    action = planner.plan(grid, available=(0, 1, 2))
    assert action.kind in (0, 1, 2)          # lookahead respects the action mask


# --- F3b: actor behavior-cloning on real actions ----------------------------
def test_actor_behavior_cloning(tiny_cfg):
    from arcjepa.planning.actor_critic import Actor, build_critic, train_actor_critic
    tiny_cfg.plan.bc_weight = 0.5
    model = WorldModel(tiny_cfg).eval()
    actor = Actor(tiny_cfg.encoder.dim, tiny_cfg.action)
    critic = build_critic(tiny_cfg.encoder.dim, tiny_cfg.plan)
    grids = torch.randint(0, tiny_cfg.grid.num_colors, (4, tiny_cfg.grid.height, tiny_cfg.grid.width))
    init = model.encode(grids)
    real_kind = torch.zeros(4, dtype=torch.long)        # all ACTION1
    real_xy = torch.full((4, 2), -1)

    def sampler():
        return init, real_kind, real_xy

    out = train_actor_critic(model, actor, critic, sampler, tiny_cfg.plan, steps=3)
    assert "bc_loss" in out and math.isfinite(out["bc_loss"]) and out["bc_loss"] > 0


# --- F1: submission policy forwards observe + runs per-game TTA --------------
def test_submission_observe_and_tta(tmp_path, tiny_cfg):
    from arcjepa.planning.actor_critic import Actor
    from arcjepa.submission.policy import JepaArcPolicy
    tiny_cfg.tta.enabled = True
    tiny_cfg.tta.adapt_every = 2
    tiny_cfg.tta.adapt_steps = 1
    tiny_cfg.device = "cpu"
    wm = str(tmp_path / "world_model.pt")
    ac = str(tmp_path / "actor_critic.pt")
    save_checkpoint(WorldModel(tiny_cfg), tiny_cfg, wm)
    save_checkpoint(Actor(tiny_cfg.encoder.dim, tiny_cfg.action), tiny_cfg, ac)

    pol = JepaArcPolicy(wm, ac, planner="ac", device="cpu")
    pol.reset("g1")
    H, W = tiny_cfg.grid.height, tiny_cfg.grid.width
    rng = np.random.default_rng(0)
    g = rng.integers(0, 16, (H, W))
    for _ in range(4):
        g2 = rng.integers(0, 16, (H, W))
        pol.observe(g, 1, None, None, g2, reward=0.0, done=False)   # ACTION1
        g = g2
    assert pol._steps == 4                                  # observe forwarded each step
    assert len(pol.agent._game_transitions) == 4            # inner agent collected the buffer
    # act still returns a legal id after observing
    aid, x, y = pol.act(g, [1, 2, 3], 0)
    assert aid in (1, 2, 3)
