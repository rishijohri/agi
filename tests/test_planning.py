import math
import torch

from arcjepa.models.world_model import WorldModel
from arcjepa.planning.mcts import MCTSPlanner
from arcjepa.planning.actor_critic import (
    Actor, Critic, ACPlanner, train_in_imagination, lambda_returns,
)


def test_mcts_returns_valid_and_deterministic_action(tiny_cfg):
    model = WorldModel(tiny_cfg).eval()
    planner = MCTSPlanner(model, tiny_cfg.plan, tiny_cfg.action)
    grid = torch.randint(0, tiny_cfg.grid.num_colors,
                         (1, tiny_cfg.grid.height, tiny_cfg.grid.width))
    a1 = planner.plan(grid)
    a2 = planner.plan(grid)
    assert 0 <= a1.kind < tiny_cfg.action.num_action_types
    if a1.is_click():
        assert 0 <= a1.x < tiny_cfg.action.coord_range
        assert 0 <= a1.y < tiny_cfg.action.coord_range
    assert (a1.kind, a1.x, a1.y) == (a2.kind, a2.x, a2.y)   # PUCT is deterministic (no noise)


def test_mcts_candidate_space_includes_clicks(tiny_cfg):
    model = WorldModel(tiny_cfg).eval()
    planner = MCTSPlanner(model, tiny_cfg.plan, tiny_cfg.action)
    n_simple = tiny_cfg.action.num_simple_actions + int(tiny_cfg.action.has_undo)
    n_click = tiny_cfg.plan.click_grid ** 2
    assert len(planner.candidates) == n_simple + n_click


def test_lambda_returns_known_case():
    B, H = 2, 4
    reward = torch.zeros(B, H)
    value = torch.zeros(B, H)
    cont = torch.ones(B, H)
    boot = torch.ones(B)
    out = lambda_returns(reward, value, cont, boot, gamma=1.0, lam=1.0)
    assert out.shape == (B, H)
    assert torch.allclose(out, torch.ones(B, H))           # pure bootstrap of value 1


def test_ac_planner_returns_valid_action(tiny_cfg):
    model = WorldModel(tiny_cfg).eval()
    actor = Actor(tiny_cfg.encoder.dim, tiny_cfg.action)
    planner = ACPlanner(model, actor)
    grid = torch.randint(0, tiny_cfg.grid.num_colors,
                         (1, tiny_cfg.grid.height, tiny_cfg.grid.width))
    a = planner.plan(grid)
    assert 0 <= a.kind < tiny_cfg.action.num_action_types


def test_actor_critic_one_update(tiny_cfg):
    model = WorldModel(tiny_cfg).eval()
    enc = tiny_cfg.encoder.dim
    actor, critic = Actor(enc, tiny_cfg.action), Critic(enc)
    grids = torch.randint(0, tiny_cfg.grid.num_colors,
                          (4, tiny_cfg.grid.height, tiny_cfg.grid.width))
    init = model.encode(grids)
    oa = torch.optim.AdamW(actor.parameters(), lr=1e-3)
    oc = torch.optim.AdamW(critic.parameters(), lr=1e-3)
    out = train_in_imagination(model, actor, critic, init, tiny_cfg.plan, oa, oc)
    for k in ("actor_loss", "critic_loss", "imagined_return", "entropy"):
        assert math.isfinite(out[k]), k
