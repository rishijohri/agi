import math
import numpy as np
import torch

from arcjepa.models.world_model import WorldModel
from arcjepa.training.jepa_pretrain import jepa_pretrain_step
from arcjepa.training.world_model_train import world_model_step, _synthetic_sequence_batch


def test_jepa_step_runs_and_updates_ema(tiny_cfg):
    model = WorldModel(tiny_cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = model.target_encoder.tokenizer.color_embed.weight.clone()
    grids = torch.randint(0, tiny_cfg.grid.num_colors,
                          (tiny_cfg.train.batch_size, tiny_cfg.grid.height, tiny_cfg.grid.width))
    out = jepa_pretrain_step(model, grids, tiny_cfg, opt, step=0)
    assert math.isfinite(out["jepa_loss"])
    after = model.target_encoder.tokenizer.color_embed.weight
    # EMA momentum < 1 at step 0 -> target moves toward online
    assert not torch.allclose(before, after)


def test_world_model_step_runs(tiny_cfg):
    model = WorldModel(tiny_cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(0)
    batch = _synthetic_sequence_batch(tiny_cfg, rng, tiny_cfg.world_model.max_context)
    out = world_model_step(model, batch, tiny_cfg, opt, step=0)
    for k in ("tf_loss", "roll_loss", "reward_loss", "term_loss", "effect_loss"):
        assert math.isfinite(out[k]), k


def test_cem_planner_returns_action(tiny_cfg):
    from arcjepa.planning.cem_mpc import CEMPlanner
    model = WorldModel(tiny_cfg).eval()
    planner = CEMPlanner(model, tiny_cfg.plan, tiny_cfg.action)
    grid = torch.randint(0, tiny_cfg.grid.num_colors,
                         (1, tiny_cfg.grid.height, tiny_cfg.grid.width))
    action = planner.plan(grid)
    assert 0 <= action.kind < tiny_cfg.action.num_action_types


def test_lr_schedule():
    from arcjepa.training.schedule import lr_at
    assert lr_at(0, 1.0, 10, 100) < lr_at(9, 1.0, 10, 100)        # warmup ramps up
    assert abs(lr_at(10, 1.0, 10, 100) - 1.0) < 1e-6             # peak at end of warmup
    assert lr_at(100, 1.0, 10, 100) < lr_at(10, 1.0, 10, 100)    # cosine decays after


def test_jepa_step_with_vicreg(tiny_cfg):
    tiny_cfg.train.vicreg_var_weight = 1.0
    tiny_cfg.train.vicreg_cov_weight = 1.0
    model = WorldModel(tiny_cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    grids = torch.randint(0, tiny_cfg.grid.num_colors,
                          (tiny_cfg.train.batch_size, tiny_cfg.grid.height, tiny_cfg.grid.width))
    out = jepa_pretrain_step(model, grids, tiny_cfg, opt, step=0)
    assert out["vicreg"] > 0 and math.isfinite(out["jepa_loss"])


def test_world_model_uses_per_stage_batch(tiny_cfg):
    tiny_cfg.world_model.batch_size = 8       # smaller than train.batch_size
    from arcjepa.training.world_model_train import _synthetic_sequence_batch
    import numpy as np
    b = _synthetic_sequence_batch(tiny_cfg, np.random.default_rng(0),
                                  tiny_cfg.world_model.max_context, tiny_cfg.world_model.batch_size)
    assert b["grids"].shape[0] == 8
