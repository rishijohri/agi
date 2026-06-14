import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import pytest

from arcjepa.config import Config, EncoderConfig, PredictorConfig, WorldModelConfig


@pytest.fixture
def tiny_cfg() -> Config:
    """Very small CPU config so the whole pipeline runs fast in tests."""
    c = Config()
    c.device = "cpu"
    c.grid.patch_size = 16          # 64/16 = 4x4 = 16 tokens
    c.encoder = EncoderConfig(dim=32, depth=2, heads=4)
    c.predictor = PredictorConfig(dim=32, depth=2, heads=4)
    c.world_model = WorldModelConfig(dim=32, depth=2, heads=4, max_context=4,
                                     rollout_steps=2, use_decoder=True)
    c.train.batch_size = 4
    c.train.max_steps = 2
    c.plan.horizon = 3
    c.plan.cem_population = 8
    c.plan.cem_elites = 2
    c.plan.cem_iters = 2
    return c
