import math
import torch

from arcjepa.models.world_model import WorldModel
from arcjepa.adaptation.ttt import (
    LoRALinear, inject_lora, lora_parameters, reset_lora, adapt_to_game,
)
from arcjepa.env.synthetic import SyntheticArcEnv
from arcjepa.agents import RandomAgent, JEPAAgent, run_episode
from arcjepa.utils import get_device


def test_lora_is_identity_at_init_and_reversible():
    base = torch.nn.Linear(16, 16)
    lora = LoRALinear(base, rank=4)
    x = torch.randn(3, 16)
    assert torch.allclose(lora(x), base(x))                # B=0 => no effect at init
    torch.nn.init.normal_(lora.B, std=0.1)                 # perturb
    assert not torch.allclose(lora(x), base(x))
    lora.reset()
    assert torch.allclose(lora(x), base(x))                # reset => base behavior


def test_inject_and_collect_params(tiny_cfg):
    model = WorldModel(tiny_cfg)
    n = inject_lora(model.dynamics, rank=4)
    assert n > 0
    assert len(lora_parameters(model.dynamics)) == 2 * n   # A and B per adapter


def test_adapt_to_game_reduces_self_supervised_loss(tiny_cfg):
    device = get_device("cpu")
    model = WorldModel(tiny_cfg).to(device)
    inject_lora(model.dynamics, rank=tiny_cfg.tta.lora_rank)

    env = SyntheticArcEnv(tiny_cfg.grid, tiny_cfg.action, ["nav-000001"])
    agent = RandomAgent(tiny_cfg.action)
    transitions = []
    for level in range(3):
        transitions += run_episode(env, agent, "nav-000001", max_actions=30, level=level).transitions

    cfg = tiny_cfg.tta
    cfg.adapt_steps = 40
    out = adapt_to_game(model, transitions, cfg, device)
    assert out["adapt_steps"] > 0
    assert math.isfinite(out["loss_last"])
    assert out["loss_last"] < out["loss_first"]            # adaptation fits its own data


def test_jepa_agent_adapt_integration(tiny_cfg):
    device = get_device("cpu")
    model = WorldModel(tiny_cfg)
    agent = JEPAAgent(model, tiny_cfg, device, planner="cem")   # tta enabled => LoRA injected
    env = SyntheticArcEnv(tiny_cfg.grid, tiny_cfg.action, ["collect-000001"])
    run_episode(env, agent, "collect-000001", max_actions=20, level=0)
    out = agent.adapt()
    assert out.get("adapt_steps", 0) >= 1
