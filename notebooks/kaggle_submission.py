"""Kaggle submission entrypoint (PLAN Phase 5) — runs OFFLINE on the Kaggle GPU.

Convert to a Kaggle Notebook. Constraints (verify on the Rules tab):
- NO internet: load pretrained weights from an attached Kaggle Dataset; no API calls.
- Runtime limit (≤6h for ARC-AGI-3; ⚠️ one source cites <12h — verify) for inference + per-game TTA.
- Pretraining itself has NO compute cap (train on Kaggle GPU / external; only the submission run is bounded).
- Open-source (CC0/MIT-0) required.

Flow: load WorldModel weights -> for each game/level: run the JEPAAgent (with online TTA) ->
report RHAE. Against the live benchmark, pass an ``ArcEnv`` wired to the official SDK
(env/arc_env.py). With no SDK present, this runs a local **synthetic dry-run** so the
pipeline is verifiable end-to-end offline.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch

from arcjepa.config import Config, dev_config
from arcjepa.models.world_model import WorldModel
from arcjepa.agents import JEPAAgent
from arcjepa.env.arc_env import ArcEnv
from arcjepa.env.synthetic import (
    SyntheticArcEnv, default_splits, human_baselines, NUM_LEVELS,
)
from arcjepa.evaluation import evaluate
from arcjepa.utils import get_device


def load_model(ckpt_path: str) -> tuple[WorldModel, Config]:
    state = torch.load(ckpt_path, map_location="cpu")
    cfg = Config.from_dict(state["config"])
    model = WorldModel(cfg)
    # strict=False: LoRA adapters are injected at agent init, not present in the checkpoint
    model.load_state_dict(state["model"], strict=False)
    return model, cfg


def build_agent(ckpt_path: str | None, planner: str = "mcts"):
    if ckpt_path and os.path.exists(ckpt_path):
        model, cfg = load_model(ckpt_path)
    else:
        cfg = dev_config()
        model = WorldModel(cfg)            # untrained: pipeline dry-run only
        print("⚠️ no checkpoint found — running with an UNTRAINED model (dry-run).")
    device = get_device(cfg.device)
    return JEPAAgent(model, cfg, device, planner=planner), cfg


def run_competition(agent, cfg, api_key: str | None = None) -> dict:
    """Real offline run against the ARC-AGI-3 SDK (no human baselines available -> RHAE
    falls back to the agent's own action counts; the official scorecard is authoritative)."""
    env = ArcEnv(cfg.grid, cfg.action, api_key=api_key)
    _, report = evaluate(env, agent, env.available_games, num_levels=NUM_LEVELS,
                         max_actions=cfg.plan.max_actions_per_level, tta=cfg.tta.enabled)
    return report


def run_synthetic_dry_run(agent, cfg, n_games: int = 2, num_levels: int = 3) -> dict:
    """Local, offline, no-SDK verification of the full submission flow + RHAE."""
    ids = default_splits(n_eval=n_games)["eval_ood"]      # unseen family => honest estimate
    env = SyntheticArcEnv(cfg.grid, cfg.action, ids)
    hb = human_baselines(cfg.grid, cfg.action, ids, num_levels)
    _, report = evaluate(env, agent, ids, num_levels, cfg.plan.max_actions_per_level,
                         hb, tta=cfg.tta.enabled)
    return report


def main() -> None:
    ckpt = os.environ.get("ARCJEPA_CKPT", "checkpoints/world_model.pt")
    agent, cfg = build_agent(ckpt, planner="mcts")
    try:
        report = run_competition(agent, cfg)                # real SDK (offline, on Kaggle)
        print("=== competition report ===")
    except ImportError:
        report = run_synthetic_dry_run(agent, cfg)          # local dry-run without the SDK
        print("=== synthetic dry-run report (no SDK) ===")
    for k, v in report.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
