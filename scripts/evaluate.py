"""Evaluate a trained world model: representation + world-model metrics (PLAN §5).

    python scripts/evaluate.py --config configs/dev.yaml [--ckpt checkpoints/world_model.pt]

Uses synthetic sequences when no replay data is given, so it runs out of the box.
"""
from __future__ import annotations

import argparse
import _bootstrap  # noqa: F401

import numpy as np
import torch

from arcjepa.config import Config, dev_config
from arcjepa.models.world_model import WorldModel
from arcjepa.training.world_model_train import _synthetic_sequence_batch
from arcjepa.metrics import representation, world_model as wm_metrics
from arcjepa.metrics.engineering import count_parameters
from arcjepa.utils import get_device


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--ckpt", default=None)
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config) if args.config else dev_config()
    device = get_device(cfg.device)
    model = WorldModel(cfg).to(device).eval()
    if args.ckpt:
        model.load_state_dict(torch.load(args.ckpt, map_location=device)["model"])

    rng = np.random.default_rng(0)
    batch = {k: v.to(device) for k, v in
             _synthetic_sequence_batch(cfg, rng, cfg.world_model.max_context).items()}

    print("=== params ===", count_parameters(model))
    with torch.no_grad():
        z = model.encode(batch["grids"][:, 0])
        print("=== representation (collapse) ===", representation.collapse_report(z))
        print("=== world model 1-step ===",
              wm_metrics.one_step_latent_error(model, batch["grids"],
                                               batch["action_kind"], batch["action_xy"]))
        print("=== world model rollout ===",
              wm_metrics.open_loop_rollout_error(model, batch["grids"],
                                                 batch["action_kind"], batch["action_xy"]))
        print("=== decoder exact-match ===",
              wm_metrics.decoder_exact_match(model, batch["grids"],
                                             batch["action_kind"], batch["action_xy"]))


if __name__ == "__main__":
    main()
