"""JEPA self-supervised pretraining (PLAN Phase 1).

    python scripts/pretrain_jepa.py --config configs/dev.yaml

Pass --data (a replay buffer of real ARC-AGI-3 + procedural trajectories) for actual
pretraining. With no --data you must explicitly pass --allow-synthetic to run a no-data
sanity check on random grids (NOT real training); otherwise this errors out.
"""
from __future__ import annotations

import argparse
import pickle
import _bootstrap  # noqa: F401

import numpy as np
import torch

from arcjepa.config import Config, dev_config
from arcjepa.training.jepa_pretrain import pretrain
from arcjepa.metrics.engineering import count_parameters, module_param_breakdown
from arcjepa.models.world_model import WorldModel


def _frame_iter(buf, cfg):
    """Yield random batches of observed grids from a collected replay buffer."""
    frames = buf.all_frames()                         # [N, H, W]
    rng = np.random.default_rng(cfg.train.seed)
    while True:
        idx = rng.integers(0, len(frames), size=cfg.train.batch_size)
        yield torch.as_tensor(frames[idx])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="YAML config; defaults to dev_config()")
    ap.add_argument("--data", default=None, help="replay buffer .pt (real + procedural trajectories)")
    ap.add_argument("--allow-synthetic", action="store_true",
                    help="run a no-data sanity check on random grids (NOT real training)")
    ap.add_argument("--run-dir", default="runs/jepa")
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config) if args.config else dev_config()
    print("Param breakdown:", module_param_breakdown(WorldModel(cfg)))
    print("Totals:", count_parameters(WorldModel(cfg)))

    data_iter = None
    if args.data:
        with open(args.data, "rb") as f:
            buf = pickle.load(f)
        print(f"loaded {len(buf)} transitions from {args.data}")
        data_iter = _frame_iter(buf, cfg)
    elif args.allow_synthetic:
        print("⚠️  no --data: SANITY RUN on random grids — this is NOT real pretraining.")
    model = pretrain(cfg, data_iter=data_iter, run_dir=args.run_dir,
                     allow_synthetic_fallback=args.allow_synthetic)

    import os
    os.makedirs(cfg.train.ckpt_dir, exist_ok=True)
    path = os.path.join(cfg.train.ckpt_dir, "jepa.pt")
    torch.save({"model": model.state_dict(), "config": cfg.to_dict()}, path)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
