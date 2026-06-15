"""Action-conditioned world-model training (PLAN Phase 2).

    python scripts/train_world_model.py --config configs/dev.yaml [--jepa-ckpt checkpoints/jepa.pt]

Warm-starts from a JEPA checkpoint if provided; otherwise trains from scratch. Pass --data
(real + procedural trajectories); with no --data you must pass --allow-synthetic for a no-data
sanity check (random sequences have no dynamics — NOT real training), else this errors out.
"""
from __future__ import annotations

import argparse
import pickle
import _bootstrap  # noqa: F401

import torch

from arcjepa.config import Config, dev_config
from arcjepa.models.world_model import WorldModel
from arcjepa.training.world_model_train import train_world_model
from arcjepa.utils import get_device


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--data", default=None, help="replay buffer .pt (real + procedural trajectories)")
    ap.add_argument("--allow-synthetic", action="store_true",
                    help="no-data sanity check on random sequences (NOT real training)")
    ap.add_argument("--jepa-ckpt", default=None, help="warm-start encoder from JEPA pretraining")
    ap.add_argument("--run-dir", default="runs/wm")
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config) if args.config else dev_config()
    model = WorldModel(cfg)
    if args.jepa_ckpt:
        state = torch.load(args.jepa_ckpt, map_location="cpu")
        model.load_state_dict(state["model"], strict=False)
        print(f"warm-started from {args.jepa_ckpt}")

    sampler = None
    if args.data:
        with open(args.data, "rb") as f:
            buf = pickle.load(f)
        print(f"loaded {len(buf)} transitions from {args.data}")
        sampler = buf.sample_sequences
    elif args.allow_synthetic:
        print("⚠️  no --data: SANITY RUN on random sequences (no dynamics) — NOT real training.")

    model = train_world_model(cfg, sampler=sampler, run_dir=args.run_dir, init_model=model,
                              allow_synthetic_fallback=args.allow_synthetic)

    import os
    os.makedirs(cfg.train.ckpt_dir, exist_ok=True)
    path = os.path.join(cfg.train.ckpt_dir, "world_model.pt")
    torch.save({"model": model.state_dict(), "config": cfg.to_dict()}, path)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
