"""Train the Dreamer-style imagination actor-critic on a (frozen) world model (PLAN Phase 3).

    python scripts/train_actor_critic.py --wm-ckpt checkpoints/world_model.pt --data data/replay.pt

Seed latents come from encoding real frames (replay buffer) if --data is given, else random
grids. The world model is frozen; only the actor + critic train, purely in imagination.
"""
from __future__ import annotations

import argparse
import pickle
import os
import _bootstrap  # noqa: F401

import numpy as np
import torch

from arcjepa.config import Config, dev_config
from arcjepa.models.world_model import WorldModel
from arcjepa.planning.actor_critic import Actor, Critic, train_actor_critic
from arcjepa.utils import get_device, Logger


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--wm-ckpt", default=None, help="frozen world-model checkpoint")
    ap.add_argument("--data", default=None, help="replay buffer for seed states (else random)")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--run-dir", default="runs/ac")
    args = ap.parse_args()

    if args.wm_ckpt:
        state = torch.load(args.wm_ckpt, map_location="cpu")
        cfg = Config.from_dict(state["config"])
        model = WorldModel(cfg)
        model.load_state_dict(state["model"], strict=False)
    else:
        cfg = Config.from_yaml(args.config) if args.config else dev_config()
        model = WorldModel(cfg)

    device = get_device(cfg.device)
    model = model.to(device).eval()
    actor = Actor(cfg.encoder.dim, cfg.action).to(device)
    critic = Critic(cfg.encoder.dim).to(device)

    rng = np.random.default_rng(cfg.train.seed)
    frames = None
    if args.data:
        with open(args.data, "rb") as f:
            frames = pickle.load(f).all_frames()
        print(f"seed states from {args.data}: {len(frames)} frames")

    def sampler():
        if frames is not None:
            idx = rng.integers(0, len(frames), size=args.batch)
            grids = torch.as_tensor(frames[idx]).to(device)
        else:
            g = rng.integers(0, cfg.grid.num_colors,
                             size=(args.batch, cfg.grid.height, cfg.grid.width))
            grids = torch.as_tensor(g).long().to(device)
        with torch.no_grad():
            return model.encode(grids)

    logger = Logger(args.run_dir, config=cfg.to_dict())
    train_actor_critic(model, actor, critic, sampler, cfg.plan, steps=args.steps,
                       log_every=cfg.train.log_every, logger=logger)
    logger.close()

    os.makedirs(cfg.train.ckpt_dir, exist_ok=True)
    path = os.path.join(cfg.train.ckpt_dir, "actor_critic.pt")
    torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(),
                "config": cfg.to_dict()}, path)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
