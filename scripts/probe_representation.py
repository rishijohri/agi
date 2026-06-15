#!/usr/bin/env python
"""Frozen-feature representation probes on the REAL games (GAPS U2).

Encodes frames from the public ARC-AGI-3 games with a trained encoder and trains a linear probe
and a kNN classifier to predict the game id from a single frame's pooled latent. High accuracy =>
the representation captures game identity (useful for per-game TTA); near chance => the encoder
discarded it. This is the label-using complement to the label-free collapse metrics (RankMe etc.).

    python scripts/probe_representation.py --ckpt checkpoints/realN/world_model.pt --per-game 40
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
os.environ.setdefault("OPERATION_MODE", "offline")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from arcjepa.config import Config  # noqa: E402
from arcjepa.env.arc_env import ArcEnv  # noqa: E402
from arcjepa.env.types import Action  # noqa: E402
from arcjepa.models.world_model import WorldModel  # noqa: E402
from arcjepa.metrics.representation import linear_probe_accuracy, knn_accuracy  # noqa: E402
from arcjepa.utils import get_device  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True, help="world-model / jepa checkpoint (.pt)")
    ap.add_argument("--per-game", type=int, default=40, help="frames sampled per game")
    ap.add_argument("--games", type=int, default=0, help="0 => all public games")
    ap.add_argument("--environments-dir", default=None)
    args = ap.parse_args()

    state = torch.load(args.ckpt, map_location="cpu")
    cfg = Config.from_dict(state["config"])
    model = WorldModel(cfg)
    model.load_state_dict(state["model"], strict=False)
    device = get_device(cfg.device)
    model = model.to(device).eval()

    env = ArcEnv(cfg.grid, cfg.action, environments_dir=args.environments_dir, scorecard_tags=["probe"])
    games = env.available_games[: args.games] if args.games else env.available_games
    rng = np.random.default_rng(0)

    feats, labels = [], []
    for gi, gid in enumerate(games):
        f = env.reset(gid)
        for _ in range(args.per_game):
            g = torch.as_tensor(f.grid, dtype=torch.long, device=device).unsqueeze(0)
            with torch.no_grad():
                feats.append(model.encode_pooled_grid(g)[0].cpu().numpy())
            labels.append(gi)
            kinds = list(f.available_actions) or [0]
            f = env.step(Action(kind=int(rng.choice(kinds))))
            if f.state.name != "NOT_FINISHED":
                f = env.reset(gid)

    X, y = np.asarray(feats, dtype=np.float32), np.asarray(labels)
    idx = rng.permutation(len(X))
    X, y = X[idx], y[idx]
    cut = int(0.7 * len(X))
    lin = linear_probe_accuracy(X[:cut], y[:cut], X[cut:], y[cut:])
    knn = knn_accuracy(X[:cut], y[:cut], X[cut:], y[cut:])
    print(f"games={len(games)} samples={len(X)} chance={1/len(games):.3f}")
    print(f"linear-probe game-id accuracy: {lin:.3f}")
    print(f"kNN(10) game-id accuracy:      {knn:.3f}")


if __name__ == "__main__":
    main()
