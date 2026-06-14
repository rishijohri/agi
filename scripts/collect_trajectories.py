"""Collect exploration trajectories into a ReplayBuffer (PLAN Phase 0/1 data engine).

    # synthetic procedural games (no SDK / no network) — the JEPA pretraining data source:
    python scripts/collect_trajectories.py --env synthetic --games 20 --levels 8 --out data/replay.pt

    # mock single-game (smoke):
    python scripts/collect_trajectories.py --env mock --episodes 50 --out data/replay.pt

Runs an exploration agent (random / frame_change) to gather transitions for JEPA + world-model
training. Swap to the real ARC-AGI-3 SDK by wiring env/arc_env.py::ArcEnv (--env arc, later).
"""
from __future__ import annotations

import argparse
import pickle
import os
import _bootstrap  # noqa: F401

from arcjepa.config import dev_config
from arcjepa.env.arc_env import MockArcEnv
from arcjepa.env.synthetic import SyntheticArcEnv, make_game_ids, TRAIN_FAMILIES
from arcjepa.env.replay_buffer import ReplayBuffer
from arcjepa.agents import RandomAgent, FrameChangeAgent, run_episode


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="synthetic", choices=["synthetic", "mock"])
    ap.add_argument("--agent", default="frame_change", choices=["random", "frame_change"])
    ap.add_argument("--games", type=int, default=20, help="games per family (synthetic)")
    ap.add_argument("--levels", type=int, default=8, help="levels per game (synthetic)")
    ap.add_argument("--episodes", type=int, default=50, help="episodes (mock)")
    ap.add_argument("--max-actions", type=int, default=200)
    ap.add_argument("--out", default="data/replay.pt")
    args = ap.parse_args()

    cfg = dev_config()
    agent = RandomAgent(cfg.action) if args.agent == "random" else FrameChangeAgent(cfg.action)
    buf = ReplayBuffer()

    if args.env == "synthetic":
        game_ids = make_game_ids(TRAIN_FAMILIES, args.games, 0)
        env = SyntheticArcEnv(cfg.grid, cfg.action, game_ids)
        for gid in game_ids:
            for level in range(args.levels):
                res = run_episode(env, agent, game_id=gid, max_actions=args.max_actions,
                                  level=level)
                buf.add_episode(res.transitions)
    else:
        env = MockArcEnv(cfg.grid, cfg.action)
        for ep in range(args.episodes):
            res = run_episode(env, agent, game_id="mock00", max_actions=args.max_actions)
            buf.add_episode(res.transitions)

    print(f"collected {len(buf)} transitions over {buf.num_episodes} episodes")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(buf, f)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
