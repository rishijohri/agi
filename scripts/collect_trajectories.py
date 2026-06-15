"""Collect exploration trajectories into a ReplayBuffer (the JEPA / world-model data engine).

    # REAL public ARC-AGI-3 games (offline SDK, no network) — the real training signal:
    python scripts/collect_trajectories.py --env arc --reps 4 --max-actions 200 --out data/replay_arc.pt

    # procedural games (unlimited volume, structured dynamics) — pretraining bulk:
    python scripts/collect_trajectories.py --env synthetic --games 20 --levels 8 --out data/replay_syn.pt

    # mock single-game (smoke / no SDK):
    python scripts/collect_trajectories.py --env mock --episodes 50 --out data/replay.pt

Runs an exploration agent (random / frame_change) to gather transitions. The ``arc`` env plays
each game continuously (real protocol) via env/arc_env.py::ArcEnv against the downloaded
``environment_files`` — these are the real frames the world model should learn.
"""
from __future__ import annotations

import argparse
import os
import pickle
import _bootstrap  # noqa: F401

from arcjepa.config import dev_config
from arcjepa.env.synthetic import SyntheticArcEnv, make_game_ids, TRAIN_FAMILIES
from arcjepa.env.replay_buffer import ReplayBuffer
from arcjepa.agents import RandomAgent, FrameChangeAgent, run_episode
from arcjepa.agents.base_agent import run_game


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="synthetic", choices=["arc", "synthetic", "mock"])
    ap.add_argument("--agent", default="frame_change", choices=["random", "frame_change"])
    ap.add_argument("--games", type=int, default=20, help="games per family (synthetic)")
    ap.add_argument("--levels", type=int, default=8, help="levels per game (synthetic)")
    ap.add_argument("--episodes", type=int, default=50, help="episodes (mock)")
    ap.add_argument("--reps", type=int, default=4, help="plays per game (arc): more seeds = more data")
    ap.add_argument("--game-ids", default=None, help="comma-separated game ids (arc; default all)")
    ap.add_argument("--environments-dir", default=None, help="game files dir (arc)")
    ap.add_argument("--max-actions", type=int, default=200)
    ap.add_argument("--out", default="data/replay.pt")
    args = ap.parse_args()

    cfg = dev_config()
    agent = RandomAgent(cfg.action) if args.agent == "random" else FrameChangeAgent(cfg.action)
    buf = ReplayBuffer()

    if args.env == "arc":
        from arcjepa.env.arc_env import ArcEnv
        env = ArcEnv(cfg.grid, cfg.action, environments_dir=args.environments_dir,
                     scorecard_tags=["collect"])
        game_ids = [g.strip() for g in args.game_ids.split(",")] if args.game_ids else env.available_games
        for gid in game_ids:
            for _ in range(args.reps):
                res = run_game(env, agent, gid, max_actions=args.max_actions)
                buf.add_episode(res.transitions)
            print(f"  {gid}: collected (levels reached up to {res.levels_completed})")
    elif args.env == "synthetic":
        game_ids = make_game_ids(TRAIN_FAMILIES, args.games, 0)
        env = SyntheticArcEnv(cfg.grid, cfg.action, game_ids)
        for gid in game_ids:
            for level in range(args.levels):
                res = run_episode(env, agent, game_id=gid, max_actions=args.max_actions, level=level)
                buf.add_episode(res.transitions)
    else:
        from arcjepa.env.arc_env import MockArcEnv
        env = MockArcEnv(cfg.grid, cfg.action)
        for ep in range(args.episodes):
            res = run_episode(env, agent, game_id="mock00", max_actions=args.max_actions)
            buf.add_episode(res.transitions)

    print(f"collected {len(buf)} transitions over {buf.num_episodes} episodes")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    if args.out.endswith(".npz"):
        buf.save(args.out)                          # compact + mmap-friendly (ReplayBuffer.load)
    else:
        with open(args.out, "wb") as f:
            pickle.dump(buf, f)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
