"""Run an agent and report agent metrics + RHAE (PLAN §5.3).

    python scripts/run_agent.py --agent random --env synthetic --games 3 --levels 4
    python scripts/run_agent.py --agent frame_change --env mock --episodes 5
    python scripts/run_agent.py --agent jepa --planner mcts --env synthetic --games 2 --levels 3
    python scripts/run_agent.py --agent jepa --planner cem --ckpt checkpoints/world_model.pt --tta
"""
from __future__ import annotations

import argparse
import _bootstrap  # noqa: F401

import torch

from arcjepa.config import Config, dev_config
from arcjepa.env.arc_env import MockArcEnv
from arcjepa.env.synthetic import SyntheticArcEnv, make_game_ids, TRAIN_FAMILIES, human_baselines
from arcjepa.agents import RandomAgent, FrameChangeAgent, JEPAAgent, run_episode
from arcjepa.models.world_model import WorldModel
from arcjepa.metrics.agent import agent_report
from arcjepa.evaluation import evaluate
from arcjepa.utils import get_device, set_seed


def build_agent(name, cfg, device, ckpt, planner):
    if name == "random":
        return RandomAgent(cfg.action)
    if name == "frame_change":
        return FrameChangeAgent(cfg.action)
    model = WorldModel(cfg)
    if ckpt:
        model.load_state_dict(torch.load(ckpt, map_location=device)["model"], strict=False)
    return JEPAAgent(model, cfg, device, planner=planner)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="random", choices=["random", "frame_change", "jepa"])
    ap.add_argument("--env", default="synthetic", choices=["synthetic", "mock"])
    ap.add_argument("--planner", default="cem", choices=["cem", "mcts", "ac"])
    ap.add_argument("--ckpt", default=None, help="world-model checkpoint (loads its config)")
    ap.add_argument("--games", type=int, default=3, help="games per family (synthetic)")
    ap.add_argument("--levels", type=int, default=4, help="levels per game (synthetic)")
    ap.add_argument("--episodes", type=int, default=5, help="episodes (mock)")
    ap.add_argument("--max-actions", type=int, default=100)
    ap.add_argument("--tta", action="store_true", help="online test-time adaptation (jepa)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.ckpt:
        cfg = Config.from_dict(torch.load(args.ckpt, map_location="cpu")["config"])
    else:
        cfg = dev_config()
    set_seed(args.seed)
    device = get_device(cfg.device)
    agent = build_agent(args.agent, cfg, device, args.ckpt, args.planner)

    print("\n=== Agent report ===")
    if args.env == "synthetic":
        ids = make_game_ids(TRAIN_FAMILIES, args.games, 0)
        env = SyntheticArcEnv(cfg.grid, cfg.action, ids)
        hb = human_baselines(cfg.grid, cfg.action, ids, args.levels)
        _, report = evaluate(env, agent, ids, args.levels, args.max_actions, hb, tta=args.tta)
    else:
        env = MockArcEnv(cfg.grid, cfg.action)
        results = [run_episode(env, agent, game_id="mock00", max_actions=args.max_actions)
                   for _ in range(args.episodes)]
        report = agent_report(results, {})
    for k, v in report.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
