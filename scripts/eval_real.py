#!/usr/bin/env python
"""Real offline evaluation over the public ARC-AGI-3 games — the official SDK score.

Plays each public game continuously (real protocol) with a chosen agent and reports the
*authoritative* competition score computed by the SDK scorecard (no synthetic data, no
hand-rolled RHAE, no fallback). This is the number a submission of the same model/planner
will reproduce against the private gateway.

Examples:
    python scripts/eval_real.py --planner random                       # score floor
    python scripts/eval_real.py --planner mcts --ckpt checkpoints/kaggle_v16/world_model.pt
    python scripts/eval_real.py --planner cem  --ckpt ... --games ls20,ar25 --max-actions 120 --tta
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
os.environ.setdefault("OPERATION_MODE", "offline")

import torch  # noqa: E402

from arcjepa.config import Config, dev_config  # noqa: E402
from arcjepa.env.arc_env import ArcEnv  # noqa: E402
from arcjepa.agents.base_agent import run_game  # noqa: E402
from arcjepa.agents.random_agent import RandomAgent  # noqa: E402
from arcjepa.metrics.official_score import scorecard_to_report, game_result_to_score  # noqa: E402
from arcjepa.utils import get_device  # noqa: E402


def load_world_model(ckpt: str):
    from arcjepa.models.world_model import WorldModel
    state = torch.load(ckpt, map_location="cpu")
    cfg = Config.from_dict(state["config"])
    model = WorldModel(cfg)
    model.load_state_dict(state["model"], strict=False)  # LoRA adapters added at agent init
    return model, cfg


def build_agent(planner: str, ckpt: str | None, device_str: str, ac_ckpt: str | None = None):
    if planner == "random":
        cfg = dev_config()
        return RandomAgent(cfg.action, seed=0), cfg
    if not ckpt or not os.path.exists(ckpt):
        raise SystemExit(
            f"planner={planner!r} needs a trained world-model checkpoint, but --ckpt={ckpt!r} "
            "was not found. Train one (scripts/train_all.py) or use --planner random for the "
            "baseline. Refusing to evaluate an untrained model (that would be a fake score)."
        )
    from arcjepa.agents import JEPAAgent
    from arcjepa.planning.actor_critic import Actor
    model, cfg = load_world_model(ckpt)
    device = get_device(cfg.device if device_str == "auto" else device_str)
    actor = None
    if planner == "ac":
        if not ac_ckpt or not os.path.exists(ac_ckpt):
            raise SystemExit(
                f"planner='ac' needs a trained actor (--ac-ckpt), but {ac_ckpt!r} was not found. "
                "Train it (scripts/train_all.py stage 'ac') — refusing an untrained policy."
            )
        actor = Actor(cfg.encoder.dim, cfg.action)
        actor.load_state_dict(torch.load(ac_ckpt, map_location="cpu")["model"])
        actor = actor.to(device)
    return JEPAAgent(model, cfg, device, planner=planner, actor=actor), cfg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--planner", default="random", choices=["random", "cem", "mcts", "ac"])
    ap.add_argument("--ckpt", default=None, help="world-model checkpoint (.pt) for non-random planners")
    ap.add_argument("--ac-ckpt", default=None, help="actor-critic checkpoint (.pt) for --planner ac")
    ap.add_argument("--games", default=None, help="comma-separated game ids (default: all public games)")
    ap.add_argument("--max-actions", type=int, default=200, help="per-game action budget")
    ap.add_argument("--tta", action="store_true", help="enable per-game LoRA test-time adaptation")
    ap.add_argument("--environments-dir", default=None, help="override the game files directory")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="eval_report.json")
    args = ap.parse_args()

    agent, cfg = build_agent(args.planner, args.ckpt, args.device, args.ac_ckpt)
    env = ArcEnv(cfg.grid, cfg.action, environments_dir=args.environments_dir,
                 scorecard_tags=["arcjepa-eval", args.planner])
    games = [g.strip() for g in args.games.split(",")] if args.games else env.available_games
    print(f"== real eval | planner={args.planner} | {len(games)} games | budget={args.max_actions} ==")

    per_game = {}
    for gid in games:
        t0 = time.time()
        res = run_game(env, agent, gid, max_actions=args.max_actions,
                       adapt_every=(20 if args.tta else 0))
        info = env.environment_info(gid)
        baselines = list(info.baseline_actions) if (info and info.baseline_actions) else []
        approx = game_result_to_score(res, baselines) if baselines else {"score": 0.0}
        dt = time.time() - t0
        per_game[gid] = {
            "won": res.won, "levels_completed": res.levels_completed,
            "actions": res.actions_used, "resets": res.resets,
            "approx_official_score": round(float(approx.get("score", 0.0)), 2),
            "sec": round(dt, 2), "ms_per_action": round(1000 * dt / max(res.actions_used, 1), 1),
        }
        print(f"  {gid:>5}: levels {res.levels_completed:>2} | actions {res.actions_used:>4} | "
              f"won={res.won} | score~{per_game[gid]['approx_official_score']:>6} | "
              f"{per_game[gid]['ms_per_action']:>6} ms/act")

    report = scorecard_to_report(env.close_scorecard())  # authoritative SDK score
    report["per_game_run"] = per_game
    report["meta"] = {"planner": args.planner, "ckpt": args.ckpt, "tta": args.tta,
                      "max_actions": args.max_actions, "num_games": len(games)}
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n== OFFICIAL SDK score: {report['official_score']} "
          f"(mean over {report['total_environments']} games, RHAE^2*100 scale) ==")
    print(f"   levels {report['total_levels_completed']}/{report['total_levels']} | "
          f"actions {report['total_actions']} | report -> {args.out}")


if __name__ == "__main__":
    main()
