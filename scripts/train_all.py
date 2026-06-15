"""End-to-end training pipeline in ONE command (PLAN Phases 1-3).

    collect synthetic data -> JEPA pretrain -> world-model train -> actor-critic train

Runs locally (M3/MPS) or inside the Kaggle GPU kernel. Writes all checkpoints + metrics.jsonl
+ manifest.json to --out-dir (use /kaggle/working on Kaggle so they become kernel outputs).

    python scripts/train_all.py --config configs/dev.yaml --out-dir checkpoints \
        --games 30 --levels 8 --jepa-steps 2000 --wm-steps 4000 --ac-steps 2000 --ckpt-every 500

Add --wandb for live dashboards (training kernels have internet; needs WANDB_API_KEY).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import time
import _bootstrap  # noqa: F401

import numpy as np
import torch

from arcjepa.config import Config, dev_config
from arcjepa.env.synthetic import SyntheticArcEnv, make_game_ids, TRAIN_FAMILIES
from arcjepa.env.replay_buffer import ReplayBuffer
from arcjepa.agents import FrameChangeAgent, run_episode
from arcjepa.models.world_model import WorldModel
from arcjepa.planning.actor_critic import Actor, build_critic, train_actor_critic
from arcjepa.training.jepa_pretrain import pretrain
from arcjepa.training.world_model_train import train_world_model
from arcjepa.utils import get_device, set_seed, save_checkpoint, load_checkpoint, Logger


def collect(cfg, games, levels, max_actions, arc_reps=0, arc_dir=None):
    ids = make_game_ids(TRAIN_FAMILIES, games, 0)
    env = SyntheticArcEnv(cfg.grid, cfg.action, ids)
    agent = FrameChangeAgent(cfg.action)
    buf = ReplayBuffer()
    for gid in ids:
        for lvl in range(levels):
            buf.add_episode(run_episode(env, agent, gid, max_actions, level=lvl).transitions)
    if arc_reps > 0:
        # also collect REAL public-game trajectories (offline SDK) when the game files are present
        try:
            from arcjepa.env.arc_env import ArcEnv
            from arcjepa.agents.base_agent import run_game
            aenv = ArcEnv(cfg.grid, cfg.action, environments_dir=arc_dir, scorecard_tags=["collect"])
            n0 = len(buf)
            for gid in aenv.available_games:
                for _ in range(arc_reps):
                    buf.add_episode(run_game(aenv, agent, gid, max_actions).transitions)
            print(f"[collect] +{len(buf) - n0} REAL transitions from "
                  f"{len(aenv.available_games)} public games (x{arc_reps} reps)")
        except Exception as e:
            print(f"[collect] WARNING: real ARC collection skipped ({type(e).__name__}: {e})")
    return buf


def _flatten(d, prefix=""):
    out = {}
    for k, v in (d or {}).items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[key] = float(v)
    return out


def run_full_eval(cfg, model, device, eval_games, eval_levels, eval_actions, out_dir):
    """Phase-2 world-model gate metrics on held-out games + first agent RHAE / generalization gap.

    Produces the measurements iteration-01 flagged as missing: rollout-error-vs-horizon (H*),
    decoder exact-match, reward/termination accuracy, and RHAE on eval_iid vs eval_ood.
    """
    import json
    from arcjepa.env.synthetic import default_splits, SyntheticArcEnv
    from arcjepa.env.replay_buffer import ReplayBuffer
    from arcjepa.agents import FrameChangeAgent, JEPAAgent, run_episode as _run_ep
    from arcjepa.metrics import world_model as wmm
    from arcjepa.evaluation import generalization_gap_report

    model.eval()
    seq_len = cfg.world_model.max_context
    splits = default_splits(n_eval=eval_games)
    report = {}

    # world-model gate metrics on held-out iid + ood data (generalization at the WM level)
    for split in ("eval_iid", "eval_ood"):
        env = SyntheticArcEnv(cfg.grid, cfg.action, splits[split])
        ex = FrameChangeAgent(cfg.action)
        buf = ReplayBuffer()
        for gid in splits[split]:
            for lvl in range(eval_levels):
                buf.add_episode(_run_ep(env, ex, gid, eval_actions, level=lvl).transitions)
        try:
            # adaptive seq length: OOD families (e.g. gravity) have short episodes
            sl = min(seq_len, max((len(ep) for ep in buf._episodes), default=0))
            if sl < 2:
                report[split + "_wm"] = {"error": "episodes too short for WM eval"}
                continue
            b = {k: v.to(device) for k, v in buf.sample_sequences(16, sl).items()}
            wm = {}
            wm.update(wmm.one_step_latent_error(model, b["grids"], b["action_kind"], b["action_xy"]))
            wm.update(wmm.open_loop_rollout_error(model, b["grids"], b["action_kind"], b["action_xy"]))
            wm.update(wmm.decoder_exact_match(model, b["grids"], b["action_kind"], b["action_xy"]))
            wm.update(wmm.reward_termination_accuracy(
                model, b["grids"], b["action_kind"], b["action_xy"], b["reward"], b["done"]))
            report[split + "_wm"] = wm
        except Exception as e:  # e.g. OOD episodes shorter than seq_len
            report[split + "_wm"] = {"error": str(e)}

    # first agent-level RHAE + generalization gap (trained WM + CEM planner)
    try:
        agent = JEPAAgent(model, cfg, device, planner="cem")
        report["agent"] = generalization_gap_report(
            cfg.grid, cfg.action, agent, n_games=eval_games, num_levels=eval_levels,
            max_actions=eval_actions)
    except Exception as e:
        report["agent"] = {"error": str(e)}

    with open(os.path.join(out_dir, "eval_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="YAML config (else dev_config)")
    ap.add_argument("--out-dir", default="checkpoints")
    ap.add_argument("--stages", default="collect,jepa,wm,ac")
    ap.add_argument("--data", default=None, help="reuse an existing replay buffer (skip collect)")
    ap.add_argument("--games", type=int, default=30)
    ap.add_argument("--levels", type=int, default=8)
    ap.add_argument("--max-actions", type=int, default=120)
    ap.add_argument("--arc-reps", type=int, default=0,
                    help="also collect REAL public-game trajectories (N plays/game) if files present")
    ap.add_argument("--arc-dir", default=None, help="ARC-AGI-3 game files dir (for --arc-reps)")
    ap.add_argument("--extra-data", default=None,
                    help="merge a pre-collected replay buffer (e.g. real ARC trajectories) into training")
    ap.add_argument("--jepa-steps", type=int, default=0, help="0 => use config max_steps")
    ap.add_argument("--wm-steps", type=int, default=0)
    ap.add_argument("--ac-steps", type=int, default=2000)
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--eval-games", type=int, default=2, help="games/family for the eval stage")
    ap.add_argument("--eval-levels", type=int, default=2)
    ap.add_argument("--eval-actions", type=int, default=24)
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config) if args.config else dev_config()
    cfg.train.seed = args.seed
    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = get_device(cfg.device)
    stages = set(args.stages.split(","))
    manifest = {"stages": [], "device": str(device), "config": cfg.to_dict()}
    replay_path = os.path.join(args.out_dir, "replay.pkl")

    def _stamp(name, **kv):
        manifest["stages"].append({"stage": name, **kv})
        with open(os.path.join(args.out_dir, "manifest.json"), "w") as f:
            json.dump(manifest, f, indent=2)

    # 1. data ----------------------------------------------------------------
    if args.data:
        with open(args.data, "rb") as f:
            buf = pickle.load(f)
        print(f"[data] loaded {len(buf)} transitions from {args.data}")
    elif "collect" in stages:
        t0 = time.perf_counter()
        buf = collect(cfg, args.games, args.levels, args.max_actions,
                      arc_reps=args.arc_reps, arc_dir=args.arc_dir)
        with open(replay_path, "wb") as f:
            pickle.dump(buf, f)
        print(f"[collect] {len(buf)} transitions, {buf.num_episodes} episodes "
              f"({time.perf_counter()-t0:.1f}s) -> {replay_path}")
        _stamp("collect", transitions=len(buf), episodes=buf.num_episodes, path=replay_path)
    else:
        raise SystemExit("no data: pass --data or include 'collect' in --stages")

    # merge a pre-collected buffer (e.g. real ARC-AGI-3 trajectories collected offline)
    if args.extra_data:
        if args.extra_data.endswith(".npz"):
            extra = ReplayBuffer.load(args.extra_data)
        else:
            with open(args.extra_data, "rb") as f:
                extra = pickle.load(f)
        buf.merge(extra)
        print(f"[data] merged {len(extra)} transitions from {args.extra_data} -> {len(buf)} total")
        _stamp("merge", added=len(extra), total=len(buf), path=args.extra_data)

    rng = np.random.default_rng(args.seed)

    def frame_iter():
        frames = buf.all_frames()
        while True:
            idx = rng.integers(0, len(frames), size=cfg.train.batch_size)
            yield torch.as_tensor(frames[idx])

    def clip_iter():
        # clips [B,T,H,W] for V-JEPA tube masking (cfg.masking.use_tube)
        while True:
            yield buf.sample_sequences(cfg.train.batch_size, cfg.masking.tube_len, rng)["grids"]

    jepa_path = os.path.join(args.out_dir, "jepa.pt")
    wm_path = os.path.join(args.out_dir, "world_model.pt")
    ac_path = os.path.join(args.out_dir, "actor_critic.pt")

    # 2. JEPA pretrain -------------------------------------------------------
    if "jepa" in stages:
        if args.jepa_steps:
            cfg.train.max_steps = args.jepa_steps
        jepa_data = clip_iter() if cfg.masking.use_tube else frame_iter()
        pretrain(cfg, data_iter=jepa_data, run_dir=os.path.join(args.out_dir, "jepa"),
                 ckpt_path=jepa_path, ckpt_every=args.ckpt_every, use_wandb=args.wandb)
        print(f"[jepa] saved {jepa_path}")
        _stamp("jepa", path=jepa_path, steps=cfg.train.max_steps)

    # 3. world model ---------------------------------------------------------
    if "wm" in stages:
        if args.wm_steps:
            cfg.train.max_steps = args.wm_steps
        model = WorldModel(cfg)
        if os.path.exists(jepa_path):
            model.load_state_dict(load_checkpoint(jepa_path)["model"], strict=False)
            print(f"[wm] warm-started from {jepa_path}")
        train_world_model(cfg, sampler=buf.sample_sequences,
                          run_dir=os.path.join(args.out_dir, "wm"), init_model=model,
                          ckpt_path=wm_path, ckpt_every=args.ckpt_every, use_wandb=args.wandb)
        print(f"[wm] saved {wm_path}")
        _stamp("wm", path=wm_path, steps=cfg.train.max_steps)

    # 4. actor-critic --------------------------------------------------------
    if "ac" in stages:
        model = WorldModel(cfg).to(device).eval()
        if os.path.exists(wm_path):
            model.load_state_dict(load_checkpoint(wm_path)["model"], strict=False)
        actor = Actor(cfg.encoder.dim, cfg.action).to(device)
        critic = build_critic(cfg.encoder.dim, cfg.plan).to(device)   # two-hot symlog if plan.value_bins>0

        def ac_sampler():
            # seed imagination from real frames AND return their real actions for BC (Finding 3b)
            b = buf.sample_sequences(min(32, cfg.train.batch_size), 1, rng)
            with torch.no_grad():
                init = model.encode(b["grids"][:, 0].to(device))
            return init, b["action_kind"][:, 0].to(device), b["action_xy"][:, 0].to(device)

        logger = Logger(os.path.join(args.out_dir, "ac"), use_wandb=args.wandb,
                        config=cfg.to_dict())
        train_actor_critic(model, actor, critic, ac_sampler, cfg.plan, steps=args.ac_steps,
                           log_every=cfg.train.log_every, logger=logger)
        logger.close()
        save_checkpoint(actor, cfg, ac_path, critic=critic.state_dict())
        print(f"[ac] saved {ac_path}")
        _stamp("ac", path=ac_path, steps=args.ac_steps)

    # 5. evaluation — Phase-2 gate metrics + first agent RHAE / generalization gap ----------
    if "eval" in stages:
        model = WorldModel(cfg).to(device).eval()
        if os.path.exists(wm_path):
            model.load_state_dict(load_checkpoint(wm_path)["model"], strict=False)
            print(f"[eval] loaded {wm_path}")
        report = run_full_eval(cfg, model, device, args.eval_games, args.eval_levels,
                               args.eval_actions, args.out_dir)
        flat = _flatten(report, "eval/")
        print("[eval] " + "  ".join(f"{k}={v:.4f}" for k, v in flat.items()))
        logger = Logger(os.path.join(args.out_dir, "eval"), use_wandb=args.wandb, config=cfg.to_dict())
        logger.log(0, flat)
        logger.close()
        _stamp("eval", report_path=os.path.join(args.out_dir, "eval_report.json"))

    _stamp("done")
    print(f"[done] artifacts in {args.out_dir}: {sorted(os.listdir(args.out_dir))}")


if __name__ == "__main__":
    main()
