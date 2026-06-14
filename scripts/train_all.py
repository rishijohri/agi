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
from arcjepa.planning.actor_critic import Actor, Critic, train_actor_critic
from arcjepa.training.jepa_pretrain import pretrain
from arcjepa.training.world_model_train import train_world_model
from arcjepa.utils import get_device, set_seed, save_checkpoint, load_checkpoint, Logger


def collect(cfg, games, levels, max_actions):
    ids = make_game_ids(TRAIN_FAMILIES, games, 0)
    env = SyntheticArcEnv(cfg.grid, cfg.action, ids)
    agent = FrameChangeAgent(cfg.action)
    buf = ReplayBuffer()
    for gid in ids:
        for lvl in range(levels):
            buf.add_episode(run_episode(env, agent, gid, max_actions, level=lvl).transitions)
    return buf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="YAML config (else dev_config)")
    ap.add_argument("--out-dir", default="checkpoints")
    ap.add_argument("--stages", default="collect,jepa,wm,ac")
    ap.add_argument("--data", default=None, help="reuse an existing replay buffer (skip collect)")
    ap.add_argument("--games", type=int, default=30)
    ap.add_argument("--levels", type=int, default=8)
    ap.add_argument("--max-actions", type=int, default=120)
    ap.add_argument("--jepa-steps", type=int, default=0, help="0 => use config max_steps")
    ap.add_argument("--wm-steps", type=int, default=0)
    ap.add_argument("--ac-steps", type=int, default=2000)
    ap.add_argument("--ckpt-every", type=int, default=500)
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
        buf = collect(cfg, args.games, args.levels, args.max_actions)
        with open(replay_path, "wb") as f:
            pickle.dump(buf, f)
        print(f"[collect] {len(buf)} transitions, {buf.num_episodes} episodes "
              f"({time.perf_counter()-t0:.1f}s) -> {replay_path}")
        _stamp("collect", transitions=len(buf), episodes=buf.num_episodes, path=replay_path)
    else:
        raise SystemExit("no data: pass --data or include 'collect' in --stages")

    rng = np.random.default_rng(args.seed)

    def frame_iter():
        frames = buf.all_frames()
        while True:
            idx = rng.integers(0, len(frames), size=cfg.train.batch_size)
            yield torch.as_tensor(frames[idx])

    jepa_path = os.path.join(args.out_dir, "jepa.pt")
    wm_path = os.path.join(args.out_dir, "world_model.pt")
    ac_path = os.path.join(args.out_dir, "actor_critic.pt")

    # 2. JEPA pretrain -------------------------------------------------------
    if "jepa" in stages:
        if args.jepa_steps:
            cfg.train.max_steps = args.jepa_steps
        pretrain(cfg, data_iter=frame_iter(), run_dir=os.path.join(args.out_dir, "jepa"),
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
        actor, critic = Actor(cfg.encoder.dim, cfg.action).to(device), Critic(cfg.encoder.dim).to(device)
        frames = buf.all_frames()

        def ac_sampler():
            idx = rng.integers(0, len(frames), size=min(32, cfg.train.batch_size))
            with torch.no_grad():
                return model.encode(torch.as_tensor(frames[idx]).to(device))

        logger = Logger(os.path.join(args.out_dir, "ac"), use_wandb=args.wandb,
                        config=cfg.to_dict())
        train_actor_critic(model, actor, critic, ac_sampler, cfg.plan, steps=args.ac_steps,
                           log_every=cfg.train.log_every, logger=logger)
        logger.close()
        save_checkpoint(actor, cfg, ac_path, critic=critic.state_dict())
        print(f"[ac] saved {ac_path}")
        _stamp("ac", path=ac_path, steps=args.ac_steps)

    _stamp("done")
    print(f"[done] artifacts in {args.out_dir}: {sorted(os.listdir(args.out_dir))}")


if __name__ == "__main__":
    main()
