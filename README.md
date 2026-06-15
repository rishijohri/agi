# arcjepa — JEPA world-model agent for ARC-AGI-3

> **New here (or a fresh session)?** Start with **[instructions.md](instructions.md)** — orientation,
> current state, how to run, the improvement loop, and hard-won gotchas. Open gaps: [docs/GAPS.md](docs/GAPS.md).


A research-grounded scaffold for the **ARC Prize 2026 / ARC-AGI-3** competition, built around a
**JEPA latent world model** (V-JEPA 2-AC style) with planning, intrinsic exploration, and per-game
test-time adaptation. See **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** for the design rationale
and how every component ties to the competition, and **[PLAN.md](PLAN.md)** for the roadmap,
metrics, and rules.

## Why this design (1 paragraph)
ARC-AGI-3 is *interactive*: explore an unknown 64×64 grid game, infer the goal, and act efficiently
(score is action-efficiency, squared). We learn a **latent world model**: a discrete-grid encoder
pretrained with JEPA self-supervision, an **action-conditioned predictor** that rolls the world forward
in latent space, and a **planner** (CEM-MPC + MCTS) driven by **intrinsic motivation** early and
**value/goal** later — then **adapt per-game at test time**. Everything is measured (see `metrics/`).

## Install
```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # or: pip install -r requirements.txt
```
Apple Silicon (M-series) uses the **MPS** backend automatically; CUDA and CPU are also supported
(`arcjepa.utils.device.get_device()`). **Compute model:** iterate locally on MPS; do heavy
pretraining on **Kaggle GPU notebooks** (free quota; pretraining compute is uncapped per the rules),
then ship weights as a Kaggle Dataset — the scored submission runs offline within the runtime limit.

## Quickstart (Phase 0 → 1)
```bash
# 0. Sanity-check the model + metrics on synthetic data (no SDK / no network needed)
pytest

# 1. baseline + loop/RHAE sanity
python scripts/run_agent.py --agent random --episodes 3 --mock

# 2. generate procedural training data (no SDK / no network needed)
python scripts/collect_trajectories.py --env synthetic --games 50 --levels 8 --out data/replay.pt

# 3. self-supervised JEPA pretraining on it
python scripts/pretrain_jepa.py --config configs/dev.yaml --data data/replay.pt

# 4. train the action-conditioned world model (warm-started from JEPA)
python scripts/train_world_model.py --config configs/dev.yaml --data data/replay.pt --jepa-ckpt checkpoints/jepa.pt

# 5. evaluate (representation + world-model metrics)
python scripts/evaluate.py --config configs/dev.yaml

# 6. run the world-model agent (MCTS planner + online test-time adaptation)
python scripts/run_agent.py --agent jepa --planner mcts --tta --env synthetic --games 3 --levels 4

# 7. (optional) train the imagination actor-critic, then act with --planner ac
python scripts/train_actor_critic.py --wm-ckpt checkpoints/world_model.pt --data data/replay.pt
```

## Train on Kaggle GPU — headless (no browser code-pasting)
```bash
pip install -e ".[kaggle]"                         # needs ~/.kaggle/kaggle.json (one-time)
python scripts/kaggle_launch.py --jepa-steps 15000 --wm-steps 25000 --ac-steps 8000
python scripts/kaggle_monitor.py --watch           # poll, then download checkpoints + metrics
```
Uploads the repo as a private dataset, pushes a GPU kernel running `scripts/train_all.py`
(collect → JEPA → world-model → actor-critic), checkpoints every N steps to the kernel output.
Live loss curves via `--wandb` (run `wandb login` locally; the key is injected into the private kernel). Full details +
the real-time capability matrix: [kaggle/README.md](kaggle/README.md). Run the same pipeline
locally with `python scripts/train_all.py --out-dir checkpoints`.

## Status — REAL ARC-AGI-3 SDK integrated, no stubs (verified on MPS, `pytest` = 46 green)
> **Runs on the real benchmark** (not synthetic-only): binds the official `arc_agi`/`arcengine` SDK,
> plays the 25 public games offline, scores with the SDK's own calculator, and submits through the
> ARC-AGI-3-Agents gateway. First real scores: random **0.351**, AC model **0.089** (RHAE²·100, 25 games)
> — the model needs the full GPU run to beat the floor. See [docs/experiments/iteration-03.md](docs/experiments/iteration-03.md).
> Real eval: `python scripts/eval_real.py --planner random` (then `--planner ac --ckpt … --ac-ckpt …`).

Every component is real code, not a placeholder:
- **Model:** discrete-grid ViT encoder (+EMA target), JEPA predictor, action-conditioned
  world-model dynamics, and reward / value / termination / action-effect / **policy** heads.
- **Training:** I-/V-JEPA self-supervised pretraining, action-conditioned world-model training
  (teacher-forcing + rollout + reward/term/effect + policy-BC), masking / EMA / VICReg losses.
- **Data engine:** procedural generator (`env/synthetic.py`) — 6 game families with oracle
  solvers and a train / eval-IID / **eval-OOD** (held-out family) split; compact replay buffer.
- **Planning & control:** **CEM-MPC**, **MuZero-style latent MCTS**, **Dreamer-style imagination
  actor-critic** (+ `ACPlanner`), intrinsic motivation (novelty / disagreement / curiosity).
- **Adaptation:** reversible per-game **LoRA test-time adaptation** (online within the budget).
- **Env + submission:** `ArcEnv` SDK binding (injectable client → mapping unit-tested offline),
  evaluation harness with generalization-gap reporting, and the offline Kaggle entrypoint.

The official `arc_agi`/`arcengine` SDK is now bound for real and exercised **offline** against the
25 downloaded public games (`env/arc_env.py`, tested in `tests/test_arc_env.py`); the only thing
that needs the network is the *online* leaderboard gateway during a scored submission.

## Layout
`src/arcjepa/{env,models,training,planning,agents,adaptation,metrics,utils}` — see PLAN.md §8.

## License
MIT-0 (prize eligibility requires permissive OSS — verify on the Kaggle rules tab).
