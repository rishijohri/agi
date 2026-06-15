# instructions.md — pick up this project fast

Onboarding for a fresh session. Read this first, then the linked docs as needed.

## What this is
**arcjepa** — a JEPA latent **world-model agent** for the **ARC Prize 2026 / ARC-AGI-3** competition
(interactive 64×64 grid games; scored by **RHAE** = action-efficiency, squared, on *unseen* games).
Python package `arcjepa` (src layout). The strategy is a deliberate **neural-JEPA bet** (no symbolic
fallback for v1).

## Read-first doc map
| Doc | What it gives you |
|---|---|
| **this file** | orientation, how to run, the improvement loop, gotchas |
| [PLAN.md](PLAN.md) | full plan, metrics definitions, competition rules, phase gates |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | the design + why each piece ties to ARC-AGI-3 |
| [docs/EXPERIMENT_LOG.md](docs/experiments/EXPERIMENT_LOG.md) | chronological runs + results (append per run) |
| [docs/experiments/iteration-NN.md](docs/experiments/) | per-iteration findings + ranked next steps |
| [docs/GAPS.md](docs/GAPS.md) | **what's NOT done** / simplified / unwired (audit) |
| [kaggle/README.md](kaggle/README.md) | headless Kaggle GPU training details |

## Current state (2026-06-15, after iteration-03 — REAL SDK integrated)
- **Code:** complete + runnable, **no stubs**. `pytest` = **46 green** (`source .venv/bin/activate && PYTHONPATH=src pytest`).
- **Now runs on the REAL benchmark** (not synthetic-only): binds the official `arc_agi`/`arcengine`
  SDK, plays the **25 real public games** offline, scores with the SDK's own calculator, and runs the
  submission through the real ARC-AGI-3-Agents framework. See [iteration-03.md](docs/experiments/iteration-03.md).
- **First real scores** (official SDK, RHAE²·100, mean over 25 games): **random = 0.351**;
  AC model (a 150-step *dev-scale* train on real+procedural) = 0.089 — **not yet competent**.
- **Planner latency** (gates the runtime budget): CEM ≈ 16.7 s/action (too slow) vs **AC ≈ 9 ms/action**
  → the amortized actor is the submission planner; CEM/MCTS are offline only.
- **The one thing left for a good score:** a **full Kaggle GPU training run on real+procedural data**
  (the local dev train is too small to beat the random floor). See iteration-03 §5 P0.
- Real game files live in `data/competition/` (downloaded from the Kaggle competition data, ~42 MB).

## Environment & setup
- Dev machine: **Apple M3 (MPS, no CUDA)**, Python 3.13. Train on **Kaggle GPU** (P100).
- `source .venv/bin/activate` (has torch, kaggle, wandb, sklearn). If fresh: `pip install -e ".[dev,kaggle]"`.
- Credentials already configured: Kaggle (`~/.kaggle/kaggle.json`, user `rishijohri`), W&B
  (`~/.netrc`, project `coolrishi-johri-indian-institute-of-technology/arcjepa`).
- Code is device-agnostic (`arcjepa.utils.device.get_device()`): CUDA → MPS → CPU.

## Run locally (fast iteration on M3)
```bash
pytest                                                        # 41 tests
python scripts/train_all.py --out-dir /tmp/smoke --games 2 --levels 2 \
   --jepa-steps 5 --wm-steps 5 --stages collect,jepa,wm,eval --eval-games 1 --eval-levels 1
```
`train_all.py` runs collect → JEPA → world-model → (actor-critic) → **eval** (Phase-2 gate + RHAE),
writing checkpoints + `metrics.jsonl` + `eval_report.json` + `manifest.json`.

## Real ARC-AGI-3 data / eval / submission (the REAL pipeline — no synthetic, no fakes)
```bash
# one-time: install the SDK from the competition wheels + download the game files
pip install --no-index --no-deps --find-links data/competition/arc_agi_3_wheels arcengine arc-agi
pip install 'matplotlib>=3.7' 'flask>=3.0'            # arc_agi import deps (gateway/rendering)
kaggle competitions download -c arc-prize-2026-arc-agi-3 -p data/competition && \
  (cd data/competition && unzip -o -q arc-prize-2026-arc-agi-3.zip)

# REAL eval over the 25 public games -> official SDK score (the number a submission reproduces)
python scripts/eval_real.py --planner random --max-actions 60                  # floor (~0.351)
python scripts/eval_real.py --planner ac --ckpt <wm>.pt --ac-ckpt <ac>.pt      # trained model (fast)

# collect REAL trajectories for training; merge into train_all
python scripts/collect_trajectories.py --env arc --reps 8 --out data/replay_arc.pkl
python scripts/train_all.py --config configs/kaggle.yaml --out-dir checkpoints/realN \
   --extra-data data/replay_arc.pkl --stages collect,jepa,wm,ac

# submission: notebooks/my_agent.py + notebooks/kaggle_submission.py run on the gateway
#   (attach: competition data + arcjepa src dataset + trained-weights dataset; Internet OFF, GPU)
```

## Train on Kaggle GPU (headless — no browser)
```bash
# full re-upload (REQUIRED whenever src/ or scripts/ changed) + launch + live W&B
python scripts/kaggle_launch.py --config configs/kaggle.yaml --wandb \
   --games 150 --levels 8 --jepa-steps 10000 --wm-steps 12000 \
   --stages collect,jepa,wm,eval --eval-games 2 --eval-levels 2 --eval-actions 24 --ckpt-every 1000
python scripts/kaggle_monitor.py --watch --out checkpoints/<run-name>   # poll + auto-download
```
Use `--skip-data` to re-push the kernel **only** when src/scripts/config are unchanged (faster).

## The improvement loop (how to do the next iteration)
1. **Train** a run on Kaggle (above); download results to `checkpoints/<run>/`.
2. **Review** (cheap Haiku agents gather; you decide):
   `Workflow({scriptPath: ".../workflows/scripts/arc-metrics-review-*.js"})` — first point its
   metrics prompt at the new `checkpoints/<run>/` dir (edit the saved script). It returns metrics +
   code + experiment evidence consolidated.
3. **Decide + document:** write `docs/experiments/iteration-NN.md` (findings, why-change, ranked next
   steps tied to RHAE) and append a row to `EXPERIMENT_LOG.md`.
4. **Execute** the top changes, `pytest` + a local `train_all` smoke, then relaunch. Repeat.
> The current open iteration is **[iteration-02](docs/experiments/iteration-02.md)** (not yet executed).

## Critical gotchas (hard-won — don't re-debug these)
- **Kaggle dataset versioning race:** `datasets create` on an existing slug is a no-op, and
  `datasets status` reports the *old* version "ready". The launcher now **versions-first** + writes a
  **`VERSION.txt` sentinel** and polls until the token matches before pushing the kernel. After any
  src/scripts change, do a **full upload** (not `--skip-data`); confirm by downloading a file back.
- **P100 vs torch:** Kaggle's torch (2.10/cu128) dropped Pascal/sm_60 → `kaggle/kaggle_entry.py`
  auto-installs `torch 2.5.1+cu121` and re-execs. Needs kernel internet (on by default).
- **W&B on Kaggle:** Kaggle Secrets do **not** reach API-pushed kernels. The launcher injects the
  W&B key from your local `~/.netrc` into the **private** kernel (never the repo).
- **WM memory:** P100 has no flash-attn → world model uses `batch 16` / `max_context 8`; JEPA/AC use
  `batch 64`. Don't raise WM batch/context without checking memory.
- **MPS:** `torch.linalg.svdvals` is unimplemented on MPS → RankMe computes its SVD on CPU.
- **kaggle_entry bakes** run-args + config + W&B key into the kernel code at push time (avoids the
  dataset race for those); only the bulk `src/`/`scripts/` ride in the dataset.

## Immediate next action
The real pipeline is done (iteration-03); the only thing between us and a score above the random
floor is **competence**. Run the **full Kaggle GPU training on real+procedural data** with the AC
stage (pre-collect real trajectories → `--extra-data`, configs/kaggle.yaml), download the ckpts, then
`scripts/eval_real.py --planner ac` to confirm the official score **> 0.351**, and submit. See
[iteration-03.md](docs/experiments/iteration-03.md) §5 P0.
