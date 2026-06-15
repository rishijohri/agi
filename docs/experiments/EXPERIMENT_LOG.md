# Experiment Log — arcjepa

Chronological record of training runs and their outcomes. **Append a row per run.** Each model
*improvement iteration* gets its own `docs/experiments/iteration-NN.md` that references this log.

Data locations: downloaded run artifacts live under `checkpoints/<run-dir>/` —
`metrics.jsonl` (our log), `<stage>/wandb/.../files/wandb-summary.json` (W&B final values),
`manifest.json` (stages completed), `arcjepa-train.log` (kernel log). Live curves:
W&B project `coolrishi-johri-indian-institute-of-technology/arcjepa`.

## Environment
- Train: Kaggle GPU kernel, **Tesla P100 (16 GB, sm_60)**, offline-style. Torch in the Kaggle image
  is `2.10+cu128` which dropped Pascal → `kaggle_entry.py` installs `torch 2.5.1+cu121` and re-execs.
- Configs: `configs/dev.yaml` (tiny, CPU/MPS), `configs/kaggle.yaml` (P100-sized: enc dim 384/depth 8,
  `patch_size 8` → 64 tokens), `configs/full.yaml` (too heavy for P100 — not used).

## Infrastructure milestones (resolved; now baked into the launch tooling)
| Issue | Fix |
|---|---|
| Dataset not ready when kernel starts (mount empty) | `kaggle_launch._wait_ready` polls until "ready" |
| Dataset mounts at `/kaggle/input/datasets/<owner>/<slug>` | `kaggle_entry._find_root` os.walks to find `scripts/train_all.py` |
| `--config` path didn't resolve | resolve against discovered ROOT |
| P100 sm_60 vs torch 2.10 ("no kernel image") | install `torch 2.5.1+cu121` + `os.execv` re-exec |
| Stale `run_args.json` (dataset versioning race) | **bake run-args into the kernel code** at push time |
| Kaggle Secrets don't reach API-pushed kernels | **local W&B key injection** (`wandb login` → `~/.netrc` → kernel) |
| `configs/kaggle.yaml` missing from mounted dataset | **bake config contents into the kernel code** |
| WM CUDA OOM (batch 48, ~780-token block-causal attn; P100 has no flash-attn) | `batch_size 48→16`, `max_context 12→8`, `expandable_segments` |
| **Dataset frozen since first upload** — `kaggle datasets create` on an existing slug exits 0 without updating, so the launcher's create-first logic NEVER ran `version`; code/config were silently stale for every "full upload" (config-baking had masked it for config only) | launcher now **versions-first** (create only if 404) + writes a **`VERSION.txt` content-sentinel** and polls `datasets download -f VERSION.txt` until the token matches before pushing the kernel |

## Runs
| Run | Config / scale | Stages reached | Outcome | Key result / artifact |
|---|---|---|---|---|
| Local smoke | dev (CPU/MPS) | collect→jepa→wm→ac | OK | pipeline verified; `pytest` 38 green |
| Kaggle dev validation | dev, jepa/wm/ac = 100/100/50 | **all (done)** | ✅ COMPLETE | jepa 0.94→0.07, wm tf 0.90→0.06; `checkpoints/kaggle_out/` |
| Kaggle W&B confirm | dev, 100/100/50, `--wandb` | all (done) | ✅ COMPLETE | W&B live confirmed (3 runs synced); `checkpoints/kaggle_out/` |
| **Full run #1** | **kaggle, jepa 10000** | collect→**jepa** | ❌ OOM in WM | **JEPA 10k completed** (200 pts): loss 0.94→**0.101**, RankMe 9.6→3.9(step 50)→**7.25** (peak 7.56), feature_std **0.54**, off_diag_cov **25.74**, ema_m≈1.0; 408k transitions / 6k episodes. → `checkpoints/kaggle_full/jepa/`; WM OOM'd |
| Full run #2 (v13) | kaggle, batch 16 / ctx 8 | collect→jepa→wm(running) | 🛑 STOPPED (superseded) | Iteration-01 decision: uninstrumented (no gate/RHAE) + pre-fix config → stopped, not finished |
| Run #3 (v14, v15) | iteration-01 fixes attempted | — | ❌ FAILED (frozen dataset) | kernel ran the OLD `train_all.py` (rejected `--eval-games`) — exposed the frozen-dataset bug above |
| **Run #4 (v16, iteration-01 fixes)** | kaggle.yaml: batch 64/16, **VICReg var=cov=1.0**, cosine LR; +eval stage; corrected dataset | collect→jepa→wm→eval | ✅ **COMPLETE** | **VICReg win: RankMe 7.25→346.8, off_diag_cov 25.7→0.12, feature_std→0.66**. WM: tf_loss→0.076, roll→0.076, reward_mae~2e-5, term_acc 1.0; effect_loss 0.49 & policy_loss 1.53 plateau. Gate(iid): 1-step cos_err 0.088, **H\*=5 ✓**; ood cos_err 0.179, H\*=3. **First RHAE: iid 0.006 (success 5%) / ood 0**; gap 0.006. Decoder per_cell_exact ~0.047 (≈random — decoder untrained). → `checkpoints/kaggle_v16/` |

## 2026-06-15 — iteration-03: REAL ARC-AGI-3 SDK integrated (synthetic→real pivot)
Everything before this ran on the procedural synthetic generator with a hand-rolled RHAE and an
`arc_env.py` bound to a non-existent API; the submission silently faked a synthetic score. Now:

| Milestone | Result |
|---|---|
| Real SDK bound (`arc_agi`/`arcengine` from competition wheels) + 25 public games offline | ✅ verified (pytest 46) |
| Official SDK scoring (`EnvironmentScoreCalculator`, RHAE²·100) via `scripts/eval_real.py` | ✅ |
| **Real score — random baseline** (25 games, budget 60) | **0.351** (won cd82, sp80 by luck) |
| **Real score — AC model** (150 *dev-step* train on real+procedural, budget 60) | **0.089** (not yet competent) |
| Planner latency | CEM **16.7 s/act** vs AC **9 ms/act** → AC is the submission planner |
| Real trajectory collection + merge into training (`--env arc`, `--extra-data`) | ✅ |
| Submission re-platformed onto ARC-AGI-3-Agents gateway + offline dry-run | ✅ |
| Model fixes: decoder trains (detached CE), `effect_loss` weighted BCE; all planners action-masked | ✅ |
| Silent fallbacks removed (eval/submission refuse untrained; training noise-fallback opt-in) | ✅ |

**iteration-03b (same day):** closed ALL remaining low-value gaps — tube masking (U1), repr probes
(U2), disagreement/curiosity (A3), self-goals (P1), DreamerV3 two-hot+target critic (P2), wd
schedule (P3), MCTS coord refine (P4), sane full_config (P5), disk replay (R1), +tests (pytest 57).
Enabled in configs/kaggle.yaml.

**Real Kaggle GPU run LAUNCHED (kernel v17, RUNNING):** stages collect,jepa,wm,ac on real+procedural
data (22k real transitions shipped via `--extra-data data/replay_arc.npz`), configs/kaggle.yaml,
W&B live, ckpt-every 1000. On completion → download to `checkpoints/kaggle_real1/`, run
`scripts/eval_real.py --planner ac` to confirm score > 0.351, then submit via the gateway notebook.

## Open signals to investigate (as of this log)
- **JEPA RankMe collapse hint:** in short dev runs RankMe fell sharply (~14→4). The full 10k-step JEPA
  run (`checkpoints/kaggle_full/jepa/metrics.jsonl`, 200 points) is the authoritative curve to judge
  whether the representation collapses at scale, and whether `feature_std`/`off_diag_cov` corroborate.
- **World model unverified at scale:** WM/AC have only run at dev scale (tiny) + the in-progress v13.
  Rollout error vs horizon, exact-match, reward/term accuracy at the real config are not yet measured.
- **No agent-level metrics yet:** RHAE / success / generalization-gap on synthetic eval not yet run
  with a trained model (the planners have only been smoke-tested with untrained weights).
