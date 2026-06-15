# Iteration 02 — Findings & Next Steps

- **Date:** 2026-06-15
- **Status:** analysis complete; **execution pending go** (each run uses GPU quota).
- **Evidence basis:** `arc-metrics-review` workflow (run `wf_d084fe8e-87b`, Haiku gather → consolidate)
  over **run v16** (`checkpoints/kaggle_v16/`, the first fully-instrumented full run) vs v12.
- **Prior:** [iteration-01.md](iteration-01.md) (fixed representation collapse + added instrumentation),
  [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md).

> **Decision in one paragraph.** Iteration-01 worked: VICReg fixed the representation
> (**RankMe 7.25 → 346.8**, off_diag_cov 25.7 → 0.12) and the world model now trains and **passes the
> iid Phase-2 gate** (1-step cos-err 0.088, H\*=5, reward_mae ~2e-5, term_acc 1.0). But the **agent is
> the bottleneck now**: RHAE is **0.006 iid / 0 ood** (success 5% / 0%) — a good world model that the
> controller can't convert into action efficiency. So iteration-02 pivots from representation/WM to
> **closing the agent loop**: train the actor-critic (it was skipped), evaluate with **MCTS** + a real
> action budget + intrinsic motivation, and turn on **TTA for the OOD gap**. Two diagnostics are also
> broken and must be fixed to see clearly: the **decoder is untrained** (so per-cell exact-match is
> meaningless) and **`effect_loss` plateaus** (likely class imbalance). Do **not** touch VICReg/JEPA —
> it's working; tuning it now is premature.

---

## 1. What v16 shows (the phase transition)

| Signal | v12 (iter-00) | v16 (iter-01 fixes) | Read |
|---|---|---|---|
| JEPA RankMe (/384) | 7.25 | **346.8** | ✅ collapse fixed by VICReg |
| off_diag_cov | 25.7 | **0.12** | ✅ features decorrelated |
| WM tf_loss / roll_loss | OOM | **0.076 / 0.076** | ✅ WM trains at scale |
| Gate iid: 1-step cos-err / H\* | — | **0.088 / 5** | ✅ **iid Phase-2 gate passed** |
| Gate ood: cos-err / H\* | — | 0.179 / 3 | ⚠️ OOD degrades (+34% err, shorter horizon) |
| reward_mae / term_acc | — | 2e-5 / 1.0 | ✅ reward & termination heads excellent |
| **Agent RHAE iid / ood** | — | **0.006 / 0** | ❌ **the bottleneck** |
| effect_loss / policy_loss | — | 0.488 / 1.53 | ⚠️ both plateau (not learning) |
| decoder per-cell exact | — | 0.047 (≈random) | ⚠️ decoder untrained → metric meaningless |

**The bottleneck moved from the world model to the agent.** A near-perfect 1-step model + RHAE≈0 means
planning/policy/exploration — not representation — is what's blocking score. This is exactly the
Phase-2→Phase-3 transition iteration-01 anticipated.

## 2. Findings
- **F1 — iteration-01 was a clean win.** VICReg + cosine LR + batch-64 produced a near-full-rank
  representation and a world model that passes the iid gate. **Keep these; don't re-tune VICReg/JEPA.**
- **F2 — the agent can't exploit the good model (RHAE≈0).** Three compounding causes: (a) the
  **actor-critic was skipped** (no learned policy); (b) eval used **CEM only** with a tiny **24-action**
  budget per level; (c) sparse reward + (likely) no active intrinsic drive → the planner rarely finds
  reward. RHAE 0.006 on 2×2 eval games is also statistically noisy.
- **F3 — OOD generalization is weak** (cos-err +34%, H\* 5→3 on the held-out `gravity` family) — the
  competition's #1 risk, and **TTA (built, never exercised) is the intended fix**.
- **F4 — two diagnostics are broken:** the **decoder is never trained** (eval-only, random weights), so
  `per_cell_exact ≈ random` tells us nothing about latent spatial content; and **`effect_loss` plateaus
  at 0.488** (reward/term went to ~0), almost certainly **class imbalance** (most actions don't change
  the frame → BCE stuck predicting "no change").
- **F5 — process:** the workflow's metrics agent now works (flattened schema). Remaining gaps: no AC
  logs, rollout only to t7, no per-planner/per-action breakdown.

## 3. Ranked next steps (decisions)

### P0 — Close the agent loop (move RHAE off the floor — the only thing that matters now)
1. **Train the actor-critic** (stop skipping it) **and evaluate the agent with MCTS**, not just CEM.
   MCTS uses the (good) value/reward/policy heads + tree search; CEM with a weak policy is the floor.
   Eval all three planners (CEM / MCTS / AC-policy) and report RHAE per planner.
2. **Give the agent a real action budget + more eval games** (`eval-actions 24→~80`, `eval-games 2→4`,
   `eval-levels 2→3`) so it can actually solve levels and RHAE is a stable signal.
3. **Activate intrinsic motivation** in planning (novelty/disagreement; `plan.intrinsic_weight`) so the
   agent explores toward reward under sparsity. Confirm `NoveltyMemory` is feeding CEM/MCTS scores.

### P1 — Fix the broken diagnostics + heads (so we can see, and so exploration priors work)
4. **Train the decoder** with a **detached** per-cell cross-entropy aux loss (doesn't shape the latent).
   Turns `per_cell_exact` into a real latent-quality probe and answers "does the latent retain spatial
   detail?" (if a trained decoder still can't reconstruct, the encoder discarded it).
5. **Fix `effect_loss`**: measure the change/no-change class ratio; use **`pos_weight`/weighted BCE**
   (or focal). The action-effect head is the cheap exploration prior (StochasticGoose insight) — it
   must actually learn.

### P2 — OOD generalization (the competition risk)
6. **Turn on per-game TTA in the OOD eval** (`generalization_gap_report(..., tta=True)`) and measure
   whether it closes the iid↔ood gap. This is the first real test of the LoRA TTA module.

### Deferred (with reason)
- **VICReg / JEPA hyperparameter ablation** — it's working (RankMe 347); ablating now is premature
  optimization. Revisit only if a downstream probe shows representation is limiting.
- **policy-head BC quality, supervised CNN baseline, rollout-steps 2→4** — secondary until P0 lifts RHAE.
- The **RankMe step-3750 dip** (11.5→7.8) is per-batch logging noise against a 64→347 trend — benign.

## 4. Success criteria for Iteration 03
- **RHAE iid clearly off the floor** (target: success_iid ≳ 25% and rhae_iid ≫ 0.006) with MCTS + AC +
  intrinsic + a real action budget — proving the good WM is usable for control.
- **A meaningful decoder exact-match** (trained decoder) to confirm latent spatial content.
- **`effect_loss` converging** (≪ 0.488) after the class-imbalance fix.
- **OOD gap measured with vs without TTA** — does TTA help?

## 5. Implementation notes (for execution)
- `train_all.py`: include `ac` in stages; extend `run_full_eval` to loop planners `["cem","mcts","ac"]`
  and report RHAE for each; thread `--eval-actions`/`--eval-games` (already wired) to larger values;
  pass `tta=True` for the ood agent eval.
- `world_model_train.py` `world_model_step`: add a detached decoder CE loss (`model.decode(z.detach())`
  vs `grids`); switch `effect_loss` to `F.binary_cross_entropy_with_logits(..., pos_weight=...)` using
  the batch change-rate.
- `configs/kaggle.yaml`: keep VICReg/LR/batch as-is; `plan.intrinsic_weight` > 0; raise `mcts_simulations`
  only if latency allows (log action latency — `metrics/engineering.measure_action_latency`).

*Re-run review next iteration: `Workflow({scriptPath: ".../arc-metrics-review-*.js"})` against
`checkpoints/kaggle_v17/` (or the next run dir).*
