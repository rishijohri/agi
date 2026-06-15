# Known Gaps & Skipped Items (development audit)

Honest audit of what is **not** done / simplified / deferred, as of 2026-06-15 (after run v16).
There are **no leftover `TODO`/`NotImplementedError`/stub markers** — the code is complete in the
sense that everything runs — but several things were intentionally deferred, simplified, or are
implemented-but-not-wired. Severity is by impact on the **competition score**.

Legend: status = `tracked` (already in an iteration/PLAN doc) · `NEW` (surfaced by this audit) ·
`✅ DONE` (closed in iteration-03, 2026-06-15).

---

## ✅ Resolved in iteration-03 (2026-06-15) — the synthetic→real pivot
The "🔴 we have never touched the real benchmark" section below is **largely closed**. We now bind
the real `arc_agi`/`arcengine` SDK, play the **25 real public games** offline, score with the SDK's
own calculator, collect real trajectories, and run the submission through the real ARC-AGI-3-Agents
framework — all verified end-to-end (pytest = 46). See [iteration-03.md](experiments/iteration-03.md).
- **C1 ✅** real SDK binding rewritten + tested (`env/arc_env.py`, `tests/test_arc_env.py`).
- **C2 ✅** submission re-platformed onto the gateway framework + dry-run offline
  (`notebooks/my_agent.py`, `notebooks/kaggle_submission.py`, `arcjepa/submission/`).
- **C3 ✅ (enabled)** real trajectories collected + merged into training (`collect_trajectories.py
  --env arc`, `train_all.py --arc-reps/--extra-data`); transfer now measurable.
- **A4/A5 ✅** decoder trains (detached CE); `effect_loss` weighted BCE.
- **U3 ✅** action latency measured (CEM 16.7 s/act vs **AC 9 ms/act**) — AC is the submission planner;
  all planners now mask to `available_actions`.
- **R3 ✅ (stale)** git is already initialized (commit `335d6c4`); the audit row was outdated.
- **No silent fallbacks ✅** eval/submission refuse untrained weights; training noise-fallback is opt-in.
- First **real** scores: random **0.351**, AC dev-trained model **0.089** (RHAE²·100, 25 games).

## ✅ Resolved in iteration-03b (2026-06-15) — the remaining low-value gaps
All previously-deferred gaps are now implemented + tested (pytest = 57) + validated end-to-end:
- **U1 ✅** temporal tube masking wired into JEPA pretraining (`masking.use_tube` + clip iterator).
- **U2 ✅** representation probes runnable on real games (`scripts/probe_representation.py`; linear+kNN
  game-id probe = 1.0 vs 0.167 chance on a quick check).
- **A3 ✅** MC-dropout disagreement + prediction-error curiosity wired into CEM/agent.
- **P1 ✅** self-generated goals (level-up frame latent → planner proximity bonus).
- **P2 ✅** DreamerV3 two-hot symlog critic + EMA target critic (`plan.value_bins`).
- **P3 ✅** I-JEPA cosine weight-decay schedule (`train.weight_decay_final`).
- **P4 ✅** MCTS ACTION6 coordinate refinement (local CEM, `plan.coord_refine_iters`).
- **P5 ✅** `full_config()` is now a sane large-GPU preset (documented vs the P100 `kaggle.yaml`).
- **R1 ✅** disk-backed replay (`ReplayBuffer.save/load`, mmap) + `collect --env arc --out *.npz`.
- **R2 ✅** direct unit tests for intrinsic / engineering / logging / checkpoint + every new feature.

These refinements are enabled in `configs/kaggle.yaml` for the real run.

**Now in flight:** the full **Kaggle GPU training run on real+procedural data** (real trajectories
shipped via `--extra-data data/replay_arc.npz`) to make the model competent (score > the 0.351
random floor). Then download ckpts, `scripts/eval_real.py --planner ac`, and submit.

---

## ✅ Resolved in iteration-04 (2026-06-15) — code-review fixes to the submitted agent
An external review found the iteration-03 submission was a bare amortized actor (act-only, no online
model use, weak training signal). All verified TRUE; the critical ones are fixed (pytest = 62). See
[experiments/iteration-04.md](experiments/iteration-04.md).
- **F1 ✅** per-game **TTA + observe** now run in the submission (`JepaArcPolicy.observe` forwards to
  the agent; `MyAgent` forms transitions; LoRA TTA every `tta.adapt_every`). The submission is adaptive.
- **F2 ✅** `ACPlanner` does a **1-step world-model lookahead** (`plan.lookahead_samples`) — online MPC
  at ~5–19 ms/action, not a bare actor sample.
- **F3a ✅** the **value head is trained** on TD(λ)-returns of real rewards (was never trained).
- **F3b ✅** the actor is **behavior-cloned on real actions** (`plan.bc_weight`), not only sparse
  imagined reward.
- **F4/F5 (tracked, not fixed):** tube masking is a documented simplification; `patch_size 8` is a
  P100 memory tradeoff — re-measure decoder exactness (now that the decoder trains) before changing it.
All enabled in `configs/kaggle.yaml`.

---

## 🔴 Competition-readiness — [MOSTLY RESOLVED above; original audit kept for history]
Everything to date *had* trained/evaluated on the **synthetic generator only**; iteration-03 fixed this.

| # | Gap | Status | Note / action |
|---|---|---|---|
| C1 | **`ArcEnv` real-SDK binding is UNVERIFIED** | tracked (PLAN §10) — elevate | `env/arc_env.py::_ArcSDKClient` is written against the *documented* `arc-agi` API (`Arcade`/`make`/`action`, FrameData keys) but never run live; the mapping is unit-tested via a fake client, the actual symbols are not confirmed. **Action:** install `arc-agi`, run one real game, fix symbol/keys. |
| C2 | **No scored submission ever attempted** | NEW | `notebooks/kaggle_submission.py` exists but has never run against ARC-AGI-3. Offline runtime limit, real game loop, and scorecard are untested end-to-end. **Action:** dry-run the submission notebook against the public games. |
| C3 | **Synthetic↔real transfer unmeasured** | NEW | The 6 synthetic families approximate ARC-AGI-3 but no correlation to real games is known. **Action:** once C1 works, collect a few real-game trajectories and compare WM error / agent behavior. |
| C4 | **Verify the live Kaggle rules** | tracked (PLAN §10) | runtime (6h vs 12h), submission GPU (P100 vs 2×T4), exact action enum/FrameData schema, public game count. |

---

## 🟠 Agent / model quality (mostly tracked in iteration-02)
| # | Gap | Status |
|---|---|---|
| A1 | Actor-critic skipped in the full run; **agent RHAE ≈ 0** | tracked (iter-02 P0) |
| A2 | Eval used **CEM only** + tiny 24-action budget; **MCTS / AC-policy not yet evaluated** | tracked (iter-02 P0) |
| A3 | **Intrinsic motivation** (`disagreement_bonus`, `prediction_error_curiosity`) not wired into planning (only `NoveltyMemory` feeds CEM) | tracked (iter-02 P0) |
| A4 | **Decoder never trained** → `per_cell_exact` ≈ random (meaningless diagnostic) | tracked (iter-02 P1) |
| A5 | **`effect_loss` plateaus (0.49)** — plain BCE, likely class imbalance | tracked (iter-02 P1) |
| A6 | **OOD generalization gap** (WM cos-err 0.088→0.179); **TTA never exercised** | tracked (iter-02 P2) |

---

## 🟡 Implemented-but-unwired (code exists + often tested, but not in the active path)
| # | Gap | Status |
|---|---|---|
| U1 | **Temporal tube masking** (`make_tube_mask`) — JEPA pretraining is spatial-only (V-JEPA temporal component dormant) | tracked (iter-01) |
| U2 | **Representation probes** `linear_probe_accuracy` / `knn_accuracy` — 0 call-sites; never run to validate features | NEW |
| U3 | **Engineering metrics** `measure_action_latency` / `peak_memory_mb` — 0 call-sites; **action latency never profiled** (critical for the runtime budget) | NEW |
| U4 | **MCTS / ACPlanner** — selectable in `JEPAAgent` but not used in any real eval yet | tracked (iter-02) |
| U5 | **TTA** (`adaptation/ttt.adapt_to_game`) — wired to `JEPAAgent.adapt`, never run in a real loop | tracked (iter-02) |

---

## ⚪ PLAN features simplified / not implemented (vs the design doc)
| # | Gap | Status |
|---|---|---|
| P1 | **Self-generated goals** (encode a winning terminal frame as a goal latent for replanning) — PLAN §3 describes it; **not implemented** (planner maximizes value only) | NEW |
| P2 | **DreamerV3 refinements** — no **symlog/two-hot** reward/value heads; **no target (EMA) critic** in actor-critic (plain L1/MSE + single critic) | NEW |
| P3 | **I-JEPA weight-decay schedule** (0.04→0.4) — using fixed `weight_decay` instead | NEW |
| P4 | **MCTS coordinate refinement for ACTION6** — uses a coarse `click_grid²` macro-action set only; no CEM-over-coords fine placement | NEW |
| P5 | **`full_config()`** is defined but unusable on P100 (OOM/too slow) — effectively dead; `kaggle.yaml` is the real config | NEW |
| P6 | **Hierarchical / H-JEPA, program-synthesis hybrid** — explicitly out of scope for v1 (PLAN) | tracked |

---

## ⚪ Robustness / scale / process
| # | Gap | Status |
|---|---|---|
| R1 | **ReplayBuffer is in-memory only** (compact int8, but no disk/streaming) — caps very large pretraining corpora | NEW |
| R2 | **No direct unit tests** for `planning/intrinsic.py`, `metrics/engineering.py`, `utils/{logging,checkpoint}.py` (some are transitively exercised) | NEW |
| R3 | **No git repo initialized** — competition requires open-sourcing (CC0/MIT-0); `git init` + first commit not done | NEW |
| R4 | **Rollout metrics logged only to t7**; no per-planner / per-action-type loss breakdown | tracked (iter-02 data-gaps) |

---

## Suggested priority order
1. **C1 + C2** (verify SDK + dry-run submission) — without these, none of the metrics translate to a
   real score. This is the single most important untracked gap.
2. **iter-02 P0** (agent loop: AC + MCTS + intrinsic + real budget) — move RHAE off the floor.
3. **U3** (latency profiling) — cheap, and gates whether planning fits the runtime budget.
4. The rest as model quality demands (decoder, effect_loss, TTA, then PLAN refinements).
