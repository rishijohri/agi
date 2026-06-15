# Iteration 01 — Findings & Next Steps

- **Date:** 2026-06-14
- **Status:** ✅ **EXECUTED** — `v13` stopped (uninstrumented + pre-fix config), fresh run **`v14`**
  launched with the changes below. See "Execution" at the bottom.
- **Evidence basis:** the `arc-metrics-review` workflow (Haiku gather → consolidate) over
  [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md), `checkpoints/**/metrics.jsonl`, kernel logs, and the code.
- **Prior experiments:** see [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md). Headline: JEPA pretraining
  completed once at full scale (10k steps); the world model has **only** run at dev (toy) scale; no
  agent-level (RHAE) metrics exist anywhere.

> **Decision in one paragraph.** JEPA pretraining is good enough to build on — don't tune it yet.
> The binding constraint is that we are **optimizing blind**: the world model is unvalidated at scale
> and we have **zero agent-level RHAE numbers**, which is the only thing the competition actually
> scores. So Iteration-01's job is to **make the objective measurable**: (P0) finish a full-scale
> world-model run and execute the Phase-2 metric gate, then (P0) produce the first RHAE +
> generalization-gap number from a trained agent on synthetic eval. A few zero-risk training
> improvements (P1: cosine LR, gradient accumulation, a modest VICReg cov term) ride along in that
> run. Everything else (JEPA hyperparameter ablations, tube masking, decoder-as-aux-task) is
> **deferred** until we can see the real objective — optimizing proxies before that is premature.

---

## 1. Findings (what the data says)

### F1 — JEPA pretraining works at scale, with a *yellow* representation-utilization flag
- 10k-step JEPA: **loss 0.94 → 0.101**; **RankMe 7.25** (trajectory 9.6 → 3.9 @step50 → recovers to
  6–8 by ~step2700); **feature_std 0.54** (healthy, no magnitude collapse); **off_diag_cov 25.74**.
- **Read:** *not* catastrophic collapse (feature_std fine, loss converged), but RankMe ≈ 7 effective
  dims out of 384 + high off-diagonal covariance = the representation **under-uses its capacity**
  (features correlated). Caveat: **RankMe is known-unreliable for joint-predictive/I-JEPA-style
  models** (our own `metrics/representation.py` note + the RankMe paper), and we compute off_diag_cov
  on raw encoder features (no projector), so VICReg's "<5" target doesn't apply directly. So this is a
  *watch-and-cheaply-mitigate* signal, **not** a fire. The real test is downstream task performance,
  which we can't see yet (→ F3).
- The RankMe dip-then-recover is almost certainly early-training dynamics (EMA target stabilizing +
  L1 objective), not a bug. Documented; **not** worth a dedicated ablation now.

### F2 — The world model is UNVALIDATED at the real scale (the actual blocker)
- WM/AC have only run at **dev scale** (dim 128, 100/50 steps, toy synthetic): tf_loss 0.056,
  roll_loss 0.062, reward 0.029, term 0.002, policy 1.58; AC imagined_return 7.11. These numbers are
  near-meaningless for the competition (tiny model, 100 steps).
- The full-scale WM **OOM'd** (batch 48 / 780-token block-causal attention on P100). Fixed
  (batch 16, max_context 8) and **`v13` is running now** to produce the first real WM result — but
  there are still **no** rollout-error-vs-horizon, H\*, or decoder exact-match numbers at scale.

### F3 — No agent-level (RHAE) metrics exist → we are optimizing proxies, blind to the objective
- RHAE / success rate / sample-efficiency / **generalization gap** have **never** been measured with
  trained weights. Planners (CEM/MCTS/AC) and TTA were only smoke-tested with *untrained* models.
- This is the most important gap: every training metric (JEPA loss, RankMe, WM loss) is a *proxy*.
  The competition scores action efficiency on unseen games. **We cannot rank improvements credibly
  until we have one real RHAE number to move.**

### F4 — Latent process gaps (real, but secondary to F2/F3)
- **Tube masking not active:** `MaskingConfig.tube_mask_ratio` exists but `jepa_pretrain_step` uses
  only spatial (I-JEPA) masking. The V-JEPA temporal component is dormant (the WM stage does supply
  temporal learning, so this is an enhancement, not a defect).
- **No LR schedule** beyond warmup (flat 1e-3 for 10k+ steps); V-JEPA 2 uses decay.
- **Batch forced to 16** (intended ≫); small-batch gradient noise may slow convergence.
- **Decoder untrained/unmeasured:** `use_decoder=true` but no exact-match has ever been run.
- **VICReg disabled** (`var=cov=0`) despite the config comment hinting at collapse risk.

### F5 — Process finding: the review workflow's `metrics` agent failed
- The dedicated Haiku metrics agent **did not emit structured output** (the schema was too large for
  Haiku). The `experiments` agent recovered the key numbers from logs, so the review survived — but
  the reusable workflow needs hardening (simpler schema / split reads / stronger model for that node).

---

## 2. Why a change is needed
We are at the **Phase-2 gate** ([PLAN §5.5](../../PLAN.md)) and cannot pass it: WM quality at scale is
unmeasured, and Phase-3 (planning/RHAE) is entirely unmeasured. Continuing to train/tune JEPA would
polish a proxy while the load-bearing questions — *does the world model predict well enough to plan
on? does planning on it beat random on RHAE? does it generalize to unseen game families?* — stay
unanswered. The change required is **instrumentation and gate-completion first**, tuning second.

---

## 3. Ranked next steps (decisions)

### P0 — Make the objective measurable (do these before any tuning)
1. **Finish full-scale WM training + run the Phase-2 metric gate.** `v13` trains it; add an explicit
   eval that calls `metrics/world_model.py`: `one_step_latent_error`, **`open_loop_rollout_error`
   (report H\* and the per-horizon curve)**, `decoder_exact_match` (per-cell + whole-grid),
   `reward_termination_accuracy`. *Gate:* 1-step cosine err low; **H\* ≥ planning horizon (5)**;
   per-cell exact-match > 70%.
2. **Produce the first agent-level RHAE + generalization gap.** Run `evaluation.generalization_gap_report`
   with the trained WM + MCTS/CEM on synthetic **eval_iid vs eval_ood**, using the oracle
   "human baselines." *Gate:* RHAE on eval_iid **> random/frame-change baseline**; report the gap.
   This is the north-star number future iterations move.

### P1 — Zero-risk training improvements to fold into the next run (cheap, A/B-able)
3. **Modest VICReg** to decorrelate features: `vicreg_var_weight≈1.0`, `vicreg_cov_weight≈1.0` (NOT
   the full 25 — it would fight the JEPA objective). *Measure:* off_diag_cov ↓, RankMe ↑, and —
   critically — WM 1-step error vs the no-VICReg control. Keep only if downstream improves.
4. **Cosine LR decay after warmup** in all three training loops. *Measure:* final loss vs flat-LR.
5. **Gradient accumulation** (e.g. 4× → effective batch 64 on P100) to recover gradient quality lost
   to the batch-16 OOM fix, without more memory. *Measure:* RankMe/feature_std + convergence speed.

### P2 — After measurement exists (do not start until P0 yields numbers)
6. **Activate temporal tube masking** in JEPA pretraining (wire `make_tube_mask` into the step).
7. **Decoder evaluation** (and decide whether a *detached* aux reconstruction signal helps).
8. **Linear-probe / kNN** on frozen features (cell-color / object-id) to validate semantic content.

### P3 — Process / tooling
9. **Harden `arc-metrics-review`:** shrink the metrics-agent schema (or split into per-file reads, or
   run that node on Sonnet) so it stops failing; re-save the workflow.

---

## 4. Success criteria for Iteration 02
Iteration 02 should only begin tuning once Iteration 01 has produced:
- a full-scale WM checkpoint with the **Phase-2 gate numbers** (H\*, exact-match, reward/term acc), and
- the **first RHAE + generalization-gap** on synthetic eval with a trained agent.

Iteration 02's job is then to **move RHAE on eval_ood** — and we'll finally be ranking changes against
the real objective, not proxies.

---

## 5. Explicitly deferred (and why)
- **Big JEPA ablations** (encoder dim 512, batch 256, EMA-schedule sweeps): need a larger GPU **and**
  evidence that JEPA is the bottleneck. Premature until agent metrics exist.
- **RankMe-instability deep-dive:** likely benign early dynamics; revisit only if downstream is poor.
- **Planning-hyperparameter tuning** (CEM population, MCTS sims, intrinsic weights): gated on a
  validated WM (P0.1) — tuning planners on a bad world model just fits noise.

---

## Appendix — full evidence package
The complete Haiku-gathered evidence (confirmed findings, anomalies, candidate areas, data gaps) is
in the workflow result; this doc is the orchestrator's *ranked* synthesis of it. Re-run the review any
time with the saved workflow `arc-metrics-review` (it caches completed agents on resume).

---

## Execution (2026-06-14)
Per the "stop on critical findings" directive, `v13` was **stopped** (it was uninstrumented for the
gate **and** used the pre-fix config — finishing it would not have unblocked us) and a fresh,
fully-instrumented run **`v14`** was launched. What shipped:

- **P0 instrumentation** — `train_all.py` gained an `eval` stage (`run_full_eval`): runs the Phase-2
  world-model gate (`one_step_latent_error`, `open_loop_rollout_error`→H\*, `decoder_exact_match`,
  `reward_termination_accuracy`) on held-out **eval_iid + eval_ood**, plus the **first agent RHAE +
  generalization gap** (`evaluation.generalization_gap_report`, trained WM + CEM). Adaptive seq-len so
  short OOD (gravity) episodes still report. Logged to W&B + `eval_report.json`.
- **P1 improvements** — `configs/kaggle.yaml`: JEPA/AC **batch 64**, WM keeps **batch 16**
  (`world_model.batch_size`); **VICReg var=cov=1.0** (modest, not 25); **cosine LR decay** after
  warmup (`training/schedule.py`, wired into both training loops).
- **P3 process** — flattened the `arc-metrics-review` metrics-agent schema (string summaries instead
  of nested required numbers) + prompt, so the Haiku node stops failing.
- **Verification** — `pytest` **41 green**; `train_all … --stages collect,jepa,wm,eval` smoke-tested
  locally end-to-end (eval emits the full gate + RHAE for both iid and ood).
- **Deferred as planned:** tube masking (documented as a future temporal-JEPA phase, not a dormant
  bug), grad-accumulation (per-stage batch used instead), big JEPA ablations, planner tuning.

**Launch command (v14):**
```
python scripts/kaggle_launch.py --config configs/kaggle.yaml --wandb \
  --games 150 --levels 8 --jepa-steps 10000 --wm-steps 12000 \
  --stages collect,jepa,wm,eval --eval-games 2 --eval-levels 2 --eval-actions 24 --ckpt-every 1000
```
When `v14` completes, its `eval_report.json` provides the Phase-2 gate + first RHAE — the inputs for
**iteration-02** (run the `arc-metrics-review` workflow again against `checkpoints/kaggle_v14/`).
