# Iteration 03 — Real ARC-AGI-3 SDK integration (the synthetic→real pivot)

- **Date:** 2026-06-15
- **Status:** executed. Foundation done + first **real** scores; competence run (Kaggle GPU) pending.
- **Prior:** [iteration-02.md](iteration-02.md) (agent loop), [iteration-01.md](iteration-01.md)
  (representation fix). [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md).

> **Decision in one paragraph.** Everything through iteration-02 ran on the *procedural synthetic*
> generator with a **hand-rolled RHAE** and an `arc_env.py` bound to an **API that does not exist**;
> the submission silently fell back to a synthetic dry-run. This iteration makes the project *real*:
> bind the actual `arc_agi`/`arcengine` SDK, play the **25 real public games** offline, score with the
> **SDK's own calculator**, remove every silent fallback, collect real trajectories, and re-platform
> the submission onto the official ARC-AGI-3-Agents framework (validated end-to-end offline). First
> honest numbers: **random = 0.351**, AC model (a 150-step dev-scale train on real+procedural) **= 0.089**
> — the model is not yet competent; that needs the full GPU run. But the pipeline now produces a
> *reliable, submittable* score with no fakes.

---

## 1. What was wrong (discovered by reading the real SDK + competition data)
- **`env/arc_env.py` bound a non-existent API** (`import arc_agi; arc_agi.Arcade(api_key=…)`). The real
  packages are **`arcengine`** (`FrameData`, `GameAction`, `GameState`) and **`arc_agi`** (`Arcade`,
  `OperationMode`, `scorecard`), installed from the competition wheels.
- **Action space was wrong**: assumed an `ACTION7=undo`. Real: RESET(0), ACTION1-5, ACTION6=click
  (`set_data({"x","y"})`), ACTION7; `available_actions` arrives as raw ints and **restricts** each turn.
- **Scoring was hand-rolled** and clamped at 1.0. Real: `min((baseline/agent)^2·100, 115)`, level-index
  weighted, mean over games — computed by `arc_agi.scorecard.EnvironmentScoreCalculator`.
- **Two fake-result paths**: the submission caught `ImportError` → synthetic dry-run; eval could run an
  untrained model; training silently fell back to **random-noise** grids/sequences with no dynamics.
- **Submission model was wrong**: the scored run is the gateway running `main.py --agent myagent`, not
  our `evaluate()` over a local env.

## 2. What shipped
- **Real binding** ([env/arc_env.py](../../src/arcjepa/env/arc_env.py)) — wraps `arc_agi` offline
  (`LocalEnvironmentWrapper`) + remote; maps `FrameDataRaw`↔`Frame`, kinds↔`GameAction`; no mock default.
- **Continuous game loop** `run_game` + **official scoring** ([metrics/official_score.py](../../src/arcjepa/metrics/official_score.py)
  via the SDK scorecard). [scripts/eval_real.py](../../scripts/eval_real.py) = real eval over 25 games.
- **Real data** — `collect_trajectories.py --env arc`; `train_all.py --arc-reps/--extra-data` merge real
  trajectories into the procedural buffer (`ReplayBuffer.merge`).
- **Planners** mask to `available_actions` (CEM/MCTS/AC); **AC** is the fast inference path.
- **Model fixes**: decoder trains (detached CE → real `per_cell_exact`); `effect_loss` weighted BCE.
- **No fallbacks**: eval/submission refuse untrained weights; training noise-fallback is opt-in.
- **Submission** ([notebooks/my_agent.py](../../notebooks/my_agent.py) + [kaggle_submission.py](../../notebooks/kaggle_submission.py))
  on the official framework; dry-run through the real `Agent.main()` loop offline ✓.
- Tests: replaced the fake-client `test_arc_env` with a real offline-binding test; added
  `test_real_scoring`. **pytest = 46 green.**

## 3. First real measurements (official SDK score, RHAE²·100 scale, mean over 25 games)
| Agent | Score | Notes |
|---|---|---|
| random (budget 60) | **0.351** | the honest floor; lucked into 2 levels (cd82, sp80) |
| AC, real+procedural, **150 dev steps** (budget 60) | **0.089** | below floor — barely-trained tiny model; got sp80 L1 |
| CEM (v16 synthetic ckpt) | latency probe only | **16.7 s/action** — too slow to run fully |

**Latency (gates the ≤~8 h runtime budget):** CEM ≈ 16.7 s/act vs **AC ≈ 9 ms/act** (~1800×). → the
amortized actor is the only viable submission planner; CEM/MCTS are offline/high-stakes only.

## 4. Findings
- **F1** — the foundation is real and verified end-to-end (data → train → eval → official score →
  submission), with no fake paths. This was the single biggest competition risk and it is now closed.
- **F2** — the current model is **not competent** (0.089 < 0.351). Expected: it trained 150 dev-scale
  steps. Competence needs the **full Kaggle GPU run on real+procedural data** with a properly trained AC.
- **F3** — action masking matters: the policy now never wastes a turn on an illegal move.
- **F4** — synthetic↔real transfer is now *measurable* (C3): real trajectories are collected and mixed.

## 5. Ranked next steps
### P0 — competence (the only thing between us and a score > floor)
1. **Full Kaggle GPU run** on real+procedural data with the AC stage:
   pre-collect real trajectories (`collect_trajectories.py --env arc --reps 8 → data/replay_arc.pkl`),
   upload, `train_all.py … --extra-data … --stages collect,jepa,wm,ac` (configs/kaggle.yaml).
2. `eval_real.py --planner ac --ckpt … --ac-ckpt …` → confirm score **> 0.351**; iterate.
3. Submit the notebook (attach competition data + arcjepa src + weights) and read the gateway score.

### P1 — agent quality (once competence > floor)
4. Train AC longer / larger; tune `entropy_coef`, horizon. Consider a cheap CEM (small population) for
   high-stakes turns under the latency budget.
5. Exercise **TTA** on real games (`--tta`) and measure the gain; wire disagreement/curiosity intrinsics.

### Deferred (documented in GAPS.md)
- Representation probes (U2), temporal tube masking (U1), DreamerV3 symlog/two-hot + target critic,
  self-generated goals, disk-backed replay. Revisit only if they limit the score.

## 6. Success criteria for Iteration 04
- A real ckpt whose `eval_real.py --planner ac` score is **clearly > 0.351** on the public games.
- A gateway submission that completes within the runtime budget and returns a non-zero leaderboard score.
