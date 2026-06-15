# Iteration 04 — Code-review fixes: make the *submitted* agent a real adaptive JEPA planner

- **Date:** 2026-06-15
- **Status:** implemented + tested (pytest **62 green**) + validated end-to-end. Awaiting a GPU run.
- **Trigger:** an external code review of the iteration-03 submission path. All five findings were
  verified TRUE (one with a caveat); see the review notes. This iteration fixes the critical ones.

> **One paragraph.** The iteration-03 submission shipped a *bare amortized actor*: it discarded
> observe/TTA/novelty/goals, never consulted the world model online, and trained the actor purely on
> sparse imagined model-reward. That is a Dreamer-amortized policy, not the V-JEPA 2-AC online-MPC +
> test-time-training agent the docs describe — and it scored below the random floor. Iteration-04
> re-aligns the *implementation* with the *research*: (F1) per-game TTA + observe run in the
> submission; (F2) inference does a bounded 1-step world-model re-rank seeded by the actor prior;
> (F3a) the value head is actually trained; (F3b) the actor is behavior-grounded on real actions.

---

## 1. Findings (all verified against the code)
| # | Finding | Verdict |
|---|---|---|
| 1 | Submission discards adaptive machinery — `policy.observe` was a no-op, `my_agent` only called `act`; novelty/goals/curiosity/**TTA** inactive | **TRUE** |
| 2 | `ACPlanner.plan` is one stochastic actor sample — no novelty/disagreement/goal/CEM/MCTS; "amortized policy, not online world-model planner" | **TRUE** |
| 3 | Actor trained on the model's own (sparse) reward/termination heads; **value head never trained** yet queried by planners; no policy improvement from real traces | **TRUE** |
| 4 | Tube masking is flattened same-frame masked prediction; representation stage not forced to learn controllable objects | **TRUE** (documented limitation) |
| 5 | `patch_size 8` coarsens cell-level perception | **MOSTLY TRUE** — the "poor decoder exactness" evidence was confounded by the (now-fixed) untrained decoder, and `patch_size` doesn't limit the click *action* resolution, only perception |

## 2. Fixes (research-aligned + ARC-budget-aware)
- **F1 — per-game TTA + observe in the submission** (`submission/policy.py`, `notebooks/my_agent.py`).
  `JepaArcPolicy.observe` now builds the real `Transition` and forwards it to the inner `JEPAAgent`
  (novelty / self-goal / TTA buffer), and runs **LoRA TTA every `tta.adapt_every` actions** with a
  time guard. `MyAgent.choose_action` forms `(prev_frame, prev_action, latest_frame)` each step and
  calls `observe`. *Why:* Test-Time Training (Akyürek 2025) is the established ARC generalization
  mechanism; the agent must adapt to each unseen game. *ARC fit:* small `adapt_steps`/cadence keep it
  within the runtime budget.
- **F2 — 1-step world-model lookahead in `ACPlanner`** (`planning/actor_critic.py`). With
  `plan.lookahead_samples = K`, the actor proposes K candidates and the world model rolls each **one
  step** (`step_latent`), scoring by `reward + γ·value (+ novelty + self-goal)`; the best is executed.
  *Why:* V-JEPA 2-AC plans online by minimizing a latent energy/maximizing return — this restores
  online model use while the actor stays the fast prior. *ARC fit:* K single-step rollouts ≈ a few
  ms/action (measured 5–19 ms), vs full CEM's ~16 s/action — fits the budget.
- **F3a — train the value head** (`training/world_model_train.py`). Added a value loss: regress
  `V(s_t)` to **TD(λ)-returns of the real rewards** (MuZero/Dreamer). The head was never trained yet
  CEM/MCTS/lookahead query it. *Why/fit:* gives planning a grounded value, computed from real
  per-step `Δlevels`.
- **F3b — behavior-ground the actor** (`planning/actor_critic.py`, `scripts/train_all.py`). The AC
  sampler now returns `(seed_latent, real_kind, real_xy)` and the actor gets a **behavior-cloning aux
  loss** (`plan.bc_weight`) toward the real data actions at those states, so it isn't trained purely
  on sparse imagined model-reward. *Why:* behavior-regularized actor-critic (Dreamer + offline-RL
  BC). *ARC fit:* the real actions come from the exploratory + real-game traces we already collect.

(Findings 4–5 are tracked, not fixed here: tube masking is a documented simplification; `patch_size`
is a P100 memory tradeoff. Re-measure decoder exactness now that the decoder trains before revisiting
patch size — that's the right experiment, per the review's own caveat.)

## 3. Validation
- `pytest` = **62 green** (5 new: value-head training, λ-returns, ACPlanner lookahead, actor BC,
  submission observe→TTA). The actor-BC test caught and fixed a real double-backward bug (the BC seed
  must be detached — BC trains the actor, not the world model).
- End-to-end on real+procedural data: `wm/value_loss` and `bc_loss` both train; `eval_real --planner
  ac --tta` runs the lookahead planner at 5–19 ms/action; the submission dry-run through the real
  ARC-AGI-3-Agents framework shows `policy_steps==buffered==20` per game with TTA firing — i.e. the
  submission is now genuinely adaptive.
- Enabled in `configs/kaggle.yaml`: `plan.lookahead_samples 8`, `plan.bc_weight 0.5`,
  `tta.adapt_every 16` (+ the iter-03b `value_bins 41`, `dropout 0.1`).

## 4. Next
Re-run the full **Kaggle GPU** train with these fixes (the AC actor is now value-grounded +
BC-grounded; the submission is now MPC + TTA), then `eval_real.py --planner ac` to confirm the
official score clears the **0.351** random floor — the iteration-03 model (0.089) was the bare
amortized actor these fixes replace.
