# ARC-AGI-3 via JEPA — Thorough Plan

A research-grounded plan to build a **JEPA-based latent world-model agent** for the
**ARC Prize 2026 / ARC-AGI-3** Kaggle competition.

> Status: living document. Date: 2026-06-14. Owner: @coolrishi-johri.
> Verify the ⚠️ items against the live Kaggle rules + `docs.arcprize.org` before locking architecture.

---

## 0. TL;DR

ARC-AGI-3 is an **interactive** benchmark: turn-based grid "games" (64×64, 16 colors), **no
instructions**, where an agent must *explore an unknown environment, infer the goal, build a
dynamics model, and act efficiently*. The score (**RHAE**) penalizes wasted actions
**quadratically**, and the test set is **hidden** — so the two things that decide your rank are
**(1) action efficiency on unseen games** and **(2) generalization** (not overfitting public games).

We build, in research-grounded phases, a **JEPA world model** in the spirit of **V-JEPA 2-AC**
(Meta 2025): a discrete-grid encoder pretrained with **I-JEPA/V-JEPA** self-supervision, an
**action-conditioned latent predictor** (the world model), reward/value/termination heads, and
**planning in latent space** (CEM-MPC + MCTS) driven by **intrinsic motivation** early and
**value/goal** later, with **per-game test-time adaptation** (the technique that moved ARC scores).
Every phase has **measurable metric gates**.

**Scope decision (this competition):** we commit **fully to the JEPA bet** — an end-to-end neural
latent world model. Current ARC-AGI-3 SOTA is *symbolic* (executable world models ~32% RHAE), so this
is a deliberate **research bet**; we de-risk it with **staged metric gates + per-phase ablations**
(§5.5), failing fast on gate misses, **not** with a fallback. Hybridization (e.g. symbolic/graph
planning on JEPA features) is **explicitly deferred** to a later stage and is out of scope here.

---

## 1. The Problem: ARC-AGI-3

### 1.1 What it is
- **Interactive Reasoning Benchmark (IRB)** from the ARC Prize Foundation. Hundreds of hand-crafted,
  turn-based grid games, **8–10 levels each**, with **no rules / no goal stated**. Intelligence is
  framed as **skill-acquisition efficiency** on *novel* tasks — memorized priors don't transfer.
- **Observation:** a `FrameData` JSON; each frame is a **64×64 grid**, each cell one of **16 colors**.
- **Turn-based:** nothing changes until the agent emits a game action. Internal reasoning / model
  rollouts do **not** count as actions — only emitted env actions do. *(This is the key lever:
  thinking is free, acting is expensive.)*

### 1.2 Action space
| Action | Meaning | Params |
|---|---|---|
| `ACTION1..5` | simple commands, **effect is game-dependent** (often moves/interact, but the agent isn't told the mapping) | none |
| `ACTION6` | coordinate "click" | `{"x": 0..63, "y": 0..63}` → 4096 cells |
| `ACTION7` | undo (games that support it) | none |
| `RESET` | reset level/env | — |

Effective action space ≈ **4100** (5 simple + 4096 click coords). ⚠️ Confirm exact enum members in
`github.com/arcprize/ARC-AGI-3-Agents` before coding against them.

### 1.3 Scoring — RHAE (Relative Human Action Efficiency)
```
level_score = min(human_baseline_actions / agent_actions, 1.0) ** 2      # squared → 2× actions ⇒ 0.25
game_score  = Σ_L ( L · level_score_L ) / Σ_L L                          # L = 1-indexed level (late levels weighted more)
total_score = mean_over_games(game_score)                                # 0..100%
```
- **human_baseline** = upper/second-best median action count over ~10 first-time human testers.
- **Hard cutoff:** exceeding **5× human-baseline actions** on a level ⇒ **0** for that level.
- ⚠️ A "1.15× per-level ceiling" appears in some docs alongside the 5× cutoff — reconcile against the
  live methodology page.

**Implication:** the objective is *fewest real actions on unseen games*, not just completion. Plan in
imagination as much as you want; spend real actions sparingly.

### 1.4 Competition constraints (Kaggle)
| Constraint | Value | Source / note |
|---|---|---|
| Submission GPU | **Kaggle GPU notebook — P100 or 2×T4 (16 GB)** | ⚠️ confirm which on the Rules tab |
| Submission runtime | **≤ 6 h** (ARC-AGI-3) | ⚠️ one source cites <12 h — verify. Covers inference **+ TTA** |
| **Training compute** | **No cap** — Kaggle GPU (free weekly quota) **or** external (Modal/Lambda/RunPod) **or** own HW | rules: *"no limits on compute/capital used to pre-train"* |
| Internet | **OFF** during scored eval | no hosted-LLM API calls; everything in-sandbox |
| License | **CC0 / MIT-0** for your code | required before private score finalized |
| Submission | **Kaggle Notebook** running an agent vs hidden games | code competition, not a prediction file |

**Timeline:** start **2026-03-25**; Milestone#1 **2026-06-30**; Milestone#2 **2026-09-30**; team-merge
**2026-10-26**; final **2026-11-02**; results **2026-12-04**. Prizes: **$700K** grand (100% solve),
milestone + top-score awards.

**Operational consequence (important):** training and inference are **decoupled**, and **pretraining
has no compute cap** (per the rules). Pretrain on **Kaggle GPU notebooks** (free weekly quota; P100 /
2×T4) and/or external compute, then save the weights as a **Kaggle Dataset**. The scored submission
notebook runs **offline**: load weights → run the agent (with per-game TTA) within the runtime limit,
no internet. Iterate locally on your **M3 (MPS)**; do the heavy pretraining on Kaggle GPU.

### 1.5 Where the field stands (baselines to beat)
| Agent | Approach | Score |
|---|---|---|
| Humans | — | **100%** |
| Frontier LLMs (solo) | prompt/agentic | **~0.5%** (Grok-4.20 → 0%) |
| **StochasticGoose** (preview #1) | CNN frame-change prediction + RL | 12.6% preview → **~0.25%** full |
| **Executable World Models** (arXiv 2605.05138) | synthesize Python dynamics, verify, refactor | **mean RHAE 32.6% / median 14.7%**, 106/209 levels |
| Graph-Based Exploration (arXiv 2512.24156) | state-graph coverage | 12–19 levels |

**Two lessons:** (1) RL/search + **frame-change prediction** + **structured exploration** beat LLMs;
(2) the **generalization gap is enormous** (12.6%→0.25%) — overfitting public games is the #1 failure.

---

## 2. Why JEPA (and how it must be adapted)

**JEPA** (LeCun 2022): predict in **representation space**, not pixels. An encoder maps inputs to
embeddings; a **predictor** maps context embeddings → target embeddings; loss is a distance in latent
space. The encoder can **discard unpredictable detail**, so prediction is tractable and features are
abstract/control-aligned — exactly what a world model for planning needs.

- **I-JEPA** (arXiv 2301.08243): image, multi-block masking, EMA target, **L2** latent loss.
- **V-JEPA** (arXiv 2404.08471): video, **tube masking ~90%**, **L1** latent loss, attentive probing.
- **V-JEPA 2 / 2-AC** (arXiv 2506.09985): scale + an **action-conditioned** predictor (block-causal
  transformer) trained with **teacher-forcing + multi-step rollout** L1 loss; **planning via CEM +
  receding-horizon MPC** minimizing **L1 distance from the imagined latent to a goal latent**.

**Why it fits ARC-AGI-3:** the benchmark *is* "learn the dynamics of a novel interactive environment
and plan." V-JEPA 2-AC is a working blueprint for **action-conditioned latent world models that plan**.

**Three adaptations ARC-AGI-3 forces (the heart of the design):**
1. **No goal image is given.** V-JEPA 2-AC plans toward a provided goal latent. Here we must:
   - learn a **reward/value head** (Δ`levels_completed`, `WIN`/`GAME_OVER`) and plan to **maximize
     predicted return** (Dreamer/MuZero style), and
   - once a level is solved once, **encode the winning terminal frame as a self-generated goal latent**
     for efficient replanning on retries / similar levels.
2. **Discrete + huge action space** (5 simple + 4096 click coords). CEM-over-Gaussians (continuous)
   doesn't apply directly:
   - **MCTS** (MuZero-style) over the 5–7 simple actions, and
   - for `ACTION6`, a **coordinate-proposal head** + **CEM over a categorical/2-D map**, or treat
     `(x,y)` as continuous and round.
3. **Sparse reward + must explore first.** Before any reward is seen, plan with **intrinsic motivation**
   (curiosity / ensemble-disagreement / state-graph coverage — the StochasticGoose "which actions change
   the frame?" signal), then switch to value/goal-directed planning once signal appears.

**Decoder choice:** MuZero/JEPA argue *no decoder*. But ARC grids are tiny & discrete, so a
**lightweight decoder is cheap and gives exact per-cell diagnostics** (§5). We keep one, **detached**
(it does not shape the latent), used for **evaluation + interpretability** only.

---

## 3. Architecture

```mermaid
flowchart LR
  subgraph Perception
    G[64x64x16-color frame] --> T[Grid Tokenizer<br/>patchify + color embed]
    T --> E[ViT Encoder E_theta]
  end
  E -->|z_t| WM
  subgraph WorldModel[Action-Conditioned World Model]
    WM[Block-causal Predictor P_phi<br/>z_t, a_t -> z_t+1]
    WM --> RH[Reward head]
    WM --> VH[Value head]
    WM --> TH[Termination head]
    WM --> AH[Action-effect head<br/>does a change frame?]
  end
  WM -->|imagined z| PLAN
  subgraph Control
    PLAN[Planner<br/>MCTS + CEM-MPC]
    INT[Intrinsic motivation<br/>curiosity / disagreement / coverage]
    AC[Imagination Actor-Critic<br/>Dreamer-style amortized policy]
    INT --> PLAN
    AC --> PLAN
  end
  PLAN -->|action a_t| ENV[(ARC-AGI-3 Env)]
  ENV -->|next frame| T
  E -.EMA target.-> ET[Target Encoder E_bar]
  E -.detached.-> D[Decoder<br/>eval only: per-cell color]
```

### 3.1 Grid Tokenizer (`models/grid_tokenizer.py`)
- Input: integer grid `[B,H,W]` of color indices `0..15` (+ a pad index). Output: token sequence.
- **Color embedding** per cell (learned, 16+pad). **Patchify** into `patch×patch` patches (default
  `patch=4` → 16×16 = **256 tokens**; configurable). Fine granularity matters because ARC objects can
  be single cells and `ACTION6` is per-cell. Add **2-D factorized positional embeddings**.
- A **`[STATE]` summary token** (for value/reward heads) + optional per-step **action token**.

### 3.2 Encoder (`models/encoder.py`)
- **ViT** (pre-norm, configurable). Dev default: dim 256 / depth 6 / 8 heads (~6–10M params). Scale to
  dim 512 / depth 12 for the real run. Plenty small for 256 tokens on a P100.
- **Target encoder** = **EMA** of online encoder (momentum **0.998→1.0** linear), **stop-gradient** —
  the primary anti-collapse mechanism (BYOL/JEPA-style).

### 3.3 Action-Conditioned Predictor / World Model (`models/predictor.py`, `models/world_model.py`)
- A **block-causal transformer** over the trajectory: at step *t* it attends to `{frame tokens, action
  token}` at *t* and all earlier steps (not future) → predicts **next-frame latent** `ẑ_{t+1}`
  (V-JEPA 2-AC structure).
- **Narrow predictor** (JEPA convention: dim 384) for the SSL stage; a **larger block-causal predictor**
  for the action-conditioned stage.
- **Heads** (`models/heads.py`): reward (Δlevels), value (bootstrapped return), termination
  (`GAME_OVER`/`WIN`), **action-effect** (binary: will this action change the frame? — cheap, powerful
  exploration prior per StochasticGoose).
- **Decoder** (`models/decoder.py`, eval only): per-cell 16-way softmax → exact-match metrics.

### 3.4 Control (`planning/`, `agents/`)
- **`intrinsic.py`** — exploration drives: (a) **latent prediction error** (curiosity), (b)
  **ensemble/dropout disagreement**, (c) **state-graph novelty/coverage** (hash latent → visit counts).
- **`cem_mpc.py`** — receding-horizon planning: sample action sequences, roll out in **imagination**,
  score by `intrinsic + γ·value − action_cost`, keep elites, refit, execute **first** action, replan.
- **`mcts.py`** — MuZero-style tree search over discrete actions in latent space (policy/value guided).
- **`actor_critic.py`** — Dreamer-style **actor-critic trained purely in imagination** (amortized
  policy so we don't pay full planning cost every step; planner used at high-stakes decision points).

### 3.5 Test-Time Adaptation (`adaptation/ttt.py`)
The technique that moved static-ARC scores (Akyürek et al., ICML 2025) — adapted to the agentic
setting: **per game/episode**, fine-tune the world model + heads on the agent's *own* collected
transitions (self-supervised next-latent prediction + observed rewards), via a **small disposable LoRA
adapter**, then discard. This is how we close the generalization gap on **unseen** games within the
submission runtime budget.

---

## 4. Data Strategy (the make-or-break)

Only a handful of **public** games exist; the test set is **hidden**. Overfitting public games is the
documented #1 failure. So:

1. **Self-exploration collection (`scripts/collect_trajectories.py`):** run random + frame-change +
   intrinsic agents on all available public games via the SDK; log `(frame, action, next_frame,
   levels_completed, state)` transitions into a replay store. (SDK claims 2k+ FPS without rendering.)
2. **⭐ Procedural game generator (`env/synthetic.py`, build in Phase 1):** synthesize a large, diverse
   distribution of ARC-AGI-3-*like* mini-games (movement, pushing, color rules, keys/doors, gravity,
   pattern-completion, object collection) with known dynamics. This is the analogue of the synthetic-task
   generation that powered ARC-AGI-1/2 winners — it's the only way to get the data *volume* and
   *diversity* a neural world model needs, and it directly trains generalization.
3. **Augmentations:** invertible symmetries (rotations, reflections, transpositions, **color
   permutations**) — these were critical in TTT; apply to grids/trajectories.
4. **Strict held-out split:** keep ≥1 public game + a held-out slice of synthetic game *families* never
   seen in training. **All generalization metrics report on this split.**

---

## 5. ⭐ Measurable Metrics (with gates)

Every metric below is implemented in `src/arcjepa/metrics/` and logged each run. Notation: embeddings
`Z∈ℝ^{N×d}`; `sg[·]` stop-grad.

### 5.1 Representation quality & collapse (`metrics/representation.py`)
| Metric | Definition | Healthy |
|---|---|---|
| **RankMe** (effective rank) | `exp(−Σ p_k log p_k)`, `p_k=σ_k/‖σ‖₁+ε`, σ=singular values of Z | high (≫1); falling ⇒ collapse |
| **Feature std** (VICReg var) | `(1/d)Σ_j max(0, γ−√(Var(Z_:,j)+ε))`, γ=1 | term →0; no dead dims |
| **Off-diag covariance** (VICReg cov) | `(1/d)Σ_{i≠j} C_ij²`, `C=cov(Z)` | low |
| **Linear probe** | frozen encoder → linear head predicts cell-color / object-id / reward | ↑ over training |
| **kNN acc** | cosine kNN (k∈{1,10,20}) on frozen embeddings | ↑ |
> ⚠️ RankMe is **less reliable for joint-predictive (I-JEPA-like) models** — never rely on it alone;
> always pair with VICReg var/cov + (for categorical latents) per-variable entropy.

### 5.2 World-model quality (`metrics/world_model.py`)
| Metric | Definition |
|---|---|
| **1-step latent error** | `‖P(E(s_t),a_t) − sg[E(s_{t+1})]‖` (L1 + cosine); the JEPA-native target |
| **Open-loop rollout error vs horizon** | seed `ẑ_0=E(s_0)`, roll `ẑ_{t+1}=P(ẑ_t,a_t)` w/ real actions; plot `‖ẑ_t−sg[E(s_t)]‖` for t=1..H → **error-accumulation curve**; summarize by AUC and `H*` (horizon where error crosses threshold) |
| **Closed-loop error** | roll with the planner in the loop, execute, compare imagined vs realized |
| **Reward/termination acc** | reward MAE; `WIN`/`GAME_OVER` AUC |
| **Decoder exact-match** ⭐ | per-cell `(1/HW)Σ 1[ĉ=c]` and **whole-grid** `1[grid identical]` (ARC-native), 1-step + per-horizon |

### 5.3 Agent / planning (`metrics/agent.py`)
| Metric | Definition |
|---|---|
| **RHAE** ⭐ | official formula §1.3 — report even off-leaderboard |
| **Success rate** | fraction of levels/games cleared (per-game + aggregate) |
| **Sample efficiency** | **actions-to-first-success** per level; #games solved within a fixed action budget; area under success-vs-actions |
| **Return** | `Σ γ^t r_t` (dense training signal) |
| **Generalization gap** ⭐ | `metric(train games) − metric(held-out games)` for RHAE & success — the whole point |

### 5.4 Engineering (`metrics/engineering.py`)
Params/FLOPs per module · peak VRAM (train+infer) · throughput (env & imagination steps/s) ·
**inference latency per real action incl. planning** ⭐ → report a **latency-vs-RHAE Pareto** (you spend
free compute to save penalized actions, but within the submission runtime wall-clock).

### 5.5 Phase metric gates (exit criteria)
| Phase | Gate to advance |
|---|---|
| 0 Infra | env loop + random agent runs end-to-end; metrics logged; RHAE computed on a toy run |
| 1 JEPA repr | no collapse (RankMe stable, VICReg var term≈0); linear-probe color acc > strong baseline; kNN ↑ |
| 2 World model | 1-step latent cosine err low; open-loop `H*` ≥ target horizon; decoder per-cell exact-match > X% |
| 3 Planning | beats random + frame-change baselines on success & RHAE on **train** games; planning beats no-planning ablation |
| 4 TTA | **generalization gap shrinks** with TTA on held-out games; positive RHAE on unseen |
| 5 Competition | full offline run within runtime limit (≤6h, ⚠️verify) on Kaggle GPU; submission scores on public LB; ablations documented |

---

## 6. Phased Roadmap

> Dev on **Apple M3 (MPS/CPU)** with tiny configs for fast iteration; **pretrain on cloud/Kaggle GPU**.
> Code is device-agnostic (`utils/device.py`). Each phase ends at its §5.5 gate.

- **Phase 0 — Foundations (week 1–2).** Repo, configs, `env/` SDK wrapper + offline cache, replay
  buffer, **all metric modules**, logging, **random + frame-change baselines** (establish the floor &
  validate RHAE). *Deliver: end-to-end loop + baseline RHAE.*
- **Phase 1 — Representation (week 2–4).** Grid tokenizer, ViT encoder, EMA target, **I-JEPA spatial**
  + **V-JEPA temporal** pretraining, masking, losses, decoder (diagnostics), **procedural game
  generator**. *Deliver: non-collapsed encoder + probe results.*
- **Phase 2 — World model (week 4–6).** Action-conditioned block-causal predictor, teacher-forcing +
  rollout loss, reward/value/termination/action-effect heads. *Deliver: low rollout error + exact-match.*
- **Phase 3 — Planning (week 6–9).** Intrinsic motivation, CEM-MPC, MCTS, imagination actor-critic,
  self-generated goals. *Deliver: beat baselines on train games.*
- **Phase 4 — Test-time adaptation (week 9–11).** Per-game LoRA TTA loop within a sim'd runtime budget.
  *Deliver: shrink generalization gap on held-out.*
- **Phase 5 — Competition (week 11+).** Kaggle offline submission harness, compute optimization
  (fp16/quant, model-size sweep), ablations, scaling, leaderboard iteration to milestones (Jun 30 /
  Sep 30 / final Nov 2).

---

## 7. Risks & Mitigations
| Risk | Likelihood | Mitigation |
|---|---|---|
| Neural WM underperforms (the core bet) | high | **Committed to JEPA** — de-risk via staged metric gates (§5.5) + per-phase ablations; fail fast on gate misses. Hybridization deferred, not a fallback. |
| Representation collapse | med | EMA+stop-grad default; VICReg aux + RankMe/var/cov monitors with auto-alerts |
| Generalization gap (overfit public) | **high** | procedural generation, strict held-out split, TTA, regularization; the gap is a first-class metric |
| Compounding rollout error | med | multi-step rollout loss, re-grounding (re-encode every k steps), short planning horizon |
| No-goal / sparse reward stalls exploration | med | intrinsic motivation + action-effect head + graph coverage before value kicks in |
| Runtime budget blown by planning | med | latency-vs-RHAE Pareto, amortized actor-critic, capped MCTS sims, fp16/quant |
| SDK / scoring details drift | med | isolate behind `env/` adapter; ⚠️-verify rules before locking |

---

## 8. Repo Layout & How to Use

```
agi/
├── PLAN.md  ← this file              configs/        YAML configs (dev vs full)
├── README.md                         scripts/        collect / pretrain / train_wm / run / evaluate
├── pyproject.toml, requirements.txt  tests/          fast unit tests (run on M3)
└── src/arcjepa/
   ├── config.py        dataclass configs (single source of truth)
   ├── env/             types, ARC-AGI-3 SDK wrapper, replay buffer, (synthetic generator: Phase 1)
   ├── models/          grid_tokenizer, encoder, predictor, world_model, heads, decoder
   ├── training/        masking, ema, losses, jepa_pretrain, world_model_train
   ├── planning/        intrinsic, cem_mpc, mcts, actor_critic
   ├── agents/          base, random, frame_change, jepa_agent
   ├── adaptation/      ttt (per-game LoRA)
   ├── metrics/         representation, world_model, agent, engineering
   └── utils/           device, seed, logging
```
Quickstart in `README.md`. Start here: run the random baseline (Phase 0), then `pretrain_jepa.py` on
the synthetic generator (Phase 1).

---

## 9. References (grounding)
- **JEPA / world model** — LeCun, *A Path Towards Autonomous Machine Intelligence* (2022,
  openreview BZ5a1r-kVsf) · I-JEPA [2301.08243] · V-JEPA [2404.08471] · **V-JEPA 2 / 2-AC**
  [2506.09985].
- **Anti-collapse** — VICReg [2105.04906] · RankMe [2210.02885].
- **Model-based RL** — DreamerV3 [2301.04104] · MuZero analyses [2102.12924], [2306.00840].
- **Test-time training** — Akyürek et al. [2411.07279].
- **ARC-AGI-3** — methodology `docs.arcprize.org/methodology` · `arcprize.org/arc-agi/3` ·
  Executable World Models [2605.05138] · Graph-Based Exploration [2512.24156] · agents repo
  `github.com/arcprize/ARC-AGI-3-Agents`.

## 10. Open questions to verify (⚠️ before locking)
1. Exact action enum + `FrameData` schema (SDK repo).
2. RHAE constants: 5× cutoff vs 1.15× cap; human-baseline definition (live methodology page).
3. Kaggle hardware (P100 vs other), internet rule, exact runtime, license — Rules tab.
4. Public game count for the live competition (Data tab).
5. Whether any pretraining-data restrictions apply (synthetic generation should be safe; confirm).
