# arcjepa Architecture — the JEPA design and how it ties to ARC-AGI-3

This document explains the **chosen, implemented** architecture and, for every component,
*why it exists in terms of what ARC-AGI-3 actually rewards*. It is the "why" companion to
[PLAN.md](../PLAN.md) (the "what/when") and the [README](../README.md) (the "how to run").

> One-line thesis: **ARC-AGI-3 scores you on solving unseen interactive games in as few real
> actions as possible. A JEPA world model lets the agent "think" (plan/simulate) for free in
> latent space and spend its scarce, penalized real actions wisely — then adapt per-game.**

> **Status (iteration-04):** implemented against the **real** ARC-AGI-3 SDK (`arc_agi` + `arcengine`
> from the competition wheels) — plays the **25 real public games** offline, scores with the **SDK's
> own calculator**, and submits through the official **ARC-AGI-3-Agents gateway**. The procedural
> generator is a *pretraining-volume supplement*, not the only data. Iteration-04 (after a code
> review) made the *submitted* agent a real adaptive planner: online 1-step world-model lookahead +
> per-game **TTA** + a value-grounded, behavior-cloned actor (not a bare amortized policy). See
> [experiments/iteration-04.md](experiments/iteration-04.md), [iteration-03.md](experiments/iteration-03.md), [GAPS.md](GAPS.md).

---

## 1. What the competition demands (the requirements the architecture must satisfy)

ARC-AGI-3 is the **Interactive Reasoning Benchmark**: turn-based grid "games" (64×64, 16 colors),
**no instructions**, where an agent must explore, infer the goal, model the dynamics, and act. The
score is **RHAE-based**, and — verified against the real SDK — is computed by
`arc_agi.scorecard.EnvironmentScoreCalculator`:

```
level_score = min((human_baseline_actions / agent_actions) ** 2 · 100, 115)   # 100 = human parity; capped 115
game_score  = Σ_L (L · level_score_L) / Σ_L L          # later levels weighted more; 0 if level not completed
total_score = mean over games (best run per game)
```

Note this is **not clamped at 1.0** (beating the human baseline scores above 100, up to 115) — so we
score with the SDK itself, never a re-derivation (§6). Action efficiency is still **squared**, so
over-exploration is punished hard.

Reading the rules backwards gives us a concrete requirements list — the architecture is designed
against exactly these:

| # | What ARC-AGI-3 does | Requirement it places on any solution |
|---|---|---|
| R1 | Actions are penalized **quadratically**; reasoning/sim steps are **free** | Move deliberation OFF the real environment — **plan/simulate internally**, act sparingly |
| R2 | Test games are **hidden**; public set is tiny | **Generalize** to unseen games/mechanics; do not memorize |
| R3 | **No goal, no rules** are given | **Infer** the objective from interaction; explore before you can exploit |
| R4 | **Sparse reward** (only level-completion) | **Intrinsic motivation** to drive early exploration |
| R5 | Big mixed action space (5 discrete + 4096 click coords) | A controller over **discrete + spatial** actions |
| R6 | Offline Kaggle eval, GPU, runtime cap | Self-contained; **pretrain offline, act within budget**, fast inference |

JEPA + a latent world model is, in effect, a direct response to R1–R6.

---

## 2. Why JEPA (and not the alternatives)

**JEPA (Joint-Embedding Predictive Architecture, LeCun 2022)** predicts in **representation
space**, not pixels: an encoder maps observations to embeddings; a predictor maps context
embeddings → target embeddings; the loss is a distance between *latents*. The encoder is free to
**discard unpredictable detail**, which makes prediction tractable and yields abstract,
control-aligned features.

Why that is the right substrate for ARC-AGI-3:

- **It gives us a world model we can roll forward cheaply (R1).** Predicting the next *latent* (not
  the next 64×64 grid pixel-by-pixel) is cheap and stable enough to simulate many action sequences
  per real step. "Thinking is free, acting is expensive" becomes "imagine in latent space, then act."
- **Latent prediction abstracts away nuisance detail (R2).** Features that capture objects/relations
  transfer across games better than pixel reconstructors that burn capacity on exact appearance.
- **V-JEPA 2-AC (Meta 2025) already proved the template:** an action-conditioned latent predictor +
  planning (CEM/MPC) that minimizes a latent energy. We adapt that blueprint to grids + the
  ARC-AGI-3 reward setting.

Alternatives we deliberately did **not** center the design on:

| Approach | Why not the core bet |
|---|---|
| **Pixel/generative world model** (e.g. diffusion/Dreamer-decoder) | Wastes capacity modeling exact pixels; slower rollouts; ARC frames are discrete and partly unpredictable |
| **LLM agent** | Offline eval forbids API calls; frontier LLMs score ~0.5% on ARC-AGI-3; weak at from-scratch skill acquisition |
| **Pure symbolic / program synthesis** | Current ARC-AGI-3 SOTA (~32% RHAE), but brittle to perceptual richness — kept as a *deferred* fallback, not the bet ([PLAN §0](../PLAN.md)) |

We commit fully to the **neural JEPA bet** and de-risk it with staged metric gates, not a fallback.

---

## 3. Architecture at a glance

```mermaid
flowchart LR
  subgraph P["Perception (pretrained by JEPA)"]
    G["64x64x16 frame"] --> TZ["GridTokenizer: color-embed + patchify"]
    TZ --> E["ViT Encoder"]
    E -. "EMA + stop-grad" .-> ET["Target Encoder (anti-collapse)"]
  end
  E -->|"latent z_t"| D
  subgraph WM["World Model (action-conditioned dynamics)"]
    D["Block-causal Predictor: z_t,a_t to next latent"]
    D --> RH["reward (delta levels)"]
    D --> VH["value"]
    D --> TH["termination"]
    D --> EH["action-effect"]
    D --> PH["policy prior"]
  end
  D -->|"imagined latents"| PL
  subgraph C["Control (acts; runs in imagination)"]
    INT["Intrinsic motivation: novelty / disagreement / curiosity"]
    PL["Planner: MCTS + CEM-MPC or Actor-Critic"]
    INT --> PL
  end
  PL -->|"action"| ENV[("ARC-AGI-3 env")]
  ENV -->|"next frame"| TZ
  D -. "per-game LoRA TTA" .-> ADP["Test-time adaptation"]
  E -. "detached, eval only" .-> DEC["Decoder: per-cell exact-match"]
```

**Data flow in words:** a frame is tokenized and encoded to a latent `z_t`; the action-conditioned
predictor rolls latents forward under candidate actions; heads score those imagined futures
(reward/value + exploration signals); a planner picks the next real action by simulating many
futures and choosing the most promising *first* action; after acting, the agent optionally adapts
its dynamics to the current game. Everything inside "Control" happens **without touching the
environment** — that is the RHAE lever (R1).

---

## 4. Components — what, where, grounded-in, and the ARC-AGI-3 tie

### 4.1 Grid tokenizer — `models/grid_tokenizer.py`
- **What:** embeds each cell's color index (16 + pad), patchifies into `patch×patch` tokens, adds
  2-D positional embeddings, plus a `[STATE]` summary token.
- **Grounded in:** ViT patch embedding, adapted from continuous RGB to a **categorical palette**.
- **ARC tie (R2/R5):** fine patches (dataclass default 4 → 256 tokens) preserve single-cell objects
  and give the per-cell resolution that the `ACTION6` click needs; the discrete embedding matches ARC's
  exact-color semantics (and enables exact-match metrics). The P100 `configs/kaggle.yaml` uses
  `patch_size 8` (64 tokens) to keep world-model attention within 16 GB (no flash-attention on P100).

### 4.2 Encoder + EMA target — `models/encoder.py`, `training/ema.py`
- **What:** a pre-norm ViT (`GridEncoder`). A **target encoder** is an exponential-moving-average
  copy with **stop-gradient** (momentum 0.998→1.0).
- **Grounded in:** I-JEPA/V-JEPA; EMA+stop-grad is the BYOL-style anti-collapse mechanism.
- **ARC tie (R2):** good abstract features are what transfer to unseen games. Collapse would destroy
  that, so collapse is a first-class monitored failure mode (§6).

### 4.3 Self-supervised JEPA pretraining — `training/jepa_pretrain.py`, `training/masking.py`, `models/predictor.py`
- **What:** predict masked **target-block latents** from **context latents** with a narrow predictor
  (`JEPAPredictor`); loss is L1/L2 in latent space (`training/losses.py`). Two masking regimes:
  **I-JEPA multi-block** (spatial structure within a frame) and **V-JEPA tube masking** (temporal
  structure across a trajectory).
- **Grounded in:** I-JEPA (2301.08243), V-JEPA (2404.08471).
- **ARC tie (R2/R3):** learns "how grids and their dynamics are structured" from cheap unlabeled
  exploration *before* any reward exists — the representation that makes fast per-game inference
  possible.

### 4.4 Action-conditioned world model — `models/predictor.py::ActionConditionedPredictor`, `models/world_model.py`
- **What:** a **block-causal transformer** over the trajectory. Each step attends to its frame
  tokens + an **action token** (kind embedding + coordinate embedding) at that step and all earlier
  steps, predicting the **next-frame latent**. Trained with **teacher-forcing + a multi-step rollout
  loss** (V-JEPA 2-AC recipe). `WorldModel.imagine()` rolls it autoregressively; `step_latent()` is
  the single-step transition used by tree search.
- **Grounded in:** V-JEPA 2-AC (2506.09985); MuZero's "model useful for planning."
- **ARC tie (R1):** this *is* the imagination engine. It turns "try an action in the world" (costly,
  penalized) into "predict the action's latent effect" (free). The rollout loss keeps multi-step
  imagination stable enough to plan over.

### 4.5 Prediction heads — `models/heads.py`
- **What:** five heads on the pooled latent — **reward** (Δ`levels_completed`), **value**
  (trained on **TD(λ)-returns of the real rewards**, MuZero/Dreamer-style — used by the planners'
  lookahead/search), **termination** (`WIN`/`GAME_OVER`), **action-effect** (will this action change
  the frame?), and **policy** (a prior over action types, behavior-cloning the exploration data).
- **Grounded in:** Dreamer/MuZero heads; the action-effect head is the StochasticGoose insight (the
  strongest ARC-AGI-3 preview agent predicted *which actions change the frame*).
- **ARC tie (R3/R4/R5):** with **no goal given (R3)**, the reward/value heads *are* the inferred
  objective the planner optimizes. The action-effect head is a cheap exploration prior (R4), and the
  policy head focuses tree search on plausible actions in the big action space (R5).

### 4.6 Control — `planning/`
Three interchangeable controllers, all exposing `.plan(grid, available=None) -> Action`, all
operating **in imagination**. Every planner **masks to the frame's `available_actions`** — emitting
an illegal (no-op) action would waste a turn, which squared action-efficiency punishes hard.
- **CEM-MPC** (`planning/cem_mpc.py`): samples action sequences (categorical over legal action
  *types* + Gaussian over click `(x,y)`), imagines rollouts, scores by `discounted reward + value +
  intrinsic novelty (+ optional disagreement + self-goal proximity)`, keeps elites, refits, executes
  the **first** action, replans. Handles the mixed action space natively.
- **MCTS** (`planning/mcts.py`): MuZero-style PUCT search in latent space; expands children via
  `step_latent`, evaluates leaves with the value/policy heads, backs up reward-bootstrapped returns.
  The 4096-coordinate click is coarsened to a `click_grid × click_grid` macro-set, then the chosen
  cell's `(x,y)` is **refined by a short local CEM** (`plan.coord_refine_iters`).
- **Imagination Actor-Critic** (`planning/actor_critic.py`): a DreamerV3-style policy + critic
  trained on imagined rollouts (λ-returns, REINFORCE + entropy) with a **two-hot symlog critic** +
  **EMA target critic** (`plan.value_bins`), and **behavior-cloned on real data actions**
  (`plan.bc_weight`) so it isn't trained purely on sparse imagined reward. **This is the submission
  planner**, used as a fast prior: at inference it proposes K candidates and a **bounded 1-step
  world-model re-rank** (`plan.lookahead_samples`) scores each by `reward + γ·value (+ novelty +
  self-goal)` and executes the best — online MPC (V-JEPA 2-AC style) at **~5–19 ms/action** vs full
  CEM's **~16.7 s/action**. So the submitted agent does consult the world model online, within budget;
  full CEM/MCTS remain for offline / high-stakes use.
- **Grounded in:** V-JEPA 2-AC planning (CEM/MPC), MuZero (MCTS), DreamerV3 (actor-critic, two-hot/symlog).
- **ARC tie (R1/R5/R6):** this is where "free thinking" is cashed in for "few actions." More
  simulation → better single real action. The latency-vs-RHAE trade is explicit (R6): spend compute
  (free) to cut penalized actions, within the runtime budget — which is precisely why inference uses
  the amortized actor.

### 4.7 Intrinsic motivation — `planning/intrinsic.py`
- **What:** `NoveltyMemory` (distance-to-visited-latents novelty), MC-dropout **disagreement** of the
  dynamics model, and **prediction-error curiosity** on real transitions. All three are wired in:
  novelty + disagreement (`plan.disagreement_weight`, needs `world_model.dropout>0`) score CEM
  candidates; curiosity is computed in `JEPAAgent.observe` (`plan.curiosity_weight`).
- **Grounded in:** curiosity / model-disagreement exploration; graph-coverage exploration that does
  well on ARC-AGI-3.
- **ARC tie (R3/R4):** before any reward is seen, these drives make the planner seek *informative*
  states — building the world model and discovering what "winning" looks like.

### 4.8 Test-time adaptation — `adaptation/ttt.py`
- **What:** **reversible LoRA** adapters injected into the world-model dynamics. Per game, the agent
  briefly fine-tunes only the adapters on its own collected transitions (self-supervised next-latent
  + reward), then resets them when the game changes. Runs **online within the action budget**.
- **Grounded in:** Test-Time Training (Akyürek et al., 2025) — the technique that moved static-ARC
  scores — adapted to the agentic setting.
- **ARC tie (R2):** this is the generalization closer. A model pretrained on synthetic games won't be
  perfect on a hidden game; a few gradient steps on *this* game's experience specialize it on the fly.

### 4.9 Decoder (eval only) — `models/decoder.py`
- **What:** decodes a latent back to per-cell 16-way color logits. Trained with a **detached** per-cell
  cross-entropy aux loss in the world-model step (gradients reach only the decoder, never the latent),
  so `per_cell_exact` is a real latent-quality probe rather than random.
- **ARC tie:** gives **per-cell and whole-grid exact-match** diagnostics (ARC's native correctness
  notion) without compromising the JEPA latent objective — purely for measurement/interpretability.

---

## 5. The three ARC-AGI-3 adaptations (the intellectual core)

V-JEPA 2-AC plans toward a *given goal image* with *continuous* robot actions and *dense-ish* reward.
ARC-AGI-3 violates all three assumptions. These adaptations are what make the design fit:

```mermaid
flowchart TB
  A["V-JEPA 2-AC template:<br/>goal image · continuous actions · reach-goal energy"]
  A --> B1["R3 — NO goal image"]
  A --> B2["R5 — discrete + 4096-click actions"]
  A --> B3["R4 — sparse reward, must explore first"]
  B1 --> S1["learn reward/value heads -> plan to MAXIMIZE return;<br/>once a level is solved, reuse its terminal latent as a SELF-GENERATED goal"]
  B2 --> S2["MCTS over discrete types + coarse click macro-actions;<br/>CEM = categorical(types) x Gaussian(x,y)"]
  B3 --> S3["intrinsic motivation (novelty/disagreement/curiosity)<br/>+ action-effect head drive exploration until reward appears"]
```

1. **No goal image (R3).** Instead of minimizing distance to a goal latent, the planner **maximizes
   predicted return** from the value/reward heads. This is now closed both ways: `JEPAAgent.observe`
   stores the latent of a **level-completing frame as a self-generated goal**, and the CEM planner
   adds a goal-proximity bonus (`plan.goal_weight`) — recovering the goal-conditioned formulation once
   a winning state is known.
2. **Discrete + huge action space (R5).** Tree search runs over the small discrete set; `ACTION6`'s
   4096 coordinates are coarsened to a `click_grid²` macro-action set, with a coordinate-proposal/CEM
   refinement for fine placement. CEM handles the mixed space as categorical(type) × Gaussian(x,y).
3. **Sparse reward / explore-first (R4).** Intrinsic motivation + the action-effect prior give a
   dense internal signal so the agent explores productively *before* extrinsic reward exists, then
   shifts weight to value/goal as reward is discovered.

---

## 6. How every choice ties back to the RHAE score

RHAE rewards exactly one thing: **solving unseen games in few real actions.** Trace each design
pillar to that objective:

| RHAE pressure | Architectural answer |
|---|---|
| Actions squared-penalized; thinking free (R1) | World model + planner do the work **in imagination**; only the chosen first action is emitted |
| Fewer actions is better | Planner objective = discounted return, so **reaching reward sooner** scores higher; an explicit `action_cost` discourages dithering |
| Hidden test set, tiny public set (R2) | **Procedural game generator** (diverse synthetic games), **held-out OOD family** split, and **per-game TTA** — generalization is a first-class metric, not an afterthought |
| No goal / sparse reward (R3/R4) | Reward/value heads as inferred objective; intrinsic motivation + action-effect head for exploration |
| Offline, GPU, runtime cap (R6) | Pretrain offline (no internet at eval); amortized actor-critic for cheap inference; latency-vs-RHAE Pareto; small P100-fit config |

**The score is measured for real, not re-derived.** `scripts/eval_real.py` plays all 25 real public
games continuously (`agents/base_agent.py::run_game`) and reports the **official SDK score**
(`metrics/official_score.py` → `arc_agi.scorecard.EnvironmentScoreCalculator`). The hand-rolled
`metrics/agent.py::rhae_*` and the synthetic-family generalization gap
(`evaluation.py::generalization_gap_report`, `eval_ood` held-out family) are kept only as *labelled
approximations / proxies* on procedural data. First real numbers: random baseline **0.351**, an early
real-data-trained AC model **0.089** (RHAE²·100 over 25 games) — the model needs the full GPU run to
clear the floor. **The generalization gap stays the design driver** (the preview showed agents
collapse from ~12% public to ~0.25% hidden), which is why the procedural generator, real-game training,
and per-game TTA all exist.

---

## 7. Lifecycle: how it actually trains and plays

```mermaid
flowchart LR
  subgraph Offline["Offline (uncapped compute - Kaggle GPU / local)"]
    C1["collect REAL (offline SDK) + procedural trajectories"] --> C2["JEPA pretrain encoder"]
    C2 --> C3["train action-conditioned world model"]
    C3 --> C4["train imagination actor-critic"]
    C4 --> W[("weights: jepa.pt / world_model.pt / actor_critic.pt")]
  end
  W --> SUB
  subgraph Online["Scored submission (ARC-AGI-3-Agents gateway, OFFLINE, runtime-capped)"]
    SUB["MyAgent loads weights (JepaArcPolicy)"] --> GW["main.py --agent myagent vs gateway:8001"]
    GW --> L{"per hidden game"}
    L --> ACT["encode, AC-plan in latent, emit 1 action"]
    ACT --> OBS["gateway returns next frame + tracks score"]
    OBS --> TTA["periodic per-game LoRA TTA"]
    TTA --> L
  end
```

- **Offline (no compute cap, per the rules):** one command — `scripts/train_all.py` — runs
  collect → JEPA → world-model → actor-critic with checkpointing + metrics, training on **real
  public-game trajectories** (collected offline with the SDK, shipped via `--extra-data` / `--arc-reps`)
  **mixed with procedural** data for volume. It runs locally or, via `scripts/kaggle_launch.py`,
  **headlessly on Kaggle GPU** (live W&B, auto-downloaded checkpoints; see [kaggle/README.md](../kaggle/README.md)).
- **Online (scored, offline, runtime-capped):** the submission runs the official **ARC-AGI-3-Agents**
  framework. `notebooks/my_agent.py` — a `MyAgent(Agent)` wrapping `arcjepa.submission.JepaArcPolicy`
  (trained world model + the fast AC planner) — is launched by `main.py --agent myagent` against the
  local **gateway** serving the private games; the gateway plays each game and writes the official
  score to `submission.parquet`. `notebooks/kaggle_submission.py` stages this (install SDK from the
  bundled wheels, copy the agent in, run). The submission is **adaptive, not act-only**: `MyAgent`
  forms the real `(prev, action, next)` transition each step and calls `observe`, so the policy
  updates novelty / self-goal and runs **per-game LoRA TTA** every `tta.adapt_every` actions. Every
  emitted action counts toward RHAE; every imagined rollout is free.

Training data combines two sources: **(a) real ARC-AGI-3 public games** — the 25 environments run
offline through the SDK (`collect_trajectories.py --env arc`), the on-distribution signal; and
**(b) a procedural generator** (`env/synthetic.py`: navigation, collection, pushing, key-door,
gravity, coordinate-toggle) for **volume**, with **oracle solvers** that double as synthetic "human
baselines" and a **train / eval-IID / eval-OOD** split for honest generalization measurement. The two
are merged in the replay buffer (`ReplayBuffer.merge`) before pretraining.

---

## 8. Measurement → objective (so we know it's working)

Every phase has a measurable gate ([PLAN §5](../PLAN.md)); each maps to an RHAE pressure:

- **Representation health (R2):** RankMe / feature-std / off-diagonal covariance (collapse alarms),
  linear-probe & kNN — `metrics/representation.py`.
- **World-model quality (R1):** 1-step latent error, **open-loop rollout error vs horizon**
  (how far imagination stays trustworthy), decoder exact-match, reward/termination accuracy —
  `metrics/world_model.py`.
- **Agent (the score, R1/R2):** the **official SDK score** over the real public games
  (`metrics/official_score.py`, `scripts/eval_real.py`); plus success rate, **actions-to-first-success**,
  and the synthetic **generalization gap** as proxies — `metrics/agent.py`.
- **Representation usefulness (R2):** the **linear-probe + kNN** game-id probe on real frames —
  `scripts/probe_representation.py` (`metrics/representation.py`).
- **Engineering (R6):** params, peak memory, **latency-per-action** (the compute↔action trade; CEM
  ~16.7 s/act vs AC ~9 ms/act) — `metrics/engineering.py`.

---

## 9. Key design decisions & trade-offs

| Decision | Rationale | Rejected alternative |
|---|---|---|
| Predict in **latent** space | cheap, stable, abstract rollouts (R1/R2) | pixel reconstruction (slow, detail-obsessed) |
| **EMA + stop-grad** anti-collapse | proven in I-/V-JEPA; no negatives needed | contrastive (needs negatives); VICReg kept as an aux knob |
| **Keep a decoder, but detached** | exact-match diagnostics for free | no decoder (MuZero) loses ARC-native measurement |
| **MCTS + CEM + actor-critic** all present | match the controller to the decision's stakes/latency (R1/R6) | a single planner everywhere |
| **Coarse click macro-actions** for MCTS | keeps the tree tractable over 4096 coords (R5) | full per-pixel branching (intractable) |
| **Per-game LoRA TTA** | closes the generalization gap on hidden games (R2) | static policy (overfits public games) |
| **Procedural generator + OOD split** | only way to get data volume + measure generalization (R2) | training on the few public games (memorization) |
| **P100-sized config** for first runs | fits 16 GB without flash-attention (R6) | full ViT-g (OOMs/too slow on P100) |

---

## 10. Honest limitations

- **It's a research bet.** Current ARC-AGI-3 SOTA is symbolic (~32% RHAE), not neural world models.
  The mitigation is staged metric gates + ablations, with hybridization deferred — not relied upon.
- **Compounding rollout error** bounds planning horizon; mitigated by the rollout loss, re-grounding
  (re-encoding every k steps), and short horizons — and measured by the rollout-error-vs-horizon curve.
- **P100 has no flash-attention**, so world-model attention is memory-heavy; the config trades token
  count / batch to fit. Larger encoders need a bigger GPU.
- **Hidden-game gap:** we now train and evaluate on the **real public games** (offline SDK), so the
  gap to the *public* set is directly measured, not assumed. The residual risk is the **private 110
  hidden games**, which we never see — per-game TTA, diverse procedural generation, and real-public
  training are the bridges, but the hidden set may exercise mechanics we under-sample.
- **Model not yet competent:** as of iteration-03 the trained model scores **below the random floor**
  (0.089 vs 0.351); a full GPU training run is what's expected to clear it. The *pipeline* is real and
  submittable; the *weights* need scale.

---

## 11. Codebase map

| Layer | Module(s) |
|---|---|
| Config | `src/arcjepa/config.py` |
| Environment | `env/types.py`, `env/arc_env.py` (**real `arc_agi`/`arcengine` binding** + test-only mock), `env/synthetic.py` (generator), `env/replay_buffer.py` (compact + `save/load`) |
| Model | `models/{grid_tokenizer,encoder,predictor,heads,decoder,world_model,transformer}.py` |
| Training | `training/{jepa_pretrain,world_model_train,masking,ema,losses,schedule}.py` |
| Planning/Control | `planning/{cem_mpc,mcts,actor_critic,intrinsic}.py` (two-hot critic, action masking, coord refine) |
| Agents | `agents/{base_agent,random_agent,frame_change_agent,jepa_agent}.py` (`base_agent.run_game`) |
| Adaptation | `adaptation/ttt.py` |
| Metrics | `metrics/{representation,world_model,agent,engineering,official_score}.py` |
| Submission | `arcjepa/submission/policy.py` (`JepaArcPolicy`), `notebooks/my_agent.py` (`MyAgent`) |
| Evaluation | `evaluation.py`, `scripts/eval_real.py` (real official score), `scripts/probe_representation.py` |
| Data / Orchestration | `scripts/{collect_trajectories,train_all,kaggle_launch,kaggle_monitor}.py`, `notebooks/kaggle_submission.py` |

---

## 12. References
- **JEPA / world model** — LeCun, *A Path Towards Autonomous Machine Intelligence* (2022) ·
  I-JEPA [2301.08243] · V-JEPA [2404.08471] · **V-JEPA 2 / 2-AC** [2506.09985]
- **Anti-collapse / metrics** — VICReg [2105.04906] · RankMe [2210.02885]
- **Model-based RL** — DreamerV3 [2301.04104] · MuZero [analyses 2102.12924, 2306.00840]
- **Test-time training** — Akyürek et al. [2411.07279]
- **ARC-AGI-3** — `docs.arcprize.org/methodology` · Executable World Models [2605.05138] ·
  Graph-Based Exploration [2512.24156]

*See [PLAN.md](../PLAN.md) for the phased roadmap, full metric definitions, and competition rules.*
