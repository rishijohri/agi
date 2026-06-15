"""Single source of truth for all hyperparameters.

Every module reads its config from these dataclasses. Two presets are provided:
- ``dev_config()``   : tiny, fast — for iteration on Apple M3 (MPS) / CPU.
- ``full_config()``  : the real-run scale — for cloud / Kaggle GPU pretraining.

Load/override from YAML with ``Config.from_yaml(path)`` (see ``configs/``).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any
import yaml


# ---------------------------------------------------------------------------
# Environment / grid
# ---------------------------------------------------------------------------
@dataclass
class GridConfig:
    height: int = 64          # ARC-AGI-3 frames are 64x64
    width: int = 64
    num_colors: int = 16      # 16-color discrete palette
    pad_index: int = 16       # extra index for padding (=> embedding has num_colors+1 rows)
    patch_size: int = 4       # 4 => 16x16 = 256 tokens; tune for object granularity vs cost

    @property
    def num_patches(self) -> int:
        return (self.height // self.patch_size) * (self.width // self.patch_size)

    @property
    def vocab_size(self) -> int:
        return self.num_colors + 1  # + pad


@dataclass
class ActionConfig:
    # ACTION1..5 simple, ACTION6 click(x,y), ACTION7 undo, plus RESET. Verify enum vs SDK (PLAN §1.2).
    num_simple_actions: int = 5
    has_undo: bool = True
    has_click: bool = True           # ACTION6 with (x, y) in [0, 63]
    coord_range: int = 64

    @property
    def num_action_types(self) -> int:
        # simple actions + (undo?) + (click?)  -- click carries continuous-ish (x,y) params separately
        return self.num_simple_actions + int(self.has_undo) + int(self.has_click)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
@dataclass
class EncoderConfig:
    dim: int = 256
    depth: int = 6
    heads: int = 8
    mlp_ratio: float = 4.0
    dropout: float = 0.0


@dataclass
class PredictorConfig:
    # JEPA convention: a *narrow* predictor. dim 384 in I-/V-JEPA.
    dim: int = 384
    depth: int = 6
    heads: int = 6
    mlp_ratio: float = 4.0
    dropout: float = 0.0


@dataclass
class WorldModelConfig:
    # Action-conditioned, block-causal predictor (V-JEPA 2-AC style). Larger than the SSL predictor.
    dim: int = 384
    depth: int = 8
    heads: int = 6
    mlp_ratio: float = 4.0
    dropout: float = 0.0             # >0 enables MC-dropout disagreement (planning/intrinsic.py)
    max_context: int = 16            # how many past steps the block-causal predictor attends to
    rollout_steps: int = 2           # multi-step rollout in the training loss (V-JEPA 2-AC uses 2)
    use_decoder: bool = True         # eval-only per-cell decoder (detached from latent)
    batch_size: int = 0              # 0 => use train.batch_size; set smaller for the memory-heavy WM stage


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
@dataclass
class MaskingConfig:
    # I-JEPA spatial multi-block + V-JEPA tube masking. See training/masking.py.
    num_target_blocks: int = 4
    target_scale: tuple[float, float] = (0.15, 0.20)
    target_aspect: tuple[float, float] = (0.75, 1.5)
    context_scale: tuple[float, float] = (0.85, 1.0)
    tube_mask_ratio: float = 0.9     # temporal (V-JEPA) effective ratio
    use_tube: bool = False           # True => V-JEPA tube masking over frame clips (else spatial I-JEPA)
    tube_len: int = 4                # clip length when use_tube (frames per JEPA sample)


@dataclass
class TrainConfig:
    lr: float = 1e-3
    weight_decay: float = 0.05
    warmup_steps: int = 500
    max_steps: int = 20_000
    batch_size: int = 64
    grad_clip: float = 1.0
    weight_decay_final: float = 0.0  # >0 => cosine wd schedule weight_decay->weight_decay_final (I-JEPA 0.04->0.4)
    # EMA target encoder momentum schedule (I-JEPA 0.996->1.0; V-JEPA 0.998->1.0)
    ema_base: float = 0.998
    ema_final: float = 1.0
    jepa_loss: str = "l1"            # "l1" (V-JEPA) or "l2" (I-JEPA)
    vicreg_var_weight: float = 0.0   # >0 to add VICReg variance/cov aux (anti-collapse insurance)
    vicreg_cov_weight: float = 0.0
    seed: int = 0
    log_every: int = 50
    eval_every: int = 1000
    ckpt_dir: str = "checkpoints"


# ---------------------------------------------------------------------------
# Planning / agent
# ---------------------------------------------------------------------------
@dataclass
class PlanConfig:
    horizon: int = 5                 # imagination/planning horizon (keep short: error compounds)
    cem_iters: int = 4
    cem_population: int = 64
    cem_elites: int = 8
    mcts_simulations: int = 50       # MuZero-style latent tree search budget per action
    click_grid: int = 4             # MCTS coarsens ACTION6 to a click_grid x click_grid macro-set
    c_puct: float = 1.25            # PUCT exploration constant
    discount: float = 0.99
    gae_lambda: float = 0.95        # lambda-return mixing (actor-critic)
    entropy_coef: float = 0.01      # actor entropy bonus
    action_cost: float = 0.01        # discourages wasted actions (mirrors RHAE)
    intrinsic_weight: float = 1.0    # novelty exploration drive (decays as reward signal appears)
    disagreement_weight: float = 0.0 # MC-dropout model-disagreement bonus (needs world_model.dropout>0)
    curiosity_weight: float = 0.0    # prediction-error curiosity on real transitions (agent.observe)
    goal_weight: float = 0.0         # self-generated goal: proximity bonus to a known level-up latent
    lookahead_samples: int = 0       # >0 => ACPlanner re-ranks K actor proposals 1 step via the WM (Finding 2)
    bc_weight: float = 0.0           # >0 => behavior-clone the AC actor toward real data actions (Finding 3b)
    value_bins: int = 0              # >0 => DreamerV3 two-hot symlog critic with this many bins
    coord_refine_iters: int = 0      # >0 => refine MCTS ACTION6 (x,y) with a short local CEM
    coord_refine_pop: int = 24       # population for the coordinate refinement
    max_actions_per_level: int = 200 # safety cap; real cutoff is 5x human baseline


@dataclass
class TTAConfig:
    enabled: bool = True
    lora_rank: int = 8
    adapt_steps: int = 50
    adapt_lr: float = 1e-4
    adapt_every: int = 0             # >0 => run per-game LoRA TTA every N actions during play/submission
    time_budget_s: float = 0.0       # 0 => no cap (set under the Kaggle submission runtime limit)


# ---------------------------------------------------------------------------
# Top-level
# ---------------------------------------------------------------------------
@dataclass
class Config:
    grid: GridConfig = field(default_factory=GridConfig)
    action: ActionConfig = field(default_factory=ActionConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    predictor: PredictorConfig = field(default_factory=PredictorConfig)
    world_model: WorldModelConfig = field(default_factory=WorldModelConfig)
    masking: MaskingConfig = field(default_factory=MaskingConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    plan: PlanConfig = field(default_factory=PlanConfig)
    tta: TTAConfig = field(default_factory=TTAConfig)
    device: str = "auto"             # "auto" | "cuda" | "mps" | "cpu"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_yaml(self, path: str) -> None:
        with open(path, "w") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Config":
        sub = {
            "grid": GridConfig, "action": ActionConfig, "encoder": EncoderConfig,
            "predictor": PredictorConfig, "world_model": WorldModelConfig,
            "masking": MaskingConfig, "train": TrainConfig, "plan": PlanConfig, "tta": TTAConfig,
        }
        kwargs: dict[str, Any] = {}
        for k, klass in sub.items():
            if k in data and isinstance(data[k], dict):
                # tuples come back from yaml as lists; dataclasses accept them fine for our use
                kwargs[k] = klass(**data[k])
        if "device" in data:
            kwargs["device"] = data["device"]
        return cls(**kwargs)


def dev_config() -> Config:
    """Tiny preset for fast iteration on M3 / CPU."""
    c = Config()
    c.grid.patch_size = 8            # 8x8 = 64 tokens (cheaper)
    c.encoder = EncoderConfig(dim=128, depth=3, heads=4)
    c.predictor = PredictorConfig(dim=128, depth=3, heads=4)
    c.world_model = WorldModelConfig(dim=128, depth=3, heads=4, max_context=8)
    c.train.batch_size = 16
    c.train.max_steps = 1000
    c.plan.horizon = 3
    c.plan.cem_population = 16
    c.plan.mcts_simulations = 16
    c.plan.click_grid = 3
    return c


def full_config() -> Config:
    """Large-GPU preset (e.g. A100/H100 with >40 GB). For the P100 Kaggle kernel use
    ``configs/kaggle.yaml`` instead — this preset's token count is too heavy for 16 GB.
    Enables the DreamerV3 critic + intrinsic refinements so they're exercised at scale."""
    c = Config()
    c.grid.patch_size = 8                              # 64 tokens (keeps WM attention tractable)
    c.encoder = EncoderConfig(dim=512, depth=12, heads=8)
    c.predictor = PredictorConfig(dim=384, depth=6, heads=6)
    c.world_model = WorldModelConfig(dim=512, depth=12, heads=8, max_context=16, dropout=0.1)
    c.train.batch_size = 128
    c.train.max_steps = 200_000
    c.train.weight_decay_final = 0.4                  # I-JEPA wd schedule 0.05->0.4
    c.plan.value_bins = 41                            # DreamerV3 two-hot symlog critic
    c.plan.disagreement_weight = 0.1                  # needs world_model.dropout>0 (set above)
    c.plan.goal_weight = 0.5
    return c
