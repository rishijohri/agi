"""Action-conditioned world-model training (PLAN Phase 2).

Objective = teacher-forcing next-latent L1 + multi-step rollout L1 (V-JEPA 2-AC) + reward
(L1) + termination (BCE) + action-effect (BCE). The encoder is typically warm-started from
JEPA pretraining; here it continues to train jointly (freeze it via requires_grad_ if you
prefer the V-JEPA 2-AC "frozen encoder" recipe).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..config import Config
from ..models.world_model import WorldModel
from ..utils import get_device, Logger, save_checkpoint
from .losses import jepa_loss
from .ema import update_ema, ema_momentum
from .schedule import lr_at, apply_lr


def _lambda_returns(reward: torch.Tensor, value: torch.Tensor, cont: torch.Tensor,
                    gamma: float, lam: float) -> torch.Tensor:
    """TD(λ) value targets [B,T] from REAL rewards bootstrapped by the value's own estimates."""
    T = reward.shape[1]
    out = torch.zeros_like(reward)
    future = value[:, -1]
    for t in reversed(range(T)):
        nv = value[:, t + 1] if t + 1 < T else value[:, -1]
        future = reward[:, t] + gamma * cont[:, t] * ((1 - lam) * nv + lam * future)
        out[:, t] = future
    return out


def world_model_step(model: WorldModel, batch: dict[str, torch.Tensor], cfg: Config,
                     optimizer: torch.optim.Optimizer, step: int) -> dict[str, float]:
    model.train()
    grids = batch["grids"]               # [B,T,H,W]
    next_grids = batch["next_grids"]     # [B,T,H,W]
    kind = batch["action_kind"]          # [B,T]
    xy = batch["action_xy"]              # [B,T,2]
    B, T = grids.shape[:2]

    z = model.encode_seq(grids)                                   # [B,T,N,enc]
    pred_next = model.dynamics_predict(z, kind, xy)              # [B,T,N,enc] (pred of t+1)
    with torch.no_grad():
        tgt = model.target_encode(next_grids.reshape(B * T, *grids.shape[2:]))
        tgt = tgt.reshape(B, T, tgt.size(1), tgt.size(2))

    tf_loss = jepa_loss(pred_next, tgt, cfg.train.jepa_loss)

    # multi-step open-loop rollout loss (stabilizes long horizons)
    R = min(cfg.world_model.rollout_steps, T - 1)
    if R >= 1:
        roll = model.imagine(z[:, 0], kind[:, :R], xy[:, :R])    # [B,R,N,enc]
        roll_loss = jepa_loss(roll, tgt[:, :R], cfg.train.jepa_loss)
    else:
        roll_loss = torch.zeros((), device=grids.device)

    # heads on predicted next latent (reward/termination)
    out = model.head_outputs(pred_next)                          # pooled per step
    reward_loss = F.l1_loss(out["reward"], batch["reward"])
    term_loss = F.binary_cross_entropy_with_logits(out["termination_logit"], batch["done"])

    # heads on current latent: action-effect + policy prior (behavior-cloning the data policy)
    heads_z = model.heads(model.pool(z))
    eff_at = heads_z["action_effect_logit"].gather(-1, kind.unsqueeze(-1)).squeeze(-1)
    # action-effect is class-imbalanced (most actions don't change the frame, or vice-versa);
    # weight the positive class by the batch ratio so the head actually learns (GAPS A5).
    changed = batch["changed"]
    pos = changed.sum().clamp(min=1.0)
    pos_weight = ((changed.numel() - pos) / pos).detach()
    eff_loss = F.binary_cross_entropy_with_logits(eff_at, changed, pos_weight=pos_weight)
    policy_loss = F.cross_entropy(
        heads_z["policy_logits"].reshape(B * T, -1), kind.reshape(B * T))

    # value head: regress V(s_t) to TD(λ)-returns of the REAL rewards (MuZero/Dreamer). It was
    # previously never trained yet CEM/MCTS query it — grounding it makes planning real (Finding 3a).
    val = heads_z["value"]                                       # [B,T] = V(s_t)
    with torch.no_grad():
        val_target = _lambda_returns(batch["reward"], val, 1.0 - batch["done"],
                                     cfg.plan.discount, cfg.plan.gae_lambda)
    value_loss = F.l1_loss(val, val_target)

    # eval-only decoder: DETACHED per-cell cross-entropy. Trains only the decoder (no gradient
    # into the latent), turning per_cell_exact into a real latent-quality probe (GAPS A4).
    dec_loss = torch.zeros((), device=grids.device)
    if cfg.world_model.use_decoder:
        zc = z.detach().reshape(B * T, z.size(2), z.size(3))
        cell_logits = model.decode(zc)                              # [B*T,H,W,C]
        dec_loss = F.cross_entropy(cell_logits.permute(0, 3, 1, 2),
                                   grids.reshape(B * T, *grids.shape[2:]))

    total = (tf_loss + roll_loss + reward_loss + term_loss + eff_loss + policy_loss
             + value_loss + dec_loss)
    optimizer.zero_grad(set_to_none=True)
    total.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
    optimizer.step()

    m = ema_momentum(step, cfg.train.max_steps, cfg.train.ema_base, cfg.train.ema_final)
    update_ema(model.encoder, model.target_encoder, m)
    return {"tf_loss": float(tf_loss.detach()), "roll_loss": float(roll_loss.detach()),
            "reward_loss": float(reward_loss.detach()), "term_loss": float(term_loss.detach()),
            "effect_loss": float(eff_loss.detach()), "policy_loss": float(policy_loss.detach()),
            "value_loss": float(value_loss.detach()), "decoder_loss": float(dec_loss.detach())}


def _synthetic_sequence_batch(cfg: Config, rng: np.random.Generator,
                              seq_len: int, batch_size: int | None = None) -> dict[str, torch.Tensor]:
    B = batch_size or cfg.train.batch_size
    H, W, C = cfg.grid.height, cfg.grid.width, cfg.grid.num_colors
    grids = torch.as_tensor(rng.integers(0, C, size=(B, seq_len, H, W)), dtype=torch.long)
    next_grids = torch.roll(grids, shifts=-1, dims=1)
    A = cfg.action.num_action_types
    kind = torch.as_tensor(rng.integers(0, A, size=(B, seq_len)), dtype=torch.long)
    xy = torch.full((B, seq_len, 2), -1, dtype=torch.long)
    return {"grids": grids, "next_grids": next_grids, "action_kind": kind, "action_xy": xy,
            "reward": torch.zeros(B, seq_len), "done": torch.zeros(B, seq_len),
            "changed": torch.ones(B, seq_len)}


def train_world_model(cfg: Config, sampler=None, run_dir: str = "runs/wm",
                      init_model: WorldModel | None = None, ckpt_path: str | None = None,
                      ckpt_every: int = 0, use_wandb: bool = False,
                      allow_synthetic_fallback: bool = False) -> WorldModel:
    """``sampler`` is a callable(batch_size, seq_len) -> batch dict (e.g. ReplayBuffer.
    sample_sequences). Real training MUST pass a sampler over real/procedural trajectories;
    the random-sequence fallback (no dynamics) is for CI only and must be opted into."""
    if sampler is None and not allow_synthetic_fallback:
        raise RuntimeError(
            "train_world_model() called with no sampler. The random-sequence fallback has no "
            "dynamics and would produce a meaningless model. Provide ReplayBuffer.sample_sequences "
            "(train_all.py) or pass allow_synthetic_fallback=True for a no-data sanity/CI run."
        )
    device = get_device(cfg.device)
    model = (init_model or WorldModel(cfg)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr,
                            weight_decay=cfg.train.weight_decay)
    logger = Logger(run_dir, use_wandb=use_wandb, config=cfg.to_dict())
    rng = np.random.default_rng(cfg.train.seed)
    seq_len = cfg.world_model.max_context
    bs = cfg.world_model.batch_size or cfg.train.batch_size   # WM is memory-heavy -> smaller batch

    for step in range(cfg.train.max_steps):
        apply_lr(opt, lr_at(step, cfg.train.lr, cfg.train.warmup_steps, cfg.train.max_steps))
        batch = (sampler(bs, seq_len) if sampler is not None
                 else _synthetic_sequence_batch(cfg, rng, seq_len, bs))
        batch = {k: v.to(device) for k, v in batch.items()}
        metrics = world_model_step(model, batch, cfg, opt, step)
        if step % cfg.train.log_every == 0:
            logger.log(step, metrics, prefix="wm/")
        if ckpt_path and ckpt_every and step > 0 and step % ckpt_every == 0:
            save_checkpoint(model, cfg, ckpt_path)
    if ckpt_path:
        save_checkpoint(model, cfg, ckpt_path)
    logger.close()
    return model
