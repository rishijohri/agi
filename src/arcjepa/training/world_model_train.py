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
    eff_loss = F.binary_cross_entropy_with_logits(eff_at, batch["changed"])
    policy_loss = F.cross_entropy(
        heads_z["policy_logits"].reshape(B * T, -1), kind.reshape(B * T))

    total = tf_loss + roll_loss + reward_loss + term_loss + eff_loss + policy_loss
    optimizer.zero_grad(set_to_none=True)
    total.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
    optimizer.step()

    m = ema_momentum(step, cfg.train.max_steps, cfg.train.ema_base, cfg.train.ema_final)
    update_ema(model.encoder, model.target_encoder, m)
    return {"tf_loss": float(tf_loss.detach()), "roll_loss": float(roll_loss.detach()),
            "reward_loss": float(reward_loss.detach()), "term_loss": float(term_loss.detach()),
            "effect_loss": float(eff_loss.detach()), "policy_loss": float(policy_loss.detach())}


def _synthetic_sequence_batch(cfg: Config, rng: np.random.Generator,
                              seq_len: int) -> dict[str, torch.Tensor]:
    B, H, W, C = cfg.train.batch_size, cfg.grid.height, cfg.grid.width, cfg.grid.num_colors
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
                      ckpt_every: int = 0, use_wandb: bool = False) -> WorldModel:
    """``sampler`` is a callable(batch_size, seq_len) -> batch dict (e.g. ReplayBuffer.
    sample_sequences). Falls back to synthetic sequences so the loop runs without data."""
    device = get_device(cfg.device)
    model = (init_model or WorldModel(cfg)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr,
                            weight_decay=cfg.train.weight_decay)
    logger = Logger(run_dir, use_wandb=use_wandb, config=cfg.to_dict())
    rng = np.random.default_rng(cfg.train.seed)
    seq_len = cfg.world_model.max_context

    for step in range(cfg.train.max_steps):
        batch = (sampler(cfg.train.batch_size, seq_len) if sampler is not None
                 else _synthetic_sequence_batch(cfg, rng, seq_len))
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
