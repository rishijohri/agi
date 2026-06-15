"""I-JEPA / V-JEPA self-supervised pretraining of the grid encoder (PLAN Phase 1).

The training *step* is fully implemented; the data source is pluggable. A synthetic-grid
fallback lets the loop run end-to-end with no data (sanity check / CI). Swap in real
trajectories (replay buffer) or the procedural game generator for actual pretraining.
"""
from __future__ import annotations

from typing import Callable, Iterator
import numpy as np
import torch

from ..config import Config
from ..models.world_model import WorldModel
from ..utils import get_device, Logger, save_checkpoint
from .masking import make_jepa_masks, make_tube_mask
from .ema import update_ema, ema_momentum
from .schedule import lr_at, apply_lr, wd_at, apply_wd
from .losses import jepa_loss, vicreg_regularizer
from ..metrics.representation import collapse_report


def _gather(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    return torch.gather(x, 1, index.unsqueeze(-1).expand(-1, -1, x.size(-1)))


def jepa_pretrain_step(model: WorldModel, grids: torch.Tensor, cfg: Config,
                       optimizer: torch.optim.Optimizer, step: int,
                       masks: tuple[torch.Tensor, torch.Tensor] | None = None) -> dict[str, float]:
    model.train()
    B = grids.size(0)
    gh, gw = model.encoder.tokenizer.grid_h, model.encoder.tokenizer.grid_w
    ctx_idx, tgt_idx = masks if masks is not None else make_jepa_masks(gh, gw, cfg.masking, B, grids.device)

    context_repr = model.encode(grids, token_index=ctx_idx)        # [B,K,enc]
    with torch.no_grad():
        target_full = model.target_encode(grids)                   # [B,N,enc]
        target = _gather(target_full, tgt_idx)                     # [B,M,enc]
    pred = model.jepa_predict(context_repr, ctx_idx, tgt_idx)       # [B,M,enc]

    loss = jepa_loss(pred, target, cfg.train.jepa_loss)
    reg = vicreg_regularizer(context_repr, cfg.train.vicreg_var_weight,
                             cfg.train.vicreg_cov_weight)
    total = loss + reg

    optimizer.zero_grad(set_to_none=True)
    total.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
    optimizer.step()

    m = ema_momentum(step, cfg.train.max_steps, cfg.train.ema_base, cfg.train.ema_final)
    update_ema(model.encoder, model.target_encoder, m)
    return {"jepa_loss": float(loss.detach()), "vicreg": float(reg.detach()), "ema_m": m}


def _synthetic_grid_batch(cfg: Config, rng: np.random.Generator) -> torch.Tensor:
    """Fallback: random grids with a few colored rectangles (structure to learn)."""
    B, H, W, C = cfg.train.batch_size, cfg.grid.height, cfg.grid.width, cfg.grid.num_colors
    g = np.zeros((B, H, W), dtype=np.int64)
    for b in range(B):
        for _ in range(rng.integers(1, 5)):
            color = int(rng.integers(1, C))
            h, w = rng.integers(2, H // 2), rng.integers(2, W // 2)
            top, left = rng.integers(0, H - h), rng.integers(0, W - w)
            g[b, top:top + h, left:left + w] = color
    return torch.as_tensor(g)


def pretrain(cfg: Config, data_iter: Iterator[torch.Tensor] | None = None,
             run_dir: str = "runs/jepa", ckpt_path: str | None = None,
             ckpt_every: int = 0, use_wandb: bool = False,
             allow_synthetic_fallback: bool = False) -> WorldModel:
    if data_iter is None and not allow_synthetic_fallback:
        raise RuntimeError(
            "pretrain() called with no data_iter. Real training must provide data (real "
            "ARC-AGI-3 trajectories and/or the procedural generator via train_all.py). Pass "
            "allow_synthetic_fallback=True ONLY for a no-data sanity/CI run on random grids."
        )
    device = get_device(cfg.device)
    model = WorldModel(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr,
                            weight_decay=cfg.train.weight_decay)
    logger = Logger(run_dir, use_wandb=use_wandb, config=cfg.to_dict())
    rng = np.random.default_rng(cfg.train.seed)

    gh, gw = model.encoder.tokenizer.grid_h, model.encoder.tokenizer.grid_w
    for step in range(cfg.train.max_steps):
        apply_lr(opt, lr_at(step, cfg.train.lr, cfg.train.warmup_steps, cfg.train.max_steps))
        apply_wd(opt, wd_at(step, cfg.train.weight_decay, cfg.train.weight_decay_final,
                            cfg.train.max_steps))
        if cfg.masking.use_tube:
            # V-JEPA tube masking: a clip [B,T,H,W] with ONE spatial mask shared across its frames
            clip = next(data_iter)
            B0, T = clip.shape[:2]
            grids = clip.reshape(B0 * T, *clip.shape[2:]).to(device)
            masks = make_tube_mask(gh * gw, cfg.masking.tube_mask_ratio, grids.size(0), device)
            metrics = jepa_pretrain_step(model, grids, cfg, opt, step, masks=masks)
        else:
            grids = (next(data_iter) if data_iter is not None
                     else _synthetic_grid_batch(cfg, rng)).to(device)
            metrics = jepa_pretrain_step(model, grids, cfg, opt, step)
        if step % cfg.train.log_every == 0:
            with torch.no_grad():
                z = model.encode(grids).reshape(-1, cfg.encoder.dim)
            metrics.update(collapse_report(z))
            logger.log(step, metrics, prefix="jepa/")
        if ckpt_path and ckpt_every and step > 0 and step % ckpt_every == 0:
            save_checkpoint(model, cfg, ckpt_path)
    if ckpt_path:
        save_checkpoint(model, cfg, ckpt_path)
    logger.close()
    return model
