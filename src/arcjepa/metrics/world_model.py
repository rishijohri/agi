"""World-model quality metrics (PLAN §5.2).

All operate on a WorldModel + a batch of ground-truth sequences. Targets for latent error
are the EMA target encoder's reps (the JEPA-native target), stop-grad'd.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.no_grad()
def one_step_latent_error(model, grids: torch.Tensor, action_kind: torch.Tensor,
                          action_xy: torch.Tensor) -> dict[str, float]:
    """Teacher-forced 1-step error. grids [B,T,H,W]; actions [B,T]/[B,T,2]."""
    z = model.encode_seq(grids)                                   # [B,T,N,enc]
    pred_next = model.dynamics_predict(z, action_kind, action_xy)  # predicts t+1 from t
    B, T = grids.shape[:2]
    tgt = model.target_encode(grids[:, 1:].reshape(B * (T - 1), *grids.shape[2:]))
    tgt = tgt.reshape(B, T - 1, tgt.size(1), tgt.size(2))
    pred = pred_next[:, : T - 1]
    l1 = F.l1_loss(pred, tgt).item()
    cos = 1.0 - F.cosine_similarity(pred.flatten(2), tgt.flatten(2), dim=-1).mean().item()
    return {"latent_l1": l1, "latent_cos_err": cos}


@torch.no_grad()
def open_loop_rollout_error(model, grids: torch.Tensor, action_kind: torch.Tensor,
                            action_xy: torch.Tensor) -> dict[str, float]:
    """Compounding error over the horizon. Returns per-step L1 + summary (AUC, H*)."""
    B, T = grids.shape[:2]
    init = model.encode(grids[:, 0])                              # [B,N,enc]
    H = T - 1
    preds = model.imagine(init, action_kind[:, :H], action_xy[:, :H])  # [B,H,N,enc]
    errs = []
    for t in range(H):
        tgt = model.target_encode(grids[:, t + 1])
        errs.append(F.l1_loss(preds[:, t], tgt).item())
    errs_t = torch.tensor(errs)
    auc = float(errs_t.mean())
    thresh = 2.0 * errs[0] if errs else 0.0
    h_star = next((t + 1 for t, e in enumerate(errs) if e > thresh), H)
    return {"rollout_auc": auc, "rollout_h_star": float(h_star),
            **{f"rollout_l1_t{t+1}": e for t, e in enumerate(errs)}}


@torch.no_grad()
def decoder_exact_match(model, grids: torch.Tensor, action_kind: torch.Tensor,
                        action_xy: torch.Tensor, open_loop: bool = False) -> dict[str, float]:
    """Per-cell + whole-grid exact-match of decoded predicted next frames (ARC-native).

    Requires model.decoder. open_loop=False => 1-step (teacher forced); True => rollout.
    """
    if model.decoder is None:
        return {}
    B, T = grids.shape[:2]
    H = T - 1
    if open_loop:
        init = model.encode(grids[:, 0])
        preds = model.imagine(init, action_kind[:, :H], action_xy[:, :H])  # [B,H,N,enc]
    else:
        z = model.encode_seq(grids)
        preds = model.dynamics_predict(z, action_kind, action_xy)[:, :H]   # [B,H,N,enc]
    logits = model.decode(preds.reshape(B * H, *preds.shape[2:]))           # [B*H,Hh,Ww,C]
    pred_cells = logits.argmax(dim=-1).reshape(B, H, *grids.shape[2:])
    truth = grids[:, 1 : H + 1]
    per_cell = (pred_cells == truth).float().mean().item()
    whole = (pred_cells == truth).reshape(B, H, -1).all(dim=-1).float().mean().item()
    return {"per_cell_exact": per_cell, "whole_grid_exact": whole}


@torch.no_grad()
def reward_termination_accuracy(model, grids: torch.Tensor, action_kind: torch.Tensor,
                                action_xy: torch.Tensor, reward: torch.Tensor,
                                done: torch.Tensor) -> dict[str, float]:
    """Reward MAE + termination accuracy from the heads on predicted next latents."""
    z = model.encode_seq(grids)
    pred_next = model.dynamics_predict(z, action_kind, action_xy)
    out = model.head_outputs(pred_next)                          # pooled over patches
    B, T = grids.shape[:2]
    reward_mae = F.l1_loss(out["reward"][:, : T - 1], reward[:, : T - 1]).item()
    term_pred = (out["termination_logit"] > 0).float()
    term_acc = (term_pred[:, : T - 1] == done[:, : T - 1]).float().mean().item()
    return {"reward_mae": reward_mae, "termination_acc": term_acc}
