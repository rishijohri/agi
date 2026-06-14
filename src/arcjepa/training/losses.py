"""Loss functions.

- ``jepa_loss``: distance between predicted and (stop-grad) target representations.
  I-JEPA uses L2, V-JEPA/V-JEPA2 use L1.
- VICReg variance + covariance terms (anti-collapse insurance when EMA asymmetry alone is
  insufficient, or as a monitored regularizer). Formulas per arXiv:2105.04906.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def jepa_loss(pred: torch.Tensor, target: torch.Tensor, kind: str = "l1") -> torch.Tensor:
    """pred, target: [..., dim]. target should already be stop-grad'd by the caller."""
    target = target.detach()
    if kind == "l1":
        return F.l1_loss(pred, target)
    if kind == "l2":
        return F.mse_loss(pred, target)
    raise ValueError(f"unknown jepa loss kind: {kind}")


def vicreg_variance(z: torch.Tensor, gamma: float = 1.0, eps: float = 1e-4) -> torch.Tensor:
    """Hinge on per-dimension std: (1/d) Σ_j max(0, gamma - std_j). z: [N, d]."""
    std = torch.sqrt(z.var(dim=0) + eps)
    return torch.clamp(gamma - std, min=0.0).mean()


def vicreg_covariance(z: torch.Tensor) -> torch.Tensor:
    """Sum of squared off-diagonal covariances / d. z: [N, d]."""
    n, d = z.shape
    z = z - z.mean(dim=0, keepdim=True)
    cov = (z.T @ z) / max(1, n - 1)                      # [d, d]
    off_diag = cov - torch.diag(torch.diag(cov))
    return off_diag.pow(2).sum() / d


def vicreg_regularizer(z: torch.Tensor, var_weight: float, cov_weight: float,
                       gamma: float = 1.0) -> torch.Tensor:
    """Combined VIC regularizer (no invariance term — JEPA's predictor handles invariance).
    z is flattened to [N, d] over all tokens/samples in the batch."""
    z = z.reshape(-1, z.shape[-1])
    loss = z.new_zeros(())
    if var_weight > 0:
        loss = loss + var_weight * vicreg_variance(z, gamma)
    if cov_weight > 0:
        loss = loss + cov_weight * vicreg_covariance(z)
    return loss
