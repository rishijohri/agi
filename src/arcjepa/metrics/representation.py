"""Representation-quality & collapse metrics (PLAN §5.1).

RankMe + VICReg var/cov are label-free collapse alarms; linear-probe and kNN measure
usefulness and need labels (e.g. cell-color / object-id / reward bucket).
"""
from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def rankme(z: torch.Tensor, eps: float = 1e-7) -> float:
    """Effective rank = exp(entropy of normalized singular-value spectrum). z: [N, d].

    Range [1, min(N,d)]; falling toward 1 => dimensional collapse. NOTE: less reliable for
    joint-predictive (I-JEPA-like) features — pair with feature_std / off_diag_cov.
    """
    # svdvals isn't implemented on MPS; run it on CPU (the [N,d] matrix is tiny).
    z = z.reshape(z.shape[0], -1).float().cpu()
    s = torch.linalg.svdvals(z)
    p = s / (s.sum() + eps) + eps
    entropy = -(p * p.log()).sum()
    return float(torch.exp(entropy).cpu())


@torch.no_grad()
def feature_std(z: torch.Tensor, eps: float = 1e-4) -> float:
    """Mean per-dimension standard deviation. Near 0 => collapse. z: [N, d]."""
    z = z.reshape(z.shape[0], -1).float()
    return float(torch.sqrt(z.var(dim=0) + eps).mean().cpu())


@torch.no_grad()
def off_diag_cov(z: torch.Tensor) -> float:
    """Mean squared off-diagonal covariance (informational collapse). z: [N, d]."""
    z = z.reshape(z.shape[0], -1).float()
    n, d = z.shape
    z = z - z.mean(dim=0, keepdim=True)
    cov = (z.T @ z) / max(1, n - 1)
    off = cov - torch.diag(torch.diag(cov))
    return float((off.pow(2).sum() / d).cpu())


@torch.no_grad()
def collapse_report(z: torch.Tensor) -> dict[str, float]:
    return {"rankme": rankme(z), "feature_std": feature_std(z), "off_diag_cov": off_diag_cov(z)}


def linear_probe_accuracy(train_z: np.ndarray, train_y: np.ndarray,
                          test_z: np.ndarray, test_y: np.ndarray, max_iter: int = 200) -> float:
    """Frozen-feature linear probe (logistic regression). Returns test accuracy."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=max_iter))
    clf.fit(train_z, train_y)
    return float(clf.score(test_z, test_y))


def knn_accuracy(train_z: np.ndarray, train_y: np.ndarray,
                 test_z: np.ndarray, test_y: np.ndarray, k: int = 10) -> float:
    """Cosine kNN classification accuracy on frozen features."""
    from sklearn.neighbors import KNeighborsClassifier
    clf = KNeighborsClassifier(n_neighbors=k, metric="cosine")
    clf.fit(train_z, train_y)
    return float(clf.score(test_z, test_y))
