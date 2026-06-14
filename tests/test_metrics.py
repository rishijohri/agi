import math
import numpy as np
import torch

from arcjepa.metrics import representation as rep
from arcjepa.metrics.agent import (
    rhae_level_score, rhae_game_score, aggregate_rhae, success_rate, generalization_gap,
)
from arcjepa.env.types import EpisodeResult


def test_rhae_level_score():
    assert rhae_level_score(10, 10, solved=True) == 1.0
    assert math.isclose(rhae_level_score(20, 10, solved=True), 0.25)   # 2x actions -> 0.25
    assert rhae_level_score(10, 10, solved=False) == 0.0               # must solve
    assert rhae_level_score(60, 10, solved=True) == 0.0                # > 5x cutoff
    assert rhae_level_score(5, 10, solved=True) == 1.0                 # capped at 1.0


def test_rhae_game_weighting():
    # later levels weighted more (1-indexed): perfect on both -> 1.0
    assert math.isclose(rhae_game_score({1: 1.0, 2: 1.0}), 1.0)
    # perfect on level 2 only -> (1*0 + 2*1)/(1+2) = 0.666...
    assert math.isclose(rhae_game_score({1: 0.0, 2: 1.0}), 2 / 3)


def test_aggregate_rhae():
    results = [
        EpisodeResult("g1", 1, solved=True, actions_used=10),
        EpisodeResult("g1", 2, solved=True, actions_used=20),
    ]
    hb = {("g1", 1): 10, ("g1", 2): 10}
    out = aggregate_rhae(results, hb)
    # level1=1.0, level2=0.25 -> game = (1*1 + 2*0.25)/3 = 0.5
    assert math.isclose(out["rhae_game::g1"], 0.5)
    assert math.isclose(out["rhae_total"], 0.5)
    assert success_rate(results) == 1.0


def test_generalization_gap():
    assert generalization_gap(0.8, 0.3) == 0.5


def test_collapse_metrics_detect_collapse():
    healthy = torch.randn(256, 32)
    # RankMe is scale-invariant -> it catches *rank* collapse (few active directions),
    # not magnitude. Build a genuinely low-rank embedding (rank 2).
    rank_collapsed = torch.randn(256, 2) @ torch.randn(2, 32)
    assert rep.rankme(healthy) > rep.rankme(rank_collapsed)
    assert rep.rankme(rank_collapsed) < 4.0
    # feature_std catches *magnitude* collapse (near-constant features).
    mag_collapsed = 1e-3 * torch.randn(256, 32)
    assert rep.feature_std(healthy) > rep.feature_std(mag_collapsed)


def test_linear_probe_and_knn():
    rng = np.random.default_rng(0)
    # two separable gaussian clusters
    z0 = rng.normal(-2, 0.5, (100, 8)); z1 = rng.normal(2, 0.5, (100, 8))
    z = np.concatenate([z0, z1]); y = np.array([0] * 100 + [1] * 100)
    idx = rng.permutation(200); tr, te = idx[:150], idx[150:]
    assert rep.linear_probe_accuracy(z[tr], y[tr], z[te], y[te]) > 0.9
    assert rep.knn_accuracy(z[tr], y[tr], z[te], y[te], k=5) > 0.9
