"""Agent / planning metrics (PLAN §5.3), including the official RHAE score.

RHAE (Relative Human Action Efficiency):
    level_score = min(human_baseline_actions / agent_actions, 1.0) ** 2
    (0 if agent exceeds cutoff_mult x human_baseline; level-completion required)
    game_score  = Σ_L (L * level_score_L) / Σ_L L          # 1-indexed level weighting
    total_score = mean over games (game_score)

⚠️ Verify constants (cutoff_mult, cap) against the live methodology page (PLAN §10).
"""
from __future__ import annotations

from collections import defaultdict

from ..env.types import EpisodeResult


def rhae_level_score(agent_actions: int, human_baseline: int, solved: bool,
                     cutoff_mult: float = 5.0, cap: float = 1.0) -> float:
    if not solved or agent_actions <= 0:
        return 0.0
    if agent_actions > cutoff_mult * human_baseline:
        return 0.0
    ratio = min(human_baseline / agent_actions, cap)
    return ratio ** 2


def rhae_game_score(level_scores: dict[int, float]) -> float:
    """Level-number-weighted average (later/harder levels weighted more). level is 1-indexed."""
    if not level_scores:
        return 0.0
    num = sum(L * s for L, s in level_scores.items())
    den = sum(level_scores.keys())
    return num / den if den else 0.0


def aggregate_rhae(results: list[EpisodeResult], human_baselines: dict[tuple[str, int], int],
                   cutoff_mult: float = 5.0) -> dict[str, float]:
    """Compute per-level, per-game, and total RHAE from episode results.

    ``human_baselines`` maps (game_id, level) -> baseline action count. Missing baselines
    fall back to the agent's own action count (=> level_score 1.0 if solved) and are flagged.
    """
    per_game_levels: dict[str, dict[int, float]] = defaultdict(dict)
    missing = 0
    for r in results:
        key = (r.game_id, r.level)
        if key in human_baselines:
            hb = human_baselines[key]
        else:
            hb = r.actions_used
            missing += 1
        per_game_levels[r.game_id][r.level] = rhae_level_score(
            r.actions_used, hb, r.solved, cutoff_mult)
    game_scores = {g: rhae_game_score(ls) for g, ls in per_game_levels.items()}
    total = sum(game_scores.values()) / len(game_scores) if game_scores else 0.0
    return {"rhae_total": total, "num_games": len(game_scores),
            "missing_baselines": missing,
            **{f"rhae_game::{g}": s for g, s in game_scores.items()}}


def success_rate(results: list[EpisodeResult]) -> float:
    return sum(r.solved for r in results) / len(results) if results else 0.0


def actions_to_first_success(results: list[EpisodeResult]) -> dict[str, float]:
    """Mean actions used on solved levels (sample efficiency). Unsolved excluded."""
    solved = [r.actions_used for r in results if r.solved]
    return {"mean_actions_to_success": sum(solved) / len(solved) if solved else float("inf"),
            "num_solved": len(solved)}


def generalization_gap(train_metric: float, heldout_metric: float) -> float:
    """Positive => worse on unseen games (overfitting). The number to drive toward 0."""
    return train_metric - heldout_metric


def agent_report(results: list[EpisodeResult], human_baselines: dict[tuple[str, int], int],
                 cutoff_mult: float = 5.0) -> dict[str, float]:
    return {**aggregate_rhae(results, human_baselines, cutoff_mult),
            "success_rate": success_rate(results),
            **actions_to_first_success(results)}
