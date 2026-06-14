"""Evaluation harness: run an agent over games/levels and report RHAE + the generalization
gap (PLAN §5.3, §5.5). Used by scripts/run_agent.py and the Kaggle submission entrypoint.
"""
from __future__ import annotations

from .agents.base_agent import run_episode, Agent
from .env.arc_env import Env
from .env.synthetic import (
    NUM_LEVELS, human_baselines as compute_baselines, default_splits, SyntheticArcEnv,
)
from .config import GridConfig, ActionConfig
from .metrics.agent import agent_report, aggregate_rhae, generalization_gap


def evaluate(env: Env, agent: Agent, game_ids: list[str], num_levels: int = NUM_LEVELS,
             max_actions: int = 200, human_baselines: dict | None = None,
             tta: bool = False, adapt_every: int = 20) -> tuple[list, dict]:
    """Run ``agent`` over each (game, level) and return (results, report incl. RHAE)."""
    results = []
    for gid in game_ids:
        for level in range(num_levels):
            results.append(run_episode(
                env, agent, game_id=gid, max_actions=max_actions, level=level,
                adapt_every=adapt_every if tta else 0))
    report = agent_report(results, human_baselines or {})
    return results, report


def generalization_gap_report(grid: GridConfig, action: ActionConfig, agent: Agent,
                              n_games: int = 5, num_levels: int = 4, max_actions: int = 200,
                              tta: bool = False) -> dict:
    """Measure RHAE on seen-family/unseen-seed (IID) vs unseen-family (OOD) games and the gap.

    This is the headline generalization metric for the JEPA bet — a large positive gap means
    the world model memorized rather than generalized.
    """
    splits = default_splits(n_eval=n_games)
    iid_ids, ood_ids = splits["eval_iid"], splits["eval_ood"]
    env = SyntheticArcEnv(grid, action, iid_ids + ood_ids)

    hb = compute_baselines(grid, action, iid_ids + ood_ids, num_levels)
    _, iid_rep = evaluate(env, agent, iid_ids, num_levels, max_actions, hb, tta)
    _, ood_rep = evaluate(env, agent, ood_ids, num_levels, max_actions, hb, tta)
    return {
        "rhae_iid": iid_rep["rhae_total"],
        "rhae_ood": ood_rep["rhae_total"],
        "success_iid": iid_rep["success_rate"],
        "success_ood": ood_rep["success_rate"],
        "rhae_gap": generalization_gap(iid_rep["rhae_total"], ood_rep["rhae_total"]),
    }


__all__ = ["evaluate", "generalization_gap_report"]
