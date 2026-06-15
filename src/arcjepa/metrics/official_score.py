"""Official ARC-AGI-3 scoring — the *real* competition criteria, via the SDK.

The competition score per level is::

    level_score = min((human_baseline_actions / agent_actions) ** 2 * 100, 115)   # if level won, else 0

per game it is the level-index-weighted average of level scores, and the leaderboard number is
the mean over games of each game's best run. This is implemented by the SDK's
``arc_agi.scorecard.EnvironmentScoreCalculator`` — we use it directly rather than re-deriving
it, so our offline number matches what the gateway computes (the only authoritative scorer).

Two entry points:
* ``scorecard_to_report`` — turn an ``EnvironmentScorecard`` (from ``ArcEnv.close_scorecard()``)
  into a plain dict for logging / eval_report.json.
* ``score_game`` — compute a single game's ``EnvironmentScore`` from per-level action counts and
  the metadata baselines (used to cross-check, and to score without sharing the SDK card).

Note: the SDK score is RHAE^2 * 100 (0..115), i.e. ~100 == human parity. Our legacy
``metrics.agent.rhae_*`` (clamped at 1.0, scaled 0..1) is kept only as an approximation and is
clearly labelled as such wherever both are reported.
"""
from __future__ import annotations

from typing import Any, Sequence


def score_game(baseline_actions: Sequence[int], level_actions: Sequence[int],
               completed: Sequence[bool], resets: int = 0) -> dict[str, Any]:
    """Compute one game's official score via the SDK calculator.

    Args:
        baseline_actions: human baseline action count per level (from metadata.json).
        level_actions: actions the agent spent on each level (same order/length).
        completed: whether each level was completed.
    """
    from arc_agi.scorecard import EnvironmentScoreCalculator  # lazy: needs the SDK

    calc = EnvironmentScoreCalculator(resets=resets)
    n = min(len(baseline_actions), len(level_actions), len(completed))
    for i in range(n):
        calc.add_level(level_index=i + 1, completed=bool(completed[i]),
                       actions_taken=int(level_actions[i]),
                       baseline_actions=int(baseline_actions[i]))
    s = calc.to_score()
    return {"score": float(s.score), "levels_completed": int(s.levels_completed),
            "actions": int(s.actions), "level_scores": [float(x) for x in (s.level_scores or [])]}


def game_result_to_score(result, baseline_actions: Sequence[int]) -> dict[str, Any]:
    """Score a :class:`GameResult` from run_game against the game's human baselines.

    Derives per-level action counts from the level-transition marks; the level reached but not
    finished (if any) contributes 0. This reproduces the SDK gateway accounting offline."""
    la = result.level_actions()                     # actions per *completed* level
    completed = [True] * len(la)
    # account for the in-progress (unfinished) level, if the game wasn't fully won
    spent = sum(la)
    if not result.won and result.actions_used > spent and len(la) < len(baseline_actions):
        la = list(la) + [result.actions_used - spent]
        completed = completed + [False]
    return score_game(baseline_actions, la, completed, resets=result.resets)


def scorecard_to_report(sc) -> dict[str, Any]:
    """Flatten an ``EnvironmentScorecard`` (the authoritative offline score) into a dict."""
    if sc is None:
        return {"official_score": 0.0, "total_environments": 0, "games": {}}
    games: dict[str, Any] = {}
    for env in sc.environments:                     # EnvironmentScoreList per game
        best = max(env.runs, key=lambda r: r.score) if env.runs else None
        games[env.id] = {
            "score": round(float(env.score), 3),
            "levels_completed": int(env.levels_completed),
            "actions": int(env.actions),
            "level_scores": [round(float(x), 1) for x in (best.level_scores or [])] if best else [],
            "level_actions": list(best.level_actions or []) if best else [],
            "level_baselines": list(best.level_baseline_actions or []) if best else [],
        }
    return {
        "official_score": round(float(sc.score), 3),
        "total_environments": int(sc.total_environments),
        "total_levels_completed": int(sc.total_levels_completed),
        "total_levels": int(sc.total_levels),
        "total_actions": int(sc.total_actions),
        "games": games,
    }


__all__ = ["score_game", "game_result_to_score", "scorecard_to_report"]
