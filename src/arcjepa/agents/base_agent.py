"""Agent interface + the env interaction loop that produces EpisodeResults (for RHAE)."""
from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np

from ..env.types import Action, Frame, Transition, EpisodeResult, GameResult, GameState
from ..env.arc_env import Env


class Agent(ABC):
    @abstractmethod
    def act(self, frame: Frame) -> Action: ...

    def reset(self, game_id: str | None = None) -> None:  # optional override
        pass

    def observe(self, transition: Transition) -> None:    # optional: learning / novelty memory
        pass


def run_episode(env: Env, agent: Agent, game_id: str | None = None,
                max_actions: int = 200, level: int = 0,
                adapt_every: int = 0) -> EpisodeResult:
    """Run one episode (level). If ``adapt_every`` > 0 and the agent supports ``adapt()``,
    the agent runs test-time adaptation every ``adapt_every`` actions (online TTA within the
    action budget — faithful to ARC-AGI-3, where every action counts)."""
    frame = env.reset(game_id, level=level)
    agent.reset(game_id)
    transitions: list[Transition] = []
    solved = False
    actions_used = 0
    can_adapt = adapt_every > 0 and hasattr(agent, "adapt")
    for i in range(max_actions):
        action = agent.act(frame)
        next_frame = env.step(action)
        actions_used += 1
        reward = float(next_frame.levels_completed - frame.levels_completed)
        changed = not np.array_equal(frame.grid, next_frame.grid)
        done = next_frame.state in (GameState.WIN, GameState.GAME_OVER)
        tr = Transition(frame=frame, action=action, next_frame=next_frame, reward=reward,
                        done=done, changed=changed, game_id=next_frame.game_id, level=level)
        transitions.append(tr)
        agent.observe(tr)
        if can_adapt and (i + 1) % adapt_every == 0:
            agent.adapt()
        frame = next_frame
        if next_frame.state == GameState.WIN or reward > 0:
            solved = True
        if done:
            break
    return EpisodeResult(game_id=game_id or frame.game_id, level=level, solved=solved,
                         actions_used=actions_used, transitions=transitions)


def run_game(env: Env, agent: Agent, game_id: str, max_actions: int = 200,
             adapt_every: int = 0, auto_reset_on_gameover: bool = True) -> GameResult:
    """Play one full game *continuously* — the real ARC-AGI-3 protocol.

    Unlike ``run_episode`` (which resets per level, matching the synthetic env), this plays
    through all of a game's levels in a single episode: a level completion bumps
    ``levels_completed`` and the engine advances; ``WIN`` is reached only when the final level
    is cleared. On ``GAME_OVER`` we optionally RESET (which costs one action) to keep trying
    within the budget — exactly how you maximize the official score. The official score itself
    is read from ``env.close_scorecard()`` (the SDK tracks it as we step); the marks recorded
    here let us reproduce / cross-check it offline (metrics/official_score.py)."""
    frame = env.reset(game_id)
    agent.reset(game_id)
    transitions: list[Transition] = []
    marks: list[tuple[int, int]] = []
    actions_used = 0
    resets = 0
    prev_levels = frame.levels_completed
    can_adapt = adapt_every > 0 and hasattr(agent, "adapt")
    while actions_used < max_actions:
        action = agent.act(frame)
        next_frame = env.step(action)
        actions_used += 1
        reward = float(next_frame.levels_completed - frame.levels_completed)
        changed = not np.array_equal(frame.grid, next_frame.grid)
        done = next_frame.state in (GameState.WIN, GameState.GAME_OVER)
        tr = Transition(frame=frame, action=action, next_frame=next_frame, reward=reward,
                        done=done, changed=changed, game_id=next_frame.game_id,
                        level=next_frame.levels_completed)
        transitions.append(tr)
        agent.observe(tr)
        if next_frame.levels_completed != prev_levels:
            marks.append((next_frame.levels_completed, actions_used))
            prev_levels = next_frame.levels_completed
        if can_adapt and actions_used % adapt_every == 0:
            agent.adapt()
        frame = next_frame
        if next_frame.state == GameState.WIN:
            break
        if next_frame.state == GameState.GAME_OVER:
            if auto_reset_on_gameover and actions_used < max_actions and hasattr(env, "send_reset"):
                frame = env.send_reset()
                actions_used += 1
                resets += 1
            else:
                break
    return GameResult(game_id=game_id, won=frame.state == GameState.WIN,
                      actions_used=actions_used, levels_completed=frame.levels_completed,
                      resets=resets, level_action_marks=marks, transitions=transitions)
