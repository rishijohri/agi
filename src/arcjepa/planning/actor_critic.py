"""Dreamer-style actor-critic trained purely in imagination (PLAN §3.4).

Amortizes planning: learn a policy + critic from imagined latent rollouts of the (frozen)
world model, so acting is a single forward pass. The planner (MCTS/CEM) is then reserved for
high-stakes decisions; the actor handles the rest cheaply under the runtime budget.

Method (DreamerV3-style, REINFORCE variant):
- roll the actor through the world model's latent dynamics for ``horizon`` steps,
- bootstrap lambda-returns from the critic + predicted rewards + termination,
- critic regresses the lambda-returns; actor maximizes advantage + entropy.
Gradients do NOT flow into the world model (it is frozen here).
References: DreamerV3 (Hafner et al., arXiv:2301.04104).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ActionConfig, PlanConfig
from ..env.types import Action


class Actor(nn.Module):
    def __init__(self, enc_dim: int, action: ActionConfig, hidden: int = 256):
        super().__init__()
        self.action = action
        self.net = nn.Sequential(nn.Linear(enc_dim, hidden), nn.GELU())
        self.kind_logits = nn.Linear(hidden, action.num_action_types)
        self.coord_mean = nn.Linear(hidden, 2)
        self.coord_log_std = nn.Parameter(torch.zeros(2))
        self.click_index = action.num_simple_actions + int(action.has_undo)

    def distributions(self, pooled: torch.Tensor):
        h = self.net(pooled)
        kind = torch.distributions.Categorical(logits=self.kind_logits(h))
        mean = (self.action.coord_range - 1) * torch.sigmoid(self.coord_mean(h))
        std = F.softplus(self.coord_log_std) + 0.1
        coord = torch.distributions.Normal(mean, std)
        return kind, coord

    def sample(self, pooled: torch.Tensor):
        """Return (action_kind [B], action_xy [B,2], logprob [B], entropy [B])."""
        kdist, cdist = self.distributions(pooled)
        kind = kdist.sample()
        coord = cdist.sample()
        is_click = (kind == self.click_index).float()
        xy = coord.round().clamp(0, self.action.coord_range - 1).long()
        xy = torch.where(is_click.unsqueeze(-1).bool(), xy, torch.full_like(xy, -1))
        logp = kdist.log_prob(kind) + is_click * cdist.log_prob(coord).sum(-1)
        ent = kdist.entropy() + is_click * cdist.entropy().sum(-1)
        return kind, xy, logp, ent


class Critic(nn.Module):
    def __init__(self, enc_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(enc_dim, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        return self.net(pooled).squeeze(-1)


def lambda_returns(reward: torch.Tensor, value: torch.Tensor, cont: torch.Tensor,
                   bootstrap: torch.Tensor, gamma: float, lam: float) -> torch.Tensor:
    """reward/value/cont [B,H], bootstrap [B] (value of state H) -> targets [B,H].

    value[:,t] = V(state_t); bootstrap = V(state_H). Standard TD(lambda) recursion.
    """
    B, H = reward.shape
    targets = torch.zeros_like(reward)
    future = bootstrap
    for t in reversed(range(H)):
        next_v = value[:, t + 1] if t + 1 < H else bootstrap
        future = reward[:, t] + gamma * cont[:, t] * ((1 - lam) * next_v + lam * future)
        targets[:, t] = future
    return targets


@torch.no_grad()
def _imagine_states(model, actor: Actor, init_latent: torch.Tensor, horizon: int):
    """Roll the actor through frozen dynamics. Returns detached per-step tensors used as
    fixed targets: pooled states [B,H,enc], rewards [B,H], cont [B,H], final pooled [B,enc]."""
    cur = init_latent
    pooled_states, rewards, conts = [], [], []
    for _ in range(horizon):
        pooled = model.pool(cur)
        kind, xy, _, _ = actor.sample(pooled)
        nxt = model.step_latent(cur, kind, xy)
        out = model.heads(model.pool(nxt))
        pooled_states.append(pooled)
        rewards.append(out["reward"])
        conts.append(1.0 - torch.sigmoid(out["termination_logit"]))
        cur = nxt
    return (torch.stack(pooled_states, 1), torch.stack(rewards, 1),
            torch.stack(conts, 1), model.pool(cur))


def train_in_imagination(model, actor: Actor, critic: Critic, init_latent: torch.Tensor,
                         plan_cfg: PlanConfig, opt_actor: torch.optim.Optimizer,
                         opt_critic: torch.optim.Optimizer) -> dict[str, float]:
    """One actor-critic update from imagined rollouts seeded at ``init_latent`` [B,N,enc]."""
    H = plan_cfg.horizon
    pooled_states, rewards, conts, final_pooled = _imagine_states(model, actor, init_latent, H)

    values = critic(pooled_states)                              # [B,H], grad -> critic
    with torch.no_grad():
        bootstrap = critic(final_pooled)
        targets = lambda_returns(rewards, values.detach(), conts, bootstrap,
                                 plan_cfg.discount, plan_cfg.gae_lambda)

    critic_loss = F.mse_loss(values, targets)
    opt_critic.zero_grad(set_to_none=True)
    critic_loss.backward()
    opt_critic.step()

    # actor: re-evaluate logprobs/entropy on the (detached) imagined states
    flat = pooled_states.reshape(-1, pooled_states.size(-1))
    _, _, logp, ent = actor.sample(flat)
    logp = logp.reshape(rewards.shape)
    ent = ent.reshape(rewards.shape)
    advantage = (targets - values.detach())
    actor_loss = -(logp * advantage).mean() - plan_cfg.entropy_coef * ent.mean()
    opt_actor.zero_grad(set_to_none=True)
    actor_loss.backward()
    opt_actor.step()

    return {"actor_loss": float(actor_loss.detach()), "critic_loss": float(critic_loss.detach()),
            "imagined_return": float(targets.mean().detach()),
            "entropy": float(ent.mean().detach())}


class ACPlanner:
    """Amortized planner: act with the trained actor in a single forward pass (cheap).
    Same ``.plan(grid) -> Action`` interface as CEM/MCTS, so it's a drop-in for JEPAAgent."""

    def __init__(self, model, actor: Actor, plan_cfg: PlanConfig | None = None,
                 action_cfg: ActionConfig | None = None, novelty=None):
        self.model = model
        self.actor = actor
        self.novelty = novelty

    @torch.no_grad()
    def plan(self, grid: torch.Tensor) -> Action:
        pooled = self.model.pool(self.model.encode(grid))      # [1, enc]
        kind, xy, _, _ = self.actor.sample(pooled)
        k, x, y = int(kind[0]), int(xy[0, 0]), int(xy[0, 1])
        return Action(kind=k, x=x, y=y) if x >= 0 else Action(kind=k)


def train_actor_critic(model, actor: Actor, critic: Critic, init_latent_sampler,
                       plan_cfg: PlanConfig, steps: int, lr: float = 3e-4,
                       log_every: int = 50, logger=None) -> dict[str, float]:
    """``init_latent_sampler()`` -> a batch of seed latents [B,N,enc] (e.g. encoded replay
    grids). Runs ``steps`` actor-critic updates; world model stays frozen."""
    model.eval()
    opt_a = torch.optim.AdamW(actor.parameters(), lr=lr)
    opt_c = torch.optim.AdamW(critic.parameters(), lr=lr)
    last: dict[str, float] = {}
    for step in range(steps):
        init = init_latent_sampler()
        last = train_in_imagination(model, actor, critic, init, plan_cfg, opt_a, opt_c)
        if logger is not None and step % log_every == 0:
            logger.log(step, last)
    return last
