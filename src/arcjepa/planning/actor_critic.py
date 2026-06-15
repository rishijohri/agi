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

    def distributions(self, pooled: torch.Tensor, mask: torch.Tensor | None = None):
        h = self.net(pooled)
        logits = self.kind_logits(h)
        if mask is not None:                       # mask: [A] or [B,A], 0=legal, -inf=illegal
            logits = logits + mask
        kind = torch.distributions.Categorical(logits=logits)
        mean = (self.action.coord_range - 1) * torch.sigmoid(self.coord_mean(h))
        std = F.softplus(self.coord_log_std) + 0.1
        coord = torch.distributions.Normal(mean, std)
        return kind, coord

    def sample(self, pooled: torch.Tensor, mask: torch.Tensor | None = None):
        """Return (action_kind [B], action_xy [B,2], logprob [B], entropy [B])."""
        kdist, cdist = self.distributions(pooled, mask)
        kind = kdist.sample()
        coord = cdist.sample()
        is_click = (kind == self.click_index).float()
        xy = coord.round().clamp(0, self.action.coord_range - 1).long()
        xy = torch.where(is_click.unsqueeze(-1).bool(), xy, torch.full_like(xy, -1))
        logp = kdist.log_prob(kind) + is_click * cdist.log_prob(coord).sum(-1)
        ent = kdist.entropy() + is_click * cdist.entropy().sum(-1)
        return kind, xy, logp, ent


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.expm1(torch.abs(x))


class Critic(nn.Module):
    """Scalar value critic (MSE regression)."""

    def __init__(self, enc_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(enc_dim, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        return self.net(pooled).squeeze(-1)

    def value(self, pooled: torch.Tensor) -> torch.Tensor:
        return self.forward(pooled)

    def loss(self, pooled: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(self.forward(pooled), target)


class TwoHotCritic(nn.Module):
    """DreamerV3 critic: predict the value distribution over symlog-spaced bins via a two-hot
    target + cross-entropy. Robust to the wide dynamic range of returns; ``value()`` decodes the
    softmax expectation back through symexp."""

    def __init__(self, enc_dim: int, num_bins: int = 41, vmax: float = 20.0, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(enc_dim, hidden), nn.GELU(), nn.Linear(hidden, num_bins))
        self.register_buffer("bins", torch.linspace(-vmax, vmax, num_bins))

    def logits(self, pooled: torch.Tensor) -> torch.Tensor:
        return self.net(pooled)

    def value(self, pooled: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(self.logits(pooled), dim=-1)
        return symexp((probs * self.bins).sum(dim=-1))

    def _two_hot(self, target: torch.Tensor) -> torch.Tensor:
        """Encode real-valued ``target`` as a two-hot vector over symlog bins. [...]-> [...,K]."""
        x = symlog(target).clamp(self.bins[0], self.bins[-1])
        hi = torch.searchsorted(self.bins, x.contiguous()).clamp(1, self.bins.numel() - 1)
        lo = hi - 1
        lo_v, hi_v = self.bins[lo], self.bins[hi]
        w_hi = ((x - lo_v) / (hi_v - lo_v + 1e-8)).clamp(0, 1)
        out = torch.zeros(*target.shape, self.bins.numel(), device=target.device)
        out.scatter_(-1, lo.unsqueeze(-1), (1.0 - w_hi).unsqueeze(-1))
        out.scatter_(-1, hi.unsqueeze(-1), w_hi.unsqueeze(-1))
        return out

    def loss(self, pooled: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logp = torch.log_softmax(self.logits(pooled), dim=-1)
        return -(self._two_hot(target.detach()) * logp).sum(dim=-1).mean()

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        return self.value(pooled)


def build_critic(enc_dim: int, plan_cfg) -> nn.Module:
    """Two-hot symlog critic when ``plan_cfg.value_bins > 0`` (DreamerV3), else the scalar critic."""
    bins = getattr(plan_cfg, "value_bins", 0)
    return TwoHotCritic(enc_dim, num_bins=bins) if bins and bins > 1 else Critic(enc_dim)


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


def train_in_imagination(model, actor: Actor, critic, init_latent: torch.Tensor,
                         plan_cfg: PlanConfig, opt_actor: torch.optim.Optimizer,
                         opt_critic: torch.optim.Optimizer, target_critic=None,
                         bc=None) -> dict[str, float]:
    """One actor-critic update from imagined rollouts seeded at ``init_latent`` [B,N,enc].
    ``target_critic`` (an EMA copy) provides the bootstrap value (DreamerV3 stability); ``critic``
    may be scalar (MSE) or two-hot symlog (CE). ``bc=(real_kind,real_xy)`` adds a behavior-cloning
    term that grounds the actor in real data actions at the seed states (Finding 3b)."""
    H = plan_cfg.horizon
    pooled_states, rewards, conts, final_pooled = _imagine_states(model, actor, init_latent, H)
    tcrit = target_critic if target_critic is not None else critic

    with torch.no_grad():
        boot_values = tcrit.value(pooled_states)               # [B,H] from the slow target critic
        bootstrap = tcrit.value(final_pooled)                  # [B]
        targets = lambda_returns(rewards, boot_values, conts, bootstrap,
                                 plan_cfg.discount, plan_cfg.gae_lambda)

    critic_loss = critic.loss(pooled_states, targets)          # MSE (scalar) or two-hot CE
    opt_critic.zero_grad(set_to_none=True)
    critic_loss.backward()
    opt_critic.step()

    # actor: re-evaluate logprobs/entropy on the (detached) imagined states
    flat = pooled_states.reshape(-1, pooled_states.size(-1))
    _, _, logp, ent = actor.sample(flat)
    logp = logp.reshape(rewards.shape)
    ent = ent.reshape(rewards.shape)
    with torch.no_grad():
        baseline = critic.value(pooled_states)
    advantage = (targets - baseline)
    actor_loss = -(logp * advantage).mean() - plan_cfg.entropy_coef * ent.mean()
    bc_val = 0.0
    if bc is not None and getattr(plan_cfg, "bc_weight", 0.0) > 0:
        bc_kind, bc_xy = bc
        init_pooled = model.pool(init_latent).detach()     # BC trains the actor, not the world model
        kdist, cdist = actor.distributions(init_pooled)
        bc_loss = -kdist.log_prob(bc_kind).mean()
        click = bc_kind == actor.click_index
        if click.any():                                    # also clone the click coordinates
            bc_loss = bc_loss + (-(cdist.log_prob(bc_xy.float()).sum(-1))[click]).mean()
        actor_loss = actor_loss + plan_cfg.bc_weight * bc_loss
        bc_val = float(bc_loss.detach())
    opt_actor.zero_grad(set_to_none=True)
    actor_loss.backward()
    opt_actor.step()

    return {"actor_loss": float(actor_loss.detach()), "critic_loss": float(critic_loss.detach()),
            "imagined_return": float(targets.mean().detach()),
            "entropy": float(ent.mean().detach()), "bc_loss": bc_val}


class ACPlanner:
    """Amortized actor used as a fast policy **prior**, optionally with a 1-step world-model
    re-rank (V-JEPA 2-AC-style MPC, bounded latency). With ``plan.lookahead_samples <= 1`` it is a
    single amortized sample; with K>1 the actor proposes K candidates and the world model rolls each
    ONE step and scores by reward + γ·value (+ novelty + self-goal proximity), so inference actually
    consults the model online. Same ``.plan(grid, available)`` interface as CEM/MCTS."""

    def __init__(self, model, actor: Actor, plan_cfg: PlanConfig | None = None,
                 action_cfg: ActionConfig | None = None, novelty=None):
        self.model = model
        self.actor = actor
        self.cfg = plan_cfg
        self.novelty = novelty
        self.goal = None                 # self-generated goal latent (pooled [enc]); set by the agent

    def _mask(self, available, device):
        if not available:
            return None
        A = self.actor.action.num_action_types
        m = torch.full((A,), float("-inf"), device=device)
        for k in available:
            if 0 <= k < A:
                m[k] = 0.0
        return m

    @torch.no_grad()
    def plan(self, grid: torch.Tensor, available: tuple[int, ...] | None = None) -> Action:
        z = self.model.encode(grid)                            # [1,N,enc]
        pooled = self.model.pool(z)                            # [1,enc]
        mask = self._mask(available, pooled.device)
        K = getattr(self.cfg, "lookahead_samples", 0) if self.cfg is not None else 0
        if K and K > 1:
            kinds, xys, _, _ = self.actor.sample(pooled.expand(K, -1), mask=mask)   # [K],[K,2]
            N, enc = z.shape[1], z.shape[2]
            nxt = self.model.step_latent(z.expand(K, N, enc), kinds, xys)           # [K,N,enc]
            npooled = self.model.pool(nxt)                                          # [K,enc]
            out = self.model.heads(npooled)
            score = out["reward"] + self.cfg.discount * out["value"]               # [K]
            if self.novelty is not None and self.cfg.intrinsic_weight > 0:
                score = score + self.cfg.intrinsic_weight * self.novelty.novelty(npooled)
            if self.goal is not None and self.cfg.goal_weight > 0:
                score = score - self.cfg.goal_weight * (npooled - self.goal.view(1, -1)).norm(dim=-1)
            b = int(score.argmax())
            k, x, y = int(kinds[b]), int(xys[b, 0]), int(xys[b, 1])
            return Action(kind=k, x=x, y=y) if x >= 0 else Action(kind=k)
        kind, xy, _, _ = self.actor.sample(pooled, mask=mask)
        k, x, y = int(kind[0]), int(xy[0, 0]), int(xy[0, 1])
        return Action(kind=k, x=x, y=y) if x >= 0 else Action(kind=k)


def train_actor_critic(model, actor: Actor, critic, init_latent_sampler,
                       plan_cfg: PlanConfig, steps: int, lr: float = 3e-4,
                       log_every: int = 50, logger=None, target_tau: float = 0.98) -> dict[str, float]:
    """``init_latent_sampler()`` -> either seed latents [B,N,enc], or a tuple
    ``(latents, real_kind, real_xy)`` to also behavior-clone the actor on real actions (Finding 3b).
    Runs ``steps`` actor-critic updates; world model stays frozen. Maintains an EMA target critic
    (params only — buffers like the value bins are kept fixed)."""
    import copy
    model.eval()
    target_critic = copy.deepcopy(critic)
    for p in target_critic.parameters():
        p.requires_grad_(False)
    opt_a = torch.optim.AdamW(actor.parameters(), lr=lr)
    opt_c = torch.optim.AdamW(critic.parameters(), lr=lr)
    last: dict[str, float] = {}
    for step in range(steps):
        sample = init_latent_sampler()
        if isinstance(sample, tuple):
            init, bc = sample[0], (sample[1], sample[2])
        else:
            init, bc = sample, None
        last = train_in_imagination(model, actor, critic, init, plan_cfg, opt_a, opt_c,
                                    target_critic=target_critic, bc=bc)
        with torch.no_grad():                                   # EMA update of the target critic
            for pt, p in zip(target_critic.parameters(), critic.parameters()):
                pt.mul_(target_tau).add_(p, alpha=1.0 - target_tau)
        if logger is not None and step % log_every == 0:
            logger.log(step, last)
    return last
