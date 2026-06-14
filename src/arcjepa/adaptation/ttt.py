"""Per-game test-time adaptation (PLAN §3.5).

The agentic analogue of the technique that moved static-ARC scores (Akyürek et al., 2025):
for each new game, briefly fine-tune the world model's dynamics on the agent's OWN collected
transitions (self-supervised next-latent prediction + observed reward) via small LoRA
adapters, then reset. This closes the generalization gap on unseen games within the runtime
budget.

LoRA is injected once (at agent init) with a zero-contribution init, so it is fully
reversible: ``reset_lora`` returns the dynamics to base behavior between games.
"""
from __future__ import annotations

import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import TTAConfig
from ..env.replay_buffer import ReplayBuffer
from ..training.losses import jepa_loss


class LoRALinear(nn.Module):
    """Low-rank adapter wrapping a frozen Linear: y = W0 x + (B A) x * (alpha/r).

    B is zero-initialized so the adapter starts as the identity (no effect until trained)."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.zeros(rank, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        self.scale = alpha / rank
        nn.init.normal_(self.A, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale

    def reset(self) -> None:
        nn.init.normal_(self.A, std=0.02)
        nn.init.zeros_(self.B)


def inject_lora(module: nn.Module, rank: int) -> int:
    """Wrap every nn.Linear in ``module`` with a LoRA adapter. Returns the count injected."""
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, LoRALinear(child, rank))
            count += 1
        else:
            count += inject_lora(child, rank)
    return count


def lora_modules(module: nn.Module) -> list[LoRALinear]:
    return [m for m in module.modules() if isinstance(m, LoRALinear)]


def lora_parameters(module: nn.Module) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for m in lora_modules(module):
        params += [m.A, m.B]
    return params


def reset_lora(module: nn.Module) -> None:
    """Disable any adaptation (return to base weights) — call between games."""
    for m in lora_modules(module):
        m.reset()


def _buffer_from_transitions(transitions: list) -> ReplayBuffer:
    buf = ReplayBuffer()
    # transitions may be one episode or several concatenated; split on episode boundaries (done)
    episode: list = []
    for t in transitions:
        episode.append(t)
        if t.done:
            buf.add_episode(episode)
            episode = []
    if episode:
        buf.add_episode(episode)
    return buf


def adapt_to_game(model, transitions: list, cfg: TTAConfig, device: torch.device) -> dict:
    """Fine-tune the LoRA adapters in ``model.dynamics`` on this game's transitions.

    Trains ONLY the LoRA params (encoder + base dynamics stay frozen) on the self-supervised
    next-latent JEPA loss + reward loss, time-boxed by ``cfg.time_budget_s``. Call
    ``reset_lora(model.dynamics)`` afterwards to discard. Returns logged losses.
    """
    params = lora_parameters(model.dynamics)
    if not params:
        return {"adapt_steps": 0, "note": "no LoRA injected (cfg.tta.enabled?)"}

    reset_lora(model.dynamics)
    buf = _buffer_from_transitions(transitions)
    seq_len = min(model.cfg.world_model.max_context,
                  max((len(ep) for ep in buf._episodes), default=0))
    if seq_len < 2 or buf.num_episodes == 0:
        return {"adapt_steps": 0, "note": "insufficient experience to adapt"}

    opt = torch.optim.AdamW(params, lr=cfg.adapt_lr)
    batch_size = min(8, len(buf._episodes) * 4)
    model.eval()                                   # base frozen; only LoRA params train
    t0 = time.perf_counter()
    first = last = None
    done_steps = 0
    for step in range(cfg.adapt_steps):
        if cfg.time_budget_s > 0 and time.perf_counter() - t0 > cfg.time_budget_s:
            break
        batch = {k: v.to(device) for k, v in buf.sample_sequences(batch_size, seq_len).items()}
        with torch.no_grad():
            z = model.encode_seq(batch["grids"])           # encoder frozen -> detached
            tgt = model.target_encode(
                batch["next_grids"].reshape(-1, *batch["grids"].shape[2:]))
            tgt = tgt.reshape(*z.shape)
        pred = model.dynamics_predict(z, batch["action_kind"], batch["action_xy"])
        loss = jepa_loss(pred, tgt, model.cfg.train.jepa_loss)
        reward_pred = model.head_outputs(pred)["reward"]
        loss = loss + F.l1_loss(reward_pred, batch["reward"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        last = float(loss.detach())
        first = first if first is not None else last
        done_steps = step + 1
    return {"adapt_steps": done_steps, "loss_first": first or 0.0, "loss_last": last or 0.0}


__all__ = ["LoRALinear", "inject_lora", "lora_modules", "lora_parameters", "reset_lora",
           "adapt_to_game"]
