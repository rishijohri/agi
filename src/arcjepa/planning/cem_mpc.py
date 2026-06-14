"""CEM-based receding-horizon planner (PLAN §3.4).

At each real step: imagine many candidate action sequences in latent space, score them by
discounted (predicted reward + value + intrinsic novelty), keep the elites, refit the
sampling distribution, repeat; then execute only the FIRST action and replan (MPC).

Handles the mixed action space: a categorical over action *types* per step, plus a Gaussian
over (x, y) used only when the sampled type is the coordinate-click (ACTION6).
"""
from __future__ import annotations

import torch

from ..config import ActionConfig, PlanConfig
from ..env.types import Action
from .intrinsic import NoveltyMemory


class CEMPlanner:
    def __init__(self, model, plan_cfg: PlanConfig, action_cfg: ActionConfig,
                 novelty: NoveltyMemory | None = None):
        self.model = model
        self.cfg = plan_cfg
        self.action_cfg = action_cfg
        self.novelty = novelty
        self.A = action_cfg.num_action_types
        self.click_index = (action_cfg.num_simple_actions + int(action_cfg.has_undo)
                            if action_cfg.has_click else -1)
        self.coord_range = action_cfg.coord_range

    @torch.no_grad()
    def plan(self, grid: torch.Tensor) -> Action:
        """grid: int64 [1, H, W] (single env) -> the next Action to execute."""
        device = grid.device
        H = self.cfg.horizon
        P, E = self.cfg.cem_population, self.cfg.cem_elites
        init = self.model.encode(grid)                          # [1,N,enc]
        N, enc = init.shape[1], init.shape[2]
        init = init.expand(P, N, enc)

        logits = torch.zeros(H, self.A, device=device)          # categorical over types
        cmean = torch.full((H, 2), self.coord_range / 2, device=device)
        cstd = torch.full((H, 2), self.coord_range / 3, device=device)

        best_seq_kind = None
        best_seq_xy = None
        for _ in range(self.cfg.cem_iters):
            probs = torch.softmax(logits, dim=-1)
            kinds = torch.distributions.Categorical(probs=probs).sample((P,))  # [P,H]
            coords = (cmean + cstd * torch.randn(P, H, 2, device=device))
            coords = coords.clamp(0, self.coord_range - 1).round().long()      # [P,H,2]
            is_click = (kinds == self.click_index).unsqueeze(-1)
            action_xy = torch.where(is_click, coords, torch.full_like(coords, -1))

            preds = self.model.imagine(init, kinds, action_xy)  # [P,H,N,enc]
            scores = self._score(preds)                         # [P]
            elite_idx = scores.topk(min(E, P)).indices
            best_seq_kind, best_seq_xy = kinds[elite_idx[0]], action_xy[elite_idx[0]]

            # refit distributions from elites (with light smoothing)
            elite_kinds = kinds[elite_idx]                      # [E,H]
            onehot = torch.nn.functional.one_hot(elite_kinds, self.A).float().mean(0)  # [H,A]
            logits = torch.log(onehot + 1e-4)
            elite_coords = coords[elite_idx].float()            # [E,H,2]
            cmean = elite_coords.mean(0)
            cstd = elite_coords.std(0).clamp(min=1.0)

        kind = int(best_seq_kind[0].item())
        if kind == self.click_index:
            return Action(kind=kind, x=int(best_seq_xy[0, 0]), y=int(best_seq_xy[0, 1]))
        return Action(kind=kind)

    def _score(self, preds: torch.Tensor) -> torch.Tensor:
        """preds [P,H,N,enc] -> [P] discounted predicted return + intrinsic novelty."""
        P, H = preds.shape[:2]
        pooled = self.model.pool(preds)                         # [P,H,enc]
        out = self.model.heads(pooled)
        reward, value = out["reward"], out["value"]             # [P,H]
        disc = (self.cfg.discount ** torch.arange(H, device=preds.device))
        ret = (reward * disc).sum(dim=1) + (self.cfg.discount ** H) * value[:, -1]
        if self.novelty is not None and self.cfg.intrinsic_weight > 0:
            nov = self.novelty.novelty(pooled.reshape(P * H, -1)).reshape(P, H)
            ret = ret + self.cfg.intrinsic_weight * (nov * disc).sum(dim=1)
        return ret
