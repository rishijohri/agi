"""MuZero-style MCTS in the JEPA latent space (PLAN §3.4).

Search runs entirely in imagination: the world model's encoder gives the root latent, its
action-conditioned dynamics give latent transitions, and the value/policy/reward heads give
leaf evaluations + priors. No environment calls during search -> we spend free compute to
save RHAE-penalized real actions.

Action space for the tree is discrete: the simple actions (ACTION1..5), undo, and the
coordinate click (ACTION6) coarsened to a ``click_grid x click_grid`` set of macro-actions.

References: MuZero (Schrittwieser et al. 2020); PUCT + min-max value normalization.
"""
from __future__ import annotations

import math

import torch

from ..config import ActionConfig, PlanConfig
from ..env.types import Action


class _MinMax:
    def __init__(self) -> None:
        self.lo = float("inf")
        self.hi = -float("inf")

    def update(self, v: float) -> None:
        self.lo = min(self.lo, v)
        self.hi = max(self.hi, v)

    def norm(self, v: float) -> float:
        if self.hi > self.lo:
            return (v - self.lo) / (self.hi - self.lo)
        return v


class _Node:
    __slots__ = ("prior", "action", "latent", "reward", "visit", "value_sum",
                 "children", "expanded")

    def __init__(self, prior: float, action: tuple[int, int, int] | None = None):
        self.prior = prior
        self.action = action            # (kind, x, y) that leads INTO this node
        self.latent: torch.Tensor | None = None   # [N, enc]
        self.reward = 0.0
        self.visit = 0
        self.value_sum = 0.0
        self.children: dict[int, "_Node"] = {}
        self.expanded = False

    def value(self) -> float:
        return self.value_sum / self.visit if self.visit else 0.0


class MCTSPlanner:
    def __init__(self, model, plan_cfg: PlanConfig, action_cfg: ActionConfig, novelty=None):
        self.model = model
        self.cfg = plan_cfg
        self.action_cfg = action_cfg
        self.novelty = novelty           # reserved for novelty-augmented value (parity with CEM)
        self.gamma = plan_cfg.discount
        self.c_puct = plan_cfg.c_puct
        self.candidates = self._build_candidates()

    def _build_candidates(self) -> list[tuple[int, int, int]]:
        a = self.action_cfg
        cands: list[tuple[int, int, int]] = [(k, -1, -1) for k in range(a.num_simple_actions)]
        if a.has_undo:
            cands.append((a.num_simple_actions, -1, -1))
        if a.has_click:
            click_index = a.num_simple_actions + int(a.has_undo)
            G = self.cfg.click_grid
            step = max(1, a.coord_range // G)
            for i in range(G):
                for j in range(G):
                    cands.append((click_index, j * step + step // 2, i * step + step // 2))
        return cands

    @torch.no_grad()
    def plan(self, grid: torch.Tensor, available: tuple[int, ...] | None = None) -> Action:
        """grid int64 [1,H,W] -> next Action chosen by most-visited root child.

        ``available`` restricts the tree's action set to the kinds the env reports as legal."""
        cands = self.candidates
        if available:
            avail = set(available)
            cands = [c for c in self.candidates if c[0] in avail] or self.candidates
        root = _Node(prior=1.0)
        root.latent = self.model.encode(grid)[0]            # [N, enc]
        mm = _MinMax()
        self._expand(root, cands)

        for _ in range(max(1, self.cfg.mcts_simulations)):
            node, path = root, [root]
            while node.expanded and node.children:
                node = self._select(node, mm)
                path.append(node)
            # leaf: realize its latent from the parent transition, then expand
            if node is not root:
                parent = path[-2]
                node.latent = self._transition(parent.latent, node.action)
                node.reward = float(self.model.heads(
                    self.model.pool(node.latent.unsqueeze(0)))["reward"][0])
            value = self._expand(node, cands)
            for n in reversed(path):                        # backup with reward bootstrapping
                n.visit += 1
                n.value_sum += value
                mm.update(n.value())
                value = n.reward + self.gamma * value

        best = max(root.children.values(), key=lambda c: c.visit)
        kind, x, y = best.action
        if x >= 0 and self.cfg.coord_refine_iters > 0:        # refine the coarse click cell (P4)
            x, y = self._refine_click(root.latent, kind, x, y)
        return Action(kind=kind, x=x, y=y) if x >= 0 else Action(kind=kind)

    @torch.no_grad()
    def _refine_click(self, latent: torch.Tensor, kind: int, x0: int, y0: int) -> tuple[int, int]:
        """Local CEM over (x,y) around the chosen macro-cell, scored by reward + discounted value."""
        N, enc = latent.shape
        P = self.cfg.coord_refine_pop
        R = self.action_cfg.coord_range
        mean = torch.tensor([float(x0), float(y0)], device=latent.device)
        std = torch.full((2,), R / 8.0, device=latent.device)
        best, best_score = (x0, y0), -float("inf")
        for _ in range(self.cfg.coord_refine_iters):
            coords = (mean + std * torch.randn(P, 2, device=latent.device)).clamp(0, R - 1).round().long()
            k = torch.full((P,), kind, device=latent.device)
            nxt = self.model.step_latent(latent.unsqueeze(0).expand(P, N, enc), k, coords)
            out = self.model.heads(self.model.pool(nxt))
            score = out["reward"] + self.gamma * out["value"]          # [P]
            elite = score.topk(min(8, P)).indices
            mean = coords[elite].float().mean(0)
            std = coords[elite].float().std(0).clamp(min=1.0)
            bi = int(score.argmax())
            if float(score[bi]) > best_score:
                best_score, best = float(score[bi]), (int(coords[bi, 0]), int(coords[bi, 1]))
        return best

    def _transition(self, latent: torch.Tensor, action: tuple[int, int, int]) -> torch.Tensor:
        kind, x, y = action
        k = torch.tensor([kind], device=latent.device)
        xy = torch.tensor([[x, y]], device=latent.device)
        return self.model.step_latent(latent.unsqueeze(0), k, xy)[0]

    def _expand(self, node: _Node, candidates=None) -> float:
        candidates = candidates if candidates is not None else self.candidates
        out = self.model.heads(self.model.pool(node.latent.unsqueeze(0)))
        probs = torch.softmax(out["policy_logits"][0], dim=-1)
        click_index = self.action_cfg.num_simple_actions + int(self.action_cfg.has_undo)
        n_click = sum(1 for c in candidates if c[0] == click_index) or 1
        raw = []
        for (kind, _, _) in candidates:
            p = probs[kind].item()
            raw.append(p / n_click if kind == click_index else p)
        z = sum(raw) or 1.0
        for idx, (cand, pr) in enumerate(zip(candidates, raw)):
            node.children[idx] = _Node(prior=pr / z, action=cand)
        node.expanded = True
        return float(out["value"][0])

    def _select(self, node: _Node, mm: _MinMax) -> _Node:
        best_score, best = -float("inf"), None
        sqrt_n = math.sqrt(node.visit + 1)
        for child in node.children.values():
            q = mm.norm(child.reward + self.gamma * child.value()) if child.visit else 0.0
            u = self.c_puct * child.prior * sqrt_n / (1 + child.visit)
            score = q + u
            if score > best_score:
                best_score, best = score, child
        return best
