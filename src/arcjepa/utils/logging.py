"""Minimal metric logger: prints + JSONL, with optional wandb if installed.

Degrades gracefully when wandb is absent (Kaggle offline / M3 dev).
"""
from __future__ import annotations

import json
import os
import time
from typing import Any

try:  # optional
    import wandb  # type: ignore
    _HAS_WANDB = True
except Exception:  # pragma: no cover
    _HAS_WANDB = False


class Logger:
    def __init__(self, run_dir: str, use_wandb: bool = False, project: str = "arcjepa",
                 config: dict[str, Any] | None = None):
        self.run_dir = run_dir
        os.makedirs(run_dir, exist_ok=True)
        self._fh = open(os.path.join(run_dir, "metrics.jsonl"), "a")
        self._t0 = time.time()
        self.use_wandb = bool(use_wandb and _HAS_WANDB)
        if self.use_wandb:
            try:
                wandb.init(project=project, dir=run_dir, config=config or {})
            except Exception as e:  # missing key / offline -> fall back to jsonl, don't crash
                print(f"[logger] wandb disabled ({e}); logging to {run_dir}/metrics.jsonl")
                self.use_wandb = False

    def log(self, step: int, metrics: dict[str, float], prefix: str = "") -> None:
        flat = {f"{prefix}{k}": float(v) for k, v in metrics.items()}
        record = {"step": step, "t": round(time.time() - self._t0, 2), **flat}
        self._fh.write(json.dumps(record) + "\n")
        self._fh.flush()
        if self.use_wandb:
            try:
                wandb.log(flat, step=step)
            except Exception:
                pass
        kv = "  ".join(f"{k}={v:.4f}" for k, v in flat.items())
        print(f"[{step:>7}] {kv}")

    def close(self) -> None:
        self._fh.close()
        if self.use_wandb:
            wandb.finish()
