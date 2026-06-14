"""Engineering metrics (PLAN §5.4): params, peak memory, throughput, action latency.

Latency-per-action matters most: under the 12h/P100 budget you trade free compute to save
penalized (RHAE-counted) real actions — report a latency-vs-RHAE Pareto.
"""
from __future__ import annotations

import time
from contextlib import contextmanager

import torch
import torch.nn as nn


def count_parameters(module: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return {"params_total": total, "params_trainable": trainable}


def module_param_breakdown(model: nn.Module) -> dict[str, int]:
    """Top-level submodule parameter counts (encoder / dynamics / heads / decoder ...)."""
    return {name: sum(p.numel() for p in sub.parameters())
            for name, sub in model.named_children()}


@contextmanager
def timer():
    t = {"s": 0.0}
    start = time.perf_counter()
    try:
        yield t
    finally:
        t["s"] = time.perf_counter() - start


def measure_action_latency(plan_fn, *args, repeats: int = 10, warmup: int = 2) -> dict[str, float]:
    """Mean wall-clock seconds for one planned action (includes imagination/search)."""
    for _ in range(warmup):
        plan_fn(*args)
    samples = []
    for _ in range(repeats):
        with timer() as t:
            plan_fn(*args)
        samples.append(t["s"])
    samples.sort()
    return {"latency_mean_s": sum(samples) / len(samples),
            "latency_p50_s": samples[len(samples) // 2],
            "latency_max_s": samples[-1]}


def peak_memory_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / 1e6
    return 0.0  # MPS/CPU: not tracked by torch the same way
