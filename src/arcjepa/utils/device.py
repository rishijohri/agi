"""Device selection that works on CUDA, Apple MPS (M-series), and CPU."""
from __future__ import annotations

import torch


def get_device(prefer: str = "auto") -> torch.device:
    if prefer not in ("auto", "cuda", "mps", "cpu"):
        raise ValueError(f"unknown device preference: {prefer}")
    if prefer != "auto":
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast_dtype(device: torch.device) -> torch.dtype:
    """Preferred mixed-precision dtype per backend (fp16 on CUDA P100, fp32 elsewhere)."""
    if device.type == "cuda":
        return torch.float16
    return torch.float32
