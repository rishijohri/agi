"""Checkpoint save/load (model weights + the Config that built them)."""
from __future__ import annotations

import os

import torch


def save_checkpoint(model, cfg, path: str, **extra) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {"model": model.state_dict(), "config": cfg.to_dict(), **extra}
    torch.save(payload, path)


def load_checkpoint(path: str, map_location="cpu") -> dict:
    return torch.load(path, map_location=map_location)
