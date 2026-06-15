"""Kaggle-submission glue: adapt our JEPA agent to the official ARC-AGI-3-Agents interface."""
from .policy import JepaArcPolicy

__all__ = ["JepaArcPolicy"]
