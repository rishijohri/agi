"""arcjepa — JEPA latent world-model agent for ARC-AGI-3.

See PLAN.md for the architecture, metrics, and roadmap.
"""
from .config import Config, dev_config, full_config

__version__ = "0.0.1"
__all__ = ["Config", "dev_config", "full_config"]
