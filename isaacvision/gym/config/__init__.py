"""Shared, standard-library-only configuration for the game and its build tools."""

from isaacvision.config.loader import DEFAULT_CONFIG

from .settings import MAX_PIXELS, Config, Control, Timeouts, load_config, validate_size

__all__ = [
    "DEFAULT_CONFIG",
    "MAX_PIXELS",
    "Config",
    "Control",
    "Timeouts",
    "load_config",
    "validate_size",
]
