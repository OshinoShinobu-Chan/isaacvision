"""Shared, standard-library-only configuration for the game and its build tools."""

from .settings import DEFAULT_CONFIG, MAX_PIXELS, Config, Timeouts, load_config, validate_size

__all__ = ["DEFAULT_CONFIG", "MAX_PIXELS", "Config", "Timeouts", "load_config", "validate_size"]
