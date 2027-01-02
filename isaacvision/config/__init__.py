"""Shared configuration entry point. Setup tools can import the loader on its own."""

from typing import TYPE_CHECKING

from .loader import DEFAULT_CONFIG

if TYPE_CHECKING:
    from .project import Config, load_config

__all__ = ["DEFAULT_CONFIG", "Config", "load_config"]


def __getattr__(name: str):
    if name in {"Config", "load_config"}:
        from . import project

        return getattr(project, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
