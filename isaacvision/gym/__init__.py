"""Gymnasium environment and tools for isolated single-player Isaac sessions."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .env import IsaacEnv, open_game

__all__ = ["IsaacEnv", "open_game"]


def __getattr__(name: str):
    # Configuration, save imports and the LuaSocket builder only need the standard library.
    if name in __all__:
        from . import env

        return getattr(env, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
