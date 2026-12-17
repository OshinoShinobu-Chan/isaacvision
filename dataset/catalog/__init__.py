"""IsaacVision single-case catalog builder (step 2).

Submodules:
- ``paths``: constants and default paths
- ``schema``: schema enum extraction helpers
- ``sources``: local game data readers (enums.lua + packed XML extraction)
- ``constraints``: global legal-pairing and illegal-combination rules
- ``builder``: cases.json construction
- ``coverage``: structure validation, enum coverage and docs cross-check
- ``cli``: generate / validate / stats interface
"""

from .builder import build_catalog
from .coverage import validate_catalog
from .sources import GameSources, load_game_sources

__all__ = [
    "build_catalog",
    "validate_catalog",
    "GameSources",
    "load_game_sources",
]
