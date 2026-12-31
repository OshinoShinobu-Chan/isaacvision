"""isaac-rl movement/shooting order, encoded as eight keyboard bits."""

import operator

import numpy as np

KEYS = ("W", "A", "S", "D", "Up", "Left", "Down", "Right")
# Upstream IsaacCombatEnv.MOVE_MAP / SHOOT_MAP, see THIRD_PARTY.md.
MOVE = (0, 1, 4, 2, 8, 3, 9, 6, 12)
SHOOT = (0, 16, 64, 32, 128)
CANDIDATES = tuple(move | shot for move in MOVE for shot in SHOOT)


def validate_mask(mask: int) -> int:
    """Accept only a single integer encoding one of the 45 candidates."""
    if not isinstance(mask, (int, np.integer)) or isinstance(mask, bool) or mask not in CANDIDATES:
        raise ValueError("expected one movement and at most one shooting direction")
    return operator.index(mask)


def describe(mask: int) -> dict:
    """Return keyboard names and the upstream [move, shoot] indices."""
    value = validate_mask(mask)
    return {
        "mask": value,
        "move": MOVE.index(value & 15),
        "shoot": SHOOT.index(value & 240),
        "keys": [key for i, key in enumerate(KEYS) if value & (1 << i)],
    }
