"""Keyboard masks preserving the isaac-rl movement and shooting order."""

import operator

import numpy as np

KEYS = ("W", "A", "S", "D", "Up", "Left", "Down", "Right", "Ctrl", "Space", "Q", "E", "Esc")
CTRL = 1 << 8
SPACE = 1 << 9
Q = 1 << 10
E = 1 << 11
ESC = 1 << 12
DIRECTION_MASK = CTRL - 1
MOVE_MASK = 0x0F
SHOOT_MASK = 0xF0
FUNCTION_MASK = CTRL | SPACE | Q | E

# Upstream IsaacCombatEnv.MOVE_MAP / SHOOT_MAP, see THIRD_PARTY.md.
MOVE = (0, 1, 4, 2, 8, 3, 9, 6, 12)
SHOOT = (0, 16, 64, 32, 128)
BASE_ACTIONS = tuple(move | shot for move in MOVE for shot in SHOOT)
CANDIDATES = tuple(
    base | functions for functions in range(0, FUNCTION_MASK + 1, CTRL) for base in BASE_ACTIONS
) + (ESC,)
_VALID_MASKS = frozenset(CANDIDATES)


def validate_mask(mask: int | np.integer, allowed: frozenset[int] = _VALID_MASKS) -> int:
    """Decode one public action against the candidate set authorized for this session."""
    if not isinstance(mask, (int, np.integer)) or isinstance(mask, bool):
        raise ValueError("action mask must be an integer")
    value = operator.index(mask)
    if value not in allowed:
        raise ValueError("invalid or unverified action for this session")
    return value


def describe(mask: int | np.integer) -> dict:
    """Describe a candidate using native integers and the upstream [move, shoot] indices."""
    value = operator.index(mask)
    return {
        "mask": value,
        "move": MOVE.index(value & MOVE_MASK),
        "shoot": SHOOT.index(value & SHOOT_MASK),
        "keys": [key for i, key in enumerate(KEYS) if value & (1 << i)],
    }
