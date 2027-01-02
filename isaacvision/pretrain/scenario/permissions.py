"""Expand registered action groups in the stable model action order."""

from collections.abc import Iterable, Mapping
from functools import cache
from typing import cast

from isaacvision.gym.bridge.actions import CTRL, MOVE_MASK, SHOOT_MASK, SPACE, E, Q
from isaacvision.models.worldtoken.actions import MASKS

_GROUP = {"move": MOVE_MASK, "shoot": SHOOT_MASK, "Ctrl": CTRL, "Space": SPACE, "Q": Q, "E": E}
_LIVE_TARGETS = {
    ("pickup", "coin"): "pickup",
    ("pickup", "key"): "pickup",
    ("try_open", "golden_chest"): "chest",
    ("switch", "active_slot"): "switch_drop",
    ("drop", "card"): "switch_drop",
    ("strafe_fire", "enemy"): "move_shoot",
    ("retreat_fire", "enemy"): "move_shoot",
}
_LIVE_GROUPS = {
    "pickup": ("move",),
    "chest": ("move",),
    "switch_drop": ("move", "Ctrl"),
    "move_shoot": ("move", "shoot"),
}


def permissions(groups: Iterable[str]) -> tuple[int, ...]:
    """Scenarios run only after the complete action dictionary passed comparison."""
    bits = 0
    for key in groups:
        bits |= _GROUP[key]
    return _masks(bits)


@cache
def _masks(bits: int) -> tuple[int, ...]:
    return tuple(mask for mask in MASKS if not mask & ~bits)


def live_subject(goal: Mapping[str, object]) -> tuple[str, str]:
    """Look up a parsed goal in the smaller set of executable J835 tasks."""
    if "empty" in goal:
        return "pickup", "coin"
    verb, target = cast(str, goal["verb"]), cast(str, goal["object"])
    return _LIVE_TARGETS[verb, target], target


def public_actions(goal: Mapping[str, object]) -> tuple[int, ...]:
    """Derive the authorization from the public task alone, independent of hidden layout."""
    return permissions(_LIVE_GROUPS[live_subject(goal)[0]])
