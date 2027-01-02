"""Check J835 draw correspondence without exposing private evidence to a policy."""

from collections.abc import Mapping
from typing import Any

import numpy as np

from isaacvision.gym.observation import PublicView

from .check_hud import read_hud
from .pixels import _FLOOR_LEFT, _FLOOR_TOP, _UNKNOWN, _room_visible, inspect_start
from .projectile import incoming

_HUD = ("coins", "bombs", "keys")
_ENTITY = {
    (5, 20): "coin",
    (5, 30): "key",
    (5, 60): "golden_chest",
    (9, 0): "projectile",
    (12, 0): "enemy",
}


def visual_start(rgb: np.ndarray, hud: Mapping[str, int | bool | None]) -> dict:
    """Extract visible clues from a validated first-room draw and its HUD read.

    Unknown detections do not by themselves prove that an object is absent.
    An independent reviewer must admit the start before issuing any actions.
    """
    native = rgb[::2, ::2]
    if not all(np.array_equal(native, rgb[y::2, x::2]) for x, y in ((1, 0), (0, 1), (1, 1))):
        visible = _UNKNOWN.copy()
        projectile = None
    else:
        frame = native.astype(np.int16)
        floor = frame[_FLOOR_TOP:208, _FLOOR_LEFT:381]
        if _room_visible(frame, floor):
            visible = inspect_start(frame, floor)
            projectile = incoming(floor)
        else:
            visible = _UNKNOWN.copy()
            projectile = None
    return {**visible, "projectile": projectile, "golden_key": hud["golden_key"]}


def verify_hud(
    rgb: np.ndarray,
    view: PublicView,
    state: Mapping[str, Any],
    player: Mapping[str, Any],
) -> dict[str, int | bool | None]:
    """Cross-check pixels, VIEW1 and native resources on an already synchronized draw."""
    counts = view.counts
    evidence = read_hud(rgb)
    if tuple(evidence[k] for k in _HUD) != counts:
        raise ValueError(f"native digits disagree with HUD: {counts} / {evidence}")
    if counts != (player["coins"], state["bombs"], player["keys"]):
        raise ValueError("HUD and recorded resource change disagree")
    if evidence["golden_key"] != player["golden_key"]:
        raise ValueError("golden key icon and recorded effect disagree")
    return evidence


def _check_point(
    name: str, point: tuple[int, int] | list[int] | None, target: tuple[float, float], limit: int
) -> None:
    if point is None:
        raise ValueError(f"missing visible {name}")
    if any(abs(x - y) > limit for x, y in zip(point, target, strict=True)):
        raise ValueError(f"uncorroborated {name} anchor")


def check_anchors(visible: Mapping[str, Any], audit: Mapping[str, Any]) -> None:
    """Cross-check visible landmarks against the assigned first-room layout.

    Applies to a settled, unscrolled, single-room preparation. The game grid
    uses 40 units per tile, the calibrated room raster uses 26 logical pixels
    per tile. Reject missing or ambiguous landmarks, including a collision
    tile that has no corroborating rock pixels. No coordinates are filled in.
    """
    expected = {"player": audit["player"]}
    for item in audit["entities"]:
        expected[_ENTITY[item["type"], item["variant"]]] = item
    for name in ("player", *_ENTITY.values()):
        item = expected.get(name)
        if item is None:
            if visible[name] is not None:
                raise ValueError(f"unexpected {name} detection")
            continue
        anchor = item["screen_x"], item["screen_y"]
        _check_point(name, visible[name], anchor, 2 if name == "enemy" else 1)
    stones = []
    for cell in audit["grid"]:
        if cell["type"] == 2:
            stones.append((214 + (cell["x"] - 320) * 0.65, 120 + (cell["y"] - 280) * 0.65))
    if len(stones) != len(visible["rocks"]):
        raise ValueError("rock collision and visible count disagree")
    for observed, projected in zip(visible["rocks"], sorted(stones), strict=True):
        _check_point("rock", observed, projected, 2)
