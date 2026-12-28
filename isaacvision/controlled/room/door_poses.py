"""Measured four-layer doorway stacks in the three v1.7.9b start-room windows.

The key is the entire ordered IVG1 draw stream, including all depth changes
after the shutters. Neither an event number nor an animation name selects a
pose. The calibration limits edits and provides counterfactual checks; the
room rule must still measure the visible box and compare every candidate.
"""

import struct
from dataclasses import dataclass, replace
from functools import cache
from math import floor
from types import MappingProxyType

from .. import CONFIG
from ..io import canonical, decode, digest, read

_TABLE = CONFIG / "door-geometry.jsonl"
_PIN = "3dc9b5df17dd2de152c27283e26929e1102c0e9124ddf447d64d2f33f0649cb3"
_SHOTS = _TABLE.with_name("door-shot-geometry.jsonl")
_SHOT_PIN = "1432767b73835e5aabd1f01f91d0959ca57a6a20b0423cc0ae37026c7d841502"
SLOTS = (0, 2, 3)


def _depths():
    # Each step rounds independently. The last measured ordinary door
    # follows 26 quads and occupies steps 26 and 27.
    values = [-1.]
    for _ in range(27):
        values.append(struct.unpack("<f", struct.pack("<f", values[-1] - .01))[0])
    return tuple(values)


DEPTHS = _depths()


def snap(point):
    """Apply the measured 2× pixel alignment of the lower-door quads."""
    # FUN_0095f990:188-212 (0095fba8-0095fcf8) compares corner X before
    # snapping the diagonal endpoints. ±90° side doors retain fractions.
    return tuple(floor(2 * t + .5) / 2 for t in point)


@dataclass(frozen=True, slots=True)
class _Pose:
    slot: int
    pose: int
    stack: str
    arrays: str
    box: tuple[int, int, int, int]
    contribution: str
    without: str
    clear: str | None = None
    world: str | None = None

    @property
    def draw(self):
        return 6 + SLOTS.index(self.slot)


@cache
def measurements():
    """Return the pinned, immutable stack index for exactly 3 × 8 poses."""
    raw = read(_TABLE, 16384)
    if digest(raw) != _PIN:
        raise ValueError("unverified door geometry calibration")
    table = {}
    for line in raw.splitlines():
        row = decode(line)
        item = _Pose(**{**row, "box": tuple(row["box"])})
        table[item.stack] = item
    if (len(table) != 24 or [(p.slot, p.pose) for p in table.values()]
            != [(slot, pose) for slot in SLOTS for pose in range(1, 9)]):
        raise ValueError("incomplete door geometry calibration")
    return MappingProxyType(table)


def match(signatures):
    """Match before any depth normalization or vertex substitution."""
    return measurements().get(digest(canonical(signatures))) if len(signatures) == 25 else None


@cache
def shot_measurements():
    """Bind complete 26-draw stacks to measured 25-draw door controls.

    The two extra checks are the full RGB after removing every shot and
    its shadow, and the detector geometry after individual RGB ablations.
    The original four-layer contribution and bare background still apply.
    """
    raw = read(_SHOTS, 32768)
    if digest(raw) != _SHOT_PIN:
        raise ValueError("unverified shutter projectile calibration")
    table = {}
    for line in raw.splitlines():
        row = decode(line)
        pose = measurements()[row["control"]]
        item = replace(pose, stack=row["stack"], clear=row["clear"], world=row["world"])
        if item.stack in table or item.stack in measurements():
            raise ValueError("ambiguous shutter projectile calibration")
        table[item.stack] = item
    if [(p.slot, p.pose) for p in table.values()] != [
            (slot, pose) for slot in SLOTS for pose in (1, 2, 3, 5) for _ in range(1 if pose == 5 else 7)]:
        raise ValueError("incomplete shutter projectile calibration")
    return MappingProxyType(table)


def lookup(stack):
    """Resolve a verified raw stack for geometry or replacement checks."""
    return measurements().get(stack) or shot_measurements().get(stack)


def window(trace, draws):
    """Find a measured stack that could contain a four-layer door."""
    from ..replay.draw_templates import draw_signatures

    if len(draws) in (25, 26) and any(draws[n]["triangles"] == 8 for n in (6, 7, 8)):
        signatures = draw_signatures(trace, draws)
        if len(draws) == 26:
            return shot_measurements().get(digest(canonical(signatures)))
        return match(signatures)
    return None
