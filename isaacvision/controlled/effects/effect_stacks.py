"""Closed set of recorded IVG1 stacks used by effect and door replay edits."""

import re
from dataclasses import dataclass
from functools import cache
from types import MappingProxyType

from .. import CONFIG
from ..io import canonical, decode, digest, read
from ..replay.draw_templates import draw_signatures

_TABLE = CONFIG / "effect-shot-geometry.jsonl"
_PIN = "6141fe032311762ed8f989a839e33d75341c1f6a77c224ebf987e9ac531eb3ae"
_ATLAS = "935b65999c00b7de0d8902724d9902b482fabaf3c526deab0d986589e1c82813"
_LAYOUTS = {"indicator": (16, 11, 14), "landing_shadows": (15, 10, 13), "creeps": (15, 11, 13)}
_COUNTS = (2, 8, 16, 30, 50, 80)
_GROUPS = (
    ("indicator", 30, _COUNTS), ("indicator", 153, _COUNTS),
    ("landing_shadows", 29, _COUNTS), ("landing_shadows", 29, _COUNTS),
    ("creeps", 22, (2, 16, 32, 51, 80)),
)
POOL_CONTROL = "e271e6011137dff6e06663da5313a2bacb41dc8e70ef1b94b8e10653dcdb90a4"


@dataclass(frozen=True, slots=True)
class _Volley:
    stack: str
    lane: str
    variant: int
    shots: int
    control: str
    clean: str
    bare: str
    world: str
    materials: str
    sources: str
    tick: int = 8

    @property
    def layout(self):
        return _LAYOUTS[self.lane]

    @property
    def shot_draw(self):
        return self.layout[1] + 1


def _verified_bytes():
    raw = read(_TABLE, 32768)
    if digest(raw) != _PIN:
        raise ValueError("unverified effect volley calibration")
    return raw


def calibration_pin():
    """Verify the on-disk edit dependencies again at every environment check."""
    _verified_bytes()
    return _PIN


@cache
def measurements():
    """Load a pinned table of complete stacks and two complementary RGB controls."""
    raw = _verified_bytes()
    table, clean, bare = {}, {}, {}
    expected = [(i, lane, variant, n) for i, (lane, variant, counts) in enumerate(_GROUPS) for n in counts]
    controls = {}
    hashes = {"stack", "control", "clean", "bare", "world", "materials", "sources"}
    for line, (i, lane, variant, count) in zip(raw.splitlines(), expected, strict=True):
        row = decode(line)
        if (type(row) is not dict or row.keys() != hashes | {"lane", "variant", "shots"}
                or any(type(row[k]) is not str or not re.fullmatch("[a-f0-9]{64}", row[k]) for k in hashes)
                or type(row["variant"]) is not int or type(row["shots"]) is not int
                or (row["lane"], row["variant"], row["shots"]) != (lane, variant, count)):
            raise ValueError("invalid effect volley calibration row")
        item = _Volley(**row)
        if (item.stack in table or controls.setdefault(i, item.control) != item.control
                or (item.control == POOL_CONTROL) != (item.lane == "creeps")
                or clean.setdefault(item.control, item.clean) != item.clean
                or bare.setdefault(item.shots, item.bare) != item.bare):
            raise ValueError("contradictory effect volley calibration")
        table[item.stack] = item
    if (len(clean) != len(_GROUPS) or len(set(clean.values())) != len(clean)
            or len(set(bare.values())) != len(bare) or set(table) & clean.keys()
            or len({v.world for v in table.values()}) != len(table)):
        raise ValueError("ambiguous effect volley calibration")
    return MappingProxyType(table)


def lookup(trace, draws):
    """Select only a complete, unmodified recorded stream, including its HUD."""
    if type(draws) is not list or len(draws) not in (27, 28):
        return None
    if not any(draws[n]["samplers"].get("0", {}).get("rgba_sha256") == _ATLAS for n in (11, 12)):
        return None
    entry = measurements().get(digest(canonical(draw_signatures(trace, draws))))
    if entry is not None:
        from ..capture.segment import draw_groups

        if canonical(draws) != canonical(draw_groups(trace)):
            raise ValueError("inconsistent effect volley draw inventory")
    return entry
