"""Calibrated draw, sampler and final RGB evidence for reproduced HUD layouts."""

import re

import numpy as np

from isaacvision.dataset.replay import ReplayError

from .. import CONFIG
from ..io import canonical, decode, digest, read
from ..replay.backend import primitive_id
from ..replay.draw_templates import draw_signatures
from ..replay.validation import effect_mask

_BACKGROUNDS = CONFIG / "background-screen.jsonl"
_SHA = "db645f810c729d00bfae12905165eb9429064cfbe84a3ad7f9ba301918faab92"
_DICE = _BACKGROUNDS.with_name("dice-screen.jsonl")
_DICE_SHA = "2f68f4a1d6120848223ddc7b4bab41cd73878b5cc300283b90f706c95eb5c6a5"
_BACKDROP = _BACKGROUNDS.with_name("backdrop-screen.jsonl")
_BACKDROP_SHA = "e0ea7b8bd7319afadfe818fc48df511002edf8422e7c59809b0e20fe9b44ed74"
_WORLD = _BACKGROUNDS.with_name("world-screen.jsonl")
_WORLD_SHA = "4ada81f5a899389dc77a623d98b7b018857e5de9f44dacac5f84c086521e9d4b"
_SCROLL = _BACKGROUNDS.with_name("scroll-screen.jsonl")
_SCROLL_SHA = "b77936aa264081798bf24b77aa960ba32536bfa5a05ab00b94833eaddde63df6"
_MASKED = ("dice", "backdrop", "world", "scroll")
_RULE = "AL-SCR-01"


def controls(path, expected, count):
    """Read the local calibration on every use; damaged rules abort the entire audit."""
    try:
        raw = read(path, max(8192, count * 320))
    except (OSError, ValueError) as exc:
        raise ReplayError("AL-SYS-02", "unreadable screen calibration") from exc
    if digest(raw) != expected:
        raise ReplayError("AL-SYS-02", "changed screen calibration")
    rows = {}
    fields = {"stack", "bindings", "contributions"}
    try:
        for row in map(decode, raw.splitlines()):
            if (type(row) is not dict or row.keys() not in (fields, fields | {"hud_masks"})
                    or not all(type(value) is str and re.fullmatch("[0-9a-f]{64}", value)
                               for value in row.values()) or row["stack"] in rows):
                raise ValueError("invalid or repeated screen calibration")
            rows[row["stack"]] = (row["bindings"], row["contributions"], row.get("hud_masks"))
    except ValueError as exc:
        raise ReplayError("AL-SYS-02", "unreadable screen calibration") from exc
    if len(rows) != count:
        raise ReplayError("AL-SYS-02", "incomplete screen calibration")
    return rows


def load_all():
    """Read and validate all screen calibration tables without caching.

    The background, dice, backdrop, world, scroll and tinted tables are loaded together from
    their current module path constants so there is no cache that could hide
    later damage. Any missing, unreadable, oversized, changed or incomplete
    table aborts with ``AL-SYS-02``.

    Returns:
        dict[str, dict]: Disjoint sets of calibrated presentation signatures.
    """
    from . import tinted_screen

    tables = {
        "background": controls(_BACKGROUNDS, _SHA, 24),
        "dice": controls(_DICE, _DICE_SHA, 51),
        "backdrop": controls(_BACKDROP, _BACKDROP_SHA, 12),
        "world": controls(_WORLD, _WORLD_SHA, 13),
        "scroll": controls(_SCROLL, _SCROLL_SHA, 5),
        "tinted": controls(tinted_screen.CALIBRATION_TABLE, tinted_screen.CALIBRATION_SHA, 25),
    }
    if (len(set().union(*tables.values())) != sum(map(len, tables.values()))
            or any((row[2] is not None) != (name in _MASKED)
                   for name, table in tables.items() for row in table.values())):
        raise ReplayError("AL-SYS-02", "ambiguous or incomplete HUD calibration")
    return tables


def match(stack, table, draws, floor, materials):
    """Bind the complete path sets, including aliases, without inferring an identity."""
    control = table.get(stack)
    if control is None:
        return None
    try:
        samplers = [{u: [t["width"], t["height"], t["rgba_sha256"]]
                     for u, t in draw["samplers"].items()} for draw in draws]
        bindings = digest(canonical([floor, materials["draws"], samplers]))
    except (KeyError, TypeError, ValueError) as exc:
        raise ReplayError(_RULE, "invalid presentation bindings") from exc
    if bindings != control[0]:
        raise ReplayError(_RULE, "changed presentation bindings")
    return control[1]


def background(trace, draws, floor, materials, *, tables=None):
    """Bind one reproduced background control, including every HUD layer."""
    if tables is None:
        tables = load_all()
    if not 25 <= len(draws) <= 46:
        return None
    try:
        stack = digest(canonical(draw_signatures(trace, draws)))
    except (KeyError, TypeError, ValueError) as exc:
        raise ReplayError(_RULE, "invalid background presentation") from exc
    for name in ("background", *_MASKED):
        table = tables[name]
        expected = match(stack, table, draws, floor, materials)
        if expected is not None:
            return stack, expected, table[stack][2]
    return None


def contributions(replay, draws, pairs, groups, expected):
    """Check native and model masks, changed pixel counts and RGB for all edits."""
    rgb = np.frombuffer(replay.model_rgb, np.uint8).reshape(480, 854, 3)
    parts = []

    def measure(name, *keys):
        mask = effect_mask(replay.ablate_primitives(*keys), "screen presentation")
        parts.append((name, int(mask.sum()), digest(mask.tobytes()), digest(rgb[mask].tobytes())))

    keys = {}
    for n in pairs:
        keys[n] = tuple(primitive_id(n, first, 2) for first in range(0, draws[n]["triangles"], 2))
        for key in keys[n]:
            measure(key, key)
    for name, indices in groups:
        measure(name, *(key for n in indices for key in keys[n]))
    if digest(canonical(parts)) != expected:
        raise ReplayError(_RULE, "changed screen contribution")
    return {name: count for name, count, *_ in parts}
