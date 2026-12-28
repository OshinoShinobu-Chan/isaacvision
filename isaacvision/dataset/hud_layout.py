"""Resolve HUD regions and physical slots in the game's logical coordinate system."""

from __future__ import annotations

import hashlib
import stat
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple

from .source import parse_json_object, require_same

LAYOUT_VERSION = "hud-logical-v1"
LAYOUT_FILE = "configs/hud/layout.json"
_PATH = Path(__file__).resolve().parents[2] / LAYOUT_FILE
_LIMIT = 256 << 10
_MIN_WIDTH, _MIN_HEIGHT = 400, 240

# Anchor positions in halves of the logical canvas width and height.
_ANCHORS = {
    "top_left": (0, 0), "bottom_left": (0, 2), "bottom_right": (2, 2),
    "top_center": (1, 0), "bottom_center": (1, 2),
}

# These are routing and physical-slot contracts. All positions come from the layout.
LOCAL_ROUTES = MappingProxyType({
    "active_items_top_left": "hud_active_item_slot",
    "pocket": "hud_pocket_slot",
    "held_trinkets": "hud_trinket_slot",
    "passive_items": "hud_passive_item_slot",
    "poop_spell_slots": "hud_poop_spell_slot",
})
_ROUTES = {**LOCAL_ROUTES, "health": "hud_health", "resources": "hud_resources",
           "boss_health_bar": "hud_boss_health_bar"}
_SCOPES = {
    "active_items_top_left": "/hud/active_items", "pocket": "/hud/pocket/slots",
    "held_trinkets": "/hud/held_items/trinkets", "passive_items": "/hud/passive_items/slots",
    "poop_spell_slots": "/hud/resources/character_specific/poop_spell_slots",
}
_INDEXED = {"pocket": ("pocket_slot", 4), "held_trinkets": ("trinket", 2),
            "passive_items": ("passive_item", 12), "poop_spell_slots": ("poop_spell_slot", 6)}


class _Slot(NamedTuple):
    name: str
    display: int | str | None
    offsets: tuple[int, int, int, int]


class _Placement(NamedTuple):
    route: str
    anchor: tuple[int, int]
    offsets: tuple[int, int, int, int]  # exact half-points
    display: int | str | None


def _record(obj, *fields, **fixed):
    if type(obj) is not dict or obj.keys() != {*fields, *fixed}:
        raise ValueError(f"unexpected HUD fields: expected {sorted((*fields, *fixed))}")
    require_same(obj, fixed, "HUD layout")


def _offsets(values, parent):
    """Validate edges before converting signed logical points to integer half-points."""
    if (type(values) is not list or len(values) != 4
            or any(type(v) not in (int, float) or abs(v) > _MIN_WIDTH or v * 2 != int(v * 2)
                   for v in values)):
        raise ValueError("invalid HUD offsets: expected four whole or half points")
    left, top, right, bottom = (int(v * 2) for v in values)
    x0, y0, x1, y1 = parent
    if not (x0 <= left < right <= x1 and y0 <= top < bottom <= y1):
        raise ValueError("empty HUD rectangle or offsets outside parent")
    return left, top, right, bottom


def _region_box(region):
    ax, ay = _ANCHORS[region["anchor"]]
    # An anchored rectangle fitting the smallest canvas also fits larger ones.
    bounds = (-ax * _MIN_WIDTH, -ay * _MIN_HEIGHT,
              (2 - ax) * _MIN_WIDTH, (2 - ay) * _MIN_HEIGHT)
    return (ax, ay), _offsets(region["offsets"], bounds)


def _slots(name, slots, parent):
    if name == "active_items_top_left":
        expected = [(f"active_{key}", "active_item", key) for key in ("primary", "secondary")]
    elif name == "resources":
        expected = [(f"resources_{key}_icon", f"resource_{key}_icon", None) for key in ("bomb", "key")]
    else:
        role, count = _INDEXED[name]
        expected = [(f"{role}_{i}", role, i) for i in range(count)]
    result = []
    for slot, (slot_id, role, value) in zip(slots, expected, strict=True):
        _record(slot, "offsets", slot_id=slot_id, role=role, slot_value=value)
        result.append(_Slot(slot_id, value, _offsets(slot["offsets"], parent)))
    return result


def _grids(grid, slots, parent):
    """Cross-check the physical grid, both visible bounds and both mapping directions."""
    _record(grid, "physical_grid", "layouts", "ambiguity", selector_source="same_frame_visible_grid",
            external_birthright_allowed=False)
    _record(grid["ambiguity"], "rule", output="passive_items", value=None)
    if type(grid["ambiguity"]["rule"]) is not str or not grid["ambiguity"]["rule"]:
        raise ValueError("missing HUD grid ambiguity rule")
    physical = grid["physical_grid"]
    _record(physical, "cell_size", "step", columns=6, rows=2, slot_count=len(slots))
    size, step = physical["cell_size"], physical["step"]
    _record(size, "width", "height")
    _record(step, "x", "y")
    bounds = (0, 0, parent[2] - parent[0], parent[3] - parent[1])
    _, _, w, h = _offsets([0, 0, size["width"], size["height"]], bounds)
    _, _, dx, dy = _offsets([0, 0, step["x"], step["y"]], bounds)
    for i, slot in enumerate(slots):
        row, col = divmod(i, physical["columns"])
        x, y = parent[0] + col * dx, parent[1] + row * dy
        if slot.offsets != (x, y, x + w, y + h):
            raise ValueError("HUD grid disagrees with physical slots")
    if slots[-1].offsets[2:] != parent[2:]:
        raise ValueError("HUD grid does not span its parent")

    layouts = grid["layouts"]
    if len(layouts) != 2 or {g["layout_id"] for g in layouts} != {"grid_2x4", "grid_2x6"}:
        raise ValueError("missing or duplicate HUD grid")
    for layout in layouts:
        columns = 4 if layout["layout_id"] == "grid_2x4" else 6
        expected = [i for i in range(len(slots)) if i % physical["columns"] < columns]
        _record(layout, "layout_id", "visible_offsets", "physical_to_display",
                visible_columns=columns, visible_rows=2, slot_count=len(expected),
                display_physical_indices=expected)
        indices = layout["display_physical_indices"]
        if any(type(i) is not int for i in indices):
            raise ValueError("invalid HUD grid index")
        _record(layout["physical_to_display"], **{str(i): n for n, i in enumerate(indices)})
        box = _offsets(layout["visible_offsets"], parent)
        if box != (*parent[:2], *slots[indices[-1]].offsets[2:]):
            raise ValueError("invalid visible HUD grid bounds")
        visible = [slots[i]._replace(display=n) for n, i in enumerate(indices)]
        yield layout["layout_id"], box, visible


def _variants(region, anchor, parent):
    """Yield selectors, placement and visible slots for each applicable layout."""
    name = region["region_id"]
    if name == "health":
        yield (None, None, None), anchor, parent, []
    elif "slots" in region:
        yield (None, None, None), anchor, parent, _slots(name, region["slots"], parent)
    else:
        rule = region["variant_rule"]
        selector = "boss_hp_on_bottom" if name == "boss_health_bar" else "player_character_id"
        _record(rule, "variants", selector_field=selector, fallback="default")
        variant, = rule["variants"]
        if name == "boss_health_bar":
            _record(variant, "anchor", "offsets", variant_id="top", when_value=False)
            yield (None, True, None), anchor, parent, []
            yield (None, False, None), *_region_box(variant), []
        elif name == "passive_items":
            _record(variant, "slots", "grid_rule", variant_id="tainted_isaac", when_value=21)
            slots = _slots(name, variant["slots"], parent)
            for layout, box, visible in _grids(variant["grid_rule"], slots, parent):
                yield (variant["when_value"], None, layout), anchor, box, visible
        else:
            _record(variant, "slots", variant_id="tainted_blue_baby", when_value=25)
            yield (variant["when_value"], None, None), anchor, parent, _slots(name, variant["slots"], parent)


def _compile(data):
    _record(data, "regions", layout_version=LAYOUT_VERSION, units="logical_points")
    regions = data["regions"]
    if len(regions) != len(_ROUTES) or {r["region_id"] for r in regions} != _ROUTES.keys():
        raise ValueError("missing, unknown or duplicate HUD region")
    placements = {}
    for region in regions:
        name = region["region_id"]
        extra = ()
        if name in ("boss_health_bar", "passive_items", "poop_spell_slots"):
            extra = ("variant_rule",)
        elif name != "health":
            extra = ("slots",)
        _record(region, "region_id", "anchor", "offsets", *extra, task_type=_ROUTES[name],
                output_scope=_SCOPES.get(name, f"/hud/{name}"))
        for selectors, anchor, box, slots in _variants(region, *_region_box(region)):
            placements[name, *selectors, None] = _Placement(region["task_type"], anchor, box, None)
            for slot_id, display, rect in slots:
                placements[name, *selectors, slot_id] = _Placement(region["task_type"], anchor, rect, display)
    return placements


def _stamp():
    info = _PATH.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size > _LIMIT:
        raise ValueError("expected a bounded regular HUD layout file")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _read() -> bytes:
    with _PATH.open("rb") as stream:
        raw = stream.read(_LIMIT + 1)
    if len(raw) > _LIMIT:
        raise ValueError("HUD layout exceeds size limit")
    return raw


@lru_cache(maxsize=1)
def _snapshot():
    stamp = _stamp()
    raw = _read()
    try:
        placements = _compile(parse_json_object(raw, LAYOUT_FILE))
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"invalid HUD layout: {exc}") from exc
    return hashlib.sha256(raw).hexdigest(), placements, stamp


def fingerprint() -> str:
    """Pin the exact validated layout used for crops; reject changes mid-process."""
    pinned, _, stamp = _snapshot()
    if _stamp() != stamp or hashlib.sha256(_read()).hexdigest() != pinned:
        raise ValueError("HUD layout changed after loading")
    return pinned


def resolve(width, height, region, slot, character, bottom, grid):
    """Resolve a validated frame size and explicit selectors to a native HUD rectangle."""
    if width < _MIN_WIDTH or height < _MIN_HEIGHT:
        raise ValueError("native frame too small for the complete gameplay HUD")
    if (character is not None and type(character) is not int
            or bottom is not None and type(bottom) is not bool
            or grid is not None and type(grid) is not str):
        raise ValueError("invalid HUD selector type")
    _, placements, stamp = _snapshot()
    if _stamp() != stamp:
        raise ValueError("HUD layout changed after loading")
    target = placements.get((region, character, bottom, grid, slot))
    if target is None:
        raise ValueError("unknown HUD region, slot or incompatible selectors")

    # FUN_008af6d0: client == framebuffer, default MaxScale. The ±1e-5
    # before floor changes only exact integer thresholds from 5 up.
    scale = min(width // _MIN_WIDTH, height // _MIN_HEIGHT)
    if scale >= 5 and (width == scale * _MIN_WIDTH or height == scale * _MIN_HEIGHT):
        scale -= 1
    logical_w, logical_h = width // scale, height // scale
    # FUN_00904610 and glViewport at 00961cb0. Keep the center and edges
    # in half-points until the final outward rounding, including odd scales.
    ax, ay = target.anchor
    x, y = ax * logical_w, ay * logical_h
    top = height - logical_h * scale
    x0, y0, x1, y1 = target.offsets
    native = ((x + x0) * scale // 2, top + (y + y0) * scale // 2,
              ((x + x1) * scale + 1) // 2, top + ((y + y1) * scale + 1) // 2)
    selectors = {k: v for k, v in (("player_character_id", character), ("boss_hp_on_bottom", bottom),
                                    ("visible_grid", grid)) if v is not None}
    if slot is not None:
        selectors["display_slot"] = target.display
    return target.route, selectors, native
