"""Certify an empty character-0 Boss health bar group from the final frame.

This module supports the measured normal character-0 HUD contexts in which no
Boss health bar is visible: the plain/trinket HUD, the six measured mixed-HUD
layouts and the measured three-active ``ACTIVE_LAYOUT``.  It reuses the
complete strict HUD draw whitelist, geometry checks, exact target crops and
per-primitive RGB ablation proof from :mod:`isaacvision.controlled.hud.hud_empty`
for both the top and bottom Boss bar crop boxes.  For the mixed and active
layouts it also verifies the complete HUD material sequence, world material
whitelist, fixed layer geometry, extra HUD layers and text region before the
same per-primitive crop proof.  Enemy identity, room type and history are
never consulted: absence is established only when the complete HUD inventory
and both position crops contain no Boss bar layer or contribution.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from isaacvision.dataset.replay import (
    LeafConclusion,
    ReplayError,
    TaskLabels,
    TaskRule,
)
from isaacvision.dataset.views import hud_crop_index

from ..capture.graphics import records
from ..io import canonical, digest
from ..replay.backend import primitive_id, replay_stream
from ..replay.draw_templates import draw_signatures
from ..replay.materials import material_report, rectangles
from ..replay.validation import require_type
from ..room.floor import inspect_floor
from ..visual import screen as _screen
from ..visual import screen_calibration as _screen_calibration
from ..visual.assets import upload_index
from . import charge_bars as _charge_bars
from . import hud_empty as _hud

_TASK = "TG-2F-BOSS-BAR"
_VISIBLE_RULE = "AL-HUD-06"
_WAVE_RULE = "AL-HUD-08"
_POSITIONS = (("top", False), ("bottom", True))
_HEIGHT = _hud.HUD_HEIGHT
_WIDTH = _hud.HUD_WIDTH

# The measured boss bar crops (top and bottom) do not intersect any of the
# whitelisted HUD quads.  Their allowed whitelist slot set is therefore empty;
# any overlapping HUD layer or contribution is rejected by the checks below.
_BASE_HUD = tuple(_screen.HUD)
_MAP_ICONS = "gfx/ui/mapitemicons.png"
_TEXT_SAFE = (547, 410, _WIDTH, _HEIGHT)
_TRINKET_SHADOW = (92, 396, 156, 460)
_TRINKET_FACE = (88, 392, 152, 456)
_ICON_QUADS = {
    "primary": [(52, 28, 116, 92), (48, 24, 112, 88)],
    "secondary": [(32, 26, 64, 58), (30, 24, 62, 56)],
    "pocket_slot_0": [
        (754, 412, 818, 476), (752, 408, 816, 472),
        (750, 410, 814, 474), (750, 406, 814, 470),
        (748, 408, 812, 472), (750, 408, 814, 472),
    ],
}
_COLLECTIBLE = re.compile(
    r"gfx/items/collectibles/collectibles_[0-9]{3}_[a-z0-9_]+\.png")
_TRINKET = re.compile(
    r"gfx/items/trinkets/trinket_[0-9]{3}_[a-z0-9_]+\.png")
_FONT = "font/pftempestasevencondensed_0.png"
_CHARGE_BAR = "gfx/ui/ui_chargebar.png"
_HOURGLASS = "gfx/ui/hud_glowinghourglass.png"
_CARD_SPILLS = "gfx/ui/ui_cardspills.png"
_WORLD_PATTERNS = tuple(re.compile(pattern) for pattern in (
    r"gfx/overlays/(?:basement|caves|sheol)/1x[12]_overlay_[0-9]+\.png",
    r"gfx/backdrop/(?:light_gradient|shading|shading_1x2|white_overlay|water|caustics)\.png",
    r"gfx/grid/props_[0-9]{2}_[a-z0-9_]+\.png",
    r"gfx/effects/(?:effect_[0-9]{3}_[a-z0-9_ ]+|worms|effect_droplets)\.png",
    r"gfx/items/levelitem_[0-9]{3}_[a-z0-9_ ]+\.png",
    r"gfx/items/collectibles/collectibles_[0-9]{3}_[a-z0-9_ ]+\.png",
    r"gfx/items/trinkets/trinket_[0-9]{3}_[a-z0-9_ ]+\.png",
    (r"gfx/characters/costumes/(?:character_[0-9]{3}_[a-z0-9_]+|"
     r"costume_[0-9]{3}x?_[a-z0-9_]+)\.png"),
))
_KNOWN_WORLD = frozenset(("gfx/shadow.png",))
_MULTI_ALIASES = frozenset((
    frozenset((
        "gfx/characters/costumes/costume_002x_schoolbag.png",
        "gfx/characters/costumes/costume_534_schoolbag.png",
    )),
    frozenset((
        "gfx/overlays/caves/1x1_overlay_1.png",
        "gfx/overlays/sheol/1x1_overlay_1.png",
    )),
))


def _require(condition, rule, reason):
    _hud.require_hud(condition, rule, reason)


def _context(evidence):
    """Require the measured character-0 HUD context and Boss position input."""
    _hud.check_context(evidence, _VISIBLE_RULE)
    external = evidence.observation["external_values"]
    if "screen_playable" in external:
        _require(external["screen_playable"] is True, _VISIBLE_RULE,
                 "unsupported screen playable context")
    if "boss_hp_on_bottom" in external:
        value = external["boss_hp_on_bottom"]
        _require(value is None or type(value) is bool, _VISIBLE_RULE,
                 "invalid boss health position setting")


def _boss_rois(frame_uid):
    """Resolve authoritative 480p-v1 crops for both Boss bar positions."""
    result = {}
    for name, on_bottom in _POSITIONS:
        try:
            crop = hud_crop_index(
                frame_uid, "boss_health_bar", boss_hp_on_bottom=on_bottom)
            roi = tuple(crop["roi_px"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ReplayError(_VISIBLE_RULE, "invalid Boss bar crop reference") from exc
        _require(len(roi) == 4 and all(type(value) is int for value in roi)
                 and 0 <= roi[0] < roi[2] <= _WIDTH
                 and 0 <= roi[1] < roi[3] <= _HEIGHT, _VISIBLE_RULE,
                 "invalid Boss bar crop geometry")
        result[f"boss_health_bar_{name}"] = roi
    _require(result["boss_health_bar_top"] != result["boss_health_bar_bottom"],
             _VISIBLE_RULE, "ambiguous Boss bar position crops")
    return result


def _signature(trace, draws, rule):
    try:
        return digest(canonical(draw_signatures(trace, draws)))
    except ReplayError:
        raise
    except (TypeError, ValueError) as exc:
        raise ReplayError(rule, "invalid HUD presentation") from exc


def _source_kind(entry, rule):
    _require(isinstance(entry, list) and len(entry) == 1, rule,
             "ambiguous HUD material")
    source = entry[0]
    _require(type(source) is dict, rule, "invalid HUD material")
    return source


def _material_name(entry, rule):
    source = _source_kind(entry, rule)
    kind = source.get("kind")
    if kind == "upload":
        paths = source.get("paths")
        _require(isinstance(paths, list) and len(paths) == 1
                 and type(paths[0]) is str, rule, "ambiguous upload")
        return paths[0]
    _require(type(kind) is str and kind != "upload", rule, "invalid HUD material")
    return kind


def _render_target(entry, rule):
    source = _source_kind(entry, rule)
    return source.get("kind") == "render_target" and source.get("paths") == []


def _entry_name(entry):
    if not isinstance(entry, list) or len(entry) != 1 or type(entry[0]) is not dict:
        return "<invalid>"
    source = entry[0]
    kind = source.get("kind")
    if kind == "upload":
        paths = source.get("paths")
        if (isinstance(paths, list) and len(paths) == 1
                and type(paths[0]) is str):
            return paths[0]
        return "<ambiguous>"
    return kind if type(kind) is str else "<invalid>"


def _special_layout(trace, draws, rule):
    """Identify only the measured mixed and ACTIVE_LAYOUT presentations."""
    if len(draws) in (39, 40, 41, 42, 44):
        try:
            mixed = _screen.mixed_hud(trace, draws)
        except ReplayError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise ReplayError(rule, "invalid mixed HUD presentation") from exc
        if mixed is None:
            return None
        signature = _signature(trace, draws, rule)
        entry = _screen.MIXED.get(signature)
        _require(entry is not None, rule,
                 "unsupported mixed HUD presentation")
        _require(type(entry) is tuple and len(entry) == 5
                 and type(entry[2]) is int and type(entry[3]) is int
                 and entry[3] == mixed.heart, rule,
                 "unsupported mixed HUD structure")
        return {"kind": "mixed", "mixed": mixed, "entry": entry,
                "signature": signature}
    if len(draws) == 36:
        signature = _signature(trace, draws, rule)
        if signature != _screen.ACTIVE_LAYOUT:
            return None
        entry = _screen.VARIANTS.get(signature)
        _require(type(entry) is tuple and len(entry) == 4
                 and type(entry[1]) is tuple and len(entry[1]) >= 2
                 and type(entry[2]) is int and type(entry[3]) is int, rule,
                 "unsupported active HUD structure")
        return {"kind": "active", "entry": entry, "signature": signature}
    return None


def _base_hud(layers, heart, rule):
    """Bind the ten measured base HUD layers and optional map icon draw."""
    _require(isinstance(layers, list) and type(heart) is int
             and 0 <= heart < len(layers), rule, "invalid HUD heart layer")
    map_sequence = _BASE_HUD[:2] + (_MAP_ICONS,) + _BASE_HUD[2:]
    matches = []
    if heart >= 9:
        names = tuple(_entry_name(layers[i])
                      for i in range(heart - 9, heart + 1))
        if names == _BASE_HUD:
            matches.append((heart - 9, None))
    if heart >= 10:
        names = tuple(_entry_name(layers[i])
                      for i in range(heart - 10, heart + 1))
        if names == map_sequence:
            matches.append((heart - 10, heart - 8))
    _require(len(matches) == 1, rule, "incomplete HUD layer whitelist")
    start, map_draw = matches[0]
    slots = {}
    for index in range(start, heart + 1):
        name = _material_name(layers[index], rule)
        if index == map_draw:
            _require(name == _MAP_ICONS, rule, "incomplete HUD layer whitelist")
            continue
        offset = index - start - (1 if map_draw is not None and index > map_draw else 0)
        slots[offset] = index
    _require(set(slots) == set(range(10)), rule, "incomplete HUD layer whitelist")
    return {"start": start, "map_draw": map_draw, "slots": slots}


def _known_world_path(path):
    if path in _KNOWN_WORLD or path in _screen.FORMS:
        return True
    return any(pattern.fullmatch(path) for pattern in _WORLD_PATTERNS)


def _check_world(layers, floor, grade, floor_draw, rule):
    """Require the complete measured world prefix to contain no Boss UI."""
    _require(isinstance(layers, list) and type(grade) is int
             and 0 <= grade < len(layers), rule, "invalid world layer inventory")
    outline = [{"x": x / _WIDTH, "y": y / _HEIGHT}
               for x, y in ((89, 58), (765, 58), (765, 422), (89, 422))]
    box = {"x_min": 89 / _WIDTH, "x_max": 765 / _WIDTH,
           "y_min": 58 / _HEIGHT, "y_max": 422 / _HEIGHT}
    _require(type(floor) is dict and floor.get("status") == "matched"
             and floor.get("draw") == floor_draw
             and not floor.get("water_transfer")
             and floor.get("floor_outline") == outline
             and floor.get("floor_box") == box,
             rule, "unverified floor projection or level transfer")
    _require(0 <= floor_draw < grade, rule, "floor draw outside world")
    for index in range(grade):
        source = _source_kind(layers[index], rule)
        kind = source.get("kind")
        paths = source.get("paths")
        if kind in ("render_target", "solid", "floor_surface",
                    "wall_surface_candidate"):
            _require(paths == [], rule,
                     f"unexpected world upload in {kind} at draw {index}")
            continue
        _require(kind == "upload", rule,
                 f"unverified world material at draw {index}")
        _require(isinstance(paths, list) and 1 <= len(paths) <= 2, rule,
                 "ambiguous world material")
        if len(paths) == 2:
            _require(frozenset(paths) in _MULTI_ALIASES, rule,
                     "ambiguous world upload")
        for path in paths:
            _require(type(path) is str, rule, "invalid world material path")
            _require("bosshealthbar" not in path.casefold()
                     and "/boss/" not in path and not path.startswith("gfx/ui/")
                     and not path.startswith("gfx/bosses/"),
                     rule, "unexpected Boss or HUD material in world composition")
            _require(_known_world_path(path), rule,
                     f"unverified world material at draw {index}")
    _require(_source_kind(layers[floor_draw], rule).get("kind") == "floor_surface",
             rule, "missing floor surface")


def _range_quads(trace, draws, start, end, rule):
    """Parse the exact projected quads for every draw in a bounded range."""
    _require(type(trace) is bytes and isinstance(draws, list)
             and type(start) is int and type(end) is int
             and 0 <= start <= end < len(draws), rule,
             "invalid HUD draw inventory")
    programs = {}
    quads = {}
    draw_number = -1
    try:
        for kind, args in records(trace):
            if kind == "program":
                programs[args[0]] = {name: slot for slot, name in args[2]}
            elif kind == "draw":
                draw_number += 1
                if not start <= draw_number <= end:
                    continue
                _require(draw_number < len(draws), rule,
                         "incomplete HUD draw inventory")
                pid, vertices, arrays = args
                attrs = programs.get(pid)
                _require(attrs is not None, rule, "unknown HUD program")
                xy = rectangles(arrays.get(attrs.get(b"Position")), 3, (2, 2))
                triangles = draws[draw_number].get("triangles")
                _require(bool(xy) and vertices == 6 * len(xy)
                         and type(triangles) is int and triangles == 2 * len(xy),
                         rule, f"invalid HUD layer geometry: draw {draw_number}")
                _require(draw_number not in quads, rule, "duplicate HUD layer")
                quads[draw_number] = [tuple(rect) for rect in xy]
    except ReplayError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise ReplayError(rule, "invalid complete HUD layout") from exc
    _require(draw_number + 1 == len(draws) and set(quads) == set(range(start, end + 1)),
             rule, "incomplete HUD layer whitelist")
    return quads


def _validate_bars(trace, draws, layers, quads, specs, pairs, positions, rule):
    try:
        parsed = _charge_bars.parse_bars(trace, draws, specs, pairs)
    except ReplayError as exc:
        if exc.rule_id != _charge_bars.CHARGE_RULE:
            raise
        raise ReplayError(rule, exc.detail) from exc
    except (IndexError, KeyError, TypeError, ValueError) as exc:
        raise ReplayError(rule, "invalid HUD charge bars") from exc
    _require(set(parsed) == set(specs) == set(positions), rule,
             "incomplete HUD charge bar inventory")
    draws_used = set()
    for slot, layer in parsed.items():
        _require(type(layer.get("draw")) is int
                 and layer["draw"] == positions[slot] + 1, rule,
                 f"displaced HUD charge bar: {slot}")
        expected = [box for box, _uv in layer["quads"]]
        _require(quads.get(layer["draw"]) == expected, rule,
                 f"displaced HUD charge bar geometry: {slot}")
        _require(_material_name(layers[layer["draw"]], rule) == _CHARGE_BAR,
                 rule, f"unexpected HUD charge bar material: {slot}")
        draws_used.add(layer["draw"])
    return draws_used


def _validate_text(draw, draws, layers, quads, rule):
    _require(_material_name(layers[draw], rule) == _FONT, rule,
             "unexpected HUD text material")
    rects = quads.get(draw)
    _require(isinstance(rects, list) and 1 <= len(rects) <= 64, rule,
             "invalid HUD text geometry")
    _require(draws[draw].get("triangles") == 2 * len(rects), rule,
             "invalid HUD text geometry")
    for left, top, right, bottom in rects:
        _require(_TEXT_SAFE[0] <= left < right <= _TEXT_SAFE[2]
                 and _TEXT_SAFE[1] <= top < bottom <= _TEXT_SAFE[3],
                 rule, "unexpected HUD text geometry")


def _mixed_extras(trace, draws, layers, quads, mixed, heart, last, rule):
    used = set()

    def add(index):
        _require(type(index) is int and heart < index < last, rule,
                 "unexpected HUD layer index")
        _require(index not in used, rule, "duplicate HUD layer index")
        used.add(index)

    if (len(draws), heart) == (41, 32):
        hourglass = heart + 1
        _require(quads.get(hourglass) == _ICON_QUADS["secondary"]
                 and draws[hourglass].get("triangles") == 4, rule,
                 "displaced secondary state icon")
        _require(_material_name(layers[hourglass], rule) == _HOURGLASS, rule,
                 "unexpected secondary state icon material")
        add(hourglass)
    positions = mixed.active
    _require(isinstance(positions, dict)
             and set(positions) <= {"primary", "secondary", "pocket_slot_0"},
             rule, "unverified mixed active slots")
    layout = _charge_bars.MIXED_LAYOUTS.get((len(draws), heart))
    _require(layout is not None, rule, "unverified mixed charge-bar layout")
    specs = layout["specs"]
    _require(set(positions) == set(specs), rule,
             "incomplete or displaced active item group")
    for slot, draw in positions.items():
        expected = _ICON_QUADS[slot]
        _require(quads.get(draw) == expected
                 and draws[draw].get("triangles") == 2 * len(expected), rule,
                 f"displaced active icon geometry: {slot}")
        _require(_COLLECTIBLE.fullmatch(_material_name(layers[draw], rule))
                 is not None, rule, f"unverified active icon material: {slot}")
        _require(specs[slot]["draw"] == draw + 1, rule,
                 f"displaced active charge bar draw: {slot}")
        add(draw)
    for index in sorted(_validate_bars(
            trace, draws, layers, quads, specs, layout.get("pairs"),
            positions, rule)):
        add(index)
    if (len(draws), heart) == (42, 32):
        _require("pocket_slot_0" not in positions, rule,
                 "unexpected active pocket in card layout")
        pocket = last - 2
        _require(quads.get(pocket) == [(790, 396, 822, 428),
                                      (766, 412, 830, 476)]
                 and draws[pocket].get("triangles") == 4, rule,
                 "displaced pocket card layout")
        _require(_material_name(layers[pocket], rule) == _CARD_SPILLS, rule,
                 "unexpected pocket material")
        add(pocket)
    else:
        _require("pocket_slot_0" in positions, rule, "missing active pocket slot")
    trinket = mixed.trinket
    _require(type(trinket) is tuple and len(trinket) in (1, 2), rule,
             "invalid trinket HUD group")
    if len(trinket) == 1:
        draw, = trinket
        _require(quads.get(draw) == [_TRINKET_SHADOW, _TRINKET_FACE]
                 and draws[draw].get("triangles") == 4, rule,
                 "displaced trinket HUD layer")
        _require(_TRINKET.fullmatch(_material_name(layers[draw], rule))
                 is not None, rule, "unverified trinket HUD material")
        add(draw)
    else:
        shadow, face = trinket
        _require(type(shadow) is int and face == shadow + 1, rule,
                 "displaced trinket HUD draws")
        for draw, rect in ((shadow, _TRINKET_SHADOW), (face, _TRINKET_FACE)):
            _require(quads.get(draw) == [rect]
                     and draws[draw].get("triangles") == 2, rule,
                     "displaced trinket HUD layer")
            _require(_TRINKET.fullmatch(_material_name(layers[draw], rule))
                     is not None, rule, "unverified trinket HUD material")
            add(draw)
    text = last - 1
    _validate_text(text, draws, layers, quads, rule)
    add(text)
    _require(used == set(range(heart + 1, last)), rule,
             "unexpected extra HUD layer")
    return used


def _active_extras(trace, draws, layers, quads, heart, last, rule):
    used = set()

    def add(index):
        _require(type(index) is int and heart < index < last, rule,
                 "unexpected HUD layer index")
        _require(index not in used, rule, "duplicate HUD layer index")
        used.add(index)

    _require(last == heart + 8, rule, "incomplete active HUD layout")
    positions = {
        "primary": heart + 3,
        "secondary": heart + 1,
        "pocket_slot_0": heart + 5,
    }
    _require(set(positions) == set(_charge_bars.BAR_TARGETS), rule,
             "unverified active HUD charge-bar layout")
    for slot, draw in positions.items():
        expected = _ICON_QUADS[slot]
        _require(_charge_bars.BAR_TARGETS[slot]["draw"] == draw + 1, rule,
                 f"displaced active charge bar draw: {slot}")
        _require(quads.get(draw) == expected
                 and draws[draw].get("triangles") == 2 * len(expected), rule,
                 f"displaced active icon geometry: {slot}")
        _require(_COLLECTIBLE.fullmatch(_material_name(layers[draw], rule))
                 is not None, rule, f"unverified active icon material: {slot}")
        add(draw)
    bars = _charge_bars.BAR_TARGETS
    for index in sorted(_validate_bars(
            trace, draws, layers, quads, bars, None, positions, rule)):
        add(index)
    text = last - 1
    _validate_text(text, draws, layers, quads, rule)
    add(text)
    _require(used == set(range(heart + 1, last)), rule,
             "unexpected extra HUD layer")
    return used


def _special_proof(evidence, trace, draws, floor, materials, rois, special):
    """Validate the complete mixed/active HUD sequence, geometry and crops."""
    rule = _VISIBLE_RULE
    kind, entry = special["kind"], special["entry"]
    layers = materials.get("draws")
    _require(isinstance(layers, list) and len(layers) == len(draws), rule,
             "incomplete HUD layer inventory")
    if kind == "mixed":
        try:
            _screen.mixed_layers(evidence, floor, layers, entry)
        except ReplayError as exc:
            if exc.rule_id != "AL-SCR-01":
                raise
            raise ReplayError(rule, exc.detail) from exc
        except (KeyError, TypeError, ValueError) as exc:
            raise ReplayError(rule, "invalid mixed HUD presentation") from exc
        grade = entry[2]
        heart = special["mixed"].heart
        floor_draw = entry[0]
    else:
        grade, heart = entry[2], entry[3]
        floor_draw = 4
    base = _base_hud(layers, heart, rule)
    _require(base["start"] == grade + 1, rule,
             "HUD sequence start differs from layout grade")
    last = len(draws) - 1
    _require(last > heart, rule, "missing final screen copy")
    quads = _range_quads(trace, draws, grade + 1, last, rule)
    hud_target = draws[heart].get("target")
    _require(type(hud_target) is int and hud_target != 0, rule,
             "invalid HUD render target")
    _require(draws[grade].get("target") == hud_target, rule,
             "grade does not write HUD target")
    for index in range(grade + 1, last):
        _require(draws[index].get("target") == hud_target, rule,
                 "unverified HUD draw target")
    _require(draws[last].get("target") == 0, rule,
             "final copy target is not screen")
    _require(_render_target(layers[grade], rule), rule,
             "unsupported world/HUD grade layer")
    _require(_render_target(layers[last], rule), rule,
             "missing final screen copy")
    _require(quads[last] == [(0, 0, _WIDTH, _HEIGHT)]
             and draws[last].get("triangles") == 2, rule,
             "unexpected final screen copy geometry")
    slot_quads = {slot: quads[index] for slot, index in base["slots"].items()}
    if kind == "mixed" and slot_quads.get(9) == [(104, 16, 168, 80)]:
        _hud.check_base_geometry(slot_quads, rule)
        _require(draws[base["slots"][9]].get("triangles") == 2, rule,
                 "displaced health layer")
    else:
        _hud.check_quads(slot_quads, rule)
    if base["map_draw"] is not None:
        _require(quads[base["map_draw"]] == [(768, 126, 800, 158)], rule,
                 "displaced map icon HUD layer")
    _check_world(layers, floor, grade, floor_draw, rule)
    if kind == "mixed":
        _mixed_extras(trace, draws, layers, quads, special["mixed"],
                      heart, last, rule)
    else:
        _active_extras(trace, draws, layers, quads, heart, last, rule)
    hud_quads = {index: quads[index] for index in range(grade + 1, last)}
    for index, rects in hud_quads.items():
        for rect in rects:
            _require(0 <= rect[0] < rect[2] <= _WIDTH
                     and 0 <= rect[1] < rect[3] <= _HEIGHT, rule,
                     f"displaced HUD layer: draw {index}")
            for name, roi in rois.items():
                _require(not _hud.overlaps(rect, roi), rule,
                         f"unexpected HUD layer {index} in {name} crop")
    return {
        "task": _TASK,
        "rule": rule,
        "trace": trace,
        "draws": draws,
        "grade": grade,
        "quads": slot_quads,
        "rois": rois,
        "hud_quads": hud_quads,
        "layout": kind,
    }


def _proof(evidence, uploads):
    """Validate context, complete HUD whitelist, both crops and geometry."""
    tables = _screen_calibration.load_all()
    _context(evidence)
    trace = replay_stream(evidence)
    snapshot = getattr(evidence, "snapshot", None)
    _require(type(snapshot) is dict, _VISIBLE_RULE, "missing HUD snapshot")
    draws = snapshot.get("draws")
    _require(isinstance(draws, list), _VISIBLE_RULE,
             "missing HUD draw inventory")
    obs = evidence.observation["offline_candidates"]
    floor = inspect_floor(trace, draws, obs)
    rois = _boss_rois(evidence.row.get("frame_uid"))
    try:
        materials = material_report(trace, draws, uploads, floor)
    except ReplayError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise ReplayError(_VISIBLE_RULE, "invalid complete HUD layout") from exc
    special = _special_layout(trace, draws, _VISIBLE_RULE)
    if special is not None:
        return _special_proof(
            evidence, trace, draws, floor, materials, rois, special)
    return _hud.plain_proof(
        snapshot, trace, floor, materials, _TASK, _VISIBLE_RULE, rois,
        tables=tables)


def _special_masks(replay, draws, hud_quads, rule):
    result = {}
    for draw in sorted(hud_quads):
        entry = draws[draw]
        triangles = entry.get("triangles") if type(entry) is dict else None
        _require(type(triangles) is int and triangles >= 2
                 and triangles % 2 == 0, rule,
                 f"unpaired HUD primitives: layer {draw}")
        entries = []
        for first in range(0, triangles, 2):
            key = primitive_id(draw, first, 2)
            try:
                _native, mask = replay.ablate_primitives(key)
            except ReplayError:
                raise
            except (TypeError, ValueError) as exc:
                raise ReplayError(rule, "invalid HUD ablation result") from exc
            _require(type(mask) is np.ndarray and mask.dtype == np.bool_
                     and mask.shape == (_HEIGHT, _WIDTH), rule,
                     f"invalid HUD ablation mask: {key}")
            entries.append((key, mask))
        result[draw] = entries
    return result


def _check_special_mask_crops(masks, hud_quads, rois, rule):
    _require(masks.keys() == hud_quads.keys(), rule, "incomplete HUD mask inventory")
    for draw, entries in masks.items():
        _require(len(entries) == len(hud_quads[draw]), rule, "incomplete HUD mask geometry")
        for (key, mask), box in zip(entries, hud_quads[draw], strict=True):
            left, top, right, bottom = box
            _require(np.count_nonzero(mask) == np.count_nonzero(mask[top:bottom, left:right]), rule,
                     f"HUD layer {draw} exceeds whitelisted geometry: {key}")
            for name, (x, y, r, b) in rois.items():
                _require(not mask[y:b, x:r].any(), rule,
                         f"unexpected HUD contribution in {name} crop")
    return {name: {} for name in rois}


def _inspect(evidence, replay, uploads):
    """Measure every whitelisted primitive and require both crops to be clear."""
    proof = _proof(evidence, uploads)
    rule = proof["rule"]
    if "hud_quads" in proof:
        masks = _special_masks(
            replay, proof["draws"], proof["hud_quads"], rule)
        contributions = _check_special_mask_crops(
            masks, proof["hud_quads"], proof["rois"], rule)
    else:
        masks = _hud.primitive_masks(replay, proof["draws"], proof["grade"], rule,
                                      map_icon=10 in proof["quads"], tinted=proof.get("tinted", False),
                                      background=proof.get("background"))
        contributions = _hud.check_mask_crops(
            masks, proof["quads"], proof["rois"], _TASK, rule)
    return {**proof, "contributions": contributions}


def _labels():
    """Build schema-complete labels for an absent Boss health bar."""
    bar = {
        "visible": False,
        "style": None,
        "position": None,
        "fill": None,
        "wave_current": None,
        "wave_total": None,
    }
    base = "/hud/boss_health_bar/"
    leaves = {
        base + "visible": LeafConclusion("VALUE", _VISIBLE_RULE),
    }
    for key in ("style", "position", "fill"):
        leaves[base + key] = LeafConclusion(
            "NA", _VISIBLE_RULE, "no_visible_boss_bar")
    for key in ("wave_current", "wave_total"):
        leaves[base + key] = LeafConclusion(
            "NA", _WAVE_RULE, "no_visible_boss_bar")
    return TaskLabels({"hud": {"boss_health_bar": bar}}, leaves)


def boss_rule(game: Path, visual: dict) -> TaskRule:
    """Build the character-0 absent Boss health bar task rule.

    Args:
        game: Verified local game extraction directory.  Kept for the common
            rule factory signature; this whitelist-only proof reads no
            additional game files.
        visual: Verified visual inventory used to resolve uploaded texture
            paths in ``material_report``.

    Returns:
        A ``TaskRule`` for ``TG-2F-BOSS-BAR`` that accepts only normal
        character-0 HUD context without a visible Boss bar.  It requires the
        complete strict HUD whitelist, exact geometry and both top and bottom
        Boss bar crops clear of whitelisted/quads contributions, then emits
        ``visible=false`` with all other fields ``null`` and matching
        per-leaf conclusions (``style/position/fill`` as ``AL-HUD-06`` NA,
        ``wave_current/wave_total`` as ``AL-HUD-08`` NA).  In addition to the
        plain/trinket layouts it supports the measured mixed-HUD layouts and
        measured three-active ``ACTIVE_LAYOUT`` only after independently
        verifying their complete material sequence, world whitelist, geometry
        and every HUD primitive's crop ablation.  Its validator independently
        repeats all evidence checks.

    Raises:
        ValueError: If ``game`` is not a ``Path`` or the visual inventory is
            malformed.
    """
    game = require_type(game, Path, "invalid game directory")
    uploads = upload_index(visual)

    def label(evidence, replay):
        _inspect(evidence, replay, uploads)
        return _labels()

    def validate(evidence, replay, result):
        _inspect(evidence, replay, uploads)
        expected = _labels()
        if type(result) is not TaskLabels:
            raise ReplayError(
                _VISIBLE_RULE, "boss health bar labels differ from empty proof")
        try:
            same_labels = canonical(result.labels) == canonical(expected.labels)
        except (TypeError, ValueError) as exc:
            raise ReplayError(
                _VISIBLE_RULE,
                "boss health bar labels differ from empty proof") from exc
        if not same_labels or result.leaves != expected.leaves:
            raise ReplayError(
                _VISIBLE_RULE, "boss health bar labels differ from empty proof")
        return frozenset(expected.leaves)

    return TaskRule(lambda: lambda e, r: label(e, r), validate)
