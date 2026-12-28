"""Certify empty basic-character HUD active, pocket and trinket groups.

The checks are intentionally limited to the measured character-0 presentation:
the complete HUD draw whitelist from ``screen._layout``/``screen._geometry``
must hold, and every projected HUD quad and actual crop attribution must keep
all active, pocket and trinket slot regions free of additional HUD layers,
icons, charge bars or text.  They never read inventory candidates or scene
commands as answers.  Passing these rules is diagnostic evidence for the
measured layout only; it does not certify training eligibility or coverage.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from isaacvision.dataset.replay import LeafConclusion, ReplayError, TaskLabels, TaskRule
from isaacvision.dataset.views import FRAME_HEIGHT, FRAME_WIDTH, hud_crop_index

from ..capture.graphics import records
from ..io import canonical, digest
from ..replay.backend import primitive_id, replay_stream
from ..replay.materials import material_report, rectangles
from ..replay.validation import effect_mask, require_type
from ..room.floor import inspect_floor
from ..visual import screen_calibration
from ..visual.assets import upload_index
from ..visual.screen import (
    background_hud,
    check_geometry,
    check_layout,
    map_room_hud,
    tinted_hud,
    trinket_background,
    trinket_stack,
)

_ACTIVE_TASK = "TG-2B-ACTIVE"
_POCKET_TASK = "TG-2C-POCKET"
_TRINKET_TASK = "TG-2D-TRINKET"
_RULES = {
    _ACTIVE_TASK: "AL-HUD-02",
    _POCKET_TASK: "AL-HUD-03",
    _TRINKET_TASK: "AL-HUD-04",
}
_CHARGE_MODE = "AL-PRG-01"
HUD_HEIGHT = FRAME_HEIGHT
HUD_WIDTH = FRAME_WIDTH
_MAX_HEART_TILES = 24

# Fixed HUD sprite boxes admitted by screen._geometry for the measured layout.
_FIXED_HUD = {
    0: (694, 32, 822, 160),
    1: (698, 36, 796, 122),
    2: (40, 88, 72, 120),
    4: (40, 112, 72, 144),
    6: (40, 136, 72, 168),
    8: (48, 168, 80, 200),
}
_HEART_COLUMNS = tuple(120 + 24 * column for column in range(6))
_HEART_ROWS = tuple(32 + 20 * row for row in range(4))

# Whitelisted HUD slots that may legitimately enter each target crop.  In the
# measured basic HUD only the coin icon/font row and the leftmost heart edge
# overlap the active-item frames; the active secondary frame, pocket and
# trinket frames have no whitelisted HUD overlap at all.
_ACTIVE_OVERLAP = frozenset({2, 3, 9})


def require_hud(condition, rule, reason):
    if not condition:
        raise ReplayError(rule, reason)


def check_context(evidence, rule):
    """Require basic character-0 normal HUD context bound to this frame."""
    row = getattr(evidence, "row", None)
    document = getattr(evidence, "observation", None)
    require_hud(type(row) is dict and type(document) is dict, rule,
             "missing same-frame observation")
    external = document.get("external_values")
    require_hud(type(external) is dict, rule, "missing external character context")
    character = external.get("player_character_id")
    require_hud(type(character) is int and character == 0, rule,
             "unsupported character layout")
    obs = document.get("offline_candidates")
    require_hud(type(obs) is dict, rule, "missing offline HUD observation")
    hud = obs.get("hud")
    require_hud(type(hud) is dict and type(hud.get("character")) is int
             and hud.get("character") == 0, rule, "inconsistent HUD character")
    for key, expected in (("hud_visible", True), ("paused", False),
                          ("player_dead", False), ("controls_enabled", True),
                          ("accepts_controls", True), ("greedy", False)):
        require_hud(obs.get(key) is expected, rule,
                 f"unsupported HUD context: {key}")
    offset = obs.get("hud_offset")
    require_hud(type(offset) in (int, float) and not isinstance(offset, bool)
             and offset == 1, rule, "unsupported HUD offset")
    require_hud(type(obs.get("players")) is int and obs.get("players") == 1, rule,
             "unsupported player count")
    require_hud(obs.get("binding") == "egl-swap-mailbox-v1"
             and obs.get("bind_token") == row.get("bind_token")
             and obs.get("untagged_sha256") == row.get("pixels_sha256"),
             rule, "unbound HUD context")


def _hud_addresses(grade, map_icon):
    # Preserve the native draw numbers. Slot 10 is the extra icon, and the
    # resource rows and health retain their normal logical indices.
    slots = (0, 1, 10, *range(2, 10)) if map_icon else range(10)
    return dict(enumerate(slots, grade + 1))


def _hud_quads(trace, draws, grade, rule, *, map_icon=False):
    """Parse every whitelisted HUD draw into its exact projected quads."""
    require_hud(type(trace) is bytes and isinstance(draws, list)
             and type(grade) is int and grade >= 0, rule,
             "invalid HUD draw inventory")
    programs = {}
    quads = {}
    addresses = _hud_addresses(grade, map_icon)
    draw_number = -1
    for kind, args in records(trace):
        if kind == "program":
            programs[args[0]] = {name: slot for slot, name in args[2]}
        elif kind == "draw":
            draw_number += 1
            if draw_number not in addresses:
                continue
            require_hud(draw_number < len(draws), rule, "incomplete HUD draw inventory")
            slot = addresses[draw_number]
            pid, vertices, arrays = args
            attrs = programs.get(pid)
            require_hud(attrs is not None, rule, "unknown HUD program")
            xy = rectangles(arrays.get(attrs.get(b"Position")), 3, (2, 2))
            triangles = draws[draw_number].get("triangles")
            require_hud(bool(xy) and vertices == 6 * len(xy)
                     and type(triangles) is int and triangles == 2 * len(xy),
                     rule, f"invalid HUD layer geometry: slot {slot}")
            require_hud(slot not in quads, rule, "duplicate HUD layer")
            quads[slot] = [tuple(rect) for rect in xy]
    require_hud(draw_number + 1 == len(draws) and set(quads) == set(addresses.values()), rule,
             "incomplete HUD layer whitelist")
    return quads


def check_base_geometry(quads, rule, *, question=False):
    """Verify the nine fixed HUD and counter slots before the health layer."""
    for slot, box in _FIXED_HUD.items():
        if question and slot == 1:
            box = (710, 48, 774, 112)
        require_hud(quads.get(slot) == [box], rule,
                 f"displaced HUD layer: slot {slot}")
    for slot in (3, 5, 7):
        rects = quads.get(slot)
        row_top = 92 + (slot - 3) * 12
        require_hud(len(rects) == 2 and all(
            66 <= left < right <= 118 and top == row_top and bottom == row_top + 30
            for left, top, right, bottom in rects), rule,
             f"unexpected counter geometry: slot {slot}")


def check_quads(quads, rule, *, map_icon=False, tinted=False, background=None):
    """Verify fixed layer boxes, counter rows and plain-heart grid bounds."""
    check_base_geometry(quads, rule, question=background and background.question)
    hearts = quads.get(9)
    if background:
        expected = ([(104, 16, 168, 80)] if background.hidden else
                    [(x, 32, x + 32, 64) for x in (168, 144, 120)])
        require_hud(hearts == expected and (not map_icon or quads.get(10) == [(768, 126, 800, 158)]),
                 rule, "unexpected background HUD")
        return
    if map_icon:
        require_hud(quads.get(10) == [(768, 126, 800, 158)], rule, "unexpected map-room HUD")
        if not tinted:
            require_hud(hearts == [(104, 16, 168, 80)], rule, "unexpected map-room HUD")
            return
        require_hud(type(hearts) is list and len(hearts) == 3, rule, "unexpected tinted health layer")
    require_hud(isinstance(hearts, list) and 1 <= len(hearts) <= _MAX_HEART_TILES
             and len(set(hearts)) == len(hearts), rule,
             "invalid health layer inventory")
    for left, top, right, bottom in hearts:
        require_hud((right - left, bottom - top) == (32, 32)
                 and left in _HEART_COLUMNS and top in _HEART_ROWS, rule,
                 "displaced health layer")


def _crop(frame_uid, region, slot=None, *, rule):
    try:
        return tuple(hud_crop_index(frame_uid, region, slot)["roi_px"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ReplayError(rule, "invalid HUD crop reference") from exc


def _target_rois(frame_uid, task, rule):
    """Resolve authoritative 480p-v1 crop boxes for one empty task group."""
    if task == _ACTIVE_TASK:
        return {
            "active_items_top_left": _crop(
                frame_uid, "active_items_top_left", rule=rule),
            "active_primary": _crop(
                frame_uid, "active_items_top_left", "active_primary", rule=rule),
            "active_secondary": _crop(
                frame_uid, "active_items_top_left", "active_secondary", rule=rule),
        }
    if task == _POCKET_TASK:
        result = {"pocket": _crop(frame_uid, "pocket", rule=rule)}
        for index in range(4):
            result[f"pocket_slot_{index}"] = _crop(
                frame_uid, "pocket", f"pocket_slot_{index}", rule=rule)
        return result
    if task == _TRINKET_TASK:
        return {
            "held_trinkets": _crop(frame_uid, "held_trinkets", rule=rule),
            "trinket_0": _crop(frame_uid, "held_trinkets", "trinket_0", rule=rule),
            "trinket_1": _crop(frame_uid, "held_trinkets", "trinket_1", rule=rule),
        }
    raise ReplayError(rule, "unknown empty HUD task")


def _allowed_slots(task, region_name):
    if task == _ACTIVE_TASK and region_name in (
            "active_items_top_left", "active_primary"):
        return _ACTIVE_OVERLAP
    return frozenset()


def overlaps(left, right):
    return (max(left[0], right[0]) < min(left[2], right[2])
            and max(left[1], right[1]) < min(left[3], right[3]))


def _check_rect_crops(quads, rois, task, rule):
    """Reject any whitelisted HUD layer outside the measured crop overlaps."""
    for name, roi in rois.items():
        allowed = _allowed_slots(task, name)
        for slot, rects in quads.items():
            if slot in allowed:
                continue
            require_hud(not any(overlaps(rect, roi) for rect in rects), rule,
                     f"unexpected HUD layer {slot} in {name} crop")


_HEART_MASKS = (
    "5fcf723613df1f246174e72544061031b4498ab316edc242deb4838e87158bae",
    "7eb39558c85337565e361e34bcbbc0f4ee95f2ac944f4f227a1a09a766d6b058",
    "017f2674f7badb6816a02c8543e5d4a5944066c23f6ba67ee2cb6769b4fe8600",
)
_TINTED_ICONS = {
    "424121cf4900714904083e49380d8572191e9f8182087194d59fe2e3295f880e",
    "38786c164b7ae54eb44360fc4b7c5229c600153a6b26c7358f2f474f860ac083",
}
_HIDDEN_MASK = "b596169efe85076c47a55571d9c10ddff9f5fea777264927c0ac2dc01e286a1c"
_HIDDEN_ICON = "c7caea7b801abca3d1df783b809d5a616c499e55f75c47d918c78272144ab222"
_QUESTION_MASK = "4458d2e0959e7a141bc1de7f71593c996608b7e22e0d3196f4a7d52623956120"
_QUESTION_ICON = "8e4aafb36370d04ea1310e892cd97a32f67d2ebcdc6bb75c5707be5789441c4d"
_ORDINARY_ICONS = {
    "728cadc2d6ad5adbdc02d30a6d488586e814b61c94685b074457e9cf76b79e93",
    "44fe7aa274f4b6aac869dcf9e0c2d02ee898a34ee8a0a9b575031de5dafdcf22",
}


def _background_mask(layout, slot, first, mask):
    if slot == 1:
        return digest(mask.tobytes()) == _QUESTION_MASK if layout.question else not mask.any()
    if slot == 9:
        return digest(mask.tobytes()) == (_HIDDEN_MASK if layout.hidden else _HEART_MASKS[first // 2])
    icons = {_HIDDEN_ICON} if layout.hidden else {_QUESTION_ICON} if layout.question else _ORDINARY_ICONS
    return digest(mask.tobytes()) in icons


def primitive_masks(replay, draws, grade, rule, *, map_icon=False, tinted=False, background=None):
    """Measure final-frame RGB contributions for every whitelisted HUD pair."""
    result = {}
    measured = []
    for number, slot in _hud_addresses(grade, map_icon).items():
        triangles = draws[number].get("triangles")
        require_hud(type(triangles) is int and triangles >= 2 and triangles % 2 == 0,
                 rule, f"unpaired HUD primitives: slot {slot}")
        entries = []
        for first in range(0, triangles, 2):
            key = primitive_id(number, first, 2)
            try:
                _native, mask = replay.ablate_primitives(key)
            except ReplayError:
                raise
            except (TypeError, ValueError) as exc:
                raise ReplayError(rule, "invalid HUD ablation result") from exc
            require_hud(type(mask) is np.ndarray and mask.dtype == np.bool_
                     and mask.shape == (HUD_HEIGHT, HUD_WIDTH), rule,
                     f"invalid HUD ablation mask: {key}")
            if background and background.hud_masks is not None:
                # A red-heart edge can blend to the same colour as the world.
                # Bind every quad to this stack's measured mask, in draw order.
                effect_mask((_native, mask), "background HUD")
                measured.append((key, digest(mask.tobytes())))
            elif background and slot in (1, 9, 10):
                require_hud(triangles == (6 if slot == 9 and not background.hidden else 2)
                         and np.array_equal(_native, mask) and _background_mask(background, slot, first, mask),
                         rule, "changed background HUD contribution")
            elif map_icon and tinted and slot in (9, 10):
                require_hud(triangles == (6 if slot == 9 else 2) and np.array_equal(_native, mask)
                         and digest(mask.tobytes()) in (
                              {_HEART_MASKS[first // 2]} if slot == 9 else _TINTED_ICONS),
                         rule, "changed tinted map HUD contribution")
            elif map_icon and slot in (9, 10):
                expected = _HIDDEN_MASK if slot == 9 else _HIDDEN_ICON
                require_hud(np.array_equal(_native, mask) and digest(mask.tobytes()) == expected,
                         rule, "changed map-room HUD contribution")
            entries.append((key, mask))
        result[slot] = entries
    if background and background.hud_masks is not None:
        require_hud(digest(canonical(measured)) == background.hud_masks,
                 rule, "changed background HUD contribution")
    return result


def check_mask_crops(masks, quads, rois, task, rule):
    """Prove every measured HUD contribution stays inside whitelisted context."""
    contributions = {}
    allowed_masks = {}
    for slot, entries in masks.items():
        allowed = np.zeros((HUD_HEIGHT, HUD_WIDTH), dtype=bool)
        for left, top, right, bottom in quads[slot]:
            allowed[top:bottom, left:right] = True
        for key, mask in entries:
            require_hud(not np.any(mask & ~allowed), rule,
                     f"HUD layer {slot} exceeds whitelisted geometry: {key}")
        allowed_masks[slot] = allowed
    for name, roi in rois.items():
        left, top, right, bottom = roi
        allowed_slots = _allowed_slots(task, name)
        counts = {}
        for slot, entries in masks.items():
            changed = sum(int(mask[top:bottom, left:right].sum())
                          for _key, mask in entries)
            if slot not in allowed_slots:
                require_hud(changed == 0, rule,
                         f"unexpected HUD contribution in {name} crop")
            elif changed:
                counts[slot] = changed
        contributions[name] = counts
    return contributions


def _hud_proof(evidence, uploads, task):
    """Validate context, complete HUD whitelist, actual crops and geometry."""
    tables = screen_calibration.load_all()
    rule = _RULES[task]
    check_context(evidence, rule)
    trace = replay_stream(evidence)
    snapshot = getattr(evidence, "snapshot", None)
    require_hud(type(snapshot) is dict, rule, "missing HUD snapshot")
    draws = snapshot.get("draws")
    require_hud(isinstance(draws, list), rule, "missing HUD draw inventory")
    obs = evidence.observation["offline_candidates"]
    floor = inspect_floor(trace, draws, obs)
    rois = _target_rois(evidence.row.get("frame_uid"), task, rule)
    try:
        materials = material_report(trace, draws, uploads, floor)
    except ReplayError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise ReplayError(rule, "invalid complete HUD layout") from exc
    return plain_proof(snapshot, trace, floor, materials, task, rule, rois, tables=tables)


def plain_proof(snapshot, trace, floor, materials, task, rule, rois, *, tables=None):
    """Check a full HUD suffix before inspecting empty slots or either Boss region."""
    if tables is None:
        tables = screen_calibration.load_all()
    draws = snapshot["draws"]
    try:
        tint = tinted_hud(snapshot, trace, floor, materials, tables=tables)
        background = (None if tint else background_hud(
            snapshot, trace, floor, materials, tables=tables))
        measured = tint or background
        map_icon = measured.map_icon if measured else map_room_hud(snapshot, trace, floor, materials)
        if measured:
            grade = measured.grade
        elif map_icon:
            grade = 18
        elif task != _TRINKET_TASK and trinket_stack(trace, draws):
            grade, _, _ = trinket_background(materials, floor, rois.values())
        else:
            grade, shadow, player = check_layout(materials, floor, snapshot=snapshot, trace=trace)
            check_geometry(trace, draws, grade, shadow, player)
    except ReplayError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise ReplayError(rule, "invalid complete HUD layout") from exc
    quads = _hud_quads(trace, draws, grade, rule, map_icon=map_icon)
    check_quads(quads, rule, map_icon=map_icon, tinted=tint is not None, background=background)
    _check_rect_crops(quads, rois, task, rule)
    return {"task": task, "rule": rule, "trace": trace, "draws": draws,
            "grade": grade, "quads": quads, "rois": rois, "tinted": tint is not None,
            "background": background}


def inspect_slots(evidence, replay, uploads, task):
    proof = _hud_proof(evidence, uploads, task)
    rule = proof["rule"]
    masks = primitive_masks(replay, proof["draws"], proof["grade"], rule,
                             map_icon=10 in proof["quads"], tinted=proof.get("tinted", False),
                             background=proof.get("background"))
    contributions = check_mask_crops(
        masks, proof["quads"], proof["rois"], task, rule)
    return {**proof, "contributions": contributions}


def slot_labels(task):
    """Build the schema-complete empty labels and per-leaf conclusions."""
    rule = _RULES[task]
    if task == _ACTIVE_TASK:
        return TaskLabels(
            {"hud": {"active_items": []}},
            {"/hud/active_items": LeafConclusion("VALUE", rule)})
    if task == _TRINKET_TASK:
        return TaskLabels(
            {"hud": {"held_items": {"trinkets": []}}},
            {"/hud/held_items/trinkets": LeafConclusion("VALUE", rule)})
    slots = []
    leaves = {}
    for index in range(4):
        slots.append({
            "slot": index,
            "present": False,
            "kind": None,
            "item_id": None,
            "card_id": None,
            "card_back": None,
            "rune_back": None,
            "pill": None,
            "charge_mode": None,
            "charge": None,
            "full": None,
            "overcharge": None,
            "extra_hud": None,
        })
        base = f"/hud/pocket/slots/{index}"
        leaves[base + "/slot"] = LeafConclusion("VALUE", rule)
        leaves[base + "/present"] = LeafConclusion("VALUE", rule)
        for key in ("kind", "item_id", "card_id", "card_back", "rune_back",
                    "pill", "charge", "full", "overcharge", "extra_hud"):
            leaves[base + "/" + key] = LeafConclusion(
                "NA", rule, "empty_pocket_slot")
        leaves[base + "/charge_mode"] = LeafConclusion(
            "NA", _CHARGE_MODE, "empty_pocket_slot")
    return TaskLabels({"hud": {"pocket": {"slots": slots}}}, leaves)


def _rule(task, uploads):
    rule_id = _RULES[task]

    def label(evidence, replay):
        inspect_slots(evidence, replay, uploads, task)
        return slot_labels(task)

    def validate(evidence, replay, result):
        inspect_slots(evidence, replay, uploads, task)
        expected = slot_labels(task)
        if type(result) is not TaskLabels:
            raise ReplayError(rule_id, f"{task} labels differ from empty HUD proof")
        try:
            same_labels = canonical(result.labels) == canonical(expected.labels)
        except (TypeError, ValueError) as exc:
            raise ReplayError(
                rule_id, f"{task} labels differ from empty HUD proof") from exc
        if not same_labels or result.leaves != expected.leaves:
            raise ReplayError(rule_id, f"{task} labels differ from empty HUD proof")
        return frozenset(expected.leaves)

    return TaskRule(lambda: lambda e, r: label(e, r), validate)


def empty_rules(game: Path, visual: dict) -> dict[str, TaskRule]:
    """Build the three measured-layout empty HUD task rules.

    Args:
        game: Verified local game extraction directory.  Kept as part of the
            common rule factory signature; these whitelist-only checks read
            no additional game files.
        visual: Verified visual inventory used to resolve uploaded texture
            paths in ``material_report``.

    Returns:
        Mapping ``{"TG-2B-ACTIVE", "TG-2C-POCKET", "TG-2D-TRINKET"}`` to
        independent ``TaskRule`` instances.  Each rule requires normal
        character-0 HUD context, the complete positive HUD whitelist from
        ``screen._layout``/``screen._geometry``, exact authorised crops and
        zero/accounted HUD attribution, then emits schema-complete empty
        labels (``active_items=[]``, fixed four absent pocket slots, and
        ``held_items.trinkets=[]``).

    Raises:
        ValueError: If ``game`` or the visual inventory is malformed.
    """
    game = require_type(game, Path, "invalid game directory")
    uploads = upload_index(visual)
    return {task: _rule(task, uploads)
            for task in (_ACTIVE_TASK, _POCKET_TASK, _TRINKET_TASK)}
