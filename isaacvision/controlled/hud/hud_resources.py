"""Join the independently observed resource glyphs, HUD icons and replay edits."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from isaacvision.dataset.replay import LeafConclusion, ReplayError, TaskLabels, TaskRule
from isaacvision.dataset.views import hud_crop_index, restore_crop

from ..capture.segment import resource_counts
from ..io import canonical
from ..replay.atlas_edits import RESOURCE_FRAMES
from ..replay.backend import primitive_id, replay_stream
from ..visual.assets import upload_index
from .hud_passive import passive_labels
from .hud_spells import spell_evidence, spell_resources
from .layers.counter_layers import counter_index, inspect_counters
from .layers.digits import inspect_digits, load_digits
from .layers.resource_icons import inspect_resources, resource_index

_COUNTER = "AL-HUD-08"
_ICON = "AL-HUD-05"
_PROGRAM = "AL-PRG-01"
_SLOTS = {"keys": "resources_key_icon", "bombs": "resources_bomb_icon"}
_CHARGE_ROWS = {18: ("soul_charges", 12), 36: ("blood_charges", 15)}


def _glyphs(replay, row, table, glyphs):
    """Require each visible white stroke to be attributable to that exact glyph."""
    rgb = np.frombuffer(replay.model_rgb, np.uint8).reshape(480, 854, 3)
    left, top, right, bottom = row["box_px"]
    cursor = left
    result = []
    first_offset = glyphs[row["text"][0]][4]
    for i, digit in enumerate(row["text"]):
        _, _, w, h, xoff, _, advance = glyphs[digit]
        x, y = cursor + 2 * (xoff - first_offset), top
        r, b = x + 2 * w, y + 2 * h
        template = table["single_templates"][int(digit)]
        if (not 0 <= left <= x < r <= right <= 854 or not 0 <= top < b <= bottom <= 480
                or template.shape != (b - y, r - x) or not template.any()):
            raise ReplayError(_COUNTER, "invalid projected digit template")
        key = primitive_id(row["draw"], row["first"] + i * 2, 2)
        _, mask = replay.ablate_primitives(key)
        local = mask[y:b, x:r]
        ink = (rgb[y:b, x:r] == 255).all(axis=2)
        if local.sum() != mask.sum() or not np.array_equal(ink & local, template):
            raise ReplayError(_COUNTER, "incomplete, displaced or overlapping digit contribution")
        result.append({"primitive": key, "box_px": [x, y, r, b], "changed_rgb": int(local.sum()),
                       "white_pixels": int(template.sum())})
        cursor += 2 * advance
    return result


def _counts(evidence, replay, counters, numbers, table, index):
    doc = evidence.observation
    character = doc["external_values"].get("player_character_id")
    hud = doc["offline_candidates"].get("hud")
    if (type(character) is not int or type(hud) is not dict or hud.get("character") != character):
        raise ReplayError(_COUNTER, "inconsistent character context")
    try:
        applicable = resource_counts(hud)
    except ValueError as exc:
        raise ReplayError(_COUNTER, "invalid resource observation") from exc
    direct = doc["direct_values"]
    # Pre-v8 snapshots have no public numeric readback. Keep their comparison
    # separate; the current controlled task requires the bound whitelist.
    version = evidence.environment.get("resource_counts")
    if ((version is None and direct != {}) or
            (version is not None and (version != "iv-hud-counts/1" or
                                      canonical(direct) != canonical(applicable)))):
        raise ReplayError(_COUNTER, "direct resource counts disagree with the bound whitelist")
    if counters["status"] != "candidate":
        raise ReplayError(_COUNTER, counters["reason"])
    fields = {name if name in ("coins", "keys", "bombs") else "character_specific." + name: value
              for name, value in applicable.items()}
    if (len(counters["rows"]) != len(fields)
            or {row["field"] for row in counters["rows"]} != fields.keys()
            or numbers.keys() != fields.keys() | {"bombs"}
            or (character == 25 and numbers["bombs"]["status"] != "not_applicable")):
        raise ReplayError(_COUNTER, "missing or extra resource rows")
    rows = []
    for row in counters["rows"]:
        field = row["field"]
        value, number = fields[field], numbers[field]
        length = 1 if field == "character_specific.poop_mana" else 2
        if (number["status"] != "matched" or number["value"] != value or row["value"] != value
                or len(row["text"]) != length or row["text"] != str(value).zfill(length)
                or row["count"] != length * 2):
            raise ReplayError(_COUNTER, f"glyphs, final image and observation disagree for {field}")
        rows.append({**row, "glyphs": _glyphs(replay, row, table, index["glyphs"])})
    return {"status": "candidate", "rule": _COUNTER, "direct_bound": version is not None,
            "reason": "visible_digits_match", "rows": rows}


def counter_evidence(evidence, replay, trace, uploads, numbers, table, index):
    """Check all applicable counter rows without using sprite identities as answers.

    Characters 18 and 36 require the fourth compact row
    (``soul_charges``/``blood_charges``) and a bound whitelist readback.
    """
    character = evidence.observation["external_values"].get("player_character_id")
    counters = inspect_counters(index, trace, evidence.snapshot["draws"], uploads, character)
    try:
        return _counts(evidence, replay, counters, numbers, table, index)
    except ReplayError as exc:
        if exc.rule_id != _COUNTER:
            raise
        return {"status": "unresolved", "rule": _COUNTER, "reason": exc.detail,
                "direct_bound": False, "rows": []}


def _visible_tile(evidence, replay, tile, inventory):
    row = tile["row"]
    key = primitive_id(tile["draw"], tile["first"], 2)
    _, mask = replay.ablate_primitives(key)
    x, y, r, b = tile["box"]
    changed = int(mask.sum())
    if not changed or mask[y:b, x:r].sum() != changed:
        raise ReplayError(_ICON, "missing or displaced resource contribution")
    result = {**tile, "primitive": key, "changed_rgb": changed}
    if row not in _SLOTS:
        return result
    choices = {f"resource-{n}" for n in RESOURCE_FRAMES[row]}
    if inventory.get(key) != choices:
        raise ReplayError(_ICON, "incomplete resource comparison inventory")
    slot = _SLOTS[row]
    crop = hud_crop_index(evidence.row["frame_uid"], "resources", slot)
    x, y, r, b = crop["roi_px"]
    visible = int(mask[y:b, x:r].sum())
    if not visible:
        raise ReplayError(_ICON, "resource did not reach its model input")
    matches = replay.matching_candidates(
        key, slot, lambda rgb: restore_crop(rgb, crop, expected=crop))
    if matches != (f"resource-{tile['frame']}",):
        raise ReplayError(_ICON, "resource alternatives conflict on the actual input")
    return {**result, "in_crop_rgb": visible, "matches": list(matches), "crop": crop,
            "tested": len(choices)}


def icon_evidence(evidence, replay, trace, uploads, index):
    """Measure required icon rows, including the fourth row for 18/36.

    Character 25 replaces the second row with ``poop_mana``; characters 18
    and 36 add the fourth ``soul_charges``/``blood_charges`` row.
    """
    character = evidence.observation["external_values"].get("player_character_id")
    result = inspect_resources(index, trace, evidence.snapshot["draws"], uploads,
                               character, replay.model_rgb)
    if result["status"] != "candidate":
        return result
    inventory = {p.id: set(p.replacements) for group in replay.inventory for p in group.primitives}
    try:
        tiles = [_visible_tile(evidence, replay, tile, inventory) for tile in result["tiles"]]
    except ReplayError as exc:
        if exc.rule_id != _ICON:
            raise
        return {"status": "unresolved", "reason": exc.detail, "tiles": [], "values": {}}
    return {**result, "tiles": tiles}


def _plain_labels(character, counters, icons, *, passive=None):
    # Character 25 also needs all six spell slots. A partial resource object
    # must never be accepted, even when the counters themselves are legible.
    if (type(character) is not int or character not in (0, 18, 21, 36)
            or (character == 21) != (passive is not None)):
        raise ReplayError(_ICON, "unsupported character-specific resource layout")
    if counters["status"] != "candidate" or not counters["direct_bound"]:
        raise ReplayError(_COUNTER, "missing bound counter proof: " + counters["reason"])
    if icons["status"] != "candidate":
        raise ReplayError(_ICON, icons["reason"])
    rows, tiles = counters["rows"], icons["tiles"]
    names = ["coins", "bombs", "keys"]
    field, special_frame = _CHARGE_ROWS.get(character, (None, None))
    fields = names + (["character_specific." + field] if field else [])
    tile_names = names + ([field] if field else [])
    if ([r["field"] for r in rows] != fields or [t["row"] for t in tiles] != tile_names
            or any(r["draw"] != t["draw"] + 1 for r, t in zip(rows, tiles, strict=True))
            or any(t["draw"] != tiles[0]["draw"] + 2 * i for i, t in enumerate(tiles))):
        raise ReplayError(_ICON, "unexpected icon and glyph ordering")
    counts = {r["field"]: r["value"] for r in rows}
    bomb, key = tiles[1]["frame"], tiles[2]["frame"]
    # FUN_00904610 selects a single rendered frame. Both hidden gold states
    # reach the same frame 14, including on the locked, cropped input.
    flags = {"golden_key": key == 3, "golden_bomb": None if bomb == 14 else bomb == 6,
             "giga_bomb": bomb == 14}
    if (tiles[0]["frame"] != 0 or (field and tiles[3]["frame"] != special_frame)
            or any(type(t["frame"]) is not int for t in tiles)
            or any(type(v) is not int or not 0 <= v <= 99 for v in counts.values())
            or bomb not in RESOURCE_FRAMES["bombs"]
            or key not in RESOURCE_FRAMES["keys"]
            or canonical(icons["values"]) != canonical(flags)
            or (flags["giga_bomb"] and not counts["bombs"])):
        raise ReplayError(_ICON, "conflicting resource branches")
    special = {"kind": field, field: counts.pop(fields[-1])} if field else None
    grid = passive.labels["hud"]["passive_items"] if passive is not None else None
    labels = {"hud": {"resources": {**counts, **flags, "character_specific": special},
                      "passive_items": grid}}
    base = "/hud/resources/"
    leaves = {base + name: LeafConclusion("VALUE", _COUNTER) for name in names}
    leaves.update({base + name: LeafConclusion("VALUE", _ICON) for name in flags})
    if flags["giga_bomb"]:
        leaves[base + "golden_bomb"] = LeafConclusion(
            "UNK", _ICON, "giga_icon_covers_golden_bomb")
    if special:
        leaves[base + "character_specific/kind"] = LeafConclusion("VALUE", _PROGRAM)
        leaves[base + "character_specific/" + field] = LeafConclusion("VALUE", _COUNTER)
    else:
        leaves[base + "character_specific"] = LeafConclusion("NA", _ICON, "no_character_counter")
    if passive is None:
        leaves["/hud/passive_items"] = LeafConclusion("NA", _ICON, "no_passive_grid")
    else:
        leaves.update(passive.leaves)
    return TaskLabels(labels, leaves)


def resource_rule(game: Path, visual: dict, *, icon_pool=None, spells=None) -> TaskRule:
    """Build the Isaac TG-2E resource rule; gate it on TG-1 first.

    Supports the basic HUD, fourth-row charges for 18 and 36, and the verified
    character-21 grid and character-25 spell stack with their comparison pools.
    """
    uploads, table = upload_index(visual), load_digits(game)
    counters, icons = counter_index(game, visual), resource_index(game, visual)

    def label(evidence, replay):
        trace = replay_stream(evidence)
        doc = evidence.observation
        numbers = inspect_digits(table, replay.model_rgb, doc["offline_candidates"])
        character = doc["external_values"].get("player_character_id")
        counts = counter_evidence(evidence, replay, trace, uploads, numbers, table, counters)
        tiles = icon_evidence(evidence, replay, trace, uploads, icons)
        if character == 25:
            return spell_resources(counts, tiles, spell_evidence(evidence, replay, trace, spells))
        passive = None
        if character == 21:
            passive = passive_labels(evidence, replay, trace, icon_pool)
        return _plain_labels(character, counts, tiles, passive=passive)

    def validate(evidence, replay, result):
        expected = label(evidence, replay)
        if (type(result) is not TaskLabels or canonical(result.labels) != canonical(expected.labels)
                or result.leaves != expected.leaves):
            raise ReplayError(_ICON, "resource labels differ from same-frame proofs")
        return frozenset(expected.leaves)

    return TaskRule(lambda: lambda e, r: label(e, r), validate)
