"""Verify the six visible spell slots of the measured character-25 HUD."""

from dataclasses import asdict

import numpy as np

from isaacvision.dataset.index import model_input_key
from isaacvision.dataset.replay import LeafConclusion, ReplayError, TaskLabels
from isaacvision.dataset.views import hud_crop_index, restore_crop

from ..capture.graphics import records
from ..io import canonical, digest
from ..replay.backend import primitive_id
from ..replay.draw_templates import draw_signatures
from ..visual.screen import SPELL_LAYOUTS
from .layers.spell_layers import inspect_spells, locked_index

_ICON = "AL-HUD-05"
_COUNTER = "AL-HUD-08"
_MANA = "character_specific.poop_mana"
_REGION = "poop_spell_slots"
_CHOICES = frozenset(f"spell-{n}" for n in range(1, 17))
# FUN_00901210 selects the visible frame on the Front track, with the
# Back track of Idle reserved for the bracket. Only verified identities
# have a semantic label; the other atlas cells still compete in replay.
# In particular, spawning effect 195 does not establish the name of tile 8.
_NAMES = {1: "poop", 2: "corny", 3: "burning", 4: "stone", 5: "stinky",
          6: "black", 9: "fart", 10: "bomb"}
_MANA_VALUES = range(10)
_DRAWS = frozenset(grade + 11 for _, grade in SPELL_LAYOUTS.values())


def _require(ok, reason):
    if not ok:
        raise ReplayError(_ICON, reason)


def _crop(uid, slot):
    return hud_crop_index(uid, _REGION, f"poop_spell_slot_{slot}", player_character_id=25)


def _supports(tiles, sheet, background, final):
    """Predict the exact visible RGB difference of each overlapping layer.

    Independently composite the measured 2x premultiplied sprites over the
    joint ablation. This accounts for partial alpha, same-colour overlap and
    all rounding losses. Each prediction must also agree with Mesa when it
    removes just that pair of triangles.
    """
    left = min(t["box_px"][0] for t in tiles)
    top = min(t["box_px"][1] for t in tiles)
    right = max(t["box_px"][2] for t in tiles)
    bottom = max(t["box_px"][3] for t in tiles)
    _require(0 <= left < right <= 854 and 0 <= top < bottom <= 480,
             "invalid spell projection")
    base = np.frombuffer(background, np.uint8).reshape(480, 854, 3)
    sprites = []
    bright_seen = False
    for tile in tiles:
        x, y, r, b = tile["box_px"]
        l, t, u, v = tile["crop"]
        face = sheet[t:v, l:u].repeat(2, 0).repeat(2, 1).astype(np.uint32)
        _require(face.shape == (b-y, r-x, 4) and type(tile["bright"]) is bool
                 and (tile["bright"] or not bright_seen)
                 and np.isin(face[:, :, 3], (0, 128, 255)).all(),
                 "unsupported spell alpha or draw order")
        bright_seen = tile["bright"]
        # The controlled RGBA8 target rounds the tinted source to bytes
        # before adding the destination scaled by (1 - source alpha).
        src = face if bright_seen else (face + 5) // 10
        sprites.append((np.s_[y-top:b-top, x-left:r-left], src))

    def composite(skip=None):
        result = base[top:bottom, left:right].copy()
        for i, (region, src) in enumerate(sprites):
            if i != skip:
                dst = result[region]
                beneath = ((255 - src[:, :, 3:]) * dst + 127) // 255
                dst[:] = np.minimum(src[:, :, :3] + beneath, 255)
        return result

    expected = base.copy()
    expected[top:bottom, left:right] = full = composite()
    _require(expected.tobytes() == final, "spell tint or composition conflicts with final input")
    return [(full[region] != composite(i)[region]).any(axis=2)
            for i, (region, _) in enumerate(sprites)]


def _layer(tile, uid, replay, inventory, changed):
    """Check visible support, tint and identity in the true overlapping crop."""
    slot = tile["slot"]
    crop = _crop(uid, slot)
    _require(tile["box_px"] == crop["roi_px"], "displaced spell projection")
    key = primitive_id(tile["draw"], tile["first"], 2)
    front = tile["layer"] == "front"
    expected = _CHOICES if front else frozenset()
    _require(key in inventory and len(inventory[key]) == len(expected)
             and set(inventory[key]) == expected, "incomplete spell replacement inventory")
    native, mask = replay.ablate_primitives(key)
    x, y, r, b = crop["roi_px"]
    local = mask[y:b, x:r]
    _require(changed.any() and np.array_equal(native, mask)
             and np.array_equal(changed, local) and local.sum() == mask.sum(),
             "occluded or missing spell layer")
    result = {**tile, "in_crop_rgb": int(local.sum()), "primitive": key,
              "input_sha256": model_input_key(replay.model_rgb, "A", crop["route"], crop)}
    if not front:
        _require(slot == 0 and tile["layer"] == "bracket" and tile["frame"] == 0
                 and all(q.any() for half in np.split(local, 2) for q in np.split(half, 2, axis=1)),
                 "incomplete selection bracket")
        return result
    matches = replay.matching_candidates(
        key, f"poop_spell_slot_{slot}", lambda image: restore_crop(image, crop, expected=crop))
    _require(matches == (f"spell-{tile['frame']}",), "spell collision on actual input")
    return {**result, "tested": len(expected), "matches": list(matches)}


def spell_evidence(evidence, replay, trace, spells):
    """Check the pinned draw stack and measure each of its seven quads."""
    _require(spells is not None, "missing spell atlas")
    index, uploads = spells
    draws = evidence.snapshot["draws"]
    try:
        locked = locked_index(index)
        signature = digest(canonical(draw_signatures(trace, draws)))
    except ValueError as exc:
        raise ReplayError(_ICON, "invalid spell atlas or presentation") from exc
    _require(signature in SPELL_LAYOUTS, "unverified spell HUD composition")
    result = inspect_spells(index, trace, draws, uploads)
    _require(result["status"] == "candidate", result["reason"])
    tiles = result["tiles"]
    draw = SPELL_LAYOUTS[signature][1] + 11
    _require([(t["draw"], t["first"], t["slot"], t["layer"]) for t in tiles] == [
        (draw, i * 2, max(5 - i, 0), "bracket" if i == 5 else "front") for i in range(7)
    ], "unexpected spell draw order")
    texture = draws[draw]["samplers"]["0"]["texture"]
    pixels, = (args[-1] for kind, args in records(trace) if kind == "texture" and args[0] == texture)
    width, height, sha = locked["key"]
    _require(digest(pixels) == sha and len(pixels) == width * height * 4, "changed spell sheet")
    sheet = np.frombuffer(pixels, np.uint8).reshape(height, width, 4)
    inventory = {p.id: p.replacements for group in replay.inventory for p in group.primitives}
    base = replay.without_primitives_rgb(*(primitive_id(draw, t["first"], 2) for t in tiles))
    supports = _supports(tiles, sheet, base, replay.model_rgb)
    measured = [_layer(t, evidence.row["frame_uid"], replay, inventory, support)
                for t, support in zip(tiles, supports, strict=True)]
    return {**result, "tiles": measured}


def _labels(slots, mana, coins, keys, golden_key):
    resources = {
        "coins": coins, "keys": keys, "golden_key": golden_key,
        "bombs": None, "golden_bomb": None, "giga_bomb": None,
        "character_specific": {"kind": "poop", "poop_mana": mana, _REGION: slots},
    }
    prefix = "/hud/resources/"
    leaves = {prefix + name: LeafConclusion("VALUE", _COUNTER) for name in ("coins", "keys")}
    leaves[prefix + "golden_key"] = LeafConclusion("VALUE", _ICON)
    for name in ("bombs", "golden_bomb", "giga_bomb"):
        leaves[prefix + name] = LeafConclusion(
            "NA", _COUNTER if name == "bombs" else _ICON, "bomb_row_replaced_by_poop_mana")
    prefix += "character_specific/"
    leaves[prefix + "kind"] = LeafConclusion("VALUE", "AL-PRG-01")
    leaves[prefix + "poop_mana"] = LeafConclusion("VALUE", _COUNTER)
    leaves["/hud/passive_items"] = LeafConclusion("NA", _ICON, "no_passive_grid")
    for i in range(6):
        for key in ("slot", "spell", "active", "selected"):
            leaves[f"{prefix}{_REGION}/{i}/{key}"] = LeafConclusion("VALUE", _ICON)
    return TaskLabels({"hud": {"resources": resources, "passive_items": None}}, leaves)


def spell_resources(counters, icons, proof):
    """Join the verified spell stack to the visible numeric rows; never read a queue."""
    if counters["status"] != "candidate" or counters["direct_bound"] is not True:
        raise ReplayError(_COUNTER, "missing bound spell counter proof")
    _require(icons["status"] == proof["status"] == "candidate", "missing spell resource proof")
    rows, tiles = counters["rows"], icons["tiles"]
    _require(len(proof["tiles"]) == 7, "incomplete spell draw")
    draw = proof["tiles"][0].get("draw")
    _require(type(draw) is int and draw in _DRAWS and all(t.get("draw") == draw for t in proof["tiles"])
             and [(r["field"], r["draw"]) for r in rows] ==
             [("coins", draw-7), (_MANA, draw-5), ("keys", draw-3)]
             and [(t["row"], t["draw"], t["frame"]) for t in tiles] ==
             [("coins", draw-8, 0), ("poop_mana", draw-6, 16), ("keys", draw-4, 1)]
             and all(type(t["frame"]) is int for t in tiles)
             and canonical(icons["values"]) == canonical(
                 {"golden_key": False, "golden_bomb": None, "giga_bomb": None}),
             "conflicting spell resource rows")
    coins, mana, keys = (r["value"] for r in rows)
    if (any(type(v) is not int or v != 0 for v in (coins, keys))
            or type(mana) is not int or mana not in _MANA_VALUES):
        raise ReplayError(_COUNTER, "unverified spell counter combination")
    fronts = [t for t in proof["tiles"] if t["layer"] == "front"]
    brackets = [t for t in proof["tiles"] if t["layer"] == "bracket"]
    _require(len(brackets) == 1 and proof["tiles"][5] is brackets[0]
             and type(brackets[0]["slot"]) is int and brackets[0]["slot"] == 0
             and type(brackets[0]["frame"]) is int and brackets[0]["frame"] == 0
             and brackets[0]["bright"] is (mana > 0) and [t["slot"] for t in fronts] == [5, 4, 3, 2, 1, 0],
             "missing spell slot or selection")
    unverified = set()
    for tile in reversed(fronts):
        i = tile["slot"]
        _require(type(i) is int and type(tile["frame"]) is int and 1 <= tile["frame"] <= 11
                 and tile.get("tested") == len(_CHOICES) and tile.get("matches") == [f"spell-{tile['frame']}"]
                 and tile["bright"] is (i < mana),
                 "invalid spell evidence or conflicting active flag")
        if tile["frame"] not in _NAMES:
            unverified.add(tile["frame"])
    _require(not unverified, f"unverified spell semantics for atlas frames {sorted(unverified)}")
    slots = [{"slot": i, "spell": _NAMES[tile["frame"]], "active": tile["bright"],
              "selected": i == brackets[0]["slot"]} for i, tile in enumerate(reversed(fronts))]
    return _labels(slots, mana, coins, keys, icons["values"]["golden_key"])


def spell_crops(uid, parent):
    """Validate the entire checked character-25 branch before emitting any crop."""
    resources = parent.labels["hud"]["resources"]
    special = resources.get("character_specific") if type(resources) is dict else None
    if type(special) is not dict or special.get("kind") != "poop":
        return []
    slots = special.get(_REGION)
    mana = special.get("poop_mana")
    _require(type(slots) is list and len(slots) == 6 and type(mana) is int
             and mana in _MANA_VALUES, "incomplete spell parent")
    for i, slot in enumerate(slots):
        _require(type(slot) is dict and type(slot.get("slot")) is int and slot["slot"] == i
                 and slot.get("selected") is (i == 0) and slot.get("active") is (i < mana)
                 and slot.get("spell") in _NAMES.values()
                 and slot.keys() == {"slot", "spell", "active", "selected"},
                 "invalid checked spell slot")
    _require(canonical(asdict(parent)) == canonical(asdict(_labels(slots, mana, 0, 0, False))),
             "conflicting checked spell branch")
    return [_crop(uid, i) for i in range(6)]
