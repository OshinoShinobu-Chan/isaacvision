"""Single-presentation checks for the measured empty and two-item pocket layouts."""

from dataclasses import asdict
from io import BytesIO

import numpy as np
from PIL import Image

from isaacvision.dataset.replay import LeafConclusion, ReplayError, TaskLabels, TaskRule
from isaacvision.dataset.views import hud_crop_index, restore_crop

from ..io import canonical, digest, read
from ..replay.backend import primitive_id, replay_stream
from ..replay.draw_templates import draw_signatures
from ..visual import screen
from ..visual.icon_layers import item_candidates
from . import hud_empty
from .layers.pocket_edits import locked_sheets, pocket_choices
from .layers.pocket_layers import inspect_pocket

_RULE = "AL-HUD-03"
_TASK = "TG-2C-POCKET"
_FRONTS = "gfx/ui/ui_cardfronts.png"
_SMALL = "gfx/ui/ui_cardspills.png"
# FUN_008fe8e0:144–245,303–306 draws rear HUDSmall slots first, then the
# selected large face. The small magic-card image is shared by 42,52,53,54.
_EMPRESS = (0, 72, 16, 96)
_MAGIC = (96, 0, 112, 16)
# DLC3 pocketitems.xml id 85 pickup 22 and id 26 pickup 2 map through
# entities2.xml variant 300 subtypes 22/2 to the soul-stone HUD face and the
# shared suit-card back (playing_card; all pickup-2 card IDs keep card_id null).
_SOUL_STONE = (384, 0, 416, 32)
_PLAYING_CARD = (64, 112, 80, 128)
_BLUE = {(0, 0, 32, 32): False, (128, 128, 160, 160): True}
_GOLD = {(112, 176, 128, 192): False, (80, 176, 96, 192): True}


def _require(ok, reason):
    if not ok:
        raise ReplayError(_RULE, reason)


def _labels(front, back):
    """Apply the protocol to verified appearance keys, never inventory IDs."""
    result = hud_empty.slot_labels(_TASK)
    if front is None and back is None:
        return result
    if front == _EMPRESS and back == _MAGIC:
        contents = ({"kind": "card", "card_id": 4}, {"kind": "card", "card_back": "magic_card"})
    elif front == _SOUL_STONE and back == _PLAYING_CARD:
        contents = ({"kind": "soul_stone", "card_id": 85},
                    {"kind": "card", "card_back": "playing_card"})
    elif front in _BLUE and back in _GOLD:
        contents = ({"kind": "pill", "pill": {"color_id": 1, "giant": _BLUE[front]}},
                    {"kind": "pill", "pill": {"color_id": 14, "giant": _GOLD[back]}})
    else:
        raise ReplayError(_RULE, "unverified pocket appearance combination")
    for i, content in enumerate(contents):
        slot = result.labels["hud"]["pocket"]["slots"][i]
        slot.update(present=True, **content)
        prefix = f"/hud/pocket/slots/{i}/"
        for field, value in slot.items():
            pointer = prefix + field
            if value is None:
                rule = result.leaves[pointer].rule_id
                reason = ("rear_card_uses_back_category"
                          if field == "card_id" and content.get("card_back") is not None
                          else "not_applicable_to_" + content["kind"])
                result.leaves[pointer] = LeafConclusion("NA", rule, reason)
            elif field == "pill":
                del result.leaves[pointer]
                for name in value:
                    result.leaves[pointer + "/" + name] = LeafConclusion("VALUE", _RULE)
            else:
                result.leaves[pointer] = LeafConclusion("VALUE", _RULE)
    return result


def check_pocket_labels(result):
    """Require four complete slots including all inactive branches for A."""
    actual = canonical(asdict(result))
    pairs = [(None, None), (_EMPRESS, _MAGIC), (_SOUL_STONE, _PLAYING_CARD),
             *((a, b) for a in _BLUE for b in _GOLD)]
    _require(any(actual == canonical(asdict(_labels(*pair))) for pair in pairs),
             "incomplete or unsupported checked pocket slots")


def pocket_sheets(game, index):
    """Read the pinned atlas pixels once, verifying the padded upload bytes."""
    locked_sheets(index)
    sheets = {}
    for name in (_FRONTS, _SMALL):
        entry = index["sheets"][name]
        width, height, checksum = entry["upload_key"]
        data = read(game / "resources-dlc3" / name)
        with Image.open(BytesIO(data), formats=["PNG"]) as image:
            if list(image.size) != entry["texture"]["size"] or not (
                    image.width <= width <= 512 and image.height <= height <= 256):
                raise ValueError("unexpected pocket sheet dimensions")
            rgba = image.convert("RGBA").convert("RGBa")
        pixels = np.zeros((height, width, 4), dtype=np.uint8)
        pixels[:rgba.height, :rgba.width] = np.asarray(rgba)
        if digest(pixels.tobytes()) != checksum:
            raise ValueError("pocket texture differs from locked upload")
        sheets[name] = pixels
    return sheets


def _texels(sheet, crop):
    x, y, r, b = crop
    return sheet[y:b, x:r].repeat(2, axis=0).repeat(2, axis=1)


def different_size(rgb, front_sheet, sheets, index, icons):
    """Rule out the other measured front geometries before UV comparisons.

    A UV-only edit cannot change tile size. One differing *opaque* pixel
    inside the actual slot proves inequality in these unmodified HUD draws.
    Stay below the rear sprite, right of the text and left of the charge bar.
    A transparent alternative has no contribution; the original must have one.
    """
    def exclude(tile, x, y):
        left, top = max(x, 774), max(y, 428)
        right, bottom = min(x + tile.shape[1], 802), min(y + tile.shape[0], 474)
        part = tile[top-y:bottom-y, left-x:right-x]
        opaque = part[:, :, 3] == 255
        _require(not tile[:, :, 3].any() or np.any(
            opaque & (part[:, :, :3] != rgb[top:bottom, left:right]).any(axis=2)),
            "unresolved cross-size pocket alternative")

    for other, count, position in ((_SMALL, 62, (766, 412)), (_FRONTS, 69, (776, 420))):
        if other == front_sheet:
            continue
        crops = [k for k, v in index["sheets"][other]["crops"].items() if "pocket_slot_0" in v["slots"]]
        _require(len(crops) == count, "incomplete alternate pocket atlas")
        for crop in crops:
            exclude(_texels(sheets[other], map(int, crop.split(","))), *position)
    if front_sheet is None:  # Current image is the outlined active icon.
        return
    try:
        keys = item_candidates(icons)
    except ValueError as exc:
        raise ReplayError(_RULE, "missing alternate collectible inventory") from exc
    for key in sorted(keys):
        tile = np.frombuffer(icons[key], np.uint8).reshape(32, 32, 4)
        exclude(_texels(tile, (0, 0, 32, 32)), 750, 408)


def compare_tile(tile, replay, uid, index):
    """Compare all same-size replacements on the complete physical slot."""
    key = primitive_id(tile["draw"], tile["first"], 2)
    try:
        choices = pocket_choices(index, tile)
    except ValueError as exc:
        raise ReplayError(_RULE, "unverified pocket atlas or tile") from exc
    inventory = [p.replacements for group in replay.inventory for p in group.primitives if p.id == key]
    count = 69 if tile["sheet"] == _FRONTS else 62
    _require(len(inventory) == 1 and len(choices) == len(inventory[0]) == count
             and set(inventory[0]) == choices.keys(), "incomplete pocket atlas comparison inventory")
    crop = hud_crop_index(uid, "pocket", tile["slot"])
    matches = replay.matching_candidates(
        key, tile["slot"], lambda rgb: restore_crop(rgb, crop, expected=crop))
    _require(len(matches) == 1 and choices.get(matches[0]) == tile["crop"],
             "pocket replacement collision or mismatch")
    return {"tested": count, "matches": list(matches), "crop": choices[matches[0]]}


def _measure(evidence, replay, trace, tiles, pockets, sheets, icons):
    index, _ = pockets
    draws = evidence.snapshot["draws"]
    try:
        signature = digest(canonical(draw_signatures(trace, draws)))
    except ValueError as exc:
        raise ReplayError(_RULE, "invalid pocket draw structure") from exc
    if signature == screen.DUAL_CARD_LAYOUT:
        layout = ((28, 0, _SMALL), (29, 0, _FRONTS))
    elif signature in screen.DUAL_PILL_LAYOUTS:
        layout = ((28, 0, _SMALL), (28, 2, _SMALL))
    elif ((mixed := screen.mixed_hud(trace, draws)) is not None
          and len(draws) == 42 and "pocket_slot_0" not in mixed.active):
        layout = ((39, 0, _SMALL), (39, 2, _SMALL))
    else:
        raise ReplayError(_RULE, "unverified pocket HUD composition")
    # This complete draw signature includes the otherwise overlapping text
    # and the final copy. No other slot, bar or extra HUD draw may be present.
    _require(tuple((t["draw"], t["first"], t["sheet"]) for t in tiles) == layout
             and [t["slot"] for t in tiles] == ["pocket_slot_1", "pocket_slot_0"],
             "incomplete or displaced pocket stack")
    rgb = np.frombuffer(replay.model_rgb, np.uint8).reshape(480, 854, 3)
    different_size(rgb, tiles[1]["sheet"], sheets, index, icons)
    uid = evidence.row["frame_uid"]
    measured = []
    for tile in tiles:
        x, y, r, b = tile["box_px"]
        left, top, right, bottom = hud_crop_index(uid, "pocket", tile["slot"])["roi_px"]
        _, mask = replay.ablate_primitives(primitive_id(tile["draw"], tile["first"], 2))
        changes = int(mask.sum())
        texels = _texels(sheets[tile["sheet"]], tile["crop"])
        opaque = texels[:, :, 3] == 255
        _require(changes and changes == int(mask[top:bottom, left:right].sum())
                 and changes == int(mask[y:b, x:r].sum()) and opaque.shape == (b-y, r-x)
                 and (opaque & mask[y:b, x:r]).any()
                 and np.array_equal(rgb[y:b, x:r][opaque], texels[:, :, :3][opaque]),
                 "missing, covered or displaced pocket foreground")
        measured.append(tuple(compare_tile(tile, replay, uid, index)["crop"]))
    return _labels(measured[1], measured[0])


def pocket_rule(game, pockets, icons) -> TaskRule:
    """Build the four-slot check for the measured character-0 HUD layouts."""
    index, uploads = pockets
    sheets = pocket_sheets(game, index)

    def label(evidence, replay):
        hud_empty.check_context(evidence, _RULE)
        trace = replay_stream(evidence)
        result = inspect_pocket(index, trace, evidence.snapshot["draws"], uploads)
        if result["reason"] == "no_pocket_draws":
            hud_empty.inspect_slots(evidence, replay, uploads, _TASK)
            return _labels(None, None)
        _require(result["status"] == "candidate", result["reason"])
        return _measure(evidence, replay, trace, result["tiles"], pockets, sheets, icons)

    def validate(evidence, replay, result):
        expected = label(evidence, replay)
        _require(type(result) is TaskLabels and expected.leaves == result.leaves
                 and canonical(result.labels) == canonical(expected.labels),
                 "pocket labels disagree with same-frame evidence")
        return frozenset(expected.leaves)

    return TaskRule(lambda: lambda e, r: label(e, r), validate)
