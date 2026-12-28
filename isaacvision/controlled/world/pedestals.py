"""Resolve separated and partially occluded collectible displays and their D inputs."""

import re
from dataclasses import asdict, dataclass
from math import isfinite

import numpy as np

from isaacvision.dataset.index import crop_input_bytes
from isaacvision.dataset.replay import (
    LeafConclusion,
    ReplayError,
    TaskDeclined,
    TaskLabels,
)
from isaacvision.dataset.views import (
    WorldCropPolicy,
    frame_norm_box,
    tight_box,
    world_crop_index,
)

from ..io import canonical, digest
from ..replay.backend import primitive_id
from ..replay.draw_templates import draw_signatures
from ..visual.animation_layers import inspect_layers
from ..visual.icon_layers import item_candidates, pickup_edits
from . import pedestal_geometry

ICON_POLICY = WorldCropPolicy("pedestal-probe-v1", (8,) * 4, (128, 128))
TASK = "TG-7B-PICKUP-CHEST-PEDESTAL"
_RULE = "AL-OBJ-03"
_ENUM = "AL-ENU-01"
_SPRITE = "gfx/005.100_Collectible.anm2"
_DEFAULT = "gfx/items/collectibles/collectibles_001_thesadonion.png"
_ALTAR = "gfx/items/levelitem_001_itemaltar.png"
BOXES = ((250, 103, 304, 199), (483, 111, 537, 199))
OCCLUDED = ((344, 88, 396, 184), (370, 113, 424, 201))


@dataclass(frozen=True)
class _Displays:
    # Left to right; in each display the small ellipse belongs to Alternates.
    # Poofs and displays can move apart. Check their projections independently.
    ranges: dict
    centers: tuple
    parts: tuple
    boxes: tuple
    shared_pixels: int

    @property
    def addresses(self):
        return tuple(primitive_id(*self.ranges[2 + i][1]) for i in range(len(self.parts)))


# Bind the entire measured layer sequence, including all independent Poofs.
# Identities must still be established by replacing each icon in the real crop.
_STACKS = {
    "896bfcf651ea20f8ebf277fc8df7aa0e29cf1bebf262227f9df9e770f0a2063f": _Displays(
        {2: ((13, 0, 4), (14, 0, 2)), 3: ((11, 0, 4), (12, 0, 2)),
         4: ((15, 2, 2),), 5: ((15, 0, 2),)},
        (((139, 87.5), (139, 87.5)), ((255.5, 87.5), (255.5, 87.5))),
        (((250, 153, 304, 199), (266, 161, 288, 167), None, (234, 57, 310, 89)),
         ((483, 153, 537, 199), (499, 161, 521, 167), None, (467, 57, 543, 89))),
        (), 0),
    "8994eb549464845c0731fcbaebad62c4666c7990114aa432cef9bd15f2056188": _Displays(
        {2: ((11, 0, 4), (12, 0, 2)), 3: ((13, 0, 4), (14, 0, 2)),
         4: ((15, 0, 2),), 5: ((15, 2, 2),)},
        (((186, 80), (187.5, 81)), ((199, 88.5), (197.5, 87.5))),
        (((344, 138, 396, 184), (360, 146, 382, 152), (356, 88, 386, 135), (331, 44, 405, 76)),
         ((370, 155, 424, 201), (386, 163, 408, 169), (384, 113, 414, 144), (351, 57, 427, 89))),
        OCCLUDED, 70),
    "024d705f58e305409530bdf0ce822b2f37836b43d924f206d494c3c04f3fd5cc": _Displays(
        {2: ((14, 0, 4), (15, 0, 2)), 3: ((12, 0, 4), (13, 0, 2)),
         4: ((10, 0, 4), (11, 0, 2)), 5: ((16, 4, 2),), 6: ((16, 2, 2),), 7: ((16, 0, 2),)},
        (((126, 94), (126, 94)), ((197.5, 94), (197.5, 94)), ((269, 94), (269, 94))),
        (((224, 166, 278, 212), (240, 174, 262, 180), None, (210, 72, 284, 102)),
         ((367, 166, 421, 212), (383, 174, 405, 180), None, (351, 70, 427, 102)),
         ((510, 166, 564, 212), (526, 174, 548, 180), None, (494, 72, 570, 102))),
        (), 0),
}


def _require(ok, message, rule=_ENUM):
    if not ok:
        raise ReplayError(rule, message)


def measured_stack(trace, draws):
    """Bind the complete projected layers for a measured pair or triple."""
    try:
        _require(len(draws) in (30, 34), "unverified collectible display stack")
        fronts = (11, 13, 15) if len(draws) == 34 else (12, 14)
        signatures = draw_signatures(trace, draws, variable_uploads=tuple((n, 0) for n in fronts))
        layout = _STACKS.get(digest(canonical(signatures)))
        if layout is None and len(draws) == 30:
            # Do not generalize the partially occluded pair: the two icon
            # payloads also participate in the overlap proof for this stack.
            layout = _STACKS.get(digest(canonical(draw_signatures(trace, draws))))
        _require(layout is not None, "unverified collectible display stack")
    except ReplayError:
        raise
    except ValueError as exc:
        raise ReplayError(_ENUM, "invalid collectible display stream") from exc
    return layout


def _binding(lookup, entity, sheet):
    """Bind only the Idle front replacement; verify the original overlay unmodified."""
    def resolve(sprite, animation, frame):
        result = lookup(sprite, animation, frame)
        if (sprite, animation, frame) != (_SPRITE, "Idle", 4):
            return result
        if (result.get("status") != "candidate"
                or result.get("layers") != [{"sheet": _DEFAULT, "crop": [0, 0, 32, 32]}]):
            return {"status": "unresolved", "reason": "unexpected_front_template", "layers": []}
        return {**result, "layers": [{"sheet": sheet, "crop": [0, 0, 32, 32]}]}

    _require((entity.get("sprite"), entity.get("animation"), entity.get("animation_frame"),
              entity.get("overlay_animation"), entity.get("overlay_frame")) ==
             (_SPRITE, "Idle", 4, "Alternates", 0), "unverified collectible tracks")
    overlay = lookup(_SPRITE, "Alternates", 0)
    _require(overlay.get("status") == "candidate" and overlay.get("layers") == [
        {"sheet": _ALTAR, "crop": [0, 0, 32, 32]}, {"sheet": _ALTAR, "crop": [32, 0, 64, 32]}],
        "unverified altar or small shadow template")
    return resolve


def _contribution(masks, box):
    native, mask = masks
    _require(np.array_equal(native, mask) and tight_box(mask) == box,
             "empty or displaced collectible display layer", "AL-RPL-03")
    return mask


def _joint(replay, layout, addresses, bodies):
    """Resolve shared altar pixels without extending either visible box."""
    def remove(ids):
        native, mask = replay.ablate_primitives(*ids)
        _require(np.array_equal(native, mask), "joint display grids differ", "AL-RPL-03")
        return mask

    count = len(layout.parts)
    ids = tuple(p for group in addresses for p in group)
    native, joint = replay.ablate(*(f"entity-{2 + i}" for i in range(count)))
    _require(np.array_equal(native, joint) and np.array_equal(joint, remove(ids)),
             "joint display and source masks disagree", "AL-RPL-02")
    union = np.logical_or.reduce(bodies)
    shared = joint & ~union
    _require(sum(mask.sum() for mask in bodies) == union.sum() and not (union & ~joint).any()
             and shared.sum() == layout.shared_pixels, "unverified display interaction")
    if shared.any():
        # Remove the two altar quads (including the small shadow) of each
        # display. Every joint-only pixel must be explained by these layers.
        a, b = addresses[0][:2], addresses[1][:2]
        extra = remove(a + b) & ~(remove(a) | remove(b))
        _require(np.array_equal(extra, shared) and all(
            tight_box(mask | shared) == box for mask, box in zip(bodies, layout.boxes, strict=True)),
            "ambiguous equal-color display boundary")
    sources = range(2 + count, 2 + 2 * count)
    native, effects = replay.ablate(*(f"entity-{i}" for i in sources))
    poofs = tuple(primitive_id(*layout.ranges[i][0]) for i in sources)
    _require(np.array_equal(native, effects) and np.array_equal(effects, remove(poofs)),
             "joint Poof and source masks disagree", "AL-RPL-02")
    _require(not (joint & effects).any()
             and np.array_equal(joint | effects, remove(ids + poofs)),
             "unresolved transient effect over display")


def measure_displays(evidence, replay, trace, lookup, uploads, icons, layout):
    """Measure the displays after checking the complete stack and source partition.

    The caller checks the player and Poof animation layers independently. Only
    the recorded front upload can replace the default ANM2 placeholder here.
    No entity subtype, command, or filename supplies the collectible answer.
    """
    try:
        keys = tuple(sorted(item_candidates(icons)))
    except ValueError as exc:
        raise ReplayError(_ENUM, "missing complete collectible comparison pool") from exc
    obs, snap = evidence.observation["offline_candidates"], evidence.snapshot
    entities = {e["source"]: e for e in obs["entities"]}
    draws, groups = snap["draws"], snap["draw_groups"]
    edits = pickup_edits(trace, draws, groups, obs, icons)
    count = len(layout.parts)
    fronts = {layout.ranges[i + 2][1][0] for i in range(count)}
    _require(edits.keys() == fronts, "extra or unisolated collectible icon")
    inventory = {p.id: p.replacements for g in replay.inventory for p in g.primitives}
    by_digest = {digest(icons[key]): icons[key] for key in keys}
    addresses, bodies = [], []
    for i, boxes in enumerate(layout.parts):
        source, effect = 2 + i, 2 + count + i
        actor, puff = entities[source], entities[effect]
        _require((actor.get("type"), actor.get("variant")) == (5, 100)
                 and (puff.get("type"), puff.get("variant"), puff.get("subtype"),
                      puff.get("sprite"), puff.get("animation"), puff.get("animation_frame"),
                      puff.get("overlay_animation"), puff.get("overlay_frame")) ==
                 (1000, 15, 0, "gfx/1000.015_Poof01.anm2", "Poof", 24, "", -1),
                 "unverified collectible or transient effect")
        for entity, (x, y) in zip((actor, puff), layout.centers[i], strict=True):
            _require(entity.get("visible") is True and all(
                type(entity.get(k)) in (int, float) and isfinite(entity[k]) and abs(entity[k]-v) < .001
                 for k, v in (("screen_x", x), ("screen_y", y))),
                "display disagrees with its marked source")
        altar, icon = layout.ranges[source]
        n = icon[0]
        tex = draws[n]["samplers"]["0"]
        paths = uploads.get((32, 32, tex["rgba_sha256"]), ())
        _require(edits[n] == {"draws": (n,), "keys": keys} and len(paths) == 1
                 and paths[0].startswith("gfx/items/collectibles/"), "unbound display upload")
        resolved = inspect_layers(_binding(lookup, actor, paths[0]), trace, draws,
                                  [g for g in groups if g["source"] == source], obs, uploads)
        group = f"entity-{source}"
        _require(resolved.get(group, {}).get("status") == "candidate", "unresolved display layer")
        ids = (primitive_id(altar[0], 0, 2), primitive_id(altar[0], 2, 2), primitive_id(*icon))
        effect_id = primitive_id(*layout.ranges[effect][0])
        _require(inventory.get(ids[2]) == keys
                 and all(inventory.get(p) == () for p in (*ids[:2], effect_id)),
                 "ambiguous or incomplete display edit inventory")
        altar_layer, ellipse = (_contribution(replay.ablate_primitives(p), b)
                                for p, b in zip(ids[:2], boxes[:2], strict=True))
        front = replay.ablate_primitives(ids[2])
        if layout.boxes:
            icon_layer = _contribution(front, boxes[2])
            expected_box = layout.boxes[i]
        else:
            pixels = by_digest.get(tex["rgba_sha256"])
            _require(pixels is not None, "unverified display texture")
            expected_box = pedestal_geometry.check_projection(i, pixels, *front, triple=count == 3)
            icon_layer = front[1]
        poof = _contribution(replay.ablate_primitives(effect_id), boxes[-1])
        _require(np.array_equal(poof, _contribution(replay.ablate(f"entity-{effect}"), boxes[-1])),
                 "effect primitive and source masks disagree", "AL-RPL-02")
        body = _contribution(replay.ablate_primitives(*ids), expected_box)
        _require(np.array_equal(body, _contribution(replay.ablate(group), expected_box)),
                 "display primitive and source masks disagree", "AL-RPL-02")
        _require(not (body & poof).any() and np.array_equal(body, altar_layer | ellipse | icon_layer),
                 "unverified display overlap")
        addresses.append(ids)
        bodies.append(body)
    _joint(replay, layout, addresses, bodies)
    return tuple(ids[2] for ids in addresses), [tight_box(mask) for mask in bodies]


def _crop(uid, i, box):
    return world_crop_index(uid, f"pedestal-{i}", "pedestal_item", box, ICON_POLICY)


def _labels(items, boxes):
    values = {"pickups": [], "chests": [], "pedestal_items": []}
    leaves = {f"/scene_objects/{k}": LeafConclusion("VALUE", "AL-OBJ-02") for k in ("pickups", "chests")}
    for i, (number, box) in enumerate(zip(items, boxes, strict=True)):
        projected = asdict(frame_norm_box(box, 854, 480))
        values["pedestal_items"].append(
            {"box": projected, "item_id": number, "pickup": None, "price": None})
        prefix = f"/scene_objects/pedestal_items/{i}/"
        leaves[prefix + "item_id"] = LeafConclusion("VALUE", _RULE)
        leaves[prefix + "pickup"] = LeafConclusion("NA", _RULE, "collectible_display")
        leaves[prefix + "price"] = LeafConclusion("NA", _RULE, "no_displayed_price")
        for edge in projected:
            leaves[prefix + "box/" + edge] = LeafConclusion("VALUE", _RULE)
    return TaskLabels({"scene_objects": values}, leaves)


def pedestal_labels(uid, replay, addresses, boxes=BOXES):
    """Compare the entire fixed expert input for each visible item independently."""
    _require(any(addresses == layout.addresses and len(boxes) == len(layout.parts) and (
        boxes == layout.boxes if layout.boxes else pedestal_geometry.supported(boxes)) for layout in _STACKS.values()),
             "missing measured display addresses", _RULE)
    items = []
    for i, key in enumerate(addresses):
        crop = _crop(uid, i, boxes[i])
        matches = replay.matching_candidates(
            key, crop["subject"], lambda rgb, crop=crop: crop_input_bytes(rgb, crop, expected=crop))
        _require(matches and all(type(key) is str and re.fullmatch(r"item-[1-9][0-9]{0,2}", key)
                                 for key in matches) and len(set(matches)) == len(matches),
                 "invalid display comparison result", _RULE)
        if len(matches) != 1:
            raise TaskDeclined(_RULE, "unverified or ambiguous display identity")
        item = int(matches[0][5:])
        _require(item == i + 1 if boxes == OCCLUDED else
                 pedestal_geometry.expected_box(i, item, triple=len(boxes) == 3) == boxes[i],
                 "identity conflicts with the measured display", _RULE)
        items.append(item)
    return _labels(items, boxes)


def pedestal_crops(uid, world, objects):
    """Require accepted, matching B and 7B targets and every sibling leaf."""
    values = objects.labels.get("scene_objects", {}).get("pedestal_items")
    _require(type(values) is list and len(values) in (2, 3) and all(type(v) is dict for v in values),
             "incomplete display set", "AL-LBL-01")
    items = tuple(v.get("item_id") for v in values)
    separated = tuple(pedestal_geometry.expected_box(i, n, triple=len(items) == 3) for i, n in enumerate(items))
    _require(all(separated), "unresolved display identity", "AL-LBL-01")
    for measured in ((separated, OCCLUDED) if items == (1, 2) else (separated,)):
        expected = _labels(items, measured)
        boxes = [{"box": row["box"]} for row in expected.labels["scene_objects"]["pedestal_items"]]
        if (canonical(world.labels["world"]["pedestal_item"]) == canonical(boxes)
                and canonical(asdict(objects)) == canonical(asdict(expected))):
            return [_crop(uid, i, box) for i, box in enumerate(measured)]
    raise ReplayError("AL-LBL-01", "inconsistent detector and display labels")
