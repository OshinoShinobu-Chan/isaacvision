"""Prove one or two visible held trinkets on the measured HUD."""

import struct
from dataclasses import asdict

import numpy as np

from isaacvision.dataset.replay import LeafConclusion, ReplayError, TaskLabels, TaskRule
from isaacvision.dataset.views import hud_crop_index, restore_crop

from ..io import canonical, digest
from ..replay.backend import primitive_id, replay_stream
from ..visual import screen
from ..visual.icon_layers import (
    edit_quads,
    hud_addresses,
    item_candidates,
    trinket_candidates,
    trinket_phase,
)
from . import hud_empty
from .gold_colors import gold_matches

TASK = "TG-2D-TRINKET"
_RULE = "AL-HUD-04"
_SLOTS = (("held_trinkets", "trinket_0"), ("held_trinkets", "trinket_1"))
# Independent guard for the measured 854×480 templates below. Actual crop
# indices and all pixel slices come from the shared HUD layout.
_CROPS = ((86, 388, 160, 464), (38, 340, 112, 416))
# FUN_008f9cc0:539-579 and 008fe610:114-129. An ordinary replacement
# collectible is tinted. Gold ignores this tint and uses the gold program.
_CLAY = struct.unpack("<3f", struct.pack("<3I", 0x3f18ff66, 0x3eab1178, 0x3e9f056c))
_LUM = (0.212671, 0.715160, 0.072169)  # coloroffset.fs, ordinary ColorizeIn.a == 1
# Independent, opaque foreground templates in the final RGB input. The
# ordinary and golden samples for a given identity have identical alpha.
_MEASURED = {
    ("trinket-1", False): "d24825cb0fd20dece5042060a3311fe2f7c71ffcfa6570644f2ada0a8cca4c1e",
    ("trinket-1", True): "3326fb9b3e830fb74ba90c722e00d10bd6d2b9decc9b0a2d0db99d292d6369f2",
    ("trinket-55", False): "22f4e6f8cb33340d7907ee80c5f5585f41eaa383198ecb678a1d9a0402a4081d",
    ("trinket-55", True): "37ad3faee5ac369b30a564e5e95ac61e5e2ed2fbd3acea58da0083eb77b6452a",
    ("trinket-20-tile0", False): "eaee2182e077cc4bc7bddc45d871d6bc1991e0af1288059bb477eb297092eb5c",
    ("trinket-166", False): "1cf6b927f084f1e35f319672b39c93b56bcde3122297bd53b66f99ee5cc560bb",
    ("trinket-50", False): "35810d68b1706384d1e88bbb0cf9ad12492c9267925719ffede5998084ef32aa",
    ("trinket-142", False): "3f024b0031f01a1c876719d45030956dc38a33c8ac048440d4c3e130856a29eb",
    ("trinket-92", False): "df6f8a0a9a46dcc4254e0349d157653af6c8bf5e74cd88cba95736018c94ba56",
    ("trinket-139", True): "255b038ab6976d37fca1d46b341b5c9f9159c926aa320b9a7a0c2bc140c86bcb",
    ("trinket-138", False): "ffee6a153bfd01da1d40694d5b74e998996fbb44cf49ff76c3d4e21e379aca9e",
    ("trinket-94", True): "76960c6150ef5ee4e9c2c1968969e466c7ca288ec3527b2c0275900f934e11f2",
}


def _require(condition, reason):
    if not condition:
        raise ReplayError(_RULE, reason)


def _possible_glint(rgb, opaque):
    """Exclude a gold phase only using the defined part of coloroffset_gold.fs.

    For sin(t) <= .94, the clamped blue input is <= 1.2*(.94**20+.94/4)
    < .64, whose first cubic branch clamps to zero. Two opaque blue pixels
    separated by 16..112 diagonals on a 64 px projection have phases at
    least pi/4 apart on the circle, so one sine is <= cos(pi/8) < .94.
    """
    rows, columns = np.nonzero(opaque & (rgb[:, :, 2] > 0))
    # The extremes may be close across the phase wrap even when an
    # interior pair contradicts the glint. There are at most 127 diagonals.
    diagonals = np.unique(rows + columns)
    separation = diagonals[:, None] - diagonals
    return not ((separation >= 16) & (separation <= 112)).any()


def _shadow_mask(background, actual, support):
    """Derive the exact black-shadow contribution for a binary-alpha icon."""
    # The measured 0.3 alpha rounds to 76/255 on the locked RGBA8 target.
    darkened = ((background.astype(np.uint16) * 179 + 127) // 255).astype(np.uint8)
    _require(np.array_equal(darkened[support], actual[support]),
             "trinket shadow differs from the same-frame background")
    return support & (darkened != background).any(axis=2)


def _alternatives(icons, rgb, joint):
    """Conservatively retain each possible (image, gold) on this exact crop.

    These tests can only exclude candidates. A single contradictory input
    pixel suffices; survivors still need whole-input replay and an independent
    measured colour template. The two nearest-neighbour layers have identical
    2x projections, with the shadow shifted four physical pixels down/right.
    """
    survivors = set()
    for key, image in icons.items():
        texels = np.frombuffer(image, np.uint8).reshape(32, 32, 4)
        alpha = texels[:, :, 3]
        support = np.zeros((34, 34), bool)
        support[:32, :32] = alpha > 0
        support[2:, 2:] |= alpha > 0
        if (joint & ~support.repeat(2, 0).repeat(2, 1)).any():
            continue
        face = texels.repeat(2, 0).repeat(2, 1)
        opaque = (face[:, :, 3] == 255) & joint[:64, :64]
        actual, source = rgb[opaque], face[:, :, :3][opaque]
        if key.startswith("item-"):
            # Allow either rounding neighbour. This cannot turn a mismatch
            # into a positive: a remaining replacement blocks the parent.
            ordinary = not (np.abs(actual - (source @ _LUM)[:, None] * _CLAY) > 1).any()
        else:
            ordinary = np.array_equal(actual, source)
        if ordinary:
            survivors.add((key, False))
        # For the pinned gold shader, 1-t <= 1.25 for every phase. If
        # source blue <=120, blue before the cubic is <=1.25*(120/255+.2)
        # <.84. The blue cubic is nonpositive throughout [0,.84] and
        # clamps to zero. Only fully opaque texels make this exclusion.
        if not ((source[:, 2] <= 120) & (actual[:, 2] != 0)).any():
            survivors.add((key, True))
    return survivors


def _labels(key, gold, *back):
    entries, leaves = [], {}
    for slot, (name, golden) in enumerate(((key, gold), *back)):
        number = int(name.split("-")[1])
        values = {"slot": slot, "golden": golden, "trinket_id": number, "display_collectible_id": None}
        entries.append(values)
        prefix = f"/hud/held_items/trinkets/{slot}/"
        leaves.update({prefix + field: LeafConclusion("VALUE", _RULE) for field in values})
        reason = "no_visible_replacement" if number == 166 else "not_modeling_clay"
        leaves[prefix + "display_collectible_id"] = LeafConclusion("NA", _RULE, reason)
    return TaskLabels({"hud": {"held_items": {"trinkets": entries}}}, leaves)


# Ordered visible pairs independently matched on the two physical inputs.
_ONE = ("trinket-1", False)
_OTHER = ("trinket-55", False)
_WIDE = ("trinket-20-tile0", False)
_PAIRS = frozenset({
    (_ONE, _OTHER), (_OTHER, _ONE), ((_ONE[0], True), _OTHER),
    (_ONE, (_OTHER[0], True)), ((_ONE[0], True), (_OTHER[0], True)),
    (_WIDE, _ONE), (_ONE, _WIDE), (_ONE, (_ONE[0], True)), (_ONE, _ONE),
})


def check_labels(result):
    """Require a complete measured branch before assigning either physical crop."""
    actual = canonical(asdict(result))
    if (actual != canonical(asdict(hud_empty.slot_labels(TASK)))
            and not any(actual == canonical(asdict(_labels(*candidate))) for candidate in _MEASURED)
            and not any(actual == canonical(asdict(_labels(*a, b))) for a, b in _PAIRS)):
        raise ReplayError("AL-LBL-01", "unsupported or incomplete held trinket result")


def _measure(evidence, replay, trace, icons, *, mixed=None):
    hud_empty.check_context(evidence, _RULE)
    try:
        keys, items = trinket_candidates(icons), item_candidates(icons)
    except ValueError as exc:
        raise ReplayError(_RULE, "incomplete held trinket or replacement inventory") from exc
    _require(icons.keys() == keys | items, "unknown replacement family")
    draws = evidence.snapshot["draws"]
    layers, grid = hud_addresses(trace, draws, evidence.snapshot["draw_groups"], icons)
    # FUN_00904610:654-661,687-695 draws the back slot before the front.
    # Bind the complete sequence even when both slots share one draw.
    count = 1 if mixed is not None or len(draws) < 28 else 2
    if mixed is None:
        span = range(24 if count == 1 else 26, len(draws) - 1)
    else:
        span = mixed.trinket
        _require(layers.keys() == {(n, 0) for n in (*mixed.active.values(), span[0])},
                 "incomplete mixed HUD edit inventory")
        layers = {key: layer for key, layer in layers.items() if layer["slot"][0] == "held_trinkets"}
    quads = [(n, first) for n in span
             for first in range(0, draws[n]["triangles"], 2)]
    _require(not grid and len(layers) == count and len(quads) == count * 2,
             "unverified trinket stack")
    inventory = {p.id: p.replacements for group in replay.inventory for p in group.primitives}
    results, masks, addresses = [], [], []
    for slot in range(count):
        start = 2 * (count - slot - 1)
        expected = tuple(quads[start:start + 2])
        pair = layers.get(expected[0])
        _require(pair and pair["slot"] == _SLOTS[slot] and edit_quads(draws, pair) == expected
                 and pair["keys"] == tuple(sorted(keys)), "unverified trinket slot or comparison keys")
        ids = [primitive_id(n, offset, 2) for n, offset in expected]
        _require(inventory.get(ids[0]) == pair["keys"] and inventory.get(ids[1]) == (),
                 "incomplete or overlapping trinket edits")
        crop = hud_crop_index(evidence.row["frame_uid"], *_SLOTS[slot])
        _require(tuple(crop["roi_px"]) == _CROPS[slot], "changed trinket crop")
        candidate, mask = _slot(trace, draws, replay, pair, ids, crop, icons, mixed=mixed is not None)
        results.append(candidate)
        masks.append(mask)
        addresses.extend(ids)
    if count == 2:
        _require(tuple(results) in _PAIRS and not (masks[0] & masks[1]).any(),
                 "unverified or mutually occluded trinkets")
        native, together = replay.ablate_primitives(*addresses)
        _require(np.array_equal(native, together) and np.array_equal(together, masks[0] | masks[1]),
                 "joint trinket contribution differs from both slots")
    return _labels(*results[0], *results[1:])


def _slot(trace, draws, replay, pair, ids, crop, icons, *, mixed=False):
    try:
        phase = trinket_phase(trace, draws, pair)
    except ValueError as exc:
        raise ReplayError(_RULE, "unverified trinket shader parameters") from exc
    x, y, r, b = crop["roi_px"]
    masks = []
    for addresses in (ids[:1], ids[1:], ids):
        native, mask = replay.ablate_primitives(*addresses)
        _require(np.array_equal(native, mask) and mask.any() and mask.sum() == mask[y:b, x:r].sum(),
                 "missing or displaced trinket contribution")
        masks.append(mask)
    shadow, front, joint = masks
    matches = replay.matching_candidates(
        ids[0], pair["slot"][1], lambda image: restore_crop(image, crop, expected=crop))
    _require(len(matches) == 1 and matches[0] in pair["keys"], "ambiguous trinket on complete crop")
    key, = matches
    source = np.frombuffer(icons[key], np.uint8).reshape(32, 32, 4).repeat(2, 0).repeat(2, 1)
    alpha = source[:, :, 3]
    x, y = x + 2, y + 4
    face = np.s_[y:y+64, x:x+64]
    _require(np.array_equal(front[face], alpha > 0)
             and front.sum() == (alpha > 0).sum(), "occluded trinket foreground")
    outside = alpha > 0
    outside[:-4, :-4] &= alpha[4:, 4:] != 255
    frame = np.frombuffer(replay.model_rgb, np.uint8).reshape(480, 854, 3)
    if mixed:
        _require(not ((alpha > 0) & (alpha < 255)).any(), "unverified translucent mixed trinket")
        background = np.frombuffer(replay.without_primitives_rgb(*ids), np.uint8).reshape(frame.shape)
        offset = np.s_[y+4:y+68, x+4:x+68]
        outside = _shadow_mask(background[offset], frame[offset], outside)
    _require(np.array_equal(shadow[y+4:y+68, x+4:x+68], outside) and shadow.sum() == outside.sum(),
             "occluded trinket shadow")
    combined = joint[y:y+68, x:x+68]
    support = np.zeros_like(combined)
    support[:64, :64] = alpha > 0
    support[4:, 4:] |= outside
    _require(np.array_equal(combined, support) and joint.sum() == combined.sum(),
             "trinket pair does not account for visible support")
    rgb = frame[face]
    alternatives = _alternatives(icons, rgb, combined)
    if (key, True) in alternatives and not _possible_glint(rgb, alpha == 255):
        alternatives.remove((key, True))
    _require(len(alternatives) == 1, "unresolved gold phase or collectible replacement")
    candidate, = alternatives
    _require(candidate[0] == key and candidate[1] is (phase is not None)
             and (phase is None or phase == 105 / 256 and gold_matches(icons[key], rgb, phase))
             and _MEASURED.get(candidate) == digest(rgb[alpha == 255].tobytes()),
             "unverified trinket appearance or conflicting gold template")
    return candidate, joint


def trinket_rule(fallback, icons):
    """Use the independently verified empty HUD rule for plain layouts."""
    def label(evidence, replay):
        draws = evidence.snapshot["draws"]
        if len(draws) in (26, 27, 28, 29, 30, 31):
            trace = replay_stream(evidence)
            if screen.trinket_stack(trace, draws):
                return _measure(evidence, replay, trace, icons)
        elif len(draws) >= 39:
            trace = replay_stream(evidence)
            mixed = screen.mixed_hud(trace, draws)
            if mixed is not None:
                return _measure(evidence, replay, trace, icons, mixed=mixed)
        return fallback.new_labeler()(evidence, replay)

    def validate(evidence, replay, result):
        measured = label(evidence, replay)
        if type(result) is not TaskLabels or canonical(asdict(measured)) != canonical(asdict(result)):
            raise ReplayError(_RULE, "held trinket labels differ from independent measurement")
        return frozenset(measured.leaves)

    return TaskRule(lambda: lambda e, r: label(e, r), validate)
