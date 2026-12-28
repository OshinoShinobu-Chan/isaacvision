from __future__ import annotations

import unittest
from contextlib import ExitStack
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from isaacvision.controlled import io
from isaacvision.controlled.hud import hud_trinkets
from isaacvision.controlled.replay.backend import primitive_id
from isaacvision.controlled.visual import screen
from isaacvision.dataset.replay import LeafConclusion, ReplayError
from isaacvision.dataset.views import (
    FRAME_HEIGHT,
    FRAME_WIDTH,
    hud_crop_index,
)

_LUM = np.array((0.212671, 0.715160, 0.072169), dtype=np.float64)
_CLAY = np.array(hud_trinkets._CLAY, dtype=np.float64)

def _image(*blocks):
    texels = np.zeros((32, 32, 4), np.uint8)
    for top, bottom, left, right, rgba in blocks:
        texels[top:bottom, left:right] = rgba
    return texels.tobytes()

def _face(image):
    texels = np.frombuffer(image, np.uint8).reshape(32, 32, 4)
    return texels.repeat(2, 0).repeat(2, 1)

def _support(image):
    alpha = _face(image)[:, :, 3]
    support = np.zeros((68, 68), bool)
    support[:64, :64] = alpha > 0
    support[4:, 4:] |= alpha > 0
    return support

def _filled(color):
    rgb = np.empty((64, 64, 3), np.uint8)
    rgb[:] = np.asarray(color, np.uint8)
    return rgb

def _crop(*blocks):
    rgb = np.zeros((64, 64, 3), np.uint8)
    for top, bottom, left, right, color in blocks:
        rgb[top:bottom, left:right] = color
    return rgb

def _luma(color):
    source = np.asarray(color, dtype=np.float64)
    return np.rint((source @ _LUM) * _CLAY).astype(np.uint8)

class _AlternativesTests(unittest.TestCase):
    """Pin the real shader color model and support/opaque exclusion bounds."""

    def test_item_luma_replacement_is_retained_and_direct_multiply_is_not(self):
        source = (255, 0, 100, 255)
        image = _image((0, 32, 0, 32, source))
        icons = {"item-1": image}
        joint = _support(image)
        self.assertEqual(
            hud_trinkets._alternatives(
                icons, _filled(_luma(source[:3])), joint),
            {("item-1", False)},
        )
        direct = np.rint(np.asarray(source[:3]) * _CLAY).astype(np.uint8)
        self.assertEqual(
            hud_trinkets._alternatives(icons, _filled(direct), joint),
            set(),
        )
    def test_gold_glint_semi_transparent_and_overlap_survivors(self):
        opaque = np.ones((64, 64), bool)
        for delta, ok in ((15, True), (16, False), (112, False), (113, True)):
            rgb = _filled((0, 0, 0)); rgb[0, 0, 2] = rgb[delta // 2, delta - delta // 2, 2] = 1
            masked = opaque.copy(); masked[0, 0] = False
            with self.subTest(delta=delta):
                self.assertEqual(hud_trinkets._possible_glint(rgb, opaque), ok); self.assertTrue(hud_trinkets._possible_glint(rgb, masked))
        rgb = _filled((0, 0, 0)); rgb[0, 0, 2] = rgb[-1, -1, 2] = 1
        self.assertTrue(hud_trinkets._possible_glint(rgb, opaque))
        rgb[32, 32, 2] = 1; self.assertFalse(hud_trinkets._possible_glint(rgb, opaque))
        semi = _image((8, 12, 8, 12, (0, 0, 0, 128)), (12, 16, 12, 16, (0, 0, 0, 254)))
        joint = np.zeros((68, 68), bool); joint[16:24, 16:24] = joint[24:32, 24:32] = True
        for key in ("item-1", "trinket-7"):
            self.assertEqual(hud_trinkets._alternatives({key: semi}, _filled((255, 255, 255)), joint),
                             {(key, False), (key, True)})
        item = _image((0, 32, 0, 32, (255, 0, 0, 255)))
        exact = (10, 20, 30, 255); icon = _image((0, 32, 0, 32, exact)); red = _luma((255, 0, 0))
        for icons, color in (({"item-1": item, "item-2": item}, red),
                             ({"trinket-1": icon, "trinket-2": icon}, exact[:3]),
                             ({"item-1": item, "trinket-2": _image((0, 32, 0, 32, (*red, 255)))}, red)):
            self.assertEqual(hud_trinkets._alternatives(
                icons, _filled(color), _support(next(iter(icons.values())))),
                {(key, False) for key in icons})
    def test_exclusion_uses_only_opaque_texels_inside_observed_support(self):
        # Face coordinates are twice the texel coordinates.  The opaque block
        # outside joint is occluded/not part of the observed contribution and
        # must not exclude the candidate.
        semi = (0, 0, 0, 128)
        for key, inside, outside, expected in (
            ("item-1", (255, 0, 0, 255), (255, 0, 0, 255),
             {("item-1", False)}),
            ("trinket-7", (10, 20, 30, 255), (10, 20, 30, 255),
             {("trinket-7", False)}),
        ):
            with self.subTest(key=key):
                image = _image(
                    (8, 12, 8, 12, inside),
                    (12, 16, 8, 12, semi),
                    (20, 24, 20, 24, outside),
                )
                joint = np.zeros((68, 68), bool)
                joint[16:24, 16:24] = True
                joint[24:32, 16:24] = True
                matching = (
                    _luma(inside[:3]) if key.startswith("item-") else inside[:3]
                )
                rgb = _crop(
                    (16, 24, 16, 24, matching),
                    (24, 32, 16, 24, (255, 255, 255)),
                    (40, 48, 40, 48, (255, 0, 255)),
                )
                self.assertEqual(
                    _support(image)[joint].all(),
                    True,
                )
                self.assertEqual(
                    hud_trinkets._alternatives({key: image}, rgb, joint),
                    expected,
                )

    def test_gold_blue_material_boundary_is_120_for_opaque_texels(self):
        cases = (
            ((0, 0, 120, 255), (255, 255, 0), {("trinket-7", True)}),
            ((0, 0, 120, 255), (255, 255, 1), set()),
            ((0, 0, 121, 255), (255, 255, 1), {("trinket-7", True)}),
            ((0, 0, 120, 255), (0, 0, 120), {("trinket-7", False)}),
        )
        for source, actual, expected in cases:
            with self.subTest(source=source, actual=actual):
                image = _image((0, 32, 0, 32, source))
                joint = _support(image)
                self.assertEqual(
                    hud_trinkets._alternatives(
                        {"trinket-7": image}, _filled(actual), joint),
                    expected,
                )

    def test_gold_exclusion_also_requires_opaque_texels_in_support(self):
        # A blue-offending texel outside the observed support or with alpha
        # below 255 must not discard the gold hypothesis.
        outside = _image(
            (8, 12, 8, 12, (0, 0, 121, 255)),
            (20, 24, 20, 24, (0, 0, 0, 255)),
        )
        joint = np.zeros((68, 68), bool)
        joint[16:24, 16:24] = True
        rgb = _crop(
            (16, 24, 16, 24, (255, 255, 1)),
            (40, 48, 40, 48, (255, 255, 255)),
        )
        self.assertEqual(
            hud_trinkets._alternatives({"trinket-7": outside}, rgb, joint),
            {("trinket-7", True)},
        )
        semi = _image(
            (8, 12, 8, 12, (0, 0, 121, 255)),
            (12, 16, 8, 12, (0, 0, 0, 128)),
        )
        joint = np.zeros((68, 68), bool)
        joint[16:24, 16:24] = True
        joint[24:32, 16:24] = True
        rgb = _crop(
            (16, 24, 16, 24, (255, 255, 1)),
            (24, 32, 16, 24, (255, 255, 255)),
        )
        self.assertEqual(
            hud_trinkets._alternatives({"trinket-7": semi}, rgb, joint),
            {("trinket-7", True)},
        )

    def test_regions_intersecting_slot_or_shadow_reject(self):
        materials = {"draws": list(range(26))}
        overlapping = (
            (86, 388, 160, 464),
            (88, 392, 152, 456),
            (152, 392, 156, 456),
            (88, 456, 152, 460),
            (87, 391, 89, 393),
            (150, 400, 200, 420),
            (0, 0, 854, 480),
        )
        for region in overlapping:
            with self.subTest(region=region), self.assertRaisesRegex(
                    ReplayError, "trinket intersects a plain crop"):
                screen.trinket_background(materials, {}, [region])

    def test_regions_touching_outside_edges_pass_to_layout_check(self):
        materials = {"draws": list(range(26))}
        outside = (
            (0, 0, 88, 480),
            (88, 0, 152, 392),
            (88, 460, 152, 480),
            (156, 392, 200, 460),
        )
        with patch.object(screen, "check_layout", return_value=(13, 10, 11)):
            self.assertEqual(
                screen.trinket_background(materials, {}, outside),
                (13, 10, 11),
            )

_ONE = ("trinket-1", False)
_OTHER = ("trinket-55", False)
_WIDE = ("trinket-20-tile0", False)
_GOLD_ONE = (_ONE[0], True)
_GOLD_OTHER = (_OTHER[0], True)
_GOLD_COLOR = (180, 90, 0)
_TRINKET_ICONS = {
    "trinket-1": ((0, 8, 24, 32), (10, 20, 30, 255)),
    "trinket-55": ((24, 32, 0, 8), (200, 100, 30, 255)),
    "trinket-20-tile0": ((24, 32, 0, 8), (50, 200, 30, 255)),
    "trinket-166": ((24, 32, 0, 8), (40, 50, 60, 255)),
}

def _trinket_icon(key):
    block, color = _TRINKET_ICONS.get(
        key, ((24, 32, 0, 8), (70, 80, 90, 255)))
    return _image((*block, color))

def _trinket_color(key, gold):
    if gold:
        return _GOLD_COLOR
    _, color = _TRINKET_ICONS.get(
        key, ((24, 32, 0, 8), (70, 80, 90, 255)))
    return color[:3]

def _appearance_digest(image, color):
    count = int((_face(image)[:, :, 3] == 255).sum())
    return io.digest(np.tile(np.asarray(color, np.uint8), (count, 1)).tobytes())

def _slot_masks(image, slot):
    left, top, _, _ = hud_trinkets._CROPS[slot]
    x, y = left + 2, top + 4
    alpha = _face(image)[:, :, 3]
    front = np.zeros((FRAME_HEIGHT, FRAME_WIDTH), bool)
    front[y:y+64, x:x+64] = alpha > 0
    outside = alpha > 0
    outside[:-4, :-4] &= alpha[4:, 4:] != 255
    shadow = np.zeros_like(front)
    shadow[y+4:y+68, x+4:x+68] = outside
    return shadow, front, front | shadow

def _pair_labels(pair):
    return hud_trinkets._labels(*pair[0], *pair[1:])

def _inventory(entries):
    return [SimpleNamespace(id="test-group", primitives=tuple(
        SimpleNamespace(id=key, replacements=value)
        for key, value in entries.items()
    ))]

def _trinket_candidates(icons):
    return frozenset(key for key in icons if key.startswith("trinket-"))

def _item_candidates(icons):
    return frozenset(key for key in icons if key.startswith("item-"))

class _Replay:
    def __init__(self, masks, model_rgb, inventory, matches):
        self.masks = dict(masks)
        self.model_rgb = model_rgb
        self.inventory = inventory
        self.matches = dict(matches)
        self.overrides = {}
        self.errors = {}
        self.ablate_calls = []
        self.match_calls = []
        self.match_inputs = []

    def ablate_primitives(self, *ids):
        key = tuple(ids)
        self.ablate_calls.append(key)
        if key in self.errors:
            raise self.errors[key]
        if key in self.overrides:
            return self.overrides[key]
        mask = np.zeros((FRAME_HEIGHT, FRAME_WIDTH), bool)
        for item in ids:
            mask |= self.masks[item]
        return mask, mask

    def matching_candidates(self, primitive, input_id, model_input):
        self.match_calls.append((primitive, input_id))
        self.match_inputs.append(
            (primitive, input_id, model_input(self.model_rgb)))
        return self.matches[input_id]

class _Stack:
    """Synthetic two-slot frame with real crop routing and deterministic masks."""

    def __init__(self, front, back, *, icons=None, crop_rois=None):
        self.slots = (front, back)
        self.icons = dict(icons) if icons is not None else {
            key: _trinket_icon(key) for key in {front[0], back[0]}
        }
        self.keys = tuple(sorted(self.icons))
        self.crop_rois = dict(crop_rois or {})
        self.crop_calls = []
        self.gold_calls = []
        self.gold_result = True
        self.draws = [{"triangles": 0}] * 28
        self.draws[26] = {"triangles": 8}
        self.layers = {
            (26, 0): {"draws": (26,), "slot": hud_trinkets._SLOTS[1],
                      "keys": self.keys, "pair_first": 0},
            (26, 4): {"draws": (26,), "slot": hud_trinkets._SLOTS[0],
                      "keys": self.keys, "pair_first": 4},
        }
        self.grid = {}
        self.ids = (
            (primitive_id(26, 4, 2), primitive_id(26, 6, 2)),
            (primitive_id(26, 0, 2), primitive_id(26, 2, 2)),
        )
        self.joint_ids = self.ids[0] + self.ids[1]
        masks = {}
        for slot, key in enumerate((front[0], back[0])):
            shadow, face, _ = _slot_masks(self.icons[key], slot)
            masks[self.ids[slot][0]] = shadow
            masks[self.ids[slot][1]] = face
        self.masks = masks
        frame = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), np.uint8)
        for slot, (key, gold) in enumerate(self.slots):
            left, top, _, _ = hud_trinkets._CROPS[slot]
            x, y = left + 2, top + 4
            frame[y:y+64, x:x+64] = self._color(key, gold)
        self.frame = frame
        self.model_rgb = frame.tobytes()
        self.measured = {
            (key, gold): _appearance_digest(image, self._color(key, gold))
            for key, image in self.icons.items() if key.startswith("trinket-")
            for gold in (False, True)
        }
        self.replay = _Replay(
            masks, self.model_rgb, self.default_inventory(),
            {"trinket_0": (front[0],), "trinket_1": (back[0],)},
        )
        self.evidence = SimpleNamespace(
            row={"frame_uid": "pair-frame", "bind_token": "a" * 64,
                 "pixels_sha256": "b" * 64},
            observation={
                "external_values": {"player_character_id": 0},
                "offline_candidates": {
                    "hud": {"character": 0},
                    "hud_visible": True,
                    "paused": False,
                    "player_dead": False,
                    "controls_enabled": True,
                    "accepts_controls": True,
                    "greedy": False,
                    "players": 1,
                    "hud_offset": 1,
                    "binding": "egl-swap-mailbox-v1",
                    "bind_token": "a" * 64,
                    "untagged_sha256": "b" * 64,
                },
            },
            snapshot={"draws": self.draws, "draw_groups": []},
        )
        self._patches = None

    def _color(self, key, gold):
        return _trinket_color(key, gold)

    def inventory_entries(self):
        entries = {}
        for shadow, face in self.ids:
            entries[shadow] = self.keys
            entries[face] = ()
        return entries

    def default_inventory(self):
        return _inventory(self.inventory_entries())

    def _crop(self, frame_uid, region_id, slot_id):
        self.crop_calls.append((frame_uid, region_id, slot_id))
        crop = hud_crop_index(frame_uid, region_id, slot_id)
        if slot_id in self.crop_rois:
            crop = {**crop, "roi_px": self.crop_rois[slot_id]}
        return crop

    def _phase(self, trace, draws, pair):
        slot = 0 if pair["slot"] == hud_trinkets._SLOTS[0] else 1
        return 105 / 256 if self.slots[slot][1] else None

    def _gold_matches(self, image, rgb, phase):
        self.gold_calls.append(phase)
        return self.gold_result

    def __enter__(self):
        stack = ExitStack()
        patches = (
            patch.object(hud_trinkets, "trinket_candidates",
                         side_effect=_trinket_candidates),
            patch.object(hud_trinkets, "item_candidates",
                         side_effect=_item_candidates),
            patch.object(hud_trinkets, "hud_addresses",
                         side_effect=lambda *_: (self.layers, self.grid)),
            patch.object(hud_trinkets, "hud_crop_index",
                         side_effect=self._crop),
            patch.object(hud_trinkets, "trinket_phase",
                         side_effect=self._phase),
            patch.object(hud_trinkets, "gold_matches",
                         side_effect=self._gold_matches),
            patch.dict(hud_trinkets._MEASURED, self.measured, clear=True),
        )
        for item in patches:
            stack.enter_context(item)
        self._patches = stack
        return self

    def __exit__(self, *exc):
        self._patches.__exit__(*exc)
        return False

    def measure(self):
        return hud_trinkets._measure(
            self.evidence, self.replay, b"trace", self.icons)

class _TwoSlotLabelTests(unittest.TestCase):
    """Closed two-slot label vocabulary and strict validation."""

    def test_accepts_every_ordered_pair_with_both_slot_conclusions(self):
        self.assertEqual(len(hud_trinkets._PAIRS), 9)
        for pair in sorted(hud_trinkets._PAIRS):
            with self.subTest(pair=pair):
                labels = _pair_labels(pair)
                entries = labels.labels["hud"]["held_items"]["trinkets"]
                self.assertEqual(
                    [(e["slot"], e["golden"], e["trinket_id"],
                      e["display_collectible_id"]) for e in entries],
                    [(slot, gold, int(key.split("-")[1]), None)
                     for slot, (key, gold) in enumerate(pair)],
                )
                self.assertEqual(len(labels.leaves), 8)
                for slot in range(2):
                    prefix = f"/hud/held_items/trinkets/{slot}/"
                    for field in ("slot", "golden", "trinket_id"):
                        self.assertEqual(
                            labels.leaves[prefix + field],
                            LeafConclusion("VALUE", "AL-HUD-04"),
                        )
                    self.assertEqual(
                        labels.leaves[prefix + "display_collectible_id"],
                        LeafConclusion("NA", "AL-HUD-04", "not_modeling_clay"),
                    )
                hud_trinkets.check_labels(labels)

    def test_rejects_unmeasured_combinations_order_and_malformed_pairs(self):
        rejected_pairs = (
            (_WIDE, _GOLD_ONE), (_OTHER, _WIDE), (_OTHER, _OTHER),
            (_GOLD_ONE, _ONE), (_GOLD_OTHER, _GOLD_OTHER),
            (_WIDE, _GOLD_OTHER), (("trinket-166", False), _ONE),
        )
        for pair in rejected_pairs:
            with self.subTest(pair=pair), self.assertRaisesRegex(
                    ReplayError, "AL-LBL-01"):
                hud_trinkets.check_labels(_pair_labels(pair))

        missing = hud_trinkets._labels(*_ONE, _OTHER)
        missing.leaves.pop("/hud/held_items/trinkets/1/slot")
        duplicate = hud_trinkets._labels(*_ONE, _OTHER)
        duplicate.labels["hud"]["held_items"]["trinkets"][1]["slot"] = 0
        swapped = hud_trinkets._labels(*_GOLD_ONE, _OTHER)
        swapped.labels["hud"]["held_items"]["trinkets"].reverse()
        extra = hud_trinkets._labels(*_ONE, _OTHER)
        extra.labels["hud"]["held_items"]["trinkets"].append(
            dict(extra.labels["hud"]["held_items"]["trinkets"][1]))
        reason = hud_trinkets._labels(*_ONE, _OTHER)
        reason.leaves[
            "/hud/held_items/trinkets/0/display_collectible_id"
        ] = LeafConclusion("NA", "AL-HUD-04", "no_visible_replacement")
        rule = hud_trinkets._labels(*_ONE, _OTHER)
        rule.leaves["/hud/held_items/trinkets/0/golden"] = LeafConclusion(
            "VALUE", "AL-HUD-02")
        for name, labels in (
            ("missing_leaf", missing),
            ("duplicate_slot", duplicate),
            ("reversed_entries", swapped),
            ("extra_slot", extra),
            ("wrong_reason", reason),
            ("wrong_rule", rule),
        ):
            with self.subTest(name=name), self.assertRaisesRegex(
                    ReplayError, "AL-LBL-01"):
                hud_trinkets.check_labels(labels)

class _TwoSlotMeasureTests(unittest.TestCase):
    """Two-slot _measure ordering, ablation, occupancy and rejection paths."""

    def test_measure_binds_order_crops_addresses_and_joint_ablation(self):
        shadow0, face0 = primitive_id(26, 4, 2), primitive_id(26, 6, 2)
        shadow1, face1 = primitive_id(26, 0, 2), primitive_id(26, 2, 2)
        with _Stack(_ONE, _OTHER) as stack:
            result = stack.measure()
            self.assertEqual(
                io.canonical(asdict(result)),
                io.canonical(asdict(hud_trinkets._labels(*_ONE, _OTHER))),
            )
            self.assertEqual(stack.crop_calls, [
                ("pair-frame", "held_trinkets", "trinket_0"),
                ("pair-frame", "held_trinkets", "trinket_1"),
            ])
            self.assertEqual(stack.replay.match_calls, [
                (shadow0, "trinket_0"), (shadow1, "trinket_1"),
            ])
            self.assertEqual(stack.replay.ablate_calls, [
                (shadow0,), (face0,), (shadow0, face0),
                (shadow1,), (face1,), (shadow1, face1),
                (shadow0, face0, shadow1, face1),
            ])
            self.assertEqual(stack.replay.match_inputs, [
                (shadow0, "trinket_0",
                 stack.frame[388:464, 86:160].tobytes()),
                (shadow1, "trinket_1",
                 stack.frame[340:416, 38:112].tobytes()),
            ])

    def test_measure_accepts_all_declared_pairs(self):
        self.assertEqual(len(hud_trinkets._PAIRS), 9)
        for pair in sorted(hud_trinkets._PAIRS):
            front, back = pair
            with self.subTest(pair=pair), _Stack(front, back) as stack:
                result = stack.measure()
                self.assertEqual(
                    io.canonical(asdict(result)),
                    io.canonical(asdict(_pair_labels(pair))),
                )
                self.assertEqual(len(stack.replay.ablate_calls), 7)
                self.assertEqual(stack.replay.ablate_calls[-1], stack.joint_ids)
                self.assertEqual(
                    stack.gold_calls,
                    [105 / 256] * (int(front[1]) + int(back[1])),
                )

    def test_measure_rejects_unverified_pairs_crops_and_occluding_slots(self):
        for pair in ((_WIDE, _GOLD_ONE), (_OTHER, _OTHER), (_GOLD_OTHER, _ONE)):
            with self.subTest(pair=pair), _Stack(*pair) as stack:
                with self.assertRaisesRegex(
                        ReplayError, "unverified or mutually occluded trinkets"):
                    stack.measure()
                self.assertEqual(len(stack.replay.ablate_calls), 6)
                self.assertFalse(any(len(c) == 4 for c in stack.replay.ablate_calls))
        for slot_id in ("trinket_0", "trinket_1"):
            with self.subTest(crop=slot_id), _Stack(
                _ONE, _OTHER, crop_rois={slot_id: (0, 0, 74, 76)},
            ) as stack:
                with self.assertRaisesRegex(ReplayError, "changed trinket crop"):
                    stack.measure()
                self.assertFalse(any(len(c) == 4 for c in stack.replay.ablate_calls))
        with _Stack(_ONE, _OTHER) as stack:
            overlap = np.zeros((FRAME_HEIGHT, FRAME_WIDTH), bool)
            left, top, _, _ = hud_trinkets._CROPS[0]
            overlap[top + 4:top + 8, left + 2:left + 6] = True
            with patch.object(hud_trinkets, "_slot", side_effect=[
                (_ONE, overlap), (_OTHER, overlap),
            ]), self.assertRaisesRegex(
                    ReplayError, "unverified or mutually occluded trinkets"):
                stack.measure()
            self.assertEqual(stack.replay.ablate_calls, [])

    def test_measure_rejects_stack_inventory_ablation_and_occlusion_errors(self):
        cases = (
            ("grid", "unverified trinket stack",
             lambda s: s.grid.update(visible_grid="grid_2x6")),
            ("missing_layer", "unverified trinket stack",
             lambda s: s.layers.pop((26, 4))),
            ("swapped_slots", "unverified trinket slot or comparison keys",
             lambda s: s.layers.update({
                 (26, 0): {**s.layers[(26, 0)], "slot": hud_trinkets._SLOTS[0]},
                 (26, 4): {**s.layers[(26, 4)], "slot": hud_trinkets._SLOTS[1]}})),
            ("wrong_quad", "unverified trinket slot or comparison keys",
             lambda s: s.layers.update({
                 (26, 4): {**s.layers[(26, 4)], "pair_first": 0}})),
        )
        for name, message, mutate in cases:
            with self.subTest(case=name), _Stack(_ONE, _OTHER) as stack:
                mutate(stack)
                with self.assertRaisesRegex(ReplayError, message):
                    stack.measure()

        for slot in (0, 1):
            for kind in ("missing_shadow", "missing_face", "missing_key", "double"):
                with self.subTest(slot=slot, kind=kind), _Stack(_ONE, _OTHER) as stack:
                    entries = stack.inventory_entries()
                    shadow, face = stack.ids[slot]
                    if kind == "missing_shadow":
                        entries.pop(shadow)
                    elif kind == "missing_face":
                        entries.pop(face)
                    elif kind == "missing_key":
                        entries[shadow] = stack.keys[1:]
                    else:
                        entries[face] = stack.keys
                    stack.replay.inventory = _inventory(entries)
                    with self.assertRaisesRegex(
                            ReplayError, "incomplete or overlapping trinket edits"):
                        stack.measure()

        for kind in ("native", "union"):
            with self.subTest(joint=kind), _Stack(_ONE, _OTHER) as stack:
                zeros = np.zeros((FRAME_HEIGHT, FRAME_WIDTH), bool)
                other = zeros.copy()
                other[0, 0] = True
                stack.replay.overrides[stack.joint_ids] = (
                    (zeros, other) if kind == "native" else (zeros, zeros))
                with self.assertRaisesRegex(
                        ReplayError, "joint trinket contribution differs from both slots"):
                    stack.measure()
                self.assertEqual(stack.replay.ablate_calls[-1], stack.joint_ids)

        for kind in ("zero", "native", "displaced"):
            with self.subTest(slot_mask=kind), _Stack(_ONE, _OTHER) as stack:
                shadow, _ = stack.ids[0]
                good = stack.masks[shadow]
                zeros = np.zeros_like(good)
                if kind == "zero":
                    override = (zeros, zeros)
                elif kind == "native":
                    override = (zeros, good)
                else:
                    moved = good.copy()
                    moved[0, 0] = True
                    override = (moved, moved)
                stack.replay.overrides[(shadow,)] = override
                with self.assertRaisesRegex(
                        ReplayError, "missing or displaced trinket contribution"):
                    stack.measure()

        for kind in ("foreground_missing", "foreground_extra"):
            with self.subTest(occlusion=kind), _Stack(_ONE, _OTHER) as stack:
                _, face = stack.ids[0]
                changed = stack.masks[face].copy()
                if kind == "foreground_missing":
                    row, col = np.argwhere(changed)[0]
                    changed[row, col] = False
                else:
                    left, top, _, _ = hud_trinkets._CROPS[0]
                    changed[top + 1, left + 1] = True
                stack.replay.overrides[(face,)] = (changed, changed)
                with self.assertRaisesRegex(ReplayError, "occluded trinket foreground"):
                    stack.measure()

        for kind in ("shadow_covered",):
            with self.subTest(occlusion=kind), _Stack(_ONE, _OTHER) as stack:
                shadow, _ = stack.ids[0]
                changed = stack.masks[shadow].copy()
                left, top, _, _ = hud_trinkets._CROPS[0]
                x, y = left + 2, top + 4
                alpha = _face(stack.icons[_ONE[0]])[:, :, 3]
                outside = alpha > 0
                outside[:-4, :-4] &= alpha[4:, 4:] != 255
                if kind == "shadow_covered":
                    row, col = np.argwhere((alpha > 0) & ~outside)[0]
                    changed[y + 4 + row, x + 4 + col] = True
                else:
                    row, col = np.argwhere(outside)[0]
                    changed[y + 4 + row, x + 4 + col] = False
                stack.replay.overrides[(shadow,)] = (changed, changed)
                with self.assertRaisesRegex(ReplayError, "occluded trinket shadow"):
                    stack.measure()

    def test_measure_rejects_ambiguous_matches_gold_phase_and_bad_appearance(self):
        for name, matches in (("none", ()), ("two", (_ONE[0], _OTHER[0])),
                              ("foreign", ("trinket-166",))):
            with self.subTest(matches=name), _Stack(_ONE, _OTHER) as stack:
                stack.replay.matches["trinket_0"] = matches
                with self.assertRaisesRegex(
                        ReplayError, "ambiguous trinket on complete crop"):
                    stack.measure()

        with _Stack(_GOLD_ONE, _OTHER) as stack:
            stack.gold_result = False
            with self.assertRaisesRegex(ReplayError, "unverified trinket appearance"):
                stack.measure()
            self.assertEqual(stack.gold_calls, [105 / 256])

        with _Stack(_GOLD_ONE, _OTHER) as stack:
            real = stack._phase
            def wrong_phase(trace, draws, pair):
                return 0.5 if pair["slot"] == hud_trinkets._SLOTS[0] else real(
                    trace, draws, pair)
            with patch.object(hud_trinkets, "trinket_phase",
                              side_effect=wrong_phase), self.assertRaisesRegex(
                    ReplayError, "unverified trinket appearance"):
                stack.measure()

        with _Stack(_ONE, _OTHER) as stack:
            bad = dict(stack.measured)
            bad[(_ONE[0], False)] = "0" * 64
            with patch.dict(hud_trinkets._MEASURED, bad, clear=True), \
                    self.assertRaisesRegex(ReplayError, "unverified trinket appearance"):
                stack.measure()

        icons = {
            "trinket-1": _trinket_icon("trinket-1"),
            "trinket-55": _trinket_icon("trinket-55"),
            "trinket-2": _trinket_icon("trinket-1"),
        }
        with _Stack(_ONE, _OTHER, icons=icons) as stack, self.assertRaisesRegex(
                ReplayError, "unresolved gold phase or collectible replacement"):
            stack.measure()

    def test_measure_propagates_context_inventory_phase_and_replay_errors(self):
        with _Stack(_ONE, _OTHER) as stack:
            stack.evidence.observation["external_values"][
                "player_character_id"] = 18
            with self.assertRaisesRegex(
                    ReplayError, "AL-HUD-04.*unsupported character layout"):
                stack.measure()
            self.assertEqual(stack.replay.ablate_calls, [])

        with _Stack(_ONE, _OTHER) as stack, patch.object(
                hud_trinkets, "trinket_candidates",
                side_effect=ValueError("bad")), self.assertRaisesRegex(
                    ReplayError,
                    "incomplete held trinket or replacement inventory") as caught:
            stack.measure()
        self.assertIsInstance(caught.exception.__cause__, ValueError)

        with _Stack(_ONE, _OTHER) as stack:
            stack.icons["other-1"] = b""
            with self.assertRaisesRegex(ReplayError, "unknown replacement family"):
                stack.measure()

        with _Stack(_ONE, _OTHER) as stack, patch.object(
                hud_trinkets, "trinket_phase",
                side_effect=ValueError("bad")), self.assertRaisesRegex(
                    ReplayError, "unverified trinket shader parameters") as caught:
            stack.measure()
        self.assertIsInstance(caught.exception.__cause__, ValueError)

        with _Stack(_ONE, _OTHER) as stack:
            error = ReplayError("AL-RPL-02", "renderer failed")
            stack.replay.errors[(stack.ids[0][0],)] = error
            with self.assertRaises(ReplayError) as caught:
                stack.measure()
            self.assertIs(caught.exception, error)
