"""Synthetic tests for controlled HUD health rules.

The synthetic templates mirror the ``ui_hearts`` shape contract without reading
game files or starting a renderer.
"""

from __future__ import annotations

import json
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from isaacvision.controlled.hud import hud_health as hud
from isaacvision.controlled.io import digest
from isaacvision.controlled.replay.backend import primitive_id
from isaacvision.dataset.replay import (
    LeafConclusion,
    ReplayError,
    validate_labels,
)
from isaacvision.dataset.views import hud_crop_index

_ROOT = Path(__file__).resolve().parents[3]
_SOURCE = "gfx/ui/ui_hearts.anm2"
_SHEET = "gfx/ui/ui_hearts.png"
_SOURCE_PNG = "resources-dlc3/gfx/ui/ui_hearts.png"
_ATLAS = (112, 64)
_UPLOAD = (128, 64)
_CROPS = {
    "RedHeartFull": (0, 0, 16, 16),
    "RedHeartHalf": (16, 0, 32, 16),
    "BlueHeartFull": (0, 16, 16, 32),
    "BlueHeartHalf": (16, 16, 32, 32),
    "BlackHeartFull": (32, 16, 48, 32),
    "BlackHeartHalf": (48, 16, 64, 32),
    "WhiteHeartHalf": (48, 0, 64, 16),
    "EmptyHeart": (32, 0, 48, 16),
    "WhiteHeartOverlay": (64, 0, 80, 16),
    "GoldHeartOverlay": (64, 16, 80, 32),
    "CoinHeartFull": (80, 0, 96, 16),
    "CoinHeartHalf": (80, 16, 96, 32),
    "CoinEmpty": (96, 0, 112, 16),
    "BoneHeartFull": (64, 32, 80, 48),
    "BoneHeartHalf": (80, 32, 96, 48),
    "BoneHeartEmpty": (96, 32, 112, 48),
    "RottenBoneHeartFull": (64, 48, 80, 64),
    "RottenBoneHeartHalf": (80, 48, 96, 64),
    "RottenHeartFull": (32, 48, 48, 64),
    "RottenHeartHalf": (48, 48, 64, 64),
    "BrokenHeart": (96, 48, 112, 64),
    "BrokenCoinHeart": (48, 32, 64, 48),
    "HolyMantle": (32, 32, 48, 48),
    "CurseHeart": (0, 32, 32, 64),
}
_CHOICES = {
    f"heart-{name}" for name, crop in _CROPS.items()
    if (crop[2] - crop[0], crop[3] - crop[1]) == (16, 16)
}
_MISSING = object()
_CROP = hud_crop_index("test-frame", "health")
_ROI = _CROP["roi_px"]
_CROP_BYTES = (_ROI[2] - _ROI[0]) * (_ROI[3] - _ROI[1]) * 3

def _templates():
    """Build a minimal 24-entry template table accepted by ``_load_templates``."""
    animations = {}
    for index, (name, crop) in enumerate(_CROPS.items()):
        left, top, right, bottom = crop
        width, height = right - left, bottom - top
        rgba = np.empty((height, width, 4), np.uint8)
        rgba[:, :, 0] = 20 + 5 * index
        rgba[:, :, 1] = 31 + 3 * index
        rgba[:, :, 2] = 43 + 7 * index
        rgba[:, :, 3] = 255
        premultiplied = rgba.copy()
        foreground = rgba[:, :, 3] > 0
        opaque = rgba[:, :, 3] == 255
        signature = (rgba[:, :, 3].tobytes()
                     + rgba[:, :, :3][foreground].tobytes())
        animations[name] = {
            "crop": list(crop),
            "size": [width, height],
            "rgba": rgba,
            "premultiplied": premultiplied,
            "foreground_mask": foreground,
            "opaque_mask": opaque,
            "foreground_px": int(foreground.sum()),
            "opaque_px": int(opaque.sum()),
            "rgba_sha256": digest(rgba.tobytes()),
            "premultiplied_sha256": digest(premultiplied.tobytes()),
            "mask_sha256": digest(foreground.tobytes()),
            "signature_sha256": digest(signature),
        }
    upload_key = (*_UPLOAD, "b" * 64)
    return {
        "format": "iv-heart-templates/1",
        "source": _SOURCE,
        "sha256": "a" * 64,
        "sheet": _SHEET,
        "upload_key": upload_key,
        "uploads": {upload_key: [_SHEET]},
        "texture": {
            "path": _SOURCE_PNG,
            "sha256": "c" * 64,
            "rgba_sha256": "d" * 64,
            "upload_sha256": "b" * 64,
            "size": list(_ATLAS),
            "upload_size": list(_UPLOAD),
        },
        "animations": animations,
        "allowed": ["RedHeartFull"],
    }

def _box(column: int):
    return [120 + 24 * column, 32, 152 + 24 * column, 64]

def _tiles(columns, *, draw=21, animation="RedHeartFull", reverse=False):
    values = list(columns)
    if reverse:
        values.reverse()
    return [{
        "draw": draw,
        "first": 2 * index,
        "box_px": _box(column),
        "animations": [animation],
    } for index, column in enumerate(values)]

def _hearts(tiles, *, status="candidate", reason="ui_hearts_quad_upload_layout_match"):
    return {"status": status, "reason": reason, "tiles": list(tiles)}

def _paint(templates, tiles, background=(7, 11, 13)):
    image = np.full((480, 854, 3), background, dtype=np.int32)
    for tile in sorted(tiles, key=lambda item: (item["draw"], item["first"])):
        entry = templates["animations"][tile["animations"][0]]
        scaled = np.repeat(np.repeat(entry["premultiplied"], 2, axis=0), 2, axis=1)
        left, top, right, bottom = tile["box_px"]
        view = image[top:bottom, left:right]
        alpha = scaled[:, :, 3].astype(np.int32)
        source = scaled[:, :, :3].astype(np.int32)
        active = alpha > 0
        a = alpha[active][:, None]
        view[active] = (
            source[active] * 255 + view[active] * (255 - a) + 127
        ) // 255
    return image.astype(np.uint8).tobytes()

def _box_mask(box):
    mask = np.zeros((480, 854), bool)
    left, top, right, bottom = box
    mask[top:bottom, left:right] = True
    return mask

def _inventory(draw, firsts, choices, *, overrides=None, omit=()):
    primitives = []
    for first in firsts:
        key = primitive_id(draw, first, 2)
        if key in omit:
            continue
        replacements = choices if overrides is None else overrides.get(key, choices)
        primitives.append(SimpleNamespace(
            id=key, replacements=tuple(sorted(replacements))))
    return [SimpleNamespace(id="draw-group-0", primitives=primitives)]

class _Replay:
    def __init__(self, rgb, inventory=(), masks=None, matches=("heart-RedHeartFull",)):
        self.model_rgb = rgb
        self.inventory = inventory
        self.masks = {} if masks is None else dict(masks)
        self.matches = matches
        self.ablate_error = None
        self.match_error = None
        self.ablate_calls = []
        self.match_calls = []
        self.payload_sizes = []

    def ablate_primitives(self, *primitive_ids):
        self.ablate_calls.append(primitive_ids)
        if self.ablate_error is not None:
            raise self.ablate_error
        key, = primitive_ids
        mask = self.masks[key]
        return mask, mask

    def matching_candidates(self, primitive, input_id, model_input):
        self.match_calls.append((primitive, input_id))
        if self.match_error is not None:
            raise self.match_error
        payload = model_input(self.model_rgb)
        self.payload_sizes.append(len(payload))
        return self.matches

def _slots_fixture(templates, tiles, *, draw=21, matches=("heart-RedHeartFull",),
                   hearts=None, rgb=None, inventory=None, masks=None):
    rgb = _paint(templates, tiles) if rgb is None else rgb
    hearts = _hearts(tiles) if hearts is None else hearts
    if inventory is None:
        inventory = _inventory(draw, [tile["first"] for tile in tiles], _CHOICES)
    if masks is None:
        masks = {
            primitive_id(tile["draw"], tile["first"], 2): _box_mask(tile["box_px"])
            for tile in tiles
        }
    replay = _Replay(rgb, inventory, masks, matches)
    draws = [{"triangles": 0}] * (draw + 1)
    draws[draw] = {"triangles": 2 * len(tiles)}
    evidence = SimpleNamespace(row={"frame_uid": "test-frame"},
                               snapshot={"draws": draws, "resources": []})
    return evidence, replay, hearts, rgb

class _SlotCounterexampleTests(unittest.TestCase):
    def setUp(self):
        self.templates = _templates()

    def test_every_plain_slot_count_including_reverse_draw_order_is_accepted(self):
        for count in range(1, 7):
            with self.subTest(count=count):
                tiles = _tiles(range(count), reverse=count % 2 == 1)
                evidence, replay, hearts, _ = _slots_fixture(self.templates, tiles)
                values = hud._slots(
                    evidence, replay, self.templates, hearts, 21)
                self.assertEqual(values, [{"type": "red", "fill": "full"}] * count)
                keys = {
                    primitive_id(tile["draw"], tile["first"], 2)
                    for tile in tiles
                }
                self.assertEqual(len(replay.ablate_calls), count)
                self.assertEqual({call[0] for call in replay.ablate_calls}, keys)
                self.assertEqual(len(replay.match_calls), count)
                self.assertEqual({call[0] for call in replay.match_calls}, keys)
                self.assertTrue(all(call[1] == "health" for call in replay.match_calls))
                self.assertEqual(replay.payload_sizes, [_CROP_BYTES] * count)

    def test_plain_heart_evidence_and_pixel_tampering_reject(self):
        tiles = _tiles(range(3))
        evidence, replay, hearts, rgb = _slots_fixture(self.templates, tiles)

        unresolved = _hearts(tiles, status="unresolved", reason="sealed_reject")
        with self.assertRaisesRegex(ReplayError, "AL-HUD-01.*hearts_unresolved"):
            hud._slots(evidence, replay, self.templates, unresolved, 21)

        for bad_rgb in (rgb[:-3], None):
            with self.subTest(kind=type(bad_rgb).__name__):
                replay.model_rgb = bad_rgb
                with self.assertRaisesRegex(ReplayError, "AL-HUD-01.*invalid_rgb"):
                    hud._slots(evidence, replay, self.templates, hearts, 21)
        replay.model_rgb = rgb

        painted = np.frombuffer(rgb, np.uint8).reshape(480, 854, 3).copy()
        painted[34, 122, 0] ^= 1
        replay.model_rgb = painted.tobytes()
        with self.assertRaisesRegex(ReplayError, "AL-HUD-01.*final_rgb_mismatch"):
            hud._slots(evidence, replay, self.templates, hearts, 21)
        replay.model_rgb = rgb

        trimmed = _hearts(tiles[:-1])
        with self.assertRaisesRegex(ReplayError, "AL-HUD-01.*unreported_heart"):
            hud._slots(evidence, replay, self.templates, trimmed, 21)

        with self.assertRaisesRegex(ReplayError, "AL-HUD-01.*no_heart_tiles"):
            hud._slots(evidence, replay, self.templates, _hearts([]), 21)

        for bad_tiles, message in (
            ([{**tiles[0], "box_px": [121, 32, 153, 64]}, tiles[1], tiles[2]],
             "outside_plain_layout"),
            (_tiles([0, 2]), "missing_slot"),
            (_tiles([0], animation="GoldHeartOverlay"), "unsupported_animation"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(
                    ReplayError, "AL-HUD-01.*" + message):
                b_ev, b_replay, b_hearts, _ = _slots_fixture(self.templates, bad_tiles)
                hud._slots(b_ev, b_replay, self.templates, b_hearts, 21)

    def test_inventory_and_comparison_candidate_set_must_be_exact(self):
        tiles = _tiles([0])
        for name, mutate in (
            ("missing_primitive", lambda replay: setattr(
                replay, "inventory",
                _inventory(21, [], _CHOICES, omit={primitive_id(21, 0, 2)}))),
            ("missing_choice", lambda replay: setattr(
                replay, "inventory",
                _inventory(21, [0], _CHOICES,
                           overrides={primitive_id(21, 0, 2):
                                      _CHOICES - {"heart-BlueHeartHalf"}}))),
            ("extra_choice", lambda replay: setattr(
                replay, "inventory",
                _inventory(21, [0], _CHOICES,
                           overrides={primitive_id(21, 0, 2):
                                      _CHOICES | {"heart-Extra"}}))),
            ("wrong_draw", lambda replay: setattr(
                replay, "inventory",
                _inventory(22, [0], _CHOICES))),
        ):
            with self.subTest(case=name):
                evidence, replay, hearts, _ = _slots_fixture(self.templates, tiles)
                mutate(replay)
                with self.assertRaisesRegex(
                        ReplayError,
                        "AL-HUD-01.*unsupported heart tile or incomplete comparison set"):
                    hud._slots(evidence, replay, self.templates, hearts, 21)

        bad_templates = deepcopy(self.templates)
        bad_templates["animations"]["BlueHeartHalf"]["size"] = [32, 32]
        evidence, replay, hearts, _ = _slots_fixture(self.templates, tiles)
        with self.assertRaisesRegex(
                ReplayError, "AL-HUD-01.*unsupported heart tile or incomplete comparison set"):
            hud._slots(evidence, replay, bad_templates, hearts, 21)
    def test_slot_order_draw_and_triangle_inventory_counterexamples(self):
        tiles = _tiles([0, 1]); evidence, replay, _, _ = _slots_fixture(self.templates, tiles)
        slot = {"draw": 21, "first": 0, "box_px": _box(0), "animation": "RedHeartFull", "slot": 0}
        def rejects(slots, message):
            with patch.object(hud, "inspect_plain_hearts", return_value={"status": "candidate", "reason": "mock", "slots": slots}), \
                    self.assertRaisesRegex(ReplayError, message):
                hud._slots(evidence, replay, self.templates, _hearts(tiles), 21)
        bad_inv, bad_tile = ("AL-HUD-01.*incomplete heart draw inventory", "AL-HUD-01.*unsupported heart tile or incomplete comparison set")
        for slots in ([], [{**slot, "first": 2 * i, "slot": i} for i in range(7)],
                      [{**slot, "draw": 20}], [{**slot, "first": 4}],
                      [slot, {**slot, "slot": 1}], [{**slot, "first": 1}]):
            rejects(slots, bad_inv)
        evidence.snapshot["draws"][21]["triangles"] = 3; rejects([slot], bad_inv)
        evidence.snapshot["draws"][21]["triangles"] = 2
        for broken in ({**slot, "slot": 1}, {**slot, "animation": "BlueHeartHalf"}):
            rejects([broken], bad_tile)
        mixed = _tiles([0, 1]); mixed[1]["draw"] = 22
        inventory = [SimpleNamespace(id="draw-group-0", primitives=[SimpleNamespace(
            id=primitive_id(t["draw"], t["first"], 2), replacements=tuple(sorted(_CHOICES))) for t in mixed])]
        masks = {primitive_id(t["draw"], t["first"], 2): _box_mask(t["box_px"]) for t in mixed}
        ev, rp, hearts, _ = _slots_fixture(self.templates, mixed, inventory=inventory, masks=masks)
        with self.assertRaisesRegex(ReplayError, bad_inv):
            hud._slots(ev, rp, self.templates, hearts, 21)
    def test_contribution_crop_and_candidate_match_counterexamples(self):
        tiles = _tiles([0])
        slot = {
            "draw": 21, "first": 0, "box_px": _box(0),
            "animation": "RedHeartFull", "slot": 0,
        }
        for name, box in (
            ("left_of_crop", [100, 32, 132, 64]),
            ("above_crop", [120, 16, 152, 48]),
            ("right_of_crop", [320, 32, 352, 64]),
            ("below_crop", [120, 120, 152, 152]),
        ):
            visual = {"status": "candidate", "reason": "mock",
                      "slots": [{**slot, "box_px": box}]}
            evidence, replay, hearts, _ = _slots_fixture(self.templates, tiles)
            with (
                self.subTest(case=name),
                patch.object(hud, "inspect_plain_hearts", return_value=visual),
                self.assertRaisesRegex(
                    ReplayError, "AL-HUD-01.*absent or displaced health crop contribution"),
            ):
                hud._slots(evidence, replay, self.templates, hearts, 21)

        def with_outside(mask):
            result = mask.copy()
            result[100, 200] = True
            return result

        for name, mutate_mask in (
            ("empty", lambda mask: np.zeros_like(mask)),
            ("outside_box", with_outside),
            ("displaced", lambda mask: _shifted_mask()),
        ):
            with self.subTest(mask=name):
                evidence, replay, hearts, _ = _slots_fixture(self.templates, tiles)
                key = primitive_id(21, 0, 2)
                replay.masks[key] = mutate_mask(_box_mask(_box(0)))
                with self.assertRaisesRegex(
                        ReplayError, "AL-HUD-01.*absent or displaced health crop contribution"):
                    hud._slots(evidence, replay, self.templates, hearts, 21)

        for matches in (
            (),
            ("heart-BlueHeartHalf",),
            ("heart-RedHeartFull", "heart-GoldHeartOverlay"),
            ("heart-RedHeartFull", "heart-RedHeartFull"),
        ):
            with self.subTest(matches=matches):
                evidence, replay, hearts, _ = _slots_fixture(
                    self.templates, tiles, matches=matches)
                with self.assertRaisesRegex(
                        ReplayError, "AL-HUD-01.*ambiguous or conflicting visible heart"):
                    hud._slots(evidence, replay, self.templates, hearts, 21)

        evidence, replay, hearts, _ = _slots_fixture(self.templates, tiles)
        replay.ablate_error = ReplayError("AL-RPL-01", "restore failed")
        with self.assertRaises(ReplayError) as error:
            hud._slots(evidence, replay, self.templates, hearts, 21)
        self.assertEqual((error.exception.rule_id, error.exception.detail),
                         ("AL-RPL-01", "restore failed"))

        evidence, replay, hearts, _ = _slots_fixture(self.templates, tiles)
        replay.match_error = ReplayError("AL-RPL-04", "no replacement matched")
        with self.assertRaises(ReplayError) as error:
            hud._slots(evidence, replay, self.templates, hearts, 21)
        self.assertEqual((error.exception.rule_id, error.exception.detail),
                         ("AL-RPL-04", "no replacement matched"))

def _shifted_mask():
    mask = np.zeros((480, 854), bool)
    mask[33:65, 120:152] = True
    return mask

class _LabelAndLeafTests(unittest.TestCase):
    def test_every_heart_count_has_exact_json_and_leaf_conclusions(self):
        schema = json.loads((_ROOT / "schema/model_output.schema.json").read_text(
            encoding="utf-8"))
        health_schema = schema["definitions"]["health"]
        heart_schema = schema["definitions"]["heartSlot"]
        for count in (1, 6):
            with self.subTest(count=count):
                values = [{"type": "red", "fill": "full"} for _ in range(count)]
                result = hud._labels(values)
                self.assertEqual(result.labels, {"hud": {"health": {
                    "visible": True, "hearts": values, "eternal_heart": False,
                    "gold_heart": False, "extra_lives": 0, "secondary": None}}})
                health = result.labels["hud"]["health"]
                self.assertEqual(set(health), set(health_schema["required"]))
                self.assertEqual(set(health["hearts"][0]), set(heart_schema["required"]))
                self.assertEqual(result.leaves, expected_leaves(count))
                self.assertEqual(
                    validate_labels(result, frozenset(expected_leaves(count))),
                    validate_labels(result, frozenset(result.leaves)))

def expected_leaves(count):
    leaves = {
        "/hud/health/" + key: LeafConclusion("VALUE", "AL-HUD-07")
        for key in ("visible", "gold_heart", "eternal_heart")
    }
    leaves["/hud/health/extra_lives"] = LeafConclusion("VALUE", "AL-HUD-08")
    leaves["/hud/health/secondary"] = LeafConclusion(
        "NA", "AL-HUD-01", "single_health_bar")
    for index in range(count):
        for key in ("type", "fill"):
            leaves[f"/hud/health/hearts/{index}/{key}"] = LeafConclusion(
                "VALUE", "AL-HUD-01")
    return leaves

class _HealthRuleTests(unittest.TestCase):
    def setUp(self):
        self.templates = _templates()
        self.trace = b"IVG1-trace"
        self.draws = []
        self.hearts_result = _hearts(_tiles(range(3)))
        self.floor = {"status": "matched"}
        self.materials = {"draws": []}
        self.layout_result = (11, 8, 9)
        self.geometry_calls = []
        self.enterContext(patch.object(
            hud, "heart_templates", return_value=self.templates))
        self.enterContext(patch.object(
            hud, "heart_index", return_value=object()))
        self.enterContext(patch.object(
            hud, "upload_index", return_value={}))
        self.enterContext(patch.object(
            hud, "replay_stream", side_effect=lambda evidence: self.trace))
        self.enterContext(patch.object(
            hud, "inspect_floor", side_effect=lambda trace, draws, obs: self.floor))
        self.enterContext(patch.object(
            hud, "material_report",
            side_effect=lambda trace, draws, uploads, floor: self.materials))
        self.enterContext(patch.object(
            hud, "check_layout", side_effect=lambda materials, floor, **kw: self.layout_result))
        self.enterContext(patch.object(
            hud, "check_geometry",
            side_effect=lambda *args: self.geometry_calls.append(args)))
        self.enterContext(patch.object(
            hud, "inspect_hearts",
            side_effect=lambda atlas, trace, draws, uploads: self.hearts_result))
        self.rule = hud.health_rule(Path("."), {})
        self.labeler = self.rule.new_labeler()

    def _fixture(self, count=3, *, columns=None, draw=21, direct=_MISSING,
                 character=0, hearts=None, tiles=None, rgb=None):
        self.draws = [{"triangles": 0}] * (draw + 1)
        if tiles is None:
            tiles = _tiles(range(count) if columns is None else columns, draw=draw)
        self.draws[draw] = {"triangles": 2 * len(tiles)}
        self.layout_result = (draw - 10, 8, 9)
        self.hearts_result = _hearts(tiles) if hearts is None else hearts
        if rgb is None:
            rgb = _paint(self.templates, tiles)
        direct_values = {} if direct is _MISSING else direct
        external = {} if character is _MISSING else {
            "player_character_id": character}
        evidence = SimpleNamespace(
            row={"frame_uid": "test-frame"},
            environment={},
            snapshot={"draws": self.draws, "resources": []},
            observation={
                "external_values": external,
                "offline_candidates": {},
                "direct_values": direct_values,
            })
        inventory = _inventory(draw, [tile["first"] for tile in tiles], _CHOICES)
        masks = {
            primitive_id(tile["draw"], tile["first"], 2): _box_mask(tile["box_px"])
            for tile in tiles
        }
        replay = _Replay(rgb, inventory, masks)
        return evidence, replay

    def test_rule_accepts_plain_health_and_validator_returns_required_leaves(self):
        for count in (1, 3, 6):
            with self.subTest(count=count):
                evidence, replay = self._fixture(count)
                result = self.labeler(evidence, replay)
                self.assertEqual(
                    result.labels["hud"]["health"]["hearts"],
                    [{"type": "red", "fill": "full"}] * count)
                self.assertEqual(result.leaves, expected_leaves(count))
                self.assertEqual(replay.payload_sizes, [_CROP_BYTES] * count)
                self.assertEqual(len(replay.ablate_calls), count)
                self.assertEqual(len(replay.match_calls), count)
                required = self.rule.validator(evidence, replay, result)
                self.assertEqual(required, frozenset(expected_leaves(count)))
                self.assertEqual(replay.payload_sizes, [_CROP_BYTES] * (2 * count))
                self.assertEqual(len(replay.ablate_calls), 2 * count)
                self.assertEqual(len(replay.match_calls), 2 * count)
                self.assertTrue(self.geometry_calls)

    def test_direct_extra_lives_missing_or_zero_matches_plain_absence(self):
        for direct in (_MISSING, {}, {"extra_lives": None}, {"extra_lives": 0},
                       {"coins": 0, "bombs": 1, "keys": 0, "extra_lives": 0}):
            with self.subTest(direct=direct):
                evidence, replay = self._fixture(3, direct=direct)
                result = self.labeler(evidence, replay)
                self.assertEqual(result.labels["hud"]["health"]["extra_lives"], 0)
                self.assertEqual(
                    result.leaves["/hud/health/extra_lives"],
                    LeafConclusion("VALUE", "AL-HUD-08"))
                self.assertEqual(self.rule.validator(evidence, replay, result),
                                 frozenset(expected_leaves(3)))

        for value in (1, 2, -1, True, False, 0.0, "0", [], {}):
            with self.subTest(conflict=value):
                evidence, replay = self._fixture(3, direct={"extra_lives": value})
                with self.assertRaisesRegex(
                        ReplayError, "AL-HUD-08.*life counter conflicts"):
                    self.labeler(evidence, replay)
                self.assertEqual(replay.ablate_calls, [])
                self.assertEqual(replay.match_calls, [])

    def test_unsupported_character_layouts_reject_before_slot_reads(self):
        for character in (_MISSING, None, 0.0, False, True, "0", 1, 18, 25, 36):
            with self.subTest(character=character):
                evidence, replay = self._fixture(3, character=character)
                with self.assertRaisesRegex(
                        ReplayError, "AL-HUD-01.*unsupported health layout"):
                    self.labeler(evidence, replay)
                self.assertEqual(replay.ablate_calls, [])
                self.assertEqual(replay.match_calls, [])

    def test_validator_rejects_label_and_leaf_tampering_independently(self):
        evidence, replay = self._fixture(2)
        result = self.labeler(evidence, replay)

        def label_edit(path, value):
            def mutate(item):
                node = item.labels["hud"]["health"]
                *parents, leaf = path
                for key in parents:
                    node = node[key]
                node[leaf] = value
            return mutate

        label_edits = (
            label_edit(["visible"], False),
            label_edit(["hidden"], True),
            label_edit(["eternal_heart"], True),
            label_edit(["gold_heart"], True),
            label_edit(["extra_lives"], 1),
            label_edit(["secondary"], {"hearts": [], "eternal_heart": False,
                                       "gold_heart": False}),
            label_edit(["hearts", 0, "type"], "soul"),
            label_edit(["hearts", 0, "fill"], "half"),
            lambda item: item.labels["hud"]["health"]["hearts"].append(
                {"type": "red", "fill": "full"}),
            lambda item: item.labels["hud"]["health"]["hearts"].pop(),
            lambda item: item.labels["hud"].update({"extra": None}),
            lambda item: item.labels.update({"extra": None}),
        )
        leaf_edits = (
            lambda item: item.leaves.__setitem__(
                "/hud/health/visible", LeafConclusion("UNK", "AL-HUD-07", "hidden")),
            lambda item: item.leaves.__setitem__(
                "/hud/health/extra_lives", LeafConclusion("VALUE", "AL-HUD-01")),
            lambda item: item.leaves.__setitem__(
                "/hud/health/hearts/0/type", LeafConclusion("VALUE", "AL-HUD-07")),
            lambda item: item.leaves.pop("/hud/health/secondary"),
            lambda item: item.leaves.__setitem__(
                "/hud/health/extra", LeafConclusion("VALUE", "AL-HUD-01")),
        )
        for index, mutate in enumerate((*label_edits, *leaf_edits)):
            with self.subTest(case=index):
                altered = deepcopy(result)
                mutate(altered)
                with self.assertRaisesRegex(
                        ReplayError, "AL-HUD-01.*health labels differ"):
                    self.rule.validator(evidence, replay, altered)

    def test_validator_rechecks_changed_evidence_and_replay_tampering(self):
        evidence, replay = self._fixture(2)
        result = self.labeler(evidence, replay)
        self.assertEqual(self.rule.validator(evidence, replay, result),
                         frozenset(expected_leaves(2)))

        original_direct = evidence.observation["direct_values"]
        evidence.observation["direct_values"] = {"extra_lives": 1}
        with self.assertRaisesRegex(ReplayError, "AL-HUD-08"):
            self.rule.validator(evidence, replay, result)
        evidence.observation["direct_values"] = original_direct

        original_matches = replay.matches
        replay.matches = ("heart-RedHeartFull", "heart-BlueHeartHalf")
        with self.assertRaisesRegex(
                ReplayError, "AL-HUD-01.*ambiguous or conflicting"):
            self.rule.validator(evidence, replay, result)
        replay.matches = original_matches

        original_rgb = replay.model_rgb
        painted = np.frombuffer(original_rgb, np.uint8).reshape(480, 854, 3).copy()
        painted[34, 122, 0] ^= 1
        replay.model_rgb = painted.tobytes()
        with self.assertRaisesRegex(ReplayError, "AL-HUD-01.*final_rgb_mismatch"):
            self.rule.validator(evidence, replay, result)
        replay.model_rgb = original_rgb

        original_draws = evidence.snapshot["draws"][21]["triangles"]
        evidence.snapshot["draws"][21]["triangles"] = 1
        with self.assertRaisesRegex(
                ReplayError, "AL-HUD-01.*incomplete heart draw inventory"):
            self.rule.validator(evidence, replay, result)
        evidence.snapshot["draws"][21]["triangles"] = original_draws

        original_inventory = replay.inventory
        replay.inventory = _inventory(21, [0], _CHOICES, omit={primitive_id(21, 2, 2)})
        with self.assertRaisesRegex(
                ReplayError, "AL-HUD-01.*unsupported heart tile or incomplete"):
            self.rule.validator(evidence, replay, result)
        replay.inventory = original_inventory

        original_character = evidence.observation["external_values"]["player_character_id"]
        evidence.observation["external_values"]["player_character_id"] = 25
        with self.assertRaisesRegex(ReplayError, "AL-HUD-01.*unsupported health layout"):
            self.rule.validator(evidence, replay, result)
        evidence.observation["external_values"]["player_character_id"] = original_character

        self.assertEqual(self.rule.validator(evidence, replay, result),
                         frozenset(expected_leaves(2)))
