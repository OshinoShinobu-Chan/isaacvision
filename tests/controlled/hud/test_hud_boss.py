from __future__ import annotations

import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from isaacvision.controlled.hud import hud_boss as boss
from isaacvision.controlled.hud import hud_empty as hud
from isaacvision.dataset.replay import (
    LeafConclusion,
    ReplayError,
    TaskLabels,
    validate_labels,
)

_TASK = "TG-2F-BOSS-BAR"
_VISIBLE = "AL-HUD-06"
_WAVE = "AL-HUD-08"
_BOX = (854, 480)
_TOP = (285, 26, 547, 66)
_BOTTOM = (285, 410, 547, 450)

def _quads():
    return {
        0: [(694, 32, 822, 160)],
        1: [(698, 36, 796, 122)],
        2: [(40, 88, 72, 120)],
        3: [(66, 92, 80, 122), (90, 92, 118, 122)],
        4: [(40, 112, 72, 144)],
        5: [(66, 116, 80, 146), (90, 116, 118, 146)],
        6: [(40, 136, 72, 168)],
        7: [(66, 140, 80, 170), (90, 140, 118, 170)],
        8: [(48, 168, 80, 200)],
        9: [(120, 32, 152, 64), (144, 32, 176, 64), (168, 32, 200, 64)],
    }

def _box_mask(box):
    left, top, right, bottom = box
    mask = np.zeros((_BOX[1], _BOX[0]), bool)
    mask[top:bottom, left:right] = True
    return mask

def _evidence(*, character=0, external_extra=None, **overrides):
    obs = {
        "hud": {"character": 0},
        "hud_visible": True,
        "paused": False,
        "player_dead": False,
        "controls_enabled": True,
        "accepts_controls": True,
        "greedy": False,
        "players": 1,
        "hud_offset": 1.0,
        "binding": "egl-swap-mailbox-v1",
        "bind_token": "a" * 64,
        "untagged_sha256": "b" * 64,
        "render_ordinal": 2,
        "frame": 75,
        "tick": 0,
    }
    obs.update(overrides.pop("offline", {}))
    if "hud_character" in overrides:
        obs["hud"]["character"] = overrides.pop("hud_character")
    external = {} if character is None else {"player_character_id": character}
    if external_extra:
        external.update(external_extra)
    observation = {
        "external_values": external,
        "direct_values": {},
        "offline_candidates": obs,
        "input_preflight": {"format": "iv-x11-input/1"},
    }
    observation.update(overrides.pop("observation", {}))
    row = {"frame_uid": "test-frame", "bind_token": "a" * 64,
           "pixels_sha256": "b" * 64}
    row.update(overrides.pop("row", {}))
    evidence = SimpleNamespace(
        row=row,
        observation=observation,
        snapshot=overrides.pop("snapshot", {"draws": [], "resources": []}),
        environment=overrides.pop("environment", {}),
    )
    if overrides:
        raise TypeError(f"unused fixture overrides: {sorted(overrides)}")
    return evidence

class _Replay:
    def __init__(self, masks, *, error=None):
        self.masks = dict(masks)
        self.calls = []
        self.error = error

    def ablate_primitives(self, *keys):
        self.calls.append(keys)
        if self.error is not None:
            raise self.error
        key, = keys
        mask = self.masks[key]
        return mask, mask

def _draws(quads):
    draws = [{"triangles": 0}] * 24
    for slot, rects in quads.items():
        draws[14 + slot] = {"triangles": 2 * len(rects)}
    return draws

class _LabelTests(unittest.TestCase):
    def test_hidden_bar_labels_are_schema_complete_with_expected_leaf_rules(self):
        result = boss._labels()
        bar = result.labels["hud"]["boss_health_bar"]
        self.assertEqual(tuple(bar), (
            "visible", "style", "position", "fill", "wave_current", "wave_total"))
        self.assertIs(bar["visible"], False)
        for key in ("style", "position", "fill", "wave_current", "wave_total"):
            self.assertIsNone(bar[key])
        base = "/hud/boss_health_bar/"
        self.assertEqual(result.leaves, {
            base + "visible": LeafConclusion("VALUE", _VISIBLE),
            base + "style": LeafConclusion("NA", _VISIBLE, "no_visible_boss_bar"),
            base + "position": LeafConclusion("NA", _VISIBLE, "no_visible_boss_bar"),
            base + "fill": LeafConclusion("NA", _VISIBLE, "no_visible_boss_bar"),
            base + "wave_current": LeafConclusion("NA", _WAVE, "no_visible_boss_bar"),
            base + "wave_total": LeafConclusion("NA", _WAVE, "no_visible_boss_bar"),
        })
        self.assertEqual(len(result.leaves), 6)
        validate_labels(result, frozenset(result.leaves))

class _ContextTests(unittest.TestCase):

    def test_rejects_unsupported_character_hud_and_state_context(self):
        cases = {
            "missing_character": _evidence(character=None),
            "false_character": _evidence(character=False),
            "float_character": _evidence(character=0.0),
            "other_character": _evidence(character=18),
            "mismatched_hud_character": _evidence(hud_character=25),
            "hidden_hud": _evidence(offline={"hud_visible": False}),
            "missing_hud_visible": _evidence(offline={"hud_visible": None}),
            "paused": _evidence(offline={"paused": True}),
            "dead": _evidence(offline={"player_dead": True}),
            "controls_off": _evidence(offline={"controls_enabled": False}),
            "accepts_off": _evidence(offline={"accepts_controls": False}),
            "greed": _evidence(offline={"greedy": True}),
            "two_players": _evidence(offline={"players": 2}),
            "bool_players": _evidence(offline={"players": True}),
            "bad_offset": _evidence(offline={"hud_offset": 0.0}),
            "bool_offset": _evidence(offline={"hud_offset": True}),
            "bad_binding": _evidence(offline={"binding": "other"}),
            "bad_token": _evidence(offline={"bind_token": "c" * 64}),
            "bad_pixels": _evidence(offline={"untagged_sha256": "c" * 64}),
            "screen_false": _evidence(external_extra={"screen_playable": False}),
            "screen_none": _evidence(external_extra={"screen_playable": None}),
            "screen_int": _evidence(external_extra={"screen_playable": 1}),
            "position_int": _evidence(external_extra={"boss_hp_on_bottom": 1}),
            "position_int_zero": _evidence(external_extra={"boss_hp_on_bottom": 0}),
            "position_text": _evidence(external_extra={"boss_hp_on_bottom": "bottom"}),
        }
        for name, evidence in cases.items():
            with self.subTest(name=name), self.assertRaisesRegex(ReplayError, _VISIBLE):
                boss._context(evidence)

class _GeometryTests(unittest.TestCase):
    def test_exact_whitelist_quads_and_both_real_boss_crops_pass(self):
        quads = _quads()
        hud.check_quads(quads, _VISIBLE)
        rois = boss._boss_rois("test-frame")
        self.assertEqual(set(rois), {
            "boss_health_bar_top", "boss_health_bar_bottom"})
        self.assertEqual(rois["boss_health_bar_top"], _TOP)
        self.assertEqual(rois["boss_health_bar_bottom"], _BOTTOM)
        self.assertEqual(rois["boss_health_bar_top"][2] - rois["boss_health_bar_top"][0], 262)
        self.assertEqual(rois["boss_health_bar_top"][3] - rois["boss_health_bar_top"][1], 40)
        self.assertEqual(rois["boss_health_bar_bottom"][2] - rois["boss_health_bar_bottom"][0], 262)
        self.assertEqual(rois["boss_health_bar_bottom"][3] - rois["boss_health_bar_bottom"][1], 40)
        for name, roi in rois.items():
            self.assertTrue(all(
                not hud.overlaps(rect, roi)
                for rects in quads.values() for rect in rects), name)
        hud._check_rect_crops(quads, rois, _TASK, _VISIBLE)

    def test_displaced_or_extra_hud_geometry_rejects(self):
        quads = _quads()
        quads[0] = [(694, 33, 822, 160)]
        with self.assertRaisesRegex(ReplayError, "displaced HUD layer"):
            hud.check_quads(quads, _VISIBLE)
        rois = boss._boss_rois("test-frame")
        for name, roi in rois.items():
            with self.subTest(position=name):
                bad = _quads()
                bad[0] = [(694, 32, 822, 160)]
                # Move one whitelisted HUD rectangle over the Boss crop.
                bad[2] = [tuple(roi)]
                with self.assertRaisesRegex(
                        ReplayError, r"unexpected HUD layer 2 in .*crop"):
                    hud._check_rect_crops(bad, rois, _TASK, _VISIBLE)
    def test_invalid_boss_crop_reference_or_geometry_rejects(self):
        with patch.object(boss, "hud_crop_index", side_effect=ValueError("bad")), \
                self.assertRaisesRegex(ReplayError, _VISIBLE + ".*invalid Boss bar crop"):
            boss._boss_rois("test-frame")
        with patch.object(boss, "hud_crop_index", return_value={"roi_px": [-1, 0, 10, 10]}), \
                self.assertRaisesRegex(ReplayError, "invalid Boss bar crop geometry"):
            boss._boss_rois("test-frame")
class _MaskTests(unittest.TestCase):
    def test_boss_masks_are_measured_clear_and_crop_or_escape_rejected(self):
        quads = _quads(); draws = _draws(quads)
        masks = {f"d{14 + slot}-t{2 * i}-n2": _box_mask(rect) for slot, rects in quads.items() for i, rect in enumerate(rects)}
        measured = hud.primitive_masks(_Replay(masks), draws, 13, _VISIBLE)
        rois = boss._boss_rois("test-frame")
        self.assertEqual(hud.check_mask_crops(measured, quads, rois, _TASK, _VISIBLE),
                         {"boss_health_bar_top": {}, "boss_health_bar_bottom": {}})
        slot_masks = lambda q: {slot: [(f"s{slot}-{i}", _box_mask(rect)) for i, rect in enumerate(rects)] for slot, rects in q.items()}
        bad_masks = slot_masks(quads); escaped = bad_masks[0][0][1].copy(); escaped[0, 0] = True
        bad_masks[0][0] = (bad_masks[0][0][0], escaped)
        with self.assertRaisesRegex(ReplayError, "exceeds whitelisted geometry"):
            hud.check_mask_crops(bad_masks, quads, rois, _TASK, _VISIBLE)
        for name, roi in rois.items():
            bad = _quads(); bad[2] = [tuple(roi)]
            with self.subTest(position=name), self.assertRaisesRegex(
                    ReplayError, r"unexpected HUD contribution in .*crop"):
                hud.check_mask_crops(slot_masks(bad), bad, rois, _TASK, _VISIBLE)
    def test_malformed_masks_slots_and_replay_errors_reject(self):
        quads = _quads()
        draws = _draws(quads)
        masks = {
            f"d{14 + slot}-t{2 * i}-n2": _box_mask(rect)
            for slot, rects in quads.items()
            for i, rect in enumerate(rects)
        }
        for malformed in (
            None,
            np.zeros((_BOX[1], _BOX[0]), np.uint8),
            np.zeros((_BOX[1] - 1, _BOX[0]), bool),
        ):
            broken = dict(masks)
            first = next(iter(broken))
            broken[first] = malformed
            with self.subTest(mask=type(malformed).__name__), self.assertRaisesRegex(
                    ReplayError, "invalid HUD ablation mask"):
                hud.primitive_masks(_Replay(broken), draws, 13, _VISIBLE)
        odd = _draws(quads)
        odd[23]["triangles"] = 5
        with self.assertRaisesRegex(ReplayError, "unpaired HUD primitives"):
            hud.primitive_masks(_Replay(masks), odd, 13, _VISIBLE)
        failure = ReplayError("AL-RPL-02", "backend ablate failed")
        with self.assertRaises(ReplayError) as caught:
            hud.primitive_masks(_Replay(masks, error=failure), draws, 13, _VISIBLE)
        self.assertIs(caught.exception, failure)

class _RuleTests(unittest.TestCase):
    def setUp(self):
        self.evidence = _evidence()
        self.quads = _quads()
        self.rois = boss._boss_rois("test-frame")

    def _proof(self):
        return {
            "task": _TASK,
            "rule": _VISIBLE,
            "trace": b"trace",
            "draws": _draws(self.quads),
            "grade": 13,
            "quads": self.quads,
            "rois": self.rois,
        }

    def _rules(self):
        with patch.object(boss, "upload_index", return_value={}) as upload:
            rule = boss.boss_rule(Path("."), {"marker": True})
        upload.assert_called_once_with({"marker": True})
        return rule

    def _inspect(self, evidence, replay, uploads):
        boss._context(evidence)
        return self._proof()

    def test_factory_validates_game_and_emits_complete_labels_with_recheck(self):
        with self.assertRaisesRegex(ValueError, "invalid game directory"):
            boss.boss_rule("not-a-path", {})
        rule = self._rules()
        replay = Mock()
        with patch.object(boss, "_inspect", side_effect=self._inspect):
            labeler = rule.new_labeler()
            self.assertIsNot(labeler, rule.new_labeler())
            result = labeler(self.evidence, replay)
            expected = boss._labels()
            self.assertEqual(result.labels, expected.labels)
            self.assertEqual(result.leaves, expected.leaves)
            required = rule.validator(self.evidence, replay, result)
            self.assertEqual(required, frozenset(result.leaves))
            self.assertEqual(
                validate_labels(result, required),
                validate_labels(expected, frozenset(expected.leaves)))

    def test_validator_rejects_label_leaf_and_context_tampering(self):
        rule = self._rules()
        replay = Mock()
        with patch.object(boss, "_inspect", side_effect=self._inspect):
            result = rule.new_labeler()(self.evidence, replay)
            bad = deepcopy(result)
            bad.labels["hud"]["boss_health_bar"]["visible"] = True
            bad.labels["hud"]["boss_health_bar"]["style"] = "normal"
            with self.assertRaisesRegex(ReplayError, _VISIBLE + ".*labels differ"):
                rule.validator(self.evidence, replay, bad)
            bad = deepcopy(result)
            bad.labels["hud"]["extra"] = None
            with self.assertRaisesRegex(ReplayError, _VISIBLE + ".*labels differ"):
                rule.validator(self.evidence, replay, bad)
            bad = deepcopy(result)
            bad.labels["hud"]["boss_health_bar"]["fill"] = 0.5
            with self.assertRaisesRegex(ReplayError, _VISIBLE + ".*labels differ"):
                rule.validator(self.evidence, replay, bad)
            bad = deepcopy(result)
            first = next(iter(bad.leaves))
            bad.leaves[first] = LeafConclusion("UNK", _VISIBLE, "unproven")
            with self.assertRaisesRegex(ReplayError, _VISIBLE + ".*labels differ"):
                rule.validator(self.evidence, replay, bad)
            bad = deepcopy(result)
            leaves = dict(bad.leaves)
            leaves.pop(next(iter(leaves)))
            bad = TaskLabels(bad.labels, leaves)
            with self.assertRaisesRegex(ReplayError, _VISIBLE + ".*labels differ"):
                rule.validator(self.evidence, replay, bad)
            with self.assertRaisesRegex(ReplayError, _VISIBLE + ".*labels differ"):
                rule.validator(self.evidence, replay, result.labels)
            bad = deepcopy(result)
            bad.leaves["/hud/boss_health_bar/wave_current"] = LeafConclusion(
                "NA", _VISIBLE, "wrong_leaf_rule")
            with self.assertRaisesRegex(ReplayError, _VISIBLE + ".*labels differ"):
                rule.validator(self.evidence, replay, bad)

        for changed, message in (
            (_evidence(character=18), "unsupported character layout"),
            (_evidence(offline={"hud_visible": False}), "unsupported HUD context"),
            (_evidence(offline={"paused": True}), "unsupported HUD context"),
            (_evidence(external_extra={"screen_playable": False}),
             "unsupported screen playable context"),
            (_evidence(external_extra={"boss_hp_on_bottom": 1}),
             "invalid boss health position setting"),
        ):
            with self.subTest(message=message), patch.object(
                    boss, "_inspect", side_effect=self._inspect):
                result = rule.new_labeler()(self.evidence, replay)
                with self.assertRaisesRegex(ReplayError, message):
                    rule.validator(changed, replay, result)
    def test_rule_propagates_backend_replay_failure(self):
        failure = ReplayError("AL-RPL-02", "backend replay failed")
        with patch.object(boss, "_proof", return_value=self._proof()), \
                self.assertRaises(ReplayError) as caught:
            self._rules().new_labeler()(self.evidence, _Replay({}, error=failure))
        self.assertIs(caught.exception, failure)
