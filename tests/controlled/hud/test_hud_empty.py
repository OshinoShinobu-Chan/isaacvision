"""Synthetic checks for empty basic HUD rules.

The cases pin context validation, the complete HUD whitelist geometry,
actual-crop attribution, schema-complete empty labels and strict per-leaf
validator rechecks.
"""

from __future__ import annotations

import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from isaacvision.controlled.hud import hud_empty as hud
from isaacvision.dataset.replay import (
    LeafConclusion,
    ReplayError,
    TaskLabels,
    validate_labels,
)

_ACTIVE = "TG-2B-ACTIVE"
_POCKET = "TG-2C-POCKET"
_TRINKET = "TG-2D-TRINKET"
_RULE = {_ACTIVE: "AL-HUD-02", _POCKET: "AL-HUD-03", _TRINKET: "AL-HUD-04"}
_BOX = (854, 480)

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

def _evidence(*, character=0, **overrides):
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
    observation = {
        "external_values": {} if character is None else {"player_character_id": character},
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
    def test_active_and_trinket_empty_arrays_are_value_leaves(self):
        active = hud.slot_labels(_ACTIVE)
        self.assertEqual(active.labels, {"hud": {"active_items": []}})
        self.assertEqual(active.leaves, {
            "/hud/active_items": LeafConclusion("VALUE", "AL-HUD-02"),
        })
        validate_labels(active, frozenset(active.leaves))

        trinket = hud.slot_labels(_TRINKET)
        self.assertEqual(trinket.labels,
                         {"hud": {"held_items": {"trinkets": []}}})
        self.assertEqual(trinket.leaves, {
            "/hud/held_items/trinkets": LeafConclusion("VALUE", "AL-HUD-04"),
        })
        validate_labels(trinket, frozenset(trinket.leaves))

    def test_pocket_has_fixed_four_absent_slots_with_na_nulls(self):
        result = hud.slot_labels(_POCKET)
        slots = result.labels["hud"]["pocket"]["slots"]
        self.assertEqual(len(slots), 4)
        required = (
            "slot", "present", "kind", "item_id", "card_id", "card_back",
            "rune_back", "pill", "charge_mode", "charge", "full",
            "overcharge", "extra_hud",
        )
        for index, slot in enumerate(slots):
            self.assertEqual(tuple(slot), required)
            self.assertEqual(slot["slot"], index)
            self.assertIs(slot["present"], False)
            for key in required[2:]:
                self.assertIsNone(slot[key])
            base = f"/hud/pocket/slots/{index}"
            for key in ("slot", "present"):
                self.assertEqual(result.leaves[f"{base}/{key}"],
                                 LeafConclusion("VALUE", "AL-HUD-03"))
            for key in required[2:]:
                leaf = result.leaves[f"{base}/{key}"]
                self.assertEqual(leaf.state, "NA")
                self.assertEqual(leaf.reason, "empty_pocket_slot")
                expected_rule = "AL-PRG-01" if key == "charge_mode" else "AL-HUD-03"
                self.assertEqual(leaf.rule_id, expected_rule)
        self.assertEqual(len(result.leaves), 4 * len(required))
        validate_labels(result, frozenset(result.leaves))

class _ContextTests(unittest.TestCase):

    def test_rejects_every_unsupported_character_and_hud_context(self):
        cases = {
            "missing_character": _evidence(character=None),
            "false_character": _evidence(character=False),
            "float_character": _evidence(character=0.0),
            "other_character": _evidence(character=18),
            "mismatched_hud_character": _evidence(hud_character=25),
            "hidden_hud": _evidence(offline={"hud_visible": False}),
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
        }
        for name, evidence in cases.items():
            with self.subTest(name=name), self.assertRaisesRegex(ReplayError, "AL-HUD-02"):
                hud.check_context(evidence, "AL-HUD-02")

class _GeometryTests(unittest.TestCase):
    def test_exact_whitelist_quads_and_measured_crop_overlaps_pass(self):
        quads = _quads()
        for task in (_ACTIVE, _POCKET, _TRINKET):
            with self.subTest(task=task):
                hud.check_quads(quads, _RULE[task])
                rois = hud._target_rois("test-frame", task, _RULE[task])
                hud._check_rect_crops(quads, rois, task, _RULE[task])

    def test_pocket_and_trinket_crops_admit_no_hud_rect(self):
        for task in (_POCKET, _TRINKET):
            rule = _RULE[task]
            rois = hud._target_rois("test-frame", task, rule)
            for name, roi in rois.items():
                with self.subTest(task=task, region=name):
                    bad = _quads()
                    bad[0] = [tuple(roi)]
                    with self.assertRaisesRegex(
                            ReplayError, "unexpected HUD layer 0 in .*crop"):
                        hud._check_rect_crops(bad, rois, task, rule)
    def test_displaced_counter_and_health_quads_reject(self):
        bad = _quads(); bad[0] = [(694, 33, 822, 160)]
        with self.assertRaisesRegex(ReplayError, "displaced HUD layer"):
            hud.check_quads(bad, "AL-HUD-02")
        for slot in (3, 5, 7):
            top = 92 + (slot - 3) * 12
            for rule, rects in (
                ("AL-HUD-03", [(65, top, 80, top + 30), (90, top, 118, top + 30)]),
                ("AL-HUD-04", [(66, top + 1, 80, top + 31), (90, top + 1, 118, top + 31)]),
            ):
                bad = _quads(); bad[slot] = rects
                with self.assertRaisesRegex(ReplayError, "unexpected counter geometry"):
                    hud.check_quads(bad, rule)
        hearts_cases = [[], [(112, 32, 144, 64)], [(120, 32, 151, 64)], [(120, 34, 152, 66)], [(120, 32, 152, 64)] * 2,
                        [(120 + 24 * (i % 6), 32 + 20 * (i // 6), 152 + 24 * (i % 6), 64 + 20 * (i // 6)) for i in range(25)]]
        for hearts in hearts_cases:
            bad = _quads(); bad[9] = hearts
            with self.assertRaisesRegex(ReplayError, "health|displaced health"):
                hud.check_quads(bad, "AL-HUD-02")
class _MaskTests(unittest.TestCase):
    def test_all_whitelisted_masks_are_measured_and_attributed(self):
        quads = _quads()
        draws = _draws(quads)
        masks = {
            f"d{14 + slot}-t{2 * i}-n2": _box_mask(rect)
            for slot, rects in quads.items()
            for i, rect in enumerate(rects)
        }
        replay = _Replay(masks)
        measured = hud.primitive_masks(replay, draws, 13, "AL-HUD-02")
        self.assertEqual(len(measured), 10)
        self.assertEqual([call[0] for call in replay.calls], sorted(masks))
        self.assertEqual(sum(len(entries) for entries in measured.values()), 15)
        for task in (_ACTIVE, _POCKET, _TRINKET):
            rule = _RULE[task]
            rois = hud._target_rois("test-frame", task, rule)
            contributions = hud.check_mask_crops(
                measured, quads, rois, task, rule)
            if task == _ACTIVE:
                self.assertEqual(set(contributions["active_primary"]), {2, 3, 9})
                self.assertEqual(set(contributions["active_items_top_left"]), {2, 3, 9})
                self.assertEqual(contributions["active_secondary"], {})
            else:
                self.assertTrue(all(not value for value in contributions.values()))
        del draws
    def test_mask_escape_and_unexpected_crop_contributions_reject(self):
        quads = _quads()
        slot_masks = lambda q: {slot: [(f"s{slot}-{i}", _box_mask(rect)) for i, rect in enumerate(rects)] for slot, rects in q.items()}
        rois = hud._target_rois("test-frame", _ACTIVE, "AL-HUD-02")
        masks = slot_masks(quads); escaped = masks[0][0][1].copy(); escaped[0, 0] = True
        masks[0][0] = (masks[0][0][0], escaped)
        with self.assertRaisesRegex(ReplayError, "exceeds whitelisted geometry"):
            hud.check_mask_crops(masks, quads, rois, _ACTIVE, "AL-HUD-02")
        for task in (_POCKET, _TRINKET):
            rule = _RULE[task]; target = hud._target_rois("test-frame", task, rule)
            _, roi = next(iter(target.items())); bad = _quads(); bad[0] = [tuple(roi)]
            with self.subTest(task=task), self.assertRaisesRegex(
                    ReplayError, r"unexpected HUD contribution in .*crop"):
                hud.check_mask_crops(slot_masks(bad), bad, target, task, rule)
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
                hud.primitive_masks(_Replay(broken), draws, 13, "AL-HUD-02")
        odd = _draws(quads)
        odd[23]["triangles"] = 5
        with self.assertRaisesRegex(ReplayError, "unpaired HUD primitives"):
            hud.primitive_masks(_Replay(masks), odd, 13, "AL-HUD-02")
        failure = ReplayError("AL-RPL-02", "backend ablate failed")
        with self.assertRaises(ReplayError) as caught:
            hud.primitive_masks(_Replay(masks, error=failure), draws, 13, "AL-HUD-02")
        self.assertIs(caught.exception, failure)

class _RuleTests(unittest.TestCase):
    def setUp(self):
        self.evidence = _evidence()
        self.quads = _quads()
        self.rois = {
            task: hud._target_rois("test-frame", task, _RULE[task])
            for task in (_ACTIVE, _POCKET, _TRINKET)
        }

    def _proof(self, task):
        return {
            "task": task,
            "rule": _RULE[task],
            "trace": b"trace",
            "draws": _draws(self.quads),
            "grade": 13,
            "quads": self.quads,
            "rois": self.rois[task],
        }

    def _rules(self):
        with patch.object(hud, "upload_index", return_value={}) as upload:
            rules = hud.empty_rules(Path("."), {"marker": True})
        upload.assert_called_once_with({"marker": True})
        self.assertEqual(set(rules), {_ACTIVE, _POCKET, _TRINKET})
        return rules

    def test_factory_rules_emit_complete_labels_and_validator_rechecks(self):
        rules = self._rules()
        replay = Mock()
        for task, rule in rules.items():
            with self.subTest(task=task), patch.object(
                    hud, "inspect_slots", side_effect=self._inspect):
                labeler = rule.new_labeler()
                self.assertIsNot(labeler, rule.new_labeler())
                result = labeler(self.evidence, replay)
                self.assertEqual(result.labels, hud.slot_labels(task).labels)
                self.assertEqual(result.leaves, hud.slot_labels(task).leaves)
                required = rule.validator(self.evidence, replay, result)
                self.assertEqual(required, frozenset(result.leaves))
                self.assertEqual(
                    validate_labels(result, required),
                    validate_labels(hud.slot_labels(task), frozenset(result.leaves)))

    def _inspect(self, evidence, replay, uploads, task):
        hud.check_context(evidence, _RULE[task])
        return self._proof(task)

    def test_validator_rejects_label_leaf_and_context_tampering(self):
        rules = self._rules()
        replay = Mock()
        for task, rule in rules.items():
            with self.subTest(task=task), patch.object(
                    hud, "inspect_slots", side_effect=self._inspect):
                result = rule.new_labeler()(self.evidence, replay)
                bad = deepcopy(result)
                bad.labels["hud"]["extra"] = None
                with self.assertRaisesRegex(
                        ReplayError, f"{_RULE[task]}.*labels differ"):
                    rule.validator(self.evidence, replay, bad)
                bad = deepcopy(result)
                first_pointer = next(iter(bad.leaves))
                bad.leaves[first_pointer] = LeafConclusion(
                    "UNK", _RULE[task], "unproven")
                with self.assertRaisesRegex(
                        ReplayError, f"{_RULE[task]}.*labels differ"):
                    rule.validator(self.evidence, replay, bad)
                bad = deepcopy(result)
                leaves = dict(bad.leaves)
                leaves.pop(next(iter(leaves)))
                bad = TaskLabels(bad.labels, leaves)
                with self.assertRaisesRegex(
                        ReplayError, f"{_RULE[task]}.*labels differ"):
                    rule.validator(self.evidence, replay, bad)
                with self.assertRaisesRegex(
                        ReplayError, f"{_RULE[task]}.*labels differ"):
                    rule.validator(self.evidence, replay, result.labels)

        # Every task also re-checks same-frame context instead of trusting a
        # previously accepted result or observation inventory.
        for task, rule in rules.items():
            with self.subTest(context=task), patch.object(
                    hud, "inspect_slots", side_effect=self._inspect):
                result = rule.new_labeler()(self.evidence, replay)
                changed = _evidence(character=18)
                with self.assertRaisesRegex(
                        ReplayError, "unsupported character layout"):
                    rule.validator(changed, replay, result)
                changed = _evidence(offline={"hud_visible": False})
                with self.assertRaisesRegex(ReplayError, "unsupported HUD context"):
                    rule.validator(changed, replay, result)
    def test_rule_propagates_backend_replay_failure(self):
        failure = ReplayError("AL-RPL-02", "backend replay failed")
        with patch.object(hud, "_hud_proof", return_value=self._proof(_ACTIVE)), \
                self.assertRaises(ReplayError) as caught:
            self._rules()[_ACTIVE].new_labeler()(self.evidence, _Replay({}, error=failure))
        self.assertIs(caught.exception, failure)
