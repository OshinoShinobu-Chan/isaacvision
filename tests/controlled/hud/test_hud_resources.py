"""Cross-check visible resource text, actual crops and complete task rejection."""

import json
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from isaacvision.controlled.hud import hud_passive
from isaacvision.controlled.hud import hud_resources as hud
from isaacvision.controlled.review import task_batch
from isaacvision.dataset.replay import (
    LeafConclusion,
    ReplayError,
    TaskLabels,
    TaskRule,
    validate_labels,
)


def _proof(bomb=2, key=1):
    counters = {"status": "candidate", "direct_bound": True, "reason": "checked",
                "rows": [{"field": name, "value": n, "draw": 11 + 2 * i}
                         for i, (name, n) in enumerate((("coins", 0), ("bombs", 7), ("keys", 1)))]}
    icons = {"status": "candidate", "values": {
        "golden_key": key == 3, "giga_bomb": bomb == 14,
        "golden_bomb": None if bomb == 14 else bomb == 6},
        "tiles": [{"row": name, "frame": frame, "draw": 10 + 2 * i}
                  for i, (name, frame) in enumerate((("coins", 0), ("bombs", bomb), ("keys", key)))]}
    return counters, icons

def _charge_proof(character, value=12, bomb=2, key=1):
    field = "soul_charges" if character == 18 else "blood_charges"
    special = 12 if character == 18 else 15
    counters = {"status": "candidate", "direct_bound": True, "reason": "checked",
                "rows": [{"field": name, "value": n, "draw": 11 + 2 * i}
                         for i, (name, n) in enumerate((
                             ("coins", 0), ("bombs", 7), ("keys", 1),
                             ("character_specific." + field, value)))]}
    icons = {"status": "candidate", "values": {
        "golden_key": key == 3, "giga_bomb": bomb == 14,
        "golden_bomb": None if bomb == 14 else bomb == 6},
        "tiles": [{"row": name, "frame": frame, "draw": 10 + 2 * i}
                  for i, (name, frame) in enumerate((
                      ("coins", 0), ("bombs", bomb), ("keys", key),
                      (field, special)))]}
    return counters, icons

class _CounterProofTests(unittest.TestCase):
    def setUp(self):
        hud_doc = {"character": 0, "coins": 0, "keys": 0, "bombs": 0}
        self.direct = {"coins": 0, "keys": 0, "bombs": 0}
        self.e = SimpleNamespace(
            observation={"direct_values": self.direct, "external_values": {"player_character_id": 0},
                         "offline_candidates": {"hud": hud_doc}}, snapshot={"draws": []},
            environment={"resource_counts": "iv-hud-counts/1"})
        self.rows, self.numbers, self.masks = [], {}, {}
        frame = np.zeros((480, 854, 3), np.uint8)
        for draw, name in enumerate(("coins", "bombs", "keys")):
            y = 92 + 24 * draw
            self.numbers[name] = {"status": "matched", "value": 0}
            self.rows.append({"field": name, "text": "00", "value": 0, "draw": draw,
                              "first": 0, "count": 4, "box_px": [66, y, 74, y + 4]})
            for i in range(2):
                mask = np.zeros((480, 854), bool)
                x = 66 + 4 * i
                mask[y:y+4, x:x+4] = True
                frame[mask] = 255
                self.masks[f"d{draw}-t{2*i}-n2"] = mask
        self.replay = Mock(model_rgb=frame.tobytes())
        self.replay.ablate_primitives.side_effect = lambda k: (None, self.masks[k])
        self.enterContext(patch.object(hud, "inspect_counters",
                                      return_value={"status": "candidate", "rows": self.rows}))

    def inspect(self):
        return hud.counter_evidence(
            self.e, self.replay, b"", {}, self.numbers,
            {"single_templates": {0: np.ones((4, 4), bool)}},
            {"glyphs": {"0": [0, 0, 2, 2, 0, 0, 2]}})

    def test_each_leading_zero_requires_its_own_visible_ink_and_direct_match(self):
        proof = self.inspect()
        self.assertTrue(proof["direct_bound"])
        self.assertEqual([g["white_pixels"] for r in proof["rows"] for g in r["glyphs"]], [16]*6)
        self.masks["d1-t0-n2"][116, 66] = False
        self.assertEqual(self.inspect()["status"], "unresolved")
        self.masks["d1-t0-n2"][116, 66] = True
        self.masks["d1-t0-n2"][0, 0] = True
        self.assertEqual(self.inspect()["status"], "unresolved")

    def test_legacy_unbound_count_does_not_pass_the_current_proof(self):
        self.e.environment.clear()
        self.assertEqual(self.inspect()["status"], "unresolved")
        self.direct.clear()
        proof = self.inspect()
        self.assertEqual(proof["status"], "candidate")
        self.assertFalse(proof["direct_bound"])
        with self.assertRaisesRegex(ReplayError, "AL-HUD-08"):
            hud._plain_labels(0, proof, _proof()[1])

    def test_bad_counts_hidden_fields_conflicts_and_missing_rows_reject(self):
        for changes in ({"coins": True}, {"keys": 1}, {"goldenbomb": 1}, {"keys": 0.0}):
            with self.subTest(changes=changes):
                self.e.observation["direct_values"] = self.direct | changes
                self.assertEqual(self.inspect()["status"], "unresolved")
        self.e.observation["direct_values"] = self.direct
        self.rows[1]["text"] = "0"
        self.assertEqual(self.inspect()["status"], "unresolved")
        self.rows[1]["text"] = "00"
        self.numbers["keys"]["status"] = "conflict"
        self.assertEqual(self.inspect()["status"], "unresolved")
        self.numbers["keys"]["status"] = "matched"
        self.rows.pop()
        self.assertEqual(self.inspect()["status"], "unresolved")

    def test_renderer_failure_is_not_a_template_rejection(self):
        self.replay.ablate_primitives.side_effect = ReplayError("AL-RPL-01", "broken restore")
        with self.assertRaisesRegex(ReplayError, "broken restore"):
            self.inspect()

class _ResourceProofTests(unittest.TestCase):
    def test_candidate_inventory_and_exact_input_are_required(self):
        tile = {"draw": 5, "first": 0, "row": "keys", "frame": 3, "box": [40, 136, 72, 168]}
        e = SimpleNamespace(row={"frame_uid": "abc"})
        mapped = {"d5-t0-n2": {"resource-1", "resource-3"}}
        mask = np.zeros((480, 854), bool)
        mask[144, 48] = True
        replay = Mock()
        replay.ablate_primitives.return_value = (mask, mask)
        replay.matching_candidates.return_value = ("resource-3",)
        result = hud._visible_tile(e, replay, tile, mapped)
        self.assertEqual(result["in_crop_rgb"], 1)
        self.assertEqual(result["crop"]["roi_px"], [48, 140, 66, 164])
        key, name, crop = replay.matching_candidates.call_args.args
        self.assertEqual((key, name), ("d5-t0-n2", "resources_key_icon"))
        self.assertEqual(len(crop(bytes(854 * 480 * 3))), 18 * 24 * 3)
        for choices in ({"resource-3"}, {"resource-3", "resource-1", "resource-2"}):
            with self.assertRaisesRegex(ReplayError, "inventory"):
                hud._visible_tile(e, replay, tile, {key: choices})
        replay.matching_candidates.return_value = ("resource-1", "resource-3")
        with self.assertRaisesRegex(ReplayError, "alternatives"):
            hud._visible_tile(e, replay, tile, mapped)
        mask[144, 48], mask[144, 41] = False, True
        with self.assertRaisesRegex(ReplayError, "model input"):
            hud._visible_tile(e, replay, tile, mapped)

    def test_character_specific_tile_requires_visible_ablation(self):
        e = SimpleNamespace(row={"frame_uid": "abc"})
        replay = Mock()
        mask = np.zeros((480, 854), bool)
        mask[160, 46] = True
        replay.ablate_primitives.return_value = (mask, mask)
        for row in ("soul_charges", "blood_charges"):
            tile = {"draw": 7, "first": 0, "row": row, "frame": 12,
                    "box": [40, 154, 72, 186]}
            result = hud._visible_tile(e, replay, tile, {})
            self.assertEqual(result["primitive"], "d7-t0-n2")
            self.assertEqual(result["changed_rgb"], 1)
            replay.matching_candidates.assert_not_called()
        tile = {"draw": 7, "first": 0, "row": "soul_charges", "frame": 12,
                "box": [40, 154, 72, 186]}
        mask[0, 0] = True
        with self.assertRaisesRegex(ReplayError, "missing or displaced"):
            hud._visible_tile(e, replay, tile, {})
        mask[:] = False
        with self.assertRaisesRegex(ReplayError, "missing or displaced"):
            hud._visible_tile(e, replay, tile, {})

    def test_complete_basic_resource_group_and_giga_ambiguity(self):
        for bomb in (2, 6, 14):
            for key in (1, 3):
                result = hud._plain_labels(0, *_proof(bomb, key))
                self.assertEqual(len(result.leaves), 8)
                validate_labels(result, frozenset(result.leaves))
                doc = result.labels["hud"]["resources"]
                self.assertIs(doc["golden_key"], key == 3)
                self.assertIs(doc["giga_bomb"], bomb == 14)
                self.assertIs(doc["golden_bomb"], None if bomb == 14 else bomb == 6)
                self.assertEqual(result.leaves["/hud/resources/golden_bomb"].state,
                                 "UNK" if bomb == 14 else "VALUE")
                self.assertEqual(result.leaves["/hud/passive_items"].state, "NA")
                self.assertEqual(result.leaves["/hud/resources/coins"].state, "VALUE")
        doc = hud._plain_labels(0, *_proof()).labels["hud"]["resources"]
        self.assertIsNone(doc["character_specific"])
        for character in (False, None, 21, 25, 40):
            with self.assertRaisesRegex(ReplayError, "layout"):
                hud._plain_labels(character, *_proof())
        counts, icons = _proof(14)
        counts["rows"][1]["value"] = 0
        with self.assertRaisesRegex(ReplayError, "conflicting"):
            hud._plain_labels(0, counts, icons)
        counts, icons = _proof()
        icons["tiles"][2]["draw"] += 1
        with self.assertRaisesRegex(ReplayError, "ordering"):
            hud._plain_labels(0, counts, icons)

    def test_character_specific_charge_labels_leaves_and_bounds(self):
        label_sources = json.loads(
            (Path(__file__).resolve().parents[3] /
             "docs/architecture/label_sources.json").read_text(encoding="utf-8"))
        fields = label_sources["fields"]
        for character, field, special in (
                (18, "soul_charges", 12), (36, "blood_charges", 15)):
            for bomb, key in ((2, 1), (14, 3)) if character == 18 else ((2, 1),):
                with self.subTest(character=character, bomb=bomb, key=key):
                    result = hud._plain_labels(
                        character, *_charge_proof(character, 12, bomb, key))
                    self.assertIsInstance(result, TaskLabels)
                    validate_labels(result, frozenset(result.leaves))
                    golden_key, golden_bomb, giga_bomb = (
                        key == 3, None if bomb == 14 else bomb == 6, bomb == 14)
                    expected = {"hud": {
                        "resources": {
                            "coins": 0, "bombs": 7, "keys": 1,
                            "golden_key": golden_key,
                            "golden_bomb": golden_bomb, "giga_bomb": giga_bomb,
                            "character_specific": {
                                "kind": field, field: 12}},
                        "passive_items": None}}
                    self.assertEqual(result.labels, expected)
                    base = "/hud/resources/"
                    for name in ("coins", "bombs", "keys"):
                        self.assertEqual(result.leaves[base + name],
                                         LeafConclusion("VALUE", "AL-HUD-08"))
                    for name in ("golden_key", "golden_bomb", "giga_bomb"):
                        expected_state = (
                            "UNK" if name == "golden_bomb" and giga_bomb
                            else "VALUE")
                        self.assertEqual(
                            result.leaves[base + name].state, expected_state)
                        self.assertEqual(result.leaves[base + name].rule_id,
                                         fields["hud.resources." + name])
                    self.assertEqual(
                        result.leaves[base + "character_specific/kind"],
                        LeafConclusion("VALUE", "AL-PRG-01"))
                    self.assertEqual(
                        result.leaves[base + "character_specific/kind"].rule_id,
                        fields["hud.resources.character_specific.kind"])
                    self.assertEqual(
                        result.leaves[base + "character_specific/" + field],
                        LeafConclusion("VALUE", "AL-HUD-08"))
                    self.assertEqual(
                        result.leaves[base + "character_specific/" + field].rule_id,
                        fields["hud.resources.character_specific." + field])
                    passive = result.leaves["/hud/passive_items"]
                    self.assertEqual(passive.state, "NA")
                    self.assertIsNone(result.labels["hud"]["passive_items"])
                    self.assertTrue(passive.reason.strip())
            counts, icons = _charge_proof(character)
            counts["direct_bound"] = False
            with self.assertRaisesRegex(ReplayError, "AL-HUD-08"):
                hud._plain_labels(character, counts, icons)
            bad_frame = 12 if special == 15 else 15
            other_row = "blood_charges" if field == "soul_charges" else "soul_charges"
            for mutate, message in (
                (lambda c, i, v=bad_frame: i["tiles"][3].update(frame=v), "conflicting"),
                (lambda c, i, v=other_row: i["tiles"][3].update(row=v), "ordering"),
                (lambda c, i: c["rows"][3].update(draw=c["rows"][3]["draw"] + 1), "ordering"),
            ):
                counts, icons = _charge_proof(character); mutate(counts, icons)
                with self.assertRaisesRegex(ReplayError, message):
                    hud._plain_labels(character, counts, icons)
        counts, icons = _charge_proof(18)
        with self.assertRaisesRegex(ReplayError, "ordering"):
            hud._plain_labels(36, counts, icons)

    def test_validator_rechecks_evidence_and_rejects_equal_numeric_booleans(self):
        counts, icons = _proof()
        for name in ("counter_index", "resource_index", "load_digits", "upload_index", "replay_stream",
                     "inspect_digits"):
            self.enterContext(patch.object(hud, name))
        self.enterContext(patch.object(hud, "counter_evidence", return_value=counts))
        self.enterContext(patch.object(hud, "icon_evidence", return_value=icons))
        e = SimpleNamespace(observation={"offline_candidates": {}, "external_values": {"player_character_id": 0}})
        r = Mock()
        rule = hud.resource_rule(Path("."), {})
        result = rule.new_labeler()(e, r)
        self.assertEqual(rule.validator(e, r, result), frozenset(result.leaves))
        altered = deepcopy(result)
        altered.labels["hud"]["resources"]["golden_key"] = 0
        with self.assertRaisesRegex(ReplayError, "AL-HUD-05"):
            rule.validator(e, r, altered)
        altered = deepcopy(result)
        altered.leaves["/hud/passive_items"] = LeafConclusion("UNK", "AL-HUD-05", "inconsistent")
        with self.assertRaisesRegex(ReplayError, "AL-HUD-05"):
            rule.validator(e, r, altered)
        counts["direct_bound"] = False
        with self.assertRaisesRegex(ReplayError, "AL-HUD-08"):
            rule.validator(e, r, result)
    def test_validator_rechecks_character_specific_evidence(self):
        for name in ("counter_index", "resource_index", "load_digits",
                     "upload_index", "replay_stream", "inspect_digits"):
            self.enterContext(patch.object(hud, name))
        counter = self.enterContext(patch.object(hud, "counter_evidence"))
        icon = self.enterContext(patch.object(hud, "icon_evidence"))
        rule = hud.resource_rule(Path("."), {})
        for character, field in ((18, "soul_charges"), (36, "blood_charges")):
            counts, icons = _charge_proof(character)
            counter.return_value, icon.return_value = counts, icons
            e = SimpleNamespace(observation={"offline_candidates": {}, "external_values": {"player_character_id": character}})
            r = Mock(); result = rule.new_labeler()(e, r)
            self.assertEqual(rule.validator(e, r, result), frozenset(result.leaves))
            altered = deepcopy(result)
            altered.labels["hud"]["resources"]["character_specific"][field] = 13
            with self.subTest(character=character), self.assertRaisesRegex(ReplayError, "AL-HUD-05"):
                rule.validator(e, r, altered)
            counts["direct_bound"] = False
            with self.subTest(character=character), self.assertRaisesRegex(ReplayError, "AL-HUD-08"):
                rule.validator(e, r, result)
    def test_validator_remeasures_grid_and_rejects_changes_to_slots_and_leaf_states(self):
        counts, icons = _proof()
        for name in ("counter_index", "resource_index", "load_digits", "upload_index",
                     "replay_stream", "inspect_digits"):
            self.enterContext(patch.object(hud, name))
        self.enterContext(patch.object(hud, "counter_evidence", return_value=counts))
        self.enterContext(patch.object(hud, "icon_evidence", return_value=icons))
        passive = self.enterContext(patch.object(hud, "passive_labels"))
        pool, replay = {}, Mock()
        evidence = SimpleNamespace(observation={
            "offline_candidates": {}, "external_values": {"player_character_id": 21}})
        rule = hud.resource_rule(Path("."), {}, icon_pool=pool)
        for n in (8, 12):
            slots = [{"slot": i, "present": i < 2, "selected": i == 0,
                      "collectible_id": i + 1 if i < 2 else None} for i in range(n)]
            passive.side_effect = lambda *_, slots=slots: hud_passive._labels(deepcopy(slots))
            result = rule.new_labeler()(evidence, replay)
            self.assertIs(passive.call_args.args[3], pool)
            self.assertEqual(len(result.leaves), 7 + 4 * n)
            self.assertEqual(rule.validator(evidence, replay, result), frozenset(result.leaves))
            for field, value in (("slot", False), ("present", 1), ("selected", False), ("collectible_id", 2)):
                altered = deepcopy(result)
                altered.labels["hud"]["passive_items"]["slots"][0][field] = value
                with self.subTest(grid=n, field=field), self.assertRaisesRegex(ReplayError, "AL-HUD-05"):
                    rule.validator(evidence, replay, altered)
            altered = deepcopy(result)
            altered.leaves[f"/hud/passive_items/slots/{n-1}/collectible_id"] = LeafConclusion(
                "UNK", "AL-HUD-05", "unknown")
            with self.assertRaisesRegex(ReplayError, "AL-HUD-05"):
                rule.validator(evidence, replay, altered)
            slots[0]["collectible_id"] = 2
            with self.assertRaisesRegex(ReplayError, "AL-HUD-05"):
                rule.validator(evidence, replay, result)
            passive.side_effect = ReplayError("AL-RPL-01", "lost restore")
            with self.assertRaisesRegex(ReplayError, "lost restore"):
                rule.validator(evidence, replay, result)

class _TaskGateTests(unittest.TestCase):
    def setUp(self):
        self.e = SimpleNamespace(row={}, environment={}, observation={}, snapshot={})
        self.screen = Mock()
        self.child = Mock(side_effect=ReplayError("AL-HUD-08", "mismatch"))
        self.rules = {
            "TG-1-SCREEN": TaskRule(lambda: self.screen, lambda *_: frozenset({"/screen/playable"})),
            "TG-2E-RESOURCES": TaskRule(lambda: self.child, Mock()),
        }

    def gate(self, playable):
        self.screen.return_value = TaskLabels(
            {"screen": {"playable": playable}},
            {"/screen/playable": LeafConclusion("VALUE", "AL-SCR-01")})

    def test_negative_screen_is_retained_without_running_any_children(self):
        self.gate(False)
        self.rules.update({"TG-2A-HEALTH": Mock(), "TG-B-WORLD": Mock()})
        result = task_batch.task_checks(self.e, Mock(), self.rules, {})
        self.screen.assert_called_once()
        self.child.assert_not_called()
        self.assertEqual(result["TG-1-SCREEN"]["status"], "checked")
        self.assertIs(result["TG-1-SCREEN"]["labels"]["screen"]["playable"], False)
        for task in list(self.rules)[1:]:
            self.assertEqual(result[task], {"status": "blocked", "rule": "AL-SCR-01"})

    def test_screen_rejection_blocks_children_and_preserves_error(self):
        self.screen.side_effect = ReplayError("AL-SCR-01", "veto")
        result = task_batch.task_checks(self.e, Mock(), self.rules, {})
        self.child.assert_not_called()
        self.assertEqual(result["TG-1-SCREEN"]["detail"], "veto")
        self.assertEqual(result["TG-2E-RESOURCES"]["status"], "blocked")
        with self.assertRaisesRegex(ValueError, "screen gate"):
            task_batch.task_checks(self.e, Mock(), dict(reversed(self.rules.items())), {})
        self.screen.side_effect = None
        self.gate(True)
        result = task_batch.task_checks(self.e, Mock(), self.rules, {})
        self.assertEqual(result["TG-1-SCREEN"]["status"], "checked")
        self.assertEqual(result["TG-2E-RESOURCES"]["rule"], "AL-HUD-08")
        self.child.assert_called_once()
