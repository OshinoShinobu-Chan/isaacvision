"""Diagnostic per-split condition gap counters over checked task outcomes."""

import json
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from isaacvision.dataset import condition_gaps
from isaacvision.dataset.condition_gaps import ConditionGaps
from isaacvision.dataset.domains import field_matrix
from isaacvision.dataset.replay import (
    LeafConclusion,
    ReplayError,
    TaskLabels,
    validate_labels,
)

SCREEN = "TG-1-SCREEN"
RESOURCES = "TG-2E-RESOURCES"
ENEMY = "TG-4A-ENEMY"
ROOM = "TG-6A-ROOM"
CREEP = "TG-8D-CREEP"
SPLITS = ("train", "val", "test", "targeted")


def _checked(labels, leaves, *, digest=True):
    converted = {
        pointer: LeafConclusion(item["state"], item["rule_id"], item.get("reason"))
        for pointer, item in leaves.items()
    }
    label_digest = validate_labels(TaskLabels(labels, converted), frozenset(leaves))
    result = {
        "status": "checked",
        "labels": labels,
        "leaves": leaves,
        "replay_sha256": "a" * 64,
    }
    if digest:
        result["label_sha256"] = label_digest
    return result


def _screen(playable=True, rule="AL-SCR-01"):
    return _checked(
        {"screen": {"playable": playable}},
        {"/screen/playable": {"state": "VALUE", "rule_id": rule, "reason": None}},
    )


def _coins(value=98):
    return _checked(
        {"hud": {"resources": {"coins": value}}},
        {"/hud/resources/coins": {
            "state": "VALUE", "rule_id": "AL-HUD-08", "reason": None}},
    )


def _resources(*, coins=98, golden_bomb=False, passive=None):
    labels = {
        "hud": {
            "resources": {
                "coins": coins,
                "golden_bomb": golden_bomb,
            },
            "passive_items": passive,
        }
    }
    leaves = {
        "/hud/resources/coins": {"state": "VALUE", "rule_id": "AL-HUD-08", "reason": None},
    }
    if golden_bomb is None:
        leaves["/hud/resources/golden_bomb"] = {
            "state": "UNK",
            "rule_id": "AL-HUD-05",
            "reason": "giga_icon_covers_golden_bomb",
        }
    else:
        leaves["/hud/resources/golden_bomb"] = {
            "state": "VALUE",
            "rule_id": "AL-HUD-05",
            "reason": None,
        }
    if passive is None:
        leaves["/hud/passive_items"] = {
            "state": "NA",
            "rule_id": "AL-HUD-05",
            "reason": "no_passive_grid",
        }
    return _checked(labels, leaves)


def _room_type(value=1):
    state = "NA" if value is None else "VALUE"
    return _checked(
        {"room": {"room_type_id": value}},
        {"/room/room_type_id": {
            "state": state, "rule_id": "AL-ROOM-04", "reason": None}},
    )


def _enemies(effects_per_enemy):
    labels = {
        "enemy_units": {
            "normal_enemies": [
                {"status_effects": effects} for effects in effects_per_enemy
            ]
        }
    }
    leaves = {}
    for enemy_index, effects in enumerate(effects_per_enemy):
        base = f"/enemy_units/normal_enemies/{enemy_index}/status_effects"
        if effects is None:
            leaves[base] = {
                "state": "NA", "rule_id": "AL-ENM-03", "reason": "no_visible_status",
            }
        elif not effects:
            leaves[base] = {"state": "VALUE", "rule_id": "AL-ENM-03", "reason": None}
        else:
            for index in range(len(effects)):
                leaves[f"{base}/{index}"] = {
                    "state": "VALUE", "rule_id": "AL-ENM-03", "reason": None,
                }
    return _checked(labels, leaves)


def _mask_counts(values):
    values = list(values)
    labels = {"combat_effects": {"creeps": [{"mask": {"counts": values}}]}}
    if values:
        leaves = {
            f"/combat_effects/creeps/0/mask/counts/{index}": {
                "state": "VALUE", "rule_id": "AL-FX-04", "reason": None,
            }
            for index in range(len(values))
        }
    else:
        leaves = {
            "/combat_effects/creeps/0/mask/counts": {
                "state": "VALUE", "rule_id": "AL-FX-04", "reason": None,
            }
        }
    return _checked(labels, leaves)


def _condition_matches(item, path, value=None, *, enum=True):
    if item["field"] != path:
        return False
    return not enum or (item.get("value") == value
                        and type(item.get("value")) is type(value))


class _ConditionGapsTests(TestCase):
    """Check split isolation, dedup, diagnostics and invalid-input atomicity."""

    def _assert_rejected(self, obs, frame, split, message):
        before = deepcopy(obs.summary())
        original = deepcopy(frame)
        with self.assertRaisesRegex(ValueError, message):
            obs.add(frame, split=split)
        self.assertEqual(obs.summary(), before)
        self.assertEqual(frame, original)

    def test_initial_summary_covers_splits_fields_and_is_detached(self):
        matrix = field_matrix()
        obs = ConditionGaps()
        summary = obs.summary()
        self.assertEqual(json.loads(json.dumps(summary)), summary)
        self.assertIs(summary["training_eligible"], False)
        self.assertEqual(summary["frames"], 0)
        self.assertEqual(tuple(summary["splits"]), SPLITS)
        enum_total = sum(len(entry["enum"]) for entry in matrix.values() if entry["enum"])
        self.assertEqual(len(summary["training_gaps"]["enum"]), enum_total)
        self.assertEqual(
            len(summary["training_gaps"]["non_enum"]),
            sum(not entry["enum"] for entry in matrix.values()),
        )
        self.assertEqual(summary["targeted_hits_without_train"],
                         {"enum": [], "non_enum": []})
        for split in SPLITS:
            split_summary = summary["splits"][split]
            self.assertEqual(split_summary["frames"], 0)
            self.assertEqual(len(split_summary["fields"]), 277)
            self.assertEqual(split_summary["observed_fields"], 0)
            self.assertEqual(split_summary["unobserved_fields"], 277)
            self.assertEqual(split_summary["gap_fields"], 277)
            self.assertEqual(split_summary["enum_value_gaps"], enum_total)
            for path, entry in matrix.items():
                field = split_summary["fields"][path]
                self.assertEqual((field["task"], field["rule"]),
                                 (entry["task"], entry["rule"]))
                self.assertEqual(field["qualification"], "pending")
                self.assertEqual(field["kind"], "enum" if entry["enum"] else "non_enum")
                self.assertEqual(field["observed_frames"], 0)
                self.assertEqual(field["unseen_enum"], entry["enum"])
                self.assertIs(field["gap"], True)
                if entry["enum"]:
                    self.assertEqual(field["enum"], [
                        {"value": value, "frames": 0, "observed": False}
                        for value in entry["enum"]
                    ])
                else:
                    self.assertEqual(field["enum"], [])
        summary["splits"]["train"]["fields"]["screen.playable"]["gap"] = False
        summary["splits"]["train"]["fields"]["screen.playable"]["enum"].clear()
        summary["training_gaps"]["enum"].clear()
        fresh = obs.summary()
        target = fresh["splits"]["train"]["fields"]["screen.playable"]
        self.assertIs(target["gap"], True)
        self.assertEqual(target["enum"][0]["value"], False)
        self.assertEqual(len(fresh["training_gaps"]["enum"]), enum_total)

    def test_same_frame_same_value_dedup_and_split_isolation(self):
        obs = ConditionGaps()
        obs.add({ENEMY: _enemies([["burn"], ["burn"]])})
        summary = obs.summary()
        targeted = summary["splits"]["targeted"]
        self.assertEqual((summary["frames"], targeted["frames"],
                          summary["splits"]["train"]["frames"]), (1, 1, 0))
        effects = targeted["fields"]["enemy_units.normal_enemies[].status_effects"]
        burn = next(item for item in effects["enum"] if item["value"] == "burn")
        self.assertEqual(burn, {"value": "burn", "frames": 1, "observed": True})
        self.assertEqual(effects["observed_frames"], 1)
        self.assertNotIn("burn", effects["unseen_enum"])
        self.assertTrue(any(
            _condition_matches(item, "enemy_units.normal_enemies[].status_effects", "burn")
            for item in summary["training_gaps"]["enum"]))
        self.assertTrue(any(
            _condition_matches(item, "enemy_units.normal_enemies[].status_effects", "burn")
            for item in summary["targeted_hits_without_train"]["enum"]))

        obs.add({ENEMY: _enemies([["burn", "fear"]])}, split="targeted")
        effects = obs.summary()["splits"]["targeted"]["fields"][
            "enemy_units.normal_enemies[].status_effects"]
        by_value = {item["value"]: item["frames"] for item in effects["enum"]}
        self.assertEqual((by_value["burn"], by_value["fear"], effects["observed_frames"]),
                         (2, 1, 2))

        obs.add({ENEMY: _enemies([["burn"]])}, split="val")
        obs.add({ENEMY: _enemies([["fear"]])}, split="test")
        summary = obs.summary()
        self.assertEqual(
            {split: summary["splits"][split]["frames"] for split in SPLITS},
            {"train": 0, "val": 1, "test": 1, "targeted": 2},
        )
        for split in ("val", "test"):
            self.assertEqual(summary["splits"][split]["fields"][
                "enemy_units.normal_enemies[].status_effects"]["observed_frames"], 1)
        gap_values = {
            item["value"] for item in summary["training_gaps"]["enum"]
            if item["field"] == "enemy_units.normal_enemies[].status_effects"
        }
        self.assertLessEqual({"burn", "fear"}, gap_values)
        self.assertEqual(len(gap_values), 13)
        targeted_values = {
            item["value"] for item in summary["targeted_hits_without_train"]["enum"]
            if item["field"] == "enemy_units.normal_enemies[].status_effects"
        }
        self.assertEqual(targeted_values, {"burn", "fear"})

        obs.add({ENEMY: _enemies([["burn"]])}, split="train")
        summary = obs.summary()
        gap_values = {
            item["value"] for item in summary["training_gaps"]["enum"]
            if item["field"] == "enemy_units.normal_enemies[].status_effects"
        }
        self.assertNotIn("burn", gap_values)
        self.assertEqual(len(gap_values), 12)
        targeted_values = {
            item["value"] for item in summary["targeted_hits_without_train"]["enum"]
            if item["field"] == "enemy_units.normal_enemies[].status_effects"
        }
        self.assertEqual(targeted_values, {"fear"})

        obs.add({ENEMY: _enemies([["fear"]])}, split="train")
        summary = obs.summary()
        self.assertEqual([
            item["value"] for item in summary["training_gaps"]["enum"]
            if item["field"] == "enemy_units.normal_enemies[].status_effects"
            and item["value"] in {"burn", "fear"}
        ], [])
        self.assertEqual([
            item for item in summary["targeted_hits_without_train"]["enum"]
            if item["field"] == "enemy_units.normal_enemies[].status_effects"
        ], [])
        train_effects = summary["splits"]["train"]["fields"][
            "enemy_units.normal_enemies[].status_effects"]
        self.assertEqual({
            item["value"]: item["frames"] for item in train_effects["enum"]
            if item["observed"]
        }, {"burn": 1, "fear": 1})

    def test_non_enum_fields_store_only_frame_presence_and_gaps(self):
        obs = ConditionGaps()
        for values in ([0, 5, 5], [7], []):
            obs.add({CREEP: _mask_counts(values)}, split="targeted")
        obs.add({SCREEN: _screen(True)}, split="targeted")
        summary = obs.summary()
        self.assertEqual(summary["splits"]["targeted"]["frames"], 4)
        counts = summary["splits"]["targeted"]["fields"]["combat_effects.creeps[].mask.counts"]
        self.assertEqual(counts["kind"], "non_enum")
        self.assertEqual(counts["observed_frames"], 2)
        self.assertEqual(counts["enum"], [])
        self.assertEqual(counts["unseen_enum"], [])
        self.assertIs(counts["gap"], False)
        self.assertTrue(any(
            _condition_matches(item, "combat_effects.creeps[].mask.counts", enum=False)
            for item in summary["training_gaps"]["non_enum"]))
        self.assertTrue(any(
            _condition_matches(item, "combat_effects.creeps[].mask.counts", enum=False)
            for item in summary["targeted_hits_without_train"]["non_enum"]))

        obs.add({CREEP: _mask_counts([9])}, split="train")
        train_counts = obs.summary()["splits"]["train"]["fields"][
            "combat_effects.creeps[].mask.counts"]
        self.assertEqual((train_counts["kind"], train_counts["observed_frames"]),
                         ("non_enum", 1))
        self.assertIs(train_counts["gap"], False)
        self.assertFalse(any(
            _condition_matches(item, "combat_effects.creeps[].mask.counts", enum=False)
            for item in obs.summary()["training_gaps"]["non_enum"]))

    def test_empty_arrays_na_unk_and_short_circuits_are_not_hits(self):
        obs = ConditionGaps()
        obs.add({
            ENEMY: _enemies([[]]),
            RESOURCES: _resources(golden_bomb=None, passive=None),
        }, split="train")
        summary = obs.summary()
        train = summary["splits"]["train"]
        self.assertEqual(train["frames"], 1)
        effects = train["fields"]["enemy_units.normal_enemies[].status_effects"]
        self.assertEqual(effects["observed_frames"], 0)
        self.assertEqual(effects["unseen_enum"],
                         field_matrix()["enemy_units.normal_enemies[].status_effects"]["enum"])
        for path, field in train["fields"].items():
            if path.startswith(("hud.passive_items.", "enemy_units.normal_enemies[].status_effects")):
                self.assertEqual(field["observed_frames"], 0)
                self.assertFalse(any(item["observed"] for item in field["enum"]))
        self.assertIn("hud.passive_items.slots[].present", train["fields"])
        bomb = train["fields"]["hud.resources.golden_bomb"]
        self.assertEqual(bomb["observed_frames"], 0)
        self.assertFalse(any(item["observed"] for item in bomb["enum"]))
        coins = train["fields"]["hud.resources.coins"]
        self.assertEqual(coins["observed_frames"], 1)
        self.assertIs(coins["gap"], False)

    def test_ignored_tasks_and_non_checked_outcomes_never_add_hits(self):
        obs = ConditionGaps()
        obs.add({
            SCREEN: {"status": "rejected", "rule": "AL-SCR-01", "detail": "not playable"},
            RESOURCES: {"status": "blocked", "rule": "AL-SCR-01"},
            "TG-B-WORLD": "ignored arbitrary value",
            "TG-D-LOCAL": {"status": "checked", "labels": {}, "leaves": {}},
            "TG-D-25": None,
        }, split="train")
        summary = obs.summary()
        self.assertEqual(summary["frames"], 1)
        train = summary["splits"]["train"]
        self.assertEqual(train["frames"], 1)
        self.assertEqual(train["observed_fields"], 0)
        self.assertEqual(train["unobserved_fields"], 277)
        self.assertEqual(train["gap_fields"], 277)
        self.assertEqual(summary["targeted_hits_without_train"],
                         {"enum": [], "non_enum": []})
        self.assertEqual(summary["splits"]["targeted"]["frames"], 0)

    def test_split_boundaries_and_invalid_frames_are_atomic(self):
        obs = ConditionGaps()
        obs.add({SCREEN: _screen(True)}, split="targeted")
        before = deepcopy(obs.summary())
        for split in ("validation", "TRAIN", "", None, True, 1):
            with self.subTest(split=split), self.assertRaisesRegex(ValueError, "split"):
                obs.add({SCREEN: _screen(False)}, split=split)
            self.assertEqual(obs.summary(), before)
        for frame in ({}, [], None, {"TG-UNKNOWN-01": _screen()}, {1: _screen()}):
            with self.subTest(frame=frame), self.assertRaises(ValueError):
                obs.add(frame)
            self.assertEqual(obs.summary(), before)
        self.assertEqual(obs.summary()["frames"], 1)

        valid_screen = _screen(True)
        original = deepcopy(valid_screen)
        obs.add({SCREEN: valid_screen}, split="train")
        self.assertEqual(valid_screen, original)

    def test_bool_int_arrays_and_tampered_outcomes_leave_state_unchanged(self):
        obs = ConditionGaps()
        obs.add({SCREEN: _screen(True), ROOM: _room_type(1)}, split="train")
        before = deepcopy(obs.summary())
        invalid = [
            ({SCREEN: _screen(1)}, "enum"),
            ({ROOM: _room_type(True)}, "enum"),
            ({ENEMY: _enemies([["burn", "burn"]])}, "duplicate"),
            ({CREEP: _checked(
                {"combat_effects": {"creeps": [{"mask": {"counts": [True]}}]}},
                {"/combat_effects/creeps/0/mask/counts/0": {
                    "state": "VALUE", "rule_id": "AL-FX-04", "reason": None}},
            )}, "array element type mismatch"),
            ({SCREEN: _screen(True, rule="AL-HUD-05")}, "wrong rule_id"),
            ({SCREEN: {"status": "checked", "labels": {}, "leaves": {}}}, "checked task"),
            ({SCREEN: {"status": "mystery"}}, "unknown task outcome status"),
        ]
        for frame, message in invalid:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                obs.add(frame, split="targeted")
            self.assertEqual(obs.summary(), before)

        tampered_digest = _screen(True)
        tampered_digest["label_sha256"] = "b" * 64
        with self.assertRaises(ReplayError):
            obs.add({SCREEN: tampered_digest}, split="targeted")
        self.assertEqual(obs.summary(), before)

        tampered_state = _screen(True)
        tampered_state["leaves"]["/screen/playable"]["state"] = "MAYBE"
        with self.assertRaises((ValueError, ReplayError)):
            obs.add({SCREEN: tampered_state}, split="targeted")
        self.assertEqual(obs.summary(), before)

    def test_scalar_schema_type_and_nullability_share_validation(self):
        obs = ConditionGaps()
        obs.add({SCREEN: _screen(True)}, split="train")
        before = deepcopy(obs.summary())

        def creep_scalar(kind, value):
            key, field = ("box", "x_min") if kind == "box" else ("mask", "width")
            return {CREEP: _checked(
                {"combat_effects": {"creeps": [{key: {field: value}}]}},
                {f"/combat_effects/creeps/0/{key}/{field}": {
                    "state": "NA" if value is None else "VALUE",
                    "rule_id": "AL-FX-04",
                    "reason": "unknown" if value is None else None,
                }},
            )}

        invalid = [
            (creep_scalar("box", None), "does not allow null"),
            ({SCREEN: _screen(False), **creep_scalar("mask", True)}, "type mismatch"),
            (creep_scalar("mask", 1.5), "type mismatch"),
            ({RESOURCES: _checked(
                {"hud": {"resources": {"coins": True}}},
                {"/hud/resources/coins": {
                    "state": "VALUE", "rule_id": "AL-HUD-08", "reason": None}},
            )}, "type mismatch"),
            ({RESOURCES: _checked(
                {"hud": {"resources": {"character_specific": {"kind": 5}}}},
                {"/hud/resources/character_specific/kind": {
                    "state": "VALUE", "rule_id": "AL-PRG-01", "reason": None}},
            )}, "type mismatch"),
        ]
        for frame, message in invalid:
            with self.subTest(frame=frame), self.assertRaisesRegex(ValueError, message):
                obs.add(frame, split="targeted")
            self.assertEqual(obs.summary(), before)

        for state, reason in (("NA", "no_screen"), ("UNK", "screen_obscured")):
            obs.add({SCREEN: _checked(
                {"screen": {"playable": None}},
                {"/screen/playable": {
                    "state": state, "rule_id": "AL-SCR-01", "reason": reason}},
            )}, split="targeted")
        obs.add({CREEP: _checked(
            {"combat_effects": {"creeps": [{
                "box": {"x_min": 0.25}, "mask": {"width": 8},
            }]}},
            {
                "/combat_effects/creeps/0/box/x_min": {
                    "state": "VALUE", "rule_id": "AL-FX-04", "reason": None},
                "/combat_effects/creeps/0/mask/width": {
                    "state": "VALUE", "rule_id": "AL-FX-04", "reason": None},
            },
        )}, split="targeted")
        summary = obs.summary()
        self.assertEqual(summary["splits"]["targeted"]["frames"], 3)
        playable = summary["splits"]["targeted"]["fields"]["screen.playable"]
        self.assertEqual(playable["observed_frames"], 0)
        self.assertFalse(any(item["observed"] for item in playable["enum"]))
        for path in ("combat_effects.creeps[].box.x_min",
                     "combat_effects.creeps[].mask.width"):
            field = summary["splits"]["targeted"]["fields"][path]
            self.assertEqual(field["observed_frames"], 1)
            self.assertIs(field["gap"], False)
            self.assertTrue(any(
                item["field"] == path
                for item in summary["training_gaps"]["non_enum"]))

    def test_frame_and_leaf_limits_reject_without_partial_update(self):
        obs = ConditionGaps()
        with patch.object(condition_gaps, "_MAX_FRAMES", 2):
            obs.add({SCREEN: _screen(True)}, split="train")
            obs.add({SCREEN: _screen(False)}, split="targeted")
            before = deepcopy(obs.summary())
            with self.assertRaisesRegex(ValueError, "frame limit"):
                obs.add({SCREEN: _screen(True)}, split="test")
            self.assertEqual(obs.summary(), before)
            self.assertEqual(obs.summary()["frames"], 2)

        limited = ConditionGaps()
        with patch.object(condition_gaps, "_MAX_FRAME_LEAVES", 1):
            limited.add({SCREEN: _screen(True)}, split="train")
            before = deepcopy(limited.summary())
            with self.assertRaisesRegex(ValueError, "leaf"):
                limited.add({
                    SCREEN: _screen(True),
                    ROOM: _room_type(1),
                }, split="targeted")
            self.assertEqual(limited.summary(), before)
