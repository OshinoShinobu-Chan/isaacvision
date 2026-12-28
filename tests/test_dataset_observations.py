"""Diagnostic field observation counters over checked task outcomes."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from isaacvision.dataset import observations
from isaacvision.dataset.domains import field_matrix
from isaacvision.dataset.observations import (
    FieldObservations,
    resolve_leaf,
    structural_pointer,
)
from isaacvision.dataset.replay import LeafConclusion, TaskLabels, validate_labels

SCREEN = "TG-1-SCREEN"
HEALTH = "TG-2A-HEALTH"
RESOURCES = "TG-2E-RESOURCES"
ENEMY = "TG-4A-ENEMY"
ROOM = "TG-6A-ROOM"
CREEP = "TG-8D-CREEP"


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


class _FieldObservationsTests(TestCase):
    def test_initial_summary_covers_all_fields_and_is_detached(self):
        matrix = field_matrix()
        obs = FieldObservations()
        summary = obs.summary()
        self.assertEqual(set(summary["fields"]), set(matrix))
        self.assertEqual(len(summary["fields"]), 277)
        self.assertEqual(summary["observed_paths"], 0)
        self.assertEqual(summary["short_circuits"], 0)
        self.assertEqual(summary["short_circuit_details"], {})
        self.assertIs(summary["training_eligible"], False)
        for path, entry in matrix.items():
            field = summary["fields"][path]
            self.assertEqual(field["task"], entry["task"])
            self.assertEqual(field["rule"], entry["rule"])
            self.assertEqual(field["qualification"], "pending")
            self.assertEqual(field["observed_state_counts"], {"VALUE": 0, "NA": 0, "UNK": 0})
            self.assertEqual(
                field["enum"],
                [{"value": value, "count": 0} for value in entry["enum"]],
            )
            self.assertEqual(field["unseen_enum"], entry["enum"])
        summary["fields"]["screen.playable"]["qualified"] = "yes"
        summary["fields"]["screen.playable"]["observed_state_counts"]["VALUE"] = 99
        summary["fields"]["screen.playable"]["unseen_enum"].clear()
        self.assertEqual(obs.summary()["fields"]["screen.playable"]["qualification"], "pending")
        self.assertEqual(
            obs.summary()["fields"]["screen.playable"]["observed_state_counts"]["VALUE"], 0)
        self.assertEqual(obs.summary()["fields"]["screen.playable"]["unseen_enum"], [False, True])

    def test_checked_values_states_enum_counts_and_gaps(self):
        obs = FieldObservations()
        obs.add({SCREEN: _screen(True), RESOURCES: _resources(golden_bomb=False)})
        obs.add({SCREEN: _screen(False)})
        obs.add({SCREEN: _screen(True), RESOURCES: _resources(golden_bomb=None)})
        summary = obs.summary()
        self.assertEqual(summary["observed_paths"], 3)
        self.assertEqual(summary["short_circuits"], 2)
        playable = summary["fields"]["screen.playable"]
        self.assertEqual(playable["observed_state_counts"], {"VALUE": 3, "NA": 0, "UNK": 0})
        self.assertEqual(
            playable["enum"],
            [{"value": False, "count": 1}, {"value": True, "count": 2}],
        )
        self.assertEqual(playable["unseen_enum"], [])
        coins = summary["fields"]["hud.resources.coins"]
        self.assertEqual(coins["observed_state_counts"], {"VALUE": 2, "NA": 0, "UNK": 0})
        self.assertEqual(coins["enum"], [])
        self.assertEqual(coins["unseen_enum"], [])
        bomb = summary["fields"]["hud.resources.golden_bomb"]
        self.assertEqual(bomb["observed_state_counts"], {"VALUE": 1, "NA": 0, "UNK": 1})
        self.assertEqual(
            bomb["enum"],
            [{"value": False, "count": 1}, {"value": True, "count": 0}],
        )
        self.assertEqual(bomb["unseen_enum"], [True])
        self.assertEqual(
            summary["short_circuit_details"]["hud.passive_items"],
            {
                "task": RESOURCES,
                "empty_array": 0,
                "null": 2,
                "observed_state_counts": {"VALUE": 0, "NA": 2, "UNK": 0},
            },
        )

    def test_enum_array_elements_empty_array_and_scalar_enum(self):
        obs = FieldObservations()
        obs.add({ENEMY: _checked(
            {"enemy_units": {"normal_enemies": [{"status_effects": ["burn", "fear"]}]}},
            {
                "/enemy_units/normal_enemies/0/status_effects/0": {
                    "state": "VALUE", "rule_id": "AL-ENM-03", "reason": None},
                "/enemy_units/normal_enemies/0/status_effects/1": {
                    "state": "VALUE", "rule_id": "AL-ENM-03", "reason": None},
            },
        )})
        obs.add({ENEMY: _checked(
            {"enemy_units": {"normal_enemies": [{"status_effects": []}]}},
            {"/enemy_units/normal_enemies/0/status_effects": {
                "state": "VALUE", "rule_id": "AL-ENM-03", "reason": None}},
        )})
        obs.add({ENEMY: _checked(
            {"enemy_units": {"normal_enemies": [{"facing": "right"}]}},
            {"/enemy_units/normal_enemies/0/facing": {
                "state": "VALUE", "rule_id": "AL-POSE-02", "reason": None}},
        )})
        summary = obs.summary()
        effects = summary["fields"]["enemy_units.normal_enemies[].status_effects"]
        self.assertEqual(effects["observed_state_counts"], {"VALUE": 3, "NA": 0, "UNK": 0})
        self.assertEqual(
            {item["value"]: item["count"] for item in effects["enum"] if item["count"]},
            {"burn": 1, "fear": 1},
        )
        self.assertEqual(len(effects["enum"]), 13)
        self.assertEqual(len(effects["unseen_enum"]), 11)
        self.assertNotIn("burn", effects["unseen_enum"])
        self.assertNotIn("fear", effects["unseen_enum"])
        facing = summary["fields"]["enemy_units.normal_enemies[].facing"]
        self.assertEqual(facing["observed_state_counts"]["VALUE"], 1)
        self.assertEqual(
            {item["value"]: item["count"] for item in facing["enum"] if item["count"]},
            {"right": 1},
        )
        self.assertEqual(summary["short_circuits"], 0)

    def test_short_circuits_record_separately_without_descendant_hits(self):
        obs = FieldObservations()
        obs.add({SCREEN: _screen(True),
                 RESOURCES: _resources(golden_bomb=False, passive=None)})
        obs.add({ENEMY: _checked(
            {"enemy_units": {"normal_enemies": []}},
            {"/enemy_units/normal_enemies": {
                "state": "VALUE", "rule_id": "AL-ENM-01", "reason": None}},
        )})
        summary = obs.summary()
        self.assertEqual((summary["short_circuits"], summary["observed_paths"]), (2, 3))
        self.assertEqual(summary["short_circuit_details"]["hud.passive_items"]["null"], 1)
        self.assertEqual(
            summary["short_circuit_details"]["enemy_units.normal_enemies"],
            {
                "task": ENEMY,
                "empty_array": 1,
                "null": 0,
                "observed_state_counts": {"VALUE": 1, "NA": 0, "UNK": 0},
            },
        )
        for path, field in summary["fields"].items():
            if path.startswith(("hud.passive_items.", "enemy_units.normal_enemies[].")):
                self.assertEqual(
                    field["observed_state_counts"], {"VALUE": 0, "NA": 0, "UNK": 0})
                self.assertTrue(all(item["count"] == 0 for item in field["enum"]))

    def test_non_checked_and_ignored_tasks_are_ignored(self):
        obs = FieldObservations()
        rejected = {"status": "rejected", "rule": "AL-SCR-01", "detail": "not playable"}
        blocked = {"status": "blocked", "rule": "AL-SCR-01"}
        obs.add({
            SCREEN: rejected,
            RESOURCES: blocked,
            "TG-B-WORLD": {"anything": True},
            "TG-D-LOCAL": "ignored",
        })
        summary = obs.summary()
        self.assertEqual(summary["observed_paths"], 0)
        self.assertEqual(summary["short_circuits"], 0)
        obs.add({
            SCREEN: _screen(False),
            RESOURCES: blocked,
            "TG-B-WORLD": None,
            "TG-D-25": {"status": "checked"},
        })
        summary = obs.summary()
        self.assertEqual(summary["observed_paths"], 1)
        self.assertEqual(summary["fields"]["screen.playable"]["observed_state_counts"]["VALUE"], 1)
        self.assertEqual(summary["fields"]["screen.playable"]["enum"][0]["count"], 1)

    def test_invalid_frame_is_atomic_and_input_is_unchanged(self):
        obs = FieldObservations()
        frame = {SCREEN: _screen(True), RESOURCES: _resources(golden_bomb=False)}
        original = deepcopy(frame)
        obs.add(frame)
        self.assertEqual(frame, original)
        before = deepcopy(obs.summary())
        bad = {
            SCREEN: _screen(False),
            RESOURCES: _checked(
                {"hud": {"resources": {"coins": 1}}},
                {"/hud/resources/coins": {
                    "state": "VALUE", "rule_id": "AL-HUD-05", "reason": None}},
            ),
        }
        with self.assertRaisesRegex(ValueError, "wrong rule_id"):
            obs.add(bad)
        self.assertEqual(obs.summary(), before)
        self.assertEqual(frame, original)

    def test_enum_range_and_bool_int_confusion_are_rejected(self):
        cases = [
            ({SCREEN: _screen(1)}, "enum"),
            ({ROOM: _checked(
                {"room": {"room_type_id": True}},
                {"/room/room_type_id": {
                    "state": "VALUE", "rule_id": "AL-ROOM-04", "reason": None}},
            )}, "enum"),
            ({ROOM: _checked(
                {"room": {"room_type_id": 30}},
                {"/room/room_type_id": {
                    "state": "VALUE", "rule_id": "AL-ROOM-04", "reason": None}},
            )}, "enum"),
            ({ENEMY: _checked(
                {"enemy_units": {"normal_enemies": [{"status_effects": ["mystery"]}]}},
                {"/enemy_units/normal_enemies/0/status_effects/0": {
                    "state": "VALUE", "rule_id": "AL-ENM-03", "reason": None}},
            )}, "enum"),
        ]
        for frame, message in cases:
            with self.subTest(frame=frame), self.assertRaisesRegex(ValueError, message):
                FieldObservations().add(frame)
        obs = FieldObservations()
        obs.add({ROOM: _checked(
            {"room": {"room_type_id": 29}},
            {"/room/room_type_id": {
                "state": "VALUE", "rule_id": "AL-ROOM-04", "reason": None}},
        )})
        entry = obs.summary()["fields"]["room.room_type_id"]
        self.assertEqual(entry["observed_state_counts"]["VALUE"], 1)
        self.assertEqual(entry["enum"][-1], {"value": 29, "count": 1})
        self.assertEqual(len(entry["unseen_enum"]), 28)

    def test_scalar_fields_validate_schema_types_and_nullability(self):
        obs = FieldObservations()
        obs.add({
            SCREEN: _checked(
                {"screen": {"playable": None}},
                {"/screen/playable": {
                    "state": "NA", "rule_id": "AL-SCR-01", "reason": "no_screen"}},
            ),
            RESOURCES: _checked(
                {"hud": {"resources": {"coins": None}}},
                {"/hud/resources/coins": {
                    "state": "UNK", "rule_id": "AL-HUD-08", "reason": "coins_obscured"}},
            ),
        })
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
        )})
        summary = obs.summary()
        self.assertEqual(
            summary["fields"]["screen.playable"]["observed_state_counts"],
            {"VALUE": 0, "NA": 1, "UNK": 0},
        )
        self.assertEqual(
            summary["fields"]["hud.resources.coins"]["observed_state_counts"],
            {"VALUE": 0, "NA": 0, "UNK": 1},
        )
        self.assertEqual(
            summary["fields"]["combat_effects.creeps[].box.x_min"]["observed_state_counts"],
            {"VALUE": 1, "NA": 0, "UNK": 0},
        )
        self.assertEqual(
            summary["fields"]["combat_effects.creeps[].mask.width"]["observed_state_counts"],
            {"VALUE": 1, "NA": 0, "UNK": 0},
        )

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

        def coins_frame(value):
            return {RESOURCES: _checked(
                {"hud": {"resources": {"coins": value}}},
                {"/hud/resources/coins": {
                    "state": "NA" if value is None else "VALUE",
                    "rule_id": "AL-HUD-08",
                    "reason": "unknown" if value is None else None,
                }},
            )}

        def kind_frame(value):
            return {RESOURCES: _checked(
                {"hud": {"resources": {"character_specific": {"kind": value}}}},
                {"/hud/resources/character_specific/kind": {
                    "state": "NA" if value is None else "VALUE",
                    "rule_id": "AL-PRG-01",
                    "reason": "unknown" if value is None else None,
                }},
            )}

        before = deepcopy(obs.summary())
        invalid = [
            (creep_scalar("box", None), "does not allow null"),
            (kind_frame(None), "does not allow null"),
            ({SCREEN: _screen(True), **creep_scalar("box", True)}, "type mismatch"),
            (creep_scalar("mask", 1.5), "type mismatch"),
            (coins_frame("98"), "type mismatch"),
            (kind_frame(5), "type mismatch"),
        ]
        for frame, message in invalid:
            with self.subTest(frame=frame), self.assertRaisesRegex(ValueError, message):
                obs.add(frame)
            self.assertEqual(obs.summary(), before)

    def test_bounded_limits_reject_without_partial_update(self):
        obs = FieldObservations()
        obs.add({SCREEN: _screen(True)})
        before = deepcopy(obs.summary())
        with patch.object(observations, "_MAX_FRAMES", 1), self.assertRaisesRegex(
                ValueError, "frame limit"):
            obs.add({SCREEN: _screen(True)})
        self.assertEqual(obs.summary(), before)
        with patch.object(observations, "MAX_FRAME_LEAVES", 2), self.assertRaisesRegex(
                ValueError, "leaf"):
            obs.add({
                SCREEN: _screen(True),
                RESOURCES: _checked(
                    {"hud": {"resources": {"coins": 1, "bombs": 2}}},
                    {
                        "/hud/resources/coins": {
                            "state": "VALUE", "rule_id": "AL-HUD-08", "reason": None},
                        "/hud/resources/bombs": {
                            "state": "VALUE", "rule_id": "AL-HUD-08", "reason": None},
                    },
                ),
            })
        self.assertEqual(obs.summary(), before)

    def test_resolve_leaf_keeps_object_keys_distinct_from_array_tokens(self):
        labels = {"a.b": {"slots[]": [{"present": True}]}}
        tokens, value = resolve_leaf(labels, "/a.b/slots[]/0/present")
        self.assertEqual(tokens, ("a.b", "slots[]", None, "present"))
        self.assertIs(value, True)
        self.assertEqual(
            structural_pointer(labels, "/a.b/slots[]/0/present"),
            "/a.b/slots[]/[]/present",
        )

    def test_dotted_or_bracketed_keys_cannot_forge_schema_paths(self):
        cases = [
            ({SCREEN: _screen(True), RESOURCES: _checked(
                {"hud": {"resources": {"character_specific.kind": "poop"}}},
                {"/hud/resources/character_specific.kind": {
                    "state": "VALUE", "rule_id": "AL-PRG-01", "reason": None}},
            )}, "unknown field path"),
            ({SCREEN: _screen(True), RESOURCES: _checked(
                {"hud": {"passive_items": {"slots[]": {"present": True}}}},
                {"/hud/passive_items/slots[]/present": {
                    "state": "VALUE", "rule_id": "AL-HUD-05", "reason": None}},
            )}, "unknown field path"),
        ]
        for frame, message in cases:
            with self.subTest(frame=frame), self.assertRaisesRegex(ValueError, message):
                FieldObservations().add(frame)

    def test_scalar_paths_reject_empty_and_element_arrays(self):
        cases = [
            ({SCREEN: _screen(True), RESOURCES: _checked(
                {"hud": {"resources": {"coins": []}}},
                {"/hud/resources/coins": {
                    "state": "VALUE", "rule_id": "AL-HUD-08", "reason": None}},
            )}, "scalar field cannot use array value"),
            ({ENEMY: _checked(
                {"enemy_units": {"normal_enemies": [{"facing": ["right"]}]}},
                {"/enemy_units/normal_enemies/0/facing/0": {
                    "state": "VALUE", "rule_id": "AL-POSE-02", "reason": None}},
            )}, "scalar field cannot use array value"),
            ({HEALTH: _checked(
                {"hud": {"health": {"secondary": []}}},
                {"/hud/health/secondary": {
                    "state": "VALUE", "rule_id": "AL-HUD-01", "reason": None}},
            )}, "non-array path cannot use empty array"),
        ]
        for frame, message in cases:
            with self.subTest(frame=frame), self.assertRaisesRegex(ValueError, message):
                FieldObservations().add(frame)
        obs = FieldObservations()
        obs.add({HEALTH: _checked(
            {"hud": {"health": {"secondary": None}}},
            {"/hud/health/secondary": {
                "state": "NA", "rule_id": "AL-HUD-01", "reason": "single_health_bar"}},
        )})
        summary = obs.summary()
        self.assertEqual(summary["short_circuits"], 1)
        self.assertEqual(
            summary["short_circuit_details"]["hud.health.secondary"],
            {
                "task": HEALTH,
                "empty_array": 0,
                "null": 1,
                "observed_state_counts": {"VALUE": 0, "NA": 1, "UNK": 0},
            },
        )

    def test_schema_array_terminals_include_mask_counts_and_enum_arrays(self):
        creep = "TG-8D-CREEP"
        obs = FieldObservations()
        obs.add({creep: _checked(
            {"combat_effects": {"creeps": [{"mask": {"counts": []}}]}},
            {"/combat_effects/creeps/0/mask/counts": {
                "state": "VALUE", "rule_id": "AL-FX-04", "reason": None}},
        )})
        obs.add({creep: _checked(
            {"combat_effects": {"creeps": [{"mask": {"counts": [0, 5]}}]}},
            {
                "/combat_effects/creeps/0/mask/counts/0": {
                    "state": "VALUE", "rule_id": "AL-FX-04", "reason": None},
                "/combat_effects/creeps/0/mask/counts/1": {
                    "state": "VALUE", "rule_id": "AL-FX-04", "reason": None},
            },
        )})
        obs.add({ENEMY: _checked(
            {"enemy_units": {"normal_enemies": [{"status_effects": None}]}},
            {"/enemy_units/normal_enemies/0/status_effects": {
                "state": "NA", "rule_id": "AL-ENM-03", "reason": "no_visible_status"}},
        )})
        summary = obs.summary()
        counts = summary["fields"]["combat_effects.creeps[].mask.counts"]
        self.assertEqual(counts["observed_state_counts"], {"VALUE": 3, "NA": 0, "UNK": 0})
        self.assertEqual(counts["enum"], [])
        effects = summary["fields"]["enemy_units.normal_enemies[].status_effects"]
        self.assertEqual(effects["observed_state_counts"], {"VALUE": 0, "NA": 1, "UNK": 0})
        invalid = [
            ({creep: _checked(
                {"combat_effects": {"creeps": [{"mask": {"counts": 5}}]}},
                {"/combat_effects/creeps/0/mask/counts": {
                    "state": "VALUE", "rule_id": "AL-FX-04", "reason": None}},
            )}, "array field requires array value"),
            ({creep: _checked(
                {"combat_effects": {"creeps": [{"mask": {"counts": [True]}}]}},
                {"/combat_effects/creeps/0/mask/counts/0": {
                    "state": "VALUE", "rule_id": "AL-FX-04", "reason": None}},
            )}, "array element type mismatch"),
            ({creep: _checked(
                {"combat_effects": {"creeps": [{"mask": {"counts": None}}]}},
                {"/combat_effects/creeps/0/mask/counts": {
                    "state": "NA", "rule_id": "AL-FX-04", "reason": "none"}},
            )}, "array field does not allow null"),
        ]
        for frame, message in invalid:
            with self.subTest(frame=frame), self.assertRaisesRegex(ValueError, message):
                FieldObservations().add(frame)
