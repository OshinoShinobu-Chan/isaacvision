"""Read-only view diagnostics for checked basic frame tasks."""

from __future__ import annotations

import json
import re
import unittest
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from isaacvision.controlled.hud import hud_empty, hud_passive, hud_resources
from isaacvision.controlled.io import canonical
from isaacvision.controlled.review import hud_projection
from isaacvision.controlled.review.view_checks import (
    DOOR_TASK,
    ROOM_TASK,
    SCREEN,
    WORLD,
    check_views,
    check_world_conditions,
)
from isaacvision.controlled.room import basic_room
from isaacvision.controlled.world import basic_world
from isaacvision.controlled.world.basic_world import world_labels, world_rules
from isaacvision.dataset import index, views
from isaacvision.dataset.coverage import WORLD_LANES
from isaacvision.dataset.replay import (
    LeafConclusion,
    ReplayError,
    TaskLabels,
    validate_labels,
)
from tests.controlled.hud.test_hud_resources import _proof as resource_proof
from tests.controlled.room.test_basic_room import _REPLAY as room_replay
from tests.controlled.room.test_basic_room import _proof as room_proof

_UID = "frame-a"
_ACTIVE = "TG-2B-ACTIVE"
_POCKET = "TG-2C-POCKET"
_TRINKET = "TG-2D-TRINKET"
_RESOURCES = "TG-2E-RESOURCES"
_HEX = re.compile(r"[0-9a-f]{64}")
_ENTRY_KEYS = {"view", "subject", "route", "input", "crop"}
_A_ROUTES = {
    _ACTIVE: (
        ("active_items_top_left", "active_primary"),
        ("active_items_top_left", "active_secondary"),
    ),
    _POCKET: tuple(("pocket", f"pocket_slot_{i}") for i in range(4)),
    _TRINKET: (("held_trinkets", "trinket_0"), ("held_trinkets", "trinket_1")),
}


def _rgb():
    y, x = np.indices((views.FRAME_HEIGHT, views.FRAME_WIDTH))
    return np.stack((x % 256, y % 256, (x + y * 4) % 256), axis=-1).astype(np.uint8).tobytes()


_RGB = _rgb()


def _checked(labels):
    if type(labels) is TaskLabels:
        return {"status": "checked", "label_sha256": validate_labels(labels, frozenset(labels.leaves)),
                **asdict(labels)}
    return {"status": "checked", "labels": labels, "leaves": {
        "/screen/playable": asdict(LeafConclusion("VALUE", "AL-SCR-01"))}}


def _world():
    proof = {"world": {lane: [] for lane in WORLD_LANES}}
    proof["world"]["player"] = [(399, 308, 455, 374)]
    return _checked(world_labels(WORLD, proof))


def _room():
    return _checked(basic_room._room_labels(room_proof()))


def _doors():
    return _checked(basic_room._door_labels(room_proof(), room_replay))


def _screen(playable=True):
    return _checked({"screen": {"playable": playable}})


def _grid_result(count):
    slots = [{"slot": i, "present": i < 2, "selected": i == count - 1,
              "collectible_id": i + 1 if i < 2 else None} for i in range(count)]
    return hud_resources._plain_labels(21, *resource_proof(), passive=hud_passive._labels(slots))


def _outcomes(*tasks):
    result = {SCREEN: _screen()}
    available = {
        WORLD: _world,
        ROOM_TASK: _room,
        DOOR_TASK: _doors,
        _ACTIVE: lambda: _checked(hud_empty.slot_labels(_ACTIVE)),
        _POCKET: lambda: _checked(hud_empty.slot_labels(_POCKET)),
        _TRINKET: lambda: _checked(hud_empty.slot_labels(_TRINKET)),
    }
    for task in tasks or available:
        result[task] = available[task]()
    return result


def _by_view(result):
    groups = {}
    for entry in result["entries"]:
        groups.setdefault(entry["view"], []).append(entry)
    return groups


class _GateTests(unittest.TestCase):
    def test_requires_checked_true_screen_before_any_child_view(self):
        for screen in (
            {"status": "rejected", "rule": "AL-SCR-01", "detail": "veto"},
            {"status": "blocked", "rule": "AL-SCR-01"},
            _screen(False),
        ):
            with self.subTest(screen=screen):
                outcomes = _outcomes()
                outcomes[SCREEN] = screen
                result = check_views(_UID, _RGB, outcomes)
                self.assertEqual(result, {
                    "training_eligible": False, "entries": [], "three_views": False,
                })
        outcomes = _outcomes()
        del outcomes[SCREEN]
        self.assertEqual(check_views(_UID, _RGB, outcomes)["entries"], [])

    def test_checked_screen_rejects_truthy_non_boolean_and_extra_fields(self):
        for screen in (
            _checked({"screen": {"playable": 1}}),
            _checked({"screen": {"playable": "true"}}),
            _checked({"screen": {"playable": True, "hidden": 1}}),
            _checked({"screen": {"playable": True}, "hidden": 1}),
            {"status": "checked", "labels": {}},
        ):
            with self.subTest(screen=screen), self.assertRaises(ValueError):
                outcomes = _outcomes()
                outcomes[SCREEN] = screen
                check_views(_UID, _RGB, outcomes)


class _FullFrameTests(unittest.TestCase):
    def test_door_transition_is_a_b_diagnostic_only_with_both_room_proofs(self):
        from isaacvision.controlled.room.door_poses import measurements

        outcomes = _outcomes(WORLD, ROOM_TASK, DOOR_TASK)
        for pose in measurements().values():
            outcomes[DOOR_TASK] = _checked(basic_room._three_projection(pose))
            views = check_views(_UID, _RGB, outcomes)
            expected = ("door_transition",) if pose.pose > 1 else ()
            self.assertEqual(views.get("world_conditions", []), list(expected))
            self.assertEqual(check_world_conditions(outcomes, views), expected)
            self.assertFalse(views["training_eligible"])
        for missing in (WORLD, ROOM_TASK, DOOR_TASK):
            partial = {k: v for k, v in outcomes.items() if k != missing}
            self.assertNotIn("world_conditions", check_views(_UID, _RGB, partial))

    def test_diagnostic_cannot_count_a_legacy_condition_or_one_view_alone(self):
        from isaacvision.controlled.room.door_poses import measurements

        pose = next(p for p in measurements().values() if p.pose == 2)
        outcomes = _outcomes(WORLD, ROOM_TASK, DOOR_TASK)
        outcomes[DOOR_TASK] = _checked(basic_room._three_projection(pose))
        result = check_views(_UID, _RGB, outcomes)
        with self.assertRaisesRegex(ValueError, "unbound diagnostic"):
            check_world_conditions(outcomes, dict(result, world_conditions=["dynamic_intermediate"]))
        for view in ("B", "E"):
            changed = dict(result, entries=_by_view(result)[view])
            with self.subTest(view=view), self.assertRaisesRegex(ValueError, "unbound diagnostic"):
                check_world_conditions(outcomes, changed)

    def test_report_summarizes_only_measured_door_transitions_by_split(self):
        from isaacvision.controlled.review.audit import _write_report
        from isaacvision.controlled.room.door_poses import measurements
        from tests.controlled.review.test_diagnostics import _diag

        pose = next(p for p in measurements().values() if p.pose == 2)
        checks = []
        for split, doors in (("train", _doors()), ("validation", _checked(basic_room._three_projection(pose)))):
            outcomes = _outcomes(WORLD, ROOM_TASK, DOOR_TASK)
            outcomes[DOOR_TASK] = doors
            for task in outcomes.values():
                task["replay_sha256"] = "a" * 64
            checks.append({
                "split": split, "training_eligible": False, "tasks": outcomes,
                "diagnostics": _diag(), "views": check_views(_UID, _RGB, outcomes),
                "replay_sha256": "a" * 64, "world_load": basic_world.detector_load(outcomes[WORLD]["labels"]),
            })
        metadata = {"summary": {"task_groups": [SCREEN, WORLD, ROOM_TASK, DOOR_TASK]}, "details": {}}
        with TemporaryDirectory() as directory:
            report = Path(directory) / "audit.json"
            summary = _write_report(report, checks, metadata)
            payload = json.loads(report.read_bytes())
        for data in (summary, payload):
            self.assertEqual(data["checked_door_transition"], {"train": 0, "validation": 1, "test": 0, "targeted": 0})
            self.assertNotIn("checked_dynamic_intermediate", data)

    def test_effect_labels_must_match_all_checked_detector_routes(self):
        for lane, task, box, rule in (
            ("indicator", "TG-8F-INDICATOR", (557, 339, 611, 375), "AL-IND-01"),
            ("landing_shadows", "TG-8E-SHADOW", (528, 348, 648, 396), "AL-FX-05"),
        ):
            with self.subTest(lane=lane):
                proof = {"world": {key: [] for key in WORLD_LANES}}
                proof["world"]["player"] = [(399, 308, 455, 374)]
                outcomes = _outcomes(WORLD)
                outcomes[task] = _checked(world_labels(task, proof))
                proof["world"][lane] = [box]
                outcomes[WORLD] = _checked(world_labels(WORLD, proof))
                with self.assertRaisesRegex(ValueError, rule):
                    check_views(_UID, _RGB, outcomes)
                expert = world_labels(task, proof)
                outcomes[task] = _checked(expert)
                self.assertEqual(list(_by_view(check_views(_UID, _RGB, outcomes))), ["B"])
                expert.leaves[next(iter(expert.leaves))] = LeafConclusion("VALUE", "AL-ENU-02")
                outcomes[task] = _checked(expert)
                with self.assertRaisesRegex(ValueError, rule):
                    check_views(_UID, _RGB, outcomes)

    def test_passive_inputs_use_validated_physical_order_and_full_parent(self):
        for n, expected in ((8, (0, 1, 2, 3, 6, 7, 8, 9)), (12, range(12))):
            outcomes = _outcomes(WORLD, ROOM_TASK, DOOR_TASK)
            outcomes[_RESOURCES] = _checked(_grid_result(n))
            result = check_views(_UID, _RGB, outcomes)
            self.assertIs(result["three_views"], True)
            entries = _by_view(result)["A"]
            self.assertEqual(len(entries), n)
            for i, physical in enumerate(expected):
                crop = views.hud_crop_index(_UID, "passive_items", f"passive_item_{physical}",
                                            player_character_id=21, visible_grid=f"grid_2x{n//2}")
                self.assertEqual(entries[i]["crop"], crop)
                self.assertEqual(entries[i]["input"], index.model_input_key(_RGB, "A", crop["route"], crop))
            del outcomes[_RESOURCES]["leaves"]["/hud/resources/coins"]
            with self.assertRaises(ValueError):
                check_views(_UID, _RGB, outcomes)
        outcomes[_RESOURCES] = _checked(hud_resources._plain_labels(0, *resource_proof()))
        self.assertNotIn("A", _by_view(check_views(_UID, _RGB, outcomes)))

    def test_passive_view_rejects_inconsistent_checked_slot_ownership(self):
        for change in ({"slot": False}, {"slot": 1}, {"selected": True}, {"present": False},
                       {"collectible_id": True}, {"collectible_id": 732}):
            labels = _grid_result(8)
            labels.labels["hud"]["passive_items"]["slots"][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                check_views(_UID, _RGB, {SCREEN: _screen(), _RESOURCES: _checked(labels)})

    def test_complete_frame_emits_b_e_and_eight_measured_a_crops(self):
        result = check_views(_UID, _RGB, _outcomes())
        self.assertIs(result["training_eligible"], False)
        self.assertIs(result["three_views"], True)
        self.assertEqual(list(result), ["training_eligible", "entries", "three_views"])
        groups = _by_view(result)
        self.assertEqual([e["subject"] for e in groups["B"]], ["frame"])
        self.assertEqual([e["route"] for e in groups["B"]], ["world"])
        self.assertEqual([e["subject"] for e in groups["E"]], ["frame"])
        self.assertEqual([e["route"] for e in groups["E"]], ["room"])
        self.assertEqual(len(groups["A"]), 8)
        for entry in result["entries"]:
            self.assertEqual(set(entry), _ENTRY_KEYS)
            self.assertRegex(entry["input"], _HEX)
        for entry in groups["B"] + groups["E"]:
            self.assertIsNone(entry["crop"])
        expected_markers = {
            _ACTIVE: {"480p-v1/active_items_top_left/active_primary",
                      "480p-v1/active_items_top_left/active_secondary"},
            _POCKET: {f"480p-v1/pocket/pocket_slot_{i}" for i in range(4)},
            _TRINKET: {"480p-v1/held_trinkets/trinket_0",
                        "480p-v1/held_trinkets/trinket_1"},
        }
        self.assertEqual({e["subject"] for e in groups["A"]},
                         set().union(*expected_markers.values()))
        for selections in _A_ROUTES.values():
            for region, slot in selections:
                expected = views.hud_crop_index(_UID, region, slot)
                match = [e for e in groups["A"] if e["subject"] == expected["subject"]]
                self.assertEqual(len(match), 1)
                entry = match[0]
                self.assertEqual(entry["route"], expected["route"])
                self.assertEqual(entry["crop"], expected)

    def test_input_keys_match_dataset_index_image_for_every_entry(self):
        result = check_views(_UID, _RGB, _outcomes())
        for entry in result["entries"]:
            if entry["view"] == "B":
                record = {"view": "B", "subject": "frame", "route": "world", "crop": None}
                expected = index._image(_RGB, record, None)[-1]
            elif entry["view"] == "E":
                record = {"view": "E", "subject": "frame", "route": "room", "crop": None}
                expected = index._image(_RGB, record, None)[-1]
            else:
                _, region, slot = entry["subject"].split("/")
                crop = views.hud_crop_index(_UID, region, slot)
                record = {"view": "A", "subject": crop["subject"],
                          "route": crop["route"], "crop": crop}
                expected = index._image(_RGB, record, crop)[-1]
            self.assertEqual(entry["input"], expected)
            self.assertRegex(entry["input"], _HEX)

    def test_crops_store_references_not_pixels_and_do_not_duplicate_images(self):
        result = check_views(_UID, _RGB, _outcomes())
        encoded = canonical(result)
        self.assertLess(len(encoded), 20_000)
        self.assertNotIn(b'"rgb"', encoded)
        self.assertNotIn(b'"image"', encoded)
        self.assertNotIn(b'"pixels"', encoded)

        def assert_no_bytes(value):
            self.assertNotIsInstance(value, (bytes, bytearray, memoryview))
            if isinstance(value, dict):
                for key, item in value.items():
                    self.assertNotIn(key, ("rgb", "pixels", "image"))
                    assert_no_bytes(item)
            elif isinstance(value, list):
                for item in value:
                    assert_no_bytes(item)

        assert_no_bytes(result)
        for entry in result["entries"]:
            if entry["view"] == "A":
                self.assertEqual(entry["crop"], views.hud_crop_index(
                    _UID, *entry["subject"].split("/")[1:]))
                self.assertNotIn("data", entry["crop"])

    def test_each_a_crop_uses_hud_crop_index_and_restore_crop(self):
        crops, restores = [], []
        real_crop, real_restore = views.hud_crop_index, views.restore_crop

        def crop(*args, **kwargs):
            value = real_crop(*args, **kwargs)
            crops.append((args, kwargs, value))
            return value

        def restore(rgb, index_row, *, expected):
            restores.append((rgb, index_row, expected))
            return real_restore(rgb, index_row, expected=expected)

        with patch.object(hud_projection, "hud_crop_index", side_effect=crop), \
             patch.object(views, "restore_crop", side_effect=restore):
            result = check_views(_UID, _RGB, _outcomes())
        self.assertEqual(len(crops), 8)
        self.assertEqual(len(restores), 8)
        self.assertTrue(all(rgb is _RGB for rgb, _, _ in restores))
        for (_, _, expected), entry in zip(
                [item for item in crops], _by_view(result)["A"], strict=True):
            self.assertEqual(entry["crop"], expected)

    def test_missing_or_rejected_groups_skip_without_guessing(self):
        outcomes = {SCREEN: _screen(),
                    WORLD: {"status": "rejected", "rule": "AL-RPL-03", "detail": "bad"}}
        result = check_views(_UID, _RGB, outcomes)
        self.assertIs(result["three_views"], False)
        self.assertEqual(result["entries"], [])
        self.assertIs(result["training_eligible"], False)

        # Only validated checked siblings are retained when others are missing.
        outcomes = _outcomes(WORLD, _ACTIVE, _POCKET)
        outcomes[_TRINKET] = {"status": "rejected", "rule": "AL-HUD-04", "detail": "bad"}
        result = check_views(_UID, _RGB, outcomes)
        self.assertEqual(set(_by_view(result)), {"B", "A"})
        self.assertEqual(len(result["entries"]), 1 + 2 + 4)
        self.assertIs(result["three_views"], False)

        # E still needs both room groups; A remains independently derived.
        outcomes = _outcomes(WORLD, ROOM_TASK, _POCKET)
        outcomes[DOOR_TASK] = {"status": "blocked", "rule": "AL-SCR-01"}
        result = check_views(_UID, _RGB, outcomes)
        groups = _by_view(result)
        self.assertEqual(set(groups), {"B", "A"})
        self.assertEqual(len(groups["A"]), 4)
        self.assertIs(result["three_views"], False)

        # Any single reconstructed A view together with B and E is three-view.
        outcomes = _outcomes(WORLD, ROOM_TASK, DOOR_TASK, _ACTIVE)
        result = check_views(_UID, _RGB, outcomes)
        self.assertEqual(len(result["entries"]), 4)
        self.assertIs(result["three_views"], True)

    def test_inputs_are_not_modified(self):
        outcomes = _outcomes()
        before = deepcopy(outcomes)
        rgb = _RGB
        result = check_views(_UID, rgb, outcomes)
        self.assertEqual(outcomes, before)
        self.assertIs(rgb, _RGB)
        self.assertIs(result["training_eligible"], False)

    def test_invalid_uid_rgb_or_outcomes_rejected(self):
        for uid in (None, "", "bad uid", "x" * 776, 1):
            with self.subTest(uid=uid), self.assertRaises(ValueError):
                check_views(uid, _RGB, _outcomes())
        for rgb in (_RGB[:-1], _RGB + b"\0", bytearray(_RGB), memoryview(_RGB), None):
            with self.subTest(rgb=type(rgb)), self.assertRaises(ValueError):
                check_views(_UID, rgb, _outcomes())
        for outcomes in (None, [], "x"):
            with self.subTest(outcomes=outcomes), self.assertRaises(ValueError):
                check_views(_UID, _RGB, outcomes)


class _BTests(unittest.TestCase):
    def test_mixed_bodies_cannot_coexist_with_checked_empty_expert_results(self):
        lanes = {lane: [] for lane in WORLD_LANES}
        lanes["player"] = [(399, 22, 455, 88)]
        tasks = {"TG-8C-BOMB-AREA-ENV": "AL-FX-03", "TG-8A-PROJECTILE": "AL-FX-01"}
        empty = {task: _checked(world_labels(task, {"world": lanes})) for task in tasks}
        lanes["bomb"] = [(281, 150, 315, 192)]
        lanes["projectile"] = [(472, 170, 496, 194)]
        world = _checked(world_labels(WORLD, {"world": lanes}))
        outcomes = {SCREEN: _screen(), WORLD: world, **{task: {"status": "rejected"} for task in tasks}}
        self.assertEqual([e["view"] for e in check_views(_UID, _RGB, outcomes)["entries"]], ["B"])
        with self.assertRaisesRegex(ReplayError, "AL-ROOM-04"):
            check_views(_UID, _RGB, {**outcomes, ROOM_TASK: _room(), DOOR_TASK: _doors()})
        for task, rule in tasks.items():
            with self.subTest(task=task), self.assertRaisesRegex(ValueError, rule):
                check_views(_UID, _RGB, {**outcomes, task: empty[task]})

    def test_mixed_bomb_extent_and_position_are_bound_to_the_whole_composition(self):
        lanes = {lane: [] for lane in WORLD_LANES}
        lanes["player"] = [(399, 22, 455, 88)]
        lanes["bomb"] = [(281, 150, 315, 192)]
        lanes["projectile"] = [(472, 170, 496, 194)]
        for lane, shifted in (("bomb", (0, 0, 34, 42)), ("bomb", (128, 53, 166, 95)),
                              ("projectile", (405, 149, 429, 173)), ("player", (87, 178, 143, 244))):
            with self.subTest(lane=lane, shifted=shifted):
                expected = world_labels(WORLD, {"world": lanes})
                expected.labels["world"][lane][0]["box"] = asdict(views.frame_norm_box(shifted, 854, 480))
                with self.assertRaisesRegex(ValueError, "bomb|world"):
                    check_views(_UID, _RGB, {SCREEN: _screen(), WORLD: _checked(expected)})
                with self.assertRaisesRegex(ValueError, "AL-RPL-03"):
                    world_labels(WORLD, {"world": {**lanes, lane: [shifted]}})

    def test_checked_water_masks_must_match_on_both_routes(self):
        proof = {"world": {lane: [] for lane in WORLD_LANES}}
        proof["world"]["player"] = [(399, 308, 455, 374)]
        mask = np.zeros((480, 854), bool)
        mask[190:197, 275:285] = True
        proof["creeps"] = views.creep_components({"red": mask}, 854, 480)
        proof["world"]["creeps"] = [proof["creeps"][0]["box_px"]]
        task = "TG-8D-CREEP"
        outcomes = {SCREEN: _screen(), WORLD: _checked(world_labels(WORLD, proof)),
                    task: _checked(world_labels(task, proof))}
        self.assertEqual([e["view"] for e in check_views(_UID, _RGB, outcomes)["entries"]], ["B"])
        for name in (WORLD, task):
            with self.subTest(task=name), self.assertRaisesRegex(ValueError, "creep"):
                other = deepcopy(proof)
                other["creeps"][0]["kind"] = "green"
                check_views(_UID, _RGB, outcomes | {name: _checked(world_labels(name, other))})

    def test_world_uses_detector_load_and_rejects_tampering(self):
        with patch.object(basic_world, "detector_load",
                          wraps=basic_world.detector_load) as load:
            result = check_views(_UID, _RGB, _outcomes(WORLD))
        load.assert_called_once_with(_outcomes(WORLD)[WORLD]["labels"])
        self.assertEqual([e["view"] for e in result["entries"]], ["B"])

        def rejected(mutate):
            outcomes = _outcomes(WORLD)
            mutate(outcomes[WORLD]["labels"])
            with self.assertRaises(ValueError):
                check_views(_UID, _RGB, outcomes)

        rejected(lambda labels: labels["world"].pop("creeps"))
        rejected(lambda labels: labels["world"].update(unknown=[]))
        rejected(lambda labels: labels.update(hidden={}))
        rejected(lambda labels: labels["world"]["player"][0].update(extra=1))
        rejected(lambda labels: labels["world"]["player"][0]["box"].update(x_min=0.1))
        rejected(lambda labels: labels["world"]["player"].append(
            deepcopy(labels["world"]["player"][0])))

    def test_illegal_or_missing_status_is_rejected_even_when_unused(self):
        base = _outcomes()
        for task in tuple(base):
            for status in ("missing", None, "unknown", "", 1):
                outcomes = deepcopy(base)
                if status == "missing":
                    del outcomes[task]["status"]
                else:
                    outcomes[task]["status"] = status
                with self.subTest(task=task, status=status), self.assertRaises(ValueError):
                    check_views(_UID, _RGB, outcomes)
        for outcome in ({"status": "invalid"}, {}, {"labels": {}}):
            outcomes = _outcomes()
            outcomes["TG-X-UNRELATED"] = outcome
            with self.subTest(unrelated=outcome), self.assertRaises(ValueError):
                check_views(_UID, _RGB, outcomes)
        outcomes = {SCREEN: {"status": "rejected", "rule": "AL-SCR-01", "detail": "x"},
                    _ACTIVE: {}}
        with self.assertRaises(ValueError):
            check_views(_UID, _RGB, outcomes)

    def test_legal_nonchecked_statuses_are_skipped(self):
        for task, absent in ((WORLD, "B"), (_ACTIVE, "A")):
            for outcome in ({"status": "rejected"}, {"status": "blocked"}):
                outcomes = _outcomes(task)
                outcomes[task] = outcome
                with self.subTest(task=task, outcome=outcome):
                    result = check_views(_UID, _RGB, outcomes)
                    self.assertNotIn(absent, _by_view(result))
        for outcome in ({"status": "rejected"}, {"status": "blocked"}):
            outcomes = _outcomes(_ACTIVE)
            outcomes["TG-X-UNRELATED"] = outcome
            with self.subTest(unrelated=outcome):
                result = check_views(_UID, _RGB, outcomes)
                self.assertIn("A", _by_view(result))

    def test_world_and_creep_leaves_match_actual_task_proof(self):
        proof_empty = {"world": {lane: [] for lane in WORLD_LANES}}
        proof_empty["world"]["player"] = [(399, 308, 455, 374)]
        mask = np.zeros((480, 854), bool)
        mask[190:197, 275:285] = True
        proof_creep = deepcopy(proof_empty)
        proof_creep["creeps"] = views.creep_components({"red": mask}, 854, 480)
        proof_creep["world"]["creeps"] = [proof_creep["creeps"][0]["box_px"]]
        cases = (
            (WORLD, proof_empty, "/world/player/0/box/x_min"),
            (WORLD, proof_empty, "/world/creeps"),
            ("TG-8D-CREEP", proof_empty, "/combat_effects/creeps"),
            (WORLD, proof_creep, "/world/creeps/0/kind"),
            ("TG-8D-CREEP", proof_creep, "/combat_effects/creeps/0/mask/counts/0"),
        )
        for task, proof, pointer in cases:
            rules = world_rules(Mock(return_value=proof))
            expected = {name: _checked(rules[name].new_labeler()(None, None))
                        for name in (WORLD, "TG-8D-CREEP") if name == WORLD or task == WORLD
                        or proof["world"]["creeps"]}
            if task != WORLD and task not in expected:
                expected[task] = _checked(rules[task].new_labeler()(None, None))
            outcomes = {SCREEN: _screen(), **expected}
            with self.subTest(task=task, pointer=pointer, kind="positive"):
                result = check_views(_UID, _RGB, outcomes)
                self.assertEqual([e["view"] for e in result["entries"]], ["B"])
            base = rules[task].new_labeler()(None, None)
            leaf = base.leaves[pointer]
            other_rule = "AL-ENU-01" if leaf.rule_id != "AL-ENU-01" else "AL-FX-04"
            for label, replacement in (
                ("rule", LeafConclusion(leaf.state, other_rule, leaf.reason)),
                ("reason", LeafConclusion(leaf.state, leaf.rule_id, "unexpected")),
            ):
                outcomes = {SCREEN: _screen(), **expected}
                tampered = deepcopy(base)
                tampered.leaves[pointer] = replacement
                outcomes[task] = _checked(tampered)
                with self.subTest(task=task, pointer=pointer, kind=label), \
                        self.assertRaises(ValueError):
                    check_views(_UID, _RGB, outcomes)

    def test_missing_or_nonchecked_world_is_skipped(self):
        for outcome in ({"status": "blocked", "rule": "AL-SCR-01"},
                        {"status": "rejected", "rule": "AL-RPL-03", "detail": "x"}):
            outcomes = _outcomes()
            outcomes[WORLD] = outcome
            result = check_views(_UID, _RGB, outcomes)
            self.assertNotIn("B", _by_view(result))
            self.assertIs(result["three_views"], False)
        outcomes = _outcomes(WORLD)
        del outcomes[WORLD]
        self.assertEqual(_by_view(check_views(_UID, _RGB, outcomes)).get("B", []), [])


class _ETests(unittest.TestCase):
    def test_both_room_groups_are_required_for_e(self):
        outcomes = _outcomes(WORLD, ROOM_TASK, DOOR_TASK)
        self.assertEqual(len(_by_view(check_views(_UID, _RGB, outcomes))["E"]), 1)
        for missing in (ROOM_TASK, DOOR_TASK):
            outcomes = _outcomes(WORLD, ROOM_TASK, DOOR_TASK)
            del outcomes[missing]
            self.assertNotIn("E", _by_view(check_views(_UID, _RGB, outcomes)))
            outcomes = _outcomes(WORLD, ROOM_TASK, DOOR_TASK)
            outcomes[missing] = {"status": "rejected", "rule": "AL-ROOM-01", "detail": "x"}
            self.assertNotIn("E", _by_view(check_views(_UID, _RGB, outcomes)))

    def test_room_fields_must_be_complete_exact_and_hidden_free(self):
        room_fields = ("shape", "floor_box", "floor_outline", "room_type_id",
                       "functional_decorations", "water_current_direction")
        for field in room_fields:
            outcomes = _outcomes(ROOM_TASK, DOOR_TASK)
            outcomes[ROOM_TASK]["labels"]["room"].pop(field)
            with self.subTest(missing=field), self.assertRaises(ValueError):
                check_views(_UID, _RGB, outcomes)
        for mutate in (
            lambda labels: labels.update(hidden={}),
            lambda labels: labels["room"].update(seed=1),
            lambda labels: labels["room"]["floor_box"].update(extra=1),
            lambda labels: labels["room"]["floor_outline"][0].update(extra=1),
            lambda labels: labels["room"]["functional_decorations"].append({
                "kind": "dice_floor", "box": {"x_min": 0, "y_min": 0,
                                              "x_max": 1, "y_max": 1},
                "dice_pips": 3, "hidden": True,
            }),
            lambda labels: labels["room"].update(room_type_id=True),
            lambda labels: labels["room"].update(room_type_id=2),
            lambda labels: labels["room"].update(water_current_direction="up"),
            lambda labels: labels["room"].update(water_current_direction="left_down"),
            lambda labels: labels["room"].update(shape="unknown"),
        ):
            outcomes = _outcomes(ROOM_TASK, DOOR_TASK)
            mutate(outcomes[ROOM_TASK]["labels"])
            del outcomes[ROOM_TASK]["label_sha256"]
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                check_views(_UID, _RGB, outcomes)

    def test_door_and_entrance_fields_must_be_complete_exact_and_hidden_free(self):
        for field in ("doors", "entrances"):
            outcomes = _outcomes(ROOM_TASK, DOOR_TASK)
            outcomes[DOOR_TASK]["labels"]["room"].pop(field)
            with self.subTest(missing=field), self.assertRaises(ValueError):
                check_views(_UID, _RGB, outcomes)
        for mutate in (
            lambda labels: labels["room"].update(seed=1),
            lambda labels: labels["room"]["doors"][0].update(id=7),
            lambda labels: labels["room"]["doors"][0].update(state="hidden"),
            lambda labels: labels["room"]["doors"][0].update(state="locked"),
            lambda labels: labels["room"]["doors"][0].update(slot=9),
            lambda labels: labels["room"]["doors"][0]["box"].update(extra=1),
            lambda labels: labels["room"]["doors"][1].update(
                slot=labels["room"]["doors"][0]["slot"]),
            lambda labels: labels["room"]["entrances"].append({
                "type": "downstairs", "shape": "standard", "state": "idle",
                "box": {"x_min": 0, "y_min": 0, "x_max": 1, "y_max": 1},
                "center": {"x": 0.5, "y": 0.5}, "hidden": True,
            }),
            lambda labels: labels["room"]["entrances"].append({
                "type": "crawlspace", "shape": "standard", "state": "idle",
                "box": {"x_min": 0, "y_min": 0, "x_max": 1, "y_max": 1},
                "center": {"x": 0.5, "y": 0.5},
            }),
        ):
            outcomes = _outcomes(ROOM_TASK, DOOR_TASK)
            mutate(outcomes[DOOR_TASK]["labels"])
            del outcomes[DOOR_TASK]["label_sha256"]
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                check_views(_UID, _RGB, outcomes)

    def test_missing_room_proof_leaves_cannot_produce_a_reference(self):
        for task in (ROOM_TASK, DOOR_TASK):
            outcomes = _outcomes(ROOM_TASK, DOOR_TASK)
            outcomes[task]["leaves"].popitem()
            with self.subTest(task=task), self.assertRaises(ValueError):
                check_views(_UID, _RGB, outcomes)


class _ATests(unittest.TestCase):
    def test_each_empty_hud_parent_emits_only_its_measured_crop_count(self):
        for task, selections in _A_ROUTES.items():
            with self.subTest(task=task):
                result = check_views(_UID, _RGB, _outcomes(task))
                entries = result["entries"]
                self.assertEqual(len(entries), len(selections))
                self.assertIs(result["three_views"], False)
                self.assertIs(result["training_eligible"], False)
                for entry, (region, slot) in zip(entries, selections, strict=True):
                    expected = views.hud_crop_index(_UID, region, slot)
                    self.assertEqual(entry["view"], "A")
                    self.assertEqual(entry["subject"], expected["subject"])
                    self.assertEqual(entry["route"], expected["route"])
                    self.assertEqual(entry["crop"], expected)

    def test_nonempty_tampered_labels_or_leaves_are_rejected_not_guessed(self):
        active = _outcomes(_ACTIVE)[_ACTIVE]
        active_nonempty = deepcopy(active)
        active_nonempty["labels"]["hud"]["active_items"] = [{
            "slot": "primary", "selected": True, "item_id": 1,
        }]
        pocket = deepcopy(_outcomes(_POCKET)[_POCKET])
        pocket["labels"]["hud"]["pocket"]["slots"][0]["present"] = True
        trinket = deepcopy(_outcomes(_TRINKET)[_TRINKET])
        trinket["labels"]["hud"]["held_items"]["trinkets"] = [{
            "slot": 0, "trinket_id": 1, "golden": False, "display_collectible_id": None,
        }]
        for task, bad in ((_ACTIVE, active_nonempty), (_POCKET, pocket), (_TRINKET, trinket)):
            with self.subTest(task=task, kind="labels"):
                outcomes = _outcomes()
                outcomes[task] = bad
                with self.assertRaises(ValueError):
                    check_views(_UID, _RGB, outcomes)
        for task in (_ACTIVE, _POCKET, _TRINKET):
            with self.subTest(task=task, kind="leaves"):
                outcomes = _outcomes()
                leaves = deepcopy(outcomes[task]["leaves"])
                first = next(iter(leaves))
                leaves[first]["reason"] = "unexpected"
                outcomes[task]["leaves"] = leaves
                with self.assertRaises(ValueError):
                    check_views(_UID, _RGB, outcomes)
                outcomes = _outcomes()
                del outcomes[task]["leaves"]
                with self.assertRaises(ValueError):
                    check_views(_UID, _RGB, outcomes)
                outcomes = _outcomes()
                outcomes[task]["labels"]["hud"]["hidden"] = {}
                with self.assertRaises(ValueError):
                    check_views(_UID, _RGB, outcomes)

    def test_unknown_or_rejected_hud_groups_are_skipped(self):
        outcomes = _outcomes()
        outcomes["TG-2A-HEALTH"] = {"status": "checked", "labels": {"hud": {"health": {}}},
                                    "leaves": {}}
        outcomes[_ACTIVE] = {"status": "rejected", "rule": "AL-HUD-02", "detail": "x"}
        result = check_views(_UID, _RGB, outcomes)
        self.assertEqual(len(_by_view(result)["A"]), 6)
        outcomes[_POCKET] = {"status": "blocked", "rule": "AL-SCR-01"}
        outcomes[_TRINKET] = {"status": "rejected", "rule": "AL-HUD-04", "detail": "x"}
        result = check_views(_UID, _RGB, outcomes)
        self.assertNotIn("A", _by_view(result))
        self.assertIs(result["three_views"], False)
