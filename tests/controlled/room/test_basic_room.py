"""Static-contract and rejection tests for the measured basic room rules."""

from __future__ import annotations

import unittest
from copy import deepcopy
from types import SimpleNamespace

from isaacvision.controlled.room.basic_room import room_rules
from isaacvision.dataset.replay import (
    LeafConclusion,
    ReplayError,
    TaskLabels,
    TaskRule,
    validate_labels,
)

_WIDTH, _HEIGHT = 854, 480
_ROOM = "AL-ROOM-01"
_DOOR = "AL-ROOM-02"
_ENTRANCE = "AL-ROOM-03"
_TYPE = "AL-ROOM-04"
_DECOR = "AL-ROOM-05"
_GEOMETRY = "AL-RPL-03"


def _norm_box(px):
    left, top, right, bottom = px
    return {
        "x_min": left / _WIDTH,
        "y_min": top / _HEIGHT,
        "x_max": right / _WIDTH,
        "y_max": bottom / _HEIGHT,
    }


def _contribution(px, changed):
    return {
        "changed_rgb": changed,
        "box_px": px,
        "box": _norm_box(px),
        "native_mask_sha256": "a" * 64,
        "mask_sha256": "b" * 64,
    }


def _proof():
    return {
        "floor": {
            "status": "matched",
            "draw": 4,
            "water_transfer": None,
            "floor_box": _norm_box((89, 58, 765, 422)),
            "floor_outline": [
                {"x": 89 / _WIDTH, "y": 58 / _HEIGHT},
                {"x": 765 / _WIDTH, "y": 58 / _HEIGHT},
                {"x": 765 / _WIDTH, "y": 422 / _HEIGHT},
                {"x": 89 / _WIDTH, "y": 422 / _HEIGHT},
            ],
            "reason": "precomposed floor stencil in the current viewport",
        },
        "walls": {
            "status": "candidate",
            "reason": "basic_room_closed_four_walls",
            "walls": [
                {"side": "left", "draw": 5, "first": 0, "box": [-15, -46, 89, 526],
                 "contribution": _contribution((0, 0, 89, 480), 33518)},
                {"side": "right", "draw": 5, "first": 2, "box": [765, -46, 869, 526],
                 "contribution": _contribution((765, 0, 851, 480), 34544)},
                {"side": "up", "draw": 5, "first": 4, "box": [89, -46, 765, 58],
                 "contribution": _contribution((89, 0, 765, 58), 37684)},
                {"side": "down", "draw": 5, "first": 6, "box": [89, 422, 765, 526],
                 "contribution": _contribution((89, 422, 765, 480), 35024)},
            ],
        },
        "tutorial": {
            "status": "candidate",
            "reason": "measured_tutorial_floor_type_1",
            "room_type_id": 1,
        },
        "open_doors": {
            "status": "candidate",
            "reason": "basic_room_open_door_templates_match",
            "doors": [
                {"slot": 0, "type": "curse", "state": "open",
                 "ranges": [[6, 0, 2], [6, 2, 2]],
                 "contribution": _contribution((27, 190, 93, 288), 4852)},
                {"slot": 2, "type": "treasure", "state": "open",
                 "ranges": [[7, 0, 2], [7, 2, 2]],
                 "contribution": _contribution((761, 192, 837, 290), 5360)},
                {"slot": 3, "type": "normal", "state": "open",
                 "ranges": [[8, 0, 2], [8, 2, 2]],
                 "contribution": _contribution((377, 418, 475, 480), 4464)},
            ],
        },
        "world": {"not_read": True},
    }


class _NoObservation:
    @property
    def observation(self):
        raise AssertionError("hidden observation must not be read")

    @property
    def snapshot(self):
        raise AssertionError("hidden snapshot must not be read")


def _rules(proof=None):
    source = _proof() if proof is None else proof
    calls = []

    def prove(evidence, replay):
        calls.append((evidence, replay))
        return deepcopy(source)

    rules = room_rules(prove)
    return rules, calls


def _evidence():
    return _NoObservation()


_REPLAY = SimpleNamespace(
    inventory=(SimpleNamespace(primitives=[
        SimpleNamespace(id=f"d{draw}-t{part}-n2",
                        replacements=tuple(f"door-{n}" for n in range(count)) if not part else ())
        for draw, count in enumerate((62, 69, 70), 6) for part in (0, 2)]),),
    matching_candidates=lambda *_: ("door-0",))


class _ValidProjectionTests(unittest.TestCase):
    def test_returned_task_groups_are_exact_local_rules(self):
        rules, _ = _rules()
        self.assertEqual(set(rules), {"TG-6A-ROOM", "TG-6B-DOORS-ENTR"})
        self.assertTrue(all(type(rule) is TaskRule for rule in rules.values()))
        for rule in rules.values():
            self.assertIsNot(rule.new_labeler(), rule.new_labeler())
        with self.assertRaises(TypeError):
            room_rules(None)

    def test_room_labels_project_measured_geometry_with_exact_rule_ids(self):
        rules, calls = _rules()
        result = rules["TG-6A-ROOM"].new_labeler()(_evidence(), _REPLAY)
        self.assertEqual(len(calls), 1)
        self.assertEqual(result.labels, {
            "room": {
                "shape": "normal",
                "floor_box": _norm_box((89, 58, 765, 422)),
                "floor_outline": [
                    {"x": 89 / _WIDTH, "y": 58 / _HEIGHT},
                    {"x": 765 / _WIDTH, "y": 58 / _HEIGHT},
                    {"x": 765 / _WIDTH, "y": 422 / _HEIGHT},
                    {"x": 89 / _WIDTH, "y": 422 / _HEIGHT},
                ],
                "room_type_id": 1,
                "functional_decorations": [],
                "water_current_direction": "none",
            }
        })
        expected = {
            "/room/shape": _ROOM,
            "/room/room_type_id": _TYPE,
            "/room/functional_decorations": _DECOR,
            "/room/water_current_direction": _DECOR,
        }
        expected.update({f"/room/floor_box/{key}": _ROOM
                         for key in ("x_min", "y_min", "x_max", "y_max")})
        for index in range(4):
            for key in ("x", "y"):
                expected[f"/room/floor_outline/{index}/{key}"] = _ROOM
        self.assertEqual(result.leaves, {
            pointer: LeafConclusion("VALUE", rule) for pointer, rule in expected.items()
        })
        self.assertEqual(len(result.leaves), 16)
        validate_labels(result, frozenset(result.leaves))

    def test_door_labels_project_open_slots_and_confirmed_absent_entrances(self):
        rules, calls = _rules()
        result = rules["TG-6B-DOORS-ENTR"].new_labeler()(_evidence(), _REPLAY)
        self.assertEqual(len(calls), 1)
        boxes = {
            0: _norm_box((27, 190, 93, 288)),
            2: _norm_box((761, 192, 837, 290)),
            3: _norm_box((377, 418, 475, 480)),
        }
        types = {0: "curse", 2: "treasure", 3: "normal"}
        self.assertEqual(result.labels, {
            "room": {
                "doors": [
                    {"slot": slot, "type": types[slot], "state": None, "box": boxes[slot]}
                    for slot in (0, 2, 3)
                ],
                "entrances": [],
            }
        })
        expected = {"/room/entrances": _ENTRANCE}
        for index in range(3):
            for key, rule in (("slot", _DOOR), ("type", _DOOR), ("state", _DOOR),
                              ("x_min", _GEOMETRY), ("y_min", _GEOMETRY),
                              ("x_max", _GEOMETRY), ("y_max", _GEOMETRY)):
                pointer = (f"/room/doors/{index}/{key}" if key in ("slot", "type", "state")
                           else f"/room/doors/{index}/box/{key}")
                expected[pointer] = rule
        self.assertEqual(result.leaves, {
            pointer: (LeafConclusion("UNK", rule, "stable_and_transition_poses_match")
                      if pointer.endswith("/state") else LeafConclusion("VALUE", rule))
            for pointer, rule in expected.items()
        })
        self.assertEqual(len(result.leaves), 22)
        validate_labels(result, frozenset(result.leaves))

    def test_array_order_is_irrelevant_and_output_is_canonical(self):
        proof = _proof()
        proof["walls"]["walls"].reverse()
        proof["open_doors"]["doors"].reverse()
        rules, _ = _rules(proof)
        room = rules["TG-6A-ROOM"].new_labeler()(_evidence(), _REPLAY)
        doors = rules["TG-6B-DOORS-ENTR"].new_labeler()(_evidence(), _REPLAY)
        self.assertEqual([door["slot"] for door in doors.labels["room"]["doors"]], [0, 2, 3])
        self.assertEqual(room.labels["room"]["shape"], "normal")

    def test_world_key_is_not_required_or_accessed(self):
        proof = _proof()
        del proof["world"]
        rules, _ = _rules(proof)
        self.assertEqual(rules["TG-6A-ROOM"].new_labeler()(_evidence(), _REPLAY)
                         .labels["room"]["room_type_id"], 1)
        self.assertEqual(len(rules["TG-6B-DOORS-ENTR"].new_labeler()(_evidence(), _REPLAY)
                             .labels["room"]["doors"]), 3)


class _ValidatorTests(unittest.TestCase):
    def test_validator_rechecks_proof_and_accepts_identical_result(self):
        rules, calls = _rules()
        rule = rules["TG-6A-ROOM"]
        evidence, replay = _evidence(), _REPLAY
        result = rule.new_labeler()(evidence, replay)
        self.assertEqual(len(calls), 1)
        self.assertEqual(rule.validator(evidence, replay, deepcopy(result)),
                         frozenset(result.leaves))
        self.assertEqual(len(calls), 2)
        doors = rules["TG-6B-DOORS-ENTR"]
        result = doors.new_labeler()(evidence, replay)
        self.assertEqual(len(calls), 3)
        self.assertEqual(doors.validator(evidence, replay, deepcopy(result)),
                         frozenset(result.leaves))
        self.assertEqual(len(calls), 4)

    def test_validator_requires_an_independent_room_proof_with_optional_explanation(self):
        rules, _ = _rules()
        rule = rules["TG-6A-ROOM"]
        evidence = _evidence()
        result = rule.new_labeler()(evidence, _REPLAY)
        result.leaves["/room/room_type_id"] = LeafConclusion("VALUE", _TYPE, "visible tutorial")
        self.assertEqual(rule.validator(evidence, _REPLAY, result), frozenset(result.leaves))
        result.labels["room"]["room_type_id"] = 2
        with self.assertRaisesRegex(ReplayError, _ROOM):
            rule.validator(evidence, _REPLAY, result)

    def test_validator_rejects_changed_labels_leaves_and_proof_projection(self):
        rules, _ = _rules()
        evidence, replay = _evidence(), _REPLAY
        for task, mutate in (
            ("TG-6A-ROOM", lambda labels: labels["room"].__setitem__("shape", "tall")),
            ("TG-6A-ROOM", lambda labels: labels["room"]["floor_box"].__setitem__(
                "x_min", 88 / _WIDTH)),
            ("TG-6A-ROOM", lambda labels: labels["room"].__setitem__("room_type_id", 2)),
            ("TG-6A-ROOM", lambda labels: labels["room"].__setitem__(
                "water_current_direction", "left")),
            ("TG-6B-DOORS-ENTR", lambda labels: labels["room"]["doors"][0].__setitem__(
                "type", "normal")),
            ("TG-6B-DOORS-ENTR", lambda labels: labels["room"]["doors"][1]["box"].__setitem__(
                "x_max", 838 / _WIDTH)),
            ("TG-6B-DOORS-ENTR", lambda labels: labels["room"].__setitem__(
                "entrances", None)),
        ):
            with self.subTest(task=task, mutate=mutate):
                rule = rules[task]
                result = rule.new_labeler()(evidence, replay)
                altered = deepcopy(result)
                mutate(altered.labels)
                with self.assertRaises(ReplayError) as raised:
                    rule.validator(evidence, replay, altered)
                self.assertIn(raised.exception.rule_id, (_ROOM, _DOOR))

        rule = rules["TG-6A-ROOM"]
        baseline = rule.new_labeler()(evidence, replay)
        altered = deepcopy(baseline)
        altered.leaves["/room/shape"] = LeafConclusion("UNK", _ROOM, "changed")
        with self.assertRaisesRegex(ReplayError, _ROOM):
            rule.validator(evidence, replay, altered)
        altered = deepcopy(baseline)
        altered.leaves["/room/extra"] = LeafConclusion("VALUE", _ROOM)
        with self.assertRaisesRegex(ReplayError, _ROOM):
            rule.validator(evidence, replay, altered)
        altered = deepcopy(baseline)
        del altered.leaves["/room/shape"]
        with self.assertRaisesRegex(ReplayError, _ROOM):
            rule.validator(evidence, replay, altered)
        with self.assertRaisesRegex(ReplayError, _ROOM):
            rule.validator(evidence, replay, baseline.labels)
        with self.assertRaisesRegex(ReplayError, _ROOM):
            rule.validator(evidence, replay, TaskLabels({"room": {}}, {}))

    def test_validator_independently_uses_second_proof(self):
        proof = _proof()
        count = {"value": 0}

        def prove(evidence, replay):
            count["value"] += 1
            result = deepcopy(proof)
            if count["value"] == 2:
                result["tutorial"]["room_type_id"] = None
            return result

        rule = room_rules(prove)["TG-6A-ROOM"]
        evidence, replay = _evidence(), _REPLAY
        result = rule.new_labeler()(evidence, replay)
        with self.assertRaisesRegex(ReplayError, _TYPE):
            rule.validator(evidence, replay, result)
        self.assertEqual(count["value"], 2)

    def test_prove_rejection_propagates(self):
        def prove(evidence, replay):
            raise ReplayError("AL-RPL-01", "replay mismatch")

        rules = room_rules(prove)
        for task in ("TG-6A-ROOM", "TG-6B-DOORS-ENTR"):
            with self.subTest(task=task), self.assertRaisesRegex(
                    ReplayError, "replay mismatch"):
                rules[task].new_labeler()(_evidence(), _REPLAY)


class _RoomRejectionTests(unittest.TestCase):
    def assert_rejected(self, proof, rule_id=None):
        rules, _ = _rules(proof)
        with self.assertRaises(ReplayError) as raised:
            rules["TG-6A-ROOM"].new_labeler()(_evidence(), _REPLAY)
        if rule_id is not None:
            self.assertEqual(raised.exception.rule_id, rule_id)

    def test_floor_contract_rejects_any_other_geometry_or_water(self):
        cases = []
        for field, value in (
            ("status", "unresolved"),
            ("water_transfer", {"draw": 1}),
            ("draw", True),
            ("reason", None),
        ):
            cases.append((f"floor-{field}", lambda p, f=field, v=value:
                          p["floor"].__setitem__(f, v)))
        for key in ("x_min", "y_min", "x_max", "y_max"):
            cases.append((f"floor-box-{key}", lambda p, k=key:
                          p["floor"]["floor_box"].__setitem__(k,
                              p["floor"]["floor_box"][k] + 1e-4)))
        cases.extend((
            ("floor-box-missing", lambda p: p["floor"]["floor_box"].pop("x_min")),
            ("floor-box-extra", lambda p: p["floor"]["floor_box"].__setitem__("z", 0)),
            ("floor-outline-short", lambda p: p["floor"]["floor_outline"].pop()),
            ("floor-outline-extra", lambda p: p["floor"]["floor_outline"].append(
                {"x": 0.5, "y": 0.5})),
            ("floor-outline-reversed", lambda p: p["floor"]["floor_outline"].reverse()),
            ("floor-outline-shift", lambda p: p["floor"]["floor_outline"][0].__setitem__(
                "x", 90 / _WIDTH)),
            ("floor-outline-bool", lambda p: p["floor"]["floor_outline"][0].__setitem__(
                "y", True)),
            ("floor-missing", lambda p: p.pop("floor")),
            ("floor-not-dict", lambda p: p.__setitem__("floor", [])),
        ))
        for name, mutate in cases:
            with self.subTest(name=name):
                proof = _proof()
                mutate(proof)
                self.assert_rejected(proof, _ROOM)

    def test_walls_contract_rejects_missing_sides_bad_projection_and_layers(self):
        cases = []
        for name, mutate in (
            ("status", lambda p: p["walls"].__setitem__("status", "unresolved")),
            ("missing", lambda p: p.pop("walls")),
            ("short", lambda p: p["walls"]["walls"].pop()),
            ("duplicate", lambda p: p["walls"]["walls"].__setitem__(
                3, deepcopy(p["walls"]["walls"][0]))),
            ("unknown-side", lambda p: p["walls"]["walls"][0].__setitem__("side", "top")),
            ("projection", lambda p: p["walls"]["walls"][0].__setitem__(
                "box", [-15, -46, 90, 526])),
            ("draw-bool", lambda p: p["walls"]["walls"][0].__setitem__("draw", True)),
            ("first-odd", lambda p: p["walls"]["walls"][0].__setitem__("first", 1)),
            ("missing-contribution", lambda p: p["walls"]["walls"][0].pop("contribution")),
            ("zero-changed", lambda p: p["walls"]["walls"][0]["contribution"].__setitem__(
                "changed_rgb", 0)),
            ("excess-changed", lambda p: p["walls"]["walls"][0]["contribution"].__setitem__(
                "changed_rgb", 89 * 480 + 1)),
            ("empty-box", lambda p: p["walls"]["walls"][0]["contribution"].__setitem__(
                "box_px", None)),
            ("directed-box", lambda p: p["walls"]["walls"][0]["contribution"].__setitem__(
                "box_px", [0, 0, 88, 480])),
            ("displaced-wall-box", lambda p: p["walls"]["walls"][0]["contribution"].__setitem__(
                "box_px", [10, 0, 89, 480])),
            ("inclusive-box", lambda p: p["walls"]["walls"][0]["contribution"].__setitem__(
                "box", {**_norm_box((0, 0, 89, 480)),
                        "x_max": 88 / _WIDTH})),
            ("bad-hash", lambda p: p["walls"]["walls"][0]["contribution"].__setitem__(
                "mask_sha256", "A" * 64)),
        ):
            cases.append((name, mutate))
        for name, mutate in cases:
            with self.subTest(name=name):
                proof = _proof()
                mutate(proof)
                self.assert_rejected(proof)

    def test_tutorial_type_must_be_explicitly_proven_one(self):
        cases = (
            ("missing", lambda p: p.pop("tutorial")),
            ("not-dict", lambda p: p.__setitem__("tutorial", None)),
            ("status", lambda p: p["tutorial"].__setitem__("status", "unresolved")),
            ("reason-empty", lambda p: p["tutorial"].__setitem__("reason", " ")),
            ("reason-type", lambda p: p["tutorial"].__setitem__("reason", None)),
            ("none", lambda p: p["tutorial"].__setitem__("room_type_id", None)),
            ("other", lambda p: p["tutorial"].__setitem__("room_type_id", 2)),
            ("bool", lambda p: p["tutorial"].__setitem__("room_type_id", True)),
            ("missing-id", lambda p: p["tutorial"].pop("room_type_id")),
        )
        for name, mutate in cases:
            with self.subTest(name=name):
                proof = _proof()
                mutate(proof)
                self.assert_rejected(proof, _TYPE)


class _DoorRejectionTests(unittest.TestCase):
    def assert_rejected(self, proof, rule_id=None):
        rules, _ = _rules(proof)
        with self.assertRaises(ReplayError) as raised:
            rules["TG-6B-DOORS-ENTR"].new_labeler()(_evidence(), _REPLAY)
        if rule_id is not None:
            self.assertEqual(raised.exception.rule_id, rule_id)

    def test_door_contract_rejects_missing_wrong_slot_type_state_and_boxes(self):
        def set_door(index, key, value):
            def mutate(proof):
                proof["open_doors"]["doors"][index][key] = value
            return mutate

        def set_contribution(index, key, value):
            def mutate(proof):
                proof["open_doors"]["doors"][index]["contribution"][key] = value
            return mutate

        cases = (
            ("missing", lambda p: p.pop("open_doors")),
            ("status", lambda p: p["open_doors"].__setitem__("status", "unresolved")),
            ("reason", lambda p: p["open_doors"].__setitem__("reason", "")),
            ("short", lambda p: p["open_doors"]["doors"].pop()),
            ("extra", lambda p: p["open_doors"]["doors"].append(
                deepcopy(p["open_doors"]["doors"][0]))),
            ("not-list", lambda p: p["open_doors"].__setitem__("doors", None)),
            ("missing-contribution", lambda p: p["open_doors"]["doors"][0].pop(
                "contribution")),
            ("slot-mismatch", set_door(0, "slot", 2)),
            ("slot-bool", set_door(0, "slot", False)),
            ("curse-type", set_door(0, "type", "normal")),
            ("treasure-type", set_door(1, "type", "curse")),
            ("normal-type", set_door(2, "type", "treasure")),
            ("closed", set_door(0, "state", "closed")),
            ("null-state", set_door(1, "state", None)),
            ("locked", set_door(2, "state", "locked")),
            ("door-box-shift", set_contribution(0, "box_px", [28, 190, 93, 288])),
            ("door-box-wrong-slot", set_contribution(0, "box_px", [761, 192, 837, 290])),
            ("door-box-inclusive", set_contribution(0, "box",
                {**_norm_box((27, 190, 93, 288)), "x_max": 92 / _WIDTH})),
            ("door-box-bottom-inclusive", set_contribution(2, "box",
                {**_norm_box((761, 192, 837, 290)), "y_max": 289 / _HEIGHT})),
            ("door-changed-zero", set_contribution(2, "changed_rgb", 0)),
            ("door-changed-too-large", set_contribution(
                2, "changed_rgb", (475 - 377) * (480 - 418) + 1)),
            ("door-box-missing", lambda p: p["open_doors"]["doors"][0]["contribution"].pop(
                "box")),
            ("door-hash", set_contribution(1, "native_mask_sha256", "not-a-digest")),
            ("ranges-short", set_door(0, "ranges", [[6, 0, 2]])),
            ("ranges-three", set_door(0, "ranges", [[6, 0, 2], [6, 2, 2], [6, 4, 2]])),
            ("ranges-odd", set_door(0, "ranges", [[6, 1, 2], [6, 2, 2]])),
            ("ranges-count", set_door(0, "ranges", [[6, 0, 4], [6, 2, 2]])),
            ("ranges-neg", set_door(0, "ranges", [[-1, 0, 2], [6, 2, 2]])),
            ("ranges-bool", set_door(0, "ranges", [[True, 0, 2], [6, 2, 2]])),
            ("ranges-duplicate", set_door(1, "ranges", [[6, 0, 2], [6, 2, 2]])),
        )
        for name, mutate in cases:
            with self.subTest(name=name):
                proof = _proof()
                mutate(proof)
                self.assert_rejected(proof)

    def test_door_slot_and_contribution_must_match_independent_position(self):
        # Move the left-door contribution to an unsupported position while
        # keeping a valid normalized half-open box: no slot can be proven.
        proof = _proof()
        px = [400, 100, 466, 198]
        proof["open_doors"]["doors"][0]["contribution"] = _contribution(px, 100)
        self.assert_rejected(proof, _DOOR)

        # A real right-side box masquerading as slot 0 is classified as 2.
        proof = _proof()
        item0, item2 = proof["open_doors"]["doors"][0], proof["open_doors"]["doors"][1]
        item0["contribution"], item2["contribution"] = (
            item2["contribution"], item0["contribution"])
        self.assert_rejected(proof, _DOOR)

        # Duplicate visible slot boxes cannot substitute for the third door.
        proof = _proof()
        proof["open_doors"]["doors"][2]["contribution"] = deepcopy(
            proof["open_doors"]["doors"][0]["contribution"])
        proof["open_doors"]["doors"][2]["slot"] = 0
        self.assert_rejected(proof, _DOOR)

    def test_shared_floor_and_walls_contract_is_checked_for_doors_too(self):
        proof = _proof()
        proof["floor"]["floor_box"]["x_max"] -= 1e-4
        self.assert_rejected(proof, _ROOM)
        proof = _proof()
        proof["walls"]["walls"][0]["box"] = [-15, -46, 90, 526]
        self.assert_rejected(proof, _ROOM)
