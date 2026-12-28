"""Unit tests for the measured pedestal display labeler and crop checks."""

import unittest
from copy import deepcopy
from dataclasses import asdict
from unittest.mock import patch

from isaacvision.controlled.io import canonical
from isaacvision.controlled.world import pedestals
from isaacvision.controlled.world.pedestals import (
    BOXES,
    measured_stack,
    pedestal_crops,
    pedestal_labels,
)
from isaacvision.dataset.observations import FieldObservations
from isaacvision.dataset.replay import (
    LeafConclusion,
    ReplayError,
    TaskLabels,
    validate_labels,
)
from isaacvision.dataset.views import frame_norm_box, world_crop_index

UID = "frame-001"
WIDTH, HEIGHT = 854, 480
BASE = bytes(WIDTH * HEIGHT * 3)


def _pixel_frame(x, y, value=255):
    data = bytearray(BASE)
    offset = (y * WIDTH + x) * 3
    data[offset:offset + 3] = bytes((value, value, value))
    return bytes(data)


class _FakeReplay:
    """Apply a real full-frame crop comparison and stage per-address outcomes."""

    def __init__(self, steps):
        self.steps = list(steps)
        self.calls = []

    def matching_candidates(self, primitive_id, input_id, model_input):
        self.calls.append((primitive_id, input_id))
        step = self.steps.pop(0)
        if isinstance(step, BaseException):
            raise step
        original = model_input(BASE)
        matches = [name for name, frame in step
                   if model_input(frame) == original]
        if not matches:
            raise ReplayError("AL-RPL-04", "no replacement exactly matches the complete model input")
        return tuple(matches)


def _outside(x=0):
    return _pixel_frame(x, 0)


def _accepted_replay():
    return _FakeReplay([
        [("item-1", _outside()), ("item-2", _pixel_frame(270, 150))],
        [("item-2", _outside()), ("item-1", _pixel_frame(500, 150))],
    ])


def _accepted_labels():
    return pedestal_labels(UID, _accepted_replay(), ("d14-t0-n2", "d12-t0-n2"))


def _boxes():
    return [
        {"box": asdict(frame_norm_box(box, WIDTH, HEIGHT))}
        for box in BOXES
    ]


def _world(boxes):
    return TaskLabels({"world": {"pedestal_item": deepcopy(boxes)}}, {})


class _PedestalLabelsTests(unittest.TestCase):
    def test_two_separated_displays_can_exchange_icons_and_change_size(self):
        for items, boxes in (
            ((2, 1), ((250, 111, 304, 199), (483, 103, 537, 199))),
            ((154, 321), ((250, 101, 304, 199), (483, 107, 537, 199))),
            ((476, 19), ((250, 111, 304, 199), (482, 101, 542, 199))),
            ((681, 392), ((250, 105, 304, 199), (482, 99, 540, 199))),
        ):
            with self.subTest(items=items):
                replay = _FakeReplay([[(f"item-{i}", BASE)] for i in items])
                result = pedestal_labels(UID, replay, ("d14-t0-n2", "d12-t0-n2"), boxes)
                entries = result.labels["scene_objects"]["pedestal_items"]
                self.assertEqual(tuple(row["item_id"] for row in entries), items)
                targets = [{"box": asdict(frame_norm_box(box, WIDTH, HEIGHT))} for box in boxes]
                crops = pedestal_crops(UID, _world(targets), result)
                self.assertEqual(tuple(tuple(c["source_px"]) for c in crops), boxes)
                with self.assertRaises(ReplayError):
                    pedestal_crops(UID, _world(_boxes()), result)

    def test_shared_pixels_cannot_become_a_unique_identity_or_an_expert_view(self):
        for ids, top in (((34, 59), 105), ((577, 656), 99)):
            boxes = ((250, top, 304, 199), (483, top, 537, 199))
            targets = [{"box": asdict(frame_norm_box(box, WIDTH, HEIGHT))} for box in boxes]
            with self.subTest(ids=ids):
                for candidates in (ids, ids[:1], ids[1:]):
                    replay = _FakeReplay([[(f"item-{i}", BASE) for i in candidates]] * 2)
                    with self.assertRaises(ReplayError) as caught:
                        pedestal_labels(UID, replay, ("d14-t0-n2", "d12-t0-n2"), boxes)
                    self.assertEqual(caught.exception.rule_id, "AL-OBJ-03")
                    self.assertTrue(replay.calls)
                with self.assertRaises(ReplayError):
                    pedestal_crops(UID, _world(targets), pedestals._labels(ids, boxes))

    def test_full_frame_candidates_are_compared_only_after_each_slot_crop(self):
        # Each matching candidate differs from the base inside the sibling
        # slot's box, proving that the complete frame is cropped per address.
        replay = _FakeReplay([
            [("item-1", _pixel_frame(500, 150)), ("item-2", _pixel_frame(270, 150))],
            [("item-2", _pixel_frame(270, 150)), ("item-1", _pixel_frame(500, 150))],
        ])
        result = pedestal_labels(UID, replay, ("d14-t0-n2", "d12-t0-n2"))
        self.assertEqual([row["item_id"] for row in result.labels["scene_objects"]["pedestal_items"]], [1, 2])
        self.assertEqual(replay.calls, [("d14-t0-n2", "pedestal-0"), ("d12-t0-n2", "pedestal-1")])

    def test_difference_inside_the_crop_does_not_match(self):
        replay = _FakeReplay([
            [("item-1", _pixel_frame(270, 150)), ("item-2", _pixel_frame(280, 160))],
        ])
        with self.assertRaises(ReplayError) as caught:
            pedestal_labels(UID, replay, ("d14-t0-n2", "d12-t0-n2"))
        self.assertEqual(caught.exception.rule_id, "AL-RPL-04")
        self.assertEqual(len(replay.calls), 1)

    def test_missing_measured_display_addresses_are_rejected(self):
        for addresses in (("d12-t0-n2", "d14-t0-n2"), ("d14-t0-n2",), (), "d14-t0-n2"):
            with self.subTest(addresses=addresses):
                replay = _accepted_replay()
                with self.assertRaises(ReplayError) as caught:
                    pedestal_labels(UID, replay, addresses)
                self.assertEqual(caught.exception.rule_id, "AL-OBJ-03")
                self.assertEqual(replay.calls, [])

    def test_collision_swap_and_unexpected_identity_are_rejected(self):
        cases = {
            "collision": [
                [("item-1", _outside(0)), ("item-2", _outside(2))],
            ],
            "swap": [
                [("item-2", _outside())],
                [("item-1", _outside())],
            ],
            "unexpected": [
                [("item-3", _outside())],
            ],
        }
        for name, steps in cases.items():
            with self.subTest(case=name):
                with self.assertRaises(ReplayError) as caught:
                    pedestal_labels(UID, _FakeReplay(steps), ("d14-t0-n2", "d12-t0-n2"))
                self.assertEqual(caught.exception.rule_id, "AL-OBJ-03")

    def test_zero_matches_and_global_replay_errors_propagate_unchanged(self):
        zero = _FakeReplay([[("item-1", _pixel_frame(270, 150))]])
        with self.assertRaises(ReplayError) as caught:
            pedestal_labels(UID, zero, ("d14-t0-n2", "d12-t0-n2"))
        self.assertEqual(caught.exception.rule_id, "AL-RPL-04")
        self.assertIn("no replacement", caught.exception.detail)

        failure = ReplayError("AL-RPL-02", "replay operation budget exceeded", frame_uid="frame-009")
        replay = _FakeReplay([failure, [("item-1", _outside())]])
        with self.assertRaises(ReplayError) as caught:
            pedestal_labels(UID, replay, ("d14-t0-n2", "d12-t0-n2"))
        self.assertIs(caught.exception, failure)
        self.assertEqual(caught.exception.frame_uid, "frame-009")
        self.assertEqual(len(replay.calls), 1)

    def test_complete_7b_labels_and_leaf_basis(self):
        result = _accepted_labels()
        self.assertEqual(result, pedestal_labels(
            UID, _accepted_replay(), ("d14-t0-n2", "d12-t0-n2")))
        expected_labels = {
            "scene_objects": {
                "pickups": [],
                "chests": [],
                "pedestal_items": [
                    {"box": {"x_min": left / WIDTH, "y_min": top / HEIGHT,
                             "x_max": right / WIDTH, "y_max": bottom / HEIGHT},
                     "item_id": number, "pickup": None, "price": None}
                    for number, (left, top, right, bottom) in zip((1, 2), BOXES, strict=True)
                ],
            },
        }
        self.assertEqual(canonical(result.labels), canonical(expected_labels))
        self.assertEqual(result.leaves, {
            "/scene_objects/pickups": LeafConclusion("VALUE", "AL-OBJ-02"),
            "/scene_objects/chests": LeafConclusion("VALUE", "AL-OBJ-02"),
            "/scene_objects/pedestal_items/0/item_id": LeafConclusion("VALUE", "AL-OBJ-03"),
            "/scene_objects/pedestal_items/0/pickup": LeafConclusion("NA", "AL-OBJ-03", "collectible_display"),
            "/scene_objects/pedestal_items/0/price": LeafConclusion("NA", "AL-OBJ-03", "no_displayed_price"),
            "/scene_objects/pedestal_items/0/box/x_min": LeafConclusion("VALUE", "AL-OBJ-03"),
            "/scene_objects/pedestal_items/0/box/y_min": LeafConclusion("VALUE", "AL-OBJ-03"),
            "/scene_objects/pedestal_items/0/box/x_max": LeafConclusion("VALUE", "AL-OBJ-03"),
            "/scene_objects/pedestal_items/0/box/y_max": LeafConclusion("VALUE", "AL-OBJ-03"),
            "/scene_objects/pedestal_items/1/item_id": LeafConclusion("VALUE", "AL-OBJ-03"),
            "/scene_objects/pedestal_items/1/pickup": LeafConclusion("NA", "AL-OBJ-03", "collectible_display"),
            "/scene_objects/pedestal_items/1/price": LeafConclusion("NA", "AL-OBJ-03", "no_displayed_price"),
            "/scene_objects/pedestal_items/1/box/x_min": LeafConclusion("VALUE", "AL-OBJ-03"),
            "/scene_objects/pedestal_items/1/box/y_min": LeafConclusion("VALUE", "AL-OBJ-03"),
            "/scene_objects/pedestal_items/1/box/x_max": LeafConclusion("VALUE", "AL-OBJ-03"),
            "/scene_objects/pedestal_items/1/box/y_max": LeafConclusion("VALUE", "AL-OBJ-03"),
        })
        self.assertEqual(len(result.leaves), 16)
        validate_labels(result, frozenset(result.leaves))

    def test_complete_7b_labels_are_accepted_by_the_actual_field_matrix(self):
        fields = FieldObservations()
        fields.add({pedestals.TASK: {"status": "checked", **asdict(_accepted_labels())}})
        self.assertEqual(fields.summary()["observed_paths"], 5)


class _PedestalCropsTests(unittest.TestCase):
    def test_overlapping_views_use_visible_tight_boxes_and_reversed_draw_order(self):
        boxes = ((344, 88, 396, 184), (370, 113, 424, 201))
        replay = _FakeReplay([
            [("item-1", BASE), ("item-2", _pixel_frame(360, 110))],
            [("item-2", BASE), ("item-1", _pixel_frame(391, 123))],
        ])
        addresses = ("d12-t0-n2", "d14-t0-n2")
        result = pedestal_labels(UID, replay, addresses, boxes)
        targets = [{"box": asdict(frame_norm_box(box, WIDTH, HEIGHT))} for box in boxes]
        crops = pedestal_crops(UID, _world(targets), result)
        self.assertEqual([tuple(c["source_px"]) for c in crops], list(boxes))
        with self.assertRaises(ReplayError):
            pedestal_crops(UID, _world(_boxes()), result)
        with self.assertRaises(ReplayError):
            pedestal_labels(UID, replay, addresses[::-1], boxes)

    def test_matching_world_and_sibling_7b_labels_return_both_crops(self):
        objects = _accepted_labels()
        boxes = _boxes()
        crops = pedestal_crops(UID, _world(boxes), objects)
        self.assertEqual(crops, [
            world_crop_index(UID, f"pedestal-{i}", "pedestal_item", box, pedestals.ICON_POLICY)
            for i, box in enumerate(BOXES)
        ])

    def test_tampered_world_boxes_or_7b_siblings_are_rejected(self):
        boxes = _boxes()
        base_objects = _accepted_labels()

        def mutate_world(change):
            world = _world(boxes)
            change(world)
            return world

        def mutate_objects(change):
            objects = deepcopy(base_objects)
            change(objects)
            return objects

        cases = {
            "world_order": (mutate_world(lambda w: w.labels["world"]["pedestal_item"].reverse()), base_objects),
            "world_box": (mutate_world(
                lambda w: w.labels["world"]["pedestal_item"][0]["box"].update(x_min=0.0)), base_objects),
            "item_id": (None, mutate_objects(
                lambda o: o.labels["scene_objects"]["pedestal_items"][0].update(item_id=2))),
            "box_edge": (None, mutate_objects(
                lambda o: o.labels["scene_objects"]["pedestal_items"][1]["box"].update(y_max=0.5))),
            "extra_item": (None, mutate_objects(
                lambda o: o.labels["scene_objects"]["pedestal_items"].append(
                    deepcopy(o.labels["scene_objects"]["pedestal_items"][0])))),
            "extra_label_root": (None, mutate_objects(
                lambda o: o.labels["scene_objects"].update(extra=[]))),
            "missing_sibling_leaf": (None, mutate_objects(
                lambda o: o.leaves.pop("/scene_objects/pickups"))),
            "extra_sibling_leaf": (None, mutate_objects(
                lambda o: o.leaves.update({"/scene_objects/chests/0": LeafConclusion("VALUE", "AL-OBJ-02")}))),
            "altered_leaf_state": (None, mutate_objects(
                lambda o: o.leaves.update({
                    "/scene_objects/pedestal_items/0/item_id": LeafConclusion("NA", "AL-OBJ-03", "tamper")}))),
            "altered_leaf_rule": (None, mutate_objects(
                lambda o: o.leaves.update({
                    "/scene_objects/pedestal_items/0/box/x_min": LeafConclusion("VALUE", "AL-RPL-03")}))),
            "altered_leaf_reason": (None, mutate_objects(
                lambda o: o.leaves.update({
                    "/scene_objects/pedestal_items/0/pickup": LeafConclusion("NA", "AL-OBJ-03", "other")}))),
        }
        for name, (world, objects) in cases.items():
            with self.subTest(case=name):
                if world is None:
                    world = _world(boxes)
                with self.assertRaises(ReplayError) as caught:
                    pedestal_crops(UID, world, objects)
                self.assertEqual(caught.exception.rule_id, "AL-LBL-01")


class _MeasuredStackTests(unittest.TestCase):
    def test_unmeasured_or_malformed_layouts_are_rejected(self):
        for draws in ([], [{}] * 29, [{}] * 31):
            with self.subTest(count=len(draws)):
                with self.assertRaises(ReplayError) as caught:
                    measured_stack(b"", draws)
                self.assertEqual(caught.exception.rule_id, "AL-ENU-01")

        with patch.object(pedestals, "draw_signatures", return_value=["x"] * 30):
            with self.assertRaises(ReplayError) as caught:
                measured_stack(b"", [{}] * 30)
            self.assertEqual(caught.exception.rule_id, "AL-ENU-01")
            self.assertIn("unverified", caught.exception.detail)

        with self.assertRaises(ReplayError) as caught:
            measured_stack(b"", [{}] * 30)
        self.assertEqual(caught.exception.rule_id, "AL-ENU-01")
        self.assertIn("invalid collectible display stream", caught.exception.detail)
