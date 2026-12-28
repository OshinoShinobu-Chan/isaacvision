"""Four-layer contribution, full-frame comparisons and null-state semantics."""

import unittest
from copy import deepcopy
from types import SimpleNamespace

from isaacvision.controlled.review import projection
from isaacvision.controlled.room import basic_room, door_poses
from isaacvision.dataset.replay import LeafConclusion, ReplayError
from tests.controlled.room.test_basic_room import (
    _contribution,
    _evidence,
    _proof,
    _rules,
)

_SLOTS = (0, 2, 3)
_COUNTS = (62, 69, 70)
_END = LeafConclusion("UNK", "AL-ROOM-02", "stable_and_transition_poses_match")
_INSIDE = LeafConclusion("NA", "AL-ROOM-02", "visible_door_transition")
_RGB = b"\x12\x34\x56" * (854 * 480)


def _case(pose):
    proof = _proof()
    doors = proof["open_doors"]
    doors.update(reason="door_window_templates_match", stack=pose.stack)
    doors["doors"][_SLOTS.index(pose.slot)].update(
        state="shutters", ranges=[[pose.draw, i, 2] for i in (0, 2, 4, 6)],
        contribution=_contribution(pose.box, 10))
    primitives = []
    matches = {}
    for draw, count in enumerate(_COUNTS, 6):
        keys = tuple(f"door-{i}" for i in range(count))
        active = draw == pose.draw
        for part in range(0, 8 if active else 4, 2):
            primitives.append(SimpleNamespace(id=f"d{draw}-t{part}-n2", replacements=() if part else keys))
        matches[f"d{draw}-t0-n2"] = (f"door-{pose.pose if active else 0}",)
    comparisons = []

    def compare(address, input_id, model_input):
        if model_input(_RGB) != _RGB:
            raise AssertionError("6B did not compare the entire E input")
        comparisons.append((address, input_id))
        return matches[address]

    replay = SimpleNamespace(inventory=(SimpleNamespace(primitives=primitives),),
                             matching_candidates=compare)
    return proof, replay, matches, comparisons


class _DoorProofTests(unittest.TestCase):
    def test_all_calibrations_compare_each_slot_twice_and_keep_the_correct_null(self):
        for pose in door_poses.measurements().values():
            with self.subTest(slot=pose.slot, pose=pose.pose):
                proof, replay, _, calls = _case(pose)
                rules, _ = _rules(proof)
                rule = rules[projection.DOOR_TASK]
                value = rule.new_labeler()(_evidence(), replay)
                self.assertEqual(rule.validator(_evidence(), replay, value), frozenset(value.leaves))
                self.assertEqual(calls, [(f"d{i}-t0-n2", f"door-{slot}")
                                         for i, slot in enumerate(_SLOTS, 6)] * 2)
                room = rules[projection.ROOM_TASK].new_labeler()(_evidence(), replay)
                self.assertEqual(basic_room.check_room_views(room, value), pose.pose > 1)
                self.assertEqual([d["slot"] for d in value.labels["room"]["doors"]], list(_SLOTS))
                for i, door in enumerate(value.labels["room"]["doors"]):
                    self.assertIsNone(door["state"])
                    leaf = f"/room/doors/{i}/state"
                    interior = pose.pose > 1 and door["slot"] == pose.slot
                    self.assertEqual(value.leaves[leaf], _INSIDE if interior else _END)
                    altered = deepcopy(value)
                    altered.leaves[leaf] = _END if interior else _INSIDE
                    with self.assertRaisesRegex(ReplayError, "labels differ"):
                        rule.validator(_evidence(), replay, altered)
                if pose.pose > 1:
                    with self.assertRaisesRegex(ReplayError, "AL-ROOM-02"):
                        basic_room.check_three_doors(value)

    def test_no_missing_extra_or_reordered_pose_even_on_a_neighbouring_door(self):
        pose = next(p for p in door_poses.measurements().values() if (p.slot, p.pose) == (2, 6))
        for i in range(8):
            proof, replay, _, _ = _case(pose)
            item = replay.inventory[0].primitives[i]
            full = item.replacements
            variants = (full[:-1], full + full[:1], full[::-1]) if full else (("door-0",),)
            for choices in variants:
                item.replacements = choices
                with self.subTest(id=item.id, size=len(choices)), self.assertRaisesRegex(
                        ReplayError, "missing or ambiguous"):
                    basic_room._door_labels(proof, replay)
            replay.inventory[0].primitives.pop(i)
            with self.subTest(missing=item.id), self.assertRaisesRegex(ReplayError, "missing or ambiguous"):
                basic_room._door_labels(proof, replay)

    def test_equal_visible_box_does_not_resolve_a_changed_or_ambiguous_pose(self):
        pose = next(p for p in door_poses.measurements().values() if (p.slot, p.pose) == (2, 6))
        proof, replay, matches, _ = _case(pose)
        self.assertEqual(basic_room._door_labels(proof, replay).labels,
                         basic_room._three_projection().labels)
        for key, actual in matches.copy().items():
            for alternative in ((), actual * 2, ("door-0", "door-6"), ("door-2",)):
                matches[key] = alternative
                with self.subTest(address=key, match=alternative), self.assertRaisesRegex(
                        ReplayError, "missing or ambiguous"):
                    basic_room._door_labels(proof, replay)
            matches[key] = actual

    def test_unbound_stacks_other_scenes_and_cross_slot_ranges_fail(self):
        pose, *rest = door_poses.measurements().values()
        other = next(p for p in rest if p.slot != pose.slot)
        proof, replay, _, _ = _case(pose)
        modifiers = (
            lambda v: v["open_doors"].pop("stack"),
            lambda v: v["open_doors"].update(stack="0" * 64),
            lambda v: v["open_doors"].update(stack=other.stack),
            lambda v: v["open_doors"].update(reason="basic_room_open_door_templates_match"),
            lambda v: v.update(isolated_bomb=True),
            lambda v: v.update(single_door={}),
            lambda v: v.update(lower_door={}),
            lambda v: v["open_doors"]["doors"][0]["ranges"].pop(),
            lambda v: v["open_doors"]["doors"][0]["ranges"][2].__setitem__(0, 7),
            lambda v: v["open_doors"]["doors"][1].update(ranges=[[9, 0, 2], [9, 2, 2]]),
        )
        for i, modify in enumerate(modifiers):
            changed = deepcopy(proof)
            modify(changed)
            with self.subTest(case=i), self.assertRaises(ReplayError):
                basic_room._door_labels(changed, replay)
