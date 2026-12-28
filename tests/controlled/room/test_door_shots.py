from copy import deepcopy
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from isaacvision.controlled import io
from isaacvision.controlled.review import projection
from isaacvision.controlled.room import basic_room, door_poses
from isaacvision.controlled.world import basic_scene, basic_world
from isaacvision.dataset.coverage import WORLD_LANES
from isaacvision.dataset.replay import ReplayError
from tests.controlled.room.test_door_proof import _case


def _world():
    return {lane: [] for lane in WORLD_LANES} | {
        "player": [(399, 308, 455, 374)], "projectile": [(142, 62, 166, 86)]}


def _pose(slot, index, world):
    return next(p for p in door_poses.shot_measurements().values()
                if (p.slot, p.pose, p.world) == (slot, index, io.digest(io.canonical(world))))


class _MixedTests(TestCase):
    def test_each_grid_is_bound_to_one_measured_control_per_slot_and_pose(self):
        shots = door_poses.shot_measurements()
        self.assertEqual(len(shots), 66)
        self.assertTrue(shots.keys().isdisjoint(door_poses.measurements()))
        controls = {(p.slot, p.pose): p for p in door_poses.measurements().values()}
        grids, clear = {}, {}
        for stack, pose in shots.items():
            self.assertIs(door_poses.lookup(stack), pose)
            ref = controls[pose.slot, pose.pose]
            self.assertEqual((pose.arrays, pose.box, pose.contribution, pose.without),
                             (ref.arrays, ref.box, ref.contribution, ref.without))
            self.assertEqual(clear.setdefault(ref.stack, pose.clear), pose.clear)
            grids.setdefault((pose.slot, pose.pose), set()).add(pose.world)
        self.assertEqual(len(set(clear.values())), 12)
        for index, count in ((1, 7), (2, 7), (3, 7), (5, 1)):
            for slot in door_poses.SLOTS:
                self.assertEqual(len(grids[slot, index]), count)
                self.assertEqual(grids[slot, index], grids[0, index])

    def test_missing_changed_or_oversized_calibration_fails_closed(self):
        self.addCleanup(door_poses.shot_measurements.cache_clear)
        raw = io.read(door_poses._SHOTS)
        for content in (raw[1:], raw + b"\n", raw * 3, b"", None):
            with self.subTest(length=content and len(content)):
                door_poses.shot_measurements.cache_clear()
                with patch.object(door_poses, "read", side_effect=OSError if content is None else None,
                                  return_value=content), self.assertRaises((OSError, ValueError)):
                    door_poses.shot_measurements()

    def test_transition_requires_checked_world_pose_and_all_three_candidate_pools(self):
        room = basic_room._room_projection(1)
        world = _world()
        checked = basic_world.world_labels(projection.WORLD, {"world": world})
        for slot in door_poses.SLOTS:
            pose = _pose(slot, 3, world)
            proof, replay, matches, calls = _case(pose)
            proof["world"] = world
            doors = basic_room._door_labels(proof, replay)
            self.assertEqual(len(calls), 3)
            self.assertEqual(projection.room_conditions(room, doors, checked), ("door_transition",))
            self.assertEqual(projection.room_conditions(room, doors, None), ())
            self.assertEqual(projection.room_conditions(room, basic_room._three_projection(), checked), ())
            for key in matches:
                saved = matches[key]
                matches[key] = (*saved, "door-4")
                with self.assertRaisesRegex(ReplayError, "ambiguous"):
                    basic_room._door_labels(proof, replay)
                matches[key] = saved
            wrong = deepcopy(world)
            wrong["projectile"] = [(143, 62, 167, 86)]
            other = basic_world.world_labels(projection.WORLD, {"world": wrong})
            with self.assertRaisesRegex(ReplayError, "disagrees"):
                projection.room_conditions(room, doors, other)
            for changed in (wrong, {**world, "player": []}, None):
                with self.assertRaisesRegex(ReplayError, "measured world"):
                    basic_room._door_labels({**proof, "world": changed}, replay)
            unsupported = next(p for p in door_poses.measurements().values() if (p.slot, p.pose) == (slot, 4))
            with self.assertRaisesRegex(ReplayError, "disagrees"):
                projection.room_conditions(room, basic_room._three_projection(unsupported), checked)

    def test_mixed_scene_cannot_use_a_normalized_or_unmatched_batch(self):
        draws = [{"triangles": 4} for _ in range(26)]
        draws[6]["triangles"] = 8
        with (patch("isaacvision.controlled.replay.draw_templates.draw_signatures", return_value=["0" * 64] * 26),
              self.assertRaisesRegex(ReplayError, "unverified shutter")):
            basic_scene._composition(b"", draws, (14, 10, 12))

    def test_bare_door_proof_cannot_substitute_for_independent_shot_controls(self):
        pose = _pose(0, 3, _world())
        mask = np.zeros((480, 854), dtype=bool)
        mask[180:298, 40:93] = True
        image = np.zeros((480, 854, 3), dtype=np.uint8)
        image[mask] = 127
        shot = np.zeros_like(image)
        shot[70, 150] = 1
        replay = Mock(model_rgb=(image + shot).tobytes())
        replay.ablate_primitives.return_value = replay.ablate.return_value = mask, mask
        ids = tuple(f"d6-t{i}-n2" for i in (0, 2, 4, 6))
        controls = ("d11-t0-n2", "d0-t0-n2")
        replay.without_primitives_rgb.return_value = shot.tobytes()
        with self.assertRaisesRegex(ReplayError, "missing projectile"):
            basic_scene._shutter_geometry(replay, pose, ids)
        with self.assertRaisesRegex(ReplayError, "changed the shutter"):
            basic_scene._shutter_geometry(replay, pose, ids, shots=controls)
        self.assertEqual([call.args for call in replay.without_primitives_rgb.call_args_list[-3:]],
                         [ids, controls, (*ids, *controls)])
