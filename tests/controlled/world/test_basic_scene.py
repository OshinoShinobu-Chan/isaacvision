"""Replay the two measured scene compositions and reject nearby counterexamples."""

from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from isaacvision.controlled.capture import game
from isaacvision.controlled.visual import screen
from isaacvision.controlled.world import basic_scene, basic_world
from isaacvision.dataset.replay import (
    ReplayError,
)
from tests.controlled.visual.test_screen import _RGB, _evidence


class _TargetTests(TestCase):
    def test_requested_special_characters_conflict_with_basic_world_input(self):
        prove = basic_scene.scene_proof(Path("."), {"animations": {}, "textures": {}})
        world = basic_world.world_rules(prove)["TG-B-WORLD"]
        hud = {"active": [{"item": 0}] * 4, "pockets": [{"pill": 0, "card": 0}] * 2,
               "coins": 0, "keys": 0, "bombs": 0, "trinkets": [0, 0],
               "poop_mana": 1, "max_poop_mana": 9, "poop_spells": [1, 2, 3, 4, 5, 6]}
        for character in (18, 21, 25, 36):
            with self.subTest(character=character):
                commands = [f"character {character}"]
                controls = game.parse_controls(commands)
                evidence = _evidence([])
                obs = evidence.observation["offline_candidates"]
                obs.update(curses=0, render_ordinal=2, hud={**hud, "character": 0})
                with self.assertRaisesRegex(ValueError, f"requested character={character}, observed 0"):
                    game._confirm_controls(obs, controls, commands=commands)
                obs["hud"]["character"] = character
                game._confirm_controls(obs, controls, commands=commands)
                evidence.observation["external_values"]["player_character_id"] = character
                # The preflight is valid for this character. B still refuses
                # the layout before it can use any trace or invent empty lanes.
                screen.check_input_frame(evidence, _RGB, character=character)
                with self.assertRaises(ReplayError) as error:
                    world.new_labeler()(evidence, SimpleNamespace(model_rgb=_RGB))
                self.assertEqual((error.exception.rule_id, error.exception.detail),
                                 ("AL-SCR-01", "unverified character layout"))

    def test_no_zero_mask_and_no_shadow_substitution(self):
        replay = Mock()
        mask = np.zeros((480, 854), dtype=np.bool_)
        replay.ablate_primitives.return_value = mask, mask
        with self.assertRaisesRegex(ReplayError, "missing or displaced"):
            basic_scene._targets(replay, {1: ((11, 0, 4),)}, {})
        for box in ((409, 354, 445, 374), (399, 308, 455, 358), (399, 308, 455, 374)):
            x, y, r, b = box
            mask[y:b, x:r] = True
        replay.ablate.return_value = mask, mask
        with self.assertRaisesRegex(ReplayError, "missing or displaced"):
            basic_scene._targets(replay, {1: ((11, 0, 4),)}, {})

    def test_joint_target_mask_must_equal_group_intervention(self):
        def pair(n):
            m = np.zeros((480, 854), dtype=np.bool_)
            m[149:173, 405:429] = True
            m[150, 410] = n
            return m, m

        replay = Mock()
        replay.ablate_primitives.return_value = pair(1)
        replay.ablate.return_value = pair(0)
        with self.assertRaisesRegex(ReplayError, "group and primitive"):
            basic_scene._targets(replay, {2: ((11, 0, 2),)}, {2: (405, 149, 429, 173)},
                                 stencils=(np.zeros((480, 854), bool), np.ones((24, 24), bool)))

    def test_loss_inside_unchanged_shot_box_is_not_an_occlusion_proof(self):
        hud = np.zeros((480, 854), bool)
        mask = hud.copy()
        mask[73:97, 688:712] = True
        mask[80, 700] = False
        replay = Mock()
        replay.ablate_primitives.return_value = replay.ablate.return_value = (mask, mask)
        with self.assertRaisesRegex(ReplayError, "AL-RPL-03"):
            basic_scene._targets(replay, {2: ((11, 0, 2),)}, {2: (688, 73, 712, 97)},
                                 stencils=(hud, np.ones((24, 24), bool)))

    @staticmethod
    def _mask(shape, *blocks):
        mask = np.zeros(shape, dtype=np.bool_)
        for y, x, height, width in blocks:
            mask[y:y + height, x:x + width] = True
        return mask

    @classmethod
    def _cross_case(cls):
        support = cls._mask((24, 24), (0, 0, 2, 4), (6, 20, 2, 4))
        boxes = {2: (400, 100, 424, 124), 3: (420, 106, 444, 130)}
        left = cls._mask((480, 854), (100, 400, 2, 4))
        right = cls._mask((480, 854), (112, 440, 2, 4))
        union = cls._mask((480, 854), (100, 400, 2, 4), (106, 420, 2, 4),
                          (112, 440, 2, 4))
        return support, boxes, left, right, union

    @staticmethod
    def _cross_replay(left, right, joint):
        replay = Mock()
        outputs = {
            ("d11-t0-n2",): left,
            ("d11-t2-n2",): right,
            ("d11-t0-n2", "d11-t2-n2"): joint,
            ("entity-2",): left,
            ("entity-3",): right,
        }
        replay.ablate_primitives.side_effect = lambda *ids: outputs[ids]
        replay.ablate.side_effect = lambda *groups: outputs[groups]
        return replay

    def test_synthetic_crossing_occlusion_and_targets_succeed(self):
        support, boxes, left, right, union = self._cross_case()
        hud = self._mask((480, 854))
        left_pair = left, left.copy()
        right_pair = right, right.copy()
        replay = self._cross_replay(left_pair, right_pair, (union, union.copy()))
        stencils = basic_scene._basic_shot_occlusion(replay, boxes, (hud, support))
        shared, tile = stencils
        self.assertTrue(np.array_equal(tile, support))
        self.assertEqual(int(shared.sum()), 8)
        self.assertTrue(np.array_equal(
            shared, self._mask((480, 854), (106, 420, 2, 4))))
        world = basic_scene._targets(
            replay, {2: ((11, 0, 2),), 3: ((11, 2, 2),)}, boxes, stencils=stencils)
        self.assertEqual(world["projectile"],
                         [(400, 100, 404, 102), (440, 112, 444, 114)])
        self.assertEqual(world["player"], [])

    def test_basic_shot_occlusion_rejects_displaced_shared_counts_and_hud(self):
        support, boxes, _, _, _ = self._cross_case()
        hud = self._mask((480, 854))
        replay = Mock()
        displaced_support = self._mask((24, 24), (0, 0, 4, 2), (6, 21, 4, 2))
        displaced_boxes = {2: (400, 100, 424, 124), 3: (421, 106, 445, 130)}
        # This displacement still leaves exactly eight shared support pixels.
        with self.assertRaisesRegex(ReplayError, r"AL-RPL-03: unverified projectile crossing"):
            basic_scene._basic_shot_occlusion(
                replay, displaced_boxes, (hud, displaced_support))
        fewer = support.copy()
        fewer[0, 0] = False
        with self.assertRaisesRegex(ReplayError, r"AL-RPL-03: unverified projectile overlap"):
            basic_scene._basic_shot_occlusion(replay, boxes, (hud, fewer))
        more = support.copy()
        more[2, 0] = True
        more[8, 20] = True
        with self.assertRaisesRegex(ReplayError, r"AL-RPL-03: unverified projectile overlap"):
            basic_scene._basic_shot_occlusion(replay, boxes, (hud, more))
        extra_boxes = {**boxes, 4: (300, 50, 324, 74)}
        with self.assertRaisesRegex(ReplayError, r"AL-RPL-03: unverified projectile overlap"):
            basic_scene._basic_shot_occlusion(replay, extra_boxes, (hud, support))
        occluding_hud = self._mask((480, 854), (106, 420, 1, 1))
        with self.assertRaisesRegex(ReplayError, r"AL-RPL-03: unverified projectile overlap"):
            basic_scene._basic_shot_occlusion(replay, boxes, (occluding_hud, support))

    def test_basic_shot_occlusion_rejects_incomplete_or_disagreeing_joint_mask(self):
        support, boxes, left, right, union = self._cross_case()
        hud = self._mask((480, 854))
        left_pair = left, left.copy()
        right_pair = right, right.copy()
        missing = union.copy()
        missing[100, 400] = False
        replay = self._cross_replay(left_pair, right_pair, (missing, missing.copy()))
        with self.assertRaisesRegex(ReplayError, r"AL-RPL-03: missing joint projectile support"):
            basic_scene._basic_shot_occlusion(replay, boxes, (hud, support))
        model = union.copy()
        model[100, 400] = False
        replay = self._cross_replay(left_pair, right_pair, (union, model))
        with self.assertRaisesRegex(ReplayError, r"AL-RPL-03: missing joint projectile support"):
            basic_scene._basic_shot_occlusion(replay, boxes, (hud, support))

    def test_targets_rejects_native_model_mask_disagreement(self):
        hud = self._mask((480, 854))
        support = np.ones((24, 24), dtype=np.bool_)
        native = self._mask((480, 854), (149, 405, 24, 24))
        model = native.copy()
        model[160, 410] = False
        replay = Mock()
        replay.ablate_primitives.return_value = native, model
        with self.assertRaisesRegex(ReplayError, r"AL-RPL-03: unverified shot occlusion"):
            basic_scene._targets(replay, {2: ((11, 0, 2),)}, {2: (405, 149, 429, 173)},
                                 stencils=(hud, support))
