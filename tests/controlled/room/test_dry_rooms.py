"""Dry room composition checks on isolated scenes from the locked pilot."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from isaacvision.controlled.room import dry_room
from isaacvision.controlled.visual import screen
from isaacvision.dataset.replay import ReplayError


class _ShotMasks(unittest.TestCase):
    def test_calibrated_hud_does_not_admit_a_tinted_floor_as_a_dry_world(self):
        hud = SimpleNamespace(stack=next(iter(dry_room._EMPTY_STACKS)), player=10, light=11, grade=13)
        with patch.object(screen, "background_hud", return_value=hud):
            self.assertIsNone(dry_room.empty_layout(
                b"", {"draws": [{}] * 25}, {}, {"draw": 4, "colorize_in": [1., .9, .8, .4]}))

    def test_only_exact_remaining_pixels_on_both_grids_are_accepted(self):
        cover = np.zeros((480, 854), bool)
        cover[:52, :167] = True
        support = np.ones((24, 24), bool)
        mask = np.zeros_like(cover)
        mask[52:74, 143:167] = True
        args = (cover, support), (143, 50, 167, 74)
        self.assertEqual(dry_room.visible_shot(*args, (mask, mask)), (143, 52, 167, 74))
        for y, x in ((0, 0), (51, 156), (58, 150)):
            changed = mask.copy()
            changed[y, x] ^= True
            for native in (changed, mask):
                with self.subTest(point=(x, y)), self.assertRaisesRegex(ReplayError, "AL-RPL-03"):
                    dry_room.visible_shot(*args, (native, changed))
        cover[:] = True
        empty = np.zeros_like(cover)
        with self.assertRaises(ReplayError):
            dry_room.visible_shot(*args, (empty, empty))
