"""Regenerate both separated display dictionaries from real final-frame edits."""

import unittest
from unittest.mock import patch

import numpy as np

from isaacvision.controlled.world import pedestal_geometry, pedestals
from isaacvision.dataset.replay import ReplayError


class _DisplayTableTests(unittest.TestCase):
    def test_wrong_envelopes_unresolved_identities_and_altered_tables_are_rejected(self):
        geometry = pedestal_geometry._geometry
        self.assertTrue(pedestal_geometry.supported(pedestals.BOXES))
        self.assertFalse(pedestal_geometry.supported(pedestals.BOXES[::-1]))
        self.assertFalse(pedestal_geometry.supported((pedestals.BOXES[0],)))
        self.assertIsNone(pedestal_geometry.expected_box(0, True))
        self.assertIsNone(pedestal_geometry.expected_box(0, 43))
        for item in (34, 59, 577, 656, 319, 387, 500, 508):
            self.assertIsNone(pedestal_geometry.expected_box(1, item))
        geometry.cache_clear()
        self.addCleanup(geometry.cache_clear)
        with patch.object(pedestal_geometry, "read", return_value=b"[]\n"):
            with self.assertRaises(ReplayError) as error:
                geometry()
            self.assertEqual(error.exception.rule_id, "AL-SYS-02")

    def test_front_contribution_is_exact_even_inside_an_unchanged_envelope(self):
        pixels = b"\xff" * 4096
        mask = np.zeros((480, 854), np.bool_)
        mask[95:160, 245:311] = True
        self.assertEqual(pedestal_geometry.check_projection(0, pixels, mask, mask), (245, 95, 311, 199))
        for y, x in ((0, 0), (100, 247), (127, 294)):
            other = mask.copy()
            other[y, x] ^= True
            for native in (mask, other):
                with self.subTest(y=y, x=x), self.assertRaises(ReplayError):
                    pedestal_geometry.check_projection(0, pixels, native, other)
