"""Regression tests for keyboard action masks."""

import unittest

import numpy as np

from isaacvision.bridge.actions import CANDIDATES, describe, validate_mask


class ActionTests(unittest.TestCase):
    def test_masks_cover_45_and_only_45(self):
        self.assertEqual(len(CANDIDATES), 45)
        self.assertEqual(len(set(CANDIDATES)), 45)
        for code in range(256):
            if code & 5 == 5 or code & 10 == 10 or (code >> 4).bit_count() > 1:
                with self.assertRaises(ValueError):
                    validate_mask(code)
            else:
                self.assertEqual(validate_mask(np.int64(code)), code)
        self.assertEqual(describe(24), {"mask": 24, "move": 4, "shoot": 1, "keys": ["D", "Up"]})
        self.assertEqual(describe(0)["keys"], [])
        for code in (None, -1, 256, 2.0, True, np.bool_(True), "0", [0]):
            with self.assertRaises(ValueError):
                validate_mask(code)
