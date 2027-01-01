"""Regression tests for keyboard action masks."""

import unittest

import numpy as np

from isaacvision.gym.bridge.actions import (
    BASE_ACTIONS,
    CANDIDATES,
    CTRL,
    DIRECTION_MASK,
    ESC,
    FUNCTION_MASK,
    KEYS,
    SPACE,
    E,
    Q,
    describe,
    validate_mask,
)


class ActionTests(unittest.TestCase):
    def test_bit_assignments_and_legacy_order(self):
        self.assertEqual((CTRL, SPACE, Q, E, ESC), (256, 512, 1024, 2048, 4096))
        self.assertEqual(DIRECTION_MASK, 255)
        self.assertEqual(FUNCTION_MASK, 3840)
        self.assertEqual(KEYS[-5:], ("Ctrl", "Space", "Q", "E", "Esc"))
        legacy = tuple(
            move | shoot for move in (0, 1, 4, 2, 8, 3, 9, 6, 12) for shoot in (0, 16, 64, 32, 128)
        )
        self.assertEqual(BASE_ACTIONS, legacy)
        self.assertEqual(CANDIDATES[:45], legacy)
        self.assertEqual(CANDIDATES[-1], ESC)

    def test_masks_cover_all_valid_combinations(self):
        expected = set()
        for code in range(2 * ESC):
            directions = code & DIRECTION_MASK
            valid_directions = (
                directions & 5 != 5 and directions & 10 != 10 and (directions >> 4).bit_count() <= 1
            )
            if code == ESC or (not code & ESC and valid_directions):
                expected.add(code)
                self.assertEqual(validate_mask(np.int64(code)), code)
            else:
                with self.assertRaises(ValueError, msg=f"accepted mask {code}"):
                    validate_mask(code)
        self.assertEqual(len(CANDIDATES), 721)
        self.assertEqual(set(CANDIDATES), expected)

    def test_describe_keeps_direction_indices_and_lists_function_keys(self):
        self.assertEqual(describe(24), {"mask": 24, "move": 4, "shoot": 1, "keys": ["D", "Up"]})
        combo = 24 | FUNCTION_MASK
        description = describe(np.uint16(combo))
        self.assertEqual(
            description,
            {"mask": combo, "move": 4, "shoot": 1, "keys": ["D", "Up", "Ctrl", "Space", "Q", "E"]},
        )
        self.assertIs(type(description["mask"]), int)
        self.assertEqual(describe(0)["keys"], [])
        self.assertEqual(describe(ESC), {"mask": ESC, "move": 0, "shoot": 0, "keys": ["Esc"]})

    def test_masks_reject_nonintegers_and_unsupported_bits(self):
        for code in (None, -1, 8192, 2.0, True, np.bool_(True), "0", [0], np.array(0)):
            with self.assertRaises(ValueError, msg=f"accepted mask {code!r}"):
                validate_mask(code)
