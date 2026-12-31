"""Regression tests for the Python side of the local bridge."""

import math
import socket
import unittest

import numpy as np

from isaacvision.actions import CANDIDATES, describe, validate_mask
from isaacvision.protocol import decode_frame, game_seed, read_packet


class _ActionTests(unittest.TestCase):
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

    def test_j835_seed_format_and_bounds(self):
        self.assertEqual(game_seed(1), "B911 99AC")
        self.assertEqual(game_seed(12345), "B91Y 9THH")
        self.assertEqual(game_seed(2**32 - 1), "8AJJ AAYH")
        for value in (True, -1, 0, 1.5, 2**32, "restart\n"):
            with self.assertRaises(ValueError):
                game_seed(value)


class _ProtocolTests(unittest.TestCase):
    def test_wrong_instance_trailing_bytes_and_frame_limit(self):
        for data in (b"IV1|a|READY|1|mod\n", b"IV1|b|READY|1|mod\nextra", b"-" * 2048):
            a, b = socket.socketpair()
            with a, b:
                a.sendall(data)
                with self.assertRaises(ValueError):
                    read_packet(b, "b", 1)

    def test_invalid_frames(self):
        fields = "FRAME|2|9|32|B91Y 9THH|0|1|82|2|3|-1|0|6|0|-1|1|1|255|24|255|0|55".split("|")
        self.assertEqual(decode_frame(fields, game_seed(12345))["vx"], -1.0)
        for index, bad in ((0, "BAD"), (4, "AAAA BBBB"), (8, str(math.nan)), (9, "inf"),
                           (15, "2"), (17, "0"), (18, "256"), (19, "-1"), (21, "-1")):
            altered = fields.copy()
            altered[index] = bad
            with self.assertRaises(ValueError, msg=(index, bad)):
                decode_frame(altered, game_seed(12345))
