"""Regression tests for the Python side of the local bridge."""

import math
import socket
import unittest

from isaacvision.bridge.protocol import decode_frame, game_seed, read_packet


class ProtocolTests(unittest.TestCase):
    def test_j835_seed_format_and_bounds(self):
        self.assertEqual(game_seed(1), "B911 99AC")
        self.assertEqual(game_seed(12345), "B91Y 9THH")
        self.assertEqual(game_seed(2**32 - 1), "8AJJ AAYH")
        for value in (True, -1, 0, 1.5, 2**32, "restart\n"):
            with self.assertRaises(ValueError):
                game_seed(value)

    def test_wrong_instance_trailing_bytes_and_frame_limit(self):
        for data in (b"IV1|a|READY|1|mod\n", b"IV1|b|READY|1|mod\nextra", b"-" * 2048):
            a, b = socket.socketpair()
            with a, b:
                a.sendall(data)
                with self.assertRaises(ValueError):
                    read_packet(b, "b", 1)

    def test_invalid_frames(self):
        fields = (
            "FRAME|2|9|32|B91Y 9THH|0|1|82|2|3|-1|0|6|0|-1|1|1|255|24|255|0|32|240|16|55".split("|")
        )
        self.assertEqual(decode_frame(fields, game_seed(12345))["vx"], -1.0)
        for index, bad in (
            (0, "BAD"),
            (4, "AAAA BBBB"),
            (8, str(math.nan)),
            (9, "inf"),
            (15, "2"),
            (17, "0"),
            (18, "256"),
            (19, "-1"),
            (20, "-1"),
            (21, "-1"),
            (22, "256"),
            (23, "8"),
            (24, "0"),
        ):
            altered = fields.copy()
            altered[index] = bad
            with self.assertRaises(ValueError, msg=(index, bad)):
                decode_frame(altered, game_seed(12345))
