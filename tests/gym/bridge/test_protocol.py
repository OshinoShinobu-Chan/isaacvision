"""Regression tests for the Python side of the local bridge."""

import math
import socket
import unittest

from isaacvision.gym.bridge.protocol import (
    FRAME_FIELDS,
    decode_frame,
    game_seed,
    read_packet,
    recorded_frame,
)

_SEED = "B91Y 9THH"
_FRAME = (
    "FRAME|2|9|32|B91Y 9THH|0|1|82|2|3|-1|0|6|0|-1|1|1|255|24|255|0|32|4095|2064"
    "|3840|1024|2816|3|297|6|22|5|1|16|0|4|55"
)


class ProtocolTests(unittest.TestCase):
    def test_view_expansion_requires_the_own_instance_prefix_and_bounded_fields(self):
        tag = b"IV2|b|VIEW1|2|0|90|417|0,1,0|"
        for size, error in ((2300, None), (24577, "field"), (65536, "packet")):
            a, b = socket.socketpair()
            with a, b:
                a.sendall(tag + b"x" * size + b"|SCOPE\n")
                if error:
                    with self.assertRaisesRegex(ValueError, error):
                        read_packet(b, "b", 1)
                else:
                    self.assertEqual(len(read_packet(b, "b", 1)[6]), size)
        for raw in (tag.replace(b"|b|", b"|a|") + b"x" * 3000, tag + b"x|" * 72):
            a, b = socket.socketpair()
            with a, b:
                a.sendall(raw + b"\n")
                with self.assertRaises(ValueError):
                    read_packet(b, "b", 1)

    def test_j835_seed_format_and_bounds(self):
        self.assertEqual(game_seed(1), "B911 99AC")
        self.assertEqual(game_seed(12345), "B91Y 9THH")
        self.assertEqual(game_seed(2**32 - 1), "8AJJ AAYH")
        for value in (True, -1, 0, 1.5, 2**32, "restart\n"):
            with self.assertRaises(ValueError):
                game_seed(value)

    def test_wrong_instance_trailing_bytes_and_frame_limit(self):
        for data, error in (
            (b"IV2|a|READY|1|mod\n", "wrong protocol or game instance"),
            (b"IV2|b|READY|1|mod\nextra", "unsolicited or trailing bytes"),
            (b"-" * 2048, "oversized bridge packet"),
        ):
            a, b = socket.socketpair()
            with a, b:
                a.sendall(data)
                with self.assertRaisesRegex(ValueError, error):
                    read_packet(b, "b", 1)

    def test_read_packet_accepts_only_iv2(self):
        for version in ("IV2", "IV1"):
            a, b = socket.socketpair()
            with a, b:
                a.sendall(f"{version}|b|{_FRAME}\n".encode("ascii"))
                if version == "IV2":
                    self.assertEqual(read_packet(b, "b", 1), _FRAME.split("|"))
                else:
                    with self.assertRaisesRegex(ValueError, "wrong protocol or game instance"):
                        read_packet(b, "b", 1)

    def test_iv2_frame_field_order(self):
        frame = decode_frame(_FRAME.split("|"), _SEED)
        expected = {
            "vx": -1.0,
            "pressed_queried": 4095,
            "pressed_received": 2064,
            "triggered_queried": 3840,
            "triggered_received": 1024,
            "buttons": 2816,
            "bombs": 3,
            "active": 297,
            "charge": 6,
            "card": 22,
            "pill": 5,
            "paused": 1,
            "held_shoot": 16,
            "extra_animation": 0,
            "frozen_renders": 4,
            "present": 55,
        }
        self.assertEqual({key: frame[key] for key in expected}, expected)

    def test_legacy_frame_layout_is_rejected(self):
        fields = _FRAME.split("|")
        del fields[24:36]
        with self.assertRaisesRegex(ValueError, "expected a single IV2 frame"):
            decode_frame(fields, _SEED)

    def test_unqueried_movement_is_rejected_before_transition_matching(self):
        parts = _FRAME.split("|")
        parts[1 + FRAME_FIELDS.index("queried")] = "0"
        with self.assertRaisesRegex(ValueError, "queried or received"):
            decode_frame(parts, _SEED)
        stored = decode_frame(_FRAME.split("|"), _SEED)
        with self.assertRaisesRegex(ValueError, "queried or received"):
            recorded_frame(dict(stored, queried=0))

    def test_recorded_frame_keeps_numeric_types_and_wire_invariants(self):
        frame = decode_frame(_FRAME.split("|"), _SEED)
        saved = dict(frame, x=2, y=-0.0)
        result = recorded_frame(saved, _SEED)
        self.assertEqual(tuple(result), FRAME_FIELDS)
        self.assertIs(type(result["x"]), float)
        self.assertIs(type(saved["x"]), int)
        self.assertEqual(math.copysign(1, result["y"]), -1)
        self.assertEqual(recorded_frame(dict(reversed(saved.items()))), result)
        for key, raw in (
            ("tick", 1.0),
            ("seed", 1),
            ("x", True),
            ("y", "1.0"),
            ("vy", 10**350),
            ("card", "0"),
            ("charge", True),
            ("run", 2**31),
            ("room", -(2**31) - 1),
            ("bombs", -1),
            ("vx", math.nan),
            ("vy", math.inf),
            ("held_shoot", 48),
            ("pressed_queried", 1),
            ("triggered_queried", 0),
            ("interim_queried", 256),
        ):
            with self.subTest(key=key, raw=raw):
                with self.assertRaisesRegex(ValueError, "source"):
                    recorded_frame(dict(saved, **{key: raw}), _SEED, "source")
        with self.assertRaisesRegex(ValueError, "requested"):
            recorded_frame(saved, "AAAA BBBB")
        for bad in ("01", "+1", "-0", " 1", "1_0"):
            with self.assertRaises(ValueError):
                decode_frame(_FRAME.replace("|2|9|32|", f"|2|{bad}|32|").split("|"), _SEED)

    def test_invalid_frame_fields(self):
        for index, bad in (
            (0, "BAD"),
            (4, "AAAA BBBB"),
            (8, str(math.nan)),
            (9, "inf"),
            (15, "2"),
            (19, "-1"),
            (20, "-1"),
            (21, "-1"),
            (26, "1"),
            (26, "4096"),
            (27, "-1"),
            (28, "-1"),
            (29, "-1"),
            (30, "-1"),
            (31, "-1"),
            (32, "-1"),
            (32, "2"),
            (33, "1"),
            (33, "48"),
            (34, "2"),
            (35, "-1"),
            (36, "0"),
        ):
            with self.subTest(index=index, value=bad):
                fields = _FRAME.split("|")
                fields[index] = bad
                with self.assertRaises(ValueError):
                    decode_frame(fields, _SEED)

    def test_invalid_button_evidence(self):
        for index, name, queried, received in (
            (17, "queried", 1, 2),
            (17, "queried", 256, 256),
            (19, "interim_queried", 1, 2),
            (19, "interim_queried", 256, 256),
            (22, "pressed_queried", 4094, 1),
            (22, "pressed_queried", 255, 2048),
            (22, "pressed_queried", 4096, 4096),
            (24, "triggered_queried", 256, 512),
            (24, "triggered_queried", 3840, 1),
            (24, "triggered_queried", 1, 1),
            (24, "triggered_queried", 4096, 4096),
        ):
            with self.subTest(name=name, queried=queried, received=received):
                fields = _FRAME.split("|")
                fields[index : index + 2] = [str(queried), str(received)]
                with self.assertRaisesRegex(ValueError, f"invalid {name} or"):
                    decode_frame(fields, _SEED)
