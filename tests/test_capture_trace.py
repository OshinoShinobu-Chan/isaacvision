import struct
import unittest

from isaacvision.capture.trace import MAX_TRACE_BYTES, parse_trace


def _event(kind, fmt, *fields):
    payload = struct.pack("<" + fmt, *fields)
    return struct.pack("<HH", kind, len(payload)) + payload


def _trace(*events, draws=0, flags=0):
    body = b"".join(events)
    return struct.pack("<4sIIII", b"IVT1", flags, 20 + len(body), len(events), draws) + body


class _TraceTests(unittest.TestCase):
    def test_observed_command_order_and_anonymous_resource_links(self):
        parsed = parse_trace(
            _trace(
                _event(11, "IQI", 1, 2048, 1),
                _event(12, "IQQ", 1, 20, 128),
                _event(13, "IQQI", 1, 0, 2**64 - 1, 4),
                _event(14, "III", 2, 3, 4),
                _event(3, "III", 1, 0, 2),
                _event(4, "II6f", 0, 1, 0, 0, 1280, 720, 0, 1),
                _event(5, "II", 3, 4),
                _event(6, "III", 1, 5, 6),
                _event(7, "IIIIIIIII", 16, 5, 0, 1, 1, 0, 1, 2, 0),
                _event(7, "IIIIIIIIQQ", 16, 5, 2, 6, 3, 0, 1, 1, 8, 64),
                _event(8, "IIIIIQ", 16, 5, 4, 0, 4, 12345),
                _event(9, "IIIQI", 0, 1, 1, 0, 20),
                _event(10, "IQI", 1, 128, 2),
                _event(1, "IIII", 12, 2, 3, 1),
                _event(2, "IIIiI", 6, 1, 4, -3, 2),
                _event(15, "IIQII", 2, 1, 128, 2, 16),
                draws=2,
            )
        )
        self.assertEqual(parsed["kind"], "diagnostic_evidence")
        self.assertFalse(parsed["truncated"])
        self.assertEqual(parsed["event_count"], 16)
        self.assertEqual(parsed["draw_count"], 2)
        self.assertEqual(parsed["recorded_draw_count"], 2)
        events = parsed["events"]
        self.assertEqual(
            [event["kind"] for event in events],
            [
                "buffer_alloc", "buffer_update", "buffer_map", "resource_view",
                "render_targets", "viewports", "pipeline", "dynamic_states",
                "descriptors", "descriptors", "constants", "vertex_buffers",
                "index_buffer", "draw", "draw_indexed", "draw_indirect",
            ],
        )
        self.assertIs(events[0]["has_initial_data"], True)
        self.assertEqual(events[0]["buffer_id"], events[11]["bindings"][0]["buffer_id"])
        self.assertEqual(events[2]["size"], 2**64 - 1)
        self.assertEqual(events[4]["color_view_ids"], [events[3]["view_id"]])
        self.assertEqual(events[5]["viewports"][0]["width"], 1280.0)
        self.assertEqual(events[8]["entries"], [{"view_id": 2, "sampler_id": 0}])
        self.assertEqual(events[9]["entries"], [{"buffer_id": 1, "offset": 8, "size": 64}])
        self.assertEqual(events[10]["sampled_words"], 4)
        self.assertEqual(events[10]["digest"], 12345)
        self.assertEqual(events[12]["index_size"], 2)
        self.assertEqual(events[14]["vertex_offset"], -3)
        self.assertEqual(events[15]["count"], 2)

    def test_valid_empty_trace_and_loss_accounting(self):
        self.assertEqual(parse_trace(_trace())["events"], [])
        draw = _event(1, "IIII", 5, 1, 0, 0)
        constants = _event(8, "IIIIIQ", 16, 2, 3, 0, 100, 0xC0000000)
        targets = _event(3, "II64I", 100, 0, *range(1, 65))
        parsed = parse_trace(_trace(draw, constants, targets, draws=7, flags=1))
        self.assertTrue(parsed["truncated"])
        self.assertEqual(parsed["draw_count"], 7)
        self.assertEqual(parsed["recorded_draw_count"], 1)
        self.assertEqual(parsed["events"][1]["sampled_words"], 64)
        self.assertEqual(len(parsed["events"][2]["color_view_ids"]), 64)

    def test_rejects_bad_framing(self):
        draw = _event(1, "IIII", 10, 1, 0, 0)
        valid = _trace(draw, draws=1)
        invalid = [
            b"",
            b"\x00" * (MAX_TRACE_BYTES + 1),
            b"IVT2" + valid[4:],
            _trace(flags=2),
            valid + b"\x00",
            struct.pack("<4sIIII", b"IVT1", 0, 21, 0, 0) + b"\x00",
            struct.pack("<4sIIII", b"IVT1", 0, 40, 2, 1) + draw,
            _trace(struct.pack("<HHI", 1, 16, 10), draws=1),
            _trace(_event(16, "")),
            _trace(_event(1, "III", 10, 1, 0), draws=1),
        ]
        for case in invalid:
            with self.subTest(size=len(case), prefix=case[:24]), self.assertRaises(ValueError):
                parse_trace(case)
        with self.assertRaises(TypeError):
            parse_trace(bytearray(valid))

    def test_rejects_malformed_records_even_if_marked_truncated(self):
        draw = _event(1, "IIII", 1, 1, 0, 0)
        for case in [
            _trace(draw, draws=0, flags=1),
            _trace(draw, draws=2),
            _trace(_event(3, "II64I", 100, 0, *range(64))),
            _trace(_event(3, "III", 70, 0, 1), flags=1),
            _trace(_event(4, "II", 0, 0), flags=1),
            _trace(_event(7, "IIIIIIII", 1, 1, 0, 11, 0, 0, 1, 1), flags=1),
            _trace(_event(7, "IIIIIIII", 1, 1, 0, 1, 0, 0, 1, 1), flags=1),
            _trace(_event(8, "IIIIIQ", 16, 1, 0, 0, 65, 42)),
            _trace(_event(11, "IQI", 1, 64, 2), flags=1),
            _trace(_event(12, "IQQ", 0, 32, 64), flags=1),
            _trace(_event(13, "IQQI", 1, 0, 64, 1), flags=1),
            _trace(_event(15, "IIQII", 3, 1, 0, 1, 16), flags=1),
        ]:
            with self.subTest(case=case[:48]), self.assertRaises(ValueError):
                parse_trace(case)

    def test_every_incomplete_prefix_is_rejected(self):
        valid = _trace(_event(4, "II6f", 0, 1, 1, 2, 3, 4, 0, 1), _event(5, "II", 7, 8))
        for size in range(len(valid)):
            with self.subTest(size=size), self.assertRaises(ValueError):
                parse_trace(valid[:size])


if __name__ == "__main__":
    unittest.main()
