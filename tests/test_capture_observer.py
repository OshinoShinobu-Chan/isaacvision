import tempfile
import unittest
from pathlib import Path

from isaacvision.capture.observer import Observer


class ObserverTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "log.txt"
        self.observer = Observer(self.path)

    def tearDown(self):
        self.observer.close()
        self.temp.cleanup()

    def append(self, text):
        with self.path.open("ab") as stream:
            stream.write(text.encode("ascii"))
        return self.path.stat().st_size

    def test_prefix_and_non_protocol_lines_are_filtered(self):
        offset = self.append(
            "unrelated text\n[DEBUG] IVOBS1|start|1|continued=0\n"
            "IVOBS2|frame|2|single_player=1\n"
        )
        records = self.observer.read_until(offset)
        self.assertEqual(records, [{"kind": "start", "seq": 1, "continued": False}])

    def test_duplicate_read_and_negative_offset(self):
        offset = self.append("IVOBS1|end|3\n")
        self.assertEqual(self.observer.read_until(-1), [])
        self.assertEqual(self.observer.read_until(offset)[0]["kind"], "end")
        self.assertEqual(self.observer.read_until(offset), [])

    def test_split_line(self):
        first = self.append("IVOBS1|start|1|continued=")
        self.assertEqual(self.observer.read_until(first), [])
        end = self.append("1\n")
        self.assertEqual(self.observer.read_until(end)[0]["continued"], True)

    def test_frame_nulls_and_single_player_gate(self):
        offset = self.append(
            "IVOBS1|frame|8|single_player=1|game_frame=42|player_character_id=7"
            "|boss_hp_on_bottom=-|coins=3|bombs=1|keys=0|paused=0"
            "|controls_enabled=1\n"
            "IVOBS1|frame|9|single_player=0\n"
        )
        records = self.observer.read_until(offset)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["game_frame"], 42)
        self.assertIsNone(records[0]["boss_hp_on_bottom"])
        self.assertTrue(records[0]["single_player"])

    def test_truncation_discards_cross_boundary_partial(self):
        offset = self.append("IVOBS1|start|1|continued=0\nIVOBS1|sta")
        self.observer.read_until(offset)
        self.path.write_bytes(b"IVOBS1|end|2\n")
        self.assertEqual(self.observer.read_until(self.path.stat().st_size)[0]["kind"], "end")

    def test_oversized_lines_are_ignored(self):
        offset = self.append("x" * 2000 + "\nIVOBS1|end|4\n")
        self.assertEqual(self.observer.read_until(offset), [{"kind": "end", "seq": 4}])

    def test_large_log_read_is_bounded(self):
        offset = self.append(("x" * (4 * 1024 * 1024)) + "\nIVOBS1|end|5\n")
        self.assertEqual(self.observer.read_until(offset), [])
        self.assertLessEqual(self.observer.cursor, 4 * 1024 * 1024)
        # A later, larger absolute offset allows the remaining bytes to be consumed.
        offset = self.append(" ")
        self.assertEqual(self.observer.read_until(offset), [{"kind": "end", "seq": 5}])


if __name__ == "__main__":
    unittest.main()
