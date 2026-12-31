import tempfile
import unittest
from pathlib import Path
import json
import hashlib

import numpy as np

from isaacvision.replay import Recorder, frames, metadata


class ReplayTests(unittest.TestCase):
    def test_tampered_rgb_is_not_published(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "new"
            with self.assertRaises(ValueError):
                with Recorder(path, {"training_eligible": False, "authorized": True},
                              max_bytes=2**20) as out:
                    out.append({"kind": "reset"}, np.zeros((480, 854, 3), np.uint8))
                    next(Path(tmp).glob("*/rgb/*.png")).write_bytes(b"truncated")
            self.assertFalse(path.exists())

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.rgb = np.zeros((480, 854, 3), dtype=np.uint8)
        self.meta = {"training_eligible": False, "authorized": True, "source": "test"}

    def test_round_trip_preserves_order_and_rgb(self):
        path = self.root / "trace"
        with Recorder(path, self.meta, max_bytes=8_000_000) as recorder:
            recorder.append({"kind": "reset", "n": 1}, self.rgb)
            recorder.append({"kind": "fault", "message": "diagnostic"}, None)
            recorder.append({"kind": "step", "n": 2}, self.rgb)
        self.assertEqual(metadata(path), self.meta)
        result = list(frames(path))
        self.assertEqual([r["kind"] for r, _ in result], ["reset", "fault", "step"])
        np.testing.assert_array_equal(result[0][1], self.rgb)
        self.assertIsNone(result[1][1])

    def test_invalid_append_does_not_publish(self):
        path = self.root / "trace"
        recorder = Recorder(path, self.meta, max_bytes=8_000_000)
        with self.assertRaises(ValueError):
            recorder.append({"kind": "step"}, None)
        recorder.abort()
        self.assertFalse(path.exists())

    def test_over_limit_append_is_not_published(self):
        path = self.root / "trace"
        with self.assertRaises(ValueError):
            with Recorder(path, self.meta, max_bytes=200) as recorder:
                recorder.append({"kind": "reset"}, self.rgb)
        self.assertFalse(path.exists())

    def test_exception_aborts_and_destination_is_not_overwritten(self):
        path = self.root / "trace"
        with self.assertRaises(RuntimeError):
            with Recorder(path, self.meta, max_bytes=8_000_000) as recorder:
                recorder.append({"kind": "fault"}, None)
                raise RuntimeError("stop")
        self.assertFalse(path.exists())
        path.mkdir()
        with self.assertRaises(FileExistsError):
            Recorder(path, self.meta, max_bytes=1000)

    def test_bad_metadata_and_path_rejected(self):
        with self.assertRaises(ValueError):
            Recorder(self.root / "bad", {"training_eligible": True, "authorized": True}, max_bytes=100)
        with self.assertRaises(ValueError):
            Recorder(self.root / ".." / "escape", self.meta, max_bytes=100)

    def test_corruption_rejected(self):
        path = self.root / "trace"
        with Recorder(path, self.meta, max_bytes=8_000_000) as recorder:
            recorder.append({"kind": "fault"}, None)
        (path / "records" / "000000.json").write_text('{"kind":"close"}', encoding="utf-8")
        with self.assertRaises(ValueError):
            list(frames(path))

    def test_cli_exports_selected_frame(self):
        from isaacvision.replay import main

        path = self.root / "trace"
        output = self.root / "sample.png"
        with Recorder(path, self.meta, max_bytes=8_000_000) as recorder:
            recorder.append({"kind": "reset"}, self.rgb)
        self.assertEqual(main([str(path), "--index", "0", "--output", str(output)]), 0)
        self.assertTrue(output.is_file())

    def test_long_trace_manifest_is_incremental_and_not_json_limited(self):
        path = self.root / "trace"
        with Recorder(path, self.meta, max_bytes=8_000_000) as recorder:
            for index in range(12_000):
                recorder.append({"kind": "fault", "i": index}, None)
        self.assertEqual(len(list(frames(path))), 12_000)

    def test_init_failure_cleans_temporary_directory(self):
        with self.assertRaises(ValueError):
            Recorder(self.root / "trace", self.meta, max_bytes=1)
        self.assertEqual(list(self.root.glob(".isaacvision-replay-*")), [])

    def test_cli_refuses_existing_output_and_symlink(self):
        from isaacvision.replay import main

        path = self.root / "trace"
        with Recorder(path, self.meta, max_bytes=8_000_000) as recorder:
            recorder.append({"kind": "reset"}, self.rgb)
        output = self.root / "existing.png"
        output.write_bytes(b"keep")
        self.assertEqual(main([str(path), "--output", str(output)]), 2)
        self.assertEqual(output.read_bytes(), b"keep")
        link = self.root / "link.png"
        link.symlink_to(output)
        self.assertEqual(main([str(path), "--output", str(link)]), 2)

    def test_reader_rejects_duplicate_keys_even_with_matching_digest(self):
        path = self.root / "trace"
        with Recorder(path, self.meta, max_bytes=8_000_000) as recorder:
            recorder.append({"kind": "fault"}, None)
        data = b'{"kind":"fault","kind":"close"}'
        (path / "records" / "000000.json").write_bytes(data)
        manifest_path = path / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["entries"][0]["record"] = hashlib.sha256(data).hexdigest()
        manifest_path.write_text(json.dumps(manifest, separators=(",", ":")))
        with self.assertRaises(ValueError):
            list(frames(path))


if __name__ == "__main__":
    unittest.main()
