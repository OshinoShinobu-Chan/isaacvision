import contextlib
import hashlib
import io
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from isaacvision.bridge.actions import ESC, FUNCTION_MASK
from isaacvision.diagnostics.replay import Recorder, frames, main, metadata


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.rgb = np.arange(19 * 31 * 3).astype(np.uint8).reshape(19, 31, 3)
        self.meta = {"training_eligible": False, "authorized": True, "source": "test"}

    def _rewrite_manifest(self, path, update):
        manifest_path = path / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        update(manifest)
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    def test_tampered_rgb_is_not_published(self):
        path = self.root / "new"
        with self.assertRaises(ValueError):
            with Recorder(path, self.meta, max_bytes=2**20) as out:
                out.append({"kind": "reset"}, self.rgb)
                next(self.root.glob("*/rgb/*.png")).write_bytes(b"truncated")
        self.assertFalse(path.exists())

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

    def test_old_direction_codes_and_native_menu_transitions_round_trip(self):
        records = [
            {"kind": "step", "received": 24, "state": {"tick": 10}},
            {"kind": "step", "received": 24 | FUNCTION_MASK, "state": {"tick": 11}},
            {"kind": "step", "received": ESC, "transition": "pause", "state": {"tick": 11}},
            {"kind": "step", "received": ESC, "transition": "resume", "state": {"tick": 12}},
        ]
        path = self.root / "actions"
        with Recorder(path, self.meta, max_bytes=2**20) as recorder:
            for record in records:
                recorder.append(record, self.rgb)
        self.assertEqual([record for record, _ in frames(path)], records)

    def test_metadata_size_and_bound_size_enforce_native_dimensions(self):
        path = self.root / "trace"
        meta = {**self.meta, "size": [31, 19]}
        with Recorder(path, meta, max_bytes=2**20) as recorder:
            recorder.bind_size((31, 19))
            recorder.bind_size((31, 19))
            with self.assertRaises(ValueError):
                recorder.bind_size((19, 31))
            with self.assertRaises(ValueError):
                recorder.append({"kind": "reset"}, self.rgb.transpose(1, 0, 2))
            recorder.append({"kind": "reset"}, self.rgb)
        self.assertEqual(metadata(path), meta)
        np.testing.assert_array_equal(next(frames(path))[1], self.rgb)

    def test_bound_size_is_recorded_without_changing_metadata(self):
        path = self.root / "trace"
        with Recorder(path, self.meta, max_bytes=2**20) as recorder:
            recorder.bind_size((1280, 720))
            recorder.append({"kind": "fault"}, None)
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["size"], [1280, 720])
        self.assertEqual(metadata(path), self.meta)

    def test_first_successful_image_sets_size(self):
        path = self.root / "trace"
        with Recorder(path, self.meta, max_bytes=2**20) as recorder:
            recorder.append({"kind": "reset"}, self.rgb)
            with self.assertRaises(ValueError):
                recorder.append({"kind": "step"}, self.rgb.transpose(1, 0, 2))
            recorder.append({"kind": "step"}, self.rgb)
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["size"], [31, 19])
        self.assertEqual(len(list(frames(path))), 2)

    def test_legacy_manifest_uses_metadata_or_infers_size(self):
        for meta in (self.meta, {**self.meta, "size": [31, 19]}):
            with self.subTest(meta=meta):
                path = self.root / f"legacy-{len(meta)}"
                with Recorder(path, meta, max_bytes=2**20) as recorder:
                    recorder.append({"kind": "reset"}, self.rgb)
                self._rewrite_manifest(path, lambda manifest: manifest.pop("size"))
                self.assertEqual(metadata(path), meta)
                np.testing.assert_array_equal(next(frames(path))[1], self.rgb)

    def test_legacy_trace_rejects_mixed_dimensions_with_valid_digests(self):
        path = self.root / "legacy"
        with Recorder(path, self.meta, max_bytes=2**20) as recorder:
            recorder.append({"kind": "reset"}, self.rgb)
            recorder.append({"kind": "step"}, self.rgb)
        png = path / "rgb" / "000001.png"
        Image.fromarray(self.rgb.transpose(1, 0, 2)).save(png)

        def update(manifest):
            manifest.pop("size")
            manifest["entries"][1]["rgb"] = hashlib.sha256(png.read_bytes()).hexdigest()

        self._rewrite_manifest(path, update)
        with self.assertRaisesRegex(ValueError, "RGB image size"):
            metadata(path)

    def test_reader_rejects_disagreement_between_metadata_and_manifest(self):
        path = self.root / "trace"
        with Recorder(path, {**self.meta, "size": [31, 19]}, max_bytes=2**20):
            pass
        self._rewrite_manifest(path, lambda manifest: manifest.update(size=[19, 31]))
        with self.assertRaisesRegex(ValueError, "metadata size"):
            metadata(path)

    def test_image_pixel_limit_is_checked_before_opening_png(self):
        path = self.root / "trace"
        with Recorder(path, self.meta, max_bytes=2**20) as recorder:
            recorder.append({"kind": "reset"}, self.rgb)
        png = path / "rgb" / "000000.png"
        data = bytearray(png.read_bytes())
        struct.pack_into(">II", data, 16, 4096, 4096)
        png.write_bytes(data)

        def update(manifest):
            manifest.pop("size")
            manifest["entries"][0]["rgb"] = hashlib.sha256(data).hexdigest()

        self._rewrite_manifest(path, update)
        with patch("isaacvision.diagnostics.replay.Image.open") as open_image:
            with self.assertRaises(ValueError):
                metadata(path)
        open_image.assert_not_called()

    def test_large_native_png_round_trips_and_exports(self):
        path = self.root / "trace"
        output = self.root / "sample.png"
        rgb = np.random.default_rng(0).integers(0, 256, size=(1080, 1920, 3), dtype=np.uint8)
        with Recorder(path, self.meta, max_bytes=8_000_000) as recorder:
            recorder.append({"kind": "reset"}, rgb)
        png = path / "rgb" / "000000.png"
        self.assertGreater(png.stat().st_size, 4 * 1024 * 1024)
        np.testing.assert_array_equal(next(frames(path))[1], rgb)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main([str(path), "--output", str(output)]), 0)
        self.assertEqual(output.read_bytes(), png.read_bytes())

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
            Recorder(
                self.root / "bad", {"training_eligible": True, "authorized": True}, max_bytes=100
            )
        with self.assertRaises(ValueError):
            Recorder(self.root / ".." / "escape", self.meta, max_bytes=100)

    def test_invalid_metadata_sizes_are_rejected_on_record_and_replay(self):
        path = self.root / "trace"
        with Recorder(path, self.meta, max_bytes=2**20):
            pass
        for size in (None, "31x19", [31], [True, 19], [31, 19.0], [0, 19], [4097, 1], [4096, 4096]):
            with self.subTest(size=size):
                meta = {**self.meta, "size": size}
                with self.assertRaises(ValueError):
                    Recorder(self.root / "bad", meta, max_bytes=2**20)
                data = json.dumps(meta).encode()
                (path / "metadata.json").write_bytes(data)
                self._rewrite_manifest(
                    path,
                    lambda manifest, data=data: manifest.update(
                        metadata_sha256=hashlib.sha256(data).hexdigest()
                    ),
                )
                with self.assertRaises(ValueError):
                    metadata(path)

    def test_corruption_rejected(self):
        path = self.root / "trace"
        with Recorder(path, self.meta, max_bytes=8_000_000) as recorder:
            recorder.append({"kind": "fault"}, None)
        (path / "records" / "000000.json").write_text('{"kind":"close"}', encoding="utf-8")
        with self.assertRaises(ValueError):
            list(frames(path))

    def test_cli_exports_selected_frame(self):
        path = self.root / "trace"
        output = self.root / "sample.png"
        with Recorder(path, self.meta, max_bytes=8_000_000) as recorder:
            recorder.append({"kind": "reset"}, self.rgb)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            result = main([str(path), "--index", "0", "--output", str(output)])
        self.assertEqual(result, 0)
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
        path = self.root / "trace"
        with Recorder(path, self.meta, max_bytes=8_000_000) as recorder:
            recorder.append({"kind": "reset"}, self.rgb)
        output = self.root / "existing.png"
        output.write_bytes(b"keep")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            existing_result = main([str(path), "--output", str(output)])
        self.assertEqual(output.read_bytes(), b"keep")
        link = self.root / "link.png"
        link.symlink_to(output)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            symlink_result = main([str(path), "--output", str(link)])
        self.assertEqual(existing_result, 2)
        self.assertEqual(symlink_result, 2)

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
