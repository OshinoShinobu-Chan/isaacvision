import contextlib
import errno
import hashlib
import io
import json
import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from isaacvision.gym.bridge.actions import ESC, FUNCTION_MASK
from isaacvision.gym.diagnostics import replay
from isaacvision.gym.diagnostics.replay import Recorder, frames, main, metadata

_PAUSE_STEP = {
    "kind": "step",
    "transition": "pause",
    "paused": True,
    "valid": True,
    "paired": True,
    "received": ESC,
    "state": {"tick": 11, "paused": 1},
}


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.rgb = np.arange(19 * 31 * 3).astype(np.uint8).reshape(19, 31, 3)
        self.meta = {"training_eligible": False, "source": "test"}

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
            _PAUSE_STEP,
            {"kind": "step", "received": ESC, "transition": "resume", "state": {"tick": 12}},
        ]
        path = self.root / "actions"
        with Recorder(path, self.meta, max_bytes=2**20) as recorder:
            for index, record in enumerate(records):
                recorder.append(record, None if index == 2 else self.rgb)
        result = list(frames(path))
        self.assertEqual([record for record, _ in result], records)
        self.assertIsNone(result[2][1])
        np.testing.assert_array_equal(result[3][1], self.rgb)
        self.assertFalse((path / "rgb" / "000002.png").exists())
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        self.assertIsNone(manifest["entries"][2]["rgb"])

        output = self.root / "pause.png"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main([str(path), "--index", "2"]), 0)
            self.assertEqual(main([str(path), "--index", "2", "--output", str(output)]), 2)
        self.assertFalse(output.exists())

    def test_only_a_valid_pause_receipt_can_replace_a_step_image(self):
        path = self.root / "trace"
        with Recorder(path, self.meta, max_bytes=2**20) as recorder:
            for changes in (
                {"kind": "reset"},
                {"transition": "resume"},
                {"paused": 1},
                {"valid": False},
                {"paired": 1},
                {"received": 0},
                {"state": None},
                {"state": {"paused": True}},
                {"state": {"paused": 0}},
            ):
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    recorder.append({**_PAUSE_STEP, **changes}, None)
            with patch.object(replay.Image, "fromarray") as encode:
                for record in (
                    _PAUSE_STEP,
                    {"kind": "step", "transition": "pause"},
                    {"kind": "step", "paused": True},
                    {"kind": "reset", "state": {"paused": 1}},
                ):
                    with self.assertRaises(ValueError):
                        recorder.append(record, self.rgb)
                encode.assert_not_called()
        self.assertEqual(list(frames(path)), [])

    def test_room_and_level_transitions_require_the_arrival_image(self):
        path = self.root / "trace"
        with Recorder(path, self.meta, max_bytes=2**20) as recorder:
            for transition in ("room", "level"):
                record = {
                    "kind": "step",
                    "transition": transition,
                    "paused": False,
                    "valid": False,
                    "paired": False,
                    "departure": {"paused": 1},
                    "state": {"paused": 0},
                    "next_segment": f"segment-{transition}",
                }
                with self.subTest(transition=transition):
                    with self.assertRaises(ValueError):
                        recorder.append(record, None)
                    recorder.append(record, self.rgb)
        for record, image in frames(path):
            np.testing.assert_array_equal(image, self.rgb, err_msg=record["transition"])

    def test_reader_rejects_record_image_mismatch_even_with_matching_digests(self):
        for name, original, rgb, replacement in (
            ("missing-image", {"kind": "fault"}, None, {"kind": "step"}),
            ("fake-pause", {"kind": "fault"}, None, {**_PAUSE_STEP, "valid": False}),
            ("menu-image", {"kind": "step"}, self.rgb, _PAUSE_STEP),
        ):
            with self.subTest(name=name):
                path = self.root / name
                with Recorder(path, self.meta, max_bytes=2**20) as recorder:
                    recorder.append(original, rgb)
                data = json.dumps(replacement).encode()
                (path / "records" / "000000.json").write_bytes(data)
                self._rewrite_manifest(
                    path,
                    lambda manifest, data=data: manifest["entries"][0].update(
                        record=hashlib.sha256(data).hexdigest()
                    ),
                )
                with self.assertRaises(ValueError):
                    metadata(path)

    def test_reader_rejects_png_not_listed_for_pause(self):
        path = self.root / "trace"
        with Recorder(path, self.meta, max_bytes=2**20) as recorder:
            recorder.append(_PAUSE_STEP, None)
        Image.fromarray(self.rgb).save(path / "rgb" / "000000.png")
        with self.assertRaisesRegex(ValueError, "file set does not match manifest"):
            list(frames(path))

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

    def test_minimap_binding_preserves_user_metadata_and_rejects_mixed_modes(self):
        for hidden in (False, True):
            path = self.root / f"display-{hidden}"
            with Recorder(path, self.meta, max_bytes=2**20) as recorder:
                recorder.bind_minimap(hidden)
                recorder.append({"kind": "reset"}, self.rgb)
                recorder.bind_minimap(hidden)
                with self.assertRaisesRegex(ValueError, "hide_minimap"):
                    recorder.bind_minimap(not hidden)
            manifest = json.loads((path / "manifest.json").read_text())
            self.assertIs(manifest["hide_minimap"], hidden)
            self.assertEqual(metadata(path), self.meta)
            self._rewrite_manifest(
                path, lambda header, mode=hidden: header.update(hide_minimap=int(mode))
            )
            with self.assertRaisesRegex(ValueError, "hide_minimap"):
                metadata(path)

    def test_declared_minimap_mode_must_agree_with_launch_and_manifest(self):
        path = self.root / "declared"
        with Recorder(path, {**self.meta, "hide_minimap": True}, max_bytes=2**20) as recorder:
            for wrong in (False, 1, None, "hidden"):
                with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, "hide_minimap"):
                    recorder.bind_minimap(wrong)
            recorder.bind_minimap(True)
        self._rewrite_manifest(path, lambda header: header.update(hide_minimap=False))
        with self.assertRaisesRegex(ValueError, "hide_minimap"):
            metadata(path)
        with self.assertRaisesRegex(ValueError, "hide_minimap"):
            Recorder(self.root / "invalid", {**self.meta, "hide_minimap": 0}, max_bytes=2**20)

    def test_cannot_label_earlier_unbound_frames_as_hidden(self):
        path = self.root / "unbound"
        with Recorder(path, self.meta, max_bytes=2**20) as recorder:
            recorder.append({"kind": "reset"}, self.rgb)
            with self.assertRaisesRegex(ValueError, "hide_minimap"):
                recorder.bind_minimap(True)
        self.assertNotIn("hide_minimap", json.loads((path / "manifest.json").read_text()))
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

    def test_only_the_first_frame_establishes_an_undeclared_size(self):
        path = self.root / "trace"
        with (
            patch.object(replay, "validate_size", wraps=replay.validate_size) as validate,
            Recorder(path, self.meta, max_bytes=2**20) as recorder,
        ):
            recorder.append({"kind": "reset"}, self.rgb)
            recorder.append({"kind": "step"}, self.rgb)
            with self.assertRaisesRegex(ValueError, "RGB image size"):
                recorder.append({"kind": "step"}, self.rgb[:, :-1])
            validate.assert_called_once_with(31, 19)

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
        with patch("isaacvision.gym.diagnostics.replay.Image.open") as open_image:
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
        for record, rgb in (({"kind": "reset"}, self.rgb), (_PAUSE_STEP, None)):
            with self.subTest(kind=record["kind"]):
                with self.assertRaisesRegex(ValueError, "append would exceed max_bytes"):
                    with Recorder(path, self.meta, max_bytes=200) as recorder:
                        recorder.append(record, rgb)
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

    def test_publish_preserves_empty_directory_created_at_rename(self):
        path = self.root / "trace"
        recorder = Recorder(path, self.meta, max_bytes=1000)
        recorder.append({"kind": "fault"}, None)
        rename = replay._rename_noreplace

        def race(source_fd, source, target_fd, target):
            path.mkdir()
            original = path.stat()
            try:
                rename(source_fd, source, target_fd, target)
            finally:
                self.assertTrue(os.path.samestat(path.stat(), original))
                self.assertEqual(list(path.iterdir()), [])

        with patch.object(replay, "_rename_noreplace", side_effect=race):
            with self.assertRaises(FileExistsError):
                recorder.close()
        self.assertEqual(list(self.root.iterdir()), [path])
        recorder.close()

    def test_unavailable_atomic_publication_fails_closed(self):
        path = self.root / "trace"
        with patch.object(replay.ctypes, "CDLL", return_value=object()):
            with self.assertRaises(OSError) as caught:
                with Recorder(path, self.meta, max_bytes=1000):
                    pass
        self.assertEqual(caught.exception.errno, errno.ENOSYS)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_recorder_rejects_replaced_ancestor_and_cleans_original_staging(self):
        parent = self.root / "parent"
        moved = self.root / "original"
        path = parent / "nested" / "trace"
        recorder = Recorder(path, self.meta, max_bytes=1000)
        parent.rename(moved)
        parent.symlink_to(moved, target_is_directory=True)
        recorder.append({"kind": "fault"}, None)
        with self.assertRaisesRegex(ValueError, "real directory"):
            recorder.close()
        self.assertTrue(parent.is_symlink())
        self.assertEqual(list((moved / "nested").iterdir()), [])

    def test_recorder_rejects_dangling_ancestor_and_fifo_target(self):
        link = self.root / "link"
        missing = self.root / "missing"
        link.symlink_to(missing, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "real directory"):
            Recorder(link / "nested" / "trace", self.meta, max_bytes=1000)
        self.assertFalse(missing.exists())
        fifo = self.root / "fifo"
        os.mkfifo(fifo)
        with self.assertRaises(FileExistsError):
            Recorder(fifo, self.meta, max_bytes=1000)
        self.assertTrue(fifo.is_fifo())

    def test_interrupt_during_manifest_write_removes_partial_staging(self):
        path = self.root / "trace"
        recorder = Recorder(path, self.meta, max_bytes=1000)
        recorder.append({"kind": "fault"}, None)
        write = replay._write_file

        def interrupted_write(directory, name, data):
            write(directory, name, data[:8])
            self.assertFalse(path.exists())
            raise KeyboardInterrupt

        with patch.object(replay, "_write_file", side_effect=interrupted_write):
            with self.assertRaises(KeyboardInterrupt):
                recorder.close()
        self.assertEqual(list(self.root.iterdir()), [])
        recorder.close()

    def test_rgb_write_failure_aborts_partial_record(self):
        path = self.root / "trace"
        recorder = Recorder(path, self.meta, max_bytes=2**20)
        write = replay._write_file

        def interrupted_write(directory, name, data):
            if name.endswith(".png"):
                write(directory, name, data[:8])
                raise OSError(errno.ENOSPC, "disk is full")
            write(directory, name, data)

        with patch.object(replay, "_write_file", side_effect=interrupted_write):
            with self.assertRaises(OSError):
                recorder.append({"kind": "reset"}, self.rgb)
        recorder.close()
        self.assertEqual(list(self.root.iterdir()), [])

    def test_bad_metadata_and_path_rejected(self):
        with self.assertRaises(ValueError):
            Recorder(self.root / "bad", {"training_eligible": True}, max_bytes=100)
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

    def test_rgb_is_rechecked_before_yielding_each_frame(self):
        path = self.root / "trace"
        with Recorder(path, self.meta, max_bytes=8_000_000) as recorder:
            recorder.append({"kind": "reset"}, self.rgb)
            recorder.append({"kind": "step"}, self.rgb ^ 255)

        rgb = path / "rgb"
        with contextlib.closing(frames(path)) as stream:
            next(stream)
            (rgb / "000001.png").write_bytes((rgb / "000000.png").read_bytes())
            with self.assertRaisesRegex(ValueError, "RGB integrity check failed"):
                next(stream)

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
        with patch.object(replay, "_write_file", side_effect=OSError(errno.ENOSPC, "disk is full")):
            with self.assertRaises(OSError):
                Recorder(self.root / "trace", self.meta, max_bytes=1000)
        self.assertEqual(list(self.root.glob(".isaacvision-replay-*")), [])

    def test_oversized_shared_json_is_rejected_before_encoding(self):
        payload = 0.5
        for _ in range(12):
            payload = [payload, payload]
        with patch.object(replay, "_MAX_JSON", 1024), patch.object(replay, "_json_bytes") as encode:
            with self.assertRaisesRegex(ValueError, "size limit"):
                Recorder(self.root / "trace", {**self.meta, "payload": payload}, max_bytes=1024)
        encode.assert_not_called()
        self.assertEqual(list(self.root.iterdir()), [])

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

    def test_cli_partial_export_stays_private_and_is_removed(self):
        path = self.root / "trace"
        with Recorder(path, self.meta, max_bytes=2**20) as recorder:
            recorder.append({"kind": "reset"}, self.rgb)
        output = self.root / "output.png"
        write = replay._write_file

        def interrupted_write(directory, name, data):
            write(directory, name, data[:8])
            self.assertFalse(output.exists())
            raise OSError(errno.ENOSPC, "disk is full")

        with (
            patch.object(replay, "_write_file", side_effect=interrupted_write),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(main([str(path), "--output", str(output)]), 2)
        self.assertEqual(list(self.root.iterdir()), [path])

    def test_reader_refuses_symlinked_trace_components(self):
        path = self.root / "trace"
        with Recorder(path, self.meta, max_bytes=2**20) as recorder:
            recorder.append({"kind": "reset"}, self.rgb)
        for name in ("records", "rgb", "metadata.json"):
            with self.subTest(name=name):
                component = path / name
                saved = self.root / name
                component.rename(saved)
                component.symlink_to(saved)
                with self.assertRaises(ValueError):
                    metadata(path)
                component.unlink()
                saved.rename(component)

    def test_reader_rejects_fifo_substituted_before_open_without_waiting(self):
        path = self.root / "trace"
        with Recorder(path, self.meta, max_bytes=1000):
            pass
        open_file = os.open

        def replace_before_open(name, flags, *args, **kwargs):
            if name == "metadata.json":
                self.assertTrue(flags & os.O_NONBLOCK)
                (path / name).rename(self.root / name)
                os.mkfifo(path / name)
            return open_file(name, flags, *args, **kwargs)

        with patch.object(replay.os, "open", side_effect=replace_before_open):
            with self.assertRaisesRegex(ValueError, "file changed"):
                metadata(path)
        self.assertTrue((path / "metadata.json").is_fifo())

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
