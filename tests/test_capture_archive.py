"""Persistence and offline validation tests for capture archives."""

from __future__ import annotations

import pathlib
import struct
import tempfile
import unittest
from unittest import mock

import isaacvision.capture.archive as archive_module
from isaacvision.capture.archive import Archive, QuotaError, read_block, verify


class ArchiveTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.folder = pathlib.Path(self.temp.name)

    def tearDown(self) -> None:
        self.temp.cleanup()

    @staticmethod
    def frame(seq: int, *, width: int = 3, height: int = 2,
              timestamp: int | None = None) -> tuple[dict, bytes, bytes]:
        return (
            {
                "frame_id": seq,
                "present_seq": seq + 10,
                "timestamp_ns": timestamp if timestamp is not None else seq * 1_000_000,
                "width": width,
                "height": height,
                "diagnostic": {"nested": [seq, "保留"]},
            },
            bytes([seq % 255]) * (width * height * 4),
            b"",
        )

    def test_trace_limit_counts_bytes_before_compression(self):
        archive = Archive(self.folder, "lossless", lambda extra: True)
        meta, pixels, _ = self.frame(1)
        with self.assertRaises(ValueError):
            archive.write(meta, pixels, memoryview(bytes(280_000)).cast("I"))
        self.assertFalse(list(self.folder.iterdir()))

    def test_diagnostic_trace_must_match_declared_counts(self):
        archive = Archive(self.folder, "lossless", lambda extra: True)
        meta, pixels, _ = self.frame(1)
        meta.update(trace_truncated=False, trace_events=0, draw_count=3)
        archive.write(meta, pixels, struct.pack("<4sIIII", b"IVT1", 0, 20, 0, 0))
        archive.close()
        self.assertFalse(verify(self.folder, diagnostic=False)["errors"])
        self.assertTrue(verify(self.folder)["errors"])

    def test_container_round_trips_opaque_trace_bytes(self):
        meta, pixels, _ = self.frame(1)
        archive = Archive(self.folder, "lossless", lambda extra: True)
        archive.write(meta, pixels, b"opaque")
        archive.close()
        self.assertEqual(list(read_block(next(self.folder.glob("*.ivc")))), [(meta, pixels, b"opaque")])
        self.assertEqual(verify(self.folder, diagnostic=False)["frames"], 1)
        self.assertTrue(verify(self.folder)["errors"])

    def test_round_trip_and_verify(self) -> None:
        archive = Archive(self.folder, "lossless", lambda extra: True)
        entries = [self.frame(i) for i in range(3)]
        for entry in entries:
            archive.write(*entry)
        archive.close()
        self.assertEqual(archive.frames, 3)
        self.assertGreater(archive.bytes_written, 0)
        blocks = list(self.folder.glob("*.ivc"))
        self.assertEqual(len(blocks), 1)
        self.assertEqual(archive.bytes_written, blocks[0].stat().st_size)
        self.assertFalse(list(self.folder.glob("*.part")))
        self.assertEqual(list(read_block(blocks[0])), entries)
        self.assertEqual(verify(self.folder), {
            "blocks": 1, "frames": 3, "bytes": blocks[0].stat().st_size,
            "partial_blocks": 0, "errors": [],
        })

    def test_rollover_on_resolution_and_time(self) -> None:
        archive = Archive(self.folder, "lossless", lambda extra: True)
        archive.write(*self.frame(1))
        archive.write(*self.frame(2, width=4))
        archive.write(*self.frame(3, width=4, timestamp=6_000_000_000))
        archive.close()
        blocks = sorted(self.folder.glob("*.ivc"))
        self.assertEqual(len(blocks), 3)
        self.assertEqual(sum(1 for path in blocks for _ in read_block(path)), 3)

    def test_rejects_bad_input_and_nonmonotonic_sequence(self) -> None:
        archive = Archive(self.folder, "lossless", lambda extra: True)
        entry = self.frame(2)
        archive.write(*entry)
        with self.assertRaises(ValueError):
            archive.write(*self.frame(1))
        bad_meta, pixels, trace = self.frame(3)
        with self.assertRaises(ValueError):
            archive.write(bad_meta, pixels[:-1], trace)
        archive.close()

    def test_failed_rotation_leaves_a_closed_partial_block(self):
        archive = Archive(self.folder, "lossless", lambda extra: True)
        archive.write(*self.frame(0))
        with mock.patch.object(archive_module.os, "rename", side_effect=PermissionError("locked")):
            with self.assertRaisesRegex(PermissionError, "locked"):
                archive.write(*self.frame(1, width=4))
        archive.close()
        self.assertEqual((archive.frames, archive.sealed_frames, archive.partial_blocks), (1, 0, 1))
        self.assertEqual(verify(self.folder)["partial_blocks"], 1)
        with self.assertRaisesRegex(ValueError, "closed"):
            archive.write(*self.frame(2))

    def test_quota_error_before_write_and_close(self) -> None:
        archive = Archive(self.folder, "lossless", lambda extra: False)
        with self.assertRaises(QuotaError):
            archive.write(*self.frame(0))
        self.assertEqual(archive.frames, 0)
        self.assertEqual(archive.bytes_written, 0)

    def test_truncated_and_corrupt_blocks_fail(self) -> None:
        archive = Archive(self.folder, "lossless", lambda extra: True)
        archive.write(*self.frame(0))
        archive.close()
        block = next(self.folder.glob("*.ivc"))
        data = block.read_bytes()
        truncated = self.folder / "truncated.ivc"
        truncated.write_bytes(data[:-1])
        with self.assertRaises(ValueError):
            list(read_block(truncated))
        corrupt = self.folder / "corrupt.ivc"
        damaged = bytearray(data)
        damaged[-1] ^= 1
        corrupt.write_bytes(damaged)
        self.assertEqual(len(verify(self.folder)["errors"]), 2)

    def test_missing_footer_rejected_at_record_boundary_and_header_only(self) -> None:
        archive = Archive(self.folder, "lossless", lambda extra: True)
        archive.write(*self.frame(0))
        archive.close()
        block = next(self.folder.glob("*.ivc"))
        data = block.read_bytes()
        # Remove exactly the terminator: records themselves remain intact.
        no_footer = self.folder / "no-footer.ivc"
        no_footer.write_bytes(data[:-archive_module._END.size])
        with self.assertRaises(ValueError):
            list(read_block(no_footer))
        header_only = self.folder / "header-only.ivc"
        header_only.write_bytes(data[:archive_module._BLOCK.size])
        with self.assertRaises(ValueError):
            list(read_block(header_only))

    def test_encoder_and_short_write_failures_leave_only_part(self) -> None:
        class BrokenEncoder:
            def __init__(self, width: int, height: int) -> None:
                pass

            def encode(self, pixels: bytes) -> bytes:
                raise RuntimeError("encoder failure")

        with mock.patch.object(archive_module, "LosslessEncoder", BrokenEncoder):
            archive = Archive(self.folder, "lossless", lambda extra: True)
            with self.assertRaises(RuntimeError):
                archive.write(*self.frame(0))
            archive.close()
        self.assertFalse(list(self.folder.glob("*.ivc")))
        self.assertEqual(len(list(self.folder.glob("*.ivc.part"))), 1)

        for path in self.folder.glob("*.ivc.part"):
            path.unlink()
        archive = Archive(self.folder, "lossless", lambda extra: True)
        original = Archive._write_all

        def fail_record(stream, data: bytes) -> None:
            if data.startswith(archive_module._REC_MAGIC):
                stream.write(data[:7])
                raise OSError("simulated disk failure")
            original(stream, data)

        with mock.patch.object(Archive, "_write_all", staticmethod(fail_record)):
            with self.assertRaises(OSError):
                archive.write(*self.frame(0))
        archive.close()
        self.assertFalse(list(self.folder.glob("*.ivc")))
        self.assertEqual(len(list(self.folder.glob("*.ivc.part"))), 1)

    def test_verify_detects_rollback_between_blocks(self) -> None:
        archive = Archive(self.folder, "lossless", lambda extra: True)
        archive.write(*self.frame(5))
        meta, pixels, trace = self.frame(4, width=4, timestamp=6_000_000)
        meta["present_seq"] = 16
        with self.assertRaises(ValueError):
            archive.write(meta, pixels, trace)
        archive.close()
        # Simulate a block from a separate writer copied to this directory.
        archive = Archive(self.folder, "lossless", lambda extra: True)
        archive.write(meta, pixels, trace)
        archive.close()
        report = verify(self.folder)
        self.assertEqual(report["blocks"], 2)
        self.assertEqual(report["frames"], 2)
        self.assertTrue(any("backwards" in error for error in report["errors"]))

    def test_verify_allows_independent_segments(self) -> None:
        for name in ("first", "next"):
            folder = self.folder / name
            folder.mkdir()
            archive = Archive(folder, "lossless", lambda extra: True)
            archive.write(*self.frame(1))
            archive.close()
        self.assertFalse(verify(self.folder)["errors"])

    def test_zstd_bounds_and_trailing_bytes(self) -> None:
        import zstandard as zstd

        compressed = zstd.ZstdCompressor().compress(b"x" * 20)
        with self.assertRaises(ValueError):
            archive_module._decompress_bounded(compressed, 10)
        with self.assertRaises(ValueError):
            archive_module._decompress_bounded(compressed + b"junk", 100)

    def test_partial_files_are_not_successful_blocks(self) -> None:
        partial = self.folder / "orphan.ivc.part"
        partial.write_bytes(b"not finalized")
        with self.assertRaises(ValueError):
            list(read_block(partial))
        self.assertEqual(verify(self.folder)["partial_blocks"], 1)


if __name__ == "__main__":
    unittest.main()
