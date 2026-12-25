"""Unit and throughput tests for isaacvision.capture.lossless."""

from __future__ import annotations

import struct
import time
import unittest
import zlib

import numpy as np
import zstandard as zstd

from isaacvision.capture.lossless import (
    MAX_DIMENSION,
    MAX_PIXELS,
    Decoder,
    Encoder,
)


def _frame_bytes(width: int, height: int, seed: int = 0, noise: int = 48) -> bytes:
    """Build a deterministic synthetic BGRA frame with spatial structure."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    b = (((xx * 255) // max(width - 1, 1)) & 0xFF).astype(np.uint8)
    g = (((yy * 255) // max(height - 1, 1)) & 0xFF).astype(np.uint8)
    r = ((((xx + yy) * 127) // max(width + height - 2, 1)) & 0xFF).astype(np.uint8)
    b = (b + rng.integers(0, noise, (height, width), dtype=np.uint8)) & 0xFF
    g = (g + rng.integers(0, noise, (height, width), dtype=np.uint8)) & 0xFF
    r = (r + rng.integers(0, noise, (height, width), dtype=np.uint8)) & 0xFF
    a = np.full((height, width), 255, dtype=np.uint8)
    # HUD-like blocks and a playfield border to exercise non-noise regions.
    b[: height // 10, : width // 3] = 32
    g[: height // 10, : width // 3] = 16
    r[: height // 10, : width // 3] = 8
    b[height // 2 : height // 2 + 4, :] = 200
    g[height // 2 : height // 2 + 4, :] = 180
    r[height // 2 : height // 2 + 4, :] = 160
    bgra = np.stack((b, g, r, a), axis=-1)
    return np.ascontiguousarray(bgra).tobytes()


def _draw_square(
    frame: bytes, width: int, height: int, x: int, y: int, size: int = 32
) -> bytes:
    """Return a copy of a BGRA frame with a small moving square drawn."""
    arr = np.frombuffer(frame, dtype=np.uint8).reshape(height, width, 4).copy()
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(width, x + size), min(height, y + size)
    arr[y0:y1, x0:x1] = (250, 240, 30, 255)
    return arr.tobytes()


def _large_change(width: int, height: int, seed: int) -> bytes:
    """Return a synthetic frame with a large-scale scene change."""
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, (height, width, 4), dtype=np.uint8)
    arr[..., 3] = 255
    return arr.tobytes()


class RoundTripTests(unittest.TestCase):
    def test_typed_views_are_measured_in_bytes(self):
        encoder = Encoder(1, 1)
        with self.assertRaises(ValueError):
            encoder.encode(memoryview(bytes(16)).cast("I"))
        packet = encoder.encode(memoryview(b"BGRA").cast("I"))
        self.assertEqual(Decoder(1, 1).decode(packet), b"BGRA")

        # A typed packet view also reports element count through len().
        self.assertEqual(Decoder(1, 1).decode(memoryview(packet).cast("H")), b"BGRA")
        with self.assertRaises(ValueError):
            Decoder(1, 1).decode(memoryview(packet)[::2])

    def test_key_diff_same_roundtrip_exact(self) -> None:
        width, height = 64, 48
        frames = []
        base = _frame_bytes(width, height, seed=1)
        frames.append(base)
        frames.append(base)  # SAME
        frames.append(_draw_square(base, width, height, 5, 7))  # DIFF
        frames.append(_draw_square(base, width, height, 20, 15))  # DIFF
        frames.append(_large_change(width, height, 9))  # DIFF
        frames.append(frames[-1])  # SAME

        encoder = Encoder(width, height)
        decoder = Decoder(width, height)
        encoded = [encoder.encode(frame) for frame in frames]
        decoded = [decoder.decode(payload) for payload in encoded]
        for original, restored in zip(frames, decoded):
            self.assertIs(type(restored), bytes)
            self.assertEqual(len(restored), width * height * 4)
            self.assertEqual(restored, original)

        # First frame KEY, identical frame SAME, only 13 header bytes.
        self.assertEqual(encoded[0][4], 0)
        self.assertEqual(encoded[1], encoded[1][:13])
        self.assertEqual(len(encoded[1]), 13)
        self.assertEqual(encoded[1][4], 2)

    def test_new_block_starts_with_independent_key(self) -> None:
        width, height = 32, 24
        frame_a = _frame_bytes(width, height, seed=2)
        frame_b = _frame_bytes(width, height, seed=3)
        enc1, enc2 = Encoder(width, height), Encoder(width, height)
        dec1, dec2 = Decoder(width, height), Decoder(width, height)
        p1 = enc1.encode(frame_a)
        p2 = enc2.encode(frame_b)
        self.assertEqual(p1[4], 0)
        self.assertEqual(p2[4], 0)
        self.assertEqual(dec1.decode(p1), frame_a)
        self.assertEqual(dec2.decode(p2), frame_b)

    def test_later_key_accepted_as_independent(self) -> None:
        width, height = 16, 8
        a = _frame_bytes(width, height, seed=4)
        b = _frame_bytes(width, height, seed=5)
        enc = Encoder(width, height)
        first = enc.encode(a)
        # A second independent encoder's KEY frame can be decoded mid-stream.
        other = Encoder(width, height)
        second_key = other.encode(b)
        dec = Decoder(width, height)
        self.assertEqual(dec.decode(first), a)
        self.assertEqual(dec.decode(second_key), b)
        # Previous reference is now b; next DIFF from b must work.
        c = _frame_bytes(width, height, seed=7)
        p = other.encode(c)
        self.assertEqual(p[4], 1)
        self.assertEqual(dec.decode(p), c)

    def test_bytearray_and_memoryview_inputs(self) -> None:
        width, height = 20, 12
        frame = _frame_bytes(width, height, seed=6)
        enc = Encoder(width, height)
        dec = Decoder(width, height)
        p1 = enc.encode(bytearray(frame))
        p2 = enc.encode(memoryview(_draw_square(frame, width, height, 2, 3)))
        self.assertEqual(dec.decode(p1), frame)
        self.assertEqual(dec.decode(p2), _draw_square(frame, width, height, 2, 3))

    def test_1x1_frame(self) -> None:
        enc, dec = Encoder(1, 1), Decoder(1, 1)
        pixels = bytes((1, 2, 3, 4))
        p = enc.encode(pixels)
        self.assertEqual(dec.decode(p), pixels)
        self.assertEqual(enc.encode(pixels)[4], 2)


class ValidationTests(unittest.TestCase):
    def test_invalid_dimensions_rejected(self) -> None:
        bad = [
            (0, 1),
            (1, 0),
            (-1, 1),
            (True, 1),
            (1, False),
            (1.0, 1),
            ("1", 1),
            (MAX_DIMENSION + 1, 1),
            (1, MAX_DIMENSION + 1),
            (MAX_DIMENSION, MAX_DIMENSION),
        ]
        for width, height in bad:
            with self.subTest(width=width, height=height):
                with self.assertRaises(ValueError):
                    Encoder(width, height)
                with self.assertRaises(ValueError):
                    Decoder(width, height)

    def test_max_pixels_exact_bound_ok(self) -> None:
        # 8192 x 4096 = MAX_PIXELS, constructor should not reject dimensions.
        self.assertEqual(8192 * 4096, MAX_PIXELS)
        enc = Encoder(8192, 4096)
        dec = Decoder(8192, 4096)
        self.assertEqual((enc.width, enc.height), (8192, 4096))
        self.assertEqual((dec.width, dec.height), (8192, 4096))

    def test_encode_wrong_length_preserves_state(self) -> None:
        width, height = 16, 16
        a = _frame_bytes(width, height, seed=10)
        b = _frame_bytes(width, height, seed=11)
        enc = Encoder(width, height)
        dec = Decoder(width, height)
        p1 = enc.encode(a)
        with self.assertRaises(ValueError):
            enc.encode(a[:-1])
        with self.assertRaises(ValueError):
            enc.encode(a + b"\x00")
        with self.assertRaises(ValueError):
            enc.encode("not bytes")  # type: ignore[arg-type]
        p2 = enc.encode(b)
        self.assertEqual(dec.decode(p1), a)
        self.assertEqual(dec.decode(p2), b)

    def test_missing_previous_frame_raises(self) -> None:
        width, height = 32, 32
        a = _frame_bytes(width, height, seed=12)
        b = _draw_square(a, width, height, 5, 5)
        enc = Encoder(width, height)
        enc.encode(a)
        diff_payload = enc.encode(b)
        same_payload = enc.encode(b)
        self.assertEqual(diff_payload[4], 1)
        for payload in (diff_payload, same_payload):
            dec = Decoder(width, height)
            with self.assertRaises(ValueError):
                dec.decode(payload)
            # Decoder remains usable for a proper first KEY frame.
            good = Encoder(width, height).encode(a)
            self.assertEqual(dec.decode(good), a)

    def test_corruption_variants_raise_value_error(self) -> None:
        width, height = 32, 24
        a = _frame_bytes(width, height, seed=13)
        b = _draw_square(a, width, height, 4, 6)
        enc = Encoder(width, height)
        p_key = enc.encode(a)
        p_diff = enc.encode(b)

        def flip_offset(data: bytes, index: int) -> bytes:
            arr = bytearray(data)
            arr[index] ^= 0x01
            return bytes(arr)

        cases = {
            "empty": b"",
            "short_header": p_key[:12],
            "bad_magic": b"XVGX" + p_key[4:],
            "corrupt_key_payload": flip_offset(p_key, len(p_key) - 1),
            "corrupt_diff_payload": flip_offset(p_diff, len(p_diff) - 1),
            "corrupt_crc": flip_offset(p_key, 11),
            "corrupt_kind": flip_offset(p_key, 4),
            "truncated_payload": p_key[:-1],
            "trailing_byte": p_key + b"\x00",
            "bad_length_field": flip_offset(p_key, 8),
            "not_bytes": None,
        }
        for name, bad in cases.items():
            with self.subTest(case=name):
                dec = Decoder(width, height)
                if name in ("not_bytes", "empty", "short_header", "bad_magic", "corrupt_crc", "corrupt_kind"):
                    with self.assertRaises(ValueError):
                        dec.decode(bad)  # type: ignore[arg-type]
                else:
                    # First make decoder state valid, then try corrupt DIFF/KEY.
                    dec.decode(p_key)
                    with self.assertRaises(ValueError):
                        dec.decode(bad)
                    # State must remain at key frame a after failed decode.
                    dec.decode(p_diff)
                    self.assertEqual(
                        dec.decode(p_key), a
                    )

    def test_same_with_nonempty_payload_rejected(self) -> None:
        width, height = 8, 8
        enc, dec = Encoder(width, height), Decoder(width, height)
        a = _frame_bytes(width, height, seed=14)
        dec.decode(enc.encode(a))
        # Forge an otherwise valid SAME frame carrying one payload byte.
        with self.assertRaises(ValueError):
            dec.decode(self._frame_with_payload(2, b"X"))

    def test_valid_checksum_does_not_allow_trailing_compressed_data(self):
        compressed = zstd.ZstdCompressor().compress(b"BGRA")
        for tail in (b"extra", compressed):
            with self.subTest(tail=tail), self.assertRaises(ValueError):
                Decoder(1, 1).decode(self._frame_with_payload(0, compressed + tail))

    def test_malformed_zstd_size_and_window_rejected(self) -> None:
        width, height = 4, 4
        raw_size = width * height * 4
        # Compressed frame declares content larger than expected dimensions.
        huge = zstd.ZstdCompressor(level=1).compress(b"\x00" * (raw_size * 1000))
        forged = self._frame_with_payload(0, huge)
        dec = Decoder(width, height)
        with self.assertRaises(ValueError):
            dec.decode(forged)
        # Corrupt zstd magic despite valid wire checksum.
        forged_bad_zstd = self._frame_with_payload(0, b"not a zstd frame")
        with self.assertRaises(ValueError):
            dec.decode(forged_bad_zstd)
        # Unknown content size with oversized output is bounded by max_output.
        payload = zstd.ZstdCompressor(
            level=1, write_content_size=False
        ).compress(b"\x00" * (raw_size + 100))
        with self.assertRaises(ValueError):
            dec.decode(self._frame_with_payload(0, payload))
        # Frame with huge window size is rejected before decompression.
        cctx = zstd.ZstdCompressor(
            level=1, compression_params=zstd.ZstdCompressionParameters.from_level(1, window_log=20)
        )
        obj = cctx.compressobj()
        big_window = obj.compress(b"\x00" * raw_size) + obj.flush()
        self.assertGreater(zstd.get_frame_parameters(big_window).window_size, raw_size)
        with self.assertRaises(ValueError):
            dec.decode(self._frame_with_payload(0, big_window))

    @staticmethod
    def _frame_with_payload(kind: int, payload: bytes) -> bytes:
        prefix = struct.pack(">4sBII", b"IVL1", kind, len(payload), 0)[:9]
        crc = zlib.crc32(payload, zlib.crc32(prefix)) & 0xFFFFFFFF
        return struct.pack(">4sBII", b"IVL1", kind, len(payload), crc) + payload

    def test_wrong_dimensions_decoder_rejects_key_typical(self) -> None:
        a = _frame_bytes(10, 10, seed=15)
        p = Encoder(10, 10).encode(a)
        dec = Decoder(20, 10)
        with self.assertRaises(ValueError):
            dec.decode(p)


class ThroughputTests(unittest.TestCase):
    """Synthetic 854x480 and 1920x1080 moving-square / large-change streams."""

    def _run_stream(
        self,
        label: str,
        width: int,
        height: int,
        frames: list[bytes],
        *,
        max_ratio: float | None = None,
    ) -> dict[str, float]:
        enc, dec = Encoder(width, height), Decoder(width, height)
        payloads: list[bytes] = []
        t0 = time.perf_counter()
        for frame in frames:
            payloads.append(enc.encode(frame))
        t1 = time.perf_counter()
        restored = [dec.decode(p) for p in payloads]
        t2 = time.perf_counter()
        for original, decoded in zip(frames, restored):
            self.assertEqual(decoded, original)
        encoded_bytes = sum(len(p) for p in payloads)
        raw_bytes = len(frames) * width * height * 4
        ratio = encoded_bytes / raw_bytes
        enc_mb_s = raw_bytes / (t1 - t0) / 1e6
        dec_mb_s = raw_bytes / (t2 - t1) / 1e6
        per_frame_kb = encoded_bytes / len(frames) / 1024
        print(
            f"\n[throughput] {label} {width}x{height} n={len(frames)} "
            f"ratio={ratio:.4f} avg={per_frame_kb:.1f}KB "
            f"enc={enc_mb_s:.1f}MB/s dec={dec_mb_s:.1f}MB/s "
            f"enc_s={t1-t0:.3f} dec_s={t2-t1:.3f}"
        )
        if max_ratio is not None:
            self.assertLess(ratio, max_ratio)
        prefix = f"lossless.{label}.{width}x{height}"
        self.rates = {f"{prefix}.encode_MBps": enc_mb_s, f"{prefix}.decode_MBps": dec_mb_s}
        return {"ratio": ratio, "enc_mb_s": enc_mb_s, "dec_mb_s": dec_mb_s}

    def _moving_frames(
        self, width: int, height: int, count: int, seed: int
    ) -> list[bytes]:
        base = _frame_bytes(width, height, seed=seed)
        size = max(24, min(width, height) // 24)
        frames = []
        for i in range(count):
            x = (i * 11) % max(1, width - size)
            y = (i * 7) % max(1, height - size)
            frames.append(_draw_square(base, width, height, x, y, size))
        return frames

    def _large_change_frames(
        self, width: int, height: int, count: int, seed: int
    ) -> list[bytes]:
        # Key frame is structured, later frames are mostly-fresh random scenes.
        frames = [_frame_bytes(width, height, seed=seed)]
        for i in range(1, count):
            frames.append(_large_change(width, height, seed + i))
        return frames

    def test_small_moving_square_854x480(self) -> None:
        frames = self._moving_frames(854, 480, 30, 100)
        self._run_stream("moving-square", 854, 480, frames, max_ratio=0.05)

    def test_large_change_854x480(self) -> None:
        frames = self._large_change_frames(854, 480, 15, 200)
        self._run_stream("large-change", 854, 480, frames)

    def test_small_moving_square_1920x1080(self) -> None:
        frames = self._moving_frames(1920, 1080, 20, 300)
        self._run_stream("moving-square", 1920, 1080, frames, max_ratio=0.05)

    def test_large_change_1920x1080(self) -> None:
        frames = self._large_change_frames(1920, 1080, 10, 400)
        self._run_stream("large-change", 1920, 1080, frames)


if __name__ == "__main__":
    unittest.main()
