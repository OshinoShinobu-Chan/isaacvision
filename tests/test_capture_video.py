"""Tests for the optional HEVC NVENC capture codec.

The suite skips cleanly when PyAV/numpy or an NVENC-capable GPU is missing.
On a machine with NVENC it exercises real hardware encoding, software HEVC
decoding, odd/tiny dimensions, multi-frame order, independent blocks, error
handling, and 854x480 / 3441x1358 throughput.
"""

from __future__ import annotations

import gc
from fractions import Fraction
from importlib.util import find_spec
import time
import unittest

from isaacvision.capture.video import Decoder, Encoder


def _numpy():
    import numpy as np

    return np


def _require_nvenc():
    """Probe FFmpeg independently. Never interpret a product error as a skip."""
    for package in ("av", "numpy"):
        if find_spec(package) is None:
            raise unittest.SkipTest(f"Missing dependency: {package}")
    import av

    if "hevc_nvenc" not in av.codecs_available:
        raise unittest.SkipTest("FFmpeg lacks hevc_nvenc")
    ctx = av.CodecContext.create("hevc_nvenc", "w")
    ctx.width, ctx.height = 256, 128
    ctx.pix_fmt = "bgra"
    ctx.time_base = Fraction(1, 30)
    try:
        with av.logging.Capture() as logs:
            ctx.open()
    except av.FFmpegError as exc:
        message = " ".join([str(exc), *(line for _, _, line in logs)]).lower()
        if any(reason in message for reason in (
            "no nvenc capable devices", "no capable devices found", "cannot load nvcuda",
            "cannot load nvencodeapi", "cannot load libcuda", "cannot load libnvidia-encode",
            "cuda_error_no_device", "driver does not support the required nvenc",
        )):
            raise unittest.SkipTest(message) from exc
        raise
    finally:
        del ctx
        gc.collect()


def _solid(width: int, height: int, bgr: tuple[int, int, int]):
    np = _numpy()
    arr = np.empty((height, width, 4), dtype=np.uint8)
    arr[..., 0] = bgr[0]
    arr[..., 1] = bgr[1]
    arr[..., 2] = bgr[2]
    arr[..., 3] = 255
    return arr


def _gradient(width: int, height: int):
    np = _numpy()
    yy, xx = np.mgrid[0:height, 0:width]
    arr = np.empty((height, width, 4), dtype=np.uint8)
    arr[..., 0] = ((xx * 255) // max(width - 1, 1)).astype(np.uint8)
    arr[..., 1] = ((yy * 255) // max(height - 1, 1)).astype(np.uint8)
    arr[..., 2] = (((xx + yy) * 127) // max(width + height - 2, 1)).astype(
        np.uint8
    )
    arr[..., 3] = 255
    return arr


def _psnr_bgr(src, dst) -> float:
    np = _numpy()
    diff = src[..., :3].astype(np.float64) - dst[..., :3].astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10((255.0 * 255.0) / mse))


def _annexb_nal_types(payload: bytes) -> list[int]:
    types = []
    pos = 0
    while True:
        index = payload.find(b"\x00\x00\x01", pos)
        if index < 0:
            break
        types.append((payload[index + 3] >> 1) & 0x3F)
        pos = index + 4
    return types


def _mean_bgr(decoded: bytes, width: int, height: int, box=None):
    np = _numpy()
    arr = np.frombuffer(decoded, dtype=np.uint8).reshape(height, width, 4)
    if box is not None:
        x0, y0, x1, y1 = box
        arr = arr[y0:y1, x0:x1]
    return arr[..., :3].mean(axis=(0, 1))


class VideoValidationTests(unittest.TestCase):
    def test_invalid_dimensions_and_bitrate_before_opening_hardware(self):
        for bad in ((0, 10), (10, 0), (-1, 10), (10.0, 10), (True, 10), (8193, 10), (8192, 8192)):
            for codec in (Encoder, Decoder):
                with self.subTest(size=bad, codec=codec), self.assertRaises(ValueError):
                    codec(*bad)
        for bitrate in (0, -1, True, 1.5, "18000000"):
            with self.subTest(bitrate=bitrate), self.assertRaises(ValueError):
                Encoder(320, 240, bitrate=bitrate)

    @unittest.skipUnless(find_spec("av") and find_spec("numpy"), "PyAV and numpy required")
    def test_software_decoder_rejects_invalid_packets(self):
        for bad in ("", b"", "abc", None, 123, b"not annexb", b"\x00\x00\x01\x02\x01garbage"):
            with self.subTest(payload=bad), self.assertRaises(ValueError):
                Decoder(320, 240).decode(bad)


class VideoCodecTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _require_nvenc()

    def test_roundtrip_854x480_orientation_and_quality(self):
        width, height = 854, 480
        src = _solid(width, height, (0, 0, 0))
        # Four distinct quadrants make flips and BGR/RGB swaps obvious.
        src[: height // 2, : width // 2] = (220, 30, 30, 255)   # blue
        src[: height // 2, width // 2 :] = (30, 220, 30, 255)   # green
        src[height // 2 :, : width // 2] = (30, 30, 220, 255)   # red
        src[height // 2 :, width // 2 :] = (220, 220, 220, 255)

        encoder = Encoder(width, height)
        decoder = Decoder(width, height)
        payload = encoder.encode(src.tobytes())

        self.assertIsInstance(payload, bytes)
        self.assertTrue(
            payload.startswith(b"\x00\x00\x01")
            or payload.startswith(b"\x00\x00\x00\x01")
        )
        nal_types = _annexb_nal_types(payload)
        self.assertTrue({32, 33, 34}.issubset(nal_types), nal_types)
        self.assertTrue({19, 20}.intersection(nal_types), nal_types)

        out = decoder.decode(payload)
        self.assertEqual(len(out), width * height * 4)
        dst = _numpy().frombuffer(out, dtype=_numpy().uint8).reshape(
            height, width, 4
        )
        self.assertGreater(_psnr_bgr(src, dst), 25.0)
        # Alpha is discarded by YUV 4:2:0 NVENC encoding.
        self.assertTrue((dst[..., 3] == 255).all())

        top_left = _mean_bgr(out, width, height, (20, 20, 200, 150))
        top_right = _mean_bgr(out, width, height, (width - 200, 20, width - 20, 150))
        bottom_left = _mean_bgr(out, width, height, (20, height - 150, 200, height - 20))
        bottom_right = _mean_bgr(
            out, width, height, (width - 200, height - 150, width - 20, height - 20)
        )
        self.assertGreater(top_left[0], 160)
        self.assertLess(top_left[2], 90)
        self.assertGreater(top_right[1], 160)
        self.assertGreater(bottom_left[2], 160)
        self.assertGreater(bottom_right.min(), 160)

    def test_odd_and_tiny_dimensions_are_padded_then_cropped(self):
        cases = [(641, 361), (345, 241), (85, 49), (130, 34), (131, 35)]
        for width, height in cases:
            with self.subTest(width=width, height=height):
                src = _gradient(width, height)
                encoder = Encoder(width, height)
                decoder = Decoder(width, height)
                payload = encoder.encode(src.tobytes())
                out = decoder.decode(payload)
                self.assertEqual(len(out), width * height * 4)
                dst = _numpy().frombuffer(out, dtype=_numpy().uint8).reshape(
                    height, width, 4
                )
                self.assertGreater(_psnr_bgr(src, dst), 20.0)

    def test_multiframe_order_and_persistent_encoder(self):
        width, height = 854, 480
        encoder = Encoder(width, height)
        decoder = Decoder(width, height)
        np = _numpy()
        square = 80
        positions = [(20 + i * 130, 120) for i in range(6)]
        payloads = []
        sources = []

        for index, (x, y) in enumerate(positions):
            arr = _solid(width, height, (20, 30, 40))
            arr[y : y + square, x : x + square] = (240, 240, 240, 255)
            payload = encoder.encode(arr.tobytes())
            self.assertIsInstance(payload, bytes)
            nal_types = _annexb_nal_types(payload)
            if index == 0:
                self.assertTrue({32, 33, 34}.issubset(nal_types), nal_types)
            else:
                # Later frames reuse the persistent encoder as inter frames.
                self.assertFalse({32, 33, 34}.issubset(nal_types), nal_types)
            payloads.append(payload)
            sources.append(arr)

        for index, ((x, y), payload, src) in enumerate(
            zip(positions, payloads, sources)
        ):
            out = decoder.decode(payload)
            self.assertEqual(len(out), width * height * 4)
            dst = np.frombuffer(out, dtype=np.uint8).reshape(height, width, 4)
            self.assertGreater(_psnr_bgr(src, dst), 22.0)
            own = _mean_bgr(
                out,
                width,
                height,
                (x + 25, y + 25, x + square - 25, y + square - 25),
            )
            self.assertGreater(own.mean(), 180.0, f"frame {index} lost its square")
            for other_index, (ox, oy) in enumerate(positions):
                if other_index == index:
                    continue
                other = _mean_bgr(
                    out,
                    width,
                    height,
                    (ox + 25, oy + 25, ox + square - 25, oy + square - 25),
                )
                self.assertLess(
                    other.mean(),
                    100.0,
                    f"frame {index} has a square at position {other_index}",
                )

    def test_restart_makes_independent_decodable_blocks(self):
        width, height = 640, 360
        encoder = Encoder(width, height)

        a0 = _solid(width, height, (30, 70, 170))
        a1 = _solid(width, height, (70, 130, 220))
        b0 = _solid(width, height, (180, 60, 40))
        b1 = _solid(width, height, (220, 120, 80))

        payload_a0 = encoder.encode(a0.tobytes())
        payload_a1 = encoder.encode(a1.tobytes())
        encoder.restart()
        payload_b0 = encoder.encode(b0.tobytes())
        payload_b1 = encoder.encode(b1.tobytes())

        for payload in (payload_a0, payload_b0):
            nal_types = _annexb_nal_types(payload)
            self.assertTrue({32, 33, 34}.issubset(nal_types), nal_types)
            self.assertTrue({19, 20}.intersection(nal_types), nal_types)
        for payload in (payload_a1, payload_b1):
            self.assertFalse({32, 33, 34}.issubset(_annexb_nal_types(payload)))

        expected = [
            (payload_a0, a0, (30, 70, 170)),
            (payload_a1, a1, (70, 130, 220)),
            (payload_b0, b0, (180, 60, 40)),
            (payload_b1, b1, (220, 120, 80)),
        ]

        # One decoder can continue across a block boundary (the new keyframe
        # resets it) and must preserve order/colors.
        decoder = Decoder(width, height)
        for payload, src, bgr in expected:
            out = decoder.decode(payload)
            dst = _numpy().frombuffer(out, dtype=_numpy().uint8).reshape(
                height, width, 4
            )
            self.assertGreater(_psnr_bgr(src, dst), 25.0)
            mean = _mean_bgr(out, width, height)
            for actual, wanted in zip(mean, bgr):
                self.assertLess(abs(float(actual) - wanted), 20.0)

        # A fresh decoder can start directly on the second block's keyframe.
        fresh_b = Decoder(width, height)
        out_b0 = fresh_b.decode(payload_b0)
        out_b1 = fresh_b.decode(payload_b1)
        self.assertLess(
            abs(float(_mean_bgr(out_b0, width, height)[2]) - 40.0), 20.0
        )
        self.assertLess(
            abs(float(_mean_bgr(out_b1, width, height)[2]) - 80.0), 20.0
        )

        # Fresh decoders can also start on the first block's keyframe.
        fresh_a = Decoder(width, height)
        fresh_a.decode(payload_a0)
        out_a1 = fresh_a.decode(payload_a1)
        self.assertLess(
            abs(float(_mean_bgr(out_a1, width, height)[2]) - 220.0), 20.0
        )

        # Inter frames cannot start a block.
        with self.assertRaises(ValueError):
            Decoder(width, height).decode(payload_a1)
        with self.assertRaises(ValueError):
            Decoder(width, height).decode(payload_b1)

    def test_failure_requires_a_new_keyframe(self):
        encoder = Encoder(256, 128)
        key = encoder.encode(bytes(256 * 128 * 4))
        inter = encoder.encode(bytes([255]) * (256 * 128 * 4))
        decoder = Decoder(256, 128)
        for bad in (b"bad", b"", None):
            decoder.decode(key)
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    decoder.decode(bad)
                with self.assertRaises(ValueError):
                    decoder.decode(inter)
        self.assertEqual(len(decoder.decode(key)), 256 * 128 * 4)

    def test_validation_and_error_handling(self):
        width, height = 320, 240
        encoder = Encoder(width, height)
        valid = _solid(width, height, (40, 80, 120)).tobytes()
        raw_size = width * height * 4

        for bad_pixels in (
            b"",
            bytes(raw_size - 1),
            bytes(raw_size + 1),
            "not bytes",
            None,
            123,
        ):
            with self.subTest(bad_pixels=type(bad_pixels).__name__):
                with self.assertRaises(ValueError):
                    encoder.encode(bad_pixels)
        # Invalid calls did not consume the frame; encoder still works.
        key_payload = encoder.encode(valid)
        self.assertGreater(len(key_payload), 0)

        # A valid keyframe followed by malformed Annex B data must raise.
        corrupt_decoder = Decoder(width, height)
        corrupt_decoder.decode(key_payload)
        with self.assertRaises(ValueError):
            corrupt_decoder.decode(b"\x00\x00\x01\x02\x01garbage")

        # A keyframe from different dimensions cannot be decoded into this one.
        wrong_size_decoder = Decoder(width + 100, height)
        with self.assertRaises(ValueError):
            wrong_size_decoder.decode(key_payload)


class VideoThroughputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _require_nvenc()

    def test_throughput_854x480_and_3441x1358(self):
        self.rates = {}
        for width, height, frames in ((854, 480, 60), (3441, 1358, 20)):
            with self.subTest(width=width, height=height):
                np = _numpy()
                encoder = Encoder(width, height)
                decoder = Decoder(width, height)
                arr = _gradient(width, height)
                raw = bytearray(arr.tobytes())
                view = np.frombuffer(raw, dtype=np.uint8).reshape(
                    height, width, 4
                )
                payloads = []

                start = time.perf_counter()
                for index in range(frames):
                    x0 = (index * 37) % max(width - 80, 1)
                    y0 = (index * 23) % max(height - 80, 1)
                    view[y0 : y0 + 80, x0 : x0 + 80, :3] = 240
                    payloads.append(encoder.encode(raw))
                encode_elapsed = time.perf_counter() - start

                start = time.perf_counter()
                for payload in payloads:
                    out = decoder.decode(payload)
                    self.assertEqual(len(out), width * height * 4)
                decode_elapsed = time.perf_counter() - start

                self.assertEqual(len(payloads), frames)
                encode_fps = frames / encode_elapsed
                decode_fps = frames / decode_elapsed
                average_payload = sum(len(p) for p in payloads) // frames
                print(
                    f"\n[throughput] {width}x{height}: "
                    f"encode {encode_fps:.1f} fps "
                    f"({encode_elapsed * 1000 / frames:.2f} ms/frame), "
                    f"decode {decode_fps:.1f} fps "
                    f"({decode_elapsed * 1000 / frames:.2f} ms/frame), "
                    f"avg payload {average_payload} B"
                )
                self.rates[f"hevc.{width}x{height}.encode_fps"] = encode_fps
                self.rates[f"hevc.{width}x{height}.decode_fps"] = decode_fps


if __name__ == "__main__":
    unittest.main()
