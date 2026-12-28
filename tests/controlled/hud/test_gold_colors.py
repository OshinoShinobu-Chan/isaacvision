"""Regression checks for independent gold color proof."""

from __future__ import annotations

import unittest

import numpy as np

from isaacvision.controlled.hud.gold_colors import gold_matches

_PHASE = 105 / 256
_LUM = np.array((0.212671, 0.715160, 0.072169), dtype=np.float64)
_PI = 3.1415926535
_GRID = (np.arange(64, dtype=np.float64) + 0.5) / 64.0
_UV_SUM = _GRID[:, None] + _GRID[None, :]
_CUBIC = (
    (-6.52644, 3.05795, 0.172549),
    (-1.65228, 2.07291, 0.407843),
    (4.86766, -3.82087, 0.901961),
)

def _render(rgba, phase):
    """Independent reference rendering of the measured GPU gold branch."""
    source = np.frombuffer(rgba, np.uint8).reshape(32, 32, 4)
    face = source.astype(np.float64).repeat(2, 0).repeat(2, 1) / 255.0
    colour = face[:, :, :3]
    wave = np.sin(phase * 10.0 * _PI + _PI * _UV_SUM)
    shade = 1.0 - np.maximum(0.0, wave) ** 20 - wave / 4.0
    lift = ((colour @ _LUM) >= 0.007).astype(np.float64)
    mixed = np.clip(
        colour * np.stack((2.0 - shade, 1.8 - shade, 1.0 - shade), axis=-1)
        + lift[:, :, None] * (-0.2 * shade + 0.2)[:, :, None],
        0.0,
        1.0,
    )
    result = []
    for index, (a1, b1, xt) in enumerate(_CUBIC):
        x = mixed[:, :, index]
        first = a1 * x**3 + b1 * x
        second = np.where(x >= 1.0, 1.0, 0.0)
        result.append(np.clip(np.where(x < xt, first, second), 0.0, 1.0))
    return np.rint(np.stack(result, axis=-1) * 255.0).astype(np.uint8)

def _fixture(colour=(119, 71, 7)):
    texels = np.zeros((32, 32, 4), np.uint8)
    texels[:, :, :3] = colour
    texels[:, :, 3] = 255
    texels[:4, :4] = 0
    rgba = texels.tobytes()
    rgb = _render(rgba, _PHASE)
    rgb[:8, :8] = (255, 255, 255)
    return rgba, rgb

class _SyntheticTests(unittest.TestCase):
    """Validation, support, tolerance and discrimination boundaries."""

    @classmethod
    def setUpClass(cls):
        cls.rgba, cls.rgb = _fixture()
        cls.other_rgba, cls.other_rgb = _fixture((163, 115, 7))

    def test_valid_renderings_match_and_transparent_background_is_ignored(self):
        self.assertTrue(gold_matches(self.rgba, self.rgb, _PHASE))
        zero = _render(self.rgba, 0.0)
        zero[:8, :8] = (10, 20, 30)
        self.assertTrue(gold_matches(self.rgba, zero, 0.0))
        self.assertTrue(gold_matches(self.rgba, zero, 0))

    def test_invalid_rgba_rgb_and_phase_types_or_shapes_return_false(self):
        for bad in (bytearray(self.rgba), memoryview(self.rgba), self.rgba.decode("latin1"),
                    None, b"", self.rgba[:-1], self.rgba + b"\0"):
            with self.subTest(rgba=type(bad).__name__, size=len(bad) if hasattr(bad, "__len__") else None):
                self.assertFalse(gold_matches(bad, self.rgb, _PHASE))
        bad_arrays = (
            self.rgb.tobytes(), self.rgb.tolist(), None,
            self.rgb.astype(np.float32), self.rgb.astype(np.int16),
            self.rgb.astype(bool), self.rgb[::2, ::2], self.rgb[:, :, :2],
            np.concatenate((self.rgb, self.rgb), axis=2),
            np.zeros((64, 64, 4), np.uint8),
        )
        for bad in bad_arrays:
            with self.subTest(rgb=type(bad).__name__):
                self.assertFalse(gold_matches(self.rgba, bad, _PHASE))
        for bad in (True, False, "105/256", None, float("nan"), float("inf"),
                    -1 / 256, 1.0, 256 / 256, 0.1, 105, 2j, 10**500):
            with self.subTest(phase=bad):
                self.assertFalse(gold_matches(self.rgba, self.rgb, bad))

    def test_empty_support_and_non_premultiplied_inputs_are_rejected(self):
        for alpha in (0, 1, 128, 254):
            texels = np.zeros((32, 32, 4), np.uint8)
            texels[:, :, :3] = alpha // 2
            texels[:, :, 3] = alpha
            with self.subTest(alpha=alpha):
                self.assertFalse(gold_matches(
                    texels.tobytes(), self.rgb, _PHASE))
        texels = np.zeros((32, 32, 4), np.uint8)
        texels[8, 9] = (200, 20, 20, 128)
        self.assertFalse(gold_matches(texels.tobytes(), self.rgb, _PHASE))

    def test_single_opaque_texel_matches_but_rejects_channel_errors(self):
        texels = np.zeros((32, 32, 4), np.uint8)
        texels[17, 11] = (195, 155, 7, 255)
        rgba = texels.tobytes()
        rgb = _render(rgba, _PHASE)
        self.assertTrue(gold_matches(rgba, rgb, _PHASE))
        y, x = 35, 23
        for channel in range(3):
            for delta in (-2, 2):
                value = int(rgb[y, x, channel]) + delta
                if 0 <= value <= 255:
                    changed = rgb.copy()
                    changed[y, x, channel] = value
                    self.assertFalse(gold_matches(rgba, changed, _PHASE))

    def test_one_byte_quantization_tolerance_boundary(self):
        expected = _render(self.rgba, _PHASE)
        mask = np.frombuffer(self.rgba, np.uint8).reshape(32, 32, 4)[
            :, :, 3].repeat(2, 0).repeat(2, 1) == 255
        y, x = np.argwhere(mask)[0]
        value = int(expected[y, x, 1])
        self.assertGreater(value, 1)
        self.assertLess(value, 254)
        for delta in (-1, 1):
            changed = self.rgb.copy()
            changed[y, x, 1] = value + delta
            self.assertTrue(gold_matches(self.rgba, changed, _PHASE))
        for delta in (-2, 2):
            changed = self.rgb.copy()
            changed[y, x, 1] = value + delta
            self.assertFalse(gold_matches(self.rgba, changed, _PHASE))

    def test_wrong_phase_identity_and_obvious_tint_return_false(self):
        for phase in (104 / 256, 106 / 256, 0.0):
            with self.subTest(phase=phase):
                self.assertFalse(gold_matches(self.rgba, self.rgb, phase))
        self.assertTrue(gold_matches(
            self.other_rgba, self.other_rgb, _PHASE))
        self.assertFalse(gold_matches(self.other_rgba, self.rgb, _PHASE))
        self.assertFalse(gold_matches(self.rgba, self.other_rgb, _PHASE))
        shifted = self.rgb.copy()
        shifted[:, :, [0, 1]] = shifted[:, :, [1, 0]]
        self.assertFalse(gold_matches(self.rgba, shifted, _PHASE))
