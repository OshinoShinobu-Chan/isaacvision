"""Independent, non-semantic golden trinket color proof.

This module compares every fully opaque texel of a 32x32 premultiplied RGBA8
icon upload with a 64x64 final foreground observed from the pinned
``shaders/coloroffset_gold.fs`` program at a measured discrete glint phase.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["gold_matches"]

_PI = 3.1415926535
_LUM = np.array((0.212671, 0.715160, 0.072169), dtype=np.float64)
_RGBA_SIZE = 32 * 32 * 4
_RGB_SHAPE = (64, 64, 3)
_GRID = (np.arange(64, dtype=np.float64) + 0.5) / 64.0
_UV_SUM = _GRID[:, None] + _GRID[None, :]
_CUBIC = (
    (-6.52644, 3.05795, 1.36096, -0.320444, 0.172549),
    (-1.65228, 2.07291, 1.138, 0.0512927, 0.407843),
    (4.86766, -3.82087, -44.7824, 9.35043, 0.901961),
)


def _phase(phase):
    if isinstance(phase, (bool, np.bool_)):
        return None
    if not isinstance(phase, (int, float, np.integer, np.floating)) or not 0 <= phase < 1:
        return None
    value = float(phase)
    if not math.isfinite(value):
        return None
    scaled = value * 256.0
    if not 0.0 <= scaled <= 255.0 or not scaled.is_integer():
        return None
    return int(scaled) / 256.0


def _cubic(x, coefficients):
    a1, b1, _a2, _b2, xt = coefficients
    first = a1 * x**3 + b1 * x
    # The shader's other branch calls pow(x - 1.0, 3.0) with a negative base
    # for x < 1.0.  That is undefined in GLSL; the pinned measured GPU turned
    # the NaN into zero through clamp, while x == 1.0 still evaluates to one.
    second = np.where(x >= 1.0, 1.0, 0.0)
    return np.clip(np.where(x < xt, first, second), 0.0, 1.0)


def gold_matches(rgba: bytes, rgb: np.ndarray, phase: float) -> bool:
    """Check opaque golden-shader colors without inferring identity or state.

    Args:
        rgba: The exact 32x32 premultiplied RGBA8 upload bytes (4096 bytes).
        rgb: A 64x64x3 ``numpy.uint8`` final foreground in 2x nearest-neighbour
            layout with no overlaid pixels.
        phase: Measured vertex ``ColorizeIn.a``, exactly ``k / 256`` for an
            integer ``0 <= k <= 255``.

    Returns:
        ``True`` only when at least one fully opaque texel exists and every
        channel of every 2x foreground pixel inside opaque support is within
        one RGB8 byte of the pinned gold shader result.  Malformed inputs,
        an empty opaque support or unsupported parameters return ``False``.

    Notes:
        The caller must already have verified the single-width 32x32 texture,
        no overlays, white ``Color``, and zero ``ColorOffsetIn``,
        ``PixelationAmount`` and ``ClipPlane``.  This is a conservative color
        predicate only: it never establishes the trinket identity, golden
        state, slot visibility or any training label.
    """
    if type(rgba) is not bytes or len(rgba) != _RGBA_SIZE:
        return False
    if (type(rgb) is not np.ndarray or rgb.dtype != np.uint8
            or rgb.shape != _RGB_SHAPE):
        return False
    glint = _phase(phase)
    if glint is None:
        return False

    texels = np.frombuffer(rgba, dtype=np.uint8).reshape(32, 32, 4)
    if np.any(texels[:, :, :3] > texels[:, :, 3:4]):
        return False
    opaque = texels[:, :, 3] == 255
    if not opaque.any():
        return False

    source = texels.astype(np.float64) / 255.0
    face = source.repeat(2, 0).repeat(2, 1)
    colour = face[:, :, :3]
    wave = np.sin(glint * 10.0 * _PI + _PI * _UV_SUM)
    shade = 1.0 - np.maximum(0.0, wave) ** 20 - wave / 4.0
    luma = colour @ _LUM
    lift = (luma >= 0.007).astype(np.float64)
    mixed = np.clip(
        colour * np.stack((2.0 - shade, 1.8 - shade, 1.0 - shade), axis=-1)
        + lift[:, :, None] * (-0.2 * shade + 0.2)[:, :, None],
        0.0,
        1.0,
    )
    channels = [
        _cubic(mixed[:, :, index], coefficients)
        for index, coefficients in enumerate(_CUBIC)
    ]
    expected = np.rint(np.stack(channels, axis=-1) * 255.0).astype(np.int16)
    actual = rgb.astype(np.int16)
    support = opaque.repeat(2, 0).repeat(2, 1)
    return bool(np.all(np.abs(actual - expected)[support] <= 1))
