"""Locate the calibrated red enemy projectile from a single native frame."""

import numpy as np

from .pixels import _FLOOR_LEFT, _FLOOR_TOP, _components

_DIAMETER = 12


def _clear_orb(
    outline: np.ndarray,
    pigment: np.ndarray,
    sheen: np.ndarray,
    brightness: np.ndarray,
    background: np.ndarray,
) -> bool:
    # An intact outline must be round and balanced, with a closed interior.
    if not (np.array_equal(outline, outline[::-1]) and np.array_equal(outline, outline[:, ::-1])):
        return False
    from_left = np.maximum.accumulate(outline, axis=1)
    from_right = np.maximum.accumulate(outline[:, ::-1], axis=1)[:, ::-1]
    silhouette = from_left & from_right
    inside = silhouette & ~outline
    padded = np.pad(silhouette, 1)
    enclosed = padded[:-2, 1:-1] & padded[2:, 1:-1]
    if (
        not 40 <= inside.sum() <= 48
        or outline[0].sum() > 4
        or not enclosed[inside].all()
        or not (pigment | sheen)[inside].all()
        or not background[~padded].all()
    ):
        return False

    # The three observed brightness phases retain a darker red edge, a
    # brighter red fill and a nearly neutral glint, even when none are white.
    glints = sheen & inside
    half = _DIAMETER // 2
    if not 4 <= glints.sum() <= 8 or glints[:half, :half].sum() < 3:
        return False
    reds = brightness[pigment & inside]
    bright_fill = reds >= reds.min() + 20
    return bool(12 <= bright_fill.sum() <= 25 and brightness[glints].min() >= reds.max() - 3)


def incoming(floor: np.ndarray) -> tuple[int, int] | None:
    """Return the visible projectile center in logical (x, y) pixels.

    Scans the already validated native playable-floor crop.
    Requires a unique, unobscured red projectile sprite with clear floor
    around it. No usable evidence or ambiguous evidence yields ``None``.
    The result describes the visible sprite center, independent of any shadow;
    it does not establish the projectile's direction or future movement.
    """
    red, green, blue = floor.transpose(2, 0, 1)
    pigment = (red >= 54) & (green >= 3) & (green * 6 <= red) & (blue * 4 <= red)
    pigment &= (blue >= green + 2) & (blue <= green + 15)
    if not pigment.any():
        return None
    rim = (red >= 2) & (red <= 14) & (green <= 2) & (blue <= 2)
    sheen = (red >= 85) & (abs(red - green) <= 3) & (abs(green - blue) <= 3)
    background = (red >= 29) & (red <= 153) & (red >= green + 9) & (green >= blue - 2)

    for points in _components(rim, 52, 52):
        top, left = points.min(axis=0).tolist()
        bottom, right = points.max(axis=0).tolist()
        if (bottom - top + 1, right - left + 1) != (_DIAMETER, _DIAMETER):
            continue
        if not (
            0 < top and bottom < floor.shape[0] - 1 and 0 < left and right < floor.shape[1] - 1
        ):
            continue
        patch = np.s_[top : bottom + 1, left : right + 1]
        collar = background[top - 1 : bottom + 2, left - 1 : right + 2]
        if not _clear_orb(rim[patch], pigment[patch], sheen[patch], red[patch], collar):
            continue

        # A second concentration of the same pigment makes the observation
        # ambiguous even if its outline is clipped or partially covered.
        # Thin traces such as a HUD edge are not another projectile.
        pigment[patch] = False
        if any(
            (np.ptp(other, axis=0) >= 2).all() for other in _components(pigment, 6, pigment.size)
        ):
            return None
        return left + _FLOOR_LEFT + _DIAMETER // 2, top + _FLOOR_TOP + _DIAMETER // 2
    return None
