"""Geometry and coordinate contracts.

All dataclasses are frozen and not runtime-validated; callers enforce
constraints before construction. Inter-module semantic geometry uses
``frame_norm`` only.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

__all__ = ["Box", "CoordinateSpace", "CropSpec", "Point"]


class CoordinateSpace(StrEnum):
    """Coordinate-space identifiers used by module contracts.

    Notes:
        * ``FRAME_PX`` is relative to the full frame, origin top-left,
          continuous in ``[0, width] x [0, height]``; internal image operations.
        * ``FRAME_NORM`` normalizes ``FRAME_PX`` to ``[0, 1]`` for all final
          protocol and inter-module semantic geometry.
        * ``CROP_NORM`` is relative to the exact crop canvas (including
          padding) in ``[0, 1]``; adapters convert it to ``FRAME_NORM``.

    Attributes:
        FRAME_PX (str): Full-frame pixel space for program-side image operations.
        FRAME_NORM (str): Full-frame normalized space for final/semantic geometry.
        CROP_NORM (str): Crop-local normalized space for cropped recognizers.
    """

    FRAME_PX = "frame_px"
    FRAME_NORM = "frame_norm"
    CROP_NORM = "crop_norm"


@dataclass(frozen=True, slots=True)
class Box:
    """Normalized axis-aligned visible bounding box in ``frame_norm`` space.

    Notes:
        * Requires finite values with ``0 <= x_min < x_max <= 1`` and
          ``0 <= y_min < y_max <= 1``; unavailable geometry is ``None`` at the
          owning field, not a partially populated ``Box``.

    Attributes:
        x_min (float): Normalized left edge.
        y_min (float): Normalized top edge.
        x_max (float): Normalized right edge.
        y_max (float): Normalized bottom edge.
    """

    x_min: float
    y_min: float
    x_max: float
    y_max: float


@dataclass(frozen=True, slots=True)
class Point:
    """Normalized point coordinate in ``frame_norm`` space.

    Notes:
        * Requires finite values in ``[0, 1]`` on both axes; unavailable
          geometry is ``None`` at the owning field.

    Attributes:
        x (float): Normalized x coordinate; origin at left edge.
        y (float): Normalized y coordinate; origin at top edge.
    """

    x: float
    y: float


@dataclass(frozen=True, slots=True)
class CropSpec:
    """Crop description attached to a task route.

    Notes:
        * ``padding`` is full-frame normalized (left, top, right, bottom),
          non-negative; padded bounds may extend outside the frame.
        * The crop adapter computes the actual crop canvas and affine
          transform; ``mask_ref`` is an internal handle, never final output.

    Attributes:
        source_box (Box): Full-frame normalized source region to crop.
        padding (tuple[float, float, float, float]): Non-negative normalized
            padding in ``(left, top, right, bottom)`` order; defaults to zeros.
        mask_ref (str | None): Internal adapter mask handle; ``None`` no mask.
    """

    source_box: Box
    padding: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    mask_ref: str | None = None
