"""Geometry and coordinate contracts for the IsaacVision frontend."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

__all__ = ["Box", "CoordinateSpace", "CropSpec", "Point"]


class CoordinateSpace(StrEnum):
    """Coordinate-space identifiers used by module contracts.

    Coordinate spaces make the reference frame of geometric values explicit.
    Values passed between modules as semantic geometry must use
    ``FRAME_NORM``; the other spaces are restricted to the program-side image
    pipeline or a cropped recognizer's local adapter contract.

    Notes:
        * ``FRAME_PX`` is relative to the original complete input frame, with
          origin at the top-left and continuous coordinates in
          ``[0, width] x [0, height]``. It is only for internal crop, resize,
          and masking operations.
        * ``FRAME_NORM`` is ``FRAME_PX`` normalized by width and height to
          ``[0, 1]``. All final protocol coordinates and all inter-module
          semantic geometry use this space.
        * ``CROP_NORM`` is relative to the exact input crop canvas (including
          any adapter padding) in ``[0, 1]``. It is only used inside a cropped
          recognizer's local contract and must be converted to ``FRAME_NORM``
          by the adapter.

    Attributes:
        FRAME_PX (str): Original full-frame pixel coordinate space used only by
            program-side image operations.
        FRAME_NORM (str): Full-frame normalized coordinate space used by the
            final protocol and inter-module semantic geometry.
        CROP_NORM (str): Crop-local normalized coordinate space used only by
            cropped recognizer adapters.
    """

    FRAME_PX = "frame_px"
    FRAME_NORM = "frame_norm"
    CROP_NORM = "crop_norm"


@dataclass(frozen=True, slots=True)
class Box:
    """Normalized axis-aligned visible bounding box in ``frame_norm`` space.

    A ``Box`` describes the visible extent of an object or region relative to
    the complete input frame. Instances are immutable and can be shared
    read-only across concurrent tasks.

    Notes:
        * Valid values require finite numbers with
          ``0 <= x_min < x_max <= 1`` and ``0 <= y_min < y_max <= 1``.
        * Zero-area, reversed, non-finite, or partially missing boxes are not
          valid geometry; unavailable geometry is represented by ``None`` at
          the owning field, not by a partially populated ``Box``.
        * This contract class does not perform runtime validation at
          construction; callers are responsible for enforcing these constraints
          before creating an instance.

    Attributes:
        x_min (float): Normalized left edge of the visible bounding box.
        y_min (float): Normalized top edge of the visible bounding box.
        x_max (float): Normalized right edge of the visible bounding box.
        y_max (float): Normalized bottom edge of the visible bounding box.
    """

    x_min: float
    y_min: float
    x_max: float
    y_max: float


@dataclass(frozen=True, slots=True)
class Point:
    """Normalized point coordinate in ``frame_norm`` space.

    A ``Point`` represents a single location relative to the complete input
    frame. Instances are immutable and can be shared read-only across
    concurrent tasks.

    Notes:
        * Valid values require finite numbers with ``0 <= x <= 1`` and
          ``0 <= y <= 1``.
        * Unavailable point geometry is represented by ``None`` at the owning
          field rather than by a partially populated ``Point``.
        * This contract class does not perform runtime validation at
          construction; callers are responsible for enforcing these constraints
          before creating an instance.

    Attributes:
        x (float): Normalized x coordinate (origin at the left edge).
        y (float): Normalized y coordinate (origin at the top edge).
    """

    x: float
    y: float


@dataclass(frozen=True, slots=True)
class CropSpec:
    """Crop description attached to a task route.

    A ``CropSpec`` defines the source region selected for a cropped recognizer
    and optional adapter-side padding and mask references. Instances are
    immutable and can be shared read-only across concurrent tasks.

    Notes:
        * ``padding`` uses full-frame normalized units in
          ``(left, top, right, bottom)`` order; each value is non-negative, and
          padded bounds may extend outside the frame.
        * The crop adapter is responsible for computing the actual crop canvas
          and the linear crop-to-frame transform, including any resizing or
          padding fill.
        * ``mask_ref`` is an optional internal handle and must not be emitted
          in final output.
        * This contract class does not perform runtime validation at
          construction; callers are responsible for enforcing these constraints
          before creating an instance.

    Attributes:
        source_box (Box): Full-frame normalized source region to crop.
        padding (tuple[float, float, float, float]): Non-negative normalized
            padding in ``(left, top, right, bottom)`` order. Defaults to no
            padding.
        mask_ref (str | None): Optional internal handle/reference for a mask
            applied by the crop adapter. ``None`` means no crop-specific mask.
    """

    source_box: Box
    padding: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    mask_ref: str | None = None
