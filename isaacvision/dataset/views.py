"""Deterministic dataset geometry; pixel geometry alone never certifies a task."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import TypeAlias

import numpy as np

from isaacvision.capture.lossless import MAX_DIMENSION, MAX_PIXELS
from isaacvision.contracts.geometry import Box, CropSpec
from isaacvision.contracts.world import WorldLabel

from . import hud_layout

VIEW_PROFILE = "iv480-area-v1"
FRAME_WIDTH = 854
FRAME_HEIGHT = 480
HUD_LAYOUT_VERSION = hud_layout.LAYOUT_VERSION
# The persisted physical-slot namespace is independent of the layout file format.
HUD_SUBJECT_VERSION = "480p-v1"
HUD_CROP_VERSION = "hud-anchors-v1"
PixelBox: TypeAlias = tuple[int, int, int, int]

_CREEP_KINDS = ("red", "green", "yellow", "white", "black", "brown", "blue", "static", None)
HUD_PARENT_TASKS = MappingProxyType({
    "health": "TG-2A-HEALTH",
    "active_items_top_left": "TG-2B-ACTIVE",
    "pocket": "TG-2C-POCKET",
    "held_trinkets": "TG-2D-TRINKET",
    "resources": "TG-2E-RESOURCES",
    "passive_items": "TG-2E-RESOURCES",
    "poop_spell_slots": "TG-2E-RESOURCES",
    "boss_health_bar": "TG-2F-BOSS-BAR",
})

HUD_LOCAL_ROUTES = hud_layout.LOCAL_ROUTES

LOCAL_WORLD_HEADS = MappingProxyType({
    "pickup": "icons", "pedestal_item": "icons",
    "player": "units", "familiar": "units", "enemy": "units", "boss": "units",
    "boss_part": "units", "neutral": "units",
    "obstacle": "objects", "mechanism": "objects", "prop": "objects",
    "interactable": "objects", "chest": "objects",
    "projectile": "effects", "beam_or_melee": "effects", "bomb": "effects",
    "area_effect": "effects", "environmental_effect": "effects", "indicator": "effects",
})


def _dimensions(width: int, height: int) -> None:
    if (type(width) is not int or type(height) is not int
            or not 1 <= width <= MAX_DIMENSION or not 1 <= height <= MAX_DIMENSION
            or width * height > MAX_PIXELS):
        raise ValueError("invalid frame dimensions")


def _pixels(data: bytes, width: int, height: int, channels: int) -> np.ndarray:
    _dimensions(width, height)
    if type(data) is not bytes or len(data) != width * height * channels:
        raise ValueError(f"expected tightly packed {channels}-channel bytes for {width}×{height}")
    return np.frombuffer(data, dtype=np.uint8).reshape(height, width, channels)


def validate_pixel_box(box: PixelBox, width: int = FRAME_WIDTH, height: int = FRAME_HEIGHT) -> PixelBox:
    """Return a validated nonempty half-open pixel rectangle on the given grid."""
    _dimensions(width, height)
    if type(box) is not tuple or len(box) != 4 or any(type(edge) is not int for edge in box):
        raise ValueError("expected an integer (left, top, right, bottom) pixel box")
    left, top, right, bottom = box
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("pixel box is empty or outside the frame")
    return box


def frame_norm_box(box: PixelBox, width: int, height: int) -> Box:
    """Bind a pixel box to normalized coordinates of the complete frame."""
    left, top, right, bottom = validate_pixel_box(box, width, height)
    return Box(left / width, top / height, right / width, bottom / height)


def _top_rgb(bgra: bytes, width: int, height: int) -> np.ndarray:
    return _pixels(bgra, width, height, 4)[::-1, :, 2::-1]


def _area_axis(values: np.ndarray, edges: np.ndarray, units: int, axis: int) -> np.ndarray:
    """Integrate piecewise-constant pixels between integer fractional boundaries."""
    rows = np.moveaxis(values, axis, 1)
    stride, length, channels = rows.shape
    indices, remainder = divmod(edges, units)
    samples = np.minimum(indices, length - 1)
    output = np.empty((stride, len(edges) - 1, channels), dtype=np.int64)
    # Bounded prefix temporaries even for large raw surfaces.
    for start in range(0, stride, 32):
        chunk = rows[start:start + 32]
        sums = np.empty((len(chunk), length + 1, channels), dtype=np.int64)
        sums[:, 0] = 0
        np.cumsum(chunk, axis=1, dtype=np.int64, out=sums[:, 1:])
        integral = sums[:, indices] * units + chunk[:, samples] * remainder[None, :, None]
        output[start:start + len(chunk)] = np.diff(integral, axis=1)
    return np.moveaxis(output, 1, axis)


def _area_sums(
    rgb: np.ndarray, x: np.ndarray, y: np.ndarray, x_units: int, y_units: int,
) -> np.ndarray:
    height, width = rgb.shape[:2]
    # Choose the order that minimizes the intermediate surface. Neither pass rounds.
    if height * (len(x) - 1) <= width * (len(y) - 1):
        return _area_axis(_area_axis(rgb, x, x_units, 1), y, y_units, 0)
    return _area_axis(_area_axis(rgb, y, y_units, 0), x, x_units, 1)


def iv480(bgra: bytes, width: int, height: int) -> bytes:
    """Convert native bottom-up BGRA8 into top-down 854×480 RGB8.

    Area weights are exact in both axes, with half-up rounding applied once,
    after both axes. Alpha is discarded, without compositing or gamma conversion.
    This transform does not decide whether a raw size has calibrated rules.
    """
    rgb = _top_rgb(bgra, width, height)
    if (width, height) == (FRAME_WIDTH, FRAME_HEIGHT):
        # Use the packed conversion path, including row reversal. No resize.
        from PIL import Image
        return Image.frombytes("RGB", (width, height), bgra, "raw", "BGRX", 0, -1).tobytes()
    x = np.arange(FRAME_WIDTH + 1, dtype=np.int64) * width
    y = np.arange(FRAME_HEIGHT + 1, dtype=np.int64) * height
    sums = _area_sums(rgb, x, y, FRAME_WIDTH, FRAME_HEIGHT)
    area = width * height
    return ((sums + area // 2) // area).astype(np.uint8).tobytes()


def rgb_ablation(full: bytes, ablated: bytes, width: int, height: int) -> np.ndarray:
    """Compare packed top-down RGB; the boolean mask marks any changed RGB channel."""
    return np.any(_pixels(full, width, height, 3) != _pixels(ablated, width, height, 3), axis=2)


def ablation_masks(
    full_bgra: bytes, ablated_bgra: bytes, width: int, height: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (native mask, model mask) for a trusted, layer-preserving ablation.

    Model-grid comparison uses both complete transformed images. The difference
    can disappear or cancel when resampling and is never resampled as a mask.
    """
    full = _pixels(full_bgra, width, height, 4).view("<u4").reshape(height, width)
    removed = _pixels(ablated_bgra, width, height, 4).view("<u4").reshape(height, width)
    native = ((full ^ removed) & 0x00FFFFFF != 0)[::-1]
    if (width, height) == (FRAME_WIDTH, FRAME_HEIGHT):
        return native, native.copy()
    model = rgb_ablation(
        iv480(full_bgra, width, height), iv480(ablated_bgra, width, height),
        FRAME_WIDTH, FRAME_HEIGHT,
    )
    return native, model


def _validate_mask(mask: np.ndarray, width: int, height: int) -> None:
    if (type(mask) is not np.ndarray or mask.dtype != np.bool_
            or mask.shape != (height, width)):
        raise ValueError("expected a boolean array on the complete pixel grid")


def tight_box(mask: np.ndarray) -> PixelBox | None:
    """Return the half-open tight box of a full-grid boolean mask, or None if empty."""
    if type(mask) is not np.ndarray or mask.ndim != 2:
        raise ValueError("expected a two-dimensional boolean array")
    height, width = mask.shape
    _dimensions(width, height)
    _validate_mask(mask, width, height)
    ys = np.flatnonzero(np.any(mask, axis=1))
    if len(ys) == 0:
        return None
    xs = np.flatnonzero(np.any(mask, axis=0))
    return int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1


def _component_runs(mask: np.ndarray) -> list[list[tuple[int, int, int]]]:
    runs: list[tuple[int, int, int]] = []
    parents: list[int] = []
    previous_start = previous_end = 0

    def root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for y, row in enumerate(mask):
        edges = np.flatnonzero(np.diff(row, prepend=False, append=False)).tolist()
        current_start = len(runs)
        for left, right in zip(edges[::2], edges[1::2], strict=True):
            index = len(runs)
            runs.append((y, left, right))
            parents.append(index)
            while previous_start < previous_end and runs[previous_start][2] < left:
                previous_start += 1
            for above in range(previous_start, previous_end):
                if runs[above][1] > right:
                    break
                first, second = root(index), root(above)
                parents[max(first, second)] = min(first, second)
        previous_start, previous_end = current_start, len(runs)

    components: dict[int, list[tuple[int, int, int]]] = {}
    for i, run in enumerate(runs):
        components.setdefault(root(i), []).append(run)
    return list(components.values())


def _rle(runs: list[tuple[int, int, int]], width: int, height: int) -> dict:
    counts: list[int] = []
    last = 0
    for y, left, right in runs:
        start, end = y * width + left, y * width + right
        if counts and start == last:
            counts[-1] += end - start
        else:
            counts.extend((start - last, end - start))
        last = end
    if last < width * height:
        counts.append(width * height - last)
    return {"width": width, "height": height, "counts": counts}


def creep_components(masks: dict[str | None, np.ndarray], width: int, height: int) -> list[dict]:
    """Emit pixel boxes, normalized boxes, and full-grid RLE of same-kind 8-components.

    Provide one independently classified group-ablation union per visible kind
    (including None for protocol-permitted unknown). The masks may overlap
    across kinds. Geometry does not establish the classification, completeness,
    or whether an empty mask proves absence. Returned ``box_px`` is an internal
    geometry field; ``kind``, ``box`` and ``mask`` are the protocol-shaped fields.
    """
    _dimensions(width, height)
    if type(masks) is not dict or any(kind not in _CREEP_KINDS for kind in masks):
        raise ValueError("unknown creep kind or invalid masks mapping")
    components = []
    for kind in _CREEP_KINDS:
        if kind not in masks:
            continue
        mask = masks[kind]
        _validate_mask(mask, width, height)
        for runs in _component_runs(mask):
            box = min(run[1] for run in runs), runs[0][0], max(run[2] for run in runs), runs[-1][0] + 1
            components.append({
                "kind": kind, "box_px": box, "box": asdict(frame_norm_box(box, width, height)),
                "mask": _rle(runs, width, height),
            })
    return components


def decode_creep_mask(mask: dict, box: PixelBox) -> np.ndarray:
    """Decode strict full-grid RLE and verify nonempty 8-connectivity and its tight box."""
    if type(mask) is not dict or mask.keys() != {"width", "height", "counts"}:
        raise ValueError("invalid creep mask fields")
    width, height, counts = mask["width"], mask["height"], mask["counts"]
    validate_pixel_box(box, width, height)
    if (type(counts) is not list or not 2 <= len(counts) <= width * height + 1
            or type(counts[0]) is not int or counts[0] < 0
            or any(type(count) is not int or count <= 0 for count in counts[1:])
            or sum(counts) != width * height):
        raise ValueError("invalid RLE counts")
    result = np.zeros(width * height, dtype=np.bool_)
    start = 0
    for i, count in enumerate(counts):
        if i % 2:
            result[start:start + count] = True
        start += count
    result = result.reshape(height, width)
    if tight_box(result) != box or len(_component_runs(result)) != 1:
        raise ValueError("creep mask must be 8-connected and match its tight box")
    return result


def _identifier(value: str) -> str:
    if type(value) is not str or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,775}", value):
        raise ValueError("expected a nonempty ASCII identifier")
    return value


def _ratio(value: Fraction) -> list[int]:
    return [value.numerator, value.denominator]


def _geometry(
    box: PixelBox, roi: PixelBox, canvas: tuple[int, int], scale: Fraction,
) -> dict:
    left, top, right, bottom = roi
    out_width, out_height = canvas
    dx = (out_width - (right + left) * scale) / 2
    dy = (out_height - (bottom + top) * scale) / 2
    return {
        "roi_px": list(roi), "canvas_px": list(canvas),
        "frame_to_crop": {"scale": _ratio(scale), "offset": [_ratio(dx), _ratio(dy)]},
        "crop_to_frame": {"scale": _ratio(1 / scale), "offset": [_ratio(-dx / scale), _ratio(-dy / scale)]},
        "source_on_canvas_px": [
            _ratio(edge * scale + shift) for edge, shift in zip(box, (dx, dy, dx, dy))
        ],
    }


def _index(
    frame_uid: str, view: str, subject: str, route: str, parent_task: str,
    box: PixelBox, margins: PixelBox, canvas: tuple[int, int], fill: tuple[int, int, int],
    version: str, **selectors: object,
) -> dict:
    left, top, right, bottom = box
    roi = left - margins[0], top - margins[1], right + margins[2], bottom + margins[3]
    scale = min(Fraction(canvas[0], roi[2] - roi[0]), Fraction(canvas[1], roi[3] - roi[1]))
    crop = CropSpec(
        frame_norm_box(box, FRAME_WIDTH, FRAME_HEIGHT),
        tuple(margin / size for margin, size in zip(margins, (FRAME_WIDTH, FRAME_HEIGHT) * 2)),
    )
    return {
        "frame_uid": _identifier(frame_uid), "view": view, "subject": subject, "route": route,
        "parent_task": parent_task, "view_profile": VIEW_PROFILE, "crop_version": version,
        "source_px": list(box), "margin_px": list(margins), "fill_rgb": list(fill),
        "crop_spec": {"source_box": asdict(crop.source_box), "padding": list(crop.padding), "mask_ref": None},
        "selectors": selectors,
        **_geometry(box, roi, canvas, scale),
    }


def _hud_region(native_size, region_id, slot_id, player_character_id, boss_hp_on_bottom, visible_grid):
    if _identifier(region_id) not in HUD_PARENT_TASKS:
        raise ValueError("unknown HUD region")
    if slot_id is not None:
        _identifier(slot_id)
    if type(native_size) is not tuple or len(native_size) != 2:
        raise ValueError("expected a native (width, height) tuple")
    width, height = native_size
    _dimensions(width, height)
    route, selectors, native = hud_layout.resolve(
        width, height, region_id, slot_id, player_character_id, boss_hp_on_bottom, visible_grid)
    return route, selectors, validate_pixel_box(native, width, height)


def native_hud_box(
    width: int, height: int, region_id: str, slot_id: str | None = None, *,
    player_character_id: int | None = None, boss_hp_on_bottom: bool | None = None,
    visible_grid: str | None = None,
) -> PixelBox:
    """Return a half-open HUD box on the original, top-down game frame.

    Use the actual client framebuffer before any resizing or letterboxing.
    Assumes v1.7.9b single-player, HudOffset=1, default scale settings and
    the standard HUD anchors. For iv480 pixels use ``hud_crop_index``.
    """
    _, _, native = _hud_region(
        (width, height), region_id, slot_id, player_character_id, boss_hp_on_bottom, visible_grid)
    return native


def hud_crop_index(
    frame_uid: str, region_id: str, slot_id: str | None = None, *,
    native_size: tuple[int, int] = (FRAME_WIDTH, FRAME_HEIGHT),
    player_character_id: int | None = None, boss_hp_on_bottom: bool | None = None,
    visible_grid: str | None = None,
) -> dict:
    """Bind an A crop to the native frame and its complete iv480 transform.

    ``native_size`` is the original (width, height) before iv480. The default
    is for native 854×480 captures only. ``native_roi_px`` uses the same
    geometry as ``native_hud_box``; ``roi_px`` and both transforms address
    the model grid. For a passive grid supply the layout established from
    this frame's pixels. Boss position requires the explicit setting.
    """
    route, selectors, native = _hud_region(
        native_size, region_id, slot_id, player_character_id, boss_hp_on_bottom, visible_grid)
    subject = f"{HUD_SUBJECT_VERSION}/{region_id}"
    if slot_id is not None:
        subject += f"/{slot_id}"
    # Include every model pixel whose area intersects the native pixel crop.
    width, height = native_size
    left, top, right, bottom = native
    rect = (left * FRAME_WIDTH // width, top * FRAME_HEIGHT // height,
            (right * FRAME_WIDTH + width - 1) // width,
            (bottom * FRAME_HEIGHT + height - 1) // height)
    crop = _index(
        frame_uid, "A", subject, route, HUD_PARENT_TASKS[region_id], rect,
        (0, 0, 0, 0), (rect[2] - rect[0], rect[3] - rect[1]), (0, 0, 0),
        HUD_CROP_VERSION, **selectors,
    )
    crop.update(native_size_px=list(native_size), native_roi_px=list(native))
    return crop


@dataclass(frozen=True, slots=True)
class WorldCropPolicy:
    """Frozen routing configuration for a deterministic world crop.

    Notes:
        The caller binds one policy version to the route. Margin beyond the
        frame and symmetric letterbox use the same RGB fill; resampling is
        exact isotropic area sampling in pixel-edge coordinates.

    Attributes:
        version (str): Locked ASCII identifier for this route's policy.
        margin_px (PixelBox): Left/top/right/bottom margins, 0 to one frame edge.
        canvas_px (tuple[int, int]): Output width and height, each in 1..2048.
        fill_rgb (tuple[int, int, int]): Three uint8 channels, black by default.
    """

    version: str
    margin_px: PixelBox
    canvas_px: tuple[int, int]
    fill_rgb: tuple[int, int, int] = (0, 0, 0)

    def __post_init__(self) -> None:
        _identifier(self.version)
        _bounded_tuple(self.margin_px, 0, (FRAME_WIDTH, FRAME_HEIGHT) * 2, "crop margins")
        _bounded_tuple(self.canvas_px, 1, (2048, 2048), "crop canvas")
        _bounded_tuple(self.fill_rgb, 0, (255, 255, 255), "crop fill")


def _bounded_tuple(value: tuple, low: int, limits: tuple[int, ...], name: str) -> None:
    if (type(value) is not tuple or len(value) != len(limits)
            or any(type(item) is not int or not low <= item <= limit
                   for item, limit in zip(value, limits))):
        raise ValueError(f"invalid {name}")


def world_crop_index(
    frame_uid: str, target_id: str, label: str | WorldLabel, box: PixelBox, policy: WorldCropPolicy,
) -> dict:
    """Bind a D crop reference to the frozen, same-frame B target pixel rectangle."""
    if type(label) not in (str, WorldLabel) or label not in LOCAL_WORLD_HEADS:
        raise ValueError("class has no D crop route")
    if type(policy) is not WorldCropPolicy:
        raise ValueError("world crop requires a locked policy")
    if target_id == "frame":
        raise ValueError("world crop target cannot use the reserved frame subject")
    return _index(
        frame_uid, "D", _identifier(target_id), str(label), "TG-B-WORLD",
        validate_pixel_box(box), policy.margin_px, policy.canvas_px, policy.fill_rgb,
        policy.version, head=LOCAL_WORLD_HEADS[label],
    )


def matches_crop_index(actual: object, expected: object) -> bool:
    """Compare stored crop geometry with its expected JSON shape and types."""
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            matches_crop_index(actual[key], value) for key, value in expected.items()
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            matches_crop_index(item, value) for item, value in zip(actual, expected)
        )
    return actual == expected


def restore_crop(rgb: bytes, index: dict, *, expected: dict) -> bytes:
    """Restore packed RGB from a crop reference and its separately resolved authority.

    Use a freshly built HUD/world index as ``expected``, resolving the bound
    parent frame, slot/target, authoritative B box and locked policy separately
    from the stored crop row. The supplied RGB must come from that parent frame
    after iv480. Forward/inverse transforms are exact rationals in pixel-edge
    coordinates; to obtain frame_norm divide frame pixels by 854 and 480.
    """
    if type(index) is not dict or type(expected) is not dict:
        raise ValueError("expected a crop index and its authoritative geometry")
    if not matches_crop_index(index, expected):
        raise ValueError("crop index does not match its authoritative geometry")
    frame = _pixels(rgb, FRAME_WIDTH, FRAME_HEIGHT, 3)
    left, top, right, bottom = expected["roi_px"]
    if expected["view"] == "A":
        return frame[top:bottom, left:right].tobytes()
    if expected["view"] != "D":
        raise ValueError("unsupported crop view")
    out_w, out_h = expected["canvas_px"]
    roi_w, roi_h = right - left, bottom - top
    fill = np.array(expected["fill_rgb"], dtype=np.uint8)
    roi = np.empty((roi_h, roi_w, 3), dtype=np.uint8)
    roi[:] = fill
    x0, x1 = max(left, 0), min(right, FRAME_WIDTH)
    y0, y1 = max(top, 0), min(bottom, FRAME_HEIGHT)
    roi[y0-top:y1-top, x0-left:x1-left] = frame[y0:y1, x0:x1]

    num, den = expected["frame_to_crop"]["scale"]
    # Convert output boundaries to ROI coordinates with denominator 2*num.
    x = 2 * den * np.arange(out_w + 1) - (out_w * den - roi_w * num)
    y = 2 * den * np.arange(out_h + 1) - (out_h * den - roi_h * num)
    x = np.clip(x, 0, roi_w * 2 * num)
    y = np.clip(y, 0, roi_h * 2 * num)
    sums = _area_sums(roi, x, y, 2 * num, 2 * num)
    area = (2 * den) ** 2
    missing = area - np.diff(y)[:, None] * np.diff(x)[None, :]
    sums += missing[:, :, None] * fill
    return ((sums + area // 2) // area).astype(np.uint8).tobytes()
