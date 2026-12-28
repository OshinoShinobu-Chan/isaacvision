"""Verify static UI heart templates against exact final-frame RGB pixels.

The atlas ANM2, its PNG upload, all 24 static heart animations and the final
854x480 pixels are checked without extracting resources or trusting gameplay
flags.  Successful results are diagnostic candidates only; they never certify
labels or allow training.
"""

from __future__ import annotations

import re
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from ...io import digest, read
from ...replay.validation import require_type
from ...visual.assets import asset_name, padded_texture
from .hearts import heart_index

__all__ = ["heart_templates", "inspect_plain_hearts"]

_SOURCE = "gfx/ui/ui_hearts.anm2"
_SHEET = "gfx/ui/ui_hearts.png"
_SOURCE_PNG = "resources-dlc3/gfx/ui/ui_hearts.png"
_FORMAT = "iv-heart-templates/1"
_ANIMATIONS = 24
_MAX_PNG = 8 << 20
_HEX = re.compile(r"[0-9a-f]{64}\Z")
_WIDTH = 854
_HEIGHT = 480
_FRAME_BYTES = _WIDTH * _HEIGHT * 3
# The normal 6-column, single-row health layout anchored by FUN_008fb8d0.
_COLUMNS = 6
_ANCHOR_X = 136
_ANCHOR_Y = 48
_STEP_X = 24
_MAX_TILES = 64
# Only the ordinary red heart actually observed in the sealed character-0
# frames is admitted.  Other red heart states, special types and overlays are
# rejected until independently measured by a later task.
_ALLOWED = frozenset({"RedHeartFull"})


class _Reject(ValueError):
    """Internal control flow carrying one stable unresolved reason."""


def _texture_meta(meta: object):
    meta = require_type(meta, dict, "invalid heart texture metadata")
    path = meta.get("path")
    if path != _SOURCE_PNG:
        raise ValueError("invalid heart texture path")

    def pair(key: str) -> tuple[int, int]:
        value = meta.get(key)
        if (not isinstance(value, (list, tuple)) or len(value) != 2
                or any(type(n) is not int or not 0 < n <= 4096 for n in value)):
            raise ValueError("invalid heart texture dimensions")
        return value[0], value[1]

    source_size = pair("size")
    upload_size = pair("upload_size")
    hashes = []
    for key in ("sha256", "rgba_sha256", "upload_sha256"):
        value = meta.get(key)
        if not isinstance(value, str) or _HEX.fullmatch(value) is None:
            raise ValueError("invalid heart texture digest")
        hashes.append(value)
    return path, source_size, upload_size, hashes[0], hashes[1], hashes[2]


def _sheet_name(sheets: object) -> str:
    if not isinstance(sheets, dict) or _SHEET not in sheets:
        raise ValueError("missing ui_hearts spritesheet")
    try:
        if asset_name(_SHEET, ".png") != _SHEET:
            raise ValueError("invalid ui_hearts spritesheet")
    except ValueError:
        raise ValueError("invalid ui_hearts spritesheet") from None
    meta = sheets[_SHEET]
    if not isinstance(meta, dict) or meta.get("path") != _SOURCE_PNG:
        raise ValueError("invalid ui_hearts spritesheet path")
    return _SHEET


def _parse_png(game: Path, visual: dict):
    sheets = {}
    for raw_name, meta in visual["textures"].items():
        if not isinstance(raw_name, str):
            continue
        try:
            name = asset_name(raw_name, ".png")
        except ValueError:
            continue
        if name in sheets:
            raise ValueError("duplicate normalized texture inventory")
        sheets[name] = meta
    _sheet_name(sheets)
    path, source_size, upload_size, png_sha, rgba_sha, upload_sha = _texture_meta(
        sheets[_SHEET])
    png = read(game / path, _MAX_PNG)
    if digest(png) != png_sha:
        raise ValueError("ui_hearts PNG does not match visual manifest")
    try:
        with Image.open(BytesIO(png), formats=["PNG"]) as image:
            if image.mode != "RGBA" or image.size != source_size:
                raise ValueError("unexpected ui_hearts PNG size or format")
            straight_image = image.convert("RGBA")
            premult_image = straight_image.convert("RGBa")
            straight = np.asarray(straight_image, dtype=np.uint8).copy()
            premultiplied = np.asarray(premult_image, dtype=np.uint8).copy()
            if digest(premultiplied.tobytes()) != rgba_sha:
                raise ValueError("unexpected ui_hearts PNG texels")
            padded = padded_texture(premult_image)
            if tuple(padded.size) != upload_size:
                raise ValueError("unexpected ui_hearts upload dimensions")
            if digest(padded.tobytes()) != upload_sha:
                raise ValueError("unexpected ui_hearts upload texels")
    except OSError:
        raise ValueError("invalid ui_hearts PNG") from None
    return path, source_size, upload_size, png_sha, rgba_sha, upload_sha, straight, premultiplied


def _signature(rgba: np.ndarray) -> bytes:
    alpha = rgba[:, :, 3]
    return alpha.tobytes() + rgba[:, :, :3][alpha > 0].tobytes()


def heart_templates(game: Path, visual: dict) -> dict:
    """Load and verify the pinned UI heart atlas and all 24 static templates.

    The manifest's ``gfx/ui/ui_hearts.anm2`` entry must match the locally
    sealed ANM2 byte-for-byte, expose exactly 24 unique static single-layer
    animations and reference only ``gfx/ui/ui_hearts.png``.  The PNG manifest
    entry must name the dlc3 path exactly and match the local PNG's SHA-256,
    dims, premultiplied RGBA digest, padded upload dims and upload digest.

    Args:
        game: Local extracted v1.7.9b game root containing ``resources-dlc3``.
        visual: ``assets.visual_inventory``-compatible manifest dictionary.

    Returns:
        A deterministic in-memory template table consumed by
        :func:`inspect_plain_hearts`.  Every animation entry carries its exact
        crop, straight/premultiplied uint8 RGBA pixels, foreground/opaque masks
        and digests.  Only the empirically observed ``RedHeartFull`` animation
        is marked allowed for the plain-heart check.

    Raises:
        ValueError: Inputs, visual manifest, atlas structure, paths, hashes,
            crops or PNG metadata are invalid, ambiguous or inconsistent.
        OSError: A verified local resource cannot be read.
    """
    game = require_type(game, Path, "invalid game directory")
    visual = require_type(visual, dict, "incomplete visual inventory")
    require_type(visual.get("animations"), dict, "incomplete visual inventory")
    require_type(visual.get("textures"), dict, "incomplete visual inventory")
    index = heart_index(game, visual)
    path, source_size, upload_size, png_sha, rgba_sha, upload_sha, straight, premult = (
        _parse_png(game, visual))
    if (index.get("sheet") != _SHEET or index.get("source") != _SOURCE
            or index.get("texture", {}).get("upload_size") != list(upload_size)
            or index.get("texture", {}).get("upload_sha256") != upload_sha):
        raise ValueError("ui_hearts manifest disagrees with texture metadata")

    animations = {}
    for name, raw_crop in sorted(index["animations"].items()):
        if (not isinstance(name, str) or not name
                or not isinstance(raw_crop, (list, tuple)) or len(raw_crop) != 4
                or any(type(n) is not int for n in raw_crop)):
            raise ValueError("invalid heart animation crop")
        left, top, right, bottom = raw_crop
        if not (0 <= left < right <= source_size[0]
                and 0 <= top < bottom <= source_size[1]):
            raise ValueError("heart animation crop outside atlas")
        rgba = np.ascontiguousarray(straight[top:bottom, left:right].copy())
        premultiplied = np.ascontiguousarray(premult[top:bottom, left:right].copy())
        if (rgba.ndim != 3 or rgba.shape[2] != 4
                or premultiplied.shape != rgba.shape):
            raise ValueError("invalid heart template pixels")
        foreground = rgba[:, :, 3] > 0
        opaque = rgba[:, :, 3] == 255
        if not foreground.any():
            raise ValueError("empty heart template")
        animations[name] = {
            "crop": [left, top, right, bottom],
            "size": [right - left, bottom - top],
            "rgba": rgba,
            "premultiplied": premultiplied,
            "foreground_mask": foreground,
            "opaque_mask": opaque,
            "foreground_px": int(foreground.sum()),
            "opaque_px": int(opaque.sum()),
            "rgba_sha256": digest(rgba.tobytes()),
            "premultiplied_sha256": digest(premultiplied.tobytes()),
            "mask_sha256": digest(foreground.tobytes()),
            "signature_sha256": digest(_signature(rgba)),
        }
    if len(animations) != _ANIMATIONS:
        raise ValueError("ui_hearts must define 24 static templates")

    return {
        "format": _FORMAT,
        "source": _SOURCE,
        "sha256": index["sha256"],
        "sheet": _SHEET,
        "upload_key": index["upload_key"],
        "uploads": index["uploads"],
        "texture": {
            "path": path,
            "sha256": png_sha,
            "size": list(source_size),
            "rgba_sha256": rgba_sha,
            "upload_size": list(upload_size),
            "upload_sha256": upload_sha,
        },
        "animations": animations,
        "crops": index["crops"],
        "allowed": sorted(_ALLOWED),
    }


def _load_templates(templates: object):
    if not isinstance(templates, dict) or templates.get("format") != _FORMAT:
        raise _Reject("invalid_templates")
    if templates.get("source") != _SOURCE or templates.get("sheet") != _SHEET:
        raise _Reject("invalid_templates")
    sha = templates.get("sha256")
    if not isinstance(sha, str) or _HEX.fullmatch(sha) is None:
        raise _Reject("invalid_templates")
    try:
        path, source_size, upload_size, png_sha, _rgba_sha, upload_sha = _texture_meta(
            templates.get("texture"))
    except ValueError:
        raise _Reject("invalid_templates") from None
    if path != _SOURCE_PNG or png_sha != templates.get("texture", {}).get("sha256"):
        raise _Reject("invalid_templates")
    key = templates.get("upload_key")
    if (not isinstance(key, (list, tuple)) or len(key) != 3
            or tuple(key) != (upload_size[0], upload_size[1], upload_sha)):
        raise _Reject("invalid_templates")
    raw_animations = templates.get("animations")
    if not isinstance(raw_animations, dict) or len(raw_animations) != _ANIMATIONS:
        raise _Reject("invalid_templates")
    animations = {}
    for name, entry in raw_animations.items():
        if not isinstance(name, str) or not name or not isinstance(entry, dict):
            raise _Reject("invalid_templates")
        crop = entry.get("crop")
        if (not isinstance(crop, (list, tuple)) or len(crop) != 4
                or any(type(n) is not int for n in crop)):
            raise _Reject("invalid_templates")
        left, top, right, bottom = crop
        if not (0 <= left < right <= source_size[0]
                and 0 <= top < bottom <= source_size[1]):
            raise _Reject("invalid_templates")
        rgba = entry.get("rgba")
        premultiplied = entry.get("premultiplied")
        height, width = bottom - top, right - left
        if (type(rgba) is not np.ndarray or rgba.dtype != np.uint8
                or rgba.shape != (height, width, 4)
                or type(premultiplied) is not np.ndarray
                or premultiplied.dtype != np.uint8
                or premultiplied.shape != rgba.shape):
            raise _Reject("invalid_templates")
        foreground = rgba[:, :, 3] > 0
        opaque = rgba[:, :, 3] == 255
        if (not foreground.any()
                or entry.get("foreground_mask") is None
                or not isinstance(entry.get("foreground_mask"), np.ndarray)
                or entry["foreground_mask"].dtype != np.bool_
                or entry["foreground_mask"].shape != foreground.shape
                or not np.array_equal(entry["foreground_mask"], foreground)
                or entry.get("opaque_mask") is None
                or not isinstance(entry.get("opaque_mask"), np.ndarray)
                or entry["opaque_mask"].dtype != np.bool_
                or entry["opaque_mask"].shape != opaque.shape
                or not np.array_equal(entry["opaque_mask"], opaque)
                or type(entry.get("foreground_px")) is not int
                or entry["foreground_px"] != int(foreground.sum())
                or type(entry.get("opaque_px")) is not int
                or entry["opaque_px"] != int(opaque.sum())
                or entry.get("rgba_sha256") != digest(rgba.tobytes())
                or entry.get("premultiplied_sha256") != digest(premultiplied.tobytes())
                or entry.get("mask_sha256") != digest(foreground.tobytes())
                or entry.get("signature_sha256") != digest(_signature(rgba))):
            raise _Reject("invalid_templates")
        if (premultiplied[:, :, 3] != rgba[:, :, 3]).any():
            raise _Reject("invalid_templates")
        opaque_pixels = rgba[:, :, :3][opaque]
        if not np.array_equal(premultiplied[:, :, :3][opaque], opaque_pixels):
            raise _Reject("invalid_templates")
        animations[name] = entry
    raw_crops = templates.get("crops")
    if raw_crops is not None:
        if not isinstance(raw_crops, dict):
            raise _Reject("invalid_templates")
        derived = {}
        for name, entry in animations.items():
            derived.setdefault(tuple(entry["crop"]), []).append(name)
        if len(raw_crops) != len(derived):
            raise _Reject("invalid_templates")
        for crop, names in raw_crops.items():
            if (not isinstance(crop, (list, tuple)) or len(crop) != 4
                    or any(type(n) is not int for n in crop)
                    or not isinstance(names, (list, tuple))
                    or not all(isinstance(name, str) for name in names)):
                raise _Reject("invalid_templates")
            key = tuple(crop)
            if key not in derived or sorted(names) != sorted(derived[key]):
                raise _Reject("invalid_templates")
    return animations, source_size, upload_size


def _tile_geometry(tile: object, animations: dict):
    if not isinstance(tile, dict):
        raise _Reject("invalid_tile")
    draw = tile.get("draw")
    first = tile.get("first")
    box = tile.get("box_px")
    names = tile.get("animations")
    if (type(draw) is not int or draw < 0 or type(first) is not int
            or first < 0 or first % 2):
        raise _Reject("invalid_tile")
    if (not isinstance(box, (list, tuple)) or len(box) != 4
            or any(type(n) is not int for n in box)):
        raise _Reject("invalid_tile")
    left, top, right, bottom = box
    if not (0 <= left < right <= _WIDTH and 0 <= top < bottom <= _HEIGHT):
        raise _Reject("invalid_tile")
    if (not isinstance(names, (list, tuple)) or not names
            or any(not isinstance(name, str) or not name for name in names)):
        raise _Reject("invalid_tile")
    if len(set(names)) != len(names):
        raise _Reject("ambiguous_animation")
    for name in names:
        if name not in animations:
            raise _Reject("unknown_animation")
    if len(names) != 1:
        raise _Reject("ambiguous_animation")
    name = names[0]
    if name not in _ALLOWED:
        raise _Reject("unsupported_animation")
    crop = animations[name]["crop"]
    crop_width = crop[2] - crop[0]
    crop_height = crop[3] - crop[1]
    column = None
    for candidate in range(_COLUMNS):
        center_x = _ANCHOR_X + _STEP_X * candidate
        expected = (center_x - crop_width, _ANCHOR_Y - crop_height,
                    center_x + crop_width, _ANCHOR_Y + crop_height)
        if (left, top, right, bottom) == expected:
            column = candidate
            break
    if column is None:
        raise _Reject("outside_plain_layout")
    return {
        "draw": draw,
        "first": first,
        "box_px": [left, top, right, bottom],
        "animation": name,
        "column": column,
    }


def _scaled(entry: dict) -> np.ndarray:
    return np.repeat(np.repeat(entry["premultiplied"], 2, axis=0), 2, axis=1)


def _verify_pixels(records: list, animations: dict, image: np.ndarray) -> dict:
    left = min(record["box_px"][0] for record in records)
    top = min(record["box_px"][1] for record in records)
    right = max(record["box_px"][2] for record in records)
    bottom = max(record["box_px"][3] for record in records)
    height, width = bottom - top, right - left
    known = np.zeros((height, width), dtype=bool)
    expected = np.zeros((height, width, 3), dtype=np.int32)
    for record in sorted(records, key=lambda item: (item["draw"], item["first"])):
        scaled = _scaled(animations[record["animation"]])
        x0, y0, x1, y1 = record["box_px"]
        view = (slice(y0 - top, y1 - top), slice(x0 - left, x1 - left))
        if scaled.shape[:2] != (y1 - y0, x1 - x0):
            raise _Reject("invalid_tile")
        alpha = scaled[:, :, 3].astype(np.int32)
        source = scaled[:, :, :3].astype(np.int32)
        opaque = alpha == 255
        partial = (alpha > 0) & (alpha < 255)
        if opaque.any():
            expected[view][opaque] = source[opaque]
            known[view][opaque] = True
        blend = partial & known[view]
        if blend.any():
            a = alpha[blend][:, None]
            premult = source[blend]
            destination = expected[view][blend]
            expected[view][blend] = (
                premult * 255 + destination * (255 - a) + 127
            ) // 255
    if not known.any():
        raise _Reject("no_verifiable_pixels")
    final = image[top:bottom, left:right]
    if not np.array_equal(final[known], expected[known].astype(np.uint8)):
        raise _Reject("final_rgb_mismatch")

    checked = {}
    for record in records:
        x0, y0, x1, y1 = record["box_px"]
        local = known[y0 - top:y1 - top, x0 - left:x1 - left]
        checked[record["column"]] = int(local.sum())

    # Reject a heart present in final pixels but absent from the tile list.
    used = {record["column"] for record in records}
    for column in range(_COLUMNS):
        if column in used:
            continue
        for name in sorted(_ALLOWED):
            entry = animations[name]
            crop = entry["crop"]
            crop_width = crop[2] - crop[0]
            crop_height = crop[3] - crop[1]
            center_x = _ANCHOR_X + _STEP_X * column
            x0, y0 = center_x - crop_width, _ANCHOR_Y - crop_height
            x1, y1 = center_x + crop_width, _ANCHOR_Y + crop_height
            if not (0 <= x0 < x1 <= _WIDTH and 0 <= y0 < y1 <= _HEIGHT):
                continue
            scaled = _scaled(entry)
            covered = np.zeros((y1 - y0, x1 - x0), dtype=bool)
            for record in records:
                rx0, ry0, rx1, ry1 = record["box_px"]
                ix0, iy0 = max(x0, rx0), max(y0, ry0)
                ix1, iy1 = min(x1, rx1), min(y1, ry1)
                if ix0 < ix1 and iy0 < iy1:
                    covered[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] = True
            visible = (scaled[:, :, 3] == 255) & ~covered
            if visible.any() and np.array_equal(
                    image[y0:y1, x0:x1][visible],
                    scaled[:, :, :3][visible]):
                raise _Reject("unreported_heart")
    return checked


def inspect_plain_hearts(templates: object, hearts: object, rgb: bytes) -> dict:
    """Cross-check plain character-0 HUD red heart templates and final RGB.

    Args:
        templates: Verified table returned by :func:`heart_templates`.
        hearts: Result dictionary returned by ``hearts.inspect_hearts`` for
            the same frame.
        rgb: Top-down packed RGB8 final frame, exactly 854x480 pixels.

    Returns:
        JSON-compatible dictionary with ``status`` (``"candidate"`` or
        ``"unresolved"``), a non-empty ``reason`` and display-ordered
        ``slots``.  Each slot gives ``draw``, triangle ``first``, projected
        ``box_px``, its sole ``animation`` and zero-based display ``slot``.
        Unresolved results carry an empty ``slots`` list.

    Notes:
        Only exact ``RedHeartFull`` tiles in the normal six-column single-row
        layout (contiguous from column 0, no gaps, duplicates or extras) are
        accepted.  Opaque template pixels and partial alpha over opaque
        template pixels are composed in recorded draw order and compared
        exactly with final RGB; no tolerance, fuzzy threshold, hidden game
        state or semantic label is used.  This is a diagnostic candidate
        check, not training admission.
    """
    try:
        if type(rgb) is not bytes or len(rgb) != _FRAME_BYTES:
            raise _Reject("invalid_rgb")
        if not isinstance(hearts, dict):
            raise _Reject("invalid_hearts")
        status = hearts.get("status")
        if status not in ("candidate", "unresolved"):
            raise _Reject("invalid_hearts")
        reason = hearts.get("reason")
        if not isinstance(reason, str) or not reason:
            raise _Reject("invalid_hearts")
        raw_tiles = hearts.get("tiles")
        if not isinstance(raw_tiles, list):
            raise _Reject("invalid_hearts")
        animations, _, _ = _load_templates(templates)
        if status != "candidate":
            raise _Reject("hearts_unresolved")
        if not raw_tiles or len(raw_tiles) > _MAX_TILES:
            raise _Reject("no_heart_tiles")

        records = [_tile_geometry(tile, animations) for tile in raw_tiles]
        seen_columns = set()
        seen_primitives = set()
        seen_boxes = set()
        for record in records:
            column = record["column"]
            key = (record["draw"], record["first"])
            box = tuple(record["box_px"])
            if column in seen_columns or box in seen_boxes or key in seen_primitives:
                raise _Reject("duplicate_slot")
            seen_columns.add(column)
            seen_boxes.add(box)
            seen_primitives.add(key)
        if len(records) > _COLUMNS:
            raise _Reject("too_many_hearts")
        if seen_columns != set(range(len(records))):
            raise _Reject("missing_slot")

        image = np.frombuffer(rgb, dtype=np.uint8).reshape(_HEIGHT, _WIDTH, 3)
        checked = _verify_pixels(records, animations, image)
        records.sort(key=lambda item: item["column"])
        slots = [{
            "draw": record["draw"],
            "first": record["first"],
            "box_px": list(record["box_px"]),
            "animation": record["animation"],
            "slot": record["column"],
            "verified_px": checked[record["column"]],
        } for record in records]
        return {
            "status": "candidate",
            "reason": "plain_red_heart_templates_match",
            "slots": slots,
        }
    except _Reject as exc:
        return {"status": "unresolved", "reason": exc.args[0], "slots": []}
    except (OSError, OverflowError, ValueError, KeyError, TypeError,
            IndexError, AttributeError):
        return {"status": "unresolved", "reason": "invalid_input", "slots": []}
