"""Verify HUD resource atlas icons against the pinned 480p frame.

Only exact dlc3 ``hudpickups.anm2`` Idle layer-0 crops, the verified PNG
upload, the sprite program, fixed HUD projection/slots and final opaque RGB
pixels are reported.  Results are diagnostic candidates, never training or
certification labels; player state and observations are never consulted.
"""

from __future__ import annotations

import re
import struct
from io import BytesIO
from itertools import pairwise
from math import isclose, isfinite
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image

from ...capture.graphics import records
from ...io import digest, read
from ...replay.validation import require_type
from ...visual.assets import asset_name
from ..hud_atlas import (
    HUD_VIEWPORT,
    MAX_ALIASES,
    MAX_TILES,
    AtlasError,
    add_program,
    draw_inventory,
    program_slots,
    projected_box,
    quad_geometry,
    single_sampler,
    uniform_matrix,
    upload_aliases,
    vertex_layout,
)

__all__ = ["inspect_resources", "resource_index"]

_SOURCE = "gfx/ui/hudpickups.anm2"
_SOURCE_TREE = "resources-dlc3"
_SOURCE_PNG = "resources-dlc3/gfx/ui/hudpickups.png"
_SHEET = "gfx/ui/hudpickups.png"
_FORMAT = "iv-resource-index/1"
_IDLE = "Idle"
_IDLE_FRAMES = 17
_ATLAS = (128, 128)
_ICON = 16
_BOX = 32
_ROW_X = 40
_ROW_TOP = 88
_SPACING = 24
_COMPACT_SPACING = 22
_OTHER_X = 48
_COINS = 0
_KEY = 1
_GOLDEN_KEY = 3
_BOMB = 2
_GOLDEN_BOMB = 6
_GIGA_BOMB = 14
_POOP_MANA = 16
_SPECIAL = {18: 12, 36: 15}
_CHARGE_ROWS = {18: "soul_charges", 36: "blood_charges"}
_MAX_XML = 16 << 20
_MAX_PNG = 8 << 20
_MAX_DRAWS = 16384
_HEX = re.compile(r"[0-9a-f]{64}\Z")
_FRAMES = 854 * 480


def _texture_meta(meta: object):
    meta = require_type(meta, dict, "invalid hudpickups texture metadata")

    def pair(key: str) -> tuple[int, int]:
        value = meta.get(key)
        if (not isinstance(value, (list, tuple)) or len(value) != 2
                or any(type(n) is not int or not 0 < n <= 4096 for n in value)):
            raise ValueError("invalid hudpickups texture dimensions")
        return value[0], value[1]

    path = meta.get("path")
    source_size = pair("size")
    upload_size = pair("upload_size")
    hashes = []
    for key in ("sha256", "rgba_sha256", "upload_sha256"):
        value = meta.get(key)
        if not isinstance(value, str) or _HEX.fullmatch(value) is None:
            raise ValueError("invalid hudpickups texture digest")
        hashes.append(value)
    return path, source_size, upload_size, hashes[0], hashes[1], hashes[2]


def _sheet_path(relative: object) -> str:
    relative = require_type(relative, str, "invalid hudpickups spritesheet path")
    parts = _SOURCE.split("/")[:-1]
    for part in relative.lower().replace("\\", "/").split("/"):
        if part == ".." and len(parts) > 1:
            parts.pop()
        elif part not in ("", "."):
            parts.append(part)
    return asset_name("/".join(parts), ".png")


def _number(frame: ET.Element, key: str, expected: float) -> None:
    raw = frame.get(key)
    if raw is None:
        return
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError("invalid static hudpickups transform") from None
    if not isfinite(value) or not isclose(value, expected, rel_tol=0, abs_tol=1e-5):
        raise ValueError("unsupported static hudpickups transform")


def _static_frame(frame: ET.Element) -> None:
    if frame.get("Interpolated", "false") != "false":
        raise ValueError("interpolated hudpickups animation")
    if frame.get("Visible", "true") != "true":
        raise ValueError("invisible hudpickups animation")
    for key, expected in (("XPosition", 0), ("YPosition", 0),
                          ("XScale", 100), ("YScale", 100), ("Rotation", 0)):
        _number(frame, key, expected)
    if "Delay" in frame.attrib:
        try:
            delay = int(frame.attrib["Delay"])
        except (TypeError, ValueError):
            raise ValueError("invalid hudpickups delay") from None
        if not 1 <= delay <= 4096:
            raise ValueError("invalid hudpickups delay")


def _static_crop(frame: ET.Element) -> tuple[int, int, int, int]:
    try:
        left = int(frame.attrib["XCrop"])
        top = int(frame.attrib["YCrop"])
        width = int(frame.attrib["Width"])
        height = int(frame.attrib["Height"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("invalid hudpickups crop") from None
    if (width != _ICON or height != _ICON
            or not 0 <= left <= _ATLAS[0] - _ICON
            or not 0 <= top <= _ATLAS[1] - _ICON):
        raise ValueError("invalid hudpickups crop")
    _static_frame(frame)
    return left, top, left + width, top + height


def _parse_atlas(root: ET.Element):
    if root.tag != "AnimatedActor":
        raise ValueError("unexpected hudpickups animation root")
    sheets = {}
    for node in root.findall("./Content/Spritesheets/Spritesheet"):
        key = node.attrib.get("Id")
        if not key or key in sheets:
            raise ValueError("invalid or duplicate hudpickups sheet id")
        sheets[key] = _sheet_path(node.attrib.get("Path"))
    if len(sheets) != 1 or set(sheets.values()) != {_SHEET}:
        raise ValueError("unexpected hudpickups spritesheet")
    layers = {}
    for node in root.findall("./Content/Layers/Layer"):
        key = node.attrib.get("Id")
        sheet = node.attrib.get("SpritesheetId")
        if not key or key in layers or sheet not in sheets:
            raise ValueError("invalid or duplicate hudpickups layer id")
        layers[key] = sheets[sheet]
    if layers != {"0": _SHEET}:
        raise ValueError("hudpickups must have only layer 0 on the atlas")

    nodes = root.findall("./Animations/Animation")
    phases = {}
    idle = []
    for node in nodes:
        name = node.get("Name")
        if not isinstance(name, str) or not name.strip() or name in phases:
            raise ValueError("invalid or duplicate hudpickups animation name")
        try:
            count = int(node.attrib["FrameNum"])
        except (KeyError, TypeError, ValueError):
            raise ValueError("invalid hudpickups animation frame count") from None
        if not 1 <= count <= 4096:
            raise ValueError("invalid hudpickups animation frame count")
        phases[name] = count
        if name == _IDLE:
            idle.append(node)
    if _IDLE not in phases or len(idle) != 1 or phases[_IDLE] != _IDLE_FRAMES:
        raise ValueError("missing or unsupported hudpickups Idle animation")
    node = idle[0]
    roots = node.findall("RootAnimation")
    if len(roots) != 1:
        raise ValueError("invalid hudpickups root animation")
    root_frames = roots[0].findall("Frame")
    if len(root_frames) != 1:
        raise ValueError("hudpickups root animation is not static")
    _static_frame(root_frames[0])
    tracks = node.findall("./LayerAnimations/LayerAnimation")
    if len(tracks) != 1 or tracks[0].attrib.get("LayerId") != "0":
        raise ValueError("Idle must have exactly layer 0")
    if tracks[0].get("Visible", "true") != "true":
        raise ValueError("invisible hudpickups layer")
    frames = tracks[0].findall("Frame")
    if len(frames) != _IDLE_FRAMES:
        raise ValueError("hudpickups Idle frame count mismatch")
    crops = tuple(_static_crop(frame) for frame in frames)
    if len(set(crops)) != len(crops):
        raise ValueError("duplicate hudpickups Idle crop")
    return phases, crops


def _textures(visual: dict) -> dict:
    visual = require_type(visual, dict, "incomplete visual inventory")
    textures = require_type(visual.get("textures"), dict, "incomplete visual inventory")
    require_type(visual.get("animations"), dict, "incomplete visual inventory")
    result = {}
    for raw_name, meta in textures.items():
        if not isinstance(raw_name, str):
            continue
        try:
            name = asset_name(raw_name, ".png")
        except ValueError:
            continue
        if name in result:
            raise ValueError("duplicate normalized texture inventory")
        result[name] = meta
    return result


def resource_index(game: Path, visual: dict) -> dict:
    """Load and verify the dlc3 HUD pickup atlas into a frame-crop index.

    The verified visual manifest entry for ``gfx/ui/hudpickups.anm2`` must
    match the dlc3 source byte-for-byte and describe only ``Idle`` layer 0
    frames.  The manifest texture entry must match the dlc3 PNG bytes, its
    premultiplied RGBA upload digest and the 128x128 atlas dimensions.

    Args:
        game: Local extracted v1.7.9b game root containing ``resources-dlc3``.
        visual: ``assets.visual_inventory``-compatible manifest dictionary.

    Returns:
        A deterministic, JSON-compatible index consumed by
        :func:`inspect_resources`, carrying the verified source hashes, exact
        upload key/aliases and all 17 Idle frame crops.

    Raises:
        ValueError: The manifest, PNG, XML, atlas structure or texture
            metadata is missing, malformed, ambiguous or mismatched.
        OSError: A verified local resource cannot be read.
    """
    game = require_type(game, Path, "invalid game directory")
    textures = _textures(visual)
    if _SHEET not in textures:
        raise ValueError("missing hudpickups texture entry")
    path, source_size, upload_size, png_sha, rgba_sha, upload_sha = _texture_meta(
        textures[_SHEET])
    if (path != _SOURCE_PNG or source_size != _ATLAS or upload_size != _ATLAS
            or upload_sha != rgba_sha):
        raise ValueError("invalid hudpickups texture metadata")
    png_data = read(game / _SOURCE_PNG, _MAX_PNG)
    if digest(png_data) != png_sha:
        raise ValueError("hudpickups PNG does not match visual manifest")
    with Image.open(BytesIO(png_data), formats=["PNG"]) as image:
        if image.mode != "RGBA" or image.size != source_size:
            raise ValueError("unexpected hudpickups PNG size or format")
        rgba = image.convert("RGBA").convert("RGBa")
        if digest(rgba.tobytes()) != rgba_sha or (rgba.width, rgba.height) != upload_size:
            raise ValueError("unexpected hudpickups PNG texels")

    upload_key = (*upload_size, upload_sha)
    entries = []
    for raw_name, spec in visual["animations"].items():
        if not isinstance(raw_name, str):
            continue
        try:
            name = asset_name(raw_name, ".anm2")
        except ValueError:
            continue
        if name == _SOURCE:
            entries.append(spec)
    if len(entries) != 1 or not isinstance(entries[0], dict):
        raise ValueError("missing or ambiguous hudpickups animation entry")
    spec = entries[0]
    sha = spec.get("sha256")
    if not isinstance(sha, str) or _HEX.fullmatch(sha) is None:
        raise ValueError("invalid hudpickups manifest hash")
    raw = read(game / _SOURCE_TREE / _SOURCE, _MAX_XML)
    if digest(raw) != sha:
        raise ValueError("hudpickups ANM2 does not match visual manifest")
    if b"<!DOCTYPE" in raw or b"<!ENTITY" in raw:
        raise ValueError("unexpected XML declaration")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        raise ValueError("invalid hudpickups XML") from None
    phases, crops = _parse_atlas(root)
    listed = spec.get("phases")
    if listed is not None:
        if (not isinstance(listed, (list, tuple))
                or any(not isinstance(item, (list, tuple)) or len(item) != 2
                       or not isinstance(item[0], str) or not item[0]
                       or type(item[1]) is not int or not 1 <= item[1] <= 4096
                       for item in listed)):
            raise ValueError("invalid hudpickups manifest phase list")
        if len({item[0] for item in listed}) != len(listed):
            raise ValueError("duplicate hudpickups manifest phase")
        if {item[0]: item[1] for item in listed} != phases:
            raise ValueError("hudpickups manifest phases differ from source")
    listed_textures = spec.get("textures")
    if listed_textures is not None:
        if (not isinstance(listed_textures, (list, tuple))
                or any(not isinstance(name, str) for name in listed_textures)):
            raise ValueError("invalid hudpickups texture list")
        try:
            normalized = {asset_name(name, ".png") for name in listed_textures}
        except ValueError:
            raise ValueError("invalid hudpickups texture list") from None
        if normalized != {_SHEET}:
            raise ValueError("hudpickups manifest references unexpected textures")

    aliases = set()
    for name, meta in textures.items():
        try:
            _, _, size, _, _, digest_sha = _texture_meta(meta)
        except ValueError:
            continue
        if (*size, digest_sha) == upload_key:
            aliases.add(name)
    collisions = visual.get("upload_collisions")
    if isinstance(collisions, dict):
        listed_collisions = collisions.get(
            f"{upload_size[0]}x{upload_size[1]}:{upload_sha}")
        if listed_collisions is not None:
            if (not isinstance(listed_collisions, (list, tuple))
                    or any(not isinstance(name, str) for name in listed_collisions)):
                raise ValueError("invalid upload collision inventory")
            for name in listed_collisions:
                aliases.add(asset_name(name, ".png"))
    if _SHEET not in aliases:
        raise ValueError("hudpickups missing from exact upload dictionary")

    return {
        "format": _FORMAT,
        "source": _SOURCE,
        "sha256": sha,
        "sheet": _SHEET,
        "upload_key": list(upload_key),
        "upload_aliases": sorted(aliases),
        "texture": {
            "path": path,
            "sha256": png_sha,
            "size": list(source_size),
            "rgba_sha256": rgba_sha,
            "upload_size": list(upload_size),
            "upload_sha256": upload_sha,
        },
        "frames": [list(crop) for crop in crops],
    }


def _index(index: object):
    if not isinstance(index, dict) or index.get("format") != _FORMAT:
        raise AtlasError("invalid_index")
    if index.get("source") != _SOURCE:
        raise AtlasError("invalid_index")
    sha = index.get("sha256")
    if not isinstance(sha, str) or _HEX.fullmatch(sha) is None:
        raise AtlasError("invalid_index")
    sheet = index.get("sheet")
    if not isinstance(sheet, str):
        raise AtlasError("invalid_index")
    try:
        if asset_name(sheet, ".png") != _SHEET:
            raise AtlasError("invalid_index")
    except ValueError:
        raise AtlasError("invalid_index") from None
    raw_key = index.get("upload_key")
    if (not isinstance(raw_key, (list, tuple)) or len(raw_key) != 3
            or type(raw_key[0]) is not int or type(raw_key[1]) is not int
            or raw_key[0] != _ATLAS[0] or raw_key[1] != _ATLAS[1]
            or not isinstance(raw_key[2], str) or _HEX.fullmatch(raw_key[2]) is None):
        raise AtlasError("invalid_index")
    upload_key = (raw_key[0], raw_key[1], raw_key[2])
    texture = index.get("texture")
    if not isinstance(texture, dict):
        raise AtlasError("invalid_index")
    try:
        path, source_size, upload_size, png_sha, rgba_sha, upload_sha = _texture_meta(
            texture)
    except ValueError:
        raise AtlasError("invalid_index") from None
    if (path != _SOURCE_PNG or upload_size != upload_key[:2]
            or upload_sha != upload_key[2] or upload_sha != rgba_sha
            or source_size != _ATLAS or png_sha != texture.get("sha256")):
        raise AtlasError("invalid_index")
    raw_aliases = index.get("upload_aliases")
    if (not isinstance(raw_aliases, (list, tuple)) or not raw_aliases
            or len(raw_aliases) > MAX_ALIASES):
        raise AtlasError("invalid_index")
    try:
        aliases = tuple(sorted({asset_name(name, ".png") for name in raw_aliases}))
    except (TypeError, ValueError):
        raise AtlasError("invalid_index") from None
    if _SHEET not in aliases:
        raise AtlasError("invalid_index")
    raw_frames = index.get("frames")
    if not isinstance(raw_frames, (list, tuple)) or len(raw_frames) != _IDLE_FRAMES:
        raise AtlasError("invalid_index")
    frames = {}
    for raw_crop in raw_frames:
        if (not isinstance(raw_crop, (list, tuple)) or len(raw_crop) != 4
                or any(type(n) is not int for n in raw_crop)):
            raise AtlasError("invalid_index")
        left, top, right, bottom = raw_crop
        crop = (left, top, right, bottom)
        if (right - left != _ICON or bottom - top != _ICON
                or not 0 <= left < right <= _ATLAS[0]
                or not 0 <= top < bottom <= _ATLAS[1]
                or crop in frames):
            raise AtlasError("invalid_index")
        frames[crop] = len(frames)
    return frames, upload_key, aliases


def _layout(character: int):
    spacing = _COMPACT_SPACING if character in _SPECIAL else _SPACING
    row = lambda index: (_ROW_X, _ROW_TOP + spacing * index,
                         _ROW_X + _BOX, _ROW_TOP + spacing * index + _BOX)
    bomb_row = "poop_mana" if character == 25 else "bombs"
    bomb_frames = (_POOP_MANA,) if character == 25 else (
        _BOMB, _GOLDEN_BOMB, _GIGA_BOMB)
    slots = {
        row(0): ("coins", (_COINS,)),
        row(1): (bomb_row, bomb_frames),
        row(2): ("keys", (_KEY, _GOLDEN_KEY)),
    }
    entries = 3
    required = ["coins", bomb_row, "keys"]
    if character in _SPECIAL:
        charge_row = _CHARGE_ROWS[character]
        slots[row(3)] = (charge_row, (_SPECIAL[character],))
        required.append(charge_row)
        entries = 4
    achievement = (_OTHER_X, _ROW_TOP + spacing * (entries - 1) + _BOX,
                   _OTHER_X + _BOX, _ROW_TOP + spacing * (entries - 1) + 2 * _BOX)
    # Only the observed fourth-row and trailing glyph are supported here.
    slots[achievement] = ("achievement", (5,))
    return slots, tuple(required)


def _rgba(textures: dict, sampler: dict, upload_key, cache: dict):
    key = sampler.get("texture")
    if key in cache:
        return cache[key]
    entry = textures.get(key)
    if not isinstance(entry, tuple) or entry[2] is None:
        raise AtlasError("missing_upload")
    width, height, raw = entry
    if (type(width) is not int or type(height) is not int
            or (width, height) != upload_key[:2]
            or len(raw) != width * height * 4 or digest(raw) != upload_key[2]):
        raise AtlasError("upload_mismatch")
    array = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 4)
    cache[key] = array
    return array


def _inspect_draw(draw, entry, pid, vertices, arrays, state, programs,
                  uniforms, upload_key, index_aliases, frames, textures,
                  rgba_cache):
    sampler = single_sampler(entry)
    width = sampler.get("width")
    height = sampler.get("height")
    sha = sampler.get("rgba_sha256")
    if (type(width) is not int or type(height) is not int
            or not 0 < width <= 4096 or not 0 < height <= 4096
            or not isinstance(sha, str) or _HEX.fullmatch(sha) is None
            or type(sampler.get("texture")) is not int):
        raise AtlasError("invalid_sampler")
    if (width, height, sha) != upload_key:
        raise AtlasError("upload_mismatch")
    if len(index_aliases) != 1 or index_aliases[0] != _SHEET:
        raise AtlasError("ambiguous_upload")
    if state is None or tuple(state[2:6]) != HUD_VIEWPORT:
        raise AtlasError("unsupported_viewport")
    slots = program_slots(programs, pid)
    matrix = uniform_matrix(uniforms, pid, sampler)
    pos_data, uv_data, quads = vertex_layout(arrays, slots, vertices, MAX_TILES)
    rgba = _rgba(textures, sampler, upload_key, rgba_cache)
    result = []
    for quad_no in range(quads):
        positions, crop, points = quad_geometry(
            pos_data, uv_data, quad_no, width, height)
        if crop not in frames:
            raise AtlasError("unknown_crop")
        box = projected_box(matrix, positions, points, crop)
        result.append((quad_no * 2, frames[crop], crop, box, rgba))
    return result


def _check_pixels(rgba, crop, box, image) -> None:
    left, top, right, bottom = box
    cell = rgba[crop[1]:crop[3], crop[0]:crop[2]]
    scaled = np.repeat(np.repeat(cell, 2, axis=0), 2, axis=1)
    view = image[top:bottom, left:right]
    if scaled.shape[:2] != view.shape[:2]:
        raise AtlasError("invalid_projection")
    opaque = scaled[:, :, 3] == 255
    if not opaque.any():
        raise AtlasError("empty_icon")
    if not np.array_equal(view[opaque], scaled[:, :, :3][opaque]):
        raise AtlasError("final_rgb_mismatch")


def inspect_resources(index, trace: bytes, draws: list, uploads: dict,
                      character: int, rgb: bytes) -> dict:
    """Verify visible HUD resource icons and derive golden/giga candidates.

    Args:
        index: Verified index returned by :func:`resource_index`.
        trace: Recorded IVG1 draw stream for one presentation.
        draws: Draw inventory matching the trace, from ``draw_groups``.
        uploads: Exact upload dictionary from ``assets.upload_index``.
        character: External player character ID (or ``None`` when unknown)
            used only for the measured row spacing/poop-row layout branch;
            never read from observations.
        rgb: Top-down packed RGB8 frame, exactly 854x480 pixels.

    Returns:
        JSON-compatible mapping with ``status`` (``"candidate"`` or
        ``"unresolved"``), non-empty ``reason``, resource-row ``tiles`` and
        ``values`` (``golden_key``, ``golden_bomb``, ``giga_bomb``).  Each tile
        has ``draw``, first triangle ``first``, ``row``, Idle ``frame`` and
        854x480 ``box``.  Unresolved results carry no tiles and no values.

    Notes:
        This checks exact atlas crops, PNG upload identity, ``_SPRITE``,
        projection, slots, duplicates, required rows and every fully opaque
        final RGB pixel.  Characters 18 and 36 require the compact fourth
        row at its fixed slot with strictly Idle frame 12 (``soul_charges``)
        or 15 (``blood_charges``), after the keys row and before any adjacent
        achievement glyph.  Other characters have no fourth-row slot.  The
        unrelated achievement icon is validated as an atlas quad but excluded
        from tiles and values.  No result certifies labels or training
        eligibility.
    """
    try:
        if (type(trace) is not bytes or not isinstance(draws, list)
                or not isinstance(uploads, dict) or len(draws) > _MAX_DRAWS):
            raise AtlasError("invalid_input")
        if character is not None and (
                type(character) is not int or not 0 <= character <= 40):
            raise AtlasError("invalid_character")
        if type(rgb) is not bytes or len(rgb) != _FRAMES * 3:
            raise AtlasError("invalid_rgb")
        frames, upload_key, index_aliases = _index(index)
        upload_names, upload_error = upload_aliases(uploads, upload_key)
        if upload_error is not None:
            raise AtlasError(upload_error)
        if len(upload_names) != 1 or upload_names[0] != _SHEET:
            raise AtlasError("ambiguous_upload" if len(upload_names) > 1
                          else "upload_mismatch")
        if len(index_aliases) != 1 or index_aliases[0] != _SHEET:
            raise AtlasError("ambiguous_upload")

        slots, required = _layout(character)
        image = np.frombuffer(rgb, dtype=np.uint8).reshape(480, 854, 3)
        programs = {}
        uniforms = {}
        textures = {}
        rgba_cache = {}
        upload_cache = {}
        state = None
        resource_draws = 0
        tiles = []
        seen = {}
        slot_order = {}
        draw_number = 0

        for kind, args in records(trace):
            if kind == "program":
                pid, shaders, attrs = args
                add_program(programs, pid, shaders, attrs)
            elif kind == "state":
                state = args
                uniforms = {}
            elif kind == "uniform":
                pid, uniform_type, name, value = args
                key = (pid, name)
                if key in uniforms:
                    raise AtlasError("duplicate_uniform")
                uniforms[key] = (uniform_type, value)
            elif kind == "texture":
                uid, width, height = args[0], args[1], args[2]
                textures[uid] = (width, height, args[-1])
                rgba_cache.pop(uid, None)
            elif kind == "draw":
                pid, vertices, arrays = args
                if draw_number >= len(draws):
                    raise AtlasError("draw_inventory_mismatch")
                entry = draws[draw_number]
                samplers = draw_inventory(entry, draw_number, pid, vertices, state)

                relevant = False
                for sampler in samplers.values():
                    width = sampler.get("width")
                    height = sampler.get("height")
                    sha = sampler.get("rgba_sha256")
                    if (type(width) is int and type(height) is int
                            and 0 < width <= 4096 and 0 < height <= 4096
                            and isinstance(sha, str) and _HEX.fullmatch(sha)):
                        sampler_key = (width, height, sha)
                        if sampler_key == upload_key:
                            relevant = True
                            break
                        aliases = upload_cache.get(sampler_key)
                        if aliases is None:
                            aliases, _ = upload_aliases(uploads, sampler_key)
                            upload_cache[sampler_key] = aliases
                        if aliases and _SHEET in aliases:
                            relevant = True
                            break
                if relevant:
                    resource_draws += 1
                    quads = _inspect_draw(
                        draw_number, entry, pid, vertices, arrays, state,
                        programs, uniforms, upload_key, index_aliases, frames,
                        textures, rgba_cache)
                    if len(tiles) + len(quads) > MAX_TILES:
                        raise AtlasError("excessive_quads")
                    for first, frame, crop, box, rgba in quads:
                        spec = slots.get(box)
                        if spec is None:
                            raise AtlasError("outside_resource_layout")
                        slot, allowed = spec
                        if frame not in allowed:
                            raise AtlasError("unsupported_frame")
                        if slot in seen:
                            raise AtlasError("duplicate_tile")
                        _check_pixels(rgba, crop, box, image)
                        slot_order.setdefault(slot, (draw_number, first))
                        tile = None
                        if slot in required:
                            tile = {
                                "draw": draw_number,
                                "first": first,
                                "row": slot,
                                "frame": frame,
                                "box": list(box),
                            }
                            tiles.append(tile)
                        seen[slot] = tile
                draw_number += 1
        if draw_number != len(draws):
            raise AtlasError("draw_inventory_mismatch")
        if not resource_draws:
            raise AtlasError("no_resource_draws")
        if any(row not in seen for row in required):
            raise AtlasError("missing_row")
        if character in _SPECIAL:
            charge_row = _CHARGE_ROWS[character]
            order = ("coins", "bombs", "keys", charge_row)
            places = [slot_order.get(row) for row in order]
            if (any(place is None for place in places)
                    or any(first >= second for first, second in pairwise(places))):
                raise AtlasError("unexpected_layer_order")
            if ("achievement" in slot_order
                    and slot_order["achievement"] <= places[-1]):
                raise AtlasError("unexpected_layer_order")
        tiles.sort(key=lambda tile: (tile["draw"], tile["first"]))
        golden_key = seen["keys"]["frame"] == _GOLDEN_KEY
        if character == 25:
            golden_bomb = None
            giga_bomb = None
        else:
            bomb_frame = seen["bombs"]["frame"]
            if bomb_frame == _GIGA_BOMB:
                golden_bomb = None
                giga_bomb = True
            elif bomb_frame == _GOLDEN_BOMB:
                golden_bomb = True
                giga_bomb = False
            else:
                golden_bomb = False
                giga_bomb = False
        return {
            "status": "candidate",
            "reason": "resource_icon_upload_layout_pixels_match",
            "tiles": tiles,
            "values": {
                "golden_key": golden_key,
                "golden_bomb": golden_bomb,
                "giga_bomb": giga_bomb,
            },
        }
    except AtlasError as exc:
        return {"status": "unresolved", "reason": exc.args[0],
                "tiles": [], "values": {}}
    except (OSError, OverflowError, struct.error, ET.ParseError):
        return {"status": "unresolved", "reason": "invalid_trace",
                "tiles": [], "values": {}}
    except ValueError:
        return {"status": "unresolved", "reason": "invalid_trace",
                "tiles": [], "values": {}}
    except (KeyError, TypeError, IndexError, AttributeError):
        return {"status": "unresolved", "reason": "invalid_input",
                "tiles": [], "values": {}}
