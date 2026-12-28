"""Advertise exact UV-only replacements for verified static pocket atlas quads.

Only the locked v1.7.9b card/pill pocket index and exact recorded card-front
or card-spill upload identities are recognized.  Candidates are descriptive
crop-table alternatives, never item identities, gameplay semantics or labels.
"""

from __future__ import annotations

import struct

from ...capture.graphics import records
from ...io import canonical, digest
from ...replay.atlas_edits import atlas_quad, uv_edit
from .. import hud_atlas
from ..hud_atlas import (
    HUD_VIEWPORT,
    MAX_TILES,
    AtlasError,
    program_slots,
    projected_box,
    quad_geometry,
    single_sampler,
    uniform_matrix,
    vertex_layout,
)
from .pocket_layers import inspect_pocket, validated_sheets

__all__ = ["locked_sheets", "pocket_choices", "pocket_edits"]

# Complete canonical digest of the verified pocket_index/1 table for v1.7.9b.
_INDEX_SHA256 = "02e21501776e9aeb4cbb77751d11405a24ef093ec31b4bcd09dcfb044154c31f"
_TEXTURE_FORMAT = (6408, 9728, 9728, 33071, 33071)
_SHADER_STAGES = (0x8B31, 0x8B30)
_MAX_DRAWS = 16384


def locked_sheets(index):
    if type(index) is not dict:
        raise ValueError("invalid pocket index")
    try:
        if digest(canonical(index)) != _INDEX_SHA256:
            raise ValueError("invalid pocket index")
        return validated_sheets(index)
    except (TypeError, ValueError, KeyError, AttributeError, OverflowError):
        raise ValueError("invalid pocket index") from None


def _choices(sheet_data, slot, crop):
    width = crop[2] - crop[0]
    height = crop[3] - crop[1]
    return {
        "pocket-" + "-".join(map(str, other)): list(other)
        for other in sorted(sheet_data["crops"])
        if (other[2] - other[0], other[3] - other[1]) == (width, height)
        and slot in sheet_data["crops"][other]["slots"]
    }


def pocket_choices(index, tile):
    """Return same-sheet, same-slot, same-size replacement crops for one tile.

    Args:
        index: Locked ``pocket_layers.pocket_index`` dictionary.
        tile: One tile dictionary from ``inspect_pocket``; its ``sheet``,
            ``slot`` and ``crop`` fields name the addressed primitive.

    Returns:
        A deterministic mapping from ``pocket-<x>-<y>-<r>-<b>`` candidate keys
        to replacement UV crop lists ``[x, y, r, b]``.  The tile's own crop is
        included; cross-size and cross-sheet crops are never offered.

    Raises:
        ValueError: The index fails the locked canonical digest or structure,
            the tile is malformed, or its crop or slot is not in that sheet.
    """
    sheets = locked_sheets(index)
    if type(tile) is not dict:
        raise ValueError("invalid pocket tile")
    sheet = tile.get("sheet")
    slot = tile.get("slot")
    crop = tile.get("crop")
    if (not isinstance(sheet, str) or not isinstance(slot, str)
            or not isinstance(crop, (list, tuple)) or len(crop) != 4
            or any(type(n) is not int for n in crop)):
        raise ValueError("invalid pocket tile")
    crop = tuple(crop)
    if not (0 <= crop[0] < crop[2] <= 4096
            and 0 <= crop[1] < crop[3] <= 4096):
        raise ValueError("invalid pocket tile")
    data = sheets.get(sheet)
    entry = data["crops"].get(crop) if data is not None else None
    if entry is None or slot not in entry["slots"]:
        raise ValueError("invalid pocket tile")
    return _choices(data, slot, crop)


def _draw_edits(number, entry, pid, vertices, arrays, state, programs,
                uniforms, textures, sheets, tiles):
    try:
        sampler = single_sampler(entry)
        sheet_names = {tile["sheet"] for tile in tiles}
        if len(sheet_names) != 1:
            return None
        sheet = sheet_names.pop()
        sheet_data = sheets.get(sheet)
        if sheet_data is None:
            return None
        key = sheet_data["upload_key"]
        if (sampler.get("width"), sampler.get("height"),
                sampler.get("rgba_sha256")) != key:
            return None
        if state is None or tuple(state[2:6]) != HUD_VIEWPORT:
            return None
        texture_id = sampler.get("texture")
        if type(texture_id) is not int:
            return None
        texture = textures.get(texture_id)
        if texture is None:
            return None
        if tuple(texture[:7]) != (*key[:2], *_TEXTURE_FORMAT):
            return None
        pixels = texture[7]
        if not isinstance(pixels, bytes) or digest(pixels) != key[2]:
            return None
        slots = program_slots(programs, pid)
        matrix = uniform_matrix(uniforms, pid, sampler)
        pos_data, uv_data, quads = vertex_layout(
            arrays, slots, vertices, MAX_TILES)
    except (AtlasError, KeyError, TypeError, ValueError, struct.error):
        return None

    size = (key[0], key[1])
    produced = {}
    for tile in tiles:
        try:
            crop = tuple(tile["crop"])
            first = tile["first"]
            if first // 2 >= quads:
                return None
            quad_no = first // 2
            if uv_data[quad_no * 48:quad_no * 48 + 48] != atlas_quad(size, crop):
                return None
            positions, parsed_crop, points = quad_geometry(
                pos_data, uv_data, quad_no, *size)
            if parsed_crop != crop:
                return None
            box = projected_box(matrix, positions, points, crop)
            if tuple(tile["box_px"]) != box:
                return None
            data = sheets[tile["sheet"]]
            crop_entry = data["crops"].get(crop)
            if crop_entry is None or tile["slot"] not in crop_entry["slots"]:
                return None
            choices = _choices(data, tile["slot"], crop)
            if not choices:
                return None
            slot = slots[b"TexCoord"]
            address = (number, first)
            if address in produced:
                return None
            requests = {}
            for name, replacement in choices.items():
                request = {
                    "uv": [number, first, slot],
                    "size": [size[0], size[1]],
                    "original": list(crop),
                    "replacement": list(replacement),
                }
                uv_edit(request)
                requests[name] = request
            produced[address] = requests
        except (AtlasError, KeyError, TypeError, ValueError, struct.error):
            return None
    return produced


def pocket_edits(trace: bytes, draws: list, index: dict,
                 uploads: dict) -> dict:
    """Return isolated same-sheet/same-slot/same-size pocket UV candidates.

    Args:
        trace: Recorded IVG1 draw stream for one presentation.
        draws: Exact draw inventory matching the trace, from
            ``segment.draw_groups``.
        index: Locked ``pocket_layers.pocket_index`` dictionary whose complete
            canonical digest matches ``_INDEX_SHA256``.
        uploads: Exact upload dictionary from ``assets.upload_index``.

    Returns:
        A deterministic mapping from ``(draw, first)`` to candidate requests
        keyed ``pocket-<x>-<y>-<r>-<b>``, each compatible with
        ``atlas_edits.uv_edit``.  Returns ``{}`` for malformed inputs, a
        non-candidate or incomplete pocket inspection, missing pocket quads,
        or any primitive whose recorded bytes do not match the locked sheet.

    Notes:
        ``pocket_layers.inspect_pocket`` first requires a complete candidate.
        Each advertised tile is then rechecked against the exact texture
        format and RGBA upload digest, trusted sprite shader pair, 854x480
        viewport and projection, projected box, and exact original TexCoord
        bytes.  Quads of different sizes in one draw are handled independently.
        No item identity, gameplay meaning or training label is inferred.
    """
    if (type(trace) is not bytes or not isinstance(draws, list)
            or len(draws) > _MAX_DRAWS or type(uploads) is not dict):
        return {}
    try:
        sheets = locked_sheets(index)
        inspected = inspect_pocket(index, trace, draws, uploads)
    except (TypeError, ValueError, KeyError, AttributeError, OverflowError):
        return {}
    if (not isinstance(inspected, dict)
            or inspected.get("status") != "candidate"
            or not isinstance(inspected.get("tiles"), list)
            or not inspected["tiles"]):
        return {}

    by_draw = {}
    seen = set()
    try:
        for tile in inspected["tiles"]:
            if type(tile) is not dict:
                return {}
            draw = tile.get("draw")
            first = tile.get("first")
            sheet = tile.get("sheet")
            slot = tile.get("slot")
            crop = tile.get("crop")
            box = tile.get("box_px")
            if (type(draw) is not int or not 0 <= draw < len(draws)
                    or type(first) is not int or not 0 <= first < 65536
                    or first % 2
                    or not isinstance(sheet, str) or not isinstance(slot, str)
                    or not isinstance(crop, (list, tuple)) or len(crop) != 4
                    or any(type(n) is not int for n in crop)
                    or not isinstance(box, (list, tuple)) or len(box) != 4
                    or any(type(n) is not int for n in box)):
                return {}
            crop_tuple = tuple(crop)
            data = sheets.get(sheet)
            entry = data["crops"].get(crop_tuple) if data is not None else None
            if entry is None or slot not in entry["slots"]:
                return {}
            if (draw, first) in seen:
                return {}
            seen.add((draw, first))
            by_draw.setdefault(draw, []).append(tile)
    except (KeyError, TypeError, ValueError, AttributeError):
        return {}

    programs, textures, uniforms = {}, {}, {}
    state = None
    result = {}
    draw_number = 0
    try:
        for kind, args in records(trace):
            if kind == "texture":
                uid = args[0]
                if uid in textures:
                    return {}
                textures[uid] = args[1:]
            elif kind == "program":
                pid, shaders, attrs = args
                if pid in programs:
                    return {}
                names, slots_seen, valid_attrs = {}, set(), True
                for slot, name in attrs:
                    if (type(slot) is not int or not 0 <= slot < 16
                            or slot in slots_seen or name in names):
                        valid_attrs = False
                        break
                    slots_seen.add(slot)
                    names[name] = slot
                valid_shaders = (
                    tuple(stage for stage, _ in shaders) == _SHADER_STAGES
                    and tuple(digest(raw) for _, raw in shaders)
                    == hud_atlas.SPRITE_SHADER)
                programs[pid] = (valid_attrs and valid_shaders, names)
            elif kind == "state":
                state = args
                uniforms = {}
            elif kind == "uniform":
                pid, uniform_type, name, value = args
                uniform_key = (pid, name)
                if uniform_key in uniforms:
                    return {}
                uniforms[uniform_key] = (uniform_type, value)
            elif kind == "draw":
                if draw_number >= len(draws):
                    return {}
                if draw_number in by_draw:
                    pid, vertices, arrays = args
                    edits = _draw_edits(
                        draw_number, draws[draw_number], pid, vertices, arrays,
                        state, programs, uniforms, textures, sheets,
                        by_draw[draw_number])
                    if edits is None:
                        return {}
                    result.update(edits)
                draw_number += 1
        if draw_number != len(draws) or len(result) != len(inspected["tiles"]):
            return {}
        return result
    except (ValueError, TypeError, KeyError, IndexError, AttributeError,
            struct.error, OverflowError):
        return {}
