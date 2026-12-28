"""Advertise exact UV-only replacements for static UI heart atlas quads.

Only the locked v1.7.9b ``resources-dlc3/gfx/ui/ui_hearts.png`` atlas is
recognized.  The atlas is 112x64 in source pixels and is uploaded as a padded
128x64 premultiplied RGBA texture; its 24 static single-layer crops come from
``gfx/ui/ui_hearts.anm2``.  Candidate mappings are descriptive UV requests,
never training labels or gameplay interpretations.
"""

from __future__ import annotations

import struct

from ...replay.atlas_edits import atlas_quad
from ..hud_atlas import (
    HUD_VIEWPORT,
    AtlasError,
    draw_inventory,
    program_slots,
    projected_box,
    quad_geometry,
    single_sampler,
    uniform_matrix,
    vertex_layout,
)

__all__ = ["heart_edits"]

# gfx/ui/ui_hearts.png is padded and premultiplied before upload (FUN_009a0e10).
_UPLOAD_SHA256 = "4c178a512cc882002ac4b9dc6bfa26f4bcf12a8dec7354cbd8c3c1f2250bc445"
_SOURCE_SIZE = (112, 64)
_UPLOAD_SIZE = (128, 64)
_UPLOAD_KEY = (*_UPLOAD_SIZE, _UPLOAD_SHA256)
# gfx/ui/ui_hearts.anm2: 24 single-layer static animations, locked by SHA-256
# f69effd564d55174dde2d48980a84a78ad5054dd65c7c289d95bbcd35808ec65.
_CROPS = {
    "BlackHeartFull": (32, 16, 48, 32),
    "BlackHeartHalf": (48, 16, 64, 32),
    "BlueHeartFull": (0, 16, 16, 32),
    "BlueHeartHalf": (16, 16, 32, 32),
    "BoneHeartEmpty": (96, 32, 112, 48),
    "BoneHeartFull": (64, 32, 80, 48),
    "BoneHeartHalf": (80, 32, 96, 48),
    "BrokenCoinHeart": (48, 32, 64, 48),
    "BrokenHeart": (96, 48, 112, 64),
    "CoinEmpty": (96, 0, 112, 16),
    "CoinHeartFull": (80, 0, 96, 16),
    "CoinHeartHalf": (80, 16, 96, 32),
    "CurseHeart": (0, 32, 32, 64),
    "EmptyHeart": (32, 0, 48, 16),
    "GoldHeartOverlay": (64, 16, 80, 32),
    "HolyMantle": (32, 32, 48, 48),
    "RedHeartFull": (0, 0, 16, 16),
    "RedHeartHalf": (16, 0, 32, 16),
    "RottenBoneHeartFull": (64, 48, 80, 64),
    "RottenBoneHeartHalf": (80, 48, 96, 64),
    "RottenHeartFull": (32, 48, 48, 64),
    "RottenHeartHalf": (48, 48, 64, 64),
    "WhiteHeartHalf": (48, 0, 64, 16),
    "WhiteHeartOverlay": (64, 0, 80, 16),
}
_CROP_BOXES = frozenset(_CROPS.values())
_BY_SIZE = {
    size: tuple(sorted(name for name, box in _CROPS.items()
                       if (box[2] - box[0], box[3] - box[1]) == size))
    for size in sorted({(box[2] - box[0], box[3] - box[1])
                        for box in _CROPS.values()})
}
_MAX_DRAWS = 16384
_MAX_QUADS = 4096


def _check_locked_table() -> None:
    if len(_CROPS) != 24 or len(set(_CROPS.values())) != 24:
        raise ValueError("invalid locked heart crop table")
    for left, top, right, bottom in _CROPS.values():
        if not (0 <= left < right <= _SOURCE_SIZE[0]
                and 0 <= top < bottom <= _SOURCE_SIZE[1]):
            raise ValueError("locked heart crop exceeds source atlas")


_check_locked_table()


def _draw_edits(number, entry, pid, vertices, arrays, state, programs,
                uniforms, textures, key):
    try:
        sampler = single_sampler(entry)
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
        if tuple(texture[:7]) != (*key[:2], 6408, 9728, 9728, 33071, 33071):
            return None
        pixels = texture[7]
        if not isinstance(pixels, bytes):
            return None
        from ...io import digest
        if digest(pixels) != key[2]:
            return None
        slots = program_slots(programs, pid)
        if set(arrays) != set(slots.values()):
            return None
        matrix = uniform_matrix(uniforms, pid, sampler)
        pos_data, uv_data, quads = vertex_layout(
            arrays, slots, vertices, _MAX_QUADS)
    except (AtlasError, KeyError, TypeError, ValueError, struct.error):
        return None

    size = (key[0], key[1])
    crops = []
    tile_size = None
    for quad_no in range(quads):
        try:
            positions, crop, points = quad_geometry(
                pos_data, uv_data, quad_no, *size)
            if crop not in _CROP_BOXES:
                return None
            if uv_data[quad_no * 48:quad_no * 48 + 48] != atlas_quad(size, crop):
                return None
            projected_box(matrix, positions, points, crop)
        except (AtlasError, ValueError, struct.error):
            return None
        current = (crop[2] - crop[0], crop[3] - crop[1])
        if tile_size is None:
            tile_size = current
        elif current != tile_size:
            # A single draw mixing standard tile sizes is not addressed as one
            # standard layer; leave all of its slots without candidates.
            return None
        crops.append(crop)

    if not crops or tile_size is None:
        return None
    names = _BY_SIZE.get(tile_size)
    if not names:
        return None
    result = {}
    for quad_no, crop in enumerate(crops):
        first = quad_no * 2
        result[(number, first)] = {
            f"heart-{name}": {
                "uv": [number, first, slots[b"TexCoord"]],
                "size": [size[0], size[1]],
                "original": list(crop),
                "replacement": list(_CROPS[name]),
            }
            for name in names
        }
    return result


def heart_edits(trace: bytes, draws: list) -> dict:
    """Return isolated same-size static heart UV candidates for one trace.

    Each returned key is the addressable triangle pair ``(draw, first)`` and
    maps candidate names ``heart-<animation>`` to ``atlas_edits.uv_edit``
    request dictionaries.  The request ``size`` is the padded 128x64 upload
    size because recorded UVs are normalized against that upload; crop boxes
    are source-atlas pixels inside the locked 112x64 atlas.  A 16x16 slot gets
    all 23 same-size crops and never the 32x32 ``CurseHeart``; a 32x32
    ``CurseHeart`` slot gets only that same-size crop.  Cross-size candidates
    are excluded because a UV-only edit would change texel density.

    Args:
        trace: Recorded IVG1 draw stream for one presentation.
        draws: Exact draw inventory matching the trace, from
            ``segment.draw_groups``.

    Returns:
        A deterministic mapping from ``(draw, first)`` to candidate requests,
        or ``{}`` for malformed input, inventory mismatch or any draw that is
        not a standard single-sampler heart sprite layer.

    Notes:
        Only exact ``_SPRITE`` programs, exact 128x64 heart upload identity,
        standard 854x480 viewport and projection, six-vertex two-triangle
        quads, exact original UV bytes for a locked crop, and projected
        pixel-aligned geometry are admitted.  If any quad in a relevant draw
        is malformed, unrecognized or has a different tile size, the entire
        draw is skipped conservatively.  No labels or gameplay state are read.
    """
    if (type(trace) is not bytes or not isinstance(draws, list)
            or len(draws) > _MAX_DRAWS):
        return {}
    if any(not isinstance(entry, dict)
           or not isinstance(entry.get("samplers"), dict) for entry in draws):
        return {}
    if not any(isinstance(t, dict) and t.get("rgba_sha256") == _UPLOAD_KEY[2]
               for draw in draws for t in draw["samplers"].values()):
        return {}

    from ...capture.graphics import records
    from ...io import digest
    from ...replay.materials import SPRITE_SHADER

    key = _UPLOAD_KEY
    if (not isinstance(key, tuple) or len(key) != 3
            or type(key[0]) is not int or type(key[1]) is not int
            or not 0 < key[0] <= 4096 or not 0 < key[1] <= 4096
            or not isinstance(key[2], str)):
        return {}
    if (not isinstance(SPRITE_SHADER, tuple) or len(SPRITE_SHADER) != 2
            or any(not isinstance(value, str) for value in SPRITE_SHADER)):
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
                    programs[pid] = None
                    continue
                names, seen, valid_attrs = {}, set(), True
                for slot, name in attrs:
                    if (type(slot) is not int or not 0 <= slot < 16
                            or slot in seen or name in names):
                        valid_attrs = False
                        break
                    seen.add(slot)
                    names[name] = slot
                valid_shaders = (
                    tuple(stage for stage, _ in shaders) == (0x8B31, 0x8B30)
                    and tuple(digest(raw) for _, raw in shaders) == SPRITE_SHADER)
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
                pid, vertices, arrays = args
                try:
                    samplers = draw_inventory(
                        draws[draw_number], draw_number, pid, vertices, state)
                except (AtlasError, KeyError, TypeError, AttributeError):
                    return {}
                relevant = any(
                    (sampler.get("width"), sampler.get("height"),
                     sampler.get("rgba_sha256")) == key
                    for sampler in samplers.values())
                if relevant:
                    edit = _draw_edits(
                        draw_number, draws[draw_number], pid, vertices, arrays,
                        state, programs, uniforms, textures, key)
                    if edit is not None:
                        result.update(edit)
                draw_number += 1
        if draw_number != len(draws):
            return {}
        return result
    except (ValueError, TypeError, KeyError, IndexError, AttributeError,
            struct.error, OverflowError):
        return {}
