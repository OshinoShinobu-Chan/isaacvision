"""Shared projection and draw validation for controlled HUD atlas checks.

The helpers only validate recorded atlas geometry, program identity, sampler
binding and fixed logical-to-480p projection.  Atlas-specific parsing and
layout policy stay in the calling modules.
"""

from __future__ import annotations

import struct
from math import isclose, isfinite

from ..io import digest
from ..replay.materials import SPRITE_SHADER
from ..room.doors import project_quad
from ..visual.assets import asset_name

__all__ = [
    "HUD_VIEWPORT",
    "MAX_ALIASES",
    "MAX_TILES",
    "AtlasError",
    "add_program",
    "draw_inventory",
    "program_slots",
    "projected_box",
    "quad_geometry",
    "single_sampler",
    "uniform_matrix",
    "upload_aliases",
    "vertex_layout",
]

MAX_ALIASES = 256
MAX_TILES = 4096
HUD_VIEWPORT = (0, 0, 854, 480)
# 427x240 logical coordinates map exactly to the 854x480 HUD frame.
_PROJECTION = (
    2 / 427, 0, 0, 0,
    0, 2 / 240, 0, 0,
    0, 0, -0.001, 0,
    -1, -1, 0, 1,
)
_FLOAT = 0x1406
_SAMPLER_2D = 0x8B5E
_MAT4 = 0x8B5C
_VERTEX_STAGE = 0x8B31
_FRAGMENT_STAGE = 0x8B30
_TINY = 1e-3


class AtlasError(ValueError):
    """Signal that a HUD layer cannot be resolved from this presentation.

    Notes:
        Only malformed or unverified layer evidence should produce this error.

    Attributes:
        args (tuple[str]): One stable reason code for the diagnostic report.
    """


def upload_aliases(uploads: dict, key: tuple[int, int, str]):
    if key not in uploads:
        return None, "unknown_upload"
    raw = uploads[key]
    if not isinstance(raw, (list, tuple)) or not raw or len(raw) > MAX_ALIASES:
        return None, "invalid_upload"
    try:
        aliases = tuple(sorted({asset_name(name, ".png") for name in raw}))
    except (TypeError, ValueError):
        return None, "invalid_upload"
    if not aliases:
        return None, "unknown_upload"
    return aliases, None


def add_program(programs: dict, pid, shaders, attrs) -> None:
    """Store one validated program entry without accepting duplicate ids."""
    if pid in programs:
        raise AtlasError("ambiguous_program")
    names = {}
    slots_seen = set()
    valid_attrs = True
    for slot, name in attrs:
        if slot in slots_seen or name in names:
            valid_attrs = False
            break
        slots_seen.add(slot)
        names[name] = slot
    valid_shaders = (tuple(kind for kind, _ in shaders) == (_VERTEX_STAGE, _FRAGMENT_STAGE)
                     and tuple(digest(data) for _, data in shaders) == SPRITE_SHADER)
    programs[pid] = (valid_attrs and valid_shaders, names)


def program_slots(programs: dict, pid):
    program = programs.get(pid)
    if program is None or not program[0]:
        raise AtlasError("unsupported_program")
    slots = program[1]
    if b"Position" not in slots or b"TexCoord" not in slots:
        raise AtlasError("unsupported_program")
    return slots


def draw_inventory(entry, number, pid, vertices, state):
    if not isinstance(entry, dict):
        raise AtlasError("invalid_draw_inventory")
    if "id" in entry and entry["id"] != f"draw-{number}":
        raise AtlasError("draw_inventory_mismatch")
    if "program" in entry and entry["program"] != pid:
        raise AtlasError("draw_inventory_mismatch")
    if "triangles" in entry and entry["triangles"] != vertices // 3:
        raise AtlasError("draw_inventory_mismatch")
    if state is not None and "target" in entry and entry["target"] != state[0]:
        raise AtlasError("draw_inventory_mismatch")
    samplers = entry.get("samplers")
    if not isinstance(samplers, dict):
        raise AtlasError("invalid_draw_inventory")
    for unit, sampler in samplers.items():
        if not isinstance(unit, str) or not isinstance(sampler, dict):
            raise AtlasError("invalid_draw_inventory")
    return samplers


def single_sampler(entry):
    samplers = entry["samplers"]
    if len(samplers) != 1 or "0" not in samplers:
        raise AtlasError("mixed_draw")
    sampler = samplers["0"]
    if not isinstance(sampler, dict):
        raise AtlasError("mixed_draw")
    return sampler


def project(matrix, point):
    x, y, z = point
    clip_x = matrix[0] * x + matrix[4] * y + matrix[8] * z + matrix[12]
    clip_y = matrix[1] * x + matrix[5] * y + matrix[9] * z + matrix[13]
    clip_w = matrix[3] * x + matrix[7] * y + matrix[11] * z + matrix[15]
    if not all(isfinite(value) for value in (clip_x, clip_y, clip_w)) or abs(clip_w) <= 1e-12:
        raise AtlasError("unsupported_projection")
    return ((clip_x / clip_w + 1) * 854 / 2,
            (clip_y / clip_w + 1) * 480 / 2)


def rounded_pixel(matrix, point):
    x, y = project(matrix, point)
    ix, iy = round(x), round(y)
    if abs(x - ix) > _TINY or abs(y - iy) > _TINY:
        raise AtlasError("invalid_projection")
    return int(ix), int(iy)


def projected_box(matrix, positions, points, crop):
    all_corners = [rounded_pixel(matrix, point) for point in positions]
    xs = sorted({x for x, _ in all_corners})
    ys = sorted({y for _, y in all_corners})
    if len(xs) != 2 or len(ys) != 2:
        raise AtlasError("invalid_projection")
    left, right = xs
    top, bottom = ys
    # doors._quad returns corners ordered (u,v) = (0,0),(0,1),(1,0),(1,1).
    expected = [(left, top), (left, bottom), (right, top), (right, bottom)]
    z = positions[0][2]
    projected = [rounded_pixel(matrix, (*point, z)) for point in points]
    if projected != expected:
        raise AtlasError("invalid_projection")
    if (right - left != 2 * (crop[2] - crop[0])
            or bottom - top != 2 * (crop[3] - crop[1])):
        raise AtlasError("invalid_projection")
    return left, top, right, bottom


def uniform_matrix(uniforms: dict, pid, sampler):
    transform = uniforms.get((pid, b"Transform"))
    if transform is None or transform[0] != _MAT4 or len(transform[1]) != 64:
        raise AtlasError("unsupported_projection")
    matrix = struct.unpack("<16f", transform[1])
    if (not all(isfinite(value) for value in matrix)
            or any(not isclose(a, b, rel_tol=0, abs_tol=1e-7)
                   for a, b in zip(matrix, _PROJECTION))):
        raise AtlasError("unsupported_projection")
    texture = uniforms.get((pid, b"Texture0"))
    if texture is None or texture[0] != _SAMPLER_2D or len(texture[1]) < 8:
        raise AtlasError("invalid_sampler")
    unit, texture_id = struct.unpack_from("<II", texture[1])
    if unit != 0 or texture_id != sampler.get("texture"):
        raise AtlasError("invalid_sampler")
    return matrix


def vertex_layout(arrays: dict, slots: dict, vertices: int, max_quads: int = MAX_TILES):
    pos_attr = arrays.get(slots[b"Position"])
    uv_attr = arrays.get(slots[b"TexCoord"])
    if (pos_attr is None or uv_attr is None
            or pos_attr[:3] != (3, _FLOAT, 0)
            or uv_attr[:3] != (2, _FLOAT, 0)
            or len(pos_attr[3]) != vertices * 12
            or len(uv_attr[3]) != vertices * 8
            or vertices <= 0 or vertices % 6):
        raise AtlasError("invalid_vertex_layout")
    quads = vertices // 6
    if quads > max_quads:
        raise AtlasError("excessive_quads")
    return pos_attr[3], uv_attr[3], quads


def quad_geometry(pos_data: bytes, uv_data: bytes, quad_no: int, width: int, height: int):
    start = quad_no * 6
    positions = list(struct.iter_unpack(
        "<3f", pos_data[start * 12:(start + 6) * 12]))
    texels = list(struct.iter_unpack(
        "<2f", uv_data[start * 8:(start + 6) * 8]))
    if len(positions) != 6 or len(texels) != 6:
        raise AtlasError("invalid_vertex_layout")
    result = project_quad(positions, texels, width, height)
    if result is None:
        raise AtlasError("invalid_quad")
    crop, points = result
    return positions, crop, points
