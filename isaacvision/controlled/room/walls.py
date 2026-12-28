"""Recover the visible boundary of a measured dry room from its wall strips.

The check consumes the verified floor evidence and material report for one
bound IVG1 frame, then independently validates the single wall-surface draw and
its projected quads. Supported layouts are the measured four-wall room and
specific three-sided views clipped at a vertical or horizontal boundary.
This does not identify the shape or extent of the unseen part of a room.
"""

from __future__ import annotations

import re
import struct
from math import isfinite

from ..capture.graphics import records
from ..io import digest
from ..replay.materials import SPRITE_SHADER
from ..replay.validation import matches_json
from . import scroll_walls
from .floor import tinted_wall_texture

__all__ = ["FLOOR_BOX", "FLOOR_OUTLINE", "inspect_walls"]

_LOGICAL = (427, 240)
_VIEWPORT = (854, 480)
_FLOAT = 0x1406
_SAMPLER_2D = 0x8B5E
_MAT4 = 0x8B5C
_VERTEX_STAGE = 0x8B31
_FRAGMENT_STAGE = 0x8B30
_TEXTURE_SPEC = (1024, 512, 0x1908, 0x2600, 0x2600, 0x812F, 0x812F)
_TEXTURE_SIZE = (1024, 512)
_EPSILON = 1 / 8192
_SHA = re.compile(r"[0-9a-f]{64}")
_MAX_DRAWS = 8192
_MAX_TRIANGLES = 65536

# Exact small-room camera transform from FUN_007cad40 and the measured 480p
# logical viewport.  Values are kept as recorded float32 components.
_TRANSFORM = struct.unpack(
    "<16f",
    struct.pack(
        "<16f",
        2 / _LOGICAL[0], 0, 0, 0,
        0, 2 / _LOGICAL[1], 0, 0,
        0, 0, -0.001, 0,
        -1, -1, 0, 1,
    ),
)

# Interior room bounds and the 52-logical-unit wall strips around it.  The
# wall surface is sampled from a 1024x512 atlas whose used region is 442x286
# texels (52-texel border around the 338x182 floor interior).
FLOOR_BOX = {
    "x_min": 44.5 / _LOGICAL[0],
    "x_max": 382.5 / _LOGICAL[0],
    "y_min": 29.0 / _LOGICAL[1],
    "y_max": 211.0 / _LOGICAL[1],
}
FLOOR_OUTLINE = [
    {"x": FLOOR_BOX["x_min"], "y": FLOOR_BOX["y_min"]},
    {"x": FLOOR_BOX["x_max"], "y": FLOOR_BOX["y_min"]},
    {"x": FLOOR_BOX["x_max"], "y": FLOOR_BOX["y_max"]},
    {"x": FLOOR_BOX["x_min"], "y": FLOOR_BOX["y_max"]},
]
_SIDES = ("left", "right", "up", "down")
_WALLS = (
    # side, x0, y0, x1, y1, u0, v0, u1, v1 (logical positions and texels)
    ("left", -7.5, -23.0, 44.5, 263.0, 0.0, 0.0, 52.0, 286.0),
    ("right", 382.5, -23.0, 434.5, 263.0, 390.0, 0.0, 442.0, 286.0),
    ("up", 44.5, -23.0, 382.5, 29.0, 52.0, 0.0, 390.0, 52.0),
    ("down", 44.5, 211.0, 382.5, 263.0, 52.0, 234.0, 390.0, 286.0),
)
# Lower viewport: both side strips continue above the image, and the
# bottom strip uses the last 52 texels of the 468-high precomposed surface.
_LOWER = (
    ("left", -7.5, -205., 44.5, 263., 0., 0., 52., 468.),
    ("right", 382.5, -205., 434.5, 263., 390., 0., 442., 468.),
    ("down", 44.5, 211., 382.5, 263., 52., 416., 390., 468.),
)
# Measured narrow vertical precomposed rooms. FUN_0088cdb0 allocates the
# 780x468 wall surface and FUN_0089a080 emits the visible strips for this
# layout. The 130x364 interior occupies x[156,286) y[52,416), with visible
# 52-unit strips at x[104,156), x[286,338) and the exposed horizontal edge at
# v[0,52) or v[416,468). Only the two measured viewports reported by
# floor.inspect_floor are accepted; other scroll positions, widths and unseen
# edges are rejected.
_NARROW_BOX = {
    "x_min": 148.5 / _LOGICAL[0],
    "x_max": 278.5 / _LOGICAL[0],
}
_NARROW_LOWER_BOX = {**_NARROW_BOX, "y_min": 0.0, "y_max": 213.5 / _LOGICAL[1]}
_NARROW_UPPER_BOX = {**_NARROW_BOX, "y_min": 29.0 / _LOGICAL[1], "y_max": 1.0}
_NARROW_LOWER = (
    ("left", 96.5, -202.5, 148.5, 265.5, 104.0, 0.0, 156.0, 468.0),
    ("right", 278.5, -202.5, 330.5, 265.5, 286.0, 0.0, 338.0, 468.0),
    ("down", 148.5, 213.5, 278.5, 265.5, 156.0, 416.0, 286.0, 468.0),
)
_NARROW_UPPER = (
    ("left", 96.5, -23.0, 148.5, 445.0, 104.0, 0.0, 156.0, 468.0),
    ("right", 278.5, -23.0, 330.5, 445.0, 286.0, 0.0, 338.0, 468.0),
    ("up", 148.5, -23.0, 278.5, 29.0, 156.0, 0.0, 286.0, 52.0),
)
_NARROW_REASON = "narrow_room_visible_walls"
_CLIPPED_BOX = {**FLOOR_BOX, "y_min": 0.0}
_CLIPPED_OUTLINE = [
    {"x": FLOOR_OUTLINE[0]["x"], "y": 0.0},
    {"x": FLOOR_OUTLINE[1]["x"], "y": 0.0},
    {"x": FLOOR_OUTLINE[2]["x"], "y": FLOOR_OUTLINE[2]["y"]},
    {"x": FLOOR_OUTLINE[3]["x"], "y": FLOOR_OUTLINE[3]["y"]},
]
_NARROW_LOWER_OUTLINE = [
    {"x": _NARROW_BOX["x_min"], "y": _NARROW_LOWER_BOX["y_min"]},
    {"x": _NARROW_BOX["x_max"], "y": _NARROW_LOWER_BOX["y_min"]},
    {"x": _NARROW_BOX["x_max"], "y": _NARROW_LOWER_BOX["y_max"]},
    {"x": _NARROW_BOX["x_min"], "y": _NARROW_LOWER_BOX["y_max"]},
]
_NARROW_UPPER_OUTLINE = [
    {"x": _NARROW_BOX["x_min"], "y": _NARROW_UPPER_BOX["y_min"]},
    {"x": _NARROW_BOX["x_max"], "y": _NARROW_UPPER_BOX["y_min"]},
    {"x": _NARROW_BOX["x_max"], "y": _NARROW_UPPER_BOX["y_max"]},
    {"x": _NARROW_BOX["x_min"], "y": _NARROW_UPPER_BOX["y_max"]},
]
# Layout identity, expected outline, wall quads and reason for the floor geometry.
_FLOOR_LAYOUTS = (
    (FLOOR_BOX, FLOOR_OUTLINE, _WALLS, "basic_room_closed_four_walls"),
    (_CLIPPED_BOX, _CLIPPED_OUTLINE, _LOWER, "upper_edge_clipped"),
    (_NARROW_LOWER_BOX, _NARROW_LOWER_OUTLINE, _NARROW_LOWER, _NARROW_REASON),
    (_NARROW_UPPER_BOX, _NARROW_UPPER_OUTLINE, _NARROW_UPPER, _NARROW_REASON),
)
_REQUIRED_ATTRS = (
    b"Position", b"Color", b"TexCoord", b"ColorizeIn", b"ColorOffsetIn",
    b"TextureSize", b"PixelationAmount", b"ClipPlane",
)
_CONSTANTS = (
    (b"Color", (1.0, 1.0, 1.0, 1.0)),
    (b"ColorizeIn", (0.0, 0.0, 0.0, 0.0)),
    (b"ColorOffsetIn", (0.0, 0.0, 0.0)),
    (b"TextureSize", (1024.0, 512.0)),
    (b"PixelationAmount", (0.0,)),
    (b"ClipPlane", (0.0, 0.0, 0.0)),
)
_STATE_TAIL = (1, 0, 0, 854, 480, 1, 771, 1, 771, 1028, 516, 516, 1, 1, 1, 1, 1)


class _Reject(ValueError):
    """Internal rejection carrying one stable unresolved reason."""


def _quad(x0, y0, x1, y1):
    return ((x0, y0), (x0, y1), (x1, y0), (x1, y0), (x0, y1), (x1, y1))


def _number(value):
    return type(value) in (int, float) and isfinite(value)


def _project(matrix, point):
    x, y, z = point
    clip_x = matrix[0] * x + matrix[4] * y + matrix[8] * z + matrix[12]
    clip_y = matrix[1] * x + matrix[5] * y + matrix[9] * z + matrix[13]
    clip_z = matrix[2] * x + matrix[6] * y + matrix[10] * z + matrix[14]
    clip_w = matrix[3] * x + matrix[7] * y + matrix[11] * z + matrix[15]
    if (not all(isfinite(value) for value in (clip_x, clip_y, clip_z, clip_w))
            or clip_w <= 0 or abs(clip_z) > clip_w):
        raise _Reject("unsupported_wall_projection")
    return ((clip_x / clip_w + 1) * _VIEWPORT[0] / 2,
            (clip_y / clip_w + 1) * _VIEWPORT[1] / 2)


def _floor_inputs(floor, materials, draw_count):
    if not isinstance(floor, dict) or floor.get("status") != "matched":
        raise _Reject("floor_not_matched")
    if floor.get("water_transfer") is not None:
        raise _Reject("floor_water_transfer")
    floor_draw = floor.get("draw")
    if (type(floor_draw) is not int or not 0 <= floor_draw < draw_count):
        raise _Reject("invalid_floor_draw")
    box = floor.get("floor_box")
    if not isinstance(box, dict) or set(box) != set(FLOOR_BOX):
        raise _Reject("unsupported_floor_geometry")
    if any(not _number(box[key]) for key in FLOOR_BOX):
        raise _Reject("unsupported_floor_geometry")
    pin = None
    for expected_box, expected_outline, layout, reason in _FLOOR_LAYOUTS:
        if all(abs(box[key] - expected_box[key]) <= 1e-9 for key in FLOOR_BOX):
            break
    else:
        match = scroll_walls.match(floor)
        if match is None:
            raise _Reject("unsupported_floor_geometry")
        layout, pin = match
        reason = scroll_walls.REASON
        expected_outline = floor["floor_outline"]
    outline = floor.get("floor_outline")
    if not isinstance(outline, list) or len(outline) != len(expected_outline):
        raise _Reject("unsupported_floor_geometry")
    for point, expected in zip(outline, expected_outline, strict=True):
        if (not isinstance(point, dict) or set(point) != {"x", "y"}
                or not _number(point.get("x")) or not _number(point.get("y"))
                or abs(point["x"] - expected["x"]) > 1e-9
                or abs(point["y"] - expected["y"]) > 1e-9):
            raise _Reject("unsupported_floor_geometry")

    if (not isinstance(materials, dict)
            or not isinstance(materials.get("draws"), list)
            or len(materials["draws"]) != draw_count):
        raise _Reject("material_report_mismatch")
    candidates = []
    for index, entries in enumerate(materials["draws"]):
        if not isinstance(entries, list):
            raise _Reject("material_report_mismatch")
        for source in entries:
            if not isinstance(source, dict) or not isinstance(source.get("kind"), str):
                raise _Reject("material_report_mismatch")
            if source["kind"] == "wall_surface_candidate":
                candidates.append((index, len(entries)))
    if not candidates:
        raise _Reject("no_wall_surface_candidate")
    if len(candidates) != 1:
        raise _Reject("multiple_wall_surfaces")
    wall_draw, sources = candidates[0]
    if sources != 1:
        raise _Reject("mixed_wall_draw")
    if wall_draw == floor_draw:
        raise _Reject("wall_floor_draw_identity")
    return wall_draw, layout, reason, pin


def _scan(trace, draws, floor, wall_draw):
    floor_draw = floor["draw"]
    textures, specs, programs = {}, {}, {}
    state, bindings, uniforms = None, {}, {}
    floor_target = wall_event = paired_wall = None
    number = total = 0
    for kind, args in records(trace):
        if kind == "texture":
            texture, width, height, *spec, pixels = args
            if texture in textures:
                raise _Reject("duplicate_texture")
            textures[texture] = {
                "texture": texture,
                "width": width,
                "height": height,
                "rgba_sha256": digest(pixels) if pixels is not None else None,
            }
            specs[texture] = (width, height, *spec)
        elif kind == "program":
            pid, shaders, attrs = args
            if pid in programs:
                raise _Reject("ambiguous_program")
            slots, seen = {}, set()
            for slot, name in attrs:
                if slot in seen or name in slots:
                    raise _Reject("ambiguous_program")
                seen.add(slot)
                slots[name] = slot
            programs[pid] = {
                "stages": tuple(stage for stage, _ in shaders),
                "shaders": tuple(digest(raw) for _, raw in shaders),
                "slots": slots,
            }
        elif kind == "state":
            state, bindings, uniforms = args, {}, {}
        elif kind == "uniform":
            pid, uniform_type, name, data = args
            key = (pid, name)
            if key in uniforms:
                raise _Reject("duplicate_uniform")
            uniforms[key] = (uniform_type, data)
            if uniform_type == _SAMPLER_2D:
                if len(data) < 8:
                    raise _Reject("invalid_wall_sampler")
                unit, texture = struct.unpack_from("<2I", data)
                if texture not in textures:
                    raise _Reject("invalid_wall_sampler")
                bindings[str(unit)] = textures[texture]
        elif kind == "draw":
            if number >= len(draws):
                raise _Reject("draw_inventory_mismatch")
            pid, vertices, arrays = args
            total += vertices // 3
            if state is None or total > _MAX_TRIANGLES:
                raise _Reject("draw_inventory_mismatch")
            target = state[0]
            entry = {
                "id": f"draw-{number}",
                "program": pid,
                "target": target,
                "samplers": dict(bindings),
                "triangles": vertices // 3,
            }
            if not matches_json(draws[number], entry):
                raise _Reject("draw_inventory_mismatch")
            if number == floor_draw:
                floor_target = target
                program = programs[pid]
                if (program["stages"] != (_VERTEX_STAGE, _FRAGMENT_STAGE)
                        or program["shaders"] != SPRITE_SHADER or vertices != 6):
                    raise _Reject("unsupported_floor_draw")
                # The same upload can be presented with or without a tint.
                # Recheck the trace before using the supplied floor evidence.
                attr = arrays.get(program["slots"].get(b"ColorizeIn"))
                paired_wall = tinted_wall_texture(attr, bindings["0"]["rgba_sha256"])
                if (("colorize_in" in floor) != (paired_wall is not None)
                        or paired_wall is not None and not matches_json(
                            floor["colorize_in"], list(struct.unpack_from("<4f", attr[3])))):
                    raise _Reject("floor_tint_mismatch")
            if number == wall_draw:
                wall_event = {
                    "pid": pid,
                    "vertices": vertices,
                    "arrays": arrays,
                    "state": state,
                    "uniforms": dict(uniforms),
                    "target": target,
                }
            number += 1
    if number != len(draws) or floor_target is None or wall_event is None:
        raise _Reject("draw_inventory_mismatch")
    if not (type(floor_target) is int and floor_target > 0
            and wall_event["target"] == floor_target):
        raise _Reject("wall_target_mismatch")
    if floor_draw >= wall_draw:
        raise _Reject("wall_order_mismatch")
    return textures, specs, programs, paired_wall, wall_event


def _constant(arrays, slots, name, values, vertices):
    attr = arrays.get(slots.get(name))
    width = len(values)
    if attr != (width, _FLOAT, 0, struct.pack(f"<{width}f", *values) * vertices):
        raise _Reject("nonstandard_wall_attributes")


def _wall_quads(draws, wall_draw, event, program, textures, specs, layout, paired_wall):
    pid = event["pid"]
    if (program.get("stages") != (_VERTEX_STAGE, _FRAGMENT_STAGE)
            or program.get("shaders") != tuple(SPRITE_SHADER)):
        raise _Reject("unsupported_wall_program")
    slots = program["slots"]
    if any(name not in slots for name in _REQUIRED_ATTRS):
        raise _Reject("unsupported_wall_program")

    state = event["state"]
    if (len(state) != 18 or state[0] != event["target"]
            or tuple(state[1:]) != _STATE_TAIL):
        raise _Reject("unsupported_wall_state")

    transform = event["uniforms"].get((pid, b"Transform"))
    if (transform is None or transform[0] != _MAT4 or len(transform[1]) != 64):
        raise _Reject("unsupported_wall_transform")
    matrix = struct.unpack("<16f", transform[1])
    if not all(isfinite(value) for value in matrix) or matrix != _TRANSFORM:
        raise _Reject("unsupported_wall_transform")

    sampler_uniform = event["uniforms"].get((pid, b"Texture0"))
    if (sampler_uniform is None or sampler_uniform[0] != _SAMPLER_2D
            or len(sampler_uniform[1]) < 8):
        raise _Reject("invalid_wall_sampler")
    unit, texture = struct.unpack_from("<2I", sampler_uniform[1])
    if unit != 0:
        raise _Reject("invalid_wall_sampler")
    samplers = draws[wall_draw].get("samplers")
    if not isinstance(samplers, dict) or len(samplers) != 1 or set(samplers) != {"0"}:
        raise _Reject("mixed_wall_draw")
    sampler = samplers["0"]
    if (not isinstance(sampler, dict)
            or sampler.get("texture") != texture
            or sampler.get("width") != _TEXTURE_SIZE[0]
            or sampler.get("height") != _TEXTURE_SIZE[1]
            or not (sampler.get("rgba_sha256") is None
                    or isinstance(sampler.get("rgba_sha256"), str)
                    and _SHA.fullmatch(sampler["rgba_sha256"]))):
        raise _Reject("invalid_wall_sampler")
    if texture not in textures or specs.get(texture) != _TEXTURE_SPEC:
        raise _Reject("invalid_wall_texture")
    if sampler.get("rgba_sha256") != textures[texture].get("rgba_sha256"):
        raise _Reject("invalid_wall_texture")

    if event["vertices"] != 6 * len(layout) or draws[wall_draw].get("triangles") != 2 * len(layout):
        raise _Reject("incomplete_walls")
    vertices = event["vertices"]
    arrays = event["arrays"]
    position = arrays.get(slots.get(b"Position"))
    texcoord = arrays.get(slots.get(b"TexCoord"))
    if (position is None or position[:3] != (3, _FLOAT, 0)
            or len(position[3]) != vertices * 12
            or texcoord is None or texcoord[:3] != (2, _FLOAT, 0)
            or len(texcoord[3]) != vertices * 8):
        raise _Reject("nonstandard_wall_attributes")
    positions = list(struct.iter_unpack("<3f", position[3]))
    texels = list(struct.iter_unpack("<2f", texcoord[3]))
    if (not all(all(isfinite(v) for v in point) for point in positions)
            or not all(all(isfinite(v) for v in point) for point in texels)):
        raise _Reject("nonstandard_wall_attributes")
    for name, values in _CONSTANTS:
        if name == b"ColorizeIn" and paired_wall is not None:
            expected = struct.pack("<4f", 1., .9, .8, .5) * vertices
            if (layout is not _WALLS or sampler["rgba_sha256"] != paired_wall
                    or arrays.get(slots[name]) != (4, _FLOAT, 0, expected)):
                raise _Reject("unverified_tinted_wall_pair")
        else:
            _constant(arrays, slots, name, values, vertices)

    found = {}
    width, height = _TEXTURE_SIZE
    for quad_index in range(len(layout)):
        start = quad_index * 6
        q_pos = positions[start:start + 6]
        q_uv = [(u * width, v * height) for u, v in texels[start:start + 6]]
        if len(q_pos) != 6 or len(q_uv) != 6:
            raise _Reject("incomplete_walls")
        z = q_pos[0][2]
        if any(point[2] != z for point in q_pos):
            raise _Reject("misaligned_wall_geometry")
        matches = []
        for side, x0, y0, x1, y1, u0, v0, u1, v1 in layout:
            expected_pos = _quad(x0, y0, x1, y1)
            expected_uv = _quad(u0, v0, u1, v1)
            if (all(abs(q_pos[i][0] - expected_pos[i][0]) <= _EPSILON
                    and abs(q_pos[i][1] - expected_pos[i][1]) <= _EPSILON
                    for i in range(6))
                    and all(abs(q_uv[i][0] - expected_uv[i][0]) <= 1e-4
                            and abs(q_uv[i][1] - expected_uv[i][1]) <= 1e-4
                            for i in range(6))):
                matches.append(side)
        if len(matches) != 1:
            raise _Reject("misaligned_wall_geometry")
        side = matches[0]
        if side in found:
            raise _Reject("duplicate_wall_side")
        projected = [_project(matrix, point) for point in q_pos]
        xs, ys = [x for x, _ in projected], [y for _, y in projected]
        left, right = min(xs), max(xs)
        top, bottom = min(ys), max(ys)
        box = [round(left), round(top), round(right), round(bottom)]
        if any(abs(value - rounded) > 1e-3
               for value, rounded in zip((left, top, right, bottom), box, strict=True)):
            raise _Reject("unsupported_wall_projection")
        found[side] = {
            "side": side,
            "draw": wall_draw,
            "first": quad_index * 2,
            "box": box,
        }
    sides = [spec[0] for spec in layout]
    if set(found) != set(sides):
        raise _Reject("incomplete_walls")
    return [found[side] for side in sides]


def _closed(walls, floor_box, layout, *, scrolling=False):
    floor_px = [
        round(floor_box["x_min"] * _LOGICAL[0] * 2),
        round(floor_box["y_min"] * _LOGICAL[1] * 2),
        round(floor_box["x_max"] * _LOGICAL[0] * 2),
        round(floor_box["y_max"] * _LOGICAL[1] * 2),
    ]
    if scrolling:
        return scroll_walls.closed(walls, floor_px)
    by_side = {wall["side"]: wall["box"] for wall in walls}
    left, right, up, down = (by_side.get(side) for side in _SIDES)
    floor_left, floor_top, floor_right, floor_bottom = floor_px
    if layout is _LOWER:
        return (
            up is None and down is not None
            and floor_top == 0 and left[1] == right[1] < 0
            and left[2] == down[0] == floor_left
            and right[0] == down[2] == floor_right
            and down[1] == floor_bottom and left[3] == right[3] == down[3]
        )
    if layout is _NARROW_LOWER:
        return (
            up is None and down is not None
            and floor_top == 0
            and left[0] < floor_left < floor_right < right[2]
            and left[1] == right[1] < 0
            and left[2] == down[0] == floor_left
            and right[0] == down[2] == floor_right
            and down[1] == floor_bottom
            and left[3] == right[3] == down[3] > floor_bottom
        )
    if layout is _NARROW_UPPER:
        return (
            down is None and up is not None
            and floor_bottom == _VIEWPORT[1]
            and left[0] < floor_left < floor_right < right[2]
            and left[1] == right[1] == up[1] < 0
            and up[0] == left[2] == floor_left
            and up[2] == right[0] == floor_right
            and up[3] == floor_top < floor_bottom < left[3] == right[3]
        )
    if layout is not _WALLS or any(
            value is None for value in (left, right, up, down)):
        return False
    return (
        left[0] < floor_left < floor_right < right[2]
        and up[1] < floor_top < floor_bottom < down[3]
        and left[2] == up[0] == down[0] == floor_left
        and right[0] == up[2] == down[2] == floor_right
        and up[3] == floor_top
        and down[1] == floor_bottom
        and left[1] == right[1] == up[1]
        and left[3] == right[3] == down[3]
    )


def inspect_walls(trace: bytes, draws: list, floor: dict, materials: dict) -> dict:
    """Validate the visible wall projection against the clipped floor polygon.

    Args:
        trace: Bound IVG1 draw stream for one presentation.
        draws: Exact draw inventory matching ``trace`` from ``segment.draw_groups``.
        floor: Floor evidence from ``floor.inspect_floor`` for the same frame.
        materials: Material report from ``materials.material_report`` for the
            same frame, used only to locate the single wall-surface draw.

    Returns:
        JSON-compatible mapping with ``status`` (``"candidate"`` or
        ``"unresolved"``), a non-empty ``reason`` and ``walls``.  Candidate
        results are ordered left, right, up (when visible), down (when visible);
        each has ``side``, source ``draw``, first triangle index ``first`` and
        unclipped 854x480 projected ``box`` ``[left, top, right, bottom]``.
        Unresolved results carry an empty ``walls`` list.

    Notes:
        A clip requires the measured pair of long walls and the single
        transverse strip. The additional scrolling views require a bound
        floor and wall draw pair. Room shape, door arrays, room identifiers, requested
        scenes and observed entity values are never consulted.  The result is
        geometric evidence only and does not emit a room label, training
        eligibility or certification.
    """
    try:
        if (type(trace) is not bytes or not isinstance(draws, list)
                or not 0 < len(draws) <= _MAX_DRAWS):
            raise _Reject("invalid_input")
        wall_draw, layout, reason, pin = _floor_inputs(
            floor, materials, len(draws))
        if pin is not None and not scroll_walls.paired(trace, draws, floor, wall_draw, pin):
            raise _Reject("unverified_scrolling_surfaces")
        textures, specs, programs, paired_wall, event = _scan(
            trace, draws, floor, wall_draw)
        program = programs.get(event["pid"])
        if program is None:
            raise _Reject("unsupported_wall_program")
        walls = _wall_quads(
            draws, wall_draw, event, program, textures, specs, layout, paired_wall)
        if not _closed(walls, floor["floor_box"], layout, scrolling=pin is not None):
            raise _Reject("walls_do_not_close_floor")
        return {
            "status": "candidate",
            "reason": reason,
            "walls": walls,
        }
    except _Reject as exc:
        return {"status": "unresolved", "reason": exc.args[0], "walls": []}
    except (ValueError, TypeError, KeyError, IndexError, OverflowError, struct.error):
        return {"status": "unresolved", "reason": "invalid_trace", "walls": []}
