"""Recover floor geometry from the supported v1.7.9b composition path."""

import struct

import numpy as np

from ..capture.graphics import records
from ..io import digest

FLOOR_VIEWPORT = (0, 0, 854, 480)
_LOGICAL_SIZE = (427, 240)
FLOOR_SURFACE = (1024, 512, 0x1908, 0x2600, 0x2600, 0x812F, 0x812F)
_INSET = 52
_BOTTOM_PAD = 26
_FLOAT = 0x1406
_SAMPLER_2D = 0x8B5E
_MAT4 = 0x8B5C
_COLOR_BUFFER_BIT = 0x4000
_COLOR_AND_DEPTH_BITS = 0x4100
_EPSILON = 1 / 8192  # Logical units/texels; accommodates recorded float32 UV rounding.

# Only these shader pairs have been checked for vertex placement, alpha and
# spatially unchanged output. The IDs in the trace are process-local.
_COLOROFFSET = ("fa8bb8488ef9368fbc683f83155c60fa45d3c6d22817835bb0b2eab6062f9a09",
                "23d172985beb95687d968a4dc4780e074d5a2fe1e6d2b082651b56aaa10e5d47")
FLOOR_COLORGRADE = ("fa11abb0184cda7a64884a5350b8fcde9692b0cc23e9a849d10d2ac6dec2b8d2",
               "4f9e10b98b75dcefb3a9818d9803b61dc829d07ea2f071ef01ee004be2a0d931")
FLOOR_GAMMA = ("9f3e8ee7dce476e6dd82e54530605080065d37329624953ebde304e6f56a1c93",
          "92c539a2f6b0bfad53890fefb3f299111fe9fb1ef0403f50c2dd75a3600bcbc5")
_WATER = ("eb50b596170872b4d3647f119a63f0dd170bd0f902881adc1700763568dececf",
          "caa2834f9ce7541ac3f1aff70618376cf8f0ca250f584677b64893e261dc374f")
FLOOR_OFFSCREEN = (0, 0, 780, 468)
# Measured dry narrow precomposed floors: the complete binary stencil is
# either the 130x364 vertical room at x[156,286) y[52,416) inside the
# FUN_0088fd90/FUN_00890160 surface, sampling x[52,390) y[52,442), or the
# 676x78 horizontal strip at x[52,728) y[104,182), sampling the original
# x[52,728) y[52,260) window. Only the measured 1:1 logical viewports are
# accepted, not other room widths, scales, colors or the offscreen water path.
_NARROW_BAND = (156, 52, 286, 416)
_NARROW_WINDOW = (52, 52, 390, 442)
_NARROW_VIEWPORTS = ((44.5, -150.5), (44.5, 29.0), (44.5, -153.0))
_HORIZONTAL_BAND = (52, 104, 728, 182)
_HORIZONTAL_WINDOW = (52, 52, 728, 260)
_HORIZONTAL_VIEWPORTS = ((43.5, 29.0), (-293.5, 29.0))

# FUN_007b0e80:2468-2488, FUN_007cad40:374-378,428-432. In the pinned
# coloroffset shader ColorizeIn changes RGB only. These uploads also occur
# without this tint, so neither an upload nor the tint supplies a room type.
_TINT = struct.pack("<4f", 1., .9, .8, .4)
_TINTED_SURFACES = {
    "18bc9503fc64bf3ef16d502fea1be8362916a9797198599145f33501cc91c6b4":
        "e3a15555b4647c8f7e1688af81230c6732819124614dd8d0d69aa7947706245c",
    "c00adfd54db1fdcb541c2b2bbf181963ce75315a7fb1f4daa3fea2badfc33afb":
        "6d2d9823e52b06c272b187fc692a8a8ce67c52265f78b942e3530754eeb3c371",
    "5f7bb8a146525f911d47bf572e491b64bf8103968299dfbf26c15a5aaeedfe0a":
        "8f4aaf6f19d2822cd384a6e5f7a10333360d79a4d7a0c82087dc2bd5caf92f63",
}


def tinted_wall_texture(colorize, floor_sha):
    """Return the paired wall upload for an exact floor tint, None for plain."""
    if colorize == (4, _FLOAT, 0, bytes(96)):
        return None
    if colorize != (4, _FLOAT, 0, _TINT * 6) or floor_sha not in _TINTED_SURFACES:
        raise ValueError("floor draw has unsupported color")
    return _TINTED_SURFACES[floor_sha]


def _transform(y, width=427, height=240):
    values = (2 / width, 0, 0, 0, 0, y * 2 / height, 0, 0, 0, 0, -.001, 0, -1, -y, 0, 1)
    return struct.unpack("<16f", struct.pack("<16f", *values))


FLOOR_ROOM_TRANSFORM = _transform(1)
FLOOR_SWAP_TRANSFORM = _transform(-1)
FLOOR_OFFSCREEN_TRANSFORM = _transform(1, *FLOOR_OFFSCREEN[2:])


def _vertices(arrays, slots, name, dimensions):
    attr = arrays.get(slots.get(name))
    if attr is None or attr[:3] != (dimensions, _FLOAT, 0):
        raise ValueError("unsupported " + name.decode() + " layout")
    values = np.frombuffer(attr[3], "<f4").reshape(6, dimensions)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite floor pipeline vertices")
    return values


def _quad(x0, y0, x1, y1):
    return ((x0, y0), (x0, y1), (x1, y0), (x1, y0), (x0, y1), (x1, y1))


def floor_bands(raw):
    # FUN_0088cdb0 allocates logical 780x468 floor and wall surfaces.
    # FUN_0088fd90/00890160 generate the floor separately. For the capture
    # paths below, its alpha stencil ends at the interior wall boundary.
    alpha = np.frombuffer(raw, np.uint8).reshape(512, 1024, 4)[:, :, 3]
    active = np.flatnonzero(alpha.any(axis=1))
    if not active.size or np.any((alpha != 0) & (alpha != 255)):
        raise ValueError("unsupported floor surface alpha")
    top, bottom = int(active[0]), int(active[-1]) + 1
    horizontal = (top, bottom) == (_HORIZONTAL_BAND[1], _HORIZONTAL_BAND[3])
    if not (top == _INSET and bottom in (234, 416) or horizontal):
        raise ValueError("unsupported floor surface alpha")
    changes = np.flatnonzero(np.any(alpha[top + 1:bottom] != alpha[top:bottom - 1], axis=1))
    seams = tuple(int(row) + top + 1 for row in changes)
    if seams not in ((), (234,)):
        raise ValueError("floor stencil has unsupported horizontal bands")
    bands = []
    for y0, y1 in zip((top, *seams), (*seams, bottom), strict=True):
        cols = np.flatnonzero(alpha[y0])
        if not cols.size or cols[-1] - cols[0] + 1 != cols.size:
            raise ValueError("floor stencil has holes or disconnected spans")
        bands.append((int(cols[0]), y0, int(cols[-1]) + 1, y1))
    spans = {(x0, x1) for x0, _, x1, _ in bands}
    if horizontal:
        valid = bands == [_HORIZONTAL_BAND]
    elif len(bands) == 1:
        valid = spans <= {(52, 390), (52, 728)} or bands == [_NARROW_BAND]
    else:
        valid = (52, 728) in spans and bool(spans & {(52, 390), (390, 728)})
    if not valid:
        raise ValueError("floor stencil does not match the supported surface boundaries")
    return bands


def _floor_geometry(raw, arrays, slots, *, offscreen=False, tinted=False):
    for name, values in ((b"Color", (1, 1, 1, 1)),
                         (b"ColorOffsetIn", (0, 0, 0)), (b"TextureSize", (1024, 512)),
                         (b"PixelationAmount", (0,)), (b"ClipPlane", (0, 0, 0))):
        if not np.all(_vertices(arrays, slots, name, len(values)) == values):
            raise ValueError("floor draw has unsupported color, clipping or sampling")

    bands = floor_bands(raw)
    narrow = bands == [_NARROW_BAND]
    horizontal = bands == [_HORIZONTAL_BAND]
    if (narrow or horizontal) and offscreen:
        raise ValueError("unsupported offscreen floor stencil")
    if narrow:
        window = _NARROW_WINDOW
    elif horizontal:
        window = _HORIZONTAL_WINDOW
    else:
        right = max(band[2] for band in bands)
        bottom = bands[-1][3]
        window = (_INSET, _INSET, right, bottom + _BOTTOM_PAD)
    # FUN_007cad40 calls FUN_00899970 for the precomposed floor with the
    # current render offset; FUN_0089a080/00899580 draw the walls separately.
    # The capture's floor quad includes 26 transparent texels below the floor.
    uv = _vertices(arrays, slots, b"TexCoord", 2) * FLOOR_SURFACE[:2]
    if not np.allclose(uv, _quad(*window), rtol=0, atol=_EPSILON):
        raise ValueError("floor quad does not sample the complete surface")
    xyz = _vertices(arrays, slots, b"Position", 3)
    x, y = map(float, xyz[0, :2])
    if tinted and (offscreen or bands != [(52, 52, 390, 234)] or (x, y) != (44.5, 29.)):
        raise ValueError("unmeasured tinted floor viewport")
    screen_x, screen_y = x - _INSET, y - _INSET
    quad = _quad(x, y, screen_x + window[2], screen_y + window[3])
    if not np.all(xyz[:, 2] == -1) or not np.allclose(xyz[:, :2], quad, rtol=0, atol=_EPSILON):
        raise ValueError("floor positions are not a translated, unwarped quad")
    if narrow and not any(abs(x - ox) <= _EPSILON and abs(y - oy) <= _EPSILON
                          for ox, oy in _NARROW_VIEWPORTS):
        raise ValueError("narrow floor uses an unmeasured viewport")
    if horizontal and not any(abs(x - ox) <= _EPSILON and abs(y - oy) <= _EPSILON
                              for ox, oy in _HORIZONTAL_VIEWPORTS):
        raise ValueError("horizontal narrow floor uses an unmeasured viewport")
    if offscreen:
        if screen_x != 0 or screen_y != 0 or bands != [(52, 52, 390, 234)]:
            raise ValueError("unsupported offscreen floor stencil")
        return None
    return _outline(bands, screen_x, screen_y)


def _outline(bands, screen_x, screen_y):

    width, height = _LOGICAL_SIZE
    clipped = []
    for x0, y0, x1, y1 in bands:
        left, top = max(0, screen_x + x0), max(0, screen_y + y0)
        right, bottom = min(width, screen_x + x1), min(height, screen_y + y1)
        if left < right and top < bottom:
            clipped.append((left, top, right, bottom))
    if not clipped:
        raise ValueError("floor has no positive-area intersection with the viewport")
    left, top, right, bottom = clipped[0]
    outline = [(left, top), (right, top)]
    if len(clipped) == 1:
        outline.extend(((right, bottom), (left, bottom)))
    else:
        lower_left, seam, lower_right, lower_bottom = clipped[1]
        if right != lower_right:
            outline.extend(((right, seam), (lower_right, seam)))
        outline.extend(((lower_right, lower_bottom), (lower_left, lower_bottom)))
        if left != lower_left:
            outline.extend(((lower_left, seam), (left, seam)))
    return [{"x": x / width, "y": y / height} for x, y in outline]


def _water_offset(arrays, slots):
    # FUN_007dbfe0 draws the floor into a separate 780x468 viewport.
    # FUN_007cad40 -> FUN_007dca10 projects the interior (without the padded
    # bottom edge). The fragment shader refracts texture samples but cannot
    # extend or shrink the rasterized quad. No water direction is inferred.
    uv = _vertices(arrays, slots, b"TexCoord", 2) * FLOOR_SURFACE[:2]
    xyz = _vertices(arrays, slots, b"Position", 3)
    interior = np.asarray(_quad(52, 52, 390, 234))
    offset = xyz[0, :2].astype(float) - interior[0]
    if (not np.allclose(uv, interior, rtol=0, atol=_EPSILON)
            or not np.all(xyz[:, 2] == -1)
            or not np.allclose(xyz[:, :2], interior + offset, rtol=0, atol=_EPSILON)
            or not np.all(_vertices(arrays, slots, b"TextureSize", 2) == FLOOR_SURFACE[:2])
            or np.any(_vertices(arrays, slots, b"PixelationAmount", 1))
            or np.any(_vertices(arrays, slots, b"CurrentDir", 2))):
        raise ValueError("unsupported water surface projection")
    return offset.tolist()


def _check_copy(arrays, slots):
    width, height = _LOGICAL_SIZE
    xyz = _vertices(arrays, slots, b"Position", 3)
    uv = _vertices(arrays, slots, b"TexCoord", 2) * FLOOR_SURFACE[:2]
    if (not np.all(xyz[:, 2] == -1) or not np.array_equal(xyz[:, :2], _quad(0, 0, width, height))
            or not np.array_equal(uv, _quad(0, 0, *FLOOR_VIEWPORT[2:]))):
        raise ValueError("postprocess is not an aligned, full-viewport copy")


def _inspect(trace, draws):
    textures, programs, uniforms = {}, {}, {}
    fresh, surfaces = set(), {}
    index, candidate = 0, None
    state = water = None
    tinted = False
    for kind, args in records(trace):
        if kind == "texture":
            texture, *spec, pixels = args
            if texture in textures:
                raise ValueError("duplicate floor pipeline texture")
            textures[texture] = tuple(spec), pixels
        elif kind == "program":
            pid, shaders, attrs = args
            slots = {name: slot for slot, name in attrs}
            if pid in programs or len(slots) != len(attrs) or len(dict(attrs)) != len(attrs):
                raise ValueError("ambiguous floor pipeline program")
            stages = tuple(stage for stage, _ in shaders)
            programs[pid] = (tuple(digest(src) for _, src in shaders)
                             if stages == (0x8B31, 0x8B30) else (), slots)
        elif kind == "state":
            state = args
            target = state[0]
            if target and (target not in textures or textures[target][1] is not None):
                raise ValueError("invalid floor pipeline render target")
            uniforms = {}
        elif kind == "uniform":
            pid, uniform, name, data = args
            key = pid, name
            if key in uniforms:
                raise ValueError("duplicate floor pipeline uniform")
            uniforms[key] = (uniform, data)
        elif kind == "clear":
            if state is None:
                raise ValueError("clear without floor pipeline state")
            target = state[0]
            if args[0] & _COLOR_AND_DEPTH_BITS:
                fresh.discard(target)
            if args[0] & _COLOR_BUFFER_BIT:
                surfaces.pop(target, None)
            if (args[0] & _COLOR_AND_DEPTH_BITS) == _COLOR_AND_DEPTH_BITS and args[-1] == 0:
                fresh.add(target)
        elif kind == "draw":
            pid, count, arrays = args
            if state is None or pid not in programs or index >= len(draws):
                raise ValueError("draw outside the recorded floor inventory")
            target = state[0]
            entry = draws[index]
            if (not isinstance(entry, dict) or entry.get("id") != f"draw-{index}"
                    or (entry.get("program"), entry.get("target"), entry.get("triangles"))
                    != (pid, target, count // 3)):
                raise ValueError("draw inventory does not match the floor stream")
            draw = index
            index += 1
            # Only the known floor and viewport transfer stages use these
            # states. Later floor occluders are deliberately not segmented.
            shader, slots = programs[pid]
            first = target in fresh
            fresh.discard(target)
            if target == 0:
                surfaces.pop(target, None)
            # Track even unknown consumers so a later copy cannot silently
            # accept the result of an unverified spatial pass.
            inputs = {}
            for (program, _), (uniform, data) in uniforms.items():
                if program == pid and uniform == _SAMPLER_2D:
                    texture, = struct.unpack_from("<I", data, 4)
                    if texture in surfaces:
                        inputs[texture] = surfaces[texture]
            if inputs:
                surfaces[target] = ("unverified", None)
            offscreen = shader == _COLOROFFSET and state[2:6] == FLOOR_OFFSCREEN
            viewport = FLOOR_OFFSCREEN if offscreen else FLOOR_VIEWPORT
            blend = 771 if shader == _WATER else 0
            if (shader not in (_COLOROFFSET, FLOOR_COLORGRADE, FLOOR_GAMMA, _WATER) or count != 6
                    or state[2:10] != (*viewport, 1, blend, 1, blend)):
                continue
            sampler_kind, sampler = uniforms.get((pid, b"Texture0"), (None, None))
            if sampler_kind != _SAMPLER_2D:
                raise ValueError("missing floor pipeline sampler")
            unit, texture = struct.unpack_from("<2I", sampler)
            if unit != 0 or texture not in textures or texture == target:
                raise ValueError("invalid floor pipeline sampler")
            spec, pixels = textures[texture]
            if target and textures.get(target) != (FLOOR_SURFACE, None):
                continue
            if spec != FLOOR_SURFACE:
                continue
            sampler_entry = entry.get("samplers")
            if not isinstance(sampler_entry, dict) or sampler_entry != {
                "0": {"texture": texture, "width": 1024, "height": 512,
                      "rgba_sha256": digest(pixels) if pixels is not None else None}
            }:
                raise ValueError("sampler inventory does not match the floor stream")
            transform_kind, matrix = uniforms.get((pid, b"Transform"), (None, None))
            if transform_kind != _MAT4:
                raise ValueError("missing floor pipeline transform")
            swap = shader == FLOOR_GAMMA
            cull = 0x0405 if swap else 0x0404
            transform = FLOOR_OFFSCREEN_TRANSFORM if offscreen else FLOOR_SWAP_TRANSFORM if swap else FLOOR_ROOM_TRANSFORM
            if (bool(state[1]) == swap or state[10:] != (cull, 0x204, 0x204, 1, 1, 1, 1, 1)
                    or struct.unpack("<16f", matrix) != transform):
                raise ValueError("unsupported floor pipeline transform or render state")
            if shader == _COLOROFFSET and target and pixels is not None:
                if not first or candidate is not None:
                    raise ValueError("floor draw does not uniquely start the room surface")
                tinted = tinted_wall_texture(
                    arrays.get(slots.get(b"ColorizeIn")), sampler_entry["0"]["rgba_sha256"]) is not None
                outline = _floor_geometry(pixels, arrays, slots, offscreen=offscreen, tinted=tinted)
                candidate = draw, outline
                surfaces[target] = ("offscreen" if offscreen else "room", candidate)
            elif shader == _WATER:
                if (water is not None or candidate is None or not target or pixels is not None
                        or inputs.get(texture) != ("offscreen", candidate)):
                    raise ValueError("unverified water surface input")
                offset = _water_offset(arrays, slots)
                water = {"source": texture, "target": target, "draw": draw, "offset": offset}
                candidate = candidate[0], _outline([(52, 52, 390, 234)], *offset)
                surfaces[target] = ("room", candidate)
            elif shader != _COLOROFFSET and first and pixels is None and bool(target) != swap:
                source = inputs.get(texture)
                expected = "graded" if swap else "room"
                if source is not None and source[0] == expected:
                    _check_copy(arrays, slots)
                    surfaces[target] = ("presented" if swap else "graded", source[1])
    if index != len(draws):
        raise ValueError("draw inventory has extra entries")
    if candidate is None:
        raise ValueError("no supported precomposed floor surface in the room viewport")
    if surfaces.get(0) != ("presented", candidate):
        raise ValueError("floor has no verified transfer to the final viewport")
    return *candidate, water, tinted


def inspect_floor(trace: bytes, draws: list, obs: dict) -> dict:
    """Return current-viewport floor geometry evidence for one bound IVG1 frame.

    ``draw`` is the zero-based index in ``segment.draw_groups(trace)``. A
    match covers the two geometry fields only and does not certify the room
    task or replace the caller's independent replays and frame gates.
    """
    try:
        token = obs.get("bind_token") if isinstance(obs, dict) else None
        if (not isinstance(trace, bytes) or not isinstance(token, str)
                or len(token) != 64 or trace[4:68] != token.encode("utf-8")):
            raise ValueError("floor observation is not bound to the draw stream")
        if not isinstance(draws, list) or not 0 < len(draws) <= 8192:
            raise ValueError("invalid floor draw inventory")
        draw, outline, water, tinted = _inspect(trace, draws)
    except ValueError as error:
        return {"status": "unresolved", "draw": None, "floor_box": None,
                "floor_outline": None, "reason": str(error)}
    x = [point["x"] for point in outline]
    y = [point["y"] for point in outline]
    return {"status": "matched", "draw": draw, "water_transfer": water,
            **({"colorize_in": list(struct.unpack("<4f", _TINT))} if tinted else {}),
            "floor_box": {"x_min": min(x), "x_max": max(x), "y_min": min(y), "y_max": max(y)},
            "floor_outline": outline, "reason": "precomposed floor stencil in the current viewport"}
