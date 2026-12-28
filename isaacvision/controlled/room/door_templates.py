"""Visually verify three doorways in the bounded small room.

The static path admits the three visible open-door appearances attested in
``probe-09`` frames 0/3 and ``resources-09`` frames 0..5:
``curse`` (spiked SelfSacrifice sheet), ``treasure``, and ``normal``. Here
``state="open"`` names a two-layer appearance shared with transition frames.
It cannot supply the protocol state. The check consumes the raw IVG1 stream and verifies
the actual texture payload, program, vertex attributes, texel coordinates,
visible ANM2 layers, projection transform, slot-oriented projected geometry,
non-overlap and snapshot binding.  It never derives type or state from
observation ``state``/``target``/``variant`` codes or asset filenames.

Mechanism evidence (``runs/decompiled``, v1.7.9b):
    * ``FUN_006dda40`` selects ``Door_01_NormalDoor`` by default,
      ``Door_02_TreasureRoomDoor`` when ``FUN_005b7550(4)`` is true
      (current/target RoomType 4 = Treasure), and
      ``Door_04_SelfSacrificeRoomDoor`` when ``FUN_005b7550(10)`` is true
      (current/target RoomType 10 = Curse).  RoomType 10 therefore maps to
      the schema value ``curse`` despite the asset name containing
      ``SelfSacrifice``.  Skin sheets swapped onto the normal door are not
      accepted here.
    * In the pinned assets, the final open animation frame renders exactly
      two visible layers: the open background crop (64, 0, 128, 48) and the
      frame crop (0, 0, 64, 48); the closed door-leaf layers are hidden.
      The template verifies this exact two-layer appearance from the trace
      data instead of trusting an animation name or numeric state code.
    * ``FUN_007b5a10``/``FUN_006daef0``/``FUN_006dd8a0``/``FUN_006dda40``
      define the 40-unit door grid, inward slot offset and rotated 64x48
      projected quad used for the slot/applicable-side check.

    ``inspect_window_doors`` additionally admits one measured four-layer
    appearance at a time. It verifies the unmodified ANM2 tracks, including
    changes in scale and offset, against the pinned full drawing sequence.

Unproven gaps:
    Other closed, locked, double-locked, cracked, barred, chained,
    blocked, secret-hole, theme-skin, second-slot and other room-type doors
    are intentionally unresolved.  This diagnostic candidate check does not
    certify ``AL-ROOM-02`` training labels, visible contribution or boxes.
"""

from __future__ import annotations

import re
import struct
from collections import Counter
from math import cos, floor, isfinite, radians, sin
from pathlib import Path

from ..capture.graphics import MAX_TRACE, records
from ..capture.segment import draw_groups
from ..io import digest, read
from . import door_edits, door_poses

__all__ = ["inspect_open_doors", "inspect_window_doors"]

_LOGICAL_VIEWPORT = (0, 0, 854, 480)
_STATE_TAIL = (1, 0, 0, 854, 480, 1, 771, 1, 771, 1028, 516, 516, 1, 1, 1, 1, 1)
_PROJECTION = (
    2 / 427, 0.0, 0.0, 0.0,
    0.0, 2 / 240, 0.0, 0.0,
    0.0, 0.0, -0.001, 0.0,
    -1.0, -1.0, 0.0, 1.0,
)
_FLOAT = 0x1406
_MAT4 = 0x8B5C
_SAMPLER_2D = 0x8B5E
_VERTEX_STAGE = 0x8B31
_FRAGMENT_STAGE = 0x8B30
_COLOROFFSET = (
    (35633, "fa8bb8488ef9368fbc683f83155c60fa45d3c6d22817835bb0b2eab6062f9a09"),
    (35632, "23d172985beb95687d968a4dc4780e074d5a2fe1e6d2b082651b56aaa10e5d47"),
)
_TEXTURE_SPEC = (0x1908, 0x2600, 0x2600, 0x812F, 0x812F)
_ATTRS = (
    (0, b"Position", 3),
    (1, b"Color", 4),
    (2, b"TexCoord", 2),
    (3, b"ColorizeIn", 4),
    (4, b"ColorOffsetIn", 3),
    (5, b"TextureSize", 2),
    (6, b"PixelationAmount", 1),
    (7, b"ClipPlane", 3),
)
_PROGRAM_ATTRS = tuple((slot, name) for slot, name, _ in _ATTRS)
_CORNERS = ((0, 0), (0, 1), (1, 0), (1, 1))
_INWARD = ((1, 0), (0, 1), (-1, 0), (0, -1))
_SLOTS = frozenset(door_poses.SLOTS)
_MAX_DRAWS = 8192
_MAX_PNG = 4 << 20
_MAX_ANM2 = 16 << 20
_HEX = re.compile(r"[0-9a-f]{64}\Z")
_UV_EPSILON = 1e-3
_GEOMETRY_EPSILON = 1e-3
_CONSTANT_EPSILON = 1e-6
_PROJECTION_EPSILON = 1e-7

# Each layer entry is the exact visible open-door ANM2 layer rectangle.
_OPEN_LAYERS = (
    {
        "role": "open_background",
        "crop": (64, 0, 128, 48),
        "width": 64,
        "height": 48,
        "x_pivot": 32,
        "y_pivot": 42,
        "x_position": 0,
        "y_position": 0,
        "x_scale": 100,
        "y_scale": 100,
    },
    {
        "role": "frame",
        "crop": (0, 0, 64, 48),
        "width": 64,
        "height": 48,
        "x_pivot": 32,
        "y_pivot": 42,
        "x_position": 0,
        "y_position": 0,
        "x_scale": 100,
        "y_scale": 100,
    },
)

_TEMPLATES = (
    {
        "type": "curse",
        "state": "open",
        "sheet": "gfx/grid/door_04_selfsacrificeroomdoor.png",
        "source_png": "resources/gfx/grid/door_04_selfsacrificeroomdoor.png",
        "source_png_sha256": "ef993a5cdb4ae370af683609374f507138dd9daa9ed72458a12573eacfb07be8",
        "source_anm2": "resources/gfx/grid/door_04_selfsacrificeroomdoor.anm2",
        "source_anm2_sha256": "96dbce6995f491dac44a35fc7e2b09792491a883b34f57196af77e054aab1757",
        "upload_size": (256, 256),
        "upload_sha256": "0aff7062ef713192326e089e10987c807a1f78e6aeb45032804e43eb92db8c78",
        "layers": _OPEN_LAYERS,
    },
    {
        "type": "treasure",
        "state": "open",
        "sheet": "gfx/grid/door_02_treasureroomdoor.png",
        "source_png": "resources/gfx/grid/door_02_treasureroomdoor.png",
        "source_png_sha256": "079dc003bef0366715b599bde1cc11387cfe91b372bb4ba2153c9475e52d75f1",
        "source_anm2": "resources/gfx/grid/door_02_treasureroomdoor.anm2",
        "source_anm2_sha256": "2473d281a78e111d1fe3193882d4937e018f4b78805b6208aca594a4e5644405",
        "upload_size": (256, 256),
        "upload_sha256": "1c7a8e1fca95bef9972287ac07e105c7ce6f09e54fe2bcc72bca5b37f8d5e97e",
        "layers": _OPEN_LAYERS,
    },
    {
        "type": "normal",
        "state": "open",
        "sheet": "gfx/grid/door_01_normaldoor.png",
        "source_png": "resources/gfx/grid/door_01_normaldoor.png",
        "source_png_sha256": "3b3034a697a737a2d5385f100375b0514756cab92a7831adfa18ca6559db7cb7",
        "source_anm2": "resources/gfx/grid/door_01_normaldoor.anm2",
        "source_anm2_sha256": "16a2118f5e514073d34882de25a67e7b327e9fcfb9b310f98f41b16e42abfb43",
        "upload_size": (256, 256),
        "upload_sha256": "47b564d6b800f2431406b2bb2ce4d95fa01f9853c9af3e477819b7151630c6e0",
        "layers": _OPEN_LAYERS,
    },
)


class _Reject(ValueError):
    """Internal rejection carrying one stable unresolved reason."""


def _number(value):
    if type(value) not in (int, float) or not -10000 <= value <= 10000:
        raise _Reject("invalid_door_coordinate")
    return value


def _anchor(slot, x, y, scroll):
    if type(slot) is not int or not 0 <= slot < 8:
        raise _Reject("invalid_door_slot")
    dx, dy = _INWARD[slot % 4]
    x, y = _number(x), _number(y)
    if x % 40 or y % 40:
        raise _Reject("invalid_door_grid_position")
    return (
        floor((44.5 + (x - 60) * 0.65) * 2 + 0.5) / 2 + scroll[0] + 15 * dx,
        floor((29 + (y - 140) * 0.65) * 2 + 0.5) / 2 + scroll[1] + 15 * dy,
    )


def _expected_corners(layer, anchor, slot):
    angle = radians(90 * ((slot % 4) - 1))
    c, s = cos(angle), sin(angle)
    width, height = layer["width"], layer["height"]
    px, py = layer["x_pivot"], layer["y_pivot"]
    tx, ty = layer["x_position"], layer["y_position"]
    sx, sy = layer["x_scale"], layer["y_scale"]
    corners = []
    for u, v in _CORNERS:
        a = tx + (u * width - px) * sx / 100
        b = ty + (v * height - py) * sy / 100
        corners.append((anchor[0] + c * a - s * b, anchor[1] + s * a + c * b))
    return tuple(corners)


def _verify_sources(game, templates):
    if not isinstance(game, Path):
        raise _Reject("invalid_game_directory")
    for template in templates:
        for key, hash_key, limit in (
            ("source_png", "source_png_sha256", _MAX_PNG),
            ("source_anm2", "source_anm2_sha256", _MAX_ANM2),
        ):
            try:
                data = read(game / template[key], limit)
            except (OSError, ValueError):
                raise _Reject("invalid_door_source_asset") from None
            if digest(data) != template[hash_key]:
                raise _Reject("door_source_asset_mismatch")


def _verify_uploads(uploads, templates):
    if not isinstance(uploads, dict):
        raise _Reject("invalid_uploads")
    for template in templates:
        key = (*template["upload_size"], template["upload_sha256"])
        aliases = uploads.get(key)
        if (not isinstance(aliases, (list, tuple)) or len(aliases) != 1
                or aliases[0] != template["sheet"]):
            raise _Reject("ambiguous_door_upload")
        matches = [k for k, v in uploads.items()
                   if isinstance(v, (list, tuple)) and template["sheet"] in v]
        if matches != [key]:
            raise _Reject("ambiguous_door_upload")


def _template_index(templates):
    index = {}
    for template in templates:
        key = (*template["upload_size"], template["upload_sha256"])
        if key in index:
            raise _Reject("ambiguous_door_template")
        index[key] = template
    return index


def _bind_observation(trace, obs):
    if type(trace) is not bytes or not 0 < len(trace) <= MAX_TRACE:
        raise _Reject("invalid_trace")
    if not isinstance(obs, dict):
        raise _Reject("invalid_observation")
    token = obs.get("bind_token")
    if not isinstance(token, str) or _HEX.fullmatch(token) is None:
        raise _Reject("invalid_bind_token")
    if len(trace) < 68 or trace[4:68] != token.encode("ascii"):
        raise _Reject("unbound_trace")
    if obs.get("binding") != "egl-swap-mailbox-v1":
        raise _Reject("unsupported_observation")
    if (type(obs.get("players")) is not int or obs["players"] != 1 or obs.get("greedy") is not False
            or obs.get("paused") is not False or obs.get("player_dead") is not False
            or obs.get("hud_visible") is not True):
        raise _Reject("unsupported_observation")
    return token


def _scan_trace(trace, draws):
    if not isinstance(draws, list) or not 0 < len(draws) <= _MAX_DRAWS:
        raise _Reject("invalid_draw_inventory")
    try:
        actual_draws = draw_groups(trace)
    except (ValueError, KeyError, struct.error, OverflowError):
        raise _Reject("invalid_trace") from None
    if actual_draws != draws:
        raise _Reject("draw_inventory_mismatch")

    textures, programs, events = {}, {}, []
    state, uniforms, bindings = None, {}, {}
    for kind, args in records(trace):
        if kind == "texture":
            uid, width, height, *rest, raw = args
            if uid in textures or len(rest) != 5:
                raise _Reject("duplicate_door_texture")
            textures[uid] = {
                "width": width,
                "height": height,
                "spec": tuple(rest),
                "raw": raw,
            }
        elif kind == "program":
            pid, shaders, attrs = args
            if pid in programs:
                raise _Reject("ambiguous_door_program")
            names, seen = {}, set()
            for slot, name in attrs:
                if slot in seen or name in names:
                    raise _Reject("ambiguous_door_program")
                seen.add(slot)
                names[name] = slot
            programs[pid] = {
                "stages": tuple(stage for stage, _ in shaders),
                "shaders": tuple(digest(source) for _, source in shaders),
                "attrs": tuple(attrs),
                "names": names,
            }
        elif kind == "state":
            state, uniforms, bindings = tuple(args), {}, {}
        elif kind == "uniform":
            pid, uniform_type, name, data = args
            if state is None:
                raise _Reject("uniform_before_state")
            key = (pid, name)
            if key in uniforms:
                raise _Reject("ambiguous_door_uniform")
            uniforms[key] = (uniform_type, data)
            if uniform_type == _SAMPLER_2D:
                if len(data) < 8:
                    raise _Reject("invalid_door_sampler")
                unit, texture = struct.unpack_from("<II", data)
                if texture not in textures:
                    raise _Reject("invalid_door_sampler")
                bindings[str(unit)] = texture
        elif kind == "draw":
            pid, vertices, arrays = args
            if state is None or len(events) >= len(draws):
                raise _Reject("draw_inventory_mismatch")
            events.append({
                "index": len(events),
                "program": pid,
                "vertices": vertices,
                "arrays": arrays,
                "state": state,
                "uniforms": dict(uniforms),
                "bindings": dict(bindings),
            })
    if len(events) != len(draws):
        raise _Reject("draw_inventory_mismatch")
    return textures, programs, events


def _verify_doors(doors, window):
    if not isinstance(doors, dict) or doors.get("status") != "matched":
        raise _Reject("door_geometry_unresolved")
    raw = doors.get("doors")
    if not isinstance(raw, list) or len(raw) != 3:
        raise _Reject("incomplete_door_geometry")
    result, slots, ranges = [], set(), []
    for door in raw:
        if not isinstance(door, dict) or door.get("status") != "matched":
            raise _Reject("incomplete_door_geometry")
        slot = door.get("slot")
        if type(slot) is not int or not 0 <= slot < 8 or slot in slots:
            raise _Reject("invalid_door_slot")
        slots.add(slot)
        door_ranges = door.get("ranges")
        count = 4 if window is not None and slot == window.slot else 2
        if not isinstance(door_ranges, list) or len(door_ranges) != count:
            raise _Reject("incomplete_open_door_layers")
        normalized = []
        for span in door_ranges:
            if (not isinstance(span, (list, tuple)) or len(span) != 3
                    or any(type(value) is not int for value in span)):
                raise _Reject("invalid_door_range")
            draw, first, count = span
            if draw < 0 or draw >= _MAX_DRAWS or first < 0 or first % 2 or count != 2:
                raise _Reject("invalid_door_range")
            normalized.append((draw, first, count))
            ranges.append((draw, first, count))
        result.append({"slot": slot, "ranges": normalized})
    if slots != _SLOTS:
        raise _Reject("unsupported_door_slots")
    if len(set(ranges)) != len(ranges):
        raise _Reject("overlapping_door_ranges")
    return result


def _verify_observation_doors(obs, slots):
    raw = obs.get("doors")
    if not isinstance(raw, list) or len(raw) != len(slots):
        raise _Reject("door_observation_mismatch")
    by_slot = {}
    for door in raw:
        if not isinstance(door, dict):
            raise _Reject("door_observation_mismatch")
        slot = door.get("slot")
        if type(slot) is not int or not 0 <= slot < 8 or slot in by_slot:
            raise _Reject("invalid_door_slot")
        # Only the grid position and slot feed the verified projection
        # formula; sprite, animation, state, target and variant are ignored.
        _number(door.get("x"))
        _number(door.get("y"))
        by_slot[slot] = (door["x"], door["y"])
    if set(by_slot) != set(slots):
        raise _Reject("door_observation_mismatch")
    return by_slot


def _constant(arrays, slot, values, vertices):
    attr = arrays.get(slot)
    width = len(values)
    if (attr is None or attr[:3] != (width, _FLOAT, 0)
            or len(attr[3]) != vertices * width * 4):
        raise _Reject("nonstandard_door_attributes")
    unpacked = struct.unpack(f"<{vertices * width}f", attr[3])
    for index in range(0, len(unpacked), width):
        if any(not isfinite(unpacked[index + offset])
               or abs(unpacked[index + offset] - values[offset]) > _CONSTANT_EPSILON
               for offset in range(width)):
            raise _Reject("nonstandard_door_attributes")


def _draw_geometry(event, template):
    vertices = event["vertices"]
    arrays = event["arrays"]
    if set(arrays) != {slot for slot, _, _ in _ATTRS}:
        raise _Reject("nonstandard_door_attributes")
    position = arrays.get(0)
    texcoord = arrays.get(2)
    if (position is None or position[:3] != (3, _FLOAT, 0)
            or len(position[3]) != vertices * 12
            or texcoord is None or texcoord[:3] != (2, _FLOAT, 0)
            or len(texcoord[3]) != vertices * 8):
        raise _Reject("nonstandard_door_attributes")
    width, height = template["upload_size"]
    for slot, values in (
        (1, (1.0, 1.0, 1.0, 1.0)),
        (3, (0.0, 0.0, 0.0, 0.0)),
        (4, (0.0, 0.0, 0.0)),
        (5, (float(width), float(height))),
        (6, (0.0,)),
        (7, (0.0, 0.0, 0.0)),
    ):
        _constant(arrays, slot, values, vertices)
    points = list(struct.iter_unpack("<3f", position[3]))
    texels = list(struct.iter_unpack("<2f", texcoord[3]))
    if (len(points) != vertices or len(texels) != vertices
            or not all(all(isfinite(value) for value in point) for point in points)
            or not all(all(isfinite(value) for value in uv) for uv in texels)):
        raise _Reject("nonstandard_door_attributes")
    return points, texels


def _validate_draw(event, draws, programs, textures, templates):
    index = event["index"]
    entry = draws[index]
    pid = event["program"]
    program = programs.get(pid)
    if (program is None
            or program["stages"] != (_VERTEX_STAGE, _FRAGMENT_STAGE)
            or program["shaders"] != tuple(source for _, source in _COLOROFFSET)
            or program["attrs"] != _PROGRAM_ATTRS):
        raise _Reject("unsupported_door_program")
    state = event["state"]
    if (len(state) != 18 or state[0] != entry.get("target")
            or state[1:] != _STATE_TAIL):
        raise _Reject("unsupported_door_state")
    transform = event["uniforms"].get((pid, b"Transform"))
    if (transform is None or transform[0] != _MAT4 or len(transform[1]) != 64):
        raise _Reject("unsupported_door_projection")
    matrix = struct.unpack("<16f", transform[1])
    if (not all(isfinite(value) for value in matrix)
            or any(abs(value - expected) > _PROJECTION_EPSILON
                   for value, expected in zip(matrix, _PROJECTION, strict=True))):
        raise _Reject("unsupported_door_projection")

    samplers = entry.get("samplers")
    if not isinstance(samplers, dict) or set(samplers) != {"0"}:
        raise _Reject("invalid_door_sampler")
    sampler = samplers["0"]
    if (not isinstance(sampler, dict)
            or type(sampler.get("texture")) is not int
            or type(sampler.get("width")) is not int
            or type(sampler.get("height")) is not int
            or not isinstance(sampler.get("rgba_sha256"), str)):
        raise _Reject("invalid_door_sampler")
    uniform_sampler = event["uniforms"].get((pid, b"Texture0"))
    if (uniform_sampler is None or uniform_sampler[0] != _SAMPLER_2D
            or len(uniform_sampler[1]) < 8):
        raise _Reject("invalid_door_sampler")
    unit, texture_id = struct.unpack_from("<II", uniform_sampler[1])
    if unit != 0 or texture_id != sampler["texture"]:
        raise _Reject("invalid_door_sampler")
    if event["bindings"] != {"0": texture_id}:
        raise _Reject("invalid_door_sampler")
    texture = textures.get(texture_id)
    if texture is None or texture["raw"] is None:
        raise _Reject("missing_door_payload")
    actual_key = (texture["width"], texture["height"], digest(texture["raw"]))
    if (sampler["width"], sampler["height"], sampler["rgba_sha256"]) != actual_key:
        raise _Reject("door_payload_mismatch")
    template = templates.get(actual_key)
    if template is None or texture["spec"] != _TEXTURE_SPEC:
        raise _Reject("unknown_door_appearance")
    points, texels = _draw_geometry(event, template)
    return template, points, texels


def _parse_quad(points, texels, first, upload_size):
    start = first * 3
    if (first < 0 or first % 2 or start + 6 > len(points)):
        raise _Reject("invalid_door_range")
    quad_points = points[start:start + 6]
    quad_texels = texels[start:start + 6]
    z = quad_points[0][2]
    if any(point[2] != z for point in quad_points):
        raise _Reject("unsupported_door_geometry")
    if (not all(all(isfinite(value) for value in point) for point in quad_points)
            or not all(all(isfinite(value) for value in uv) for uv in quad_texels)):
        raise _Reject("unsupported_door_geometry")
    width, height = upload_size
    scaled = [(u * width, v * height) for u, v in quad_texels]
    rounded = [(round(u), round(v)) for u, v in scaled]
    if any(abs(a - b) > _UV_EPSILON
           for pair, whole in zip(scaled, rounded, strict=True)
           for a, b in zip(pair, whole, strict=True)):
        raise _Reject("unsupported_door_uv")
    left, right = min(u for u, _ in rounded), max(u for u, _ in rounded)
    top, bottom = min(v for _, v in rounded), max(v for _, v in rounded)
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise _Reject("unsupported_door_uv")
    keys = [(left if not u else right, top if not v else bottom)
            for u, v in _CORNERS]
    positions = dict(zip(rounded, quad_points, strict=True))
    if (set(positions) != set(keys)
            or any(positions[key] != point for key, point in zip(rounded, quad_points, strict=True))):
        raise _Reject("unsupported_door_geometry")

    def winding(triangle):
        (x, y), (a, b), (c, d) = triangle
        return (a - x) * (d - y) - (b - y) * (c - x)

    if (winding(rounded[:3]) * winding(rounded[3:]) <= 0
            or set(rounded[:3]) & set(rounded[3:]) not in
            ({keys[0], keys[3]}, {keys[1], keys[2]})):
        raise _Reject("unsupported_door_geometry")
    corners = tuple(positions[key][:2] for key in keys)
    return (left, top, right, bottom), corners


def _boxes_overlap(first, second):
    ax0, ax1 = min(p[0] for p in first), max(p[0] for p in first)
    ay0, ay1 = min(p[1] for p in first), max(p[1] for p in first)
    bx0, bx1 = min(p[0] for p in second), max(p[0] for p in second)
    by0, by1 = min(p[1] for p in second), max(p[1] for p in second)
    return ax0 < bx1 and bx0 < ax1 and ay0 < by1 and by0 < ay1


def _shutters(game, window):
    pose, _ = door_edits.pose_groups(game, window.slot)[window.pose]
    if tuple(p[0] for p in pose) != (0, 1, 2, 3) or any(p[-1] != 255 for p in pose):
        raise _Reject("unexpected_door_layers")
    return tuple({"crop": (x, y, x + w, y + h), "width": w, "height": h,
                  "x_pivot": px, "y_pivot": py, "x_position": tx, "y_position": ty,
                  "x_scale": sx, "y_scale": sy}
                 for _, x, y, w, h, tx, ty, px, py, sx, sy, _ in pose)


def _inspect(game, trace, draws, obs, uploads, doors, *, window=None):
    token = _bind_observation(trace, obs)
    del token
    if not isinstance(game, Path):
        raise _Reject("invalid_game_directory")
    source = _TEMPLATES
    if window is not None:
        if door_poses.window(trace, draws) != window:
            raise _Reject("unverified_door_window")
        index = door_poses.SLOTS.index(window.slot)
        source = tuple({**t, "layers": _shutters(game, window), "state": "shutters"} if i == index
                       else t for i, t in enumerate(source))
    templates = _template_index(source)
    _verify_sources(game, _TEMPLATES)
    _verify_uploads(uploads, _TEMPLATES)
    candidates = _verify_doors(doors, window)
    by_slot = _verify_observation_doors(obs, [item["slot"] for item in candidates])
    scroll = (_number(obs.get("scroll_x")), _number(obs.get("scroll_y")))
    textures, programs, events = _scan_trace(trace, draws)

    draw_cache = {}
    matched = []
    claimed = Counter()
    depths = []
    targets = set()
    for candidate in sorted(candidates, key=lambda item: item["slot"]):
        slot = candidate["slot"]
        x, y = by_slot[slot]
        anchor = _anchor(slot, x, y, scroll)
        spans = sorted(candidate["ranges"])
        layers = None
        shutter = window is not None and window.slot == slot
        for layer_index, span in enumerate(spans):
            draw, first, count = span
            if draw >= len(events):
                raise _Reject("invalid_door_range")
            if draw not in draw_cache:
                event = events[draw]
                template, points, texels = _validate_draw(
                    event, draws, programs, textures, templates)
                draw_cache[draw] = (template, points, texels)
            else:
                template, points, texels = draw_cache[draw]
            if count != 2:
                raise _Reject("invalid_door_range")
            crop, corners = _parse_quad(points, texels, first, template["upload_size"])
            if layers is None:
                if template is not source[door_poses.SLOTS.index(slot)]:
                    raise _Reject("unexpected_door_template_for_slot")
                layers = template
            elif template is not layers:
                raise _Reject("mixed_door_layers")
            depths.append(points[first * 3][2])
            targets.add(events[draw]["state"][0])
            if layer_index >= len(template["layers"]):
                raise _Reject("unexpected_door_layer")
            layer = template["layers"][layer_index]
            if crop != tuple(layer["crop"]):
                raise _Reject("unsupported_door_layer")
            expected = _expected_corners(layer, anchor, slot)
            if shutter and slot == 3:
                expected = tuple(map(door_poses.snap, expected))
            if any(abs(actual[0] - wanted[0]) > _GEOMETRY_EPSILON
                   or abs(actual[1] - wanted[1]) > _GEOMETRY_EPSILON
                   for actual, wanted in zip(corners, expected, strict=True)):
                raise _Reject("unsupported_door_geometry")
            claimed[span] += 1
        if layers is None or len(spans) != len(layers["layers"]):
            raise _Reject("incomplete_open_door_layers")
        box_corners = _expected_corners(layers["layers"][0], anchor, slot)
        xs = [point[0] for point in box_corners]
        ys = [point[1] for point in box_corners]
        # Only a pinned window can extend past the left edge during the
        # measured squeeze. Its clipped final RGB is independently ablated.
        if not shutter and (min(xs) < 0 or max(xs) > _LOGICAL_VIEWPORT[2]
                            or min(ys) < 0 or max(ys) > _LOGICAL_VIEWPORT[3]):
            raise _Reject("door_outside_viewport")
        matched.append({
            "slot": slot,
            "type": layers["type"],
            "state": layers["state"],
            "ranges": [list(span) for span in spans],
            "corners": box_corners,
        })

    # Consecutive layers across the entire trio, including both shutters.
    # The static stacks may have zero, one or two preceding floor effects.
    starts = (5,) if window is not None else (5, 6, 7)
    if len(targets) != 1 or not any(tuple(depths) == door_poses.DEPTHS[i:i+len(depths)] for i in starts):
        raise _Reject("unsupported_door_depth_sequence")
    for left_index, left in enumerate(matched):
        for right in matched[left_index + 1:]:
            if _boxes_overlap(left["corners"], right["corners"]):
                raise _Reject("overlapping_door_geometry")
    for span, count in claimed.items():
        if count != 1:
            raise _Reject("overlapping_door_ranges")

    expected_spans = Counter()
    for event in events:
        index = event["index"]
        samplers = draws[index].get("samplers")
        if not isinstance(samplers, dict):
            continue
        uses_template = False
        for sampler in samplers.values():
            if (isinstance(sampler, dict)
                    and (sampler.get("width"), sampler.get("height"),
                         sampler.get("rgba_sha256")) in templates):
                uses_template = True
                break
        if not uses_template:
            continue
        if index not in draw_cache:
            try:
                _validate_draw(event, draws, programs, textures, templates)
            except _Reject:
                raise _Reject("unclaimed_door_geometry") from None
        vertices = event["vertices"]
        if vertices % 6:
            raise _Reject("unclaimed_door_geometry")
        for vertex in range(0, vertices, 6):
            expected_spans[(index, vertex // 3, 2)] += 1
    if claimed != expected_spans:
        raise _Reject("unclaimed_door_geometry")

    return {
        "status": "candidate",
        "reason": "door_window_templates_match" if window else "basic_room_open_door_templates_match",
        "doors": [
            {key: item[key] for key in ("slot", "type", "state", "ranges")}
            for item in matched
        ],
    }


def inspect_window_doors(game, trace, draws, obs, uploads, doors, window):
    """Verify exactly two open silhouettes and one calibrated shutter stack."""
    try:
        if window is None:
            raise _Reject("missing_door_window")
        return _inspect(game, trace, draws, obs, uploads, doors, window=window)
    except (ValueError, TypeError, KeyError, IndexError, OverflowError, OSError, struct.error):
        return {"status": "unresolved", "reason": "invalid_door_window", "doors": []}


def inspect_open_doors(game: Path, trace: bytes, draws: list, obs: dict,
                       uploads: dict, doors: dict) -> dict:
    """Confirm the visible open doors of the sealed three-door small room.

    The result is a strict visual-template candidate check only.  It binds the
    raw IVG1 stream to ``obs['bind_token']``, requires ``draws`` to equal the
    complete raw draw inventory, and checks each candidate range from
    ``doors.inspect_doors`` against the actual texture raw payload, shader and
    vertex attributes, texel-quad crop, both visible open-door layers, exact
    projection matrix, slot-dependent projected geometry and non-overlap.
    Observation ``doors[]`` sprite/animation/state/target/variant fields and
    asset filenames are deliberately ignored for semantic assignment.

    Args:
        game: Local v1.7.9b extracted game root containing the certified
            source PNG/ANM2 files under ``resources/gfx/grid``.
        trace: Bound raw IVG1 command stream for one pinned frame.
        draws: Exact draw inventory from ``segment.draw_groups(trace)``.
        obs: Same-frame ``offline_candidates`` observation dictionary.
        uploads: Exact RGBA upload index from ``assets.upload_index``.
        doors: Result dictionary returned by ``doors.inspect_doors`` for the
            same frame and arguments; used only for candidate slots/ranges.

    Returns:
        JSON-compatible dictionary with ``status`` (``"candidate"`` or
        ``"unresolved"``), a non-empty ``reason``, and ``doors`` ordered by
        slot.  Candidate items carry exactly ``slot``, ``type``, ``state`` and
        zero-based triangle ``ranges`` as ``[draw, first, 2]``.  Any failure
        returns an empty ``doors`` list.

    Notes:
        Only the three measured open appearances (``curse``, ``treasure``,
        ``normal``) on slots 0, 2 and 3 are accepted.  Closed/locked/barred or
        other skins, extra or missing layers, shared/overlapping ranges,
        unclaimed template-sheet quads, altered payload/UV/projection or
        snapshot mismatches reject without inferring any game flag.
    """
    try:
        return _inspect(game, trace, draws, obs, uploads, doors)
    except _Reject as exc:
        return {"status": "unresolved", "reason": exc.args[0], "doors": []}
    except (ValueError, TypeError, KeyError, IndexError, OverflowError,
            OSError, struct.error):
        return {"status": "unresolved", "reason": "invalid_door_input", "doors": []}
