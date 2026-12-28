"""Validate measured persistent Isaac and type-9 projectile shadow primitives.

This module only recognizes the bounded shadow layer observed in the sealed
``probe-09`` frames 0/3, ``resources-09`` captures and the v1.7.9b
``load-probe-11``/``window-17``/``probe-16``/``pilot-check-20`` stationary
player plus type-9.0.0 projectile and type-4.0.0 bomb branch.  It verifies the single shadow material upload, the isolated shadow
render target, the source match against observed stationary Isaac,
type-9.0.0 projectile and type-4.0.0 bomb entities, and the projected
final-frame boxes.  It emits candidate evidence for later joint ablation
enumeration; it never emits a body-state or negative label or training
authority.
"""

from __future__ import annotations

import struct
from math import ceil, floor, isfinite

from ..capture.graphics import records
from ..io import canonical, digest
from ..replay.draw_templates import draw_signatures
from ..replay.materials import SPRITE_SHADER
from . import bomb_absence, bomb_phases, effect_volleys, landing_templates

__all__ = ["inspect_shadows"]

_LOGICAL = (427, 240)
_VIEWPORT = (854, 480)
_FLOAT = 0x1406
_SAMPLER_2D = 0x8B5E
_MAT4 = 0x8B5C
_VERTEX_STAGE = 0x8B31
_FRAGMENT_STAGE = 0x8B30
_COLOR_BUFFER_BIT = 0x4000
_MAX_DRAWS = 8192
_MAX_TRIANGLES = 65536
_MAX_ENTITIES = 129

_SHADOW_PATH = "gfx/shadow.png"
_SHADOW_SIZE = (128, 64)
_SHADOW_SHA = "2803d97f38f109e81d0b6900720e0d9d58ea66ffa930753fe0d0a870cec3aa5a"
_SOURCE_SIZE = (120, 49)
_SHADOW_TEXTURE_SPEC = (0x1908, 0x2600, 0x2600, 0x812F, 0x812F)
_SHADOW_STATE_TAIL = (1, 0, 0, 427, 240, 1, 771, 1, 771, 1028, 516, 516, 1, 1, 1, 1, 1)
_SCREEN_STATE_TAIL = (1, 0, 0, 854, 480, 1, 771, 1, 771, 1028, 516, 516, 1, 1, 1, 1, 1)
_TARGET_SIZE = (512, 256)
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

_REQUIRED_ATTRS = (
    b"Position", b"Color", b"TexCoord", b"ColorizeIn", b"ColorOffsetIn",
    b"TextureSize", b"PixelationAmount", b"ClipPlane",
)
_SHADOW_CONSTANTS = (
    (b"Color", (1.0, 1.0, 1.0, 1.0)),
    (b"ColorizeIn", (0.0, 0.0, 0.0, 0.0)),
    (b"ColorOffsetIn", (0.0, 0.0, 0.0)),
    (b"TextureSize", (128.0, 64.0)),
    (b"PixelationAmount", (0.0,)),
    (b"ClipPlane", (0.0, 0.0, 0.0)),
)
_CONSUMER_CONSTANTS = (
    (b"Color", (0.24, 0.24, 0.24, 0.24)),
    (b"ColorizeIn", (0.0, 0.0, 0.0, 0.0)),
    (b"ColorOffsetIn", (0.0, 0.0, 0.0)),
    (b"TextureSize", (512.0, 256.0)),
    (b"PixelationAmount", (0.0,)),
    (b"ClipPlane", (0.0, 0.0, 0.0)),
)
_PLAYER_SIZE = (19, 8)
_PROJECTILE_SIZE = (12, 5)
_BOMB_SIZE = (15.5, 6.5)
_PLAYER_SPRITE = "gfx/001.000_Player.anm2"
_PROJECTILE_SPRITE = "gfx/009.000_Projectile.anm2"
_BOMB_SPRITE = "gfx/004.000_Bomb.anm2"
_BOMB_FRAMES = (17, 19, 25)
# Measured frame-8 Stomp warning quad tint (packed float 0x3f35d244).
_WARNING_TINT = struct.unpack("<f", struct.pack("<I", 0x3F35D244))[0]


class _Reject(ValueError):
    """Internal rejection carrying one stable unresolved reason."""


def _number(value):
    return type(value) in (int, float) and isfinite(value)


def _quad(x0, y0, x1, y1):
    return ((x0, y0), (x0, y1), (x1, y0), (x1, y0), (x0, y1), (x1, y1))


def _project(matrix, point, viewport):
    x, y, z = point
    clip_x = matrix[0] * x + matrix[4] * y + matrix[8] * z + matrix[12]
    clip_y = matrix[1] * x + matrix[5] * y + matrix[9] * z + matrix[13]
    clip_z = matrix[2] * x + matrix[6] * y + matrix[10] * z + matrix[14]
    clip_w = matrix[3] * x + matrix[7] * y + matrix[11] * z + matrix[15]
    if (not all(isfinite(value) for value in (clip_x, clip_y, clip_z, clip_w))
            or abs(clip_w) <= 1e-12):
        raise _Reject("invalid_shadow_projection")
    width, height = viewport
    return ((clip_x / clip_w + 1) * width / 2,
            (clip_y / clip_w + 1) * height / 2,
            clip_z / clip_w)


def _uploads(uploads):
    if not isinstance(uploads, dict):
        raise _Reject("invalid_uploads")
    key = (*_SHADOW_SIZE, _SHADOW_SHA)
    paths = uploads.get(key)
    if not isinstance(paths, list) or len(paths) != 1 or paths[0] != _SHADOW_PATH:
        raise _Reject("shadow_upload_not_unique")
    matches = [item for item, names in uploads.items()
               if isinstance(names, list) and _SHADOW_PATH in names]
    if matches != [key]:
        raise _Reject("shadow_upload_not_unique")


def _observation(obs, trace):
    if not isinstance(obs, dict):
        raise _Reject("invalid_observation")
    token = obs.get("bind_token")
    if (not isinstance(token, str) or len(token) != 64
            or any(char not in "0123456789abcdef" for char in token)
            or trace[4:68] != token.encode("utf-8")):
        raise _Reject("unbound_trace")
    if (obs.get("binding") != "egl-swap-mailbox-v1"
            or type(obs.get("players")) is not int or obs["players"] != 1
            or obs.get("greedy") is not False
            or obs.get("paused") is not False or obs.get("player_dead") is not False
            or obs.get("hud_visible") is not True):
        raise _Reject("unsupported_observation")
    hud = obs.get("hud")
    if not isinstance(hud, dict) or type(hud.get("character")) is not int or hud["character"] != 0:
        raise _Reject("unsupported_character")
    entities = obs.get("entities")
    if not isinstance(entities, list) or not 1 <= len(entities) <= _MAX_ENTITIES:
        raise _Reject("unsupported_entities")
    result, sources = [], set()
    players = bombs = 0
    zero_frame = False
    for entity in entities:
        if not isinstance(entity, dict):
            raise _Reject("unsupported_entity")
        source = entity.get("source")
        if type(source) is not int or source < 1 or source in sources:
            raise _Reject("invalid_entity_source")
        sources.add(source)
        if entity.get("visible") is not True:
            raise _Reject("unsupported_entity")
        kind = (entity.get("type"), entity.get("variant"), entity.get("subtype"))
        if any(type(value) is not int for value in kind):
            raise _Reject("unsupported_entity")
        animation = entity.get("animation")
        frame = entity.get("animation_frame")
        if (kind == (1, 0, 0) and entity.get("sprite") == _PLAYER_SPRITE
                and animation == "WalkDown"
                and type(frame) is int and frame == 0
                and _number(entity.get("vx")) and entity["vx"] == 0
                and _number(entity.get("vy")) and entity["vy"] == 0):
            size = _PLAYER_SIZE
            players += 1
        elif (kind == (4, 0, 0) and entity.get("sprite") == _BOMB_SPRITE
                and animation == "Pulse"
                and type(frame) is int and frame in _BOMB_FRAMES
                and _number(entity.get("vx")) and entity["vx"] == 0
                and _number(entity.get("vy")) and entity["vy"] == 0):
            size = _BOMB_SIZE
            bombs += 1
        elif (len(entities) == 2 and source == 2 and kind[0] == 4 and kind[2] == 0
              and type(frame) is int):
            box = bomb_phases.shadow_projection(entity) or bomb_absence.shadow_projection(entity)
            if box is None:
                raise _Reject("unsupported_entity")
            result.append((source, (box[2] - box[0], box[3] - box[1]), box))
            bombs += 1
            continue
        elif (kind == (9, 0, 0) and entity.get("sprite") == _PROJECTILE_SPRITE
                and type(animation) is str and type(frame) is int
                and ((animation == "RegularTear6"
                      and (frame in (1, 2, 3, 4, 5) or frame == 0))
                     or (animation == "" and frame == -1
                         and type(entity.get("frame")) is int
                         and entity["frame"] == 0))):
            if animation == "RegularTear6" and frame == 0:
                zero_frame = True
            size = _PROJECTILE_SIZE
        else:
            raise _Reject("unsupported_entity")
        x, y = entity.get("screen_x"), entity.get("screen_y")
        if not _number(x) or not _number(y):
            raise _Reject("invalid_entity_position")
        # Measured v1.7.9b shadow edges round to the nearest half-pixel:
        # left/top/right round half up while bottom rounds half down.
        left = floor(x - size[0] / 2 + 0.5)
        top = floor(y - size[1] / 2 + 0.5)
        right = floor(x + size[0] / 2 + 0.5)
        bottom = ceil(y + size[1] / 2 - 0.5)
        result.append((source, size, (left, top, right, bottom)))
    if zero_frame and bombs == 0:
        raise _Reject("unsupported_entity")
    if players != 1:
        raise _Reject("unsupported_entities")
    boxes = [box for _, _, box in result]
    if len(set(boxes)) != len(boxes):
        raise _Reject("duplicate_shadow_source")
    return result


def _scan(trace, draws):
    textures, programs = {}, {}
    state, uniforms, bindings = None, {}, {}
    fresh, drawn_targets = set(), {}
    events, consumers = [], []
    shadow_id = shadow_event = None
    number = total = 0
    for kind, args in records(trace):
        if kind == "texture":
            uid, width, height, *spec, pixels = args
            if uid in textures:
                raise _Reject("duplicate_texture")
            sha = digest(pixels) if pixels is not None else None
            textures[uid] = {
                "texture": uid,
                "width": width,
                "height": height,
                "spec": (width, height, *spec),
                "rgba_sha256": sha,
                "raw": pixels if sha == _SHADOW_SHA else None,
            }
            if sha == _SHADOW_SHA:
                if shadow_id is not None:
                    raise _Reject("redundant_shadow_material")
                shadow_id = uid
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
            state, uniforms, bindings = args, {}, {}
        elif kind == "clear":
            if state is None:
                raise _Reject("invalid_sampler")
            target = state[0]
            if args[0] & _COLOR_BUFFER_BIT:
                events.append((None, target, None))
                if tuple(args[1:5]) == (0.0, 0.0, 0.0, 0.0):
                    fresh.add(target)
                else:
                    fresh.discard(target)
        elif kind == "uniform":
            pid, uniform_type, name, data = args
            key = (pid, name)
            if key in uniforms:
                raise _Reject("duplicate_uniform")
            uniforms[key] = (uniform_type, data)
            if uniform_type == _SAMPLER_2D:
                if len(data) < 8:
                    raise _Reject("invalid_sampler")
                unit, texture = struct.unpack_from("<2I", data)
                if texture not in textures or str(unit) in bindings:
                    raise _Reject("invalid_sampler")
                record = textures[texture]
                bindings[str(unit)] = {
                    "texture": texture,
                    "width": record["width"],
                    "height": record["height"],
                    "rgba_sha256": record["rgba_sha256"],
                }
        elif kind == "draw":
            if number >= len(draws):
                raise _Reject("draw_inventory_mismatch")
            pid, vertices, arrays = args
            total += vertices // 3
            if (state is None or pid not in programs or total > _MAX_TRIANGLES
                    or vertices <= 0 or vertices % 3):
                raise _Reject("draw_inventory_mismatch")
            target = state[0]
            if target and target not in textures:
                raise _Reject("invalid_sampler")
            entry = {
                "id": f"draw-{number}",
                "program": pid,
                "target": target,
                "samplers": dict(bindings),
                "triangles": vertices // 3,
            }
            if draws[number] != entry:
                raise _Reject("draw_inventory_mismatch")
            event = {
                "index": number,
                "pid": pid,
                "vertices": vertices,
                "arrays": arrays,
                "state": state,
                "uniforms": dict(uniforms),
                "target": target,
                "fresh": target in fresh,
            }
            if (shadow_id is not None
                    and any(item["texture"] == shadow_id for item in entry["samplers"].values())):
                if shadow_event is not None:
                    raise _Reject("redundant_shadow_material")
                shadow_event = event
            if (shadow_event is not None and number != shadow_event["index"]
                    and any(item["texture"] == shadow_event["target"]
                            for item in entry["samplers"].values())):
                consumers.append(event)
            events.append((number, target, {
                item["texture"] for item in entry["samplers"].values()
                if item["rgba_sha256"] is None
            }))
            drawn_targets[target] = drawn_targets.get(target, 0) + 1
            fresh.discard(target)
            number += 1
    if number != len(draws):
        raise _Reject("draw_inventory_mismatch")
    if shadow_id is None or shadow_event is None:
        raise _Reject("shadow_material_missing")
    if shadow_event["index"] != 0:
        raise _Reject("shadow_draw_not_first")
    if drawn_targets.get(shadow_event["target"], 0) != 1:
        raise _Reject("shadow_target_not_isolated")
    if not shadow_event["fresh"]:
        raise _Reject("shadow_target_not_cleared")
    if len(consumers) != 1:
        raise _Reject("redundant_shadow_composite" if consumers else "missing_shadow_composite")
    return textures, programs, shadow_id, shadow_event, consumers[0], events


def _attribute_bytes(arrays, slots, name, width, vertices):
    attr = arrays.get(slots.get(name))
    if (attr is None or attr[:3] != (width, _FLOAT, 0)
            or len(attr[3]) != vertices * width * 4):
        raise _Reject("nonstandard_shadow_attributes")
    return attr[3]


def _constant(arrays, slots, name, values, vertices):
    width = len(values)
    if not all(type(value) in (int, float) and isfinite(value) for value in values):
        raise _Reject("nonstandard_shadow_attributes")
    actual = struct.unpack(
        f"<{vertices * width}f",
        _attribute_bytes(arrays, slots, name, width, vertices))
    if not all(isfinite(value) for value in actual):
        raise _Reject("nonstandard_shadow_attributes")
    for index in range(0, len(actual), width):
        if any(abs(actual[index + i] - values[i]) > 1e-6 for i in range(width)):
            raise _Reject("nonstandard_shadow_attributes")


def _vectors(arrays, slots, name, width, vertices):
    raw = _attribute_bytes(arrays, slots, name, width, vertices)
    values = list(struct.iter_unpack(f"<{width}f", raw))
    if not all(all(isfinite(item) for item in point) for point in values):
        raise _Reject("nonstandard_shadow_attributes")
    return values


def _common_header(event, program, textures, state_tail):
    pid = event["pid"]
    if (program.get("stages") != (_VERTEX_STAGE, _FRAGMENT_STAGE)
            or program.get("shaders") != tuple(SPRITE_SHADER)):
        raise _Reject("unsupported_shadow_program")
    slots = program["slots"]
    if any(name not in slots for name in _REQUIRED_ATTRS):
        raise _Reject("unsupported_shadow_program")
    state = event["state"]
    if len(state) != 18 or state[0] != event["target"] or tuple(state[1:]) != state_tail:
        raise _Reject("unsupported_shadow_state")
    transform = event["uniforms"].get((pid, b"Transform"))
    if (transform is None or transform[0] != _MAT4 or len(transform[1]) != 64):
        raise _Reject("unsupported_shadow_transform")
    matrix = struct.unpack("<16f", transform[1])
    if not all(isfinite(value) for value in matrix) or matrix != _TRANSFORM:
        raise _Reject("unsupported_shadow_transform")
    sampler = event["uniforms"].get((pid, b"Texture0"))
    if (sampler is None or sampler[0] != _SAMPLER_2D or len(sampler[1]) < 8):
        raise _Reject("invalid_shadow_sampler")
    unit, texture = struct.unpack_from("<2I", sampler[1])
    if unit != 0:
        raise _Reject("invalid_shadow_sampler")
    return matrix, texture, slots


def _common(event, program, textures, state_tail, constants):
    matrix, texture, slots = _common_header(event, program, textures, state_tail)
    arrays = event["arrays"]
    vertices = event["vertices"]
    positions = _vectors(arrays, slots, b"Position", 3, vertices)
    texcoords = _vectors(arrays, slots, b"TexCoord", 2, vertices)
    for name, values in constants:
        _constant(arrays, slots, name, values, vertices)
    return matrix, texture, positions, texcoords


def _quad_geometry(q_pos, q_uv, matrix, viewport, expected_uv, width, height):
    if len(q_pos) != 6 or len(q_uv) != 6:
        raise _Reject("shadow_geometry_mismatch")
    z = q_pos[0][2]
    if any(abs(point[2] - z) > 1e-6 for point in q_pos):
        raise _Reject("shadow_geometry_mismatch")
    projected = [_project(matrix, point, viewport) for point in q_pos]
    xy = [(point[0], point[1]) for point in projected]
    if any(abs(point[2] - projected[0][2]) > 1e-6 for point in projected):
        raise _Reject("shadow_geometry_mismatch")
    if any(abs(value - round(value)) > 1e-3 for point in xy for value in point):
        raise _Reject("shadow_projection_not_integral")
    left, right = min(x for x, _ in xy), max(x for x, _ in xy)
    top, bottom = min(y for _, y in xy), max(y for _, y in xy)
    if (right <= left or bottom <= top
            or xy != list(_quad(left, top, right, bottom))):
        raise _Reject("shadow_geometry_mismatch")
    if any(abs(q_uv[i][0] - expected_uv[i][0] * width) > 1e-3
            or abs(q_uv[i][1] - expected_uv[i][1] * height) > 1e-3
            for i in range(6)):
        raise _Reject("shadow_geometry_mismatch")
    return (round(left), round(top), round(right), round(bottom)), projected[0][2]


def _volley_quads(event, program, textures, shadow_id, warning_index, warning_box):
    vertices = event["vertices"]
    if (vertices <= 0 or vertices % 6
            or vertices // 6 != warning_index + 2):
        raise _Reject("shadow_count_mismatch")
    matrix, texture, slots = _common_header(
        event, program, textures, _SHADOW_STATE_TAIL)
    if texture != shadow_id:
        raise _Reject("invalid_shadow_sampler")
    viewport = event["state"][4], event["state"][5]
    if viewport != _LOGICAL:
        raise _Reject("unsupported_shadow_state")
    arrays = event["arrays"]
    positions = _vectors(arrays, slots, b"Position", 3, vertices)
    texcoords = _vectors(arrays, slots, b"TexCoord", 2, vertices)
    constants = {}
    for name, values in _SHADOW_CONSTANTS:
        if not all(type(value) in (int, float) and isfinite(value)
                   for value in values):
            raise _Reject("nonstandard_shadow_attributes")
        constants[name] = _vectors(arrays, slots, name, len(values), vertices)
    standard = dict(_SHADOW_CONSTANTS)
    warning = {**standard, b"Color": (_WARNING_TINT,) * 4}
    width, height = _SHADOW_SIZE
    standard_uv = _quad(0.0, 0.0,
                        _SOURCE_SIZE[0] / width, _SOURCE_SIZE[1] / height)
    warning_uv = _quad(0.0, 0.0, 1.0, 1.0)
    quads = []
    for start in range(0, vertices, 6):
        quad_index = start // 6
        is_warning = quad_index == warning_index
        expected = warning if is_warning else standard
        for name, _values in _SHADOW_CONSTANTS:
            rows = constants[name]
            target = expected[name]
            width_attr = len(target)
            for offset in range(start, start + 6):
                row = rows[offset]
                if any(abs(row[i] - target[i]) > 1e-6 for i in range(width_attr)):
                    raise _Reject("nonstandard_shadow_attributes")
        q_pos = positions[start:start + 6]
        q_uv = [(u * width, v * height) for u, v in texcoords[start:start + 6]]
        box, z = _quad_geometry(
            q_pos, q_uv, matrix, viewport,
            warning_uv if is_warning else standard_uv, width, height)
        if is_warning:
            if box != warning_box:
                raise _Reject("invalid_shadow_warning")
            continue
        quads.append({"first": start // 3, "box": box, "z": z})
    return quads


def _shadow_quads(event, program, textures, shadow_id, *, stomp=False, warning=None):
    if warning is not None:
        return _volley_quads(event, program, textures, shadow_id, *warning)
    if stomp:
        # The exact stack binds a separate first quad with the full 128x64
        # UV and interpolated tint. Only the second quad is persistent.
        if event["vertices"] != 12:
            raise _Reject("invalid_stomp_partition")
        arrays = {k: (*a[:3], a[3][6 * a[0] * 4:]) for k, a in event["arrays"].items()}
        event = {**event, "arrays": arrays, "vertices": 6}
    matrix, texture, positions, texcoords = _common(
        event, program, textures, _SHADOW_STATE_TAIL, _SHADOW_CONSTANTS)
    if texture != shadow_id or event["vertices"] % 6:
        raise _Reject("invalid_shadow_sampler")
    viewport = event["state"][4], event["state"][5]
    if viewport != _LOGICAL:
        raise _Reject("unsupported_shadow_state")
    quads = []
    width, height = _SHADOW_SIZE
    source_w, source_h = _SOURCE_SIZE
    expected_uv = _quad(0.0, 0.0, source_w / width, source_h / height)
    for start in range(0, event["vertices"], 6):
        q_pos = positions[start:start + 6]
        q_uv = [(u * width, v * height) for u, v in texcoords[start:start + 6]]
        box, z = _quad_geometry(q_pos, q_uv, matrix, viewport,
                                expected_uv, width, height)
        quads.append({
            "first": start // 3 + (2 if stomp else 0),
            "box": box,
            "z": z,
        })
    return quads


def _shadow_texture(textures, shadow_id, shadow_raw):
    if shadow_raw is None or len(shadow_raw) != _SHADOW_SIZE[0] * _SHADOW_SIZE[1] * 4:
        raise _Reject("invalid_shadow_texture")
    if digest(shadow_raw) != _SHADOW_SHA:
        raise _Reject("invalid_shadow_texture")
    record = textures.get(shadow_id)
    if (record is None or record.get("width") != _SHADOW_SIZE[0]
            or record.get("height") != _SHADOW_SIZE[1]
            or record.get("spec") != (*_SHADOW_SIZE, *_SHADOW_TEXTURE_SPEC)
            or record.get("rgba_sha256") != _SHADOW_SHA):
        raise _Reject("invalid_shadow_texture")
    width, height = _SHADOW_SIZE
    for y in range(height):
        for x in range(width):
            pixel = tuple(shadow_raw[(y * width + x) * 4:(y * width + x) * 4 + 4])
            inside = (x < _SOURCE_SIZE[0] and y < _SOURCE_SIZE[1]
                      and ((2 * x - 119) ** 2 * 2401
                           + (y - 24) ** 2 * 57600 <= 34574400))
            if pixel != ((0, 0, 0, 255) if inside else (0, 0, 0, 0)):
                raise _Reject("invalid_shadow_shape")


def _consumer(event, program, textures, shadow_target):
    matrix, texture, positions, texcoords = _common(
        event, program, textures, _SCREEN_STATE_TAIL, _CONSUMER_CONSTANTS)
    if texture != shadow_target or event["vertices"] != 6 or event["index"] <= 0:
        raise _Reject("invalid_shadow_composite")
    record = textures.get(shadow_target)
    if (record is None or record.get("width") != _TARGET_SIZE[0]
            or record.get("height") != _TARGET_SIZE[1]
            or record.get("rgba_sha256") is not None):
        raise _Reject("invalid_shadow_composite")
    viewport = event["state"][4], event["state"][5]
    if viewport != _VIEWPORT:
        raise _Reject("invalid_shadow_composite")
    expected_pos = _quad(0.0, 0.0, float(_LOGICAL[0]), float(_LOGICAL[1]))
    expected_screen = _quad(0.0, 0.0, float(_VIEWPORT[0]), float(_VIEWPORT[1]))
    projected = [(_project(matrix, point, viewport)[0],
                  _project(matrix, point, viewport)[1]) for point in positions]
    if (any(abs(point[0] - expected[0]) > 1e-4 or abs(point[1] - expected[1]) > 1e-4
            for point, expected in zip(positions, expected_pos, strict=True))
            or any(abs(point[0] - expected[0]) > 1e-3 or abs(point[1] - expected[1]) > 1e-3
                   for point, expected in zip(projected, expected_screen, strict=True))):
        raise _Reject("invalid_shadow_composite")
    expected_uv = _quad(0.0, 0.0, _LOGICAL[0] / _TARGET_SIZE[0],
                        _LOGICAL[1] / _TARGET_SIZE[1])
    if any(abs(texcoords[i][0] - expected_uv[i][0]) > 1e-4
           or abs(texcoords[i][1] - expected_uv[i][1]) > 1e-4
           for i in range(6)):
        raise _Reject("invalid_shadow_composite")
    if any(abs(point[2] - positions[0][2]) > 1e-6 for point in positions):
        raise _Reject("invalid_shadow_composite")


def _presented(events, shadow_index):
    # A later producer cannot affect an earlier read. Clearing a target
    # severs the dependency until that target is populated again.
    reachable = set()
    for number, draw_target, sampled in events:
        if number is None:
            reachable.discard(draw_target)
        elif number == shadow_index or sampled & reachable:
            reachable.add(draw_target)
    return 0 in reachable


def _match(entities, quads):
    by_box = {box: source for source, _, box in entities}
    if len(by_box) != len(entities):
        raise _Reject("duplicate_shadow_source")
    used = set()
    shadows = []
    for quad in quads:
        box = quad["box"]
        source = by_box.get(box)
        if source is None:
            raise _Reject("shadow_geometry_mismatch")
        if source in used:
            raise _Reject("redundant_shadow")
        used.add(source)
        left, top, right, bottom = box
        if not (0 <= left < right <= _LOGICAL[0] and 0 <= top < bottom <= _LOGICAL[1]):
            raise _Reject("shadow_out_of_frame")
        final = [left * 2, top * 2, right * 2, bottom * 2]
        if not (0 <= final[0] < final[2] <= _VIEWPORT[0]
                and 0 <= final[1] < final[3] <= _VIEWPORT[1]):
            raise _Reject("shadow_out_of_frame")
        shadows.append({
            "draw": 0,
            "first": quad["first"],
            "source": source,
            "box": final,
        })
    if len(used) != len(entities):
        raise _Reject("shadow_count_mismatch")
    for i, first in enumerate(quads):
        for second in quads[i + 1:]:
            a, b = first["box"], second["box"]
            # The shared pass uses GL_GREATER depth. A later, non-nearer
            # quad would be rejected in the overlap and lose its shape.
            if (a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
                    and not second["z"] > first["z"]):
                raise _Reject("shadow_occlusion")
    return shadows


def _effect_volley(trace, draws, obs):
    volley = effect_volleys.find(trace, draws)
    if volley is not None:
        effect_volleys.check_observation(trace, obs, variant=volley.variant, shots=volley.shots,
                                         sources=volley.sources)
    return volley


def _volley_plan(volley, trace, draws, entities):
    lane = getattr(volley, "lane", None)
    variant = getattr(volley, "variant", None)
    shots = getattr(volley, "shots", None)
    tick = getattr(volley, "tick", None)
    stack = getattr(volley, "stack", None)
    control = getattr(volley, "control", None)
    if (type(lane) is not str or lane != "landing_shadows"
            or type(variant) is not int or variant != 29
            or type(shots) is not int or shots <= 0
            or type(tick) is not int or tick != 8
            or type(stack) is not str or type(control) is not str):
        raise _Reject("unsupported_shadow_volley")
    actual = digest(canonical(draw_signatures(trace, draws)))
    if stack != actual:
        raise _Reject("unsupported_shadow_volley")
    pose = landing_templates.LANDING_STACKS.get(control)
    if pose is None or getattr(pose, "frame", None) != 8:
        raise _Reject("unsupported_shadow_volley")
    if len(entities) != shots + 2:
        raise _Reject("shadow_count_mismatch")
    player = entities[0]
    if (type(player) is not dict
            or type(player.get("type")) is not int or player["type"] != 1
            or type(player.get("source")) is not int or player["source"] != 1):
        raise _Reject("invalid_entity_source")
    actor = entities[1]
    if (type(actor) is not dict
            or type(actor.get("type")) is not int or actor["type"] != 1000
            or type(actor.get("variant")) is not int or actor["variant"] != 29
            or type(actor.get("subtype")) is not int or actor["subtype"] != 0
            or type(actor.get("source")) is not int or actor["source"] != 2
            or not landing_templates.actor_matches(pose, actor)):
        raise _Reject("unsupported_entity")
    sources = {1, 2}
    projectiles = []
    for entity in entities[2:]:
        if (type(entity) is not dict
                or type(entity.get("type")) is not int or entity["type"] != 9
                or type(entity.get("variant")) is not int or entity["variant"] != 0
                or type(entity.get("subtype")) is not int or entity["subtype"] != 0
                or entity.get("sprite") != _PROJECTILE_SPRITE
                or entity.get("animation") != "RegularTear6"
                or type(entity.get("animation_frame")) is not int
                or entity["animation_frame"] != 2
                or type(entity.get("frame")) is not int or entity["frame"] != 8
                or entity.get("visible") is not True):
            raise _Reject("unsupported_entity")
        source = entity.get("source")
        if type(source) is not int or source in sources:
            raise _Reject("invalid_entity_source")
        sources.add(source)
        projectiles.append(entity)
    return [player, *projectiles], (shots, pose.quad)


def inspect_shadows(trace: bytes, draws: list, obs: dict, uploads: dict) -> dict:
    """Return candidate persistent-shadow evidence for one bound IVG1 frame.

    Args:
        trace: Bound IVG1 draw stream for one presentation.
        draws: Exact draw inventory matching ``trace`` from ``segment.draw_groups``.
        obs: Same-frame ``offline_candidates`` observation containing the
            bound token, single basic stationary Isaac entity and up to 128
            measured projectiles, bombs or the calibrated type-1000.29.0
            Stomp actor (129 entity limit).
        uploads: Exact upload index mapping ``(width, height, rgba_sha256)``
            to unique resource path names.

    Returns:
        JSON-compatible mapping with ``status`` (``"candidate"`` or
        ``"unresolved"``), a non-empty ``reason`` and ``shadows``. Candidate
        results contain one entry per eligible observed entity in draw order,
        each with ``draw``, first triangle index ``first``, observed entity
        ``source`` and unclipped 854x480 projected box ``[left, top, right,
        bottom]``. Unresolved results have an empty ``shadows`` list.

    Notes:
        Only the measured stationary Isaac, type-9.0.0 projectile and
        type-4.0.0 bomb shadow layer is accepted, including verified
        ``RegularTear6`` frames 1-5 and the measured not-yet-drawn projectile
        combination of empty animation, animation frame -1 and entity frame 0
        for shadow-only diagnosis.  Stationary ``Pulse`` bombs are accepted
        at measured animation frames 17, 19 and 25. A single isolated bomb
        can additionally match the calibrated Pulse or Appear projections
        of variants 0, 3, 4, 8 and 18. A ``RegularTear6``
        frame-0 projectile is accepted only when the same observation contains
        at least one such measured bomb.  It also includes the measured
        v1.7.9b half-pixel edge rounding that can make an odd-height projectile
        box one logical pixel shorter. At most 129 entities (one player and
        128 projectiles or bombs) are accepted. Other entities, characters,
        shapes, materials, non-finite constants, bool values masquerading as
        integers, ambiguous source matches, clipped or depth-occluded shapes,
        extra shadow draws and non-presented composites are rejected. Missing
        overlay fields are not required or synthesized.
        The result is evidence for later ablation enumeration only; it emits
        no body-state label, negative label, training eligibility or
        certification. Six separately measured early Stomp stacks permit
        another quad on the same surface. Only the player is reported here;
        the warning requires an independent visible-layer proof. The calibrated
        tick-8 Stomp plus type-9.0.0 ``RegularTear6`` frame-2 volley branch
        additionally requires entity source 2 after player source 1, a
        calibrated stack whose control is in ``landing_templates._STACKS`` and
        actor match, and removes exactly one measured full-UV tinted warning
        quad at the ``shots`` slot; all remaining quads retain the ordinary
        source projection and original first-triangle addresses. Wrong-slot,
        additional, spoofed or misplaced warning quads are rejected.
        An independently calibrated reticle or lower pool has no persistent
        shadow. Its complete source and spawn inventory must still match.
    """
    try:
        if (type(trace) is not bytes or not isinstance(draws, list)
                or not 0 < len(draws) <= _MAX_DRAWS or not isinstance(obs, dict)
                or not isinstance(uploads, dict)):
            raise _Reject("invalid_input")
        if len(trace) < 76:
            raise _Reject("invalid_trace")
        _uploads(uploads)
        stomp = False
        warning = None
        entities_raw = obs.get("entities")
        volley = None
        if (len(draws) in (27, 28) or isinstance(entities_raw, list) and len(entities_raw) >= 3
                and any(isinstance(entity, dict) and entity.get("type") == 1000 for entity in entities_raw)):
            volley = _effect_volley(trace, draws, obs)
        if volley is not None:
            if (volley.lane, volley.variant) in (("indicator", 30), ("indicator", 153), ("creeps", 22)):
                active = [entities_raw[0], *entities_raw[2:]]
            else:
                active, warning = _volley_plan(volley, trace, draws, entities_raw)
            obs = {**obs, "entities": active}
        elif (isinstance(entities_raw, list) and len(entities_raw) == 2
                and isinstance(entities_raw[1], dict) and entities_raw[1].get("type") == 1000):
            pose = landing_templates.stack(trace, draws)
            if pose is not None and landing_templates.actor_matches(pose, entities_raw[1]):
                stomp = True
                obs = {**obs, "entities": entities_raw[:1]}
        entities = _observation(obs, trace)
        if stomp and entities[0][0] != 1:
            raise _Reject("invalid_entity_source")
        textures, programs, shadow_id, shadow_event, consumer, events = _scan(trace, draws)
        _shadow_texture(textures, shadow_id, textures[shadow_id]["raw"])
        program = programs.get(shadow_event["pid"])
        if program is None:
            raise _Reject("unsupported_shadow_program")
        quads = _shadow_quads(shadow_event, program, textures, shadow_id,
                              stomp=stomp, warning=warning)
        if len(quads) != len(entities):
            raise _Reject("shadow_count_mismatch")
        consumer_program = programs.get(consumer["pid"])
        if consumer_program is None:
            raise _Reject("invalid_shadow_composite")
        _consumer(consumer, consumer_program, textures, shadow_event["target"])
        if not _presented(events, shadow_event["index"]):
            raise _Reject("shadow_not_presented")
        shadows = _match(entities, quads)
        return {
            "status": "candidate",
            "reason": ("stationary_isaac_beside_stomp_projection" if stomp
                       else "stationary_isaac_and_type9_beside_stomp_projection"
                       if warning is not None
                       else "stationary_isaac_and_type9_persistent_shadows"),
            "shadows": shadows,
        }
    except _Reject as exc:
        return {"status": "unresolved", "reason": exc.args[0], "shadows": []}
    except (ValueError, TypeError, KeyError, IndexError, OverflowError, struct.error):
        return {"status": "unresolved", "reason": "invalid_trace", "shadows": []}
