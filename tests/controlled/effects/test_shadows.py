from __future__ import annotations

import json
import struct
import unittest
from dataclasses import dataclass
from unittest.mock import patch

from isaacvision.controlled.capture.segment import draw_groups
from isaacvision.controlled.effects import landing_templates, shadows
from isaacvision.controlled.effects.shadows import inspect_shadows
from isaacvision.controlled.io import canonical, digest
from isaacvision.controlled.replay.draw_templates import draw_signatures

_TOKEN = "c" * 64
_SEQ = 11
_SHADOW = (128, 64)
_TARGET = (512, 256)
_SPRITE_RAW = (b"synthetic-shadow-vs", b"synthetic-shadow-fs")
_OTHER_RAW = (b"synthetic-other-vs", b"synthetic-other-fs")
_TEXTURE_SPEC = (0x1908, 0x2600, 0x2600, 0x812F, 0x812F)
_SHADOW_STATE = (1, 0, 0, 427, 240, 1, 771, 1, 771, 1028, 516, 516, 1, 1, 1, 1, 1)
_SCREEN_STATE = (1, 0, 0, 854, 480, 1, 771, 1, 771, 1028, 516, 516, 1, 1, 1, 1, 1)
_TRANSFORM = struct.unpack(
    "<16f",
    struct.pack(
        "<16f",
        2 / 427, 0, 0, 0,
        0, 2 / 240, 0, 0,
        0, 0, -0.001, 0,
        -1, -1, 0, 1,
    ),
)
_ATTR_NAMES = (
    b"Position", b"Color", b"TexCoord", b"ColorizeIn", b"ColorOffsetIn",
    b"TextureSize", b"PixelationAmount", b"ClipPlane",
)
_SHADOW_CONSTANTS = {
    b"Color": (1.0, 1.0, 1.0, 1.0),
    b"ColorizeIn": (0.0, 0.0, 0.0, 0.0),
    b"ColorOffsetIn": (0.0, 0.0, 0.0),
    b"TextureSize": (128.0, 64.0),
    b"PixelationAmount": (0.0,),
    b"ClipPlane": (0.0, 0.0, 0.0),
}
_CONSUMER_CONSTANTS = {
    **_SHADOW_CONSTANTS,
    b"Color": (0.24, 0.24, 0.24, 0.24),
    b"TextureSize": (512.0, 256.0),
}
_VOLLEY_CONTROL = "c7dbad17d8232bc517b758eb08887b74d6a1d383c592c2c3f88af5e45925f218"
_VOLLEY_WARNING = (262, 173, 330, 207)
_VOLLEY_TINT = struct.unpack("<f", struct.pack("<I", 0x3F35D244))[0]
_PLAYER_BOX = (204, 181, 223, 189)
_SHADOW_ID = 10
_RT_ID = 7
_WORLD_ID = 8


def _shadow_pixels():
    width, height = _SHADOW
    data = bytearray()
    for y in range(height):
        for x in range(width):
            inside = (x < 120 and y < 49
                      and ((2 * x - 119) ** 2 * 2401
                           + (y - 24) ** 2 * 57600 <= 34574400))
            data.extend((0, 0, 0, 255 if inside else 0))
    return bytes(data)


_SHADOW_PIXELS = _shadow_pixels()


def _words(*values):
    return struct.pack(f"<{len(values)}I", *values)


def _name(value):
    return _words(len(value)) + value


def _record_texture(texture, width, height, spec=_TEXTURE_SPEC, pixels=None):
    saved = 1 if pixels is not None else 0
    return (_words(ord("T"), texture, width, height, *spec, saved)
            + (pixels if pixels is not None else b""))


def _record_program(pid=1, raw=_SPRITE_RAW):
    vertex, fragment = raw
    body = bytearray(_words(ord("P"), pid, 0x8B31, len(vertex)))
    body += vertex
    body += _words(0x8B30, len(fragment))
    body += fragment
    body += _words(len(_ATTR_NAMES))
    for slot, name in enumerate(_ATTR_NAMES):
        body += _words(slot) + _name(name)
    return bytes(body)


def _record_state(target, tail):
    return _words(ord("S"), target, *tail)


def _record_clear(mask=0x4100, rgba=(0.0, 0.0, 0.0, 0.0), z=0.0):
    return _words(ord("C"), mask) + struct.pack("<5f", *rgba, z)


def _record_transform(pid, matrix=_TRANSFORM):
    return _words(ord("U"), pid, 0x8B5C) + _name(b"Transform") + struct.pack("<16f", *matrix)


def _record_sampler(pid, texture, unit=0):
    return (_words(ord("U"), pid, 0x8B5E) + _name(b"Texture0")
            + _words(unit, texture) + bytes(56))


def _record_draw(pid, arrays):
    vertices = len(arrays[0][3]) // 12
    body = bytearray(_words(ord("D"), pid, vertices))
    for slot in sorted(arrays):
        dim, kind, norm, data = arrays[slot]
        body += _words(slot, dim, kind, norm) + data
    body += _words(0xFFFFFFFF)
    return bytes(body)


def _constant_arrays(vertices, overrides=None, omit=(), defaults=_SHADOW_CONSTANTS):
    overrides = overrides or {}
    arrays = {}
    for slot, name in enumerate(_ATTR_NAMES):
        if name in (b"Position", b"TexCoord") or name in omit:
            continue
        values = overrides.get(name, defaults[name])
        width = len(values)
        arrays[slot] = (width, 0x1406, 0, struct.pack(f"<{width}f", *values) * vertices)
    return arrays


def _quad_points(box):
    left, top, right, bottom = box
    return ((left, top), (left, bottom), (right, top),
            (right, top), (left, bottom), (right, bottom))


def _shadow_arrays(boxes, zs=None, *, positions=None, texcoords=None,
                   constants=None, omit=()):
    if positions is None:
        points = []
        for index, box in enumerate(boxes):
            z = -1.0 - 0.01 * index if zs is None else zs[index]
            points.extend((x, y, z) for x, y in _quad_points(box))
        positions = struct.pack(f"<{len(points) * 3}f",
                                *(value for point in points for value in point))
    if texcoords is None:
        uv = ((0.0, 0.0), (0.0, 49 / 64), (120 / 128, 0.0),
              (120 / 128, 0.0), (0.0, 49 / 64), (120 / 128, 49 / 64))
        values = [pair for _ in range(max(1, len(boxes))) for pair in uv]
        texcoords = struct.pack(f"<{len(values) * 2}f",
                                *(value for pair in values for value in pair))
    vertices = len(positions) // 12
    arrays = {
        0: (3, 0x1406, 0, positions),
        2: (2, 0x1406, 0, texcoords),
    }
    arrays.update(_constant_arrays(vertices, constants, omit))
    return arrays


def _consumer_arrays(*, positions=None, texcoords=None, constants=None, omit=()):
    if positions is None:
        points = [(x, y, -1.12) for x, y in _quad_points((0, 0, 427, 240))]
        positions = struct.pack("<18f", *(value for point in points for value in point))
    if texcoords is None:
        uv = ((0.0, 0.0), (0.0, 240 / 256), (427 / 512, 0.0),
              (427 / 512, 0.0), (0.0, 240 / 256), (427 / 512, 240 / 256))
        texcoords = struct.pack("<12f", *(value for pair in uv for value in pair))
    arrays = {
        0: (3, 0x1406, 0, positions),
        2: (2, 0x1406, 0, texcoords),
    }
    arrays.update(_constant_arrays(6, constants, omit, _CONSUMER_CONSTANTS))
    return arrays


def _make_trace(boxes=((204, 181, 223, 189),), *, zs=None,
                shadow_pixels=_SHADOW_PIXELS, shadow_spec=_TEXTURE_SPEC,
                shadow_program=_SPRITE_RAW, shadow_state=_SHADOW_STATE,
                shadow_transform=_TRANSFORM, shadow_arrays=None,
                shadow_constants=None, shadow_texcoords=None,
                include_shadow=True, include_consumer=True,
                consumer_second=False, include_final=True,
                consumer_state=_SCREEN_STATE, consumer_transform=_TRANSFORM,
                consumer_constants=None, consumer_positions=None,
                consumer_texcoords=None, extra_shadow_texture=False,
                shadow_draw_target=None):
    header = b"IVG1" + _TOKEN.encode() + struct.pack("<Q", _SEQ)
    textures = (
        _record_texture(_RT_ID, *_TARGET)
        + _record_texture(_SHADOW_ID, *_SHADOW, spec=shadow_spec,
                          pixels=shadow_pixels)
        + _record_texture(_WORLD_ID, 1024, 512)
    )
    if extra_shadow_texture:
        textures += _record_texture(11, *_SHADOW, spec=shadow_spec,
                                    pixels=shadow_pixels)
    programs = _record_program(1, shadow_program)
    shadow_target = _RT_ID if shadow_draw_target is None else shadow_draw_target
    arrays = (_shadow_arrays(boxes, zs, constants=shadow_constants,
                             texcoords=shadow_texcoords)
              if shadow_arrays is None else shadow_arrays)
    shadow_block = (
        _record_state(shadow_target, shadow_state) + _record_clear()
        + _record_state(shadow_target, shadow_state)
        + _record_transform(1, shadow_transform)
        + _record_sampler(1, _SHADOW_ID)
        + _record_draw(1, arrays)
    )
    if not include_shadow:
        shadow_block = b""
    consumer_arrays = _consumer_arrays(constants=consumer_constants,
                                       positions=consumer_positions,
                                       texcoords=consumer_texcoords)
    consumer_block = (
        _record_state(_WORLD_ID, consumer_state)
        + _record_transform(1, consumer_transform)
        + _record_sampler(1, shadow_target)
        + _record_draw(1, consumer_arrays)
    )
    if consumer_second:
        consumer_block += (
            _record_state(_WORLD_ID, consumer_state)
            + _record_transform(1, consumer_transform)
            + _record_sampler(1, shadow_target)
            + _record_draw(1, consumer_arrays)
        )
    if not include_consumer:
        consumer_block = b""
    final_block = (
        _record_state(0, (0, 0, 0, 854, 480, 1, 0, 1, 0, 1028, 516, 516, 1, 1, 1, 1, 1))
        + _record_sampler(1, _WORLD_ID)
        + _record_draw(1, consumer_arrays)
    )
    if not include_final:
        final_block = b""
    return header + textures + programs + shadow_block + consumer_block + final_block


def _player(source=1, x=213.50001525879, y=185.0, **overrides):
    entity = {
        "source": source, "type": 1, "variant": 0, "subtype": 0,
        "sprite": "gfx/001.000_Player.anm2", "animation": "WalkDown",
        "animation_frame": 0, "screen_x": x, "screen_y": y,
        "vx": 0.0, "vy": 0.0, "visible": True,
    }
    entity.update(overrides)
    return entity


def _projectile(source=2, x=208.50001525879, y=89.5, **overrides):
    entity = {
        "source": source, "type": 9, "variant": 0, "subtype": 0,
        "sprite": "gfx/009.000_Projectile.anm2", "animation": "RegularTear6",
        "animation_frame": 4, "screen_x": x, "screen_y": y,
        "vx": 5.0, "vy": 2.0, "visible": True,
    }
    entity.update(overrides)
    return entity


def _bomb(source=2, x=74.000015258789, y=45.5, **overrides):
    entity = {
        "source": source, "type": 4, "variant": 0, "subtype": 0,
        "sprite": "gfx/004.000_Bomb.anm2", "animation": "Pulse",
        "animation_frame": 17, "frame": 4, "screen_x": x, "screen_y": y,
        "vx": 0.0, "vy": 0.0, "visible": True,
    }
    entity.update(overrides)
    return entity


def _obs(entities=None, **overrides):
    observation = {
        "bind_token": _TOKEN, "binding": "egl-swap-mailbox-v1",
        "players": 1, "greedy": False, "paused": False, "player_dead": False,
        "hud_visible": True, "hud": {"character": 0},
        "entities": [_player()] if entities is None else entities,
    }
    observation.update(overrides)
    return observation


def _uploads(pixels=_SHADOW_PIXELS, paths=("gfx/shadow.png",)):
    return {(*_SHADOW, digest(pixels)): list(paths)}


@dataclass(frozen=True)
class _Volley:
    stack: str
    lane: str
    variant: int
    shots: int
    tick: int
    control: str


def _volley_actor(source=2, **overrides):
    entity = {
        "source": source, "type": 1000, "variant": 29, "subtype": 0,
        "sprite": "gfx/1000.029_Mom Foot Stomp.anm2", "layers": 3,
        "animation": "Stomp", "animation_frame": 8, "frame": 8,
        "visible": True, "overlay_animation": "", "overlay_frame": -1,
        "vx": 0.0, "vy": 0.0, "x": 440.0, "y": 370.0,
        "screen_x": 291.5, "screen_y": 178.5,
    }
    entity.update(overrides)
    return entity


def _shot_boxes(shots):
    boxes = []
    for index in range(shots):
        col, row = index % 16, index // 16
        x, y = 20 + 25 * col, 20 + 25 * row
        boxes.append((x - 6, y - 2, x + 6, y + 2))
    return boxes


def _shot_entities(shots):
    entities = []
    for index in range(shots):
        col, row = index % 16, index // 16
        entities.append(_projectile(
            3 + index, 20.0 + 25 * col, 20.0 + 25 * row,
            animation_frame=2, frame=8))
    return entities


def _volley_obs(shots):
    return _obs([_player(), _volley_actor(), *_shot_entities(shots)])


def _volley_arrays(boxes, *, warning_uv=(), warning_tint=()):
    standard_uv = (
        (0.0, 0.0), (0.0, 49 / 64), (120 / 128, 0.0),
        (120 / 128, 0.0), (0.0, 49 / 64), (120 / 128, 49 / 64),
    )
    warning_uv_pairs = (
        (0.0, 0.0), (0.0, 1.0), (1.0, 0.0),
        (1.0, 0.0), (0.0, 1.0), (1.0, 1.0),
    )
    positions, uvs = [], []
    for index, box in enumerate(boxes):
        z = -1.0 - 0.01 * index
        positions.extend((float(x), float(y), z) for x, y in _quad_points(box))
        uv = warning_uv_pairs if index in warning_uv else standard_uv
        uvs.extend(value for pair in uv for value in pair)
    vertices = len(boxes) * 6
    arrays = _constant_arrays(vertices)
    arrays[0] = (3, 0x1406, 0, struct.pack(
        f"<{len(positions) * 3}f", *(value for point in positions for value in point)))
    arrays[2] = (2, 0x1406, 0, struct.pack(
        f"<{len(uvs)}f", *uvs))
    colors = []
    for index in range(len(boxes)):
        tint = _VOLLEY_TINT if index in warning_tint else 1.0
        colors.extend((tint, tint, tint, tint) * 6)
    color_slot = list(_ATTR_NAMES).index(b"Color")
    arrays[color_slot] = (4, 0x1406, 0, struct.pack(f"<{len(colors)}f", *colors))
    return arrays


def _volley_trace(shots, *, actual_warning_index=None, warning_box=_VOLLEY_WARNING,
                  order=None, warning_uv=None, warning_tint=None):
    if actual_warning_index is None:
        actual_warning_index = shots
    if order is None:
        persistent = [*_shot_boxes(shots), _PLAYER_BOX]
        order = (persistent[:actual_warning_index]
                 + [warning_box] + persistent[actual_warning_index:])
    if warning_uv is None:
        warning_uv = {actual_warning_index}
    if warning_tint is None:
        warning_tint = {actual_warning_index}
    return _make_trace(shadow_arrays=_volley_arrays(
        order, warning_uv=warning_uv, warning_tint=warning_tint))


def _fake_volley(trace, draws, count, **overrides):
    fields = {
        "stack": digest(canonical(draw_signatures(trace, draws))),
        "lane": "landing_shadows",
        "variant": 29,
        "shots": count,
        "tick": 8,
        "control": _VOLLEY_CONTROL,
    }
    fields.update(overrides)
    return _Volley(**fields)


class _ShadowsTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(
            shadows, "SPRITE_SHADER", tuple(map(digest, _SPRITE_RAW))))

    def _inspect(self, trace, *, obs=None, uploads=None, draws=None):
        obs = _obs() if obs is None else obs
        uploads = _uploads() if uploads is None else uploads
        draws = draw_groups(trace) if draws is None else draws
        result = inspect_shadows(trace, draws, obs, uploads)
        json.dumps(result, allow_nan=False)
        return result

    def _unresolved(self, result, reason=None):
        self.assertEqual(result["status"], "unresolved", result)
        self.assertEqual(result["shadows"], [], result)
        self.assertTrue(result["reason"])
        if reason is not None:
            self.assertEqual(result["reason"], reason)

    def test_candidate_reports_boxes_rounding_frames_and_bombs(self):
        result = self._inspect(_make_trace(), obs=_obs([_player()]))
        self.assertEqual(result, {
            "status": "candidate",
            "reason": "stationary_isaac_and_type9_persistent_shadows",
            "shadows": [
                {"draw": 0, "first": 0, "source": 1, "box": [408, 362, 446, 378]},
            ],
        })
        self.assertEqual(set(result), {"status", "reason", "shadows"})
        entities = [_player(), _projectile(2), _projectile(3, 218.50001525879, 92.5)]
        boxes = ((203, 87, 215, 92), (213, 90, 225, 95), (204, 181, 223, 189))
        result = self._inspect(_make_trace(boxes=boxes), obs=_obs(entities))
        self.assertEqual(result["status"], "candidate", result)
        self.assertEqual(result["shadows"], [
            {"draw": 0, "first": 0, "source": 2, "box": [406, 174, 430, 184]},
            {"draw": 0, "first": 2, "source": 3, "box": [426, 180, 450, 190]},
            {"draw": 0, "first": 4, "source": 1, "box": [408, 362, 446, 378]},
        ])
        entities = [
            _player(),
            _projectile(2, 77.000015258789, 52.0),
            _projectile(3, 96.500015258789, 52.0),
            _projectile(4, 77.000015258789, 84.5),
        ]
        boxes = (
            (71, 82, 83, 87), (91, 50, 103, 54),
            (71, 50, 83, 54), (204, 181, 223, 189),
        )
        result = self._inspect(_make_trace(boxes=boxes), obs=_obs(entities))
        self.assertEqual(result["shadows"], [
            {"draw": 0, "first": 0, "source": 4, "box": [142, 164, 166, 174]},
            {"draw": 0, "first": 2, "source": 3, "box": [182, 100, 206, 108]},
            {"draw": 0, "first": 4, "source": 2, "box": [142, 100, 166, 108]},
            {"draw": 0, "first": 6, "source": 1, "box": [408, 362, 446, 378]},
        ])
        self._unresolved(self._inspect(
            _make_trace(boxes=((71, 50, 83, 55), (204, 181, 223, 189))),
            obs=_obs([_player(), _projectile(2, 77.000015258789, 52.0)])),
            "shadow_geometry_mismatch")
        boxes = ((203, 87, 215, 92), (204, 181, 223, 189))
        for frame in (1, 2, 3, 4, 5):
            obs = _obs([_player(), _projectile(animation_frame=frame)])
            before = json.dumps(obs, sort_keys=True)
            self.assertEqual(
                self._inspect(_make_trace(boxes=boxes), obs=obs)["status"],
                "candidate")
            self.assertEqual(json.dumps(obs, sort_keys=True), before)
            self.assertTrue(all("overlay_animation" not in entity
                                and "overlay_frame" not in entity
                                for entity in obs["entities"]))
        obs = _obs([_player(), _projectile(animation="", animation_frame=-1, frame=0)])
        result = self._inspect(_make_trace(boxes=boxes), obs=obs)
        self.assertEqual(result["status"], "candidate", result)
        self.assertEqual(result["shadows"], [
            {"draw": 0, "first": 0, "source": 2, "box": [406, 174, 430, 184]},
            {"draw": 0, "first": 2, "source": 1, "box": [408, 362, 446, 378]},
        ])
        self.assertNotIn("label", result)
        self.assertTrue(all("label" not in item for item in result["shadows"]))
        entities = [
            _player(), _bomb(2),
            _projectile(3, 94.000015258789, 45.5, animation_frame=0),
        ]
        result = self._inspect(
            _make_trace(boxes=((66, 42, 82, 49), (204, 181, 223, 189),
                               (88, 43, 100, 48))),
            obs=_obs(entities))
        self.assertEqual(result["shadows"], [
            {"draw": 0, "first": 0, "source": 2, "box": [132, 84, 164, 98]},
            {"draw": 0, "first": 2, "source": 1, "box": [408, 362, 446, 378]},
            {"draw": 0, "first": 4, "source": 3, "box": [176, 86, 200, 96]},
        ])
        boxes = ((66, 42, 82, 49), (204, 181, 223, 189))
        for animation_frame, entity_frame in ((17, 4), (19, 6), (25, 12)):
            obs = _obs([_player(), _bomb(
                animation_frame=animation_frame, frame=entity_frame)])
            self.assertEqual(
                self._inspect(_make_trace(boxes=boxes), obs=obs)["status"],
                "candidate")
        bombs = [
            _bomb(2, 74.000015258789, 45.5), _bomb(3, 197.50001525879, 45.5),
            _bomb(4, 148.000015258789, 65.0), _bomb(5, 271.5, 65.0),
            _bomb(6, 148.50001525879, 94.0),
        ]
        result = self._inspect(
            _make_trace(boxes=(
                (66, 42, 82, 49), (190, 42, 205, 49), (140, 62, 156, 68),
                (264, 62, 279, 68), (141, 91, 156, 97), (204, 181, 223, 189))),
            obs=_obs([_player(), *bombs]))
        self.assertEqual([item["box"] for item in result["shadows"]], [
            [132, 84, 164, 98], [380, 84, 410, 98], [280, 124, 312, 136],
            [528, 124, 558, 136], [282, 182, 312, 194], [408, 362, 446, 378],
        ])
        self._unresolved(self._inspect(
            _make_trace(boxes=((66, 42, 83, 49), (204, 181, 223, 189))),
            obs=_obs([_player(), _bomb()])), "shadow_geometry_mismatch")

    def test_rejects_unmeasured_entities_states_and_observations(self):
        boxes = ((66, 42, 82, 49), (204, 181, 223, 189))
        for obs in (
            _obs([_player(), _bomb(animation_frame=18)]),
            _obs([_player(), _bomb(animation_frame=0)]),
            _obs([_player(), _bomb(animation="Other")]),
            _obs([_player(), _bomb(sprite="gfx/009.000_Projectile.anm2")]),
            _obs([_player(), _bomb(vx=1.0)]),
            _obs([_player(), _bomb(vy=False)]),
            _obs([_player(), _bomb(animation_frame=True)]),
            _obs([_player(), _bomb(variant=False)]),
            _obs([_player(), _bomb(type=4.0)]),
            _obs([_player(), _bomb(visible=False)]),
        ):
            self._unresolved(self._inspect(
                _make_trace(boxes=boxes), obs=obs), "unsupported_entity")
        projectile_boxes = ((203, 87, 215, 92), (204, 181, 223, 189))
        for obs in (
            _obs([_player(), _projectile(animation="RegularTear6",
                                         animation_frame=0)]),
            _obs([_player(), _bomb(animation_frame=18),
                  _projectile(animation="RegularTear6", animation_frame=0)]),
            _obs([_player(), _projectile(animation="", animation_frame=-1)]),
            _obs([_player(), _projectile(animation="", animation_frame=-1,
                                         frame=1)]),
            _obs([_player(), _projectile(animation="", animation_frame=0,
                                         frame=0)]),
            _obs([_player(), _projectile(animation="RegularTear6",
                                         animation_frame=6)]),
            _obs([_player(), _projectile(animation="RegularTear6",
                                         animation_frame=True)]),
            _obs([_player(), _projectile(variant=False)]),
            _obs([_player(), _projectile(type=9.0)]),
        ):
            self._unresolved(self._inspect(
                _make_trace(boxes=projectile_boxes), obs=obs),
                "unsupported_entity")
        cases = (
            (_obs([_player(vx=1.0)]), "unsupported_entity"),
            (_obs([_player(animation="WalkRight")]), "unsupported_entity"),
            (_obs([_player(variant=1)]), "unsupported_entity"),
            (_obs([_player(visible=False)]), "unsupported_entity"),
            (_obs([_player(animation_frame=False)]), "unsupported_entity"),
            (_obs([_player(type=True)]), "unsupported_entity"),
            (_obs([_player(), _player(2)]), "unsupported_entities"),
            (_obs([_player(source=0)]), "invalid_entity_source"),
            (_obs([_player(), _player(source=1)]), "invalid_entity_source"),
            (_obs([_player()], hud={"character": 1}), "unsupported_character"),
            (_obs([_player()], players=2), "unsupported_observation"),
            (_obs([_player()], paused=True), "unsupported_observation"),
            (_obs([_projectile()]), "unsupported_entities"),
            (_obs([_player(), _projectile(animation="Other")]), "unsupported_entity"),
            (_obs([_player(), _projectile(type=10)]), "unsupported_entity"),
        )
        for obs, reason in cases:
            self._unresolved(self._inspect(_make_trace(), obs=obs), reason)

    def test_rejects_nonfinite_constants_and_projection_attributes(self):
        for constants in (
            {b"Color": (float("nan"), 1.0, 1.0, 1.0)},
            {b"Color": (float("inf"), 1.0, 1.0, 1.0)},
            {b"Color": (float("-inf"), 1.0, 1.0, 1.0)},
        ):
            self._unresolved(self._inspect(
                _make_trace(shadow_constants=constants)),
                "nonstandard_shadow_attributes")
        for constants in (
            {b"Color": (float("nan"), 0.24, 0.24, 0.24)},
            {b"Color": (0.24, 0.24, 0.24, True)},
        ):
            self._unresolved(self._inspect(
                _make_trace(consumer_constants=constants)),
                "nonstandard_shadow_attributes")
        for bad in (float("nan"), float("inf")):
            arrays = _shadow_arrays(((204, 181, 223, 189),))
            slot = list(_ATTR_NAMES).index(b"Color")
            dim, kind, norm, data = arrays[slot]
            values = list(struct.unpack(f"<{6 * dim}f", data))
            values[0] = bad
            arrays[slot] = (dim, kind, norm, struct.pack(f"<{len(values)}f", *values))
            self._unresolved(self._inspect(_make_trace(shadow_arrays=arrays)),
                             "nonstandard_shadow_attributes")
        for target, bad_value in (
            (shadows, (float("nan"), 1.0, 1.0, 1.0)),
            (shadows, (True, 1.0, 1.0, 1.0)),
            (shadows, None),
        ):
            if bad_value is None:
                patched = tuple(
                    (name, (float("inf"), 0.24, 0.24, 0.24)
                     if name == b"Color" else values)
                    for name, values in shadows._CONSUMER_CONSTANTS)
                attr = "_CONSUMER_CONSTANTS"
            else:
                patched = tuple(
                    (name, bad_value if name == b"Color" else values)
                    for name, values in shadows._SHADOW_CONSTANTS)
                attr = "_SHADOW_CONSTANTS"
            with patch.object(shadows, attr, patched):
                self._unresolved(self._inspect(_make_trace()),
                                 "nonstandard_shadow_attributes")
        cases = (
            (_make_trace(shadow_state=(1, 0, 0, 854, 480, 1, 771, 1, 771,
                                       1028, 516, 516, 1, 1, 1, 1, 1)),
             "unsupported_shadow_state"),
            (_make_trace(shadow_transform=(
                2 / 427, 0, 0, 0, 0, -2 / 240, 0, 0,
                0, 0, -0.001, 0, -1, 1, 0, 1)), "unsupported_shadow_transform"),
            (_make_trace(shadow_program=_OTHER_RAW), "unsupported_shadow_program"),
            (_make_trace(shadow_constants={b"ColorizeIn": (0.1, 0.0, 0.0, 0.0)}),
             "nonstandard_shadow_attributes"),
            (_make_trace(shadow_constants={b"TextureSize": (1024.0, 512.0)}),
             "nonstandard_shadow_attributes"),
            (_make_trace(shadow_texcoords=struct.pack(
                "<12f", 0.0, 0.0, 0.0, 49 / 64, 119 / 128, 0.0,
                119 / 128, 0.0, 0.0, 49 / 64, 119 / 128, 49 / 64)),
             "shadow_geometry_mismatch"),
        )
        for trace, reason in cases:
            self._unresolved(self._inspect(trace), reason)
        positions = bytearray(struct.pack("<18f", *(
            value for x, y in _quad_points((204, 181, 223, 189))
            for value in (x, y, -1.0))))
        struct.pack_into("<f", positions, 8, -1.5)
        self._unresolved(self._inspect(_make_trace(
            shadow_arrays=_shadow_arrays(((204, 181, 223, 189),),
                                         positions=bytes(positions)))),
            "shadow_geometry_mismatch")

    def test_accepts_128_projectiles_and_rejects_count_and_source_issues(self):
        player = _player(x=200.0, y=225.0)
        entities, boxes = [player], [(191, 221, 210, 229)]
        for row in range(8):
            for col in range(16):
                x, y = 20 + 25 * col, 20 + 25 * row
                entities.append(_projectile(2 + row * 16 + col, float(x), float(y)))
                boxes.append((x - 6, y - 2, x + 6, y + 2))
        self.assertEqual(len(entities), 129)
        result = self._inspect(_make_trace(boxes=tuple(boxes)), obs=_obs(entities))
        self.assertEqual(result["status"], "candidate", result)
        self.assertEqual([item["source"] for item in result["shadows"]],
                         list(range(1, 130)))
        self.assertEqual([item["first"] for item in result["shadows"]],
                         [2 * index for index in range(129)])
        self.assertEqual(result["shadows"][0]["box"], [382, 442, 420, 458])
        self._unresolved(self._inspect(
            _make_trace(boxes=tuple(boxes)),
            obs=_obs(entities + [_projectile(130, 410.0, 220.0)])),
            "unsupported_entities")
        entities = [_player(), _projectile(2)]
        good = ((203, 87, 215, 92), (204, 181, 223, 189))
        for trace, obs, reason in (
            (_make_trace(boxes=((203, 87, 215, 92),)), _obs(entities),
             "shadow_count_mismatch"),
            (_make_trace(boxes=((203, 87, 215, 92), (214, 181, 223, 189))),
             _obs(entities), "shadow_geometry_mismatch"),
            (_make_trace(boxes=(*good, good[1])), _obs(entities),
             "shadow_count_mismatch"),
            (_make_trace(boxes=good),
             _obs(entities + [_projectile(3, 208.50001525879, 89.5)]),
             "duplicate_shadow_source"),
        ):
            self._unresolved(self._inspect(trace, obs=obs), reason)

    def test_rejects_material_upload_and_shape_ambiguity(self):
        trace = _make_trace()
        for uploads in (
            {},
            _uploads(paths=("gfx/shadow.png", "gfx/shadow_large.png")),
            _uploads(paths=("gfx/shadow_large.png",)),
        ):
            self._unresolved(self._inspect(trace, uploads=uploads),
                             "shadow_upload_not_unique")
        self._unresolved(self._inspect(
            _make_trace(shadow_spec=(0x1908, 0x2601, 0x2600, 0x812F, 0x812F))),
            "invalid_shadow_texture")
        self._unresolved(self._inspect(_make_trace(include_shadow=False)),
                         "shadow_material_missing")
        self._unresolved(self._inspect(
            _make_trace(shadow_pixels=_SHADOW_PIXELS[:-4] + b"\xff\xff\xff\xff")),
            "shadow_material_missing")
        bad = bytearray(_SHADOW_PIXELS)
        bad[0:4] = b"\x00\x00\x00\xff"
        bad = bytes(bad)
        with patch.object(shadows, "_SHADOW_SHA", digest(bad)):
            self._unresolved(self._inspect(
                _make_trace(shadow_pixels=bad), uploads=_uploads(bad)),
                "invalid_shadow_shape")
        self._unresolved(self._inspect(_make_trace(extra_shadow_texture=True)),
                         "redundant_shadow_material")

    def test_rejects_occlusion_clipping_compositing_and_cleared_chain(self):
        overlapping_obs = _obs([
            _player(), _projectile(2), _projectile(3, 209.5, 89.5)])
        boxes = ((203, 87, 215, 92), (204, 87, 216, 92), (204, 181, 223, 189))
        self.assertEqual(self._inspect(
            _make_trace(boxes=boxes, zs=(-1.0, -1.01, -1.02)),
            obs=overlapping_obs)["status"], "candidate")
        self._unresolved(self._inspect(
            _make_trace(boxes=boxes, zs=(-1.01, -1.0, -1.02)),
            obs=overlapping_obs), "shadow_occlusion")
        self._unresolved(self._inspect(
            _make_trace(boxes=((-9, 181, 10, 189),)), obs=_obs([_player(x=0.0)])),
            "shadow_out_of_frame")
        self._unresolved(self._inspect(
            _make_trace(boxes=((204, 236, 223, 244),)), obs=_obs([_player(y=240.0)])),
            "shadow_out_of_frame")
        cases = (
            (_make_trace(include_consumer=False), "missing_shadow_composite"),
            (_make_trace(consumer_second=True), "redundant_shadow_composite"),
            (_make_trace(include_final=False), "shadow_not_presented"),
            (_make_trace(consumer_state=(1, 0, 0, 427, 240, 1, 771, 1, 771,
                                         1028, 516, 516, 1, 1, 1, 1, 1)),
             "unsupported_shadow_state"),
            (_make_trace(consumer_transform=(
                2 / 427, 0, 0, 0, 0, -2 / 240, 0, 0,
                0, 0, -0.001, 0, -1, 1, 0, 1)), "unsupported_shadow_transform"),
            (_make_trace(consumer_texcoords=struct.pack(
                "<12f", 0.0, 0.0, 0.0, 240 / 256, 427 / 512, 0.0,
                427 / 512, 0.0, 0.0, 240 / 256, 426 / 512, 240 / 256)),
             "invalid_shadow_composite"),
            (_make_trace(consumer_constants={b"Color": (1.0, 1.0, 1.0, 1.0)}),
             "nonstandard_shadow_attributes"),
        )
        for trace, reason in cases:
            self._unresolved(self._inspect(trace), reason)
        trace = _make_trace()
        self._unresolved(self._inspect(trace + _record_clear()),
                         "shadow_not_presented")
        for target in (_RT_ID, _WORLD_ID):
            boundary = _make_trace(include_final=False,
                                   include_consumer=target == _WORLD_ID)
            self.assertTrue(trace.startswith(boundary))
            self._unresolved(self._inspect(
                boundary + _record_clear() + trace[len(boundary):]),
                "shadow_not_presented")

    def test_invalid_inputs_fail_closed_without_raising(self):
        trace = _make_trace()
        draws = draw_groups(trace)
        for args in (
            (bytearray(trace), draws, _obs(), _uploads()),
            (trace[:-8], draws, _obs(), _uploads()),
            (b"IVG1", draws, _obs(), _uploads()),
            (trace, [], _obs(), _uploads()),
            (trace, draws[:-1], _obs(), _uploads()),
            (trace, draws, _obs(), {}),
            (trace, draws, _obs(), []),
            (trace, draws, {}, _uploads()),
            (trace, draws, _obs(bind_token="d" * 64), _uploads()),
            (trace, draws, _obs(binding="other"), _uploads()),
        ):
            result = inspect_shadows(*args)
            json.dumps(result, allow_nan=False)
            self._unresolved(result)
        tampered = [dict(draw) for draw in draws]
        tampered[0] = {**draws[0], "triangles": 3}
        self._unresolved(self._inspect(trace, draws=tampered),
                         "draw_inventory_mismatch")

    def test_calibrated_volley_and_single_stomp_preserve_shadows(self):
        for shots in (2, 6, 80):
            trace = _volley_trace(shots)
            draws = draw_groups(trace)
            obs = _volley_obs(shots)
            before = json.dumps(obs, sort_keys=True)
            volley = _fake_volley(trace, draws, shots)
            with patch.object(shadows, "_effect_volley", return_value=volley) as find:
                result = self._inspect(trace, obs=obs, draws=draws)
            find.assert_called_once_with(trace, draws, obs)
            self.assertEqual(json.dumps(obs, sort_keys=True), before)
            self.assertEqual(result["status"], "candidate", result)
            self.assertEqual(result["reason"],
                             "stationary_isaac_and_type9_beside_stomp_projection")
            expected = [
                {"draw": 0, "first": 2 * index, "source": 3 + index,
                 "box": [2 * value for value in box]}
                for index, box in enumerate(_shot_boxes(shots))
            ]
            expected.append({
                "draw": 0, "first": 2 * (shots + 1),
                "source": 1, "box": [408, 362, 446, 378],
            })
            self.assertEqual(result["shadows"], expected)
        pose = landing_templates.LANDING_STACKS[_VOLLEY_CONTROL]
        trace = _make_trace(shadow_arrays=_volley_arrays(
            [pose.quad, _PLAYER_BOX], warning_uv={0}, warning_tint={0}))
        obs = _obs([_player(), _volley_actor()])
        with patch.object(landing_templates, "stack", return_value=pose), \
                patch.object(shadows, "_effect_volley") as find:
            result = self._inspect(trace, obs=obs)
        find.assert_not_called()
        self.assertEqual(result, {
            "status": "candidate",
            "reason": "stationary_isaac_beside_stomp_projection",
            "shadows": [{
                "draw": 0, "first": 2, "source": 1,
                "box": [408, 362, 446, 378],
            }],
        })

    def test_rejects_volley_warning_metadata_actor_and_shadow_tampering(self):
        shots = 2
        obs = _volley_obs(shots)
        shot_boxes = _shot_boxes(shots)
        warning_cases = (
            ("first_slot", _volley_trace(shots, actual_warning_index=0), None),
            ("misplaced", _volley_trace(shots, warning_box=(260, 172, 332, 208)),
             "invalid_shadow_warning"),
            ("standard_uv", _volley_trace(shots, warning_uv=set()), None),
            ("standard_tint", _volley_trace(shots, warning_tint=set()), None),
            ("extra_quad", _volley_trace(
                shots, order=[*shot_boxes, _VOLLEY_WARNING, _VOLLEY_WARNING,
                              _PLAYER_BOX]), "shadow_count_mismatch"),
            ("extra_warning", _volley_trace(
                shots, actual_warning_index=2, warning_uv={1, 2},
                warning_tint={1, 2},
                order=[shot_boxes[0], _VOLLEY_WARNING, _VOLLEY_WARNING,
                       _PLAYER_BOX]), None),
        )
        for name, trace, reason in warning_cases:
            draws = draw_groups(trace)
            volley = _fake_volley(trace, draws, shots)
            with patch.object(shadows, "_effect_volley", return_value=volley):
                result = self._inspect(trace, obs=obs, draws=draws)
            self._unresolved(result, reason)
        trace = _volley_trace(shots)
        draws = draw_groups(trace)
        for overrides, reason in (
            ({"lane": "indicator"}, "unsupported_shadow_volley"),
            ({"variant": 22}, "unsupported_shadow_volley"),
            ({"tick": 16}, "unsupported_shadow_volley"),
            ({"tick": True}, "unsupported_shadow_volley"),
            ({"shots": 0}, "unsupported_shadow_volley"),
            ({"shots": 3}, "shadow_count_mismatch"),
            ({"shots": 1}, "shadow_count_mismatch"),
            ({"stack": "0" * 64}, "unsupported_shadow_volley"),
            ({"control": "0" * 64}, "unsupported_shadow_volley"),
        ):
            volley = _fake_volley(trace, draws, shots, **overrides)
            with patch.object(shadows, "_effect_volley", return_value=volley):
                result = self._inspect(trace, obs=obs, draws=draws)
            self._unresolved(result, reason)
        with patch.object(shadows, "_effect_volley", return_value=None):
            self._unresolved(self._inspect(trace, obs=obs, draws=draws),
                             "unsupported_entity")
        volley = _fake_volley(trace, draws, shots)
        base = _volley_obs(shots)

        def changed(change):
            wrong = json.loads(json.dumps(base))
            change(wrong["entities"])
            return wrong

        actor_cases = (
            ("actor_variant", changed(
                lambda entities: entities[1].update(variant=30)), "unsupported_entity"),
            ("actor_source", changed(
                lambda entities: entities[1].update(source=3)), "unsupported_entity"),
            ("actor_frame", changed(
                lambda entities: entities[1].update(frame=16, animation_frame=16)),
             "unsupported_entity"),
            ("actor_position", changed(
                lambda entities: entities[1].update(screen_x=292.5)), "unsupported_entity"),
            ("actor_after_shot", changed(
                lambda entities: entities.insert(1, entities.pop(2))), "unsupported_entity"),
            ("actor_before_player", changed(
                lambda entities: entities.insert(0, entities.pop(1))),
             "invalid_entity_source"),
            ("missing_player", changed(
                lambda entities: entities.pop(0)), "shadow_count_mismatch"),
            ("shot_phase", changed(
                lambda entities: entities[2].update(animation_frame=4)),
             "unsupported_entity"),
            ("shot_frame", changed(
                lambda entities: entities[2].update(frame=7)), "unsupported_entity"),
            ("shot_missing_frame", changed(
                lambda entities: entities[2].pop("frame")), "unsupported_entity"),
            ("shot_visible", changed(
                lambda entities: entities[2].update(visible=False)), "unsupported_entity"),
            ("shot_type", changed(
                lambda entities: entities[2].update(type=9.0)), "unsupported_entity"),
            ("shot_variant", changed(
                lambda entities: entities[2].update(variant=False)), "unsupported_entity"),
            ("shot_duplicate_source", changed(
                lambda entities: entities[3].update(source=entities[2]["source"])),
             "invalid_entity_source"),
            ("shot_actor_source", changed(
                lambda entities: entities[2].update(source=2)), "invalid_entity_source"),
            ("shot_player_source", changed(
                lambda entities: entities[2].update(source=1)), "invalid_entity_source"),
            ("missing_shot", changed(
                lambda entities: entities.pop(3)), "shadow_count_mismatch"),
            ("extra_shot", changed(
                lambda entities: entities.append(_projectile(
                    99, 200.0, 150.0, animation_frame=2, frame=8))),
             "shadow_count_mismatch"),
        )
        for name, wrong, reason in actor_cases:
            with patch.object(shadows, "_effect_volley", return_value=volley):
                result = self._inspect(trace, obs=wrong, draws=draws)
            self._unresolved(result, reason)
        shifted = (shot_boxes[0][0] + 1, *shot_boxes[0][1:])
        shadow_cases = (
            ("missing_shadow", _volley_trace(
                shots, actual_warning_index=1,
                order=[shot_boxes[0], _VOLLEY_WARNING, _PLAYER_BOX]),
             "shadow_count_mismatch"),
            ("shifted_shadow", _volley_trace(
                shots, actual_warning_index=2,
                order=[shifted, shot_boxes[1], _VOLLEY_WARNING, _PLAYER_BOX]),
             "shadow_geometry_mismatch"),
            ("duplicate_shadow", _volley_trace(
                shots, actual_warning_index=2,
                order=[shot_boxes[0], shot_boxes[0], _VOLLEY_WARNING, _PLAYER_BOX]),
             "redundant_shadow"),
        )
        for name, bad_trace, reason in shadow_cases:
            bad_draws = draw_groups(bad_trace)
            volley = _fake_volley(bad_trace, bad_draws, shots)
            with patch.object(shadows, "_effect_volley", return_value=volley):
                result = self._inspect(bad_trace, obs=obs, draws=bad_draws)
            self._unresolved(result, reason)
