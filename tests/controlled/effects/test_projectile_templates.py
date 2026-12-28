from __future__ import annotations

import json
import struct
import unittest
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from unittest.mock import patch

from isaacvision.controlled.capture.graphics import records
from isaacvision.controlled.capture.segment import draw_groups
from isaacvision.controlled.effects import projectile_templates
from isaacvision.controlled.effects.projectile_templates import (
    inspect_projectiles,
    origin_matches,
)
from isaacvision.controlled.io import digest

_TOKEN = "c" * 64
_UPLOAD_SIZE = (64, 64)
_UV = (16, 16, 48, 48)
_RAW_ATLAS = bytes((index * 37 + 11) % 256 for index in range(_UPLOAD_SIZE[0] * _UPLOAD_SIZE[1] * 4))
_RAW_OTHER = bytes((index * 13 + 7) % 256 for index in range(8 * 8 * 4))
_SHADER = (b"synthetic projectile vertex", b"synthetic projectile fragment")
_DEFAULT_BOXES = ((100, 80, 164, 144), (200, 120, 264, 184))
_DEFAULT_SOURCES = (2, 3)
_DEFAULT_ORIGINS = {2: (66.0, 65.0), 3: (116.0, 85.0)}
_DEFAULT = object()
_ATLAS_ID = 100
_OTHER_ID = 200
_PROGRAM = 12
_TARGET = 1000
_QUAD_CORNERS = ((0, 0), (0, 1), (1, 0), (1, 0), (0, 1), (1, 1))
_ADDITIONAL_TRACKS = {
    (4, 0, 0): {
        "sprite": "gfx/004.000_Bomb.anm2", "animation": "Pulse",
        "animation_frame": 17, "vx": 0.0, "vy": 0.0,
    },
    (1000, 21, 0): {
        "sprite": "gfx/1000.021_Tiny Bug.anm2", "animation": "Idle",
        "animation_frame": 0, "vx": 1.0, "vy": 2.0,
    },
    (1000, 33, 0): {
        "sprite": "gfx/1000.033_Tiny Fly.anm2", "animation": "Idle",
        "animation_frame": 1, "vx": 1.0, "vy": 2.0,
    },
    (1000, 68, 0): {
        "sprite": "gfx/1000.021_Tiny Bug.anm2", "animation": "Idle",
        "animation_frame": 0, "vx": 0.0, "vy": 0.0,
    },
}


@dataclass(frozen=True)
class _Volley:
    stack: str
    lane: str
    variant: int
    shots: int
    tick: int


_EFFECT_MEASURED = {
    30: {
        "lane": "indicator",
        "sprite": "gfx/1000.030_Dr. Fetus Target.anm2",
        "animation": "Blink", "animation_frame": 1, "layers": 2,
        "screen_x": 291.5, "screen_y": 178.5, "x": 440.0, "y": 370.0,
    },
    153: {
        "lane": "indicator",
        "sprite": "gfx/1000.153_occult target.anm2",
        "animation": "Blink", "animation_frame": 1, "layers": 2,
        "screen_x": 135.50001525879, "screen_y": 178.5, "x": 200.0, "y": 370.0,
    },
    29: {
        "lane": "landing_shadows",
        "sprite": "gfx/1000.029_Mom Foot Stomp.anm2",
        "animation": "Stomp", "animation_frame": 8, "layers": 3,
        "screen_x": 291.5, "screen_y": 178.5, "x": 440.0, "y": 370.0,
    },
    22: {
        "lane": "creeps",
        "sprite": "gfx/1000.022_Creep (Red).anm2",
        "animation": "Blood04", "animation_frame": 17, "layers": 1,
        "screen_x": 165.00001525879, "screen_y": 113.5, "x": 245.0, "y": 270.0,
    },
}
_EFFECT_STACK = "a" * 64


def _words(*values):
    return struct.pack(f"<{len(values)}I", *values)


def _name(value):
    return _words(len(value)) + value


def _record_texture(uid, pixels, *, size, spec=projectile_templates._TEXTURE_SPEC,
                    saved=True):
    width, height = size
    return (_words(ord("T"), uid, width, height, *spec, int(saved))
            + (pixels if saved else b""))


def _record_program(shader=_SHADER, attrs=None):
    attrs = projectile_templates._PROGRAM_ATTRS if attrs is None else attrs
    vertex, fragment = shader
    body = bytearray(_words(ord("P"), _PROGRAM, 0x8B31, len(vertex)))
    body += vertex
    body += _words(0x8B30, len(fragment))
    body += fragment
    body += _words(len(attrs))
    for slot, name in attrs:
        body += _words(slot) + _name(name)
    return bytes(body)


def _record_state(target=_TARGET, tail=None):
    tail = projectile_templates._STATE_TAIL if tail is None else tail
    return _words(ord("S"), target, *tail)


def _record_transform(matrix=None):
    matrix = projectile_templates._PROJECTION if matrix is None else matrix
    return (_words(ord("U"), _PROGRAM, 0x8B5C) + _name(b"Transform")
            + struct.pack("<16f", *matrix))


def _record_sampler(texture, *, unit=0, name=b"Texture0"):
    return (_words(ord("U"), _PROGRAM, 0x8B5E) + _name(name)
            + _words(unit, texture) + bytes(56))


def _record_draw(arrays):
    vertices = len(arrays[0][3]) // 12
    body = bytearray(_words(ord("D"), _PROGRAM, vertices))
    for slot in sorted(arrays):
        width, kind, normalized, data = arrays[slot]
        body += _words(slot, width, kind, normalized) + data
    body += _words(0xFFFFFFFF)
    return bytes(body)


def _frame_color(tint):
    value = tint / 255
    return (value, value, value, 1.0)


def _arrays(boxes, sources, *, marker_override=None, color=None,
            colors=None, vertex_color_override=None,
            nonfinite_constant=None, texture_size=None,
            uv_shift=False, uv_mirror=False,
            position_shift=False, corner_move=False, swap_corner=False,
            z_variation=False, nonfinite=False, extra_box=None,
            extra_source=2, omit_slot=None, extra_slot=False):
    atlas_w, atlas_h = projectile_templates._ATLAS_SIZE
    u0, v0, u1, v1 = (float(value) for value in projectile_templates._UV)
    uv_corners = [
        (u0 / atlas_w, v0 / atlas_h), (u0 / atlas_w, v1 / atlas_h),
        (u1 / atlas_w, v0 / atlas_h), (u1 / atlas_w, v0 / atlas_h),
        (u0 / atlas_w, v1 / atlas_h), (u1 / atlas_w, v1 / atlas_h),
    ]
    if uv_mirror:
        uv_corners = [
            (u1 / atlas_w, v0 / atlas_h), (u1 / atlas_w, v1 / atlas_h),
            (u0 / atlas_w, v0 / atlas_h), (u0 / atlas_w, v0 / atlas_h),
            (u1 / atlas_w, v1 / atlas_h), (u0 / atlas_w, v1 / atlas_h),
        ]
    all_boxes = list(boxes)
    all_sources = list(sources)
    if extra_box is not None:
        all_boxes.append(extra_box)
        all_sources.append(extra_source)
    positions, texels, markers = [], [], []
    for index, (box, source) in enumerate(zip(all_boxes, all_sources, strict=True)):
        left, top, right, bottom = (value / 2 for value in box)
        z = -1.1 - 0.01 * index
        points = [(left if u == 0 else right,
                   top if v == 0 else bottom, z)
                  for u, v in _QUAD_CORNERS]
        if position_shift and index == 0:
            points[0] = (points[0][0] + 0.25, points[0][1], z)
        if corner_move and index == 0:
            points[2] = (points[2][0] - 0.5, points[2][1], z)
        if swap_corner and index == 0:
            points[0], points[1] = points[1], points[0]
        if z_variation and index == 0:
            points[0] = (points[0][0], points[0][1], z + 0.2)
        if nonfinite and index == 0:
            points[0] = (float("nan"), points[0][1], z)
        uv = list(uv_corners)
        if uv_shift and index == 0:
            uv[0] = (uv[0][0] + 0.01, uv[0][1])
        positions.extend(points)
        texels.extend(uv)
        marker = ((0.0, 0.0, 0.0, 0.0) if source is None
                  else (137.125, float(source), 0.625, 0.0))
        if marker_override is not None:
            marker = marker_override[index]
        markers.extend([marker] * 6)
    vertices = len(positions)
    if colors is not None:
        if len(colors) != len(all_boxes):
            raise ValueError("color count mismatch")
        vertex_colors = [item for item in colors for _ in range(6)]
    else:
        base = _frame_color(100) if color is None else color
        vertex_colors = [base] * vertices
    if vertex_color_override is not None:
        index, value = vertex_color_override
        vertex_colors[index] = value
    texture_size = ((float(atlas_w), float(atlas_h))
                    if texture_size is None else texture_size)

    def constant(width, values):
        return (width, 0x1406, 0,
                struct.pack(f"<{width}f", *values) * vertices)

    arrays = {
        0: (3, 0x1406, 0,
            struct.pack(f"<{vertices * 3}f",
                        *(value for point in positions for value in point))),
        1: (4, 0x1406, 0,
            struct.pack(f"<{vertices * 4}f",
                        *(value for item in vertex_colors for value in item))),
        2: (2, 0x1406, 0,
            struct.pack(f"<{vertices * 2}f",
                        *(value for uv in texels for value in uv))),
        3: (4, 0x1406, 0,
            struct.pack(f"<{vertices * 4}f",
                        *(value for marker in markers for value in marker))),
        4: constant(3, (0.0, 0.0, 0.0)),
        5: constant(2, texture_size),
        6: constant(1, (0.0,)),
        7: constant(3, (0.0, 0.0, 0.0)),
    }
    if omit_slot is not None:
        arrays.pop(omit_slot)
    if extra_slot:
        arrays[8] = constant(1, (0.0,))
    if nonfinite_constant is not None:
        slot, values = nonfinite_constant
        width = len(values)
        arrays[slot] = (width, 0x1406, 0,
                        struct.pack(f"<{width}f", *values) * vertices)
    return vertices, arrays


def _make_trace(*, boxes=_DEFAULT_BOXES, sources=_DEFAULT_SOURCES,
                arrays_options=None, atlas_pixels=_RAW_ATLAS,
                atlas_size=None, atlas_spec=None, atlas_saved=True,
                extra_atlas=False, include_atlas=True, other_texture=True,
                shader=_SHADER, attrs=None, tail=None, matrix=None,
                sampler_texture=None, extra_sampler=False,
                extra_atlas_draw=False, other_draw_source=None, no_raw_other=False):
    arrays_options = {} if arrays_options is None else arrays_options
    _vertices, arrays = _arrays(boxes, sources, **arrays_options)
    trace = bytearray(b"IVG1" + _TOKEN.encode() + struct.pack("<Q", 1))
    if include_atlas:
        size = projectile_templates._ATLAS_SIZE if atlas_size is None else atlas_size
        spec = (projectile_templates._TEXTURE_SPEC
                if atlas_spec is None else atlas_spec)
        trace.extend(_record_texture(
            _ATLAS_ID, atlas_pixels, size=size, spec=spec, saved=atlas_saved))
        if extra_atlas:
            trace.extend(_record_texture(
                _ATLAS_ID + 1, atlas_pixels, size=size, spec=spec,
                saved=atlas_saved))
    if other_texture:
        trace.extend(_record_texture(
            _OTHER_ID, _RAW_OTHER, size=(8, 8), saved=not no_raw_other))
    trace.extend(_record_program(shader, attrs))
    trace.extend(_record_state(tail=tail))
    trace.extend(_record_transform(matrix))
    texture = _ATLAS_ID if sampler_texture is None else sampler_texture
    trace.extend(_record_sampler(texture))
    if extra_sampler:
        trace.extend(_record_sampler(_ATLAS_ID, unit=1, name=b"Texture1"))
    trace.extend(_record_draw(arrays))
    if extra_atlas_draw:
        _extra_vertices, extra_arrays = _arrays(((_DEFAULT_BOXES[0]),), (None,))
        trace.extend(_record_state(tail=tail))
        trace.extend(_record_transform(matrix))
        trace.extend(_record_sampler(_ATLAS_ID))
        trace.extend(_record_draw(extra_arrays))
    if other_draw_source is not None:
        _extra_vertices, extra_arrays = _arrays(
            ((_DEFAULT_BOXES[0]),), (other_draw_source,))
        trace.extend(_record_state(tail=tail))
        trace.extend(_record_transform(matrix))
        trace.extend(_record_sampler(_OTHER_ID))
        trace.extend(_record_draw(extra_arrays))
    return bytes(trace)


def _make_baseline_trace(*, include_atlas=False, atlas_draw=False,
                         shader=_SHADER, arrays_options=None):
    arrays_options = {} if arrays_options is None else arrays_options
    _vertices, arrays = _arrays(((_DEFAULT_BOXES[0]),), (1,), **arrays_options)
    trace = bytearray(b"IVG1" + _TOKEN.encode() + struct.pack("<Q", 1))
    if include_atlas:
        trace.extend(_record_texture(
            _ATLAS_ID, _RAW_ATLAS, size=projectile_templates._ATLAS_SIZE))
    trace.extend(_record_texture(_OTHER_ID, _RAW_OTHER, size=(8, 8)))
    trace.extend(_record_program(shader))
    trace.extend(_record_state())
    trace.extend(_record_transform())
    trace.extend(_record_sampler(_ATLAS_ID if atlas_draw else _OTHER_ID))
    trace.extend(_record_draw(arrays))
    return bytes(trace)


def _trace_shaders(trace):
    for kind, args in records(trace):
        if kind == "program":
            return [digest(source) for _, source in args[1]]
    raise AssertionError("missing program")


def _groups(trace, claims, *, shader_hashes=None):
    draws = draw_groups(trace)
    shader_hashes = _trace_shaders(trace) if shader_hashes is None else shader_hashes
    by_source = defaultdict(list)
    for source, draw, first, count in claims:
        by_source[source].append({
            "draw": draw, "first": first, "count": count,
            "shaders": list(shader_hashes),
        })
    groups = [
        {"id": f"entity-{source}", "source": source, "ranges": ranges}
        for source, ranges in sorted(by_source.items())
    ]
    unresolved = 0
    for draw_index, draw in enumerate(draws):
        spans = sorted(
            (span["first"], span["count"])
            for group in groups for span in group["ranges"]
            if span["draw"] == draw_index
        )
        offset = 0
        for first, count in spans:
            if first > offset:
                groups.append({
                    "id": f"unresolved-{draw_index}-{unresolved}",
                    "source": None,
                    "ranges": [{"draw": draw_index, "first": offset,
                                "count": first - offset,
                                "shaders": list(shader_hashes)}],
                })
                unresolved += 1
            offset = max(offset, first + count)
        if offset < draw["triangles"]:
            groups.append({
                "id": f"unresolved-{draw_index}-{unresolved}",
                "source": None,
                "ranges": [{"draw": draw_index, "first": offset,
                            "count": draw["triangles"] - offset,
                            "shaders": list(shader_hashes)}],
            })
            unresolved += 1
    return groups


def _default_claims(sources=_DEFAULT_SOURCES):
    return [(source, 0, 2 * index, 2)
            for index, source in enumerate(sources)]


def _player(source=1, **overrides):
    entity = {
        "source": source, "type": 1, "variant": 0, "subtype": 0,
        "sprite": "gfx/001.000_Player.anm2", "animation": "WalkDown",
        "animation_frame": 0, "screen_x": 213.5, "screen_y": 185.0,
        "vx": 0.0, "vy": 0.0, "visible": True,
    }
    entity.update(overrides)
    return entity


def _projectile(source=2, **overrides):
    screen_x, screen_y = _DEFAULT_ORIGINS.get(source, (208.5, 89.5))
    entity = {
        "source": source, "type": 9, "variant": 0, "subtype": 0,
        "sprite": "gfx/009.000_Projectile.anm2", "animation": "RegularTear6",
        "animation_frame": 4, "screen_x": screen_x, "screen_y": screen_y,
        "vx": 5.0, "vy": 2.0, "visible": True,
    }
    entity.update(overrides)
    return entity


def _additional(source=4, kind=(4, 0, 0), **overrides):
    type_, variant, subtype = kind
    entity = {
        "source": source, "type": type_, "variant": variant, "subtype": subtype,
        "screen_x": 100.0, "screen_y": 100.0, "visible": True,
    }
    entity.update(_ADDITIONAL_TRACKS[kind])
    entity.update(overrides)
    return entity


def _obs(projectile_sources=_DEFAULT_SOURCES, *, entities=None, **overrides):
    if entities is None:
        entities = [_player()] + [_projectile(source=source)
                                  for source in projectile_sources]
    observation = {
        "bind_token": _TOKEN, "binding": "egl-swap-mailbox-v1",
        "players": 1, "greedy": False, "paused": False, "player_dead": False,
        "hud_visible": True, "hud": {"character": 0},
        "entities": entities,
    }
    observation.update(overrides)
    return observation


def _uploads():
    return {(*_UPLOAD_SIZE, digest(_RAW_ATLAS)): ["gfx/bulletatlas.png"]}


def _effect(variant=30, source=2, **overrides):
    measured = _EFFECT_MEASURED.get(variant, _EFFECT_MEASURED[30])
    entity = {
        "source": source, "type": 1000, "variant": variant, "subtype": 0,
        "sprite": measured["sprite"], "animation": measured["animation"],
        "animation_frame": measured["animation_frame"],
        "layers": measured["layers"], "overlay_animation": "",
        "overlay_frame": -1, "frame": 8,
        "screen_x": measured["screen_x"], "screen_y": measured["screen_y"],
        "x": measured["x"], "y": measured["y"], "vx": 0.0, "vy": 0.0,
        "visible": True,
    }
    entity.update(overrides)
    return entity


def _effect_projectile(source, box, gap, **overrides):
    entity = {
        "source": source, "type": 9, "variant": 0, "subtype": 0,
        "sprite": "gfx/009.000_Projectile.anm2",
        "animation": "RegularTear6", "animation_frame": 2,
        "layers": 1, "overlay_animation": "", "overlay_frame": -1,
        "frame": 8,
        "screen_x": (box[0] + box[2]) / 4,
        "screen_y": (box[1] + box[3]) / 4 + gap / 2,
        "x": 0.0, "y": 0.0, "vx": 0.0, "vy": 0.0, "visible": True,
    }
    entity.update(overrides)
    return entity


def _effect_obs(variant=30, *, gaps=(26.0, 26.0), boxes=None, tick=8,
                entities=None, **overrides):
    if entities is None:
        boxes = _DEFAULT_BOXES if boxes is None else boxes
        entities = [_player(), _effect(variant)] + [
            _effect_projectile(index + 3, box, gap)
            for index, (box, gap) in enumerate(zip(boxes, gaps, strict=True))
        ]
    return _obs(entities=entities, tick=tick, **overrides)


def _effect_claims(sources=(3, 4)):
    claims = [(source, 0, index * 2, 2)
              for index, source in enumerate(sources)]
    claims.append((2, 1, 0, 2))
    return claims


def _make_effect_trace(*, boxes=_DEFAULT_BOXES, sources=(3, 4), **options):
    arrays_options = dict(options.pop("arrays_options", {}))
    arrays_options.setdefault(
        "colors", [_frame_color(360)] * len(boxes))
    return _make_trace(
        boxes=boxes, sources=sources, other_draw_source=2,
        arrays_options=arrays_options, **options)


def _volley(variant=30, shots=2, *, stack=_EFFECT_STACK, tick=8, lane=None):
    measured = _EFFECT_MEASURED.get(variant)
    if lane is None:
        lane = "indicator" if measured is None else measured["lane"]
    return _Volley(
        stack=stack, lane=lane, variant=variant, shots=shots, tick=tick)


class _SyntheticProjectileTemplateTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(projectile_templates, "_ATLAS_SIZE", _UPLOAD_SIZE))
        self.enterContext(patch.object(projectile_templates, "_ATLAS_SHA", digest(_RAW_ATLAS)))
        self.enterContext(patch.object(projectile_templates, "_UV", _UV))
        self.enterContext(patch.object(
            projectile_templates, "SPRITE_SHADER", tuple(map(digest, _SHADER))))

    def inspect(self, trace=_DEFAULT, *, obs=_DEFAULT, draws=_DEFAULT,
                groups=_DEFAULT, uploads=_DEFAULT, claims=None,
                shader_hashes=None, additional_sources=_DEFAULT,
                ambient_stack=_DEFAULT, effect_stack=_DEFAULT):
        trace = _make_trace() if trace is _DEFAULT else trace
        obs = _obs() if obs is _DEFAULT else obs
        draws = draw_groups(trace) if draws is _DEFAULT else draws
        uploads = _uploads() if uploads is _DEFAULT else uploads
        if groups is _DEFAULT:
            groups = _groups(trace, _default_claims() if claims is None else claims,
                             shader_hashes=shader_hashes)
        kwargs = {}
        if additional_sources is not _DEFAULT:
            kwargs["additional_sources"] = additional_sources
        if ambient_stack is not _DEFAULT:
            kwargs["ambient_stack"] = ambient_stack
        if effect_stack is not _DEFAULT:
            kwargs["effect_stack"] = effect_stack
        result = inspect_projectiles(trace, draws, obs, uploads, groups, **kwargs)
        json.dumps(result, allow_nan=False)
        self.assertEqual(set(result), {"status", "reason", "projectiles"})
        self.assertTrue(result["reason"])
        return result

    def effect_inspect(self, trace=_DEFAULT, *, obs=_DEFAULT, draws=_DEFAULT,
                       groups=_DEFAULT, uploads=_DEFAULT, claims=None,
                       additional_sources=frozenset({2}), effect_stack=_EFFECT_STACK,
                       found=_DEFAULT, ambient_stack=_DEFAULT,
                       shader_hashes=None):
        trace = _make_effect_trace() if trace is _DEFAULT else trace
        obs = _effect_obs() if obs is _DEFAULT else obs
        if claims is None:
            claims = _effect_claims()
        if draws is _DEFAULT:
            draws = draw_groups(trace)
        if groups is _DEFAULT:
            groups = _groups(trace, claims, shader_hashes=shader_hashes)
        uploads = _uploads() if uploads is _DEFAULT else uploads
        if found is _DEFAULT:
            found = _volley()
        options = ({"side_effect": found} if isinstance(found, Exception)
                   else {"return_value": found})
        with patch.object(projectile_templates.effect_volleys, "find",
                          autospec=False, **options) as find:
            kwargs = {"additional_sources": additional_sources,
                      "effect_stack": effect_stack}
            if ambient_stack is not _DEFAULT:
                kwargs["ambient_stack"] = ambient_stack
            result = inspect_projectiles(
                trace, draws, obs, uploads, groups, **kwargs)
            self.find_calls = find.call_count
        json.dumps(result, allow_nan=False)
        self.assertEqual(set(result), {"status", "reason", "projectiles"})
        self.assertTrue(result["reason"])
        return result

    def assert_unresolved(self, result, reason=None):
        self.assertEqual(result["status"], "unresolved", result)
        self.assertEqual(result["projectiles"], [], result)
        if reason is not None:
            self.assertEqual(result["reason"], reason, result)
            self.assertEqual(set(result), {"status", "reason", "projectiles"})

    def test_candidate_reports_projected_boxes_and_allows_baseline(self):
        result = self.inspect()
        self.assertEqual(result, {
            "status": "candidate",
            "reason": "basic_character_and_type9_regular_tear_match",
            "projectiles": [
                {"draw": 0, "first": 0, "source": 2, "box": [100, 80, 164, 144]},
                {"draw": 0, "first": 2, "source": 3, "box": [200, 120, 264, 184]},
            ],
        })
        obs = _obs(entities=[_player(), _projectile(3), _projectile(2)])
        self.assertEqual(self.inspect(obs=obs), result)
        trace = _make_baseline_trace()
        claims = [(1, 0, 0, 2)]
        obs = _obs(entities=[_player()])
        for uploads in (_uploads(), {}):
            with self.subTest(baseline_uploads=bool(uploads)):
                self.assertEqual(
                    self.inspect(trace, obs=obs, uploads=uploads, claims=claims),
                    {"status": "candidate",
                     "reason": "basic_character_without_projectiles",
                     "projectiles": []})
        for bad in (_make_baseline_trace(include_atlas=True),
                    _make_baseline_trace(include_atlas=True, atlas_draw=True)):
            with self.subTest(baseline_atlas=True):
                self.assert_unresolved(
                    self.inspect(bad, obs=obs, claims=claims),
                    "unexpected_projectile_geometry")

    def test_rejects_upload_program_geometry_and_group_tampering(self):
        trace = _make_trace()
        self.assert_unresolved(self.inspect(trace, uploads={}),
                               "ambiguous_projectile_upload")
        uploads = _uploads()
        key = next(iter(uploads))
        for bad_uploads in (
            {**uploads, key: ["gfx/bulletatlas.png", "gfx/other.png"]},
            {**uploads, (8, 8, digest(_RAW_OTHER)): ["gfx/bulletatlas.png"]},
            {**uploads, key: ["gfx/other.png"]},
        ):
            self.assert_unresolved(self.inspect(trace, uploads=bad_uploads),
                                   "ambiguous_projectile_upload")
        cases = (
            (_make_trace(extra_atlas=True), "redundant_projectile_atlas"),
            (_make_trace(atlas_saved=False), "missing_projectile_atlas"),
            (_make_trace(atlas_spec=(0x1908, 0x2601, 0x2600, 0x812F, 0x812F)),
             "invalid_projectile_atlas"),
            (_make_trace(sampler_texture=_OTHER_ID), "invalid_projectile_sampler"),
            (_make_trace(extra_sampler=True), "invalid_projectile_sampler"),
            (_make_trace(boxes=_DEFAULT_BOXES, include_atlas=False,
                         sampler_texture=_OTHER_ID), "missing_projectile_atlas"),
            (_make_trace(shader=(b"other vs", b"other fs")),
             "unsupported_projectile_program"),
            (_make_trace(attrs=[(slot, b"Bad" if slot == 7 else name)
                                for slot, name in projectile_templates._PROGRAM_ATTRS]),
             "unsupported_projectile_program"),
            (_make_trace(tail=(1, 0, 0, 427, 240, 1, 771, 1, 771,
                               1028, 516, 516, 1, 1, 1, 1, 1)),
             "unsupported_projectile_state"),
            (_make_trace(matrix=(2 / 427, 0, 0, 0, 0, -2 / 240, 0, 0,
                                 0, 0, -0.001, 0, -1, 1, 0, 1)),
             "unsupported_projectile_projection"),
            (_make_trace(matrix=(2 / 427, 0, 0, 0, 0, 2 / 240, 0, 0,
                                 0, 0, -0.001, 0, -0.5, -1, 0, 1)),
             "unsupported_projectile_projection"),
            (_make_trace(arrays_options={"color": (1.0, 1.0, 1.0, 1.0)}),
             "nonstandard_projectile_attributes"),
            (_make_trace(arrays_options={"texture_size": (8.0, 8.0)}),
             "nonstandard_projectile_attributes"),
            (_make_trace(arrays_options={"omit_slot": 3}),
             "nonstandard_projectile_attributes"),
            (_make_trace(arrays_options={"extra_slot": True}),
             "nonstandard_projectile_attributes"),
            (_make_trace(arrays_options={"nonfinite": True}),
             "nonstandard_projectile_attributes"),
            (_make_trace(arrays_options={"position_shift": True}),
             "projectile_projection_not_integral"),
            (_make_trace(arrays_options={"corner_move": True}),
             "unsupported_projectile_geometry"),
            (_make_trace(arrays_options={"swap_corner": True}),
             "unsupported_projectile_geometry"),
            (_make_trace(arrays_options={"z_variation": True}),
             "unsupported_projectile_geometry"),
            (_make_trace(arrays_options={"uv_shift": True}),
             "unsupported_projectile_uv"),
            (_make_trace(arrays_options={"uv_mirror": True}),
             "unsupported_projectile_uv"),
            (_make_trace(arrays_options={
                "marker_override": [(137.125, 1.0, 0.625, 0.0),
                                    (137.125, 3.0, 0.625, 0.0)]}),
             "invalid_projectile_source"),
            (_make_trace(arrays_options={
                "marker_override": [(137.125, 2.0, 0.625, 0.5),
                                    (137.125, 3.0, 0.625, 0.0)]}),
             "invalid_projectile_source"),
            (_make_trace(extra_atlas_draw=True), "unclaimed_projectile_geometry"),
        )
        for bad_trace, reason in cases:
            with self.subTest(reason=reason):
                self.assert_unresolved(self.inspect(bad_trace), reason)
        for box, reason in (
            ((100, 80, 148, 144), "unsupported_projectile_geometry"),
            ((-20, 80, 44, 144), "projectile_out_of_frame"),
        ):
            self.assert_unresolved(self.inspect(
                _make_trace(boxes=(box,), sources=(2,)),
                obs=_obs(projectile_sources=(2,)), claims=[(2, 0, 0, 2)]),
                reason)
        mismatched = _make_trace()
        with patch.object(projectile_templates, "_ATLAS_SIZE", (32, 64)):
            self.assert_unresolved(self.inspect(mismatched),
                                   "invalid_projectile_atlas")
        self.assert_unresolved(
            self.inspect(trace, obs=_obs(projectile_sources=(1, 3))),
            "invalid_entity_source")
        self.assert_unresolved(self.inspect(trace, claims=[(2, 0, 0, 2)]),
                               "invalid_projectile_source")
        for claims in (
            [(2, 0, 0, 2), (3, 0, 0, 2), (2, 0, 2, 2)],
            [(2, 0, 0, 2), (3, 0, 1, 2)],
        ):
            self.assert_unresolved(self.inspect(trace, claims=claims),
                                   "invalid_group_partition")
        same_source = _make_trace(arrays_options={
            "marker_override": [(137.125, 2.0, 0.625, 0.0),
                                (137.125, 2.0, 0.625, 0.0)]})
        self.assert_unresolved(
            self.inspect(same_source, claims=[(2, 0, 0, 4)]),
            "projectile_source_not_one_quad")
        for mutate, reason in (
            (lambda g: g[0].update(source=99), "invalid_group_source"),
            (lambda g: g[0]["ranges"][0].update(shaders=["0" * 64, "1" * 64]),
             "group_shader_mismatch"),
            (lambda g: g[0]["ranges"][0].update(count=1), "invalid_group_partition"),
            (lambda g: g[0].update(source=1), "invalid_projectile_source"),
        ):
            groups = _groups(trace, _default_claims())
            mutate(groups)
            self.assert_unresolved(self.inspect(trace, groups=groups), reason)

    def test_rejects_unsupported_entities_and_bindings(self):
        trace = _make_trace()
        cases = (
            (_obs(bind_token="d" * 64), "unbound_trace"),
            (_obs(binding="other"), "unsupported_observation"),
            (_obs(players=2), "unsupported_observation"),
            (_obs(greedy=True), "unsupported_observation"),
            (_obs(paused=True), "unsupported_observation"),
            (_obs(player_dead=True), "unsupported_observation"),
            (_obs(hud_visible=False), "unsupported_observation"),
            (_obs(hud={"character": 1}), "unsupported_character"),
            (_obs(entities=[_player()]), "invalid_group_source"),
            (_obs(entities=[_player(vx=1.0)]), "unsupported_entity"),
            (_obs(entities=[_player(animation="WalkRight")]), "unsupported_entity"),
            (_obs(entities=[_player(variant=1)]), "unsupported_entity"),
            (_obs(entities=[_player(visible=False)]), "unsupported_entity"),
            (_obs(entities=[_player(), _player(2)]), "unsupported_entities"),
            (_obs(entities=[_projectile()]), "unsupported_entities"),
            (_obs(entities=[_player(), _projectile(animation="")]),
             "unsupported_entity"),
            (_obs(entities=[_player(), _projectile(animation_frame=-1)]),
             "unsupported_entity"),
            (_obs(entities=[_player(), _projectile(animation_frame=0)]),
             "unsupported_entity"),
            (_obs(entities=[_player(), _projectile(animation_frame=True)]),
             "unsupported_entity"),
            (_obs(entities=[_player(), _projectile(type=True)]),
             "unsupported_entity"),
            (_obs(entities=[_player(), _projectile(type=10)]),
             "unsupported_entity"),
            (_obs(entities=[_player(), _projectile(variant=False)]),
             "unsupported_entity"),
            (_obs(entities=[_player(), _projectile(visible=False)]),
             "unsupported_entity"),
            (_obs(entities=[_player(), _projectile(source=0)]),
             "invalid_entity_source"),
            (_obs(entities=[_player(), _projectile(vx=float("nan"))]),
             "unsupported_entity"),
        )
        for obs, reason in cases:
            with self.subTest(reason=reason):
                self.assert_unresolved(self.inspect(trace, obs=obs), reason)

    def test_accepts_measured_tear_frames_and_rejects_color_origin_and_nonfinite(self):
        cases = (
            (1, 210, (30,), (30,)),
            (2, 360, (29, 30), (29, 30)),
            (3, 360, (29, 30), (29, 30)),
            (4, 100, (17, 18, 19, 20), (17, 18, 19, 20)),
            (5, 100, (28, 29), (28, 29)),
        )
        for frame, tint, accepted, rejected in cases:
            for gap in accepted:
                obs = _obs(entities=[
                    _player(),
                    _projectile(2, animation_frame=frame, screen_y=(112 + gap) / 2),
                    _projectile(3, animation_frame=frame, screen_y=(152 + gap) / 2),
                ])
                color = _frame_color(tint)
                result = self.inspect(_make_trace(arrays_options={
                    "colors": [color, color]}), obs=obs)
                self.assertEqual(result["status"], "candidate")
                self.assertEqual(len(result["projectiles"]), 2)
            if frame >= 4:
                for gap in ((16, 21) if frame == 4 else (27, 30)):
                    obs = _obs(entities=[
                        _player(),
                        _projectile(2, animation_frame=frame,
                                    screen_y=(112 + gap) / 2),
                        _projectile(3, animation_frame=frame,
                                    screen_y=(152 + gap) / 2),
                    ])
                    self.assert_unresolved(
                        self.inspect(obs=obs), "projectile_origin_mismatch")
        for frame2, gap2, tint2, frame3, gap3, tint3 in (
            (1, 30, 210, 4, 18, 100), (4, 18, 100, 5, 29, 100),
        ):
            obs = _obs(entities=[
                _player(),
                _projectile(2, animation_frame=frame2, screen_y=(112 + gap2) / 2),
                _projectile(3, animation_frame=frame3, screen_y=(152 + gap3) / 2),
            ])
            result = self.inspect(_make_trace(arrays_options={
                "colors": [_frame_color(tint2), _frame_color(tint3)]}), obs=obs)
            self.assertEqual(result["status"], "candidate")
        for frame, tint in ((1, 210), (2, 360), (4, 100)):
            gap = 18 if frame == 4 else 30
            obs = _obs(entities=[
                _player(),
                _projectile(2, animation_frame=frame, screen_y=(112 + gap) / 2),
                _projectile(3, animation_frame=frame, screen_y=(152 + gap) / 2),
            ])
            good = _frame_color(tint)
            wrong = _frame_color(100 if tint != 100 else 210)
            self.assert_unresolved(self.inspect(
                _make_trace(arrays_options={"colors": [wrong, good]}), obs=obs),
                "nonstandard_projectile_attributes")
            self.assert_unresolved(self.inspect(
                _make_trace(arrays_options={
                    "colors": [good, good], "vertex_color_override": (0, wrong)}),
                obs=obs), "nonstandard_projectile_attributes")
        for slot, values in (
            (1, (float("nan"),) * 4), (1, (float("inf"),) * 4),
            (4, (0.0, float("nan"), 0.0)), (5, (float("inf"), float("inf"))),
            (6, (float("nan"),)), (7, (0.0, float("-inf"), 0.0)),
        ):
            self.assert_unresolved(self.inspect(_make_trace(
                arrays_options={"nonfinite_constant": (slot, values)})),
                "nonstandard_projectile_attributes")
        for ents in (
            [_player(), _projectile(2, screen_x=66.25), _projectile(3)],
            [_player(), _projectile(2), _projectile(3, screen_y=86.5)],
        ):
            with self.subTest(origin_mismatch=ents):
                self.assert_unresolved(self.inspect(obs=_obs(entities=ents)),
                                       "projectile_origin_mismatch")
        self.assert_unresolved(
            self.inspect(_make_trace(arrays_options={
                "colors": [_frame_color(210), _frame_color(210)]}),
                obs=_obs(entities=[
                    _player(),
                    _projectile(2, animation_frame=1, screen_y=65.0),
                    _projectile(3, animation_frame=1, screen_y=85.0)])),
            "projectile_origin_mismatch")
        self.assert_unresolved(
            self.inspect(_make_baseline_trace(include_atlas=True), obs=_obs(),
                         claims=[(1, 0, 0, 2)]),
            "missing_projectile_source")

    def test_mixed_path_tracks_frame_zero_and_additional_source_validation(self):
        mixed_claims = _default_claims() + [(4, 1, 0, 2)]
        mixed_trace = _make_trace(other_draw_source=4)
        for kind in _ADDITIONAL_TRACKS:
            obs = _obs(entities=[
                _player(), _projectile(2), _projectile(3), _additional(4, kind)])
            result = self.inspect(
                mixed_trace, obs=obs, claims=mixed_claims,
                additional_sources=frozenset({4}))
            self.assertEqual(result["status"], "candidate")
            self.assertEqual(
                [item["source"] for item in result["projectiles"]], [2, 3])
            self.assert_unresolved(
                self.inspect(mixed_trace, obs=_obs(entities=[
                    _player(), _projectile(2), _projectile(3), _additional(4)]),
                    claims=_default_claims(), additional_sources=frozenset({4})),
                "invalid_projectile_source")
        frame4 = [
            _player(),
            _projectile(2, animation_frame=4, screen_y=(112 + 29) / 2),
            _projectile(3, animation_frame=4, screen_y=(152 + 29) / 2),
        ]
        self.assertEqual(self.inspect(
            mixed_trace, obs=_obs(entities=frame4 + [_additional(4)]),
            claims=mixed_claims, additional_sources=frozenset({4}))["status"],
            "candidate")
        self.assert_unresolved(self.inspect(obs=_obs(entities=frame4)),
                               "projectile_origin_mismatch")
        frame_zero_trace = _make_trace(
            other_draw_source=4,
            arrays_options={"colors": [_frame_color(210), _frame_color(210)]})
        for gap, accepted in ((21, True), (28, True), (20, False), (29, False)):
            obs = _obs(entities=[
                _player(),
                _projectile(2, animation_frame=0, screen_y=(112 + gap) / 2),
                _projectile(3, animation_frame=0, screen_y=(152 + gap) / 2),
                _additional(4),
            ])
            result = self.inspect(
                frame_zero_trace, obs=obs, claims=mixed_claims,
                additional_sources=frozenset({4}))
            if accepted:
                self.assertEqual(result["status"], "candidate")
            else:
                self.assert_unresolved(result, "projectile_origin_mismatch")
        frame0_obs = _obs(entities=[
            _player(),
            _projectile(2, animation_frame=0, screen_y=70.0),
            _projectile(3, animation_frame=0, screen_y=90.0),
        ])
        self.assert_unresolved(
            self.inspect(_make_trace(arrays_options={
                "colors": [_frame_color(210), _frame_color(210)]}),
                obs=frame0_obs), "unsupported_entity")
        self.assert_unresolved(
            self.inspect(mixed_trace, obs=_obs(entities=frame0_obs["entities"]
                                               + [_additional(4)]),
                         claims=mixed_claims, additional_sources=frozenset({4})),
            "nonstandard_projectile_attributes")
        for additional in (
            None, {4}, (4,), frozenset({True}), frozenset({4, 0}),
            frozenset({4, 1}), frozenset({4, 99}),
        ):
            with self.subTest(additional=additional):
                self.assert_unresolved(
                    self.inspect(mixed_trace, obs=_obs(entities=[
                        _player(), _projectile(2), _projectile(3), _additional(4)]),
                        claims=mixed_claims, additional_sources=additional),
                    "invalid_additional_source")
        obs = _obs(entities=[_player(), _projectile(2), _projectile(3),
                             _additional(4)])
        self.assert_unresolved(
            self.inspect(mixed_trace, obs=obs, claims=mixed_claims),
            "unsupported_entity")
        self.assert_unresolved(
            self.inspect(mixed_trace, obs=obs, claims=mixed_claims,
                         additional_sources=frozenset({4, 5})),
            "invalid_additional_source")
        self.assert_unresolved(
            self.inspect(mixed_trace, claims=mixed_claims, obs=_obs(entities=[
                _player(), _projectile(2), _projectile(3), _additional(4),
                _additional(5, (1000, 21, 0))]),
                additional_sources=frozenset({4})), "unsupported_entity")
        for decoration in (
            _additional(4, (1000, 33, 0), animation_frame=0),
            _additional(4, (1000, 21, 0), variant=63, subtype=1,
                        animation_frame=1, sprite="gfx/1000.063_Worms.anm2",
                        animation="MaggotHori"),
        ):
            self.assert_unresolved(
                self.inspect(_make_trace(other_draw_source=4),
                             obs=_obs(entities=[_player(), _projectile(2),
                                                _projectile(3), decoration]),
                             claims=_default_claims() + [(4, 1, 0, 2)],
                             additional_sources=frozenset({4})),
                "unsupported_entity")
        for entity in (
            _additional(4, variant=1), _additional(4, sprite="gfx/other.anm2"),
            _additional(4, animation="Idle"), _additional(4, animation_frame=18),
            _additional(4, vx=float("nan")), _additional(4, visible=False),
        ):
            self.assert_unresolved(
                self.inspect(mixed_trace, obs=_obs(entities=[
                    _player(), _projectile(2), _projectile(3), entity]),
                    claims=mixed_claims, additional_sources=frozenset({4})),
                "unsupported_entity")
        atlas_trace = _make_trace(boxes=_DEFAULT_BOXES, sources=(2, 4))
        self.assert_unresolved(
            self.inspect(atlas_trace, obs=_obs(
                projectile_sources=(2,),
                entities=[_player(), _projectile(2), _additional(4)]),
                claims=[(2, 0, 0, 2), (4, 0, 2, 2)],
                additional_sources=frozenset({4})),
            "unclaimed_projectile_geometry")
        marker = struct.pack("<4f", 137.125, 4.0, 0.625, 0.0)
        offset = mixed_trace.find(marker)
        self.assertGreaterEqual(offset, 0)
        mutated = bytearray(mixed_trace)
        mutated[offset + 4:offset + 8] = struct.pack("<f", 1.0)
        self.assert_unresolved(
            self.inspect(bytes(mutated), obs=obs, claims=mixed_claims,
                         additional_sources=frozenset({4})),
            "invalid_projectile_source")

    def test_effect_origin_gaps_are_isolated_from_old_and_mixed_paths(self):
        box = [100, 80, 164, 144]
        for gap in (25, 26, 27):
            self.assertTrue(origin_matches(
                box, 2, 66.0, (112 + gap) / 2, effect=True))
        for gap in (24, 28, 29, 30):
            self.assertFalse(origin_matches(
                box, 2, 66.0, (112 + gap) / 2, effect=True))
        for frame, gap in ((0, 22), (1, 30), (3, 30), (4, 18), (5, 29)):
            self.assertFalse(origin_matches(
                box, frame, 66.0, (112 + gap) / 2, effect=True))
        self.assertFalse(origin_matches(
            box, 2, 66.0, (112 + 26) / 2, mixed=True, effect=True))
        for bad_bool in (0, 1, None, "yes"):
            self.assertFalse(origin_matches(
                box, 2, 66.0, (112 + 26) / 2, effect=bad_bool))
        for gap in (29, 30):
            self.assertTrue(origin_matches(box, 2, 66.0, (112 + gap) / 2))
        for gap in (25, 26, 27):
            self.assertFalse(origin_matches(box, 2, 66.0, (112 + gap) / 2))
            self.assertFalse(origin_matches(
                box, 2, 66.0, (112 + gap) / 2, mixed=True))

    def test_effect_branch_is_opt_in_and_validates_contracts(self):
        trace = _make_effect_trace()
        obs = _effect_obs()
        claims = _effect_claims()
        self.assert_unresolved(self.inspect(trace, obs=obs, claims=claims),
                               "unsupported_entity")
        self.assert_unresolved(self.inspect(
            trace, obs=obs, claims=claims, additional_sources=frozenset({2})),
            "unsupported_entity")
        result = self.effect_inspect()
        self.assertEqual(result["status"], "candidate")
        self.assertEqual(self.find_calls, 1)
        for additional in (frozenset(), frozenset({4}), frozenset({2, 4})):
            self.assert_unresolved(
                self.effect_inspect(trace, obs=obs, claims=claims,
                                    additional_sources=additional),
                "invalid_effect_stack")
        for additional in (None, {2}, (2,)):
            self.assert_unresolved(
                self.effect_inspect(trace, obs=obs, claims=claims,
                                    additional_sources=additional),
                "invalid_additional_source")
        self.assert_unresolved(
            self.effect_inspect(trace, obs=obs, claims=claims,
                                ambient_stack="b" * 64),
            "invalid_effect_stack")
        self.assert_unresolved(
            self.effect_inspect(trace, obs=obs, claims=claims,
                                ambient_stack=None, effect_stack=None),
            "unsupported_entity")
        self.assert_unresolved(
            self.effect_inspect(obs=_obs(entities=[
                _player(),
                _effect_projectile(3, _DEFAULT_BOXES[0], 26.0),
                _effect_projectile(4, _DEFAULT_BOXES[1], 26.0)], tick=8),
                claims=[(3, 0, 0, 2), (4, 0, 2, 2)]),
            "invalid_effect_stack")
        for variant in _EFFECT_MEASURED:
            result = self.effect_inspect(
                obs=_effect_obs(variant=variant), found=_volley(variant=variant))
            self.assertEqual(result, {
                "status": "candidate",
                "reason": "basic_character_and_type9_regular_tear_match",
                "projectiles": [
                    {"draw": 0, "first": 0, "source": 3, "box": [100, 80, 164, 144]},
                    {"draw": 0, "first": 2, "source": 4, "box": [200, 120, 264, 184]},
                ],
            })
        obs = _effect_obs(entities=[
            _player(),
            _effect(22, screen_x=371.25, screen_y=198.75, x=512.0, y=444.0),
            _effect_projectile(3, _DEFAULT_BOXES[0], 25.0),
            _effect_projectile(4, _DEFAULT_BOXES[1], 27.0),
        ])
        self.assertEqual(self.effect_inspect(
            obs=obs, found=_volley(variant=22))["status"], "candidate")
        for found in (
            _volley(variant=30, lane="landing_shadows"),
            _volley(variant=22, lane="indicator"),
        ):
            self.assert_unresolved(
                self.effect_inspect(obs=_effect_obs(), found=found),
                "invalid_effect_stack")
        self.assert_unresolved(
            self.effect_inspect(obs=_effect_obs(variant=153),
                                found=_volley(variant=30)),
            "unsupported_entity")
        for gap, accepted in ((25, True), (27, True), (24, False), (30, False)):
            result = self.effect_inspect(obs=_effect_obs(gaps=(float(gap), 26.0)))
            if accepted:
                self.assertEqual(result["status"], "candidate")
            else:
                self.assert_unresolved(result, "projectile_origin_mismatch")
        for index, field in ((2, "screen_x"), (3, "screen_y")):
            changed = _effect_obs()
            changed["entities"][index][field] += 1.0
            self.assert_unresolved(
                self.effect_inspect(obs=changed), "projectile_origin_mismatch")

    def test_effect_branch_rejects_bad_entities_and_stack_metadata(self):
        bad_effect = (
            {"variant": 31}, {"type": 999}, {"subtype": 1}, {"source": 4},
            {"visible": False}, {"sprite": "gfx/other.anm2"},
            {"animation": "Idle"}, {"animation_frame": 0},
            {"animation_frame": True}, {"layers": 1}, {"layers": True},
            {"overlay_animation": "HeadDown"}, {"overlay_frame": 0},
            {"frame": 16}, {"frame": True}, {"vx": 1.0},
            {"vx": True}, {"vx": float("nan")}, {"screen_x": "291.5"},
        )
        for override in bad_effect:
            bad = _effect(**override)
            obs = _effect_obs(entities=[
                _player(), bad,
                _effect_projectile(3, _DEFAULT_BOXES[0], 26.0),
                _effect_projectile(4, _DEFAULT_BOXES[1], 26.0)])
            self.assert_unresolved(self.effect_inspect(obs=obs))
        bad_projectile = (
            {"type": 999}, {"variant": 1}, {"subtype": 1}, {"source": 2},
            {"visible": False}, {"sprite": "gfx/other.anm2"},
            {"animation": ""}, {"animation": "RegularTear5"},
            {"animation_frame": 0}, {"animation_frame": 4},
            {"animation_frame": True}, {"layers": 2},
            {"overlay_animation": "HeadDown"}, {"frame": 0},
            {"frame": True}, {"vx": 1.0}, {"vy": float("nan")},
        )
        for override in bad_projectile:
            changed = _effect_projectile(3, _DEFAULT_BOXES[0], 26.0)
            changed.update(override)
            obs = _effect_obs(entities=[
                _player(), _effect(30), changed,
                _effect_projectile(4, _DEFAULT_BOXES[1], 26.0)])
            self.assert_unresolved(self.effect_inspect(obs=obs))
        projectiles = [
            _effect_projectile(3, _DEFAULT_BOXES[0], 26.0),
            _effect_projectile(4, _DEFAULT_BOXES[1], 26.0),
        ]
        for entities, reason in (
            ([_player(), *projectiles], "invalid_effect_stack"),
            ([_player(), _effect(30), projectiles[0]], "invalid_effect_stack"),
            ([_player(), _effect(30), *projectiles,
              _effect_projectile(5, (300, 200, 364, 264), 26.0)],
             "invalid_effect_stack"),
            ([_player(), _effect(30), _effect(30, source=5), *projectiles],
             "unsupported_entity"),
            ([_player(source=5), _effect(30), *projectiles], "unsupported_entity"),
            ([_player(), _effect(30), *projectiles, _additional(5, (1000, 21, 0))],
             "unsupported_entity"),
        ):
            with self.subTest(entities=len(entities), reason=reason):
                self.assert_unresolved(
                    self.effect_inspect(obs=_effect_obs(entities=entities)),
                    reason)
        self.assert_unresolved(self.effect_inspect(found=_volley(shots=1)),
                               "invalid_effect_stack")
        trace = _make_effect_trace()
        obs = _effect_obs()
        claims = _effect_claims()
        for bad_stack in (0, True, b"a" * 64, [_EFFECT_STACK], object(),
                          _EFFECT_STACK + " "):
            self.assert_unresolved(
                self.effect_inspect(trace, obs=obs, claims=claims,
                                    effect_stack=bad_stack),
                "invalid_effect_stack")
        for found in (
            None, object(), "not-a-volley", _volley(stack="b" * 64),
            _volley(stack=b"a" * 64), _volley(lane=1), _volley(lane="other"),
            _volley(variant=True), _volley(shots=0), _volley(shots=True),
            _volley(shots=200), _volley(tick=7), _volley(tick=True),
            ValueError("bad stack"),
        ):
            self.assert_unresolved(
                self.effect_inspect(trace, obs=obs, claims=claims, found=found),
                "invalid_effect_stack")

    def test_effect_reuses_owner_and_tick_checks(self):
        trace = _make_effect_trace()
        obs = _effect_obs()
        claims = _effect_claims()
        groups = _groups(trace, claims)
        tampered = [g for g in deepcopy(groups) if g.get("source") != 2]
        self.assert_unresolved(
            self.effect_inspect(trace, obs=obs, claims=claims, groups=tampered),
            "invalid_group_partition")
        for mutate, reason in (
            (lambda g: next(x for x in g if x.get("source") == 2)
             .update(source=99), "invalid_group_source"),
            (lambda g: next(x for x in g if x.get("source") == 2)
             ["ranges"][0].update(count=1), "invalid_group_partition"),
            (lambda g: next(x for x in g if x.get("source") == 3)
             ["ranges"][0].update(shaders=["0" * 64, "1" * 64]),
             "group_shader_mismatch"),
        ):
            changed = deepcopy(groups)
            mutate(changed)
            self.assert_unresolved(
                self.effect_inspect(trace, obs=obs, claims=claims, groups=changed),
                reason)
        self.assert_unresolved(
            self.effect_inspect(_make_effect_trace(extra_atlas=True)),
            "redundant_projectile_atlas")
        self.assert_unresolved(
            self.effect_inspect(_make_effect_trace(atlas_saved=False)),
            "missing_projectile_atlas")
        self.assert_unresolved(
            self.effect_inspect(_make_effect_trace(include_atlas=False,
                                                   sampler_texture=_OTHER_ID)),
            "missing_projectile_atlas")
        for source, replacement in ((2, 1.0), (3, 2.0)):
            marker = struct.pack("<4f", 137.125, float(source), 0.625, 0.0)
            offset = trace.find(marker)
            self.assertGreaterEqual(offset, 0)
            mutated = bytearray(trace)
            mutated[offset + 4:offset + 8] = struct.pack("<f", replacement)
            self.assert_unresolved(
                self.effect_inspect(bytes(mutated), obs=obs, claims=claims),
                "invalid_projectile_source")
        self.assert_unresolved(
            self.effect_inspect(_make_effect_trace(arrays_options={
                "colors": [_frame_color(100), _frame_color(360)]})),
            "nonstandard_projectile_attributes")
        extra = _make_effect_trace(extra_atlas_draw=True)
        self.assert_unresolved(
            self.effect_inspect(extra, obs=obs,
                                claims=[(3, 0, 0, 2), (4, 0, 2, 2),
                                        (2, 2, 0, 2)]),
            "unclaimed_projectile_geometry")
        for tick in (0, 7, 16, True, None):
            self.assert_unresolved(
                self.effect_inspect(obs=_effect_obs(tick=tick)),
                "unsupported_observation")
        base = _effect_obs()
        del base["tick"]
        self.assert_unresolved(self.effect_inspect(obs=base),
                               "unsupported_observation")
        for override, reason in (
            ({"bind_token": "d" * 64}, "unbound_trace"),
            ({"binding": "other"}, "unsupported_observation"),
            ({"players": 2}, "unsupported_observation"),
            ({"greedy": True}, "unsupported_observation"),
            ({"hud_visible": False}, "unsupported_observation"),
            ({"hud": {"character": 1}}, "unsupported_character"),
        ):
            changed = deepcopy(_effect_obs())
            changed.update(override)
            self.assert_unresolved(self.effect_inspect(obs=changed), reason)
        for index in (1, 2):
            changed = deepcopy(_effect_obs())
            changed["entities"][index]["frame"] = 16
            self.assert_unresolved(self.effect_inspect(obs=changed),
                                   "unsupported_entity")

    def test_invalid_inputs_fail_closed_without_raising(self):
        trace = _make_trace()
        draws = draw_groups(trace)
        obs = _obs()
        uploads = _uploads()
        groups = _groups(trace, _default_claims())
        cases = (
            (bytearray(trace), draws, obs, uploads, groups),
            (trace[:-8], draws, obs, uploads, groups),
            (b"IVG1", draws, obs, uploads, groups),
            (trace, [], obs, uploads, groups),
            (trace, draws[:-1], obs, uploads, groups),
            (trace, draws, obs, {}, groups),
            (trace, draws, obs, [], groups),
            (trace, draws, {}, uploads, groups),
            (trace, draws, obs, uploads, []),
            (trace, draws, obs, uploads, None),
        )
        for args in cases:
            with self.subTest(args=[type(item).__name__ for item in args[:2]]):
                self.assert_unresolved(inspect_projectiles(*args))
        tampered = deepcopy(draws)
        tampered[0]["triangles"] += 1
        self.assert_unresolved(self.inspect(trace, draws=tampered),
                               "draw_inventory_mismatch")
