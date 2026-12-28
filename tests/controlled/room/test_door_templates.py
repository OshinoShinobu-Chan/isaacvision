from __future__ import annotations

import json
import struct
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from isaacvision.controlled.capture.segment import draw_groups
from isaacvision.controlled.io import digest
from isaacvision.controlled.room import door_templates

_TOKEN = "a" * 64
_UPLOAD = (8, 8)
_VERTEX_SOURCE = b"synthetic door vertex shader"
_FRAGMENT_SOURCE = b"synthetic door fragment shader"
_SYN_LAYERS = (
    {
        "role": "open_background",
        "crop": (4, 0, 8, 4),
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
        "crop": (0, 0, 4, 4),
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
_DEFS = (
    {
        "type": "curse",
        "sheet": "gfx/grid/synthetic-curse.png",
        "source_png": "resources/gfx/synthetic-curse.png",
        "source_anm2": "resources/gfx/synthetic-curse.anm2",
        "png": b"synthetic png curse",
        "anm2": b"synthetic anm2 curse",
        "pixels": bytes(((0 * 31 + i * 11 + (i // 7) * 5) % 256) for i in range(256)),
    },
    {
        "type": "treasure",
        "sheet": "gfx/grid/synthetic-treasure.png",
        "source_png": "resources/gfx/synthetic-treasure.png",
        "source_anm2": "resources/gfx/synthetic-treasure.anm2",
        "png": b"synthetic png treasure",
        "anm2": b"synthetic anm2 treasure",
        "pixels": bytes(((1 * 31 + i * 11 + (i // 7) * 5) % 256) for i in range(256)),
    },
    {
        "type": "normal",
        "sheet": "gfx/grid/synthetic-normal.png",
        "source_png": "resources/gfx/synthetic-normal.png",
        "source_anm2": "resources/gfx/synthetic-normal.anm2",
        "png": b"synthetic png normal",
        "anm2": b"synthetic anm2 normal",
        "pixels": bytes(((2 * 31 + i * 11 + (i // 7) * 5) % 256) for i in range(256)),
    },
)
_POSITIONS = {
    0: (40.0, 280.0),
    2: (600.0, 280.0),
    3: (320.0, 440.0),
}
_SLOT_TEMPLATE = {0: 0, 2: 1, 3: 2}
_DEPTH_STEPS = {0: 5, 2: 7, 3: 9}
_DEFAULT = object()


def _depth(steps):
    value = -1.0
    for _ in range(steps):
        value = struct.unpack("<f", struct.pack("<f", value - 0.01))[0]
    return value


def _words(*values):
    return struct.pack(f"<{len(values)}I", *values)


def _name(value):
    return _words(len(value)) + value


def _templates():
    return tuple({
        "type": item["type"],
        "state": "open",
        "sheet": item["sheet"],
        "source_png": item["source_png"],
        "source_png_sha256": digest(item["png"]),
        "source_anm2": item["source_anm2"],
        "source_anm2_sha256": digest(item["anm2"]),
        "upload_size": _UPLOAD,
        "upload_sha256": digest(item["pixels"]),
        "layers": _SYN_LAYERS,
    } for item in _DEFS)


def _anchor(slot, x, y, scroll=(0.0, 0.0)):
    inward = ((1, 0), (0, 1), (-1, 0), (0, -1))[slot % 4]
    dx, dy = inward
    base_x = ((44.5 + (x - 60.0) * 0.65) * 2 + 0.5) // 1 / 2
    base_y = ((29.0 + (y - 140.0) * 0.65) * 2 + 0.5) // 1 / 2
    return base_x + scroll[0] + 15 * dx, base_y + scroll[1] + 15 * dy


def _corners(slot, anchor, layer):
    import math
    angle = math.radians(90 * ((slot % 4) - 1))
    c, s = math.cos(angle), math.sin(angle)
    width, height = layer["width"], layer["height"]
    px, py = layer["x_pivot"], layer["y_pivot"]
    tx, ty = layer["x_position"], layer["y_position"]
    sx, sy = layer["x_scale"], layer["y_scale"]
    result = []
    for u, v in ((0, 0), (0, 1), (1, 0), (1, 1)):
        a = tx + (u * width - px) * sx / 100
        b = ty + (v * height - py) * sy / 100
        result.append((anchor[0] + c * a - s * b, anchor[1] + s * a + c * b))
    return result


def _arrays(slot, anchor, layers, *, uv_shift=False, position_shift=False,
            extra_quad=False, texture_size=(8.0, 8.0), depths=None,
            diagonal_shift=False, nan_constant=None, texture_size_nan=False):
    positions, texels = [], []
    base_step = _DEPTH_STEPS[slot]
    for layer_index, layer in enumerate(layers):
        corners = _corners(slot, anchor, layer)
        left, top, right, bottom = layer["crop"]
        uvs = [
            (left / 8.0, top / 8.0),
            (left / 8.0, bottom / 8.0),
            (right / 8.0, top / 8.0),
            (right / 8.0, bottom / 8.0),
        ]
        z = (depths[layer_index] if depths is not None
             else _depth(base_step + layer_index))
        for corner in (0, 1, 2, 2, 1, 3):
            x, y = corners[corner]
            positions.append((x, y, z))
            texels.append(uvs[corner])
    if extra_quad:
        layer = layers[0]
        corners = _corners(slot, anchor, layer)
        left, top, right, bottom = layer["crop"]
        uvs = [
            (left / 8.0, top / 8.0),
            (left / 8.0, bottom / 8.0),
            (right / 8.0, top / 8.0),
            (right / 8.0, bottom / 8.0),
        ]
        z = _depth(base_step + len(layers))
        for corner in (0, 1, 2, 2, 1, 3):
            x, y = corners[corner]
            positions.append((x, y, z))
            texels.append(uvs[corner])
    if diagonal_shift:
        x, y, z = positions[2]
        positions[2] = (x + 0.25, y, z)
    if uv_shift:
        u, v = texels[0]
        texels[0] = (u + 0.01, v)
    if position_shift:
        x, y, z = positions[0]
        positions[0] = (x + 0.25, y, z)
    vertices = len(positions)
    arrays = {
        0: (3, 0x1406, 0, struct.pack(f"<{vertices * 3}f",
                                      *(value for point in positions for value in point))),
        2: (2, 0x1406, 0, struct.pack(f"<{vertices * 2}f",
                                      *(value for uv in texels for value in uv))),
    }
    constants = {
        1: (4, (1.0, 1.0, 1.0, 1.0)),
        3: (4, (0.0, 0.0, 0.0, 0.0)),
        4: (3, (0.0, 0.0, 0.0)),
        5: (2, tuple(float(value) for value in texture_size)),
        6: (1, (0.0,)),
        7: (3, (0.0, 0.0, 0.0)),
    }
    if texture_size_nan:
        constants[5] = (2, (float("nan"), float("nan")))
    for location, (width, values) in constants.items():
        data = bytearray(struct.pack(f"<{width}f", *values) * vertices)
        if location == nan_constant:
            struct.pack_into("<f", data, len(data) - 4, float("nan"))
        arrays[location] = (width, 0x1406, 0, bytes(data))
    return vertices, arrays


def _record_texture(uid, pixels, *, saved=True, spec=door_templates._TEXTURE_SPEC):
    width, height = _UPLOAD
    return (_words(ord("T"), uid, width, height, *spec, int(saved))
            + (pixels if saved else b""))


def _record_program(vertex, fragment, attrs=None):
    attrs = tuple((slot, name) for slot, name, _ in door_templates._ATTRS) \
        if attrs is None else attrs
    body = bytearray(_words(ord("P"), 12, 0x8B31, len(vertex)))
    body += vertex
    body += _words(0x8B30, len(fragment))
    body += fragment
    body += _words(len(attrs))
    for slot, name in attrs:
        body += _words(slot) + _name(name)
    return bytes(body)


def _record_state(target=1000, tail=door_templates._STATE_TAIL):
    return _words(ord("S"), target, *tail)


def _record_transform(matrix):
    return (_words(ord("U"), 12, 0x8B5C) + _name(b"Transform")
            + struct.pack("<16f", *matrix))


def _record_sampler(texture):
    return (_words(ord("U"), 12, 0x8B5E) + _name(b"Texture0")
            + struct.pack("<II", 0, texture) + bytes(56))


def _record_draw(vertices, arrays):
    body = bytearray(_words(ord("D"), 12, vertices))
    for slot in sorted(arrays):
        width, kind, normalized, data = arrays[slot]
        body += _words(slot, width, kind, normalized) + data
    body += _words(0xFFFFFFFF)
    return bytes(body)


def _make_trace(*, positions=None, template_for_slot=None, uv_shift=False,
                position_shift=False, extra_quad=False, drop_layer=False,
                texture_size=(8.0, 8.0), shader=None, attrs=None, tail=None,
                matrix=None, spec=None, missing_raw=False, pixels_override=None,
                extra_draw=None, depths_by_slot=None, diagonal_shift=False,
                nan_constant=None, texture_size_nan=False):
    positions = dict(_POSITIONS if positions is None else positions)
    template_for_slot = dict(_SLOT_TEMPLATE if template_for_slot is None
                             else template_for_slot)
    vertex, fragment = (_VERTEX_SOURCE, _FRAGMENT_SOURCE) if shader is None else shader
    matrix = door_templates._PROJECTION if matrix is None else matrix
    tail = door_templates._STATE_TAIL if tail is None else tail
    spec = door_templates._TEXTURE_SPEC if spec is None else spec
    trace = bytearray(b"IVG1" + _TOKEN.encode() + struct.pack("<Q", 1))
    trace.extend(_record_program(vertex, fragment, attrs))
    for draw_index, slot in enumerate(sorted(positions)):
        template_index = template_for_slot[slot]
        item = _DEFS[template_index]
        raw = item["pixels"] if pixels_override is None else pixels_override[template_index]
        layers = _SYN_LAYERS[:1] if drop_layer and draw_index == 0 else _SYN_LAYERS
        vertices, arrays = _arrays(
            slot, _anchor(slot, *positions[slot]), layers,
            uv_shift=uv_shift and draw_index == 0,
            position_shift=position_shift and draw_index == 0,
            extra_quad=extra_quad and draw_index == 0,
            texture_size=texture_size,
            depths=(None if depths_by_slot is None
                    else depths_by_slot.get(slot)),
            diagonal_shift=diagonal_shift and draw_index == 0,
            nan_constant=nan_constant,
            texture_size_nan=texture_size_nan,
        )
        uid = 100 + draw_index
        trace.extend(_record_texture(
            uid, raw, saved=not (missing_raw and draw_index == 0), spec=spec))
        trace.extend(_record_state(1000, tail))
        trace.extend(_record_transform(matrix))
        trace.extend(_record_sampler(uid))
        trace.extend(_record_draw(vertices, arrays))
    if extra_draw is not None:
        slot, template_index = extra_draw
        draw_index = len(positions)
        item = _DEFS[template_index]
        vertices, arrays = _arrays(slot, _anchor(slot, *positions[slot]), _SYN_LAYERS)
        uid = 100 + draw_index
        trace.extend(_record_texture(uid, item["pixels"]))
        trace.extend(_record_state(1000, tail))
        trace.extend(_record_transform(matrix))
        trace.extend(_record_sampler(uid))
        trace.extend(_record_draw(vertices, arrays))
    return bytes(trace)


def _doors(ranges=None):
    ranges = ranges or {
        0: [[0, 0, 2], [0, 2, 2]],
        2: [[1, 0, 2], [1, 2, 2]],
        3: [[2, 0, 2], [2, 2, 2]],
    }
    return {
        "status": "matched",
        "reason": "matched_visible_door_layers",
        "doors": [
            {"slot": slot, "status": "matched", "ranges": deepcopy(ranges[slot])}
            for slot in sorted(ranges)
        ],
        "unresolved_draws": [],
    }


def _obs(positions=None):
    positions = dict(_POSITIONS if positions is None else positions)
    return {
        "bind_token": _TOKEN,
        "binding": "egl-swap-mailbox-v1",
        "players": 1,
        "greedy": False,
        "paused": False,
        "player_dead": False,
        "hud_visible": True,
        "scroll_x": 0.0,
        "scroll_y": 0.0,
        "doors": [
            {
                "slot": slot,
                "x": positions[slot][0],
                "y": positions[slot][1],
                "sprite": "gfx/grid/fake.anm2",
                "animation": "Fake",
                "animation_frame": 0,
                "state": 99,
                "target": 0,
                "variant": 0,
            }
            for slot in sorted(positions)
        ],
    }


def _uploads(templates):
    return {
        (*template["upload_size"], template["upload_sha256"]): [template["sheet"]]
        for template in templates
    }


class _SyntheticDoorTemplateTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.templates = _templates()
        for item in _DEFS:
            for key in ("source_png", "source_anm2"):
                path = self.root / item[key]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(item["png"] if key == "source_png" else item["anm2"])
        self.enterContext(patch.object(door_templates, "_TEMPLATES", self.templates))
        self.enterContext(patch.object(
            door_templates, "_COLOROFFSET",
            ((35633, digest(_VERTEX_SOURCE)), (35632, digest(_FRAGMENT_SOURCE))),
        ))

    def inspect(self, trace=_DEFAULT, *, obs=_DEFAULT, draws=_DEFAULT,
                doors=_DEFAULT, uploads=_DEFAULT, game=_DEFAULT):
        trace = _make_trace() if trace is _DEFAULT else trace
        draws = draw_groups(trace) if draws is _DEFAULT else draws
        result = door_templates.inspect_open_doors(
            self.root if game is _DEFAULT else game,
            trace,
            draws,
            _obs() if obs is _DEFAULT else obs,
            _uploads(self.templates) if uploads is _DEFAULT else uploads,
            _doors() if doors is _DEFAULT else doors,
        )
        json.dumps(result, allow_nan=False)
        self.assertEqual(set(result), {"status", "reason", "doors"})
        self.assertIsInstance(result["reason"], str)
        self.assertTrue(result["reason"])
        return result

    def assert_unresolved(self, result, reason=None):
        self.assertEqual(result["status"], "unresolved", result)
        self.assertEqual(result["doors"], [], result)
        if reason is not None:
            self.assertEqual(result["reason"], reason, result)

    def test_candidate_and_internal_codes_or_names_do_not_define_semantics(self):
        result = self.inspect()
        self.assertEqual(result["status"], "candidate", result)
        self.assertEqual(result["doors"], [
            {"slot": 0, "type": "curse", "state": "open",
             "ranges": [[0, 0, 2], [0, 2, 2]]},
            {"slot": 2, "type": "treasure", "state": "open",
             "ranges": [[1, 0, 2], [1, 2, 2]]},
            {"slot": 3, "type": "normal", "state": "open",
             "ranges": [[2, 0, 2], [2, 2, 2]]},
        ])
        # Observation codes, filenames and animation names are deliberately
        # unrelated to the actual drawn sheets and must not change the result.
        obs = _obs()
        for door in obs["doors"]:
            door.update(sprite="gfx/grid/door_01_normaldoor.anm2",
                        animation="Closed", animation_frame=0,
                        state=1, target=999, variant=99)
        self.assertEqual(self.inspect(obs=obs), result)

    def test_rejects_snapshot_binding_inventory_and_trust_inputs(self):
        trace = _make_trace()
        draws = draw_groups(trace)
        obs = _obs()
        obs["bind_token"] = "b" * 64
        self.assert_unresolved(self.inspect(trace, obs=obs, draws=draws), "unbound_trace")
        for field, value in (("binding", "other"), ("players", 2),
                             ("greedy", True), ("paused", True),
                             ("player_dead", True), ("hud_visible", False)):
            bad = deepcopy(_obs())
            bad[field] = value
            with self.subTest(field=field):
                self.assert_unresolved(self.inspect(trace, obs=bad, draws=draws),
                                       "unsupported_observation")
        self.assert_unresolved(self.inspect(trace, draws=draws[:-1]),
                               "draw_inventory_mismatch")
        tampered = deepcopy(draws)
        tampered[0]["triangles"] += 1
        self.assert_unresolved(self.inspect(trace, draws=tampered),
                               "draw_inventory_mismatch")
        self.assert_unresolved(
            self.inspect(trace[:-4], draws=draws), "invalid_trace")
        self.assert_unresolved(
            self.inspect(bytearray(trace), draws=draws), "invalid_trace")
        self.assert_unresolved(self.inspect(b"IVG1", draws=draws), "unbound_trace")
        self.assert_unresolved(self.inspect(trace, uploads={}), "ambiguous_door_upload")
        uploads = _uploads(self.templates)
        uploads[next(iter(uploads))] = [self.templates[0]["sheet"], "gfx/other.png"]
        self.assert_unresolved(self.inspect(trace, uploads=uploads),
                               "ambiguous_door_upload")
        extra = _uploads(self.templates)
        extra[(1, 1, "0" * 64)] = [self.templates[0]["sheet"]]
        self.assert_unresolved(self.inspect(trace, uploads=extra),
                               "ambiguous_door_upload")
        self.assert_unresolved(self.inspect(trace, game=self.root / "missing"),
                               "invalid_door_source_asset")
        bad_root = Path(self.enterContext(TemporaryDirectory()))
        for item in _DEFS:
            for key in ("source_png", "source_anm2"):
                path = bad_root / item[key]
                path.parent.mkdir(parents=True, exist_ok=True)
                data = item["png"] if key == "source_png" else item["anm2"]
                path.write_bytes(data)
        (bad_root / _DEFS[0]["source_png"]).write_bytes(b"tampered")
        self.assert_unresolved(self.inspect(trace, game=bad_root),
                               "door_source_asset_mismatch")

        bad_doors = (
            None,
            {},
            {"status": "unresolved", "reason": "x", "doors": []},
            {"status": "matched", "doors": _doors()["doors"][:2]},
            {"status": "matched", "doors": _doors()["doors"] + [_doors()["doors"][0]]},
            _doors({0: [[0, 0, 2]], 2: [[1, 0, 2], [1, 2, 2]],
                    3: [[2, 0, 2], [2, 2, 2]]}),
            _doors({0: [[0, 0, 2], [0, 2, 2]], 2: [[1, 0, 2], [1, 2, 2]],
                    3: [[2, 0, 2], [2, 2, 4]]}),
            {"status": "matched", "doors": [
                {"slot": 1, "status": "matched", "ranges": [[0, 0, 2], [0, 2, 2]]},
                {"slot": 2, "status": "matched", "ranges": [[1, 0, 2], [1, 2, 2]]},
                {"slot": 3, "status": "matched", "ranges": [[2, 0, 2], [2, 2, 2]]},
            ]},
        )
        for bad in bad_doors:
            with self.subTest(doors=bad):
                self.assert_unresolved(self.inspect(trace, doors=bad))

    def test_rejects_payload_uv_layers_program_projection_and_constants(self):
        cases = (
            (_make_trace(shader=(b"other vs", b"other fs")), "unsupported_door_program"),
            (_make_trace(attrs=[(slot, b"Bad" if slot == 7 else name)
                                for slot, name, _ in door_templates._ATTRS]),
             "unsupported_door_program"),
            (_make_trace(tail=(1, 0, 0, 427, 240, 1, 771, 1, 771,
                               1028, 516, 516, 1, 1, 1, 1, 1)),
             "unsupported_door_state"),
            (_make_trace(matrix=(2 / 427, 0, 0, 0, 0, -2 / 240, 0, 0,
                                 0, 0, -0.001, 0, -1, 1, 0, 1)),
             "unsupported_door_projection"),
            (_make_trace(spec=(0x1908, 0x2601, 0x2600, 0x812F, 0x812F)),
             "unknown_door_appearance"),
            (_make_trace(missing_raw=True), "invalid_door_sampler"),
            (_make_trace(uv_shift=True), "unsupported_door_uv"),
            (_make_trace(position_shift=True), "unsupported_door_geometry"),
            (_make_trace(extra_quad=True), "unclaimed_door_geometry"),
            (_make_trace(drop_layer=True), "invalid_door_range"),
            (_make_trace(texture_size=(16.0, 16.0)),
             "nonstandard_door_attributes"),
        )
        for trace, reason in cases:
            with self.subTest(reason=reason):
                self.assert_unresolved(self.inspect(trace), reason)
        pixels = [list(item["pixels"]) for item in _DEFS]
        pixels[0][0] ^= 1
        self.assert_unresolved(
            self.inspect(_make_trace(pixels_override=[bytes(p) for p in pixels])),
            "unknown_door_appearance")

    def test_rejects_mixed_layers_slot_mismatch_and_overlap(self):
        trace = _make_trace()
        mixed_trace = _make_trace(extra_draw=(0, 1))
        self.assert_unresolved(self.inspect(
            mixed_trace,
            doors=_doors({0: [[0, 0, 2], [3, 0, 2]],
                          2: [[1, 0, 2], [1, 2, 2]],
                          3: [[2, 0, 2], [2, 2, 2]]})),
            "mixed_door_layers")
        self.assert_unresolved(self.inspect(
            trace, doors=_doors({0: [[0, 0, 2], [0, 2, 2]],
                                 2: [[0, 0, 2], [0, 2, 2]],
                                 3: [[2, 0, 2], [2, 2, 2]]})),
            "overlapping_door_ranges")
        obs = _obs()
        obs["scroll_x"] = 1.0
        self.assert_unresolved(self.inspect(trace, obs=obs), "unsupported_door_geometry")
        obs = _obs()
        obs["doors"][0]["x"] = 80.0
        self.assert_unresolved(self.inspect(trace, obs=obs), "unsupported_door_geometry")
        # Slot 2 placed close enough to slot 0 that their 64x48 quads overlap
        # although both still match their slot-oriented template projections.
        positions = dict(_POSITIONS)
        positions[2] = (80.0, 280.0)
        overlap_trace = _make_trace(positions=positions)
        self.assert_unresolved(
            self.inspect(overlap_trace, obs=_obs(positions)),
            "overlapping_door_geometry")
        # A different slot label for unchanged slot-0 geometry is rejected.
        obs = _obs()
        obs["doors"][0]["slot"] = 1
        bad_doors = _doors()
        bad_doors["doors"][0]["slot"] = 1
        self.assert_unresolved(self.inspect(trace, obs=obs, doors=bad_doors),
                               "unsupported_door_slots")


    def test_rejects_shared_diagonal_vertex_and_nonfinite_constants(self):
        cases = [("diagonal", _make_trace(diagonal_shift=True))]
        cases += [(f"constant_{slot}", _make_trace(nan_constant=slot))
                  for slot in (1, 3, 4, 5, 6, 7)]
        cases.append(("texture_size", _make_trace(texture_size_nan=True)))
        for name, trace in cases:
            with self.subTest(case=name):
                self.assert_unresolved(self.inspect(trace))

    def test_rejects_boolean_float_players_and_cross_slot_templates(self):
        for players in (True, 1.0):
            obs = _obs()
            obs["players"] = players
            with self.subTest(players=players):
                self.assert_unresolved(self.inspect(obs=obs))
        for template_for_slot in (
            {0: 1, 2: 0, 3: 2},
            {0: 0, 2: 0, 3: 2},
        ):
            with self.subTest(template_for_slot=template_for_slot):
                self.assert_unresolved(
                    self.inspect(_make_trace(
                        template_for_slot=template_for_slot)))

    def test_rejects_depth_layer_anomalies(self):
        normal = {slot: [_depth(_DEPTH_STEPS[slot] + i) for i in range(2)]
                  for slot in (0, 2, 3)}
        cases = {
            "moved_layer": {0: [_depth(4), normal[0][1]]},
            "stack_out_of_range": {slot: [z + 2.0 for z in normal[slot]]
                                   for slot in (0, 2, 3)},
            "same_layer_depth": {0: [normal[0][0], normal[0][0]]},
            "reversed_layer_depth": {0: [normal[0][1], normal[0][0]]},
            "shared_door_depth": {2: normal[0]},
        }
        for name, depths in cases.items():
            with self.subTest(case=name):
                self.assert_unresolved(
                    self.inspect(_make_trace(depths_by_slot=depths)))
