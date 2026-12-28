from __future__ import annotations

import json
import struct
import unittest
from copy import deepcopy
from unittest.mock import patch

from isaacvision.controlled.capture.segment import draw_groups
from isaacvision.controlled.io import digest
from isaacvision.controlled.room import floor as floor_module
from isaacvision.controlled.room import walls
from isaacvision.controlled.room.walls import inspect_walls

_TOKEN = "b" * 64
_FLOOR_BOX = {
    "x_min": 44.5 / 427,
    "x_max": 382.5 / 427,
    "y_min": 29.0 / 240,
    "y_max": 211.0 / 240,
}
_FLOOR_OUTLINE = [
    {"x": _FLOOR_BOX["x_min"], "y": _FLOOR_BOX["y_min"]},
    {"x": _FLOOR_BOX["x_max"], "y": _FLOOR_BOX["y_min"]},
    {"x": _FLOOR_BOX["x_max"], "y": _FLOOR_BOX["y_max"]},
    {"x": _FLOOR_BOX["x_min"], "y": _FLOOR_BOX["y_max"]},
]
_NARROW_SPECS = {
    7: (
        ("left", (96.5, -202.5, 148.5, 265.5), (104.0, 0.0, 156.0, 468.0)),
        ("right", (278.5, -202.5, 330.5, 265.5), (286.0, 0.0, 338.0, 468.0)),
        ("down", (148.5, 213.5, 278.5, 265.5), (156.0, 416.0, 286.0, 468.0)),
    ),
    8: (
        ("left", (96.5, -23.0, 148.5, 445.0), (104.0, 0.0, 156.0, 468.0)),
        ("right", (278.5, -23.0, 330.5, 445.0), (286.0, 0.0, 338.0, 468.0)),
        ("up", (148.5, -23.0, 278.5, 29.0), (156.0, 0.0, 286.0, 52.0)),
    ),
}
_NARROW_EXPECTED = {
    7: [
        {"side": "left", "draw": 1, "first": 0, "box": [193, -405, 297, 531]},
        {"side": "right", "draw": 1, "first": 2, "box": [557, -405, 661, 531]},
        {"side": "down", "draw": 1, "first": 4, "box": [297, 427, 557, 531]},
    ],
    8: [
        {"side": "left", "draw": 1, "first": 0, "box": [193, -46, 297, 890]},
        {"side": "right", "draw": 1, "first": 2, "box": [557, -46, 661, 890]},
        {"side": "up", "draw": 1, "first": 4, "box": [297, -46, 557, 58]},
    ],
}
_NARROW_REASON = "narrow_room_visible_walls"
_EXPECTED_WALLS = [
    {"side": "left", "draw": 1, "first": 0, "box": [-15, -46, 89, 526]},
    {"side": "right", "draw": 1, "first": 2, "box": [765, -46, 869, 526]},
    {"side": "up", "draw": 1, "first": 4, "box": [89, -46, 765, 58]},
    {"side": "down", "draw": 1, "first": 6, "box": [89, 422, 765, 526]},
]
_SPECS = (
    ("left", (-7.5, -23.0, 44.5, 263.0), (0.0, 0.0, 52.0, 286.0)),
    ("right", (382.5, -23.0, 434.5, 263.0), (390.0, 0.0, 442.0, 286.0)),
    ("up", (44.5, -23.0, 382.5, 29.0), (52.0, 0.0, 390.0, 52.0)),
    ("down", (44.5, 211.0, 382.5, 263.0), (52.0, 234.0, 390.0, 286.0)),
)
_ATTR_NAMES = (
    b"Position", b"Color", b"TexCoord", b"ColorizeIn", b"ColorOffsetIn",
    b"TextureSize", b"PixelationAmount", b"ClipPlane",
)
_ATTR_DIMS = (3, 4, 2,4, 3, 2, 1, 3)
_SPRITE_RAW = (b"synthetic-wall-vs", b"synthetic-wall-fs")
_OTHER_RAW = (b"synthetic-other-vs", b"synthetic-other-fs")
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
_TEXTURE_SPEC = (0x1908, 0x2600, 0x2600, 0x812F, 0x812F)
_STATE_TAIL = (1, 0, 0, 854, 480, 1, 771, 1, 771, 1028, 516, 516, 1, 1, 1, 1, 1)


def _words(*values):
    return struct.pack(f"<{len(values)}I", *values)


def _name(value):
    return _words(len(value)) + value


def _record_texture(texture, width=1024, height=512, spec=_TEXTURE_SPEC, pixels=None):
    saved = 1 if pixels is not None else 0
    return (_words(ord("T"), texture, width, height, *spec, saved)
            + (pixels if pixels is not None else b""))


def _record_program(pid, raw=_SPRITE_RAW, attrs=_ATTR_NAMES):
    vertex, fragment = raw
    body = bytearray(_words(ord("P"), pid, 0x8B31, len(vertex)))
    body += vertex
    body += _words(0x8B30, len(fragment))
    body += fragment
    body += _words(len(attrs))
    for slot, name in enumerate(attrs):
        body += _words(slot)
        body += _name(name)
    return bytes(body)


def _record_state(target, state=None):
    return _words(ord("S"), *(state if state is not None else (target, *_STATE_TAIL)))


def _record_clear():
    return _words(ord("C"), 0x4000) + bytes(20)


def _record_transform(pid, matrix=_TRANSFORM):
    packed = matrix if isinstance(matrix, bytes) else struct.pack("<16f", *matrix)
    return _words(ord("U"), pid, 0x8B5C) + _name(b"Transform") + packed


def _record_sampler(pid, texture, unit=0):
    return (_words(ord("U"), pid, 0x8B5E) + _name(b"Texture0")
            + _words(unit, texture) + bytes(56))


def _record_draw(pid, arrays):
    position = arrays[0]
    vertices = len(position[3]) // 12
    body = bytearray(_words(ord("D"), pid, vertices))
    for slot in sorted(arrays):
        dim, kind, norm, data = arrays[slot]
        body += _words(slot, dim, kind, norm)
        body += data
    body += _words(0xFFFFFFFF)
    return bytes(body)


def _constant_arrays(vertices, overrides=None, omit=()):
    overrides = overrides or {}
    defaults = {
        b"Color": (1.0, 1.0, 1.0, 1.0),
        b"ColorizeIn": (0.0, 0.0, 0.0, 0.0),
        b"ColorOffsetIn": (0.0, 0.0, 0.0),
        b"TextureSize": (1024.0, 512.0),
        b"PixelationAmount": (0.0,),
        b"ClipPlane": (0.0, 0.0, 0.0),
    }
    arrays = {}
    for name in _ATTR_NAMES:
        slot = _ATTR_NAMES.index(name)
        if name in (b"Position", b"TexCoord") or name in omit:
            continue
        width = _ATTR_DIMS[slot]
        values = overrides.get(name, defaults[name])
        if len(values) != width:
            raise ValueError("bad constant test value")
        arrays[slot] = (width, 0x1406, 0, struct.pack(f"<{width}f", *values) * vertices)
    return arrays


def _floor_arrays():
    box = (44.5, 29.0, 382.5, 211.0)
    u0, v0, u1, v1 = 52.0, 52.0, 390.0, 260.0
    x0, y0, x1, y1 = box
    points = ((x0, y0), (x0, y1), (x1, y0), (x1, y0), (x0, y1), (x1, y1))
    texels = ((u0, v0), (u0, v1), (u1, v0), (u1, v0), (u0, v1), (u1, v1))
    position = struct.pack("<18f", *(value for x, y in points for value in (x, y, -1.0)))
    texcoord = struct.pack("<12f", *(value for u, v in texels
                                     for value in (u / 1024, v / 512)))
    arrays = {0: (3, 0x1406, 0, position), 2: (2, 0x1406, 0, texcoord)}
    arrays.update(_constant_arrays(6))
    return arrays


def _wall_arrays(specs=_SPECS, *, position=None, texcoord=None,
                 constants=None, omit=()):
    positions, texcoords = [], []
    for index, (_, (x0, y0, x1, y1), (u0, v0, u1, v1)) in enumerate(specs):
        z = -1.01 - 0.01 * index
        points = ((x0, y0), (x0, y1), (x1, y0), (x1, y0), (x0, y1), (x1, y1))
        texels = ((u0, v0), (u0, v1), (u1, v0), (u1, v0), (u0, v1), (u1, v1))
        positions.extend(value for x, y in points for value in (x, y, z))
        texcoords.extend(value for u, v in texels for value in (u / 1024, v / 512))
    if position is not None:
        positions = list(position)
    if texcoord is not None:
        texcoords = list(texcoord)
    vertices = len(positions) // 3
    arrays = {
        0: (3, 0x1406, 0, struct.pack(f"<{len(positions)}f", *positions)),
        2: (2, 0x1406, 0, struct.pack(f"<{len(texcoords)}f", *texcoords)),
    }
    arrays.update(_constant_arrays(vertices, constants, omit))
    return arrays


def _make_trace(*, wall_arrays=None, wall_program=None, wall_pid=1,
                wall_transform=_TRANSFORM, wall_state=None, wall_target=7,
                wall_texture_spec=_TEXTURE_SPEC, wall_pixels=None,
                wall_texture_id=10, floor_target=7, wall_first=False,
                include_floor=True, include_wall=True, floor_pixels=None, floor_tint=None):
    header = b"IVG1" + _TOKEN.encode() + struct.pack("<Q", 3)
    textures = (
        _record_texture(20, pixels=floor_pixels)
        + _record_texture(wall_texture_id, spec=wall_texture_spec, pixels=wall_pixels)
    )
    program_bytes = _record_program(1)
    if wall_program is not None:
        program_bytes += _record_program(2, wall_program)
    if wall_program is not None:
        wall_pid = 2
    floor_arrays = _floor_arrays()
    if floor_tint is not None:
        floor_arrays.update(_constant_arrays(6, {b"ColorizeIn": floor_tint}))
    floor_draw = (
        _record_state(floor_target) + _record_clear()
        + _record_state(floor_target)
        + _record_transform(1)
        + _record_sampler(1, 20)
        + _record_draw(1, floor_arrays)
    )
    arrays = _wall_arrays() if wall_arrays is None else wall_arrays
    state = (wall_state if wall_state is not None
             else (wall_target, *_STATE_TAIL))
    wall_draw = (
        _record_state(wall_target, state) + _record_clear()
        + _record_state(wall_target, state)
        + _record_transform(wall_pid, wall_transform)
        + _record_sampler(wall_pid, wall_texture_id)
        + _record_draw(wall_pid, arrays)
    )
    if not include_floor:
        floor_draw = b""
    if not include_wall:
        wall_draw = b""
    body = wall_draw + floor_draw if wall_first else floor_draw + wall_draw
    return header + textures + program_bytes + body


def _floor_result(draw=0):
    return {
        "status": "matched",
        "reason": "precomposed floor stencil in the current viewport",
        "draw": draw,
        "water_transfer": None,
        "floor_box": dict(_FLOOR_BOX),
        "floor_outline": [dict(point) for point in _FLOOR_OUTLINE],
    }


def _narrow_floor_result(number, draw=0):
    x_min, x_max = 148.5 / 427, 278.5 / 427
    y_min, y_max = ((0.0, 213.5 / 240) if number == 7
                    else (29.0 / 240, 1.0))
    points = ((x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max))
    return {
        "status": "matched",
        "reason": "precomposed floor stencil in the current viewport",
        "draw": draw,
        "water_transfer": None,
        "floor_box": {"x_min": x_min, "x_max": x_max,
                      "y_min": y_min, "y_max": y_max},
        "floor_outline": [{"x": x, "y": y} for x, y in points],
    }


def _narrow_expected(number, draw=1):
    return [{**wall, "draw": draw} for wall in _NARROW_EXPECTED[number]]


def _materials(draw_count, *, floor_draw=0, wall_draw=1):
    draws = []
    for index in range(draw_count):
        if index == wall_draw:
            draws.append([{"unit": "0", "paths": [],
                           "kind": "wall_surface_candidate"}])
        elif index == floor_draw:
            draws.append([{"unit": "0", "paths": [], "kind": "floor_surface"}])
        else:
            draws.append([{"unit": "0", "paths": [], "kind": "unmapped"}])
    return {"draws": draws, "counts": {}}


class _WallsTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(
            walls, "SPRITE_SHADER", tuple(map(digest, _SPRITE_RAW))))

    def _inspect(self, trace, *, draws=None, floor=None, materials=None):
        draws = draw_groups(trace) if draws is None else draws
        floor = _floor_result() if floor is None else floor
        materials = (_materials(len(draws)) if materials is None else materials)
        result = inspect_walls(trace, draws, floor, materials)
        json.dumps(result, allow_nan=False)
        return result

    def _unresolved(self, result, reason):
        self.assertEqual(result["status"], "unresolved", result)
        self.assertEqual(result["walls"], [], result)
        self.assertTrue(result["reason"])
        if reason is not None:
            self.assertEqual(result["reason"], reason)

    def test_candidate_reports_four_wall_primitives_and_closed_boxes(self):
        trace = _make_trace()
        result = self._inspect(trace)
        self.assertEqual(result["status"], "candidate", result)
        self.assertEqual(result["reason"], "basic_room_closed_four_walls")
        self.assertEqual(result["walls"], _EXPECTED_WALLS)
        self.assertEqual(set(result), {"status", "reason", "walls"})
        for wall in result["walls"]:
            self.assertEqual(set(wall), {"side", "draw", "first", "box"})

    def test_tint_requires_both_measured_surfaces_in_the_same_presentation(self):
        ground, wall = (bytes([c]) * (1024 * 512 * 4) for c in (10, 20))
        tint = (1, .9, .8, .5)
        constants = _wall_arrays(constants={b"ColorizeIn": tint})
        args = {"floor_pixels": ground, "wall_pixels": wall,
                "floor_tint": (1, .9, .8, .4), "wall_arrays": constants}
        measured = _floor_result() | {"colorize_in": list(struct.unpack("<4f", struct.pack("<4f", *args["floor_tint"])))}
        with patch.object(floor_module, "_TINTED_SURFACES", {digest(ground): digest(wall)}):
            trace = _make_trace(**args)
            self.assertEqual(self._inspect(trace, floor=measured)["walls"], _EXPECTED_WALLS)
            for supplied in (_floor_result(), measured | {"colorize_in": None},
                             measured | {"colorize_in": [1, .9, .8, .5]}):
                with self.subTest(tint=supplied.get("colorize_in")):
                    self._unresolved(self._inspect(trace, floor=supplied), "floor_tint_mismatch")
            self._unresolved(self._inspect(_make_trace(), floor=measured), "floor_tint_mismatch")
            for change in ({"floor_tint": None}, {"floor_pixels": wall}, {"wall_pixels": ground},
                           {"wall_arrays": _wall_arrays()}, {"wall_arrays": _wall_arrays(
                               constants={b"ColorizeIn": (1, .9, .8, .5000001)})}):
                with self.subTest(change=list(change)):
                    self._unresolved(self._inspect(_make_trace(**(args | change)), floor=measured), None)

    def test_plain_geometry_needs_a_complete_floor_and_exact_wall_color(self):
        floor = _floor_result()
        del floor["floor_outline"]
        self._unresolved(self._inspect(_make_trace(), floor=floor), "unsupported_floor_geometry")
        for value in (1e-6, -1e-20):
            arrays = _wall_arrays(constants={b"ColorizeIn": (value, 0., 0., 0.)})
            self._unresolved(self._inspect(_make_trace(wall_arrays=arrays)), "nonstandard_wall_attributes")

    def test_wholly_depth_clipped_wall_is_not_visible(self):
        for z in (-1e38, 1e38):
            arrays = _wall_arrays()
            raw = bytearray(arrays[0][3])
            for vertex in range(6):
                struct.pack_into("<f", raw, 12 * vertex + 8, z)
            arrays[0] = (*arrays[0][:3], bytes(raw))
            with self.subTest(z=z):
                self._unresolved(self._inspect(_make_trace(wall_arrays=arrays)), "unsupported_wall_projection")

    def test_clipped_upper_edge_requires_both_long_walls_and_a_matching_floor(self):
        specs = (
            ("left", (-7.5, -205, 44.5, 263), (0, 0, 52, 468)),
            ("right", (382.5, -205, 434.5, 263), (390, 0, 442, 468)),
            ("down", (44.5, 211, 382.5, 263), (52, 416, 390, 468)),
        )
        clipped = _floor_result()
        clipped["floor_box"]["y_min"] = 0.
        for point in clipped["floor_outline"][:2]:
            point["y"] = 0.
        trace = _make_trace(wall_arrays=_wall_arrays(specs))
        result = self._inspect(trace, floor=clipped)
        self.assertEqual(result["status"], "candidate", result)
        self.assertEqual(result["walls"], [
            {"side": "left", "draw": 1, "first": 0, "box": [-15, -410, 89, 526]},
            {"side": "right", "draw": 1, "first": 2, "box": [765, -410, 869, 526]},
            {"side": "down", "draw": 1, "first": 4, "box": [89, 422, 765, 526]},
        ])
        self._unresolved(self._inspect(trace), "incomplete_walls")
        for changed in (specs[:2], (*specs, _SPECS[2]), (specs[0], specs[0], specs[2]),
                        (*specs[:2], _SPECS[3]), (_SPECS[0], *specs[1:])):
            with self.subTest(specs=changed):
                self._unresolved(self._inspect(_make_trace(wall_arrays=_wall_arrays(changed)),
                                               floor=clipped), None)
        self._unresolved(self._inspect(trace, floor=clipped | {"floor_outline": _FLOOR_OUTLINE}),
                         "unsupported_floor_geometry")
        del clipped["floor_outline"]
        self._unresolved(self._inspect(trace, floor=clipped), "unsupported_floor_geometry")

    def test_narrow_vertical_room_candidates_only_visible_wall_strips(self):
        for number, specs in _NARROW_SPECS.items():
            with self.subTest(number=number):
                trace = _make_trace(wall_arrays=_wall_arrays(specs))
                result = self._inspect(trace, floor=_narrow_floor_result(number))
                self.assertEqual(result["status"], "candidate", result)
                self.assertEqual(result["reason"], _NARROW_REASON)
                self.assertEqual(result["walls"], _narrow_expected(number))

    def test_narrow_room_rejects_unmeasured_floor_and_mismatched_wall_strips(self):
        for number, specs in _NARROW_SPECS.items():
            other = 8 if number == 7 else 7
            trace = _make_trace(wall_arrays=_wall_arrays(specs))
            floor = _narrow_floor_result(number)
            with self.subTest(number=number, case="other-view-floor"):
                self._unresolved(self._inspect(
                    trace, floor=_narrow_floor_result(other)),
                    "misaligned_wall_geometry")
            with self.subTest(number=number, case="standard-floor-wall-mismatch"):
                self._unresolved(self._inspect(trace, floor=_floor_result()),
                                 "incomplete_walls")
            for field, value in (("x_min", floor["floor_box"]["x_min"] + 0.01),
                                 ("x_max", floor["floor_box"]["x_max"] - 0.01),
                                 ("y_min", floor["floor_box"]["y_min"] + 0.01),
                                 ("y_max", floor["floor_box"]["y_max"] - 0.01)):
                with self.subTest(number=number, field=field):
                    tampered = deepcopy(floor)
                    tampered["floor_box"][field] = value
                    self._unresolved(self._inspect(trace, floor=tampered),
                                     "unsupported_floor_geometry")
            with self.subTest(number=number, case="missing-outline"):
                tampered = deepcopy(floor)
                del tampered["floor_outline"]
                self._unresolved(self._inspect(trace, floor=tampered),
                                 "unsupported_floor_geometry")
            with self.subTest(number=number, case="moved-outline"):
                tampered = deepcopy(floor)
                tampered["floor_outline"][1]["x"] += 0.01
                self._unresolved(self._inspect(trace, floor=tampered),
                                 "unsupported_floor_geometry")
            with self.subTest(number=number, case="missing-horizontal-strip"):
                self._unresolved(self._inspect(
                    _make_trace(wall_arrays=_wall_arrays(specs[:2])),
                    floor=floor), "incomplete_walls")
            with self.subTest(number=number, case="extra-horizontal-strip"):
                extra = specs + (_NARROW_SPECS[other][2],)
                self._unresolved(self._inspect(
                    _make_trace(wall_arrays=_wall_arrays(extra)),
                    floor=floor), "incomplete_walls")
            for label, replacement in (
                ("moved-left", (("left",
                                 (specs[0][1][0] - 1.0, *specs[0][1][1:]),
                                 specs[0][2]), *specs[1:])),
                ("shifted-strip-uv", (specs[0], specs[1],
                                      (specs[2][0], specs[2][1],
                                       (specs[2][2][0], specs[2][2][1] + 1.0,
                                        specs[2][2][2], specs[2][2][3])))),
            ):
                with self.subTest(number=number, case=label):
                    self._unresolved(self._inspect(
                        _make_trace(wall_arrays=_wall_arrays(replacement)),
                        floor=floor), "misaligned_wall_geometry")

    def test_narrow_room_quad_order_is_canonical_for_present_sides(self):
        for number, specs in _NARROW_SPECS.items():
            with self.subTest(number=number):
                reordered = (specs[2], specs[0], specs[1])
                result = self._inspect(
                    _make_trace(wall_arrays=_wall_arrays(reordered)),
                    floor=_narrow_floor_result(number))
                self.assertEqual(result["status"], "candidate", result)
                expected = _narrow_expected(number)
                expected[0]["first"] = 2
                expected[1]["first"] = 4
                expected[2]["first"] = 0
                self.assertEqual(result["walls"], expected)

    def test_nonfinite_constant_cannot_prove_a_wall(self):
        for bad in (b"Color", b"ColorizeIn"):
            trace = _make_trace(wall_arrays=_wall_arrays(constants={bad: (float("nan"),) * 4}))
            self._unresolved(self._inspect(trace), "nonstandard_wall_attributes")

    def test_quad_order_can_vary_but_side_evidence_stays_canonical(self):
        reordered = (_SPECS[2], _SPECS[0], _SPECS[3], _SPECS[1])
        trace = _make_trace(wall_arrays=_wall_arrays(reordered))
        result = self._inspect(trace)
        self.assertEqual(result["status"], "candidate", result)
        expected = {
            "left": {"side": "left", "draw": 1, "first": 2,
                     "box": [-15, -46, 89, 526]},
            "right": {"side": "right", "draw": 1, "first": 6,
                      "box": [765, -46, 869, 526]},
            "up": {"side": "up", "draw": 1, "first": 0, "box": [89, -46, 765, 58]},
            "down": {"side": "down", "draw": 1, "first": 4,
                     "box": [89, 422, 765, 526]},
        }
        self.assertEqual(result["walls"], [expected[s] for s in
                                           ("left", "right", "up", "down")])

    def test_saved_wall_texture_matches_sampler_digest(self):
        pixels = bytes(range(256)) * (1024 * 512 * 4 // 256)
        trace = _make_trace(wall_pixels=pixels)
        draws = draw_groups(trace)
        self.assertEqual(draws[1]["samplers"]["0"]["rgba_sha256"], digest(pixels))
        self.assertEqual(self._inspect(trace, draws=draws)["status"], "candidate")
        tampered = [dict(draw) for draw in draws]
        tampered[1] = {**draws[1], "samplers": {
            "0": {**draws[1]["samplers"]["0"], "rgba_sha256": "0" * 64}}}
        self._unresolved(self._inspect(trace, draws=tampered), "draw_inventory_mismatch")

    def test_rejects_unmatched_or_unaligned_floor_and_water_transfer(self):
        trace = _make_trace()
        base = _floor_result()
        for floor, reason in (
            (base | {"status": "unresolved"}, "floor_not_matched"),
            (base | {"water_transfer": {"draw": 9}}, "floor_water_transfer"),
            (base | {"floor_box": {**_FLOOR_BOX, "y_min": 0.0}},
             "unsupported_floor_geometry"),
            (base | {"floor_outline": _FLOOR_OUTLINE[:-1]},
             "unsupported_floor_geometry"),
            (base | {"draw": 1}, "wall_floor_draw_identity"),
            (base | {"draw": 3}, "invalid_floor_draw"),
        ):
            with self.subTest(reason=reason):
                self._unresolved(self._inspect(trace, floor=floor), reason)

    def test_rejects_missing_multiple_or_mixed_material_candidates(self):
        trace = _make_trace()
        draws = draw_groups(trace)
        floor = _floor_result()
        materials = _materials(len(draws))
        self._unresolved(self._inspect(
            trace, draws=draws, floor=floor, materials={}),
            "material_report_mismatch")
        missing = {**materials, "draws": [
            ([{"kind": "floor_surface", "paths": []}]
             if index == 0 else [{"kind": "unmapped", "paths": []}])
            for index in range(len(draws))
        ]}
        self._unresolved(self._inspect(
            trace, draws=draws, floor=floor, materials=missing),
            "no_wall_surface_candidate")
        duplicate = {**materials, "draws": [
            [{"kind": "wall_surface_candidate", "paths": []}]
            for _ in draws
        ]}
        self._unresolved(self._inspect(
            trace, draws=draws, floor=floor, materials=duplicate),
            "multiple_wall_surfaces")
        mixed = {**materials, "draws": [
            ([{"kind": "wall_surface_candidate", "paths": []},
              {"kind": "upload", "paths": ["x.png"]}]
             if index == 1 else entry)
            for index, entry in enumerate(materials["draws"])
        ]}
        self._unresolved(self._inspect(
            trace, draws=draws, floor=floor, materials=mixed),
            "mixed_wall_draw")

    def test_rejects_incomplete_duplicate_or_misaligned_wall_geometry(self):
        cases = []
        cases.append(("incomplete_walls", _make_trace(
            wall_arrays=_wall_arrays(_SPECS[:3])), "incomplete_walls"))
        cases.append(("duplicate_wall_side", _make_trace(
            wall_arrays=_wall_arrays((_SPECS[0], _SPECS[1], _SPECS[2], _SPECS[0]))),
            "duplicate_wall_side"))
        shifted = (
            ("left", (-6.5, -23.0, 44.5, 263.0), _SPECS[0][2]),
            *_SPECS[1:],
        )
        cases.append(("shifted_position", _make_trace(
            wall_arrays=_wall_arrays(shifted)), "misaligned_wall_geometry"))
        moved_uv = (
            _SPECS[0],
            ("right", _SPECS[1][1], (388.0, 0.0, 440.0, 286.0)),
            *_SPECS[2:],
        )
        cases.append(("shifted_uv", _make_trace(
            wall_arrays=_wall_arrays(moved_uv)), "misaligned_wall_geometry"))
        # Keep XY fixed while making one quad non-planar in Z.
        raw_position = _wall_arrays()[0][3]
        bad_z = list(struct.unpack(f"<{len(raw_position)//4}f", raw_position))
        bad_z[2] = -1.5
        bad_arrays = _wall_arrays()
        bad_arrays[0] = (3, 0x1406, 0, struct.pack(f"<{len(bad_z)}f", *bad_z))
        cases.append(("nonplanar_wall", _make_trace(wall_arrays=bad_arrays),
                      "misaligned_wall_geometry"))
        for name, trace, reason in cases:
            with self.subTest(case=name):
                self._unresolved(self._inspect(trace), reason)

    def test_rejects_nonstandard_program_state_and_transform(self):
        cases = [
            ("program", _make_trace(wall_program=_OTHER_RAW),
             "unsupported_wall_program"),
            ("transform", _make_trace(wall_transform=(
                2 / 427, 0, 0, 0, 0, -2 / 240, 0, 0,
                0, 0, -0.001, 0, -1, 1, 0, 1)), "unsupported_wall_transform"),
            ("state-blend", _make_trace(wall_state=(7, 1, 0, 0, 854, 480,
                                                     1, 770, 1, 770, 1028, 516,
                                                     516, 1, 1, 1, 1, 1)),
             "unsupported_wall_state"),
            ("state-viewport", _make_trace(wall_state=(7, 1, 0, 0, 427, 240,
                                                       1, 771, 1, 771, 1028, 516,
                                                       516, 1, 1, 1, 1, 1)),
             "unsupported_wall_state"),
        ]
        for name, invalid, reason in cases:
            with self.subTest(case=name):
                self._unresolved(self._inspect(invalid), reason)

    def test_rejects_nonstandard_attributes_texture_and_target(self):
        cases = [
            ("color", _make_trace(wall_arrays=_wall_arrays(
                constants={b"Color": (0.5, 1.0, 1.0, 1.0)})),
             "nonstandard_wall_attributes"),
            ("texture-size", _make_trace(wall_arrays=_wall_arrays(
                constants={b"TextureSize": (512.0, 512.0)})),
             "nonstandard_wall_attributes"),
            ("missing-attr", _make_trace(wall_arrays=_wall_arrays(
                omit=(b"ClipPlane",))), "nonstandard_wall_attributes"),
            ("texture-spec", _make_trace(
                wall_texture_spec=(0x1908, 0x2601, 0x2600, 0x812F, 0x812F)),
             "invalid_wall_texture"),
            ("wrong-texture-size", _make_trace(
                wall_texture_spec=(0x1908, 0x2701, 0x2600, 0x812F, 0x812F)),
             "invalid_wall_texture"),
        ]
        for name, trace, reason in cases:
            with self.subTest(case=name):
                self._unresolved(self._inspect(trace), reason)
        valid = _make_trace()
        wrong_draws = draw_groups(valid)
        wrong_draws[1]["samplers"]["0"]["width"] = 512
        self._unresolved(self._inspect(valid, draws=wrong_draws),
                         "draw_inventory_mismatch")
        target_trace = _make_trace(wall_target=8)
        self._unresolved(self._inspect(target_trace), "wall_target_mismatch")

    def test_rejects_floor_after_wall_and_bad_draw_inventory(self):
        trace = _make_trace(wall_first=True)
        draws = draw_groups(trace)
        floor = _floor_result(draw=1)
        materials = _materials(len(draws), floor_draw=1, wall_draw=0)
        self._unresolved(self._inspect(
            trace, draws=draws, floor=floor, materials=materials),
            "wall_order_mismatch")
        base_trace = _make_trace()
        base_draws = draw_groups(base_trace)
        extra_draws = base_draws + [{**base_draws[1], "id": "draw-2"}]
        self._unresolved(self._inspect(
            base_trace, draws=extra_draws, materials=_materials(3)),
            "draw_inventory_mismatch")
        tampered = [dict(draw) for draw in base_draws]
        tampered[1]["triangles"] = 3
        self._unresolved(self._inspect(base_trace, draws=tampered),
                         "draw_inventory_mismatch")
        missing_wall = _make_trace(include_wall=False)
        self._unresolved(self._inspect(missing_wall), "no_wall_surface_candidate")

    def test_invalid_inputs_fail_closed_without_raising(self):
        trace = _make_trace()
        draws = draw_groups(trace)
        floor = _floor_result()
        materials = _materials(len(draws))
        for args in (
            (bytearray(trace), draws, floor, materials),
            (trace, [], floor, materials),
            (trace, draws, [], materials),
            (trace, draws, floor, []),
            (trace[:-8], draws, floor, materials),
            (b"IVG1", draws, floor, materials),
        ):
            with self.subTest(args=type(args[0]).__name__):
                result = inspect_walls(*args)
                json.dumps(result, allow_nan=False)
                self._unresolved(result, None)
