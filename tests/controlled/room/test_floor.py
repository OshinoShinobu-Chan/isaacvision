"""Independent IVG1 floor evidence tests without game files or a display."""

import json
import struct
import unittest
from unittest.mock import patch

import numpy as np

from isaacvision.controlled.capture.segment import draw_groups
from isaacvision.controlled.io import digest
from isaacvision.controlled.room import floor

_OBS = {"bind_token": "a" * 64, "shape": 1, "scroll_x": 0, "scroll_y": 0}
_FLOOR, _GRADE, _SWAP, _OTHER, _WATER = 1, 2, 3, 4, 5
_ROOM, _GRADED, _UPLOAD = 11, 12, 13
_FLOOR_ATTRS = (b"Position", b"Color", b"TexCoord", b"ColorizeIn", b"ColorOffsetIn",
                b"TextureSize", b"PixelationAmount", b"ClipPlane")
_NARROW_BOX = (156, 52, 286, 416)
_NARROW_UV = (52, 52, 390, 442)
_NARROW_SIZE = (338, 390)
_HORIZONTAL_BOX = (52, 104, 728, 182)
_HORIZONTAL_UV = (52, 52, 728, 260)
_HORIZONTAL_SIZE = (676, 208)
_ATTRS = {_FLOOR: _FLOOR_ATTRS, _GRADE: (b"Position", b"Color", b"TexCoord", b"Amount",
                                       b"Brightness", b"Contrast"),
          _SWAP: (b"Position", b"TexCoord", b"Exposure", b"Gamma"), _OTHER: _FLOOR_ATTRS,
          _WATER: (b"Position", b"TexCoord", b"TextureSize", b"PixelationAmount", b"CurrentDir")}
_SHADERS = {
    program: (f"test vertex {program}".encode(), f"test fragment {program}".encode())
    for program in _ATTRS
}


def _words(*values):
    return struct.pack(f"<{len(values)}I", *values)


def _float(values):
    return struct.pack(f"<{len(values)}f", *values)


def _name(value):
    return _words(len(value)) + value


def _program(program):
    vertex, fragment = _SHADERS[program]
    attrs = _ATTRS[program]
    return (_words(ord("P"), program, 0x8B31) + _name(vertex) + _words(0x8B30) + _name(fragment)
            + _words(len(attrs)) + b"".join(_words(slot) + _name(name) for slot, name in enumerate(attrs)))


def _quad(x0, y0, x1, y1):
    return ((x0, y0), (x0, y1), (x1, y0), (x1, y0), (x0, y1), (x1, y1))


def _draw(program, target, texture, *, origin=(0, 0), size=(427, 240), uv=(0, 0, 854, 480),
          clear=True, clip=(0, 0, 0), y_scale=None, offscreen=False, tint=(0, 0, 0, 0)):
    flip = program == _SWAP
    blend = 771 if program == _WATER else 0
    state = _words(ord("S"), target, 17 if target else 0, 0, 0, *((780, 468) if offscreen else (854, 480)),
                   1, blend, 1, blend, 1029 if flip else 1028, 516, 516, 1, 1, 1, 1, 1)
    uniform = _words(ord("U"), program, 0x8B5E) + _name(b"Texture0") + _words(0, texture) + bytes(56)
    y_axis = -1 if flip else 1
    vw, vh = (780, 468) if offscreen else (427, 240)
    transform = _float((2 / vw, 0, 0, 0, 0, y_scale if y_scale is not None else y_axis * 2 / vh, 0, 0,
                        0, 0, -.001, 0, -1, -y_axis, 0, 1))
    uniform += _words(ord("U"), program, 0x8B5C) + _name(b"Transform") + transform
    x, y = origin
    w, h = size
    values = {b"Position": [(px, py, -1) for px, py in _quad(x, y, x + w, y + h)],
              b"TexCoord": [(u / 1024, v / 512) for u, v in _quad(*uv)],
              b"Color": [(1, 1, 1, 1)] * 6, b"ColorizeIn": [tint] * 6,
              b"ColorOffsetIn": [(0, 0, 0)] * 6, b"TextureSize": [(1024, 512)] * 6,
              b"PixelationAmount": [(0,)] * 6, b"ClipPlane": [clip] * 6, b"CurrentDir": [(0, 0)] * 6}
    draw = _words(ord("D"), program, 6)
    for index, name in enumerate(_ATTRS[program]):
        array = values.get(name, [(1,)] * 6)
        draw += _words(index, len(array[0]), 0x1406, 0)
        draw += _float(tuple(value for vertex in array for value in vertex))
    draw += _words(0xffffffff)
    return (state + _words(ord("C"), 0x4100) + bytes(20) if clear else b"") + state + uniform + draw


def _scene(origin=(44.5, 29), notch=None, defect=None, **draw_options):
    rgba = np.zeros((512, 1024, 4), dtype=np.uint8)
    x1, y1 = (728, 416) if notch else (390, 234)
    rgba[52:y1, 52:x1] = (20, 30, 40, 255)
    if notch == "top-left":
        rgba[52:234, 52:390] = 0
    elif notch == "bottom-right":
        rgba[234:416, 390:728] = 0
    if defect:
        x, y, alpha = defect
        rgba[y, x, 3] = alpha
    header = b"IVG1" + _OBS["bind_token"].encode() + struct.pack("<Q", 19)
    textures = b"".join(_words(ord("T"), texture, 1024, 512, 0x1908, 9728, 9728, 33071, 33071,
                               int(texture == _UPLOAD)) for texture in (_ROOM, _GRADED, _UPLOAD))
    preamble = header + textures + rgba.tobytes() + b"".join(map(_program, _ATTRS))
    ground = _draw(_FLOOR, _ROOM, _UPLOAD, origin=origin, size=(x1 - 52, y1 - 26),
                   uv=(52, 52, x1, y1 + 26), **draw_options)
    grade = _draw(_GRADE, _GRADED, _ROOM)
    swap = _draw(_SWAP, 0, _GRADED)
    return preamble, ground, grade, swap


def _box_raw(box, pixels=()):
    x0, y0, x1, y1 = box
    rgba = np.zeros((512, 1024, 4), dtype=np.uint8)
    rgba[y0:y1, x0:x1] = (20, 30, 40, 255)
    for x, y, alpha in pixels:
        rgba[y, x, 3] = alpha
    return rgba


def _narrow_raw(box=_NARROW_BOX, pixels=()):
    return _box_raw(box, pixels)


def _horizontal_raw(box=_HORIZONTAL_BOX, pixels=()):
    return _box_raw(box, pixels)


def _surface_scene(rgba, origin, uv, size, **draw_options):
    header = b"IVG1" + _OBS["bind_token"].encode() + struct.pack("<Q", 19)
    textures = b"".join(_words(ord("T"), texture, 1024, 512, 0x1908, 9728, 9728, 33071, 33071,
                               int(texture == _UPLOAD)) for texture in (_ROOM, _GRADED, _UPLOAD))
    preamble = header + textures + rgba.tobytes() + b"".join(map(_program, _ATTRS))
    ground = _draw(_FLOOR, _ROOM, _UPLOAD, origin=origin, size=size, uv=uv, **draw_options)
    grade = _draw(_GRADE, _GRADED, _ROOM)
    swap = _draw(_SWAP, 0, _GRADED)
    return preamble, ground, grade, swap


def _narrow_scene(origin=(44.5, 29), *, raw=None, uv=_NARROW_UV, size=_NARROW_SIZE,
                  **draw_options):
    rgba = _narrow_raw() if raw is None else raw
    return _surface_scene(rgba, origin, uv, size, **draw_options)


def _horizontal_scene(origin=(43.5, 29), *, raw=None, uv=_HORIZONTAL_UV,
                      size=_HORIZONTAL_SIZE, **draw_options):
    rgba = _horizontal_raw() if raw is None else raw
    return _surface_scene(rgba, origin, uv, size, **draw_options)


class _FloorTests(unittest.TestCase):
    def setUp(self):
        for name, program in (("_COLOROFFSET", _FLOOR), ("FLOOR_COLORGRADE", _GRADE), ("FLOOR_GAMMA", _SWAP),
                              ("_WATER", _WATER)):
            self.enterContext(patch.object(floor, name, tuple(map(digest, _SHADERS[program]))))

    def _inspect(self, parts, obs=_OBS):
        trace = b"".join(parts)
        result = floor.inspect_floor(trace, draw_groups(trace), obs)
        json.dumps(result, allow_nan=False)
        return result

    def _matched(self, result, points):
        self.assertEqual((result["status"], result["draw"]), ("matched", 0), result["reason"])
        self.assertEqual(result["floor_outline"], [{"x": x / 427, "y": y / 240} for x, y in points])
        x, y = zip(*points, strict=True)
        self.assertEqual(result["floor_box"], {"x_min": min(x) / 427, "x_max": max(x) / 427,
                                              "y_min": min(y) / 240, "y_max": max(y) / 240})

    def _unresolved(self, result, reason):
        self.assertEqual((result["status"], result["draw"], result["floor_box"], result["floor_outline"]),
                         ("unresolved", None, None, None))
        self.assertIn(reason, result["reason"])

    def test_uses_floor_stencil_before_any_entity_occlusion(self):
        preamble, ground, grade, swap = _scene()
        overlay = _draw(_OTHER, _ROOM, _UPLOAD, clear=False)
        obs = _OBS | {"shape": 9, "scroll_x": -300, "entities": [{"type": 1, "visible": True}]}
        self._matched(self._inspect((preamble, ground, overlay, grade, swap), obs),
                      [(44.5, 29), (382.5, 29), (382.5, 211), (44.5, 211)])

    def test_offscreen_stencil_requires_exact_water_quad_and_consumer(self):
        preamble, _, grade, swap = _scene()
        preamble += _words(ord("T"), 99, 1024, 512, 0x1908, 9728, 9728, 33071, 33071, 0)
        ground = _draw(_FLOOR, 99, _UPLOAD, origin=(52, 52), size=(338, 208),
                       uv=(52, 52, 390, 260), offscreen=True)
        cover = _draw(_OTHER, _ROOM, _UPLOAD)
        for uv, size, valid in (((52, 52, 390, 234), (338, 182), True),
                                ((52, 52, 390, 260), (338, 182), False),
                                ((52, 52, 390, 234), (338, 181), False)):
            water = _draw(_WATER, _ROOM, 99, origin=(44.5, 29), size=size, uv=uv, clear=False)
            result = self._inspect((preamble, ground, cover, water, grade, swap))
            if valid:
                self._matched(result, [(44.5, 29), (382.5, 29), (382.5, 211), (44.5, 211)])
                self.assertEqual(result["water_transfer"], {
                    "source": 99, "target": _ROOM, "draw": 2, "offset": [-7.5, -23.0]})
            else:
                self.assertEqual(result["status"], "unresolved")
        self.assertEqual(self._inspect((preamble, ground, cover, grade, swap))["status"], "unresolved")

    def test_clips_both_l_bands_to_viewport_with_clockwise_order(self):
        self._matched(self._inspect(_scene((-293.5, 29), notch="top-left")),
                      [(44.5, 29), (382.5, 29), (382.5, 240), (0, 240), (0, 211), (44.5, 211)])
        self._matched(self._inspect(_scene((-293.5, -153), notch="bottom-right")),
                      [(0, 0), (382.5, 0), (382.5, 29), (44.5, 29), (44.5, 211), (0, 211)])

    def test_clipping_can_remove_notch_or_one_full_band(self):
        for origin, y0, y1 in (((-338, 29), 29, 240), ((-338, -182), 0, 182)):
            with self.subTest(origin=origin):
                self._matched(self._inspect(_scene(origin, notch="top-left")),
                              [(0, y0), (338, y0), (338, y1), (0, y1)])
        self._unresolved(self._inspect(_scene((427, 29))), "no positive-area intersection")

    def test_rejects_holes_partial_alpha_and_outside_support(self):
        for defect in ((90, 52, 0), (70, 100, 23), (49, 29, 255)):
            with self.subTest(defect=defect):
                self._unresolved(self._inspect(_scene(defect=defect)), "floor")

    def test_dry_tint_requires_the_exact_upload_viewport_and_six_vertices(self):
        tint = (1, .9, .8, .4)
        scene = _scene(tint=tint)
        texture = draw_groups(b"".join(scene))[0]["samplers"]["0"]["rgba_sha256"]
        self._unresolved(self._inspect(scene), "color")
        with patch.object(floor, "_TINTED_SURFACES", {texture: "b" * 64}):
            result = self._inspect(scene, _OBS | {"type": 12, "backdrop": 19})
            self._matched(result, [(44.5, 29), (382.5, 29), (382.5, 211), (44.5, 211)])
            self.assertEqual(result["colorize_in"], list(struct.unpack("<4f", _float(tint))))
            self.assertNotIn("room_type_id", result)
            for change in ({"origin": (45, 29)}, {"clip": (0, 1, 0)}, {"offscreen": True}):
                self.assertEqual(self._inspect(_scene(tint=tint, **change))["status"], "unresolved")
            vertices = _float(tint) * 6
            for offset in range(0, 96, 4):
                changed = bytearray(vertices)
                changed[offset] ^= 1
                with self.subTest(offset=offset):
                    self._unresolved(self._inspect((
                        scene[0], scene[1].replace(vertices, changed), *scene[2:])), "color")

    def test_rejects_dithering_changes_on_floor_and_both_transfers(self):
        for index in (1, 2, 3):
            parts = list(_scene())
            draw = bytearray(parts[index])
            # The second state, after the clear, is the active draw state.
            struct.pack_into("<I", draw, 19 * 4 + 7 * 4 + 18 * 4, 0)
            parts[index] = bytes(draw)
            with self.subTest(draw=index):
                self._unresolved(self._inspect(parts), "render state")

    def test_rejects_vertex_clip_and_transform_changes(self):
        self._unresolved(self._inspect(_scene(clip=(0, 1, 1))), "clipping")
        self._unresolved(self._inspect(_scene(y_scale=-2 / 240)), "transform")
        self._unresolved(self._inspect(_scene(origin=(float("nan"), 30))), "nonfinite")
        preamble, _, grade, swap = _scene()
        cropped = _draw(_FLOOR, _ROOM, _UPLOAD, size=(338, 182), uv=(52, 52, 390, 234))
        self._unresolved(self._inspect((preamble, cropped, grade, swap)), "complete surface")

    def test_rejects_multiple_floor_draws_and_unproven_final_transfer(self):
        preamble, ground, grade, swap = _scene()
        self._unresolved(self._inspect((preamble, ground, ground, grade, swap)), "uniquely")
        self._unresolved(self._inspect((preamble, ground, grade)), "transfer")
        cropped = _draw(_GRADE, _GRADED, _ROOM, uv=(1, 0, 854, 480))
        self._unresolved(self._inspect((preamble, ground, cropped, swap)), "full-viewport")
        unknown = _draw(_OTHER, _GRADED, _ROOM, clear=False)
        self._unresolved(self._inspect((preamble, ground, grade, unknown, swap)), "transfer")

    def test_narrow_floor_matches_only_measured_up_down_viewports(self):
        expected = (
            ((44.5, -150.5), [(297, 0), (557, 0), (557, 427), (297, 427)]),
            ((44.5, 29.0), [(297, 58), (557, 58), (557, 480), (297, 480)]),
        )
        for origin, physical in expected:
            with self.subTest(origin=origin):
                obs = _OBS | {"shape": 99, "scroll_x": -123456.0, "scroll_y": 987654.0}
                result = self._inspect(_narrow_scene(origin), obs=obs)
                outline = [{"x": x / 854, "y": y / 480} for x, y in physical]
                self.assertEqual(set(result), {"status", "draw", "water_transfer",
                                               "floor_box", "floor_outline", "reason"})
                self.assertEqual((result["status"], result["draw"], result["water_transfer"]),
                                 ("matched", 0, None), result)
                self.assertEqual(result["floor_outline"], outline)
                self.assertEqual(result["floor_box"], {
                    "x_min": min(x for x, _ in physical) / 854,
                    "x_max": max(x for x, _ in physical) / 854,
                    "y_min": min(y for _, y in physical) / 480,
                    "y_max": max(y for _, y in physical) / 480,
                })

    def test_narrow_floor_rejects_holes_partial_alpha_and_extra_pixels(self):
        for pixels in (((200, 200, 0),), ((200, 200, 23),), ((155, 200, 255),),
                       ((286, 200, 255),), ((200, 416, 255),)):
            with self.subTest(pixels=pixels):
                raw = _narrow_raw(pixels=pixels)
                self._unresolved(self._inspect(_narrow_scene(raw=raw)), "floor")

    def test_narrow_floor_rejects_narrowed_width_wrong_height_and_splices(self):
        boxes = (
            (157, 52, 286, 416),  # narrowed left
            (156, 52, 285, 416),  # narrowed right
            (155, 52, 286, 416),  # widened
            (156, 52, 286, 415),  # shortened
            (156, 52, 286, 417),  # extended
            (156, 53, 286, 416),  # shifted top
            (104, 52, 390, 416),  # other short room width
        )
        for box in boxes:
            with self.subTest(box=box):
                raw = _narrow_raw(box=box)
                self._unresolved(self._inspect(_narrow_scene(raw=raw)), "floor")
        spliced = _narrow_raw()
        spliced[200:416, 52:390] = (20, 30, 40, 255)
        self._unresolved(self._inspect(_narrow_scene(raw=spliced)),
                         "unsupported horizontal bands")

    def test_narrow_floor_rejects_wrong_sampling_window(self):
        for uv in ((52, 52, 286, 442), (52, 52, 390, 416), (53, 52, 390, 442),
                   (52, 53, 390, 442), (52, 52, 390, 468)):
            with self.subTest(uv=uv):
                result = self._inspect(_narrow_scene(uv=uv))
                self._unresolved(result, "complete surface")

    def test_narrow_floor_rejects_scaled_transform_clip_and_unmeasured_views(self):
        for origin, size, options, reason in (
            ((44.5, -150.5), (338, 389), {}, "translated"),
            ((44.5, 29.0), (339, 390), {}, "translated"),
            ((44.5, 29.0), _NARROW_SIZE, {"y_scale": -2 / 240}, "transform"),
            ((44.5, 29.0), _NARROW_SIZE, {"clip": (0, 1, 1)}, "clipping"),
            ((44.5, -100.0), _NARROW_SIZE, {}, "viewport"),
            ((45.5, 29.0), _NARROW_SIZE, {}, "viewport"),
            ((float("nan"), 29.0), _NARROW_SIZE, {}, "nonfinite"),
        ):
            with self.subTest(origin=origin, size=size, options=options):
                result = self._inspect(_narrow_scene(origin, size=size, **options))
                self._unresolved(result, reason)

    def test_narrow_floor_rejects_untested_offscreen_and_water_paths(self):
        preamble, _, grade, swap = _narrow_scene()
        preamble += _words(ord("T"), 99, 1024, 512, 0x1908, 9728, 9728, 33071, 33071, 0)
        ground = _draw(_FLOOR, 99, _UPLOAD, origin=(52, 52), size=_NARROW_SIZE,
                       uv=_NARROW_UV, offscreen=True)
        cover = _draw(_OTHER, _ROOM, _UPLOAD)
        water = _draw(_WATER, _ROOM, 99, origin=(44.5, 29), size=(338, 364),
                      uv=(52, 52, 390, 416), clear=False)
        for parts in ((preamble, ground, cover, grade, swap),
                      (preamble, ground, cover, water, grade, swap)):
            with self.subTest(parts=len(parts)):
                self.assertEqual(self._inspect(parts)["status"], "unresolved")

    def test_floor_bands_exposes_verified_horizontal_and_vertical_bands(self):
        vertical = floor.floor_bands(_narrow_raw().tobytes())
        horizontal = floor.floor_bands(_horizontal_raw().tobytes())
        self.assertIs(type(vertical), list)
        self.assertIs(type(horizontal), list)
        self.assertEqual(vertical, [_NARROW_BOX])
        self.assertEqual(horizontal, [_HORIZONTAL_BOX])

    def test_vertical_narrow_floor_matches_new_lower_viewport(self):
        physical = [(297, 0), (557, 0), (557, 422), (297, 422)]
        result = self._inspect(_narrow_scene((44.5, -153.0)))
        outline = [{"x": x / 854, "y": y / 480} for x, y in physical]
        self.assertEqual(set(result), {"status", "draw", "water_transfer",
                                       "floor_box", "floor_outline", "reason"})
        self.assertEqual((result["status"], result["draw"], result["water_transfer"]),
                         ("matched", 0, None), result)
        self.assertEqual(result["floor_outline"], outline)
        self.assertEqual(result["floor_box"], {
            "x_min": min(x for x, _ in physical) / 854,
            "x_max": max(x for x, _ in physical) / 854,
            "y_min": min(y for _, y in physical) / 480,
            "y_max": max(y for _, y in physical) / 480,
        })

    def test_horizontal_narrow_floor_matches_only_measured_viewports(self):
        expected = (
            ((43.5, 29.0), [(43.5, 81), (427.0, 81), (427.0, 159), (43.5, 159)]),
            ((-293.5, 29.0), [(0, 81), (382.5, 81), (382.5, 159), (0, 159)]),
        )
        for origin, points in expected:
            with self.subTest(origin=origin):
                obs = _OBS | {"shape": 99, "scroll_x": -123456.0, "scroll_y": 987654.0}
                result = self._inspect(_horizontal_scene(origin), obs=obs)
                self.assertEqual(set(result), {"status", "draw", "water_transfer",
                                               "floor_box", "floor_outline", "reason"})
                self.assertEqual((result["status"], result["draw"], result["water_transfer"]),
                                 ("matched", 0, None), result)
                self.assertEqual(result["floor_outline"],
                                 [{"x": x / 427, "y": y / 240} for x, y in points])
                x, y = zip(*points, strict=True)
                self.assertEqual(result["floor_box"], {
                    "x_min": min(x) / 427, "x_max": max(x) / 427,
                    "y_min": min(y) / 240, "y_max": max(y) / 240,
                })

    def test_horizontal_narrow_floor_rejects_alpha_degradation_and_forged_bands(self):
        for pixels in (((200, 150, 0),), ((200, 150, 23),), ((51, 150, 255),),
                       ((728, 150, 255),), ((200, 103, 255),), ((200, 182, 255),),
                       ((0, 0, 255),)):
            with self.subTest(pixels=pixels):
                raw = _horizontal_raw(pixels=pixels)
                self._unresolved(self._inspect(_horizontal_scene(raw=raw)), "floor")
        for box in (
            (52, 103, 728, 182),  # shifted top
            (52, 104, 728, 183),  # extended bottom
            (53, 104, 728, 182),  # narrowed left
            (52, 104, 727, 182),  # narrowed right
            (51, 104, 729, 182),  # widened
            (52, 104, 728, 181),  # shortened
            (52, 104, 390, 182),  # other short room width
            (156, 104, 286, 182),  # vertical width at horizontal height
            (52, 104, 728, 260),  # full sampling window as stencil
        ):
            with self.subTest(box=box):
                raw = _horizontal_raw(box=box)
                self._unresolved(self._inspect(_horizontal_scene(raw=raw)), "floor")
        spliced = _horizontal_raw()
        spliced[140:150, 52:728] = 0
        self._unresolved(self._inspect(_horizontal_scene(raw=spliced)),
                         "unsupported horizontal bands")

    def test_horizontal_narrow_floor_rejects_uv_geometry_transform_clip_and_offscreen(self):
        for uv in ((52, 52, 390, 442), (52, 52, 728, 442), (52, 52, 728, 208),
                   (52, 52, 728, 234), (53, 52, 728, 260), (52, 53, 728, 260),
                   (52, 52, 727, 260), (52, 52, 728, 261)):
            with self.subTest(uv=uv):
                self._unresolved(self._inspect(_horizontal_scene(uv=uv)),
                                 "complete surface")
        for origin, size, options, reason in (
            ((44.5, 29.0), _HORIZONTAL_SIZE, {}, "viewport"),
            ((43.5, 30.0), _HORIZONTAL_SIZE, {}, "viewport"),
            ((43.6, 29.0), _HORIZONTAL_SIZE, {}, "viewport"),
            ((-293.5, 30.0), _HORIZONTAL_SIZE, {}, "viewport"),
            ((-292.5, 29.0), _HORIZONTAL_SIZE, {}, "viewport"),
            ((float("nan"), 29.0), _HORIZONTAL_SIZE, {}, "nonfinite"),
            ((43.5, 29.0), (676, 207), {}, "translated"),
            ((43.5, 29.0), (675, 208), {}, "translated"),
            ((43.5, 29.0), (677, 208), {}, "translated"),
            ((43.5, 29.0), _HORIZONTAL_SIZE, {"y_scale": -2 / 240}, "transform"),
            ((43.5, 29.0), _HORIZONTAL_SIZE, {"clip": (0, 1, 1)}, "clipping"),
        ):
            with self.subTest(origin=origin, size=size, options=options):
                result = self._inspect(_horizontal_scene(origin, size=size, **options))
                self._unresolved(result, reason)
        preamble, _, grade, swap = _horizontal_scene()
        preamble += _words(ord("T"), 99, 1024, 512, 0x1908, 9728, 9728, 33071, 33071, 0)
        ground = _draw(_FLOOR, 99, _UPLOAD, origin=(52, 52), size=_HORIZONTAL_SIZE,
                       uv=_HORIZONTAL_UV, offscreen=True)
        cover = _draw(_OTHER, _ROOM, _UPLOAD)
        water = _draw(_WATER, _ROOM, 99, origin=(43.5, 29), size=(676, 182),
                      uv=(52, 52, 728, 234), clear=False)
        for parts in ((preamble, ground, cover, grade, swap),
                      (preamble, ground, cover, water, grade, swap)):
            with self.subTest(parts=len(parts)):
                self._unresolved(self._inspect(parts), "offscreen")

    def test_invalid_inputs_fail_closed(self):
        trace = b"".join(_scene())
        draws = draw_groups(trace)
        self._unresolved(floor.inspect_floor(trace, draws, {}), "not bound")
        self._unresolved(floor.inspect_floor(trace, draws, _OBS | {"bind_token": "b" * 64}), "not bound")
        self._unresolved(floor.inspect_floor(trace, draws[:-1], _OBS), "inventory")
        self._unresolved(floor.inspect_floor(trace[:-12], draws, _OBS), "truncated")
        draws[0]["samplers"]["0"]["rgba_sha256"] = None
        self._unresolved(floor.inspect_floor(trace, draws, _OBS), "sampler inventory")
