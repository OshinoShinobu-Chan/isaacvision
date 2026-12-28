"""Synthetic ANM2 and IVG1 tests for UI heart atlas inspection."""

import json
import os
import struct
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from isaacvision.controlled.capture.segment import draw_groups
from isaacvision.controlled.hud import hud_atlas
from isaacvision.controlled.hud.layers import hearts
from isaacvision.controlled.io import digest
from isaacvision.controlled.replay import materials

_SOURCE = "gfx/ui/ui_hearts.anm2"
_SHEET = "gfx/ui/ui_hearts.png"
_CROPS = {
    "RedHeartFull": (0, 0, 16, 16),
    "RedHeartHalf": (16, 0, 32, 16),
    "EmptyHeart": (32, 0, 48, 16),
    "WhiteHeartHalf": (48, 0, 64, 16),
    "WhiteHeartOverlay": (64, 0, 80, 16),
    "CoinHeartFull": (80, 0, 96, 16),
    "CoinEmpty": (96, 0, 112, 16),
    "BlueHeartFull": (0, 16, 16, 32),
    "BlueHeartHalf": (16, 16, 32, 32),
    "BlackHeartFull": (32, 16, 48, 32),
    "BlackHeartHalf": (48, 16, 64, 32),
    "GoldHeartOverlay": (64, 16, 80, 32),
    "CoinHeartHalf": (80, 16, 96, 32),
    "CurseHeart": (0, 32, 32, 64),
    "HolyMantle": (32, 32, 48, 48),
    "BrokenCoinHeart": (48, 32, 64, 48),
    "BoneHeartFull": (64, 32, 80, 48),
    "BoneHeartHalf": (80, 32, 96, 48),
    "BoneHeartEmpty": (96, 32, 112, 48),
    "RottenHeartFull": (32, 48, 48, 64),
    "RottenHeartHalf": (48, 48, 64, 64),
    "RottenBoneHeartFull": (64, 48, 80, 64),
    "RottenBoneHeartHalf": (80, 48, 96, 64),
    "BrokenHeart": (96, 48, 112, 64),
}
_UPLOAD = (128, 64)
_PIXELS = bytes((7, 11, 13, 255)) * (_UPLOAD[0] * _UPLOAD[1])
_PIXELS_SHA = digest(_PIXELS)
_OTHER_PIXELS = bytes((9, 3, 5, 255)) * (_UPLOAD[0] * _UPLOAD[1])
_KEY = (*_UPLOAD, digest(_PIXELS))
_OTHER_KEY = (*_UPLOAD, digest(_OTHER_PIXELS))
_PROJECTION = (
    2 / 427, 0, 0, 0,
    0, 2 / 240, 0, 0,
    0, 0, -0.001, 0,
    -1, -1, 0, 1,
)
_ATTRS = [(0, b"Position"), (1, b"TexCoord")]
_TRUSTED_SHADERS = (digest(b"vs"), digest(b"fs"))


def _words(*values):
    return struct.pack(f"<{len(values)}I", *values)


def _symbol(name):
    return _words(len(name)) + name


def _frame(crop, *, position=0, scale=100, rotation=0, visible=True,
           interpolated=False, delay=1):
    left, top, right, bottom = crop
    width, height = right - left, bottom - top
    return (
        f'<Frame XPosition="{position}" YPosition="0" '
        f'XPivot="{width // 2}" YPivot="{height // 2}" '
        f'XCrop="{left}" YCrop="{top}" Width="{width}" Height="{height}" '
        f'XScale="{scale}" YScale="100" Rotation="{rotation}" '
        f'Delay="{delay}" Visible="{str(visible).lower()}" '
        f'Interpolated="{str(interpolated).lower()}"/>'
    )


def _animation(name, crop, *, frame_num=1, layer=None, root=None):
    root = root if root is not None else _frame(crop)
    layer = layer if layer is not None else _frame(crop)
    return (
        f'<Animation Name="{name}" FrameNum="{frame_num}">'
        f'<RootAnimation>{root}</RootAnimation>'
        f'<LayerAnimations><LayerAnimation LayerId="0" Visible="true">'
        f'{layer}</LayerAnimation></LayerAnimations></Animation>'
    )


def _xml(crops=None, *, extra="", frame_num=1, layer=None, root=None):
    crops = dict(_CROPS if crops is None else crops)
    nodes = "".join(
        _animation(name, crop, frame_num=frame_num, layer=layer, root=root)
        for name, crop in crops.items()
    )
    return (
        '<AnimatedActor><Content>'
        '<Spritesheets><Spritesheet Path="ui_hearts.png" Id="0"/></Spritesheets>'
        '<Layers><Layer Name="Heart" Id="0" SpritesheetId="0"/></Layers>'
        f'</Content><Animations DefaultAnimation="RedHeartFull">{nodes}{extra}'
        '</Animations></AnimatedActor>'
    )


def _texture_meta(*, upload_sha=_PIXELS_SHA, size=(112, 64)):
    return {
        "path": "resources-dlc3/gfx/ui/ui_hearts.png",
        "sha256": "c" * 64,
        "size": list(size),
        "rgba_sha256": "d" * 64,
        "upload_size": list(_UPLOAD),
        "upload_sha256": upload_sha,
    }


def _visual(xml, *, phases=None, textures=None, upload_collisions=None):
    return {
        "format": "iv-visual-candidates/1",
        "actors": [],
        "icons": [],
        "animations": {
            _SOURCE: {
                "sha256": digest(xml.encode("utf-8")),
                "textures": [_SHEET],
                "phases": phases if phases is not None else [
                    [name, 1] for name in _CROPS
                ],
            }
        },
        "textures": {
            _SHEET: _texture_meta() if textures is None else textures,
        },
        "missing": [],
        "invalid": [],
        "collisions": {},
        "upload_collisions": upload_collisions or {},
        "icon_collisions": {},
        "certified": False,
    }


def _quad_vertices(crop, x, y, *, width=None, height=None, z=-1.0,
                   uv_override=None):
    left, top, right, bottom = crop
    if width is None:
        width = right - left
    if height is None:
        height = bottom - top
    x0, y0 = x, y
    x1, y1 = x + width, y + height
    uv = uv_override or [
        (left / _UPLOAD[0], top / _UPLOAD[1]),
        (left / _UPLOAD[0], bottom / _UPLOAD[1]),
        (right / _UPLOAD[0], top / _UPLOAD[1]),
        (right / _UPLOAD[0], top / _UPLOAD[1]),
        (left / _UPLOAD[0], bottom / _UPLOAD[1]),
        (right / _UPLOAD[0], bottom / _UPLOAD[1]),
    ]
    positions = [
        (x0, y0, z), (x0, y1, z), (x1, y0, z),
        (x1, y0, z), (x0, y1, z), (x1, y1, z),
    ]
    return list(zip(positions, uv))


def _flat(*quads):
    return [vertex for quad in quads for vertex in quad]


def _trace(*batches, transform=None, viewport=(854, 480),
           duplicate_uniform=False, extra_sampler=False, stages=None,
           attrs=None):
    """Batches are (target, texture_id, vertices) tuples."""
    transform = _PROJECTION if transform is None else transform
    stages = ((0x8B31, b"vs"), (0x8B30, b"fs")) if stages is None else stages
    attrs = _ATTRS if attrs is None else attrs
    trace = bytearray(b"IVG1" + b"a" * 64 + struct.pack("<Q", 1))
    trace.extend(_words(ord("P"), 5))
    for stage, source in stages:
        trace.extend(_words(stage, len(source)) + source)
    trace.extend(_words(len(attrs)))
    for slot, name in attrs:
        trace.extend(_words(slot) + _symbol(name))
    for uid, pixels in ((17, _PIXELS), (18, _OTHER_PIXELS)):
        trace.extend(_words(ord("T"), uid, *_UPLOAD, 0x8058, 0, 0, 0, 0, 1))
        trace.extend(pixels)
    for target, texture, vertices in batches:
        trace.extend(_words(ord("S"), target, 0, 0, 0, *viewport, *([0] * 12)))
        trace.extend(_words(ord("U"), 5, 0x8B5C) + _symbol(b"Transform")
                     + struct.pack("<16f", *transform))
        trace.extend(_words(ord("U"), 5, 0x8B5E) + _symbol(b"Texture0")
                     + struct.pack("<II", 0, texture) + b"\0" * 56)
        if extra_sampler:
            trace.extend(_words(ord("U"), 5, 0x8B5E) + _symbol(b"Texture1")
                         + struct.pack("<II", 1, texture) + b"\0" * 56)
        if duplicate_uniform:
            trace.extend(_words(ord("U"), 5, 0x8B5C) + _symbol(b"Transform")
                         + struct.pack("<16f", *transform))
        trace.extend(_words(ord("D"), 5, len(vertices)))
        slots = {name: slot for slot, name in attrs}
        if b"Position" in slots:
            trace.extend(_words(slots[b"Position"], 3, 0x1406, 0))
            trace.extend(b"".join(struct.pack("<3f", *pos) for pos, _ in vertices))
        if b"TexCoord" in slots:
            trace.extend(_words(slots[b"TexCoord"], 2, 0x1406, 0))
            trace.extend(b"".join(struct.pack("<2f", *uv) for _, uv in vertices))
        trace.extend(_words(0xFFFFFFFF))
    return bytes(trace)


class _HeartIndexTests(unittest.TestCase):
    def setUp(self):
        self.tmp = self.enterContext(TemporaryDirectory())
        self.game = Path(self.tmp)
        self.folder = self.game / "resources-dlc3/gfx/ui"
        self.folder.mkdir(parents=True)
        self.xml = _xml()
        self.path = self.folder / "ui_hearts.anm2"
        self.path.write_text(self.xml, encoding="utf-8")
        self.visual = _visual(self.xml)

    def test_index_is_deterministic_verified_and_has_exact_upload(self):
        before = deepcopy(self.visual)
        index = hearts.heart_index(self.game, self.visual)
        self.assertEqual(self.visual, before)
        self.assertEqual(index, hearts.heart_index(self.game, self.visual))
        self.assertEqual(index["format"], "iv-heart-index/1")
        self.assertEqual(len(index["animations"]), 24)
        self.assertEqual(len(index["crops"]), 24)
        self.assertEqual(index["animations"]["RedHeartFull"], [0, 0, 16, 16])
        self.assertEqual(index["animations"]["CurseHeart"], [0, 32, 32, 64])
        self.assertEqual(index["upload_key"], _KEY)
        self.assertEqual(index["uploads"], {_KEY: [_SHEET]})

    def test_resource_tree_fallback_and_normalized_keys(self):
        (self.game / "resources-dlc3/gfx/ui/ui_hearts.anm2").unlink()
        legacy = self.game / "resources/gfx/ui"
        legacy.mkdir(parents=True)
        (legacy / "ui_hearts.anm2").write_text(self.xml, encoding="utf-8")
        visual = deepcopy(self.visual)
        visual["animations"] = {"GFX\\UI\\UI_HEARTS.ANM2": visual["animations"][_SOURCE]}
        visual["textures"] = {"GFX\\UI\\UI_HEARTS.PNG": visual["textures"][_SHEET]}
        index = hearts.heart_index(self.game, visual)
        self.assertEqual(len(index["animations"]), 24)

    def test_invalid_sources_and_manifests_raise(self):
        with self.assertRaises(ValueError):
            hearts.heart_index(str(self.game), self.visual)
        with self.assertRaises(ValueError):
            hearts.heart_index(self.game, {})
        bad_visual = deepcopy(self.visual)
        bad_visual["animations"].pop(_SOURCE)
        with self.assertRaises(ValueError):
            hearts.heart_index(self.game, bad_visual)
        bad_visual = deepcopy(self.visual)
        bad_visual["textures"].pop(_SHEET)
        with self.assertRaises(ValueError):
            hearts.heart_index(self.game, bad_visual)
        bad_visual = deepcopy(self.visual)
        bad_visual["textures"][_SHEET]["upload_size"] = [0, 64]
        with self.assertRaises(ValueError):
            hearts.heart_index(self.game, bad_visual)
        bad_visual = deepcopy(self.visual)
        bad_visual["animations"][_SOURCE]["phases"].pop()
        with self.assertRaises(ValueError):
            hearts.heart_index(self.game, bad_visual)
        bad_visual = deepcopy(self.visual)
        bad_visual["animations"][_SOURCE]["textures"] = ["gfx/ui/other.png"]
        with self.assertRaises(ValueError):
            hearts.heart_index(self.game, bad_visual)
        self.path.write_text(self.xml + " ", encoding="utf-8")
        with self.assertRaises(ValueError):
            hearts.heart_index(self.game, self.visual)

    def test_animation_version_and_static_structure_are_enforced(self):
        def check(xml, visual=None):
            self.path.write_text(xml, encoding="utf-8")
            candidate = self.visual if visual is None else visual(xml)
            with self.assertRaises(ValueError):
                hearts.heart_index(self.game, candidate)

        fewer = dict(list(_CROPS.items())[:23])
        check(_xml(fewer), lambda xml: _visual(
            xml, phases=[[name, 1] for name in fewer]))
        check(_xml(frame_num=2), lambda xml: _visual(
            xml, phases=[[name, 2] for name in _CROPS]))
        duplicate = _xml(extra=_animation("RedHeartFull", (0, 0, 16, 16)))
        check(duplicate, lambda xml: _visual(xml))
        bad_crop = dict(_CROPS, RedHeartFull=(0, 0, 0, 16))
        check(_xml(bad_crop), lambda xml: _visual(xml))
        interpolated = _xml(layer=_frame((0, 0, 16, 16), interpolated=True))
        check(interpolated, lambda xml: _visual(xml))
        rotated = _xml(layer=_frame((0, 0, 16, 16), rotation=90))
        check(rotated, lambda xml: _visual(xml))
        shifted = _xml(root=_frame((0, 0, 16, 16), position=1))
        check(shifted, lambda xml: _visual(xml))
        # Exceeding the 112x64 source texture is rejected even with a 16x16 box.
        out_of_bounds = dict(_CROPS, RedHeartFull=(100, 0, 116, 16))
        check(_xml(out_of_bounds), lambda xml: _visual(xml))

    def test_upload_collision_is_represented_not_promoted(self):
        visual = _visual(
            self.xml,
            upload_collisions={f"{_UPLOAD[0]}x{_UPLOAD[1]}:{_KEY[2]}":
                               [_SHEET, "gfx/ui/other.png"]},
        )
        index = hearts.heart_index(self.game, visual)
        self.assertEqual(index["uploads"][_KEY],
                         sorted([_SHEET, "gfx/ui/other.png"]))


class _InspectHeartsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = self.enterContext(TemporaryDirectory())
        self.game = Path(self.tmp)
        folder = self.game / "resources-dlc3/gfx/ui"
        folder.mkdir(parents=True)
        xml = _xml()
        (folder / "ui_hearts.anm2").write_text(xml, encoding="utf-8")
        self.index = hearts.heart_index(self.game, _visual(xml))
        self.uploads = {_KEY: [_SHEET]}
        self.enterContext(mock.patch.object(
            hud_atlas, "SPRITE_SHADER", _TRUSTED_SHADERS))

    def inspect(self, trace, *, draws=None, uploads=None, index=_CROPS):
        if draws is None:
            draws = draw_groups(trace)
        if index is _CROPS:
            index = self.index
        result = hearts.inspect_hearts(
            index, trace, draws,
            self.uploads if uploads is None else uploads)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        self.assertIn(result["status"], ("candidate", "unresolved"))
        self.assertTrue(isinstance(result["reason"], str) and result["reason"])
        return result

    def test_valid_quads_report_triangles_animations_and_pixel_boxes(self):
        quads = _flat(
            _quad_vertices((0, 0, 16, 16), 60, 16),
            _quad_vertices((16, 16, 32, 32), 72, 26),
        )
        trace = _trace((1113, 17, quads))
        result = self.inspect(trace)
        self.assertEqual(result["status"], "candidate")
        self.assertEqual(result["tiles"], [
            {"draw": 0, "first": 0, "animations": ["RedHeartFull"],
             "box_px": [120, 32, 152, 64]},
            {"draw": 0, "first": 2, "animations": ["BlueHeartHalf"],
             "box_px": [144, 52, 176, 84]},
        ])

    def test_curse_heart_and_boundary_region_are_handled(self):
        # 32x32 CurseHeart centered at the first health slot anchor.
        curse = _quad_vertices((0, 32, 32, 64), 52, 8)
        result = self.inspect(_trace((4, 17, curse)))
        self.assertEqual(result["status"], "candidate")
        self.assertEqual(result["tiles"][0]["box_px"], [104, 16, 168, 80])
        # An off-grid but still in-region 32x32 box is accepted by the crop region.
        edge = _quad_vertices((0, 0, 16, 16), 56, 12)
        result = self.inspect(_trace((4, 17, edge)))
        self.assertEqual(result["tiles"][0]["box_px"], [112, 24, 144, 56])

    def test_other_draws_are_ignored_and_draw_indices_preserved(self):
        other = _quad_vertices((0, 0, 16, 16), 60, 16)
        heart = _quad_vertices((0, 0, 16, 16), 60, 16)
        trace = _trace((1, 18, other), (2, 17, heart))
        result = self.inspect(trace)
        self.assertEqual(result["status"], "candidate")
        self.assertEqual([(t["draw"], t["first"]) for t in result["tiles"]],
                         [(1, 0)])
        empty = self.inspect(_trace((1, 18, other)))
        self.assertEqual((empty["status"], empty["reason"]),
                         ("unresolved", "no_heart_draws"))

    def test_upload_aliases_are_exact_and_ambiguous_are_rejected(self):
        trace = _trace((1, 17, _quad_vertices((0, 0, 16, 16), 60, 16)))
        normalized = self.inspect(
            trace, uploads={_KEY: ["GFX\\UI\\UI_HEARTS.PNG"]})
        self.assertEqual(normalized["status"], "candidate")
        cases = [
            ({"status": "unresolved", "reason": "unknown_upload", "tiles": []},
             {}),
            ({"status": "unresolved", "reason": "invalid_upload", "tiles": []},
             {_KEY: []}),
            ({"status": "unresolved", "reason": "ambiguous_upload", "tiles": []},
             {_KEY: [_SHEET, "gfx/ui/other.png"]}),
            ({"status": "unresolved", "reason": "upload_mismatch", "tiles": []},
             {_KEY: ["gfx/ui/other.png"]}),
        ]
        for expected, uploads in cases:
            with self.subTest(uploads=uploads):
                self.assertEqual(self.inspect(trace, uploads=uploads), expected)
        # A different sampler upload claimed to alias the heart sheet is rejected.
        other_trace = _trace((1, 18, _quad_vertices((0, 0, 16, 16), 60, 16)))
        mismatch = self.inspect(
            other_trace, uploads={_KEY: [_SHEET], _OTHER_KEY: [_SHEET]})
        self.assertEqual(mismatch["reason"], "upload_mismatch")
        # Index alias collisions are also unresolved even if caller maps uniquely.
        collided = deepcopy(self.index)
        collided["uploads"][_KEY] = [_SHEET, "gfx/ui/other.png"]
        self.assertEqual(self.inspect(trace, index=collided)["reason"],
                         "ambiguous_upload")

    def test_projection_viewport_program_and_layout_rejections(self):
        trace = _trace((1, 17, _quad_vertices((0, 0, 16, 16), 60, 16)))
        bad_matrix = list(_PROJECTION)
        bad_matrix[0] = 2 / 480
        result = self.inspect(_trace(
            (1, 17, _quad_vertices((0, 0, 16, 16), 60, 16)),
            transform=tuple(bad_matrix)))
        self.assertEqual(result["reason"], "unsupported_projection")
        bad_view = self.inspect(_trace(
            (1, 17, _quad_vertices((0, 0, 16, 16), 60, 16)),
            viewport=(800, 480)))
        self.assertEqual(bad_view["reason"], "unsupported_viewport")
        bad_program = self.inspect(_trace(
            (1, 17, _quad_vertices((0, 0, 16, 16), 60, 16)),
            attrs=[(0, b"Position")]))
        self.assertEqual(bad_program["reason"], "unsupported_program")
        duplicate = self.inspect(_trace(
            (1, 17, _quad_vertices((0, 0, 16, 16), 60, 16)),
            duplicate_uniform=True))
        self.assertEqual(duplicate["reason"], "duplicate_uniform")
        outside = self.inspect(_trace(
            (1, 17, _quad_vertices((0, 0, 16, 16), 200, 60))))
        self.assertEqual(outside["reason"], "outside_health_layout")
        noninteger = self.inspect(_trace(
            (1, 17, _quad_vertices((0, 0, 16, 16), 60.25, 16))))
        self.assertEqual(noninteger["reason"], "invalid_projection")
        scaled = self.inspect(_trace(
            (1, 17, _quad_vertices((0, 0, 16, 16), 60, 16, width=20))))
        self.assertEqual(scaled["reason"], "invalid_projection")
        # Sanity check the unmodified synthetic trace is still a candidate.
        self.assertEqual(self.inspect(trace)["status"], "candidate")

    def test_shader_content_and_order_must_match_trusted_sprite_pair(self):
        valid = _quad_vertices((0, 0, 16, 16), 60, 16)
        for stages in (
                ((0x8B31, b"other"), (0x8B30, b"fs")),
                ((0x8B31, b"fs"), (0x8B30, b"vs")),
                ((0x8B30, b"vs"), (0x8B31, b"fs"))):
            with self.subTest(stages=[(stage, raw) for stage, raw in stages]):
                result = self.inspect(_trace(
                    (1, 17, valid), stages=stages))
                self.assertEqual(result["reason"], "unsupported_program")
        with mock.patch.object(hud_atlas, "SPRITE_SHADER", materials.SPRITE_SHADER):
            default_pair = self.inspect(_trace((1, 17, valid)))
        self.assertEqual(default_pair["reason"], "unsupported_program")

    def test_unknown_crop_invalid_quad_and_mixed_draw(self):
        valid = _quad_vertices((0, 0, 16, 16), 60, 16)
        unknown = _quad_vertices((112, 0, 128, 16), 72, 16)
        result = self.inspect(_trace((1, 17, unknown)))
        self.assertEqual(result["reason"], "unknown_crop")
        bad_uv = _quad_vertices(
            (0, 0, 16, 16), 60, 16,
            uv_override=[(0.0001, 0)] * 6)
        self.assertEqual(self.inspect(_trace((1, 17, bad_uv)))["reason"],
                         "invalid_quad")
        mixed = self.inspect(_trace((1, 17, _flat(valid, unknown))))
        self.assertEqual(mixed["reason"], "mixed_draw")
        mixed_layout = self.inspect(_trace((1, 17, _flat(
            valid, _quad_vertices((0, 0, 16, 16), 200, 60)))))
        self.assertEqual(mixed_layout["reason"], "mixed_draw")
        extra_sampler = self.inspect(_trace(
            (1, 17, valid), extra_sampler=True))
        self.assertEqual(extra_sampler["reason"], "mixed_draw")
        odd = self.inspect(_trace((1, 17, valid[:3])))
        self.assertEqual(odd["reason"], "invalid_vertex_layout")

    def test_inventory_index_and_input_failures_are_unresolved(self):
        trace = _trace((1, 17, _quad_vertices((0, 0, 16, 16), 60, 16)))
        draws = draw_groups(trace)
        self.assertEqual(self.inspect(trace, draws=draws[:0])["reason"],
                         "draw_inventory_mismatch")
        tampered = [dict(draws[0], triangles=1)]
        self.assertEqual(self.inspect(trace, draws=tampered)["reason"],
                         "draw_inventory_mismatch")
        tampered = [dict(draws[0], id="draw-9")]
        self.assertEqual(self.inspect(trace, draws=tampered)["reason"],
                         "draw_inventory_mismatch")
        matched = self.inspect(trace)
        self.assertEqual(matched["status"], "candidate")
        for index in (None, {}, {**self.index, "format": "other"},
                      {**self.index, "crops": {}},
                      {**self.index, "uploads": {}},
                      {**self.index, "sheet": "../ui_hearts.png"}):
            with self.subTest(index=index):
                self.assertEqual(self.inspect(trace, index=index)["reason"],
                                 "invalid_index")
        self.assertEqual(self.inspect(b"IVG1", draws=[])["reason"], "invalid_trace")
        self.assertEqual(hearts.inspect_hearts(self.index, bytearray(trace),
                                               draws, self.uploads)["reason"],
                         "invalid_input")
        self.assertEqual(hearts.inspect_hearts(self.index, trace, "bad",
                                               self.uploads)["reason"],
                         "invalid_input")
        self.assertEqual(hearts.inspect_hearts(self.index, trace, draws, [])["reason"],
                         "invalid_input")

    def test_synthetic_records_can_be_injected_for_fake_digest_cases(self):
        with mock.patch.object(hearts, "records",
                               return_value=iter([("draw", (1, 3, {}))])):
            result = hearts.inspect_hearts(
                self.index, b"x", [{}], self.uploads)
        self.assertEqual(result, {"status": "unresolved",
                                  "reason": "invalid_draw_inventory",
                                  "tiles": []})


_REAL_VISUAL = Path(os.environ.get("IV_TEST_VISUAL", ""))
_REAL_GAME = Path(os.environ.get("IV_TEST_GAME", "."))


@unittest.skipUnless(bool(os.environ.get("IV_TEST_GAME"))
                     and _REAL_VISUAL.is_file() and _REAL_GAME.is_dir(),
                     "set IV_TEST_GAME (and IV_TEST_VISUAL) for the local game extract")
class _RealInventorySmokeTests(unittest.TestCase):
    def test_verified_real_atlas(self):
        visual = json.loads(_REAL_VISUAL.read_text(encoding="utf-8"))
        index = hearts.heart_index(_REAL_GAME, visual)
        self.assertEqual(len(index["animations"]), 24)
        self.assertEqual(len(index["crops"]), 24)
