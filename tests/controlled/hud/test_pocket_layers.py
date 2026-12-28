"""Synthetic ANM2 and IVG1 tests for card/pill pocket atlas inspection."""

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
from isaacvision.controlled.hud.layers import pocket_layers
from isaacvision.controlled.io import digest
from isaacvision.controlled.replay import materials

_SOURCE_SPILLS = "gfx/ui/ui_cardspills.anm2"
_SOURCE_FRONTS = "gfx/ui/ui_cardfronts.anm2"
_SHEET_SPILLS = "gfx/ui/ui_cardspills.png"
_SHEET_FRONTS = "gfx/ui/ui_cardfronts.png"
_ITEM = "gfx/005.071_pill test.anm2"
_CROPS_FRONTS = {
    "00_Front": (0, 0, 16, 24),
    "01_Alt": (16, 0, 32, 24),
}
_CROPS_SPILLS = {
    "HUD": (0, 0, 32, 32),
    "HUDSmall": (0, 32, 16, 48),
}
_FRONTS_UPLOAD = (32, 32)
_SPILLS_UPLOAD = (64, 64)
_PIXELS_FRONTS = bytes((1, 2, 3, 255)) * (_FRONTS_UPLOAD[0] * _FRONTS_UPLOAD[1])
_PIXELS_SPILLS = bytes((4, 5, 6, 255)) * (_SPILLS_UPLOAD[0] * _SPILLS_UPLOAD[1])
_OTHER_PIXELS = bytes((7, 8, 9, 255)) * (_SPILLS_UPLOAD[0] * _SPILLS_UPLOAD[1])
_KEY_FRONTS = (*_FRONTS_UPLOAD, digest(_PIXELS_FRONTS))
_KEY_SPILLS = (*_SPILLS_UPLOAD, digest(_PIXELS_SPILLS))
_KEY_OTHER = (*_SPILLS_UPLOAD, digest(_OTHER_PIXELS))
_PROJECTION = (
    2 / 427, 0, 0, 0,
    0, 2 / 240, 0, 0,
    0, 0, -0.001, 0,
    -1, -1, 0, 1,
)
_ATTRS = [(0, b"Position"), (1, b"TexCoord")]
_DEFAULT = object()
_TRUSTED_SHADERS = (digest(b"vs"), digest(b"fs"))


def _words(*values):
    return struct.pack(f"<{len(values)}I", *values)


def _symbol(name):
    return _words(len(name)) + name


def _root_frame():
    return (
        '<Frame XPosition="0" YPosition="0" XScale="100" YScale="100" '
        'Delay="1" Visible="true" Interpolated="false"/>'
    )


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


def _static_animation(name, crop, *, frame_num=1, layer=None, sheet_anim=None):
    root = _root_frame()
    layer_xml = layer if layer is not None else _frame(crop)
    tracks = (
        f'<LayerAnimation LayerId="0" Visible="true">{layer_xml}</LayerAnimation>'
        if sheet_anim is None else sheet_anim
    )
    return (
        f'<Animation Name="{name}" FrameNum="{frame_num}">'
        f'<RootAnimation>{root}</RootAnimation>'
        f'<LayerAnimations>{tracks}</LayerAnimations></Animation>'
    )


def _fronts_xml(animations=None):
    animations = dict(_CROPS_FRONTS if animations is None else animations)
    nodes = "".join(_static_animation(name, crop) for name, crop in animations.items())
    return (
        '<AnimatedActor><Content>'
        '<Spritesheets><Spritesheet Path="ui_CardFronts.png" Id="0"/></Spritesheets>'
        '<Layers><Layer Name="Main" Id="0" SpritesheetId="0"/></Layers>'
        f'</Content><Animations>{nodes}</Animations></AnimatedActor>'
    )


def _spills_xml(frames=None, *, extra=""):
    frames = list([
        _frame((0, 0, 16, 24), visible=False),
        _frame((0, 0, 16, 24), visible=True),
        _frame((16, 0, 32, 24), visible=True),
    ] if frames is None else frames)
    track = "".join(frames)
    return (
        '<AnimatedActor><Content>'
        '<Spritesheets><Spritesheet Path="ui_CardFronts.png" Id="0"/></Spritesheets>'
        '<Layers><Layer Name="CardFronts" Id="0" SpritesheetId="0"/></Layers>'
        '</Content><Animations>'
        f'<Animation Name="CardFronts" FrameNum="{len(frames)}">'
        f'<RootAnimation>{_root_frame()}</RootAnimation>'
        f'<LayerAnimations><LayerAnimation LayerId="0" Visible="true">'
        f'{track}</LayerAnimation></LayerAnimations></Animation>'
        f'{extra}</Animations></AnimatedActor>'
    )


def _item_xml(*, hud=None, small=None, extra=""):
    hud = _CROPS_SPILLS["HUD"] if hud is None else hud
    small = _CROPS_SPILLS["HUDSmall"] if small is None else small
    nodes = (
        _static_animation("HUD", hud)
        + _static_animation("HUDSmall", small)
    )
    return (
        '<AnimatedActor><Content>'
        '<Spritesheets><Spritesheet Path="ui/ui_cardspills.png" Id="0"/></Spritesheets>'
        '<Layers><Layer Name="ui" Id="0" SpritesheetId="0"/></Layers>'
        f'</Content><Animations>{nodes}{extra}</Animations></AnimatedActor>'
    )


def _texture_meta(*, sheet, upload, source_size, pixels):
    return {
        "path": f"resources-dlc3/{sheet}",
        "sha256": "c" * 64,
        "size": list(source_size),
        "rgba_sha256": "d" * 64,
        "upload_size": list(upload),
        "upload_sha256": digest(pixels),
    }


def _visual(xmls, *, textures=None, upload_collisions=None):
    animations = {}
    for source, (xml, phases, sheets) in xmls.items():
        animations[source] = {
            "sha256": digest(xml.encode("utf-8")),
            "textures": sheets,
            "phases": phases,
        }
    default_textures = {
        _SHEET_SPILLS: _texture_meta(
            sheet=_SHEET_SPILLS, upload=_SPILLS_UPLOAD,
            source_size=(64, 64), pixels=_PIXELS_SPILLS),
        _SHEET_FRONTS: _texture_meta(
            sheet=_SHEET_FRONTS, upload=_FRONTS_UPLOAD,
            source_size=(32, 24), pixels=_PIXELS_FRONTS),
    }
    return {
        "format": "iv-visual-candidates/1",
        "actors": [],
        "icons": [],
        "animations": animations,
        "textures": default_textures if textures is None else textures,
        "missing": [],
        "invalid": [],
        "collisions": {},
        "upload_collisions": upload_collisions or {},
        "icon_collisions": {},
        "certified": False,
    }


def _default_xmls():
    return {
        _SOURCE_SPILLS: (
            _spills_xml(),
            [["CardFronts", 3]],
            [_SHEET_FRONTS],
        ),
        _SOURCE_FRONTS: (
            _fronts_xml(),
            [[name, 1] for name in _CROPS_FRONTS],
            [_SHEET_FRONTS],
        ),
        _ITEM: (
            _item_xml(),
            [["HUD", 1], ["HUDSmall", 1]],
            [_SHEET_SPILLS],
        ),
    }


def _quad_vertices(crop, x, y, *, width=None, height=None, z=-1.0,
                   uv_override=None, uv_size=(_SPILLS_UPLOAD[0], _SPILLS_UPLOAD[1])):
    left, top, right, bottom = crop
    if width is None:
        width = right - left
    if height is None:
        height = bottom - top
    x0, y0 = x, y
    x1, y1 = x + width, y + height
    uv = uv_override or [
        (left / uv_size[0], top / uv_size[1]),
        (left / uv_size[0], bottom / uv_size[1]),
        (right / uv_size[0], top / uv_size[1]),
        (right / uv_size[0], top / uv_size[1]),
        (left / uv_size[0], bottom / uv_size[1]),
        (right / uv_size[0], bottom / uv_size[1]),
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
    for uid, pixels, size in (
            (17, _PIXELS_FRONTS, _FRONTS_UPLOAD),
            (18, _PIXELS_SPILLS, _SPILLS_UPLOAD),
            (19, _OTHER_PIXELS, _SPILLS_UPLOAD)):
        trace.extend(_words(ord("T"), uid, *size, 0x8058, 0, 0, 0, 0, 1))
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


class _PocketIndexTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        self.game = Path(tmp)
        ui = self.game / "resources-dlc3/gfx/ui"
        item = self.game / "resources-dlc3/gfx"
        ui.mkdir(parents=True)
        (ui / "ui_cardspills.anm2").write_text(
            _default_xmls()[_SOURCE_SPILLS][0], encoding="utf-8")
        (ui / "ui_cardfronts.anm2").write_text(
            _default_xmls()[_SOURCE_FRONTS][0], encoding="utf-8")
        (item / "005.071_pill test.anm2").write_text(
            _default_xmls()[_ITEM][0], encoding="utf-8")
        self.visual = _visual(_default_xmls())

    def test_index_is_deterministic_verified_and_has_exact_uploads(self):
        before = deepcopy(self.visual)
        index = pocket_layers.pocket_index(self.game, self.visual)
        self.assertEqual(self.visual, before)
        self.assertEqual(index, pocket_layers.pocket_index(self.game, self.visual))
        self.assertEqual(index["format"], "iv-pocket-index/1")
        self.assertEqual(json.loads(json.dumps(index, allow_nan=False)), index)
        self.assertEqual(set(index["sources"]), {_SOURCE_SPILLS, _SOURCE_FRONTS, _ITEM})
        self.assertEqual(set(index["sheets"]), {_SHEET_SPILLS, _SHEET_FRONTS})
        spills = index["sheets"][_SHEET_SPILLS]
        fronts = index["sheets"][_SHEET_FRONTS]
        self.assertEqual(spills["upload_key"], list(_KEY_SPILLS))
        self.assertEqual(spills["upload_aliases"], [_SHEET_SPILLS])
        self.assertEqual(fronts["upload_key"], list(_KEY_FRONTS))
        self.assertEqual(fronts["upload_aliases"], [_SHEET_FRONTS])
        self.assertEqual(spills["crops"]["0,0,32,32"]["animations"], ["HUD"])
        self.assertEqual(spills["crops"]["0,32,16,48"]["animations"], ["HUDSmall"])
        self.assertEqual(spills["crops"]["0,0,32,32"]["slots"], ["pocket_slot_0"])
        self.assertEqual(spills["crops"]["0,32,16,48"]["slots"],
                         ["pocket_slot_1", "pocket_slot_2", "pocket_slot_3"])
        self.assertEqual(fronts["crops"]["0,0,16,24"]["animations"],
                         ["00_Front", "CardFronts"])
        self.assertIn(f"{_ITEM}#HUDSmall", index["animations"])

    def test_resource_tree_fallback_and_normalized_keys(self):
        (self.game / "resources-dlc3/gfx/ui/ui_cardfronts.anm2").unlink()
        (self.game / "resources-dlc3/gfx/005.071_pill test.anm2").unlink()
        legacy_ui = self.game / "resources/gfx/ui"
        legacy_item = self.game / "resources/gfx"
        legacy_ui.mkdir(parents=True)
        legacy_item.mkdir(parents=True, exist_ok=True)
        (legacy_ui / "ui_cardfronts.anm2").write_text(
            _default_xmls()[_SOURCE_FRONTS][0], encoding="utf-8")
        (legacy_item / "005.071_pill test.anm2").write_text(
            _default_xmls()[_ITEM][0], encoding="utf-8")
        visual = deepcopy(self.visual)
        animations = visual["animations"]
        animations["GFX\\UI\\UI_CARDFRONTS.ANM2"] = animations.pop(_SOURCE_FRONTS)
        animations["GFX\\005.071_PILL TEST.ANM2"] = animations.pop(_ITEM)
        visual["textures"] = {
            "GFX\\UI\\UI_CARDSPILLS.PNG": visual["textures"][_SHEET_SPILLS],
            "GFX\\UI\\UI_CARDFRONTS.PNG": visual["textures"][_SHEET_FRONTS],
        }
        index = pocket_layers.pocket_index(self.game, visual)
        self.assertEqual(set(index["sheets"]), {_SHEET_SPILLS, _SHEET_FRONTS})
        self.assertIn(f"{_ITEM}#HUD", index["animations"])

    def test_invalid_sources_and_manifests_raise(self):
        with self.assertRaises(ValueError):
            pocket_layers.pocket_index(str(self.game), self.visual)
        with self.assertRaises(ValueError):
            pocket_layers.pocket_index(self.game, {})
        bad = deepcopy(self.visual)
        bad["textures"].pop(_SHEET_SPILLS)
        with self.assertRaises(ValueError):
            pocket_layers.pocket_index(self.game, bad)
        bad = deepcopy(self.visual)
        bad["textures"][_SHEET_SPILLS]["upload_size"] = [0, 64]
        with self.assertRaises(ValueError):
            pocket_layers.pocket_index(self.game, bad)
        bad = deepcopy(self.visual)
        bad["animations"][_ITEM]["phases"].pop()
        with self.assertRaises(ValueError):
            pocket_layers.pocket_index(self.game, bad)
        bad = deepcopy(self.visual)
        bad["animations"][_SOURCE_SPILLS]["textures"] = ["gfx/ui/other.png"]
        with self.assertRaises(ValueError):
            pocket_layers.pocket_index(self.game, bad)
        path = self.game / "resources-dlc3" / _ITEM
        path.write_text(_default_xmls()[_ITEM][0] + " ", encoding="utf-8")
        with self.assertRaises(ValueError):
            pocket_layers.pocket_index(self.game, self.visual)
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            pocket_layers.pocket_index(self.game, self.visual)

    def test_animation_structure_is_enforced(self):
        path = self.game / "resources-dlc3" / _ITEM

        def check(xml):
            path.write_text(xml, encoding="utf-8")
            visual = _visual(_default_xmls())
            visual["animations"][_ITEM]["sha256"] = digest(xml.encode("utf-8"))
            with self.assertRaises(ValueError):
                pocket_layers.pocket_index(self.game, visual)

        check(_item_xml(hud=(64, 0, 96, 32)))
        check(_item_xml(extra=_static_animation("HUD", (0, 0, 32, 32))))
        check('<AnimatedActor><Content></Content><Animations/></AnimatedActor>')
        # A malformed CardFronts layer or interpolation is rejected.
        spills_path = self.game / "resources-dlc3" / _SOURCE_SPILLS
        bad_spills = _spills_xml(frames=[_frame((0, 0, 16, 24), interpolated=True)])
        spills_path.write_text(bad_spills, encoding="utf-8")
        visual = _visual(_default_xmls())
        visual["animations"][_SOURCE_SPILLS]["sha256"] = digest(bad_spills.encode("utf-8"))
        with self.assertRaises(ValueError):
            pocket_layers.pocket_index(self.game, visual)

    def test_upload_collision_is_represented_not_promoted(self):
        visual = _visual(
            _default_xmls(),
            upload_collisions={
                f"{_SPILLS_UPLOAD[0]}x{_SPILLS_UPLOAD[1]}:{_KEY_SPILLS[2]}": [
                    _SHEET_SPILLS, "gfx/ui/other.png",
                ],
            },
        )
        index = pocket_layers.pocket_index(self.game, visual)
        self.assertEqual(index["sheets"][_SHEET_SPILLS]["upload_aliases"],
                         sorted([_SHEET_SPILLS, "gfx/ui/other.png"]))


class _InspectPocketTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        self.game = Path(tmp)
        ui = self.game / "resources-dlc3/gfx/ui"
        item = self.game / "resources-dlc3/gfx"
        ui.mkdir(parents=True)
        (ui / "ui_cardspills.anm2").write_text(
            _default_xmls()[_SOURCE_SPILLS][0], encoding="utf-8")
        (ui / "ui_cardfronts.anm2").write_text(
            _default_xmls()[_SOURCE_FRONTS][0], encoding="utf-8")
        (item / "005.071_pill test.anm2").write_text(
            _default_xmls()[_ITEM][0], encoding="utf-8")
        self.index = pocket_layers.pocket_index(self.game, _visual(_default_xmls()))
        self.uploads = {
            _KEY_SPILLS: [_SHEET_SPILLS],
            _KEY_FRONTS: [_SHEET_FRONTS],
        }
        self.enterContext(mock.patch.object(
            hud_atlas, "SPRITE_SHADER", _TRUSTED_SHADERS))

    def inspect(self, trace, *, draws=None, uploads=None, index=_DEFAULT):
        if draws is None:
            draws = draw_groups(trace)
        if uploads is None:
            uploads = self.uploads
        if index is _DEFAULT:
            index = self.index
        result = pocket_layers.inspect_pocket(index, trace, draws, uploads)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        self.assertIn(result["status"], ("candidate", "unresolved"))
        self.assertTrue(isinstance(result["reason"], str) and result["reason"])
        return result

    def test_valid_front_and_back_quads_report_triangles_and_slots(self):
        hud = _quad_vertices((0, 0, 32, 32), 383, 206, uv_size=_SPILLS_UPLOAD)
        small = _quad_vertices((0, 32, 16, 48), 395, 198, uv_size=_SPILLS_UPLOAD)
        trace = _trace((1113, 18, _flat(hud, small)))
        result = self.inspect(trace)
        self.assertEqual(result["status"], "candidate")
        self.assertEqual(result["tiles"], [
            {
                "draw": 0, "first": 0, "slot": "pocket_slot_0",
                "sheet": _SHEET_SPILLS, "crop": [0, 0, 32, 32],
                "animations": ["HUD"], "sources": [_ITEM],
                "box_px": [766, 412, 830, 476],
            },
            {
                "draw": 0, "first": 2, "slot": "pocket_slot_1",
                "sheet": _SHEET_SPILLS, "crop": [0, 32, 16, 48],
                "animations": ["HUDSmall"], "sources": [_ITEM],
                "box_px": [790, 396, 822, 428],
            },
        ])

    def test_front_cardfront_quad_uses_measured_box(self):
        front = _quad_vertices((0, 0, 16, 24), 388, 210, uv_size=_FRONTS_UPLOAD)
        result = self.inspect(_trace((1113, 17, front)))
        self.assertEqual(result["status"], "candidate")
        self.assertEqual(result["tiles"], [{
            "draw": 0, "first": 0, "slot": "pocket_slot_0",
            "sheet": _SHEET_FRONTS, "crop": [0, 0, 16, 24],
            "animations": ["00_Front", "CardFronts"],
            "sources": [_SOURCE_FRONTS, _SOURCE_SPILLS],
            "box_px": [776, 420, 808, 468],
        }])

    def test_back_slots_use_exact_measured_boxes(self):
        small = _quad_vertices((0, 32, 16, 48), 395, 188, uv_size=_SPILLS_UPLOAD)
        small3 = _quad_vertices((0, 32, 16, 48), 395, 178, uv_size=_SPILLS_UPLOAD)
        trace = _trace((1113, 18, _flat(small, small3)))
        result = self.inspect(trace)
        self.assertEqual(result["status"], "candidate")
        self.assertEqual([(tile["slot"], tile["box_px"]) for tile in result["tiles"]], [
            ("pocket_slot_2", [790, 376, 822, 408]),
            ("pocket_slot_3", [790, 356, 822, 388]),
        ])

    def test_other_draws_are_ignored_and_draw_indices_preserved(self):
        small = _quad_vertices((0, 32, 16, 48), 395, 198, uv_size=_SPILLS_UPLOAD)
        trace = _trace((1, 19, _quad_vertices((0, 0, 16, 16), 395, 198, uv_size=_SPILLS_UPLOAD)),
                       (2, 18, small))
        result = self.inspect(trace)
        self.assertEqual(result["status"], "candidate")
        self.assertEqual([(tile["draw"], tile["first"]) for tile in result["tiles"]],
                         [(1, 0)])
        empty = self.inspect(_trace((1, 19, _quad_vertices((0, 0, 16, 16), 395, 198,
                                                           uv_size=_SPILLS_UPLOAD))))
        self.assertEqual((empty["status"], empty["reason"]),
                         ("unresolved", "no_pocket_draws"))

    def test_upload_aliases_are_exact_and_ambiguous_are_rejected(self):
        small = _quad_vertices((0, 32, 16, 48), 395, 198, uv_size=_SPILLS_UPLOAD)
        trace = _trace((1, 18, small))
        normalized = self.inspect(trace, uploads={
            _KEY_SPILLS: ["GFX\\UI\\UI_CARDSPILLS.PNG"],
            _KEY_FRONTS: [_SHEET_FRONTS],
        })
        self.assertEqual(normalized["status"], "candidate")
        cases = [
            ({"status": "unresolved", "reason": "unknown_upload", "tiles": []},
             {_KEY_FRONTS: [_SHEET_FRONTS]}),
            ({"status": "unresolved", "reason": "invalid_upload", "tiles": []},
             {_KEY_SPILLS: [], _KEY_FRONTS: [_SHEET_FRONTS]}),
            ({"status": "unresolved", "reason": "ambiguous_upload", "tiles": []},
             {_KEY_SPILLS: [_SHEET_SPILLS, "gfx/ui/other.png"],
              _KEY_FRONTS: [_SHEET_FRONTS]}),
            ({"status": "unresolved", "reason": "upload_mismatch", "tiles": []},
             {_KEY_SPILLS: ["gfx/ui/other.png"], _KEY_FRONTS: [_SHEET_FRONTS]}),
        ]
        for expected, uploads in cases:
            with self.subTest(uploads=uploads):
                self.assertEqual(self.inspect(trace, uploads=uploads), expected)
        # Another upload key that claims the spill sheet is rejected.
        other = self.inspect(
            _trace((1, 19, small)),
            uploads={**self.uploads, _KEY_OTHER: [_SHEET_SPILLS]})
        self.assertEqual(other["reason"], "upload_mismatch")
        collided = deepcopy(self.index)
        collided["sheets"][_SHEET_SPILLS]["upload_aliases"].append("gfx/ui/other.png")
        self.assertEqual(self.inspect(trace, index=collided)["reason"],
                         "ambiguous_upload")

    def test_projection_viewport_program_and_slot_rejections(self):
        small = _quad_vertices((0, 32, 16, 48), 395, 198, uv_size=_SPILLS_UPLOAD)
        trace = _trace((1, 18, small))
        bad_matrix = list(_PROJECTION)
        bad_matrix[0] = 2 / 480
        self.assertEqual(self.inspect(_trace((1, 18, small), transform=tuple(bad_matrix)))["reason"],
                         "unsupported_projection")
        self.assertEqual(self.inspect(_trace((1, 18, small), viewport=(800, 480)))["reason"],
                         "unsupported_viewport")
        self.assertEqual(self.inspect(_trace((1, 18, small), attrs=[(0, b"Position")]))["reason"],
                         "unsupported_program")
        self.assertEqual(self.inspect(_trace((1, 18, small), duplicate_uniform=True))["reason"],
                         "duplicate_uniform")
        outside = self.inspect(_trace((1, 18, _quad_vertices((0, 32, 16, 48), 100, 100,
                                                            uv_size=_SPILLS_UPLOAD))))
        self.assertEqual(outside["reason"], "outside_pocket_layout")
        wrong_index = deepcopy(self.index)
        wrong_index["sheets"][_SHEET_SPILLS]["crops"]["0,32,16,48"]["slots"] = [
            "pocket_slot_0"]
        wrong_slot = self.inspect(_trace((1, 18, small)), index=wrong_index)
        self.assertEqual(wrong_slot["reason"], "unsupported_slot")
        noninteger = self.inspect(_trace((1, 18, _quad_vertices((0, 32, 16, 48), 395.25, 198,
                                                                 uv_size=_SPILLS_UPLOAD))))
        self.assertEqual(noninteger["reason"], "invalid_projection")
        scaled = self.inspect(_trace((1, 18, _quad_vertices((0, 32, 16, 48), 395, 198, width=20,
                                                            uv_size=_SPILLS_UPLOAD))))
        self.assertEqual(scaled["reason"], "invalid_projection")
        self.assertEqual(self.inspect(trace)["status"], "candidate")

    def test_abnormal_shifts_are_rejected_without_nearest_guessing(self):
        cases = [
            ((0, 0, 16, 24), 388, 211, _FRONTS_UPLOAD, 17),
            ((0, 0, 32, 32), 384, 206, _SPILLS_UPLOAD, 18),
            ((0, 32, 16, 48), 395, 199, _SPILLS_UPLOAD, 18),
            ((0, 32, 16, 48), 396, 198, _SPILLS_UPLOAD, 18),
        ]
        for crop, x, y, size, texture in cases:
            with self.subTest(crop=crop, x=x, y=y):
                trace = _trace((1, texture, _quad_vertices(
                    crop, x, y, uv_size=size)))
                self.assertEqual(self.inspect(trace)["reason"],
                                 "outside_pocket_layout")
        # A one-step shift into the overlapping configured boxes is not guessed.
        small = _quad_vertices((0, 32, 16, 48), 395, 199, uv_size=_SPILLS_UPLOAD)
        self.assertEqual(self.inspect(_trace((1, 18, small)))["status"],
                         "unresolved")

    def test_shader_content_and_order_must_match_trusted_sprite_pair(self):
        small = _quad_vertices((0, 32, 16, 48), 395, 198, uv_size=_SPILLS_UPLOAD)
        for stages in (
                ((0x8B31, b"other"), (0x8B30, b"fs")),
                ((0x8B31, b"fs"), (0x8B30, b"vs")),
                ((0x8B30, b"vs"), (0x8B31, b"fs"))):
            with self.subTest(stages=[(stage, raw) for stage, raw in stages]):
                result = self.inspect(_trace(
                    (1, 18, small), stages=stages))
                self.assertEqual(result["reason"], "unsupported_program")
        with mock.patch.object(hud_atlas, "SPRITE_SHADER", materials.SPRITE_SHADER):
            default_pair = self.inspect(_trace((1, 18, small)))
        self.assertEqual(default_pair["reason"], "unsupported_program")

    def test_duplicate_positions_and_extra_slot_layers_are_ambiguous(self):
        small = _quad_vertices((0, 32, 16, 48), 395, 198, uv_size=_SPILLS_UPLOAD)
        duplicate = self.inspect(_trace((1, 18, _flat(small, small))))
        self.assertEqual(duplicate["status"], "unresolved")
        self.assertEqual(duplicate["reason"], "ambiguous_pocket_occupancy")
        self.assertEqual(len(duplicate["tiles"]), 2)
        self.assertEqual([tile["slot"] for tile in duplicate["tiles"]],
                         ["pocket_slot_1", "pocket_slot_1"])
        hud = _quad_vertices((0, 0, 32, 32), 383, 206, uv_size=_SPILLS_UPLOAD)
        front = _quad_vertices((0, 0, 16, 24), 388, 210, uv_size=_FRONTS_UPLOAD)
        extra = self.inspect(_trace((1, 18, hud), (1, 17, front)))
        self.assertEqual(extra["status"], "unresolved")
        self.assertEqual(extra["reason"], "ambiguous_pocket_occupancy")
        self.assertEqual([tile["slot"] for tile in extra["tiles"]],
                         ["pocket_slot_0", "pocket_slot_0"])
        self.assertEqual([tile["box_px"] for tile in extra["tiles"]],
                         [[766, 412, 830, 476], [776, 420, 808, 468]])

    def test_unknown_crop_invalid_quad_and_mixed_draw(self):
        valid = _quad_vertices((0, 32, 16, 48), 395, 198, uv_size=_SPILLS_UPLOAD)
        unknown = _quad_vertices((32, 0, 48, 16), 395, 198, uv_size=_SPILLS_UPLOAD)
        self.assertEqual(self.inspect(_trace((1, 18, unknown)))["reason"], "unknown_crop")
        bad_uv = _quad_vertices(
            (0, 32, 16, 48), 395, 198, uv_size=_SPILLS_UPLOAD,
            uv_override=[(0.0001, 0)] * 6)
        self.assertEqual(self.inspect(_trace((1, 18, bad_uv)))["reason"], "invalid_quad")
        mixed = self.inspect(_trace((1, 18, _flat(valid, unknown))))
        self.assertEqual(mixed["reason"], "mixed_draw")
        extra_sampler = self.inspect(_trace((1, 18, valid), extra_sampler=True))
        self.assertEqual(extra_sampler["reason"], "mixed_draw")
        odd = self.inspect(_trace((1, 18, valid[:3])))
        self.assertEqual(odd["reason"], "invalid_vertex_layout")

    def test_inventory_index_and_input_failures_are_unresolved(self):
        small = _quad_vertices((0, 32, 16, 48), 395, 198, uv_size=_SPILLS_UPLOAD)
        trace = _trace((1, 18, small))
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
        for index in (
                None, {}, {**self.index, "format": "other"},
                {**self.index, "sheets": {}},
                {**self.index, "sheets": {
                    **self.index["sheets"],
                    _SHEET_SPILLS: {**self.index["sheets"][_SHEET_SPILLS], "crops": {}},
                }}):
            with self.subTest(index=index):
                self.assertEqual(self.inspect(trace, index=index)["reason"],
                                 "invalid_index")
        self.assertEqual(self.inspect(b"IVG1", draws=[])["reason"], "invalid_trace")
        self.assertEqual(pocket_layers.inspect_pocket(
            self.index, bytearray(trace), draws, self.uploads)["reason"], "invalid_input")
        self.assertEqual(pocket_layers.inspect_pocket(
            self.index, trace, "bad", self.uploads)["reason"], "invalid_input")
        self.assertEqual(pocket_layers.inspect_pocket(
            self.index, trace, draws, [])["reason"], "invalid_input")

    def test_synthetic_records_can_be_injected_for_fake_digest_cases(self):
        with mock.patch.object(pocket_layers, "records",
                               return_value=iter([("draw", (1, 3, {}))])):
            result = pocket_layers.inspect_pocket(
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
    def test_verified_real_atlases(self):
        visual = json.loads(_REAL_VISUAL.read_text(encoding="utf-8"))
        index = pocket_layers.pocket_index(_REAL_GAME, visual)
        self.assertEqual(index["format"], "iv-pocket-index/1")
        self.assertIn(_SHEET_SPILLS, index["sheets"])
        self.assertIn(_SHEET_FRONTS, index["sheets"])
        self.assertGreater(len(index["sheets"][_SHEET_SPILLS]["crops"]), 0)
        self.assertGreater(len(index["sheets"][_SHEET_FRONTS]["crops"]), 0)
