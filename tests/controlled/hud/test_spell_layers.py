"""Synthetic and locked tests for static poop-spell layers."""

from __future__ import annotations

import json
import struct
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np
from PIL import Image

from isaacvision.controlled.capture.graphics import records
from isaacvision.controlled.capture.segment import draw_groups
from isaacvision.controlled.hud import hud_atlas
from isaacvision.controlled.hud.layers import spell_layers
from isaacvision.controlled.io import canonical, digest
from isaacvision.controlled.replay.atlas_edits import edited_arrays, uv_edit

_SOURCE = "gfx/ui/ui_poops.anm2"
_SHEET = "gfx/ui/ui_poops.png"
_TEXTURE_PATH = "resources-dlc3/gfx/ui/ui_poops.png"
_SOURCE_SIZE = (128, 128)
_UPLOAD_SIZE = (160, 144)
_TRUSTED_SHADERS = (digest(b"vs"), digest(b"fs"))
_PROJECTION = (
    2 / 427, 0, 0, 0,
    0, 2 / 240, 0, 0,
    0, 0, -0.001, 0,
    -1, -1, 0, 1,
)
_ATTRS = [(0, b"Position"), (1, b"Color"), (2, b"TexCoord")]
_TEXTURE_FORMAT = (6408, 9728, 9728, 33071, 33071)
_IDLE_FRONT = (
    (0, 0, 24, 24), (0, 0, 24, 24),
    (24, 0, 48, 24), (48, 0, 72, 24),
)
_IDLE_BACK = (104, 104, 128, 128)
_SMALL_FRONT = (
    (0, 80, 16, 96), (0, 80, 16, 96),
    (16, 80, 32, 96), (32, 80, 48, 96),
)

def _words(*values):
    return struct.pack(f"<{len(values)}I", *values)

def _symbol(name):
    return _words(len(name)) + name

def _frame(crop, *, visible=True, interpolated=False, x=0, y=0,
           scale=100, rotation=0):
    left, top, right, bottom = crop
    width, height = right - left, bottom - top
    return (
        f'<Frame XPosition="{x}" YPosition="{y}" '
        f'XPivot="{width // 2}" YPivot="{height // 2}" '
        f'XCrop="{left}" YCrop="{top}" Width="{width}" Height="{height}" '
        f'XScale="{scale}" YScale="100" Rotation="{rotation}" Delay="1" '
        f'Visible="{str(visible).lower()}" '
        f'Interpolated="{str(interpolated).lower()}"/>'
    )

def _xml(*, idle_front=_IDLE_FRONT, idle_back=_IDLE_BACK,
         small_front=_SMALL_FRONT, frame_num=4, small_back_visible=False,
         duplicate_track=False, name_small="IdleSmall"):
    root = (
        '<RootAnimation><Frame XPosition="0" YPosition="0" XScale="100" '
        'YScale="100" Delay="1" Visible="true" Rotation="0" '
        'Interpolated="false"/></RootAnimation>'
    )

    def track(layer_id, frames, visible=True):
        attrs = f'LayerId="{layer_id}" Visible="{str(visible).lower()}"'
        if frames is None:
            return f'<LayerAnimation {attrs}/>'
        body = "".join(_frame(crop, visible=flag)
                       for crop, flag in frames)
        return f'<LayerAnimation {attrs}>{body}</LayerAnimation>'

    idle_front_frames = [(crop, i != 0) for i, crop in enumerate(idle_front)]
    small_front_frames = [(crop, i != 0) for i, crop in enumerate(small_front)]
    idle_tracks = (
        track(0, [(idle_back, True)])
        + track(1, idle_front_frames)
    )
    if duplicate_track:
        idle_tracks += track(1, idle_front_frames)
    small_tracks = (
        track(0, None if not small_back_visible else [(idle_back, True)],
              visible=small_back_visible)
        + track(1, small_front_frames)
    )
    return (
        '<AnimatedActor><Content>'
        '<Spritesheets><Spritesheet Path="ui_poops.png" Id="0"/></Spritesheets>'
        '<Layers><Layer Name="Back" Id="0" SpritesheetId="0"/>'
        '<Layer Name="Front" Id="1" SpritesheetId="0"/></Layers>'
        '</Content><Animations DefaultAnimation="Idle">'
        f'<Animation Name="Idle" FrameNum="{frame_num}">{root}'
        f'<LayerAnimations>{idle_tracks}</LayerAnimations></Animation>'
        f'<Animation Name="{name_small}" FrameNum="{frame_num}">{root}'
        f'<LayerAnimations>{small_tracks}</LayerAnimations></Animation>'
        '</Animations></AnimatedActor>'
    )

def _make_png(path: Path):
    width, height = _SOURCE_SIZE
    pixels = np.empty((height, width, 4), dtype=np.uint8)
    for y in range(height):
        for x in range(width):
            pixels[y, x] = (x % 251, y % 241, (x * 3 + y * 5) % 239, 255)
    Image.fromarray(pixels, "RGBA").save(path, "PNG")
    raw = path.read_bytes()
    with Image.open(path) as image:
        rgba = image.convert("RGBA").convert("RGBa")
        rgba_bytes = rgba.tobytes()
        padded = np.zeros((_UPLOAD_SIZE[1], _UPLOAD_SIZE[0], 4), dtype=np.uint8)
        padded[:_SOURCE_SIZE[1], :_SOURCE_SIZE[0]] = np.asarray(
            rgba, dtype=np.uint8)
        upload = padded.tobytes()
    return {
        "path": _TEXTURE_PATH,
        "sha256": digest(raw),
        "rgba_sha256": digest(rgba_bytes),
        "size": list(_SOURCE_SIZE),
        "upload_size": list(_UPLOAD_SIZE),
        "upload_sha256": digest(upload),
    }, upload

def _visual(xml: str, texture: dict, *, collisions=None):
    return {
        "format": "iv-visual-candidates/1",
        "actors": [],
        "icons": [],
        "animations": {
            _SOURCE: {
                "sha256": digest(xml.encode("utf-8")),
                "textures": [_SHEET],
                "phases": [["Idle", 4], ["IdleSmall", 4]],
            }
        },
        "textures": {_SHEET: deepcopy(texture)},
        "missing": [],
        "invalid": [],
        "collisions": {},
        "upload_collisions": collisions or {},
        "icon_collisions": {},
        "certified": False,
    }

def _quad(crop, box, brightness, z=-1.0):
    left, top, right, bottom = crop
    x0, y0 = box[0] / 2, box[1] / 2
    x1, y1 = box[2] / 2, box[3] / 2
    width, height = _UPLOAD_SIZE
    positions = [
        (x0, y0, z), (x0, y1, z), (x1, y0, z),
        (x1, y0, z), (x0, y1, z), (x1, y1, z),
    ]
    uvs = [
        (left / width, top / height), (left / width, bottom / height),
        (right / width, top / height), (right / width, top / height),
        (left / width, bottom / height), (right / width, bottom / height),
    ]
    return positions, uvs, [(brightness,) * 4] * 6

def _slot_quad(crop, slot, brightness, z=-1.0):
    return _quad(crop, spell_layers._SLOT_BOXES[slot], brightness, z)

def _baseline_quads():
    return [
        _slot_quad(_SMALL_FRONT[1], 5, 1.0, -1.13),
        _slot_quad(_SMALL_FRONT[2], 4, 0.1, -1.14),
        _slot_quad(_SMALL_FRONT[3], 3, 0.1, -1.15),
        _slot_quad(_SMALL_FRONT[1], 2, 0.1, -1.16),
        _slot_quad(_SMALL_FRONT[2], 1, 0.1, -1.17),
        _slot_quad(_IDLE_BACK, 0, 0.1, -1.18),
        _slot_quad(_IDLE_FRONT[1], 0, 0.1, -1.19),
    ]

def _trace(*, quads=None, batches=None, transform=None, viewport=(854, 480),
           stages=None, attrs=None, textures=None, texture_format=None,
           duplicate_program=False, duplicate_uniform=False,
           extra_sampler=False, upload_pixels=b"", other_pixels=b""):
    transform = _PROJECTION if transform is None else transform
    stages = ((0x8B31, b"vs"), (0x8B30, b"fs")) if stages is None else stages
    attrs = _ATTRS if attrs is None else attrs
    fmt = _TEXTURE_FORMAT if texture_format is None else texture_format
    if textures is None:
        textures = [(17, upload_pixels), (18, other_pixels)]
    if batches is None:
        batches = [(quads if quads is not None else _baseline_quads(), 17)]
    trace = bytearray(b"IVG1" + b"a" * 64 + struct.pack("<Q", 1))
    for _ in range(2 if duplicate_program else 1):
        trace.extend(_words(ord("P"), 12))
        for stage, source in stages:
            trace.extend(_words(stage, len(source)) + source)
        trace.extend(_words(len(attrs)))
        for slot, name in attrs:
            trace.extend(_words(slot) + _symbol(name))
    for uid, pixels in textures:
        trace.extend(_words(ord("T"), uid, *_UPLOAD_SIZE, *fmt, 1))
        trace.extend(pixels)
    for batch_quads, texture_id in batches:
        trace.extend(_words(ord("S"), 1113, 1, 0, 0, *viewport,
                            *([0] * 12)))
        trace.extend(_words(ord("U"), 12, 0x8B5C) + _symbol(b"Transform")
                     + struct.pack("<16f", *transform))
        if duplicate_uniform:
            trace.extend(_words(ord("U"), 12, 0x8B5C) + _symbol(b"Transform")
                         + struct.pack("<16f", *transform))
        trace.extend(_words(ord("U"), 12, 0x8B5E) + _symbol(b"Texture0")
                     + struct.pack("<II", 0, texture_id) + b"\0" * 56)
        if extra_sampler:
            trace.extend(_words(ord("U"), 12, 0x8B5E) + _symbol(b"Texture1")
                         + struct.pack("<II", 1, texture_id) + b"\0" * 56)
        built = list(batch_quads)
        vertices = len(built) * 6
        trace.extend(_words(ord("D"), 12, vertices))
        for slot, name in attrs:
            data = bytearray()
            if name == b"Position":
                for positions, _, _ in built:
                    for position in positions:
                        data.extend(struct.pack("<3f", *position))
            elif name == b"Color":
                for _, _, colors in built:
                    for color in colors:
                        data.extend(struct.pack("<4f", *color))
            elif name == b"TexCoord":
                for _, uvs, _ in built:
                    for uv in uvs:
                        data.extend(struct.pack("<2f", *uv))
            if data:
                trace.extend(_words(slot, 4 if name == b"Color" else
                                    (3 if name == b"Position" else 2),
                                    0x1406, 0))
                trace.extend(data)
        trace.extend(_words(0xFFFFFFFF))
    return bytes(trace)

class _SyntheticSpellTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        self.game = Path(tmp)
        folder = self.game / "resources-dlc3/gfx/ui"
        folder.mkdir(parents=True)
        self.png = folder / "ui_poops.png"
        self.anm = folder / "ui_poops.anm2"
        self.xml = _xml()
        self.texture, self.upload_pixels = _make_png(self.png)
        self.other_pixels = bytes((7, 11, 13, 255)) * (
            _UPLOAD_SIZE[0] * _UPLOAD_SIZE[1])
        self.anm.write_text(self.xml, encoding="utf-8")
        self.visual = _visual(self.xml, self.texture)
        self.index = spell_layers.spell_index(self.game, self.visual)
        self.uploads = {
            tuple(self.index["upload_key"]): [_SHEET],
        }
        self.enterContext(mock.patch.object(
            hud_atlas, "SPRITE_SHADER", _TRUSTED_SHADERS))

    def trace(self, **kwargs):
        kwargs.setdefault("upload_pixels", self.upload_pixels)
        kwargs.setdefault("other_pixels", self.other_pixels)
        return _trace(**kwargs)

    def inspect(self, trace=None, *, draws=None, index=None, uploads=None):
        trace = self.trace() if trace is None else trace
        if draws is None:
            draws = draw_groups(trace)
        return spell_layers.inspect_spells(
            self.index if index is None else index, trace, draws,
            self.uploads if uploads is None else uploads)

    def test_static_index_locks_template_tracks_and_upload(self):
        self.assertEqual(self.index["format"], "iv-spell-index/1")
        self.assertEqual(self.index["source"], _SOURCE)
        self.assertEqual(self.index["sheet"], _SHEET)
        self.assertEqual(self.index["upload_key"], [
            *_UPLOAD_SIZE, self.texture["upload_sha256"]])
        self.assertEqual(self.index["upload_aliases"], [_SHEET])
        idle = self.index["animations"]["Idle"]
        small = self.index["animations"]["IdleSmall"]
        self.assertEqual(idle["frame_num"], 4)
        self.assertEqual(idle["size"], [24, 24])
        self.assertEqual(idle["tracks"]["back"]["frames"], [
            {"frame": 0, "visible": True, "crop": list(_IDLE_BACK)}])
        self.assertEqual(
            [entry["crop"] for entry in idle["tracks"]["front"]["frames"]],
            [list(crop) for crop in _IDLE_FRONT])
        self.assertEqual(
            [entry["visible"] for entry in idle["tracks"]["front"]["frames"]],
            [False, True, True, True])
        self.assertEqual(small["size"], [16, 16])
        self.assertEqual(small["tracks"]["back"],
                         {"visible": False, "frames": []})
        self.assertEqual(
            [entry["crop"] for entry in small["tracks"]["front"]["frames"]],
            [list(crop) for crop in _SMALL_FRONT])
        self.assertEqual(self.index, spell_layers.spell_index(
            self.game, self.visual))
        self.assertEqual(json.loads(json.dumps(self.index, allow_nan=False)),
                         self.index)

    def test_index_rejects_missing_malformed_and_ambiguous_sources(self):
        self.anm.unlink()
        with self.assertRaises(FileNotFoundError):
            spell_layers.spell_index(self.game, self.visual)
        self.anm.write_text(self.xml, encoding="utf-8")
        self.png.write_bytes(b"broken")
        with self.assertRaises(ValueError):
            spell_layers.spell_index(self.game, self.visual)
        self.texture, self.upload_pixels = _make_png(self.png)
        self.visual = _visual(self.xml, self.texture)

        bad_visuals = []
        bad = deepcopy(self.visual)
        bad["textures"] = {}
        bad_visuals.append(bad)
        bad = deepcopy(self.visual)
        bad["textures"][_SHEET]["path"] = "resources/gfx/ui/ui_poops.png"
        bad_visuals.append(bad)
        bad = deepcopy(self.visual)
        bad["textures"][_SHEET]["upload_size"] = [0, 144]
        bad_visuals.append(bad)
        bad = deepcopy(self.visual)
        bad["textures"][_SHEET]["upload_sha256"] = "0" * 64
        bad_visuals.append(bad)
        bad = deepcopy(self.visual)
        bad["textures"][_SHEET]["sha256"] = "0" * 64
        bad_visuals.append(bad)
        bad = deepcopy(self.visual)
        bad["textures"]["GFX\\UI\\UI_POOPS.PNG"] = deepcopy(
            bad["textures"][_SHEET])
        bad_visuals.append(bad)
        bad = deepcopy(self.visual)
        bad["animations"][_SOURCE]["textures"] = ["gfx/ui/other.png"]
        bad_visuals.append(bad)
        bad = deepcopy(self.visual)
        bad["animations"][_SOURCE]["phases"] = [["Idle", 4]]
        bad_visuals.append(bad)
        for visual in bad_visuals:
            with self.subTest(visual=visual), self.assertRaises(ValueError):
                spell_layers.spell_index(self.game, visual)

        variants = [
            _xml(duplicate_track=True),
            _xml(name_small="Other"),
            _xml(frame_num=3),
            _xml(idle_front=(
                (0, 0, 24, 24), (0, 0, 24, 24),
                (0, 0, 24, 24), (48, 0, 72, 24))),
            _xml(idle_front=(
                (0, 0, 24, 24), (0, 0, 24, 24),
                (120, 0, 144, 24), (48, 0, 72, 24))),
            self.xml.replace('Interpolated="false"', 'Interpolated="true"', 1),
            self.xml + _xml()[_xml().index("<Animation "):],
        ]
        for xml in variants:
            self.anm.write_text(xml, encoding="utf-8")
            visual = _visual(xml, self.texture)
            with self.subTest(xml=xml[:80]), self.assertRaises(ValueError):
                spell_layers.spell_index(self.game, visual)
        self.anm.write_text(self.xml, encoding="utf-8")

    def test_upload_collision_is_recorded_as_ambiguous_alias(self):
        key = f"{_UPLOAD_SIZE[0]}x{_UPLOAD_SIZE[1]}:{self.texture['upload_sha256']}"
        visual = _visual(self.xml, self.texture, collisions={
            key: [_SHEET, "gfx/ui/other.png"]})
        index = spell_layers.spell_index(self.game, visual)
        self.assertEqual(index["upload_aliases"],
                         sorted([_SHEET, "gfx/ui/other.png"]))
        result = self.inspect(index=index)
        self.assertEqual((result["status"], result["reason"], result["tiles"]),
                         ("unresolved", "ambiguous_upload", []))

    def test_valid_inspection_reports_exact_slots_layers_frames_and_brightness(self):
        result = self.inspect()
        self.assertEqual(result["status"], "candidate")
        self.assertTrue(result["reason"])
        self.assertEqual(result["tiles"], [
            {
                "draw": 0, "first": 0, "slot": 5, "layer": "front",
                "frame": 1, "bright": True,
                "box_px": list(spell_layers._SLOT_BOXES[5]),
                "crop": list(_SMALL_FRONT[1]),
            },
            {
                "draw": 0, "first": 2, "slot": 4, "layer": "front",
                "frame": 2, "bright": False,
                "box_px": list(spell_layers._SLOT_BOXES[4]),
                "crop": list(_SMALL_FRONT[2]),
            },
            {
                "draw": 0, "first": 4, "slot": 3, "layer": "front",
                "frame": 3, "bright": False,
                "box_px": list(spell_layers._SLOT_BOXES[3]),
                "crop": list(_SMALL_FRONT[3]),
            },
            {
                "draw": 0, "first": 6, "slot": 2, "layer": "front",
                "frame": 1, "bright": False,
                "box_px": list(spell_layers._SLOT_BOXES[2]),
                "crop": list(_SMALL_FRONT[1]),
            },
            {
                "draw": 0, "first": 8, "slot": 1, "layer": "front",
                "frame": 2, "bright": False,
                "box_px": list(spell_layers._SLOT_BOXES[1]),
                "crop": list(_SMALL_FRONT[2]),
            },
            {
                "draw": 0, "first": 10, "slot": 0, "layer": "bracket",
                "frame": 0, "bright": False,
                "box_px": list(spell_layers._SLOT_BOXES[0]),
                "crop": list(_IDLE_BACK),
            },
            {
                "draw": 0, "first": 12, "slot": 0, "layer": "front",
                "frame": 1, "bright": False,
                "box_px": list(spell_layers._SLOT_BOXES[0]),
                "crop": list(_IDLE_FRONT[1]),
            },
        ])

    def test_irrelevant_draws_are_ignored_and_indices_preserved(self):
        other = [_slot_quad(_SMALL_FRONT[1], 5, 1.0, -1.0)]
        trace = self.trace(batches=[(other, 18), (_baseline_quads(), 17)])
        result = self.inspect(trace)
        self.assertEqual(result["status"], "candidate")
        self.assertTrue(all(tile["draw"] == 1 for tile in result["tiles"]))
        empty = self.inspect(self.trace(batches=[(other, 18)]))
        self.assertEqual((empty["status"], empty["reason"], empty["tiles"]),
                         ("unresolved", "no_spell_draws", []))

    def test_ambiguity_missing_duplicate_and_order_are_reported(self):
        missing = self.inspect(self.trace(quads=_baseline_quads()[:-1]))
        self.assertEqual(missing["status"], "unresolved")
        self.assertEqual(missing["reason"], "incomplete_spell_draw")
        self.assertEqual(missing["tiles"], [])

        extra = self.trace(quads=[*_baseline_quads(), _slot_quad(
            _SMALL_FRONT[1], 5, 0.1, -1.2)])
        result = self.inspect(extra)
        self.assertEqual(result["reason"], "excessive_spell_quads")
        self.assertEqual(result["tiles"], [])

        swapped = _baseline_quads()
        swapped[5], swapped[6] = swapped[6], swapped[5]
        result = self.inspect(self.trace(quads=swapped))
        self.assertEqual(result["reason"], "unsupported_spell_order")
        self.assertEqual(result["tiles"], [])

        duplicate = _baseline_quads()
        duplicate[0] = _slot_quad(_SMALL_FRONT[1], 4, 1.0, -1.13)
        result = self.inspect(self.trace(quads=duplicate))
        self.assertEqual(result["reason"], "ambiguous_spell_occupancy")
        self.assertEqual(result["tiles"], [])

        unknown = _baseline_quads()
        unknown[0] = _slot_quad((96, 96, 112, 112), 5, 1.0, -1.13)
        result = self.inspect(self.trace(quads=unknown))
        self.assertEqual((result["reason"], result["tiles"]),
                         ("unknown_crop", []))

        two_draws = self.trace(batches=[(_baseline_quads(), 17),
                                        (_baseline_quads(), 17)])
        result = self.inspect(two_draws)
        self.assertEqual(result["reason"], "ambiguous_spell_draw")
        self.assertEqual(result["tiles"], [])

    def test_recorded_uv_accepts_only_bounded_anm2_deviation(self):
        size, crop = (256, 256), (112, 72, 128, 88)
        exact = spell_layers.atlas_quad(size, crop)
        self.assertTrue(spell_layers._recorded_uv(size, crop, exact))
        words = list(struct.unpack("<12I", exact))
        self.assertEqual(words[0], 0x3EE00000)
        measured = [0x3EE00001 if word == 0x3EE00000 else word
                    for word in words]
        observed = struct.pack("<12I", *measured)
        self.assertEqual(
            struct.unpack("<f", struct.pack("<I", 0x3EE00001))[0],
            0.4375000298023224)
        self.assertTrue(spell_layers._recorded_uv(size, crop, observed))

        below = list(words)
        for index in (0, 2, 8):
            below[index] -= 1
        self.assertTrue(spell_layers._recorded_uv(
            size, crop, struct.pack("<12I", *below)))
        below[0] += 1
        self.assertFalse(spell_layers._recorded_uv(
            size, crop, struct.pack("<12I", *below)))
        for delta in (-2, 2, 256):
            shifted = list(words)
            shifted[0] += delta
            self.assertFalse(spell_layers._recorded_uv(
                size, crop, struct.pack("<12I", *shifted)))

        edge = list(struct.unpack(
            "<12I", spell_layers.atlas_quad((256, 256), (0, 0, 256, 256))))
        for index, bits in ((0, 0x80000001), (6, 0x3F800001),
                            (1, 0x7FC00000), (3, 0x7F800000),
                            (5, 0xFF800000)):
            bad = list(edge)
            bad[index] = bits
            self.assertFalse(spell_layers._recorded_uv(
                (256, 256), (0, 0, 256, 256),
                struct.pack("<12I", *bad)))

        self.assertFalse(spell_layers._recorded_uv(size, crop, exact[:-1]))
        self.assertFalse(spell_layers._recorded_uv(size, crop, "not bytes"))
        self.assertFalse(spell_layers._recorded_uv(
            size, (128, 72, 112, 88), exact))
        self.assertFalse(spell_layers._recorded_uv(
            size, crop, spell_layers.atlas_quad(size, (16, 72, 32, 88))))

    def test_bounded_anm2_uv_deviation_binds_the_recorded_bytes(self):
        def shifted(delta):
            quads = _baseline_quads()
            positions, uvs, colors = quads[1]
            changed = []
            for index, (u, v) in enumerate(uvs):
                if index in (0, 1, 4):
                    bits = struct.unpack("<I", struct.pack("<f", u))[0]
                    u = struct.unpack(
                        "<f", struct.pack("<I", bits + delta))[0]
                changed.append((u, v))
            quads[1] = (positions, changed, colors)
            return quads

        baseline = self.inspect()
        bounded = self.trace(quads=shifted(1))
        self.assertEqual(self.inspect(bounded), baseline)
        rejected = self.inspect(self.trace(quads=shifted(2)))
        self.assertEqual((rejected["reason"], rejected["tiles"]),
                         ("invalid_uv", []))

        nonfinite = _baseline_quads()
        positions, uvs, colors = nonfinite[1]
        uvs = list(uvs)
        uvs[0] = (float("nan"), uvs[0][1])
        nonfinite[1] = (positions, uvs, colors)
        result = self.inspect(self.trace(quads=nonfinite))
        self.assertEqual((result["status"], result["tiles"]),
                         ("unresolved", []))

        locked = digest(canonical(self.index))
        with mock.patch.object(spell_layers, "_INDEX_SHA256", locked):
            edits = spell_layers.spell_edits(bounded, draw_groups(bounded), self.index, self.uploads)
        self.assertEqual(len(edits), 6)
        _, vertices, arrays = next(a for kind, a in records(bounded) if kind == "draw")
        before = arrays[2][3]
        request = edits[0, 2]["spell-1"]
        edit = uv_edit(request)
        self.assertEqual(edit[3], before[48:96])
        self.assertNotEqual(edit[3], spell_layers.atlas_quad(request["size"], request["original"]))
        updated = edited_arrays(arrays, vertices, edit)
        self.assertEqual(updated[2][3], before[:48] + edit[4] + before[96:])
        self.assertEqual(arrays[2][3], before)
        identity = uv_edit({**request, "replacement": request["original"]})
        self.assertEqual(edited_arrays(arrays, vertices, identity), arrays)
        for offset in (0, 4, 14):
            with self.subTest(offset=offset), self.assertRaisesRegex(ValueError, "recorded quad"):
                edited_arrays(arrays, vertices, uv_edit({**request, "uv": [0, offset, 2]}))
        for raw in ([], [True] * 4, [0] * 4, [2**32] * 4, [-1] * 4,
                    [0x7f800000] * 4, [0x7fc00000] * 4, [0x80000000] * 4):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                uv_edit({**request, "uv_bits": raw})
        forged = deepcopy(request)
        forged["uv_bits"][0] += 1
        with self.assertRaises(ValueError):
            uv_edit(forged)
        forged["uv_bits"][0] -= 2
        with self.assertRaisesRegex(ValueError, "recorded quad"):
            edited_arrays(arrays, vertices, uv_edit(forged))
        # A matching integer crop without the recorded words cannot authorize
        # a non-exact edit, even at the original address.
        forged.pop("uv_bits")
        with self.assertRaisesRegex(ValueError, "recorded quad"):
            edited_arrays(arrays, vertices, uv_edit(forged))

    def test_projection_geometry_color_and_uv_rejections(self):
        bad_box = _baseline_quads()
        bad_box[0] = _quad(_SMALL_FRONT[1],
                           (238, 90, 270, 122), 1.0, -1.13)
        self.assertEqual(self.inspect(self.trace(quads=bad_box))["reason"],
                         "outside_spell_layout")

        bad_uv = _baseline_quads()
        positions, uvs, colors = bad_uv[0]
        uvs = [(uvs[0][0] + 5e-6, uvs[0][1]), *uvs[1:]]
        bad_uv[0] = (positions, uvs, colors)
        result = self.inspect(self.trace(quads=bad_uv))
        self.assertEqual(result["reason"], "invalid_uv")
        self.assertEqual(result["tiles"], [])

        for bad_color in (0.5, 0.25, 2.0):
            quads = _baseline_quads()
            quads[0] = _slot_quad(_SMALL_FRONT[1], 5, bad_color, -1.13)
            result = self.inspect(self.trace(quads=quads))
            self.assertEqual((result["reason"], result["tiles"]),
                             ("unsupported_color", []))
        mixed = _baseline_quads()
        positions, uvs, colors = mixed[0]
        colors = [(1.0, 1.0, 1.0, 1.0), (0.1,) * 4, *colors[2:]]
        mixed[0] = (positions, uvs, colors)
        self.assertEqual(self.inspect(self.trace(quads=mixed))["reason"],
                         "unsupported_color")

        bad_matrix = list(_PROJECTION)
        bad_matrix[0] = 2 / 240
        result = self.inspect(self.trace(transform=tuple(bad_matrix)))
        self.assertEqual(result["reason"], "unsupported_projection")
        result = self.inspect(self.trace(viewport=(800, 480)))
        self.assertEqual(result["reason"], "unsupported_viewport")
        result = self.inspect(self.trace(
            stages=((0x8B31, b"other"), (0x8B30, b"fs"))))
        self.assertEqual(result["reason"], "unsupported_program")
        result = self.inspect(self.trace(
            attrs=[(0, b"Position"), (2, b"TexCoord")]))
        self.assertEqual(result["reason"], "unsupported_program")
        result = self.inspect(self.trace(duplicate_uniform=True))
        self.assertEqual(result["reason"], "duplicate_uniform")

    def test_upload_texture_inventory_and_input_rejections(self):
        valid = self.trace()
        result = self.inspect(valid, uploads={})
        self.assertEqual((result["reason"], result["tiles"]),
                         ("unknown_upload", []))
        key = tuple(self.index["upload_key"])
        result = self.inspect(valid, uploads={key: [_SHEET, "gfx/ui/other.png"]})
        self.assertEqual(result["reason"], "ambiguous_upload")
        result = self.inspect(valid, uploads={key: ["gfx/ui/other.png"]})
        self.assertEqual(result["reason"], "upload_mismatch")

        other = self.inspect(self.trace(
            batches=[([_slot_quad(_SMALL_FRONT[1], 5, 1.0)], 18)]),
            uploads={key: [_SHEET],
                     (*_UPLOAD_SIZE, digest(self.other_pixels)): [_SHEET]})
        self.assertEqual((other["reason"], other["tiles"]),
                         ("upload_mismatch", []))
        missing_texture = self.inspect(
            self.trace(textures=[(18, self.other_pixels)]),
            draws=draw_groups(valid))
        self.assertEqual(missing_texture["reason"], "invalid_sampler")
        wrong_trace = self.trace(textures=[
            (17, self.other_pixels), (18, self.other_pixels)])
        wrong_draws = draw_groups(wrong_trace)
        wrong_draws[0]["samplers"]["0"].update({
            "width": _UPLOAD_SIZE[0], "height": _UPLOAD_SIZE[1],
            "rgba_sha256": self.index["upload_key"][2],
        })
        wrong_pixels = self.inspect(wrong_trace, draws=wrong_draws)
        self.assertEqual(wrong_pixels["reason"], "texture_mismatch")
        wrong_format = self.inspect(self.trace(
            texture_format=(6408, 9729, 9729, 33071, 33071)))
        self.assertEqual(wrong_format["reason"], "unsupported_texture")
        duplicate_texture = self.inspect(self.trace(textures=[
            (17, self.upload_pixels), (17, self.upload_pixels)]))
        self.assertEqual(duplicate_texture["reason"], "ambiguous_texture")
        duplicate_program = self.inspect(self.trace(duplicate_program=True))
        self.assertEqual(duplicate_program["reason"], "ambiguous_program")
        extra_sampler = self.inspect(self.trace(extra_sampler=True))
        self.assertEqual(extra_sampler["reason"], "mixed_draw")

        draws = draw_groups(valid)
        self.assertEqual(self.inspect(valid, draws=draws[:0])["reason"],
                         "draw_inventory_mismatch")
        bad = deepcopy(draws)
        bad[0]["triangles"] = 1
        self.assertEqual(self.inspect(valid, draws=bad)["reason"],
                         "draw_inventory_mismatch")

        for args in (
                (self.index, b"IVG1", [], self.uploads),
                (self.index, bytearray(valid), draws, self.uploads),
                (self.index, valid, "bad", self.uploads),
                ({}, valid, draws, self.uploads),
                (self.index, valid, draws, "bad")):
            result = spell_layers.inspect_spells(*args)
            self.assertEqual(result["status"], "unresolved")
            self.assertEqual(result["tiles"], [])
            self.assertTrue(result["reason"])

        damaged = deepcopy(self.index)
        damaged["animations"]["Idle"]["tracks"]["front"]["frames"][2]["crop"] = \
            list(_IDLE_FRONT[1])
        result = self.inspect(index=damaged)
        self.assertEqual((result["reason"], result["tiles"]),
                         ("invalid_index", []))

    def test_spell_edits_cover_all_front_candidates_and_skip_bracket(self):
        trace = self.trace()
        draws = draw_groups(trace)
        locked = digest(canonical(self.index))
        with mock.patch.object(spell_layers, "_INDEX_SHA256", locked):
            result = spell_layers.spell_edits(
                trace, draws, self.index, self.uploads)
        self.assertEqual(list(result), [
            (0, 0), (0, 2), (0, 4), (0, 6), (0, 8), (0, 12)])
        self.assertNotIn((0, 10), result)
        expected = {
            "spell-1": list(_SMALL_FRONT[1]),
            "spell-2": list(_SMALL_FRONT[2]),
            "spell-3": list(_SMALL_FRONT[3]),
        }
        for (draw, first), choices in result.items():
            self.assertEqual(draw, 0)
            self.assertEqual(set(choices), set(expected))
            original = (list(_SMALL_FRONT[1]) if first == 0 else (
                list(_IDLE_FRONT[1]) if first == 12 else None))
            for request in choices.values():
                self.assertEqual(request["uv"], [0, first, 2])
                self.assertEqual(request["size"], list(_UPLOAD_SIZE))
                self.assertIn("original", request)
                self.assertEqual(set(request),
                                 {"uv", "size", "original", "replacement"})
                self.assertTrue(request["replacement"])
                uv_edit(request)
            if first == 12:
                self.assertEqual(choices["spell-1"]["replacement"],
                                 list(_IDLE_FRONT[1]))
                self.assertEqual(choices["spell-2"]["replacement"],
                                 list(_IDLE_FRONT[2]))
                self.assertEqual(choices["spell-3"]["replacement"],
                                 list(_IDLE_FRONT[3]))
            elif first == 6:
                self.assertEqual(choices["spell-1"]["original"],
                                 list(_SMALL_FRONT[1]))
                for crop in expected.values():
                    self.assertIn(crop, [c["replacement"]
                                         for c in choices.values()])
            if original is not None:
                self.assertEqual(choices["spell-1"]["original"], original)

        vertices, arrays = None, None
        for kind, args in records(trace):
            if kind == "draw":
                vertices, arrays = args[1], args[2]
        request = result[(0, 0)]["spell-3"]
        edit = uv_edit(request)
        updated = edited_arrays(arrays, vertices, edit)
        self.assertEqual(updated[2][3][:48], edit[4])
        self.assertEqual(updated[2][3][48:], arrays[2][3][48:])
        second = uv_edit(result[(0, 2)]["spell-2"])
        second_updated = edited_arrays(arrays, vertices, second)
        self.assertEqual(second_updated[2][3][:48], arrays[2][3][:48])
        self.assertEqual(second_updated[2][3][48:96], second[4])
        self.assertEqual(second_updated[2][3][96:], arrays[2][3][96:])
        self.assertEqual(arrays[2][3][:48], uv_edit({
            **request,
            "replacement": request["original"],
        })[4])

    def test_spell_edits_require_locked_candidate_and_exact_input(self):
        trace = self.trace()
        draws = draw_groups(trace)
        locked = digest(canonical(self.index))
        with mock.patch.object(spell_layers, "_INDEX_SHA256", locked):
            self.assertTrue(spell_layers.spell_edits(
                trace, draws, self.index, self.uploads))
            mutated = deepcopy(self.index)
            mutated["texture"]["sha256"] = "f" * 64
            self.assertEqual(spell_layers.spell_edits(
                trace, draws, mutated, self.uploads), {})
        self.assertEqual(spell_layers.spell_edits(
            trace, draws, self.index, self.uploads), {})
        with mock.patch.object(spell_layers, "_INDEX_SHA256", locked):
            self.assertEqual(spell_layers.spell_edits(
                b"IVG1", [], self.index, self.uploads), {})
            self.assertEqual(spell_layers.spell_edits(
                bytearray(trace), draws, self.index, self.uploads), {})
            self.assertEqual(spell_layers.spell_edits(
                trace, "bad", self.index, self.uploads), {})
            bad_draws = deepcopy(draws)
            bad_draws[0]["triangles"] = 1
            self.assertEqual(spell_layers.spell_edits(
                trace, bad_draws, self.index, self.uploads), {})
            missing = trace[:-1]
            self.assertEqual(spell_layers.spell_edits(
                missing, draws, self.index, self.uploads), {})
            wrong = deepcopy(self.uploads)
            wrong[tuple(self.index["upload_key"])] = ["gfx/ui/other.png"]
            self.assertEqual(spell_layers.spell_edits(
                trace, draws, self.index, wrong), {})
            two = self.trace(batches=[(_baseline_quads(), 17),
                                      (_baseline_quads(), 17)])
            self.assertEqual(spell_layers.spell_edits(
                two, draw_groups(two), self.index, self.uploads), {})
