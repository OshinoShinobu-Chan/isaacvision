"""Synthetic and local game-resource tests for HUD resource icon inspection."""

from __future__ import annotations

import json
import os
import struct
import unittest
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np
from PIL import Image

from isaacvision.controlled.capture.segment import draw_groups
from isaacvision.controlled.hud import hud_atlas
from isaacvision.controlled.hud.layers import resource_icons
from isaacvision.controlled.io import digest
from isaacvision.controlled.visual.assets import upload_index

_SOURCE = "gfx/ui/hudpickups.anm2"
_SOURCE_PNG = "resources-dlc3/gfx/ui/hudpickups.png"
_SHEET = "gfx/ui/hudpickups.png"
_ATLAS = (128, 128)
_CROPS = tuple(
    (col * 16, row * 16, col * 16 + 16, row * 16 + 16)
    for index in range(17)
    for row, col in (divmod(index, 8),)
)
_PROJECTION = (
    2 / 427, 0, 0, 0,
    0, 2 / 240, 0, 0,
    0, 0, -0.001, 0,
    -1, -1, 0, 1,
)
_ATTRS = [(0, b"Position"), (1, b"TexCoord")]
_SHADER_SOURCES = ((0x8B31, b"vs"), (0x8B30, b"fs"))
_SHADERS = (digest(b"vs"), digest(b"fs"))
_PID = 5
_TEX = 87
_OTHER_TEX = 88
_DEFAULT = object()


def _words(*values):
    return struct.pack(f"<{len(values)}I", *values)


def _symbol(name):
    return _words(len(name)) + name


def _frame(crop, *, visible=True, interpolated=False, position=0,
           scale=100, rotation=0):
    left, top, right, bottom = crop
    width, height = right - left, bottom - top
    return (
        f'<Frame XPosition="{position}" YPosition="0" XPivot="0" YPivot="0" '
        f'XCrop="{left}" YCrop="{top}" Width="{width}" Height="{height}" '
        f'XScale="{scale}" YScale="100" Delay="1" Rotation="{rotation}" '
        f'Visible="{str(visible).lower()}" '
        f'Interpolated="{str(interpolated).lower()}"/>'
    )


def _xml(crops=_CROPS, *, root=None, layer=None, frame_num=17,
         destination=True):
    root = _frame((0, 0, 16, 16)) if root is None else root
    frames = layer if layer is not None else "".join(
        _frame(crop) for crop in crops)
    others = (
        '<Animation Name="Destination" FrameNum="1"><RootAnimation>'
        f'{_frame((0, 0, 16, 16))}</RootAnimation><LayerAnimations>'
        f'<LayerAnimation LayerId="0" Visible="true">{_frame((0, 0, 16, 16))}'
        '</LayerAnimation></LayerAnimations></Animation>'
        if destination else ""
    )
    return (
        '<AnimatedActor><Content><Spritesheets>'
        '<Spritesheet Id="0" Path="hudpickups.png"/></Spritesheets>'
        '<Layers><Layer Id="0" Name="" SpritesheetId="0"/></Layers>'
        '</Content><Animations DefaultAnimation="Idle">'
        f'<Animation Name="Idle" FrameNum="{frame_num}" Loop="true">'
        f'<RootAnimation>{root}</RootAnimation><LayerAnimations>'
        f'<LayerAnimation LayerId="0" Visible="true">{frames}</LayerAnimation>'
        f'</LayerAnimations></Animation>{others}</Animations></AnimatedActor>'
    )


def _atlas() -> np.ndarray:
    image = np.zeros((_ATLAS[1], _ATLAS[0], 4), dtype=np.uint8)
    for frame, crop in enumerate(_CROPS):
        left, top, _, _ = crop
        for y in range(16):
            for x in range(16):
                if y < 4 and 2 <= x < 14 and (x + y + frame) % 3:
                    image[top + y, left + x] = (
                        (frame * 17 + x * 7) % 251,
                        (frame * 29 + y * 11) % 251,
                        (frame * 41 + x + y) % 251, 255,
                    )
        # Partial alpha is deliberately not compared by the opaque-pixel rule.
        image[top + 14, left + 14] = (250, 0, 250, 77)
    return image


def _png_bytes(image: np.ndarray) -> bytes:
    output = BytesIO()
    Image.fromarray(image, "RGBA").save(output, "PNG")
    return output.getvalue()


def _upload_bytes(image: np.ndarray) -> bytes:
    return Image.fromarray(image, "RGBA").convert("RGBa").tobytes()


def _visual(xml, png, image, *, phases=None, textures=None,
            upload_collisions=None):
    png_sha = digest(png)
    upload = _upload_bytes(image)
    rgba_sha = digest(upload)
    return {
        "format": "iv-visual-candidates/1",
        "actors": [],
        "icons": [],
        "animations": {
            _SOURCE: {
                "sha256": digest(xml.encode("utf-8")),
                "textures": [_SHEET],
                "phases": (phases if phases is not None else
                           [["Idle", 17], ["Destination", 1]]),
            }
        },
        "textures": (textures if textures is not None else {
            _SHEET: {
                "path": _SOURCE_PNG,
                "sha256": png_sha,
                "size": list(_ATLAS),
                "rgba_sha256": rgba_sha,
                "upload_size": list(_ATLAS),
                "upload_sha256": rgba_sha,
            }
        }),
        "missing": [],
        "invalid": [],
        "collisions": {},
        "upload_collisions": upload_collisions or {},
        "icon_collisions": {},
        "certified": False,
    }


def _quad(frame: int, box: tuple[int, int, int, int], *, crop=None):
    crop = _CROPS[frame] if crop is None else crop
    left, top, right, bottom = box
    u0, v0 = crop[0] / _ATLAS[0], crop[1] / _ATLAS[1]
    u1, v1 = crop[2] / _ATLAS[0], crop[3] / _ATLAS[1]
    positions = [
        (left / 2, top / 2, -1.0), (left / 2, bottom / 2, -1.0),
        (right / 2, top / 2, -1.0), (right / 2, top / 2, -1.0),
        (left / 2, bottom / 2, -1.0), (right / 2, bottom / 2, -1.0),
    ]
    texels = [(u0, v0), (u0, v1), (u1, v0), (u1, v0), (u0, v1), (u1, v1)]
    return list(zip(positions, texels))


def _trace(batches, *, raw=b"", texture=_TEX, size=_ATLAS,
           extra_textures=(), stages=None, attrs=None,
           transform=None, viewport=(854, 480), duplicate_uniform=False,
           extra_sampler=False, saved=1):
    stages = _SHADER_SOURCES if stages is None else stages
    attrs = _ATTRS if attrs is None else attrs
    transform = _PROJECTION if transform is None else transform
    trace = bytearray(b"IVG1" + b"a" * 64 + struct.pack("<Q", 1))
    trace.extend(_words(ord("P"), _PID))
    for stage, data in stages:
        trace.extend(_words(stage, len(data)) + data)
    trace.extend(_words(len(attrs)))
    for slot, name in attrs:
        trace.extend(_words(slot) + _symbol(name))
    trace.extend(_words(ord("T"), texture, *size, 0x8058, 0, 0, 0, 0, saved))
    if saved:
        trace.extend(raw)
    for uid, width, height, data in extra_textures:
        flag = 0 if data is None else 1
        trace.extend(_words(ord("T"), uid, width, height, 0x8058,
                            0, 0, 0, 0, flag))
        if data is not None:
            trace.extend(data)
    for target, tex, vertices in batches:
        trace.extend(_words(ord("S"), target, 0, 0, 0, *viewport,
                            *([0] * 12)))
        trace.extend(_words(ord("U"), 5, 0x8B5C) + _symbol(b"Transform")
                     + struct.pack("<16f", *transform))
        trace.extend(_words(ord("U"), 5, 0x8B5E) + _symbol(b"Texture0")
                     + struct.pack("<II", 0, tex) + b"\0" * 56)
        if extra_sampler:
            trace.extend(_words(ord("U"), 5, 0x8B5E) + _symbol(b"Texture1")
                         + struct.pack("<II", 1, tex) + b"\0" * 56)
        if duplicate_uniform:
            trace.extend(_words(ord("U"), 5, 0x8B5C) + _symbol(b"Transform")
                         + struct.pack("<16f", *transform))
        trace.extend(_words(ord("D"), _PID, len(vertices)))
        slots = {name: slot for slot, name in attrs}
        if b"Position" in slots:
            trace.extend(_words(slots[b"Position"], 3, 0x1406, 0))
            trace.extend(b"".join(
                struct.pack("<3f", *pos) for pos, _ in vertices))
        if b"TexCoord" in slots:
            trace.extend(_words(slots[b"TexCoord"], 2, 0x1406, 0))
            trace.extend(b"".join(
                struct.pack("<2f", *uv) for _, uv in vertices))
        trace.extend(_words(0xFFFFFFFF))
    return bytes(trace)


def _box(character, row):
    spacing = 22 if character in (18, 36) else 24
    return (40, 88 + spacing * row, 72, 120 + spacing * row)


def _rgb(quads, image=None):
    image = _atlas() if image is None else image
    result = np.full((480, 854, 3), 7, dtype=np.uint8)
    for frame, box in quads:
        crop = _CROPS[frame]
        left, top, right, bottom = box
        cell = image[crop[1]:crop[3], crop[0]:crop[2]]
        scaled = np.repeat(np.repeat(cell, 2, axis=0), 2, axis=1)
        opaque = scaled[:, :, 3] == 255
        result[top:bottom, left:right][opaque] = scaled[:, :, :3][opaque]
    return result.tobytes()


class _Base(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        self.game = Path(tmp)
        folder = self.game / "resources-dlc3/gfx/ui"
        folder.mkdir(parents=True)
        self.xml = _xml()
        self.path = folder / "hudpickups.anm2"
        self.path.write_text(self.xml, encoding="utf-8")
        self.image = _atlas()
        self.png = _png_bytes(self.image)
        (self.game / _SOURCE_PNG).write_bytes(self.png)
        self.visual = _visual(self.xml, self.png, self.image)
        self.index = resource_icons.resource_index(self.game, self.visual)
        self.uploads = upload_index(self.visual)
        self.key = tuple(self.index["upload_key"])
        self.raw = _upload_bytes(self.image)
        self.enterContext(mock.patch.object(
            hud_atlas, "SPRITE_SHADER", _SHADERS))

    def inspect(self, trace, *, character=0, draws=None, uploads=None,
                index=_DEFAULT, rgb=None):
        if draws is None:
            draws = draw_groups(trace)
        if index is _DEFAULT:
            index = self.index
        result = resource_icons.inspect_resources(
            index, trace, draws,
            self.uploads if uploads is None else uploads,
            character, rgb)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        self.assertIn(result["status"], ("candidate", "unresolved"))
        self.assertIsInstance(result["reason"], str)
        self.assertTrue(result["reason"])
        self.assertIsInstance(result["tiles"], list)
        self.assertIsInstance(result["values"], dict)
        if result["status"] == "unresolved":
            self.assertEqual((result["tiles"], result["values"]), ([], {}))
        return result

    def trace_for(self, quads, *, raw=None, rgb_image=None):
        vertices = [vertex for frame, box in quads
                    for vertex in _quad(frame, box)]
        trace = _trace([(1113, _TEX, vertices)],
                       raw=self.raw if raw is None else raw)
        return trace, _rgb(quads, rgb_image)

    def make(self, quads, **kwargs):
        rgb_image = kwargs.pop("rgb_image", None)
        draws_override = kwargs.pop("draws", None)
        trace_kwargs = {k: kwargs.pop(k) for k in (
            "raw", "stages", "attrs", "transform", "viewport",
            "duplicate_uniform", "extra_sampler", "saved", "texture",
            "size", "extra_textures") if k in kwargs}
        trace_kwargs.setdefault("raw", self.raw)
        batches = kwargs.pop("batches", None)
        if batches is None:
            batches = [(1113, _TEX, [vertex for frame, box in quads
                                     for vertex in _quad(frame, box)])]
        trace = _trace(batches, **trace_kwargs)
        rgb = _rgb(quads, rgb_image)
        draws = draws_override if draws_override is not None else draw_groups(trace)
        return self.inspect(trace, draws=draws, rgb=rgb, **kwargs)


class _IndexTests(_Base):
    def test_index_is_deterministic_and_json_compatible(self):
        before = deepcopy(self.visual)
        index = resource_icons.resource_index(self.game, self.visual)
        self.assertEqual(self.visual, before)
        self.assertEqual(index, resource_icons.resource_index(self.game, self.visual))
        self.assertEqual(json.loads(json.dumps(index, allow_nan=False)), index)
        self.assertEqual(index["format"], "iv-resource-index/1")
        self.assertEqual(index["source"], _SOURCE)
        self.assertEqual(index["sheet"], _SHEET)
        self.assertEqual(index["upload_key"], list(self.key))
        self.assertEqual(index["upload_aliases"], [_SHEET])
        self.assertEqual(index["frames"], [list(crop) for crop in _CROPS])

    def test_normalized_keys_and_collision_aliases_are_kept(self):
        visual = deepcopy(self.visual)
        meta = visual["textures"].pop(_SHEET)
        visual["textures"]["GFX\\UI\\HUDPICKUPS.PNG"] = meta
        visual["animations"] = {
            "GFX\\UI\\HUDPICKUPS.ANM2": visual["animations"].pop(_SOURCE)}
        visual["upload_collisions"] = {
            f"128x128:{self.key[2]}": [_SHEET, "gfx/ui/other.png"]}
        index = resource_icons.resource_index(self.game, visual)
        self.assertEqual(index["upload_aliases"],
                         [_SHEET, "gfx/ui/other.png"])
        trace, rgb = self.trace_for([(0, _box(0, 0)), (2, _box(0, 1)),
                                     (1, _box(0, 2))])
        self.assertEqual(self.inspect(trace, index=index, rgb=rgb)["reason"],
                         "ambiguous_upload")

    def test_invalid_sources_assets_and_manifest_raise(self):
        with self.assertRaises(ValueError):
            resource_icons.resource_index(str(self.game), self.visual)
        with self.assertRaises(ValueError):
            resource_icons.resource_index(self.game, {})
        for mutate in (
            lambda v: v["animations"].pop(_SOURCE),
            lambda v: v["textures"].pop(_SHEET),
            lambda v: v["textures"][_SHEET].update(path="resources/gfx/ui/hudpickups.png"),
            lambda v: v["textures"][_SHEET].update(size=[64, 64]),
            lambda v: v["textures"][_SHEET].update(upload_sha256="0" * 64),
            lambda v: v["textures"][_SHEET].update(rgba_sha256="0" * 64),
            lambda v: v["animations"][_SOURCE].update(sha256="0" * 64),
            lambda v: v["animations"][_SOURCE]["phases"].pop(),
            lambda v: v["animations"][_SOURCE].update(textures=["gfx/ui/other.png"]),
            lambda v: v.update(animations={}),
        ):
            bad = deepcopy(self.visual)
            mutate(bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                resource_icons.resource_index(self.game, bad)
        # The base resource tree must not substitute for the dlc3 source.
        png = self.game / _SOURCE_PNG
        png.unlink()
        with self.assertRaises(FileNotFoundError):
            resource_icons.resource_index(self.game, self.visual)
        png.write_bytes(self.png)
        png.write_bytes(self.png + b"x")
        with self.assertRaises(ValueError):
            resource_icons.resource_index(self.game, self.visual)
        png.write_bytes(self.png)
        self.assertEqual(resource_icons.resource_index(self.game, self.visual),
                         self.index)

    def test_anm2_structure_and_static_transforms_are_enforced(self):
        def check(xml):
            self.path.write_text(xml, encoding="utf-8")
            visual = _visual(xml, self.png, self.image,
                             phases=[["Idle", 17]])
            with self.assertRaises(ValueError):
                resource_icons.resource_index(self.game, visual)

        check(_xml(frame_num=16))
        check(_xml(crops=_CROPS[:16]))
        check(_xml(crops=_CROPS[:16] + (_CROPS[0],)))
        check(_xml(layer=_frame((0, 0, 16, 16), visible=False) +
                   "".join(_frame(c) for c in _CROPS[1:])))
        check(_xml(layer=_frame((0, 0, 16, 16), interpolated=True) +
                   "".join(_frame(c) for c in _CROPS[1:])))
        check(_xml(root=_frame((0, 0, 16, 16), position=1)))
        check(_xml(layer=_frame((0, 0, 16, 16), rotation=90) +
                   "".join(_frame(c) for c in _CROPS[1:])))
        check(_xml(crops=((112, 0, 128, 16),) * 1 + _CROPS[1:]))
        check('<AnimatedActor><Content><Spritesheets>'
              '<Spritesheet Id="0" Path="other.png"/></Spritesheets></Content>'
              '<Animations/></AnimatedActor>')


class _InspectTests(_Base):
    def test_normal_candidate_boxes_frames_and_values(self):
        quads = [(0, _box(0, 0)), (2, _box(0, 1)), (1, _box(0, 2))]
        result = self.make(quads)
        self.assertEqual(result["status"], "candidate")
        self.assertEqual(result["values"],
                         {"golden_key": False, "golden_bomb": False,
                          "giga_bomb": False})
        self.assertEqual(result["tiles"], [
            {"draw": 0, "first": 0, "row": "coins", "frame": 0,
             "box": [40, 88, 72, 120]},
            {"draw": 0, "first": 2, "row": "bombs", "frame": 2,
             "box": [40, 112, 72, 144]},
            {"draw": 0, "first": 4, "row": "keys", "frame": 1,
             "box": [40, 136, 72, 168]},
        ])
        # Partial-alpha pixels are intentionally not part of the opaque check.
        trace, rgb = self.trace_for(quads)
        result = self.inspect(trace, rgb=rgb, character=None)
        self.assertEqual(result["status"], "candidate")

    def test_golden_key_and_bomb_and_giga_precedence(self):
        cases = [
            (0, 2, 1, False, False, False),
            (0, 6, 1, False, True, False),
            (0, 14, 1, False, None, True),
            (0, 14, 3, True, None, True),
            (0, 6, 3, True, True, False),
        ]
        for coin, bomb, key, golden_key, golden_bomb, giga_bomb in cases:
            with self.subTest(bomb=bomb, key=key):
                result = self.make([
                    (coin, _box(0, 0)), (bomb, _box(0, 1)),
                    (key, _box(0, 2))])
                self.assertEqual(result["status"], "candidate")
                self.assertEqual(result["values"], {
                    "golden_key": golden_key,
                    "golden_bomb": golden_bomb,
                    "giga_bomb": giga_bomb,
                })
                self.assertEqual([tile["frame"] for tile in result["tiles"]],
                                 [coin, bomb, key])

    def test_poop_branch_replaces_bomb_row(self):
        quads = [(0, _box(25, 0)), (16, _box(25, 1)),
                 (3, _box(25, 2))]
        result = self.make(quads, character=25)
        self.assertEqual(result["status"], "candidate")
        self.assertEqual(result["values"],
                         {"golden_key": True, "golden_bomb": None,
                          "giga_bomb": None})
        self.assertEqual([tile["row"] for tile in result["tiles"]],
                         ["coins", "poop_mana", "keys"])
        # The normal bomb-row frame is not accepted on character 25.
        wrong = self.make([(0, _box(25, 0)), (2, _box(25, 1)),
                           (1, _box(25, 2))], character=25)
        self.assertEqual(wrong["reason"], "unsupported_frame")

    def test_compact_charge_row_frames_position_palette_and_order(self):
        achievement = (5, (48, 186, 80, 218))
        for character, charge_row, special_frame in (
                (18, "soul_charges", 12), (36, "blood_charges", 15)):
            with self.subTest(character=character):
                quads = [(0, _box(character, 0)), (2, _box(character, 1)),
                         (1, _box(character, 2)),
                         (special_frame, _box(character, 3)), achievement]
                result = self.make(quads, character=character)
                self.assertEqual(result["status"], "candidate")
                self.assertEqual([tile["box"] for tile in result["tiles"]], [
                    [40, 88, 72, 120], [40, 110, 72, 142],
                    [40, 132, 72, 164], [40, 154, 72, 186]])
                self.assertEqual([tile["row"] for tile in result["tiles"]],
                                 ["coins", "bombs", "keys", charge_row])
                self.assertEqual([tile["frame"] for tile in result["tiles"]],
                                 [0, 2, 1, special_frame])
                self.assertEqual(result["values"],
                                 {"golden_key": False, "golden_bomb": False,
                                  "giga_bomb": False})
                # The achievement glyph is still optional and excluded.
                omitted = self.make(quads[:4], character=character)
                self.assertEqual(omitted["status"], "candidate")
                # The character-specific fourth row itself is required.
                missing = self.make(quads[:3], character=character)
                self.assertEqual(missing["reason"], "missing_row")
                # Only the strict character-specific Idle frame is accepted.
                for wrong in (12, 13, 14, 15, 5):
                    if wrong == special_frame:
                        continue
                    altered = quads.copy()
                    altered[3] = (wrong, quads[3][1])
                    self.assertEqual(
                        self.make(altered, character=character)["reason"],
                        "unsupported_frame")
                for index, wrong_frame in ((4, 2),):
                    altered = quads.copy()
                    altered[index] = (wrong_frame, quads[index][1])
                    self.assertEqual(
                        self.make(altered, character=character)["reason"],
                        "unsupported_frame")
                # The fourth row has one fixed compact slot.
                for box in ((41, 154, 73, 186), (40, 155, 72, 187),
                            (40, 156, 72, 188), (48, 154, 80, 186)):
                    altered = quads.copy()
                    altered[3] = (special_frame, box)
                    self.assertEqual(
                        self.make(altered, character=character)["reason"],
                        "outside_resource_layout")
                # The keys row and charge row retain their layer order, as
                # does the adjacent achievement glyph after the charge row.
                reversed_rows = [quads[0], quads[1], quads[3], quads[2]]
                self.assertEqual(
                    self.make(reversed_rows, character=character)["reason"],
                    "unexpected_layer_order")
                early_mark = [quads[0], quads[1], quads[2], achievement, quads[3]]
                self.assertEqual(
                    self.make(early_mark, character=character)["reason"],
                    "unexpected_layer_order")
                # Final visible RGB must match the exact frame palette.
                trace, rgb = self.trace_for(quads)
                crop = _CROPS[special_frame]
                pixel = None
                for y in range(16):
                    for x in range(16):
                        if self.image[crop[1] + y, crop[0] + x, 3] == 255:
                            pixel = (40 + 2 * x, 154 + 2 * y)
                            break
                    if pixel is not None:
                        break
                offset = (pixel[1] * 854 + pixel[0]) * 3
                tampered = bytearray(rgb)
                tampered[offset] ^= 1
                self.assertEqual(
                    self.inspect(trace, rgb=bytes(tampered),
                                 character=character)["reason"],
                    "final_rgb_mismatch")
        # Other characters have no fourth-row slot, including normal and
        # character 21/25 layouts.
        for character in (0, 21, 25):
            with self.subTest(character=character):
                bomb = 16 if character == 25 else 2
                wrong = self.make([
                    (0, _box(character, 0)), (bomb, _box(character, 1)),
                    (1, _box(character, 2)),
                    (12, (40, 154, 72, 186))], character=character)
                self.assertEqual(wrong["reason"], "outside_resource_layout")

    def test_duplicate_missing_and_wrong_placement_are_rejected(self):
        quadset = [(0, _box(0, 0)), (2, _box(0, 1)), (1, _box(0, 2))]
        duplicate = self.make(quadset + [(0, _box(0, 0))])
        self.assertEqual(duplicate["reason"], "duplicate_tile")
        missing = self.make(quadset[:2])
        self.assertEqual(missing["reason"], "missing_row")
        shifted = self.make([(0, (41, 88, 73, 120)), *quadset[1:]])
        self.assertEqual(shifted["reason"], "outside_resource_layout")
        wrong_frame = self.make([(1, _box(0, 0)), *quadset[1:]])
        self.assertEqual(wrong_frame["reason"], "unsupported_frame")
        # Compact boxes do not match the default spacing.
        compact = self.make([
            (0, (40, 88, 72, 120)), (2, (40, 110, 72, 142)),
            (1, (40, 132, 72, 164))])
        self.assertEqual(compact["reason"], "outside_resource_layout")

    def test_all_opaque_pixels_must_match_final_rgb(self):
        quads = [(0, _box(0, 0)), (2, _box(0, 1)), (1, _box(0, 2))]
        # Locate the first opaque texel of frame 0 and alter one final RGB byte.
        pixel = None
        for y in range(16):
            for x in range(16):
                if self.image[y, x, 3] == 255:
                    pixel = (40 + 2 * x, 88 + 2 * y)
                    break
            if pixel is not None:
                break
        offset = (pixel[1] * 854 + pixel[0]) * 3
        trace, rgb = self.trace_for(quads)
        tampered = bytearray(rgb)
        tampered[offset] ^= 1
        self.assertEqual(
            self.inspect(trace, rgb=bytes(tampered))["reason"],
            "final_rgb_mismatch")
        # Changing only a semi-transparent pixel remains a candidate.
        semi = (40 + 2 * 14, 88 + 2 * 14)
        semi_offset = (semi[1] * 854 + semi[0]) * 3
        tampered = bytearray(rgb)
        tampered[semi_offset] ^= 1
        self.assertEqual(
            self.inspect(trace, rgb=bytes(tampered))["status"], "candidate")
        # Occluding an unrelated atlas icon opaque pixel is also rejected.
        quads_extra = quads + [(5, (48, 168, 80, 200))]
        trace, rgb = self.trace_for(quads_extra)
        crop = _CROPS[5]
        ox = oy = None
        for ty in range(16):
            for tx in range(16):
                if self.image[crop[1] + ty, crop[0] + tx, 3] == 255:
                    ox, oy = 48 + 2 * tx, 168 + 2 * ty
                    break
            if ox is not None:
                break
        occlusion = bytearray(rgb)
        offset = (oy * 854 + ox) * 3
        occlusion[offset] ^= 1
        self.assertEqual(
            self.inspect(trace, rgb=bytes(occlusion))["reason"],
            "final_rgb_mismatch")

    def test_upload_identity_and_texture_raw_payload_are_checked(self):
        quads = [(0, _box(0, 0)), (2, _box(0, 1)), (1, _box(0, 2))]
        trace, rgb = self.trace_for(quads)
        for reason, uploads in (
            ("unknown_upload", {}),
            ("invalid_upload", {self.key: []}),
            ("ambiguous_upload", {self.key: [_SHEET, "gfx/ui/other.png"]}),
            ("upload_mismatch", {self.key: ["gfx/ui/other.png"]}),
        ):
            with self.subTest(reason=reason):
                self.assertEqual(
                    self.inspect(trace, uploads=uploads, rgb=rgb)["reason"],
                    reason)
        other_raw = bytes([1]) * len(self.raw)
        alias_draw = _trace(
            [(1113, _OTHER_TEX, [v for f, b in quads for v in _quad(f, b)])],
            texture=_OTHER_TEX, raw=other_raw)
        alias_draws = draw_groups(alias_draw)
        # A different upload claimed to alias the sheet is rejected.
        self.assertEqual(
            self.inspect(
                alias_draw, draws=alias_draws, rgb=rgb,
                uploads={**self.uploads,
                         (*_ATLAS, digest(other_raw)): [_SHEET]})["reason"],
            "upload_mismatch")
        good_draws = draw_groups(trace)
        altered = bytearray(self.raw)
        altered[0] ^= 1
        tampered_trace = _trace(
            [(1113, _TEX, [v for f, b in quads for v in _quad(f, b)])],
            raw=bytes(altered))
        self.assertEqual(
            self.inspect(tampered_trace, draws=good_draws, rgb=rgb)["reason"],
            "upload_mismatch")
        # Saved=0 leaves no raw payload for the opaque check.
        no_raw = _trace(
            [(1113, _TEX, [v for f, b in quads for v in _quad(f, b)])],
            raw=b"", saved=0)
        draws = draw_groups(no_raw)
        draws = deepcopy(draws)
        draws[0]["samplers"]["0"].update(
            width=128, height=128, rgba_sha256=self.key[2])
        self.assertEqual(
            self.inspect(no_raw, draws=draws, rgb=rgb)["reason"],
            "missing_upload")

    def test_program_projection_geometry_and_inventory_rejections(self):
        quads = [(0, _box(0, 0)), (2, _box(0, 1)), (1, _box(0, 2))]
        trace, rgb = self.trace_for(quads)
        self.assertEqual(self.inspect(trace, rgb=rgb)["status"], "candidate")
        bad_matrix = list(_PROJECTION)
        bad_matrix[0] = 2 / 480
        self.assertEqual(self.make(
            quads, transform=tuple(bad_matrix), rgb_image=None)["reason"],
            "unsupported_projection")
        self.assertEqual(self.make(quads, viewport=(800, 480))["reason"],
                         "unsupported_viewport")
        self.assertEqual(self.make(quads, attrs=[(0, b"Position")])["reason"],
                         "unsupported_program")
        self.assertEqual(self.make(quads, stages=(
            (0x8B31, b"other"), (0x8B30, b"fs")))["reason"],
            "unsupported_program")
        self.assertEqual(self.make(quads, duplicate_uniform=True)["reason"],
                         "duplicate_uniform")
        self.assertEqual(self.make(quads, extra_sampler=True)["reason"],
                         "mixed_draw")
        unknown = _trace([(1113, _TEX, _quad(0, _box(0, 0), crop=(0, 64, 16, 80)))],
                         raw=self.raw)
        self.assertEqual(self.inspect(unknown, rgb=rgb)["reason"],
                         "unknown_crop")
        bad_quad = [(pos, (uv[0] + 0.0001, uv[1]))
                    for pos, uv in _quad(0, _box(0, 0))]
        self.assertEqual(self.make(
            [], batches=[(1113, _TEX, bad_quad)])["reason"], "invalid_quad")
        odd = _quad(0, _box(0, 0))[:3]
        odd_trace = _trace([(1113, _TEX, odd)], raw=self.raw)
        self.assertEqual(self.inspect(odd_trace, rgb=rgb)["reason"],
                         "invalid_vertex_layout")
        self.assertEqual(self.make(
            [], batches=[(1113, _OTHER_TEX, _quad(0, _box(0, 0)))],
            texture=_OTHER_TEX, raw=bytes([2]) * len(self.raw))["reason"],
            "no_resource_draws")

        draws = draw_groups(trace)
        self.assertEqual(self.inspect(trace, draws=draws[:0], rgb=rgb)["reason"],
                         "draw_inventory_mismatch")
        tampered = deepcopy(draws)
        tampered[0]["triangles"] = 1
        self.assertEqual(self.inspect(trace, draws=tampered, rgb=rgb)["reason"],
                         "draw_inventory_mismatch")
        tampered = deepcopy(draws)
        tampered[0]["id"] = "draw-9"
        self.assertEqual(self.inspect(trace, draws=tampered, rgb=rgb)["reason"],
                         "draw_inventory_mismatch")

    def test_invalid_arguments_and_index_are_unresolved(self):
        quads = [(0, _box(0, 0)), (2, _box(0, 1)), (1, _box(0, 2))]
        trace, rgb = self.trace_for(quads)
        for character in (True, "18", -1, 41):
            self.assertEqual(
                self.inspect(trace, rgb=rgb, character=character)["reason"],
                "invalid_character")
        self.assertEqual(self.inspect(trace, rgb=rgb[:-3])["reason"],
                         "invalid_rgb")
        self.assertEqual(self.inspect(trace, rgb=bytearray(rgb))["reason"],
                         "invalid_rgb")
        self.assertEqual(self.inspect(b"IVG1", draws=[], rgb=rgb)["reason"],
                         "invalid_trace")
        for bad in (
            None, {}, {**self.index, "format": "other"},
            {**self.index, "source": "gfx/ui/other.anm2"},
            {**self.index, "sheet": "../hudpickups.png"},
            {**self.index, "upload_key": [128, 64, self.key[2]]},
            {**self.index, "upload_aliases": []},
            {**self.index, "frames": self.index["frames"][:-1]},
            {**self.index, "frames": [(0, 0, 15, 16)] * 17},
            {**self.index, "texture": {**self.index["texture"],
                                       "path": "resources/gfx/ui/hudpickups.png"}},
        ):
            with self.subTest(index=bad):
                self.assertEqual(
                    self.inspect(trace, rgb=rgb, index=bad)["reason"],
                    "invalid_index")


_REAL_VISUAL = Path(os.environ.get("IV_TEST_VISUAL", ""))
_REAL_GAME = Path(os.environ.get("IV_TEST_GAME", "."))


@unittest.skipUnless(bool(os.environ.get("IV_TEST_GAME"))
                     and _REAL_VISUAL.is_file() and _REAL_GAME.is_dir(),
                     "set IV_TEST_GAME (and IV_TEST_VISUAL) for the local game extract")
class _RealInventoryTests(unittest.TestCase):
    def test_verified_real_index(self):
        visual = json.loads(_REAL_VISUAL.read_text(encoding="utf-8"))
        index = resource_icons.resource_index(_REAL_GAME, visual)
        self.assertEqual(index["format"], "iv-resource-index/1")
        self.assertEqual(len(index["frames"]), 17)
