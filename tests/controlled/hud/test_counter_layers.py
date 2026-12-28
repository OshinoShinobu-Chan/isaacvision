"""Synthetic BMF3 and IVG1 tests for HUD resource counter verification."""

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

from PIL import Image

from isaacvision.controlled.capture.segment import draw_groups
from isaacvision.controlled.hud.layers import counter_layers
from isaacvision.controlled.io import digest
from isaacvision.controlled.replay import materials
from isaacvision.controlled.visual.assets import upload_index

_SHEET = "font/pftempestasevencondensed_0.png"
_PNG = "resources/font/pftempestasevencondensed_0.png"
_FNT_PATH = "resources/font/pftempestasevencondensed.fnt"
_PROJECTION = (
    2 / 427, 0, 0, 0,
    0, 2 / 240, 0, 0,
    0, 0, -0.001, 0,
    -1, -1, 0, 1,
)
_CHAR = struct.Struct("<I4H3h2B")
_DEFAULT = object()
_ATLAS = (512, 256)
_TRUSTED_STAGES = ((0x8B31, b"vs"), (0x8B30, b"fs"))
_TRUSTED_ATTRS = ((0, b"Position"), (1, b"Color"), (2, b"TexCoord"))


def _words(*values):
    return struct.pack(f"<{len(values)}I", *values)


def _symbol(name):
    return _words(len(name)) + name


def _bmf(glyphs: dict[int, tuple[int, int, int, int, int, int, int]]) -> bytes:
    blocks = [
        (1, b"info"),
        (2, (b"\x0d\x00\x00\x00" + b"\x00\x02\x00\x01"
             + b"\x01\x00" + b"\x00" * 5)),
        (3, b"pftempestasevencondensed_0.png\0"),
    ]
    raw_chars = b"".join(
        _CHAR.pack(code, *values, 0, 0) for code, values in sorted(glyphs.items())
    )
    blocks.append((4, raw_chars))
    out = bytearray(b"BMF\x03")
    for kind, block in blocks:
        out.extend(struct.pack("<BI", kind, len(block)))
        out.extend(block)
    return bytes(out)


def _quad_vertices(box, crop, *, z=-1.04):
    left, top, right, bottom = box
    l, t, r, b = crop
    width, height = _ATLAS
    u0, u1, v0, v1 = l / width, r / width, t / height, b / height
    positions = [
        (left / 2, top / 2, z), (left / 2, bottom / 2, z),
        (right / 2, top / 2, z), (right / 2, top / 2, z),
        (left / 2, bottom / 2, z), (right / 2, bottom / 2, z),
    ]
    texels = [(u0, v0), (u0, v1), (u1, v0), (u1, v0), (u0, v1), (u1, v1)]
    return list(zip(positions, texels))


class _CounterTestsBase(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        self.game = Path(tmp)
        font_dir = self.game / "resources/font"
        font_dir.mkdir(parents=True)
        glyphs = {}
        for index, digit in enumerate("0123456789"):
            width = 11 if digit == "1" else 13
            glyphs[ord(digit)] = (10 + 20 * index, 10, width, 15, -3, 1,
                                  4 if digit == "1" else 6)
        glyphs[ord("A")] = (220, 10, 13, 15, -3, 1, 6)
        (font_dir / "pftempestasevencondensed.fnt").write_bytes(_bmf(glyphs))
        self.image = Image.new("RGBA", _ATLAS, (0, 0, 0, 0))
        buffer = BytesIO()
        self.image.save(buffer, "PNG")
        self.png_bytes = buffer.getvalue()
        (font_dir / "pftempestasevencondensed_0.png").write_bytes(self.png_bytes)
        self.rgba_bytes = self.image.convert("RGBA").tobytes()
        self.rgba_sha = digest(self.rgba_bytes)
        self.visual = {
            "format": "iv-visual-candidates/1",
            "textures": {
                _SHEET: {
                    "path": _PNG,
                    "sha256": digest(self.png_bytes),
                    "size": list(_ATLAS),
                    "rgba_sha256": self.rgba_sha,
                    "upload_size": list(_ATLAS),
                    "upload_sha256": self.rgba_sha,
                },
            },
            "animations": {},
            "actors": [],
            "icons": [],
            "missing": [],
            "invalid": [],
            "collisions": {},
            "upload_collisions": {},
            "icon_collisions": {},
            "certified": False,
        }
        self.index = counter_layers.counter_index(self.game, self.visual)
        self.upload_key = (512, 256, self.rgba_sha)
        self.uploads = upload_index(self.visual)
        self.enterContext(mock.patch.object(
            materials, "SURFACE_SHADER", (digest(b"vs"), digest(b"fs"))))
        self.letter_crop = (220, 10, 233, 25)

    def row_quads(self, text, row_idx=0, *, spacing=None, base_z=-1.04,
                  row_top=None):
        layout = self.index["layout"]
        if spacing is None:
            spacing = layout["spacing"]
        top = layout["top"] + spacing * row_idx if row_top is None else row_top
        cursor = 0
        first_xoff = None
        quads = []
        for column, char in enumerate(text):
            gx, gy, width, height, xoff, _yoff, advance = self.index["glyphs"][char]
            if first_xoff is None:
                first_xoff = xoff
            left = layout["x"] + 2 * (cursor + xoff - first_xoff)
            quads.append({
                "char": char,
                "crop": (gx, gy, gx + width, gy + height),
                "box": (left, top, left + 2 * width, top + 2 * height),
                "z": base_z - 0.03 * row_idx - 0.01 * column,
            })
            cursor += advance
        return quads

    def vertices(self, quads):
        result = []
        for quad in quads:
            result.extend(_quad_vertices(
                quad["box"], quad["crop"], z=quad.get("z", -1.04)))
        return result

    def trace(self, batches, *, stages=_TRUSTED_STAGES, attrs=_TRUSTED_ATTRS,
              extra_textures=()):
        trace = bytearray(b"IVG1" + b"a" * 64 + struct.pack("<Q", 1))
        trace.extend(_words(ord("P"), 5))
        for stage, source in stages:
            trace.extend(_words(stage, len(source)) + source)
        trace.extend(_words(len(attrs)))
        for slot, name in attrs:
            trace.extend(_words(slot) + _symbol(name))
        trace.extend(_words(ord("T"), 1079, *_ATLAS, 0x8058, 0, 0, 0, 0, 1))
        trace.extend(self.rgba_bytes)
        for uid, width, height, raw in extra_textures:
            saved = 0 if raw is None else 1
            trace.extend(_words(ord("T"), uid, width, height, 0x8058,
                                0, 0, 0, 0, saved))
            if raw is not None:
                trace.extend(raw)
        for batch in batches:
            target = batch.get("target", 7)
            viewport = batch.get("viewport", (854, 480))
            trace.extend(_words(ord("S"), target, 0, 0, 0, *viewport,
                                *([0] * 12)))
            transform = batch.get("transform", _PROJECTION)
            trace.extend(_words(ord("U"), 5, 0x8B5C) + _symbol(b"Transform")
                         + struct.pack("<16f", *transform))
            texture = batch.get("texture", 1079)
            trace.extend(_words(ord("U"), 5, 0x8B5E) + _symbol(b"Texture0")
                         + struct.pack("<II", 0, texture) + b"\0" * 56)
            if batch.get("extra_sampler"):
                trace.extend(_words(ord("U"), 5, 0x8B5E) + _symbol(b"Texture1")
                             + struct.pack("<II", 1, texture) + b"\0" * 56)
            if batch.get("duplicate_uniform"):
                trace.extend(_words(ord("U"), 5, 0x8B5C) + _symbol(b"Transform")
                             + struct.pack("<16f", *transform))
            vertices = batch["vertices"]
            trace.extend(_words(ord("D"), 5, len(vertices)))
            for slot, name in attrs:
                if name == b"Position":
                    trace.extend(_words(slot, 3, 0x1406, 0))
                    trace.extend(b"".join(
                        struct.pack("<3f", *point) for point, _ in vertices))
                elif name == b"TexCoord":
                    trace.extend(_words(slot, 2, 0x1406, 0))
                    trace.extend(b"".join(
                        struct.pack("<2f", *texel) for _, texel in vertices))
                elif name == b"Color":
                    if batch.get("omit_color"):
                        continue
                    color = batch.get("color", (1.0, 1.0, 1.0, 1.0))
                    colors = batch.get("colors", [color] * len(vertices))
                    trace.extend(_words(slot, 4, 0x1406, 0))
                    trace.extend(b"".join(
                        struct.pack("<4f", *value) for value in colors))
            if batch.get("extra_array") is not None:
                slot, dim, kind, norm, raw = batch["extra_array"]
                trace.extend(_words(slot, dim, kind, norm) + raw)
            trace.extend(_words(0xFFFFFFFF))
        return bytes(trace)

    def inspect(self, trace, *, character=0, draws=None, uploads=None,
                index=_DEFAULT):
        if draws is None:
            draws = draw_groups(trace)
        if uploads is None:
            uploads = self.uploads
        if index is _DEFAULT:
            index = self.index
        result = counter_layers.inspect_counters(
            index, trace, draws, uploads, character)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        self.assertIn(result["status"], ("candidate", "unresolved"))
        self.assertIsInstance(result["reason"], str)
        self.assertTrue(result["reason"])
        self.assertIsInstance(result["rows"], list)
        return result


class _CounterIndexTests(_CounterTestsBase):
    def test_index_is_verified_deterministic_and_json_compatible(self):
        before = deepcopy(self.visual)
        index = counter_layers.counter_index(self.game, self.visual)
        self.assertEqual(self.visual, before)
        self.assertEqual(index, counter_layers.counter_index(self.game, self.visual))
        self.assertEqual(json.loads(json.dumps(index, allow_nan=False)), index)
        self.assertEqual(index["format"], "iv-counter-index/1")
        self.assertEqual(index["sheet"], _SHEET)
        self.assertEqual(index["upload_key"], list(self.upload_key))
        self.assertEqual(index["upload_aliases"], [_SHEET])
        self.assertEqual(set(index["glyphs"]), set("0123456789"))
        self.assertEqual(index["layout"]["x"], 66)
        self.assertEqual(index["layout"]["top"], 92)
        self.assertEqual(index["layout"]["spacing"], 24)
        self.assertEqual(index["layout"]["compact_spacing"], 22)

    def test_normalized_keys_and_upload_collisions_are_retained(self):
        visual = deepcopy(self.visual)
        meta = visual["textures"].pop(_SHEET)
        visual["textures"]["FONT\\PFTEMPESTASEVENCONDENSED_0.PNG"] = meta
        visual["upload_collisions"] = {
            f"512x256:{self.rgba_sha}": [_SHEET, "font/other.png"],
        }
        index = counter_layers.counter_index(self.game, visual)
        self.assertEqual(index["upload_aliases"], ["font/other.png", _SHEET])

    def test_invalid_manifest_sources_and_font_raise(self):
        with self.assertRaises(ValueError):
            counter_layers.counter_index(str(self.game), self.visual)
        with self.assertRaises(ValueError):
            counter_layers.counter_index(self.game, {})
        bad = deepcopy(self.visual)
        bad["textures"].pop(_SHEET)
        with self.assertRaises(ValueError):
            counter_layers.counter_index(self.game, bad)
        bad = deepcopy(self.visual)
        bad["textures"][_SHEET]["upload_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            counter_layers.counter_index(self.game, bad)
        bad = deepcopy(self.visual)
        bad["textures"][_SHEET]["path"] = "resources/font/other.png"
        with self.assertRaises(ValueError):
            counter_layers.counter_index(self.game, bad)
        path = self.game / _PNG
        raw = path.read_bytes()
        path.write_bytes(raw + b"x")
        with self.assertRaises(ValueError):
            counter_layers.counter_index(self.game, self.visual)
        path.write_bytes(raw)
        self.assertEqual(counter_layers.counter_index(self.game, self.visual),
                         self.index)
        fnt = self.game / _FNT_PATH
        saved = fnt.read_bytes()
        fnt.unlink()
        with self.assertRaises(FileNotFoundError):
            counter_layers.counter_index(self.game, self.visual)
        fnt.write_bytes(b"not a bmf")
        with self.assertRaises(ValueError):
            counter_layers.counter_index(self.game, self.visual)
        fnt.write_bytes(saved)


class _InspectCounterTests(_CounterTestsBase):
    def test_valid_normal_rows_with_exact_advance_and_box(self):
        rows = [self.row_quads("01", 0),
                self.row_quads("54", 1),
                self.row_quads("19", 2)]
        trace = self.trace([{"vertices": self.vertices(row)} for row in rows])
        result = self.inspect(trace)
        self.assertEqual(result["status"], "candidate")
        self.assertEqual(result["rows"], [
            {"field": "coins", "text": "01", "value": 1, "draw": 0,
             "first": 0, "count": 4, "box_px": [66, 92, 100, 122]},
            {"field": "bombs", "text": "54", "value": 54, "draw": 1,
             "first": 0, "count": 4, "box_px": [66, 116, 104, 146]},
            {"field": "keys", "text": "19", "value": 19, "draw": 2,
             "first": 0, "count": 4, "box_px": [66, 140, 100, 170]},
        ])

    def test_character_specific_layouts_and_single_poop_digit(self):
        compact_rows = [self.row_quads("00", 0, spacing=22),
                        self.row_quads("01", 1, spacing=22),
                        self.row_quads("00", 2, spacing=22),
                        self.row_quads("12", 3, spacing=22)]
        compact = self.trace([
            {"vertices": self.vertices(row)} for row in compact_rows])
        for character, field in (
                (18, "character_specific.soul_charges"),
                (36, "character_specific.blood_charges")):
            with self.subTest(character=character):
                result = self.inspect(compact, character=character)
                self.assertEqual(result["status"], "candidate")
                self.assertEqual([row["field"] for row in result["rows"]], [
                    "coins", "bombs", "keys", field])
                self.assertEqual(result["rows"][3]["box_px"],
                                 [66, 158, 100, 188])
        poop_rows = [self.row_quads("05", 0),
                     self.row_quads("7", 1),
                     self.row_quads("12", 2)]
        poop = self.trace([
            {"vertices": self.vertices(row)} for row in poop_rows])
        result = self.inspect(poop, character=25)
        self.assertEqual(result["status"], "candidate")
        self.assertEqual(result["rows"], [
            {"field": "coins", "text": "05", "value": 5, "draw": 0,
             "first": 0, "count": 4, "box_px": [66, 92, 104, 122]},
            {"field": "character_specific.poop_mana", "text": "7",
             "value": 7, "draw": 1, "first": 0, "count": 2,
             "box_px": [66, 116, 92, 146]},
            {"field": "keys", "text": "12", "value": 12, "draw": 2,
             "first": 0, "count": 4, "box_px": [66, 140, 100, 170]},
        ])
        for character in (None, 0, 21, 40):
            with self.subTest(character=character):
                normal = self.trace([{"vertices": self.vertices(row)} for row in (
                    self.row_quads("00", 0), self.row_quads("00", 1),
                    self.row_quads("00", 2))])
                self.assertEqual(self.inspect(normal, character=character)["status"],
                                 "candidate")
        for character in (True, "18", -1, 41):
            with self.subTest(character=character):
                self.assertEqual(self.inspect(compact, character=character)["reason"],
                                 "invalid_character")

    def test_other_text_outside_resource_area_is_ignored(self):
        rows = [self.row_quads("00", 0), self.row_quads("01", 1),
                self.row_quads("00", 2)]
        letter = _quad_vertices((66, 426, 92, 456), self.letter_crop, z=-1.1)
        trace = self.trace([
            {"vertices": self.vertices(rows[0])},
            {"vertices": letter},
            {"vertices": self.vertices(rows[1])},
            {"vertices": self.vertices(rows[2])},
        ])
        result = self.inspect(trace)
        self.assertEqual(result["status"], "candidate")
        self.assertEqual([row["draw"] for row in result["rows"]], [0, 2, 3])

    def test_wrong_row_position_and_compact_layout_are_rejected(self):
        base = [self.row_quads("00", 0), self.row_quads("01", 1),
                self.row_quads("00", 2)]
        shifted = deepcopy(base)
        for quad in shifted[0]:
            quad["box"] = tuple(
                v + (0, 1, 0, 1)[i] for i, v in enumerate(quad["box"]))
        trace = self.trace([{"vertices": self.vertices(row)} for row in shifted])
        self.assertEqual(self.inspect(trace)["reason"], "wrong_row")
        shifted = deepcopy(base)
        box = shifted[0][1]["box"]
        shifted[0][1]["box"] = (box[0] + 2, box[1], box[2] + 2, box[3])
        trace = self.trace([{"vertices": self.vertices(row)} for row in shifted])
        self.assertEqual(self.inspect(trace)["reason"], "misplaced_glyph")
        compact = [self.row_quads("00", 0, spacing=22),
                   self.row_quads("01", 1, spacing=22),
                   self.row_quads("00", 2, spacing=22),
                   self.row_quads("00", 3, spacing=22)]
        trace = self.trace([{"vertices": self.vertices(row)} for row in compact])
        self.assertEqual(self.inspect(trace, character=18)["status"], "candidate")
        self.assertEqual(self.inspect(trace, character=0)["reason"], "wrong_row")

    def test_unknown_character_and_misplaced_overlap(self):
        row = self.row_quads("00", 0)
        row[1]["crop"] = self.letter_crop
        trace = self.trace([
            {"vertices": self.vertices(row)},
            {"vertices": self.vertices(self.row_quads("01", 1))},
            {"vertices": self.vertices(self.row_quads("00", 2))},
        ])
        self.assertEqual(self.inspect(trace)["reason"], "unknown_character")
        row = self.row_quads("00", 0)
        box = row[1]["box"]
        row[1]["box"] = (box[0] - 2, box[1], box[2] - 2, box[3])
        trace = self.trace([
            {"vertices": self.vertices(row)},
            {"vertices": self.vertices(self.row_quads("01", 1))},
            {"vertices": self.vertices(self.row_quads("00", 2))},
        ])
        self.assertEqual(self.inspect(trace)["reason"], "misplaced_glyph")

    def test_incomplete_extra_duplicate_and_mixed_rows_are_rejected(self):
        rows = [self.row_quads("00", 0), self.row_quads("01", 1),
                self.row_quads("00", 2)]
        incomplete = self.trace([
            {"vertices": self.vertices(rows[0][:1])},
            {"vertices": self.vertices(rows[1])},
            {"vertices": self.vertices(rows[2])},
        ])
        self.assertEqual(self.inspect(incomplete)["reason"], "incomplete_row")
        half = self.vertices(rows[0])[:3]
        half_trace = self.trace([
            {"vertices": half},
            {"vertices": self.vertices(rows[1])},
            {"vertices": self.vertices(rows[2])},
        ])
        self.assertEqual(self.inspect(half_trace)["reason"],
                         "invalid_vertex_layout")
        extra_quads = rows[0] + self.row_quads("0", 0)[:1]
        extra_quads[-1]["box"] = (90, 92, 116, 122)
        extra = self.trace([
            {"vertices": self.vertices(extra_quads)},
            {"vertices": self.vertices(rows[1])},
            {"vertices": self.vertices(rows[2])},
        ])
        self.assertEqual(self.inspect(extra)["reason"], "extra_glyph")
        duplicate = self.trace([
            {"vertices": self.vertices(rows[0])},
            {"vertices": self.vertices(rows[0])},
            {"vertices": self.vertices(rows[1])},
            {"vertices": self.vertices(rows[2])},
        ])
        self.assertEqual(self.inspect(duplicate)["reason"], "duplicate_row")
        missing = self.trace([
            {"vertices": self.vertices(rows[0])},
            {"vertices": self.vertices(rows[1])},
        ])
        self.assertEqual(self.inspect(missing)["reason"], "missing_row")
        letter = _quad_vertices((66, 426, 92, 456), self.letter_crop)
        mixed = self.trace([
            {"vertices": self.vertices(rows[0]) + letter},
            {"vertices": self.vertices(rows[1])},
            {"vertices": self.vertices(rows[2])},
        ])
        self.assertEqual(self.inspect(mixed)["reason"], "mixed_draw")

    def test_hidden_color_viewport_and_target_are_rejected(self):
        rows = [self.row_quads("00", 0), self.row_quads("01", 1),
                self.row_quads("00", 2)]
        for color in ((1.0, 1.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0),
                      (0.5, 0.5, 0.5, 1.0)):
            with self.subTest(color=color):
                trace = self.trace([
                    {"vertices": self.vertices(rows[0]), "color": color},
                    {"vertices": self.vertices(rows[1])},
                    {"vertices": self.vertices(rows[2])},
                ])
                self.assertEqual(self.inspect(trace)["reason"], "invalid_color")
        trace = self.trace([
            {"vertices": self.vertices(rows[0]), "viewport": (800, 480)},
            {"vertices": self.vertices(rows[1])},
            {"vertices": self.vertices(rows[2])},
        ])
        self.assertEqual(self.inspect(trace)["reason"], "unsupported_viewport")
        present = {
            "vertices": _quad_vertices((0, 0, 16, 16), self.letter_crop),
            "target": 0, "texture": 7,
        }
        valid = self.trace([
            {"vertices": self.vertices(rows[0])},
            {"vertices": self.vertices(rows[1])},
            {"vertices": self.vertices(rows[2])},
            present,
        ], extra_textures=[(7, 1024, 512, None)])
        self.assertEqual(self.inspect(valid)["status"], "candidate")
        hidden = self.trace([
            {"vertices": self.vertices(rows[0])},
            {"vertices": self.vertices(rows[1]), "target": 8},
            {"vertices": self.vertices(rows[2])},
            present,
        ], extra_textures=[(7, 1024, 512, None)])
        self.assertEqual(self.inspect(hidden)["reason"], "unsupported_target")
        zero = self.trace([
            {"vertices": self.vertices(rows[0]), "target": 0},
            {"vertices": self.vertices(rows[1])},
            {"vertices": self.vertices(rows[2])},
        ])
        self.assertEqual(self.inspect(zero, draws=[
            {**entry, "target": 0 if index == 0 else entry["target"]}
            for index, entry in enumerate(draw_groups(zero))])["reason"],
            "unsupported_target")

    def test_upload_aliases_and_alternate_key_are_rejected(self):
        trace = self.trace([
            {"vertices": self.vertices(self.row_quads("00", 0))},
            {"vertices": self.vertices(self.row_quads("01", 1))},
            {"vertices": self.vertices(self.row_quads("00", 2))},
        ])
        cases = [
            ("unknown_upload", {}),
            ("invalid_upload", {self.upload_key: []}),
            ("ambiguous_upload", {self.upload_key: [_SHEET, "font/other.png"]}),
            ("upload_mismatch", {self.upload_key: ["font/other.png"]}),
        ]
        for reason, uploads in cases:
            with self.subTest(reason=reason):
                self.assertEqual(self.inspect(trace, uploads=uploads)["reason"],
                                 reason)
        bad_index = deepcopy(self.index)
        bad_index["upload_aliases"].append("font/other.png")
        self.assertEqual(self.inspect(trace, index=bad_index)["reason"],
                         "ambiguous_upload")
        other_raw = bytes([1]) + self.rgba_bytes[1:]
        other_key = (512, 256, digest(other_raw))
        rows = [self.row_quads("00", 0), self.row_quads("01", 1),
                self.row_quads("00", 2)]
        alternate = self.trace([
            {"vertices": self.vertices(row), "texture": 1080}
            for row in rows
        ], extra_textures=[(1080, 512, 256, other_raw)])
        uploads = {**self.uploads, other_key: [_SHEET]}
        self.assertEqual(self.inspect(alternate, uploads=uploads)["reason"],
                         "upload_mismatch")

    def test_shader_projection_vertex_layout_and_uniforms_are_rejected(self):
        rows = [self.row_quads("00", 0), self.row_quads("01", 1),
                self.row_quads("00", 2)]
        valid_batches = [{"vertices": self.vertices(row)} for row in rows]
        bad_swapped = ((0x8B30, b"vs"), (0x8B31, b"fs"))
        self.assertEqual(self.inspect(self.trace(
            valid_batches, stages=bad_swapped))["reason"], "unsupported_program")
        self.assertEqual(self.inspect(self.trace(
            valid_batches, stages=((0x8B31, b"other"), (0x8B30, b"fs"))
        ))["reason"], "unsupported_program")
        self.assertEqual(self.inspect(self.trace(
            valid_batches, attrs=((0, b"Position"), (2, b"TexCoord"))
        ))["reason"], "unsupported_program")
        self.assertEqual(self.inspect(self.trace(
            valid_batches, attrs=(*_TRUSTED_ATTRS, (3, b"Extra"))
        ))["reason"], "unsupported_program")
        batches = [{"vertices": self.vertices(rows[0]), "omit_color": True},
                   *valid_batches[1:]]
        self.assertEqual(self.inspect(self.trace(batches))["reason"],
                         "invalid_vertex_layout")
        batches = list(valid_batches)
        batches[0] = {**batches[0], "extra_array": (
            3, 2, 0x1406, 0, b"\0" * (len(batches[0]["vertices"]) * 8))}
        self.assertEqual(self.inspect(self.trace(batches))["reason"],
                         "invalid_vertex_layout")
        bad_matrix = list(_PROJECTION)
        bad_matrix[0] = 2 / 480
        batches = list(valid_batches)
        batches[1] = {**valid_batches[1], "transform": tuple(bad_matrix)}
        self.assertEqual(self.inspect(self.trace(batches))["reason"],
                         "unsupported_projection")
        batches = list(valid_batches)
        batches[0] = {**valid_batches[0], "duplicate_uniform": True}
        self.assertEqual(self.inspect(self.trace(batches))["reason"],
                         "duplicate_uniform")
        batches = list(valid_batches)
        batches[0] = {**valid_batches[0], "extra_sampler": True}
        self.assertEqual(self.inspect(self.trace(batches))["reason"],
                         "mixed_draw")
        trace = self.trace(valid_batches)
        draws = draw_groups(trace)
        draws[0]["samplers"]["0"] = {**draws[0]["samplers"]["0"], "texture": 999}
        self.assertEqual(self.inspect(trace, draws=draws)["reason"],
                         "invalid_sampler")

    def test_invalid_index_draw_inventory_and_trace_are_unresolved(self):
        trace = self.trace([
            {"vertices": self.vertices(self.row_quads("00", 0))},
            {"vertices": self.vertices(self.row_quads("01", 1))},
            {"vertices": self.vertices(self.row_quads("00", 2))},
        ])
        draws = draw_groups(trace)
        self.assertEqual(self.inspect(trace, draws=draws[:2])["reason"],
                         "draw_inventory_mismatch")
        tampered = [dict(draws[0], triangles=1), *draws[1:]]
        self.assertEqual(self.inspect(trace, draws=tampered)["reason"],
                         "draw_inventory_mismatch")
        for bad in (
                None, {}, {**self.index, "format": "other"},
                {**self.index, "upload_key": [512, 256, "bad"]},
                {**self.index, "upload_aliases": []},
                {**self.index, "glyphs": {}},
                {**self.index, "layout": {**self.index["layout"], "top": 90}},
        ):
            with self.subTest(index=bad):
                self.assertEqual(self.inspect(trace, index=bad)["reason"],
                                 "invalid_index")
        self.assertEqual(self.inspect(b"IVG1", draws=[])["reason"],
                         "invalid_trace")
        self.assertEqual(self.inspect(bytearray(trace), draws=draws)["reason"],
                         "invalid_input")
        self.assertEqual(self.inspect(trace, draws=[])["reason"],
                         "draw_inventory_mismatch")
        self.assertEqual(counter_layers.inspect_counters(
            self.index, trace, draws, self.uploads, 0)["status"], "candidate")


_REAL_GAME = Path(os.environ.get("IV_TEST_GAME", "."))


@unittest.skipUnless(bool(os.environ.get("IV_TEST_GAME"))
                     and (_REAL_GAME / _FNT_PATH).is_file()
                     and (_REAL_GAME / _PNG).is_file(),
                     "set IV_TEST_GAME to the local game font extract")
class _RealFontSmokeTests(unittest.TestCase):
    def test_real_game_font_matches_digits_layout_index(self):
        from isaacvision.controlled.hud.layers.digits import load_digits

        table = load_digits(_REAL_GAME)
        self.assertEqual(set(table["templates"]), set(range(100)))
        with Image.open(_REAL_GAME / _PNG) as image:
            rgba = image.convert("RGBA").convert("RGBa").tobytes()
        visual = {
            "textures": {
                _SHEET: {
                    "path": _PNG,
                    "sha256": digest((_REAL_GAME / _PNG).read_bytes()),
                    "size": list(_ATLAS),
                    "rgba_sha256": digest(rgba),
                    "upload_size": list(_ATLAS),
                    "upload_sha256": digest(rgba),
                },
            },
        }
        index = counter_layers.counter_index(_REAL_GAME, visual)
        self.assertEqual(index["glyphs"]["1"][6], 4)
        self.assertEqual(index["glyphs"]["0"][6], 6)
        self.assertEqual(index["layout"]["compact_spacing"], 22)
