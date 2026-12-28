"""Synthetic and locked-table tests for pocket atlas UV edit candidates."""

from __future__ import annotations

import struct
import unittest
from copy import deepcopy
from unittest import mock

from isaacvision.controlled.capture.graphics import records
from isaacvision.controlled.capture.segment import draw_groups
from isaacvision.controlled.hud import hud_atlas
from isaacvision.controlled.hud.layers import pocket_edits, pocket_layers
from isaacvision.controlled.io import canonical, digest
from isaacvision.controlled.replay.atlas_edits import edited_arrays, uv_edit

_SHEET_SPILLS = "gfx/ui/ui_cardspills.png"
_SHEET_FRONTS = "gfx/ui/ui_cardfronts.png"
_SPILLS_UPLOAD = (64, 64)
_FRONTS_UPLOAD = (32, 32)
_SPILLS_PIXELS = bytes((4, 5, 6, 255)) * (_SPILLS_UPLOAD[0] * _SPILLS_UPLOAD[1])
_FRONTS_PIXELS = bytes((1, 2, 3, 255)) * (_FRONTS_UPLOAD[0] * _FRONTS_UPLOAD[1])
_OTHER_PIXELS = bytes((7, 8, 9, 255)) * (_SPILLS_UPLOAD[0] * _SPILLS_UPLOAD[1])
_KEY_SPILLS = (*_SPILLS_UPLOAD, digest(_SPILLS_PIXELS))
_KEY_FRONTS = (*_FRONTS_UPLOAD, digest(_FRONTS_PIXELS))
_TRUSTED_SHADERS = (digest(b"vs"), digest(b"fs"))
_ATTRS = [(0, b"Position"), (2, b"TexCoord")]
_DEFAULT = object()
_TEXTURE_FORMAT = (6408, 9728, 9728, 33071, 33071)
_PROJECTION = (
    2 / 427, 0, 0, 0,
    0, 2 / 240, 0, 0,
    0, 0, -0.001, 0,
    -1, -1, 0, 1,
)
_BACK_SLOTS = ["pocket_slot_1", "pocket_slot_2", "pocket_slot_3"]
_SYNTH_SPILLS_CROPS = {
    "0,0,16,16": {"animations": ["HUDSmall"], "sources": ["a"],
                  "slots": _BACK_SLOTS},
    "16,0,32,16": {"animations": ["HUDSmall"], "sources": ["b"],
                   "slots": _BACK_SLOTS},
    "0,16,16,32": {"animations": ["HUDSmall"], "sources": ["c"],
                   "slots": _BACK_SLOTS},
    # Same 16x16 size but only available on the front slot, not the back.
    "32,0,48,16": {"animations": ["HUD"], "sources": ["d"],
                   "slots": ["pocket_slot_0"]},
    "0,32,32,64": {"animations": ["HUD"], "sources": ["e"],
                   "slots": ["pocket_slot_0"]},
    "32,32,64,64": {"animations": ["HUD"], "sources": ["f"],
                    "slots": ["pocket_slot_0"]},
}
_SYNTH_FRONT_CROPS = {
    "0,0,16,24": {"animations": ["00_Front", "CardFronts"], "sources": ["g"],
                  "slots": ["pocket_slot_0"]},
    "16,0,32,24": {"animations": ["01_Alt", "CardFronts"], "sources": ["h"],
                   "slots": ["pocket_slot_0"]},
}

def _words(*values):
    return struct.pack(f"<{len(values)}I", *values)

def _symbol(name):
    return _words(len(name)) + name

def _synthetic_index():
    def sheet(sheet_name, upload, sha, crops):
        return {
            "upload_key": [*upload, sha],
            "upload_aliases": [sheet_name],
            "texture": {
                "size": list(upload),
                "upload_size": list(upload),
                "upload_sha256": sha,
            },
            "crops": deepcopy(crops),
        }

    return {
        "format": "iv-pocket-index/1",
        "sheets": {
            _SHEET_SPILLS: sheet(_SHEET_SPILLS, _SPILLS_UPLOAD,
                                 _KEY_SPILLS[2], _SYNTH_SPILLS_CROPS),
            _SHEET_FRONTS: sheet(_SHEET_FRONTS, _FRONTS_UPLOAD,
                                 _KEY_FRONTS[2], _SYNTH_FRONT_CROPS),
        },
    }

def _quad_vertices(crop, x, y, *, uv_size, width=None, height=None,
                   uv_override=None):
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
        (x0, y0, -1.0), (x0, y1, -1.0), (x1, y0, -1.0),
        (x1, y0, -1.0), (x0, y1, -1.0), (x1, y1, -1.0),
    ]
    return list(zip(positions, uv))

def _flat(*quads):
    return [vertex for quad in quads for vertex in quad]

def _trace(*batches, transform=None, viewport=(854, 480), stages=None,
           attrs=None, texture_format=None, textures=None):
    transform = _PROJECTION if transform is None else transform
    stages = ((0x8B31, b"vs"), (0x8B30, b"fs")) if stages is None else stages
    attrs = _ATTRS if attrs is None else attrs
    fmt = _TEXTURE_FORMAT if texture_format is None else texture_format
    if textures is None:
        textures = (
            (17, _FRONTS_PIXELS, _FRONTS_UPLOAD),
            (18, _SPILLS_PIXELS, _SPILLS_UPLOAD),
            (19, _OTHER_PIXELS, _SPILLS_UPLOAD),
        )
    trace = bytearray(b"IVG1" + b"a" * 64 + struct.pack("<Q", 1))
    trace.extend(_words(ord("P"), 5))
    for stage, source in stages:
        trace.extend(_words(stage, len(source)) + source)
    trace.extend(_words(len(attrs)))
    for slot, name in attrs:
        trace.extend(_words(slot) + _symbol(name))
    for uid, pixels, size in textures:
        trace.extend(_words(ord("T"), uid, *size, *fmt, 1))
        trace.extend(pixels)
    for target, texture_id, vertices in batches:
        trace.extend(_words(ord("S"), target, 0, 0, 0, *viewport,
                            *([0] * 12)))
        trace.extend(_words(ord("U"), 5, 0x8B5C) + _symbol(b"Transform")
                     + struct.pack("<16f", *transform))
        trace.extend(_words(ord("U"), 5, 0x8B5E) + _symbol(b"Texture0")
                     + struct.pack("<II", 0, texture_id) + b"\0" * 56)
        trace.extend(_words(ord("D"), 5, len(vertices)))
        slots = {name: slot for slot, name in attrs}
        if b"Position" in slots:
            trace.extend(_words(slots[b"Position"], 3, 0x1406, 0))
            trace.extend(b"".join(struct.pack("<3f", *pos)
                                  for pos, _ in vertices))
        if b"TexCoord" in slots:
            trace.extend(_words(slots[b"TexCoord"], 2, 0x1406, 0))
            trace.extend(b"".join(struct.pack("<2f", *uv)
                                  for _, uv in vertices))
        trace.extend(_words(0xFFFFFFFF))
    return bytes(trace)

def _draw_data(trace):
    for kind, args in records(trace):
        if kind == "draw":
            return args[1], args[2]
    raise AssertionError("trace has no draw")

def _small_quad(crop=(0, 0, 16, 16), x=395, y=198, *, texture_id=18,
                uv_override=None):
    return (1113, texture_id,
            _quad_vertices(crop, x, y, uv_size=_SPILLS_UPLOAD,
                           uv_override=uv_override))

class _SyntheticPocketEditTests(unittest.TestCase):
    def setUp(self):
        self.index = _synthetic_index()
        self.uploads = {
            _KEY_SPILLS: [_SHEET_SPILLS],
            _KEY_FRONTS: [_SHEET_FRONTS],
        }
        self.enterContext(mock.patch.object(
            pocket_edits, "_INDEX_SHA256",
            digest(canonical(self.index))))
        self.enterContext(mock.patch.object(
            hud_atlas, "SPRITE_SHADER", _TRUSTED_SHADERS))

    def edits(self, trace, *, draws=None, index=_DEFAULT, uploads=None):
        before_trace = bytes(trace)
        draws = draw_groups(trace) if draws is None else draws
        before_draws = deepcopy(draws)
        index = self.index if index is _DEFAULT else index
        uploads = self.uploads if uploads is None else uploads
        result = pocket_edits.pocket_edits(trace, draws, index, uploads)
        self.assertEqual(trace, before_trace)
        self.assertEqual(draws, before_draws)
        self.assertIsInstance(result, dict)
        return result

    def test_back_candidates_are_exact_same_sheet_slot_and_size(self):
        trace = _trace(_small_quad((16, 0, 32, 16)))
        result = self.edits(trace)
        self.assertEqual(list(result), [(0, 0)])
        expected = {
            "pocket-0-0-16-16": [0, 0, 16, 16],
            "pocket-0-16-16-32": [0, 16, 16, 32],
            "pocket-16-0-32-16": [16, 0, 32, 16],
        }
        choices = result[(0, 0)]
        self.assertEqual(list(choices), list(expected))
        self.assertNotIn("pocket-32-0-48-16", choices)
        self.assertNotIn("pocket-0-32-32-64", choices)
        for name, request in choices.items():
            self.assertEqual(request, {
                "uv": [0, 0, 2],
                "size": [64, 64],
                "original": [16, 0, 32, 16],
                "replacement": expected[name],
            })
            self.assertNotIn("label", request)
            edit = uv_edit(request)
            self.assertEqual(edit[:3], (0, 0, 2))
            self.assertEqual(edit[3] == edit[4],
                             request["replacement"] == request["original"])

    def test_front_card_candidates_use_front_sheet_size_and_slot(self):
        trace = _trace((1113, 17, _quad_vertices(
            (16, 0, 32, 24), 388, 210, uv_size=_FRONTS_UPLOAD)))
        result = self.edits(trace)
        self.assertEqual(list(result), [(0, 0)])
        choices = result[(0, 0)]
        self.assertEqual(list(choices), ["pocket-0-0-16-24",
                                         "pocket-16-0-32-24"])
        for request in choices.values():
            self.assertEqual(request["uv"], [0, 0, 2])
            self.assertEqual(request["size"], [32, 32])
            self.assertEqual(request["original"], [16, 0, 32, 24])
            self.assertEqual(uv_edit(request)[:3], (0, 0, 2))

    def test_mixed_size_same_draw_is_addressed_per_primitive(self):
        small = _quad_vertices((0, 0, 16, 16), 395, 198,
                               uv_size=_SPILLS_UPLOAD)
        hud = _quad_vertices((0, 32, 32, 64), 383, 206,
                             uv_size=_SPILLS_UPLOAD)
        trace = _trace((1113, 18, _flat(small, hud)))
        inspected = pocket_layers.inspect_pocket(
            self.index, trace, draw_groups(trace), self.uploads)
        self.assertEqual(inspected["status"], "candidate")
        self.assertEqual([(t["draw"], t["first"], t["slot"]) for t in
                          inspected["tiles"]],
                         [(0, 0, "pocket_slot_1"), (0, 2, "pocket_slot_0")])
        result = self.edits(trace)
        self.assertEqual(list(result), [(0, 0), (0, 2)])
        for request in result[(0, 0)].values():
            self.assertEqual(request["uv"], [0, 0, 2])
            self.assertEqual(request["original"], [0, 0, 16, 16])
            replacement = request["replacement"]
            self.assertEqual((replacement[2] - replacement[0],
                              replacement[3] - replacement[1]), (16, 16))
        for request in result[(0, 2)].values():
            self.assertEqual(request["uv"], [0, 2, 2])
            self.assertEqual(request["original"], [0, 32, 32, 64])
            replacement = request["replacement"]
            self.assertEqual((replacement[2] - replacement[0],
                              replacement[3] - replacement[1]), (32, 32))
        self.assertEqual(len(result[(0, 0)]), 3)
        self.assertEqual(len(result[(0, 2)]), 2)
        vertices, arrays = _draw_data(trace)
        original = arrays[2][3]
        first_edit = uv_edit(result[(0, 0)]["pocket-0-16-16-32"])
        changed = edited_arrays(arrays, vertices, first_edit)[2][3]
        self.assertEqual(changed[:48], first_edit[4])
        self.assertEqual(changed[48:], original[48:])
        second_edit = uv_edit(result[(0, 2)]["pocket-32-32-64-64"])
        changed = edited_arrays(arrays, vertices, second_edit)[2][3]
        self.assertEqual(changed[:48], original[:48])
        self.assertEqual(changed[48:], second_edit[4])

    def test_exact_original_uv_bytes_modes_pixels_and_projection(self):
        good = _trace(_small_quad())
        good_draws = draw_groups(good)
        # A tiny float32-scale UV drift still rounds to the same crop for
        # inspect_pocket's tolerance, but is not the exact recorded byte quad.
        uv = [(0.0 + 1e-5, 0.0 + 1e-5),
              (0.0, 0.25), (0.25, 0.0),
              (0.25, 0.0), (0.0, 0.25), (0.25, 0.25)]
        drifted = _trace(_small_quad(uv_override=uv))
        self.assertEqual(
            pocket_layers.inspect_pocket(
                self.index, drifted, draw_groups(drifted), self.uploads)["status"],
            "candidate")
        self.assertEqual(self.edits(drifted), {})

        bad_format = _trace(_small_quad(),
                            texture_format=(6408, 9729, 9729, 33071, 33071))
        self.assertEqual(
            pocket_layers.inspect_pocket(
                self.index, bad_format, good_draws, self.uploads)["status"],
            "candidate")
        self.assertEqual(self.edits(bad_format, draws=good_draws), {})

        mutated_textures = (
            (17, _FRONTS_PIXELS, _FRONTS_UPLOAD),
            (18, _OTHER_PIXELS, _SPILLS_UPLOAD),
            (19, _OTHER_PIXELS, _SPILLS_UPLOAD),
        )
        bad_pixels = _trace(_small_quad(), textures=mutated_textures)
        self.assertEqual(
            pocket_layers.inspect_pocket(
                self.index, bad_pixels, good_draws, self.uploads)["status"],
            "candidate")
        self.assertEqual(self.edits(bad_pixels, draws=good_draws), {})

        bad_matrix = list(_PROJECTION)
        bad_matrix[0] = 2 / 480
        self.assertEqual(self.edits(_trace(
            _small_quad(), transform=tuple(bad_matrix))), {})
        self.assertEqual(self.edits(_trace(
            _small_quad(), viewport=(800, 480))), {})
        self.assertEqual(self.edits(_trace(
            _small_quad(), stages=((0x8B31, b"other"), (0x8B30, b"fs")))), {})
        self.assertEqual(self.edits(_trace(
            _small_quad(), attrs=[(0, b"Position")])), {})

    def test_misplaced_quads_and_wrong_slots_are_rejected(self):
        # One logical pixel lower/shifted does not project onto the measured box.
        shifted = _trace(_small_quad(x=395, y=199))
        self.assertEqual(self.edits(shifted), {})
        shifted = _trace(_small_quad(x=384, y=206))
        self.assertEqual(self.edits(shifted), {})
        # A 32x32 front crop drawn on the rear slot box is not accepted.
        wrong_slot = _trace((1113, 18, _quad_vertices(
            (0, 32, 32, 64), 395, 198, uv_size=_SPILLS_UPLOAD)))
        self.assertEqual(self.edits(wrong_slot), {})
        # Mixed valid and misplaced quads yield no complete candidates.
        good = _quad_vertices((0, 0, 16, 16), 395, 198,
                              uv_size=_SPILLS_UPLOAD)
        bad = _quad_vertices((0, 32, 32, 64), 395, 198,
                             uv_size=_SPILLS_UPLOAD)
        self.assertEqual(self.edits(_trace((1113, 18, _flat(good, bad)))), {})

    def test_damaged_index_and_choices_validation(self):
        trace = _trace(_small_quad())
        good = self.edits(trace)
        self.assertTrue(good)
        for damaged in (
                {**self.index, "format": "other"},
                {**self.index, "sheets": {}},
                None, {}, [], "bad"):
            with self.subTest(damaged=damaged):
                self.assertEqual(self.edits(trace, index=damaged), {})
                with self.assertRaises(ValueError):
                    pocket_edits.pocket_choices(damaged, {
                        "sheet": _SHEET_SPILLS, "slot": "pocket_slot_1",
                        "crop": [0, 0, 16, 16]})
        mutated = deepcopy(self.index)
        mutated["sheets"][_SHEET_SPILLS]["crops"]["0,0,16,16"]["slots"] = [
            "pocket_slot_0"]
        self.assertEqual(self.edits(trace, index=mutated), {})
        with self.assertRaises(ValueError):
            pocket_edits.pocket_choices(mutated, {
                "sheet": _SHEET_SPILLS, "slot": "pocket_slot_1",
                "crop": [0, 0, 16, 16]})
        # Even with a matching digest, structurally invalid tables are refused.
        broken = deepcopy(self.index)
        broken["sheets"][_SHEET_SPILLS]["crops"]["0,0,16,16"]["slots"] = []
        with mock.patch.object(pocket_edits, "_INDEX_SHA256",
                               digest(canonical(broken))):
            self.assertEqual(self.edits(trace, index=broken), {})
            with self.assertRaises(ValueError):
                pocket_edits.pocket_choices(broken, {
                    "sheet": _SHEET_SPILLS, "slot": "pocket_slot_1",
                    "crop": [0, 0, 16, 16]})
        tile = {"sheet": _SHEET_SPILLS, "slot": "pocket_slot_1",
                "crop": [0, 0, 16, 16]}
        choices = pocket_edits.pocket_choices(self.index, tile)
        self.assertEqual(list(choices), [
            "pocket-0-0-16-16", "pocket-0-16-16-32", "pocket-16-0-32-16"])
        self.assertEqual(choices["pocket-0-0-16-16"], [0, 0, 16, 16])
        for bad_tile in (
                None, {}, {**tile, "sheet": "gfx/ui/other.png"},
                {**tile, "slot": "pocket_slot_0"},
                {**tile, "crop": [32, 0, 48, 16]},
                {**tile, "crop": [0, 0, 32, 32]},
                {**tile, "crop": [0, 0, 16]},
                {**tile, "crop": [16, 0, 0, 16]},
                {**tile, "crop": [0, 0, 16, 16.0]}):
            with self.subTest(bad_tile=bad_tile), self.assertRaises(ValueError):
                pocket_edits.pocket_choices(self.index, bad_tile)

    def test_upload_inventory_and_input_mismatches_are_empty(self):
        trace = _trace(_small_quad())
        draws = draw_groups(trace)
        for uploads in (
                {}, {_KEY_FRONTS: [_SHEET_FRONTS]},
                {_KEY_SPILLS: [], _KEY_FRONTS: [_SHEET_FRONTS]},
                {_KEY_SPILLS: ["gfx/ui/other.png"],
                 _KEY_FRONTS: [_SHEET_FRONTS]},
                {_KEY_SPILLS: [_SHEET_SPILLS, "gfx/ui/other.png"],
                 _KEY_FRONTS: [_SHEET_FRONTS]}):
            with self.subTest(uploads=uploads):
                self.assertEqual(self.edits(trace, uploads=uploads), {})
        normalized = self.edits(trace, uploads={
            _KEY_SPILLS: ["GFX\\UI\\UI_CARDSPILLS.PNG"],
            _KEY_FRONTS: [_SHEET_FRONTS]})
        self.assertEqual(list(normalized), [(0, 0)])
        for bad_draws in (draws[:0], draws + draws,
                          [dict(draws[0], id="draw-9")],
                          [dict(draws[0], triangles=1)],
                          [dict(draws[0], program=99)],
                          [dict(draws[0], target=99)]):
            with self.subTest(bad_draws=bad_draws):
                self.assertEqual(self.edits(trace, draws=bad_draws), {})
        other = _trace((1113, 19, _quad_vertices(
            (0, 0, 16, 16), 395, 198, uv_size=_SPILLS_UPLOAD)))
        self.assertEqual(self.edits(other), {})
        self.assertEqual(pocket_edits.pocket_edits(
            bytearray(trace), draws, self.index, self.uploads), {})
        self.assertEqual(pocket_edits.pocket_edits(
            trace, "bad", self.index, self.uploads), {})
        self.assertEqual(pocket_edits.pocket_edits(
            trace, draws, self.index, []), {})
        self.assertEqual(pocket_edits.pocket_edits(
            b"IVG1", draws, self.index, self.uploads), {})
        self.assertEqual(pocket_edits.pocket_edits(
            trace, [None], self.index, self.uploads), {})
