"""Synthetic and locked-table tests for static heart UV edit candidates."""

import json
import os
import struct
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from isaacvision.controlled.capture.graphics import records
from isaacvision.controlled.capture.segment import draw_groups
from isaacvision.controlled.hud.layers import heart_edits, hearts
from isaacvision.controlled.io import digest
from isaacvision.controlled.replay import materials
from isaacvision.controlled.replay.atlas_edits import edited_arrays, uv_edit

_SOURCE = "gfx/ui/ui_hearts.anm2"
_SHEET = "gfx/ui/ui_hearts.png"
_UPLOAD = (128, 64)
_PIXELS = bytes((7, 11, 13, 255)) * (_UPLOAD[0] * _UPLOAD[1])
_OTHER_PIXELS = bytes((9, 3, 5, 255)) * (_UPLOAD[0] * _UPLOAD[1])
_SYNTH_KEY = (*_UPLOAD, digest(_PIXELS))
_TRUSTED_SHADERS = (digest(b"vs"), digest(b"fs"))
_PROJECTION = (
    2 / 427, 0, 0, 0,
    0, 2 / 240, 0, 0,
    0, 0, -0.001, 0,
    -1, -1, 0, 1,
)
_ATTRS = [(0, b"Position"), (2, b"TexCoord")]
_EXPECTED_CROPS = {
    "BlackHeartFull": (32, 16, 48, 32),
    "BlackHeartHalf": (48, 16, 64, 32),
    "BlueHeartFull": (0, 16, 16, 32),
    "BlueHeartHalf": (16, 16, 32, 32),
    "BoneHeartEmpty": (96, 32, 112, 48),
    "BoneHeartFull": (64, 32, 80, 48),
    "BoneHeartHalf": (80, 32, 96, 48),
    "BrokenCoinHeart": (48, 32, 64, 48),
    "BrokenHeart": (96, 48, 112, 64),
    "CoinEmpty": (96, 0, 112, 16),
    "CoinHeartFull": (80, 0, 96, 16),
    "CoinHeartHalf": (80, 16, 96, 32),
    "CurseHeart": (0, 32, 32, 64),
    "EmptyHeart": (32, 0, 48, 16),
    "GoldHeartOverlay": (64, 16, 80, 32),
    "HolyMantle": (32, 32, 48, 48),
    "RedHeartFull": (0, 0, 16, 16),
    "RedHeartHalf": (16, 0, 32, 16),
    "RottenBoneHeartFull": (64, 48, 80, 64),
    "RottenBoneHeartHalf": (80, 48, 96, 64),
    "RottenHeartFull": (32, 48, 48, 64),
    "RottenHeartHalf": (48, 48, 64, 64),
    "WhiteHeartHalf": (48, 0, 64, 16),
    "WhiteHeartOverlay": (64, 0, 80, 16),
}


def _words(*values):
    return struct.pack(f"<{len(values)}I", *values)


def _symbol(name):
    return _words(len(name)) + name


def _frame(crop):
    left, top, right, bottom = crop
    width, height = right - left, bottom - top
    return (
        f'<Frame XPosition="0" YPosition="0" XPivot="{width // 2}" '
        f'YPivot="{height // 2}" XCrop="{left}" YCrop="{top}" '
        f'Width="{width}" Height="{height}" XScale="100" YScale="100" '
        f'Delay="1" Visible="true" Rotation="0" Interpolated="false"/>'
    )


def _animation(name, crop):
    return (
        f'<Animation Name="{name}" FrameNum="1">'
        f'<RootAnimation>{_frame(crop)}</RootAnimation>'
        f'<LayerAnimations><LayerAnimation LayerId="0" Visible="true">'
        f'{_frame(crop)}</LayerAnimation></LayerAnimations></Animation>'
    )


def _xml(crops):
    nodes = "".join(_animation(name, crop)
                    for name, crop in sorted(crops.items()))
    return (
        '<AnimatedActor><Content>'
        '<Spritesheets><Spritesheet Path="ui_hearts.png" Id="0"/></Spritesheets>'
        '<Layers><Layer Name="Heart" Id="0" SpritesheetId="0"/></Layers>'
        f'</Content><Animations DefaultAnimation="RedHeartFull">{nodes}'
        '</Animations></AnimatedActor>'
    )


def _visual(xml):
    return {
        "format": "iv-visual-candidates/1",
        "actors": [],
        "icons": [],
        "animations": {
            _SOURCE: {
                "sha256": digest(xml.encode("utf-8")),
                "textures": [_SHEET],
                "phases": [[name, 1] for name in sorted(_EXPECTED_CROPS)],
            }
        },
        "textures": {
            _SHEET: {
                "path": "resources-dlc3/gfx/ui/ui_hearts.png",
                "sha256": "a" * 64,
                "size": [112, 64],
                "rgba_sha256": "b" * 64,
                "upload_size": [128, 64],
                "upload_sha256": heart_edits._UPLOAD_SHA256,
            }
        },
        "missing": [],
        "invalid": [],
        "collisions": {},
        "upload_collisions": {},
        "icon_collisions": {},
        "certified": False,
    }


def _quad_vertices(box, x, y, *, width=None, height=None, z=-1.0,
                   uv_override=None):
    left, top, right, bottom = box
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
           stages=None, attrs=None, extra_sampler=False,
           duplicate_uniform=False, texture_format=None,
           texture_pixels=_PIXELS):
    transform = _PROJECTION if transform is None else transform
    stages = ((0x8B31, b"vs"), (0x8B30, b"fs")) if stages is None else stages
    attrs = _ATTRS if attrs is None else attrs
    texture_format = ((6408, 9728, 9728, 33071, 33071)
                      if texture_format is None else texture_format)
    trace = bytearray(b"IVG1" + b"a" * 64 + struct.pack("<Q", 1))
    trace.extend(_words(ord("P"), 5))
    for stage, source in stages:
        trace.extend(_words(stage, len(source)) + source)
    trace.extend(_words(len(attrs)))
    for slot, name in attrs:
        trace.extend(_words(slot) + _symbol(name))
    for uid, pixels in ((17, texture_pixels), (18, _OTHER_PIXELS)):
        trace.extend(_words(ord("T"), uid, *_UPLOAD, *texture_format, 1))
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
        for slot, name in attrs:
            if name == b"Position":
                trace.extend(_words(slot, 3, 0x1406, 0))
                trace.extend(b"".join(struct.pack("<3f", *pos)
                                      for pos, _ in vertices))
            elif name == b"TexCoord":
                trace.extend(_words(slot, 2, 0x1406, 0))
                trace.extend(b"".join(struct.pack("<2f", *uv)
                                      for _, uv in vertices))
        trace.extend(_words(0xFFFFFFFF))
    return bytes(trace)


def _draw_arrays(trace):
    for kind, args in records(trace):
        if kind == "draw":
            return args[1], args[2]
    raise AssertionError("trace has no draw")


class _LockedTableTests(unittest.TestCase):
    def test_locked_measurements_and_crop_table_invariants(self):
        self.assertEqual(
            heart_edits._UPLOAD_KEY,
            (128, 64,
             "4c178a512cc882002ac4b9dc6bfa26f4bcf12a8dec7354cbd8c3c1f2250bc445"))
        self.assertEqual(heart_edits._CROPS, _EXPECTED_CROPS)
        self.assertEqual(len(heart_edits._CROPS), 24)
        sizes = {}
        for box in heart_edits._CROPS.values():
            left, top, right, bottom = box
            self.assertTrue(0 <= left < right <= 112 and 0 <= top < bottom <= 64)
            size = (right - left, bottom - top)
            sizes[size] = sizes.get(size, 0) + 1
        self.assertEqual(sizes, {(16, 16): 23, (32, 32): 1})
        self.assertEqual(heart_edits._BY_SIZE[(16, 16)],
                         tuple(sorted(name for name, box in _EXPECTED_CROPS.items()
                                      if (box[2] - box[0], box[3] - box[1]) == (16, 16))))
        self.assertEqual(heart_edits._BY_SIZE[(32, 32)], ("CurseHeart",))

    def test_crop_table_matches_heart_index(self):
        with TemporaryDirectory() as tmp:
            game = Path(tmp)
            folder = game / "resources-dlc3/gfx/ui"
            folder.mkdir(parents=True)
            xml = _xml(_EXPECTED_CROPS)
            (folder / "ui_hearts.anm2").write_text(xml, encoding="utf-8")
            index = hearts.heart_index(game, _visual(xml))
        self.assertEqual(index["format"], "iv-heart-index/1")
        self.assertEqual(index["upload_key"], heart_edits._UPLOAD_KEY)
        self.assertEqual(index["texture"]["size"], [112, 64])
        self.assertEqual(index["texture"]["upload_size"], [128, 64])
        self.assertEqual(
            {name: tuple(box) for name, box in index["animations"].items()},
            heart_edits._CROPS)


class _CandidateTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch.object(
            heart_edits, "_UPLOAD_KEY", _SYNTH_KEY))
        self.enterContext(mock.patch.object(
            materials, "SPRITE_SHADER", _TRUSTED_SHADERS))

    def candidates(self, trace, draws=None):
        before_trace = bytes(trace)
        draws = draw_groups(trace) if draws is None else draws
        before_draws = deepcopy(draws)
        result = heart_edits.heart_edits(trace, draws)
        self.assertEqual(trace, before_trace)
        self.assertEqual(draws, before_draws)
        self.assertIsInstance(result, dict)
        for key, choices in result.items():
            self.assertIsInstance(key, tuple)
            self.assertEqual(len(key), 2)
            self.assertTrue(all(type(n) is int for n in key))
            self.assertIsInstance(choices, dict)
            for name, request in choices.items():
                self.assertTrue(name.startswith("heart-"))
                self.assertEqual(set(request), {"uv", "size", "original", "replacement"})
                self.assertNotIn("label", request)
        return result

    def test_same_size_candidates_are_per_slot_and_exact(self):
        quads = _flat(
            _quad_vertices((0, 0, 16, 16), 60, 16),
            _quad_vertices((16, 16, 32, 32), 72, 16),
            _quad_vertices((32, 0, 48, 16), 84, 16),
        )
        trace = _trace((1113, 17, quads))
        result = self.candidates(trace)
        self.assertEqual(list(result), [(0, 0), (0, 2), (0, 4)])
        expected = tuple(sorted(
            f"heart-{name}" for name, box in _EXPECTED_CROPS.items()
            if (box[2] - box[0], box[3] - box[1]) == (16, 16)))
        originals = [(0, 0, 16, 16), (16, 16, 32, 32), (32, 0, 48, 16)]
        for crop, key in zip(originals, ((0, 0), (0, 2), (0, 4)), strict=True):
            first = key[1]
            choices = result[key]
            self.assertEqual(tuple(choices), expected)
            self.assertNotIn("heart-CurseHeart", choices)
            self.assertEqual(len(choices), 23)
            for name, request in choices.items():
                animation = name.removeprefix("heart-")
                self.assertEqual(request, {
                    "uv": [0, first, 2],
                    "size": [128, 64],
                    "original": list(crop),
                    "replacement": list(_EXPECTED_CROPS[animation]),
                })
                edit = uv_edit(request)
                self.assertEqual(edit[:3], (0, first, 2))

    def test_curse_heart_only_offers_same_size_32x32_candidate(self):
        trace = _trace((1113, 17, _quad_vertices((0, 32, 32, 64), 52, 8)))
        result = self.candidates(trace)
        self.assertEqual(list(result), [(0, 0)])
        choices = result[(0, 0)]
        self.assertEqual(list(choices), ["heart-CurseHeart"])
        self.assertEqual(choices["heart-CurseHeart"], {
            "uv": [0, 0, 2],
            "size": [128, 64],
            "original": [0, 32, 32, 64],
            "replacement": [0, 32, 32, 64],
        })

    def test_per_slot_edit_changes_only_addressed_quad(self):
        quads = _flat(
            _quad_vertices((0, 0, 16, 16), 60, 16),
            _quad_vertices((0, 0, 16, 16), 72, 16),
            _quad_vertices((0, 0, 16, 16), 84, 16),
        )
        trace = _trace((1113, 17, quads))
        result = self.candidates(trace)
        vertices, arrays = _draw_arrays(trace)
        old = arrays[2][3]
        request = result[(0, 2)]["heart-RedHeartHalf"]
        edit = uv_edit(request)
        updated = edited_arrays(arrays, vertices, edit)
        new = updated[2][3]
        self.assertEqual(new[:48], old[:48])
        self.assertEqual(new[96:], old[96:])
        self.assertNotEqual(new[48:96], old[48:96])
        self.assertEqual(new[48:96], edit[4])
        self.assertEqual(old, arrays[2][3])
        # The first slot's request independently addresses only its own pair.
        first_edit = uv_edit(result[(0, 0)]["heart-BlueHeartFull"])
        first_updated = edited_arrays(arrays, vertices, first_edit)
        first_data = first_updated[2][3]
        self.assertEqual(first_data[:48], first_edit[4])
        self.assertEqual(first_data[48:], old[48:])

    def test_nonstandard_layers_and_malformed_quads_are_skipped(self):
        good = _flat(_quad_vertices((0, 0, 16, 16), 60, 16))
        unknown = _quad_vertices((112, 0, 128, 16), 72, 16)
        malformed_uv = _quad_vertices(
            (0, 0, 16, 16), 60, 16,
            uv_override=[
                (0.0, 0.0), (0.0, 0.25 + 1e-5), (0.125, 0.0),
                (0.125, 0.0), (0.0, 0.25 + 1e-5), (0.125, 0.25),
            ])
        mixed_size = _flat(
            _quad_vertices((0, 0, 16, 16), 60, 16),
            _quad_vertices((0, 32, 32, 64), 52, 8),
        )
        cases = [
            ("mixed standard and unknown", _trace((1113, 17, _flat(good, unknown)))),
            ("mixed sizes", _trace((1113, 17, mixed_size))),
            ("inexact original uv", _trace((1113, 17, malformed_uv))),
            ("half quad", _trace((1113, 17, good[:3]))),
            ("odd vertex count", _trace((1113, 17,
                                         good + [good[0], good[0], good[0]]))),
            ("unsupported stages", _trace(
                (1113, 17, good), stages=((0x8B31, b"other"), (0x8B30, b"fs")))),
            ("reversed stages", _trace(
                (1113, 17, good), stages=((0x8B30, b"fs"), (0x8B31, b"vs")))),
            ("missing texcoord attr", _trace(
                (1113, 17, good), attrs=[(0, b"Position")])),
            ("extra sampler", _trace((1113, 17, good), extra_sampler=True)),
            ("other texture pixels", _trace(
                (1113, 17, good), texture_pixels=_OTHER_PIXELS)),
            ("wrong texture format", _trace(
                (1113, 17, good),
                texture_format=(6408, 9729, 9729, 33071, 33071))),
            ("wrong viewport", _trace((1113, 17, good), viewport=(800, 480))),
            ("duplicate uniform", _trace(
                (1113, 17, good), duplicate_uniform=True)),
        ]
        bad_matrix = list(_PROJECTION)
        bad_matrix[0] = 2 / 240
        cases.append(("wrong projection",
                      _trace((1113, 17, good), transform=tuple(bad_matrix))))
        for label, trace in cases:
            with self.subTest(label=label):
                self.assertEqual(self.candidates(trace), {})

    def test_upload_identity_and_inventory_mismatches_are_skipped(self):
        trace = _trace((1113, 17,
                        _quad_vertices((0, 0, 16, 16), 60, 16)))
        draws = draw_groups(trace)
        # Wrong upload hash/size is not treated as the locked heart atlas.
        wrong = deepcopy(draws)
        wrong[0]["samplers"]["0"]["rgba_sha256"] = "f" * 64
        self.assertEqual(self.candidates(trace, wrong), {})
        wrong = deepcopy(draws)
        wrong[0]["samplers"]["0"]["width"] = 256
        self.assertEqual(self.candidates(trace, wrong), {})
        # Draw inventory disagreements reject the draw.
        for change in ({"triangles": 1}, {"id": "draw-9"},
                       {"program": 99}, {"target": 99}):
            bad = deepcopy(draws)
            bad[0].update(change)
            with self.subTest(change=change):
                self.assertEqual(self.candidates(trace, bad), {})
        self.assertEqual(self.candidates(trace, draws[:0]), {})
        self.assertEqual(self.candidates(trace, draws + draws), {})
        # Explicit malformed trace/draw inputs produce no candidates.
        self.assertEqual(heart_edits.heart_edits(b"IVG1", []), {})
        self.assertEqual(heart_edits.heart_edits(bytearray(trace), draws), {})
        self.assertEqual(heart_edits.heart_edits(trace, "bad"), {})
        self.assertEqual(heart_edits.heart_edits(trace, [None]), {})
        self.assertEqual(heart_edits.heart_edits(
            trace, [{"samplers": "bad"}]), {})

    def test_irrelevant_other_upload_draw_is_ignored(self):
        heart = _quad_vertices((0, 0, 16, 16), 60, 16)
        other = _quad_vertices((0, 0, 16, 16), 60, 16)
        trace = _trace((1113, 18, other), (1113, 17, heart))
        result = self.candidates(trace)
        self.assertEqual(list(result), [(1, 0)])
        self.assertEqual(len(result[(1, 0)]), 23)
        self.assertEqual(self.candidates(_trace((1113, 18, other))), {})


_REAL_VISUAL = Path(os.environ.get("IV_TEST_VISUAL", ""))
_REAL_GAME = Path(os.environ.get("IV_TEST_GAME", "."))


@unittest.skipUnless(bool(os.environ.get("IV_TEST_GAME"))
                     and _REAL_VISUAL.is_file() and _REAL_GAME.is_dir(),
                     "set IV_TEST_GAME (and IV_TEST_VISUAL) for the local game extract")
class _RealAtlasTests(unittest.TestCase):
    def test_real_heart_index_matches_locked_table(self):
        visual = json.loads(_REAL_VISUAL.read_text(encoding="utf-8"))
        index = hearts.heart_index(_REAL_GAME, visual)
        self.assertEqual(index["upload_key"], heart_edits._UPLOAD_KEY)
        self.assertEqual(index["texture"]["size"], [112, 64])
        self.assertEqual(
            {name: tuple(box) for name, box in index["animations"].items()},
            heart_edits._CROPS)
