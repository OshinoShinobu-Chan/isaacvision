"""Synthetic and local game-resource tests for plain HUD heart templates."""

from __future__ import annotations

import json
import os
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from isaacvision.controlled.hud.layers.heart_templates import (
    heart_templates,
    inspect_plain_hearts,
)
from isaacvision.controlled.hud.layers.hearts import heart_index
from isaacvision.controlled.io import digest
from isaacvision.controlled.visual.assets import upload_index

_SOURCE = "gfx/ui/ui_hearts.anm2"
_SOURCE_PNG = "resources-dlc3/gfx/ui/ui_hearts.png"
_SHEET = "gfx/ui/ui_hearts.png"
_ATLAS = (112, 64)
_UPLOAD = (128, 64)
_CROPS = {
    "RedHeartFull": (0, 0, 16, 16),
    "RedHeartHalf": (16, 0, 32, 16),
    "BlueHeartFull": (0, 16, 16, 32),
    "BlueHeartHalf": (16, 16, 32, 32),
    "BlackHeartFull": (32, 16, 48, 32),
    "BlackHeartHalf": (48, 16, 64, 32),
    "WhiteHeartHalf": (48, 0, 64, 16),
    "EmptyHeart": (32, 0, 48, 16),
    "WhiteHeartOverlay": (64, 0, 80, 16),
    "GoldHeartOverlay": (64, 16, 80, 32),
    "CoinHeartFull": (80, 0, 96, 16),
    "CoinHeartHalf": (80, 16, 96, 32),
    "CoinEmpty": (96, 0, 112, 16),
    "BoneHeartFull": (64, 32, 80, 48),
    "BoneHeartHalf": (80, 32, 96, 48),
    "BoneHeartEmpty": (96, 32, 112, 48),
    "RottenBoneHeartFull": (64, 48, 80, 64),
    "RottenBoneHeartHalf": (80, 48, 96, 64),
    "RottenHeartFull": (32, 48, 48, 64),
    "RottenHeartHalf": (48, 48, 64, 64),
    "BrokenHeart": (96, 48, 112, 64),
    "BrokenCoinHeart": (48, 32, 64, 48),
    "HolyMantle": (32, 32, 48, 48),
    "CurseHeart": (0, 32, 32, 64),
}


def _frame(crop):
    left, top, right, bottom = crop
    width, height = right - left, bottom - top
    return (
        f'<Frame XPosition="0" YPosition="0" XPivot="{width // 2}" '
        f'YPivot="{height // 2}" XCrop="{left}" YCrop="{top}" '
        f'Width="{width}" Height="{height}" XScale="100" YScale="100" '
        'Rotation="0" Delay="1" Visible="true" Interpolated="false"/>'
    )


def _xml(crops=None):
    crops = _CROPS if crops is None else crops
    animations = "".join(
        f'<Animation Name="{name}" FrameNum="1"><RootAnimation>'
        f'{_frame(crop)}</RootAnimation><LayerAnimations>'
        f'<LayerAnimation LayerId="0" Visible="true">{_frame(crop)}'
        '</LayerAnimation></LayerAnimations></Animation>'
        for name, crop in crops.items()
    )
    return (
        '<AnimatedActor><Content><Spritesheets>'
        '<Spritesheet Path="ui_hearts.png" Id="0"/></Spritesheets>'
        '<Layers><Layer Id="0" Name="Heart" SpritesheetId="0"/></Layers>'
        f'</Content><Animations DefaultAnimation="RedHeartFull">{animations}'
        '</Animations></AnimatedActor>'
    )


def _atlas() -> np.ndarray:
    image = np.zeros((_ATLAS[1], _ATLAS[0], 4), dtype=np.uint8)
    for index, (name, crop) in enumerate(_CROPS.items()):
        left, top, right, bottom = crop
        width, height = right - left, bottom - top
        for y in range(height):
            for x in range(width):
                if name == "RedHeartFull":
                    if (1 <= x <= 13 and 1 <= y <= 14
                            and abs(x - 7) + abs(y - 7) <= 9):
                        image[top + y, left + x] = (
                            20 + index,
                            (30 + x * 3) % 256,
                            (40 + y * 5) % 256,
                            255,
                        )
                    elif x == 14 and 3 <= y <= 10:
                        image[top + y, left + x] = (0, 0, 0, 77)
                elif name == "CurseHeart":
                    if 4 <= x <= 27 and 4 <= y <= 27:
                        image[top + y, left + x] = (
                            (18 + x * 5) % 256,
                            (40 + y * 7) % 256,
                            (60 + x + y) % 256,
                            255,
                        )
                else:
                    if 1 <= x <= 12 and 1 <= y <= 12:
                        image[top + y, left + x] = (
                            (index * 11 + x * 3) % 256,
                            (index * 17 + y * 5) % 256,
                            (index * 23 + x + 2 * y) % 256,
                            255,
                        )
                    elif x == 13 and y % 2 == 0:
                        image[top + y, left + x] = (0, 0, 0, 77)
    return image


def _png_bytes(image: np.ndarray) -> bytes:
    out = __import__("io").BytesIO()
    Image.fromarray(image, "RGBA").save(out, "PNG")
    return out.getvalue()


def _premult(image: np.ndarray):
    return Image.fromarray(image, "RGBA").convert("RGBa")


def _padded(image: np.ndarray) -> Image.Image:
    premult = _premult(image)
    result = Image.new("RGBa", _UPLOAD)
    result.paste(premult, (0, 0))
    return result


def _visual(xml: str, png: bytes, image: np.ndarray):
    premult = _premult(image)
    rgba_sha = digest(premult.tobytes())
    upload = _padded(image)
    return {
        "format": "iv-visual-candidates/1",
        "actors": [],
        "icons": [],
        "animations": {
            _SOURCE: {
                "sha256": digest(xml.encode("utf-8")),
                "textures": [_SHEET],
                "phases": [[name, 1] for name in _CROPS],
            }
        },
        "textures": {
            _SHEET: {
                "path": _SOURCE_PNG,
                "sha256": digest(png),
                "size": list(_ATLAS),
                "rgba_sha256": rgba_sha,
                "upload_size": list(_UPLOAD),
                "upload_sha256": digest(upload.tobytes()),
            }
        },
        "missing": [],
        "invalid": [],
        "collisions": {},
        "upload_collisions": {},
        "icon_collisions": {},
        "certified": False,
    }


def _box(column: int):
    return [120 + 24 * column, 32, 152 + 24 * column, 64]


def _tiles(columns=range(3), *, order="right_to_left", draw=30, first=0,
           animation="RedHeartFull"):
    result = []
    cols = list(columns)
    if order == "right_to_left":
        cols = list(reversed(cols))
    for index, column in enumerate(cols):
        result.append({
            "draw": draw,
            "first": first + 2 * index,
            "box_px": _box(column),
            "animations": [animation],
        })
    return result


def _hearts(tiles, status="candidate", reason="ui_hearts_quad_upload_layout_match"):
    return {"status": status, "reason": reason, "tiles": list(tiles)}


def _paint(tiles, templates, *, background=(7, 11, 13)):
    image = np.full((480, 854, 3), background, dtype=np.int32)
    for tile in sorted(tiles, key=lambda item: (item["draw"], item["first"])):
        name = tile["animations"][0]
        entry = templates["animations"][name]
        scaled = np.repeat(np.repeat(entry["premultiplied"], 2, axis=0), 2, axis=1)
        x0, y0, x1, y1 = tile["box_px"]
        view = image[y0:y1, x0:x1]
        alpha = scaled[:, :, 3].astype(np.int32)
        source = scaled[:, :, :3].astype(np.int32)
        active = alpha > 0
        a = alpha[active][:, None]
        view[active] = (
            source[active] * 255 + view[active] * (255 - a) + 127
        ) // 255
    return image.astype(np.uint8).tobytes()


_DEFAULT = object()


class _Fixture(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        self.game = Path(tmp)
        folder = self.game / "resources-dlc3/gfx/ui"
        folder.mkdir(parents=True)
        self.xml = _xml()
        (folder / "ui_hearts.anm2").write_text(self.xml, encoding="utf-8")
        self.image = _atlas()
        self.png = _png_bytes(self.image)
        (self.game / _SOURCE_PNG).write_bytes(self.png)
        self.visual = _visual(self.xml, self.png, self.image)
        self.templates = heart_templates(self.game, self.visual)
        self.uploads = upload_index(self.visual)
        self.blank = bytes((7, 11, 13)) * (854 * 480)

    def paint(self, tiles, **kwargs):
        return _paint(tiles, self.templates, **kwargs)

    def inspect(self, tiles, *, hearts=None, rgb=_DEFAULT, templates=_DEFAULT):
        if hearts is None:
            hearts = _hearts(tiles)
        if rgb is _DEFAULT:
            rgb = self.paint(tiles)
        result = inspect_plain_hearts(
            self.templates if templates is _DEFAULT else templates, hearts, rgb)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        self.assertIn(result["status"], ("candidate", "unresolved"))
        self.assertIsInstance(result["reason"], str)
        self.assertTrue(result["reason"])
        self.assertIsInstance(result["slots"], list)
        if result["status"] == "unresolved":
            self.assertEqual(result["slots"], [])
        return result


class _TemplateLoadTests(_Fixture):
    def test_templates_load_all_24_static_animations_without_copying(self):
        before = {p.relative_to(self.game).as_posix(): digest(p.read_bytes())
                  for p in self.game.rglob("*") if p.is_file()}
        again = heart_templates(self.game, self.visual)
        after = {p.relative_to(self.game).as_posix(): digest(p.read_bytes())
                 for p in self.game.rglob("*") if p.is_file()}
        self.assertEqual(before, after)
        self.assertEqual(again["format"], self.templates["format"])
        self.assertEqual(again["source"], self.templates["source"])
        self.assertEqual(again["upload_key"], self.templates["upload_key"])
        self.assertEqual(set(again["animations"]), set(self.templates["animations"]))
        for name, entry in self.templates["animations"].items():
            other = again["animations"][name]
            for key in ("crop", "size", "foreground_px", "opaque_px",
                        "rgba_sha256", "premultiplied_sha256",
                        "mask_sha256", "signature_sha256"):
                self.assertEqual(other[key], entry[key])
            for key in ("rgba", "premultiplied",
                        "foreground_mask", "opaque_mask"):
                self.assertTrue(np.array_equal(other[key], entry[key]))
        self.assertEqual(self.templates["format"], "iv-heart-templates/1")
        self.assertEqual(len(self.templates["animations"]), 24)
        self.assertEqual(set(self.templates["animations"]), set(_CROPS))
        self.assertEqual(self.templates["allowed"], ["RedHeartFull"])
        self.assertEqual(self.templates["source"], _SOURCE)
        self.assertEqual(self.templates["sheet"], _SHEET)
        self.assertEqual(self.templates["texture"]["path"], _SOURCE_PNG)
        self.assertEqual(self.templates["texture"]["size"], list(_ATLAS))
        self.assertEqual(self.templates["texture"]["upload_size"], list(_UPLOAD))
        entry = self.templates["animations"]["RedHeartFull"]
        left, top, right, bottom = _CROPS["RedHeartFull"]
        self.assertEqual(entry["crop"], list(_CROPS["RedHeartFull"]))
        self.assertTrue(np.array_equal(entry["rgba"],
                                       self.image[top:bottom, left:right]))
        self.assertTrue(entry["foreground_mask"].any())
        self.assertEqual(entry["opaque_px"], int((entry["rgba"][:, :, 3] == 255).sum()))

    def test_manifest_path_digest_and_png_validation_are_strict(self):
        for bad_game in ("path", None):
            with self.subTest(game=bad_game), self.assertRaises(ValueError):
                heart_templates(bad_game, self.visual)
        for bad_visual in (
            None, {}, {**self.visual, "textures": {}},
            {**self.visual, "animations": {}},
        ):
            with self.subTest(visual=bad_visual), self.assertRaises(ValueError):
                heart_templates(self.game, bad_visual)
        bad = deepcopy(self.visual)
        bad["textures"][_SHEET]["path"] = "resources/gfx/ui/ui_hearts.png"
        with self.assertRaises(ValueError):
            heart_templates(self.game, bad)
        for key in ("sha256", "rgba_sha256", "upload_sha256"):
            bad = deepcopy(self.visual)
            bad["textures"][_SHEET][key] = "0" * 64
            with self.assertRaises(ValueError):
                heart_templates(self.game, bad)
        bad = deepcopy(self.visual)
        bad["textures"][_SHEET]["size"] = [111, 64]
        with self.assertRaises(ValueError):
            heart_templates(self.game, bad)
        bad = deepcopy(self.visual)
        bad["textures"][_SHEET]["upload_size"] = [64, 64]
        with self.assertRaises(ValueError):
            heart_templates(self.game, bad)
        bad = deepcopy(self.visual)
        bad["animations"][_SOURCE]["sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            heart_templates(self.game, bad)
        bad = deepcopy(self.visual)
        bad["animations"][_SOURCE]["phases"] = bad["animations"][_SOURCE]["phases"][:-1]
        with self.assertRaises(ValueError):
            heart_templates(self.game, bad)
        (self.game / _SOURCE_PNG).write_bytes(self.png + b"x")
        with self.assertRaises(ValueError):
            heart_templates(self.game, self.visual)

    def test_xml_must_define_exactly_24_static_single_layer_animations(self):
        def check(xml, visual=None):
            (self.game / _SOURCE_PNG).write_bytes(self.png)
            (self.game / "resources-dlc3/gfx/ui/ui_hearts.anm2").write_text(
                xml, encoding="utf-8")
            candidate = self.visual if visual is None else visual
            with self.assertRaises(ValueError):
                heart_templates(self.game, candidate)

        fewer = dict(list(_CROPS.items())[:-1])
        xml = _xml(fewer)
        check(xml, _visual(xml, self.png, self.image))
        duplicate = _CROPS | {"Extra": (0, 0, 16, 16)}
        xml = _xml(duplicate)
        check(xml, _visual(xml, self.png, self.image))
        bad = _xml().replace('FrameNum="1"', 'FrameNum="2"', 1)
        check(bad, _visual(bad, self.png, self.image))


class _PlainInspectTests(_Fixture):
    def test_single_and_three_overlapping_hearts_match_in_display_order(self):
        single = _tiles([0])
        result = self.inspect(single)
        self.assertEqual(result["status"], "candidate")
        self.assertEqual(result["reason"], "plain_red_heart_templates_match")
        self.assertEqual(result["slots"], [{
            "draw": 30,
            "first": 0,
            "box_px": [120, 32, 152, 64],
            "animation": "RedHeartFull",
            "slot": 0,
            "verified_px": result["slots"][0]["verified_px"],
        }])
        self.assertGreater(result["slots"][0]["verified_px"], 0)

        tiles = _tiles(range(3))
        result = self.inspect(tiles)
        self.assertEqual(result["status"], "candidate")
        self.assertEqual([slot["slot"] for slot in result["slots"]], [0, 1, 2])
        self.assertEqual([slot["box_px"] for slot in result["slots"]],
                         [_box(0), _box(1), _box(2)])
        self.assertEqual([slot["first"] for slot in result["slots"]], [4, 2, 0])
        self.assertTrue(all(slot["animation"] == "RedHeartFull"
                            for slot in result["slots"]))

        six = _tiles(range(6))
        result = self.inspect(six)
        self.assertEqual(result["status"], "candidate")
        self.assertEqual(len(result["slots"]), 6)
        self.assertEqual([slot["slot"] for slot in result["slots"]],
                         list(range(6)))

    def test_positions_holes_duplicates_and_unknown_overlays_are_rejected(self):
        hole = _tiles([0, 2])
        self.assertEqual(self.inspect(hole)["reason"], "missing_slot")
        duplicate_column = _tiles([0, 0])
        self.assertEqual(self.inspect(duplicate_column)["reason"], "duplicate_slot")
        duplicated_primitive = _tiles([0, 1])
        duplicated_primitive[1]["first"] = duplicated_primitive[0]["first"]
        self.assertEqual(self.inspect(duplicated_primitive)["reason"],
                         "duplicate_slot")
        too_many = _tiles([0, 1, 2, 3, 4, 5, 6])
        self.assertEqual(self.inspect(too_many)["reason"], "outside_plain_layout")

        shifted = _tiles([0])
        shifted[0]["box_px"] = [121, 32, 153, 64]
        self.assertEqual(self.inspect(shifted)["reason"], "outside_plain_layout")
        row_two = _tiles([0])
        row_two[0]["box_px"] = [120, 52, 152, 84]
        self.assertEqual(self.inspect(row_two)["reason"], "outside_plain_layout")

        for name in ("BlueHeartHalf", "WhiteHeartOverlay", "GoldHeartOverlay",
                     "CurseHeart", "HolyMantle", "BrokenHeart"):
            tiles = _tiles([0], animation=name)
            if name == "CurseHeart":
                tiles[0]["box_px"] = [104, 16, 168, 80]
            with self.subTest(animation=name):
                self.assertEqual(self.inspect(tiles, rgb=self.blank)["reason"],
                                 "unsupported_animation")
        unknown = _tiles([0], animation="UnknownHeart")
        self.assertEqual(self.inspect(unknown, rgb=self.blank)["reason"],
                         "unknown_animation")
        ambiguous = _tiles([0])
        ambiguous[0]["animations"] = ["RedHeartFull", "RedHeartHalf"]
        self.assertEqual(self.inspect(ambiguous, rgb=self.blank)["reason"],
                         "ambiguous_animation")
        repeated_name = _tiles([0])
        repeated_name[0]["animations"] = ["RedHeartFull", "RedHeartFull"]
        self.assertEqual(self.inspect(repeated_name, rgb=self.blank)["reason"],
                         "ambiguous_animation")

    def test_any_recolor_cover_missing_draw_or_extra_heart_is_rejected(self):
        tiles = _tiles(range(3))
        good = self.paint(tiles)
        image = np.frombuffer(good, dtype=np.uint8).reshape(480, 854, 3).copy()
        # Recolor an opaque foreground pixel of the leftmost heart.
        entry = self.templates["animations"]["RedHeartFull"]
        ys, xs = np.nonzero(entry["premultiplied"][:, :, 3] == 255)
        x = 120 + 2 * int(xs[0])
        y = 32 + 2 * int(ys[0])
        changed = image.copy()
        changed[y, x] = (changed[y, x].astype(int) + 1) % 256
        self.assertEqual(self.inspect(tiles, rgb=changed.tobytes())["reason"],
                         "final_rgb_mismatch")
        # Missing draw: the final frame's rightmost heart is not listed.
        listed = [tile for tile in tiles if tile["box_px"] != _box(2)]
        self.assertEqual(self.inspect(listed, hearts=_hearts(listed), rgb=good)["reason"],
                         "unreported_heart")
        # A single bit change in a composited shadow-over-opaque pixel fails.
        yy, xx = 38, 148
        self.assertFalse(np.array_equal(image[yy, xx], (7, 11, 13)))
        changed = image.copy()
        changed[yy, xx] = ((changed[yy, xx].astype(int) + 1) % 256).astype(np.uint8)
        self.assertEqual(self.inspect(tiles, rgb=changed.tobytes())["reason"],
                         "final_rgb_mismatch")
        # Missing the only tile remains a missing-heart rejection.
        empty = _hearts([], reason="no_heart_draws")
        empty["status"] = "candidate"
        self.assertEqual(self.inspect([], hearts=empty, rgb=good)["reason"],
                         "no_heart_tiles")

    def test_inputs_and_template_integrity_fail_closed(self):
        tiles = _tiles([0])
        good = self.paint(tiles)
        for rgb in (good[:-3], bytearray(good), None):
            self.assertEqual(
                inspect_plain_hearts(self.templates, _hearts(tiles), rgb)["reason"],
                "invalid_rgb")
        for bad_hearts in (
            None, {}, {"status": "other", "reason": "x", "tiles": []},
            {"status": "candidate", "reason": "", "tiles": []},
            {"status": "candidate", "reason": "x", "tiles": "bad"},
        ):
            self.assertEqual(
                inspect_plain_hearts(self.templates, bad_hearts, good)["reason"],
                "invalid_hearts")
        self.assertEqual(self.inspect(
            tiles, hearts=_hearts(tiles, status="unresolved", reason="no_heart_draws")
        )["reason"], "hearts_unresolved")
        for bad_tiles in (
            [None],
            [{"draw": 0, "first": 1, "box_px": _box(0),
              "animations": ["RedHeartFull"]}],
            [{"draw": 0, "first": 0, "box_px": [0, 0, 1],
              "animations": ["RedHeartFull"]}],
            [{"draw": 0, "first": 0, "box_px": _box(0), "animations": []}],
            [{"draw": 0, "first": 0, "box_px": _box(0), "animations": [1]}],
        ):
            self.assertEqual(self.inspect(bad_tiles, rgb=good)["reason"],
                             "invalid_tile")
        bad = deepcopy(self.templates)
        bad["animations"]["RedHeartFull"]["rgba"][0, 0, 0] ^= 1
        self.assertEqual(self.inspect(tiles, templates=bad)["reason"],
                         "invalid_templates")
        bad = deepcopy(self.templates)
        bad["animations"]["RedHeartFull"]["foreground_mask"][0, 0] = True
        self.assertEqual(self.inspect(tiles, templates=bad)["reason"],
                         "invalid_templates")
        bad = deepcopy(self.templates)
        bad["animations"]["RedHeartFull"]["crop"] = [0, 0, 16, 15]
        self.assertEqual(self.inspect(tiles, templates=bad)["reason"],
                         "invalid_templates")
        bad = deepcopy(self.templates)
        bad["animations"].pop("RedHeartFull")
        self.assertEqual(self.inspect(tiles, templates=bad)["reason"],
                         "invalid_templates")
        bad = deepcopy(self.templates)
        bad["texture"]["path"] = "resources/gfx/ui/ui_hearts.png"
        self.assertEqual(self.inspect(tiles, templates=bad)["reason"],
                         "invalid_templates")
        bad = deepcopy(self.templates)
        bad["upload_key"] = (128, 64, "0" * 64)
        self.assertEqual(self.inspect(tiles, templates=bad)["reason"],
                         "invalid_templates")


_REAL_VISUAL = Path(os.environ.get("IV_TEST_VISUAL", ""))
_REAL_GAME = Path(os.environ.get("IV_TEST_GAME", "."))


@unittest.skipUnless(bool(os.environ.get("IV_TEST_GAME"))
                     and _REAL_VISUAL.is_file() and _REAL_GAME.is_dir(),
                     "set IV_TEST_GAME (and IV_TEST_VISUAL) for the local game extract")
class _RealAtlasTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.visual = json.loads(_REAL_VISUAL.read_text(encoding="utf-8"))
        cls.templates = heart_templates(_REAL_GAME, cls.visual)
        cls.index = heart_index(_REAL_GAME, cls.visual)
        cls.uploads = upload_index(cls.visual)

    def test_real_atlas_has_24_distinct_loaded_templates(self):
        self.assertEqual(len(self.templates["animations"]), 24)
        self.assertEqual(self.templates["allowed"], ["RedHeartFull"])
        signatures = {
            entry["signature_sha256"]
            for entry in self.templates["animations"].values()
        }
        self.assertEqual(len(signatures), 24)
        red = self.templates["animations"]["RedHeartFull"]
        self.assertEqual(red["size"], [16, 16])
        self.assertGreater(red["opaque_px"], 0)
        self.assertGreater(red["foreground_px"], red["opaque_px"])
