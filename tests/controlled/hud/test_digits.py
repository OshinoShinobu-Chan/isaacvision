import os
import unittest
from pathlib import Path

import numpy as np

from isaacvision.controlled.hud.layers.digits import inspect_digits, load_digits

_GAME = Path(os.environ.get("IV_TEST_GAME", "."))


def _synthetic(mask: np.ndarray, value: int = 7) -> tuple[dict, bytes, dict]:
    templates = {value: mask}
    pixels = np.zeros((480, 854, 3), dtype=np.uint8)
    for index, name in enumerate(("coins", "bombs", "keys")):
        y = 98 + 24 * index
        pixels[y:y + mask.shape[0], 66:66 + mask.shape[1]] = mask[:, :, None] * 255
    obs = {"players": 1, "hud_offset": 1.0, "hud": dict.fromkeys(
        ("coins", "bombs", "keys"), value
    )}
    return {"templates": templates}, pixels.tobytes(), obs


def _paint(pixels: np.ndarray, base: int, mask: np.ndarray, x: int = 66) -> None:
    y = base + 6
    pixels[y:y + mask.shape[0], x:x + mask.shape[1]] = mask[:, :, None] * 255


def _character_frame(mask: np.ndarray | None, *, character: int,
                     bases: dict[str, int], extra: tuple[np.ndarray, int] | None = None
                     ) -> tuple[bytes, dict]:
    value = 7
    pixels = np.zeros((480, 854, 3), dtype=np.uint8)
    names = ["coins", "bombs", "keys"]
    if character == 18:
        names.append("soul_charges")
    elif character == 36:
        names.append("blood_charges")
    elif character == 25:
        names[1] = "poop_mana"
    for name in names:
        if mask is not None and name in bases:
            _paint(pixels, bases[name], mask)
    hud = {name: value for name in names}
    if extra is not None:
        extra_mask, base = extra
        _paint(pixels, base, extra_mask)
    hud["character"] = character
    obs = {"players": 1, "hud_offset": 1.0, "hud": hud}
    return pixels.tobytes(), obs


class _DigitTests(unittest.TestCase):
    def test_synthetic_exact_matches_and_independent_conflict(self):
        table, rgb, obs = _synthetic(np.array([[1, 0, 1], [1, 1, 0]], dtype=bool))
        result = inspect_digits(table, rgb, obs)
        self.assertEqual({name: row["status"] for name, row in result.items()},
                         {"coins": "matched", "bombs": "matched", "keys": "matched"})
        obs["hud"]["bombs"] = 8
        result = inspect_digits(table, rgb, obs)
        self.assertEqual(result["bombs"], {
            "status": "conflict", "value": 7, "reason": "image value 7 disagrees with observation 8"})

    def test_incomplete_or_extra_glyph_is_unresolved(self):
        table, rgb, obs = _synthetic(np.array([[1, 0, 1], [1, 1, 0]], dtype=bool))
        for y, x, color in ((97, 74, 255), (98, 66, 0)):
            with self.subTest(color=color):
                pixels = np.frombuffer(rgb, dtype=np.uint8).copy().reshape(480, 854, 3)
                pixels[y, x] = color
                result = inspect_digits(table, pixels.tobytes(), obs)
                self.assertEqual(result["coins"]["status"], "unresolved")
                self.assertIsNone(result["coins"]["value"])
                self.assertEqual(result["bombs"]["status"], "matched")

    def test_alternate_resource_is_never_read_as_bombs(self):
        table, rgb, obs = _synthetic(np.array([[1, 0, 1], [1, 1, 0]], dtype=bool))
        obs["hud"]["character"] = 25
        obs["hud"]["poop_mana"] = 7
        result = inspect_digits(table, rgb, obs)
        self.assertEqual(result["character_specific.poop_mana"]["status"], "unresolved")
        self.assertEqual(result["bombs"]["status"], "not_applicable")
        self.assertIsNone(result["bombs"]["value"])
        self.assertEqual(result["keys"]["status"], "matched")

    def test_ambiguous_glyph_wrong_layout_and_bad_frame(self):
        table, rgb, obs = _synthetic(np.array([[1]], dtype=bool))
        table["templates"][8] = table["templates"][7]
        self.assertIn("ambiguous", inspect_digits(table, rgb, obs)["coins"]["reason"])
        obs["hud_offset"] = 0.0
        self.assertIn("layout", inspect_digits(table, rgb, obs)["coins"]["reason"])
        with self.assertRaises(ValueError):
            inspect_digits(table, rgb[:-1], obs)

    def test_character_specific_rows_use_observed_layout_and_single_glyph(self):
        two = np.array([[1, 0, 1], [1, 1, 0]], dtype=bool)
        single = np.array([[1, 1], [1, 0]], dtype=bool)
        table = {"templates": {7: two}, "single_templates": {7: single}}
        for character, key in ((18, "character_specific.soul_charges"),
                               (36, "character_specific.blood_charges")):
            with self.subTest(character=character):
                bases = {"coins": 92, "bombs": 114, "keys": 136,
                         "soul_charges": 158, "blood_charges": 158}
                rgb, obs = _character_frame(two, character=character, bases=bases)
                result = inspect_digits(table, rgb, obs)
                self.assertEqual(set(result), {
                    "coins", "bombs", "keys", key})
                self.assertTrue(all(row["status"] == "matched" and row["value"] == 7
                                    for row in result.values()))
        rgb, obs = _character_frame(two, character=25,
                                    bases={"coins": 92, "keys": 140},
                                    extra=(single, 116))
        result = inspect_digits(table, rgb, obs)
        self.assertEqual(set(result), {
            "coins", "bombs", "keys", "character_specific.poop_mana"})
        self.assertEqual(result["bombs"]["status"], "not_applicable")
        self.assertIsNone(result["bombs"]["value"])
        for key in ("coins", "keys", "character_specific.poop_mana"):
            self.assertEqual(result[key]["status"], "matched")
            self.assertEqual(result[key]["value"], 7)

    def test_character_specific_conflict_and_whitelist_bounds(self):
        two = np.array([[1, 0, 1], [1, 1, 0]], dtype=bool)
        single = np.array([[1, 1], [1, 0]], dtype=bool)
        table = {"templates": {7: two}, "single_templates": {7: single}}
        bases = {"coins": 92, "bombs": 114, "keys": 136, "soul_charges": 158}
        rgb, obs = _character_frame(two, character=18, bases=bases)
        obs["hud"]["soul_charges"] = 8
        result = inspect_digits(table, rgb, obs)
        self.assertEqual(result["character_specific.soul_charges"], {
            "status": "conflict", "value": 7,
            "reason": "image value 7 disagrees with observation 8"})
        for bad in (None, -1, 100, True):
            with self.subTest(bad=bad):
                obs["hud"]["soul_charges"] = bad
                row = inspect_digits(table, rgb, obs)["character_specific.soul_charges"]
                self.assertEqual(row["status"], "unresolved")
                self.assertIsNone(row["value"])
                self.assertIn("observation", row["reason"])
        rgb, obs = _character_frame(two, character=25,
                                    bases={"coins": 92, "keys": 140},
                                    extra=(single, 116))
        obs["hud"]["poop_mana"] = 10
        row = inspect_digits(table, rgb, obs)["character_specific.poop_mana"]
        self.assertEqual(row["status"], "unresolved")
        self.assertIn("observation", row["reason"])

    def test_character_specific_incomplete_shifted_and_ambiguous_are_unresolved(self):
        two = np.array([[1, 0, 1], [1, 1, 0]], dtype=bool)
        single = np.array([[1, 1], [1, 0]], dtype=bool)
        table = {"templates": {7: two}, "single_templates": {7: single}}
        bases = {"coins": 92, "bombs": 114, "keys": 136, "blood_charges": 158}
        rgb, obs = _character_frame(two, character=36, bases=bases)
        pixels = np.frombuffer(rgb, dtype=np.uint8).copy().reshape(480, 854, 3)
        pixels[158 + 20, 100] = 255
        row = inspect_digits(table, pixels.tobytes(), obs)["character_specific.blood_charges"]
        self.assertEqual(row["status"], "unresolved")
        self.assertIsNone(row["value"])
        pixels = np.frombuffer(rgb, dtype=np.uint8).copy().reshape(480, 854, 3)
        pixels[164, 66] = 0
        row = inspect_digits(table, pixels.tobytes(), obs)["character_specific.blood_charges"]
        self.assertEqual(row["status"], "unresolved")
        self.assertIsNone(row["value"])
        pixels = np.zeros((480, 854, 3), dtype=np.uint8)
        for base in (92, 114, 136):
            _paint(pixels, base, two)
        _paint(pixels, 166, two)
        row = inspect_digits(table, pixels.tobytes(), obs)["character_specific.blood_charges"]
        self.assertEqual(row["status"], "unresolved")
        self.assertIsNone(row["value"])
        self.assertIn("base position", row["reason"])
        table["single_templates"][8] = table["single_templates"][7]
        rgb, obs = _character_frame(two, character=25,
                                    bases={"coins": 92, "keys": 140},
                                    extra=(single, 116))
        row = inspect_digits(table, rgb, obs)["character_specific.poop_mana"]
        self.assertEqual(row["status"], "unresolved")
        self.assertIsNone(row["value"])
        self.assertIn("ambiguous", row["reason"])

    def test_unsupported_character_keeps_only_three_resource_keys(self):
        mask = np.array([[1, 0, 1], [1, 1, 0]], dtype=bool)
        table = {"templates": {7: mask}, "single_templates": {7: mask}}
        for character in (0, 21, 40):
            with self.subTest(character=character):
                rgb, obs = _character_frame(
                    mask, character=character,
                    bases={"coins": 92, "bombs": 116, "keys": 140})
                result = inspect_digits(table, rgb, obs)
                self.assertEqual(set(result), {"coins", "bombs", "keys"})
                self.assertTrue(all(row["status"] == "matched" for row in result.values()))

    def test_bright_character25_slot_pixels_outside_drawn_glyphs_are_not_digits(self):
        two = np.array([[1, 0, 1], [1, 1, 0]], dtype=bool)
        single = np.array([[1, 1], [1, 0]], dtype=bool)
        table = {"templates": {7: two}, "single_templates": {7: single}}
        rgb, obs = _character_frame(
            two, character=25, bases={"coins": 92, "keys": 140}, extra=(single, 116))
        pixels = np.frombuffer(rgb, dtype=np.uint8).copy().reshape(480, 854, 3)
        # Measured mana-12 bright-state interference from the slot-0 poop UI
        # (draw 27) inside the legacy 52px crop but outside the rendered
        # two-digit (x=66..104) and single-digit (x=66..92) glyph boxes.
        for y in range(92, 94):
            for x in range(112, 114):
                pixels[y, x] = 255
        for y in range(118, 126):
            for x in range(112, 118):
                if y < 124 or x < 114:
                    pixels[y, x] = 255
        bright = pixels.tobytes()
        result = inspect_digits(table, bright, obs)
        for key in ("coins", "keys", "character_specific.poop_mana"):
            self.assertEqual(result[key]["status"], "matched", key)
            self.assertEqual(result[key]["value"], 7, key)
        # Reading back a different observation cannot choose a candidate or
        # change the visual result; the icon stays outside the glyph field.
        conflicting = {"players": 1, "hud_offset": 1.0,
                       "hud": {**obs["hud"], "coins": 8, "poop_mana": 8}}
        result = inspect_digits(table, bright, conflicting)
        self.assertEqual(result["coins"], {
            "status": "conflict", "value": 7,
            "reason": "image value 7 disagrees with observation 8"})
        self.assertEqual(result["character_specific.poop_mana"], {
            "status": "conflict", "value": 7,
            "reason": "image value 7 disagrees with observation 8"})
        # The fixed glyph field remains strict: a missing glyph pixel or an
        # extra white pixel inside the field still makes the row unresolved.
        for y, x, color in ((122, 66, 0), (122, 103, 255)):
            with self.subTest(x=x, color=color):
                damaged = pixels.copy()
                damaged[y, x] = color
                row = inspect_digits(table, damaged.tobytes(), obs)[
                    "character_specific.poop_mana"]
                self.assertEqual(row["status"], "unresolved")
                self.assertIsNone(row["value"])

    def test_compact_character_layout_also_excludes_slot_icon_interference(self):
        two = np.array([[1, 0, 1], [1, 1, 0]], dtype=bool)
        table = {"templates": {7: two}, "single_templates": {7: two}}
        bases = {"coins": 92, "bombs": 114, "keys": 136, "soul_charges": 158}
        rgb, obs = _character_frame(two, character=18, bases=bases)
        pixels = np.frombuffer(rgb, dtype=np.uint8).copy().reshape(480, 854, 3)
        pixels[112:114, 112:114] = 255
        result = inspect_digits(table, pixels.tobytes(), obs)
        self.assertTrue(all(row["status"] == "matched" and row["value"] == 7
                            for row in result.values()))

    @unittest.skipUnless(bool(os.environ.get("IV_TEST_GAME"))
                         and (_GAME / "resources/font/pftempestasevencondensed.fnt").is_file(),
                         "set IV_TEST_GAME to the local game font extract")
    def test_local_font_loads_and_has_all_two_digit_templates(self):
        table = load_digits(_GAME)
        self.assertEqual(set(table["templates"]), set(range(100)))
        self.assertEqual(len({m.tobytes() for m in table["templates"].values()}), 100)
        self.assertEqual(set(table["single_templates"]), set(range(10)))
        self.assertEqual(len({m.tobytes() for m in table["single_templates"].values()}), 10)
