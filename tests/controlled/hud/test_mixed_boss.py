"""Synthetic checks for mixed and active Boss-bar absence.

The cases pin the complete base HUD sequence, world material whitelist,
measured extra-layer geometry, crop-clear ablation rules and system-error
propagation.
"""

from __future__ import annotations

import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from isaacvision.controlled.hud import hud_boss as boss
from isaacvision.dataset.replay import (
    ReplayError,
)

_VISIBLE = "AL-HUD-06"
_BOX = (854, 480)
_TOP = (285, 26, 547, 66)
_BOTTOM = (285, 410, 547, 450)


def _entry(name):
    if name == "minimap_surface_candidate":
        return [{"kind": name, "paths": []}]
    return [{"kind": "upload", "paths": [name]}]

def _box_mask(box):
    left, top, right, bottom = box
    mask = np.zeros((_BOX[1], _BOX[0]), bool)
    mask[top:bottom, left:right] = True
    return mask

def _floor(draw=4):
    outline = [{"x": x / 854, "y": y / 480}
               for x, y in ((89, 58), (765, 58), (765, 422), (89, 422))]
    box = {"x_min": 89 / 854, "x_max": 765 / 854,
           "y_min": 58 / 480, "y_max": 422 / 480}
    return {"status": "matched", "draw": draw, "water_transfer": None,
            "floor_outline": outline, "floor_box": box}

class _SequenceTests(unittest.TestCase):
    def test_base_hud_sequence_and_optional_map_icon_mapping(self):
        base = list(boss._BASE_HUD)
        for extra_map in (False, True):
            with self.subTest(extra_map=extra_map):
                sequence = (base[:2] + [boss._MAP_ICONS] + base[2:]
                            if extra_map else base)
                layers = [_entry(name) for name in sequence]
                result = boss._base_hud(
                    layers, len(layers) - 1, _VISIBLE)
                self.assertEqual(result["start"], 0)
                self.assertEqual(result["map_draw"], 2 if extra_map else None)
                self.assertEqual(result["slots"], {
                    0: 0, 1: 1,
                    **{slot: (slot + 1 if extra_map else slot)
                       for slot in range(2, 10)},
                })
        shifted = [_entry("gfx/shadow.png")]
        shifted.extend(_entry(name) for name in base)
        result = boss._base_hud(shifted, len(shifted) - 1, _VISIBLE)
        self.assertEqual(result["start"], 1)
        self.assertEqual(result["slots"][9], 10)

    def test_base_hud_rejects_missing_displaced_or_ambiguous_layers(self):
        base = list(boss._BASE_HUD)
        cases = {
            "missing": ([_entry(name) for name in base[:-1]], len(base) - 2),
            "displaced_map": ([_entry(name) for name in (
                base[:3] + [boss._MAP_ICONS] + base[3:])], len(base)),
            "extra_layer": ([_entry(name) for name in base + [
                "gfx/ui/ui_chargebar.png"]], len(base)),
            "ambiguous_upload": ([_entry(name) for name in base[:5]] + [[{
                "kind": "upload", "paths": [
                    "gfx/ui/hudpickups.png",
                    "gfx/ui/ui_chargebar.png"]}]] + [
                _entry(name) for name in base[6:]], len(base) - 1),
            "invalid_heart": ([_entry(name) for name in base[:-1]] + [[{
                "kind": "upload", "paths": []}]], len(base) - 1),
        }
        for name, (layers, heart) in cases.items():
            with self.subTest(name=name), self.assertRaisesRegex(
                    ReplayError, "incomplete HUD layer whitelist|ambiguous"):
                boss._base_hud(layers, heart, _VISIBLE)

class _WorldTests(unittest.TestCase):
    def _layers(self):
        return [
            _entry("gfx/shadow.png"),
            [{"kind": "solid", "paths": []}],
            _entry("gfx/overlays/basement/1x1_overlay_5.png"),
            _entry("gfx/backdrop/light_gradient.png"),
            [{"kind": "floor_surface", "paths": []}],
            [{"kind": "wall_surface_candidate", "paths": []}],
            [{"kind": "render_target", "paths": []}],
        ]

    def test_measured_world_materials_and_aliases_pass(self):
        for path in (
                "gfx/effects/effect_021_tiny bug.png",
                "gfx/characters/costumes/character_001_isaac.png",
                "gfx/backdrop/water.png", "gfx/grid/props_03_caves.png"):
            with self.subTest(path=path):
                self.assertTrue(boss._known_world_path(path))
        layers = self._layers()
        layers[2] = [{"kind": "upload", "paths": [
            "gfx/overlays/caves/1x1_overlay_1.png",
            "gfx/overlays/sheol/1x1_overlay_1.png"]}]
        boss._check_world(layers, _floor(), 6, 4, _VISIBLE)

    def test_boss_ui_unknown_material_alias_or_floor_rejects(self):
        for path, pattern in (
                ("gfx/ui/ui_bosshealthbar.png", "unexpected Boss or HUD material"),
                ("gfx/unknown/widget.png", "unverified world material")):
            with self.subTest(path=path):
                layers = self._layers()
                layers[2] = _entry(path)
                with self.assertRaisesRegex(ReplayError, pattern):
                    boss._check_world(layers, _floor(), 6, 4, _VISIBLE)
        layers = self._layers()
        layers[2] = [
            {"kind": "upload", "paths": [
                "gfx/grid/props_01_basement.png",
                "gfx/effects/worms.png"]},
        ]
        with self.assertRaisesRegex(ReplayError, "ambiguous world upload"):
            boss._check_world(layers, _floor(), 6, 4, _VISIBLE)
        layers = self._layers()
        layers[2] = [{"kind": "unmapped", "paths": []}]
        with self.assertRaisesRegex(ReplayError, "unverified world material"):
            boss._check_world(layers, _floor(), 6, 4, _VISIBLE)
        for changed, pattern in (
                ({"status": "candidate"}, "unverified floor projection"),
                ({"draw": 5}, "unverified floor projection"),
                ({"water_transfer": {"draw": 4}}, "unverified floor projection"),
                ({"floor_outline": []}, "unverified floor projection")):
            with self.subTest(changed=changed):
                floor = {**_floor(), **changed}
                with self.assertRaisesRegex(ReplayError, pattern):
                    boss._check_world(self._layers(), floor, 6, 4, _VISIBLE)
        layers = self._layers()
        layers[4] = [{"kind": "wall_surface_candidate", "paths": []}]
        with self.assertRaisesRegex(ReplayError, "missing floor surface"):
            boss._check_world(layers, _floor(), 6, 4, _VISIBLE)

class _ExtraTests(unittest.TestCase):
    def _active_fixture(self):
        draws = [{"triangles": 0} for _ in range(36)]
        layers = [[{"kind": "solid", "paths": []}] for _ in range(36)]
        quads = {}
        for slot, draw, expected in (
                ("secondary", 28, boss._ICON_QUADS["secondary"]),
                ("primary", 30, boss._ICON_QUADS["primary"]),
                ("pocket_slot_0", 32, boss._ICON_QUADS["pocket_slot_0"])):
            draws[draw]["triangles"] = 2 * len(expected)
            quads[draw] = expected
            layers[draw] = _entry(
                f"gfx/items/collectibles/collectibles_{33 + draw:03d}_x.png")
        for draw in (29, 31, 33):
            draws[draw]["triangles"] = 6
            quads[draw] = [(0, 0, 1, 1)] * 3
            layers[draw] = _entry("gfx/ui/ui_chargebar.png")
        draws[34]["triangles"] = 4
        quads[34] = [(568, 426, 592, 456), (600, 430, 620, 456)]
        layers[34] = _entry(boss._FONT)
        return draws, layers, quads

    def test_active_extras_accept_exact_measured_sequence(self):
        draws, layers, quads = self._active_fixture()
        with patch.object(boss, "_validate_bars",
                          return_value={29, 31, 33}):
            result = boss._active_extras(
                b"trace", draws, layers, quads, 27, 35, _VISIBLE)
        self.assertEqual(result, set(range(28, 35)))

    def test_active_extras_reject_extra_layer_text_or_icon_tampering(self):
        draws, layers, quads = self._active_fixture()
        tampered_layers = deepcopy(layers)
        tampered_layers[34] = _entry("gfx/ui/ui_bosshealthbar.png")
        with patch.object(boss, "_validate_bars", return_value={29, 31, 33}), \
                self.assertRaisesRegex(ReplayError, "unexpected HUD text material"):
            boss._active_extras(
                b"trace", draws, tampered_layers, quads, 27, 35, _VISIBLE)
        tampered_quads = deepcopy(quads)
        tampered_quads[34] = [(285, 410, 300, 440), (600, 430, 620, 456)]
        with patch.object(boss, "_validate_bars", return_value={29, 31, 33}), \
                self.assertRaisesRegex(ReplayError, "unexpected HUD text geometry"):
            boss._active_extras(
                b"trace", draws, layers, tampered_quads, 27, 35, _VISIBLE)
        tampered_quads = deepcopy(quads)
        tampered_quads[28] = [(30, 24, 62, 56), (32, 26, 64, 58)]
        with patch.object(boss, "_validate_bars", return_value={29, 31, 33}), \
                self.assertRaisesRegex(ReplayError, "displaced active icon geometry"):
            boss._active_extras(
                b"trace", draws, layers, tampered_quads, 27, 35, _VISIBLE)
        tampered_layers = deepcopy(layers)
        tampered_layers[28] = _entry("gfx/ui/ui_bosshealthbar.png")
        with patch.object(boss, "_validate_bars", return_value={29, 31, 33}), \
                self.assertRaisesRegex(ReplayError, "unverified active icon material"):
            boss._active_extras(
                b"trace", draws, tampered_layers, quads, 27, 35, _VISIBLE)
        with patch.object(boss, "_validate_bars", return_value={29, 31, 33}), \
                self.assertRaisesRegex(ReplayError, "incomplete active HUD layout"):
            boss._active_extras(
                b"trace", draws, layers, quads, 27, 36, _VISIBLE)
        with patch.object(boss, "_validate_bars", return_value={29, 31}), \
                self.assertRaisesRegex(ReplayError, "unexpected extra HUD layer"):
            boss._active_extras(
                b"trace", draws, layers, quads, 27, 35, _VISIBLE)

    def _mixed_fixture(self):
        draws = [{"triangles": 0} for _ in range(42)]
        layers = [[{"kind": "solid", "paths": []}] for _ in range(42)]
        quads = {}
        for slot, draw in (("secondary", 33), ("primary", 35)):
            expected = boss._ICON_QUADS[slot]
            draws[draw]["triangles"] = 2 * len(expected)
            quads[draw] = expected
            layers[draw] = _entry(
                f"gfx/items/collectibles/collectibles_{draw:03d}_x.png")
        for draw in (34, 36):
            draws[draw]["triangles"] = 6
            quads[draw] = [(0, 0, 1, 1)] * 3
            layers[draw] = _entry("gfx/ui/ui_chargebar.png")
        for draw, rect in ((37, boss._TRINKET_SHADOW),
                           (38, boss._TRINKET_FACE)):
            draws[draw]["triangles"] = 2
            quads[draw] = [rect]
            layers[draw] = _entry(
                "gfx/items/trinkets/trinket_094_fishtail.png")
        draws[39]["triangles"] = 4
        quads[39] = [(790, 396, 822, 428), (766, 412, 830, 476)]
        layers[39] = _entry(boss._CARD_SPILLS)
        draws[40]["triangles"] = 4
        quads[40] = [(648, 426, 674, 456), (680, 430, 700, 456)]
        layers[40] = _entry(boss._FONT)
        mixed = SimpleNamespace(
            active={"primary": 35, "secondary": 33}, trinket=(37, 38))
        return draws, layers, quads, mixed

    def test_mixed_extras_accept_measured_card_and_two_draw_trinket_layout(self):
        draws, layers, quads, mixed = self._mixed_fixture()
        with patch.object(boss, "_validate_bars", return_value={34, 36}):
            result = boss._mixed_extras(
                b"trace", draws, layers, quads, mixed, 32, 41, _VISIBLE)
        self.assertEqual(result, set(range(33, 41)))

    def test_mixed_extras_reject_boss_material_displaced_slot_or_extra(self):
        draws, layers, quads, mixed = self._mixed_fixture()
        bad_layers = deepcopy(layers)
        bad_layers[37] = _entry("gfx/ui/ui_bosshealthbar.png")
        with patch.object(boss, "_validate_bars", return_value={34, 36}), \
                self.assertRaisesRegex(ReplayError, "unverified trinket HUD material"):
            boss._mixed_extras(
                b"trace", draws, bad_layers, quads, mixed, 32, 41, _VISIBLE)
        bad_quads = deepcopy(quads)
        bad_quads[39] = bad_quads[39][::-1]
        with patch.object(boss, "_validate_bars", return_value={34, 36}), \
                self.assertRaisesRegex(ReplayError, "displaced pocket card layout"):
            boss._mixed_extras(
                b"trace", draws, layers, bad_quads, mixed, 32, 41, _VISIBLE)
        bad_mixed = SimpleNamespace(active={"primary": 35}, trinket=(37, 38))
        with patch.object(boss, "_validate_bars", return_value={34}), \
                self.assertRaisesRegex(ReplayError, "incomplete or displaced active"):
            boss._mixed_extras(
                b"trace", draws, layers, quads, bad_mixed, 32, 41, _VISIBLE)
        bad_quads = deepcopy(quads)
        bad_quads[37] = [boss._TRINKET_SHADOW, boss._TRINKET_FACE]
        with patch.object(boss, "_validate_bars", return_value={34, 36}), \
                self.assertRaisesRegex(ReplayError, "displaced trinket HUD layer"):
            boss._mixed_extras(
                b"trace", draws, layers, bad_quads, mixed, 32, 41, _VISIBLE)
        bad_layers = deepcopy(layers)
        bad_layers[40] = _entry("gfx/ui/ui_chargebar.png")
        with patch.object(boss, "_validate_bars", return_value={34, 36}), \
                self.assertRaisesRegex(ReplayError, "unexpected HUD text material"):
            boss._mixed_extras(
                b"trace", draws, bad_layers, quads, mixed, 32, 41, _VISIBLE)

class _MaskTests(unittest.TestCase):
    def _replay(self, masks, *, error=None):
        class Replay:
            def ablate_primitives(self, key):
                if error is not None:
                    raise error
                return None, masks[key]

        return Replay()

    def test_special_masks_require_bounded_geometry_and_precise_errors(self):
        draws = [{"triangles": 0}, {"triangles": 4}]
        hud_quads = {1: [(10, 10, 20, 20), (30, 30, 40, 40)]}
        masks = {
            "d1-t0-n2": _box_mask((10, 10, 20, 20)),
            "d1-t2-n2": _box_mask((30, 30, 40, 40)),
        }
        measured = boss._special_masks(
            self._replay(masks), draws, hud_quads, _VISIBLE)
        self.assertEqual(set(measured), {1})
        self.assertEqual(len(measured[1]), 2)
        self.assertEqual(boss._check_special_mask_crops(
            measured, hud_quads, {"boss_health_bar_top": _TOP,
                                  "boss_health_bar_bottom": _BOTTOM},
            _VISIBLE), {"boss_health_bar_top": {}, "boss_health_bar_bottom": {}})
        with self.assertRaisesRegex(ReplayError, "exceeds whitelisted geometry"):
            boss._check_special_mask_crops({1: measured[1][::-1]}, hud_quads,
                                           {"boss_health_bar_top": _TOP}, _VISIBLE)

        escaped = {key: value.copy() for key, value in masks.items()}
        escaped["d1-t0-n2"][0, 0] = True
        measured = boss._special_masks(
            self._replay(escaped), draws, hud_quads, _VISIBLE)
        with self.assertRaisesRegex(ReplayError, "exceeds whitelisted geometry"):
            boss._check_special_mask_crops(
                measured, hud_quads,
                {"boss_health_bar_top": _TOP, "boss_health_bar_bottom": _BOTTOM},
                _VISIBLE)
        overlapped_quads = {1: [_TOP, (30, 30, 40, 40)]}
        measured = boss._special_masks(
            self._replay({"d1-t0-n2": _box_mask(_TOP),
                          "d1-t2-n2": np.zeros((_BOX[1], _BOX[0]), bool)}),
            draws, overlapped_quads, _VISIBLE)
        with self.assertRaisesRegex(
                ReplayError, "unexpected HUD contribution in boss_health_bar_top"):
            boss._check_special_mask_crops(
                measured, overlapped_quads,
                {"boss_health_bar_top": _TOP, "boss_health_bar_bottom": _BOTTOM},
                _VISIBLE)

        for bad in (None, np.zeros((_BOX[1], _BOX[0]), np.uint8),
                    np.zeros((_BOX[1], _BOX[0] + 1), bool)):
            with self.subTest(mask=type(bad).__name__), self.assertRaisesRegex(
                    ReplayError, "invalid HUD ablation mask"):
                boss._special_masks(
                    self._replay({"d1-t0-n2": bad, "d1-t2-n2": bad}),
                    draws, hud_quads, _VISIBLE)
        failure = ReplayError("AL-RPL-01", "lost restore")
        with self.assertRaises(ReplayError) as caught:
            boss._special_masks(
                self._replay(masks, error=failure), draws, hud_quads, _VISIBLE)
        self.assertIs(caught.exception, failure)
        with self.assertRaisesRegex(ReplayError, "invalid HUD ablation result") as caught:
            boss._special_masks(
                self._replay(masks, error=ValueError("broken mask")),
                draws, hud_quads, _VISIBLE)
        self.assertIsInstance(caught.exception.__cause__, ValueError)
        odd = [{"triangles": 0}, {"triangles": 5}]
        with self.assertRaisesRegex(ReplayError, "unpaired HUD primitives"):
            boss._special_masks(self._replay(masks), odd, hud_quads, _VISIBLE)

class _DispatchTests(unittest.TestCase):
    def test_restore_faults_are_not_converted_into_missing_hud_evidence(self):
        failure = ReplayError("AL-RPL-02", "lost restore")
        with patch.object(boss._charge_bars, "parse_bars", side_effect=failure), \
                self.assertRaises(ReplayError) as caught:
            boss._validate_bars(b"", [], [], {}, {}, None, {}, _VISIBLE)
        self.assertIs(caught.exception, failure)

    def test_special_layout_requires_measured_signature_not_just_signature_like(self):
        mixed = SimpleNamespace(
            heart=32, active={"primary": 34, "pocket_slot_0": 37},
            trinket=(36,))
        with patch.object(boss._screen, "mixed_hud", return_value=mixed), \
                patch.object(boss, "_signature", return_value="f" * 64), \
                self.assertRaisesRegex(ReplayError, "unsupported mixed HUD presentation"):
            boss._special_layout(b"trace", [{"triangles": 0}] * 41, _VISIBLE)
        with patch.object(boss, "_signature", return_value="f" * 64):
            self.assertIsNone(
                boss._special_layout(b"trace", [{"triangles": 0}] * 36, _VISIBLE))
        with patch.object(boss, "_signature", return_value=boss._screen.ACTIVE_LAYOUT):
            result = boss._special_layout(
                b"trace", [{"triangles": 0}] * 36, _VISIBLE)
        self.assertEqual(result["kind"], "active")
        self.assertEqual(result["entry"], boss._screen.VARIANTS[
            boss._screen.ACTIVE_LAYOUT])
