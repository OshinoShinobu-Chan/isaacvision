from __future__ import annotations

import json
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from isaacvision.controlled.capture.segment import draw_groups
from isaacvision.controlled.io import fingerprint
from isaacvision.controlled.planning import recipe
from isaacvision.controlled.room import tutorial_floor
from isaacvision.controlled.room.walls import FLOOR_BOX, FLOOR_OUTLINE

_TOKEN = "c" * 64
_TEXTURE_ID = 1407
_OFFSET = (7, 31)
_ATLAS_NAME = "gfx/backdrop/01_lbasementfloor.png"
_CONTROLS_NAME = "gfx/backdrop/controls.png"
_BUTTONS_NAME = "gfx/backdrop/controls_buttons.png"
_INK = (68, 47, 47)
_BASE = (115, 65, 54)
_DETAIL = (73, 45, 36)


def _words(*values):
    return struct.pack(f"<{len(values)}I", *values)


def _trace(*, raw, texture_id=_TEXTURE_ID, target=1313):
    body = bytearray(b"IVG1" + _TOKEN.encode() + struct.pack("<Q", 3))
    saved = raw is not None
    body.extend(_words(ord("T"), texture_id, 1024, 512, 0x1908, 0x2600, 0x2600,
                       0x812F, 0x812F, int(saved)))
    if saved:
        body.extend(raw)
    body.extend(_words(ord("S"), target, 1, 0, 0, 854, 480, 1, 0, 1, 0,
                       1028, 0, 0, 1, 1, 1, 1, 1))
    # Texture0 identifier: length-prefixed name + 64-byte uniform payload.
    body.extend(_words(ord("U"), 12, 0x8B5E, 8) + b"Texture0")
    body.extend(_words(0, texture_id) + bytes(56))
    body.extend(_words(ord("D"), 12, 6, 0, 3, 0x1406, 0) + bytes(6 * 3 * 4))
    body.extend(_words(0xFFFFFFFF))
    return bytes(body)


def _floor_result(draw=0, **extra):
    value = {
        "status": "matched",
        "reason": "precomposed floor stencil in the current viewport",
        "draw": draw,
        "water_transfer": None,
        "floor_box": dict(FLOOR_BOX),
        "floor_outline": [dict(point) for point in FLOOR_OUTLINE],
    }
    value.update(extra)
    return value


def _materials(draws, floor_draw=0):
    entries = []
    for index in range(len(draws)):
        entries.append([{"unit": "0", "paths": [],
                         "kind": "floor_surface" if index == floor_draw else "unmapped"}])
    return {"draws": entries, "counts": {"floor_surface": 1}}


def _write_png(path, rgba):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba.astype(np.uint8), "RGBA").save(path, "PNG")


def _make_game(root: Path):
    rng = np.random.default_rng(1234)
    atlas = np.zeros((364, 1024, 4), dtype=np.uint8)
    tiles = []
    for col in range(3):
        tile = np.empty((182, 338, 4), dtype=np.uint8)
        tile[:, :, :3] = _BASE
        tile[:, :, 3] = 255
        # Recognizable, non-uniform floor detail outside the tutorial frame.
        tile[150:156, 20 + 40 * col:60 + 40 * col, :3] = _DETAIL
        tile[160:170, 250 - 60 * col:280 - 60 * col, :3] = (97, 60, 47)
        if col == 0:
            tile[140:146, 300:330, :3] = _DETAIL
        atlas[:182, col * 338:(col + 1) * 338] = tile
        tiles.append(tile[:, :, :3].copy())
    _write_png(root / "resources" / _ATLAS_NAME, atlas)

    controls = np.zeros((3552, 325, 4), dtype=np.uint8)
    controls[:, :, :3] = _INK
    mask = rng.random((96, 325)) < 0.22
    alphas = np.where(rng.random((96, 325)) < 0.5, 255, 127).astype(np.uint8)
    controls[:96, :, 3] = np.where(mask, alphas, 0)
    # The base resources copy differs; the DLC3 copy must win.
    _write_png(root / "resources-dlc3" / _CONTROLS_NAME, controls)
    _write_png(root / "resources" / _CONTROLS_NAME,
               np.zeros((170, 325, 4), dtype=np.uint8))
    buttons = np.zeros((256, 256, 4), dtype=np.uint8)
    buttons[:, :, :3] = _INK
    buttons[:16, :16, 3] = 255
    _write_png(root / "resources" / _BUTTONS_NAME, buttons)

    floor_rgba = np.zeros((512, 1024, 4), dtype=np.uint8)
    floor_rgba[52:234, 52:390, :3] = tiles[0]
    floor_rgba[52:234, 52:390, 3] = 255
    frame = controls[:96, :, :]
    x0, y0 = _OFFSET
    base = floor_rgba[52 + y0:52 + y0 + 96, 52 + x0:52 + x0 + 325, :3].astype(np.float64)
    alpha = frame[:, :, 3]
    ink = np.array(_INK, dtype=np.float64)
    blend = (alpha[:, :, None] / 255.0 * ink
             + (1.0 - alpha[:, :, None] / 255.0) * base)
    active = alpha > 0
    floor_rgba[52 + y0:52 + y0 + 96, 52 + x0:52 + x0 + 325, :3][active] = \
        np.floor(blend[active] + 0.5).astype(np.uint8)
    return floor_rgba, controls, tiles


class _StartDriverTests(unittest.TestCase):
    def test_installed_launcher_and_only_its_measured_mod_match_one_generation(self):
        # Run in CI even when no sealed captures or game assets are available.
        # A new pair still needs visual replay before it can be registered.
        root = Path(tutorial_floor.__file__).resolve().parents[1]
        for part, pin in tutorial_floor._START_DRIVER.items():
            self.assertEqual(fingerprint(root / part), pin, part)
        self.assertEqual(tutorial_floor._START_MOD, recipe._tree(root / "capture/mod")[0])


class _SyntheticTutorialFloorTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        self.root = Path(tmp)
        self.floor_rgba, self.controls, self.tiles = _make_game(self.root)
        self.game = self.root

    def inspect(self, *, raw=None, floor=None, materials=None, draws=None, obs=None,
                trace=None):
        raw = self.floor_rgba.tobytes() if raw is None else raw
        trace = _trace(raw=raw) if trace is None else trace
        draws = draw_groups(trace) if draws is None else draws
        floor = _floor_result() if floor is None else floor
        materials = (_materials(draws) if materials is None else materials)
        obs = {"bind_token": _TOKEN} if obs is None else obs
        result = tutorial_floor.inspect_tutorial_floor(
            self.game, trace, draws, obs, floor, materials)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        return result

    def test_matches_actual_assets_without_assigning_room_type(self):
        result = self.inspect()
        self.assertEqual(set(result), {"status", "reason", "room_type_id"})
        self.assertEqual(result["status"], "candidate", result)
        self.assertIsNone(result["room_type_id"])
        self.assertIn("tutorial_floor", result["reason"])
        self.assertIn("unproven", result["reason"])

    def test_observation_internal_type_numbers_do_not_affect_candidate(self):
        obs = {
            "bind_token": _TOKEN, "type": 999, "variant": 888, "shape": 77,
            "stage": 66, "stage_type": 55, "backdrop": 44, "room_index": 33,
            "config_type": 22, "config_shape": 11, "room_config": [9] * 10,
        }
        result = self.inspect(obs=obs)
        self.assertEqual((result["status"], result["room_type_id"]), ("candidate", None))

    def test_rejects_missing_or_wrong_tutorial_overlay(self):
        empty = self.floor_rgba.copy()
        empty[52:234, 52:390, :3] = self.tiles[0]
        empty[52:234, 52:390, 3] = 255
        self.assertEqual(self.inspect(raw=empty.tobytes())["reason"],
                         "tutorial_overlay_missing")
        mirrored = self.floor_rgba.copy()
        frame = self.controls[:96]
        crop = mirrored[52 + 31:52 + 31 + 96, 52:52 + 325]
        self.assertTrue(np.any(frame[:, :, 3] > 0))
        # Replace the overlay with an unrelated solid ink block of similar mass.
        crop[:, :, :3] = self.tiles[0][:96, :325, :3]
        crop[:, :, 3] = 255
        crop[10:60, 10:120, :3] = tuple(int(v) for v in _INK)
        self.assertEqual(self.inspect(raw=mirrored.tobytes())["reason"],
                         "tutorial_overlay_missing")

    def test_rejects_altered_floor_palette_or_atlas_pattern(self):
        bad = self.floor_rgba.copy()
        crop = bad[52:234, 52:390]
        # Rebuild with the same controls overlay over a non-atlas checkerboard.
        checker = np.empty_like(crop[:, :, :3])
        yy, xx = np.indices(crop.shape[:2])
        checker[:] = np.where(((yy // 13 + xx // 13) % 2)[:, :, None],
                              np.array(_BASE, np.uint8), np.array(_DETAIL, np.uint8))
        crop[:, :, :3] = checker
        crop[:, :, 3] = 255
        frame = self.controls[:96]
        x0, y0 = _OFFSET
        base = crop[y0:y0 + 96, x0:x0 + 325, :3].astype(float)
        a = frame[:, :, 3:4] / 255.0
        out = np.floor(a * np.array(_INK, float) + (1 - a) * base + 0.5).astype(np.uint8)
        crop[y0:y0 + 96, x0:x0 + 325, :3][frame[:, :, 3] > 0] = out[frame[:, :, 3] > 0]
        self.assertEqual(self.inspect(raw=bad.tobytes())["reason"], "floor_atlas_mismatch")

        foreign = self.floor_rgba.copy()
        foreign[52:234, 52:390, :3] = (1, 250, 3)
        self.assertEqual(self.inspect(raw=foreign.tobytes())["reason"],
                         "floor_palette_mismatch")

    def test_rejects_unavailable_raw_payload_and_bad_inventory(self):
        trace = _trace(raw=None)
        draws = draw_groups(trace)
        result = self.inspect(trace=trace, draws=draws, raw=None)
        self.assertEqual(result["reason"], "floor_raw_payload_unavailable")
        good_trace = _trace(raw=self.floor_rgba.tobytes())
        draws = draw_groups(good_trace)
        extra = draws + [dict(draws[0], id="draw-1")]
        self.assertEqual(self.inspect(trace=good_trace, draws=extra)["reason"],
                         "draw_inventory_mismatch")
        self.assertEqual(self.inspect(trace=good_trace, obs={"bind_token": "d" * 64})
                         ["reason"], "floor_observation_not_bound")
        self.assertEqual(self.inspect(trace=good_trace, obs={})["reason"],
                         "floor_observation_not_bound")
        self.assertEqual(self.inspect(trace=bytearray(good_trace))["reason"],
                         "floor_observation_not_bound")

    def test_rejects_unsupported_geometry_water_stencil_and_materials(self):
        for field, value in (("status", "unresolved"), ("draw", 1)):
            floor = _floor_result(**{field: value})
            self.assertEqual(self.inspect(floor=floor)["status"], "unresolved")
        floor = _floor_result(water_transfer={"draw": 0})
        self.assertEqual(self.inspect(floor=floor)["reason"], "floor_water_transfer")
        floor = _floor_result()
        floor["floor_outline"] = floor["floor_outline"][:3]
        self.assertEqual(self.inspect(floor=floor)["reason"],
                         "unsupported_floor_geometry")
        bad = self.floor_rgba.copy()
        bad[100, 100, 3] = 0
        self.assertEqual(self.inspect(raw=bad.tobytes())["reason"],
                         "unsupported_floor_stencil")
        trace = _trace(raw=self.floor_rgba.tobytes())
        draws = draw_groups(trace)
        materials = _materials(draws)
        materials["draws"][0][0]["paths"] = ["gfx/backdrop/01_basement.png"]
        self.assertEqual(self.inspect(trace=trace, draws=draws,
                                      materials=materials)["reason"],
                         "invalid_floor_material")
        materials = _materials(draws)
        materials["draws"].append([{"unit": "0", "paths": [], "kind": "floor_surface"}])
        self.assertEqual(self.inspect(trace=trace, draws=draws,
                                      materials=materials)["reason"],
                         "material_report_mismatch")

    def test_missing_or_invalid_assets_fail_closed(self):
        (self.root / "resources-dlc3" / _CONTROLS_NAME).unlink()
        # The fallback resource file has the wrong dimensions and is rejected.
        result = self.inspect()
        self.assertEqual((result["status"], result["reason"]),
                         ("unresolved", "invalid_floor_assets"))
        (self.root / "resources-dlc3" / _CONTROLS_NAME).unlink(missing_ok=True)
        self.assertEqual(self.inspect()["reason"], "invalid_floor_assets")

    def test_invalid_inputs_return_unresolved_json(self):
        trace = _trace(raw=self.floor_rgba.tobytes())
        draws = draw_groups(trace)
        floor = _floor_result()
        materials = _materials(draws)
        for args in (
            (None, trace, draws, {"bind_token": _TOKEN}, floor, materials),
            (self.game, trace[:-8], draws, {"bind_token": _TOKEN}, floor, materials),
            (self.game, trace, [], {"bind_token": _TOKEN}, floor, materials),
            (self.game, trace, draws, {"bind_token": _TOKEN}, {}, materials),
            (self.game, trace, draws, {"bind_token": _TOKEN}, floor, {}),
        ):
            with self.subTest(kind=type(args[0]).__name__):
                result = tutorial_floor.inspect_tutorial_floor(*args)
                self.assertEqual(result["status"], "unresolved")
                self.assertIsNone(result["room_type_id"])
                self.assertTrue(result["reason"])
