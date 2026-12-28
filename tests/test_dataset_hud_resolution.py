"""Resolution-dependent HUD crops, from a game viewport to published A inputs."""

import hashlib
import json
import unittest
from dataclasses import replace
from math import ceil, floor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from isaacvision.dataset import hud_layout, index, views
from tests.test_dataset_index import _Fixture, _policy

_LAYOUT = Path(__file__).resolve().parents[1] / "configs/hud/layout.json"


class _HudConfigTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.layout = Path(tmp.name) / "layout.json"
        self.enterContext(patch.object(hud_layout, "_PATH", self.layout))
        hud_layout._snapshot.cache_clear()
        self.addCleanup(hud_layout._snapshot.cache_clear)

    def test_reject_invalid_layout_before_using_any_crop_or_pin(self):
        raw = _LAYOUT.read_bytes()
        for label, change in (
            ("missing region", lambda r: r.pop("health")),
            ("wrong route", lambda r: r["pocket"].update(task_type="hud_health")),
            ("unknown field", lambda r: r["pocket"].update(anchor_x=1)),
            ("bad anchor", lambda r: r["health"].update(anchor="center")),
            ("boolean", lambda r: r["health"].update(offsets=[True, 0, 10, 10])),
            ("quarter point", lambda r: r["health"].update(offsets=[1.25, 2, 3, 4])),
            ("empty", lambda r: r["health"].update(offsets=[1, 2, 1, 3])),
            ("overflow", lambda r: r["health"].update(offsets=[0, 0, 400, 241])),
            ("child outside", lambda r: r["pocket"]["slots"][0].update(offsets=[-49, -37, -14, -3])),
            ("duplicate slot", lambda r: r["pocket"]["slots"][1].update(slot_id="pocket_slot_0")),
            ("slot value", lambda r: r["pocket"]["slots"][1].update(slot_value=False)),
            ("boss selector", lambda r: r["boss_health_bar"]["variant_rule"]["variants"][0].update(when_value=0)),
            ("grid step", lambda r: r["passive_items"]["variant_rule"]["variants"][0]
             ["grid_rule"]["physical_grid"]["step"].update(x=10)),
            ("grid inverse", lambda r: r["passive_items"]["variant_rule"]["variants"][0]
             ["grid_rule"]["layouts"][0]["physical_to_display"].update({"1": True})),
        ):
            with self.subTest(case=label):
                config = json.loads(raw)
                regions = {region["region_id"]: region for region in config["regions"]}
                change(regions)
                config["regions"] = list(regions.values())
                self.layout.write_text(json.dumps(config), encoding="utf-8")
                hud_layout._snapshot.cache_clear()
                with self.assertRaises(ValueError):
                    hud_layout.fingerprint()
                with self.assertRaises(ValueError):
                    views.native_hud_box(400, 240, "resources")
        # A malformed file must not leave partially resolved entries in the cache.
        for bad in (raw.replace(b'"units":', b'"units": "", "units":'),
                    raw.replace(b"logical_points", b"pixels"), b" " * (256 << 10) + raw):
            self.layout.write_bytes(bad)
            with self.assertRaises(ValueError):
                hud_layout.fingerprint()
        self.layout.write_bytes(raw)
        self.assertEqual(hud_layout.fingerprint(), hashlib.sha256(raw).hexdigest())

    def test_declared_anchor_drives_geometry_and_cannot_change_during_use(self):
        config = json.loads(_LAYOUT.read_bytes())
        health = next(r for r in config["regions"] if r["region_id"] == "health")
        health.update(anchor="bottom_left", offsets=[12.5, -20, 30, -1])
        self.layout.write_text(json.dumps(config), encoding="utf-8")
        self.assertEqual(views.native_hud_box(1281, 720, "health"), (37, 660, 90, 717))
        self.layout.write_bytes(_LAYOUT.read_bytes())
        with self.assertRaisesRegex(ValueError, "changed"):
            views.hud_crop_index("frame", "health")
        with self.assertRaisesRegex(ValueError, "changed"):
            hud_layout.fingerprint()


class _HudGeometryTests(unittest.TestCase):
    def test_native_viewport_and_top_down_anchors(self):
        # Repentance v1.7.9b: 1280 and 1281 have different logical widths.
        # At 1919x1079, glViewport leaves 3 pixels at the top and right.
        cases = (
            ((400, 240), "pocket", "pocket_slot_0", [352, 203, 386, 237]),
            ((799, 479), "pocket", "pocket_slot_0", [751, 442, 785, 476]),
            ((800, 480), "pocket", "pocket_slot_0", [704, 406, 772, 474]),
            ((1280, 720), "pocket", "pocket_slot_0", [1134, 609, 1236, 711]),
            ((1281, 720), "pocket", "pocket_slot_0", [1137, 609, 1239, 711]),
            ((1920, 1080), "health", None, [224, 48, 656, 264]),
            ((1920, 1080), "resources", "resources_bomb_icon", [80, 228, 140, 284]),
            ((1920, 1080), "held_trinkets", "trinket_0", [172, 896, 320, 1048]),
            ((1919, 1079), "active_items_top_left", "active_primary", [110, 35, 248, 199]),
            ((1919, 1079), "pocket", "pocket_slot_0", [1724, 931, 1860, 1067]),
            ((1366, 768), "active_items_top_left", "active_primary", [82, 24, 186, 147]),
            ((640, 360), "held_trinkets", "trinket_0", [43, 314, 80, 352]),
            ((1024, 768), "pocket", "pocket_slot_0", [928, 694, 996, 762]),
            ((3440, 1440), "pocket", "pocket_slot_0", [3200, 1255, 3370, 1425]),
        )
        for size, region, slot, native in cases:
            with self.subTest(size=size, region=region):
                crop = views.hud_crop_index("frame", region, slot, native_size=size)
                self.assertEqual(crop["native_size_px"], list(size))
                self.assertEqual(crop["native_roi_px"], native)
                self.assertEqual(views.native_hud_box(*size, region, slot), tuple(native))

    def test_centered_boss_bar_and_multiplier_boundaries(self):
        for size, bottom, native in (
            ((1920, 1080), False, [676, 52, 1200, 132]),
            ((1920, 1080), True, [676, 940, 1200, 1020]),
            ((1919, 1079), False, [674, 55, 1198, 135]),
            ((1366, 768), False, [469, 39, 863, 99]),
            ((1281, 720), True, [427, 615, 821, 675]),
            ((2000, 1300), True, [716, 1160, 1240, 1240]),  # width-limited 5 -> 4
            ((2001, 1300), True, [645, 1125, 1300, 1225]),
            ((2135, 1200), True, [782, 1060, 1306, 1140]),  # exactly 5 -> 4
            ((2135, 1201), True, [712, 1026, 1368, 1126]),
            ((2560, 1440), True, [925, 1265, 1580, 1365]),  # exactly 6 -> 5
            ((2560, 1441), True, [852, 1231, 1638, 1351]),
            ((3840, 2160), True, [1352, 1880, 2400, 2040]),  # exactly 9 -> 8
        ):
            with self.subTest(size=size, bottom=bottom):
                crop = views.hud_crop_index("frame", "boss_health_bar", native_size=size,
                                            boss_hp_on_bottom=bottom)
                self.assertEqual(crop["native_roi_px"], native)

    def test_all_anchored_regions_variants_and_physical_slots(self):
        # Explicit viewport examples, independent of the runtime scale calculation.
        viewports = (((854, 480), 2, 427, 240, 0), ((1281, 720), 3, 427, 240, 0),
                     ((1919, 1079), 4, 479, 269, 3), ((3840, 2160), 8, 480, 270, 0))
        count = 0
        for region in json.loads(_LAYOUT.read_bytes())["regions"]:
            name = region["region_id"]
            variants = [({}, region, None)]
            if name == "boss_health_bar":
                variants = [({"boss_hp_on_bottom": True}, region, None),
                            ({"boss_hp_on_bottom": False}, region["variant_rule"]["variants"][0], None)]
            if name in ("passive_items", "poop_spell_slots"):
                variant, = region["variant_rule"]["variants"]
                character = {"player_character_id": variant["when_value"]}
                variants = [(character, variant, None)]
                if name == "passive_items":
                    variants = [(character | {"visible_grid": g["layout_id"]}, variant, g)
                                for g in variant["grid_rule"]["layouts"]]
            for selectors, variant, grid in variants:
                anchor = variant.get("anchor", region["anchor"])
                boxes = {None: grid["visible_offsets"] if grid else variant.get("offsets", region["offsets"])}
                for slot in variant.get("slots", []):
                    if grid and str(slot["slot_value"]) not in grid["physical_to_display"]:
                        continue
                    boxes[slot["slot_id"]] = slot["offsets"]
                count += len(boxes)
                for size, scale, w, h, top in viewports:
                    ax, ay = {"top_left": (0, 0), "bottom_left": (0, h), "bottom_right": (w, h),
                              "top_center": (w / 2, 0), "bottom_center": (w / 2, h)}[anchor]
                    for slot, box in boxes.items():
                        with self.subTest(region=name, slot=slot, size=size, selectors=selectors):
                            crop = views.hud_crop_index("f", name, slot, **selectors, native_size=size)
                            edges = [floor((ax + box[0]) * scale), top + floor((ay + box[1]) * scale),
                                     ceil((ax + box[2]) * scale), top + ceil((ay + box[3]) * scale)]
                            self.assertEqual(crop["native_roi_px"], edges)
                            self.assertEqual(views.native_hud_box(*size, name, slot, **selectors),
                                             tuple(crop["native_roi_px"]))
                            if size == (854, 480):
                                self.assertEqual(crop["roi_px"], edges)
                                self.assertEqual(crop, views.hud_crop_index("f", name, slot, **selectors))
                            if slot is None:
                                parent = crop
                            for field in ("native_roi_px", "roi_px"):
                                x, y, r, b = crop[field]
                                x0, y0, x1, y1 = parent[field]
                                self.assertTrue(x0 <= x < r <= x1 and y0 <= y < b <= y1)
        self.assertEqual(count, 46)

    def test_character_slots_follow_top_remainder_and_preserve_display_order(self):
        for grid, display in (("grid_2x4", 4), ("grid_2x6", 6)):
            crop = views.hud_crop_index("f", "passive_items", "passive_item_6", player_character_id=21,
                                        visible_grid=grid, native_size=(1919, 1079))
            self.assertEqual(crop["native_roi_px"], [232, 231, 296, 295])
            self.assertEqual(crop["selectors"]["display_slot"], display)
        self.assertEqual(views.native_hud_box(1919, 1079, "poop_spell_slots", "poop_spell_slot_5",
                                              player_character_id=25), (472, 183, 536, 247))

    def test_invalid_dimensions_and_selector_fail_closed(self):
        for size in (None, (), (854,), [854, 480], (True, 480), (854, 480.0), (0, 480),
                     (854, -1), (399, 400), (400, 239), (16385, 480), (8192, 8192)):
            with self.subTest(size=size), self.assertRaises(ValueError):
                views.hud_crop_index("f", "health", native_size=size)
        with self.assertRaises(ValueError):
            views.hud_crop_index("f", "passive_items", "passive_item_4", native_size=(1920, 1080),
                                 player_character_id=21, visible_grid="grid_2x4")

    def test_iv480_uses_source_resolution_and_rejects_substituted_index(self):
        crop = views.hud_crop_index("a", "pocket", "pocket_slot_0", native_size=(1920, 1080))
        self.assertEqual(crop["native_roi_px"], [1728, 932, 1864, 1068])
        self.assertEqual(crop["roi_px"], [768, 414, 830, 475])
        self.assertEqual(crop["source_px"], crop["roi_px"])
        self.assertEqual(crop["canvas_px"], [62, 61])
        data = np.arange(854 * 480 * 3, dtype=np.uint8).reshape(480, 854, 3)
        self.assertEqual(views.restore_crop(data.tobytes(), crop, expected=crop),
                         data[414:475, 768:830].tobytes())
        for wrong in (views.hud_crop_index("a", "pocket", "pocket_slot_0"),
                      crop | {"native_size_px": [1921, 1080]},
                      crop | {"native_roi_px": [1728, 932, 1863, 1068]}):
            with self.assertRaisesRegex(ValueError, "authoritative"):
                views.restore_crop(data.tobytes(), wrong, expected=crop)

    def test_half_point_edges_cover_the_resampled_native_pixels(self):
        # The primary slot starts at logical x=27.5. At odd scales its
        # leftmost native pixel can affect two different model columns.
        for w, h, native in ((1281, 720, (82, 24, 186, 147)),
                             (2304, 1296, (137, 41, 310, 246))):
            with self.subTest(size=(w, h)):
                bgra = np.zeros((h, w, 4), np.uint8)
                left, top, right, bottom = native
                bgra[h - bottom:h - top, left:right, 2] = 255
                rgb = views.iv480(bgra.tobytes(), w, h)
                red = np.frombuffer(rgb, np.uint8).reshape(480, 854, 3)[:, :, 0]
                crop = views.hud_crop_index("f", "active_items_top_left", "active_primary",
                                            native_size=(w, h))
                self.assertEqual(tuple(crop["native_roi_px"]), native)
                self.assertEqual(tuple(crop["roi_px"]), views.tight_box(red > 0))

    def test_native_dimensions_do_not_split_identical_model_inputs(self):
        rgb = bytes(854 * 480 * 3)
        slot = "held_trinkets", "trinket_0"
        first = views.hud_crop_index("a", *slot, native_size=(854, 480))
        second = views.hud_crop_index("b", *slot, native_size=(1708, 960))
        self.assertNotEqual(first["native_roi_px"], second["native_roi_px"])
        self.assertEqual(first["roi_px"], second["roi_px"])
        self.assertEqual(index.model_input_key(rgb, "A", first["route"], first),
                         index.model_input_key(rgb, "A", second["route"], second))


class _HudPublicationTests(unittest.TestCase):
    def test_publish_merge_and_reader_reconstruct_native_dependent_view(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            bgra = np.zeros((1080, 1920, 4), np.uint8)
            bgra[1080 - 1048:1080 - 896, 172:320, :3] = (40, 30, 20)
            source = _Fixture(root / "source", frames=1, size=(1920, 1080), pixels=bgra.tobytes())

            def certify(scope, rows):
                self.assertEqual(scope[4:], [1920, 1080])
                self.assertTrue(list(rows))
                return dict.fromkeys(("rules", "resources", "coverage", "tests", "dictionary"), "a" * 64)

            policy = replace(_policy(source), certify=certify)
            pin = index.publish(root / "release", [source.root], policy)
            merged = index.merge(root / "merged", [(root / "release", pin)], [source.root], policy)
            self.assertEqual(merged, pin)
            (sample,), = index.iter_batches(root / "merged", merged, [source.root], split="train",
                                           view="A", policy=policy)
            model = np.frombuffer(views.iv480(source.pixels, 1920, 1080), np.uint8).reshape(480, 854, 3)
            self.assertEqual(sample["size"], [67, 68])
            self.assertEqual(sample["rgb"], model[398:466, 76:143].tobytes())
            self.assertEqual(model[399, 77].tolist(), [20, 30, 40])
            self.assertEqual(sample["context"], {"route": "hud_trinket_slot"})
