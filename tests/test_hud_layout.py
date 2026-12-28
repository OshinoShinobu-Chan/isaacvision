"""Logical HUD layout tests for anchors, slots, and passive-item grid mappings.

Note: run with ``python -m unittest -v tests/test_hud_layout.py``. These checks
read only the declarative JSON config with the standard library, without launching the game.
"""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "hud" / "layout.json"
MIN_WIDTH, MIN_HEIGHT = 400, 240
ANCHORS = ("top_left", "bottom_left", "bottom_right", "top_center", "bottom_center")
REGION_IDS = {
    "health", "active_items_top_left", "pocket", "held_trinkets", "resources",
    "passive_items", "poop_spell_slots", "boss_health_bar",
}


def _rect(values: object) -> tuple[float, float, float, float]:
    assert isinstance(values, list) and len(values) == 4, values
    for value in values:
        assert isinstance(value, (int, float)) and not isinstance(value, bool), value
        assert math.isfinite(value) and value * 2 == int(value * 2), value
    assert values[0] < values[2] and values[1] < values[3], values
    return (values[0], values[1], values[2], values[3])


def _to_canvas(offsets: tuple, anchor: str, width: float = MIN_WIDTH, height: float = MIN_HEIGHT) -> tuple:
    x0, y0 = {"top_left": (0, 0), "bottom_left": (0, height),
              "bottom_right": (width, height), "top_center": (width / 2, 0),
              "bottom_center": (width / 2, height)}[anchor]
    return (offsets[0] + x0, offsets[1] + y0, offsets[2] + x0, offsets[3] + y0)


def _inside(inner: tuple, outer: tuple) -> bool:
    return (inner[0] >= outer[0] and inner[1] >= outer[1]
            and inner[2] <= outer[2] and inner[3] <= outer[3])


def _union(rects: list[tuple]) -> tuple:
    return (min(r[0] for r in rects), min(r[1] for r in rects),
            max(r[2] for r in rects), max(r[3] for r in rects))


class HudLayoutConfigTests(unittest.TestCase):
    """Validate logical regions, slots, anchors, and Tainted Isaac grids.

    Notes:
        Signed logical offsets are relative to the region anchor. Anchored
        boxes must fit the 400×240 minimum canvas. Half points are valid.

    Attributes:
        config (dict): Parsed layout with logical units and explicit version.
        regions (dict): Unique region names mapped to layout entries.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        cls.regions = {r["region_id"]: r for r in cls.config["regions"]}

    def _check_slots(self, slots: list[dict], parent: tuple, label: str) -> None:
        self.assertTrue(slots, label)
        self.assertEqual(len({s["slot_id"] for s in slots}), len(slots), label)
        for slot in slots:
            self.assertNotIn("anchor", slot, f"{label}/{slot['slot_id']}")
            self.assertTrue(slot["role"], f"{label}/{slot['slot_id']}")
            self.assertTrue(_inside(_rect(slot["offsets"]), parent), f"{label}/{slot['slot_id']}")

    def test_config_metadata_and_regions_fit_minimum_canvas(self) -> None:
        self.assertEqual((self.config["layout_version"], self.config["units"]),
                         ("hud-logical-v1", "logical_points"))
        self.assertEqual(set(self.regions), REGION_IDS)
        self.assertEqual(len(self.regions), len(self.config["regions"]))
        canvas = (0, 0, MIN_WIDTH, MIN_HEIGHT)
        for region_id, region in self.regions.items():
            self.assertIn(region["anchor"], ANCHORS, region_id)
            parent = _rect(region["offsets"])
            self.assertTrue(_inside(_to_canvas(parent, region["anchor"]), canvas), region_id)
            if "slots" in region:
                self._check_slots(region["slots"], parent, region_id)

    def test_anchor_assignment_and_character_variants(self) -> None:
        expected = {
            "health": "top_left", "active_items_top_left": "top_left",
            "pocket": "bottom_right", "held_trinkets": "bottom_left",
            "resources": "top_left", "passive_items": "top_left",
            "poop_spell_slots": "top_left", "boss_health_bar": "bottom_center",
        }
        for region_id, anchor in expected.items():
            self.assertEqual(self.regions[region_id]["anchor"], anchor)
        for region_id, variant_id, value in (
            ("passive_items", "tainted_isaac", 21),
            ("poop_spell_slots", "tainted_blue_baby", 25),
        ):
            region = self.regions[region_id]
            self.assertNotIn("slots", region)
            rule = region["variant_rule"]
            self.assertEqual(rule["selector_field"], "player_character_id")
            self.assertEqual(rule["fallback"], "default")
            self.assertEqual(len(rule["variants"]), 1)
            variant = rule["variants"][0]
            self.assertEqual((variant["variant_id"], variant["when_value"]), (variant_id, value))
            self.assertFalse({"anchor", "offsets"} & variant.keys())
            self._check_slots(variant["slots"], _rect(region["offsets"]), region_id)

    def test_active_trinkets_and_resources_preserve_roles_and_values(self) -> None:
        cases = {
            "active_items_top_left": ((6, 8, 62, 49), [
                ("active_primary", "primary", "active_item", (27.5, 8, 62, 49)),
                ("active_secondary", "secondary", "active_item", (6, 8, 30, 33))]),
            "held_trinkets": ((19, -70, 80, -8), [
                ("trinket_0", 0, "trinket", (43, -46, 80, -8)),
                ("trinket_1", 1, "trinket", (19, -70, 56, -32))]),
            "resources": ((20, 57, 35, 82), [
                ("resources_bomb_icon", None, "resource_bomb_icon", (20, 57, 35, 71)),
                ("resources_key_icon", None, "resource_key_icon", (24, 70, 33, 82))]),
        }
        for region_id, (parent, expected) in cases.items():
            region = self.regions[region_id]
            self.assertEqual(_rect(region["offsets"]), parent, region_id)
            actual = [(s["slot_id"], s["slot_value"], s["role"], _rect(s["offsets"])) for s in region["slots"]]
            self.assertEqual(actual, expected, region_id)

    def test_pocket_has_four_indexed_slots_and_expected_bounds(self) -> None:
        pocket = self.regions["pocket"]
        self.assertEqual((pocket["output_scope"], pocket["task_type"]), ("/hud/pocket/slots", "hud_pocket_slot"))
        slots = pocket["slots"]
        self.assertEqual([s["slot_value"] for s in slots], [0, 1, 2, 3])
        expected = [(-48, -37, -14, -3), (-36.5, -45, -14, -24),
                    (-36.5, -55, -14, -34), (-36.5, -65, -14, -44)]
        rects = [_rect(s["offsets"]) for s in slots]
        self.assertEqual(rects, expected)
        parent = _rect(pocket["offsets"])
        self.assertEqual(parent, (-48, -65, -14, -3))
        self.assertEqual(_union(rects), parent)
        self.assertTrue(all(_inside(r, parent) for r in rects))
        self.assertTrue(all(s["role"] == "pocket_slot" for s in slots))
        self.assertEqual(rects[1][0], -36.5)

    def test_passive_items_physical_grid_and_visible_layouts(self) -> None:
        region = self.regions["passive_items"]
        self.assertEqual(region["output_scope"], "/hud/passive_items/slots")
        self.assertEqual(region["task_type"], "hud_passive_item_slot")
        variant = region["variant_rule"]["variants"][0]
        slots = variant["slots"]
        self.assertEqual([s["slot_value"] for s in slots], list(range(12)))
        self.assertTrue(all(s["role"] == "passive_item" for s in slots))
        parent = _rect(region["offsets"])
        self.assertEqual(parent, (58, 45, 134, 73))
        grid = variant["grid_rule"]
        physical = grid["physical_grid"]
        self.assertEqual((physical["columns"], physical["rows"], physical["slot_count"]), (6, 2, 12))
        self.assertEqual((physical["cell_size"], physical["step"]),
                         ({"width": 16, "height": 16}, {"x": 12, "y": 12}))
        boxes = []
        for index, slot in enumerate(slots):
            row, col = divmod(index, 6)
            x_min, y_min = 58 + col * 12, 45 + row * 12
            rect = _rect(slot["offsets"])
            self.assertEqual(rect, (x_min, y_min, x_min + 16, y_min + 16))
            boxes.append(rect)
        self.assertEqual(_union(boxes), parent)
        self.assertEqual((grid["selector_source"], grid["external_birthright_allowed"]),
                         ("same_frame_visible_grid", False))
        layouts = {layout["layout_id"]: layout for layout in grid["layouts"]}
        self.assertEqual(set(layouts), {"grid_2x4", "grid_2x6"})
        expected = {
            "grid_2x4": (4, 8, [0, 1, 2, 3, 6, 7, 8, 9], (58, 45, 110, 73)),
            "grid_2x6": (6, 12, list(range(12)), (58, 45, 134, 73)),
        }
        for layout_id, (cols, count, indices, visible) in expected.items():
            layout = layouts[layout_id]
            self.assertEqual((layout["visible_columns"], layout["visible_rows"], layout["slot_count"]), (cols, 2, count))
            self.assertEqual(layout["display_physical_indices"], indices)
            self.assertEqual(layout["physical_to_display"], {str(i): n for n, i in enumerate(indices)})
            self.assertEqual(_rect(layout["visible_offsets"]), visible)
            self.assertEqual(_union([boxes[i] for i in indices]), visible)
        ambiguity = grid["ambiguity"]
        self.assertEqual((ambiguity["output"], ambiguity["value"]), ("passive_items", None))
        self.assertIn("passive_items=null", ambiguity["rule"])

    def test_boss_health_bar_anchors_half_points_and_poop_slots(self) -> None:
        boss = self.regions["boss_health_bar"]
        self.assertEqual(_rect(boss["offsets"]), (-71, -35, 60, -15))
        variant = boss["variant_rule"]["variants"][0]
        self.assertEqual((variant["variant_id"], variant["when_value"], variant["anchor"]),
                         ("top", False, "top_center"))
        self.assertEqual(_rect(variant["offsets"]), (-71, 13, 60, 33))
        self.assertEqual(boss["variant_rule"]["selector_field"], "boss_hp_on_bottom")
        self.assertEqual(_to_canvas(_rect(boss["offsets"]), "bottom_center", 401, 240),
                         (129.5, 205, 260.5, 225))
        self.assertEqual(_to_canvas(_rect(variant["offsets"]), "top_center"), (129, 13, 260, 33))
        poop = self.regions["poop_spell_slots"]
        slots = poop["variant_rule"]["variants"][0]["slots"]
        self.assertEqual([s["slot_value"] for s in slots], list(range(6)))
        self.assertEqual(_rect(slots[0]["offsets"]), (54, 41, 78, 65))
        self.assertTrue(all(s["role"] == "poop_spell_slot" for s in slots))


if __name__ == "__main__":
    unittest.main()
