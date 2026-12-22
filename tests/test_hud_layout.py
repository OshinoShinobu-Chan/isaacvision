"""Layout config tests for HUD 480p pocket slots and passive-item grid mappings.

Notes:
    Run with ``python -m unittest -v tests/test_hud_layout.py``.
    These checks only read the declarative JSON layout config; they do not
    launch the game or require third-party test dependencies.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "hud" / "layout_480p.json"


def _rect(box: dict[str, int]) -> tuple[int, int, int, int]:
    return (box["x_min"], box["y_min"], box["x_max"], box["y_max"])


def _inside(
    inner: tuple[int, int, int, int], outer: tuple[int, int, int, int]
) -> bool:
    return (
        inner[0] >= outer[0]
        and inner[1] >= outer[1]
        and inner[2] <= outer[2]
        and inner[3] <= outer[3]
    )


def _union(rects: list[tuple[int, int, int, int]]) -> tuple[int, int, int, int]:
    return (
        min(r[0] for r in rects),
        min(r[1] for r in rects),
        max(r[2] for r in rects),
        max(r[3] for r in rects),
    )


class HudLayoutConfigTests(unittest.TestCase):
    """Validate pocket four-slot layout and Tainted Isaac 2×4/2×6 mappings.

    Notes:
        ROI boxes use 480p pixel coordinates with a top-left origin and
        half-open right/bottom bounds. All slot boxes must stay inside their
        parent region/variant box.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        cls.width = cls.config["reference_width"]
        cls.height = cls.config["reference_height"]
        cls.regions = {
            region["region_id"]: region for region in cls.config["regions"]
        }

    def test_all_region_and_slot_boxes_are_inside_canvas_and_parent(self) -> None:
        canvas = (0, 0, self.width, self.height)
        for region in self.config["regions"]:
            parent = _rect(region["box_480p"])
            self.assertTrue(
                _inside(parent, canvas), f"{region['region_id']} outside canvas"
            )
            self.assertLess(parent[0], parent[2])
            self.assertLess(parent[1], parent[3])
            slot_ids: set[str] = set()
            for slot in region.get("slots", []):
                self.assertNotIn(slot["slot_id"], slot_ids)
                slot_ids.add(slot["slot_id"])
                self.assertTrue(
                    _inside(_rect(slot["box_480p"]), parent),
                    f"{region['region_id']}/{slot['slot_id']} outside parent",
                )
            variant_rule = region.get("variant_rule")
            if not variant_rule:
                continue
            for variant in variant_rule["variants"]:
                variant_box = _rect(variant.get("box_480p", region["box_480p"]))
                self.assertTrue(_inside(variant_box, canvas))
                variant_ids: set[str] = set()
                for slot in variant.get("slots", region.get("slots", [])):
                    self.assertNotIn(slot["slot_id"], variant_ids)
                    variant_ids.add(slot["slot_id"])
                    self.assertTrue(
                        _inside(_rect(slot["box_480p"]), variant_box),
                        f"{region['region_id']}/{variant['variant_id']}/"
                        f"{slot['slot_id']} outside variant parent",
                    )

    def test_pocket_has_four_indexed_slots_with_expected_bounds(self) -> None:
        pocket = self.regions["pocket"]
        self.assertEqual(pocket["output_scope"], "/hud/pocket/slots")
        self.assertEqual(pocket["task_type"], "hud_pocket_slot")
        slots = pocket["slots"]
        self.assertEqual(len(slots), 4)
        self.assertEqual([slot["slot_value"] for slot in slots], [0, 1, 2, 3])
        self.assertEqual(len({slot["slot_id"] for slot in slots}), 4)
        expected_boxes = [
            (758, 406, 826, 474),
            (781, 390, 826, 432),
            (781, 370, 826, 412),
            (781, 350, 826, 392),
        ]
        slot_rects = [_rect(slot["box_480p"]) for slot in slots]
        self.assertEqual(slot_rects, expected_boxes)
        parent = _rect(pocket["box_480p"])
        self.assertEqual(parent, (758, 350, 826, 474))
        self.assertEqual(_union(slot_rects), parent)
        for slot in slots:
            self.assertTrue(_inside(_rect(slot["box_480p"]), parent))
            self.assertEqual(slot["role"], "pocket_slot")

    def test_passive_items_physical_grid_has_twelve_cells(self) -> None:
        region = self.regions["passive_items"]
        self.assertEqual(region["output_scope"], "/hud/passive_items/slots")
        self.assertEqual(region["slots"], [])
        variant_rule = region["variant_rule"]
        self.assertEqual(variant_rule["selector_field"], "player_character_id")
        self.assertEqual(variant_rule["fallback"], "default")
        self.assertEqual(len(variant_rule["variants"]), 1)
        variant = variant_rule["variants"][0]
        self.assertEqual(variant["variant_id"], "tainted_isaac")
        self.assertEqual(variant["when_value"], 21)
        slots = variant["slots"]
        self.assertEqual(len(slots), 12)
        self.assertEqual([slot["slot_value"] for slot in slots], list(range(12)))
        self.assertEqual(len({slot["slot_id"] for slot in slots}), 12)
        parent = _rect(variant["box_480p"])
        self.assertEqual(parent, (116, 90, 268, 146))
        self.assertEqual(parent, _rect(region["box_480p"]))
        grid_rule = variant["grid_rule"]
        physical = grid_rule["physical_grid"]
        self.assertEqual(physical["columns"], 6)
        self.assertEqual(physical["rows"], 2)
        self.assertEqual(physical["slot_count"], 12)
        self.assertEqual(physical["cell_size_480p"], {"width": 32, "height": 32})
        self.assertEqual(physical["step_480p"], {"x": 24, "y": 24})
        for index, slot in enumerate(slots):
            row, col = divmod(index, 6)
            x_min = 116 + col * 24
            y_min = 90 + row * 24
            self.assertEqual(
                _rect(slot["box_480p"]),
                (x_min, y_min, x_min + 32, y_min + 32),
            )
        self.assertEqual(_union([_rect(s["box_480p"]) for s in slots]), parent)

    def test_passive_items_has_two_visible_grid_mappings(self) -> None:
        variant = self.regions["passive_items"]["variant_rule"]["variants"][0]
        grid_rule = variant["grid_rule"]
        self.assertEqual(grid_rule["selector_source"], "same_frame_visible_grid")
        self.assertFalse(grid_rule["external_birthright_allowed"])
        layouts = {layout["layout_id"]: layout for layout in grid_rule["layouts"]}
        self.assertEqual(set(layouts), {"grid_2x4", "grid_2x6"})
        physical_boxes = [
            _rect(slot["box_480p"]) for slot in variant["slots"]
        ]

        layout_2x4 = layouts["grid_2x4"]
        self.assertEqual(layout_2x4["visible_columns"], 4)
        self.assertEqual(layout_2x4["visible_rows"], 2)
        self.assertEqual(layout_2x4["slot_count"], 8)
        self.assertEqual(
            layout_2x4["display_physical_indices"], [0, 1, 2, 3, 6, 7, 8, 9]
        )
        self.assertEqual(
            layout_2x4["physical_to_display"],
            {"0": 0, "1": 1, "2": 2, "3": 3, "6": 4, "7": 5, "8": 6, "9": 7},
        )
        self.assertEqual(
            _rect(layout_2x4["visible_box_480p"]), (116, 90, 220, 146)
        )
        self.assertEqual(
            _union([physical_boxes[i] for i in layout_2x4["display_physical_indices"]]),
            (116, 90, 220, 146),
        )
        for display_slot, physical_index in enumerate(
            layout_2x4["display_physical_indices"]
        ):
            row, col = divmod(physical_index, 6)
            self.assertEqual(row, display_slot // 4)
            self.assertEqual(col, display_slot % 4)
            self.assertEqual(
                layout_2x4["physical_to_display"][str(physical_index)],
                display_slot,
            )

        layout_2x6 = layouts["grid_2x6"]
        self.assertEqual(layout_2x6["visible_columns"], 6)
        self.assertEqual(layout_2x6["visible_rows"], 2)
        self.assertEqual(layout_2x6["slot_count"], 12)
        self.assertEqual(
            layout_2x6["display_physical_indices"], list(range(12))
        )
        self.assertEqual(
            layout_2x6["physical_to_display"],
            {str(i): i for i in range(12)},
        )
        self.assertEqual(
            _rect(layout_2x6["visible_box_480p"]), (116, 90, 268, 146)
        )
        self.assertEqual(
            _union([physical_boxes[i] for i in layout_2x6["display_physical_indices"]]),
            _rect(variant["box_480p"]),
        )
        for display_slot, physical_index in enumerate(
            layout_2x6["display_physical_indices"]
        ):
            row, col = divmod(physical_index, 6)
            self.assertEqual(row, display_slot // 6)
            self.assertEqual(col, display_slot % 6)
            self.assertEqual(
                layout_2x6["physical_to_display"][str(physical_index)],
                display_slot,
            )

        ambiguity = grid_rule["ambiguity"]
        self.assertEqual(ambiguity["output"], "passive_items")
        self.assertIsNone(ambiguity["value"])
        self.assertIn("passive_items=null", ambiguity["rule"])


if __name__ == "__main__":
    unittest.main()
