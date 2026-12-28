from __future__ import annotations

import unittest

from isaacvision.controlled.effects import bomb_phases

_EXPECTED_BOXES = {
    0: (279, 150, 315, 192),
    2: (278, 151, 316, 193),
    4: (275, 107, 319, 160),
    5: (292, 97, 342, 165),
    6: (274, 88, 320, 163),
    7: (275, 107, 319, 160),
    8: (272, 142, 322, 192),
    9: (314, 186, 373, 250),
    10: (271, 124, 324, 194),
    11: (276, 142, 322, 192),
}


class _StaticTests(unittest.TestCase):
    def test_body_boxes_are_complete_and_label_free(self):
        boxes = bomb_phases.body_boxes()
        self.assertIsInstance(boxes, frozenset)
        self.assertTrue(frozenset(_EXPECTED_BOXES.values()) <= boxes)
        self.assertEqual(len(boxes), 96)
        self.assertTrue({(292, 76, 302, 199), (292, 70, 305, 199)} <= boxes)
        self.assertIn((291, 96, 341, 164), boxes)
        self.assertIn((313, 184, 372, 248), boxes)
        for box in boxes:
            self.assertIsInstance(box, tuple)
            self.assertEqual(len(box), 4)
            self.assertTrue(all(type(edge) is int for edge in box))
            left, top, right, bottom = box
            self.assertTrue(0 <= left < right <= 854 and 0 <= top < bottom <= 480)

    def test_unrelated_compositions_return_none(self):
        self.assertIsNone(bomb_phases.match(
            b"unrelated", {"draws": [], "draw_groups": []}, {"draws": []}))
        rows = [[{"kind": "solid", "paths": []}] for _ in range(27)]
        self.assertIsNone(bomb_phases.match(
            b"unrelated", {"draws": [], "draw_groups": []}, {"draws": rows}))
        self.assertIsNone(bomb_phases.match(
            b"unrelated", {"draws": [], "draw_groups": []},
            {"draws": [[{"kind": "solid", "paths": []}]] * 27}))
