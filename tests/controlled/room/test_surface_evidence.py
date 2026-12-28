"""Final contributions must be individually addressed and spatially bounded."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from isaacvision.controlled.replay import draw_templates
from isaacvision.controlled.room import surface_evidence


class _Surfaces(TestCase):
    def setUp(self):
        self.item = {"draw": 5, "first": 2, "box": [3, -10, 7, 480]}
        self.proof = {"status": "candidate", "walls": [self.item]}
        self.replay = Mock()
        self.mask = np.zeros((480, 854), dtype=np.bool_)
        self.mask[0, 3] = self.mask[479, 6] = True
        self.replay.ablate_primitives.return_value = (self.mask, self.mask)

    def measure(self):
        return surface_evidence.measure_layers(self.proof, "walls", self.replay)

    def test_clipped_strip_uses_half_open_bounds_and_preserves_source(self):
        before = deepcopy(self.proof)
        visible = self.measure()["walls"][0]["contribution"]
        self.assertEqual(visible["changed_rgb"], 2)
        self.assertEqual(visible["box_px"], (3, 0, 7, 480))
        self.assertEqual(self.proof, before)
        self.replay.ablate_primitives.assert_called_once_with("d5-t2-n2")

    def test_one_pixel_outside_or_missing_contribution_disqualifies_whole_surface(self):
        self.mask[5, 7] = True
        self.assertEqual(self.measure()["walls"], [])
        self.mask.fill(False)
        self.assertEqual(self.measure()["status"], "unresolved")

    def test_duplicate_or_empty_candidates_reject_and_unknown_is_not_measured(self):
        self.proof["walls"].append(dict(self.item))
        with self.assertRaisesRegex(ValueError, "repeated"):
            self.measure()
        self.proof["walls"].clear()
        with self.assertRaisesRegex(ValueError, "empty"):
            self.measure()
        self.replay.reset_mock()
        self.proof["status"] = "unresolved"
        self.assertEqual(self.measure(), self.proof)
        self.replay.ablate_primitives.assert_not_called()


class _DrawTemplates(TestCase):
    def signature(self, pid=1, target=7, *, tail=(), color=0, payload=b"x"):
        events = [
            ("program", (pid, [(35633, b"vertex"), (35632, b"fragment")], [(0, b"Position")])),
            ("state", (target, 0)),
            ("clear", (0x4000, color, 0, 0, 1, 0)),
            ("draw", (pid, 6, {0: (3, 0x1406, 0, payload)})), *tail,
        ]
        with patch.object(draw_templates, "records", return_value=iter(events)):
            return draw_templates.draw_signatures(
                b"", [{"target": target, "triangles": 2, "program": pid}])

    def test_gl_handle_renumbering_is_irrelevant_but_state_and_vertex_data_bind(self):
        self.assertEqual(self.signature(), self.signature(88, 666))
        self.assertNotEqual(self.signature(), self.signature(color=1))
        self.assertNotEqual(self.signature(), self.signature(payload=b"y"))

    def test_trailing_clear_cannot_erase_a_claimed_projection(self):
        with self.assertRaisesRegex(ValueError, "trailing clear"):
            self.signature(tail=[("clear", (0x4000, 0, 0, 0, 0, 0))])
