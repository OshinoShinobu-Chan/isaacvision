"""Secondary icon state and no-bar counterexamples in the measured mixed HUD."""

import unittest
from copy import deepcopy
from unittest.mock import patch

from isaacvision.controlled.hud import hud_active
from isaacvision.controlled.replay import backend
from isaacvision.dataset.replay import ReplayError, validate_labels

TASK = "TG-2B-ACTIVE"


class _StateTests(unittest.TestCase):
    def test_an_invalid_replacement_pool_has_a_replay_cause_before_labeling(self):
        with patch.object(backend, "hud_addresses", return_value=({}, [])), \
                patch.object(backend.hud_hourglass, "replacement_layer", side_effect=ValueError("pool")), \
                self.assertRaises(ReplayError) as rejected:
            backend.hud_replacements(b"", [], [], {})
        self.assertEqual(rejected.exception.rule_id, "AL-RPL-04")
        self.assertIsInstance(rejected.exception.__cause__, ValueError)

    def test_no_charge_bar_is_independent_of_slot_and_static_maximum(self):
        items = {"primary": 56, "secondary": 422}
        bar = {"charge": 0, "max_charge": 2, "overcharge": 0}
        config = {56: 2, 422: 2}
        for bars in ({"primary": bar}, {"primary": bar, "secondary": bar}):
            with self.assertRaises(ReplayError):
                hud_active._observed(TASK, items, bars, config)
        result = hud_active._observed(TASK, items, {"primary": bar}, config, hourglass=True)
        validate_labels(result, frozenset(result.leaves))
        hud_active.check_slot_labels(TASK, result)
        primary, secondary = result.labels["hud"]["active_items"]
        self.assertEqual(primary["charge"], 0)
        self.assertEqual(secondary, {
            "slot": "secondary", "selected": False, "item_id": 422, "charge_mode": "rooms",
            "charge": None, "overcharge": None, "full": None, "extra_hud": [{
                "kind": "glowing_hour_glass", "active": True, "count": None, "icon_index": None,
            }],
        })
        self.assertEqual(len(result.leaves), 19)
        for path in ("charge", "overcharge", "full", "extra_hud/0/count", "extra_hud/0/icon_index"):
            self.assertEqual(result.leaves["/hud/active_items/1/" + path].state, "NA")
        for path in ("extra_hud/0/active", "extra_hud/0/kind"):
            self.assertEqual(result.leaves["/hud/active_items/1/" + path].state, "VALUE")
        with self.assertRaises(ReplayError):
            hud_active._observed(TASK, items, {"primary": bar, "secondary": bar}, config, hourglass=True)
        with self.assertRaises(ReplayError):
            hud_active._observed(TASK, items, {"primary": bar}, {**config, 422: 0}, hourglass=True)
        for field, value in (("active", False), ("count", 3), ("icon_index", 3)):
            changed = deepcopy(result)
            changed.labels["hud"]["active_items"][1]["extra_hud"][0][field] = value
            with self.assertRaises(ReplayError):
                hud_active.check_slot_labels(TASK, changed)
