"""Layered health, late charge-bar shading and the hidden health branch."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from isaacvision.controlled.hud import hud_health
from isaacvision.dataset.replay import ReplayError, validate_labels


class _HealthLayerTests(unittest.TestCase):
    def test_hidden_health_short_circuits_all_five_fields(self):
        outcome = hud_health._hidden()
        self.assertEqual(outcome.labels, {"hud": {"health": {
            "visible": False, "hearts": None, "eternal_heart": None, "gold_heart": None,
            "extra_lives": None, "secondary": None,
        }}})
        validate_labels(outcome, frozenset(outcome.leaves))
        self.assertEqual(len(outcome.leaves), 6)
        for field, leaf in outcome.leaves.items():
            self.assertEqual(leaf.state, "VALUE" if field.endswith("/visible") else "NA")

    def test_overlapping_shadow_requires_exact_rgb_in_every_ablation(self):
        def image(red):
            result = np.zeros((480, 854, 3), dtype=np.uint8)
            result[40:46, 122:124, 0] = red
            return result.tobytes()

        def layer(name, red, alpha):
            pixels = np.full((6, 2, 4), (red, 0, 0, alpha), dtype=np.uint8)
            return name, (122, 40, 124, 46), pixels

        stack = [layer("heart", 8, 255), layer("shadow", 0, 77)]
        frames = {("heart", "shadow"): image(0), ("heart",): image(0), ("shadow",): image(8)}
        replay = SimpleNamespace(model_rgb=image(6), without_primitives_rgb=lambda *keys: frames[keys])
        self.assertEqual(hud_health._stack_rgb(replay, stack, 1), image(8))
        for key in frames:
            with self.subTest(key=key), patch.dict(frames, {key: image(7)}), self.assertRaises(ReplayError):
                hud_health._stack_rgb(replay, stack, 1)
        replay.model_rgb = image(7)
        with self.assertRaises(ReplayError):
            hud_health._stack_rgb(replay, stack, 1)
        replay.without_primitives_rgb = lambda *_: self._lost_restore()
        with self.assertRaisesRegex(ReplayError, "AL-RPL-01"):
            hud_health._stack_rgb(replay, stack, 1)

    @staticmethod
    def _lost_restore():
        raise ReplayError("AL-RPL-01", "lost restore")
