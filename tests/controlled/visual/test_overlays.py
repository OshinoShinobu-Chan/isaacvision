"""Positive evidence is required even when the command requests a negative."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from isaacvision.controlled import io
from isaacvision.controlled.visual import screen
from isaacvision.dataset.replay import ReplayError


class _OverlayTests(TestCase):
    def setUp(self):
        self.obs = {"overlay": 2, "paused": True, "player_dead": False, "hud_visible": True,
                    "accepts_controls": True, "controls_enabled": True, "frame": 75, "room_frame": 75,
                    "render_ordinal": 41, "tick": 0, "hud": {"character": 0}}
        self.rgb = bytes(854 * 480 * 3)
        self.preflight = {"format": "iv-x11-input/1", "window": 42, "focus": [42, 42],
                          "bind_token": "a"*64, "present_seq": 1, "viewport": [0, 0, 854, 480],
                          "rgb_sha256": io.digest(self.rgb)}
        self.external = {"player_character_id": 0}
        self.evidence = SimpleNamespace(
            environment={"input_preflight": "iv-x11-input/1"},
            row={"bind_token": "a"*64, "present_seq": 1},
            observation={"input_preflight": self.preflight, "offline_candidates": self.obs,
                         "external_values": self.external},
            snapshot={"draws": [{"triangles": 2} for _ in range(29)]})
        self.signatures = ["a"*64] * 29
        self.mask = np.ones((480, 854), dtype=np.bool_)
        self.replay = SimpleNamespace(model_rgb=self.rgb, ablate_primitives=lambda *_: (None, self.mask))
        names = ("solid", screen._TERMINUS, "solid", screen._TERMINUS)
        self.layers = [None] * 24 + [[{"kind": "upload", "paths": [name]}] for name in names] + [None]
        self.enterContext(patch.object(screen, "check_layout", return_value=(13, 10, 11)))
        self.enterContext(patch.object(screen, "draw_signatures", return_value=self.signatures))
        self.enterContext(patch.object(screen, "_OVERLAYS", {names: (
            2, "debug_console", io.digest(io.canonical(self.signatures[24:])),
            (1, 1, 2, 2), io.digest(bytes(3)), (io.digest(self.mask.tobytes()),)*2)}))

    def inspect(self):
        return screen.inspect_screen(self.evidence, self.replay, b"", {}, {"draws": self.layers}, {}, {})

    def test_negative_keeps_a_checked_false_and_checks_external_agreement(self):
        self.assertIs(self.inspect()["playable"], False)
        self.external["screen_playable"] = False
        self.assertEqual(self.inspect()["reason"], "debug_console")
        for value in (True, 0, None):
            with self.subTest(value=value):
                self.external["screen_playable"] = value
                self.assertEqual(self.inspect()["status"], "unresolved")

    def test_wrong_phase_key_or_focus_cannot_establish_negative(self):
        for key, val in (("frame", 74), ("room_frame", 76), ("tick", 1), ("paused", False),
                         ("render_ordinal", 40), ("overlay", 1), ("overlay", True)):
            with self.subTest(key=key), patch.dict(self.obs, {key: val}):
                self.assertEqual(self.inspect()["status"], "unresolved")
        self.preflight["focus"][1] = 55
        self.assertEqual(self.inspect()["status"], "unresolved")

    def test_foreign_overlay_and_unchanged_flag_with_wrong_pixels_or_mask_reject(self):
        self.layers[25][0]["paths"] = ["font/unknown.png"]
        self.assertEqual(self.inspect()["status"], "unresolved")
        self.layers[25][0]["paths"] = [screen._TERMINUS]
        self.signatures[26] = "b"*64
        self.assertEqual(self.inspect()["status"], "unresolved")
        self.signatures[26] = "a"*64
        self.mask[1, 1] = False
        self.assertEqual(self.inspect()["status"], "unresolved")
        self.mask[1, 1] = True
        self.replay.model_rgb = b"\x01"*len(self.rgb)
        self.preflight["rgb_sha256"] = io.digest(self.replay.model_rgb)
        self.assertEqual(self.inspect()["status"], "unresolved")

    def test_ablation_failures_cannot_become_an_unresolved_screen(self):
        with patch.object(self.replay, "ablate_primitives",
                          side_effect=ReplayError("AL-RPL-02", "lost")), \
                self.assertRaisesRegex(ReplayError, "lost"):
            self.inspect()
