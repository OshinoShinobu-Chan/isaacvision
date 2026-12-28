"""Fixed-manifest and local game-resource checks for secondary atlas controls."""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from isaacvision.controlled.hud import secondary_atlas
from isaacvision.controlled.hud.secondary_atlas import load_controls
from isaacvision.controlled.visual import assets
from isaacvision.dataset.replay import ReplayError

_REAL_GAME = Path(os.environ.get("IV_TEST_GAME", "."))

def _tile(value: bytes) -> np.ndarray:
    return np.frombuffer(value, dtype=np.uint8).reshape(32, 32, 4)


class _InventoryUnitTests(unittest.TestCase):
    @unittest.skipUnless(bool(os.environ.get("IV_TEST_GAME")) and _REAL_GAME.is_dir(),
                     "set IV_TEST_GAME to the local game extract")
    def test_all_hardcoded_atlases_are_in_the_fingerprinted_game_copy(self):
        extra = assets.supplements(_REAL_GAME)
        for _, _, relative, _, sha, *_ in secondary_atlas._ATLASES:
            path = extra.get(relative, _REAL_GAME / relative)
            with self.subTest(path=relative):
                self.assertTrue(path.is_file())
                self.assertEqual(assets.fingerprint(path), sha)

    @unittest.skipUnless(bool(os.environ.get("IV_TEST_GAME")) and _REAL_GAME.is_dir(),
                     "set IV_TEST_GAME to the local game extract")
    def test_fixed_manifest_counts_duplicates_premultiplication_and_scope(self):
        controls = load_controls(_REAL_GAME)
        self.assertEqual(len(controls), 246)
        self.assertEqual(set(controls), set(secondary_atlas._MANIFEST_KEYS))
        self.assertEqual(len(set(controls.values())), 155)
        self.assertEqual(sum(not _tile(value)[:, :, 3].any() for value in controls.values()),
                         53)
        self.assertEqual(sum(bool((_tile(value)[:, :, 3] == 255).any())
                             for value in controls.values()), 193)
        for key, value in controls.items():
            self.assertIs(type(value), bytes, key)
            self.assertEqual(len(value), 4096, key)
            texels = _tile(value)
            self.assertFalse(np.any(texels[:, :, :3] > texels[:, :, 3:4]), key)
            self.assertNotIn("hourglass", key)
            self.assertNotIn("book", key)
            self.assertNotIn("-715-", key)

    @unittest.skipUnless(bool(os.environ.get("IV_TEST_GAME")) and _REAL_GAME.is_dir(),
                     "set IV_TEST_GAME to the local game extract")
    def test_loader_rejects_corrupt_source_bytes(self):
        with patch.object(secondary_atlas, "supplements", return_value={}), \
                patch.object(secondary_atlas, "read", return_value=b"not a png"), \
                self.assertRaises(ReplayError) as rejected:
            load_controls(_REAL_GAME)
        self.assertEqual(rejected.exception.rule_id, "AL-HUD-02")
        self.assertIn("digest", rejected.exception.detail)
