"""Configuration precedence, resolution bounds and portable paths."""

import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from isaacvision.config import DEFAULT_CONFIG, load_config, validate_size


class SettingsTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.local = self.root / "local.toml"
        self.enterContext(patch("isaacvision.config.settings._LOCAL_CONFIG", self.local))

    def test_each_layer_resolves_its_own_paths_and_explicit_file_skips_local(self):
        defaults = load_config()
        self.assertEqual(defaults, load_config(DEFAULT_CONFIG))
        self.local.write_text('[paths]\ngame_dir = "my game"\nwine = "./bin/wine"\n')
        local = load_config()
        self.assertEqual(local.paths.game_dir, self.root / "my game")
        self.assertEqual(local.paths.wine, str(self.root / "bin/wine"))
        self.assertEqual(local.paths.luasocket, defaults.paths.luasocket)
        other = self.root / "session.toml"
        other.write_text(
            '[paths]\nxvfb = "x-server"\nluasocket = "module.dll"\n'
            "[display]\nwidth = 1281\nheight = 721\nxvfb_margin = 80\n"
            "xvfb_min_width = 1024\nxvfb_min_height = 768\n"
        )
        cfg = load_config(other)
        self.assertEqual(cfg.paths.game_dir, defaults.paths.game_dir)
        self.assertEqual(cfg.paths.xvfb, "x-server")
        self.assertEqual(cfg.paths.luasocket, self.root / "module.dll")
        self.assertEqual(cfg.display.size, (1281, 721))
        self.assertEqual(cfg.display.screen, "1361x801x24")

    def test_running_snapshot_is_independent_of_subsequent_edits(self):
        self.local.write_text("[timeouts]\nstep = 2.25\n")
        cfg = load_config()
        self.local.write_text("[timeouts]\nstep = 8\n")
        self.assertEqual(load_config().timeouts.step, 8)
        self.assertIs(load_config(cfg), cfg)
        self.assertEqual(cfg.timeouts.step, 2.25)
        with self.assertRaises(FrozenInstanceError):
            cfg.timeouts.step = 9

    def test_report_filename_tracks_resolution_and_also_accepts_fixed_names(self):
        for name, expected in (
            ("test-{width}x{height}.json", "test-1280x720.json"),
            ("fixed.json", "fixed.json"),
        ):
            self.local.write_text(
                f'[paths]\naction_report="reports/{name}"\n[display]\nwidth=1280\nheight=720\n'
            )
            self.assertEqual(load_config().paths.action_report, self.root / "reports" / expected)

    def test_explicit_missing_or_invalid_file_is_never_ignored(self):
        with self.assertRaises(FileNotFoundError):
            load_config(self.local)
        for text in (
            "[dispaly]",
            "[display]\nwidht=854",
            "paths=1",
            "[runtime]\ncontrol='bad'",
            "[display]\nwidth=1\nwidth=2",
            "[paths]\nwine=''",
            "[paths]\ngame_dir=1",
            "[paths]\naction_report='actions-{widht}.json'",
            "[display]\nwidth=true",
            "[display]\nheight=0",
            "[display]\nwidth=1.5",
            "[display]\nmax_render_scale=0",
            "[display]\nvsync=1",
            "[runtime]\ncomparison_seed=0",
            "[runtime]\nlp_num_threads=false",
            "[runtime]\nsoftware_rendering='yes'",
            "[timeouts]\nstep=nan",
            "[timeouts]\nstep=31",
            "[timeouts]\nidle=inf",
            "[timeouts]\npoll=0",
            "[timeouts]\nstartup=false",
            "#" * 65537,
        ):
            with self.subTest(text=text[:60]), self.assertRaises(ValueError):
                self.local.write_text(text)
                load_config()

    def test_pixel_limits_are_checked_before_starting_a_display(self):
        self.assertEqual(validate_size(4096, 2160), (4096, 2160))
        for width, height in ((0, 1), (-1, 1), (4097, 1), (1, 4097), (4096, 2161)):
            with self.subTest(width=width, height=height), self.assertRaises(ValueError):
                validate_size(width, height)

    def test_idle_timeout_must_outlast_an_active_step(self):
        self.local.write_text("[timeouts]\nidle=2\nstep=5\n")
        with self.assertRaisesRegex(ValueError, "idle"):
            load_config()

    def test_pause_renders_default_override_and_integer_boundaries(self):
        self.assertEqual(load_config().display.pause_renders, 24)
        for value in (2, 120):
            with self.subTest(value=value):
                self.local.write_text(f"[display]\npause_renders={value}\n")
                self.assertEqual(load_config().display.pause_renders, value)

    def test_pause_renders_rejects_out_of_range_and_non_integer_values(self):
        for raw_value in ("1", "121", "2.0", '"24"', "true", "false"):
            text = f"[display]\npause_renders={raw_value}\n"
            with self.subTest(value=raw_value), self.assertRaises(ValueError):
                self.local.write_text(text)
                load_config()
