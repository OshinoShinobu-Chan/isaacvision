"""Configuration precedence, resolution bounds and portable paths."""

import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from isaacvision.gym.config import DEFAULT_CONFIG, load_config, validate_size
from isaacvision.gym.diagnostics import verified_actions


class SettingsTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.local = self.root / "local.toml"
        self.enterContext(patch("isaacvision.config.loader._LOCAL_CONFIG", self.local))

    def test_each_layer_resolves_its_own_paths_and_explicit_file_skips_local(self):
        defaults = load_config()
        self.assertEqual(defaults, load_config(DEFAULT_CONFIG))
        self.local.write_text('[paths]\ngame_dir = "my game"\nwine = "./bin/wine"\n')
        local = load_config()
        self.assertEqual(local.paths.game_dir, self.root / "my game")
        self.assertEqual(local.paths.wine, str(self.root / "bin/wine"))
        self.assertEqual(local.paths.luasocket, defaults.paths.luasocket)
        self.assertFalse(local.paths.luasocket.is_relative_to(local.paths.game_dir))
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

    def test_private_save_defaults_and_relative_overrides(self):
        cfg = load_config()
        self.assertEqual(
            cfg.admission.baseline_file,
            DEFAULT_CONFIG.parent / "runs/baselines/j835/persistentgamedata1.dat",
        )
        self.assertIsNone(cfg.admission.baseline_sha256)
        self.local.write_text(
            '[admission]\nbaseline_file="fixture/slot.dat"\nbaseline_sha256="' + "a" * 64 + '"'
        )
        override = load_config()
        self.assertEqual(override.admission.baseline_file, self.root / "fixture/slot.dat")
        self.assertEqual(override.admission.baseline_sha256, "a" * 64)

    def test_unused_baseline_does_not_block_loading_a_display(self):
        from isaacvision.config import load_config as load_project
        from isaacvision.gym.admission.import_save import import_save

        for file, root in (("baseline.dat", "/" + str(self.local)), ("try/../data", self.local)):
            self.local.write_text(f'[admission]\nbaseline_file="{file}"\n')
            for load in (load_config, load_project):
                with self.subTest(load=load, file=file):
                    cfg = load(root)
                    self.assertFalse(cfg.with_minimap(False).display.hide_minimap)
                    with self.assertRaisesRegex(ValueError, "unambiguous"):
                        import_save(self.root / "detached.dat", cfg)
            self.assertFalse((self.root / "try").exists())

    def test_reject_missing_ambiguous_or_unsafe_baseline_before_launch(self):
        for setting in (
            'baseline_file=""',
            'baseline_file="file/"',
            'baseline_file="folder//save"',
            "baseline_file=true",
            'baseline_sha256=""',
            'baseline_sha256="' + "A" * 64 + '"',
            'baseline_sha256="' + "a" * 63 + '"',
            'baseline_sha256="none"',
            "baseline_sha256=1",
        ):
            with self.subTest(setting=setting), self.assertRaises(ValueError):
                self.local.write_text('[paths]\ngame_dir="game"\n[admission]\n' + setting)
                load_config()

    def test_socket_selection_cannot_erase_a_protected_parent(self):
        from isaacvision.gym.diagnostics.verify import source_hashes

        cloud_root = self.root / "synced"
        cloud_root.mkdir()
        self.local.write_text('[paths]\nluasocket="synced/../core.dll"\n')
        cfg = load_config()
        with patch.dict("os.environ", {"OneDrive": str(cloud_root)}):
            with self.assertRaisesRegex(ValueError, "outside personal cloud data"):
                source_hashes(cfg)

    def test_expanded_report_filename_cannot_point_to_private_data(self):
        cloud_root = self.root / "synced"
        (self.root / "report-1280.json").symlink_to(cloud_root / "missing.json")
        self.local.write_text(
            '[paths]\naction_report="report-{width}.json"\n[display]\nwidth=1280\n'
        )
        cfg = load_config()
        with patch.dict("os.environ", {"OneDrive": str(cloud_root)}):
            with self.assertRaisesRegex(ValueError, "outside personal cloud data"):
                verified_actions(config=cfg)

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
        defaults = load_config()
        width, height = defaults.display.size
        self.assertEqual(
            defaults.paths.action_report,
            DEFAULT_CONFIG.parent
            / f"runs/diagnostics/gym/actions-local-j835-{width}x{height}-hidden.json",
        )
        for name, expected in (
            ("test-{width}x{height}.json", "test-1280x720.json"),
            ("fixed.json", "fixed.json"),
        ):
            self.local.write_text(
                f'[paths]\naction_report="reports/{name}"\n[display]\nwidth=1280\nheight=720\n'
            )
            self.assertEqual(load_config().paths.action_report, self.root / "reports" / expected)

    def test_report_filename_tracks_minimap_mode_and_preserves_literal_names(self):
        self.local.write_text(
            '[paths]\naction_report="runs/actions-{width}x{height}-{minimap}.json"\n'
            "[display]\nwidth=854\nheight=480\nhide_minimap=false\n"
        )
        native = load_config()
        hidden = native.with_minimap(True)
        self.assertEqual(
            native.paths.action_report,
            self.root / "runs/actions-854x480-native.json",
        )
        self.assertEqual(
            hidden.paths.action_report,
            self.root / "runs/actions-854x480-hidden.json",
        )
        self.assertEqual(native.with_minimap(False).paths.action_report, native.paths.action_report)
        self.local.write_text('[paths]\naction_report="reports/literal.json"\n')
        fixed = load_config()
        self.assertEqual(fixed.paths.action_report, self.root / "reports/literal.json")
        self.assertEqual(fixed.with_minimap(False).paths.action_report, fixed.paths.action_report)
        self.assertEqual(hidden.with_minimap(False), native)

    def test_selected_minimap_report_is_checked_for_cloud_aliases(self):
        private_root = self.root / "synced"
        self.local.write_text(
            '[paths]\naction_report="actions-{minimap}.json"\n[display]\nhide_minimap=false\n'
        )
        (self.root / "actions-hidden.json").symlink_to(private_root / "report.json")
        with patch.dict("os.environ", {"OneDrive": str(private_root)}):
            native = load_config()
            for cfg in (native.with_minimap(True), load_config(hide_minimap=True)):
                with self.assertRaisesRegex(ValueError, "outside personal cloud data"):
                    verified_actions(config=cfg)
        self.local.write_text(
            '[paths]\naction_report="actions-{minimap}.json"\n[display]\nhide_minimap=true\n'
        )
        self.assertEqual(load_config(hide_minimap=False), native)
        explicit = self.root / "explicit-{minimap}.json"
        for source in (self.local, native):
            with self.subTest(source=source):
                cfg = load_config(source, action_report=explicit, hide_minimap=True)
                self.assertIs(cfg.display.hide_minimap, True)
                self.assertEqual(cfg.paths.action_report, explicit)
                self.assertEqual(cfg.with_minimap(False).paths.action_report, explicit)

    def test_explicit_report_does_not_expand_an_unused_template(self):
        self.local.write_text('[paths]\naction_report="actions-{unused}.json"\n')
        explicit = self.root / "chosen.json"
        cfg = load_config(action_report=explicit)
        self.assertEqual(cfg.paths.action_report, explicit)
        self.assertEqual(cfg.with_minimap(False).paths.action_report, explicit)

    def test_hide_minimap_is_a_strict_boolean(self):
        self.assertTrue(load_config().display.hide_minimap)
        self.local.write_text("[display]\nhide_minimap=false\n")
        self.assertFalse(load_config().display.hide_minimap)
        for raw_value in ("0", "1", '"true"', '"false"', "[]"):
            with self.subTest(value=raw_value), self.assertRaises(ValueError):
                self.local.write_text(f"[display]\nhide_minimap={raw_value}\n")
                load_config()

    def test_with_minimap_returns_immutable_selected_snapshot(self):
        native = load_config(hide_minimap=False)
        self.assertIs(native.with_minimap(None), native)
        hidden = native.with_minimap(True)
        self.assertTrue(hidden.display.hide_minimap)
        self.assertFalse(native.display.hide_minimap)
        self.assertIs(hidden.with_minimap(None), hidden)
        self.assertFalse(hidden.with_minimap(False).display.hide_minimap)
        self.assertIs(native.with_minimap(False), native)
        for value in (0, 1, "true"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                native.with_minimap(value)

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
            "[paths]\nluasocket=''",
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
            "[timeouts]\nmenu_transition=0",
            "[timeouts]\nmenu_transition=11",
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
