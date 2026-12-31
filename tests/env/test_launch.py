"""Check launch authorization before allocating any game or display resources."""

import hashlib
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from isaacvision.config import DEFAULT_CONFIG, load_config
from isaacvision.env import launch, open_game
from isaacvision.env.launch import open_comparison


class LaunchTests(unittest.TestCase):
    def test_public_launcher_rejects_raw_masks_and_probe_mode_before_launch(self):
        for kwargs in ({"verified": (24,)}, {"probe": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(TypeError):
                open_game(wine="wine", action_report="actions.json", **kwargs)

    def test_launch_requires_valid_evidence_or_explicit_comparison_authorization(self):
        with TemporaryDirectory() as tmp, patch("isaacvision.env.launch._session") as launch:
            path = Path(tmp) / "actions.json"
            path.write_text('{"passed": true, "actions": [24]}')
            with self.assertRaises(ValueError):
                open_game(config=DEFAULT_CONFIG, wine="wine", action_report=path)
            with self.assertRaises(PermissionError):
                open_comparison(config=load_config(DEFAULT_CONFIG), control="mod", authorized=False)
            launch.assert_not_called()

    def test_api_overrides_preserve_the_same_native_size_for_report_and_recorder(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "custom.toml"
            path.write_text('[display]\nwidth=1280\nheight=720\n[runtime]\ncontrol="keyboard"\n')
            with (
                patch("isaacvision.diagnostics.verified_actions", return_value=(0, 8)) as verify,
                patch.object(launch, "_session") as start,
                patch("isaacvision.diagnostics.replay.Recorder", autospec=True) as recorder,
            ):
                open_game(
                    config=path,
                    wine="alternate-wine",
                    action_report="run.json",
                    recorder=recorder,
                    timeout=1.5,
                    startup_timeout=90,
                    control="mod",
                )
            cfg = start.call_args.args[0]
            verify.assert_called_once_with("run.json", config=cfg)
            self.assertEqual(start.call_args.args[1:], ((0, 8), recorder))
            self.assertEqual(cfg.runtime.control, "mod")
            self.assertEqual(cfg.paths.wine, "alternate-wine")
            self.assertEqual((cfg.timeouts.startup, cfg.timeouts.step), (90, 1.5))
            recorder.bind_size.assert_called_once_with((1280, 720))

    def test_staging_uses_both_configured_paths_and_identical_private_options(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        config = root / "settings.toml"
        config.write_text(
            '[paths]\ngame_dir="install"\nluasocket="deps/input.dll"\n'
            "[display]\nwidth=1280\nheight=720\nmax_render_scale=2\nvsync=true\n"
        )
        cfg = load_config(config)
        install = cfg.paths.game_dir
        (install / "resources/scripts").mkdir(parents=True)
        (install / "resources/scripts/main.lua").write_text("-- test game")
        (install / "isaac-ng.exe").write_bytes(b"fixture")
        cfg.paths.luasocket.parent.mkdir()
        cfg.paths.luasocket.write_bytes(b"lua socket")
        work = root / "session"
        user = work / "prefix/drive_c/users/player"
        user.mkdir(parents=True)
        with patch.object(launch, "GAME_SHA", hashlib.sha256(b"fixture").hexdigest()):
            launch._stage(work, cfg)
        with patch.object(launch.subprocess, "run") as run:
            launch._configure("wine", work, {}, None, cfg)
        self.assertEqual(run.call_args.kwargs["timeout"], cfg.timeouts.wine_setup)
        self.assertEqual(
            (work / "game/resources/scripts/socket/core.dll").read_bytes(), b"lua socket"
        )
        self.assertFalse((install / "resources/scripts/socket").exists())
        opts = Path("Documents/My Games/Binding of Isaac Repentance/options.ini")
        ini = (work / "home" / opts).read_text()
        self.assertEqual((user / opts).read_text(), ini)
        for option in (
            "WindowWidth=1280",
            "WindowHeight=720",
            "MaxRenderScale=2",
            "VSync=1",
            "MouseControl=0",
            "Fullscreen=0",
            "SteamCloud=0",
        ):
            self.assertIn(option, ini.splitlines())

    def test_runtime_settings_reach_the_child_without_changing_the_desktop(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        path = root / "config.toml"
        path.write_text(
            '[paths]\nbox64="bin/box64"\nwine_home="wine"\nx86_lib_dir="libs"\n'
            "[display]\npause_renders=19\n"
            '[runtime]\ncontrol="keyboard"\nsoftware_rendering=false\nlp_num_threads=4\n'
            "[timeouts]\nconnect=1.5\nidle=125\n"
        )
        with patch.dict(
            os.environ,
            DISPLAY=":25",
            LP_NUM_THREADS="99",
            LIBGL_ALWAYS_SOFTWARE="1",
            IV_COMPARISON="1",
        ):
            env = launch._environment(load_config(path), root, ":27", "f" * 32, 5678, False)
            self.assertEqual(os.environ["DISPLAY"], ":25")
            self.assertEqual(os.environ["LP_NUM_THREADS"], "99")
        self.assertEqual(env["IV_CONTROL"], "keyboard")
        self.assertEqual(env["IV_COMPARISON"], "0")
        self.assertEqual(env["DISPLAY"], ":27")
        self.assertEqual(env["IV_CONNECT_TIMEOUT"], "1.5")
        self.assertEqual(env["IV_IDLE_TIMEOUT"], "125")
        self.assertEqual(env["IV_PAUSE_RENDERS"], "19")
        self.assertEqual(env["LP_NUM_THREADS"], "4")
        self.assertEqual(env["LIBGL_ALWAYS_SOFTWARE"], "0")
        self.assertEqual(env["IV_BOX64"], str(root / "bin/box64"))
        self.assertEqual(env["IV_WINE_HOME"], str(root / "wine"))
        self.assertEqual(env["IV_X86_LIB_DIR"], str(root / "libs"))

    def test_wrapper_defaults_do_not_leak_from_the_parent_environment(self):
        path = Path(self.enterContext(TemporaryDirectory())) / "settings.toml"
        path.write_text('[paths]\nbox64=""\nwine_home=""\nx86_lib_dir=""\n')
        with patch.dict(os.environ, IV_BOX64="stray", IV_WINE_HOME="stray", IV_X86_LIB_DIR="stray"):
            env = launch._environment(load_config(path), path.parent, ":3", "b" * 32, 2345, True)
            self.assertTrue({"IV_BOX64", "IV_WINE_HOME", "IV_X86_LIB_DIR"}.isdisjoint(env))

    def test_second_session_cannot_replace_process_display_credentials(self):
        path = Path(self.enterContext(TemporaryDirectory())) / "settings.toml"
        path.write_text('[paths]\ntemp_dir="temp"\ngame_dir="game"\n')
        cfg = load_config(path)
        with (
            patch.object(launch, "_wine_commands", return_value=("wine", ["wineserver"])),
            patch.object(launch, "_stage", side_effect=OSError("cannot stage")) as stage,
        ):
            with launch._SESSION_LOCK, self.assertRaisesRegex(RuntimeError, "one active game"):
                with open_comparison(config=cfg, control="mod", authorized=True):
                    self.fail("second game started")
            stage.assert_not_called()
            with self.assertRaisesRegex(OSError, "cannot stage"):
                with open_comparison(config=cfg, control="mod", authorized=True):
                    self.fail("game started without staging")
            self.assertFalse(launch._SESSION_LOCK.locked())
            self.assertEqual(list(cfg.paths.temp_dir.iterdir()), [])
