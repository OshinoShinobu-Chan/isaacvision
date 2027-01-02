"""Check game launch boundaries before allocating resources."""

import hashlib
import os
import shutil
import signal
import socket
import subprocess
import unittest
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, call, patch

import pytest

from isaacvision.gym.config import DEFAULT_CONFIG, load_config
from isaacvision.gym.env import launch, open_game
from isaacvision.gym.env.launch import open_comparison
from tests.gym.admission.test_save import unlocked_save as unlocked_save


def test_startup_keeps_a_relocated_baseline_outside_the_game(tmp_path, unlocked_save):
    game = tmp_path / "game"
    game.mkdir()
    alias = tmp_path / "installation"
    alias.symlink_to(game, target_is_directory=True)
    source = game / "baseline.dat"
    source.write_bytes(unlocked_save)
    source.chmod(0o400)
    cfg = load_config(DEFAULT_CONFIG)
    cfg = replace(
        cfg,
        paths=replace(cfg.paths, game_dir=alias),
        admission=replace(
            cfg.admission,
            baseline_file=source,
            baseline_sha256=hashlib.sha256(unlocked_save).hexdigest(),
        ),
    )
    with pytest.raises(ValueError, match="outside the game installation"), launch._pinned_save(cfg):
        pytest.fail("read a baseline from inside the game")


@pytest.mark.parametrize("location", ["game/work", "synced", "alias", "redirect/work"])
def test_instance_root_is_checked_at_session_creation(tmp_path, location, monkeypatch):
    profile = tmp_path / "launch.toml"
    profile.write_text(f'[paths]\ngame_dir="game"\ntemp_dir="{location}"\n')
    cfg = load_config(profile)
    monkeypatch.setenv("OneDrive", str(tmp_path / "synced"))
    (tmp_path / "alias").symlink_to(tmp_path / "synced", target_is_directory=True)
    (tmp_path / "redirect").symlink_to(tmp_path / "game", target_is_directory=True)
    monkeypatch.setattr(launch, "wine_commands", lambda _: ("wine", ["wineserver"]))
    monkeypatch.setattr(launch, "require_support", lambda: None)
    monkeypatch.setattr(launch, "_pinned_save", lambda _: nullcontext((None, 0, "a" * 64)))
    monkeypatch.setattr(launch, "_stage", lambda *a, **kw: pytest.fail("unsafe workspace"))
    with (
        pytest.raises(ValueError, match="outside|real local"),
        open_comparison(config=cfg, control="mod"),
    ):
        pytest.fail("unsafe workspace")
    assert not (tmp_path / "game").exists()
    assert not (tmp_path / "synced").exists()


@pytest.mark.parametrize("failure", ["shader", "disconnect"])
def test_native_failure_while_waiting_for_the_window_stops_startup(
    tmp_path, unlocked_save, failure
):
    baseline = tmp_path / "baseline.dat"
    baseline.write_bytes(unlocked_save)
    baseline.chmod(0o400)
    profile = tmp_path / "launch.toml"
    profile.write_text(
        '[paths]\ntemp_dir="instances"\ngame_dir="game"\n'
        '[admission]\nbaseline_file="baseline.dat"\n'
        f'baseline_sha256="{hashlib.sha256(unlocked_save).hexdigest()}"\n'
    )
    cfg = load_config(profile)
    log = tmp_path / "log.txt"
    partial = b"[INFO] - Initialize Shockwave Shader\r\n[INFO] - Failed to compile fragment"
    chunks = iter((partial, partial, partial + b" shader. Errors - \r\n\xff\n"))
    now = 0

    def find(*args, **kwargs):
        if failure == "disconnect":
            log.write_bytes(partial)
            raise launch.error.ConnectionClosedError("server closed")

    def wait(*args):
        nonlocal now
        data = next(chunks, None)
        if data is None:
            pytest.fail("still waiting for a window after native shader failure")
        log.write_bytes(data)
        if data.endswith(b"\n"):
            now = cfg.timeouts.startup
        return [], [], []

    proc = Mock()
    proc.poll.return_value = None
    expected = (
        pytest.raises(ValueError, match="native shader initialization failed at line 2")
        if failure == "shader"
        else pytest.raises(OSError, match="X11")
    )
    with (
        patch.object(launch, "wine_commands", return_value=("wine", ["wineserver"])),
        patch.object(launch, "require_support"),
        patch.object(launch, "_stage"),
        patch.object(launch, "guarded_wine", return_value=nullcontext((["wine"], ["server"]))),
        patch.object(launch, "_display", return_value=nullcontext((":17", None))),
        patch.object(launch, "_configure", return_value=("player", tmp_path)),
        patch.object(launch.subprocess, "Popen", return_value=proc),
        patch.object(launch, "find_game", side_effect=find),
        patch.object(launch, "monotonic", side_effect=lambda: now),
        patch.object(launch.select, "select", side_effect=wait),
        patch.object(launch, "_stop") as stop,
        patch.object(launch, "_shutdown") as shutdown,
        patch.object(launch, "selected_slot", wraps=launch.selected_slot) as scan,
        expected as caught,
        open_comparison(config=cfg, control="mod"),
    ):
        pytest.fail("started a game without a window")
    if failure == "shader":
        assert scan.call_count == 2  # The same incomplete log needs only one scan.
    else:
        assert isinstance(caught.value.__cause__, launch.error.ConnectionClosedError)
    assert any("Initialize Shockwave Shader" in line for line in caught.value.__notes__)
    stop.assert_called_once_with(proc, cfg.timeouts.stop)
    shutdown.assert_called_once()
    assert not list(cfg.paths.temp_dir.iterdir())


def test_exited_wine_does_not_wait_for_a_window(tmp_path):
    proc = Mock(returncode=1)
    proc.poll.return_value = 1
    with (
        patch.object(launch, "find_game", side_effect=AssertionError("queried a dead client")),
        pytest.raises(OSError, match="Wine exited"),
    ):
        launch._start_run(
            "unix/:17",
            (640, 360),
            Mock(),
            launch.monotonic() + 10,
            load_config(DEFAULT_CONFIG).timeouts,
            root=tmp_path,
            log_path=tmp_path / "log.txt",
            user="player",
            difficulty=1,
            proc=proc,
        )


def test_late_connection_after_the_last_menu_key_does_not_admit_a_game(tmp_path):
    from tests.gym.admission.test_evidence import _SELECTION, _USER, _log

    log = tmp_path / "log.txt"
    log.write_bytes(_log(_SELECTION))
    proc, listener, display = Mock(), Mock(), Mock()
    proc.poll.return_value = None
    display.get_input_focus.return_value.focus.id = 42
    now = 0
    releases = 0

    def key(conn, event, code):
        nonlocal releases
        if event == launch.X.KeyRelease:
            releases += 1

    def wait(*args):
        nonlocal now
        if releases >= 2:
            now = 11
            return [listener], [], []
        return [], [], []

    with (
        patch.object(launch, "monotonic", side_effect=lambda: now),
        patch.object(launch, "find_game", return_value=42),
        patch.object(launch.display, "Display", return_value=display),
        patch.object(launch.xtest, "fake_input", side_effect=key),
        patch.object(launch.select, "select", side_effect=wait),
        pytest.raises(TimeoutError, match="handshake"),
    ):
        launch._start_run(
            "unix/:17",
            (640, 360),
            listener,
            10,
            load_config(DEFAULT_CONFIG).timeouts,
            root=tmp_path,
            log_path=log,
            user=_USER,
            difficulty=1,
            proc=proc,
        )
    assert releases == 2
    display.close.assert_called_once()


@pytest.mark.parametrize("ignore_term", [False, True])
@pytest.mark.skipif(not shutil.which(load_config(DEFAULT_CONFIG).paths.xvfb), reason="missing Xvfb")
def test_expired_display_releases_its_private_socket(tmp_path, monkeypatch, ignore_term):
    cfg = load_config(DEFAULT_CONFIG)
    cfg = replace(cfg, timeouts=replace(cfg.timeouts, poll=0.02, stop=0.5))
    with launch._display(tmp_path, cfg) as (display, limit):
        path = f"/tmp/.X11-unix/X{display[1:]}"
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(cfg.timeouts.x11)
            client.connect(path)
            if ignore_term:
                monkeypatch.setattr(subprocess.Popen, "terminate", lambda proc: None)
            limit(0)
            assert client.recv(1) == b""
    assert not os.path.lexists(path)


def test_display_cleanup_preserves_live_or_replaced_endpoints(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # Keep the socket address short in deep test directories.
    path = Path("X0")
    with socket.socket(socket.AF_UNIX) as owned, socket.socket(socket.AF_UNIX) as other:
        owned.bind(str(path))
        pin = os.open(path, os.O_PATH | os.O_NOFOLLOW)
        try:
            launch._release_socket(Mock(returncode=None), path, pin)
            assert os.path.samestat(path.lstat(), os.fstat(pin))
            owned.close()
            path.unlink()
            other.bind(str(path))
            replacement = path.lstat()
            with pytest.raises(OSError, match="replaced"):
                launch._release_socket(Mock(returncode=-signal.SIGKILL), path, pin)
            assert os.path.samestat(path.lstat(), replacement)
        finally:
            os.close(pin)


class LaunchTests(unittest.TestCase):
    def test_display_number_stays_exclusive_and_is_released_on_exit(self):
        # Pin the random sample to force a collision before there is any X socket file.
        with launch._display_number() as number:
            candidate = int(number) - 10000
            with (
                patch.object(launch.secrets, "randbelow", return_value=candidate),
                self.assertRaisesRegex(OSError, "reserve"),
                launch._display_number(),
            ):
                self.fail("a reserved number was reused")
        with (
            patch.object(launch.secrets, "randbelow", return_value=candidate),
            launch._display_number() as again,
        ):
            self.assertEqual(again, number)

    def test_display_number_skips_an_existing_pathname_or_stale_lock(self):
        for prefix in ("/tmp/.X11-unix/X", "/tmp/.X1"):
            with (
                self.subTest(prefix=prefix),
                patch.object(
                    launch.os.path, "lexists", side_effect=lambda p, s=prefix: p.startswith(s)
                ),
                patch.object(launch.secrets, "randbelow", return_value=14),
                self.assertRaisesRegex(OSError, "reserve"),
                launch._display_number(),
            ):
                self.fail("the launcher may not reuse or unlink an existing X socket or lock")

    def test_stop_reaps_owned_process_group_even_if_session_leader_already_exited(self):
        proc = Mock(pid=314159, returncode=0)
        proc.poll.return_value = 0
        with patch.object(launch.os, "killpg") as kill:
            launch._stop(proc, 2)
        self.assertIn(call(proc.pid, signal.SIGTERM), kill.call_args_list)
        proc.wait.assert_called_with(timeout=2)

    def test_timed_out_server_stop_still_waits_and_reports_unconfirmed_shutdown(self):
        failure = subprocess.TimeoutExpired(["private-server", "-k"], 1)
        with patch.object(
            launch.subprocess, "run", side_effect=[failure, Mock(returncode=1)]
        ) as run:
            with self.assertRaisesRegex(OSError, "shutdown"):
                launch._shutdown(["private-server"], {"HOME": "private-home"}, 1)
        self.assertEqual([c.args[0][-1] for c in run.call_args_list], ["-k", "-w"])

    def test_failed_wait_is_fatal_even_if_kill_was_accepted(self):
        with patch.object(
            launch.subprocess, "run", side_effect=[Mock(returncode=0), Mock(returncode=2)]
        ):
            with self.assertRaisesRegex(OSError, "shutdown"):
                launch._shutdown(["private-server"], {"HOME": "private-home"}, 1)

    def test_xauthority_scoped_to_connection_setup_including_exceptions(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        with patch.dict(os.environ, XAUTHORITY="original"):
            with self.assertRaisesRegex(OSError, "connect"):
                with launch._private_authority(root):
                    self.assertEqual(os.environ["XAUTHORITY"], str(root / "auth"))
                    raise OSError("connect")
            self.assertEqual(os.environ["XAUTHORITY"], "original")

    def test_public_launcher_rejects_raw_masks_and_probe_mode_before_launch(self):
        for kwargs in ({"verified": (24,)}, {"probe": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(TypeError):
                open_game(wine="wine", action_report="actions.json", **kwargs)

    def test_launch_requires_valid_evidence_and_comparison_uses_diagnostic_inventory(self):
        with TemporaryDirectory() as tmp, patch("isaacvision.gym.env.launch._session") as session:
            path = Path(tmp) / "actions.json"
            path.write_text('{"passed": true, "actions": [24]}')
            with self.assertRaises(ValueError):
                open_game(config=DEFAULT_CONFIG, wine="wine", action_report=path)
            cfg = load_config(DEFAULT_CONFIG)
            context = open_comparison(config=cfg, control="mod")
            self.assertIsNotNone(context)
            session.assert_called_once_with(cfg, launch.CANDIDATES, comparison=True)

    def test_startup_requires_the_imported_pin_before_reading_any_save(self):
        cfg = load_config(DEFAULT_CONFIG)
        with patch.object(Path, "lstat") as lookup:
            with self.assertRaisesRegex(ValueError, "admission.baseline_sha256"):
                with launch._pinned_save(cfg):
                    self.fail("unconfigured baseline was accepted")
            lookup.assert_not_called()

    def test_open_game_reuses_the_validated_snapshot_without_overrides(self):
        cfg = load_config(DEFAULT_CONFIG)
        with (
            patch("isaacvision.gym.diagnostics.verified_actions", return_value=(0,)),
            patch.object(launch, "_session") as start,
        ):
            open_game(config=cfg)
        self.assertIs(start.call_args.args[0], cfg)

    def test_invalid_public_overrides_fail_before_report_or_process_access(self):
        cfg = load_config(DEFAULT_CONFIG)
        with patch("isaacvision.gym.diagnostics.verified_actions") as verify:
            for kwargs in (
                {"control": "unknown"},
                {"timeout": float("inf")},
                {"startup_timeout": 0},
                {"public_hud": 1},
                {"hide_minimap": 1},
            ):
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    open_game(config=cfg, **kwargs)
            verify.assert_not_called()

    def test_api_overrides_preserve_the_same_native_size_for_report_and_recorder(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "custom.toml"
            path.write_text(
                '[paths]\naction_report="actions-{width}x{height}-{minimap}.json"\n'
                "[display]\nwidth=1280\nheight=720\nhide_minimap=false\n"
                '[runtime]\ncontrol="keyboard"\n'
            )
            with (
                patch(
                    "isaacvision.gym.diagnostics.verified_actions", return_value=(0, 8)
                ) as verify,
                patch.object(launch, "_session") as start,
                patch("isaacvision.gym.diagnostics.replay.Recorder", autospec=True) as recorder,
            ):
                open_game(
                    config=path,
                    wine="alternate-wine",
                    action_report="run.json",
                    recorder=recorder,
                    timeout=1.5,
                    startup_timeout=90,
                    control="mod",
                    hide_minimap=True,
                )
            cfg = start.call_args.args[0]
            verify.assert_called_once_with(config=cfg)
            self.assertIs(verify.call_args.kwargs["config"], cfg)
            self.assertEqual(start.call_args.args[1:], ((0, 8), recorder))
            self.assertEqual(cfg.runtime.control, "mod")
            self.assertEqual(cfg.paths.wine, "alternate-wine")
            self.assertEqual((cfg.timeouts.startup, cfg.timeouts.step), (90, 1.5))
            self.assertTrue(cfg.display.hide_minimap)
            self.assertEqual(cfg.paths.action_report, Path.cwd() / "run.json")
            recorder.bind_size.assert_called_once_with((1280, 720))
            recorder.bind_minimap.assert_called_once_with(True)

    def test_open_game_minimap_override_and_explicit_report_share_effective_config(self):
        cfg = load_config(DEFAULT_CONFIG)
        for override, expected in ((True, True), (False, False), (None, True)):
            with (
                self.subTest(override=override),
                patch(
                    "isaacvision.gym.diagnostics.verified_actions", return_value=(0, 8)
                ) as verify,
                patch.object(launch, "_session") as start,
            ):
                open_game(config=cfg, action_report="explicit.json", hide_minimap=override)
                effective = start.call_args.args[0]
                self.assertIs(effective.display.hide_minimap, expected)
                verify.assert_called_once_with(config=effective)
                self.assertIs(verify.call_args.kwargs["config"], effective)
                self.assertEqual(effective.paths.action_report, Path.cwd() / "explicit.json")

    def test_open_game_omitted_minimap_switch_uses_hidden_default(self):
        local = Path(self.enterContext(TemporaryDirectory())) / "profile.toml"
        with (
            patch("isaacvision.config.loader._LOCAL_CONFIG", local),
            patch("isaacvision.gym.diagnostics.verified_actions", return_value=(0, 8)),
            patch.object(launch, "_session") as start,
        ):
            open_game()
            hidden = start.call_args.args[0]
            self.assertIs(hidden.display.hide_minimap, True)
            self.assertTrue(hidden.paths.action_report.name.endswith("-hidden.json"))
            local.write_text("[display]\nhide_minimap=false\n")
            open_game()
            native = start.call_args.args[0]
            self.assertIs(native.display.hide_minimap, False)
            self.assertTrue(native.paths.action_report.name.endswith("-native.json"))

    def test_explicit_report_skips_unused_aliased_path_before_launch(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            synced = root / "synced"
            synced.mkdir()
            (synced / "old.json").write_text("{}")
            self.enterContext(patch.dict("os.environ", {"OneDrive": str(synced)}))
            profile = root / "display.toml"
            profile.write_text(
                '[paths]\naction_report="actions-{minimap}.json"\n[display]\nhide_minimap=false\n'
            )
            (root / "actions-hidden.json").symlink_to(synced / "old.json")
            explicit = root / "selected.json"
            for source in (profile, load_config(profile)):
                with (
                    self.subTest(source=source),
                    patch(
                        "isaacvision.gym.diagnostics.verified_actions", return_value=(0,)
                    ) as gate,
                    patch.object(launch, "_session") as start,
                ):
                    open_game(config=source, hide_minimap=True, action_report=explicit)
                    selected = start.call_args.args[0]
                    self.assertIs(selected.display.hide_minimap, True)
                    self.assertEqual(selected.paths.action_report, explicit)
                    gate.assert_called_once_with(config=selected)
                with self.assertRaisesRegex(ValueError, "outside personal cloud data"):
                    open_game(config=source, hide_minimap=True, action_report=synced / "a")
                start.assert_called_once()

    def test_only_a_clean_wine_profile_gets_the_private_options_and_slot(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        config = root / "settings.toml"
        config.write_text(
            '[paths]\ngame_dir="install"\nluasocket="deps/input.dll"\n'
            "[display]\nwidth=1280\nheight=720\nmax_render_scale=2\nvsync=true\nhide_minimap=false\n"
        )
        cfg = load_config(config)
        work = root / "session"
        user = work / "prefix/drive_c/users/player"
        user.mkdir(parents=True)
        with patch.object(launch, "stage_game") as stage:
            launch._stage(work, cfg)
        stage.assert_called_once_with(work / "game", cfg.paths, scenario=False)
        (user / "Documents").symlink_to(work / "home/Documents", target_is_directory=True)
        with patch.object(launch.subprocess, "run") as run:
            who, save = launch._configure(["guard", "wine"], work, {}, None, cfg)
        self.assertEqual(run.call_args.args[0][:3], ["guard", "wine", "reg"])
        self.assertEqual(run.call_args.kwargs["timeout"], cfg.timeouts.wine_setup)
        self.assertEqual(run.call_args.kwargs["umask"], 0o077)
        self.assertEqual(who, "player")
        opts = Path("Documents/My Games/Binding of Isaac Repentance/options.ini")
        self.assertEqual(save, (work / "home" / opts).parent)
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
            "TryImportSave=0",
            "MusicEnabled=0",
            "EnableDebugConsole=0",
        ):
            self.assertIn(option, ini.splitlines())
        self.assertNotIn("HudOffset=", ini)
        self.assertNotIn("MapOpacity=", ini)
        with patch.object(launch.subprocess, "run"), self.assertRaises(FileExistsError):
            launch._configure(["guard", "wine"], work, {}, None, cfg)

    def test_hidden_minimap_options_are_fixed_in_private_ini(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        config = root / "settings.toml"
        config.write_text('[paths]\ngame_dir="install"\n')
        cfg = load_config(config)
        work = root / "session"
        user = work / "prefix/drive_c/users/player"
        user.mkdir(parents=True)
        with patch.object(launch.subprocess, "run"):
            _, save = launch._configure(["guard", "wine"], work, {}, None, cfg)
        self.assertEqual(save, user / "Documents/My Games/Binding of Isaac Repentance")
        ini = (save / "options.ini").read_text()
        self.assertIn("HudOffset=1.0000", ini.splitlines())
        self.assertIn("MapOpacity=0.0000", ini.splitlines())

    def test_unsafe_wine_user_is_rejected_before_writing_options(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        cfg = load_config(DEFAULT_CONFIG)
        for name in ("a" * 65, "u\\ser", "u\nser", "user.", "-player"):
            user = root / "prefix/drive_c/users" / name
            user.mkdir(parents=True)
            with (
                self.subTest(name=name),
                patch.object(launch.subprocess, "run"),
                self.assertRaisesRegex(ValueError, "Wine user name"),
            ):
                launch._configure(["wine"], root, {}, None, cfg)
            user.rmdir()

    def test_never_creates_saves_if_documents_escape_or_profile_is_ambiguous(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        work = root / "session"
        private = work / "prefix/drive_c/users"
        user = private / "player"
        user.mkdir(parents=True)
        (private / "Public").mkdir()
        outside = root / "personal"
        outside.mkdir()
        docs = user / "Documents"
        docs.symlink_to(outside)
        with patch.object(launch.subprocess, "run"):
            with self.assertRaisesRegex(ValueError, "documents"):
                launch._configure(["wine"], work, {}, None, load_config(DEFAULT_CONFIG))
            self.assertEqual(list(outside.iterdir()), [])
            docs.unlink()
            (private / "another").mkdir()
            with self.assertRaisesRegex(ValueError, "profile"):
                launch._configure(["wine"], work, {}, None, load_config(DEFAULT_CONFIG))
            self.assertFalse(docs.exists())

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
            IV_ADMISSION="0",
            XAUTHORITY="personal",
            XDG_DATA_HOME="personal",
            WINEPREFIX="personal",
            SteamAppId="personal",
            WAYLAND_DISPLAY="personal",
            DBUS_SESSION_BUS_ADDRESS="personal",
            LD_PRELOAD="personal",
            BOX64_LD_LIBRARY_PATH="personal",
        ):
            env = launch._environment(load_config(path), root, ":27", "f" * 32, 5678)
            self.assertEqual(os.environ["DISPLAY"], ":25")
            self.assertEqual(os.environ["LP_NUM_THREADS"], "99")
        self.assertEqual(env["IV_CONTROL"], "keyboard")
        self.assertEqual(env["IV_COMPARISON"], "0")
        self.assertEqual(env["IV_ISOLATED_BOOTSTRAP"], "1")
        self.assertEqual(env["IV_ADMISSION"], "1")
        self.assertNotIn("personal", env.values())
        for key in (
            "XAUTHORITY",
            "HOME",
            "WINEPREFIX",
            "TMPDIR",
            "XDG_RUNTIME_DIR",
            "XDG_DATA_HOME",
        ):
            self.assertTrue(Path(env[key]).is_relative_to(root))
        self.assertEqual(env["DISPLAY"], ":27")
        self.assertEqual(env["IV_CONNECT_TIMEOUT"], "1.5")
        self.assertEqual(env["IV_IDLE_TIMEOUT"], "125")
        self.assertEqual(env["IV_PAUSE_RENDERS"], "19")
        self.assertEqual(env["LP_NUM_THREADS"], "4")
        self.assertEqual(env["LIBGL_ALWAYS_SOFTWARE"], "0")
        self.assertEqual(env["IV_BOX64"], str(root / "bin/box64"))
        self.assertEqual(env["IV_WINE_HOME"], str(root / "wine"))
        self.assertEqual(env["IV_X86_LIB_DIR"], str(root / "libs"))

    def test_private_wine_disables_adapter_discovery_without_inheriting_overrides(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        config = load_config(DEFAULT_CONFIG)
        parent = "nsiproxy.sys=b;unrelated=n"
        with patch.dict(os.environ, WINEDLLOVERRIDES=parent):
            env = launch._environment(config, root, ":3", "b" * 32, 2345)
            self.assertEqual(os.environ["WINEDLLOVERRIDES"], parent)
        overrides = env["WINEDLLOVERRIDES"].split(";")
        self.assertEqual(
            [item for item in overrides if item.startswith("nsiproxy")], ["nsiproxy.sys="]
        )
        self.assertNotIn("unrelated=n", overrides)
        self.assertIn("winemenubuilder.exe=d", overrides)
        self.assertNotIn("WINEDLLOVERRIDES", launch._desktop_environment(root))

    def test_wrapper_defaults_do_not_leak_from_the_parent_environment(self):
        path = Path(self.enterContext(TemporaryDirectory())) / "settings.toml"
        path.write_text('[paths]\nbox64=""\nwine_home=""\nx86_lib_dir=""\n')
        with patch.dict(os.environ, IV_BOX64="stray", IV_WINE_HOME="stray", IV_X86_LIB_DIR="stray"):
            env = launch._environment(load_config(path), path.parent, ":3", "b" * 32, 2345)
            self.assertTrue({"IV_BOX64", "IV_WINE_HOME", "IV_X86_LIB_DIR"}.isdisjoint(env))

    def test_second_session_cannot_replace_process_display_credentials(self):
        path = Path(self.enterContext(TemporaryDirectory())) / "settings.toml"
        path.write_text('[paths]\ntemp_dir="temp"\ngame_dir="game"\n')
        cfg = load_config(path)
        with (
            patch.object(launch, "wine_commands", return_value=("wine", ["wineserver"])),
            patch.object(
                launch, "_pinned_save", return_value=nullcontext((b"sample", 1, "a" * 64))
            ),
            patch.object(launch, "require_support"),
            patch.object(launch, "_stage", side_effect=OSError("cannot stage")) as stage,
        ):
            with launch._SESSION_LOCK, self.assertRaisesRegex(RuntimeError, "one active game"):
                with open_comparison(config=cfg, control="mod"):
                    self.fail("second game started")
            stage.assert_not_called()
            with self.assertRaisesRegex(OSError, "cannot stage"):
                with open_comparison(config=cfg, control="mod"):
                    self.fail("game started without staging")
            self.assertFalse(launch._SESSION_LOCK.locked())
            self.assertEqual(list(cfg.paths.temp_dir.iterdir()), [])
