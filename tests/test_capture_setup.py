import hashlib
import json
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from isaacvision.capture import installation, reinstall, setup, wizard as ui
from isaacvision.capture.aspect import WINDOW_SIZES


class CaptureSetupTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(shutil, "disk_usage", return_value=SimpleNamespace(free=100 * 1024**3)))
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.bundle = self.base / "bundle"
        (self.bundle / "payload/isaacvision_observer").mkdir(parents=True)
        (self.bundle / "IsaacVision.exe").write_bytes(b"exe")
        installer = self.bundle / "payload/ReShade_Setup_6.9.1_Addon.exe"
        installer.write_bytes(b"installer")
        (self.bundle / "payload/IsaacVision.addon32").write_bytes(b"addon")
        (self.bundle / "payload/ReShade.ini").write_bytes(b"[GENERAL]\n")
        (self.bundle / "payload/isaacvision_observer/main.lua").write_bytes(b"-- mod")
        (self.bundle / "payload/isaacvision_observer/metadata.xml").write_bytes(b"<metadata/>")
        self.game = self.base / "game"
        self.game.mkdir()
        (self.game / "isaac-ng.exe").write_bytes(b"game")
        self.save = self.base / "save"
        self.save.mkdir()
        (self.game / "savedatapath.txt").write_text(f"Save Data Path: {self.save}\n", encoding="utf-8")
        self.root = self.base / "user-data"
        self.root.mkdir()
        self.root_patch = patch.object(setup, "ROOT", self.root)
        self.root_patch.start()
        self.game_patch = patch.object(setup, "is_supported_game", return_value=True)
        self.game_patch.start()
        self.sha_patch = patch.object(setup, "sha256", side_effect=self.fake_sha)
        self.sha_patch.start()
        self.running_patch = patch.object(setup, "game_running", return_value=False)
        self.running_patch.start()

    def tearDown(self):
        self.running_patch.stop()
        self.sha_patch.stop()
        self.game_patch.stop()
        self.root_patch.stop()
        self.temp.cleanup()

    @staticmethod
    def fake_sha(path):
        if path.name == "ReShade_Setup_6.9.1_Addon.exe":
            return setup.INSTALLER_SHA256
        if path.name == "opengl32.dll" and path.read_bytes() == b"official reshade dll":
            return setup.RESHADE_OPENGL_SHA256
        return hashlib.sha256(path.read_bytes()).hexdigest().upper()

    def patch_external_installer_sha(self, external):
        self.sha_patch.stop()

        def sha(path):
            if path == external:
                return setup.INSTALLER_SHA256
            return self.fake_sha(path)

        self.sha_patch = patch.object(setup, "sha256", side_effect=sha)
        self.sha_patch.start()

    def test_install_creates_config_and_activation_last(self):
        calls = []

        def installer_run(args, **kwargs):
            calls.append(args)
            game_dir = Path(args[-1]).parent
            (game_dir / "ReShade.ini").write_bytes(b"official generated settings")
            (game_dir / "opengl32.dll").write_bytes(b"official reshade dll")
            return type("Result", (), {"returncode": 0, "stdout": "", "stderr": ""})()

        publish = installation.write_text_atomic

        def check_before_publish(path, text):
            if path == self.root / "worker.txt":
                config = json.loads((self.root / "install.json").read_text("utf-8"))
                self.assertEqual(config["bundle"], str(self.bundle))
                self.assertEqual((self.root / "logpath.txt").read_text("utf-8").strip(), config["log_path"])
                for name in ("IsaacVision.addon32", "ReShade.ini", "isaacvision_observer/main.lua",
                             "isaacvision_observer/metadata.xml"):
                    dest = self.game / ("mods" if "/" in name else "") / name
                    self.assertEqual(dest.read_bytes(), (self.bundle / "payload" / name).read_bytes())
            publish(path, text)

        with (patch.object(setup.subprocess, "run", side_effect=installer_run),
              patch.object(installation, "write_text_atomic", side_effect=check_before_publish)):
            setup.install(self.bundle, self.game, "hevc")
        config = json.loads((self.root / "install.json").read_text(encoding="utf-8"))
        self.assertEqual(config["codec"], "hevc")
        self.assertEqual(config["window_size"], "keep")
        self.assertEqual(config["game_dir"], str(self.game.resolve()))
        self.assertEqual(config["log_path"], str(self.save / "log.txt"))
        self.assertEqual((self.root / "logpath.txt").read_text(encoding="utf-8"), str(self.save / "log.txt") + "\n")
        self.assertEqual((self.root / "worker.txt").read_text(encoding="utf-8"), str((self.bundle / "IsaacVision.exe").resolve()) + "\n")
        self.assertTrue((self.game / "mods/isaacvision_observer/main.lua").is_file())
        self.assertEqual(calls[0][1:4], ["--headless", "--api", "opengl"])
        self.assertEqual(Path(calls[0][0]).parent, Path(self.bundle / "payload"))
        self.assertEqual((self.game / "ReShade.ini").read_bytes(), b"[GENERAL]\n")
        self.assertTrue((self.game / "opengl32.dll").is_file())
        self.assertTrue((self.bundle / "data/runs").is_dir())
        self.assertFalse((self.root / "runs").exists())

    def _activate(self):
        def installer(*args, **kwargs):
            (self.game / "opengl32.dll").write_bytes(b"official reshade dll")
            return SimpleNamespace(returncode=0)

        with patch.object(setup.subprocess, "run", side_effect=installer):
            setup.install(self.bundle, self.game, "lossless")
        # The transfer ZIP has no installation executable once setup is over.
        (self.bundle / setup.INSTALLER_RELATIVE).unlink()

    def test_foreign_bundle_and_damaged_binding_cannot_uninstall(self):
        self._activate()
        other = self.base / "other"
        shutil.copytree(self.bundle, other)
        worker = self.root / "worker.txt"
        manifest = self.root / "install.json"
        original = manifest.read_bytes()
        for bundle, content, exe in ((other, original, self.bundle / "IsaacVision.exe"),
                                     (self.bundle, original, other / "IsaacVision.exe"),
                                     (self.bundle, b"{", self.bundle / "IsaacVision.exe")):
            with self.subTest(bundle=bundle, exe=exe, content=content):
                worker.write_text(str(exe), "utf-8")
                manifest.write_bytes(content)
                before = {p: p.read_bytes() for p in self.base.rglob("*") if p.is_file()}
                with self.assertRaises(RuntimeError):
                    setup.uninstall(bundle)
                self.assertEqual({p: p.read_bytes() for p in self.base.rglob("*") if p.is_file()}, before)

    def test_unproven_runtime_ownership_preserves_reused_files(self):
        dll = self.game / "opengl32.dll"
        ini = self.game / "ReShade.ini"
        dll.write_bytes(b"official reshade dll")
        ini.write_bytes((self.bundle / "payload/ReShade.ini").read_bytes())
        for mode in (None, "unknown", "legacy"):
            with self.subTest(mode=mode):
                setup.install(self.bundle, self.game, "lossless")
                path = self.root / "install.json"
                config = json.loads(path.read_bytes())
                self.assertEqual(config["record_version"], 1)
                config.pop("reshade_mode")
                if mode == "legacy":
                    config.pop("record_version")
                elif mode:
                    config["reshade_mode"] = mode
                path.write_text(json.dumps(config), "utf-8")
                setup.uninstall(self.bundle)
                self.assertEqual(dll.read_bytes(), b"official reshade dll")
                self.assertEqual(ini.read_bytes(), b"[GENERAL]\n")

    def test_interrupted_copy_leaves_no_component_and_allows_retry(self):
        copy = shutil.copyfileobj
        for filename in ("IsaacVision.addon32", "main.lua", "metadata.xml", "ReShade.ini"):
            def interrupt(src, dst):
                if Path(src.name).name == filename:
                    dst.write(src.read(2))
                    raise OSError("disk full")
                copy(src, dst)

            def installer(*args, **kwargs):
                (self.game / "opengl32.dll").write_bytes(b"official reshade dll")
                return SimpleNamespace(returncode=0)

            with (self.subTest(filename=filename), patch.object(shutil, "copyfileobj", interrupt),
                  patch.object(setup.subprocess, "run", side_effect=installer)):
                with self.assertRaisesRegex(OSError, "disk full"):
                    setup.install(self.bundle, self.game, "lossless")
                self.assertEqual(setup.install_mode(self.game), "install")
                self.assertFalse(list(self.root.iterdir()))
                self.assertFalse(list(self.game.rglob(".iv-*")))
        self._activate()

    def test_competing_activation_is_preserved_on_rollback(self):
        dll = self.game / "opengl32.dll"
        dll.write_bytes(b"official reshade dll")
        publish = installation.write_text_atomic

        def compete(path, text):
            if path.name == "worker.txt":
                path.write_text("foreign", encoding="utf-8")
            publish(path, text)

        with patch.object(installation, "write_text_atomic", side_effect=compete):
            with self.assertRaises(FileExistsError):
                setup.install(self.bundle, self.game, "lossless")
        self.assertEqual([p.name for p in self.root.iterdir()], ["worker.txt"])
        self.assertEqual((self.root / "worker.txt").read_text("utf-8"), "foreign")
        self.assertFalse((self.game / "IsaacVision.addon32").exists())
        self.assertEqual(dll.read_bytes(), b"official reshade dll")

    def test_only_launch_reuses_binding_even_without_installer(self):
        self._activate()
        before = {f: f.read_bytes() for f in self.root.iterdir()}
        with (patch.object(setup.os, "startfile") as launch,
              patch.object(setup.subprocess, "run") as run,
              patch.object(setup, "install") as install):
            setup.launch_game(self.bundle)
            launch.assert_called_once_with("steam://rungameid/250900")
            run.assert_not_called()
            install.assert_not_called()
        self.assertEqual(before, {f: f.read_bytes() for f in self.root.iterdir()})

    def _replacement(self):
        self._activate()
        installer = self.bundle / setup.INSTALLER_RELATIVE
        dll = b"official reshade dll"
        with zipfile.ZipFile(installer, "w") as z:
            z.writestr("ReShade32.dll", dll)
        digest = hashlib.sha256(dll).hexdigest().upper()
        mock = patch.object(setup, "RESHADE_OPENGL_SHA256", digest)
        mock.start()
        self.addCleanup(mock.stop)
        (self.game / "ReShade.ini").write_text("[ADDON]\nDisabledAddons=IsaacVision\n", "utf-8")
        (self.game / "ReShade.log").write_bytes(b"old log")
        return installer

    def _snapshot(self):
        return {p: p.read_bytes() for p in self.base.rglob("*") if p.is_file()}

    def test_reinstall_previously_reused_runtime_keeps_non_targets_and_clears_old_settings(self):
        installer = self._replacement()
        manifest = self.root / "install.json"
        config = json.loads(manifest.read_text("utf-8"))
        config["reshade_mode"] = "reuse"
        manifest.write_text(json.dumps(config), "utf-8")
        keep = [self.game / name for name in (
            "ReShadePreset.ini", "reshade-shaders/Shaders/My.fx", "custom.addon32",
            "mods/other/main.lua", "mods/isaacvision_observer/custom.txt",
        )] + [self.bundle / "data/runs/old.ivc"]
        for item in keep:
            item.parent.mkdir(parents=True, exist_ok=True)
            item.write_bytes(b"original")
        before = self._snapshot()
        plan = reinstall.prepare(self.bundle, self.game, "lossless", installer)
        self.assertEqual(self._snapshot(), before)
        self.assertIn("不备份", plan.prompt())
        self.assertIn("ReShade.log", plan.prompt())
        self.assertNotIn("ReShadePreset.ini", plan.prompt())
        with patch.object(setup.os, "startfile") as launch:
            reinstall.replace_confirmed(plan)
            launch.assert_not_called()
        self.assertEqual(setup.installation(self.bundle)["reshade_mode"], "install")
        self.assertFalse((self.game / "ReShade.log").exists())
        self.assertEqual((self.game / "ReShade.ini").read_bytes(), b"[GENERAL]\n")
        self.assertFalse(list(self.base.rglob("*.bak")))
        self.assertFalse(list(self.base.rglob(".iv-*")))
        self.assertTrue(all(item.read_bytes() == b"original" for item in keep))
        setup.uninstall(self.bundle, confirm_backup=lambda _: self.fail("unexpected backup"))
        self.assertTrue(all(item.read_bytes() == b"original" for item in keep))
        self.assertFalse((self.game / "opengl32.dll").exists())

    def test_reinstall_known_mod_without_manifest_or_addon(self):
        installer = self._replacement()
        for item in self.root.iterdir():
            item.unlink()
        (self.game / "IsaacVision.addon32").unlink()
        plan = reinstall.prepare(self.bundle, self.game, "lossless", installer)
        reinstall.replace_confirmed(plan)
        self.assertEqual((self.game / "IsaacVision.addon32").read_bytes(), b"addon")
        self.assertTrue((self.root / "worker.txt").exists())

    def test_reinstall_preflight_refuses_unknown_or_unverified_inputs(self):
        installer = self._replacement()
        for target in (self.game / "IsaacVision.addon32", self.game / "opengl32.dll",
                       self.game / "mods/isaacvision_observer/main.lua",
                       self.game / "mods/isaacvision_observer/metadata.xml", installer):
            with self.subTest(target=target):
                original = target.read_bytes()
                target.write_bytes(b"unrecognized file")
                before = self._snapshot()
                with self.assertRaises((RuntimeError, ValueError)):
                    reinstall.prepare(self.bundle, self.game, "lossless", installer)
                self.assertEqual(before, self._snapshot())
                target.write_bytes(original)
        with zipfile.ZipFile(installer, "w") as z:
            z.writestr("ReShade32.dll", b"wrong runtime")
        before = self._snapshot()
        with self.assertRaisesRegex(RuntimeError, "校验失败"):
            reinstall.prepare(self.bundle, self.game, "lossless", installer)
        self.assertEqual(before, self._snapshot())

    def test_reinstall_rejects_unknown_record_version_before_confirmation(self):
        installer = self._replacement()
        path = self.root / "install.json"
        config = json.loads(path.read_bytes())
        config["record_version"] = 999
        path.write_text(json.dumps(config), "utf-8")
        before = self._snapshot()
        with self.assertRaises(RuntimeError):
            reinstall.prepare(self.bundle, self.game, "lossless", installer)
        self.assertEqual(before, self._snapshot())

    def test_reinstall_revalidates_everything_after_confirmation(self):
        installer = self._replacement()
        for target in (self.game / "ReShade.log", self.game / "ReShade.ini", self.root / "logpath.txt",
                       self.game / "mods/isaacvision_observer/main.lua"):
            with self.subTest(target=target):
                plan = reinstall.prepare(self.bundle, self.game, "lossless", installer)
                original = target.read_bytes()
                target.write_bytes(b"concurrent edit")
                before = self._snapshot()
                with self.assertRaises(RuntimeError):
                    reinstall.replace_confirmed(plan)
                self.assertEqual(before, self._snapshot())
                target.write_bytes(original)
        plan = reinstall.prepare(self.bundle, self.game, "lossless", installer)
        before = self._snapshot()
        with patch.object(setup, "game_running", return_value=True), self.assertRaises(RuntimeError):
            reinstall.replace_confirmed(plan)
        self.assertEqual(before, self._snapshot())
        with patch.object(reinstall.os, "fsync", side_effect=OSError("disk full")), self.assertRaises(OSError):
            reinstall.replace_confirmed(plan)
        self.assertEqual(before, self._snapshot())

    def test_reinstall_never_rebinds_a_different_game_or_deletes_hard_links(self):
        installer = self._replacement()
        manifest = self.root / "install.json"
        original = manifest.read_bytes()
        manifest.write_text(json.dumps({"game_dir": str(self.base / "other")}), "utf-8")
        before = self._snapshot()
        with self.assertRaisesRegex(RuntimeError, "其他游戏"):
            reinstall.prepare(self.bundle, self.game, "lossless", installer)
        self.assertEqual(before, self._snapshot())
        manifest.write_bytes(original)
        (self.base / "shared.ini").hardlink_to(self.game / "ReShade.ini")
        before = self._snapshot()
        with self.assertRaisesRegex(RuntimeError, "链接"):
            reinstall.prepare(self.bundle, self.game, "lossless", installer)
        self.assertEqual(before, self._snapshot())

    def test_locked_reinstall_target_blocks_deletion_of_every_file(self):
        installer = self._replacement()
        plan = reinstall.prepare(self.bundle, self.game, "lossless", installer)
        before = self._snapshot()
        with (self.game / "ReShade.log").open("rb"), self.assertRaisesRegex(RuntimeError, "占用"):
            reinstall.replace_confirmed(plan)
        self.assertEqual(before, self._snapshot())

    def test_empty_observer_directory_survives_failed_install_then_can_be_reused(self):
        folder = self.game / "mods/isaacvision_observer"
        folder.mkdir(parents=True)
        self.assertEqual(setup.install_mode(self.game), "install")
        with patch.object(setup.subprocess, "run", return_value=SimpleNamespace(returncode=1)):
            with self.assertRaisesRegex(RuntimeError, "官方安装器失败"):
                setup.install(self.bundle, self.game, "lossless")
        self.assertTrue(folder.is_dir())
        self.assertFalse(list(folder.iterdir()))
        self._activate()
        self.assertTrue((folder / "main.lua").is_file())

    def test_junction_is_identified_before_any_child_is_read_or_written(self):
        import _winapi
        outside = self.base / "unrelated"
        outside.mkdir()
        marker = outside / "main.lua"
        marker.write_bytes(b"unrelated mod")
        for rel in ("mods", "mods/isaacvision_observer"):
            with self.subTest(path=rel):
                junction = self.game / rel
                junction.parent.mkdir(exist_ok=True)
                _winapi.CreateJunction(str(outside), str(junction))
                try:
                    with patch.object(setup.subprocess, "run") as run:
                        with self.assertRaisesRegex(RuntimeError, "junction") as cause:
                            setup.install(self.bundle, self.game, "hevc")
                        run.assert_not_called()
                    self.assertIn(str(junction), str(cause.exception))
                    self.assertEqual(list(outside.iterdir()), [marker])
                    self.assertEqual(marker.read_bytes(), b"unrelated mod")
                finally:
                    junction.rmdir()

    def test_unexpected_directory_change_after_confirmation_preserves_installation(self):
        import _winapi
        installer = self._replacement()
        plan = reinstall.prepare(self.bundle, self.game, "lossless", installer)
        folder = self.game / "mods/isaacvision_observer"
        outside = self.base / "relocated"
        folder.rename(outside)
        _winapi.CreateJunction(str(outside), str(folder))
        try:
            with self.assertRaisesRegex(RuntimeError, "junction"):
                reinstall.replace_confirmed(plan)
            self.assertTrue((self.root / "worker.txt").exists())
            self.assertEqual((self.game / "IsaacVision.addon32").read_bytes(), b"addon")
            self.assertEqual((outside / "main.lua").read_bytes(), b"-- mod")
        finally:
            folder.rmdir()

    def test_known_addon_alone_without_runtime_or_activation_can_be_repaired(self):
        installer = self._replacement()
        for path in self.root.iterdir():
            path.unlink()
        for path in (self.game / "mods/isaacvision_observer").iterdir():
            path.unlink()
        for name in ("opengl32.dll", "ReShade.ini", "ReShade.log"):
            (self.game / name).unlink()
        self.assertEqual(setup.install_mode(self.game), "reinstall")
        plan = reinstall.prepare(self.bundle, self.game, "lossless", installer)
        self.assertIn("补装", plan.prompt())
        self.assertEqual(set(plan.old), {self.game / "IsaacVision.addon32"})
        reinstall.replace_confirmed(plan)
        self.assertEqual((self.game / "opengl32.dll").read_bytes(), b"official reshade dll")
        self.assertTrue((self.game / "mods/isaacvision_observer/main.lua").is_file())

    def test_only_valid_activation_remains_after_external_removal(self):
        installer = self._replacement()
        for path in (self.game / "mods/isaacvision_observer").iterdir():
            path.unlink()
        for name in ("opengl32.dll", "IsaacVision.addon32", "ReShade.ini", "ReShade.log"):
            (self.game / name).unlink()
        plan = reinstall.prepare(self.bundle, self.game, "lossless", installer)
        self.assertTrue(all(path.parent == self.root for path in plan.old))
        reinstall.replace_confirmed(plan)
        with patch.object(setup.os, "startfile") as launch:
            setup.launch_game(self.bundle)
            launch.assert_called_once_with(setup.STEAM_URI)

    def test_upgrade_replaces_only_the_known_plugin_before_steam_launch(self):
        self._activate()
        addon = self.game / "IsaacVision.addon32"
        previous = setup.sha256(addon)
        (self.bundle / "payload/IsaacVision.addon32").write_bytes(b"rebuilt")
        before = {f: f.read_bytes() for f in self.game.rglob("*") if f.is_file() and f != addon}
        with (patch.object(setup, "PREVIOUS_ADDONS", {previous}),
              patch.object(ui, "find_game", return_value=self.game),
              patch.object(ui.messagebox, "askyesno", side_effect=[False, True]),
              patch.object(ui.messagebox, "showerror") as error,
              patch.object(setup.os, "startfile") as launch):
            with self.assertRaisesRegex(RuntimeError, "更新采集插件"):
                setup.launch_game(self.bundle)
            wizard = ui.Wizard(self.bundle)
            wizard.window.withdraw()
            self.addCleanup(wizard.window.destroy)
            self.assertEqual(wizard.install_button.cget("text"), "安装并启动")
            self.assertEqual(wizard.update_button.cget("text"), "更新采集插件")
            self.assertTrue(wizard.launch_button.instate(["disabled"]))
            wizard.update_button.invoke()
            self.assertEqual(addon.read_bytes(), b"addon")
            wizard.update_button.invoke()
            error.assert_not_called()
            self.assertEqual(addon.read_bytes(), b"rebuilt")
            self.assertEqual(before, {f: f.read_bytes() for f in self.game.rglob("*") if f.is_file() and f != addon})
            self.assertTrue(wizard.launch_button.instate(["!disabled"]))
            launch.assert_not_called()
            setup.launch_game(self.bundle)
            launch.assert_called_once_with(setup.STEAM_URI)
            setup.uninstall(self.bundle)
        self.assertFalse(addon.exists())

    def test_upgrade_refuses_unknown_or_running_plugin_and_failed_replace_keeps_original(self):
        self._activate()
        addon = self.game / "IsaacVision.addon32"
        (self.bundle / "payload/IsaacVision.addon32").write_bytes(b"new")
        with self.assertRaises(RuntimeError):
            setup.update_addon(self.bundle)
        with patch.object(setup, "PREVIOUS_ADDONS", {setup.sha256(addon)}):
            with patch.object(setup, "game_running", return_value=True), self.assertRaises(RuntimeError):
                setup.update_addon(self.bundle)
            with patch.object(setup.os, "replace", side_effect=PermissionError), self.assertRaises(PermissionError):
                setup.update_addon(self.bundle)
        self.assertEqual(addon.read_bytes(), b"addon")
        self.assertFalse(list(self.game.glob(".iv-update-*")))

    def test_no_launch_without_valid_installation_or_when_game_running(self):
        with patch.object(setup.os, "startfile") as launch:
            with self.assertRaises(RuntimeError):
                setup.launch_game(self.bundle)
            self._activate()
            with patch.object(setup, "game_running", return_value=True), self.assertRaises(RuntimeError):
                setup.launch_game(self.bundle)
            with self.assertRaises(RuntimeError):
                setup.launch_game(self.base / "other")
            (self.game / "IsaacVision.addon32").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "IsaacVision.addon32"):
                setup.launch_game(self.bundle)
            launch.assert_not_called()

    def test_steam_handler_error_does_not_disable_capture(self):
        self._activate()
        with patch.object(setup.os, "startfile", side_effect=OSError("Steam unavailable")):
            with self.assertRaisesRegex(RuntimeError, "Steam"):
                setup.launch_game(self.bundle)
        self.assertTrue((self.root / "worker.txt").is_file())

    def test_wizard_switches_to_only_launch_and_keeps_old_recordings_on_uninstall(self):
        old = self.root / "runs/old.ivc"
        old.parent.mkdir()
        old.write_bytes(b"old")
        (self.root / "status.json").write_text('{"status": "old-status"}', "utf-8")
        with patch.object(ui, "find_game", return_value=self.game):
            wizard = ui.Wizard(self.bundle)
        wizard.window.withdraw()
        self.addCleanup(wizard.window.destroy)
        self.assertTrue(wizard.launch_button.instate(["disabled"]))
        self._activate()
        data = self.bundle / "data"
        new = data / "runs/new.ivc"
        new.write_bytes(b"new")
        (data / "status.json").write_text('{"status": "current-run"}', "utf-8")
        wizard._refresh()
        self.assertFalse(wizard.agree.get())
        self.assertFalse(wizard.install_options.winfo_manager())
        self.assertTrue(wizard.launch_button.instate(["!disabled"]))
        self.assertTrue(wizard.install_button.instate(["!disabled"]))
        self.assertIn("current-run", wizard.notice.get())
        self.assertNotIn("old-status", wizard.notice.get())
        with (patch.object(setup.os, "startfile") as launch,
              patch.object(ui.messagebox, "showerror") as error,
              patch.object(ui.filedialog, "askopenfilename") as picker,
              patch("isaacvision.capture.preview.open_preview") as preview):
            wizard.launch_button.invoke()
            wizard.launch_button.invoke()
            launch.assert_called_once_with("steam://rungameid/250900")
            error.assert_not_called()
            picker.assert_not_called()
            wizard._open_data()
            launch.assert_called_with(str(data))
            wizard._preview()
            preview.assert_called_once_with(wizard.window, data / "runs")
        setup.uninstall(self.bundle)
        wizard._refresh()
        self.assertTrue(wizard.launch_button.instate(["disabled"]))
        self.assertTrue(wizard.install_button.instate(["!disabled"]))
        self.assertEqual(wizard.install_options.winfo_manager(), "pack")
        self.assertEqual(old.read_bytes(), b"old")
        self.assertEqual(new.read_bytes(), b"new")

    def test_space_is_checked_on_the_application_volume(self):
        with (patch.object(setup.shutil, "disk_usage", return_value=SimpleNamespace(free=0)) as usage,
              patch.object(setup.subprocess, "run") as run):
            with self.assertRaisesRegex(RuntimeError, "程序所在盘"):
                setup.install(self.bundle, self.game, "lossless")
            usage.assert_called_once_with(self.bundle / "data/runs")
            run.assert_not_called()
        self.assertFalse((self.root / "runs").exists())

    def test_unusable_data_directory_never_falls_back_to_appdata(self):
        (self.bundle / "data").write_bytes(b"do not replace")
        with patch.object(setup.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "同名文件"):
                setup.install(self.bundle, self.game, "lossless")
            run.assert_not_called()
        self.assertEqual((self.bundle / "data").read_bytes(), b"do not replace")
        self.assertFalse((self.root / "runs").exists())

    def test_existing_reshade_is_never_overwritten_or_installed(self):
        preset = self.game / "ReShade.ini"
        preset.write_bytes(b"user preset")
        with patch.object(setup.subprocess, "run") as run:
            with self.assertRaises(RuntimeError):
                setup.install(self.bundle, self.game, "hevc")
        run.assert_not_called()
        self.assertEqual(preset.read_bytes(), b"user preset")

    def test_running_game_blocks_install(self):
        self.running_patch.stop()
        self.running_patch = patch.object(setup, "game_running", return_value=True)
        self.running_patch.start()
        with patch.object(setup.subprocess, "run") as run:
            with self.assertRaises(RuntimeError):
                setup.install(self.bundle, self.game, "hevc")
        run.assert_not_called()

    def test_rewritten_sidecars_backed_up_and_reinstall_possible(self):
        def install(args, **kwargs):
            self.game.joinpath("opengl32.dll").write_bytes(b"official reshade dll")
            self.game.joinpath("ReShade.log").write_bytes(b"setup log")
            self.game.joinpath("ReShade.ini").write_bytes(b"generated")
            self.game.joinpath("ReShadePreset.ini").write_bytes(b"")
            return type("Result", (), {"returncode": 0})()

        with patch.object(setup.subprocess, "run", side_effect=install):
            setup.install(self.bundle, self.game, "hevc")
            (self.game / "ReShade.ini").write_bytes(b"runtime settings")
            (self.game / "ReShade.log").write_bytes(b"runtime log")
            setup.uninstall(self.bundle)
            self.assertEqual(setup.reshade_mode(self.game), "install")
            self.assertEqual(next(self.game.glob("ReShade.ini.*.bak")).read_bytes(), b"runtime settings")
            self.assertEqual(next(self.game.glob("ReShade.log.*.bak")).read_bytes(), b"runtime log")
            setup.install(self.bundle, self.game, "lossless")
            self.assertEqual(json.loads((self.root / "install.json").read_text("utf-8"))["codec"], "lossless")

    def _legacy_activation(self):
        config = dict(game_dir=str(self.game), bundle=str(self.bundle), reshade_mode="install",
                      codec="lossless", log_path=str(self.save / "log.txt"), single_player_consent=True)
        (self.root / "worker.txt").write_text(str(self.bundle / "IsaacVision.exe"), "utf-8")
        (self.root / "logpath.txt").write_text(config["log_path"], "utf-8")
        (self.root / "install.json").write_text(json.dumps(config), "utf-8")

    def test_uninstall_disables_first_and_only_removes_matching_plugin_files(self):
        (self.game / "IsaacVision.addon32").write_bytes(b"addon")
        mod = self.game / "mods/isaacvision_observer"
        mod.mkdir(parents=True)
        (mod / "main.lua").write_bytes(b"-- mod")
        (mod / "metadata.xml").write_bytes(b"<metadata/>")
        (self.game / "ReShade.ini").write_bytes(b"keep preset")
        self._legacy_activation()
        setup.uninstall(self.bundle)
        self.assertFalse((self.root / "worker.txt").exists())
        self.assertFalse((self.game / "IsaacVision.addon32").exists())
        self.assertFalse(mod.exists())
        self.assertEqual((self.game / "ReShade.ini").read_bytes(), b"keep preset")

    def test_first_launch_log_needs_explicit_backup_consent_before_reinstall(self):
        def install(args, **kwargs):
            (self.game / "opengl32.dll").write_bytes(b"official reshade dll")
            return type("Result", (), {"returncode": 0})()

        with patch.object(setup.subprocess, "run", side_effect=install):
            setup.install(self.bundle, self.game, "hevc")
            log = self.game / "ReShade.log"
            log.write_bytes(b"first launch")
            asked = []
            setup.uninstall(self.bundle, confirm_backup=lambda p: asked.append(p) or True)
            self.assertEqual(asked, [log])
            self.assertEqual(next(self.game.glob("ReShade.log.*.bak")).read_bytes(), b"first launch")
            setup.install(self.bundle, self.game, "lossless")
            log.write_bytes(b"unknown replacement")
            setup.uninstall(self.bundle, confirm_backup=lambda p: False)
            self.assertEqual(log.read_bytes(), b"unknown replacement")
            with self.assertRaises(RuntimeError):
                setup.reshade_mode(self.game)

    def test_reuse_skips_installer_and_preserves_even_identical_reshade_files(self):
        (self.bundle / setup.INSTALLER_RELATIVE).unlink()
        (self.game / "mods/other").mkdir(parents=True)
        original = {
            "opengl32.dll": b"official reshade dll",
            "ReShade.ini": (self.bundle / "payload/ReShade.ini").read_bytes(),
            "ReShadePreset.ini": b"my preset", "ReShade.log": b"old log",
            "other.addon32": b"user addon", "mods/other/main.lua": b"my mod",
        }
        for name, data in original.items():
            (self.game / name).write_bytes(data)
        with patch.object(setup.subprocess, "run") as installer:
            setup.install(self.bundle, self.game, "lossless", expected_mode="reuse")
            installer.assert_not_called()
        self.assertEqual(json.loads((self.root / "install.json").read_text("utf-8"))["reshade_mode"], "reuse")
        self.assertTrue((self.game / "IsaacVision.addon32").exists())
        self.assertEqual({name: (self.game / name).read_bytes() for name in original}, original)
        with patch.object(setup.os, "startfile") as launch:
            setup.launch_game(self.bundle)
            launch.assert_called_once_with(setup.STEAM_URI)
        (self.game / "ReShade.log").write_bytes(b"new log")
        original["ReShade.log"] = b"new log"
        result = setup.uninstall(self.bundle, confirm_backup=lambda _: self.fail("unexpected backup"))
        self.assertIn("保留", result)
        self.assertFalse((self.game / "IsaacVision.addon32").exists())
        self.assertFalse((self.game / "mods/isaacvision_observer").exists())
        self.assertEqual({name: (self.game / name).read_bytes() for name in original}, original)

    def test_reuse_rechecks_mode_and_rolls_back_only_our_files(self):
        dll = self.game / "opengl32.dll"
        dll.write_bytes(b"official reshade dll")
        ini = self.game / "ReShade.ini"
        ini.write_bytes(b"[GENERAL]\nMySetting=1\n")
        with self.assertRaisesRegex(RuntimeError, "状态已改变"):
            setup.install(self.bundle, self.game, "hevc", expected_mode="install")
        with (patch.object(installation, "write_text_atomic", side_effect=PermissionError),
              self.assertRaises(PermissionError)):
            setup.install(self.bundle, self.game, "hevc")
        self.assertFalse((self.game / "IsaacVision.addon32").exists())
        self.assertFalse((self.game / "mods/isaacvision_observer").exists())
        self.assertFalse((self.root / "worker.txt").exists())
        self.assertEqual(dll.read_bytes(), b"official reshade dll")
        self.assertEqual(ini.read_bytes(), b"[GENERAL]\nMySetting=1\n")

    def test_reuse_wizard_never_prompts_for_an_installer(self):
        (self.bundle / setup.INSTALLER_RELATIVE).unlink()
        (self.game / "opengl32.dll").write_bytes(b"official reshade dll")
        with patch.object(ui, "find_game", return_value=self.game):
            wizard = ui.Wizard(self.bundle)
        wizard.window.withdraw()
        self.addCleanup(wizard.window.destroy)
        wizard.agree.set(True)
        wizard.codec_var.set("lossless")
        with (patch.object(ui.messagebox, "askyesno", return_value=True) as confirm,
              patch.object(setup.os, "startfile") as steam,
              patch.object(ui.messagebox, "showinfo"),
              patch.object(ui.messagebox, "showerror") as error,
              patch.object(ui.filedialog, "askopenfilename") as picker,
              patch.object(ui.threading, "Thread") as thread,
              patch.object(setup.subprocess, "run") as installer):
            thread.return_value.start.side_effect = lambda: thread.call_args.kwargs["target"]()
            thread.return_value.is_alive.return_value = False
            wizard._install()
            error.assert_not_called()
            self.assertIn("复用", confirm.call_args.args[0])
            picker.assert_not_called()
            installer.assert_not_called()
            steam.assert_called_once_with(setup.STEAM_URI)
            self.assertEqual(setup.installation(self.bundle)["reshade_mode"], "reuse")

    def test_replaced_file_is_left_alone_if_it_changes_during_confirmation(self):
        log = self.game / "ReShade.log"
        log.write_bytes(b"first launch")

        def confirm(path):
            path.rename(path.with_suffix(".old"))
            path.write_bytes(b"concurrent edit")
            return True

        retained = []
        installation.preserve(log, {log.name: None}, retained, confirm)
        self.assertEqual(retained, [str(log)])
        self.assertEqual(log.read_bytes(), b"concurrent edit")

    def test_uninstall_removes_known_dll_and_template_but_keeps_changed_ini(self):
        (self.game / "IsaacVision.addon32").write_bytes(b"addon")
        (self.game / "opengl32.dll").write_bytes(b"official reshade dll")
        (self.game / "ReShade.ini").write_bytes(b"user changed")
        self._legacy_activation()
        result = setup.uninstall(self.bundle)
        self.assertFalse((self.game / "opengl32.dll").exists())
        self.assertTrue((self.game / "ReShade.ini").exists())
        self.assertIn(str(self.game / "ReShade.ini"), result)

    def test_uninstall_removes_exact_template_ini_and_known_dll(self):
        (self.game / "opengl32.dll").write_bytes(b"official reshade dll")
        (self.game / "ReShade.ini").write_bytes((self.bundle / "payload/ReShade.ini").read_bytes())
        self._legacy_activation()
        setup.uninstall(self.bundle)
        self.assertFalse((self.game / "opengl32.dll").exists())
        self.assertFalse((self.game / "ReShade.ini").exists())

    def test_addon_conflict_and_mod_reparse_path_are_rejected(self):
        (self.game / "other.addon32").write_bytes(b"third party")
        with self.assertRaises(RuntimeError):
            setup.install(self.bundle, self.game, "hevc")
        (self.game / "other.addon32").unlink()
        (self.game / "mods").mkdir()
        with patch.object(setup, "is_reparse", side_effect=lambda p: p == self.game / "mods"):
            with self.assertRaises(RuntimeError):
                setup.install(self.bundle, self.game, "hevc")

    def test_installer_bad_dll_does_not_activate(self):
        def installer_run(args, **kwargs):
            game_dir = Path(args[-1]).parent
            (game_dir / "ReShade.ini").write_bytes(b"generated")
            (game_dir / "opengl32.dll").write_bytes(b"wrong dll")
            return type("Result", (), {"returncode": 0, "stdout": "", "stderr": ""})()

        with patch.object(setup.subprocess, "run", side_effect=installer_run):
            with self.assertRaises(RuntimeError):
                setup.install(self.bundle, self.game, "hevc")
        self.assertFalse((self.root / "worker.txt").exists())
        self.assertFalse((self.game / "IsaacVision.addon32").exists())
        # A mismatching DLL/config is conservatively retained for manual inspection.
        self.assertEqual((self.game / "ReShade.ini").read_bytes(), b"generated")

    def test_installer_hash_mismatch_writes_nothing(self):
        with patch.object(setup, "sha256", return_value="0" * 64), patch.object(setup.subprocess, "run") as run:
            with self.assertRaises(ValueError):
                setup.install(self.bundle, self.game, "hevc")
        run.assert_not_called()
        self.assertFalse((self.game / "IsaacVision.addon32").exists())

    def test_tasklist_nonzero_or_launch_failure_fails_closed(self):
        self.running_patch.stop()
        with patch.object(setup.os, "name", "nt"):
            with patch.object(setup.subprocess, "run", return_value=type("R", (), {"returncode": 1, "stdout": ""})()):
                self.assertTrue(setup.game_running())
            with patch.object(setup.subprocess, "run", side_effect=OSError("no tasklist")):
                self.assertTrue(setup.game_running())

    def test_wrong_codec_is_rejected_before_game_mutation(self):
        with self.assertRaises(ValueError):
            setup.install(self.bundle, self.game, "av1")
        self.assertFalse((self.game / "IsaacVision.addon32").exists())

    def test_bundle_without_installer_can_open_and_uninstall(self):
        (self.bundle / "payload/ReShade_Setup_6.9.1_Addon.exe").unlink()
        base, installer = setup.valid_bundle(self.bundle, require_installer=False)
        self.assertEqual(base, self.bundle.resolve())
        self.assertEqual(installer, self.bundle.resolve() / "payload/ReShade_Setup_6.9.1_Addon.exe")
        with self.assertRaises(FileNotFoundError):
            setup.valid_bundle(self.bundle)
        created = []

        class FakeWizard:
            def watch_status(self):
                pass

            def __init__(self, bundle):
                self.bundle = bundle
                self.window = type("Window", (), {"mainloop": lambda self: None})()
                created.append(bundle)

        with patch.object(ui, "Wizard", FakeWizard):
            self.assertEqual(ui.manage(self.bundle), 0)
        self.assertEqual(created, [self.bundle.resolve()])

        (self.game / "IsaacVision.addon32").write_bytes(b"addon")
        (self.game / "opengl32.dll").write_bytes(b"official reshade dll")
        (self.game / "ReShade.ini").write_bytes((self.bundle / "payload/ReShade.ini").read_bytes())
        mod = self.game / "mods/isaacvision_observer"
        mod.mkdir(parents=True)
        (mod / "main.lua").write_bytes(b"-- mod")
        (mod / "metadata.xml").write_bytes(b"<metadata/>")
        self._legacy_activation()
        result = setup.uninstall(self.bundle)
        self.assertIn("已停用并清理", result)
        self.assertFalse((self.game / "IsaacVision.addon32").exists())
        self.assertFalse((self.game / "opengl32.dll").exists())
        self.assertFalse((self.game / "ReShade.ini").exists())
        self.assertFalse(mod.exists())
        self.assertFalse((self.root / "worker.txt").exists())

    def test_external_installer_is_copied_verified_and_cleaned_up(self):
        (self.bundle / "payload/ReShade_Setup_6.9.1_Addon.exe").unlink()
        downloads = self.base / "downloads"
        downloads.mkdir()
        downloaded = downloads / "renamed-reshade.exe"
        downloaded.write_bytes(b"downloaded installer")
        self.patch_external_installer_sha(downloaded)
        calls = []
        temp_dirs = []

        def installer_run(args, **kwargs):
            calls.append((list(args), kwargs))
            run_path = Path(args[0])
            temp_dirs.append(run_path.parent)
            self.assertNotIn(run_path, (downloaded,))
            self.assertNotEqual(run_path.parent, downloads)
            self.assertNotIn(downloads, run_path.parents)
            self.assertTrue(run_path.is_file())
            self.assertEqual(run_path.read_bytes(), b"downloaded installer")
            self.assertEqual(Path(kwargs["cwd"]), (self.bundle / "payload").resolve())
            game_dir = Path(args[-1]).parent
            (game_dir / "ReShade.ini").write_bytes(b"official generated settings")
            (game_dir / "opengl32.dll").write_bytes(b"official reshade dll")
            return type("Result", (), {"returncode": 0, "stdout": "", "stderr": ""})()

        with patch.object(setup.subprocess, "run", side_effect=installer_run):
            setup.install(self.bundle, self.game, "hevc", installer_path=downloaded)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(temp_dirs), 1)
        self.assertFalse(temp_dirs[0].exists())
        self.assertEqual(downloaded.read_bytes(), b"downloaded installer")
        self.assertTrue((self.root / "worker.txt").is_file())
        self.assertTrue((self.game / "IsaacVision.addon32").is_file())
        self.assertEqual((self.game / "opengl32.dll").read_bytes(), b"official reshade dll")
        self.assertEqual(json.loads((self.root / "install.json").read_text("utf-8"))["codec"], "hevc")

    def test_external_installer_wrong_hash_is_rejected_without_writes(self):
        (self.bundle / "payload/ReShade_Setup_6.9.1_Addon.exe").unlink()
        bad = self.base / "bad-reshade.exe"
        bad.write_bytes(b"wrong installer")
        with patch.object(setup.subprocess, "run") as run:
            with self.assertRaises(ValueError):
                setup.install(self.bundle, self.game, "hevc", installer_path=bad)
        run.assert_not_called()
        self.assertFalse((self.root / "runs").exists())
        self.assertFalse((self.root / "worker.txt").exists())
        self.assertFalse((self.game / "IsaacVision.addon32").exists())
        self.assertEqual(bad.read_bytes(), b"wrong installer")

    def test_external_installer_must_be_regular_file(self):
        fake = self.base / "folder-installer.exe"
        fake.mkdir()
        with patch.object(setup.subprocess, "run") as run:
            with self.assertRaises(ValueError):
                setup.install(self.bundle, self.game, "hevc", installer_path=fake)
        run.assert_not_called()
        self.assertFalse((self.game / "IsaacVision.addon32").exists())

    def test_external_temp_copy_is_cleaned_up_on_installer_failure(self):
        (self.bundle / "payload/ReShade_Setup_6.9.1_Addon.exe").unlink()
        downloaded = self.base / "renamed-reshade.exe"
        downloaded.write_bytes(b"downloaded installer")
        self.patch_external_installer_sha(downloaded)
        seen = []

        def fail_run(args, **kwargs):
            seen.append(Path(args[0]).parent)
            return type("Result", (), {"returncode": 1, "stdout": "", "stderr": ""})()

        with patch.object(setup.subprocess, "run", side_effect=fail_run):
            with self.assertRaises(RuntimeError):
                setup.install(self.bundle, self.game, "hevc", installer_path=downloaded)
        self.assertTrue(seen)
        self.assertFalse(seen[0].exists())
        self.assertEqual(downloaded.read_bytes(), b"downloaded installer")
        self.assertFalse((self.game / "IsaacVision.addon32").exists())

    def test_wizard_missing_installer_links_official_site_and_cancel_writes_nothing(self):
        (self.bundle / "payload/ReShade_Setup_6.9.1_Addon.exe").unlink()
        wizard = object.__new__(ui.Wizard)
        wizard.bundle = self.bundle
        wizard.window = object()

        class Var:
            def __init__(self, value):
                self.value = value

            def get(self):
                return self.value

        wizard.agree = Var(True)
        wizard.game_var = Var(str(self.game))
        wizard.window_size_combo = Var("保持当前窗口")
        with patch.object(ui.webbrowser, "open") as opened:
            wizard._open_reshade_site()
        opened.assert_called_once_with("https://reshade.me/")
        with patch.object(ui.messagebox, "askyesno", return_value=True), \
                patch.object(ui.filedialog, "askopenfilename", return_value="") as picker, \
                patch.object(setup, "install") as install:
            wizard._install()
        picker.assert_called_once()
        install.assert_not_called()
        self.assertFalse((self.root / "worker.txt").exists())
        self.assertFalse((self.game / "IsaacVision.addon32").exists())

    def test_released_addon_hashes_require_ratio_update(self):
        moved = {
            "B7107FDAB6AE790EBF7C8730E60FD42C0A29AE7C56495DA05982898A84AA115C",
            "7004F5F20E840DFCCDC5FA45CAB275319E27880B2BA9818DE16795D3FE997EEA",
            "A85DDAC8629A43F608E9B04B015FA98EDBBB792280D6C6091777192B3EBDB572",
        }
        self.assertTrue(moved <= setup.PREVIOUS_ADDONS)
        self.assertFalse(moved & setup.COMPATIBLE_ADDONS)
        self.assertIn("F2E04CB15539BE081F88DA9D37F1B3BED9DAC24A7E77C3FEC4B80D6F622F4865",
                      setup.PREVIOUS_ADDONS)
        for digest in moved:
            with self.subTest(digest=digest):
                with self.assertRaisesRegex(RuntimeError, "比例检测.*更新采集插件"):
                    setup.check_addon(self.bundle, digest)

    def test_v10_addon_requires_console_update(self):
        digest = "D70C11F096FE0434A53B5779DB0EB57D066644F9051C2772853AA02E5F6446F7"
        with self.assertRaisesRegex(RuntimeError, "控制台.*更新采集插件"):
            setup.check_addon(self.bundle, digest)

    def test_launch_persists_each_window_size_before_steam(self):
        self._activate()
        manifest = self.root / "install.json"
        config = json.loads(manifest.read_text("utf-8"))
        config["custom"] = {"keep": "旧字段"}
        manifest.write_text(json.dumps(config, ensure_ascii=False, indent=2), "utf-8")
        for size in WINDOW_SIZES:
            with self.subTest(size=size):
                with patch.object(setup.os, "startfile") as launch:
                    setup.launch_game(self.bundle, window_size=size)
                    launch.assert_called_once_with(setup.STEAM_URI)
                saved = json.loads(manifest.read_text("utf-8"))
                self.assertEqual(saved["window_size"], size)
                self.assertEqual(saved["custom"], {"keep": "旧字段"})
                self.assertEqual(saved["codec"], "lossless")
                self.assertEqual(saved["bundle"], str(self.bundle.resolve()))

    def test_launch_defaults_legacy_record_to_keep_and_preserves_stored_choice(self):
        self._activate()
        manifest = self.root / "install.json"
        config = json.loads(manifest.read_text("utf-8"))
        config.pop("window_size")
        config["legacy"] = "keep-me"
        manifest.write_text(json.dumps(config), "utf-8")
        with patch.object(setup.os, "startfile") as launch:
            setup.launch_game(self.bundle)
            launch.assert_called_once_with(setup.STEAM_URI)
        saved = json.loads(manifest.read_text("utf-8"))
        self.assertEqual(saved["window_size"], "keep")
        self.assertEqual(saved["legacy"], "keep-me")
        saved["window_size"] = "1281x720"
        manifest.write_text(json.dumps(saved), "utf-8")
        with patch.object(setup.os, "startfile") as launch:
            setup.launch_game(self.bundle)
            launch.assert_called_once_with(setup.STEAM_URI)
        self.assertEqual(json.loads(manifest.read_text("utf-8"))["window_size"], "1281x720")

    def test_launch_rejects_invalid_window_size_without_touching_record_or_steam(self):
        self._activate()
        manifest = self.root / "install.json"
        before = manifest.read_bytes()
        for bad in ("3441x1358", "", "854X480", "keep ", 1281, True, ["keep"], {"keep": True}):
            with self.subTest(bad=bad), patch.object(setup.os, "startfile") as launch:
                with self.assertRaises(ValueError):
                    setup.launch_game(self.bundle, window_size=bad)
                launch.assert_not_called()
                self.assertEqual(manifest.read_bytes(), before)

    def test_invalid_saved_window_size_blocks_launch_but_uninstall_recovers(self):
        self._activate()
        manifest = self.root / "install.json"
        config = json.loads(manifest.read_text("utf-8"))
        for bad in ("3441x1358", "", None, 1281, ["keep"], True):
            config["window_size"] = bad
            manifest.write_text(json.dumps(config), "utf-8")
            before = manifest.read_bytes()
            with self.subTest(bad=bad), patch.object(setup.os, "startfile") as launch:
                with self.assertRaisesRegex(RuntimeError, "窗口尺寸"):
                    setup.launch_game(self.bundle, window_size="854x480")
                with self.assertRaisesRegex(RuntimeError, "窗口尺寸"):
                    setup.launch_game(self.bundle)
                launch.assert_not_called()
                self.assertEqual(manifest.read_bytes(), before)
        result = setup.uninstall(self.bundle)
        self.assertIn("已停用", result)
        self.assertFalse(manifest.exists())

    def test_launch_aborts_if_record_changes_during_validation(self):
        self._activate()
        manifest = self.root / "install.json"
        original = setup.reshade_mode

        def changed(game):
            result = original(game)
            current = json.loads(manifest.read_text("utf-8"))
            current["codec"] = "hevc"
            current["external_change"] = True
            manifest.write_text(json.dumps(current), "utf-8")
            return result

        with patch.object(setup, "reshade_mode", side_effect=changed), \
                patch.object(setup.os, "startfile") as launch:
            with self.assertRaisesRegex(RuntimeError, "安装记录已变化"):
                setup.launch_game(self.bundle, window_size="1281x720")
            launch.assert_not_called()
        saved = json.loads(manifest.read_text("utf-8"))
        self.assertEqual(saved["codec"], "hevc")
        self.assertTrue(saved["external_change"])
        self.assertEqual(saved["window_size"], "keep")

    def test_launch_rechecks_running_game_and_atomic_write_failure_before_steam(self):
        self._activate()
        manifest = self.root / "install.json"
        before = manifest.read_bytes()
        with patch.object(setup, "game_running", side_effect=[False, True]), \
                patch.object(setup.os, "startfile") as launch:
            with self.assertRaisesRegex(RuntimeError, "游戏已在运行"):
                setup.launch_game(self.bundle, window_size="1281x720")
            launch.assert_not_called()
        self.assertEqual(manifest.read_bytes(), before)
        with patch.object(setup, "write_text_atomic", side_effect=OSError("disk full")), \
                patch.object(setup.os, "startfile") as launch:
            with self.assertRaisesRegex(OSError, "disk full"):
                setup.launch_game(self.bundle, window_size="1281x720")
            launch.assert_not_called()
        self.assertEqual(manifest.read_bytes(), before)
        self.assertFalse(list(self.root.glob(".iv-*")))


if __name__ == "__main__":
    unittest.main()
