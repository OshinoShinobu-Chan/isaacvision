import contextlib
import hashlib
import json
import re
import tempfile
from threading import Thread
import tkinter as tk
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from isaacvision.capture import CAPTURE_VERSION, setup, wizard as ui
from isaacvision.capture.aspect import WINDOW_SIZES


OFFICIAL_DLL = b"official reshade dll"
INSTALLER_NAME = "ReShade_Setup_6.9.1_Addon.exe"
_NO_BACKUP = re.compile(r"(?:不|不会|不做|不保留|不提供|不创建|不生成|不保存|没有|无)[^。\n]{0,12}备份")


class _SynchronousThread:
    def __init__(self, group=None, target=None, name=None, args=(), kwargs=None, *, daemon=None):
        self._target = target
        self._args = args
        self._kwargs = kwargs or {}

    def start(self):
        if self._target is not None:
            self._target(*self._args, **self._kwargs)

    def is_alive(self):
        return False

    def join(self, timeout=None):
        return None


_RealTk = tk.Tk


class _HiddenTk(_RealTk):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.withdraw()


class ReinstallUiTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.installers = set()

        self.bundle = self.base / "bundle"
        (self.bundle / "payload/isaacvision_observer").mkdir(parents=True)
        (self.bundle / "IsaacVision.exe").write_bytes(b"exe")
        self.installer = self._write_installer(self.bundle / "payload" / INSTALLER_NAME)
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

        self.dll_hash = hashlib.sha256(OFFICIAL_DLL).hexdigest().upper()
        self._stack = contextlib.ExitStack()
        self.addCleanup(self._stack.close)
        enter = self._stack.enter_context
        enter(patch("shutil.disk_usage", return_value=SimpleNamespace(free=100 * 1024**3)))

        enter(patch.object(setup, "ROOT", self.root))
        enter(patch.object(setup, "RESHADE_OPENGL_SHA256", self.dll_hash))
        enter(patch.object(setup, "is_supported_game", return_value=True))
        enter(patch.object(setup, "game_running", return_value=False))
        enter(patch.object(ui, "find_game", return_value=self.game))
        enter(patch.object(setup, "sha256", side_effect=self.fake_sha))
        enter(patch.object(ui.threading, "Thread", _SynchronousThread))
        enter(patch.object(ui.tk, "Tk", _HiddenTk))

        self.startfile = enter(patch.object(setup.os, "startfile"))
        self.run = enter(patch.object(setup.subprocess, "run", side_effect=self._fake_installer))
        self.askyesno = enter(patch.object(ui.messagebox, "askyesno", return_value=False))
        self.showinfo = enter(patch.object(ui.messagebox, "showinfo"))
        self.showerror = enter(patch.object(ui.messagebox, "showerror"))
        self.showwarning = enter(patch.object(ui.messagebox, "showwarning"))
        self.askopenfilename = enter(
            patch.object(ui.filedialog, "askopenfilename", return_value="")
        )
        enter(patch.object(ui.filedialog, "askdirectory", return_value=""))
        enter(patch.object(ui.webbrowser, "open"))

    def _write_installer(self, path, dll=OFFICIAL_DLL):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("ReShade32.dll", dll)
        self.installers.add(path.resolve())
        return path

    def fake_sha(self, path):
        path = Path(path)
        try:
            resolved = path.resolve()
        except OSError:
            resolved = path
        if resolved in self.installers or path.name == INSTALLER_NAME:
            return setup.INSTALLER_SHA256
        return hashlib.sha256(path.read_bytes()).hexdigest().upper()

    @staticmethod
    def _fake_installer(args, **kwargs):
        for argument in reversed([str(item) for item in args]):
            candidate = Path(argument)
            if candidate.name.lower() == "isaac-ng.exe":
                folder = candidate.parent
                (folder / "opengl32.dll").write_bytes(OFFICIAL_DLL)
                (folder / "ReShade.ini").write_bytes(b"official generated settings")
                break
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def _activate(self):
        setup.install(self.bundle, self.game, "lossless")
        self.installer.unlink(missing_ok=True)
        self.startfile.reset_mock()
        self.run.reset_mock()
        self.askyesno.reset_mock()
        self.askopenfilename.reset_mock()
        self.showinfo.reset_mock()
        self.showerror.reset_mock()
        self.showwarning.reset_mock()

    def _make_wizard(self):
        wizard = ui.Wizard(self.bundle)
        wizard.window.withdraw()

        def close():
            try:
                wizard.window.destroy()
            except Exception:
                pass

        self.addCleanup(close)
        return wizard

    def _snapshot(self):
        result = {}
        for path in sorted(self.base.rglob("*")):
            relative = path.relative_to(self.base).as_posix()
            result[relative] = None if path.is_dir() else path.read_bytes()
        return result

    @staticmethod
    def _dialog_text(args, kwargs):
        parts = [str(arg) for arg in args]
        parts.extend(
            str(value)
            for key, value in kwargs.items()
            if key not in ("parent", "default", "icon", "type")
        )
        return "\n".join(parts)

    def _is_cleanup_warning(self, text):
        game_paths = (str(self.game), str(self.game.resolve()))
        return (
            "ReShade.ini" in text
            and any(path in text for path in game_paths)
            and bool(_NO_BACKUP.search(text))
        )

    def _confirm_no_backup(self, seen, *, accept=True):
        def answer(*args, **kwargs):
            text = self._dialog_text(args, kwargs)
            if _NO_BACKUP.search(text):
                seen.append((args, kwargs))
                return accept
            return True

        return answer

    def _install_with_no_backup_confirmation(self, wizard):
        wizard.agree.set(True)
        wizard.codec_var.set("lossless")
        confirmations = []
        self.askyesno.side_effect = self._confirm_no_backup(confirmations)
        wizard.install_button.invoke()
        self.assertTrue(confirmations, "no-backup confirmation was not reached")
        self.assertTrue(
            all(
                str(call[1].get("default", "")).lower() == "no"
                for call in confirmations
            ),
            "no-backup confirmation must default to No",
        )
        self.showerror.assert_not_called()

    def test_existing_installation_enables_install_and_launch_without_agreement(self):
        self._activate()
        wizard = self._make_wizard()
        self.assertFalse(wizard.agree.get())
        self.assertTrue(wizard.install_button.instate(["!disabled"]))
        self.assertEqual(wizard.install_button.cget("text"), "安装并启动")
        self.assertEqual(wizard.launch_button.cget("text"), "只启动")
        self.assertTrue(wizard.launch_button.instate(["!disabled"]))

    def test_codec_selection_before_install_only_sets_preference(self):
        wizard = self._make_wizard()
        before = self._snapshot()
        wizard.codec_buttons["lossless"].invoke()
        self.assertEqual(wizard.codec_var.get(), "lossless")
        self.assertEqual(self._snapshot(), before)
        self.startfile.assert_not_called()
        self.showerror.assert_not_called()

    def test_switch_codec_in_both_directions_without_reinstall_or_launch(self):
        self._activate()
        manifest = self.root / "install.json"
        config = json.loads(manifest.read_bytes())
        config.pop("record_version")
        config["custom"] = {"keep": "旧记录"}
        manifest.write_text(json.dumps(config), "utf-8")
        (self.bundle / "data/runs/old.ivc").write_bytes(b"old video")
        before = self._snapshot()
        wizard = self._make_wizard()
        self.assertFalse(wizard.install_options.winfo_manager())
        with patch("isaacvision.capture.video.Encoder") as encoder:
            for codec in ("hevc", "lossless"):
                button = wizard.codec_buttons[codec]
                self.assertTrue(button.master.winfo_manager())
                self.assertTrue(button.instate(["!disabled"]))
                button.invoke()
                self.assertEqual(setup.installation(self.bundle), {**config, "codec": codec})
                self.assertIn("已保存", wizard.codec_hint.get())
                self.assertTrue(wizard.launch_button.instate(["!disabled"]))
            encoder.return_value.encode.assert_called_once()
        after = self._snapshot()
        after.pop("user-data/install.json")
        before.pop("user-data/install.json")
        self.assertEqual(after, before)
        self.run.assert_not_called()
        self.startfile.assert_not_called()
        self.askyesno.assert_not_called()
        self.askopenfilename.assert_not_called()
        self.showerror.assert_not_called()

    def test_switch_codec_restores_saved_choice_on_error(self):
        self._activate()
        wizard = self._make_wizard()
        before = self._snapshot()
        for failure in (
            patch.object(setup, "game_running", return_value=True),
            patch("isaacvision.capture.video.Encoder", side_effect=RuntimeError("NVENC failed")),
            patch.object(Path, "replace", side_effect=PermissionError("locked")),
        ):
            with self.subTest(failure=failure), patch("isaacvision.capture.video.Encoder"), failure:
                self.showerror.reset_mock()
                wizard.codec_buttons["hevc"].invoke()
                self.showerror.assert_called_once()
                self.assertEqual(wizard.codec_var.get(), "lossless")
                self.assertTrue(wizard.codec_buttons["lossless"].instate(["selected", "!disabled"]))
                self.assertEqual(self._snapshot(), before)
        self.startfile.assert_not_called()
        self.run.assert_not_called()

    def test_switch_rechecks_binding_after_encoder_probe(self):
        self._activate()
        wizard = self._make_wizard()
        manifest = self.root / "install.json"
        updated = {**setup.installation(self.bundle), "other": "new"}

        def change_record(_pixels):
            self.assertTrue(wizard.launch_button.instate(["disabled"]))
            self.assertTrue(wizard.codec_buttons["lossless"].instate(["disabled"]))
            manifest.write_text(json.dumps(updated), "utf-8")

        with patch("isaacvision.capture.video.Encoder") as encoder:
            encoder.return_value.encode.side_effect = change_record
            wizard.codec_buttons["hevc"].invoke()
        self.showerror.assert_called_once()
        self.assertEqual(setup.installation(self.bundle), updated)
        self.assertEqual(wizard.codec_var.get(), "lossless")
        self.startfile.assert_not_called()

    def test_game_started_during_codec_check_blocks_save(self):
        self._activate()
        wizard = self._make_wizard()
        before = self._snapshot()
        with (patch("isaacvision.capture.video.Encoder") as encoder,
              patch.object(setup, "game_running", side_effect=[False, True])):
            wizard.codec_buttons["hevc"].invoke()
        encoder.return_value.encode.assert_called_once()
        self.showerror.assert_called_once()
        self.assertEqual(wizard.codec_var.get(), "lossless")
        self.assertEqual(before, self._snapshot())
        self.startfile.assert_not_called()

    def test_reinstall_warning_mentions_no_backup_ini_and_game_path_with_default_no(self):
        self._activate()
        self._write_installer(self.installer)
        wizard = self._make_wizard()
        wizard.codec_var.set("lossless")
        self.askyesno.return_value = True
        wizard.install_button.invoke()
        matches = [
            call
            for call in self.askyesno.call_args_list
            if self._is_cleanup_warning(self._dialog_text(call.args, call.kwargs))
        ]
        self.assertTrue(
            matches,
            f"cleanup warning not found among askyesno calls: {self.askyesno.call_args_list!r}",
        )
        self.assertTrue(
            all(str(call.kwargs.get("default", "")).lower() == "no" for call in matches),
            "cleanup warning must default to No",
        )

    def test_cancelling_reinstall_confirmation_keeps_old_files_and_does_not_launch(self):
        self._activate()
        self._write_installer(self.installer)
        (self.game / "ReShade.ini").write_bytes(b"user settings kept on cancel\n")
        (self.game / "ReShade.log").write_bytes(b"old log\n")
        marker = self.bundle / "data/runs/old.ivc"
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_bytes(b"old data")
        before = self._snapshot()
        wizard = self._make_wizard()
        wizard.codec_var.set("lossless")
        warnings = []

        def answer(*args, **kwargs):
            text = self._dialog_text(args, kwargs)
            if self._is_cleanup_warning(text):
                warnings.append(text)
                return False
            return True

        self.askyesno.side_effect = answer
        wizard.install_button.invoke()
        self.assertTrue(warnings, "cleanup confirmation was not reached")
        self.assertEqual(self._snapshot(), before)
        self.startfile.assert_not_called()
        self.run.assert_not_called()

    def test_external_installer_picker_cancel_keeps_old_files_and_does_not_launch(self):
        self._activate()
        (self.game / "ReShade.ini").write_bytes(b"user settings remain\n")
        before = self._snapshot()
        wizard = self._make_wizard()
        wizard.codec_var.set("lossless")
        self.askyesno.return_value = True
        self.askopenfilename.return_value = ""
        wizard.install_button.invoke()
        self.assertTrue(self.askopenfilename.called, "missing installer must open picker")
        self.assertEqual(self._snapshot(), before)
        self.startfile.assert_not_called()
        self.run.assert_not_called()

    def test_confirmed_reinstall_launches_steam_once_without_bak_and_keeps_data(self):
        self._activate()
        self._write_installer(self.installer)
        (self.game / "ReShade.ini").write_bytes(b"runtime modified settings")
        (self.game / "ReShade.log").write_bytes(b"runtime log")
        marker = self.bundle / "data/runs/old.ivc"
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_bytes(b"old data")
        status = self.bundle / "data/status.json"
        status.write_text('{"status": "keep"}', encoding="utf-8")
        wizard = self._make_wizard()
        wizard.codec_var.set("lossless")
        self.askyesno.return_value = True
        wizard.install_button.invoke()
        self.startfile.assert_called_once_with(setup.STEAM_URI)
        self.assertEqual(list(self.base.rglob("*.bak")), [])
        self.assertEqual(marker.read_bytes(), b"old data")
        self.assertEqual(status.read_text(encoding="utf-8"), '{"status": "keep"}')
        self.assertTrue((self.root / "worker.txt").is_file())
        self.assertTrue((self.game / "IsaacVision.addon32").is_file())
        self.assertTrue((self.game / "opengl32.dll").is_file())
        self.showerror.assert_not_called()

    def test_missing_bundled_installer_uses_selected_external_installer_and_launches(self):
        self._activate()
        external = self._write_installer(self.base / "downloads/renamed-reshade.exe")
        marker = self.bundle / "data/runs/old.ivc"
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_bytes(b"old data")
        wizard = self._make_wizard()
        wizard.codec_var.set("lossless")
        self.askyesno.return_value = True
        self.askopenfilename.return_value = str(external)
        wizard.install_button.invoke()
        self.assertTrue(self.askopenfilename.called, "missing installer must open picker")
        self.startfile.assert_called_once_with(setup.STEAM_URI)
        self.assertEqual(list(self.base.rglob("*.bak")), [])
        self.assertEqual(marker.read_bytes(), b"old data")
        self.assertTrue(external.is_file())
        self.showerror.assert_not_called()

    def test_clean_install_success_launches_steam_once(self):
        wizard = self._make_wizard()
        wizard.agree.set(True)
        wizard.codec_var.set("lossless")
        self.askyesno.return_value = True
        wizard.install_button.invoke()
        self.startfile.assert_called_once_with(setup.STEAM_URI)
        self.askopenfilename.assert_not_called()
        self.assertTrue((self.root / "worker.txt").is_file())
        self.assertTrue((self.game / "IsaacVision.addon32").is_file())
        self.assertTrue((self.game / "opengl32.dll").is_file())
        self.showerror.assert_not_called()

    def test_failed_clean_install_does_not_launch_steam(self):
        self._write_installer(self.installer, dll=b"wrong reshade dll")
        self.run.side_effect = lambda *args, **kwargs: SimpleNamespace(
            returncode=1, stdout="", stderr=""
        )
        wizard = self._make_wizard()
        wizard.agree.set(True)
        wizard.codec_var.set("lossless")
        self.askyesno.return_value = True
        wizard.install_button.invoke()
        self.startfile.assert_not_called()

    def test_failed_reinstall_does_not_launch_steam(self):
        self._activate()
        self._write_installer(self.installer, dll=b"wrong reshade dll")
        self.run.side_effect = lambda *args, **kwargs: SimpleNamespace(
            returncode=1, stdout="", stderr=""
        )
        wizard = self._make_wizard()
        wizard.codec_var.set("lossless")
        self.askyesno.return_value = True
        wizard.install_button.invoke()
        self.startfile.assert_not_called()

    def test_wizard_title_and_heading_identify_current_version(self):
        wizard = self._make_wizard()
        self.assertIn(f"V{CAPTURE_VERSION}", wizard.window.title())
        self.assertIn(f"V{CAPTURE_VERSION}", wizard.heading.cget("text"))

    def test_background_reinstall_failure_returns_control_without_starting_game(self):
        self._activate()
        self._write_installer(self.installer)
        wizard = self._make_wizard()
        wizard.codec_var.set("lossless")
        self.askyesno.return_value = True
        threads = []
        callbacks = []

        def spawn(**kwargs):
            threads.append(Thread(**kwargs))
            return threads[-1]

        with (patch.object(ui.threading, "Thread", side_effect=spawn),
              patch.object(wizard.window, "after", side_effect=lambda ms, fn: callbacks.append(fn)),
              patch("isaacvision.capture.reinstall.replace_confirmed", side_effect=OSError("write failed"))):
            wizard.install_button.invoke()
            self.assertEqual(len(threads), 1)
            threads[0].join(timeout=5)
            self.assertFalse(threads[0].is_alive())
            for callback in list(callbacks):
                callback()
        self.showerror.assert_called_once()
        self.assertIn("write failed", self.showerror.call_args.args[1])
        self.assertTrue(wizard.install_button.instate(["!disabled"]))
        self.startfile.assert_not_called()

    def test_empty_existing_mod_directory_allows_install(self):
        mod = self.game / "mods/isaacvision_observer"
        mod.mkdir(parents=True)
        wizard = self._make_wizard()
        wizard.agree.set(True)
        wizard.codec_var.set("lossless")
        self.askyesno.return_value = True
        wizard.install_button.invoke()
        self.run.assert_called_once()
        self.startfile.assert_called_once_with(setup.STEAM_URI)
        self.showerror.assert_not_called()
        self.assertTrue((mod / "main.lua").is_file())
        self.assertTrue((mod / "metadata.xml").is_file())

    def test_existing_mod_directory_with_other_files_allows_install_and_keeps_them(self):
        kept = {
            self.game / "mods/isaacvision_observer/notes.txt": b"unrelated note",
            self.game / "mods/other/main.lua": b"-- other mod",
            self.game / "custom.txt": b"unrelated root file",
        }
        for path, data in kept.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        wizard = self._make_wizard()
        wizard.agree.set(True)
        wizard.codec_var.set("lossless")
        self.askyesno.return_value = True
        wizard.install_button.invoke()
        self.startfile.assert_called_once_with(setup.STEAM_URI)
        self.showerror.assert_not_called()
        self.assertEqual({path: path.read_bytes() for path in kept}, kept)
        self.assertTrue((self.game / "IsaacVision.addon32").is_file())
        self.assertTrue((self.game / "mods/isaacvision_observer/main.lua").is_file())
        self.assertTrue((self.game / "mods/isaacvision_observer/metadata.xml").is_file())

    def test_only_compatible_dll_is_reused_and_other_files_are_preserved(self):
        (self.game / "opengl32.dll").write_bytes(OFFICIAL_DLL)
        kept = {
            self.game / "mods/isaacvision_observer/notes.txt": b"user note",
            self.game / "mods/other/main.lua": b"-- other mod",
            self.game / "custom.txt": b"user file",
        }
        for path, data in kept.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        wizard = self._make_wizard()
        wizard.agree.set(True)
        wizard.codec_var.set("lossless")
        self.askyesno.return_value = True
        wizard.install_button.invoke()
        self.run.assert_not_called()
        self.startfile.assert_called_once_with(setup.STEAM_URI)
        self.showerror.assert_not_called()
        self.assertEqual((self.game / "opengl32.dll").read_bytes(), OFFICIAL_DLL)
        self.assertEqual({path: path.read_bytes() for path in kept}, kept)
        self.assertTrue((self.game / "mods/isaacvision_observer/main.lua").is_file())
        self.assertTrue((self.game / "mods/isaacvision_observer/metadata.xml").is_file())
        self.assertEqual(setup.installation(self.bundle)["reshade_mode"], "reuse")

    def test_existing_install_missing_dll_can_reinstall_and_launch(self):
        self._activate()
        self._write_installer(self.installer)
        (self.game / "opengl32.dll").unlink()
        wizard = self._make_wizard()
        self._install_with_no_backup_confirmation(wizard)
        self.startfile.assert_called_once_with(setup.STEAM_URI)
        self.assertEqual(list(self.base.rglob("*.bak")), [])
        self.assertEqual((self.game / "opengl32.dll").read_bytes(), OFFICIAL_DLL)
        self.assertTrue((self.game / "IsaacVision.addon32").is_file())
        self.assertTrue((self.game / "mods/isaacvision_observer/main.lua").is_file())
        self.assertTrue((self.game / "mods/isaacvision_observer/metadata.xml").is_file())
        self.assertTrue((self.root / "install.json").is_file())

    def test_only_metadata_without_manifest_can_reinstall_and_launch(self):
        self._activate()
        self._write_installer(self.installer)
        for relative in (
            "opengl32.dll",
            "ReShade.ini",
            "IsaacVision.addon32",
            "mods/isaacvision_observer/main.lua",
        ):
            (self.game / relative).unlink()
        for name in ("install.json", "logpath.txt", "worker.txt"):
            (self.root / name).unlink()
        mod = self.game / "mods/isaacvision_observer"
        self.assertEqual([path.name for path in mod.iterdir()], ["metadata.xml"])
        wizard = self._make_wizard()
        self._install_with_no_backup_confirmation(wizard)
        self.startfile.assert_called_once_with(setup.STEAM_URI)
        self.assertEqual(list(self.base.rglob("*.bak")), [])
        self.assertEqual((self.game / "opengl32.dll").read_bytes(), OFFICIAL_DLL)
        self.assertTrue((self.game / "IsaacVision.addon32").is_file())
        self.assertTrue((self.game / "mods/isaacvision_observer/main.lua").is_file())
        self.assertTrue((self.game / "mods/isaacvision_observer/metadata.xml").is_file())
        self.assertTrue((self.root / "install.json").is_file())

    def test_unknown_same_name_mod_file_is_preserved_and_path_reported(self):
        mod = self.game / "mods/isaacvision_observer"
        mod.mkdir(parents=True)
        unknown = mod / "main.lua"
        unknown.write_bytes(b"-- unknown user content")
        before = self._snapshot()
        wizard = self._make_wizard()
        wizard.agree.set(True)
        wizard.codec_var.set("lossless")
        self.askyesno.return_value = True
        wizard.install_button.invoke()
        self.assertEqual(self._snapshot(), before)
        self.run.assert_not_called()
        self.startfile.assert_not_called()
        errors = [
            self._dialog_text(call.args, call.kwargs)
            for call in self.showerror.call_args_list
        ]
        self.assertTrue(
            any(
                str(unknown) in text or str(unknown.resolve()) in text
                for text in errors
            ),
            errors,
        )

    def test_cancelling_no_dll_reinstall_confirmation_keeps_original_files(self):
        self._activate()
        self._write_installer(self.installer)
        (self.game / "opengl32.dll").unlink()
        (self.game / "ReShade.ini").write_bytes(b"user setting kept on cancel\n")
        before = self._snapshot()
        wizard = self._make_wizard()
        wizard.agree.set(True)
        wizard.codec_var.set("lossless")
        confirmations = []
        self.askyesno.side_effect = self._confirm_no_backup(confirmations, accept=False)
        wizard.install_button.invoke()
        self.assertTrue(confirmations, "no-backup confirmation was not reached")
        self.assertTrue(
            all(
                str(call[1].get("default", "")).lower() == "no"
                for call in confirmations
            ),
            "no-backup confirmation must default to No",
        )
        self.assertEqual(self._snapshot(), before)
        self.run.assert_not_called()
        self.startfile.assert_not_called()
        self.showerror.assert_not_called()

    def test_window_size_selector_defaults_to_keep_and_lists_presets(self):
        self._activate()
        wizard = self._make_wizard()
        self.assertEqual(wizard.window_size_combo.get(), "保持当前窗口")
        self.assertEqual(str(wizard.window_size_combo.cget("state")), "readonly")
        self.assertEqual(
            tuple(str(v) for v in wizard.window_size_combo.cget("values")),
            ("保持当前窗口", "854×480", "1281×720", "1708×960", "1920×1080",
             "2135×1200", "2304×1296", "2400×1350"),
        )

    def test_every_window_size_preset_can_be_selected_and_saved_on_launch(self):
        self._activate()
        manifest = self.root / "install.json"
        wizard = self._make_wizard()
        for index, key in enumerate(WINDOW_SIZES):
            wizard.window_size_combo.current(index)
            self.assertEqual(wizard._selected_window_size(), key)
        self.assertEqual(json.loads(manifest.read_text("utf-8"))["window_size"], "keep")
        self.startfile.assert_not_called()
        last = next(reversed(WINDOW_SIZES))
        wizard.launch_button.invoke()
        self.assertTrue(wizard.window_size_combo.instate(["disabled"]))
        self.startfile.assert_called_once_with(setup.STEAM_URI)
        self.assertEqual(json.loads(manifest.read_text("utf-8"))["window_size"], last)

    def test_window_size_selector_loads_saved_choice_and_legacy_default(self):
        self._activate()
        manifest = self.root / "install.json"
        config = json.loads(manifest.read_text("utf-8"))
        config["window_size"] = "1281x720"
        manifest.write_text(json.dumps(config), "utf-8")
        wizard = self._make_wizard()
        self.assertEqual(wizard.window_size_combo.get(), "1281×720")
        config.pop("window_size")
        manifest.write_text(json.dumps(config), "utf-8")
        legacy = self._make_wizard()
        self.assertEqual(legacy.window_size_combo.get(), "保持当前窗口")
        legacy.launch_button.invoke()
        self.startfile.assert_called_once_with(setup.STEAM_URI)
        self.assertEqual(json.loads(manifest.read_text("utf-8"))["window_size"], "keep")

    def test_window_size_selection_survives_refresh_and_codec_switch_until_launch(self):
        self._activate()
        manifest = self.root / "install.json"
        wizard = self._make_wizard()
        wizard.window_size_combo.set("854×480")
        self.assertEqual(wizard._selected_window_size(), "854x480")
        self.assertEqual(json.loads(manifest.read_text("utf-8"))["window_size"], "keep")
        wizard._refresh()
        self.assertEqual(wizard.window_size_combo.get(), "854×480")
        with patch("isaacvision.capture.video.Encoder"):
            wizard.codec_buttons["hevc"].invoke()
        saved = json.loads(manifest.read_text("utf-8"))
        self.assertEqual(saved["codec"], "hevc")
        self.assertEqual(saved["window_size"], "keep")
        self.assertEqual(wizard.window_size_combo.get(), "854×480")
        self.startfile.assert_not_called()
        wizard.launch_button.invoke()
        self.startfile.assert_called_once_with(setup.STEAM_URI)
        self.assertEqual(json.loads(manifest.read_text("utf-8"))["window_size"], "854x480")

    def test_failed_window_size_launch_preserves_pending_choice_and_retries(self):
        self._activate()
        manifest = self.root / "install.json"
        wizard = self._make_wizard()
        wizard.window_size_combo.set("1708×960")
        with patch.object(setup, "game_running", return_value=True):
            wizard.launch_button.invoke()
        self.showerror.assert_called_once()
        self.assertEqual(wizard.window_size_combo.get(), "1708×960")
        self.assertEqual(json.loads(manifest.read_text("utf-8"))["window_size"], "keep")
        self.startfile.assert_not_called()
        self.assertTrue(wizard.launch_button.instate(["!disabled"]))
        self.showerror.reset_mock()
        wizard.launch_button.invoke()
        self.showerror.assert_not_called()
        self.startfile.assert_called_once_with(setup.STEAM_URI)
        self.assertEqual(json.loads(manifest.read_text("utf-8"))["window_size"], "1708x960")

    def test_invalid_window_size_blocks_launch_and_install_without_side_effects(self):
        self._activate()
        wizard = self._make_wizard()
        before = self._snapshot()
        wizard.window_size_combo.set("3441×1358")
        self.assertIsNone(wizard._selected_window_size())
        wizard.launch_button.invoke()
        self.showerror.assert_called_once()
        self.startfile.assert_not_called()
        self.assertEqual(self._snapshot(), before)
        wizard.agree.set(True)
        wizard.install_button.invoke()
        self.assertEqual(self.showerror.call_count, 2)
        self.assertEqual(self._snapshot(), before)

    def test_steam_failure_after_window_size_save_keeps_selection(self):
        self._activate()
        manifest = self.root / "install.json"
        wizard = self._make_wizard()
        wizard.window_size_combo.set("1281×720")
        self.startfile.side_effect = OSError("Steam unavailable")
        wizard.launch_button.invoke()
        self.showerror.assert_called_once()
        self.assertEqual(json.loads(manifest.read_text("utf-8"))["window_size"], "1281x720")
        self.assertEqual(wizard.window_size_combo.get(), "1281×720")
        self.assertTrue(wizard.launch_button.instate(["!disabled"]))

    def test_reinstall_auto_launch_saves_chosen_window_size(self):
        self._activate()
        self._write_installer(self.installer)
        manifest = self.root / "install.json"
        wizard = self._make_wizard()
        wizard.window_size_combo.set("1281×720")
        self.askyesno.return_value = True
        wizard.install_button.invoke()
        self.showerror.assert_not_called()
        self.startfile.assert_called_once_with(setup.STEAM_URI)
        saved = json.loads(manifest.read_text("utf-8"))
        self.assertEqual(saved["codec"], "lossless")
        self.assertEqual(saved["window_size"], "1281x720")
        self.assertEqual(wizard.window_size_combo.get(), "1281×720")

    def test_clean_install_auto_launch_saves_chosen_window_size(self):
        manifest = self.root / "install.json"
        wizard = self._make_wizard()
        wizard.agree.set(True)
        wizard.window_size_combo.set("1708×960")
        self.askyesno.return_value = True
        wizard.install_button.invoke()
        self.showerror.assert_not_called()
        self.startfile.assert_called_once_with(setup.STEAM_URI)
        saved = json.loads(manifest.read_text("utf-8"))
        self.assertEqual(saved["codec"], "hevc")
        self.assertEqual(saved["window_size"], "1708x960")


if __name__ == "__main__":
    unittest.main()
