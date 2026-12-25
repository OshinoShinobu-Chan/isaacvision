import contextlib
import json
import tempfile
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import patch

from isaacvision.capture import consent, setup, wizard as ui


_RealTk = tk.Tk
_MISSING = object()


class _HiddenTk(_RealTk):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.withdraw()


class CaptureConsentUiTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.bundle = self.base / "bundle"
        self.bundle.mkdir()
        self.root = self.bundle / "data"
        self.root.mkdir()
        self.game = self.base / "game"
        self.game.mkdir()
        user_root = self.base / "user-data"
        user_root.mkdir()

        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        enter = self.stack.enter_context
        enter(patch.object(setup, "ROOT", user_root))
        enter(patch.object(ui, "find_game", return_value=None))
        enter(patch.object(
            setup,
            "installation",
            return_value={
                "game_dir": str(self.game),
                "bundle": str(self.bundle.resolve()),
                "log_path": str(self.base / "log.txt"),
                "codec": "lossless",
                "reshade_mode": "reuse",
                "single_player_consent": True,
            },
        ))
        enter(patch.object(ui.tk, "Tk", _HiddenTk))

        self.startfile = enter(patch.object(setup.os, "startfile"))
        self.askyesno = enter(patch.object(ui.messagebox, "askyesno"))
        self.showinfo = enter(patch.object(ui.messagebox, "showinfo"))
        self.showerror = enter(patch.object(ui.messagebox, "showerror"))
        self.showwarning = enter(patch.object(ui.messagebox, "showwarning"))

    def _pending(self, seen=9):
        prompt = consent.Pending(self.root, seen)
        self.addCleanup(self._close_quietly, prompt)
        return prompt

    @staticmethod
    def _close_quietly(prompt):
        try:
            prompt.close()
        except Exception:
            pass

    def _write_status(self, *, token=_MISSING, status="已暂停", seen=9, approved=0,
                      pending=("Steam", "NVIDIA")):
        data = {
            "status": status,
            "native": {
                "overlay_seen": seen,
                "overlay_approved": approved,
                "overlay_pending": list(pending),
            },
        }
        if token is not _MISSING:
            data["overlay_token"] = token
        (self.root / "status.json").write_text(
            json.dumps(data, ensure_ascii=False), encoding="utf-8"
        )

    def _make_wizard(self):
        wizard = ui.Wizard(self.bundle)
        wizard.window.withdraw()

        def close():
            try:
                wizard.window.destroy()
            except tk.TclError:
                pass

        self.addCleanup(close)
        return wizard

    def _assert_no_real_actions(self):
        self.startfile.assert_not_called()
        self.askyesno.assert_not_called()
        self.showinfo.assert_not_called()
        self.showerror.assert_not_called()
        self.showwarning.assert_not_called()

    def test_pending_prompt_shows_risk_and_confirms_with_one_click(self):
        prompt = self._pending(9)
        self.assertIsInstance(prompt.token, str)
        self.assertTrue(prompt.token)
        self.assertFalse(prompt.confirmed())
        self._write_status(token=prompt.token)

        wizard = self._make_wizard()
        wizard._sync_status()
        self.assertTrue(wizard.risk_panel.winfo_manager())
        text = wizard.risk_text.get()
        self.assertIn("Steam", text)
        self.assertIn("NVIDIA", text)
        self.assertIn("风险", text)
        self.assertEqual(wizard.confirm_button.cget("text"), "确认风险并继续采集")

        wizard.confirm_button.invoke()
        self.assertTrue(prompt.confirmed())
        self._assert_no_real_actions()

    def test_stale_button_from_previous_token_has_no_effect(self):
        first = self._pending(9)
        second = self._pending(9)
        self.assertNotEqual(first.token, second.token)

        self._write_status(token=first.token)
        wizard = self._make_wizard()
        wizard._sync_status()
        self.assertTrue(wizard.risk_panel.winfo_manager())
        old_command = str(wizard.confirm_button.cget("command"))

        self._write_status(token=second.token)
        wizard._sync_status()
        self.assertTrue(wizard.risk_panel.winfo_manager())

        wizard.window.tk.eval(old_command)
        self.assertFalse(first.confirmed())
        self.assertFalse(second.confirmed())

        wizard.confirm_button.invoke()
        self.assertFalse(first.confirmed())
        self.assertTrue(second.confirmed())
        self._assert_no_real_actions()

    def test_closed_event_hides_prompt(self):
        prompt = self._pending(9)
        self._write_status(token=prompt.token)
        wizard = self._make_wizard()
        wizard._sync_status()
        self.assertTrue(wizard.risk_panel.winfo_manager())

        prompt.close()
        wizard._sync_status()
        self.assertEqual(wizard.risk_panel.winfo_manager(), "")

    def test_missing_token_hides_prompt(self):
        self._write_status()
        wizard = self._make_wizard()
        wizard._sync_status()
        self.assertEqual(wizard.risk_panel.winfo_manager(), "")

    def test_mask_must_match_live_prompt_in_this_bundle(self):
        prompt = self._pending(9)
        self._write_status(token=prompt.token, seen=1, pending=("Steam",))
        self.assertIsNone(consent.current(self.root, consent.read_status(self.root)))
        self._write_status(token=prompt.token)
        self.assertIsNone(consent.current(self.game, consent.read_status(self.root)))
        self.assertFalse(prompt.confirmed())

    def test_direct_steam_launch_opens_only_missing_assistant(self):
        with patch.object(consent.sys, "frozen", True, create=True), patch.object(consent.subprocess, "Popen") as start:
            with consent.assistant_open(self.root):
                consent.show_assistant(self.root)
                start.assert_not_called()
            consent.show_assistant(self.root)
            start.assert_called_once()
            self.assertEqual(start.call_args.args[0], [consent.sys.executable])
            self.assertEqual(start.call_args.kwargs["cwd"], self.bundle)

    def test_leaving_paused_status_hides_prompt(self):
        prompt = self._pending(9)
        self._write_status(token=prompt.token)
        wizard = self._make_wizard()
        wizard._sync_status()
        self.assertTrue(wizard.risk_panel.winfo_manager())

        self._write_status(
            status="采集中", seen=9, approved=9, pending=()
        )
        wizard._sync_status()
        self.assertEqual(wizard.risk_panel.winfo_manager(), "")


if __name__ == "__main__":
    unittest.main()
