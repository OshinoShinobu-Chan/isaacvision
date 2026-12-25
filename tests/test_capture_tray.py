"""Tests for the Windows system tray icon controller.

Notes:
    The Win32 smoke test briefly creates and immediately removes a real tray
    icon on Windows. It never opens menus/dialogs, never touches the registry,
    and never accesses game or user files. Menu/status tests mock Win32 so
    they never show real UI.
"""

from __future__ import annotations

import os
import time
import unittest
from unittest import mock

from isaacvision.capture import tray as tray_module
from isaacvision.capture.tray import (
    DEFAULT_TOOLTIP,
    MAX_TOOLTIP_CHARS,
    Tray,
    format_pause_menu_label,
    format_status_dialog,
    format_tooltip,
)

IS_WINDOWS = os.name == "nt"


class FormatTooltipTests(unittest.TestCase):
    def test_keeps_chinese_text(self) -> None:
        self.assertEqual(format_tooltip("正在采集：游戏中 3 局"), "正在采集：游戏中 3 局")

    def test_default_when_empty_or_whitespace(self) -> None:
        self.assertEqual(format_tooltip("  \r\n\t\x00 "), DEFAULT_TOOLTIP)
        self.assertEqual(format_tooltip(""), DEFAULT_TOOLTIP)

    def test_flattens_newlines_and_tabs(self) -> None:
        self.assertEqual(format_tooltip("第一行\r\n第二行\t结束\x00"), "第一行 第二行 结束")

    def test_truncates_to_win32_limit(self) -> None:
        long_text = "中" * 300
        result = format_tooltip(long_text)
        self.assertEqual(len(result), MAX_TOOLTIP_CHARS)
        self.assertTrue(result.endswith("…"))
        self.assertLessEqual(len(result.encode("utf-16-le")), 2 * MAX_TOOLTIP_CHARS)

    def test_truncates_non_bmp_by_utf16_units(self) -> None:
        result = format_tooltip("😀" * 100)
        self.assertLessEqual(len(result.encode("utf-16-le")), 2 * MAX_TOOLTIP_CHARS)
        self.assertTrue(result.endswith("…"))

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            format_tooltip(123)  # type: ignore[arg-type]


class FormatStateTests(unittest.TestCase):
    def test_pause_menu_labels(self) -> None:
        self.assertEqual(format_pause_menu_label(False), "暂停采集")
        self.assertEqual(format_pause_menu_label(True), "继续采集")

    def test_status_dialog_running(self) -> None:
        body = format_status_dialog("游戏中：第 1 层", False)
        self.assertIn("采集中", body)
        self.assertIn("游戏中：第 1 层", body)

    def test_inactive_status_not_reported_as_recording(self) -> None:
        body = format_status_dialog("IsaacVision · 等待单人游玩观测", False)
        self.assertEqual(body, "当前状态：等待单人游玩观测")

    def test_status_dialog_paused(self) -> None:
        body = format_status_dialog("已暂停 12 秒", True)
        self.assertIn("已暂停", body)
        self.assertIn("已暂停 12 秒", body)

    def test_status_dialog_default_text_only_shows_state(self) -> None:
        self.assertEqual(format_status_dialog(DEFAULT_TOOLTIP, False), "当前状态：采集中")
        self.assertEqual(format_status_dialog("", True), "当前状态：已暂停")

    def test_status_dialog_pending_text_never_reports_recording(self) -> None:
        pending_text = "IsaacVision · 已暂停 · 检测到叠加层组件，请在助手主界面确认"
        body = format_status_dialog(pending_text, False)
        self.assertNotIn("采集中", body)
        self.assertIn("已暂停", body)
        self.assertIn("请在助手主界面确认", body)


class TrayStateTests(unittest.TestCase):
    def _make_tray(self, calls: list[tuple[str, object]]) -> Tray:
        def open_folder() -> None:
            calls.append(("open", None))

        def on_pause(paused: bool) -> None:
            calls.append(("pause", paused))

        def on_stop() -> None:
            calls.append(("stop", None))

        return Tray(open_folder=open_folder, on_pause=on_pause, on_stop=on_stop)

    def test_initial_state(self) -> None:
        calls: list[tuple[str, object]] = []
        tray = self._make_tray(calls)
        self.assertFalse(tray.paused)
        self.assertFalse(tray.is_running)
        self.assertEqual(tray.status_text, DEFAULT_TOOLTIP)
        self.assertEqual(calls, [])

    def test_toggle_pause_notifies_with_new_state(self) -> None:
        calls: list[tuple[str, object]] = []
        tray = self._make_tray(calls)
        tray._toggle_pause()
        self.assertTrue(tray.paused)
        tray._toggle_pause()
        self.assertFalse(tray.paused)
        self.assertEqual(calls, [("pause", True), ("pause", False)])

    def test_menu_commands_dispatch_callbacks(self) -> None:
        calls: list[tuple[str, object]] = []
        tray = self._make_tray(calls)
        tray._handle_command(tray_module._CMD_OPEN_FOLDER)
        tray._handle_command(tray_module._CMD_STOP)
        tray._handle_command(tray_module._CMD_TOGGLE_PAUSE)
        self.assertEqual(calls, [("open", None), ("stop", None), ("pause", True)])

    def test_callback_exceptions_are_swallowed(self) -> None:
        def boom(*_args: object) -> None:
            raise RuntimeError("callback boom")

        tray = Tray(open_folder=boom, on_pause=boom, on_stop=boom)
        with self.assertLogs(tray_module.__name__, level="ERROR") as logs:
            tray._handle_command(tray_module._CMD_OPEN_FOLDER)
            tray._handle_command(tray_module._CMD_TOGGLE_PAUSE)
            tray._handle_command(tray_module._CMD_STOP)
        self.assertTrue(tray.paused)
        self.assertEqual(len(logs.output), 3)

    def test_update_stores_text_and_rejects_non_string(self) -> None:
        calls: list[tuple[str, object]] = []
        tray = self._make_tray(calls)
        tray.update("等待游戏开始")
        self.assertEqual(tray.status_text, "等待游戏开始")
        with self.assertRaises(TypeError):
            tray.update(None)  # type: ignore[arg-type]

    def test_close_before_start_is_repeatable_and_blocks_start(self) -> None:
        calls: list[tuple[str, object]] = []
        tray = self._make_tray(calls)
        tray.close()
        tray.close()
        self.assertFalse(tray.is_running)
        with self.assertRaises(RuntimeError):
            tray.start()

    def test_pause_reflects_gui_label_after_callback_failure(self) -> None:
        def boom(_paused: bool) -> None:
            raise ValueError("pause failed")

        tray = Tray(open_folder=lambda: None, on_pause=boom, on_stop=lambda: None)
        with self.assertLogs(tray_module.__name__, level="ERROR"):
            tray._toggle_pause()
        self.assertTrue(tray.paused)
        self.assertEqual(format_pause_menu_label(tray.paused), "继续采集")


class _FakeMenuUser32:
    """Minimal mock for the Win32 menu and dialog calls used by Tray."""

    def __init__(self) -> None:
        self.menu_items: list[tuple[int, int, object]] = []
        self.message_boxes: list[tuple[object, str, str, int]] = []
        self.track_command = 0

    def PostMessageW(self, hwnd: object, msg: int, wparam: int, lparam: int) -> bool:
        return True

    def CreatePopupMenu(self) -> int:
        return 100

    def AppendMenuW(self, menu: int, flags: int, command_id: int, label: object) -> bool:
        self.menu_items.append((flags, command_id, label))
        return True

    def GetCursorPos(self, point: object) -> bool:
        return True

    def SetForegroundWindow(self, hwnd: object) -> bool:
        return True

    def TrackPopupMenuEx(
        self,
        menu: int,
        flags: int,
        x: int,
        y: int,
        hwnd: object,
        reserved: object,
    ) -> int:
        return self.track_command

    def DestroyMenu(self, menu: int) -> bool:
        return True

    def MessageBoxW(self, hwnd: object, text: str, title: str, flags: int) -> int:
        self.message_boxes.append((hwnd, text, title, flags))
        return 1


class TrayMenuTests(unittest.TestCase):
    def setUp(self) -> None:
        self.calls: list[tuple[str, object]] = []
        self.tray = Tray(
            open_folder=lambda: self.calls.append(("open", None)),
            on_pause=lambda paused: self.calls.append(("pause", paused)),
            on_stop=lambda: self.calls.append(("stop", None)),
        )
        self.fake_user = _FakeMenuUser32()
        for patcher in (
            mock.patch.object(tray_module, "_IS_WINDOWS", True),
            mock.patch.object(tray_module, "_user32", self.fake_user),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_menu_has_only_standard_items_and_no_overlay_authorization(self) -> None:
        self.tray._show_menu()
        commands = [
            item[1]
            for item in self.fake_user.menu_items
            if item[0] == tray_module._MF_STRING
        ]
        self.assertEqual(
            commands,
            [
                tray_module._CMD_SHOW_STATUS,
                tray_module._CMD_TOGGLE_PAUSE,
                tray_module._CMD_OPEN_FOLDER,
                tray_module._CMD_STOP,
            ],
        )
        labels = [item[2] for item in self.fake_user.menu_items]
        self.assertIn("查看当前状态", labels)
        self.assertIn("暂停采集", labels)
        self.assertIn("打开数据目录", labels)
        self.assertIn("停止本次采集", labels)
        self.assertFalse(any("叠加层" in str(label) for label in labels))

    def test_menu_pause_and_resume_only_toggle_manual_pause(self) -> None:
        self.fake_user.track_command = tray_module._CMD_TOGGLE_PAUSE
        self.tray._show_menu()
        self.assertTrue(self.tray.paused)
        self.assertEqual(self.calls, [("pause", True)])
        self.fake_user.menu_items.clear()
        self.tray._show_menu()
        labels = [item[2] for item in self.fake_user.menu_items]
        self.assertIn("继续采集", labels)
        self.assertFalse(self.tray.paused)
        self.assertEqual(self.calls, [("pause", True), ("pause", False)])

    def test_status_dialog_shows_pending_worker_text_without_recording(self) -> None:
        pending = "IsaacVision · 已暂停 · 请在助手主界面确认"
        self.tray.update(pending)
        self.fake_user.track_command = tray_module._CMD_SHOW_STATUS
        self.tray._show_menu()
        self.assertEqual(len(self.fake_user.message_boxes), 1)
        _, body, _title, _flags = self.fake_user.message_boxes[0]
        self.assertNotIn("采集中", body)
        self.assertIn("已暂停", body)
        self.assertIn("请在助手主界面确认", body)

    def test_overlay_prompt_api_is_removed(self) -> None:
        self.assertFalse(hasattr(self.tray, "set_overlay_prompt"))


@unittest.skipUnless(IS_WINDOWS, "Win32 tray smoke test requires Windows")
class TrayWin32SmokeTests(unittest.TestCase):
    def test_start_update_close_quickly_without_dialogs(self) -> None:
        calls: list[tuple[str, object]] = []
        tray = Tray(
            open_folder=lambda: calls.append(("open", None)),
            on_pause=lambda paused: calls.append(("pause", paused)),
            on_stop=lambda: calls.append(("stop", None)),
        )
        try:
            tray.start()
            self.assertTrue(tray.is_running)
            tray.update("正在采集：中文提示")
            tray.update("正在采集：第二次更新")
            self.assertEqual(tray.status_text, "正在采集：第二次更新")
            started = time.monotonic()
            tray.close()
            close_elapsed = time.monotonic() - started
            self.assertLess(close_elapsed, 3.0)
            self.assertFalse(tray.is_running)
            tray.close()
            self.assertEqual(calls, [])
            with self.assertRaises(RuntimeError):
                tray.start()
        finally:
            tray.close()


if __name__ == "__main__":
    unittest.main()
