"""Client geometry tests with a real hidden window and controlled Win32 failures."""

import ctypes as ct
from ctypes import wintypes as wt
import os
import unittest
from unittest.mock import Mock, patch

from isaacvision.capture import window_size as windows


class WindowSizeTests(unittest.TestCase):
    def setUp(self):
        self.u = Mock()
        self.u.GetWindowThreadProcessId.side_effect = self.owner
        self.u.GetAncestor.return_value = 55
        self.u.GetWindow.return_value = None
        self.u.GetWindowLongPtrW.return_value = 0x00CF0000
        self.u.IsIconic.return_value = self.u.IsZoomed.return_value = False
        self.u.GetWindowDpiAwarenessContext.return_value = 2
        self.u.SetThreadDpiAwarenessContext.return_value = 3
        self.u.GetWindowRect.side_effect = self.rect(100, 100, 416, 339)
        self.u.GetClientRect.side_effect = self.rect(0, 0, 300, 200)
        self.work = (-1920, -600, 0, 500)
        self.u.GetMonitorInfoW.side_effect = self.monitor

    @staticmethod
    def owner(hwnd, output):
        output._obj.value = 88
        return 1

    @staticmethod
    def rect(*bounds):
        def write(hwnd, output):
            rect = output._obj
            rect.left, rect.top, rect.right, rect.bottom = bounds
            return True
        return write

    def monitor(self, handle, output):
        output._obj.rcWork = wt.RECT(*self.work)
        return True

    def resize(self):
        with patch.object(windows, "_user32", return_value=self.u):
            windows.resize_client(55, 88, 854, 480)

    def test_invalid_or_unlisted_dimensions(self):
        for args in [(0, 88, 854, 480), (55, True, 854, 480), (2**32+55, 88, 854, 480),
                     (55, 88, 854.0, 480), (55, 88, 1280, 720)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                windows.resize_client(*args)

    def test_negative_monitor_and_frame_metrics(self):
        self.resize()
        self.u.SetWindowPos.assert_called_once_with(55, None, -870, -19, 870, 519, 0x4014)
        self.assertEqual([c.args for c in self.u.SetThreadDpiAwarenessContext.call_args_list],
                         [(2,), (3,)])

    def test_frame_fits_exactly(self):
        self.work = (10, 20, 880, 539)
        self.resize()
        self.u.SetWindowPos.assert_called_once_with(55, None, 10, 20, 870, 519, 0x4014)

    def test_large_preset_in_3440_by_1440_desktop_work_area(self):
        self.work = (0, 0, 3440, 1392)
        with patch.object(windows, "_user32", return_value=self.u):
            windows.resize_client(55, 88, 2400, 1350)
        self.u.SetWindowPos.assert_called_once_with(55, None, 100, 3, 2416, 1389, 0x4014)

    def test_one_pixel_overflow_is_not_silently_clamped(self):
        for bounds in ((0, 0, 869, 519), (0, 0, 870, 518)):
            self.work = bounds
            with self.assertRaisesRegex(ValueError, "更小"):
                self.resize()
            self.u.SetThreadDpiAwarenessContext.assert_called_with(3)
        self.u.SetWindowPos.assert_not_called()

    def test_no_changes_for_fullscreen_maximized_owned_or_child_windows(self):
        for name, result in (("GetWindowLongPtrW", 0x90000000), ("GetWindowLongPtrW", 0),
                             ("GetWindow", 57), ("GetAncestor", 57), ("IsIconic", True),
                             ("IsZoomed", True), ("MonitorFromWindow", 0)):
            with self.subTest(name=name), patch.object(self.u, name, return_value=result):
                with self.assertRaises(OSError):
                    self.resize()
                self.u.SetThreadDpiAwarenessContext.assert_called_with(3)
        self.u.SetWindowPos.assert_not_called()

    def test_owner_rechecked_immediately_before_submission(self):
        def changed_owner(hwnd, output):
            output._obj.value = 88 if self.u.GetWindowThreadProcessId.call_count == 1 else 99
            return 1
        self.u.GetWindowThreadProcessId.side_effect = changed_owner
        with self.assertRaisesRegex(OSError, "进程"):
            self.resize()
        self.u.SetWindowPos.assert_not_called()
        self.u.SetThreadDpiAwarenessContext.assert_called_with(3)

    def test_failed_submission_restores_dpi(self):
        self.u.SetWindowPos.return_value = False
        with self.assertRaisesRegex(OSError, "无法调整"):
            self.resize()
        self.u.SetWindowPos.assert_called_once()
        self.u.SetThreadDpiAwarenessContext.assert_called_with(3)

    def test_real_hidden_window_is_resized_without_activation(self):
        u = windows._user32()
        u.CreateWindowExW.argtypes = (wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD,
                                      ct.c_int, ct.c_int, ct.c_int, ct.c_int, wt.HWND,
                                      wt.HMENU, wt.HINSTANCE, wt.LPVOID)
        u.CreateWindowExW.restype = wt.HWND
        u.DestroyWindow.argtypes = u.IsWindowVisible.argtypes = (wt.HWND,)
        hwnd = u.CreateWindowExW(0, "STATIC", "IV resize test", 0x00CF0000, 50, 50,
                                 400, 300, None, None, None, None)
        self.assertTrue(hwnd)
        self.addCleanup(u.DestroyWindow, hwnd)
        with self.assertRaisesRegex(OSError, "进程"):
            windows.resize_client(hwnd, os.getpid()+1, 854, 480)
        # The window and caller share the same input queue, so SetWindowPos
        # completes synchronously. The smoke test exercises cross-process dispatch.
        windows.resize_client(hwnd, os.getpid(), 854, 480)
        rect = wt.RECT()
        self.assertTrue(u.GetClientRect(hwnd, ct.byref(rect)))
        self.assertEqual((rect.right, rect.bottom), (854, 480))
        self.assertFalse(u.IsWindowVisible(hwnd))
