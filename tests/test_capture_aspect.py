"""Window selection, live HUD transitions and final admission of queued frames."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

from isaacvision.capture import hud
from isaacvision.capture.aspect import WINDOW_SIZES, matches_aspect
from isaacvision.capture.bridge import WRONG_ASPECT
from isaacvision.capture.worker import _StartupWindow, run_worker


class AspectTests(unittest.TestCase):
    def test_presets_rounding_and_relative_threshold(self):
        for size in (*WINDOW_SIZES.values(), (1280, 720), (1366, 768), (1920, 1080),
                     (3840, 2160), (1998, 1125), (2002, 1125)):
            if size is not None:
                self.assertTrue(matches_aspect(*size), size)
        for size in ((3441, 1358), (1920, 1200), (855, 480), (1997, 1125),
                     (2003, 1125), (0, 0), (-16, -9), (16.0, 9), (True, 1)):
            self.assertFalse(matches_aspect(*size), size)

    def test_invalid_selection_does_not_issue_window_commands(self):
        for invalid in ("", "3441x1358", "1280x720", [], None):
            with self.assertRaises(ValueError):
                _StartupWindow(invalid)

    def test_keep_or_already_correct_does_not_resize_even_after_dragging(self):
        for key in ("keep", "854x480"):
            bridge = Mock()
            startup = _StartupWindow(key)
            startup.update(bridge, dict(width=854, height=480), 0)
            startup.update(bridge, dict(width=900, height=480), 1)
            bridge.game_window.assert_not_called()
            self.assertIsNone(startup.target)

    @patch("isaacvision.capture.window_size.resize_client")
    def test_foreground_only_one_request_verified_on_next_present(self, resize):
        bridge = Mock(pid=86)
        bridge.game_window.side_effect = [0, 321]
        startup = _StartupWindow("854x480")
        wide = dict(width=3441, height=1358, foreground=False, status=WRONG_ASPECT)
        startup.update(bridge, wide, 0)
        bridge.game_window.assert_not_called()
        wide["foreground"] = True
        startup.update(bridge, wide, 0.1)
        resize.assert_not_called()
        startup.update(bridge, wide, 0.2)
        startup.update(bridge, wide, 0.3)
        self.assertIsNotNone(startup.target)
        startup.update(bridge, dict(wide, width=854, height=480, status=1), 0.4)
        startup.update(bridge, wide, 0.5)
        self.assertIsNone(startup.target)
        self.assertEqual(startup.message, "")
        resize.assert_called_once_with(321, 86, 854, 480)

    @patch("isaacvision.capture.window_size.resize_client")
    def test_resize_is_bounded_and_failed_request_does_not_retry(self, resize):
        bridge = Mock(pid=86)
        bridge.game_window.return_value = 321
        wide = dict(width=3441, height=1358, foreground=True, status=WRONG_ASPECT)
        for failure in (None, OSError("窗口已关闭"), ValueError("请退出全屏")):
            resize.reset_mock()
            resize.side_effect = failure
            startup = _StartupWindow("1708x960")
            startup.update(bridge, wide, 1)
            startup.update(bridge, wide, 4)
            startup.update(bridge, wide, 20)
            self.assertIsNone(startup.target)
            self.assertIn(str(failure) if failure else "未能确认", startup.message)
            resize.assert_called_once()
        resize.reset_mock()
        startup = _StartupWindow("854x480")
        startup.update(bridge, dict(wide, foreground=False), 0)
        startup.update(bridge, wide, 11)
        self.assertIsNone(startup.target)
        resize.assert_not_called()


class AspectWorkerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tray = self.enterContext(patch("isaacvision.capture.worker.Tray"))
        self.tray.return_value.is_running = True
        self.rec = Mock(root=Path(tmp.name), reason="", stats={"frames": 0, "unmatched": 0})
        self.rec.rate.return_value = 30
        self.rec.accept.return_value = True
        self.bridge = Mock(pid=86)
        self.good = dict(status=1, width=854, height=480, foreground=True, log_end=1)
        self.wide = dict(self.good, width=3441, height=1358, status=WRONG_ASPECT)

    def test_resize_race_recovery_and_exit_drain_check_slot_dimensions(self):
        good = (dict(width=854, height=480), b"good", b"trace")
        bad = (dict(width=3441, height=1358), b"bad", b"trace")
        self.bridge.stats.side_effect = [
            self.good, dict(self.wide, status=1), self.wide, self.good, self.good, self.good,
        ]
        self.bridge.alive.side_effect = [True] * 6 + [False]
        self.bridge.take.side_effect = [None, good, None, None, bad, good, bad, good, None]
        with patch("isaacvision.capture.worker.time.monotonic", return_value=123):
            run_worker(self.bridge, self.rec)
        self.assertEqual(self.bridge.request.call_args_list, [call(30), call(0), call(30)])
        self.assertEqual(self.bridge.display.call_args_list[1:3], [call(hud.ASPECT)] * 2)
        self.assertIn("3441×1358", self.tray.return_value.update.call_args_list[1].args[0])
        self.assertIn("16:9", self.tray.return_value.update.call_args_list[1].args[0])
        self.assertEqual(self.rec.accept.call_args_list, [call(*good), call(*good)])
        self.assertEqual(self.rec.prepare.call_args_list, [call(854, 480)] * 2)

    def test_manual_pause_stays_in_force_after_recovery(self):
        def iterations():
            yield True
            self.tray.call_args.args[1](True)
            yield True
            yield True
            yield False

        self.bridge.alive.side_effect = iterations()
        self.bridge.stats.side_effect = [self.wide, self.wide, self.good]
        self.bridge.take.return_value = None
        run_worker(self.bridge, self.rec)
        self.assertEqual(self.bridge.display.call_args_list[:3],
                         [call(hud.ASPECT), call(hud.PAUSE), call(hud.PAUSE)])
        self.assertTrue(all(c == call(0) for c in self.bridge.request.call_args_list))
        self.rec.accept.assert_not_called()

    def test_a_previous_valid_size_is_discarded_after_resize_even_at_exit(self):
        old = (dict(width=854, height=480), b"old", b"trace")
        current = (dict(width=2400, height=1350), b"new", b"trace")
        large = dict(self.good, width=2400, height=1350)
        self.bridge.stats.side_effect = [self.good, large, large]
        self.bridge.alive.side_effect = [True, True, True, False]
        self.bridge.take.side_effect = [None, old, current, old, current, None]
        run_worker(self.bridge, self.rec)
        self.assertEqual(self.rec.accept.call_args_list, [call(*current), call(*current)])

    def test_correcting_aspect_cannot_clear_pending_consent(self):
        pending = dict(overlay_seen=1, overlay_approved=0, overlay_pending=["Steam"])
        self.bridge.alive.side_effect = [True, True, False]
        self.bridge.stats.side_effect = [dict(self.wide, **pending), dict(self.good, **pending)]
        self.bridge.take.return_value = None
        run_worker(self.bridge, self.rec)
        self.assertEqual(self.bridge.display.call_args_list[:2], [call(hud.REVIEW)] * 2)
        self.assertTrue(all(c == call(0) for c in self.bridge.request.call_args_list))
        self.bridge.approve_overlays.assert_not_called()
        self.rec.prepare.assert_not_called()

    @patch("isaacvision.capture.window_size.resize_client")
    def test_requested_size_is_verified_before_encoding_and_failure_is_reported(self, resize):
        self.bridge.game_window.return_value = 321
        self.bridge.alive.side_effect = [True, True, False]
        self.bridge.stats.side_effect = [self.good, dict(self.good, width=1281, height=720)]
        self.bridge.take.return_value = None
        run_worker(self.bridge, self.rec, window_size="1281x720")
        resize.assert_called_once_with(321, 86, 1281, 720)
        self.assertEqual(self.bridge.display.call_args_list[0], call(hud.PAUSE))
        first_notice = self.tray.return_value.update.call_args_list[0].args[0]
        self.assertIn("正在调整至 1281×720", first_notice)
        self.assertNotIn("试采 0 帧", first_notice)
        self.rec.prepare.assert_called_once_with(1281, 720)
        self.assertEqual(self.bridge.request.call_args_list, [call(0), call(30)])

        resize.side_effect = ValueError("请退出全屏")
        self.bridge.alive.side_effect = [True, False]
        self.bridge.stats.side_effect = [self.wide]
        run_worker(self.bridge, self.rec, window_size="1281x720")
        self.assertIn("请退出全屏", self.tray.return_value.update.call_args.args[0])
        self.assertEqual(self.bridge.request.call_args, call(0))
