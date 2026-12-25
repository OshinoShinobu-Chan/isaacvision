"""Synthetic tests for HUD Mod-status warnings without touching real game files."""

from __future__ import annotations

import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from isaacvision.capture import hud
from isaacvision.capture.recorder import Recorder


LOADED_MOD = "[INFO] - LOADED MOD C:/Synthetic/mods/isaacvision_observer/content/\r\n"
MENU = "[INFO] - Menu Manager Init\r\n"
ROOM = "[INFO] - CURRENT ROOM INDEX 84 41346144\r\n"
FRAME = (
    "[INFO] - Lua Debug: IVOBS1|frame|2|single_player=1|game_frame=42"
    "|player_character_id=7|boss_hp_on_bottom=-|coins=3|bombs=1|keys=0"
    "|paused=0|controls_enabled=1\r\n"
)


class ModMonitorTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("shutil.disk_usage")).return_value.free = 100 * 1024**3
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.game = self.root / "game"
        self.mod = self.game / "mods" / "isaacvision_observer"
        self.mod.mkdir(parents=True)
        (self.mod / "main.lua").write_bytes(b"-- observer\n")
        self.log = self.root / "log.txt"
        self.log.write_bytes(b"")
        self.options = self.log.with_name("options.ini")
        self.options.write_text("EnableMods=1\r\n", encoding="utf-8")
        self.now = 100.0
        self.recorder = Recorder(
            self.root, self.log, "lossless", {}, clock=lambda: self.now
        )
        self.addCleanup(self.recorder.observer.close)
        self.addCleanup(self.recorder.finish, "cleanup")
        self.monitor = hud.ModMonitor(self.game)

    def append(self, text: str) -> None:
        with self.log.open("ab") as stream:
            stream.write(text.encode("ascii"))
            end = stream.tell()
        self.recorder.idle(end)

    def check(self, delta: float = 0.0) -> int:
        self.now += delta
        return self.monitor.check(self.recorder, self.now)

    def assert_no_segment(self) -> None:
        self.assertIsNone(self.recorder.folder)
        self.assertEqual(self.recorder.stats, {})
        self.assertEqual(self.recorder.rate(), 0)
        self.assertEqual(list((self.root / "runs").iterdir()), [])

    def test_missing_script_is_reported_but_intact_install_can_wait_in_menu(self):
        empty = self.root / "empty_game"
        empty.mkdir()
        self.assertEqual(hud.ModMonitor(empty).check(self.recorder, self.now), hud.MOD_MISSING)
        self.assertEqual(self.monitor.check(self.recorder, self.now), 0)
        self.append(MENU)
        self.assertEqual(self.check(), 0)
        self.assert_no_segment()

    def test_disable_marker_warns_until_manually_removed(self):
        marker = self.mod / "disable.it"
        marker.write_bytes(b"keep-marker")
        self.append(LOADED_MOD)
        self.assertEqual(self.check(), hud.MOD_DISABLED)
        self.assertEqual(marker.read_bytes(), b"keep-marker")
        self.assert_no_segment()
        marker.unlink()
        self.assertEqual(self.check(1.2), 0)

    def test_other_mod_disable_marker_is_ignored(self):
        other = self.game / "mods" / "other_mod"
        other.mkdir()
        (other / "disable.it").write_bytes(b"other")
        self.append(LOADED_MOD)
        self.assertEqual(self.check(), 0)
        self.assertEqual((other / "disable.it").read_bytes(), b"other")
        self.assert_no_segment()

    def test_enable_mods_zero_warns_mods_off(self):
        self.options.write_text(
            "HudOffset=1.0000\r\nEnableMods=0\r\n", encoding="utf-8"
        )
        self.monitor = hud.ModMonitor(self.game)
        self.append(MENU)
        self.assertEqual(self.check(), hud.MODS_OFF)
        self.assert_no_segment()

    def test_room_waits_three_seconds_then_menu_recovers(self):
        self.append(MENU)
        self.assertEqual(self.check(), 0)
        self.append(ROOM)
        self.assertEqual(self.check(), 0)
        self.assertEqual(self.check(2.9), 0)
        self.assertEqual(self.check(0.1), hud.MOD_SILENT)
        self.assert_no_segment()
        self.append(MENU)
        self.assertEqual(self.check(), 0)
        self.assertEqual(self.check(5.0), 0)

    def test_truncation_clears_silent_warning_and_requires_fresh_start(self):
        self.append(ROOM + ROOM)
        self.assertEqual(self.check(), 0)
        self.assertEqual(self.check(4), hud.MOD_SILENT)
        self.log.write_bytes(b"")
        self.recorder.idle(0)
        self.assertEqual(self.check(), 0)
        self.append(FRAME)
        self.assert_no_segment()
        self.append("IVOBS1|start|1|continued=0\n" + FRAME)
        self.assertEqual(self.recorder.rate(), 30)

    def test_console_does_not_count_towards_missing_observer_timeout(self):
        self.append(ROOM)
        self.assertEqual(self.check(), 0)
        self.now += 10
        self.assertEqual(self.monitor.check(self.recorder, self.now, console_paused=True), 0)
        self.assertEqual(self.check(10), 0)
        self.assertEqual(self.check(3), hud.MOD_SILENT)

    def test_only_valid_single_player_frame_recovers_from_silent(self):
        self.append(ROOM)
        self.assertEqual(self.check(), 0)
        self.assertEqual(self.check(4.1), hud.MOD_SILENT)
        self.assert_no_segment()
        self.append("[INFO] - Lua Debug: IVOBS1|frame|1|single_player=0\r\n")
        self.assertEqual(self.check(), hud.MOD_SILENT)
        self.assert_no_segment()
        self.append(FRAME)
        self.assertEqual(self.check(), 0)


if __name__ == "__main__":
    unittest.main()
