import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from isaacvision.capture import consent, recorder
from isaacvision.capture.aspect import WINDOW_SIZES
from isaacvision.capture.recorder import save_json, save_status


class CaptureStatusIoTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.status = self.root / "status.json"
        self.fallback = self.root / "status.fallback.json"

    def _lock(self, path):
        handle = path.open("rb")
        self.addCleanup(handle.close)
        return handle

    @staticmethod
    def _text(path):
        return json.loads(path.read_text("utf-8"))

    def test_final_snapshot_does_not_embed_large_environment(self):
        save_status(self.status, {"status": "game_exit", "last_segment": {
            "frames": 12, "environment": {"installed_mod_scripts": ["0" * 64] * 1000}}})
        snapshot = consent.read_status(self.root)
        self.assertEqual(snapshot["last_segment"]["frames"], 12)
        self.assertNotIn("environment", snapshot["last_segment"])

    def test_failed_consent_event_fails_self_test(self):
        from capture import app
        from isaacvision.capture import CAPTURE_VERSION
        codec = dict(frames=8, blocks=2, errors=[], partial_blocks=0, preview_frames=2)
        gui = dict(test_event=True, external_installer=True, window_sizes=list(WINDOW_SIZES),
                   title=f"V{CAPTURE_VERSION}",
                   heading=f"V{CAPTURE_VERSION}", risk_button="确认风险并继续采集")
        report = {"gui": gui, "lossless": codec, "hevc": codec}
        with patch("sys.argv", ["app", "--self-test"]), patch("isaacvision.capture.selftest.run", return_value=report):
            self.assertEqual(app.main(), 0)
            gui["test_event"] = False
            self.assertNotEqual(app.main(), 0)
            gui["test_event"] = True
            gui["window_sizes"].pop()
            self.assertNotEqual(app.main(), 0)

    def test_local_bundle_self_test_checks_its_own_installer_mode(self):
        from capture import app
        from isaacvision.capture import CAPTURE_VERSION
        from isaacvision.capture.setup import INSTALLER_RELATIVE
        from isaacvision.capture.selftest import passed

        installer = self.root / INSTALLER_RELATIVE
        installer.parent.mkdir()
        installer.touch()
        codec = dict(frames=8, blocks=2, errors=[], partial_blocks=0, preview_frames=2)
        gui = dict(test_event=True, external_installer=False, window_sizes=list(WINDOW_SIZES),
                   title=f"V{CAPTURE_VERSION}",
                   heading=f"V{CAPTURE_VERSION}", risk_button="确认风险并继续采集")
        report = {"gui": gui, "lossless": codec, "hevc": codec}
        with (patch("sys.argv", ["app", "--self-test"]),
              patch("sys.executable", str(self.root / "IsaacVision.exe")),
              patch("isaacvision.capture.selftest.run", return_value=report)):
            self.assertEqual(app.main(), 0)
            self.assertFalse(passed(report))  # Transfer packages require the external picker.
            installer.unlink()
            self.assertNotEqual(app.main(), 0)

    def test_save_status_writes_main_without_temp_leftovers(self):
        save_status(self.status, {"status": "采集中"})
        self.assertEqual(self._text(self.status), {"status": "采集中"})
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["status.json"])
        self.assertEqual(consent.read_status(self.root), {"status": "采集中"})

    def test_status_falls_back_while_locked(self):
        save_status(self.status, {"status": "初始"})
        os.utime(self.status, (100, 100))
        self._lock(self.status)
        save_status(self.status, {"status": "备用"})
        self.assertEqual(consent.read_status(self.root), {"status": "备用"})

    def test_equal_timestamps_prefer_valid_main(self):
        for path in (self.status, self.fallback):
            save_json(path, {"status": path.name})
            os.utime(path, (100, 100))
        self.assertEqual(consent.read_status(self.root)["status"], self.status.name)
        self.status.write_bytes(b'{"status":"bad"}' + b" " * 65536)
        self.assertEqual(consent.read_status(self.root)["status"], self.fallback.name)

    def test_status_recovers_to_newer_main_file(self):
        save_status(self.status, {"status": "初始"})
        os.utime(self.status, (100, 100))
        handle = self._lock(self.status)
        save_status(self.status, {"status": "备用"})
        self.assertEqual(consent.read_status(self.root), {"status": "备用"})
        handle.close()
        os.utime(self.fallback, (200, 200))
        save_status(self.status, {"status": "恢复"})
        self.assertEqual(consent.read_status(self.root), {"status": "恢复"})
        self.assertEqual(self._text(self.status), {"status": "恢复"})

    def test_save_status_quiet_when_both_files_locked(self):
        save_status(self.status, {"status": "主文件"})
        os.utime(self.status, (100, 100))
        self._lock(self.status)
        save_status(self.status, {"status": "备用文件"})
        os.utime(self.fallback, (200, 200))
        self._lock(self.fallback)

        save_status(self.status, {"status": "两边都写入失败"})
        self.assertEqual(self._text(self.status), {"status": "主文件"})
        self.assertEqual(self._text(self.fallback), {"status": "备用文件"})
        self.assertEqual(
            sorted(p.name for p in self.root.iterdir()),
            ["status.fallback.json", "status.json"],
        )
        self.assertEqual(consent.read_status(self.root), {"status": "备用文件"})

    def test_locked_main_still_serves_overlay_confirmation_from_fallback(self):
        save_status(self.status, {"status": "旧状态"})
        os.utime(self.status, (100, 100))
        self._lock(self.status)
        prompt = consent.Pending(self.root, 9)
        self.addCleanup(prompt.close)
        save_status(self.status, {
            "status": "已暂停",
            "overlay_token": prompt.token,
            "native": {
                "overlay_seen": 9,
                "overlay_approved": 0,
                "overlay_pending": ["Steam", "NVIDIA"],
            },
        })

        status = consent.read_status(self.root)
        self.assertEqual(status["status"], "已暂停")
        displayed = consent.current(self.root, status)
        self.assertEqual(displayed, (prompt.token, 9))
        self.assertTrue(consent.confirm(self.root, displayed))
        self.assertTrue(prompt.confirmed())

    def test_save_json_retries_replace_after_one_permission_error(self):
        path = self.root / "data.json"
        path.write_text('{"n": 0}', encoding="utf-8")
        real_replace = recorder.os.replace
        calls = []

        def flaky(src, dst):
            calls.append((Path(src), Path(dst)))
            if len(calls) == 1:
                raise PermissionError("occupied")
            return real_replace(src, dst)

        with patch.object(recorder.os, "replace", side_effect=flaky):
            save_json(path, {"n": 1})
        self.assertGreaterEqual(len(calls), 2)
        self.assertEqual(self._text(path), {"n": 1})
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["data.json"])

    def test_save_json_persistent_failure_preserves_files(self):
        path = self.root / "data.json"
        path.write_text('{"original": true}', encoding="utf-8")
        sentinel = self.root / "data.json.tmp"
        sentinel.write_text("existing temp", encoding="utf-8")

        with patch.object(recorder.os, "replace",
                          side_effect=PermissionError("still occupied")) as replace:
            with self.assertRaises(OSError):
                save_json(path, {"original": False})
        self.assertGreaterEqual(replace.call_count, 2)
        self.assertEqual(path.read_text("utf-8"), '{"original": true}')
        self.assertEqual(sentinel.read_text("utf-8"), "existing temp")
        self.assertEqual(
            sorted(p.name for p in self.root.iterdir()),
            ["data.json", "data.json.tmp"],
        )


if __name__ == "__main__":
    unittest.main()
