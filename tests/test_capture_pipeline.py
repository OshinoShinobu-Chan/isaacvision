"""Cross the ring, observation, lifecycle and archive boundaries with synthetic data."""

import ctypes
from ctypes import wintypes as wt
import json
import mmap
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import zlib

from isaacvision.capture import CAPTURE_VERSION, consent, hud
from isaacvision.capture.archive import read_block, verify
from isaacvision.capture.bridge import Bridge, COUNT, HEADER, SIZE, SLOT, STRIDE, overlay_names, unpack_frame
from isaacvision.capture.recorder import Recorder
from isaacvision.capture.worker import run_worker, start


PIXELS = bytes((7, 21, 63, 255)) * (16 * 9)
TRACE = struct.pack("<4sIIII", b"IVT1", 1, 20, 0, 0)


def slot(seq, start, end):
    packet = SLOT.pack(2, 0, seq, seq * 100_000, start, end, 16, 9,
                       len(PIXELS), len(TRACE), 50, 80)
    return packet + PIXELS + TRACE


def frame(seq, single=1):
    return (f"[INFO] - Lua Debug: IVOBS1|frame|{seq}|single_player={single}|"
            f"game_frame={seq // 2}|player_character_id=7|boss_hp_on_bottom=-|coins=3|"
            "bombs=1|keys=0|paused=0|controls_enabled=1\r\n")


class PipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.log = self.root / "log.txt"
        self.time = 0.0
        self.free = Mock(free=100 * 1024**3)
        free = patch("isaacvision.capture.recorder.shutil.disk_usage", return_value=self.free)
        free.start()
        self.addCleanup(free.stop)
        self.rec = Recorder(self.root, self.log, "lossless", {}, clock=lambda: self.time)
        self.addCleanup(self.rec.observer.close)
        self.addCleanup(self.rec.finish, "cleanup")

    def log_line(self, text):
        with self.log.open("ab") as stream:
            start = stream.tell()
            stream.write(text.encode("ascii"))
            return start, stream.tell()

    def send(self, seq, text):
        return self.rec.accept(*unpack_frame(slot(seq, *self.log_line(text)), 0, 10_000_000))

    def begin(self, seq=1, continued=0):
        _, end = self.log_line(f"IVOBS1|start|{seq}|continued={continued}\n" + frame(seq+1))
        self.rec.idle(end)

    def test_end_to_end_skip_unselected_present_and_end(self):
        self.begin()
        self.assertEqual(self.rec.rate(), 30)
        self.log_line(frame(3))
        self.assertTrue(self.send(10, frame(4)))
        self.assertTrue(self.send(13, frame(5)))
        path = self.rec.folder
        self.time = 1.1
        self.rec.update({"drops": 1})
        self.assertEqual(self.rec.rate(), 0)
        self.assertFalse(self.send(15, "IVOBS1|end|6\r\n"))
        self.assertIsNone(self.rec.folder)
        summary = json.loads((path / "summary.json").read_text("utf-8"))
        self.assertEqual(summary["status"], "game_end")
        self.assertEqual(summary["trace_truncated"], 2)
        self.assertFalse(summary["training_eligible"])
        self.assertEqual(verify(path)["frames"], 2)
        entries = list(read_block(next(path.glob("*.ivc"))))
        self.assertEqual([record[0]["frame_id"] for record in entries], [4, 5])
        meta, pixels, trace = entries[0]
        self.assertEqual((pixels, trace), (PIXELS, TRACE))
        self.assertEqual(meta["observation"]["game_frame"], 2)
        self.assertEqual(meta["timestamp_ns"], 100_000_000)
        self.assertEqual(meta["raw_crc32"], zlib.crc32(PIXELS))

    def test_reject_ambiguous_stale_multiplayer_partial_and_duplicate(self):
        self.begin()
        self.assertFalse(self.send(11, frame(3) + frame(4)))
        self.assertFalse(self.send(12, frame(5, single=0)))
        self.assertFalse(self.send(13, frame(6)[:-2]))
        self.assertFalse(self.send(14, "\r\n"))
        self.assertTrue(self.send(15, frame(7)))
        self.assertFalse(self.send(16, frame(7)))
        self.assertFalse(self.rec.accept(*unpack_frame(slot(17, 0, 1), 0, 1)))
        self.assertEqual(self.rec.stats["frames"], 1)

    def test_truncation_resets_segment_but_stale_packets_do_not(self):
        self.begin()
        self.assertTrue(self.send(3, frame(3)))
        old = self.rec.folder
        self.assertFalse(self.rec.accept(*unpack_frame(slot(4, 0, 1), 0, 100)))
        self.assertEqual(self.rec.folder, old)
        self.log.write_bytes(b"IVOBS1|start|1|continued=0\n")
        self.rec.idle(self.log.stat().st_size)
        self.assertNotEqual(self.rec.folder, old)
        self.assertTrue(self.send(5, frame(2)))
        self.rec.finish("game_exit")
        self.assertEqual(verify(old)["frames"], 1)
        self.assertEqual(verify(self.root)["frames"], 2)

    def test_truncation_without_new_start_suspends_association(self):
        self.begin()
        self.log.write_bytes(b"")
        self.assertFalse(self.send(3, frame(3)))
        self.assertIsNone(self.rec.folder)
        self.begin(4)
        self.assertTrue(self.send(6, frame(6)))

    def test_cross_run_interval_processes_boundaries_without_saving_pixels(self):
        self.begin()
        old = self.rec.folder
        events = frame(3) + "IVOBS1|end|4\nIVOBS1|start|5|continued=0\n" + frame(6)
        self.assertFalse(self.send(3, events))
        self.assertNotEqual(self.rec.folder, old)
        self.assertFalse(self.send(4, "IVOBS1|start|7|continued=0\n" + frame(8)))
        self.assertTrue(self.send(5, frame(9)))
        self.rec.finish("game_exit")
        self.assertEqual(verify(self.root)["frames"], 1)

    def test_malformed_trace_is_not_persisted(self):
        self.begin()
        meta, pixels, _ = unpack_frame(slot(3, *self.log_line(frame(3))), 0, 100)
        with self.assertRaises(ValueError):
            self.rec.accept(meta, pixels, struct.pack("<4sIIII", b"IVT1", 0, 20, 1, 1))
        self.rec.finish("error")
        self.assertEqual(verify(self.root)["frames"], 0)

    def test_write_error_distinguishes_partial_from_sealed_frames(self):
        self.begin()
        self.send(3, frame(3))
        folder = self.rec.folder
        with patch("isaacvision.capture.archive.Archive._write_all", side_effect=OSError("full")):
            with self.assertRaises(OSError):
                self.send(4, frame(4))
        self.rec.finish("error")
        summary = json.loads((folder / "summary.json").read_bytes())
        self.assertEqual(summary["frames"], 1)
        self.assertEqual(summary["sealed_frames"], verify(folder)["frames"])
        self.assertEqual(summary["partial_blocks"], 1)

    def test_failed_seal_reports_unpublished_frames_and_propagates_error(self):
        self.begin()
        self.assertTrue(self.send(3, frame(3)))
        folder = self.rec.folder
        with patch("isaacvision.capture.archive.os.fsync", side_effect=OSError("flush failed")):
            with self.assertRaisesRegex(OSError, "flush failed"):
                self.rec.finish("game_exit")
        self.assertIsNone(self.rec.folder)
        summary = json.loads((folder / "summary.json").read_bytes())
        self.assertEqual(summary["status"], "error")
        self.assertEqual(summary["frames"], 1)
        self.assertEqual(summary["sealed_frames"], 0)
        self.assertEqual(summary["partial_blocks"], 1)
        self.assertEqual(verify(folder)["partial_blocks"], 1)

    def test_continuation_charges_old_blocks_and_incomplete_files(self):
        self.begin()
        self.send(3, frame(3))
        path = self.rec.folder
        self.rec.finish("game_exit")
        (path / "lost.ivc.part").write_bytes(b"x" * 150_000)
        self.begin(4, 1)
        resumed = self.rec.folder
        self.assertEqual(resumed.parent, path.parent)
        self.assertNotEqual(resumed, path)
        self.assertGreater(self.rec.stats["run_budget_used"], 150_000)
        self.begin(7, 0)
        self.assertNotEqual(resumed.parent, self.rec.folder.parent)

    def test_quota_is_charged_between_updates_and_closes_previous_frames(self):
        # Reserve + closing allowance + room for a small record but not a
        # second large chunk of log growth before the next disk observation.
        self.free.free = 30 * 1024**3 + 1_000_000_000 + 200_000
        self.begin()
        self.assertTrue(self.send(10, frame(3)))
        path = self.rec.folder
        self.log_line("x" * 100_000 + "\n")
        self.assertFalse(self.send(11, frame(4)))
        self.assertEqual(verify(path)["frames"], 1)
        self.assertEqual(self.rec.rate(), 0)
        self.assertFalse(self.send(12, frame(5)))
        self.assertIsNone(self.rec.folder)

    def test_continued_run_at_quota_stays_stopped(self):
        (self.root / "last_run.json").write_text(json.dumps({
            "run_id": "a"*32, "seconds": 2200, "charged": 19_000_000_000,
        }))
        self.begin(1, 1)
        self.assertIsNone(self.rec.folder)
        self.assertEqual(self.rec.rate(), 0)
        self.begin(3)
        self.assertEqual(self.rec.rate(), 30)

    def test_low_free_space_prevents_new_segments(self):
        self.free.free = 30 * 1024**3
        self.begin()
        self.assertFalse(list((self.root / "runs").iterdir()))
        self.assertIsNone(self.rec.folder)

    @patch("isaacvision.capture.video.Encoder")
    def test_prepared_encoder_forces_new_keyframe_across_runs(self, encoder):
        rec = Recorder(self.root, self.log, "hevc", {})
        self.addCleanup(rec.observer.close)
        self.addCleanup(rec.finish, "cleanup")
        encoder.return_value.width, encoder.return_value.height = 16, 9
        encoder.return_value.encode.return_value = b"test packet"
        rec.prepare(16, 9)
        rec.prepare(16, 9)
        self.assertFalse(list((self.root / "runs").iterdir()))
        for seq in (1, 3):
            rec.idle(self.log_line(f"IVOBS1|start|{seq}|continued=0\n")[1])
            packet = unpack_frame(slot(seq, *self.log_line(frame(seq+1))), 0, 100)
            self.assertTrue(rec.accept(*packet))
            rec.finish("game_end")
        self.assertEqual(len(list(self.root.rglob("*.ivc"))), 2)
        encoder.assert_called_once_with(16, 9)
        self.assertEqual(encoder.return_value.restart.call_count, 2)
        rec.idle(self.log_line("IVOBS1|start|5|continued=0\n")[1])
        meta, _, trace = unpack_frame(slot(6, *self.log_line(frame(6))), 0, 100)
        meta.update(width=4, height=2)
        self.assertTrue(rec.accept(meta, bytes(4 * 2 * 4), trace))
        encoder.assert_called_with(4, 2)

    def test_bad_or_truncated_wire_payload_never_enters_storage(self):
        data = slot(7, 1, 2)
        for bad in (data[:-1], b"\1" + data[1:], slot(7, 2, 1), slot(0, 0, 1)):
            with self.assertRaises(ValueError):
                unpack_frame(bad, 0, 10)

    @patch("isaacvision.capture.worker.Tray")
    def test_console_pause_drops_queued_packet_and_resumes_in_same_run(self, tray):
        self.begin()
        bridge = Mock()
        online = dict(status=1, width=16, height=9, foreground=True, log_end=self.rec.observer.cursor)
        before, blocked, after = [unpack_frame(slot(i, *self.log_line(frame(i))), 0, 10_000_000)
                                  for i in (3, 4, 5)]
        opened = dict(online, status=8, log_end=blocked[0]["log_end"])
        resumed = dict(online, log_end=opened["log_end"])
        bridge.alive.side_effect = [True] * 6 + [False]
        bridge.stats.side_effect = [online, online, opened, opened, resumed, resumed]
        bridge.take.side_effect = [None, before, blocked, None, None, after, None]
        with patch("isaacvision.capture.worker.time.monotonic", return_value=100):
            run_worker(bridge, self.rec)
        self.assertEqual([c.args[0] for c in bridge.request.call_args_list], [30, 0, 30])
        self.assertEqual([c.args[0] for c in bridge.display.call_args_list][2:4], [14, 14])
        message = tray.return_value.update.call_args_list[1].args[0]
        self.assertIn("控制台", message)
        self.assertIn("暂停", message)
        self.assertEqual([m["frame_id"] for m, _, _ in read_block(next(self.root.rglob("*.ivc")))], [3, 5])

    @patch("isaacvision.capture.worker.Tray")
    def test_unreadable_console_and_manual_pause_survive_close(self, tray):
        self.begin()
        bridge = Mock()
        online = dict(status=1, width=16, height=9, foreground=True, log_end=self.rec.observer.cursor)
        bridge.stats.side_effect = [dict(online, status=9), dict(online, status=8), online]
        bridge.take.return_value = None

        def iterations():
            yield True
            yield True
            tray.call_args.args[1](True)
            yield True
            yield False

        bridge.alive.side_effect = iterations()
        run_worker(bridge, self.rec)
        self.assertEqual([c.args[0] for c in bridge.display.call_args_list][:3], [15, 14, hud.PAUSE])
        self.assertTrue(all(c.args == (0,) for c in bridge.request.call_args_list))
        self.assertFalse(list(self.root.rglob("*.ivc")))

    def test_badge_counts_only_accepted_frames_and_forgets_pauses_and_runs(self):
        meter = hud.Meter()
        native = dict(status=1, foreground=True)

        def sample(now, accepted=False):
            return meter.update(self.rec, native, False, now, accepted)

        self.assertEqual(sample(0), hud.WAIT)
        self.begin()
        self.assertEqual(sample(0), hud.WAIT)
        self.assertEqual(sample(1.1), hud.STALLED)
        for i in range(31):
            word = sample(2 + i/30, True)
        self.assertEqual(word, hud.RECORD | (30 << 8))
        self.assertEqual(sample(4.1), hud.STALLED)
        self.assertEqual(meter.update(self.rec, native, True, 5, False), hud.PAUSE)
        self.assertEqual(sample(6), hud.WAIT)
        for i in range(16):
            word = sample(7 + i/15, True)
        self.assertEqual(word, hud.SLOW | (15 << 8))
        self.assertEqual(sample(8.1), word)
        self.rec.finish("game_end")
        self.assertEqual(sample(8.2), hud.WAIT)
        self.begin(5)
        self.assertEqual(sample(9, True), hud.RECORD)
        native.update(status=3)
        self.assertEqual(sample(10), hud.ERROR)
        native.update(status=1, overlay_pending=["Steam"])
        self.assertEqual(sample(11), hud.REVIEW)
        native.update(overlay_pending=[])
        self.rec.reason = "本局达到容量上限"
        self.assertEqual(sample(12), hud.STORAGE)

    @patch("isaacvision.capture.worker.Tray")
    def test_console_close_does_not_authorize_an_overlay_or_resume_wrong_aspect(self, tray):
        self.begin()
        bridge = Mock()
        native = dict(width=16, height=9, foreground=True, log_end=self.rec.observer.cursor)
        bridge.alive.side_effect = [True, True, True, False]
        bridge.stats.side_effect = [
            dict(native, status=8),
            dict(native, status=7, width=16, height=10),
            dict(native, status=2, overlay_seen=1, overlay_approved=0, overlay_pending=["Steam"]),
        ]
        bridge.take.return_value = None
        with patch.object(consent, "show_assistant"):
            run_worker(bridge, self.rec)
        self.assertEqual([c.args[0] for c in bridge.display.call_args_list][:3],
                         [hud.CONSOLE, hud.ASPECT, hud.REVIEW])
        bridge.approve_overlays.assert_not_called()
        self.assertTrue(all(c.args == (0,) for c in bridge.request.call_args_list))

    @patch("isaacvision.capture.worker.Tray")
    def test_click_racing_a_new_module_does_not_authorize_changed_set(self, tray):
        self.begin()
        bridge = Mock()
        prompt_file = self.root / "status.json"
        bridge.take.return_value = None
        bridge.stats.side_effect = [
            dict(status=2, foreground=True, log_end=self.rec.observer.cursor,
                 overlay_seen=mask, overlay_approved=0, overlay_pending=overlay_names(mask))
            for mask in (1, 9)
        ]

        def iterations():
            yield True
            first = consent.current(self.root, consent.read_status(self.root))
            self.assertTrue(consent.confirm(self.root, first))
            yield True
            second = consent.current(self.root, consent.read_status(self.root))
            self.assertEqual(second[1], 9)
            self.assertFalse(consent.confirm(self.root, first))
            yield False

        bridge.alive.side_effect = iterations()
        run_worker(bridge, self.rec)
        bridge.approve_overlays.assert_not_called()
        self.assertNotIn("overlay_token", json.loads(prompt_file.read_text("utf-8")))
        self.assertFalse(list(self.root.rglob("*.ivc")))

    @patch("isaacvision.capture.worker.Tray")
    def test_locked_status_files_do_not_interrupt_frames_or_final_checkpoints(self, tray):
        self.begin()
        first = unpack_frame(slot(1, *self.log_line(frame(3))), 0, 100)
        second = unpack_frame(slot(2, *self.log_line(frame(4))), 0, 100)
        bridge = Mock()
        bridge.stats.return_value = dict(status=1, width=16, height=9, foreground=True, log_end=first[0]["log_begin"])
        bridge.take.side_effect = [None, first, second, None]
        bridge.alive.side_effect = [True, True, True, False]
        paths = self.root / "status.json", self.root / "status.fallback.json"
        for path in paths:
            path.write_bytes(b'{"status":"old"}')
        with paths[0].open("rb"), paths[1].open("rb"):
            run_worker(bridge, self.rec)
        self.assertEqual(verify(self.root)["frames"], 2)
        self.assertEqual(self.rec.stats["status"], "game_exit")
        self.assertEqual(json.loads(next(self.root.rglob("summary.json")).read_text("utf-8"))["frames"], 2)
        self.assertEqual(json.loads((self.root / "last_run.json").read_text("utf-8"))["run_id"],
                         self.rec.stats["run_id"])
        self.assertEqual(consent.read_status(self.root)["status"], "old")
        self.assertFalse(list(self.root.rglob("*.tmp")))

    @patch("isaacvision.capture.worker.Tray")
    def test_failed_final_display_still_releases_resources_and_seals_data(self, tray):
        self.begin()
        self.assertTrue(self.send(3, frame(3)))
        bridge = Mock()
        bridge.alive.return_value = False
        bridge.display.side_effect = OSError("display unavailable")
        with self.assertRaisesRegex(OSError, "display unavailable"):
            run_worker(bridge, self.rec)
        bridge.close.assert_called_once()
        tray.return_value.close.assert_called_once()
        self.assertEqual(verify(self.root)["frames"], 1)
        self.log.unlink()

    @patch("isaacvision.capture.worker.Tray")
    def test_worker_stops_on_lost_tray_and_drops_inactive_frames(self, tray):
        bridge = Mock()
        self.begin()
        packet = unpack_frame(slot(1, *self.log_line(frame(3))), 0, 100)
        native = dict(status=1, width=16, height=9, foreground=True, log_end=packet[0]["log_begin"])
        bridge.stats.side_effect = [native, dict(native, foreground=False), native, native]
        bridge.take.side_effect = [None, packet, packet, packet, None]
        bridge.alive.side_effect = [True, True, True, True, False]
        run_worker(bridge, self.rec)
        self.assertEqual([call.args[0] for call in bridge.request.call_args_list][:3], [30, 0, 30])
        self.assertEqual(verify(self.root)["frames"], 1)
        bridge.close.assert_called_once()
        tray.return_value.close.assert_called_once()
        with patch("isaacvision.capture.worker.os.startfile") as startfile:
            tray.call_args.args[0]()
            startfile.assert_called_once_with(self.rec.root)
        tray.return_value.is_running = False
        no_reader = Mock()
        run_worker(no_reader, self.rec)
        no_reader.request.assert_not_called()
        no_reader.close.assert_called_once()

    @patch("isaacvision.capture.worker.Tray")
    def test_disabled_observer_warning_keeps_overlay_gate_and_names_both_problems(self, tray):
        game = self.root / "synthetic"
        mod = game / "mods/isaacvision_observer"
        mod.mkdir(parents=True)
        marker = mod / "disable.it"
        marker.touch()
        (mod / "main.lua").write_text("-- fixture", "utf-8")
        _, end = self.log_line("[INFO] - CURRENT ROOM INDEX 84 41346144\n")
        bridge = Mock()
        bridge.stats.return_value = dict(status=2, foreground=True, log_end=end,
                                         overlay_seen=1, overlay_approved=0, overlay_pending=["Steam"])
        bridge.take.return_value = None

        def iterations():
            yield True
            status = consent.read_status(self.root)
            self.assertEqual(consent.current(self.root, status)[1], 1)
            self.assertIn("已禁用", status["mod_warning"])
            self.assertIn("Steam", status["status"])
            yield False

        bridge.alive.side_effect = iterations()
        run_worker(bridge, self.rec, game=game)
        self.assertEqual(bridge.display.call_args_list[0].args, (hud.MOD_DISABLED,))
        bridge.request.assert_called_once_with(0)
        bridge.approve_overlays.assert_not_called()
        self.assertTrue(marker.is_file())
        self.assertFalse(list((self.root / "runs").iterdir()))
        self.assertIn("已禁用", consent.read_status(self.root)["detail"])

    @patch("isaacvision.capture.worker.Tray")
    def test_unconfirmed_module_keeps_zero_frames_and_names_the_cause(self, tray):
        self.begin()
        bridge = Mock()
        bridge.alive.side_effect = [True, True, False]
        bridge.stats.return_value = dict(status=2, foreground=True, log_end=self.rec.observer.cursor,
                                         overlay_seen=9, overlay_approved=0,
                                         overlay_pending=["Steam", "NVIDIA"])
        bridge.take.side_effect = [None, unpack_frame(slot(3, *self.log_line(frame(3))), 0, 100)]
        run_worker(bridge, self.rec)
        tray.return_value.set_overlay_prompt.assert_not_called()
        self.assertIn("Steam、NVIDIA", tray.return_value.update.call_args.args[0])
        self.assertEqual(bridge.display.call_args_list[0].args, (hud.REVIEW,))
        self.assertTrue(all(c.args == (0,) for c in bridge.request.call_args_list))
        bridge.approve_overlays.assert_not_called()
        self.assertFalse(list(self.root.rglob("*.ivc*")))
        status = json.loads((self.root / "status.json").read_text("utf-8"))
        self.assertIn("Steam、NVIDIA", status["detail"])
        self.assertEqual(status["last_segment"]["frames"], 0)

    @patch("isaacvision.capture.worker.Tray")
    def test_overlay_confirmation_allows_a_frame_and_new_component_suspends_again(self, tray):
        self.begin()
        bridge = Mock()
        approved = seen = 0
        cursor = self.rec.observer.cursor
        packet = unpack_frame(slot(3, *self.log_line(frame(3))), 0, 100)

        def stats():
            return dict(status=2 if seen & ~approved else 1, width=16, height=9, foreground=True, log_end=cursor,
                        overlay_seen=seen, overlay_approved=approved, overlay_modules=overlay_names(seen),
                        overlay_pending=overlay_names(seen & ~approved))

        def approve(mask):
            nonlocal approved
            approved |= mask

        def iterations():
            nonlocal seen
            seen = 1
            yield True
            status = consent.read_status(self.root)
            prompt = consent.current(self.root, status)
            self.assertEqual(prompt[1], 1)
            self.assertTrue(consent.confirm(self.root, prompt))
            yield True
            yield True
            seen = 5
            yield True
            self.assertEqual(consent.current(self.root, consent.read_status(self.root))[1], 4)
            self.assertFalse(consent.confirm(self.root, prompt))
            yield True
            yield False

        bridge.stats.side_effect = stats
        bridge.approve_overlays.side_effect = approve
        bridge.take.side_effect = [None, None, packet, None, None]
        bridge.alive.side_effect = iterations()
        run_worker(bridge, self.rec)
        bridge.approve_overlays.assert_called_once_with(1)
        tray.return_value.set_overlay_prompt.assert_not_called()
        self.assertEqual([c.args[0] for c in bridge.request.call_args_list], [0, 30, 0])
        self.assertEqual(verify(self.root)["frames"], 1)
        summary = json.loads(next(self.root.rglob("summary.json")).read_text("utf-8"))
        self.assertEqual(summary["native_session"]["overlay_pending"], ["RTSS"])
        self.assertEqual(summary["native_session"]["overlay_modules"], ["Steam", "RTSS"])

    @patch("isaacvision.capture.worker.Tray")
    def test_overlay_confirmation_does_not_release_manual_pause(self, tray):
        self.begin()
        bridge = Mock()
        waiting = dict(status=2, foreground=True, log_end=self.rec.observer.cursor,
                       overlay_seen=2, overlay_approved=0, overlay_pending=["Discord"])
        online = dict(waiting, status=1, width=16, height=9, overlay_approved=2, overlay_pending=[])
        bridge.stats.side_effect = [waiting, waiting, online]
        bridge.take.return_value = None

        def iterations():
            yield True
            tray.call_args.args[1](True)
            prompt = consent.current(self.root, consent.read_status(self.root))
            self.assertTrue(consent.confirm(self.root, prompt))
            yield True
            yield False

        bridge.alive.side_effect = iterations()
        run_worker(bridge, self.rec)
        bridge.approve_overlays.assert_called_once_with(2)
        self.assertTrue(all(c.args == (0,) for c in bridge.request.call_args_list))

    @patch("isaacvision.capture.worker.Tray")
    def test_exit_seals_frames_published_before_process_shutdown(self, tray):
        self.begin()
        bridge = Mock()
        bridge.alive.side_effect = [True, False]
        bridge.stats.return_value = dict(status=1, width=16, height=9, foreground=True, log_end=self.rec.observer.cursor,
                                         drops=3)
        frames = [unpack_frame(slot(i, *self.log_line(frame(i))), 0, 100) for i in (3, 4)]
        bridge.take.side_effect = [None, *frames, None]
        run_worker(bridge, self.rec)
        self.assertEqual(self.rec.stats["status"], "game_exit")
        self.assertEqual(self.rec.stats["native_session"]["drops"], 3)
        self.assertEqual(verify(self.root)["frames"], 2)
        bridge.wait.assert_called_once()

    @patch("isaacvision.capture.worker.Tray")
    def test_pausing_during_copy_prevents_commit_and_exit_drain(self, tray):
        self.begin()
        bridge = Mock()
        bridge.alive.side_effect = [True, True, False]
        bridge.stats.return_value = dict(status=1, width=16, height=9, foreground=True, log_end=self.rec.observer.cursor)
        packet = unpack_frame(slot(3, *self.log_line(frame(3))), 0, 100)

        def take():
            if not bridge.request.called:
                return None
            tray.call_args.args[1](True)
            return packet

        bridge.take.side_effect = take
        run_worker(bridge, self.rec)
        self.assertEqual(bridge.take.call_count, 2)
        self.assertEqual(bridge.request.call_args.args, (0,))
        self.assertEqual(self.rec.stats["frames"], 0)
        self.assertFalse(list(self.root.rglob("*.ivc*")))

    @unittest.skipUnless(os.name == "nt", "Windows installer")
    def test_worker_requires_matching_install_and_consent(self):
        from isaacvision.capture import setup
        bundle = self.root / "bundle"
        game = self.root / "synthetic"
        payload = bundle / "payload"
        (payload / "isaacvision_observer").mkdir(parents=True)
        (game / "mods/isaacvision_observer").mkdir(parents=True)
        exe = bundle / "IsaacVision.exe"
        exe.write_bytes(b"test")
        (game / "savedatapath.txt").write_text(f"Save Data Path: {self.root}\n", "utf-8")
        (self.root / "options.ini").write_text("HudOffset=1.0\nIgnoredOption=777\n", "utf-8")
        (game / "isaac-ng.exe").write_bytes(b"test target")
        (game / "opengl32.dll").write_bytes(b"test runtime")
        for src, dst in (("IsaacVision.addon32", "IsaacVision.addon32"),
                         ("isaacvision_observer/main.lua", "mods/isaacvision_observer/main.lua")):
            (payload / src).write_bytes(b"test component")
            (game / dst).write_bytes(b"test component")
        worker_record = self.root / "worker.txt"
        worker_record.write_text(str(exe), "utf-8")
        (self.root / "logpath.txt").write_text(str(self.log), "utf-8")
        config = dict(game_dir=str(game), bundle=str(bundle), log_path=str(self.log), codec="lossless")
        manifest = self.root / "install.json"
        data = bundle / "data"
        with (patch("sys.executable", str(exe)),
              patch("isaacvision.capture.discovery.GAME_SHA256", setup.sha256(game / "isaac-ng.exe")),
              patch.object(setup, "RESHADE_OPENGL_SHA256", setup.sha256(game / "opengl32.dll")),
              patch("isaacvision.capture.worker.Bridge") as bridge,
              patch("isaacvision.capture.worker.run_worker") as run):
            manifest.write_text(json.dumps(config), "utf-8")
            self.assertEqual(start(42, self.root), 1)
            bridge.assert_not_called()
            self.assertFalse(data.exists())
            self.assertFalse((self.root / "status.json").exists())
            config["single_player_consent"] = False
            manifest.write_text(json.dumps(config), "utf-8")
            self.assertEqual(start(42, self.root), 1)
            bridge.assert_not_called()
            self.assertFalse(data.exists())
            config["single_player_consent"] = True
            config["window_size"] = "1281x720"
            manifest.write_text(json.dumps(config), "utf-8")
            worker_record.write_text(str(bundle / "Other.exe"), "utf-8")
            self.assertEqual(start(42, self.root), 1)
            bridge.assert_not_called()
            self.assertFalse(data.exists())
            worker_record.write_text(str(exe), "utf-8")
            self.assertEqual(start(42, self.root), 0)
            run.assert_called_once()
            self.assertEqual(run.call_args.kwargs["window_size"], "1281x720")
            writer = run.call_args.args[1]
            self.addCleanup(writer.observer.close)
            self.addCleanup(writer.finish, "cleanup")
            writer.idle(self.log_line("IVOBS1|start|1|continued=0\n")[1])
            writer.finish("game_exit")
            summary = json.loads(next(data.rglob("summary.json")).read_bytes())
            self.assertEqual(summary["environment"]["capture_version"], CAPTURE_VERSION)
            self.assertEqual(summary["environment"]["settings"], {"HudOffset": 1.0})
            self.assertEqual(summary["environment"]["reshade_mode"], "unknown")
            bridge.assert_called_once_with(42, game / "isaac-ng.exe")
            self.assertFalse((self.root / "status.json").exists())
            run.reset_mock()
            (game / "IsaacVision.addon32").write_bytes(b"changed")
            self.assertEqual(start(42, self.root), 1)
            run.assert_not_called()
            status = json.loads((data / "status.json").read_text("utf-8"))
            self.assertEqual(status["status"], "error")
            self.assertEqual(status["type"], "ValueError")
            self.assertFalse((self.root / "status.json").exists())
            (self.root / "logpath.txt").write_text(str(self.root / "moved"), "utf-8")
            self.assertEqual(start(42, self.root), 1)
            run.assert_not_called()
            self.assertFalse((self.root / "status.json").exists())

    @unittest.skipUnless(os.name == "nt", "Windows installer")
    def test_end_to_end_capture_data_stays_beside_bundle_and_legacy_files_are_untouched(self):
        from isaacvision.capture import setup
        config_root = self.root / "config"
        bundle = self.root / "bundle"
        game = self.root / "synthetic"
        payload = bundle / "payload"
        (payload / "isaacvision_observer").mkdir(parents=True)
        (game / "mods/isaacvision_observer").mkdir(parents=True)
        exe = bundle / "IsaacVision.exe"
        exe.write_bytes(b"test")
        (game / "savedatapath.txt").write_text(f"Save Data Path: {self.root}\n", "utf-8")
        (self.root / "options.ini").write_text("HudOffset=1.0\nIgnoredOption=777\n", "utf-8")
        (game / "isaac-ng.exe").write_bytes(b"test target")
        (game / "opengl32.dll").write_bytes(b"test runtime")
        for src, dst in (("IsaacVision.addon32", "IsaacVision.addon32"),
                         ("isaacvision_observer/main.lua", "mods/isaacvision_observer/main.lua")):
            (payload / src).write_bytes(b"test component")
            (game / dst).write_bytes(b"test component")
        config_root.mkdir()
        (config_root / "worker.txt").write_text(str(exe), "utf-8")
        (config_root / "logpath.txt").write_text(str(self.log), "utf-8")
        config = dict(game_dir=str(game), bundle=str(bundle), log_path=str(self.log),
                      codec="lossless", single_player_consent=True)
        (config_root / "install.json").write_text(json.dumps(config), "utf-8")

        legacy = config_root / "runs" / ("a" * 32) / "20200101-000000-legacy"
        legacy.mkdir(parents=True)
        (legacy / "legacy.ivc").write_bytes(b"legacy block")
        (legacy / "summary.json").write_text('{"frames": 99}', "utf-8")
        (config_root / "status.json").write_text('{"status": "legacy"}', "utf-8")
        (config_root / "last_run.json").write_text(json.dumps({
            "run_id": "a" * 32, "seconds": 2200, "charged": 19_000_000_000,
        }), "utf-8")
        before = {path.relative_to(config_root): path.read_bytes()
                  for path in config_root.rglob("*") if path.is_file()}

        start_records = ("IVOBS1|start|1|continued=0\n" + frame(2)).encode("ascii")
        frame_record = frame(3).encode("ascii")
        self.log.write_bytes(start_records + frame_record)
        frame_begin = len(start_records)
        frame_end = frame_begin + len(frame_record)
        packet = unpack_frame(slot(10, frame_begin, frame_end), 0, 100)
        bridge = Mock()
        bridge.stats.return_value = dict(status=1, width=16, height=9, foreground=True,
                                         log_end=frame_begin, drops=0)
        bridge.alive.side_effect = [True, True, False]
        bridge.take.side_effect = [None, packet, None, None, None, None]

        with (patch("sys.executable", str(exe)),
              patch("isaacvision.capture.discovery.GAME_SHA256", setup.sha256(game / "isaac-ng.exe")),
              patch.object(setup, "RESHADE_OPENGL_SHA256", setup.sha256(game / "opengl32.dll")),
              patch("isaacvision.capture.worker.Bridge", return_value=bridge) as bridge_cls,
              patch("isaacvision.capture.worker.Tray") as tray):
            tray.return_value.is_running = True
            self.assertEqual(start(42, config_root), 0)
            bridge_cls.assert_called_once_with(42, game / "isaac-ng.exe")
            data = bundle / "data"
            status = json.loads((data / "status.json").read_text("utf-8"))
            self.assertEqual(status["status"], "game_exit")
            self.assertEqual(status["last_segment"]["frames"], 1)
            last = json.loads((data / "last_run.json").read_text("utf-8"))
            self.assertNotEqual(last["run_id"], "a" * 32)
            self.assertEqual(len(list((data / "runs").rglob("*.ivc"))), 1)
            self.assertEqual(verify(data)["frames"], 1)
            self.assertEqual(verify(data)["errors"], [])
            self.assertEqual({path.relative_to(config_root): path.read_bytes()
                              for path in config_root.rglob("*") if path.is_file()}, before)

            (game / "IsaacVision.addon32").write_bytes(b"changed")
            self.assertEqual(start(42, config_root), 1)
            failed = json.loads((data / "status.json").read_text("utf-8"))
            self.assertEqual(failed["status"], "error")
            self.assertEqual(failed["type"], "ValueError")
            self.assertEqual({path.relative_to(config_root): path.read_bytes()
                              for path in config_root.rglob("*") if path.is_file()}, before)
            self.assertEqual(verify(data)["frames"], 1)

    @unittest.skipUnless(os.name == "nt" and sys.maxsize > 2**32, "Windows x64 IPC")
    def test_legacy_mapping_without_console_detection_is_rejected(self):
        name = rf"Local\IsaacVision.Test.v3.{os.getpid()}"
        with mmap.mmap(-1, HEADER, tagname=name) as legacy:
            struct.pack_into("<8sII", legacy, 0, b"IVCAP03\0", COUNT, STRIDE)
            with self.assertRaisesRegex(RuntimeError, "更新采集插件"):
                Bridge(os.getpid(), Path(sys._base_executable))
            self.assertEqual(legacy[20], 0)

    @unittest.skipUnless(os.name == "nt" and sys.maxsize > 2**32, "Windows x64 IPC")
    def test_live_windows_mapping_orders_by_published_sequence(self):
        name = rf"Local\IsaacVision.Test.v4.{os.getpid()}"
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.CreateEventW.argtypes = (ctypes.c_void_p, wt.BOOL, wt.BOOL, wt.LPCWSTR)
        k.CreateEventW.restype = wt.HANDLE
        k.CloseHandle.argtypes = (wt.HANDLE,)
        event = k.CreateEventW(None, False, True, rf"Local\IsaacVision.Ready.v4.{os.getpid()}")
        self.assertTrue(event)
        self.addCleanup(k.CloseHandle, event)
        with mmap.mmap(-1, SIZE, tagname=name) as buf:
            with self.assertRaises(ValueError):
                Bridge(os.getpid(), Path(sys._base_executable))
            self.assertEqual(buf[20], 0)
            struct.pack_into("<8sII", buf, 0, b"IVCAP04\0", COUNT, STRIDE)
            struct.pack_into("<I", buf, 108, 0xFFFFFF12)
            struct.pack_into("<IIIQQqIII", buf, 28, 5, 1, 1, 12, 10_000_000, 174, 100, 101, 2)
            struct.pack_into("<Q", buf, 80, 10)
            for index, seq in enumerate((11, 10, 7)):
                pos = HEADER + index * STRIDE
                data = slot(seq, 10, 12)
                buf[pos:pos+len(data)] = data
            # On Windows venv python.exe is a launcher for the base binary.
            bridge = Bridge(os.getpid(), Path(sys._base_executable))
            try:
                bridge.wait()
                self.assertTrue(bridge.alive())
                self.assertEqual(bridge.game_window(), 0xFFFFFF12)
                bridge.request(30)
                self.assertEqual(bridge.stats()["failed_swaps"], 2)
                self.assertEqual(bridge.stats()["log_end"], 174)
                struct.pack_into("<II", buf, 96, 15, 0)
                self.assertEqual(bridge.stats()["overlay_pending"], ["Steam", "Discord", "RTSS", "NVIDIA"])
                bridge.approve_overlays(9)
                before = buf[:104], buf[108:HEADER + 128]
                bridge.display(hud.RECORD | (30 << 8))
                self.assertEqual(struct.unpack_from("<I", buf, 104)[0], 7681)
                self.assertEqual((buf[:104], buf[108:HEADER + 128]), before)
                self.assertNotIn("display", bridge.stats())
                self.assertEqual(struct.unpack_from("<II", buf, 96), (15, 9))
                self.assertEqual(bridge.stats()["overlay_pending"], ["Discord", "RTSS"])
                with self.assertRaises(ValueError):
                    bridge.approve_overlays(16)
                bridge.approve_overlays(6)
                self.assertEqual(bridge.stats()["overlay_pending"], [])
                self.assertEqual(buf[16], 30)
                self.assertEqual(bridge.take()[0]["present_seq"], 7)
                self.assertEqual(bridge.take()[0]["present_seq"], 10)
                self.assertIsNone(bridge.take())
                struct.pack_into("<Q", buf, 80, 11)
                self.assertEqual(bridge.take()[0]["present_seq"], 11)
                self.assertEqual(buf[HEADER], 0)
            finally:
                bridge.close()
            self.assertEqual(buf[20], 1)
