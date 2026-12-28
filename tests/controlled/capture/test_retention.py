"""Aggregate retention across batches, interrupted runs and diagnostic reports."""

import errno
import os
from contextlib import contextmanager
from threading import Barrier
from unittest.mock import patch

from isaacvision.controlled.capture import retention, runner
from isaacvision.controlled.io import decode
from isaacvision.dataset import capacity
from tests.controlled.capture.test_runner import _RunnerFixture


class _RetentionTests(_RunnerFixture):
    def other(self, *, complete):
        self.run = self.output / "other"
        self.collect(max_new=None if complete else 1)
        self.run = self.output / "test"
        self.grab.reset_mock()

    def test_unsealed_prefix_and_full_next_plan_are_charged_before_creation(self):
        self.other(complete=False)
        # A stale progress file must not hide an already committed frame.
        (self.output / "other/status.json").unlink()
        with (patch.object(capacity, "MAX_PARENT_FRAMES", 2),
              self.assertRaisesRegex(ValueError, "retention.*frames")):
            self.collect(max_new=1)
        self.assertFalse(self.run.exists())
        self.grab.assert_not_called()

    def test_sealed_sibling_counts_and_resume_does_not_count_own_prefix_twice(self):
        self.other(complete=True)
        with patch.object(capacity, "MAX_PARENT_FRAMES", 4):
            self.assertEqual(self.collect(max_new=1)["state"], "interrupted")
            with (patch.object(capacity, "MAX_PARENT_FRAMES", 3),
                  self.assertRaisesRegex(ValueError, "retention.*frames")):
                self.collect(resume=True)
            self.assertEqual(len(list((self.run / "segments").iterdir())), 1)
            self.assertEqual(self.collect(resume=True)["state"], "completed")
        self.assertEqual(self.grab.call_count, 2)

    def test_logical_bytes_include_unsealed_frames_and_sibling_reports(self):
        self.other(complete=False)
        # Leave exactly enough for a task if the other run is forgotten.
        other = runner._bytes(self.output)
        budget = 100_000_000
        report = self.output / "old-audit.json.zst"
        with report.open("xb") as f:
            f.truncate(15_000_000)
        reserved = runner._TASK_BYTES + runner._MAX_STATUS + runner._MAX_SEAL + 2 * runner._SELECTION_ROW
        limit = reserved + report.stat().st_size + other - 1
        with patch.object(capacity, "MAX_SEALED_BYTES", limit):
            self.assertEqual(self.collect(budget_bytes=budget)["state"], "blocked")
            self.grab.assert_not_called()
            self.assertEqual(decode((self.run / "run.json").read_bytes())["budget_bytes"], budget)
            report.unlink()
            self.assertEqual(self.collect(budget_bytes=budget, resume=True)["state"], "completed")

    def test_no_room_for_metadata_creates_no_run(self):
        self.output.mkdir()
        report = self.output / "archived.json"
        report.write_bytes(b"x")
        with (patch.object(capacity, "MAX_SEALED_BYTES", 1),
              self.assertRaises(OSError) as caught):
            self.collect()
        self.assertEqual(caught.exception.errno, errno.ENOSPC)
        self.assertEqual(list(self.output.iterdir()), [report])
        self.grab.assert_not_called()

    def test_unsafe_sibling_cannot_hide_retention_or_redirect_a_scan(self):
        self.other(complete=True)
        (self.output / "other" / "outside").symlink_to(self.scratch)
        with self.assertRaisesRegex(ValueError, "retention"):
            self.collect()
        self.grab.assert_not_called()
        self.assertFalse(self.run.exists())

    def test_snapshot_counts_a_run_named_segments_and_atomic_alias_only_once(self):
        self.run = self.output / "segments"
        self.collect()
        folder = self.run / "segments" / self.rows[0]["episode_id"] / "evidence"
        folder.mkdir()
        (folder / "trace").write_bytes(b"x" * 130_000)
        stale = self.run / "staging" / "old"
        stale.write_bytes(b"unfinished")
        report = self.output / "report"
        report.write_bytes(b"result")
        size = runner._bytes(self.output)
        os.link(report, self.output / ".writing-stale")
        self.assertEqual(retention.retained_usage(self.output),
                         {"retained_frames": 2, "retained_bytes": size})
        (self.run / "segments").rename(self.run / "unexpected")
        with self.assertRaisesRegex(ValueError, "no segments"):
            retention.retained_usage(self.output)

    def test_sibling_segments_can_overlap_without_charging_a_shared_inode_twice(self):
        self.collect()
        segments = self.run / "segments"
        names = [row["episode_id"] for row in self.rows]
        shared = segments / names[0] / "shared"
        shared.write_bytes(b"one copy")
        expected = runner._bytes(self.output)
        os.link(shared, segments / names[1] / "alias")
        barrier = Barrier(2, timeout=5)
        original = retention.owned_directory

        @contextmanager
        def opened(parent, name):
            with original(parent, name) as child:
                if name in names:
                    barrier.wait()
                yield child

        with patch.object(retention, "owned_directory", opened):
            self.assertEqual(retention.retained_usage(self.output),
                             {"retained_frames": 2, "retained_bytes": expected})

    def test_bad_segment_stops_scan_and_releases_the_lock_and_all_workers(self):
        self.collect()
        segments = self.run / "segments"
        bad = segments / self.rows[0]["episode_id"] / "link"
        bad.symlink_to(self.scratch)
        with self.assertRaisesRegex(ValueError, "retention"):
            retention.retained_usage(self.output)
        bad.unlink()
        self.assertEqual(retention.retained_usage(self.output),
                         {"retained_frames": 2, "retained_bytes": runner._bytes(self.output)})

    def test_report_size_limit_and_lock_apply_to_nested_output_only(self):
        self.collect()
        folder = self.output / "reports"
        folder.mkdir()
        report = folder / "report"
        with retention.exclusive(self.output):
            with self.assertRaises(BlockingIOError):
                retention.write_report(self.run, report, b"ok")
            retention.write_report(self.run, self.root / "outside.json", b"external")
        with patch.object(capacity, "MAX_SEALED_BYTES", runner._bytes(self.output) + 2):
            with self.assertRaisesRegex(OSError, "retention space"):
                retention.write_report(self.run, report, b"too large")
            self.assertEqual(list(folder.iterdir()), [])
            retention.write_report(self.run, report, b"ok")
            with self.assertRaisesRegex(OSError, "retention space"):
                retention.write_report(self.run, folder / "other", b"!")
        self.assertEqual(report.read_bytes(), b"ok")

    def test_managed_report_cannot_create_a_file_in_another_capture(self):
        self.other(complete=True)
        self.collect()
        for name in ("other/attack.json", "other/errors/new.json", "other/segments/extra"):
            path = self.output / name
            with self.subTest(path=name), self.assertRaisesRegex(ValueError, "inside a capture"):
                retention.write_report(self.run, path, b"report")
            self.assertFalse(path.exists())

    def test_external_reports_require_an_owned_parent_and_lock_the_source_run(self):
        self.collect()
        report = self.root / "report"
        with retention.exclusive(self.run), self.assertRaises(BlockingIOError):
            retention.write_report(self.run, report, b"external")
        self.assertFalse(report.exists())
        link = self.root / "alias"
        link.symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(ValueError):
            retention.write_report(self.run, link / "report", b"external")
        self.assertFalse(report.exists())
