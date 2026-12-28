"""Read-only room-exposure reports for locked runs, including failed progress."""

from __future__ import annotations

import fcntl
import io
import json
import os
import shutil
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from isaacvision.controlled import __main__ as cli
from isaacvision.controlled.capture import runner
from isaacvision.controlled.io import canonical, decode, digest
from isaacvision.controlled.planning import recipe
from tests.controlled.planning.test_room_exposure import _episode, _row


class _RoomReportTests(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(ExitStack())
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.recipe = self.root / "recipe"
        self.run = self.root / "run"
        self.reports = self.root / "reports"
        for folder in (self.recipe, self.run, self.reports):
            folder.mkdir(mode=0o700)
        for name in ("segments", "errors", "staging", "previews"):
            (self.run / name).mkdir(mode=0o700)
        self.room_rows = [
            _row("a.stb", index, selected=True)
            for index in range(3)
        ]
        self.episodes = []
        for number, row in enumerate(self.room_rows):
            episode = _episode(f"e{number}", row)
            episode["number"] = number
            episode["step_id"] = f"s{number}-t0-r0"
            self.episodes.append(episode)
        (self.recipe / "catalog.lock.json").write_bytes(canonical({"rooms": self.room_rows}))
        self.checks = {name: "a" * 64 for name in (*recipe.LOCKS, "episodes.jsonl")}
        self.checks["catalog.lock.json"] = digest((self.recipe / "catalog.lock.json").read_bytes())
        (self.recipe / "checksums.json").write_bytes(canonical(self.checks))
        self.plan_id = recipe._plan_id(self.checks)
        (self.run / "run.json").write_bytes(canonical({
            "format": "iv-run/1", "plan_id": self.plan_id, "started_at": 1.0,
            "budget_bytes": 1000,
        }))
        stack.enter_context(patch.object(runner, "load_plan", side_effect=lambda _: (
            self.plan_id, {}, {"profile": "custom"}, self.episodes)))
        stack.enter_context(patch.object(runner, "load_segment", side_effect=self.load_segment))

    def load_segment(self, folder, plan_id, row, env, *, replay_game=None, diagnostic=None):
        data = (folder / "summary").read_bytes()
        result = decode(data)
        if canonical(result) != data or result["episode_id"] != row["episode_id"]:
            raise ValueError("changed segment")
        return result | {"bytes": len(data)}, row["episode_id"], None

    def write_segment(self, index, *, session="session"):
        episode = self.episodes[index]
        key = episode["episode_id"]
        number = episode["number"]
        folder = self.run / "segments" / key
        folder.mkdir(mode=0o700)
        result = {
            "episode_id": key, "number": number, "step_id": episode["step_id"],
            "split": episode["split"], "frame_uid": f"c:{self.plan_id}:{key}:{episode['step_id']}",
            "pixels_sha256": digest(key.encode()), "scene_sha256": "c" * 64,
            "worker": 1, "captured_at": 1.0 + number, "session_id": session,
            "bind_token": digest((session + key).encode()),
            "timestamp_ns": number + 1, "present_seq": number + 1,
            "source_sha256": "d" * 64,
        }
        data = canonical(result)
        (folder / "summary").write_bytes(data)
        return result | {"bytes": len(data)}

    def write_failure(self, index, attempt):
        key = self.episodes[index]["episode_id"]
        error = {"episode_id": key, "attempt": attempt, "worker": 1,
                 "type": "ValueError", "message": "failed"}
        (self.run / "errors" / f"{key}-{attempt}.json").write_bytes(canonical(error))

    def seal(self):
        rows = [self.load_segment(
            self.run / "segments" / episode["episode_id"], self.plan_id, episode, {}
        )[0] for episode in self.episodes]
        selection = runner.selection_bytes(rows)
        (self.run / "selection.lock.jsonl").write_bytes(selection)
        (self.run / "seal.json").write_bytes(canonical(
            runner._seal(self.plan_id, selection, len(rows))))

    def snapshot(self, *roots):
        return [
            (root.name, path.relative_to(root).as_posix(), path.lstat().st_mode,
             path.lstat().st_size, path.lstat().st_mtime_ns,
             path.read_bytes() if path.is_file() and not path.is_symlink() else None)
            for root in roots for path in sorted(root.rglob("*"))
        ]

    def test_incomplete_failed_report_is_published_and_cli_prints_summary_only(self):
        self.write_segment(0)
        for attempt in (1, 2, 3):
            self.write_failure(1, attempt)
        # status.json is deliberately invalid and misleading; reports must ignore it.
        (self.run / "status.json").write_bytes(b'{"state":"completed","captured":3}\n')
        before = self.snapshot(self.recipe, self.run)
        report = self.reports / "report.json"
        summary = runner.room_report(self.recipe, self.run, report)
        self.assertEqual(self.snapshot(self.recipe, self.run), before)
        published = decode(report.read_bytes())
        self.assertEqual(set(published), {"plan_id", "summary", "rows"})
        self.assertEqual(published["plan_id"], self.plan_id)
        self.assertEqual(published["summary"], summary)
        self.assertEqual(len(published["rows"]), 3)
        self.assertEqual(summary["episodes"]["captured"], 1)
        self.assertEqual(summary["episodes"]["exhausted"], 1)
        self.assertEqual(summary["successful_positions"], 1)
        self.assertEqual(summary["exhausted_positions"], 1)
        self.assertEqual(summary["pending_positions"], 1)
        statuses = {(row["file"], row["index"]): row["status"] for row in published["rows"]}
        self.assertEqual(statuses, {
            ("a.stb", 0): "verified", ("a.stb", 1): "exhausted", ("a.stb", 2): "pending",
        })

        second = self.reports / "cli-report.json"
        out = io.StringIO()
        with redirect_stdout(out):
            code = cli.main(["room-report", str(self.recipe), str(self.run),
                             "--report", str(second)])
        self.assertEqual(code, 0)
        printed = json.loads(out.getvalue())
        self.assertEqual(printed, summary)
        self.assertNotIn("rows", printed)
        self.assertEqual(second.read_bytes(), report.read_bytes())
        self.assertEqual(self.snapshot(self.recipe, self.run), before)

    def test_sealed_run_is_supported_without_reading_status(self):
        for index in range(3):
            self.write_segment(index)
        self.seal()
        report = self.reports / "sealed.json"
        summary = runner.room_report(self.recipe, self.run, report)
        self.assertEqual(summary["episodes"]["captured"], 3)
        self.assertEqual(summary["episodes"]["exhausted"], 0)
        self.assertEqual(summary["successful_positions"], 3)
        self.assertEqual(summary["pending_positions"], 0)
        self.assertEqual(summary["by_status"]["verified"], 3)
        self.assertEqual(decode(report.read_bytes())["plan_id"], self.plan_id)

    def test_only_three_confirmed_failures_are_exhausted_and_crash_state_is_preserved(self):
        self.write_segment(0)
        self.write_failure(1, 1)
        self.write_failure(1, 2)
        crash_temp = self.run / "errors" / ".writing-interrupted"
        crash_temp.write_bytes(b"{incomplete")
        checkpoint = self.run / "staging" / f"attempt-{self.episodes[1]['episode_id']}-3-1"
        checkpoint.mkdir(mode=0o700)
        marker = checkpoint / "segment"
        marker.write_bytes(b"staged")
        (self.run / "status.json").write_bytes(canonical({"state": "failed", "failed": 3}))
        before = self.snapshot(self.recipe, self.run)
        report = self.reports / "pending.json"
        summary = runner.room_report(self.recipe, self.run, report)
        self.assertEqual(self.snapshot(self.recipe, self.run), before)
        self.assertEqual((summary["exhausted_positions"], summary["pending_positions"]), (0, 2))
        statuses = {row["index"]: row["status"] for row in decode(report.read_bytes())["rows"]}
        self.assertEqual(statuses, {0: "verified", 1: "pending", 2: "pending"})
        self.assertEqual(marker.read_bytes(), b"staged")

        self.write_failure(1, 3)
        summary = runner.room_report(self.recipe, self.run, self.reports / "exhausted.json")
        self.assertEqual((summary["exhausted_positions"], summary["pending_positions"]), (1, 1))
        self.assertEqual(marker.read_bytes(), b"staged")
        self.assertEqual(crash_temp.read_bytes(), b"{incomplete")

    def test_invalid_failure_records_and_captured_conflict_are_rejected(self):
        self.write_segment(0)
        report = self.reports / "rejected.json"
        self.write_failure(1, 2)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            runner.room_report(self.recipe, self.run, report)
        (self.run / "errors" / f"{self.episodes[1]['episode_id']}-2.json").unlink()
        self.write_failure(1, 1)
        self.write_failure(1, 3)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            runner.room_report(self.recipe, self.run, report)
        (self.run / "errors" / f"{self.episodes[1]['episode_id']}-3.json").unlink()
        self.write_failure(1, 2)
        for attempt in (1, 2, 3):
            self.write_failure(0, attempt)
        with self.assertRaisesRegex(ValueError, "both captured and exhausted"):
            runner.room_report(self.recipe, self.run, report)
        self.assertFalse(report.exists())

    def test_catalog_is_still_bound_to_plan_after_slow_segment_verification(self):
        report = self.reports / "rejected.json"
        changed = canonical({"rooms": self.room_rows, "replacement": True})
        (self.recipe / "catalog.lock.json").write_bytes(changed)
        for replace_checks in (False, True):
            if replace_checks:
                self.checks["catalog.lock.json"] = digest(changed)
                (self.recipe / "checksums.json").write_bytes(canonical(self.checks))
            with self.subTest(replace_checks=replace_checks), self.assertRaisesRegex(ValueError, "catalog"):
                runner.room_report(self.recipe, self.run, report)
            self.assertFalse(report.exists())

    def test_missing_failure_details_cannot_exhaust_a_position(self):
        key = self.episodes[0]["episode_id"]
        report = self.reports / "rejected.json"
        for attempt in (1, 2, 3):
            (self.run / "errors" / f"{key}-{attempt}.json").write_bytes(
                canonical({"episode_id": key, "attempt": attempt}))
        with self.assertRaisesRegex(ValueError, "failure record"):
            runner.room_report(self.recipe, self.run, report)
        self.assertFalse(report.exists())

    def test_captured_episode_with_two_failures_is_not_exhausted(self):
        self.write_segment(0)
        self.write_failure(0, 1)
        self.write_failure(0, 2)
        summary = runner.room_report(self.recipe, self.run, self.reports / "retried.json")
        self.assertEqual(summary["episodes"]["captured"], 1)
        self.assertEqual(summary["episodes"]["exhausted"], 0)
        self.assertEqual(summary["successful_positions"], 1)
        self.assertEqual(summary["exhausted_positions"], 0)

    def test_report_path_must_be_new_and_outside_recipe_and_run(self):
        self.write_segment(0)
        existing = self.reports / "existing.json"
        existing.write_bytes(b"keep")
        with self.assertRaisesRegex(ValueError, "new report path"):
            runner.room_report(self.recipe, self.run, existing)
        self.assertEqual(existing.read_bytes(), b"keep")
        with self.assertRaisesRegex(ValueError, "new report path"):
            runner.room_report(self.recipe, self.run, self.recipe / "report.json")
        with self.assertRaisesRegex(ValueError, "new report path"):
            runner.room_report(self.recipe, self.run, self.run / "report.json")
        dangling = self.reports / "dangling.json"
        dangling.symlink_to(self.reports / "missing.json")
        with self.assertRaisesRegex(ValueError, "new report path"):
            runner.room_report(self.recipe, self.run, dangling)
        self.assertFalse((self.recipe / "report.json").exists())
        self.assertFalse((self.run / "report.json").exists())

    def test_report_uses_exclusive_lock_and_directory_validation(self):
        self.write_segment(0)
        fd = os.open(self.run, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError):
                runner.room_report(self.recipe, self.run, self.reports / "locked.json")
        finally:
            os.close(fd)
        summary = runner.room_report(self.recipe, self.run, self.reports / "unlocked.json")
        self.assertEqual(summary["successful_positions"], 1)

        os.chmod(self.run, 0o777)
        try:
            with self.assertRaisesRegex(ValueError, "owned directory"):
                runner.room_report(self.recipe, self.run, self.reports / "shared.json")
        finally:
            os.chmod(self.run, 0o700)
        outside = self.root / "outside-errors"
        outside.mkdir(mode=0o700)
        shutil.rmtree(self.run / "errors")
        (self.run / "errors").symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "owned directory"):
            runner.room_report(self.recipe, self.run, self.reports / "symlink.json")
