"""Coordinator tests with real local publication and mocked game, replay and storage."""

import errno
import shutil
import tempfile
import threading
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from isaacvision.controlled.capture import runner
from isaacvision.controlled.io import canonical, decode, digest
from isaacvision.controlled.planning.recipe import LOCKS


class _RunnerFixture(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(ExitStack())
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.recipe, self.output = self.root / "recipe", self.root / "output"
        self.game, self.scratch = self.root / "game", self.root / "scratch"
        for path in (self.recipe, self.game, self.scratch):
            path.mkdir()
        for name in (*LOCKS, "episodes.jsonl", "checksums.json"):
            (self.recipe / name).write_bytes(b"recipe")
        self.run = self.output / "test"
        self.plan_id = "a" * 64
        self.environment = {"config": {"egl_layer_sha256": "b" * 64}}
        self.temporary_limit = 20_000_000_000
        self.set_rows(2)
        self.disk = stack.enter_context(patch.object(runner.shutil, "disk_usage",
                                                   return_value=SimpleNamespace(free=100_000_000_000)))
        stack.enter_context(patch.object(runner, "load_plan", side_effect=lambda _: (
            self.plan_id, self.environment, {"staging_bytes": self.temporary_limit}, self.rows)))
        stack.enter_context(patch.object(runner, "environment", return_value=self.environment))
        self.build = stack.enter_context(patch.object(runner, "build_layer", return_value="b" * 64))
        self.game_context = stack.enter_context(patch.object(runner, "Game"))
        self.grab = stack.enter_context(patch.object(runner, "grab",
                                                   side_effect=lambda _, __, row: (row["episode_id"],)))
        stack.enter_context(patch.object(runner, "preview", side_effect=lambda pixels: pixels.encode()))
        self.write = stack.enter_context(patch.object(runner, "write_segment", side_effect=self.write_segment))
        self.load = stack.enter_context(patch.object(runner, "load_segment", side_effect=self.load_segment))

    def set_rows(self, count):
        self.rows = [{"episode_id": f"{n:064x}", "number": n, "tags": ["测试"],
                      "step_id": "t0-r2", "split": "test"} for n in range(count)]

    def write_segment(self, folder, plan_id, env, row, session, worker, capture, game, *, max_bytes,
                      diagnostic=None):
        key = row["episode_id"]
        folder.mkdir()
        result = {"episode_id": key, "number": row["number"], "step_id": row["step_id"],
                  "split": row["split"], "frame_uid": f"c:{plan_id}:{key}:{row['step_id']}",
                  "pixels_sha256": digest(key.encode()), "scene_sha256": "c" * 64,
                  "worker": worker, "captured_at": 1.0, "session_id": session,
                  "bind_token": digest((session + key).encode()),
                  "timestamp_ns": row["number"], "present_seq": row["number"],
                  "source_sha256": "d" * 64, "bytes": 0}
        data = canonical(result)
        (folder / "summary").write_bytes(data)
        return result | {"bytes": len(data)}

    def load_segment(self, folder, plan_id, row, env, *, replay_game=None, diagnostic=None):
        data = (folder / "summary").read_bytes()
        result = decode(data)
        if canonical(result) != data or result["episode_id"] != row["episode_id"]:
            raise ValueError("changed segment")
        return result | {"bytes": len(data)}, row["episode_id"], None

    def collect(self, **options):
        kwargs = {"port": None, "scratch": self.scratch}
        return runner.collect(self.recipe, self.output, self.run.name, self.game, self.root / "wine",
                              **(kwargs | options))

    def write_failure(self, key, attempt):
        error = {"episode_id": key, "attempt": attempt, "worker": 1,
                 "type": "ValueError", "message": "failed"}
        (self.run / "errors" / f"{key}-{attempt}.json").write_bytes(canonical(error))


class _RunnerTests(_RunnerFixture):
    def test_changed_compiled_layer_stops_before_the_first_worker_and_can_resume(self):
        self.build.return_value = "c" * 64
        with self.assertRaisesRegex(ValueError, "capture layer"):
            self.collect()
        self.grab.assert_not_called()
        self.game_context.assert_not_called()
        self.assertFalse((self.run / "seal.json").exists())
        self.assertEqual(decode((self.run / "status.json").read_bytes())["state"], "failed")
        self.assertEqual(list(self.scratch.iterdir()), [])
        self.build.return_value = "b" * 64
        self.assertEqual(self.collect(resume=True)["state"], "completed")

    def test_workspace_must_be_released_before_sealing_and_resume(self):
        from isaacvision.controlled.capture import workspace

        with (patch.object(workspace, "_assert_idle", side_effect=RuntimeError("in use")),
              self.assertRaisesRegex(RuntimeError, "in use")):
            self.collect()
        self.assertFalse((self.run / "seal.json").exists())
        self.assertTrue((self.run / "workspace.json").is_file())
        self.assertEqual(decode((self.run / "status.json").read_bytes())["state"], "failed")
        self.assertEqual(self.collect(resume=True)["state"], "completed")
        self.assertFalse((self.run / "workspace.json").exists())
        self.assertEqual(list(self.scratch.iterdir()), [])
        self.assertEqual(self.grab.call_count, len(self.rows))

    def test_resume_rejects_incomplete_or_out_of_order_failure_records(self):
        self.assertEqual(self.collect(max_new=1)["captured"], 1)
        self.build.reset_mock()
        key = self.rows[1]["episode_id"]
        self.write_failure(key, 2)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.collect(resume=True)
        (self.run / "errors" / f"{key}-2.json").unlink()
        self.write_failure(key, 1)
        self.write_failure(key, 3)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.collect(resume=True)
        self.build.assert_not_called()

    def test_hard_crash_temporary_error_file_is_ignored_on_resume(self):
        self.assertEqual(self.collect(max_new=1)["captured"], 1)
        crash_temp = self.run / "errors" / ".writing-crashed"
        crash_temp.write_bytes(b"{partial")
        self.assertEqual(self.collect(resume=True)["state"], "completed")
        self.assertEqual(crash_temp.read_bytes(), b"{partial")

    def test_resume_rejects_captured_episode_with_three_failures(self):
        self.assertEqual(self.collect(max_new=1)["captured"], 1)
        key = self.rows[0]["episode_id"]
        for attempt in (1, 2, 3):
            self.write_failure(key, attempt)
        with self.assertRaisesRegex(ValueError, "both captured and exhausted"):
            self.collect(resume=True)

    def test_concurrent_reservation_waits_for_inflight_to_release(self):
        self.assertEqual(self.collect(workers=8, budget_bytes=100_000_000)["state"], "completed")
        self.assertEqual(self.grab.call_count, 2)

    def test_large_selection_needs_reserved_space_before_game_start(self):
        self.set_rows(60_000)
        result = self.collect(budget_bytes=103_000_000, max_new=1)
        self.assertEqual(result["state"], "blocked")
        self.game_context.assert_not_called()

    def test_recipe_bytes_are_included_in_the_archive_budget(self):
        with (self.recipe / "catalog.lock.json").open("r+b") as stream:
            stream.truncate(40_000_000)
        self.assertEqual(self.collect(budget_bytes=100_000_000)["state"], "blocked")
        self.game_context.assert_not_called()

    def test_same_device_must_fit_staging_and_live_workspace(self):
        self.disk.return_value.free = 2_200_000_000
        result = self.collect()
        self.assertEqual(result["state"], "blocked")
        self.game_context.assert_not_called()

    def test_staging_limit_is_enforced_independently_of_disk_free(self):
        self.temporary_limit = runner._WORKER_TEMPORARY
        self.assertEqual(self.collect()["state"], "blocked")
        self.build.assert_not_called()
        self.game_context.assert_not_called()

    def test_temporary_budget_reserves_the_complete_scan_before_start(self):
        # A 60-update event also records both renders of -1 and 0.
        self.temporary_limit = 2_000_000_000 + 124 * (854 * 480 * 4 + (1 << 20) + 92)
        self.temporary_limit += runner._SHARED_TEMPORARY + runner._TASK_BYTES - 1
        self.assertEqual(self.collect()["state"], "blocked")
        self.game_context.assert_not_called()

    def test_allocated_workspace_only_needs_room_for_its_remaining_growth(self):
        def allocate(*args, **kwargs):
            # File size alone is not proof of already allocated bytes: no sparse credit.
            (args[2] / "wine").write_bytes(b"x" * (2 << 20))
            self.disk.return_value.free = (runner._WORKER_TEMPORARY + runner._SHARED_TEMPORARY
                                           + runner._TASK_BYTES - (1 << 20))
            return self.game_context.return_value

        self.game_context.side_effect = allocate
        result = self.collect()
        self.assertEqual(result["state"], "completed")
        measured = result["temporary"]
        self.assertGreater(measured["sampled_peak_bytes"], 2 << 20)
        self.assertEqual(measured["sampled_bytes"], 0)
        self.assertGreater(measured["reserved_peak_bytes"], runner._WORKER_TEMPORARY)
        self.assertTrue(measured["history_complete"])
        self.assertEqual(measured, decode((self.run / "status.json").read_bytes())["temporary"])

    def test_reclaimed_files_cannot_also_reduce_pending_writes(self):
        self.assertEqual(self.collect(max_new=1)["state"], "interrupted")
        for same, staged in ((True, False), (True, True), (False, False), (False, True)):
            with self.subTest(same_disk=same, staged=staged):
                config = decode((self.run / "run.json").read_bytes())
                c = runner._Coordinator(self.run, self.plan_id, self.environment, config,
                                        self.rows, 1, self.scratch, self.game, self.root / "wine",
                                        1, None, 0, self.temporary_limit, resume=True, diagnostics={})
                c.same_disk = same
                f = (c.staging if staged else c.work) / "live"
                f.write_bytes(b"x" * 65536)
                needed = (c.selection_bytes + runner._SELECTION_ROW + runner._MAX_SEAL
                          + runner._MAX_STATUS + runner._TASK_BYTES)
                # Simulate the other worker freeing its file after sampling.
                # The filesystem now has one byte less than the true need.
                def free(path, c=c, f=f, same=same, staged=staged, needed=needed):
                    f.unlink(missing_ok=True)
                    if same:
                        return SimpleNamespace(free=needed + c.workspace_bytes - 1)
                    if path == c.run:
                        return SimpleNamespace(free=needed - int(staged))
                    return SimpleNamespace(free=c.workspace_bytes - int(not staged))

                self.disk.side_effect = free
                self.assertFalse(c._fits(1))
                self.disk.side_effect = None

    def test_storage_block_cancels_peer_without_spending_its_attempt(self):
        started, blocked = threading.Event(), threading.Event()
        block = runner._Coordinator._block

        def grab(_, __, row):
            if row["number"] == 0:
                self.assertTrue(started.wait(10))
                raise OSError(errno.ENOSPC, "disk full")
            return (row["episode_id"],)

        def staged_write(*args, **kwargs):
            result = self.write_segment(*args, **kwargs)
            started.set()
            self.assertTrue(blocked.wait(10))
            return result

        def stop(c, message):
            block(c, message)
            blocked.set()

        self.grab.side_effect = grab
        self.write.side_effect = staged_write
        with patch.object(runner._Coordinator, "_block", stop):
            result = self.collect(workers=2)
        self.assertEqual((result["state"], result["captured"], result["failed"]), ("blocked", 0, 1))
        self.assertEqual(list((self.run / "staging").iterdir()), [])
        error, = (self.run / "errors").iterdir()
        self.assertEqual(decode(error.read_bytes())["episode_id"], self.rows[0]["episode_id"])
        self.grab.side_effect = lambda _, __, row: (row["episode_id"],)
        self.write.side_effect = self.write_segment
        resumed = self.collect(resume=True)
        self.assertEqual((resumed["state"], resumed["captured"], resumed["failed"]), ("completed", 2, 1))

    def test_temporary_sample_before_cleanup_and_history_on_resume(self):
        def broken(folder, *args, **kwargs):
            folder.mkdir()
            (folder / "failed").write_bytes(b"x" * 150_000)
            raise ValueError("failed staged evidence")

        self.write.side_effect = broken
        first = self.collect(max_new=1)
        self.assertGreaterEqual(first["temporary"]["sampled_peak_bytes"], 150_000)
        self.assertEqual(first["temporary"]["sampled_bytes"], 0)
        self.write.side_effect = self.write_segment
        resumed = self.collect(resume=True)
        self.assertTrue(resumed["temporary"]["history_complete"])
        self.assertEqual(resumed["temporary"]["sampled_peak_bytes"], first["temporary"]["sampled_peak_bytes"])

    def test_stale_or_partial_temporary_history_never_becomes_a_full_run_measurement(self):
        self.collect(max_new=1)
        path = self.run / "status.json"
        status = decode(path.read_bytes())
        status["temporary"] = {"sampled_peak_bytes": True}
        path.write_bytes(canonical(status))
        with self.assertRaisesRegex(ValueError, "temporary"):
            self.collect(resume=True)
        del status["temporary"]
        path.write_bytes(canonical(status))
        resumed = self.collect(resume=True)
        self.assertFalse(resumed["temporary"]["history_complete"])
        self.assertGreater(resumed["temporary"]["sampled_peak_bytes"], 0)

    def test_eight_workers_publish_out_of_order_with_isolated_paths(self):
        self.set_rows(8)
        ready = threading.Barrier(8)
        later_committed = threading.Event()
        sync_dir = runner.sync_dir

        def staged_write(*args, **kwargs):
            result = self.write_segment(*args, **kwargs)
            ready.wait(timeout=10)
            if result["number"] == 0 and not later_committed.wait(10):
                self.fail("no later segment published")
            return result

        def sync(path):
            sync_dir(path)
            if path == self.run / "segments" and (path / self.rows[-1]["episode_id"]).exists():
                later_committed.set()

        self.write.side_effect = staged_write
        with patch.object(runner, "sync_dir", side_effect=sync):
            self.assertEqual(self.collect(workers=8)["state"], "completed")
        work = [call.args[2] for call in self.game_context.call_args_list]
        gl = [call.kwargs["extra_env"]["IV_GL_DIR"] for call in self.game_context.call_args_list]
        self.assertEqual(len(set(work)), 8)
        self.assertEqual(len(set(gl)), 8)
        self.assertTrue(all(path.is_relative_to(self.scratch) and not path.exists() for path in work))
        selection = (self.run / "selection.lock.jsonl").read_bytes().splitlines()
        self.assertEqual([decode(line)["number"] for line in selection], list(range(8)))

    def test_crashed_attempt_counts_after_resume(self):
        self.set_rows(1)
        self.grab.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.collect()
        self.grab.reset_mock(side_effect=True)
        self.grab.side_effect = ValueError("wrong scene")
        result = self.collect(resume=True)
        self.assertEqual(result["state"], "failed")
        self.assertEqual(self.grab.call_count, 2)
        self.assertEqual(sorted(decode(p.read_bytes())["attempt"] for p in (self.run / "errors").iterdir()),
                         [1, 2, 3])
        self.assertFalse(list((self.run / "staging").iterdir()))

    def test_legacy_unowned_staging_is_preserved_on_resume(self):
        self.collect(max_new=1)
        leftover = self.run / "staging" / "unrecognized-history"
        leftover.mkdir()
        marker = leftover / "evidence"
        marker.write_text("keep")
        self.assertEqual(self.collect(resume=True)["state"], "completed")
        self.assertEqual(marker.read_text(), "keep")

    def test_recovery_of_committed_rename_does_not_retry_scene(self):
        self.set_rows(1)
        sync_dir = runner.sync_dir

        def lose_sync(path):
            if path == self.run / "segments":
                raise OSError(errno.EIO, "failed after rename")
            sync_dir(path)

        with patch.object(runner, "sync_dir", side_effect=lose_sync), \
                self.assertRaisesRegex(OSError, "failed after rename"):
            self.collect()
        self.assertTrue((self.run / "segments" / self.rows[0]["episode_id"]).exists())
        self.assertFalse((self.run / "seal.json").exists())
        self.grab.assert_called_once()
        self.assertEqual(self.collect(resume=True)["state"], "completed")
        self.grab.assert_called_once()
        self.assertFalse(list((self.run / "errors").iterdir()))

    def test_full_disk_preserves_attempt_if_failure_record_cannot_be_written(self):
        self.set_rows(1)
        atomic = runner.atomic
        self.grab.side_effect = OSError(errno.ENOSPC, "capture disk exhausted")

        def deny_error(path, data, **kwargs):
            if path.parent == self.run / "errors":
                raise OSError(errno.ENOSPC, "error disk exhausted")
            return atomic(path, data, **kwargs)

        with patch.object(runner, "atomic", side_effect=deny_error):
            self.assertEqual(self.collect()["state"], "blocked")
        self.assertEqual(len(list((self.run / "staging").iterdir())), 1)
        self.grab.side_effect = lambda _, __, row: (row["episode_id"],)
        self.assertEqual(self.collect(resume=True)["state"], "completed")
        self.assertEqual(self.grab.call_count, 2)
        error, = (self.run / "errors").iterdir()
        self.assertEqual(decode(error.read_bytes())["attempt"], 1)

    def test_exhausted_episode_does_not_consume_resume_limit(self):
        bad, good = self.rows

        def reject_first(_, __, row):
            if row == bad:
                raise ValueError("wrong scene")
            return (row["episode_id"],)

        self.grab.side_effect = reject_first
        self.assertEqual(self.collect(max_new=1)["captured"], 0)
        result = self.collect(resume=True, max_new=1)
        self.assertEqual((result["state"], result["captured"]), ("failed", 1))
        self.assertTrue((self.run / "segments" / good["episode_id"]).exists())
        self.assertFalse((self.run / "seal.json").exists())

    def test_incorrect_staged_size_cannot_be_published(self):
        self.set_rows(1)

        def write_with_wrong_size(*args, **kwargs):
            result = self.write_segment(*args, **kwargs)
            return result | {"bytes": result["bytes"] - 1}

        self.write.side_effect = write_with_wrong_size
        result = self.collect()
        self.assertEqual((result["state"], result["captured"], result["failed"]), ("failed", 0, 3))
        self.assertEqual(self.game_context.call_count, 3)
        self.assertFalse(list((self.run / "segments").iterdir()))

    def test_seal_cannot_mask_a_missing_segment(self):
        self.assertEqual(self.collect()["state"], "completed")
        shutil.rmtree(self.run / "segments" / self.rows[0]["episode_id"])
        with self.assertRaisesRegex(ValueError, "seal"):
            runner.verify_run(self.run, self.recipe)

    def test_selection_and_seal_checksums_and_source_are_verified(self):
        self.assertEqual(self.collect()["state"], "completed")
        selection = self.run / "selection.lock.jsonl"
        data = selection.read_bytes()
        seal = self.run / "seal.json"
        original = seal.read_bytes()
        seal.write_bytes(canonical(decode(original) | {"selection_sha256": "0" * 64}))
        with self.assertRaisesRegex(ValueError, "changed selection"):
            runner.verify_run(self.run, self.recipe)
        seal.write_bytes(original)
        selection.write_bytes(data + b"\n")
        with self.assertRaisesRegex(ValueError, "changed selection"):
            runner.verify_run(self.run, self.recipe)
        selection.write_bytes(data)
        summary = self.run / "segments" / self.rows[0]["episode_id"] / "summary"
        summary.write_bytes(summary.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "changed segment"):
            runner.verify_run(self.run, self.recipe)

    def test_staging_symlink_is_not_followed_on_resume(self):
        self.collect(max_new=1)
        checkpoint = self.run / "staging" / f"attempt-{self.rows[-1]['episode_id']}-1-1"
        marker = self.scratch / "marker"
        marker.write_bytes(b"outside")
        checkpoint.symlink_to(self.scratch, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "unexpected file type"):
            self.collect(resume=True)
        self.assertEqual(marker.read_bytes(), b"outside")

    def test_nas_mount_check_uses_resolved_destination(self):
        self.output.symlink_to("/mnt/nas/controlled-runner-test/does-not-exist", target_is_directory=True)
        with patch.object(runner.os.path, "ismount", return_value=False), \
                self.assertRaisesRegex(OSError, "NAS is not mounted"):
            self.collect()
        self.build.assert_not_called()

    def test_workspace_overrun_is_detected_before_capture(self):
        def oversized_workspace(*args, **kwargs):
            with (args[2] / "large-prefix").open("wb") as stream:
                stream.truncate(runner._WORKER_TEMPORARY + 1)
            return self.game_context.return_value

        self.game_context.side_effect = oversized_workspace
        self.assertEqual(self.collect()["state"], "blocked")
        self.grab.assert_not_called()

    def test_resume_finalizes_without_replacing_published_selection(self):
        atomic = runner.atomic

        def lose_seal(path, data, **kwargs):
            if path.name == "seal.json":
                raise OSError(errno.EIO, "interrupted before seal")
            return atomic(path, data, **kwargs)

        with patch.object(runner, "atomic", side_effect=lose_seal), \
                self.assertRaisesRegex(OSError, "interrupted before seal"):
            self.collect()
        selection = self.run / "selection.lock.jsonl"
        before = selection.stat()
        self.grab.reset_mock()
        self.assertEqual(self.collect(resume=True)["state"], "completed")
        self.grab.assert_not_called()
        self.assertEqual(selection.stat().st_ino, before.st_ino)
        self.assertEqual(runner.verify_run(self.run, self.recipe)["verified"], 2)

    def test_cannot_use_workspace_or_recipe_inside_run(self):
        self.collect(max_new=1)
        nested = self.run / "nested"
        nested.mkdir()
        self.build.reset_mock()
        with self.assertRaisesRegex(ValueError, "scratch"):
            self.collect(resume=True, scratch=nested)
        with self.assertRaisesRegex(ValueError, "recipe"):
            runner.collect(nested, self.output, self.run.name, self.game, self.root / "wine",
                           port=None, scratch=self.scratch, resume=True)
        self.build.assert_not_called()

    def test_resumed_success_and_legacy_seal_are_verified(self):
        self.assertEqual(self.collect(max_new=1)["state"], "interrupted")
        self.assertEqual(runner.verify_run(self.run, self.recipe)["missing"], 1)
        meta = self.run / "run.json"
        legacy = decode(meta.read_bytes()) | {"format": "iv-run/1"}
        meta.write_bytes(canonical(legacy))
        self.assertEqual(self.collect(resume=True)["state"], "completed")
        self.assertEqual(decode(meta.read_bytes()), legacy | {"format": "iv-run/2"})
        selection = (self.run / "selection.lock.jsonl").read_bytes()
        old = {"plan_id": self.plan_id, "count": 2, "state": "pending", "selection_sha256": digest(selection)}
        seal = self.run / "seal.json"
        self.assertEqual(decode(seal.read_bytes()), old | {"failure_count": 0, "failures_sha256": digest(b"")})
        self.assertEqual(runner.verify_run(self.run, self.recipe)["verified"], 2)
        seal.write_bytes(canonical(old))
        with self.assertRaisesRegex(ValueError, "failure records"):
            runner.verify_run(self.run, self.recipe)
        meta.write_bytes(canonical(legacy))
        self.assertEqual(runner.verify_run(self.run, self.recipe), {
            "plan_id": self.plan_id, "verified": 2, "missing": 0, "double_replayed_now": 0,
            "training_eligible": False})
        self.write_failure(self.rows[0]["episode_id"], 2)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            runner.verify_run(self.run, self.recipe)

    def test_window_verification_binds_scout_scene_and_reports_rgb_differences(self):
        for row in self.rows:
            row["reference"] = {"scene_sha256": "c" * 64, "rgb_sha256": digest(b"visible")}
        self.assertEqual(self.collect(max_new=1)["state"], "interrupted")
        self.rows[0]["reference"]["scene_sha256"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "window scene"):
            runner.verify_run(self.run, self.recipe)
        with self.assertRaisesRegex(ValueError, "window scene"):
            self.collect(resume=True)
        self.rows[0]["reference"]["scene_sha256"] = "c" * 64
        self.assertEqual(self.collect(resume=True)["state"], "completed")

        def iv480(pixels, width, height):
            self.assertEqual((width, height), (854, 480))
            return b"visible" if pixels == self.rows[0]["episode_id"] else b"different"

        with patch.object(runner, "iv480", side_effect=iv480):
            status = runner.verify_run(self.run, self.recipe)
        self.assertFalse(status["training_eligible"])
        self.assertEqual(status["verified"], 2)
        self.assertEqual(status["window_rgb_differences"], [1])
