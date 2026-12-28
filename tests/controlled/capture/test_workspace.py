"""Tests for recoverable private controlled-collection workspaces."""

from __future__ import annotations

import errno
import os
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import isaacvision.controlled.capture.workspace as ws
from isaacvision.controlled.capture.workspace import workspace
from isaacvision.controlled.io import canonical, decode

_ROOT = Path(__file__).resolve().parents[3]
_RUN_CODE = r"""
import os
import signal
import sys
from pathlib import Path

import isaacvision.controlled.capture.workspace as mod

scratch, run, plan, mode = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
if mode == "ready":
    with mod.workspace(Path(scratch), Path(run), plan) as work:
        (work / "evidence").write_text("left by killed run", encoding="ascii")
        os.kill(os.getpid(), signal.SIGKILL)
elif mode == "pending-before-mkdir":
    original = mod.atomic
    count = 0

    def crash(path, data, **kwargs):
        global count
        if Path(path).name == mod.RECORD_NAME:
            count += 1
            if count == 1:
                result = original(path, data, **kwargs)
                os.kill(os.getpid(), signal.SIGKILL)
                return result
        return original(path, data, **kwargs)

    mod.atomic = crash
    with mod.workspace(Path(scratch), Path(run), plan):
        raise SystemExit("should not enter")
elif mode == "pending-workspace":
    original = mod.atomic
    count = 0

    def crash(path, data, **kwargs):
        global count
        if Path(path).name == mod.RECORD_NAME:
            count += 1
            if count == 2:
                os.kill(os.getpid(), signal.SIGKILL)
        return original(path, data, **kwargs)

    mod.atomic = crash
    with mod.workspace(Path(scratch), Path(run), plan):
        raise SystemExit("should not enter")
"""


class _WorkspaceTests(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(ExitStack())
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.root = root
        self.plan_id = "a" * 64
        self.scratch = root / "scratch"
        self.scratch.mkdir(mode=0o700)
        self.output = root / "output"
        self.output.mkdir(mode=0o700)
        self.run = self._make_run(self.output / "run", self.plan_id)
        self.env = os.environ | {
            "PYTHONPATH": str(_ROOT),
            "PYTHONDONTWRITEBYTECODE": "1",
        }

    def _make_run(self, run: Path, plan_id: str) -> Path:
        run.mkdir(mode=0o700, parents=True)
        (run / "run.json").write_bytes(canonical({
            "format": "iv-run/1", "plan_id": plan_id, "started_at": 1.0,
            "budget_bytes": 100_000_000,
        }))
        return run

    def _record_path(self) -> Path:
        return self.run / ws.RECORD_NAME

    def _record(self) -> dict:
        return decode(self._record_path().read_bytes())

    def _write_record(self, record: dict) -> None:
        self._record_path().write_bytes(canonical(record))

    def _assert_private_dir(self, path: Path) -> None:
        info = path.lstat()
        self.assertTrue(stat.S_ISDIR(info.st_mode))
        self.assertEqual(info.st_uid, os.getuid())
        self.assertEqual(info.st_mode & 0o077, 0)

    def _assert_empty(self, path: Path) -> None:
        self.assertEqual(list(path.iterdir()), [])

    def _assert_private_empty(self, path: Path) -> None:
        self._assert_private_dir(path)
        self._assert_empty(path)

    @staticmethod
    def _child_env() -> dict[str, str]:
        return {
            "PATH": os.environ.get("PATH", os.defpath),
            "PYTHONDONTWRITEBYTECODE": "1",
        }

    @staticmethod
    def _stop_child(child: subprocess.Popen | None) -> None:
        if child is None:
            return
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=10)

    def _crash(self, mode: str) -> None:
        result = subprocess.run(
            [sys.executable, "-c", _RUN_CODE, str(self.scratch), str(self.run),
             self.plan_id, mode],
            cwd=_ROOT, env=self.env, capture_output=True, text=True, timeout=30,
            check=False,
        )
        self.assertEqual(result.returncode, -signal.SIGKILL,
                         f"crash helper failed: {result.stdout}\n{result.stderr}")

    def _stale(self) -> tuple[Path, dict]:
        self._crash("ready")
        record = self._record()
        container = self.scratch / record["name"]
        self.assertTrue(container.is_dir())
        return container, record

    def test_normal_workspace_is_empty_private_isolated_and_cleaned_up(self):
        unrelated = self.scratch / "existing-user-dir"
        unrelated.mkdir(mode=0o700)
        keep = unrelated / "keep"
        keep.write_bytes(b"keep")
        with workspace(self.scratch, self.run, self.plan_id) as work:
            self.assertTrue(work.is_absolute())
            self._assert_private_empty(work)
            self.assertTrue(work.is_relative_to(self.scratch))
            self.assertNotEqual(work, self.scratch)
            container = work.parent
            self.assertEqual(container.parent, self.scratch)
            self._assert_private_dir(container)
            marker_file = container / ws.MARKER_NAME
            self.assertTrue(marker_file.is_file())
            self.assertFalse(marker_file.is_symlink())
            self.assertFalse(marker_file.is_relative_to(work))
            record = self._record()
            self.assertEqual(record["format"], ws.FORMAT)
            self.assertEqual(record["state"], "ready")
            self.assertEqual(record["plan_id"], self.plan_id)
            self.assertEqual(record["name"], container.name)
            self.assertEqual(record["marker"], marker_file.read_text("ascii"))
            self.assertEqual(len(record["marker"]), 64)
            self.assertNotIn(record["marker"], record["name"])
            scratch_info = self.scratch.lstat()
            self.assertEqual(record["scratch"], {
                "path": str(self.scratch), "device": scratch_info.st_dev,
                "inode": scratch_info.st_ino,
            })
            container_info = container.lstat()
            self.assertEqual(record["workdir"], {
                "device": container_info.st_dev, "inode": container_info.st_ino,
                "uid": os.getuid(),
            })
            self.assertEqual(self._record_path().read_bytes(), canonical(record))
        self.assertFalse(container.exists())
        self.assertFalse(self._record_path().exists())
        self.assertEqual(keep.read_bytes(), b"keep")
        self.assertEqual(sorted(path.name for path in self.scratch.iterdir()),
                         [unrelated.name])

    def test_scratch_may_be_the_output_root_but_not_inside_run(self):
        output = self.root / "same-root"
        output.mkdir(mode=0o700)
        run = self._make_run(output / "run", self.plan_id)
        with workspace(output, run, self.plan_id) as work:
            self.assertEqual(work.parent.parent, output)
            self.assertNotEqual(work.parent, run)
            self.assertTrue((run / "run.json").exists())
        self.assertTrue(run.is_dir())
        self.assertFalse(work.parent.exists())
        nested = run / "nested"
        nested.mkdir(mode=0o700)
        with self.assertRaisesRegex(ValueError, "scratch"), \
                workspace(nested, run, self.plan_id):
            self.fail("scratch inside run must be rejected")
        with self.assertRaisesRegex(ValueError, "scratch"), \
                workspace(run, run, self.plan_id):
            self.fail("scratch equal to run must be rejected")

    def test_invalid_scratch_run_and_plan_inputs_are_rejected(self):
        link = self.root / "scratch-link"
        link.symlink_to(self.scratch, target_is_directory=True)
        unresolved = Path(str(self.scratch) + "/../scratch")
        for label, scratch_arg in (
                ("symlink", link), ("relative", Path("relative-scratch")),
                ("unresolved", unresolved)):
            with self.subTest(case=label), self.assertRaises(ValueError), \
                    workspace(scratch_arg, self.run, self.plan_id):
                self.fail("invalid scratch must be rejected")
        with self.assertRaises(ValueError), \
                workspace(self.scratch, self.run, "b" * 64):
            self.fail("plan mismatch must be rejected")
        bad_run = self.root / "bad-run"
        bad_run.mkdir(mode=0o700)
        with self.assertRaises((ValueError, OSError)), \
                workspace(self.scratch, bad_run, self.plan_id):
            self.fail("missing run.json must be rejected")
        (bad_run / "run.json").write_bytes(canonical({
            "format": "iv-run/1", "plan_id": "c" * 64, "started_at": 1.0,
            "budget_bytes": 100_000_000,
        }))
        with self.assertRaises(ValueError), \
                workspace(self.scratch, bad_run, self.plan_id):
            self.fail("wrong run plan must be rejected")
        self._assert_empty(self.scratch)

    def test_two_runs_can_share_scratch_without_harvesting_each_other(self):
        other_plan = "b" * 64
        other_run = self._make_run(self.root / "other-output" / "run", other_plan)
        with workspace(self.scratch, self.run, self.plan_id) as first:
            with workspace(self.scratch, other_run, other_plan) as second:
                self.assertNotEqual(first, second)
                self.assertNotEqual(first.parent, second.parent)
                (first / "one").write_bytes(b"1")
                (second / "two").write_bytes(b"2")
            self.assertTrue(first.parent.is_dir())
            self.assertFalse(second.parent.exists())
            self.assertEqual((first / "one").read_bytes(), b"1")
        self.assertFalse(first.parent.exists())
        self._assert_empty(self.scratch)

    def test_kill_9_ready_workspace_is_recovered_safely(self):
        container, old_record = self._stale()
        evidence = container / ws.WORK_NAME / "evidence"
        self.assertEqual(evidence.read_text("ascii"), "left by killed run")
        unrelated = self.scratch / "unrelated"
        unrelated.mkdir(mode=0o700)
        (unrelated / "file").write_bytes(b"safe")
        with workspace(self.scratch, self.run, self.plan_id) as work:
            self._assert_private_empty(work)
            self.assertNotEqual(work.parent, container)
            self.assertFalse(container.exists())
            new_record = self._record()
            self.assertNotEqual(new_record["name"], old_record["name"])
            self.assertNotEqual(new_record["marker"], old_record["marker"])
        self.assertFalse(work.parent.exists())
        self.assertFalse(self._record_path().exists())
        self.assertEqual((unrelated / "file").read_bytes(), b"safe")

    def test_pending_record_before_mkdir_and_after_marker_are_recovered(self):
        self._crash("pending-before-mkdir")
        record = self._record()
        self.assertEqual(record["state"], "pending")
        self.assertFalse((self.scratch / record["name"]).exists())
        with workspace(self.scratch, self.run, self.plan_id) as work:
            self._assert_private_empty(work)
        self.assertFalse(self._record_path().exists())

        self._crash("pending-workspace")
        pending = self._record()
        self.assertEqual(pending["state"], "pending")
        container = self.scratch / pending["name"]
        self.assertTrue((container / ws.MARKER_NAME).is_file())
        self._assert_private_empty(container / ws.WORK_NAME)
        with workspace(self.scratch, self.run, self.plan_id) as work:
            self._assert_private_empty(work)
            self.assertFalse(container.exists())
            self.assertNotEqual(work.parent, container)
        self.assertFalse(self._record_path().exists())

    def test_partial_cleanup_with_work_missing_can_still_be_recovered(self):
        container, _record = self._stale()
        (container / ws.WORK_NAME / "evidence").unlink()
        (container / ws.WORK_NAME).rmdir()
        self.assertFalse((container / ws.WORK_NAME).exists())
        self.assertTrue((container / ws.MARKER_NAME).is_file())
        with workspace(self.scratch, self.run, self.plan_id) as work:
            self._assert_private_empty(work)
            self.assertFalse(container.exists())
            self.assertNotEqual(work.parent, container)
        self.assertFalse(self._record_path().exists())

    def test_forged_pending_record_cannot_claim_nonempty_user_directory(self):
        container, record = self._stale()
        side = self.root / (record["name"] + "-saved")
        container.rename(side)
        user_dir = self.scratch / record["name"]
        user_dir.mkdir(mode=0o700)
        (user_dir / ws.MARKER_NAME).write_bytes(record["marker"].encode("ascii"))
        (user_dir / ws.MARKER_NAME).chmod(0o600)
        (user_dir / "precious").write_bytes(b"user data")
        pending = {key: record[key] for key in
                   ("format", "plan_id", "scratch", "name", "marker")}
        pending["state"] = "pending"
        self._write_record(pending)
        with self.assertRaisesRegex(ValueError, "unexpected entries|pending"), \
                workspace(self.scratch, self.run, self.plan_id):
            self.fail("pending recovery must not delete an unknown directory")
        self.assertEqual((user_dir / "precious").read_bytes(), b"user data")
        self.assertTrue((user_dir / ws.MARKER_NAME).is_file())
        self.assertTrue(side.is_dir())

    def test_creation_failure_cleans_only_its_own_claim_and_directory(self):
        atomic = ws.atomic
        calls = 0

        def fail_ready(path, data, **kwargs):
            nonlocal calls
            if Path(path) == self._record_path():
                calls += 1
                if calls == 2:
                    raise OSError(errno.EIO, "simulated record failure")
            return atomic(path, data, **kwargs)

        with patch.object(ws, "atomic", side_effect=fail_ready), \
                self.assertRaisesRegex(OSError, "simulated record failure"), \
                workspace(self.scratch, self.run, self.plan_id):
            self.fail("creation must not yield after ready record failure")
        self.assertEqual(calls, 2)
        self.assertFalse(self._record_path().exists())
        self._assert_empty(self.scratch)

    def test_marker_write_failure_does_not_leave_an_unrecoverable_pending_run(self):
        original_open, original_fsync = os.open, os.fsync
        for stage in ("create", "sync"):
            marker_fd = None

            def open_file(path, flags, *args, stage=stage, **kwargs):
                nonlocal marker_fd
                if path == ws.MARKER_NAME and flags & os.O_CREAT:
                    if stage == "create":
                        raise OSError(errno.ENOSPC, "marker create")
                    marker_fd = original_open(path, flags, *args, **kwargs)
                    return marker_fd
                return original_open(path, flags, *args, **kwargs)

            def sync(fd):
                nonlocal marker_fd
                if marker_fd == fd:
                    marker_fd = None
                    raise OSError(errno.EIO, "marker sync")
                return original_fsync(fd)

            with (self.subTest(stage=stage), patch.object(os, "open", side_effect=open_file),
                  patch.object(os, "fsync", side_effect=sync)):
                with self.assertRaisesRegex(OSError, "marker " + stage), \
                        workspace(self.scratch, self.run, self.plan_id):
                    self.fail("must not use an incomplete workspace")
                self.assertFalse(self._record_path().exists())
                self._assert_empty(self.scratch)
            with workspace(self.scratch, self.run, self.plan_id) as work:
                self._assert_private_empty(work)

    def test_marker_failure_never_removes_a_replacement_file(self):
        original_open, original_fsync = os.open, os.fsync
        marker_fd = None

        def open_file(path, flags, *args, **kwargs):
            nonlocal marker_fd
            fd = original_open(path, flags, *args, **kwargs)
            if path == ws.MARKER_NAME and flags & os.O_CREAT:
                marker_fd = fd
            return fd

        def replace_on_sync(fd):
            if marker_fd == fd:
                marker = self.scratch / self._record()["name"] / ws.MARKER_NAME
                marker.unlink()
                marker.write_bytes(b"unrelated")
                raise OSError(errno.EIO, "marker sync")
            return original_fsync(fd)

        with (patch.object(os, "open", side_effect=open_file),
              patch.object(os, "fsync", side_effect=replace_on_sync),
              self.assertRaisesRegex(OSError, "marker sync"),
              workspace(self.scratch, self.run, self.plan_id)):
            self.fail("a replacement marker must never be adopted")
        marker = self.scratch / self._record()["name"] / ws.MARKER_NAME
        self.assertEqual(marker.read_bytes(), b"unrelated")
        self.assertEqual(self._record()["state"], "pending")

    def test_inaccessible_process_holds_recovery_until_idle_can_be_verified(self):
        container, record = self._stale()
        with (patch.object(ws, "_references", side_effect=PermissionError(errno.EACCES, "fd")),
              self.assertRaisesRegex(PermissionError, "cannot verify workspace.*PID"),
              workspace(self.scratch, self.run, self.plan_id)):
            self.fail("unchecked references cannot authorize cleanup")
        self.assertEqual(self._record(), record)
        self.assertTrue((container / ws.WORK_NAME / "evidence").exists())
        with workspace(self.scratch, self.run, self.plan_id) as work:
            self._assert_private_empty(work)

    def test_missing_marker_in_ready_and_pending_state_is_rejected(self):
        container, record = self._stale()
        marker = container / ws.MARKER_NAME
        original_marker = marker.read_bytes()
        marker.unlink()
        with self.assertRaisesRegex(ValueError, "marker"), \
                workspace(self.scratch, self.run, self.plan_id):
            self.fail("missing marker must be rejected")
        self.assertTrue((container / ws.WORK_NAME / "evidence").exists())
        self.assertEqual(self._record(), record)
        marker.write_bytes(original_marker)
        marker.chmod(0o600)
        with workspace(self.scratch, self.run, self.plan_id) as work:
            self._assert_private_empty(work)
        self.assertFalse(container.exists())

        self._crash("pending-workspace")
        pending = self._record()
        self.assertEqual(pending["state"], "pending")
        pending_container = self.scratch / pending["name"]
        (pending_container / ws.MARKER_NAME).unlink()
        with self.assertRaisesRegex(ValueError, "marker"), \
                workspace(self.scratch, self.run, self.plan_id):
            self.fail("pending workspace with a lost marker must be rejected")
        self.assertTrue(pending_container.is_dir())
        self.assertEqual(self._record(), pending)

    def test_tampered_and_forged_records_are_rejected_without_deleting_anything(self):
        container, _record = self._stale()
        original = self._record_path().read_bytes()
        evidence = container / ws.WORK_NAME / "evidence"
        cases = [
            ("plan", lambda r: r.update(plan_id="b" * 64)),
            ("format", lambda r: r.update(format="iv-workspace/0")),
            ("state", lambda r: r.update(state="unknown")),
            ("extra", lambda r: r.update(extra=1)),
            ("name-traversal", lambda r: r.update(name="../victim")),
            ("name-slash", lambda r: r.update(name="a/b")),
            ("name-foreign", lambda r: r.update(name="other-dir")),
            ("marker-wrong", lambda r: r.update(marker="0" * 64)),
            ("marker-short", lambda r: r.update(marker="abc")),
            ("scratch-path", lambda r: r["scratch"].update(path="/tmp")),
            ("scratch-device",
             lambda r: r["scratch"].update(device=r["scratch"]["device"] + 1)),
            ("scratch-inode",
             lambda r: r["scratch"].update(inode=r["scratch"]["inode"] + 1)),
            ("workdir-device",
             lambda r: r["workdir"].update(device=r["workdir"]["device"] + 1)),
            ("workdir-inode",
             lambda r: r["workdir"].update(inode=r["workdir"]["inode"] + 1)),
            ("workdir-uid",
             lambda r: r["workdir"].update(uid=r["workdir"]["uid"] + 1)),
            ("workdir-bool", lambda r: r["workdir"].update(uid=True)),
            ("missing-key", lambda r: r.pop("marker")),
        ]
        victim = self.scratch / "victim"
        victim.mkdir(mode=0o700)
        (victim / "keep").write_bytes(b"untouched")
        for label, mutate in cases:
            with self.subTest(case=label):
                record = decode(original)
                mutate(record)
                self._write_record(record)
                with self.assertRaises(ValueError), \
                        workspace(self.scratch, self.run, self.plan_id):
                    self.fail(f"{label} must be rejected")
                self.assertTrue(evidence.exists())
                self.assertEqual((victim / "keep").read_bytes(), b"untouched")
        self._record_path().write_bytes(b'{"format": "broken"')
        with self.assertRaises(ValueError), \
                workspace(self.scratch, self.run, self.plan_id):
            self.fail("corrupt JSON must be rejected")
        self.assertTrue(evidence.exists())
        self._record_path().write_bytes(original.replace(b",", b", ", 1))
        with self.assertRaises(ValueError), \
                workspace(self.scratch, self.run, self.plan_id):
            self.fail("non-canonical record must be rejected")
        self.assertTrue(evidence.exists())
        self._record_path().write_bytes(original)
        with workspace(self.scratch, self.run, self.plan_id) as work:
            self._assert_private_empty(work)
        self.assertFalse(container.exists())

    def test_forged_record_cannot_point_into_existing_user_directory(self):
        container, record = self._stale()
        original = self._record_path().read_bytes()
        side = self.root / (record["name"] + "-saved")
        container.rename(side)
        user_dir = self.scratch / record["name"]
        user_dir.mkdir(mode=0o700)
        (user_dir / "precious").write_bytes(b"user data")
        (user_dir / ws.MARKER_NAME).write_bytes(record["marker"].encode("ascii"))
        (user_dir / ws.WORK_NAME).mkdir(mode=0o700)
        with self.assertRaisesRegex(ValueError, "identity mismatch"), \
                workspace(self.scratch, self.run, self.plan_id):
            self.fail("must not follow a record into an existing directory")
        self.assertEqual((user_dir / "precious").read_bytes(), b"user data")
        self.assertEqual(self._record_path().read_bytes(), original)
        self.assertTrue(side.is_dir())
        user_dir.rename(self.root / "replaced-user-dir")
        side.rename(container)
        with workspace(self.scratch, self.run, self.plan_id) as work:
            self._assert_private_empty(work)
            self.assertFalse(container.exists())
        self.assertEqual((self.root / "replaced-user-dir" / "precious").read_bytes(),
                         b"user data")

    def test_missing_record_and_symlink_record_are_rejected(self):
        container, _record = self._stale()
        original = self._record_path().read_bytes()
        evidence = container / ws.WORK_NAME / "evidence"
        self._record_path().unlink()
        with self.assertRaisesRegex(ValueError, "record"), \
                workspace(self.scratch, self.run, self.plan_id):
            self.fail("lost record must be rejected")
        self.assertTrue(evidence.exists())
        target = self.root / "record-target"
        target.write_bytes(original)
        self._record_path().symlink_to(target)
        with self.assertRaisesRegex(ValueError, "record"), \
                workspace(self.scratch, self.run, self.plan_id):
            self.fail("symlink record must be rejected")
        self.assertTrue(evidence.exists())
        self.assertEqual(target.read_bytes(), original)
        self._record_path().unlink()
        self._record_path().write_bytes(original)
        with workspace(self.scratch, self.run, self.plan_id) as work:
            self._assert_private_empty(work)
        self.assertFalse(container.exists())

    def test_scratch_swap_and_other_scratch_are_rejected(self):
        container, record = self._stale()
        original = self._record_path().read_bytes()
        other = self.root / "other-scratch"
        other.mkdir(mode=0o700)
        with self.assertRaisesRegex(ValueError, "scratch"), \
                workspace(other, self.run, self.plan_id):
            self.fail("record belongs to another scratch root")
        self.assertTrue(container.exists())
        self._assert_empty(other)

        moved = self.root / "old-scratch"
        self.scratch.rename(moved)
        self.scratch.mkdir(mode=0o700)
        try:
            with self.assertRaisesRegex(ValueError, "scratch"), \
                    workspace(self.scratch, self.run, self.plan_id):
                self.fail("replaced scratch root must be rejected")
            self._assert_empty(self.scratch)
            self.assertTrue((moved / record["name"]).exists())
        finally:
            self.scratch.rmdir()
            moved.rename(self.scratch)
        self.assertEqual(self._record_path().read_bytes(), original)
        with workspace(self.scratch, self.run, self.plan_id) as work:
            self._assert_private_empty(work)
        self.assertFalse(container.exists())

    def test_cleanup_unlinks_wine_links_and_sockets_without_following_them(self):
        victim_dir = self.root / "victim-dir"
        victim_dir.mkdir(mode=0o700)
        victim_file = victim_dir / "secret"
        victim_file.write_bytes(b"do not touch")
        with workspace(self.scratch, self.run, self.plan_id) as work:
            container = work.parent
            (work / "file-link").symlink_to(victim_file)
            (work / "dir-link").symlink_to(victim_dir, target_is_directory=True)
            (work / "loop").symlink_to("loop")
            (work / "nested").mkdir(mode=0o700)
            (work / "nested" / "dir-link-2").symlink_to(
                victim_dir, target_is_directory=True)
            socket_path = work / "wine.sock"
            old_cwd = os.getcwd()
            os.chdir(work)
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                    sock.bind("wine.sock")
            finally:
                os.chdir(old_cwd)
            self.assertTrue(socket_path.exists())
        self.assertFalse(container.exists())
        self.assertEqual(victim_file.read_bytes(), b"do not touch")
        self.assertTrue(victim_dir.is_dir())
        self.assertFalse(socket_path.exists())
        self._assert_empty(self.scratch)

    def test_mount_point_inside_workspace_blocks_cleanup(self):
        manager = workspace(self.scratch, self.run, self.plan_id)
        work = manager.__enter__()
        container = work.parent
        evidence = work / "evidence"
        evidence.write_bytes(b"preserve on refusal")
        with patch.object(ws, "_is_mount_fd", return_value=True), \
                self.assertRaisesRegex(ValueError, "mount"):
            manager.__exit__(None, None, None)
        self.assertTrue(container.exists())
        self.assertTrue(evidence.exists())
        self.assertTrue(self._record_path().exists())
        with workspace(self.scratch, self.run, self.plan_id) as recovered:
            self._assert_private_empty(recovered)
            self.assertFalse(container.exists())

    def test_nested_mount_blocks_cleanup_before_deleting_anything(self):
        manager = workspace(self.scratch, self.run, self.plan_id)
        work = manager.__enter__()
        container = work.parent
        nested = work / "nested"
        nested.mkdir(mode=0o700)
        evidence = work / "evidence"
        evidence.write_bytes(b"preserve on nested mount refusal")
        real_mount = ws._is_mount_fd

        def fake_mount(fd):
            target = os.readlink(f"/proc/self/fd/{fd}")
            return Path(target).name == "nested" or real_mount(fd)

        with patch.object(ws, "_is_mount_fd", side_effect=fake_mount), \
                self.assertRaisesRegex(ValueError, "mount"):
            manager.__exit__(None, None, None)
        self.assertTrue(container.exists())
        self.assertTrue(nested.is_dir())
        self.assertTrue(evidence.exists())
        self.assertTrue(self._record_path().exists())
        with workspace(self.scratch, self.run, self.plan_id) as recovered:
            self._assert_private_empty(recovered)
            self.assertFalse(container.exists())

    def test_child_left_by_kill_9_blocks_recovery_until_manually_stopped(self):
        container, _record = self._stale()
        stale_work = container / ws.WORK_NAME
        original_record = self._record_path().read_bytes()
        child = subprocess.Popen(
            [sys.executable, "-c", "import signal; signal.pause()"],
            cwd=stale_work, env=self._child_env(), stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            with self.assertRaisesRegex(RuntimeError, "still in use") as caught, \
                    workspace(self.scratch, self.run, self.plan_id):
                self.fail("live child must block recovery")
            self.assertIn(str(child.pid), str(caught.exception))
            self.assertIsNone(child.poll())
            self.assertTrue(stale_work.is_dir())
            self.assertEqual(self._record_path().read_bytes(), original_record)
            self._stop_child(child)
            child = None
            with workspace(self.scratch, self.run, self.plan_id) as work:
                self._assert_private_empty(work)
                self.assertFalse(stale_work.exists())
        finally:
            self._stop_child(child)

    def test_unknown_file_in_ready_container_root_is_rejected_and_preserved(self):
        container, _record = self._stale()
        original_record = self._record_path().read_bytes()
        unknown = container / "unknown-entry"
        unknown.write_bytes(b"must not be deleted")
        with self.assertRaises(ValueError), \
                workspace(self.scratch, self.run, self.plan_id):
            self.fail("unknown entry in ready container must be rejected")
        self.assertEqual(unknown.read_bytes(), b"must not be deleted")
        self.assertTrue((container / ws.MARKER_NAME).is_file())
        self.assertTrue((container / ws.WORK_NAME / "evidence").is_file())
        self.assertEqual(self._record_path().read_bytes(), original_record)
        unknown.unlink()
        with workspace(self.scratch, self.run, self.plan_id) as work:
            self._assert_private_empty(work)
            self.assertFalse(container.exists())

    def test_child_holding_only_child_file_descriptor_blocks_cleanup(self):
        manager = workspace(self.scratch, self.run, self.plan_id)
        work = manager.__enter__()
        container = work.parent
        held = work / "held"
        held.write_bytes(b"fd only reference")
        descriptor = os.open(held, os.O_RDONLY)
        child = None
        try:
            child = subprocess.Popen(
                [sys.executable, "-c", "import signal; signal.pause()"],
                cwd=self.root, env=self._child_env(), pass_fds=(descriptor,),
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        finally:
            os.close(descriptor)
        try:
            with self.assertRaisesRegex(RuntimeError, "still in use") as caught:
                manager.__exit__(None, None, None)
            self.assertIn(str(child.pid), str(caught.exception))
            self.assertIsNone(child.poll())
            self.assertTrue(container.is_dir())
            self.assertEqual(held.read_bytes(), b"fd only reference")
            self.assertTrue(self._record_path().exists())
            self._stop_child(child)
            child = None
            with workspace(self.scratch, self.run, self.plan_id) as recovered:
                self._assert_private_empty(recovered)
                self.assertFalse(container.exists())
        finally:
            self._stop_child(child)
