"""Regression tests for retry checkpoint cleanup and fatal status failures."""

import builtins
import errno
import io
import os
import stat
import tempfile
import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import isaacvision.controlled.capture.workspace as ws
from isaacvision.controlled.capture import runner
from isaacvision.controlled.capture.workspace import workspace
from isaacvision.controlled.io import canonical, decode
from tests.controlled.capture.test_runner import _RunnerFixture


class _AttemptRecoveryTests(_RunnerFixture):
    def _interrupted_checkpoint(self):
        self.set_rows(1)
        original = self.write.side_effect

        def interrupt(*args, **kwargs):
            self.write_segment(*args, **kwargs)
            raise KeyboardInterrupt

        self.write.side_effect = interrupt
        try:
            with self.assertRaises(KeyboardInterrupt):
                self.collect()
        finally:
            self.write.side_effect = original
        key = self.rows[0]["episode_id"]
        checkpoint = self.run / "staging" / f"attempt-{key}-1-1"
        staged = checkpoint / "segment"
        self.assertTrue((staged / "summary").is_file())
        self.assertEqual(list((self.run / "errors").iterdir()), [])
        return key, checkpoint, staged

    def _assert_rejected_before_cleanup(self, key, checkpoint, staged):
        summary = (staged / "summary").read_bytes()
        errors = sorted(path.name for path in (self.run / "errors").iterdir())
        with self.assertRaises(ValueError):
            self.collect(resume=True)
        self.assertTrue(checkpoint.is_dir())
        self.assertTrue(staged.is_dir())
        self.assertEqual((staged / "summary").read_bytes(), summary)
        self.assertEqual(sorted(path.name for path in (self.run / "errors").iterdir()), errors)
        self.assertEqual(list((self.run / "staging").iterdir()), [checkpoint])

    @contextmanager
    def _same_device_mount(self, mounted):
        mounted = mounted.resolve()
        fake_id = 0x7FFF_FFFE
        real_path_open = Path.open
        real_open = builtins.open

        def fd_target(fd):
            try:
                return Path(os.readlink(f"/proc/self/fd/{fd}")).resolve()
            except OSError:
                return None

        def stream_for(path):
            if (path.parent == Path("/proc/self/fdinfo") and path.name.isdigit()
                    and fd_target(int(path.name)) == mounted):
                return io.BytesIO(f"pos:\t0\nflags:\t02000000\nmnt_id:\t{fake_id}\n".encode())
            return None

        def path_open(path, *args, **kwargs):
            stream = stream_for(path)
            if stream is not None:
                return stream
            return real_path_open(path, *args, **kwargs)

        def builtin_open(file, *args, **kwargs):
            if isinstance(file, (str, os.PathLike)):
                stream = stream_for(Path(file))
                if stream is not None:
                    return stream
            return real_open(file, *args, **kwargs)

        with patch.object(Path, "open", path_open), patch.object(builtins, "open", builtin_open):
            yield

    def test_normal_interrupted_checkpoint_recovers(self):
        key, checkpoint, staged = self._interrupted_checkpoint()
        resumed = self.collect(resume=True)
        self.assertEqual((resumed["state"], resumed["captured"]), ("completed", 1))
        error, = (self.run / "errors").iterdir()
        record = decode(error.read_bytes())
        self.assertEqual((record["episode_id"], record["attempt"], record["type"]),
                         (key, 1, "InterruptedError"))
        self.assertFalse(checkpoint.exists())
        self.assertFalse(staged.exists())
        self.assertTrue((self.run / "segments" / key).is_dir())
        self.assertEqual(list((self.run / "staging").iterdir()), [])

    def test_symlink_inside_segment_is_rejected_before_cleanup(self):
        key, checkpoint, staged = self._interrupted_checkpoint()
        outside = self.root / "outside-file"
        outside.write_bytes(b"do not delete")
        link = staged / "link"
        link.symlink_to(outside)
        self._assert_rejected_before_cleanup(key, checkpoint, staged)
        self.assertTrue(link.is_symlink())
        self.assertEqual(os.readlink(link), str(outside))
        self.assertEqual(outside.read_bytes(), b"do not delete")

    def test_hardlink_inside_segment_is_rejected_before_cleanup(self):
        key, checkpoint, staged = self._interrupted_checkpoint()
        outside = self.root / "outside-file"
        outside.write_bytes(b"do not delete")
        hardlink = staged / "hardlink"
        os.link(outside, hardlink)
        self._assert_rejected_before_cleanup(key, checkpoint, staged)
        self.assertTrue(hardlink.exists())
        self.assertTrue(os.path.samefile(outside, hardlink))
        self.assertEqual(outside.read_bytes(), b"do not delete")

    def test_fifo_inside_segment_is_rejected_before_cleanup(self):
        key, checkpoint, staged = self._interrupted_checkpoint()
        pipe = staged / "pipe"
        os.mkfifo(pipe)
        self._assert_rejected_before_cleanup(key, checkpoint, staged)
        self.assertTrue(stat.S_ISFIFO(os.lstat(pipe).st_mode))

    def test_simulated_same_device_submount_is_rejected_before_cleanup(self):
        key, checkpoint, staged = self._interrupted_checkpoint()
        mounted = staged / "mounted"
        mounted.mkdir(mode=0o700)
        marker = mounted / "keep"
        marker.write_bytes(b"mounted content")
        self.assertEqual(staged.stat().st_dev, mounted.stat().st_dev)
        with self._same_device_mount(mounted):
            self._assert_rejected_before_cleanup(key, checkpoint, staged)
        self.assertTrue(mounted.is_dir())
        self.assertEqual(marker.read_bytes(), b"mounted content")


class _StatusFailureTests(_RunnerFixture):
    def _fail_status_write(self, *, after_grab, error):
        self.set_rows(1)
        real_grab = self.grab.side_effect
        grabbed = False
        fired = False
        original_atomic = runner.atomic

        def armed_grab(*args):
            nonlocal grabbed
            result = real_grab(*args)
            grabbed = True
            return result

        def fail_status(path, data, **kwargs):
            nonlocal fired
            if (not fired and Path(path) == self.run / "status.json"
                    and (grabbed if after_grab else not grabbed)
                    and any(worker["state"] == "running"
                            for worker in decode(data)["workers"])):
                fired = True
                raise error
            return original_atomic(path, data, **kwargs)

        self.grab.side_effect = armed_grab
        with (patch.object(runner, "atomic", side_effect=fail_status),
              self.assertRaises(type(error)) as caught):
            self.collect()
        self.assertTrue(fired)
        if isinstance(error, OSError):
            self.assertEqual(caught.exception.errno, errno.EIO)
        expected_grabs = int(after_grab)
        self.assertEqual(self.grab.call_count, expected_grabs)
        self.assertEqual(list((self.run / "errors").iterdir()), [])
        self.assertEqual(list((self.run / "staging").iterdir()), [])
        self.assertEqual(decode((self.run / "status.json").read_bytes())["state"], "failed")

        self.grab.side_effect = real_grab
        resumed = self.collect(resume=True)
        self.assertEqual((resumed["state"], resumed["captured"], resumed["failed"]),
                         ("completed", 1, 0))
        self.assertEqual(self.grab.call_count, expected_grabs + 1)
        self.assertEqual(list((self.run / "errors").iterdir()), [])
        self.assertEqual(list((self.run / "staging").iterdir()), [])
        self.assertTrue((self.run / "segments" / self.rows[0]["episode_id"]).is_dir())

    def test_eio_before_grab_terminates_without_consuming_retry(self):
        self._fail_status_write(
            after_grab=False, error=OSError(errno.EIO, "simulated status write failure"))

    def test_value_error_before_grab_terminates_without_consuming_retry(self):
        self._fail_status_write(
            after_grab=False, error=ValueError("simulated status write failure"))

    def test_eio_after_grab_terminates_without_consuming_retry(self):
        self._fail_status_write(
            after_grab=True, error=OSError(errno.EIO, "simulated status write failure"))

    def test_value_error_after_grab_terminates_without_consuming_retry(self):
        self._fail_status_write(
            after_grab=True, error=ValueError("simulated status write failure"))


class _WorkspaceMarkerTests(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(ExitStack())
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.plan_id = "a" * 64
        self.scratch = self.root / "scratch"
        self.scratch.mkdir(mode=0o700)
        self.run = self.root / "run"
        self.run.mkdir(mode=0o700)
        (self.run / "run.json").write_bytes(canonical({
            "format": "iv-run/2", "plan_id": self.plan_id, "started_at": 1.0,
            "budget_bytes": 100_000_000,
        }))

    def test_loose_marker_permissions_block_cleanup(self):
        manager = workspace(self.scratch, self.run, self.plan_id)
        work = manager.__enter__()
        container = work.parent
        marker = container / ws.MARKER_NAME
        evidence = work / "evidence"
        evidence.write_bytes(b"preserve on marker refusal")
        record = self.run / ws.RECORD_NAME
        original = record.read_bytes()
        marker.chmod(0o644)
        with self.assertRaisesRegex(ValueError, "marker"):
            manager.__exit__(None, None, None)
        self.assertEqual(stat.S_IMODE(marker.stat().st_mode), 0o644)
        self.assertTrue(container.is_dir())
        self.assertEqual(evidence.read_bytes(), b"preserve on marker refusal")
        self.assertEqual(record.read_bytes(), original)
        marker.chmod(0o600)
        with workspace(self.scratch, self.run, self.plan_id) as recovered:
            self.assertEqual(list(recovered.iterdir()), [])
        self.assertFalse(container.exists())
        self.assertFalse(record.exists())
        self.assertEqual(list(self.scratch.iterdir()), [])
