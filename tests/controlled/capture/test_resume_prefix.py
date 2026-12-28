from __future__ import annotations

import stat
from pathlib import Path

from isaacvision.controlled import io
from isaacvision.controlled.capture import runner
from isaacvision.controlled.io import canonical, digest
from tests.controlled.capture.test_runner import _RunnerFixture

_PREFIX = 2


def _snapshot(folder: Path) -> dict[str, dict]:
    """Return content digests, inodes and mtimes for a directory and its tree."""
    entries = {}
    paths = [folder, *sorted(folder.rglob("*"))]
    for path in paths:
        relative = "." if path == folder else path.relative_to(folder).as_posix()
        info = path.lstat()
        entry = {"inode": info.st_ino, "mtime_ns": info.st_mtime_ns}
        if stat.S_ISDIR(info.st_mode):
            entry["kind"] = "dir"
        elif stat.S_ISREG(info.st_mode):
            entry["kind"] = "file"
            entry["bytes"] = info.st_size
            entry["sha256"] = digest(path.read_bytes())
        else:
            entry["kind"] = "other"
        entries[relative] = entry
    return entries


class _SyntheticResumePrefixTests(_RunnerFixture):
    """Verify prefix preservation on the isolated coordinator fixture.

    Notes:
        Uses the fixture's serialized summary segments rather than real game
        evidence. The test only asserts observable file metadata, failure
        history and selection readback across ``max_new=2`` and resume.

    Attributes:
        rows (list[dict]): Three generated plan rows.
        run (Path): Private run directory receiving the two collection steps.
    """

    def test_resume_preserves_committed_prefix_selection_and_failures(self):
        self.set_rows(3)
        first = self.collect(max_new=_PREFIX)
        self.assertEqual((first["state"], first["captured"], first["failed"]),
                         ("interrupted", _PREFIX, 0))
        self.assertFalse((self.run / "seal.json").exists())
        self.assertFalse((self.run / "selection.lock.jsonl").exists())

        prefix_rows = self.rows[:_PREFIX]
        prefix_before = {
            row["episode_id"]: _snapshot(self.run / "segments" / row["episode_id"])
            for row in prefix_rows
        }
        loaded_before = {
            row["episode_id"]: canonical(
                self.load_segment(self.run / "segments" / row["episode_id"],
                                  self.plan_id, row, self.environment)[0]
            )
            for row in prefix_rows
        }
        expected_prefix = b"".join(loaded_before[row["episode_id"]] for row in prefix_rows)

        missing = self.rows[_PREFIX]
        self.write_failure(missing["episode_id"], 1)
        errors_before = _snapshot(self.run / "errors")

        resumed = self.collect(resume=True)
        self.assertEqual((resumed["state"], resumed["captured"], resumed["failed"]),
                         ("completed", 3, 1))

        self.assertEqual(prefix_before, {
            row["episode_id"]: _snapshot(self.run / "segments" / row["episode_id"])
            for row in prefix_rows
        })
        self.assertEqual(errors_before, _snapshot(self.run / "errors"))
        self.assertEqual(sorted(path.name for path in (self.run / "errors").iterdir()),
                         [f"{missing['episode_id']}-1.json"])

        selection = (self.run / "selection.lock.jsonl").read_bytes()
        self.assertTrue(selection.startswith(expected_prefix))
        loaded_after = {
            row["episode_id"]: canonical(
                self.load_segment(self.run / "segments" / row["episode_id"],
                                  self.plan_id, row, self.environment)[0]
            )
            for row in self.rows
        }
        self.assertEqual(selection,
                         b"".join(loaded_after[row["episode_id"]] for row in self.rows))
        for row in prefix_rows:
            self.assertEqual(loaded_before[row["episode_id"]],
                             loaded_after[row["episode_id"]])
        seal = io.decode((self.run / "seal.json").read_bytes())
        self.assertEqual(
            (seal["state"], seal["count"], seal["plan_id"], seal["selection_sha256"],
             seal["failure_count"]),
            ("pending", 3, self.plan_id, digest(selection), 1),
        )
        verified = runner.verify_run(self.run, self.recipe)
        self.assertEqual((verified["verified"], verified["missing"]), (3, 0))
        self.assertEqual(errors_before, _snapshot(self.run / "errors"))
        self.assertEqual(prefix_before, {
            row["episode_id"]: _snapshot(self.run / "segments" / row["episode_id"])
            for row in prefix_rows
        })
