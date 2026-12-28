"""All managed report entry points share one capture root's retention budget."""

from __future__ import annotations

import fcntl
import os
import stat
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from isaacvision.controlled.capture import runner
from isaacvision.controlled.hud.layers import digits
from isaacvision.controlled.io import canonical, decode, digest
from isaacvision.controlled.planning import recipe
from isaacvision.controlled.review import audit
from isaacvision.controlled.review import display_dictionary as dictionary
from isaacvision.dataset import capacity
from tests.controlled.planning.test_room_exposure import _episode, _row
from tests.controlled.review.test_diagnostics import _diag

_WRITERS = ("room", "audit", "display")


class _NoExposures:
    def add(self, scene, diagnostics):
        return None

    def summary(self):
        return {}


def _logical_bytes(root: Path) -> int:
    seen, total = set(), 0
    for path in sorted(root.rglob("*")):
        info = path.lstat()
        if stat.S_ISREG(info.st_mode):
            if info.st_nlink > 1:
                key = (info.st_dev, info.st_ino)
                if key in seen:
                    continue
                seen.add(key)
            total += info.st_size
    return total


def _snapshot(root: Path):
    return [
        (path.relative_to(root).as_posix(), info.st_mode, info.st_size,
         info.st_mtime_ns if stat.S_ISREG(info.st_mode) else None,
         path.read_bytes() if stat.S_ISREG(info.st_mode) else None)
        for path in sorted(root.rglob("*"))
        for info in (path.lstat(),)
    ]


class _RetentionReportTests(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(ExitStack())
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.recipe = self.root / "recipe"
        self.output = self.root / "output"
        self.run = self.output / "run"
        self.other = self.output / "other"
        self.reports = self.output / "reports"
        self.game = self.root / "game"
        self.wine = self.root / "wine"
        for folder in (self.recipe, self.output, self.run, self.other,
                       self.reports, self.game, self.wine):
            folder.mkdir(mode=0o700)
        for folder in ("segments", "errors", "staging", "previews"):
            (self.run / folder).mkdir(mode=0o700)

        # Persisted logical bytes in a sibling capture and an older report are
        # part of the same output root. The sparse payload is intentionally much
        # larger than its allocated blocks.
        self.other_segments = self.other / "segments"
        old_episode = self.other_segments / "old"
        old_episode.mkdir(mode=0o700, parents=True)
        (self.other / "run.json").write_bytes(canonical({"format": "iv-run/1"}))
        self.sparse = old_episode / "payload"
        with self.sparse.open("xb") as stream:
            stream.truncate(64 << 10)
        (self.reports / "archive.json").write_bytes(b"persisted report")

        self.room_rows = [_row("a.stb", index, selected=True) for index in range(3)]
        self.episodes = []
        for number, row in enumerate(self.room_rows):
            episode = _episode(f"e{number}", row)
            episode["number"] = number
            episode["step_id"] = f"s{number}-t0-r0"
            self.episodes.append(episode)
        (self.recipe / "catalog.lock.json").write_bytes(canonical({"rooms": self.room_rows}))
        self.checks = {name: "a" * 64 for name in (*recipe.LOCKS, "episodes.jsonl")}
        self.checks["catalog.lock.json"] = digest(
            (self.recipe / "catalog.lock.json").read_bytes())
        (self.recipe / "checksums.json").write_bytes(canonical(self.checks))
        self.plan_id = recipe._plan_id(self.checks)
        (self.run / "run.json").write_bytes(canonical({
            "format": "iv-run/1", "plan_id": self.plan_id, "started_at": 1.0,
            "budget_bytes": 1000,
        }))
        stack.enter_context(patch.object(runner, "load_plan", side_effect=lambda _: (
            self.plan_id, {}, {"profile": "custom"}, self.episodes)))
        stack.enter_context(patch.object(runner, "load_segment",
                                         side_effect=self.load_segment))
        for index in range(3):
            self.write_segment(index)
        self.seal()
        self.source_sha256 = digest(b"sealed-source")
        (self.run / "segments" / self.episodes[0]["episode_id"] / "source.json").write_bytes(
            b"sealed-source")

    def load_segment(self, folder, plan_id, row, env, *, replay_game=None, diagnostic=None):
        data = (folder / "summary").read_bytes()
        result = decode(data)
        if canonical(result) != data or result["episode_id"] != row["episode_id"]:
            raise ValueError("changed segment")
        return result | {"bytes": len(data)}, row["episode_id"], None

    def write_segment(self, index):
        episode = self.episodes[index]
        key = episode["episode_id"]
        number = episode["number"]
        folder = self.run / "segments" / key
        folder.mkdir(mode=0o700)
        result = {
            "episode_id": key, "number": number, "step_id": episode["step_id"],
            "split": episode["split"], "frame_uid": f"c:{self.plan_id}:{key}:{episode['step_id']}",
            "pixels_sha256": digest(key.encode()), "scene_sha256": "c" * 64,
            "worker": 1, "captured_at": 1.0 + number, "session_id": "session",
            "bind_token": digest(("session" + key).encode()),
            "timestamp_ns": number + 1, "present_seq": number + 1,
            "source_sha256": "d" * 64,
        }
        (folder / "summary").write_bytes(canonical(result))

    def seal(self):
        rows = [self.load_segment(
            self.run / "segments" / episode["episode_id"], self.plan_id, episode, {}
        )[0] for episode in self.episodes]
        selection = runner.selection_bytes(rows)
        (self.run / "selection.lock.jsonl").write_bytes(selection)
        (self.run / "seal.json").write_bytes(canonical(
            runner._seal(self.plan_id, selection, len(rows))))

    def room_report(self, report):
        return runner.room_report(self.recipe, self.run, report)

    def audit_report(self, report):
        episode_id = self.episodes[0]["episode_id"]
        rows = [{"episode_id": episode_id, "split": "targeted", "scene": {}}]
        selected = [{"frame_uid": "f", "pixels_sha256": "e" * 64,
                     "source_sha256": self.source_sha256}]
        visual = {"icons": [], "textures": {}, "icon_collisions": {},
                  "missing": [], "invalid": []}
        check = {"frame_uid": "f", "training_eligible": False, "diagnostics": _diag()}
        with ExitStack() as stack:
            stack.enter_context(patch.object(audit, "rule_versions",
                                             return_value={"rules": "a"}))
            stack.enter_context(patch.object(audit, "verified_inputs", return_value=(
                self.plan_id, {"locked": True},
                {"profile": "custom", "format": "iv-plan/1", "fields": []},
                rows, selected, visual)))
            stack.enter_context(patch.object(audit, "ExposureStats", _NoExposures))
            stack.enter_context(patch.object(audit, "pocket_index", return_value={}))
            stack.enter_context(patch.object(audit, "upload_index", return_value={}))
            stack.enter_context(patch.object(audit, "linux_registry", return_value=object()))
            stack.enter_context(patch.object(digits, "load_digits", return_value={}))
            stack.enter_context(patch.object(audit, "animation_index", return_value={}))
            stack.enter_context(patch.object(audit, "heart_index", return_value={}))
            stack.enter_context(patch.object(audit, "heart_templates", return_value={}))
            stack.enter_context(patch.object(audit, "counter_index", return_value={}))
            stack.enter_context(patch.object(audit, "resource_index", return_value={}))
            stack.enter_context(patch.object(audit, "reference_gaps", return_value={}))
            stack.enter_context(patch.object(audit, "layer_index", return_value={}))
            stack.enter_context(patch.object(
                audit, "_audit_frame", side_effect=lambda *a, **k: {
                    "frame_uid": check["frame_uid"],
                    "training_eligible": check["training_eligible"],
                    "diagnostics": _diag()}))
            return audit.audit_run(self.recipe, self.run, self.game, self.wine, report)

    def display_report(self, report):
        episode_id = self.episodes[0]["episode_id"]
        baseline = {"frame_uid": "f", "source_sha256": self.source_sha256}
        rows = [{"split": "targeted", "episode_id": episode_id}]
        side = {"primitive": "display", "distinct": 1, "ambiguous": {}, "excluded": []}

        def checked(*args, **kwargs):
            return {"frame_uid": "f", "training_eligible": False,
                    "diagnostics": {"sides": [side, side]}}

        with ExitStack() as stack:
            stack.enter_context(patch.object(audit, "rule_versions",
                                             return_value={"rules": "a"}))
            stack.enter_context(patch.object(audit, "verified_inputs", return_value=(
                self.plan_id, {"locked": True},
                {"profile": "custom", "format": "iv-plan/1", "fields": []},
                rows, [baseline], {})))
            stack.enter_context(patch.object(dictionary, "comparison_textures",
                                             return_value={}))
            stack.enter_context(patch.object(dictionary, "item_candidates",
                                             return_value={"item-1": b"x"}))
            stack.enter_context(patch.object(dictionary, "_resources",
                                             return_value=({}, {})))
            stack.enter_context(patch.object(dictionary, "linux_registry",
                                             return_value=object()))
            stack.enter_context(patch.object(dictionary, "scene_proof",
                                             return_value=object()))
            stack.enter_context(patch.object(dictionary, "screen_rule", return_value={}))
            stack.enter_context(patch.object(dictionary, "_checked_frame",
                                             side_effect=checked))
            return dictionary.build_dictionary(
                self.recipe, self.run, self.game, self.wine, report, number=0)

    def invoke(self, name, report):
        return getattr(self, f"{name}_report")(report)

    def test_all_three_entrypoints_share_exact_root_budget_with_persisted_stock(self):
        initial = _logical_bytes(self.output)
        self.assertGreaterEqual(initial, self.sparse.stat().st_size)
        exact_names = []
        for name in _WRITERS:
            baseline = _logical_bytes(self.output)
            probe = self.reports / f"probe-{name}.json"
            self.invoke(name, probe)
            data = probe.read_bytes()
            probe.unlink()
            self.assertGreater(len(data), 0)
            self.assertEqual(_logical_bytes(self.output), baseline)

            before = _snapshot(self.output)
            short = self.reports / f"short-{name}.json"
            with self.subTest(writer=name, case="one byte short"), patch.object(
                    capacity, "MAX_SEALED_BYTES", baseline + len(data) - 1), \
                    self.assertRaises(OSError):
                self.invoke(name, short)
            self.assertFalse(short.exists())
            self.assertEqual(_snapshot(self.output), before)

            exact = self.reports / f"exact-{name}.json"
            with self.subTest(writer=name, case="exact"), patch.object(
                    capacity, "MAX_SEALED_BYTES", baseline + len(data)):
                self.invoke(name, exact)
            self.assertEqual(exact.read_bytes(), data)
            self.assertEqual(_logical_bytes(self.output), baseline + len(data))
            exact_names.append(exact.name)

        before = _snapshot(self.output)
        current = _logical_bytes(self.output)
        with patch.object(capacity, "MAX_SEALED_BYTES", current):
            for name in _WRITERS:
                target = self.reports / f"full-{name}.json"
                with self.subTest(writer=name, case="no remaining space"), \
                        self.assertRaises(OSError):
                    self.invoke(name, target)
                self.assertFalse(target.exists())
        self.assertEqual(_snapshot(self.output), before)
        self.assertEqual(sorted(p.name for p in self.reports.iterdir()),
                         sorted(["archive.json", *exact_names]))

    def test_sibling_capture_and_locked_root_leave_no_artifact_anywhere(self):
        before = _snapshot(self.output)
        for name in _WRITERS:
            target = self.other / f"{name}-report.json"
            with self.subTest(writer=name, case="sibling capture"), \
                    self.assertRaisesRegex(ValueError, "inside a capture"):
                self.invoke(name, target)
            self.assertFalse(target.exists())
            self.assertEqual(_snapshot(self.output), before)

        fd = os.open(self.output, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for name in _WRITERS:
                target = self.reports / f"locked-{name}.json"
                with self.subTest(writer=name, case="locked root"), \
                        self.assertRaises(BlockingIOError):
                    self.invoke(name, target)
                self.assertFalse(target.exists())
        finally:
            os.close(fd)
        self.assertEqual(_snapshot(self.output), before)
