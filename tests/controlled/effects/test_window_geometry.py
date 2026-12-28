from __future__ import annotations

import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from isaacvision.controlled import io
from isaacvision.controlled.effects import bomb_phases
from isaacvision.dataset.replay import ReplayError


class _CalibrationTamperTests(unittest.TestCase):
    """Calibration corruption is rejected without constraining its inventory."""

    def test_corrupted_calibration_bytes_and_duplicate_rows_are_rejected(self):
        raw = io.read(bomb_phases._TABLE, 128 << 10)
        self.assertEqual(io.digest(raw), bomb_phases._SHA)
        rows = [io.decode(line) for line in raw.splitlines()]
        self.assertGreaterEqual(len(rows), 2)

        cases = {
            "digest": (
                raw + b"\n",
                bomb_phases._SHA,
                "changed isolated bomb geometry",
                bomb_phases.body_boxes,
            ),
        }
        duplicate = deepcopy(rows)
        duplicate.append(deepcopy(duplicate[0]))
        duplicate_raw = b"".join(io.canonical(row) for row in duplicate)
        cases["duplicate row"] = (
            duplicate_raw,
            io.digest(duplicate_raw),
            "inconsistent isolated bomb calibration",
            lambda: bomb_phases.measured_stack(()),
        )
        source_mismatch = deepcopy(rows)
        row = next(
            row
            for row in source_mismatch
            if isinstance(row, dict)
            and "joint" in row
            and "body" in row
            and "spark" in row
        )
        row["joint"][1] += 1
        mismatch_raw = b"".join(io.canonical(row) for row in source_mismatch)
        cases["inconsistent contribution"] = (
            mismatch_raw,
            io.digest(mismatch_raw),
            "inconsistent isolated bomb calibration",
            lambda: bomb_phases.shadow_projection({}),
        )
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "geometry.jsonl"
                for name, (data, sha, detail, call) in cases.items():
                    path.write_bytes(data)
                    with self.subTest(case=name):
                        try:
                            with (
                                patch.object(bomb_phases, "_TABLE", path),
                                patch.object(bomb_phases, "_SHA", sha),
                            ):
                                bomb_phases._calibration.cache_clear()
                                with self.assertRaises(ReplayError) as caught:
                                    call()
                                self.assertEqual(
                                    (caught.exception.rule_id, caught.exception.detail),
                                    ("AL-SYS-02", detail),
                                )
                        finally:
                            bomb_phases._calibration.cache_clear()
        finally:
            bomb_phases._calibration.cache_clear()
        self.assertTrue(bomb_phases.body_boxes())
