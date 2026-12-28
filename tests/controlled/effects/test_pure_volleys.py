"""Independent tick-8 projectile calibration, ablation and rejection controls."""

from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from isaacvision.controlled import io
from isaacvision.controlled.effects import (
    effect_stacks,
    projectile_templates,
    pure_volleys,
)
from isaacvision.controlled.planning import recipe
from isaacvision.controlled.review import audit
from isaacvision.dataset.replay import ReplayError

_TABLE = recipe.ROOT / "configs/controlled/pure-shot-geometry.jsonl"
_CASES = {1: (2, 5), 2: (8, 11), 3: (16, 19), 4: (30, 33), 5: (50, 53), 6: (80, 83),
          41: (32, 35), 42: (51, 54)}


class _PureTableTests(TestCase):
    def test_pinned_samples_independently_reproduce_every_bare_effect_control(self):
        raw = io.read(_TABLE)
        self.assertEqual(io.digest(raw), "f95e7b348fa1b0a0c585f4441df7286890404ddb68cc64a31ccb91a5cce9ff78")
        self.assertEqual(audit.rule_versions()[_TABLE.name], io.digest(raw))
        rows = [io.decode(line) for line in raw.splitlines()]
        self.assertEqual([r["shots"] for r in rows], [n for n, _ in _CASES.values()])
        self.assertEqual({r["shots"]: r["rgb"] for r in rows},
                         {r.shots: r.bare for r in effect_stacks.measurements().values()})
        self.assertTrue({r["stack"] for r in rows}.isdisjoint(effect_stacks.measurements()))

    def test_record_integrity_and_scalar_types(self):
        rows = [io.decode(line) for line in io.read(_TABLE).splitlines()]
        with TemporaryDirectory() as folder, patch.object(pure_volleys, "_TABLE", Path(folder) / "table"):
            table = pure_volleys._TABLE
            table.write_bytes(io.read(_TABLE))
            self.assertEqual(len(pure_volleys.measurements()), len(_CASES))
            table.write_bytes(table.read_bytes()[:-1])
            with self.assertRaises(ReplayError):
                pure_volleys.measurements()
            for edit in ({"shots": 2.}, {"stack": rows[1]["stack"]}, {"world": rows[1]["world"]},
                         {"sources": None}, {"materials": "1" * 64}, {"extra": False}):
                raw = b"".join(io.canonical(r) for r in [rows[0] | edit, *rows[1:]])
                table.write_bytes(raw)
                with self.subTest(edit=edit), patch.object(pure_volleys, "_PIN", io.digest(raw)), \
                        self.assertRaises(ReplayError):
                    pure_volleys.measurements()

    def test_origin_predicates_do_not_leak_between_branches(self):
        for frame in range(6):
            for gap in range(15, 33):
                match = partial(projectile_templates.origin_matches, [10, 10, 74, 74], frame, 21., (42 + gap) / 2)
                self.assertEqual(match(pure=True), frame == 2 and gap in (25, 26, 27))
                self.assertFalse(match(pure=True, effect=True))
                self.assertFalse(match(pure=True, mixed=True))
                self.assertFalse(match(pure=1))
                if frame == 2:
                    self.assertEqual(match(), gap in (29, 30))
