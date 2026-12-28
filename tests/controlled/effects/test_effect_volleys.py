from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from isaacvision.controlled import io
from isaacvision.controlled.effects import (
    effect_stacks,
    effect_volleys,
    landing_templates,
    target_templates,
)
from isaacvision.dataset.coverage import WORLD_LANES
from isaacvision.dataset.replay import ReplayError

_GROUPS = (
    ((30, "indicator"), (2, 8, 16, 30, 50, 80), (8, 9, 10, 11, 12, 13)),
    ((153, "indicator"), (2, 8, 16, 30, 50, 80), (15, 16, 17, 18, 19, 20)),
    ((29, "landing_shadows"), (2, 8, 16, 30, 50, 80), (22, 23, 24, 25, 26, 27)),
    ((29, "landing_shadows"), (2, 8, 16, 30, 50, 80), (29, 30, 31, 32, 33, 34)),
    ((22, "creeps"), (2, 16, 32, 51, 80), (36, 37, 38, 39, 40)),
)
_VALID = {frame: (variant, lane, shots) for (variant, lane), counts, frames in _GROUPS
          for shots, frame in zip(counts, frames, strict=True)}


class _CalibrationTests(TestCase):
    def _load(self, payload, pin):
        with (TemporaryDirectory() as folder,
              patch.object(effect_stacks, "_TABLE", Path(folder) / "table.jsonl"),
              patch.object(effect_stacks, "_PIN", pin)):
            path = effect_stacks._TABLE
            path.write_bytes(payload)
            effect_stacks.measurements.cache_clear()
            try:
                return effect_stacks.measurements()
            finally:
                effect_stacks.measurements.cache_clear()

    def test_environment_rechecks_disk_after_a_successful_cached_lookup(self):
        raw = io.read(effect_stacks._TABLE)
        with TemporaryDirectory() as folder, patch.object(effect_stacks, "_TABLE", Path(folder) / "table.jsonl"):
            effect_stacks._TABLE.write_bytes(raw)
            self.assertTrue(effect_stacks.measurements())
            self.assertEqual(effect_stacks.calibration_pin(), io.digest(raw))
            effect_stacks._TABLE.write_bytes(raw[:-1])
            with self.assertRaisesRegex(ValueError, "unverified effect volley calibration"):
                effect_stacks.calibration_pin()

    def test_pinned_table_is_complete_and_ordered(self):
        rows = [io.decode(line) for line in io.read(effect_stacks._TABLE).splitlines()]
        table = effect_stacks.measurements()
        self.assertEqual((len(rows), len(table), len({r["stack"] for r in rows})), (len(_VALID), len(_VALID), len(rows)))
        self.assertEqual([(v.lane, v.variant, v.shots) for v in table.values()],
                         [(lane, variant, shots) for variant, lane, shots in _VALID.values()])

    def test_geometry_must_bind_to_the_same_typed_calibration(self):
        lanes = {lane: [] for lane in WORLD_LANES}
        lanes.update(player=[(399, 308, 455, 374)], indicator=[(557, 339, 611, 375)],
                     projectile=[(142, 66, 166, 90), (169, 66, 193, 90)])
        original, other, *_ = effect_stacks.measurements().values()
        effect_volleys.check_geometry(lanes, [])
        effect_stacks.measurements.cache_clear()
        effect_volleys.check_geometry(lanes, None, volley=original)
        for invalid in (SimpleNamespace(world=original.world), replace(original, shots=2.),
                        replace(original, lane="creeps"), replace(other, world=original.world), {}, other):
            with self.subTest(volley=invalid), self.assertRaisesRegex(ReplayError, "AL-ENU-01"):
                effect_volleys.check_geometry(lanes, None, volley=invalid)
        for invalid in (False, 0, {}, (), [float("nan")]):
            with self.subTest(components=invalid), self.assertRaisesRegex(ReplayError, "AL-ENU-01"):
                effect_volleys.check_geometry(lanes, invalid)
        lanes["projectile"].pop()
        forged = replace(original, world=io.digest(io.canonical(lanes)))
        with self.assertRaisesRegex(ReplayError, "AL-ENU-01"):
            effect_volleys.check_geometry(lanes, None, volley=forged)

    def test_standalone_effects_require_an_empty_control_tuple(self):
        for module, count in ((target_templates, 5), (landing_templates, 7)):
            for value in (False, 0, None, {}, []):
                with (self.subTest(effect=module.__name__, shots=value),
                      patch.object(module, "match", side_effect=AssertionError("accepted malformed controls")),
                      self.assertRaisesRegex(ReplayError, "AL-ENU-01")):
                    module.measure(*([None] * count), shots=value)

    def test_rehashed_calibration_tampering_still_rejects(self):
        raw = io.read(effect_stacks._TABLE)
        rows = [io.decode(line) for line in raw.splitlines()]
        with self.assertRaises(ValueError):
            self._load(raw, "0" * 64)

        def tamper(change):
            copy = deepcopy(rows)
            changed = change(copy)
            return changed if type(changed) is bytes else b"".join(map(io.canonical, copy))

        def duplicate_key(r):
            line, *rest = raw.splitlines()
            return b"\n".join((line[:-1] + b',"stack":"' + r[0]["stack"].encode() + b'"}', *rest)) + b"\n"

        def put(index, **values):
            return lambda r: r[index].update(values)

        cases = {
            "duplicate stack": lambda r: r[1].update(stack=r[0]["stack"]), "duplicate key": duplicate_key,
            "short table": lambda r: r.pop(), "extra row": lambda r: r.append(deepcopy(r[-1])),
            "missing field": lambda r: r[0].pop("world"), "extra field": put(0, extra=0),
            "nonstring hash": put(0, stack=0), "nonhex hash": put(0, stack=rows[0]["stack"].upper()),
            "bool variant": put(0, variant=True), "float shots": put(0, shots=2.0), "wrong count": put(0, shots=3),
            "control conflict": lambda r: r[1].update(control=r[7]["control"]),
            "pool control": put(7, control=effect_stacks.POOL_CONTROL),
            "clean conflict": put(1, clean="0" * 64), "shared clean": put(7, clean=rows[0]["clean"]),
            "shared bare": put(1, bare=rows[0]["bare"]), "shared world": put(1, world=rows[0]["world"]),
            "stack equals control": put(0, stack=rows[0]["control"]),
            "reused group": lambda r: r[7].update(control=r[0]["control"], clean=r[0]["clean"]),
        }
        for name, change in cases.items():
            payload = tamper(change)
            with self.subTest(case=name), self.assertRaises(ValueError):
                self._load(payload, io.digest(payload))
