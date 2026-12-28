"""The same two independent restores serve all audited task projections."""

import tempfile
from contextlib import closing
from copy import deepcopy
from pathlib import Path
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

from isaacvision.controlled import __main__ as cli
from isaacvision.controlled.review import audit, task_batch
from isaacvision.dataset.replay import (
    ReplayError,
    ReplayRegistration,
    ReplayRegistry,
    TaskRule,
)
from tests.controlled.world.test_basic_world import _proof
from tests.test_dataset_replay import _Backend, _required, _value_labeler
from tests.test_dataset_source import _Fixture


def _diagnostics(evidence, replay):
    return {"groups": {g.id: int(replay.ablate(g.id)[1].sum()) for g in replay.inventory}}


class _OrderedAuditTests(TestCase):
    def test_parallel_completion_preserves_order_and_bounds_open_work(self):
        done = Event()
        dispatched = []

        def jobs():
            for i in range(100):
                dispatched.append(i)
                yield i

        def work(i):
            if i == 1:
                done.set()
            elif i == 0:
                self.assertTrue(done.wait(timeout=5), "second job failed to start")
            return i

        with closing(audit._ordered(work, jobs(), 2)) as checks:
            self.assertEqual(next(checks), 0)
            self.assertLessEqual(len(dispatched), 4)
            self.assertEqual(list(checks), list(range(1, 100)))
        self.assertEqual(list(audit._ordered(work, range(5), 1)), list(range(5)))

    def test_failed_worker_aborts_and_releases_in_flight_checks(self):
        started, failed, released = Event(), Event(), Event()

        def work(i):
            if i == 0:
                self.assertTrue(started.wait(timeout=5))
                failed.set()
                raise ReplayError("AL-FRM-01", "changed evidence")
            started.set()
            self.assertTrue(failed.wait(timeout=5))
            released.set()
            return i

        with self.assertRaisesRegex(ReplayError, "changed evidence"):
            list(audit._ordered(work, range(3), 2))
        self.assertTrue(released.is_set())

    def test_worker_bounds_before_preflight_and_cli_default(self):
        args = ["audit", "plan", "run", "--report", "report"]
        self.assertEqual(cli._parser().parse_args(args).workers, 1)
        self.assertEqual(cli._parser().parse_args([*args, "--workers", "8"]).workers, 8)
        with patch.object(audit, "verified_inputs", side_effect=AssertionError("preflight started")):
            for workers in (True, 0, 9, 2.0):
                with self.subTest(workers=workers), self.assertRaises(ValueError):
                    audit.audit_run(*([Path(".")] * 5), workers=workers)


class _BundleTests(TestCase):
    def setUp(self):
        f = _Fixture(Path(self.enterContext(tempfile.TemporaryDirectory())), frames=1)
        self.fixture = f
        self.backend = _Backend()
        self.registry = ReplayRegistry([ReplayRegistration(
            f.backend, f.version, f.manifest["environment_sha256"], f.origin, f.width, f.height,
            self.backend, {})])
        self.rules = {task_batch.SCREEN: TaskRule(_value_labeler, _required)}
        self.prove = Mock(side_effect=ReplayError("AL-ENU-01", "unknown composition"))

    def check(self, **changes):
        return audit._audit_frame(self.fixture.root, self.fixture.rows[0] | changes, self.registry,
                                  _diagnostics, self.rules, self.prove)

    def test_rejections_preserve_checked_parent_and_common_transcript(self):
        result = self.check()
        self.assertEqual(self.backend.restores, self.backend.released)
        self.assertEqual(self.backend.restores, 2)
        self.assertEqual(self.prove.call_count, 2)
        self.assertEqual(result["tasks"][task_batch.SCREEN]["replay_sha256"], result["replay_sha256"])
        self.assertEqual(result["tasks"]["TG-B-WORLD"]["status"], "rejected")
        self.assertNotIn("world_load", result)
        self.assertFalse(result["training_eligible"])

    def test_frame_and_pixels_must_belong_to_sealed_selection(self):
        for field in ("pixels_sha256", "frame_uid"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "pixels changed"):
                self.check(**{field: "f"*64})
        self.assertEqual(self.backend.restores, self.backend.released)

    def test_no_shared_labeler_or_mutation_even_on_a_rejected_task(self):
        self.rules[task_batch.SCREEN] = TaskRule(Mock(return_value=_value_labeler()), _required)
        with self.assertRaisesRegex(ReplayError, "reused task labeler"):
            self.check()

        def mutate(evidence, replay):
            evidence.snapshot["draw_groups"].clear()
            raise ReplayError("AL-SCR-01", "veto")

        self.rules[task_batch.SCREEN] = TaskRule(lambda: mutate, _required)
        with self.assertRaisesRegex(ReplayError, "changed sealed"):
            self.check()
        self.assertEqual(self.backend.restores, self.backend.released)

    def test_render_failure_or_disagreement_cannot_become_an_empty_inventory(self):
        self.prove.side_effect = ReplayError("AL-RPL-02", "ablation failed")
        with self.assertRaisesRegex(ReplayError, "ablation failed"):
            self.check()
        self.prove.side_effect = [ReplayError("AL-ENU-01", str(i)) for i in range(2)]
        with self.assertRaisesRegex(ReplayError, "independent attribution"):
            self.check()
        self.assertEqual(self.backend.restores, self.backend.released)

    def test_measurements_are_independent_per_validator_and_frame(self):
        first, second = _proof(), _proof(True)
        prove = Mock(side_effect=[first, second])
        e, r = object(), object()
        rules = task_batch.shared_rules(prove, e, r)
        world = rules["TG-B-WORLD"]
        result = world.new_labeler()(e, r)
        rules["TG-5-NEUTRAL"].new_labeler()(e, r)
        self.assertEqual(prove.call_count, 1)
        with self.assertRaisesRegex(ReplayError, "disagree"):
            world.validator(e, r, deepcopy(result))
        self.assertEqual(prove.call_count, 2)
        for args in ((object(), r), (e, object())):
            with self.assertRaisesRegex(ReplayError, "another frame"):
                world.new_labeler()(*args)
