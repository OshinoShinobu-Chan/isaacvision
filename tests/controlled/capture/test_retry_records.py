from unittest.mock import patch

from isaacvision.controlled.capture import runner
from isaacvision.controlled.io import canonical, decode, digest
from tests.controlled.capture.test_runner import _RunnerFixture


class _RetryRecordTests(_RunnerFixture):
    def setUp(self):
        super().setUp()
        self.fail_once = set()
        self.grab.side_effect = self.try_grab

    def try_grab(self, _, __, row):
        key = row["episode_id"]
        if key in self.fail_once:
            self.fail_once.remove(key)
            raise ValueError("transient capture failure")
        return (key,)

    def sealed(self, name, *, retry=False):
        if retry:
            self.fail_once.add(self.rows[0]["episode_id"])
        result = runner.collect(self.recipe, self.output, name, self.game, self.root / "wine",
                                scratch=self.scratch, port=None)
        self.assertEqual(result["state"], "completed")
        return self.output / name

    def write_error(self, run, key, attempt, *, filename=None, **overrides):
        error = {"episode_id": key, "attempt": attempt, "worker": 1,
                 "type": "ValueError", "message": "failed"} | overrides
        (run / "errors" / (filename or f"{key}-{attempt}.json")).write_bytes(canonical(error))

    def assert_rejected(self, run, peer):
        with self.assertRaises(ValueError):
            runner.verify_run(run, self.recipe)
        with self.assertRaises(ValueError):
            runner.compare(run, peer, self.recipe)

    def test_sealed_valid_retries_pass_verify_and_compare(self):
        first = self.sealed("first", retry=True)
        second = self.sealed("second", retry=True)
        record = first / "errors" / f"{self.rows[0]['episode_id']}-1.json"
        seal = decode((first / "seal.json").read_bytes())
        self.assertEqual(seal["failure_count"], 1)
        self.assertEqual(seal["failures_sha256"], digest(canonical([record.name, digest(record.read_bytes())])))
        self.assertEqual(runner.verify_run(first, self.recipe), {
            "plan_id": self.plan_id, "verified": 2, "missing": 0,
            "double_replayed_now": 0, "training_eligible": False})
        report = runner.compare(first, second, self.recipe)
        self.assertEqual((report["compared"], report["scene_mismatches"], report["pixel_differences"]),
                         (2, [], 0))

    def test_captured_episode_with_three_failures_is_rejected(self):
        run, peer = self.sealed("run"), self.sealed("peer")
        key = self.rows[0]["episode_id"]
        for attempt in (1, 2, 3):
            self.write_error(run, key, attempt)
        self.assert_rejected(run, peer)

    def test_out_of_order_or_missing_failure_numbers_are_rejected(self):
        run, peer = self.sealed("run"), self.sealed("peer")
        key = self.rows[0]["episode_id"]
        errors = run / "errors"
        self.write_error(run, key, 2)
        self.assert_rejected(run, peer)
        (errors / f"{key}-2.json").unlink()
        self.write_error(run, key, 1)
        self.write_error(run, key, 3)
        self.assert_rejected(run, peer)

    def test_wrong_failure_type_or_task_is_rejected(self):
        run, peer = self.sealed("run"), self.sealed("peer")
        key = self.rows[0]["episode_id"]
        errors = run / "errors"
        self.write_error(run, key, 1, type=7)
        self.assert_rejected(run, peer)
        (errors / f"{key}-1.json").unlink()
        self.write_error(run, key, 1, type="")
        self.assert_rejected(run, peer)
        (errors / f"{key}-1.json").unlink()
        unknown = "f" * 64
        self.write_error(run, unknown, 1)
        self.assert_rejected(run, peer)
        (errors / f"{unknown}-1.json").unlink()
        self.write_error(run, key, 1, filename=f"{self.rows[1]['episode_id']}-1.json")
        self.assert_rejected(run, peer)

    def test_deleting_or_replacing_sealed_failure_record_is_rejected(self):
        run, peer = self.sealed("run", retry=True), self.sealed("peer", retry=True)
        record = run / "errors" / f"{self.rows[0]['episode_id']}-1.json"
        original = record.read_bytes()
        self.assertEqual(runner.verify_run(run, self.recipe)["verified"], 2)
        record.unlink()
        self.assert_rejected(run, peer)
        record.write_bytes(original)
        self.assertEqual(runner.verify_run(run, self.recipe)["verified"], 2)
        record.write_bytes(canonical(decode(original) | {"message": "replaced failure"}))
        self.assert_rejected(run, peer)
        record.write_bytes(original)
        self.assertEqual(runner.verify_run(run, self.recipe)["verified"], 2)

    def test_compare_rejects_tampered_second_run(self):
        first, second = self.sealed("first", retry=True), self.sealed("second", retry=True)
        record = second / "errors" / f"{self.rows[0]['episode_id']}-1.json"
        record.write_bytes(canonical(decode(record.read_bytes()) | {"type": "RuntimeError"}))
        with self.assertRaises(ValueError):
            runner.compare(first, second, self.recipe)

    def test_failure_count_and_digest_are_typed_and_required_even_if_zero(self):
        first, other = self.sealed("first"), self.sealed("other", retry=True)
        for run, value in ((first, 0), (other, 1)):
            path = run / "seal.json"
            raw = path.read_bytes()
            seal = decode(raw)
            for replacement in (bool(value), float(value), str(value), None):
                with self.subTest(value=value, replacement=replacement):
                    path.write_bytes(canonical(seal | {"failure_count": replacement}))
                    with self.assertRaisesRegex(ValueError, "failure records"):
                        runner.verify_run(run, self.recipe)
            for key in ("failures_sha256", "failure_count"):
                path.write_bytes(canonical({k: v for k, v in seal.items() if k != key}))
                with self.assertRaisesRegex(ValueError, "failure records"):
                    runner.verify_run(run, self.recipe)
            path.write_bytes(raw)
            self.assertEqual(runner.verify_run(run, self.recipe)["verified"], 2)

    def test_record_changed_while_collecting_prevents_publication(self):
        finish = runner._Coordinator._finish

        def replace_log(coordinator):
            self.write_error(coordinator.run, self.rows[0]["episode_id"], 1, message="replacement")
            finish(coordinator)

        with patch.object(runner._Coordinator, "_finish", replace_log), \
                self.assertRaisesRegex(ValueError, "failure records changed"):
            self.sealed("run", retry=True)
        self.assertFalse((self.output / "run" / "seal.json").exists())
        self.assertFalse((self.output / "run" / "selection.lock.jsonl").exists())
