import json
import unittest

from isaacvision.benchmark import sweep


def round_data(n, *, total=None, wall=1_000_000_000, issue=None, quota=False, paired=100):
    total = n * 100 if total is None else total
    per_worker = total // n
    paired_count = 1000 if paired == 100 else paired
    return {
        "wall_ns": wall,
        "workers": [
            {
                "instance": f"i{i}",
                "attempts": 1000,
                "paired": paired_count,
                "valid": min(per_worker, paired_count),
                "reset_ns": 900_000_000,
                "wait_ns": 900_000_000,
                "failures": 0,
            }
            for i in range(n)
        ],
        "issue": issue,
        "resource_limit": quota,
        "raw_tag": "preserved",
    }


class BenchmarkTests(unittest.TestCase):
    def test_both_sides_of_best_are_checked_and_retest_is_separate(self):
        calls = []
        def run(n):
            calls.append(n)
            return round_data(n, total={1: 60, 2: 200, 3: 351, 4: 340, 8: 280, 16: 240}.get(n, 210))
        report = sweep(run, max_instances=32)
        self.assertEqual(report["best_instances"], 3)
        self.assertEqual(calls.count(3), 6)
        self.assertEqual(report["retest_sps"], 351)

    def test_ordinary_fault_named_quota_cannot_confirm_a_limit(self):
        report = sweep(lambda n: round_data(n, issue="quota" if n == 2 else None), max_instances=4)
        self.assertFalse(report["confirmed"])

    def test_repeated_cpu_saturation_and_recommendation_with_headroom(self):
        def run(n):
            data = round_data(n, total={1: 80, 2: 190, 3: 291, 4: 300}[n])
            data["resources"] = {"cpu_quota_cores": 4, "cpu_usage_ns": n * 1_000_000_000,
                                 "cpu_periods": 10, "cpu_throttled_periods": 9 if n == 4 else 0}
            return data
        report = sweep(run, max_instances=8, repeats=3)
        self.assertTrue(report["confirmed"])
        self.assertEqual(report["best_instances"], 4)
        self.assertEqual(report["recommended_instances"], 3)
    def test_wall_clock_already_includes_reset_and_wait(self):
        report = sweep(lambda n: round_data(n, total=200), max_instances=1, repeats=3)
        self.assertEqual(report["best_sps"], 200.0)

    def test_any_bad_repeat_aborts_and_rechecks_previous_safe_tier(self):
        calls = {}

        def run(n):
            calls[n] = calls.get(n, 0) + 1
            if n == 2 and calls[n] == 2:
                return round_data(n, issue="launch failed")
            return round_data(n)

        report = sweep(run, max_instances=8, repeats=3)
        self.assertFalse(report["confirmed"])
        self.assertGreater(calls[1], 3)
        self.assertEqual(report["recommended_instances"], 1)
        self.assertTrue(any(row["raw"]["issue"] == "launch failed" for row in report["rounds"]))

    def test_pairing_failure_aborts_instead_of_scoring_partial_repeats(self):
        calls = 0

        def run(n):
            nonlocal calls
            calls += 1
            return round_data(n, paired=98 if calls == 5 else 100)

        report = sweep(run, max_instances=4, repeats=3)
        self.assertFalse(report["confirmed"])
        self.assertEqual(report["best_instances"], 1)
        self.assertEqual(calls, 8)  # Failed tier stops immediately; safe tier is rechecked.

    def test_requires_issue_key_and_valid_issue_value(self):
        for value in (
            {"wall_ns": 1, "workers": [], "resource_limit": False},
            {"wall_ns": 1, "workers": [], "issue": 1, "resource_limit": False},
        ):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    sweep(lambda _: value, max_instances=1, repeats=2)

    def test_quota_at_one_does_not_confirm(self):
        report = sweep(
            lambda _: {"wall_ns": 1, "workers": [], "issue": None, "resource_limit": True},
            max_instances=1,
            repeats=2,
        )
        self.assertFalse(report["confirmed"])

    def test_two_higher_non_improvements_and_integer_neighbor_scan(self):
        calls = []

        def run(n):
            calls.append(n)
            return round_data(n, total={1: 100, 2: 300, 4: 250, 8: 200, 16: 150}.get(n, 350))

        report = sweep(run, max_instances=16, repeats=3)
        self.assertTrue(report["confirmed"])
        self.assertTrue(set(range(2, 9)).issubset(calls))
        self.assertEqual(report["best_instances"], 5)
        self.assertEqual(report["recommended_instances"], 5)
        self.assertEqual(report["recommended_sps"], 350.0)

    def test_quota_scans_safe_interval_and_retests_best(self):
        calls = []

        def run(n):
            calls.append(n)
            if n >= 8:
                return {"wall_ns": 0, "workers": [], "issue": None, "resource_limit": True}
            return round_data(n, total=n * 100)

        report = sweep(run, max_instances=16, repeats=3)
        self.assertTrue(report["confirmed"])
        self.assertTrue(set(range(5, 8)).issubset(calls))
        self.assertIn("retest_sps", report)
        self.assertEqual(report["recommended_instances"], report["best_instances"])

    def test_retest_deviation_prevents_confirmation(self):
        counts = {}

        def run(n):
            counts[n] = counts.get(n, 0) + 1
            value = 100 if counts[n] <= 3 else 200
            return round_data(n, total=value)

        report = sweep(run, max_instances=1, repeats=3)
        self.assertFalse(report["confirmed"])
        self.assertIn("retest_sps", report)

    def test_result_is_json_serializable_and_preserves_raw_fields(self):
        report = sweep(lambda n: round_data(n), max_instances=1, repeats=2)
        self.assertEqual(report["rounds"][0]["raw"]["raw_tag"], "preserved")
        json.dumps(report, allow_nan=False)

    def test_rejects_bad_parameters(self):
        for maximum, repeats in [(0, 2), (True, 2), (1, 1), (1, True)]:
            with self.subTest(maximum=maximum, repeats=repeats):
                with self.assertRaises((TypeError, ValueError)):
                    sweep(lambda n: round_data(n), max_instances=maximum, repeats=repeats)
