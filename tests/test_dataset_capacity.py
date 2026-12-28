"""Pure estimate_capacity tests: ceiling math, limits, gaps and strict inputs."""

import math
import unittest

from isaacvision.dataset import capacity, coverage
from isaacvision.dataset.capacity import estimate_capacity

ATTEMPTED = (1_000,) * 7
ACCEPTED = (100, 200, 300, 400, 300, 200, 100)
STORED = tuple(value * 100 for value in ACCEPTED)
REJECTED = tuple((tried - passed) * 10 for tried, passed in zip(ATTEMPTED, ACCEPTED))
ESTIMATED_REJECTED = (
    144_000, 288_000, 429_340, 384_000, 429_340, 288_000, 144_000,
)


def _estimate(**changes):
    values = {
        "attempted": ATTEMPTED, "accepted": ACCEPTED, "stored_bytes": STORED,
        "extra_frames": 16_000, "extra_bytes_per_frame": 50,
        "shared_bytes": 1_000_000, "temporary_peak": 10_000_000_000,
        "elapsed_seconds": 700.0, "rejected_bytes": REJECTED,
    }
    values.update(changes)
    optional = {
        key: values[key] for key in (
            "special_attempted", "special_accepted",
            "room_frames", "room_b_overlap", "rejected_bytes",
            "retained_frames", "retained_bytes",
        ) if key in values
    }
    return estimate_capacity(
        values["attempted"], values["accepted"], values["stored_bytes"],
        extra_frames=values["extra_frames"],
        extra_bytes_per_frame=values["extra_bytes_per_frame"],
        shared_bytes=values["shared_bytes"],
        temporary_peak=values["temporary_peak"],
        elapsed_seconds=values["elapsed_seconds"],
        **optional,
    )


class _EstimateCapacityTests(unittest.TestCase):
    def test_ceiling_estimates_totals_margin_throughput_and_hours(self):
        report = _estimate(shared_bytes=1_000_001)
        self.assertEqual([row["quota"] for row in report["bins"]],
                         [1_600, 7_200, 18_400, 25_600, 18_400, 7_200, 1_600])
        self.assertEqual([row["required_attempts"] for row in report["bins"]],
                         [16_000, 36_000, 61_334, 64_000, 61_334, 36_000, 16_000])
        self.assertEqual([row["estimated_bytes"] for row in report["bins"]],
                         [160_000, 720_000, 1_840_000, 2_560_000,
                          1_840_000, 720_000, 160_000])
        self.assertEqual([row["estimated_rejected_bytes"] for row in report["bins"]],
                         list(ESTIMATED_REJECTED))
        self.assertAlmostEqual(report["bins"][2]["success_rate"], 0.3)
        totals = report["totals"]
        self.assertEqual(totals["quota_frames"], 80_000)
        self.assertEqual(totals["room_quota_frames"], 24_000)
        self.assertEqual(totals["room_b_overlap"], 20_000)
        self.assertEqual(totals["required_extra_frames"], 4_000)
        self.assertEqual(totals["b_union_e_frames"], 84_000)
        self.assertEqual(totals["required_b_attempts"], 290_668)
        self.assertEqual(totals["estimated_b_bytes"], 8_000_000)
        self.assertEqual(totals["estimated_rejected_bytes"], 2_106_680)
        self.assertEqual(totals["extra_bytes"], 800_000)
        self.assertEqual(totals["predicted_sealed_bytes"], 11_906_681)
        self.assertEqual(totals["predicted_sealed_bytes_with_margin"], 13_692_684)
        self.assertEqual(totals["parent_frames"], 96_000)
        self.assertAlmostEqual(totals["throughput_fps"], 1_600 / 700)
        self.assertAlmostEqual(totals["estimated_hours"], 290_668 / 36_000)
        self.assertTrue(report["capacity_within_limits"])
        self.assertFalse(report["training_certified"])
        self.assertEqual(capacity.SPECIAL_TRIAL_COUNTS, (200, 200, 20))
        self.assertEqual(capacity.SPECIAL_ITEMS, ("big_room", "icon", "impact"))
        self.assertEqual(capacity.SPECIAL_TRIAL_POSITIONS, 420)
        self.assertFalse(hasattr(capacity, "SPECIAL_TRIAL_PER_ITEM"))
        self.assertEqual(report["gaps"], {
            "trial.special_420": {"actual": 0, "minimum": 420},
        })

    def test_room_overlap_defaults_to_coverage_minimum_and_checks_extra_frames(self):
        default = _estimate()
        self.assertEqual(default["totals"]["room_quota_frames"],
                         sum(coverage.ROOM_SPLIT_QUOTAS))
        self.assertEqual(default["totals"]["room_b_overlap"],
                         coverage.MIN_REUSED_FRAMES)
        self.assertEqual(default["totals"]["required_extra_frames"],
                         sum(coverage.ROOM_SPLIT_QUOTAS) - coverage.MIN_REUSED_FRAMES)
        self.assertEqual(default["totals"]["b_union_e_frames"],
                         80_000 + sum(coverage.ROOM_SPLIT_QUOTAS) - coverage.MIN_REUSED_FRAMES)
        self.assertTrue(default["capacity_within_limits"])

        missing_overlap = _estimate(extra_frames=0, extra_bytes_per_frame=0)
        self.assertEqual(
            missing_overlap["gaps"]["retention.extra_frames"],
            {"actual": 0, "minimum": 4_000},
        )
        self.assertFalse(missing_overlap["capacity_within_limits"])
        self.assertEqual(missing_overlap["totals"]["required_extra_frames"], 4_000)
        self.assertEqual(missing_overlap["totals"]["b_union_e_frames"], 84_000)

        explicit_full = _estimate(
            extra_frames=0, extra_bytes_per_frame=0, room_b_overlap=24_000,
        )
        self.assertEqual(explicit_full["totals"]["required_extra_frames"], 0)
        self.assertEqual(explicit_full["totals"]["b_union_e_frames"], 80_000)
        self.assertTrue(explicit_full["capacity_within_limits"])
        self.assertNotIn("retention.extra_frames", explicit_full["gaps"])

    def test_extra_frames_must_cover_e_exclusive_lower_bound(self):
        below = _estimate(extra_frames=3_999, room_b_overlap=20_000)
        self.assertEqual(
            below["gaps"]["retention.extra_frames"],
            {"actual": 3_999, "minimum": 4_000},
        )
        self.assertFalse(below["capacity_within_limits"])

        boundary = _estimate(extra_frames=4_000, room_b_overlap=20_000)
        self.assertNotIn("retention.extra_frames", boundary["gaps"])
        self.assertTrue(boundary["capacity_within_limits"])

        higher_below = _estimate(extra_frames=1_999, room_b_overlap=22_000)
        self.assertEqual(
            higher_below["gaps"]["retention.extra_frames"],
            {"actual": 1_999, "minimum": 2_000},
        )
        self.assertEqual(higher_below["totals"]["required_extra_frames"], 2_000)
        self.assertEqual(higher_below["totals"]["b_union_e_frames"], 82_000)
        self.assertFalse(higher_below["capacity_within_limits"])

        higher_boundary = _estimate(extra_frames=2_000, room_b_overlap=22_000)
        self.assertNotIn("retention.extra_frames", higher_boundary["gaps"])
        self.assertTrue(higher_boundary["capacity_within_limits"])

    def test_uncapped_room_winners_are_counted_even_when_their_b_is_withheld(self):
        base = {"room_frames": 82_721, "room_b_overlap": 80_000,
                "retained_frames": 4_376, "retained_bytes": 2_346_644_401}
        too_few = _estimate(**base, extra_frames=2_720)
        self.assertFalse(too_few["capacity_within_limits"])
        self.assertEqual(too_few["gaps"]["retention.extra_frames"], {"actual": 2720, "minimum": 2721})
        report = _estimate(**base, extra_frames=14_235)
        totals = report["totals"]
        self.assertEqual(totals["room_quota_frames"], 24_000)
        self.assertEqual(totals["room_frames"], 82_721)
        self.assertEqual(totals["required_reused_frames"], 68_935)
        self.assertEqual(totals["b_union_e_frames"], 82_721)
        self.assertEqual(totals["required_extra_frames"], 2_721)
        self.assertEqual(totals["extra_bytes"], 14_235 * 50)
        self.assertEqual(totals["combined_parent_frames"], 98_611)
        self.assertTrue(report["capacity_within_limits"])
        self.assertFalse(report["training_certified"])

    def test_room_overlap_must_allow_the_three_way_minimum_and_fit_both_views(self):
        for n, shared in ((24_001, 20_001), (96_000, 80_000)):
            with self.subTest(rooms=n):
                report = _estimate(room_frames=n, room_b_overlap=shared, extra_frames=n - shared)
                self.assertEqual(report["totals"]["required_reused_frames"], shared)
                self.assertTrue(report["capacity_within_limits"])
                with self.assertRaisesRegex(ValueError, "room_b_overlap"):
                    _estimate(room_frames=n, room_b_overlap=shared - 1)
        for n, shared in ((23_999, 20_000), (24_000.0, 20_000), (True, 20_000),
                          (24_001, 24_002), (96_001, 80_000)):
            with self.subTest(rooms=n, overlap=shared), self.assertRaisesRegex(ValueError, "room_"):
                _estimate(room_frames=n, room_b_overlap=shared)

    def test_rejected_bytes_missing_with_failures_reports_gap_and_blocks_totals(self):
        report = _estimate(rejected_bytes=None)
        self.assertFalse(report["capacity_within_limits"])
        self.assertFalse(report["training_certified"])
        self.assertEqual(report["gaps"]["estimate.rejected_bytes"],
                         {"actual": 0, "minimum": 1})
        self.assertIsNone(report["totals"]["estimated_rejected_bytes"])
        self.assertIsNone(report["totals"]["predicted_sealed_bytes"])
        self.assertIsNone(report["totals"]["predicted_sealed_bytes_with_margin"])
        self.assertEqual(report["totals"]["estimated_b_bytes"], 8_000_000)
        self.assertEqual(report["totals"]["required_b_attempts"], 290_668)
        self.assertIsNone(report["bins"][0]["rejected_bytes"])
        self.assertIsNone(report["bins"][0]["estimated_rejected_bytes"])

    def test_rejected_bytes_extrapolate_with_ceiling_per_bin(self):
        rejected = (5, *REJECTED[1:])
        report = _estimate(
            attempted=(7, *ATTEMPTED[1:]),
            accepted=(3, *ACCEPTED[1:]),
            stored_bytes=(300, *STORED[1:]),
            rejected_bytes=rejected,
        )
        self.assertEqual(report["bins"][0]["rejected_attempts"], 4)
        self.assertEqual(report["bins"][0]["rejected_bytes"], 5)
        self.assertEqual(report["bins"][0]["required_attempts"], 3_734)
        self.assertEqual(report["bins"][0]["estimated_rejected_bytes"], 2_668)
        self.assertEqual(report["totals"]["estimated_rejected_bytes"], 1_965_348)
        self.assertEqual(
            report["totals"]["predicted_sealed_bytes"],
            8_000_000 + 1_965_348 + 800_000 + 1_000_000,
        )
        self.assertEqual(
            report["totals"]["predicted_sealed_bytes_with_margin"],
            (report["totals"]["predicted_sealed_bytes"] * 115 + 99) // 100,
        )

    def test_zero_success_and_under_trial_report_gaps_not_certification(self):
        report = _estimate(
            attempted=(199, 300, 300, 300, 300, 300, 300),
            accepted=(10, 0, 30, 40, 30, 20, 10),
            stored_bytes=(1_000, 0, 3_000, 4_000, 3_000, 2_000, 1_000),
        )
        self.assertIsNone(report["bins"][1]["required_attempts"])
        self.assertIsNone(report["bins"][1]["estimated_bytes"])
        self.assertIsNone(report["bins"][1]["estimated_rejected_bytes"])
        self.assertIsNone(report["totals"]["required_b_attempts"])
        self.assertIsNone(report["totals"]["estimated_b_bytes"])
        self.assertIsNone(report["totals"]["estimated_rejected_bytes"])
        self.assertIsNone(report["totals"]["predicted_sealed_bytes"])
        self.assertIsNone(report["totals"]["predicted_sealed_bytes_with_margin"])
        self.assertIsNone(report["totals"]["estimated_hours"])
        self.assertFalse(report["capacity_within_limits"])
        self.assertFalse(report["training_certified"])
        self.assertEqual(report["gaps"]["trial.bin0"], {"actual": 199, "minimum": 200})
        self.assertEqual(report["gaps"]["success.bin1"], {"actual": 0, "minimum": 1})
        self.assertIn("trial.special_420", report["gaps"])
        self.assertNotIn("success.bin0", report["gaps"])

    def test_limits_allow_exact_boundary_and_flag_one_byte_or_frame_over(self):
        shared = 156_511_612_450
        allowed = _estimate(
            extra_frames=20_000, extra_bytes_per_frame=1, shared_bytes=shared,
            temporary_peak=20_000_000_000,
        )
        self.assertEqual(allowed["totals"]["predicted_sealed_bytes_with_margin"], 180_000_000_000)
        self.assertEqual(allowed["totals"]["parent_frames"], 100_000)
        self.assertTrue(allowed["capacity_within_limits"])
        self.assertEqual(allowed["gaps"], {"trial.special_420": {"actual": 0, "minimum": 420}})

        report = _estimate(
            extra_frames=20_001, extra_bytes_per_frame=1, shared_bytes=shared + 1,
            temporary_peak=20_000_000_001,
        )
        self.assertFalse(report["capacity_within_limits"])
        self.assertEqual(report["gaps"]["storage.sealed_bytes_with_margin"],
                         {"actual": 180_000_000_002, "maximum": 180_000_000_000})
        self.assertEqual(report["gaps"]["storage.temporary_peak"],
                         {"actual": 20_000_000_001, "maximum": 20_000_000_000})
        self.assertEqual(report["gaps"]["retention.parent_frames"],
                         {"actual": 100_001, "maximum": 100_000})

    def test_nonzero_extra_frames_with_zero_rate_blocks_capacity(self):
        report = _estimate(extra_frames=16_000, extra_bytes_per_frame=0)
        self.assertFalse(report["capacity_within_limits"])
        self.assertFalse(report["training_certified"])
        self.assertIsNone(report["totals"]["predicted_sealed_bytes"])
        self.assertIsNone(report["totals"]["predicted_sealed_bytes_with_margin"])
        self.assertEqual(report["totals"]["estimated_b_bytes"], 8_000_000)
        self.assertEqual(report["gaps"]["estimate.extra_bytes_per_frame"],
                         {"actual": 0, "minimum": 1})

        zero_extra = _estimate(
            extra_frames=0, extra_bytes_per_frame=0, room_b_overlap=24_000,
        )
        self.assertTrue(zero_extra["capacity_within_limits"])
        self.assertEqual(zero_extra["gaps"],
                         {"trial.special_420": {"actual": 0, "minimum": 420}})

    def test_supplied_special_results_report_under_trial_and_zero_success_gaps(self):
        report = _estimate(
            special_attempted=(199, 200, 0),
            special_accepted=(10, 0, 0),
        )
        self.assertEqual(report["special"]["impact"],
                         {"attempted": 0, "accepted": 0, "success_rate": None})
        self.assertEqual(report["gaps"]["trial.special.big_room"],
                         {"actual": 199, "minimum": 200})
        self.assertEqual(report["gaps"]["success.special.icon"],
                         {"actual": 0, "minimum": 1})
        self.assertEqual(report["gaps"]["trial.special.impact"],
                         {"actual": 0, "minimum": 20})
        self.assertEqual(report["gaps"]["success.special.impact"],
                         {"actual": 0, "minimum": 1})
        self.assertNotIn("success.special.big_room", report["gaps"])
        self.assertNotIn("trial.special.icon", report["gaps"])

    def test_special_minima_are_checked_per_item_at_exact_boundary(self):
        boundary = _estimate(
            special_attempted=(200, 200, 20),
            special_accepted=(1, 1, 1),
        )
        self.assertEqual(boundary["gaps"], {})
        self.assertTrue(boundary["capacity_within_limits"])
        self.assertFalse(boundary["training_certified"])
        self.assertEqual(
            {item: row["attempted"] for item, row in boundary["special"].items()},
            {"big_room": 200, "icon": 200, "impact": 20},
        )

        below = _estimate(
            special_attempted=(199, 200, 19),
            special_accepted=(1, 1, 1),
        )
        self.assertEqual(below["gaps"], {
            "trial.special.big_room": {"actual": 199, "minimum": 200},
            "trial.special.impact": {"actual": 19, "minimum": 20},
        })
        self.assertTrue(below["capacity_within_limits"])
        self.assertNotIn("trial.special.icon", below["gaps"])
        self.assertNotIn("success.special.big_room", below["gaps"])
        self.assertNotIn("success.special.icon", below["gaps"])
        self.assertNotIn("success.special.impact", below["gaps"])

    def test_retained_history_is_added_separately_without_margin_or_offset(self):
        baseline = _estimate()
        report = _estimate(retained_frames=4_000, retained_bytes=2_000_000)
        totals = report["totals"]
        base_totals = baseline["totals"]
        self.assertEqual((totals["retained_frames"], totals["retained_bytes"]),
                         (4_000, 2_000_000))
        self.assertEqual(totals["parent_frames"], base_totals["parent_frames"])
        self.assertEqual(totals["combined_parent_frames"], 100_000)
        self.assertEqual(
            totals["predicted_sealed_bytes_with_margin"],
            base_totals["predicted_sealed_bytes_with_margin"],
        )
        self.assertEqual(
            totals["combined_sealed_bytes_with_margin"],
            base_totals["predicted_sealed_bytes_with_margin"] + 2_000_000,
        )
        self.assertNotEqual(
            totals["combined_sealed_bytes_with_margin"],
            (base_totals["predicted_sealed_bytes"] + 2_000_000) * 115 // 100,
        )
        for key in ("extra_frames", "required_extra_frames", "quota_frames",
                    "required_b_attempts"):
            self.assertEqual(totals[key], base_totals[key])
        self.assertTrue(report["capacity_within_limits"])
        self.assertEqual(report["gaps"], baseline["gaps"])

        zero = _estimate(retained_frames=0, retained_bytes=0)
        self.assertEqual(zero["totals"]["combined_parent_frames"],
                         base_totals["parent_frames"])
        self.assertEqual(zero["totals"]["combined_sealed_bytes_with_margin"],
                         base_totals["predicted_sealed_bytes_with_margin"])
        self.assertTrue(zero["capacity_within_limits"])

    def test_retained_history_uses_combined_totals_for_limits_and_gaps(self):
        shared = 156_511_612_450
        exact = _estimate(
            extra_frames=20_000, extra_bytes_per_frame=1, shared_bytes=shared,
            retained_frames=0, retained_bytes=0, temporary_peak=20_000_000_000,
        )
        self.assertEqual(exact["totals"]["combined_parent_frames"], 100_000)
        self.assertEqual(exact["totals"]["combined_sealed_bytes_with_margin"], 180_000_000_000)
        self.assertTrue(exact["capacity_within_limits"])
        over = _estimate(
            extra_frames=20_000, extra_bytes_per_frame=1, shared_bytes=shared,
            retained_frames=1, retained_bytes=1,
        )
        self.assertEqual(over["totals"]["combined_parent_frames"], 100_001)
        self.assertFalse(over["capacity_within_limits"])
        self.assertEqual(over["gaps"]["storage.sealed_bytes_with_margin"],
                         {"actual": 180_000_000_001, "maximum": 180_000_000_000})
        self.assertEqual(over["gaps"]["retention.parent_frames"],
                         {"actual": 100_001, "maximum": 100_000})

    def test_rejects_invalid_retained_history_pair(self):
        bad_cases = [
            {"retained_frames": 0},
            {"retained_bytes": 0},
            {"retained_frames": None, "retained_bytes": 0},
            {"retained_frames": -1, "retained_bytes": 0},
            {"retained_frames": 0, "retained_bytes": False},
            {"retained_frames": 1.0, "retained_bytes": 0},
            {"retained_frames": "0", "retained_bytes": 0},
        ]
        for changes in bad_cases:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                _estimate(**changes)

    def test_rejects_invalid_special_inputs(self):
        bad_cases = [
            {"special_attempted": (200, 200, 200)},
            {"special_accepted": (20, 20, 20)},
            {"special_attempted": (200, 200), "special_accepted": (20, 20)},
            {"special_attempted": (200, 200, 200), "special_accepted": (20, True, 20)},
            {"special_attempted": (200, 200, -1), "special_accepted": (20, 20, 0)},
            {"special_attempted": (200, 200, 20), "special_accepted": (20, 20, 21)},
            {"special_attempted": (200, 200, 200), "special_accepted": (20, 201, 20)},
        ]
        for changes in bad_cases:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                _estimate(**changes)

    def test_rejects_invalid_room_overlap_and_rejected_bytes(self):
        bad_cases = [
            {"room_b_overlap": None},
            {"room_b_overlap": 19_999},
            {"room_b_overlap": 24_001},
            {"room_b_overlap": True},
            {"rejected_bytes": REJECTED[:-1]},
            {"rejected_bytes": (True,) * 7},
            {"rejected_bytes": (1.0,) * 7},
            {"attempted": (100,) * 7, "accepted": (100,) * 7,
             "stored_bytes": (10_000,) * 7, "rejected_bytes": (1, 0, 0, 0, 0, 0, 0)},
            {"rejected_bytes": (0,) * 7},
        ]
        for changes in bad_cases:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                _estimate(**changes)

    def test_rejects_bad_shapes_types_counts_byte_consistency_and_time(self):
        bad_cases = [
            {"attempted": ATTEMPTED[:-1]},
            {"stored_bytes": "0000000"},
            {"attempted": (True,) * 7},
            {"stored_bytes": (-1,) * 7},
            {"accepted": (1001, 0, 0, 0, 0, 0, 0),
             "stored_bytes": (100, 0, 0, 0, 0, 0, 0)},
            {"accepted": (0,) * 7, "stored_bytes": (0, 1, 0, 0, 0, 0, 0)},
            {"extra_frames": -1},
            {"extra_bytes_per_frame": 1.5},
            {"temporary_peak": 0},
            {"elapsed_seconds": 0},
            {"elapsed_seconds": math.nan},
            {"elapsed_seconds": math.inf},
            {"elapsed_seconds": True},
        ]
        for changes in bad_cases:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                _estimate(**changes)
