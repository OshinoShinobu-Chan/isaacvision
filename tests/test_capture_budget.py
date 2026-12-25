"""Unit tests for the per-run capture budget controller."""

from __future__ import annotations

import unittest

from isaacvision.capture.budget import RunBudget

HUGE_FREE = 10**15
GIB = 1024**3


def _drive_constant(
    budget: RunBudget,
    rate_bps: float,
    *,
    start_s: float,
    end_s: float,
    used_start: float,
    free_bytes: int = HUGE_FREE,
    step_s: float = 5.0,
) -> int:
    """Feed constant-rate observations at fixed intervals and return last hz."""

    t = start_s
    hz = budget.hz
    while t <= end_s + 1e-9:
        used = used_start + rate_bps * (t - start_s)
        hz = budget.observe(t, int(round(used)), free_bytes)
        t += step_s
    return hz


class RunBudgetDefaultsTests(unittest.TestCase):
    def test_initial_defaults(self) -> None:
        budget = RunBudget()
        self.assertEqual(budget.hz, 30)
        self.assertEqual(budget.reason, "")
        self.assertEqual(budget.projected_bytes, 0)
        self.assertEqual(budget.limit_bytes, 20_000_000_000)
        self.assertEqual(budget.reserve_bytes, 30 * GIB)
        self.assertEqual(budget.closing_reserve_bytes, 1_000_000_000)
        self.assertEqual(budget.budget_bytes, 18_000_000_000)
        self.assertIsInstance(budget.projected_bytes, int)

    def test_normal_observation_keeps_target_rate(self) -> None:
        budget = RunBudget()
        budget.observe(0, 0, HUGE_FREE)
        hz = budget.observe(60, 300_000_000, HUGE_FREE)
        self.assertEqual(hz, 30)
        self.assertEqual(budget.hz, 30)
        self.assertEqual(budget.reason, "")
        self.assertEqual(budget.projected_bytes, 18_000_000_000)


class RunBudgetWarmupTests(unittest.TestCase):
    def test_short_startup_samples_do_not_throttle(self) -> None:
        budget = RunBudget()
        self.assertEqual(budget.observe(0, 0, HUGE_FREE), 30)
        # A huge early sample would project far over budget, but warm-up holds.
        self.assertEqual(budget.observe(5, 100_000_000, HUGE_FREE), 30)
        self.assertEqual(budget.reason, "")
        self.assertEqual(budget.observe(10, 100_000_000, HUGE_FREE), 30)
        self.assertEqual(budget.reason, "")
        # After warm-up the sustained high rate is acted upon.
        self.assertEqual(budget.observe(16, 100_000_000, HUGE_FREE), 20)
        self.assertEqual(budget.reason, "budget")

    def test_hard_stops_apply_during_warmup(self) -> None:
        budget = RunBudget()
        self.assertEqual(budget.observe(1, 19_000_000_000, HUGE_FREE), 0)
        self.assertEqual(budget.reason, "quota")
        low_free = 30 * GIB + 1_000_000_000
        self.assertEqual(budget.observe(2, 0, low_free), 0)
        self.assertEqual(budget.reason, "low_disk")


class RunBudgetThrottleTests(unittest.TestCase):
    def test_projection_over_budget_lowers_rate(self) -> None:
        budget = RunBudget()
        budget.observe(0, 0, HUGE_FREE)
        # 5.5 MB/s projects to 19.8 GB over 60 minutes.
        hz = budget.observe(60, 330_000_000, HUGE_FREE)
        self.assertEqual(hz, 20)
        self.assertEqual(budget.hz, 20)
        self.assertEqual(budget.reason, "budget")
        self.assertGreater(budget.projected_bytes, 19_000_000_000)

    def test_sustained_over_budget_reaches_lowest_rate_not_zero(self) -> None:
        budget = RunBudget()
        budget.observe(0, 0, HUGE_FREE)
        hz = budget.observe(60, 1_200_000_000, HUGE_FREE)
        self.assertEqual(hz, 15)
        self.assertEqual(budget.reason, "budget")

    def test_recovery_after_rate_drops(self) -> None:
        budget = RunBudget()
        budget.observe(0, 0, HUGE_FREE)
        self.assertEqual(budget.observe(60, 330_000_000, HUGE_FREE), 20)

        # Continue at the reduced 20 Hz with a sustainable 2.5 MB/s.
        hz = budget.observe(120, 330_000_000 + 2_500_000 * 60, HUGE_FREE)
        self.assertEqual(hz, 30)
        self.assertEqual(budget.reason, "")

    def test_hysteresis_blocks_premature_upgrade(self) -> None:
        budget = RunBudget()
        budget.observe(0, 0, HUGE_FREE)
        self.assertEqual(budget.observe(60, 330_000_000, HUGE_FREE), 20)

        # At 3.1 MB/s, 30 Hz would project to ~16.7 GB: under 18 GB but
        # above the 90% recovery threshold (16.2 GB), so stay at 20 Hz.
        used_at_120 = 330_000_000 + 3_100_000 * 60
        self.assertEqual(budget.observe(120, used_at_120, HUGE_FREE), 20)
        self.assertEqual(budget.reason, "budget")

        # Lowering further to 2.0 MB/s allows one step back to 30 Hz.
        used_at_180 = used_at_120 + 2_000_000 * 60
        self.assertEqual(budget.observe(180, used_at_180, HUGE_FREE), 30)
        self.assertEqual(budget.reason, "")

    def test_short_spike_is_smoothed_not_collapsed(self) -> None:
        budget = RunBudget()
        budget.observe(0, 0, HUGE_FREE)
        hz = _drive_constant(
            budget,
            5_000_000,
            start_s=0,
            end_s=60,
            used_start=0,
        )
        self.assertEqual(hz, 30)

        # A one-interval 30 MB spike raises the 60-second average moderately.
        normal_at_65 = 5_000_000 * 65
        hz = budget.observe(65, normal_at_65 + 30_000_000, HUGE_FREE)
        self.assertEqual(hz, 20)
        self.assertNotEqual(hz, 0)
        self.assertNotEqual(hz, 15)
        self.assertEqual(budget.reason, "budget")


class RunBudgetStopTests(unittest.TestCase):
    def test_quota_stop_and_recovery(self) -> None:
        budget = RunBudget(used_bytes=19_000_000_000)
        self.assertEqual(budget.hz, 0)
        self.assertEqual(budget.reason, "quota")

        # Freeing space below the quota lets sampling resume.
        self.assertEqual(budget.observe(5, 10_000_000_000, HUGE_FREE), 30)
        self.assertEqual(budget.reason, "")

    def test_quota_stop_boundary(self) -> None:
        budget = RunBudget()
        self.assertEqual(budget.observe(1, 18_999_999_999, HUGE_FREE), 30)
        self.assertEqual(budget.reason, "")
        self.assertEqual(budget.observe(2, 19_000_000_000, HUGE_FREE), 0)
        self.assertEqual(budget.reason, "quota")

    def test_low_disk_stop_and_recovery(self) -> None:
        budget = RunBudget()
        boundary = 30 * GIB + 1_000_000_000
        self.assertEqual(budget.observe(1, 0, boundary), 0)
        self.assertEqual(budget.reason, "low_disk")
        self.assertEqual(budget.observe(2, 0, boundary + 1), 30)
        self.assertEqual(budget.reason, "")

    def test_low_disk_uses_system_reserve(self) -> None:
        budget = RunBudget(
            limit_bytes=1_000_000_000,
            reserve_bytes=5_000_000,
            target_hz=15,
        )
        closing = budget.closing_reserve_bytes
        self.assertEqual(closing, 50_000_000)
        self.assertEqual(budget.observe(1, 0, 5_000_000 + closing), 0)
        self.assertEqual(budget.reason, "low_disk")
        self.assertEqual(budget.observe(2, 0, 5_000_000 + closing + 1), 15)


class RunBudgetContinuationTests(unittest.TestCase):
    def test_continuation_used_bytes_feeds_projection(self) -> None:
        budget = RunBudget(used_bytes=10_000_000_000)
        self.assertEqual(budget.hz, 30)
        budget.observe(0, 10_000_000_000, HUGE_FREE)
        hz = budget.observe(60, 10_100_000_000, HUGE_FREE)
        self.assertEqual(hz, 30)
        self.assertEqual(budget.reason, "")
        self.assertEqual(budget.projected_bytes, 16_000_000_000)

    def test_continuation_near_limit_throttles(self) -> None:
        budget = RunBudget(used_bytes=17_000_000_000)
        budget.observe(0, 17_000_000_000, HUGE_FREE)
        hz = budget.observe(60, 17_300_000_000, HUGE_FREE)
        self.assertEqual(hz, 15)
        self.assertEqual(budget.reason, "budget")
        self.assertGreater(budget.projected_bytes, 18_000_000_000)

    def test_continuation_already_full_stops(self) -> None:
        budget = RunBudget(used_bytes=20_000_000_000)
        self.assertEqual(budget.hz, 0)
        self.assertEqual(budget.reason, "quota")
        self.assertEqual(budget.observe(10, 20_000_000_000, HUGE_FREE), 0)


class RunBudgetBoundaryTests(unittest.TestCase):
    def test_target_hz_caps_ladder(self) -> None:
        self.assertEqual(RunBudget(target_hz=60).hz, 60)
        self.assertEqual(RunBudget(target_hz=20).hz, 20)
        self.assertEqual(RunBudget(target_hz=45).hz, 30)
        self.assertEqual(RunBudget(target_hz=15).hz, 15)

    def test_target_60_can_be_throttled_to_ladder(self) -> None:
        budget = RunBudget(target_hz=60)
        budget.observe(0, 0, HUGE_FREE)
        # At 60 Hz, 9 MB/s projects to 32.4 GB; scaling to 30 Hz (16.5 GB)
        # fits the 18 GB budget.
        hz = budget.observe(60, 9_000_000 * 60, HUGE_FREE)
        self.assertEqual(hz, 30)
        self.assertEqual(budget.reason, "budget")

    def test_after_sixty_minutes_projection_is_current_usage(self) -> None:
        budget = RunBudget()
        budget.observe(0, 0, HUGE_FREE)
        hz = budget.observe(4000, 15_000_000_000, HUGE_FREE)
        self.assertEqual(budget.projected_bytes, 15_000_000_000)
        self.assertEqual(hz, 30)
        self.assertEqual(budget.reason, "")

    def test_target_bps_zero_uses_quota_budget(self) -> None:
        budget = RunBudget(target_bps=0)
        self.assertEqual(budget.budget_bytes, 19_000_000_000)

    def test_out_of_order_time_is_clamped(self) -> None:
        budget = RunBudget()
        budget.observe(10, 50_000_000, HUGE_FREE)
        hz = budget.observe(5, 50_000_000, HUGE_FREE)
        self.assertEqual(hz, 30)
        self.assertEqual(budget.reason, "")


class RunBudgetCanWriteTests(unittest.TestCase):
    def test_closing_reserve_kept_for_normal_writes(self) -> None:
        budget = RunBudget(used_bytes=19_000_000_000)
        free = 30 * GIB + 100_000_000_000
        self.assertTrue(budget.can_write(0, free, closing=False))
        self.assertFalse(budget.can_write(1, free, closing=False))
        self.assertTrue(budget.can_write(1_000_000_000, free, closing=True))
        self.assertFalse(budget.can_write(1_000_000_001, free, closing=True))

    def test_low_quota_scales_closing_reserve(self) -> None:
        budget = RunBudget(
            limit_bytes=2_000_000_000,
            reserve_bytes=0,
            used_bytes=1_900_000_000,
        )
        self.assertEqual(budget.closing_reserve_bytes, 100_000_000)
        free = 10**12
        self.assertTrue(budget.can_write(0, free, closing=False))
        self.assertFalse(budget.can_write(1, free, closing=False))
        self.assertTrue(budget.can_write(100_000_000, free, closing=True))
        self.assertFalse(budget.can_write(100_000_001, free, closing=True))

    def test_disk_reserve_checked(self) -> None:
        budget = RunBudget(
            limit_bytes=1_000_000_000,
            reserve_bytes=1_000,
            used_bytes=0,
        )
        closing = budget.closing_reserve_bytes
        free = 1_000 + closing + 5
        self.assertTrue(budget.can_write(5, free, closing=False))
        self.assertFalse(budget.can_write(6, free, closing=False))
        self.assertTrue(budget.can_write(closing + 5, free, closing=True))
        self.assertFalse(budget.can_write(closing + 6, free, closing=True))

    def test_can_write_uses_latest_observed_usage(self) -> None:
        budget = RunBudget()
        budget.observe(10, 19_500_000_000, HUGE_FREE)
        free = 30 * GIB + 100_000_000_000
        self.assertFalse(budget.can_write(1, free, closing=False))
        self.assertTrue(budget.can_write(500_000_000, free, closing=True))
        self.assertFalse(budget.can_write(500_000_001, free, closing=True))

    def test_negative_extra_is_treated_as_zero(self) -> None:
        budget = RunBudget()
        self.assertTrue(budget.can_write(-5, 30 * GIB + 1_000_000_000, closing=False))

    def test_invalid_arguments_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RunBudget(limit_bytes=-1)
        with self.assertRaises(ValueError):
            RunBudget(reserve_bytes=-1)
        with self.assertRaises(ValueError):
            RunBudget(target_hz=-1)
        with self.assertRaises(ValueError):
            RunBudget(target_bps=-1)
        with self.assertRaises(ValueError):
            RunBudget(used_bytes=-1)


if __name__ == "__main__":
    unittest.main()
