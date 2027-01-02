from isaacvision.pretrain.evaluation.summary import AttemptScore, distribution, outcomes


def test_unknown_and_late_attempts_stay_in_denominator_and_time_totals():
    good = AttemptScore(
        success=True,
        completed=2,
        steps=5,
        mistakes=0,
        metrics={},
        timeout=False,
        recovery=1,
        reason="completed",
    )
    bad = AttemptScore(
        steps=96,
        success=False,
        completed=None,
        timeout=True,
        reason="wrong_pickup",
        mistakes=1,
        recovery=None,
        metrics={"player_damage": 2},
    )
    summary = outcomes([(good, 1), (bad, 3), (None, 5)])
    assert summary["completion_rate"] == 1 / 3
    assert summary["unknown"] == summary["mistakes"] == summary["timeouts"] == 1
    assert summary["all_seconds"]["mean"] == 3
    assert summary["all_seconds"]["p95"] == 5
    assert summary["success_seconds"]["mean"] == 1
    assert summary["task_steps"]["count"] == 2
    assert summary["completion_steps"]["p50"] == 2
    assert summary["recovery_steps"] == dict(count=1, mean=1, p50=1, p95=1, p99=1)
    assert summary["injuries"] == 2
    assert summary["reasons"] == {"wrong_pickup": 1, "unknown": 1}
    assert outcomes([])["completion_rate"] is None
    assert outcomes([(None, 0.1)])["completion_steps"]["p50"] is None


def test_distribution_reports_observed_nearest_ranks():
    assert distribution(range(101, 0, -1)) == dict(count=101, mean=51, p50=51, p95=96, p99=100)
    assert distribution([]) == dict(count=0, mean=None, p50=None, p95=None, p99=None)
