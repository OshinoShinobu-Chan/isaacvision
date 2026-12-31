"""Concurrent throughput sweep and report generation."""

from __future__ import annotations

import json
import statistics
from collections.abc import Callable, Mapping
from typing import Any


def _cpu_load(raw):
    resources = raw.get("resources") or {}
    usage, quota = resources.get("cpu_usage_ns"), resources.get("cpu_quota_cores")
    if usage is None or not quota:
        return None
    return usage / (raw["wall_ns"] * quota)


def _saturated(raw):
    """Require sustained throttling and actual usage near the CPU ceiling."""
    load = _cpu_load(raw)
    resources = raw.get("resources") or {}
    periods = resources.get("cpu_periods") or 0
    throttled = resources.get("cpu_throttled_periods") or 0
    return load is not None and load >= 0.90 and periods >= 10 and throttled * 2 >= periods


def _inspect(raw: Any, n: int) -> tuple[dict[str, Any], float | None, str | None]:
    if not isinstance(raw, Mapping):
        raise ValueError("run_round must return a mapping")
    result = dict(raw)
    if "issue" not in result or not (result["issue"] is None or
                                      isinstance(result["issue"], str) and result["issue"]):
        raise ValueError("issue must be a non-empty error string or None")
    if not isinstance(result.get("resource_limit"), bool):
        raise ValueError("resource_limit must be bool")
    if result["issue"] is not None:
        return result, None, "issue: " + result["issue"]
    if result["resource_limit"]:
        if not isinstance(result.get("workers", []), list):
            raise ValueError("workers must be a list")
        return result, None, "quota"
    wall, workers = result.get("wall_ns"), result.get("workers")
    if type(wall) is not int or wall <= 0 or not isinstance(workers, list) or len(workers) != n:
        return result, None, "invalid measurement envelope"
    seen: set[str] = set()
    total_valid = 0
    for worker in workers:
        if not isinstance(worker, Mapping):
            return result, None, "invalid worker"
        name = worker.get("instance")
        values = [worker.get(k) for k in ("attempts", "paired", "valid", "reset_ns", "wait_ns", "failures")]
        if not isinstance(name, str) or not name or name in seen:
            return result, None, "invalid instance identifier"
        if any(type(v) is not int or v < 0 for v in values):
            return result, None, "invalid worker counters"
        seen.add(name)
        attempts, paired, valid, _, _, failures = values
        if paired > attempts or valid > paired or failures > attempts:
            return result, None, "inconsistent worker counters"
        if attempts == 0 or paired * 100 < attempts * 99:
            return result, None, "pairing rate below 99%"
        if valid == 0:
            return result, None, "worker has no valid samples"
        total_valid += valid
    return result, total_valid * 1_000_000_000 / wall, None


def sweep(run_round: Callable[[int], dict], *, max_instances: int, repeats: int = 3) -> dict:
    """Measure synchronized concurrent throughput and return an auditable JSON report.

    Notes:
        ``wall_ns`` is the shared interval and already includes reset and wait time.
        Two consecutive higher tiers at or below the historical best establish a plateau.
        Repeated tier scores use their median; an independent retest must be within 5%.

    Args:
        run_round: Execute one synchronized n-instance measurement.
        max_instances: Positive safety cap, never by itself evidence of a throughput limit.
        repeats: Number of measurements per tier; must be at least two.

    Returns:
        JSON-serializable report with raw rounds, score summaries, and recommendation.
    """
    if not callable(run_round):
        raise TypeError("run_round must be callable")
    if type(max_instances) is not int or max_instances < 1:
        raise ValueError("max_instances must be a positive integer")
    if type(repeats) is not int or repeats < 2:
        raise ValueError("repeats must be an integer >= 2")

    rounds: list[dict[str, Any]] = []
    scores: dict[int, float] = {}
    headroom = set()

    def measure(n: int, phase="coarse") -> tuple[list[float], str | None]:
        values: list[float] = []
        for trial in range(repeats):
            raw, score, error = _inspect(run_round(n), n)
            rounds.append({"n": n, "phase": phase, "trial": trial + 1, "raw": raw,
                           "sps": score, "error": error})
            if error:
                return values, error
            if score is not None:
                values.append(score)
        if phase in ("coarse", "neighbor"):
            scores[n] = statistics.median(values)
            loads = [_cpu_load(row["raw"]) for row in rounds[-repeats:]]
            if (all(load is not None and load <= 0.85 for load in loads)
                    and min(values) >= 0.90 * scores[n]):
                headroom.add(n)
        return values, None

    coarse: list[int] = []
    last_safe: int | None = None
    plateau = quota_limit = False
    aborted = False
    quota_n: int | None = None
    reason = "安全上限已到达，不能据此确认极限"
    n = 1
    no_improvement = 0
    while n <= max_instances:
        historical_best = max(scores.values(), default=None)
        vals, error = measure(n)
        if error == "quota":
            if n > 1:
                quota_limit = True
                quota_n = n
                reason = f"{n} 实例档已确认资源配额上限"
            else:
                reason = "单实例档即触及资源配额，不能确认极限"
            break
        if error:
            aborted = True
            reason = "测量故障或配对率不达标，已停止并回退复验安全档"
            if last_safe is not None:
                measure(last_safe, "fallback")
            break
        coarse.append(n)
        last_safe = n
        if all(_saturated(row["raw"]) for row in rounds[-repeats:]):
            quota_limit = True
            quota_n = n
            reason = f"{n} 实例每轮 CPU 用量均达配额 90%，且至少半数调度周期受限"
            break
        if historical_best is not None:
            no_improvement = no_improvement + 1 if statistics.median(vals) <= historical_best else 0
            if no_improvement >= 2:
                plateau = True
                reason = "连续两个更高档均未超过历史最佳吞吐"
                break
        if n == max_instances:
            break
        n = min(n * 2, max_instances)

    if plateau or quota_limit:
        high = coarse[-1] if plateau else quota_n
        peak_index = coarse.index(max(scores, key=scores.get))
        low = coarse[max(0, peak_index - 1)]
        assert high is not None
        # Walk down to reuse previously warmed Wine workers. Do not start
        # extra unmeasured clients in the background.
        for candidate in range(high - 1, low, -1):
            if candidate not in scores:
                _, error = measure(candidate, "neighbor")
                if error:
                    aborted = True
                    reason = "邻域补测失败，未确认极限"
                    fallback = max((k for k in scores if k < candidate), default=None)
                    if fallback is not None:
                        measure(fallback, "fallback")
                    plateau = quota_limit = False
                    break

    best = max(scores, key=lambda k: (scores[k], -k), default=None)
    best_sps = scores.get(best)
    retest_sps = None
    if best is not None and not aborted:
        retest, error = measure(best, "retest")
        if error or not retest:
            if plateau or quota_limit:
                reason = "最佳档独立复测失败，未确认极限"
            if error:
                fallback = max((k for k in scores if k < best), default=None)
                if fallback is not None:
                    measure(fallback, "fallback")
            plateau = quota_limit = False
        else:
            retest_sps = statistics.median(retest)
            if (plateau or quota_limit) and abs(retest_sps - best_sps) / best_sps > 0.05:
                plateau = quota_limit = False
                reason = "最佳档独立复测偏离原中位数超过 5%，未确认极限"
    confirmed = plateau or quota_limit
    recommended = max(headroom, key=lambda k: (scores[k], -k), default=best)
    report = {
        "confirmed": confirmed,
        "reason": reason,
        "rounds": rounds,
        "medians": scores,
        "best_instances": best,
        "best_sps": best_sps,
        "recommended_instances": recommended,
        "recommended_sps": scores.get(recommended),
        "recommendation_has_headroom": recommended in headroom,
        "retest_sps": retest_sps,
    }
    json.dumps(report, allow_nan=False)
    return report
