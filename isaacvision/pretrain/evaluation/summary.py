"""Report all started J835 attempts, including unknown and unsuccessful results."""

from collections import Counter
from collections.abc import Iterable, Mapping
from math import ceil
from typing import TypedDict, cast


class AttemptScore(TypedDict):
    """The verdict fields used to summarize and rank a reviewed attempt.

    Notes:
        Review provides a completion step exactly for a success. A success
        cannot time out; the reason "unknown" is reserved for unscored starts.

    Attributes:
        success: Whether the evaluator recorded completion.
        completed: The step at which the task succeeded, if any.
        steps: Number of recorded task steps.
        mistakes: Number of evaluator-recorded mistakes.
        metrics: Scenario diagnostics; "player_damage", when present, is an integer count.
        timeout: Whether the task reached its step limit without completing.
        recovery: Steps to resume activity after the relevant event, if observed.
        reason: The evaluator's reason for the outcome.
    """

    success: bool
    completed: int | None
    steps: int
    mistakes: int
    metrics: Mapping[str, object]
    timeout: bool
    recovery: int | None
    reason: str


class OutcomeSummary(TypedDict):
    """Counts, rates and distributions for all started attempts.

    Notes:
        Unknown starts count toward the completion rate and total durations.
        Other distributions use observations only and are empty without samples.

    Attributes:
        started: Number of started attempts.
        successes: Number of successful attempts.
        completion_rate: Fraction of starts that succeeded, or None with no starts.
        unknown: Number of starts without a verdict.
        reasons: Counts by failure or unknown reason.
        mistakes: Total evaluator-recorded mistakes.
        injuries: Total recorded player damage events.
        timeouts: Total attempts that reached the step limit without completing.
        task_steps: Distribution of scored task lengths.
        completion_steps: Distribution of steps at successful completion.
        recovery_steps: Distribution of observed recovery lengths.
        all_seconds: Distribution of elapsed seconds for all starts.
        success_seconds: Distribution of elapsed seconds for successes.
    """

    started: int
    successes: int
    completion_rate: float | None
    unknown: int
    reasons: dict[str, int]
    mistakes: int
    injuries: int
    timeouts: int
    task_steps: dict[str, float | None]
    completion_steps: dict[str, float | None]
    recovery_steps: dict[str, float | None]
    all_seconds: dict[str, float | None]
    success_seconds: dict[str, float | None]


def distribution(values: Iterable[float]) -> dict[str, float | None]:
    """Report nearest ranks and the mean of finite, nonnegative observations."""
    ordered = sorted(values)
    n = len(ordered)
    result = {f"p{p}": ordered[ceil(p * n / 100) - 1] if n else None for p in (50, 95, 99)}
    return dict(result, count=n, mean=sum(ordered) / n if n else None)


def outcomes(attempts: Iterable[tuple[AttemptScore | None, float]]) -> OutcomeSummary:
    """Summarize checked verdicts (or unknown starts) and their elapsed seconds."""
    reasons: Counter[str] = Counter()
    durations: list[float] = []
    successful: list[float] = []
    steps: list[int] = []
    completions: list[int] = []
    recovery: list[int] = []
    mistakes = timeouts = injuries = 0
    for result, elapsed in attempts:
        durations.append(elapsed)
        if result is None:
            reasons["unknown"] += 1
            continue
        if (completed := result["completed"]) is not None:
            successful.append(elapsed)
            completions.append(completed)
        else:
            reasons[result["reason"]] += 1
        steps.append(result["steps"])
        mistakes += result["mistakes"]
        timeouts += result["timeout"]
        injuries += cast(int, result["metrics"].get("player_damage", 0))
        if (recovered := result["recovery"]) is not None:
            recovery.append(recovered)
    n, won = len(durations), len(successful)
    return {
        "started": n,
        "successes": won,
        "completion_rate": won / n if n else None,
        "unknown": reasons["unknown"],
        "reasons": dict(reasons),
        "mistakes": mistakes,
        "injuries": injuries,
        "timeouts": timeouts,
        "task_steps": distribution(steps),
        "completion_steps": distribution(completions),
        "recovery_steps": distribution(recovery),
        "all_seconds": distribution(durations),
        "success_seconds": distribution(successful),
    }
