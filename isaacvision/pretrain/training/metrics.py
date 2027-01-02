"""Normalize one registered update and report key changes on actual held histories."""

from collections.abc import Sequence
from math import ceil, cos, pi
from typing import Protocol, TypedDict

import numpy as np
from numpy.typing import NDArray

from isaacvision.models.worldtoken.actions import MASKS

from ..data.windows import UPDATES


class ScheduleSettings(Protocol):
    """Read-only settings needed by the registered optimizer schedule.

    Notes:
        The caller supplies the fractions from a validated settings snapshot.

    Attributes:
        learning_rate (float): Peak step size.
        warmup (float): Fraction of updates spent warming up.
        end_fraction (float): Final rate as a fraction of the peak rate.
    """

    @property
    def learning_rate(self) -> float: ...
    @property
    def warmup(self) -> float: ...
    @property
    def end_fraction(self) -> float: ...


class _Edges(TypedDict):
    truth: int
    predicted: int
    matched: int
    f1: float | None


class _ActionScores(TypedDict):
    targets: int
    accuracy: float
    last_action_accuracy: float
    changes: int
    changed_correct: int
    changes_predicted_as_hold: int
    switching: int
    held: int
    waiting: int
    neutral: int
    press: _Edges
    release: _Edges
    press_f1: float | None
    release_f1: float | None


def check_derivative(
    values: NDArray[np.floating],
    gold: NDArray[np.signedinteger],
    masks: NDArray[np.bool_ | np.float32],
    actual: NDArray[np.floating],
    total: int,
) -> float:
    """Check the learner's retained FP32 logit gradients against an independent formula."""
    scores = np.where(masks[:, None, :], values, -np.inf).astype(np.float64)
    expected = np.exp(scores - scores.max(-1, keepdims=True))
    expected /= expected.sum(axis=-1, keepdims=True)
    expected[gold == -1] = 0
    rows, columns = np.where(gold >= 0)
    expected[rows, columns, gold[rows, columns]] -= 1
    discrepancy = float(np.max(np.abs(actual - expected / total)))
    if (
        not np.isfinite(discrepancy)
        or discrepancy > 1e-7
        or actual[gold == -1].any()
        or np.where(masks[:, None, :], 0, actual).any()
    ):
        raise ValueError("masked gradient or accumulated denominator mismatch")
    return discrepancy


def learning_rate(settings: ScheduleSettings, step: int) -> float:
    """Use one-based committed steps and round the warmup up to a whole update."""
    warm = ceil(UPDATES * settings.warmup)
    if step <= warm:
        return settings.learning_rate * step / warm
    start = max(warm, 1)
    cosine = 0.5 * (1 + cos(pi * (step - start) / (UPDATES - start)))
    return settings.learning_rate * (settings.end_fraction + (1 - settings.end_fraction) * cosine)


def _f1(keys: NDArray[np.integer], predicted: NDArray[np.integer]) -> _Edges:
    matched = sum(int(k & p).bit_count() for k, p in zip(keys, predicted, strict=True))
    positive = sum(int(k).bit_count() for k in keys)
    proposed = sum(int(k).bit_count() for k in predicted)
    total = positive + proposed
    return _Edges(
        truth=positive,
        predicted=proposed,
        matched=matched,
        f1=(2 * matched / total if total else None),
    )


def action_scores(
    previous: Sequence[int] | NDArray[np.integer],
    labels: Sequence[int] | NDArray[np.integer],
    predictions: Sequence[int] | NDArray[np.integer],
) -> _ActionScores:
    """Compare legal combinations and per-key edges; padding has no denominator."""
    prev, labels, predictions = (np.asarray(v) for v in (previous, labels, predictions))
    keep = labels >= 0
    actual = np.take(MASKS, labels[keep])
    predicted = np.take(MASKS, predictions[keep])
    before = prev[keep]
    press = _f1(actual & ~before, predicted & ~before)
    release = _f1(before & ~actual, before & ~predicted)
    changes = actual != before
    correct = actual == predicted
    return _ActionScores(
        targets=int(actual.size),
        accuracy=float(correct.mean()),
        last_action_accuracy=float((~changes).mean()),
        changes=int(changes.sum()),
        changed_correct=int((changes & correct).sum()),
        changes_predicted_as_hold=int((changes & (predicted == before)).sum()),
        switching=int(((actual & ~before != 0) & (before & ~actual != 0)).sum()),
        held=int(((actual != 0) & ~changes).sum()),
        waiting=int(((actual == 0) & ~changes).sum()),
        neutral=int((actual == 0).sum()),
        press=press,
        release=release,
        press_f1=press["f1"],
        release_f1=release["f1"],
    )
