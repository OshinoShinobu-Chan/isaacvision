"""Encode recipe-public goals and auxiliary observations for policy inputs."""

from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from isaacvision.gym.observation import COUNT_LIMITS

from .actions import CLASSES, MASKS, MAX_STEPS
from .goals import DIRECTIONS, GOAL_OBJECTS, RESOURCE_LIMITS
from .spec import FEATURES

VERSION = "public-features-v2"

_VERBS = tuple(sorted(GOAL_OBJECTS))
_BUDGETS = tuple(RESOURCE_LIMITS.get(verb) for verb in _VERBS)
_OBJECTS = tuple(sorted({item for values in GOAL_OBJECTS.values() for item in values.split()}))
_FAILURES = ("leave", "pass")

# Layout: status [0:4], recipe verb/object/failure/direction one-hots, A/B reserved,
# limits [106:116], balances [116:120], future fields [120:128].
_STATUS = {"present": 0, "empty": 1, "ready": 2, "expired": 3}


def goal_vector(
    goal: Mapping[str, object],
    *,
    ready: bool = True,
    expired: bool = False,
    remaining: int | None = None,
) -> NDArray[np.float32]:
    """Encode one parsed public goal. Withheld and expired goals reveal no task content."""
    out = np.zeros(FEATURES, dtype=np.float32)
    if expired:
        out[_STATUS["expired"]] = 1
        return out
    if not ready:
        return out
    out[_STATUS["ready"]] = 1
    if "empty" in goal:
        out[_STATUS["empty"]] = 1
        return out
    verb = _VERBS.index(goal["verb"])
    failure, direction = goal.get("on_failure"), goal.get("direction")
    out[_STATUS["present"]] = 1
    out[4 + verb] = 1
    out[50 + _OBJECTS.index(goal["object"])] = 1
    out[82 + (len(_FAILURES) if failure is None else _FAILURES.index(failure))] = 1
    out[85 + (len(DIRECTIONS) if direction is None else DIRECTIONS.index(direction))] = 1
    # Recipe v1 has no concrete A/B references; the two eight-wide groups stay zero.
    if budget := _BUDGETS[verb]:
        resource, limit = budget
        balance = limit if remaining is None else remaining
        limit_start, balance_start = (106, 116) if resource == "bomb_limit" else (111, 118)
        out[limit_start] = 1
        out[limit_start + 1 + limit] = 1
        out[balance_start] = 1
        if limit:
            out[balance_start + 1] = np.float32(balance / limit)
    return out


def goal_available(evidence_ns: int, ready_ns: int | None, decision_ns: int) -> bool:
    """A decision may use only evidence already delivered by its deadline."""
    return ready_ns is not None and evidence_ns <= ready_ns <= decision_ns


def timed_goal(
    goal: Mapping[str, object],
    *,
    evidence_ns: int,
    ready_ns: int | None,
    decision_ns: int,
    expired: bool = False,
    remaining: int | None = None,
) -> tuple[NDArray[np.float32], bool]:
    """Encode a goal only when its evidence was ready before the decision."""
    usable = not expired and goal_available(evidence_ns, ready_ns, decision_ns)
    return goal_vector(goal, ready=usable, expired=expired, remaining=remaining), usable


def auxiliary(
    counts: Sequence[int | None],
    valid: Sequence[bool],
    previous: int,
    held: Sequence[int],
    slots: int,
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """Encode visible resources and the complete prior raw action with held durations."""
    values = np.zeros((slots, FEATURES), dtype=np.float32)
    mask = np.zeros(slots, dtype=np.bool_)
    for index, (count, is_valid, cap) in enumerate(zip(counts, valid, COUNT_LIMITS, strict=True)):
        values[index, index] = 1
        values[index, 4] = float(is_valid)
        if count is not None:
            values[index, 5] = np.float32(count / cap)
    values[3, 4] = 1
    values[3, 3] = 1
    values[3, 6:18] = [(previous >> bit) & 1 for bit in range(12)]
    values[3, 18:30] = [duration / MAX_STEPS for duration in held]
    values[3, 30] = np.float32(previous / 4095)
    mask[:4] = True
    return values, mask


def feature_width(slots: int) -> int:
    return (slots + 1) * FEATURES + slots


def decision_fields(
    counts: Sequence[int | None],
    valid: Sequence[bool],
    previous: int,
    held: Sequence[int],
    slots: int,
    goal_vector: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Encode only observations available before this decision, also used by deployment."""
    records, present = auxiliary(counts, valid, previous, held, slots)
    return np.concatenate((records.ravel(), present, goal_vector), dtype=np.float32)


def legal(allowed: Sequence[int]) -> NDArray[np.bool_]:
    """Return the 720-class authorization mask in the immutable native MASKS order."""
    permitted = np.zeros(len(MASKS), dtype=np.bool_)
    for action in allowed:
        permitted[CLASSES[action]] = True
    return permitted
