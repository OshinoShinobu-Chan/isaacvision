"""Aggregate per-frame task outcomes without promoting any labels or proofs."""

from __future__ import annotations

from collections import Counter

from isaacvision.dataset import source
from isaacvision.dataset.observations import checked_labels, structural_pointer
from isaacvision.dataset.replay import (
    RULE_PATTERN,
    TASK_PATTERN,
    LeafConclusion,
    ReplayError,
)

_SCREEN = "TG-1-SCREEN"
_SCREEN_BLOCK_RULE = "AL-SCR-01"
_MAX_TASKS = 65
_MAX_RULES = 1024
_MAX_LEAVES = 4096
_MAX_FRAMES = 100_000
_REJECTED_KEYS = frozenset(("status", "rule", "detail"))
_BLOCKED_KEYS = frozenset(("status", "rule"))
_STATES = ("VALUE", "NA", "UNK")


def _rule_id(value: object, where: str) -> str:
    if type(value) is not str or RULE_PATTERN.fullmatch(value) is None:
        raise ValueError(f"invalid {where} rule id")
    return value


class TaskStats:
    """Accumulate checked, blocked and rejected task outcomes per task group.

    The counters distinguish strict ``VALUE``, ``NA`` and ``UNK`` leaf
    conclusions from whole-task rejection. ``FAIL`` never becomes a null leaf;
    replay validation rejects it as a failed task. The summary is diagnostic
    accounting only and makes no certification or training-access claim.

    Notes:
        Instantiate with the ordered task groups whose first item is the
        ``TG-1-SCREEN`` gate. ``add`` validates a complete frame outcome before
        changing any counter, so invalid input leaves prior totals untouched.
        Leaf paths aggregate identical array structures (``k/0/x`` and
        ``k/1/x`` share ``k/[]/x``) while escaped or numeric object keys remain
        distinct. Distinct rule and leaf identifiers are bounded in memory.

    Attributes:
        None.
    """

    def __init__(self, tasks: tuple[str, ...]):
        """Bind the immutable ordered task set that every frame must report.

        Args:
            tasks: Ordered, unique task group identifiers with ``TG-1-SCREEN``
                first. At most ``_MAX_TASKS`` tasks are accepted.
        """
        if type(tasks) is not tuple or not tasks or len(tasks) > _MAX_TASKS:
            raise ValueError("task stats require a bounded nonempty task tuple")
        if len(set(tasks)) != len(tasks):
            raise ValueError("task stats require unique task groups")
        for task in tasks:
            source.require_match(TASK_PATTERN, task, "task group")
        if tasks[0] != _SCREEN:
            raise ValueError("task checks require the screen gate first")
        self._tasks = tasks
        self._frames = 0
        self._status = {
            task: {"checked": 0, "blocked": 0, "rejected": 0} for task in tasks
        }
        self._rules = {task: Counter() for task in tasks}
        self._leaves = {task: {} for task in tasks}

    def add(self, outcomes: dict) -> None:
        """Validate and consume one frame of ``audit._audit_frame`` outcomes.

        Args:
            outcomes: Mapping containing exactly one raw outcome object for each
                registered task. Checked outcomes carry validated labels and
                serialized leaf conclusions; gate failures block every child.

        Raises:
            ValueError: If the frame shape, screen gate, rule identifiers,
                labels, leaves or accounting bounds are invalid.
            ReplayError: If label structure or leaf conclusions fail the shared
                replay validation, including any ``FAIL`` conclusion.
        """
        if type(outcomes) is not dict or set(outcomes) != set(self._tasks):
            raise ValueError("frame outcomes must match the registered task set")
        if self._frames >= _MAX_FRAMES:
            raise ValueError("task stats frame limit exceeded")

        status_delta = {task: Counter() for task in self._tasks}
        rule_delta = {task: Counter() for task in self._tasks}
        leaf_delta = {task: {} for task in self._tasks}
        statuses = {}
        parsed = {}

        for task in self._tasks:
            outcome = outcomes[task]
            if type(outcome) is not dict or type(outcome.get("status")) is not str:
                raise ValueError("invalid task outcome")
            status = outcome["status"]
            if status not in ("checked", "blocked", "rejected"):
                raise ValueError("unknown task outcome status")
            statuses[task] = status
            if status == "checked":
                labels, leaves = checked_labels(outcome)
                if task == _SCREEN:
                    screen = labels.get("screen")
                    if (labels.keys() != {"screen"} or type(screen) is not dict
                            or screen.keys() != {"playable"} or type(screen["playable"]) is not bool
                            or leaves != {"/screen/playable": LeafConclusion("VALUE", _SCREEN_BLOCK_RULE)}):
                        raise ValueError("invalid checked screen decision")
                parsed[task] = (labels, leaves)
            elif status == "rejected":
                if (not {"status", "rule"} <= frozenset(outcome)
                        or not frozenset(outcome) <= _REJECTED_KEYS):
                    raise ValueError("invalid rejected task outcome fields")
                rule = _rule_id(outcome["rule"], "rejected")
                if "detail" in outcome and type(outcome["detail"]) is not str:
                    raise ValueError("invalid rejection detail")
                rule_delta[task][rule] += 1
            else:
                if frozenset(outcome) != _BLOCKED_KEYS:
                    raise ValueError("invalid blocked task outcome fields")
                if _rule_id(outcome["rule"], "blocked") != _SCREEN_BLOCK_RULE:
                    raise ValueError("blocked task must use the screen block rule")
                rule_delta[task][_SCREEN_BLOCK_RULE] += 1
            status_delta[task][status] += 1

        if statuses[_SCREEN] == "blocked":
            raise ValueError("screen gate cannot be blocked")
        if statuses[_SCREEN] == "rejected" or not parsed[_SCREEN][0]["screen"]["playable"]:
            if any(statuses[task] != "blocked" for task in self._tasks[1:]):
                raise ValueError("negative or rejected screen must block every child task")
        elif any(statuses[task] == "blocked" for task in self._tasks[1:]):
            raise ValueError("playable screen cannot block a child task")

        # Stage every leaf count before checking caps or touching live totals.
        for task, (labels, leaves) in parsed.items():
            for pointer, leaf in leaves.items():
                key = structural_pointer(labels, pointer)
                bucket = leaf_delta[task].setdefault(key, [0, 0, 0])
                if leaf.state == "VALUE":
                    bucket[0] += 1
                elif leaf.state == "NA":
                    bucket[1] += 1
                elif leaf.state == "UNK":
                    bucket[2] += 1
                else:
                    raise ReplayError(leaf.rule_id, f"failed required leaf {pointer}")

        for task in self._tasks:
            new_rules = sum(rule not in self._rules[task] for rule in rule_delta[task])
            if len(self._rules[task]) + new_rules > _MAX_RULES:
                raise ValueError("task stats rule limit exceeded")
            new_leaves = sum(key not in self._leaves[task] for key in leaf_delta[task])
            if len(self._leaves[task]) + new_leaves > _MAX_LEAVES:
                raise ValueError("task stats leaf limit exceeded")

        # Commit after all validation and capacity checks succeed.
        self._frames += 1
        for task in self._tasks:
            for status, count in status_delta[task].items():
                self._status[task][status] += count
            self._rules[task].update(rule_delta[task])
            for key, bucket in leaf_delta[task].items():
                current = self._leaves[task].setdefault(key, [0, 0, 0])
                for index, count in enumerate(bucket):
                    current[index] += count

    def summary(self) -> dict:
        """Return a fresh JSON-ready snapshot of diagnostic outcome counts.

        Returns:
            Mapping keyed by task group with ``checked``, ``blocked``,
            ``rejected``, ``by_rule`` and per-structural-pointer ``leaves``
            counts for ``VALUE``, ``NA`` and ``UNK``. Unchecked tasks retain
            zero status counters and no fabricated leaves.
        """
        return {
            task: {
                "checked": self._status[task]["checked"],
                "blocked": self._status[task]["blocked"],
                "rejected": self._status[task]["rejected"],
                "by_rule": {
                    rule: int(count) for rule, count in sorted(self._rules[task].items())
                },
                "leaves": {
                    pointer: {
                        state: int(count)
                        for state, count in zip(_STATES, counts, strict=True)
                    }
                    for pointer, counts in sorted(self._leaves[task].items())
                },
            }
            for task in self._tasks
        }
