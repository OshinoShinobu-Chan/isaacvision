"""Reduce independently reviewed trial results to public dashboard summaries."""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import pairwise
from math import isfinite
from typing import NamedTuple, TypedDict

from ..data.windows import Accounting
from ..scenario.recipe import Recipe
from ..scenario.schedule import Trial
from ._protocol import integer
from .preview import goal_name

_PARTITION = {
    "train": "train",
    "debug": "debug",
    "preview": "preview",
    "initial": "policy",
    "short_train": "policy",
}
_SUMMARY_FIELDS = frozenset(
    "key scope scene goal layout condition steps unique rejected attempts completed mistakes "
    "stops recovery".split()
)
_CHEST_CONDITION = {
    "ordinary_key": "normal_key",
    "golden_key_only": "gold_icon",
    "no_access": "no_key",
}


_Group = tuple[str, str, str, str, str]


class _Targets(NamedTuple):
    trials: dict[str, tuple[Trial, str, str]]
    planned: Counter[_Group]
    totals: dict[str, int]
    limit: int


class _Bucket(TypedDict):
    steps: int
    unique: int
    sources: set[str]
    covered: int
    rejected: int
    attempts: int
    completed: int
    mistakes: int
    stops: int
    recovery: list[float]


def _condition(trial: Trial, opening: dict) -> str:
    if trial.scenario != "chest":
        return "all"
    hud = opening["hud"]
    if hud["golden_key"]:
        return "gold_icon"
    return "normal_key" if hud["keys"] > 0 else "no_key"


def summary(trial: Trial, trace: dict, scope: str, released: int | None = None) -> dict:
    """Project an approved attempt. A policy boundary costs a step but has no paired draw."""
    score = trace["score"]
    steps = score["steps"] + int(trace.get("boundary") is not None)
    records = trace["records"]
    offset = len(trial.setup)
    if released is None:
        received = (row["info"]["received"] for row in records[offset + 1 :])
        stopped = any(before and not after for before, after in pairwise(received))
    else:
        stopped = released > 0
    return dict(
        key=trial.key,
        scope=scope,
        scene=trial.scenario,
        goal=goal_name(trace["goal"]),
        layout=trial.layout,
        condition=_condition(trial, records[offset]),
        steps=steps,
        unique=steps,
        rejected=0,
        attempts=1,
        completed=int(score["success"]),
        mistakes=score["mistakes"],
        stops=int(stopped),
        recovery=score["recovery"],
    )


def targets(plan: dict[str, tuple[Trial, ...]], recipe: Recipe) -> _Targets:
    """Resolve the public grouping and quota of each frozen trial once per stage."""
    trials, planned, totals = {}, Counter(), {}
    for partition in set(_PARTITION.values()):
        totals[partition] = len(plan[partition])
        for trial in plan[partition]:
            goal = goal_name(trial.binding(recipe)[1].public_goal)
            condition = (
                _CHEST_CONDITION.get(trial.case, "all") if trial.scenario == "chest" else "all"
            )
            trials[trial.key] = trial, goal, condition
            group = partition, trial.scenario, goal, trial.layout
            planned[*group, condition] += 1
            if condition != "all":
                planned[*group, "all"] += 1
    return _Targets(trials, planned, totals, recipe.smoke.max_steps_per_segment)


def restore(frozen: _Targets, saved: list[dict], cursor: Accounting) -> list[dict]:
    """Read persisted summaries once, matching them to the plan and rebuilt ledger."""
    if type(saved) is not list:
        raise ValueError("malformed reviewed history")
    by_scope_key = {}
    for item in saved:
        if type(item) is not dict or item.keys() != _SUMMARY_FIELDS:
            raise ValueError("malformed reviewed summary")
        scope = item["scope"]
        key = (scope, item["key"])
        if type(scope) is not str or type(item["key"]) is not str or key in by_scope_key:
            raise ValueError("duplicate or invalid reviewed scope/key")
        expected = frozen.trials.get(item["key"])
        if expected is None or _PARTITION.get(scope) != expected[0].partition:
            raise ValueError("reviewed summary is outside frozen plan")
        trial, public_goal, condition = expected
        if (item["scene"], item["goal"], item["layout"]) != (
            trial.scenario,
            public_goal,
            trial.layout,
        ):
            raise ValueError("reviewed public grouping changed")
        if item["condition"] not in ("all", condition):
            raise ValueError("invalid reviewed condition")
        integer(item["attempts"], "attempts", 1, 1)
        for name in ("stops", "completed", "rejected"):
            integer(item[name], name, 0, 1)
        steps = integer(item["steps"], "steps", 1, frozen.limit)
        integer(item["unique"], "unique", steps, steps)
        integer(item["mistakes"], "mistakes")
        recovery = item["recovery"]
        if recovery is not None and (
            type(recovery) not in (int, float) or not isfinite(recovery) or recovery < 0
        ):
            raise ValueError("invalid reviewed recovery")
        by_scope_key[key] = item.copy()
    for key, episode in cursor["episodes"].items():
        item = by_scope_key.get(("train", key))
        if item is None or episode["unique"] > item["steps"]:
            raise ValueError("inconsistent committed coverage")
    return list(by_scope_key.values())


def rows(frozen: _Targets, reviewed: list[dict], cursor: Accounting) -> list[dict]:
    """Aggregate approved attempts with the latest committed coverage for each scope."""
    actual_steps = Counter()
    groups: defaultdict[_Group, _Bucket] = defaultdict(
        lambda: {
            "steps": 0,
            "unique": 0,
            "sources": set(),
            "covered": 0,
            "rejected": 0,
            "attempts": 0,
            "completed": 0,
            "mistakes": 0,
            "stops": 0,
            "recovery": [],
        }
    )
    for item in reviewed:
        scope, key = item["scope"], item["key"]
        trial = frozen.trials[key][0]
        group = (scope, trial.scenario, item["goal"], trial.layout, item["condition"])
        bucket = groups[group]
        if scope == "train":
            counts = cursor["episodes"].get(key)
            steps, unique = (counts["committed"], counts["unique"]) if counts else (0, 0)
            covered = steps > 0
        else:
            steps, unique, covered = item["steps"], item["unique"], True
        actual_steps[scope] += steps
        bucket["steps"] += steps
        bucket["unique"] += unique
        if covered:
            bucket["covered"] += 1
            bucket["sources"].add(trial.source)
        for field in ("rejected", "attempts", "completed", "mistakes", "stops"):
            bucket[field] += item[field]
        recovery = item["recovery"]
        if recovery is not None:
            bucket["recovery"].append(recovery)

    output = []
    for (scope, scene, goal, layout, condition), bucket in groups.items():
        partition = _PARTITION[scope]
        target_count = frozen.planned[partition, scene, goal, layout, condition]
        row = dict(
            scene=scene,
            goal=goal,
            layout=layout,
            scope=scope,
            condition=condition,
            target=target_count / frozen.totals[partition],
            actual=bucket["steps"] / actual_steps[scope] if actual_steps[scope] else 0.0,
            steps=bucket["steps"],
            unique=bucket["unique"],
            sources=len(bucket["sources"]),
            rejected=bucket["rejected"],
            gap=max(0, target_count - bucket["covered"]),
            attempts=bucket["attempts"],
            completed=bucket["completed"],
            mistakes=bucket["mistakes"],
            stops=bucket["stops"],
            recovery=sum(bucket["recovery"]) / len(bucket["recovery"])
            if bucket["recovery"]
            else None,
        )
        output.append(row)
    return output
