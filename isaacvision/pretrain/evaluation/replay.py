"""Recompute a saved score from the registered opening and its ordinary receipts."""

from itertools import zip_longest
from pathlib import Path
from typing import cast

from isaacvision.config import Config
from isaacvision.models.worldtoken.actions import ACTION_VERSION

from ..runtime.artifacts import canonical, read_json
from ..scenario.identity import summarize
from ..scenario.live import match
from ..scenario.recipe import Case, Recipe
from ..scenario.schedule import Trial
from .live import Scorer


def checked_trace(
    config: Config, recipe: Recipe, trial: Trial, trace: dict
) -> tuple[Scorer, list[dict]]:
    """Reconstruct the opening when there is no supervisor's prior authorization."""
    if canonical(trace["trial"]) != canonical(trial.manifest()):
        raise ValueError("foreign recipe or source")
    offset = len(trial.setup)
    start = summarize(
        trial.placement,
        trial.seed,
        trace["records"][: offset + 1],
        moving=bool(offset),
        baseline=config.admission.baseline_sha256,
    )
    match(start, trace["summary"])
    scorer, rows = checked_task(config, recipe, trial, trace)
    # A standalone score can omit worker metadata. Every worker trace declares its masks.
    if "kind" in trace and canonical(trace["allowed"]) != canonical(scorer.allowed):
        raise ValueError("unauthorized worker permissions")
    return scorer, rows


def task_rows(config: Config, case: Case, trace: dict, offset: int) -> list[dict]:
    """Bind a complete trajectory to its task before scoring or recovering native actions."""
    if (
        trace["actions"] != ACTION_VERSION
        or trace["baseline"] != config.admission.baseline_sha256
        or canonical(trace["goal"]) != canonical(dict(case.public_goal))
    ):
        raise ValueError("foreign action table, baseline or goal")
    records, decisions = trace["records"], trace["decisions"]
    policy = trace.get("kind") == "policy"
    boundary = trace.get("boundary") is not None
    if boundary and not policy:
        raise ValueError("only policy attempts can include a boundary")
    if (
        type(records) is not list
        or type(decisions) is not list
        or not 1 <= len(decisions) + boundary <= case.max_steps
        or len(records) != offset + len(decisions) + 1
        or policy
        and not boundary
        and len(decisions) != case.max_steps
    ):
        raise ValueError("incomplete or excessive task receipts")
    goal_ready = trace["goal_ready_ns"]
    if type(goal_ready) is not int or goal_ready < records[offset]["checked_ns"]:
        raise ValueError("unbound goal clock")
    if trace.get("kind") in ("teacher", "control") and records[-1]["info"]["received"] != 0:
        raise ValueError("missing final release")
    return records[offset:]


def checked_task(
    config: Config, recipe: Recipe, trial: Trial, trace: dict
) -> tuple[Scorer, list[dict]]:
    """Verify the decisions following an independently admitted and bound opening.

    Returned rows start at the final preparation draw. Native boundary
    decisions have no following draw and are separately checked by the policy reviewer.
    """
    scorer = Scorer(trial, recipe)
    rows = task_rows(config, scorer.case, trace, len(trial.setup))
    goal_ready = trace["goal_ready_ns"]
    try:
        for index, decision in enumerate(trace["decisions"]):
            before, after = rows[index], rows[index + 1]
            key, end = check_proposal(decision, before, goal_ready)
            scorer.check_pair(before, after, key, end)
    except (KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("malformed task record") from exc
    return scorer, rows


def check_proposal(decision: object, before: dict, ready: int) -> tuple[int, int]:
    """Bind a proposal to its source draw and return the key and earliest dispatch time."""
    if type(decision) is not dict:
        raise ValueError("malformed decision")
    fields = cast(dict[str, object], decision)
    key, begin, end = fields["suggested"], fields["begin_ns"], fields["end_ns"]
    if (
        type(fields["source"]) is not int
        or fields["source"] != before["j"]
        or fields["rgb"] != before["rgb"]
        or type(key) is not int
        or type(begin) is not int
        or type(end) is not int
        or not max(ready, before["checked_ns"]) <= begin <= end
    ):
        raise ValueError("proposal does not match the observed draw or decision clock")
    return key, end


def adjudicate(config: Config, recipe: Recipe, trial: Trial, trace: dict) -> dict:
    """Reconstruct a nonempty score independently of the saved verdict and teacher."""
    scorer, rows = checked_trace(config, recipe, trial, trace)
    if len(rows) == 1:
        raise ValueError("missing ordinary receipts")
    return scorer.score(rows)


def _score_differences(stored: dict, recomputed: dict) -> dict[str, dict]:
    """Locate exact JSON changes by JSON Pointer, omitting the absent side of a change."""
    changes = {}
    missing = object()

    def visit(left: object, right: object, path: str) -> None:
        if isinstance(left, dict) and isinstance(right, dict):
            for key in sorted(left.keys() | right.keys()):
                token = key.replace("~", "~0").replace("/", "~1")
                visit(left.get(key, missing), right.get(key, missing), f"{path}/{token}")
        elif isinstance(left, list) and isinstance(right, (list, tuple)):
            for i, (a, b) in enumerate(zip_longest(left, right, fillvalue=missing)):
                visit(a, b, f"{path}/{i}")
        elif left is missing:
            changes[path] = {"recomputed": right}
        elif right is missing:
            changes[path] = {"stored": left}
        elif canonical(left) != canonical(right):
            changes[path] = {"stored": left, "recomputed": right}

    visit(stored, recomputed, "")
    return changes


class ScoreMismatch(ValueError):
    """A saved verdict disagrees with the score reconstructed from valid receipts.

    Notes:
        The comparison is diagnostic only. Neither score grants training eligibility.

    Attributes:
        report (dict): Error message, field differences and both complete scores.
    """

    def __init__(self, stored: dict, recomputed: dict) -> None:
        super().__init__("stored score differs from independent replay")
        self.report = {
            "error": str(self),
            "differences": _score_differences(stored, recomputed),
            "stored": stored,
            "recomputed": recomputed,
        }


def replay(
    config: Config,
    recipe: Recipe,
    plan: dict[str, tuple[Trial, ...]],
    path: Path,
    *,
    expected: str | None = None,
) -> dict:
    """Verify a trace and return its score, raising ScoreMismatch with a report on drift."""
    trace = read_json(path) if expected is None else read_json(path, expected=expected)
    try:
        spec = trace["trial"]
        trial = next(
            t
            for t in plan[spec["partition"]]
            if t.source == spec["source"] and t.case == spec["case"]
        )
        stored = trace["score"]
        if not isinstance(stored, dict):
            raise ValueError("expected a stored score object")
        result = adjudicate(config, recipe, trial, trace)
    except (KeyError, TypeError, IndexError, StopIteration, OverflowError) as exc:
        raise ValueError("invalid or unregistered trace") from exc
    if canonical(result) != canonical(stored):
        raise ScoreMismatch(stored, result)
    return result
