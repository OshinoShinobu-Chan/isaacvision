"""Rank complete, matched teacher attempts without reading traces or dispatching actions."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from itertools import combinations
from math import ceil, fsum, isclose
from random import Random
from typing import TypedDict, cast

from ..evaluation.summary import AttemptScore, outcomes

_MISSING_RECOVERY = 97
_BOOTSTRAP_SEED = 0
_BOOTSTRAP_DRAWS = 2000
_RANK_METRICS = (
    "completion_rate",
    "mistakes",
    "injuries",
    "recovery_steps",
    "completion_steps",
    "task_steps",
)
_METRICS = (*_RANK_METRICS, "qualified_rate", "all_seconds", "success_seconds")


class MatchedSide(TypedDict):
    """One candidate's outcome on a started matched trial.

    Notes:
        Qualification requires a reviewed success; some successes can be rejected.

    Attributes:
        teacher: The registered teacher identifier.
        score: The reviewed verdict, or None for an unscored attempt.
        qualified: Whether this attempt qualifies for selection.
        seconds: Finite, nonnegative elapsed seconds.
    """

    teacher: str
    score: AttemptScore | None
    qualified: bool
    seconds: float


class _PairIdentity(TypedDict):
    key: str
    source: str
    scenario: str
    teachers: list[str]


class MatchedPair(_PairIdentity):
    """The reviewed candidates and their outcomes on one matched start.

    Notes:
        The caller supplies unique trial keys and exactly one side per distinct
        registered teacher. Registration order breaks performance ties.

    Attributes:
        key: Unique trial identifier within the partition.
        source: The parent source shared by all contrasts of the start.
        scenario: The scenario identifier.
        teachers: Candidate identifiers in registration order.
        group: The visible production group.
        sides: Reviewed candidate outcomes in execution order.
    """

    group: str
    sides: list[MatchedSide]


class _IndexedPair(_PairIdentity):
    sides: dict[str, MatchedSide]


def _index(
    pairs: Sequence[MatchedPair], weights: Mapping[str, float]
) -> tuple[dict[str, list[_IndexedPair]], dict[str, float]]:
    scale = max(weights.values())
    scaled = {group: weights[group] / scale for group in sorted(weights)}
    total = fsum(scaled.values())
    shares = {group: share / total for group, share in scaled.items()}
    groups: dict[str, list[_IndexedPair]] = {group: [] for group in shares}
    for pair in pairs:
        group, scenario, teachers = pair["group"], pair["scenario"], pair["teachers"]
        if group not in groups:
            raise ValueError(f"unexpected production group: {pair['key']}, {group}")
        entries = groups[group]
        if entries and (scenario, teachers) != (entries[0]["scenario"], entries[0]["teachers"]):
            raise ValueError(f"inconsistent scenario or teacher registration: {group}")
        entries.append(
            {
                "key": pair["key"],
                "source": pair["source"],
                "scenario": scenario,
                "teachers": teachers,
                "sides": {side["teacher"]: side for side in pair["sides"]},
            }
        )
    for entries in groups.values():
        entries.sort(key=lambda pair: pair["key"])
    return groups, shares


def _values(side: MatchedSide) -> dict[str, float | None]:
    score = side["score"]
    success = score is not None and score["success"]
    recovery = None if score is None else score["recovery"]
    return {
        "completion_rate": int(success),
        "mistakes": None if score is None else score["mistakes"],
        "injuries": None if score is None else cast(int, score["metrics"].get("player_damage", 0)),
        "recovery_steps": _MISSING_RECOVERY if recovery is None else recovery,
        "completion_steps": None if score is None else score["completed"],
        "task_steps": None if score is None else score["steps"],
        "qualified_rate": int(side["qualified"]),
        "all_seconds": side["seconds"],
        "success_seconds": side["seconds"] if success else None,
    }


def _average(samples):
    rows = [(value, weight) for value, weight in samples if value is not None]
    if not rows:
        return None
    return fsum(value * weight for value, weight in rows) / fsum(weight for _, weight in rows)


def _mean_values(rows):
    return {metric: _average((row[metric], 1) for row in rows) for metric in _METRICS}


def _performance(values):
    # Python's stable sort preserves registration order when performance ties.
    return tuple(
        float("inf") if values[metric] is None else values[metric] * direction
        for metric, direction in zip(_RANK_METRICS, (-1, 1, 1, 1, 1, 1), strict=True)
    )


def _side_order(side):
    return not side["qualified"], _performance(_values(side))


def _teacher_order(pairs):
    teachers = pairs[0]["teachers"] if pairs else []
    metrics = {
        teacher: _mean_values([_values(pair["sides"][teacher]) for pair in pairs])
        for teacher in teachers
    }
    order = sorted(
        teachers,
        key=lambda teacher: (
            metrics[teacher]["qualified_rate"] < 1,
            _performance(metrics[teacher]),
        ),
    )
    return order, metrics


def _group_report(pairs: Sequence[_IndexedPair]) -> dict:
    order, metrics = _teacher_order(pairs)
    teachers = pairs[0]["teachers"] if pairs else []
    candidates = {}
    for teacher in teachers:
        sides = [pair["sides"][teacher] for pair in pairs]
        summary = outcomes((side["score"], side["seconds"]) for side in sides)
        qualified = sum(side["qualified"] for side in sides)
        candidates[teacher] = {
            **summary,
            "qualified": qualified == len(pairs),
            "qualified_attempts": qualified,
            "rejected_successes": summary["successes"] - qualified,
            "ranking_metrics": metrics[teacher],
        }
    matchups = []
    for first, second in combinations(teachers, 2):
        counts = dict.fromkeys(("win", "tie", "loss"), 0)
        for pair in pairs:
            counts[_matchup(pair, first, second)] += 1
        matchups.append(
            dict(
                first=first,
                second=second,
                wins=counts["win"],
                ties=counts["tie"],
                losses=counts["loss"],
            )
        )
    return {
        "scenario": pairs[0]["scenario"] if pairs else None,
        "sources": sorted({pair["source"] for pair in pairs}),
        "teachers": list(teachers),
        "ranking": order,
        "candidates": candidates,
        "matchups": matchups,
    }


def _matchup(pair, first, second):
    left = _side_order(pair["sides"][first])
    right = _side_order(pair["sides"][second])
    if left == right:
        return "tie"
    return "win" if left < right else "loss"


def _group_reports(groups):
    reports = {group: _group_report(entries) for group, entries in groups.items()}
    qualified, gaps = {}, {}
    for group, report in reports.items():
        candidates = report["candidates"]
        qualified[group] = [
            teacher for teacher in report["ranking"] if candidates[teacher]["qualified"]
        ]
        if not report["teachers"]:
            gaps[group] = "missing_pairs"
        elif len(report["teachers"]) < 2:
            qualified[group] = []
            gaps[group] = "single_candidate"
        elif not qualified[group]:
            gaps[group] = "no_qualified_teacher"
    return reports, qualified, gaps


def _weighted_values(group_values, weights):
    return {
        metric: _average((values[metric], weights[group]) for group, values in group_values.items())
        for metric in _METRICS
    }


def _fixed(groups, weights, teachers, *, estimate):
    observed = {group: entries for group, entries in groups.items() if entries}
    if not observed or (not estimate and observed.keys() != groups.keys()):
        return None
    candidates = {}
    for teacher in teachers:
        per_group = {
            group: _mean_values([_values(pair["sides"][teacher]) for pair in entries])
            for group, entries in observed.items()
        }
        qualified = all(values["qualified_rate"] == 1 for values in per_group.values())
        if qualified or estimate:
            candidates[teacher] = not qualified, _performance(_weighted_values(per_group, weights))
    return min(candidates, key=candidates.__getitem__) if candidates else None


def _comparison_row(group, pair, first, second):
    return group, pair["source"], _values(pair["sides"][first]), _values(pair["sides"][second])


def _interval(clusters):
    if len(clusters) < 2:
        return None
    rng = Random(_BOOTSTRAP_SEED)
    estimates = []
    for _ in range(_BOOTSTRAP_DRAWS):
        sample = rng.choices(clusters, k=len(clusters))
        estimates.append(fsum(total for total, _ in sample) / fsum(weight for _, weight in sample))
    estimates.sort()
    return [estimates[ceil(p * len(estimates)) - 1] for p in (0.025, 0.975)]


def _deltas(rows, weights, *, intervals):
    estimates = {}
    for metric in _METRICS:
        matched = [
            (group, source, first[metric] - second[metric])
            for group, source, first, second in rows
            if first[metric] is not None and second[metric] is not None
        ]
        counts = defaultdict(int)
        for group, _, _ in matched:
            counts[group] += 1
        clusters = defaultdict(list)
        for group, source, delta in matched:
            clusters[source].append((delta, weights[group] / counts[group]))
        # A sampled parent contributes every paired contrast with its design
        # weight; its two teachers are never resampled independently.
        totals = [
            (
                fsum(delta * weight for delta, weight in cluster),
                fsum(weight for _, weight in cluster),
            )
            for _, cluster in sorted(clusters.items())
        ]
        estimates[metric] = {
            "delta": fsum(total for total, _ in totals) / fsum(weight for _, weight in totals)
            if totals
            else None,
            "pairs": len(matched),
            "sources": len(totals),
            "ci95": _interval(totals) if intervals else None,
        }
    return estimates


def _comparison(rows, weights, *, intervals=False):
    by_group = {group: [] for group in weights}
    for row in rows:
        by_group[row[0]].append(row)
    first, second, deltas = {}, {}, {}
    for group, entries in by_group.items():
        first[group] = _mean_values([row[2] for row in entries])
        second[group] = _mean_values([row[3] for row in entries])
        deltas[group] = _deltas(entries, {group: 1}, intervals=intervals)
    equal = dict.fromkeys(weights, 1)

    def summary(shares):
        return {
            "first": _weighted_values(first, shares),
            "second": _weighted_values(second, shares),
            "deltas": _deltas(rows, shares, intervals=intervals),
        }

    def weakest(values):
        observed = [group for group in values if by_group[group]]
        group = max(observed, key=lambda group: _performance(values[group]), default=None)
        return None if group is None else {"group": group, "metrics": values[group]}

    return {
        "status": "ok" if all(by_group.values()) else "insufficient",
        "equal": summary(equal),
        "weighted": summary(weights),
        "weakest": {"first": weakest(first), "second": weakest(second)},
        "groups": {
            group: {
                "status": "ok" if entries else "insufficient",
                "pairs": len(entries),
                "sources": len({row[1] for row in entries}),
                "first": first[group],
                "second": second[group],
                "deltas": deltas[group],
            }
            for group, entries in by_group.items()
        },
    }


def _leave_one_out(groups, weights, teachers):
    sources = sorted({pair["source"] for pairs in groups.values() for pair in pairs})
    folds, compared = {}, []
    for source in sources:
        training = {
            group: [pair for pair in pairs if pair["source"] != source]
            for group, pairs in groups.items()
        }
        fixed = _fixed(training, weights, teachers, estimate=True)
        holdout = {}
        for group, pairs in groups.items():
            held = [pair for pair in pairs if pair["source"] == source]
            if not held:
                continue
            order, metrics = _teacher_order(training[group])
            grouped = next((name for name in order if metrics[name]["qualified_rate"] == 1), None)
            status = "ok"
            if len(order) < 2:
                status = "insufficient"
            elif grouped is None:
                status = "no_qualified_teacher"
            elif fixed is None:
                status = "no_fixed_candidate"
            if status == "ok":
                compared.extend(_comparison_row(group, pair, grouped, fixed) for pair in held)
            holdout[group] = {
                "status": status,
                "training_sources": sorted({pair["source"] for pair in training[group]}),
                "held_pairs": [pair["key"] for pair in held],
                "grouped": grouped if len(order) >= 2 else None,
            }
        folds[source] = {"fixed": fixed, "groups": holdout}
    comparison = _comparison(compared, weights)
    # A missing prediction must not make the observed subset stand for the
    # entire scenario, or supply evidence from a different visible group.
    for group, entries in groups.items():
        stats = comparison["groups"][group]
        stats["expected_pairs"] = len(entries)
        if stats["pairs"] != len(entries):
            stats["status"] = comparison["status"] = "insufficient"
    return {"folds": folds, "comparison": comparison}


def _grouped_advantage(comparison):
    if comparison["status"] != "ok":
        return False
    for weighting in ("equal", "weighted"):
        for metric in _RANK_METRICS:
            delta = comparison[weighting]["deltas"][metric]["delta"]
            if delta is not None and not isclose(delta, 0, abs_tol=1e-12):
                if (delta > 0) == (metric == "completion_rate"):
                    return True
                break
    return False


def _start_report(pair: _IndexedPair, group: str, selected: str | None) -> dict:
    sides, teachers = pair["sides"], pair["teachers"]
    observed = {}
    extra_steps: list[int] = []
    known_overhead = selected in sides
    for teacher in teachers:
        side = sides[teacher]
        score = side["score"]
        steps = None if score is None else score["steps"]
        if teacher != selected:
            if steps is None:
                known_overhead = False
            else:
                extra_steps.append(steps)
        observed[teacher] = {
            "qualified": side["qualified"],
            "seconds": side["seconds"],
            "success": score is not None and score["success"],
            "reason": "unknown" if score is None else score["reason"],
            "completed": None if score is None else score["completed"],
            "recovery": None if score is None else score["recovery"],
            "steps": steps,
            "mistakes": None if score is None else score["mistakes"],
            "injuries": None
            if score is None
            else cast(int, score["metrics"].get("player_damage", 0)),
            "timeout": None if score is None else score["timeout"],
        }
    oracle = min(
        (teacher for teacher in teachers if sides[teacher]["qualified"]),
        key=lambda teacher: _side_order(sides[teacher]),
        default=None,
    )
    return {
        "key": pair["key"],
        "source": pair["source"],
        "scenario": pair["scenario"],
        "group": group,
        "sides": observed,
        "matchups": [
            dict(first=first, second=second, result=_matchup(pair, first, second))
            for first, second in combinations(teachers, 2)
        ],
        "selected": selected,
        "oracle": oracle,
        "extra_steps": sum(extra_steps) if known_overhead else None,
    }


def _oracle(starts, pairs_by_key):
    overhead = [start["extra_steps"] for start in starts if start["extra_steps"] is not None]
    matched = [start for start in starts if start["selected"] in start["sides"]]
    qualified = sum(start["oracle"] is not None for start in matched)
    selected = sum(start["sides"][start["selected"]]["qualified"] for start in matched)
    quality = [
        _comparison_row(
            start["group"], pairs_by_key[start["key"]], start["oracle"], start["selected"]
        )
        for start in matched
        if start["oracle"] is not None
    ]
    return {
        "pairs": len(starts),
        "oracle_qualified": sum(start["oracle"] is not None for start in starts),
        "oracle_raw_successes": sum(
            any(side["success"] for side in start["sides"].values()) for start in starts
        ),
        "comparable_pairs": len(matched),
        "extra_qualified": qualified - selected,
        "qualified_rate_gain": (qualified - selected) / len(matched) if matched else None,
        "extra_steps": sum(overhead) if starts and len(overhead) == len(starts) else None,
        "known_extra_steps": sum(overhead),
        "pairs_with_known_extra_steps": len(overhead),
        "oracle_minus_selected": _deltas(
            quality, dict.fromkeys((start["group"] for start in starts), 1), intervals=False
        ),
    }


def _start_reports(groups, selected):
    starts = [
        _start_report(pair, group, selected.get(group))
        for group, entries in groups.items()
        for pair in entries
    ]
    by_key = {pair["key"]: pair for entries in groups.values() for pair in entries}
    oracle = _oracle(starts, by_key)
    oracle["groups"] = {
        group: _oracle([start for start in starts if start["group"] == group], by_key)
        for group in groups
    }
    return starts, oracle


def rank(pairs: Sequence[MatchedPair], weights: Mapping[str, float]) -> dict:
    """Fit fixed and grouped teacher rules to one selection or screen partition.

    Candidates must qualify on every started attempt in a visible group. The
    caller verifies matched starts, budgets, partition identity, and receipts,
    and supplies the nonempty production weights with positive, representable shares.
    Qualification and descriptive evaluator completion remain separate.

    Dispatch fields are ``passed``, ``selected``, ``backups``, ``qualified``,
    and ``gaps`` (group keys with missing or insufficient qualification).
    ``groups`` contains candidate summaries; ``starts`` uses registration
    order as the win/tie/loss perspective. ``scenarios`` compares grouped
    minus fixed on held-out sources. ``oracle`` estimates retrospective gains
    and the cost of running every non-primary contender. A screen candidate
    needs separate authorization from the existing M1 table.
    """
    groups, shares = _index(pairs, weights)
    reports, qualified, gaps = _group_reports(groups)
    scenarios = defaultdict(dict)
    for group, entries in groups.items():
        scenario = reports[group]["scenario"]
        if scenario is None and "." in group:
            scenario = group.split(".", 1)[0]
        if scenario is not None:
            scenarios[scenario][group] = entries
    selected, rules = {}, {}
    for scenario, population in sorted(scenarios.items()):
        registered = [reports[group]["teachers"] for group in population if population[group]]
        common = [
            teacher
            for teacher in (registered[0] if registered else ())
            if all(teacher in names for names in registered)
        ]
        local_shares = {group: shares[group] for group in population}
        eligible_fixed = [
            teacher
            for teacher in common
            if all(teacher in qualified[group] for group in population)
        ]
        fixed = _fixed(population, local_shares, eligible_fixed, estimate=False)
        grouped = {group: qualified[group][0] for group in population if qualified[group]}
        leave_one_out = _leave_one_out(population, local_shares, common)
        use_fixed = fixed is not None and not _grouped_advantage(leave_one_out["comparison"])
        selected.update(dict.fromkeys(population, fixed) if use_fixed else grouped)
        rules[scenario] = {
            "strategy": "fixed" if use_fixed else "grouped",
            "fixed": fixed,
            "grouped": grouped,
            "leave_one_out": leave_one_out,
        }
    starts, oracle = _start_reports(groups, selected)
    return {
        "passed": not gaps,
        "selected": selected,
        "backups": {
            group: [name for name in qualified[group] if name != selected.get(group)]
            for group in groups
        },
        "qualified": qualified,
        "gaps": list(gaps),
        "gap_details": gaps,
        "weights": shares,
        "sources": sorted({start["source"] for start in starts}),
        "groups": reports,
        "scenarios": rules,
        "starts": starts,
        "oracle": oracle,
    }


def confirm(report: dict, pairs: Sequence[MatchedPair], weights: Mapping[str, float]) -> dict:
    """Evaluate the frozen selection on independent sources without reselecting.

    ``selected`` retains the attempted choice even on failure; only ``passed``
    authorizes use of the resulting table. Qualification and backups are
    intersected in selection order. ``confirmation`` contains the independent
    evidence, including paired first-minus-second estimates with percentile
    intervals resampled by parent source (``None`` below two usable sources).
    Success-only estimates use pairs where both sides succeeded. Matched pairs
    and weights have the same preconditions as for `rank`.
    """
    if "confirmation" in report:
        raise ValueError("expected the original selection report for confirmation")
    groups, shares = _index(pairs, weights)
    reports, eligible, gaps = _group_reports(groups)
    frozen_shares = report["weights"]
    if frozen_shares.keys() != shares.keys() or any(
        not isclose(frozen_shares[group], share, rel_tol=1e-12) for group, share in shares.items()
    ):
        raise ValueError("confirmation production weights differ from selection")
    sources = sorted({pair["source"] for entries in groups.values() for pair in entries})
    if set(sources).intersection(report["sources"]):
        raise ValueError("confirmation shares a selection source")
    for group, observed in reports.items():
        original = report["groups"][group]
        if (
            original["teachers"]
            and observed["teachers"]
            and (
                (original["scenario"], original["teachers"])
                != (observed["scenario"], observed["teachers"])
            )
        ):
            raise ValueError(f"confirmation registration differs from selection: {group}")

    selected = dict(report["selected"])
    qualified = {
        group: [teacher for teacher in report["qualified"][group] if teacher in eligible[group]]
        for group in groups
    }
    backups = {
        group: [teacher for teacher in report["backups"][group] if teacher in qualified[group]]
        for group in groups
    }
    details = {**report["gap_details"], **gaps}
    for group in groups:
        if selected.get(group) not in qualified[group]:
            details.setdefault(group, "selected_not_confirmed")
    starts, oracle = _start_reports(groups, selected)
    alternatives = {}
    for group, entries in groups.items():
        first = selected.get(group)
        teachers = reports[group]["teachers"]
        alternatives[group] = {
            second: _deltas(
                [_comparison_row(group, pair, first, second) for pair in entries],
                {group: 1},
                intervals=True,
            )
            for second in teachers
            if first in teachers and first != second
        }
    policies = {}
    for scenario, rule in report["scenarios"].items():
        local_shares = {
            group: share
            for group, share in frozen_shares.items()
            if group in rule["leave_one_out"]["comparison"]["groups"]
        }
        compared = [
            _comparison_row(group, pair, rule["grouped"][group], rule["fixed"])
            for group in local_shares
            if group in rule["grouped"] and rule["fixed"] in reports[group]["teachers"]
            for pair in groups[group]
        ]
        policies[scenario] = _comparison(compared, local_shares, intervals=True)
    passed = report["passed"] and not details
    return {
        **report,
        "passed": passed,
        "selected": selected,
        "qualified": qualified,
        "backups": backups,
        "gaps": sorted(details),
        "gap_details": details,
        "confirmation": {
            "passed": passed,
            "sources": sources,
            "groups": reports,
            "qualified": eligible,
            "gap_details": gaps,
            "starts": starts,
            "oracle": oracle,
            "selected_vs_alternatives": alternatives,
            "policy_comparisons": policies,
            "bootstrap": {"seed": _BOOTSTRAP_SEED, "draws": _BOOTSTRAP_DRAWS},
        },
    }
