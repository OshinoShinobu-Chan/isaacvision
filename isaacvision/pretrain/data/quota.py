"""Offline full-mode quotas in committed action-loss steps."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from fractions import Fraction
from itertools import pairwise
from math import ceil
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, ParamSpec, TypedDict, TypeGuard, TypeVar, cast

if TYPE_CHECKING:
    from ..scenario.recipe import FullProfile, Recipe


_MAX_USES = 4
_SKILL_SHARE = Fraction("0.5")
_FAMILY_SHARE = Fraction("0.5")
_ADAPTIVE_SHARE = Fraction("0.2")
_FLOOR = 1 - _ADAPTIVE_SHARE
_CAP = Fraction("1.5")
_VALIDATION_ROUNDS = 2
_EXERCISE_BUDGET = 19_200
_CHECKPOINT_VERSION = 2
SourcePurpose = Literal["train", "validation", "test"]


@dataclass(frozen=True, order=True, slots=True)
class Cell:
    """Identify a leaf in the full-mode allocation.

    Notes:
        Only the primary skill owns a cell; related skills are not charged.

    Attributes:
        skill: Primary skill number.
        case: Case ID within that skill's scenario.
        layout: Layout ID within that scenario.
    """

    skill: int
    case: str
    layout: str


@dataclass(frozen=True, slots=True)
class Window:
    """Describe the effective targets of a single training window.

    Notes:
        Omit padding, context-only steps and all masked labels. Use the same
        recording ID and original step offset in every view of a target. A
        source group can own several distinct recordings (e.g. a paired task).
        The caller must supply only qualified training windows.

    Attributes:
        cell: Primary skill, case and layout charged for all targets.
        source_group: Independent training source used for coverage statistics.
        recording: Stable ID of the original recording, unique among recordings.
        loss_steps: Strictly increasing original step offsets with action loss.
        critical_steps: Optional (original step offset, action tag) pairs.
        window_range: Original half-open tick interval including context, if known.
        feedback_tick: Visible feedback tick. Required with window_range for skill 23.
    """

    cell: Cell
    source_group: str
    recording: str
    loss_steps: tuple[int, ...]
    critical_steps: tuple[tuple[int, str], ...] = ()
    window_range: tuple[int, int] | None = None
    feedback_tick: int | None = None


@dataclass(frozen=True, slots=True)
class Lease:
    """Hold quota and reuse capacity until the optimizer update commits.

    Notes:
        Leases are local to a scheduler. Use only the returned targets for loss;
        targets at their use cap may have been removed from the input window.

    Attributes:
        id: Monotonic lease number, never reissued on restore or round change.
        window: Reserved window's effective targets in original order.
    """

    id: int
    window: Window


def _name(value: object) -> TypeGuard[str]:
    return isinstance(value, str) and bool(value.strip())


def _integer(value: object, field: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")
    return value


def window_from_score(
    cell: Cell,
    source_group: str,
    recording: str,
    window_range: tuple[int, int],
    eligible_steps: Iterable[int],
    score_result: Mapping[str, Any],
) -> Window:
    """Admit skill 23 loss from a successful independent scorer result.

    Use the result of score (or exercise's results.positive entry), original
    trace-local ticks, and action targets already cleared by the ordinary
    validity mask. Pre-feedback targets become context; feedback outside the
    preserved window or a result without post-feedback evidence is rejected.
    """
    if not score_result["success"]:
        raise ValueError("cannot admit a window from a failed score")
    start, stop = window_range
    feedback = score_result["loss_feedback_tick"]
    if not start <= feedback < stop <= score_result["elapsed_steps"] + 1:
        raise ValueError("visible feedback must be inside the original scored window")
    loss_start = score_result["loss_start_tick"]
    loss_steps = tuple(step for step in eligible_steps if step >= loss_start)
    if not loss_steps:
        raise ValueError("a window must contain at least one effective target")
    return Window(
        cell,
        source_group,
        recording,
        loss_steps,
        window_range=window_range,
        feedback_tick=feedback,
    )


@dataclass(frozen=True, slots=True)
class SourceTable:
    """Freeze split membership and recording identity before expanding windows.

    Notes:
        Every recording belongs to one source, primary skill, case and layout
        across all rounds. Matched cases may share a source but use separately
        registered recordings. Reuse this table for validation and on restore.

    Attributes:
        purposes: Immutable source group to train, validation or test assignment.
        recordings: Immutable recording ID to (source group, leaf) binding.
        digest: Identity of the canonical assignments for checkpoint validation.
    """

    purposes: Mapping[str, SourcePurpose]
    recordings: Mapping[str, tuple[str, Cell]]
    digest: str = field(init=False)

    def __post_init__(self) -> None:
        purposes = dict(self.purposes)
        recordings = dict(self.recordings)
        object.__setattr__(self, "purposes", MappingProxyType(purposes))
        object.__setattr__(self, "recordings", MappingProxyType(recordings))
        entries = [
            [recording, group, _path(cell)]
            for recording, (group, cell) in sorted(recordings.items())
        ]
        raw = json.dumps([sorted(purposes.items()), entries], ensure_ascii=False)
        object.__setattr__(self, "digest", hashlib.sha256(raw.encode("utf-8")).hexdigest())

    def require(
        self,
        recording: str,
        purpose: SourcePurpose,
        *,
        source_group: str | None = None,
        cell: Cell | None = None,
    ) -> tuple[str, Cell]:
        """Return the registered binding or reject a foreign source, leaf or split."""
        if recording not in self.recordings:
            raise ValueError(f"unknown recording: {recording}")
        group, registered_cell = self.recordings[recording]
        if (source_group is not None and group != source_group) or (
            cell is not None and registered_cell != cell
        ):
            raise ValueError(f"recording ownership changed: {recording}")
        if self.purposes[group] != purpose:
            raise ValueError(f"source {group} is not eligible for {purpose}")
        return group, registered_cell

    def contrast_counts(
        self,
        members: Sequence[tuple[int, str]],
        recordings: Iterable[str],
        *,
        purpose: SourcePurpose,
    ) -> dict[str, int]:
        """Count repeats only within a source group, limited by its least-seen member."""
        allowed = set(members)
        by_source: dict[str, Counter[tuple[int, str]]] = {}
        for recording in dict.fromkeys(recordings):
            group, cell = self.require(recording, purpose)
            member = (cell.skill, cell.case)
            if member not in allowed:
                raise ValueError("recording does not belong to this contrast")
            by_source.setdefault(group, Counter())[member] += 1
        repeats = [min(counts[member] for member in members) for counts in by_source.values()]
        matched = sum(repeats)
        return {
            "matched_repeats": matched,
            "independent_sources": sum(count > 0 for count in repeats),
            "unmatched_recordings": sum(counts.total() for counts in by_source.values())
            - len(members) * matched,
        }


def _check_full_profile(profile: FullProfile) -> None:
    constants = {
        "skill_uniform_fraction": (profile.skill_uniform_fraction, _SKILL_SHARE),
        "family_uniform_fraction": (profile.family_uniform_fraction, _FAMILY_SHARE),
        "max_target_uses_per_round": (profile.max_target_uses_per_round, _MAX_USES),
        "adaptive_fraction": (profile.adaptive_fraction, _ADAPTIVE_SHARE),
        "max_share_multiplier": (profile.max_share_multiplier, _CAP),
        "consecutive_validation_rounds": (
            profile.consecutive_validation_rounds,
            _VALIDATION_ROUNDS,
        ),
    }
    for name, (value, expected) in constants.items():
        if Fraction(str(value)) != expected:
            raise ValueError(f"full.{name} must be the fixed v1 constant {expected}")


class QuotaCatalog:
    """Freeze recipe leaves and derive exact initial full-mode weights.

    Notes:
        Families must partition the primary skills. Recipe order fixes the
        case/layout order for tie rotation; families and skills have canonical
        order independent of the supplied mapping's insertion order.

    Attributes:
        digest: Recipe identity for scheduler checkpoints.
        families: Canonically ordered (family name, primary skills) pairs.
        cells: Ordered tuple of all skill/case/layout leaves.
        initial_weights: Copy of exact initial probabilities by skill.
        sources: Frozen source and recording assignments shared by all purposes.
    """

    def __init__(self, recipe: Recipe, *, sources: SourceTable | None = None) -> None:
        scenarios = {item.primary_skill: item for item in recipe.scenarios}
        self.digest = recipe.digest
        grouped = ((name, tuple(sorted(skills))) for name, skills in recipe.families.items())
        self.families = tuple(sorted(grouped, key=lambda group: group[1][0]))
        self._family = {skill: family for family, skills in self.families for skill in skills}
        self._cases = {
            skill: tuple(case.id for case in item.cases)
            for skill, item in sorted(scenarios.items())
        }
        self._layouts = {skill: item.layout for skill, item in scenarios.items()}
        self._scenario_names = {skill: item.name for skill, item in scenarios.items()}
        self.cells = tuple(
            Cell(skill, case, layout)
            for skill, cases in self._cases.items()
            for case in cases
            for layout in self._layouts[skill]
        )
        self._cell_order = {cell: order for order, cell in enumerate(self.cells)}
        self._sources_table = SourceTable({}, {}) if sources is None else sources
        self._initial = {
            skill: _SKILL_SHARE / len(scenarios)
            + _FAMILY_SHARE / (len(self.families) * len(skills))
            for _, skills in self.families
            for skill in skills
        }

    @property
    def initial_weights(self) -> dict[int, Fraction]:
        return self._initial.copy()

    @property
    def sources(self) -> SourceTable:
        return self._sources_table


def _apportion(
    total: int, weights: Sequence[Fraction | int], cursor: int
) -> tuple[list[int], list[Fraction], int]:
    """Distribute by largest exact remainder, rotating only the cutoff tie."""
    weight_sum = sum(weights)
    ideals = [Fraction(total) * weight / weight_sum for weight in weights]
    counts = [int(ideal) for ideal in ideals]
    seats = total - sum(counts)
    if seats:
        remainders = [ideal - count for ideal, count in zip(ideals, counts, strict=True)]
        order = sorted(
            range(len(weights)),
            key=lambda i: (-remainders[i], (i - cursor) % len(weights)),
        )
        for winner in order[:seats]:
            counts[winner] += 1
        if remainders[order[seats - 1]] == remainders[order[seats]]:
            cursor = (order[seats - 1] + 1) % len(weights)
    return counts, ideals, cursor


def _parts(catalog: QuotaCatalog) -> dict[str, int]:
    sizes = {"families": len(catalog.families)}
    sizes.update({f"family:{family}": len(skills) for family, skills in catalog.families})
    for skill, cases in catalog._cases.items():
        sizes[f"skill:{skill}"] = len(cases)
        for case in cases:
            sizes[f"case:{skill}:{case}"] = len(catalog._layouts[skill])
    return sizes


class _RoundingChild(TypedDict):
    id: str | int
    exact_steps: str
    quota: int
    rounding_delta: str


class _RoundingAudit(TypedDict):
    parent: str
    cursor: int
    next_cursor: int
    children: list[_RoundingChild]


_Label = TypeVar("_Label", str, int)


def _split_budget(
    catalog: QuotaCatalog,
    budget: int,
    weights: Mapping[int, Fraction],
    rotation: dict[str, int],
) -> tuple[dict[Cell, int], dict[str, int], list[_RoundingAudit]]:
    by_cell: dict[Cell, int] = {}
    audits: list[_RoundingAudit] = []
    next_rotation = rotation.copy()

    def split(
        key: str, amount: int, labels: Iterable[_Label], shares: Sequence[Fraction | int]
    ) -> Iterator[tuple[_Label, int]]:
        cursor = rotation.get(key, 0)
        quotas, ideals, next_cursor = _apportion(amount, shares, cursor)
        if next_cursor:
            next_rotation[key] = next_cursor
        else:
            next_rotation.pop(key, None)
        audits.append(
            {
                "parent": key,
                "cursor": cursor,
                "next_cursor": next_cursor,
                "children": [
                    {
                        "id": label,
                        "exact_steps": str(ideal),
                        "quota": quota,
                        "rounding_delta": str(quota - ideal),
                    }
                    for label, ideal, quota in zip(labels, ideals, quotas, strict=True)
                ],
            }
        )
        return zip(labels, quotas, strict=True)

    families = dict(catalog.families)
    family_weights = [sum(weights[skill] for skill in skills) for skills in families.values()]
    for family, family_quota in split("families", budget, families, family_weights):
        skills = families[family]
        for skill, skill_quota in split(
            f"family:{family}", family_quota, skills, [weights[skill] for skill in skills]
        ):
            cases, layouts = catalog._cases[skill], catalog._layouts[skill]
            for case, case_quota in split(f"skill:{skill}", skill_quota, cases, [1] * len(cases)):
                for layout, quota in split(
                    f"case:{skill}:{case}", case_quota, layouts, [1] * len(layouts)
                ):
                    by_cell[Cell(skill, case, layout)] = quota
    return by_cell, next_rotation, audits


def _path(cell: Cell) -> list[str | int]:
    return [cell.skill, cell.case, cell.layout]


def _subset(window: Window, steps: tuple[int, ...]) -> Window:
    if steps == window.loss_steps:
        return window
    return replace(
        window,
        loss_steps=steps,
        critical_steps=tuple((step, tag) for step, tag in window.critical_steps if step in steps),
    )


def _encode(window: Window) -> list[object]:
    return [
        _path(window.cell),
        window.source_group,
        window.recording,
        list(window.loss_steps),
        [list(item) for item in window.critical_steps],
        list(window.window_range) if window.window_range is not None else None,
        window.feedback_tick,
    ]


def _decode_cell(path: Iterable[object]) -> Cell:
    skill, case, layout = path
    if not _name(case) or not _name(layout):
        raise ValueError("case and layout must be nonempty strings")
    return Cell(_integer(skill, "skill", minimum=1), case, layout)


def _decode(row: Iterable[Any]) -> Window:
    path, group, recording, steps, critical, raw_range, feedback = row
    cell = _decode_cell(path)
    if not _name(group) or not _name(recording):
        raise ValueError("source group and recording must be nonempty strings")
    loss_steps = tuple(_integer(step, "loss step") for step in steps)
    if not loss_steps:
        raise ValueError("a window must contain at least one effective target")
    if any(a >= b for a, b in pairwise(loss_steps)):
        raise ValueError("loss steps must be strictly increasing")
    window_range = None
    if raw_range is not None:
        start, stop = (_integer(tick, "original window boundary") for tick in raw_range)
        if start >= stop:
            raise ValueError("original window must be a nonempty half-open range")
        if not start <= loss_steps[0] <= loss_steps[-1] < stop:
            raise ValueError("effective targets must be inside the original window")
        window_range = start, stop
    if cell.skill == 23 or feedback is not None:
        if window_range is None or feedback is None:
            raise ValueError("skill 23 requires feedback and an original window range")
        feedback = _integer(feedback, "feedback tick")
        if not window_range[0] <= feedback < window_range[1]:
            raise ValueError("visible feedback must be inside the original window")
        if loss_steps[0] <= feedback:
            raise ValueError("effective targets must be strictly after visible feedback")
    critical_steps: dict[tuple[int, str], None] = {}
    for raw_step, tag in critical:
        step = _integer(raw_step, "critical step")
        if step not in loss_steps or not _name(tag) or (step, tag) in critical_steps:
            raise ValueError("critical tags must be unique and refer to effective targets")
        critical_steps[step, tag] = None
    return Window(cell, group, recording, loss_steps, tuple(critical_steps), window_range, feedback)


class QuotaScheduler:
    """Allocate and settle one full-mode round with in-flight window leases.

    Notes:
        A single owner serializes calls from producers and the optimizer. The
        round budget is a hard cap; individual cells may finish above or below
        target. Call commit only after the corresponding optimizer update
        completes. Save quota and optimizer state at the same committed
        boundary. The checkpoint stores metadata, not samples or weights of
        the trained model.

    Attributes:
        catalog: Frozen recipe leaves and family membership.
        budget: Maximum committed action-loss steps for this round.
        round_index: Zero-based validation interval number.
        quota: Copy of integer target steps by cell, before carried debt.
        remaining_steps: Round budget excluding committed and reserved steps.
        released_on_restore: Number of pending leases cleared during restore.
    """

    def __init__(
        self,
        catalog: QuotaCatalog,
        budget: int,
        *,
        weights: Mapping[int, Fraction] | None = None,
        attempt_lookback: int = 32,
    ) -> None:
        self._start(catalog, budget, weights, attempt_lookback, 0, {}, {}, 1)

    def _start(
        self,
        catalog: QuotaCatalog,
        budget: int,
        weights: Mapping[int, Fraction] | None,
        lookback: int,
        round_index: int,
        rotation: dict[str, int],
        carry: Mapping[Cell, int],
        next_lease: int,
    ) -> None:
        self.catalog = catalog
        self.budget = budget
        self.round_index = round_index
        self._lookback = lookback
        self._weights = catalog.initial_weights if weights is None else dict(weights)
        self._rotation = rotation.copy()
        self._carry = Counter(carry)
        self._quota, self._next_rotation, self._rounding = _split_budget(
            catalog, budget, self._weights, self._rotation
        )
        self._next_lease = next_lease
        self._pending: dict[int, Window] = {}
        self._commits: list[list[Window]] = []
        self._uses: Counter[tuple[str, int]] = Counter()
        self._held_uses: Counter[tuple[str, int]] = Counter()
        self._used: Counter[Cell] = Counter()
        self._held: Counter[Cell] = Counter()
        self._cases: Counter[tuple[int, str]] = Counter()
        self._held_cases: Counter[tuple[int, str]] = Counter()
        self._critical: Counter[tuple[int, str]] = Counter()
        self._held_critical: Counter[tuple[int, str]] = Counter()
        self._sources: Counter[str] = Counter()
        self._held_sources: Counter[str] = Counter()
        self._share_sums: dict[Cell, Fraction] = {}
        self._used_total = 0
        self._held_total = 0
        self._cursor = 0
        self._attempts: dict[Cell, deque[tuple[int, str]]] = {}
        self.released_on_restore = 0

    @property
    def quota(self) -> dict[Cell, int]:
        return self._quota.copy()

    @property
    def remaining_steps(self) -> int:
        return self.budget - self._used_total - self._held_total

    def debt(self, cell: Cell, *, include_reserved: bool = True) -> int:
        """Return signed carried plus current debt; negative means over target."""
        debt = self._quota[cell] + self._carry[cell] - self._used[cell]
        return debt - self._held[cell] if include_reserved else debt

    def _require_training(self, window: Window) -> None:
        self.catalog.sources.require(
            window.recording,
            "train",
            source_group=window.source_group,
            cell=window.cell,
        )

    def _eligible(self, window: Window) -> tuple[int, ...]:
        return tuple(
            step
            for step in window.loss_steps
            if self._uses[window.recording, step] + self._held_uses[window.recording, step]
            < _MAX_USES
        )

    def _change_held(self, window: Window, sign: int) -> None:
        cell = window.cell
        count = len(window.loss_steps)
        self._held[cell] += sign * count
        self._held_total += sign * count
        self._held_cases[cell.skill, cell.case] += sign * count
        self._held_sources[window.source_group] += sign
        if not self._held_sources[window.source_group]:
            del self._held_sources[window.source_group]
        for step in window.loss_steps:
            key = (window.recording, step)
            self._held_uses[key] += sign
            if not self._held_uses[key]:
                del self._held_uses[key]
        for _, tag in window.critical_steps:
            key = (cell.skill, tag)
            self._held_critical[key] += sign
            if not self._held_critical[key]:
                del self._held_critical[key]

    def _hold(self, window: Window) -> Lease:
        lease = Lease(self._next_lease, window)
        self._pending[lease.id] = window
        self._next_lease += 1
        self._change_held(window, 1)
        return lease

    def reserve(self, window: Window) -> Lease:
        """Reserve a chosen window, removing saturated steps but keeping its context."""
        self._require_training(window)
        steps = self._eligible(window)
        if not steps or len(steps) > self.remaining_steps:
            raise ValueError("window has no reusable targets or exceeds the remaining round budget")
        return self._hold(_subset(window, steps))

    def schedule(self, windows: Iterable[Window]) -> Lease | None:
        """Lease the best available window with positive unreserved leaf debt.

        First cover new cases, critical actions, and layouts, then prefer larger
        signed debt and new source groups. Exact rank ties use the committed
        cell cursor, then the supplied window order.
        """
        selection = None
        best_rank = None
        for window in windows:
            self._require_training(window)
            cell = window.cell
            debt = self.debt(cell)
            if debt <= 0:
                continue
            steps = self._eligible(window)
            if not steps or len(steps) > self.remaining_steps:
                continue
            critical = any(
                step in steps
                and not (self._critical[cell.skill, tag] or self._held_critical[cell.skill, tag])
                for step, tag in window.critical_steps
            )
            case = (cell.skill, cell.case)
            rank = (
                not (self._cases[case] or self._held_cases[case]),
                critical,
                not (self._used[cell] or self._held[cell]),
                debt,
                not (self._sources[window.source_group] or self._held_sources[window.source_group]),
                -((self.catalog._cell_order[cell] - self._cursor) % len(self._quota)),
            )
            if best_rank is None or rank > best_rank:
                selection = _subset(window, steps)
                best_rank = rank
        return self._hold(selection) if selection is not None else None

    def release(self, lease_id: int) -> None:
        """Release an uncommitted lease without charging its steps or coverage."""
        if lease_id not in self._pending:
            raise ValueError(f"unknown or settled lease: {lease_id}")
        self._change_held(self._pending.pop(lease_id), -1)

    def commit(
        self, lease_ids: Sequence[int], *, actual: Mapping[int, Sequence[int]] | None = None
    ) -> None:
        """Atomically account for one optimizer update using reserved target subsets.

        If actual is given, it must describe every supplied lease; individual
        subsets may be empty. Otherwise all reserved targets are charged.
        """
        ids = tuple(lease_ids)
        keys = set(ids)
        if not ids or len(keys) != len(ids) or keys - self._pending.keys():
            raise ValueError("update requires unique, live leases")
        if actual is not None and set(actual) != keys:
            raise ValueError("actual targets must account for every lease in the update")
        committed = []
        for key in ids:
            window = self._pending[key]
            if actual is not None:
                steps = tuple(actual[key])
                unique = set(steps)
                if len(unique) != len(steps) or unique.difference(window.loss_steps):
                    raise ValueError("actual targets must be a unique subset of reserved targets")
                if not steps:
                    continue
                window = _subset(window, tuple(sorted(steps)))
            committed.append(window)
        if not committed:
            raise ValueError("optimizer update has no effective targets")

        for key in ids:
            self._change_held(self._pending.pop(key), -1)
        total = sum(len(window.loss_steps) for window in committed)
        self._commits.append(committed)
        self._used_total += total
        for window in committed:
            cell = window.cell
            count = len(window.loss_steps)
            self._used[cell] += count
            self._cases[cell.skill, cell.case] += count
            self._share_sums[cell] = self._share_sums.get(cell, 0) + Fraction(count, total)
            self._sources[window.source_group] += 1
            self._uses.update((window.recording, step) for step in window.loss_steps)
            self._critical.update((cell.skill, tag) for _, tag in window.critical_steps)
        self._cursor = (self.catalog._cell_order[committed[-1].cell] + 1) % len(self._quota)

    def next_round(
        self, budget: int, *, weights: Mapping[int, Fraction] | None = None
    ) -> QuotaScheduler:
        """Advance the rounding cursors and carry signed debt; reset round reuse counts."""
        if self._pending:
            raise ValueError("settle or release pending leases before advancing the round")
        result = QuotaScheduler.__new__(QuotaScheduler)
        result._start(
            self.catalog,
            budget,
            self._weights if weights is None else weights,
            self._lookback,
            self.round_index + 1,
            self._next_rotation,
            {cell: debt for cell in self._quota if (debt := self.debt(cell))},
            self._next_lease,
        )
        result._attempts = {
            cell: deque(attempts, maxlen=self._lookback)
            for cell, attempts in self._attempts.items()
        }
        return result

    def record_attempt(self, cell: Cell, *, usable_steps: int = 0, reason: str = "") -> None:
        """Record a qualified segment or a rejected attempt with its reason."""
        self._attempts.setdefault(cell, deque(maxlen=self._lookback)).append((usable_steps, reason))

    def estimate(
        self, cell: Cell, *, segment_budget: int, probe_segments: int = 2
    ) -> dict[str, Any]:
        """Estimate dispatches for a leaf without borrowing another leaf's supply."""
        budget = segment_budget if self.remaining_steps else 0
        debt = max(0, self.debt(cell))
        attempts = self._attempts.get(cell, ())
        qualified = sum(steps > 0 for steps, _ in attempts)
        steps = sum(steps for steps, _ in attempts)
        required = None
        if not debt:
            status, dispatch = "covered", 0
        elif not attempts:
            status, dispatch = "probe", min(budget, probe_segments)
        elif attempts[-1][1] == "timeout":
            status, dispatch = "timeout", 0
        elif not qualified:
            status, dispatch = "zero_qualification", 0
        else:
            required = ceil(Fraction(debt * len(attempts), steps))
            status, dispatch = "estimated", min(budget, required)
        if debt and not budget and status in {"probe", "estimated"}:
            status = "budget_exhausted"
        return {
            "status": status,
            "missing_steps": debt,
            "attempts": len(attempts),
            "qualified": qualified,
            "qualification_rate": str(Fraction(qualified, len(attempts))) if attempts else None,
            "mean_usable_steps": str(Fraction(steps, qualified)) if qualified else None,
            "rejections": dict(Counter(reason for count, reason in attempts if not count)),
            "segments_required": required,
            "segments_to_dispatch": dispatch,
            "limited_by_budget": required is not None and dispatch < required,
        }

    def report(self) -> dict[str, Any]:
        """Return a JSON-compatible allocation, coverage, reuse and debt audit."""
        sources: dict[Cell, set[str]] = {}
        unique: Counter[Cell] = Counter()
        for recording, _ in self._uses:
            group, cell = self.catalog.sources.recordings[recording]
            sources.setdefault(cell, set()).add(group)
            unique[cell] += 1

        def metrics(cells: Sequence[Cell]) -> dict[str, str | int]:
            committed = sum(self._used[cell] for cell in cells)
            deduplicated = sum(unique[cell] for cell in cells)
            return {
                "quota": sum(self._quota[cell] for cell in cells),
                "carry": sum(self._carry[cell] for cell in cells),
                "committed": committed,
                "reserved": sum(self._held[cell] for cell in cells),
                "debt": sum(self.debt(cell) for cell in cells),
                "unfilled_steps": sum(max(0, self.debt(cell)) for cell in cells),
                "deduplicated": deduplicated,
                "independent_sources": len(set().union(*(sources.get(cell, ()) for cell in cells))),
                "reuse_rate": str(Fraction(committed - deduplicated, committed or 1)),
                "committed_share": str(Fraction(committed, self._used_total or 1)),
                "mean_update_share": str(
                    sum((self._share_sums.get(cell, 0) for cell in cells), Fraction())
                    / (len(self._commits) or 1)
                ),
            }

        by_skill: dict[int, list[Cell]] = {}
        by_case: dict[tuple[int, str], list[Cell]] = {}
        for cell in self.catalog.cells:
            by_skill.setdefault(cell.skill, []).append(cell)
            by_case.setdefault((cell.skill, cell.case), []).append(cell)
        return {
            "recipe_digest": self.catalog.digest,
            "source_table_digest": self.catalog.sources.digest,
            "round": self.round_index,
            "budget": self.budget,
            "updates": len(self._commits),
            "remaining_steps": self.remaining_steps,
            "max_original_step_uses": max(self._uses.values(), default=0),
            "critical_targets": [
                {"skill": skill, "tag": tag, "committed": count}
                for (skill, tag), count in sorted(self._critical.items())
            ],
            "totals": metrics(self.catalog.cells),
            "families": {
                family: metrics([cell for skill in skills for cell in by_skill[skill]])
                for family, skills in self.catalog.families
            },
            "skills": {
                str(skill): {
                    "scenario": self.catalog._scenario_names[skill],
                    "initial_weight": str(self.catalog._initial[skill]),
                    "weight": str(self._weights[skill]),
                    **metrics(cells),
                }
                for skill, cells in by_skill.items()
            },
            "cases": [
                {"skill": skill, "case": case, **metrics(cells)}
                for (skill, case), cells in by_case.items()
            ],
            "cells": [
                {"skill": cell.skill, "case": cell.case, "layout": cell.layout, **metrics((cell,))}
                for cell in self.catalog.cells
            ],
            "rounding": deepcopy(self._rounding),
        }

    def checkpoint(self) -> dict[str, Any]:
        """Serialize committed updates and pending leases without any sample data."""
        return {
            "version": _CHECKPOINT_VERSION,
            "recipe_digest": self.catalog.digest,
            "source_table_digest": self.catalog.sources.digest,
            "families": [[family, list(skills)] for family, skills in self.catalog.families],
            "round": self.round_index,
            "budget": self.budget,
            "weights": {str(skill): str(weight) for skill, weight in self._weights.items()},
            "rotation": self._rotation.copy(),
            "carry": [[_path(cell), count] for cell, count in self._carry.items() if count],
            "next_lease": self._next_lease,
            "lookback": self._lookback,
            "progress": self._progress(),
            "attempts": [
                [_path(cell), [list(attempt) for attempt in attempts]]
                for cell, attempts in self._attempts.items()
            ],
            "commits": [[_encode(window) for window in update] for update in self._commits],
            "pending": [[key, _encode(window)] for key, window in self._pending.items()],
        }

    def _progress(self) -> dict[str, int]:
        return {
            "updates": len(self._commits),
            "committed": self._used_total,
            "deduplicated": len(self._uses),
            "cursor": self._cursor,
        }

    @classmethod
    def restore(cls, catalog: QuotaCatalog, state: Mapping[str, Any]) -> QuotaScheduler:
        """Validate a checkpoint, replay committed updates and release unfinished leases."""
        try:
            return cls._restore(catalog, state)
        except (ValueError, TypeError, KeyError, AttributeError, ZeroDivisionError) as exc:
            raise ValueError(f"invalid quota checkpoint: {exc}") from exc

    @classmethod
    def _restore(cls, catalog: QuotaCatalog, state: Mapping[str, Any]) -> QuotaScheduler:
        if type(state["version"]) is not int or state["version"] != _CHECKPOINT_VERSION:
            raise ValueError("unsupported checkpoint version")
        families = [[family, list(skills)] for family, skills in catalog.families]
        if state["recipe_digest"] != catalog.digest or state["families"] != families:
            raise ValueError("checkpoint belongs to a different recipe or family assignment")
        if state["source_table_digest"] != catalog.sources.digest:
            raise ValueError("checkpoint belongs to a different source table")
        carry = {_decode_cell(path): debt for path, debt in state["carry"]}
        weights = {int(skill): Fraction(str(weight)) for skill, weight in state["weights"].items()}
        if len(carry) != len(state["carry"]) or set(state["weights"]) != set(map(str, weights)):
            raise ValueError("duplicate carry or invalid weight keys")
        initial = catalog._initial
        if weights.keys() != initial.keys() or sum(weights.values()) != 1:
            raise ValueError("weights must sum to one and cover all primary skills")
        if any(
            not _FLOOR * initial[skill] <= weight <= _CAP * initial[skill]
            for skill, weight in weights.items()
        ):
            raise ValueError("weights violate the initial-share floor or cap")
        if carry.keys() - catalog._cell_order.keys() or any(
            type(debt) is not int for debt in carry.values()
        ):
            raise ValueError("invalid carried debt")
        rotation = state["rotation"]
        sizes = _parts(catalog)
        if any(
            key not in sizes or _integer(cursor, "cursor") >= sizes[key]
            for key, cursor in rotation.items()
        ):
            raise ValueError("invalid rounding rotation")
        result = cls.__new__(cls)
        result._start(
            catalog,
            _integer(state["budget"], "budget", minimum=1),
            weights,
            _integer(state["lookback"], "attempt lookback", minimum=1),
            _integer(state["round"], "round index"),
            rotation,
            carry,
            1,
        )
        for path, attempts in state["attempts"]:
            cell = _decode_cell(path)
            if cell not in result._quota:
                raise ValueError(f"unknown quota cell: {cell}")
            if cell in result._attempts or not 0 < len(attempts) <= result._lookback:
                raise ValueError("invalid recent attempts")
            for steps, reason in attempts:
                _integer(steps, "usable steps")
                if (steps and reason != "") or (not steps and not _name(reason)):
                    raise ValueError(
                        "record usable steps for success or a nonempty rejection reason"
                    )
                result.record_attempt(cell, usable_steps=steps, reason=reason)

        def reserve_exact(row: Iterable[Any]) -> int:
            window = _decode(row)
            lease = result.reserve(window)
            if window != lease.window:
                raise ValueError("checkpoint exceeds per-step reuse cap")
            return lease.id

        for update in state["commits"]:
            result.commit([reserve_exact(window) for window in update])
        if state["progress"] != result._progress():
            raise ValueError("checkpoint progress does not match its committed updates")
        pending = []
        last_id = 0
        for lease_id, window in state["pending"]:
            if _integer(lease_id, "pending lease ID", minimum=1) <= last_id:
                raise ValueError("pending lease IDs must increase")
            last_id = lease_id
            pending.append(reserve_exact(window))
        next_id = _integer(state["next_lease"], "next lease", minimum=1)
        if next_id < result._next_lease or next_id <= last_id:
            raise ValueError("checkpoint would reissue a used lease")
        for lease_id in pending:
            result.release(lease_id)
        result._next_lease = next_id
        result.released_on_restore = len(pending)
        return result


@dataclass(frozen=True, slots=True)
class ValidationObservation:
    """Carry one independent source's outcome for a validation condition.

    Notes:
        Aggregate or select a single pre-registered outcome upstream when a
        source is repeated in the same condition. A paired source can appear
        in different cases, and a held-out panel may be reused across rounds.

    Attributes:
        skill: Primary skill being evaluated.
        case: Evaluated condition ID.
        source_group: Independent validation source from the frozen split.
        completed: Whether the requested interaction was completed.
        recording: Recording registered for this validation source and case.
        false_trigger: Whether an unintended trigger occurred, or None if unscored.
        released: Whether release succeeded, or None if unscored.
        recovered: Whether recovery succeeded, or None if unscored.
    """

    skill: int
    case: str
    source_group: str
    completed: bool
    false_trigger: bool | None = None
    released: bool | None = None
    recovered: bool | None = None
    recording: str = field(kw_only=True)


class _OutcomeRate(TypedDict):
    scored_sources: int
    rate: Fraction | None


class _ValidationEvidence(TypedDict):
    sources: int
    sufficient: bool
    completed: _OutcomeRate
    false_trigger: _OutcomeRate
    released: _OutcomeRate
    recovered: _OutcomeRate


@dataclass(frozen=True, slots=True)
class ValidationRound:
    """Hold condition-balanced validation results and their evidence.

    Notes:
        Construct through evaluate_validation. A skill missing the prescribed
        independent-source minimum in any condition has no eligible rate.
        Keep the same catalog, source split and evidence minimum across rounds.

    Attributes:
        round_index: Zero-based validation round number.
        rates: Exact completion rates for skills with sufficient evidence.
        evidence: Per-condition source counts, rates and auxiliary outcomes.
        family_rates: Exact macro completion rates for fully evaluated families.
        weakest: Skill with the lowest eligible rate, or None if none qualify.
        _signature: Recipe and validation criterion identity for comparisons.
    """

    round_index: int
    rates: Mapping[int, Fraction]
    evidence: Mapping[tuple[int, str], _ValidationEvidence]
    family_rates: Mapping[str, Fraction]
    weakest: int | None
    _signature: tuple[str, tuple[tuple[str, tuple[int, ...]], ...], str, int]


def evaluate_validation(
    catalog: QuotaCatalog,
    round_index: int,
    observations: Iterable[ValidationObservation],
    *,
    min_sources_per_case: int,
) -> ValidationRound:
    """Compute condition-equal rates using only assigned validation sources."""
    by_case: dict[tuple[int, str], dict[str, ValidationObservation]] = {
        (skill, case): {} for skill, cases in catalog._cases.items() for case in cases
    }
    for observation in observations:
        key = (observation.skill, observation.case)
        source, registered_cell = catalog.sources.require(
            observation.recording,
            "validation",
            source_group=observation.source_group,
        )
        if key != (registered_cell.skill, registered_cell.case):
            raise ValueError("validation recording ownership changed: condition does not match")
        if source in by_case[key]:
            raise ValueError(f"duplicate independent source for validation condition: {key}")
        by_case[key][source] = observation

    evidence: dict[tuple[int, str], _ValidationEvidence] = {}
    completed_rates: dict[tuple[int, str], Fraction] = {}
    for key, sources in by_case.items():
        sufficient = len(sources) >= min_sources_per_case
        rows = sources.values()
        completed = _outcome_rate(row.completed for row in rows)
        if sufficient and completed["rate"] is not None:
            completed_rates[key] = completed["rate"]
        evidence[key] = _ValidationEvidence(
            sources=len(sources),
            sufficient=sufficient,
            completed=completed,
            false_trigger=_outcome_rate(row.false_trigger for row in rows),
            released=_outcome_rate(row.released for row in rows),
            recovered=_outcome_rate(row.recovered for row in rows),
        )
    rates = {}
    for skill, cases in catalog._cases.items():
        keys = [(skill, case) for case in cases]
        if all(key in completed_rates for key in keys):
            rates[skill] = sum((completed_rates[key] for key in keys), Fraction()) / len(keys)
    family_rates = {
        family: sum((rates[skill] for skill in skills), Fraction()) / len(skills)
        for family, skills in catalog.families
        if all(skill in rates for skill in skills)
    }
    weakest = min(rates, key=lambda skill: (rates[skill], skill)) if rates else None
    signature = (catalog.digest, catalog.families, catalog.sources.digest, min_sources_per_case)
    return ValidationRound(round_index, rates, evidence, family_rates, weakest, signature)


def _outcome_rate(outcomes: Iterable[bool | None]) -> _OutcomeRate:
    scored = [outcome for outcome in outcomes if outcome is not None]
    return {
        "scored_sources": len(scored),
        "rate": Fraction(sum(scored), len(scored)) if scored else None,
    }


def _same_validation(catalog: QuotaCatalog, *rounds: ValidationRound) -> None:
    if rounds[0]._signature[:3] != (
        catalog.digest,
        catalog.families,
        catalog.sources.digest,
    ) or any(other._signature != rounds[0]._signature for other in rounds[1:]):
        raise ValueError("validation rounds must use the same recipe, split and evidence criterion")


def _adaptive_weights(
    initial: Mapping[int, Fraction], gaps: Mapping[int, Fraction]
) -> dict[int, Fraction]:
    scores = {skill: initial[skill] * gap for skill, gap in gaps.items()}
    if not scores:
        return dict(initial)
    score_total = sum(scores.values())
    capacities = {skill: weight * _CAP for skill, weight in initial.items()}
    weights = {
        skill: min(
            weight * _FLOOR + (1 - _FLOOR) * scores.get(skill, 0) / score_total,
            capacities[skill],
        )
        for skill, weight in initial.items()
    }
    while (excess := 1 - sum(weights.values())) > 0:
        remaining = [skill for skill, weight in weights.items() if weight < capacities[skill]]
        base = sum(initial[skill] for skill in remaining)
        for skill in remaining:
            weights[skill] = min(capacities[skill], weights[skill] + excess * initial[skill] / base)
    return weights


def recommend_weights(
    catalog: QuotaCatalog,
    previous: ValidationRound,
    current: ValidationRound,
    *,
    targets: Mapping[int, Fraction],
    stable: ValidationRound,
    decline_tolerance: Fraction,
    coverage_confirmed: Iterable[int],
) -> tuple[dict[int, Fraction], dict[int, Fraction]]:
    """Return next-round weights and evidence-qualified gaps.

    Coverage confirmation is supplied by the caller after ruling out start,
    label, teacher and timing faults. Both consecutive rounds must show a
    shortfall against target or a decline exceeding the pre-registered
    tolerance. Only the current gap determines the size of an adjustment.
    """
    _same_validation(catalog, previous, current, stable)
    initial = catalog.initial_weights
    confirmed = set(coverage_confirmed)
    if current.round_index != previous.round_index + _VALIDATION_ROUNDS - 1:
        return initial, {}

    def gap(skill: int, rate: Fraction) -> Fraction:
        decline = stable.rates.get(skill, rate) - rate
        return max(
            Fraction(),
            targets[skill] - rate,
            decline if decline > decline_tolerance else Fraction(),
        )

    gaps = {}
    for skill in initial:
        if skill in confirmed and skill in previous.rates and skill in current.rates:
            current_gap = gap(skill, current.rates[skill])
            if current_gap > 0 and gap(skill, previous.rates[skill]) > 0:
                gaps[skill] = current_gap
    return _adaptive_weights(initial, gaps), gaps


def review_adjustment(
    catalog: QuotaCatalog,
    before: ValidationRound,
    after: ValidationRound,
    *,
    weakest_skill: int,
    old_weights: Mapping[int, Fraction],
    adjusted_weights: Mapping[int, Fraction],
    decline_tolerance: Fraction,
) -> tuple[dict[int, Fraction], str]:
    """Keep an adjustment only when the monitored weak skill improves safely."""
    _same_validation(catalog, before, after)
    skills = catalog._initial.keys()
    if (
        after.round_index != before.round_index + 1
        or before.rates.keys() != skills
        or after.rates.keys() != skills
    ):
        return dict(old_weights), "insufficient_evidence"
    if after.rates[weakest_skill] <= before.rates[weakest_skill]:
        return dict(old_weights), "weak_skill_not_improved"
    if any(
        before.rates[skill] - after.rates[skill] > decline_tolerance
        for skill in skills
        if skill != weakest_skill
    ):
        return dict(old_weights), "other_skill_declined"
    return dict(adjusted_weights), "kept"


def _exercise_baseline_windows(
    quotas: Mapping[Cell, int],
    feedback_scores: Mapping[str, Mapping[str, Mapping[str, Any]]],
    register: Callable[[str, Cell], None],
) -> dict[Cell, deque[Window]]:
    """Build a satisfiable accounting baseline, separate from the finite-supply check."""
    queues = {}
    for index, (cell, quota) in enumerate(quotas.items()):
        windows = deque()
        offset = 0
        while offset < quota:
            if cell.skill == 23:
                score = feedback_scores[cell.case]["positive"]
                start, stop = score["loss_start_tick"], score["elapsed_steps"] + 1
                width = min(stop - start, quota - offset)
                source = f"baseline:feedback:{index}:{offset}"
                register(source, cell)
                windows.append(
                    window_from_score(
                        cell, source, source, (0, stop), range(start, start + width), score
                    )
                )
                offset += width
                continue
            width = min((4, 8, 16)[(index + len(windows)) % 3], quota - offset)
            source = f"baseline:{index}:{len(windows) // 3}"
            register(source, cell)
            start = offset
            windows.append(
                Window(
                    cell,
                    source,
                    source,
                    tuple(range(start, start + width)),
                    ((start, ("press", "hold", "release")[len(windows) % 3]),),
                )
            )
            offset += width
        queues[cell] = windows
    return queues


def _exercise_drain(scheduler: QuotaScheduler, queues: Mapping[Cell, deque[Window]]) -> None:
    while scheduler.remaining_steps:
        batch = []
        for _ in range(8):
            lease = scheduler.schedule(queue[0] for queue in queues.values() if queue)
            if lease is None:
                break
            queues[lease.window.cell].popleft()
            batch.append(lease.id)
        if not batch:
            break
        scheduler.commit(batch)


def _exercise_finite_windows(
    catalog: QuotaCatalog, register: Callable[[str, Cell], None]
) -> dict[Cell, tuple[int | str, ...]]:
    """Author supply independently of any quota, including an entirely missing leaf."""
    easy, rare, unserved = catalog.cells[:3]
    manifest: dict[Cell, tuple[int | str, ...]] = {
        easy: (16, 16, 16, 16, 16, 16, 16, 16),
        rare: (4, "rejected", 12),
        unserved: ("rejected", "timeout"),
    }
    for index, (cell, segments) in enumerate(manifest.items()):
        for ordinal, count in enumerate(segments):
            if isinstance(count, int):
                register(f"finite:{index}:{ordinal}", cell)
    return manifest


def _exercise_finite_supply(
    catalog: QuotaCatalog, manifest: Mapping[Cell, tuple[int | str, ...]]
) -> dict[str, Any]:
    scheduler = QuotaScheduler(catalog, _EXERCISE_BUDGET)
    queues = {}
    offered = rejected = 0
    for index, (cell, segments) in enumerate(manifest.items()):
        queue = deque()
        for ordinal, count in enumerate(segments):
            if isinstance(count, int):
                recording = f"finite:{index}:{ordinal}"
                queue.append(Window(cell, recording, recording, tuple(range(count))))
                scheduler.record_attempt(cell, usable_steps=count)
                offered += count
            else:
                scheduler.record_attempt(cell, reason=count)
                rejected += 1
        queues[cell] = queue
    _exercise_drain(scheduler, queues)
    _, rare, unserved = manifest
    audit = scheduler.report()
    counts = audit["totals"]
    unserved_committed = next(
        row["committed"]
        for row in audit["cells"]
        if [row["skill"], row["case"], row["layout"]] == _path(unserved)
    )
    if counts["committed"] >= offered or scheduler.debt(rare) <= 0:
        raise ValueError("finite exercise failed to preserve shortages despite surplus elsewhere")
    return {
        "offered_steps": offered,
        "rejected_segments": rejected,
        "committed_steps": counts["committed"],
        "missing_steps": scheduler.remaining_steps,
        "unfilled_leaf_steps": counts["unfilled_steps"],
        "unused_qualified_steps": offered - counts["committed"],
        "rare": scheduler.estimate(rare, segment_budget=2),
        "unserved": {
            "committed": unserved_committed,
            "debt": scheduler.debt(unserved),
            **scheduler.estimate(unserved, segment_budget=2),
        },
    }


_Args = ParamSpec("_Args")


def _require_rejection(
    operation: Callable[_Args, object], reason: str, *args: _Args.args, **kwargs: _Args.kwargs
) -> bool:
    try:
        operation(*args, **kwargs)
    except ValueError as error:
        if reason in str(error):
            return True
        raise
    raise ValueError(f"offline fixture failed to reject: {reason}")


def _validation_recording(source: str, skill: int, case: str) -> str:
    return f"{source}:{skill}:{case}"


def _exercise_source_checks(
    catalog: QuotaCatalog, contrast_windows: Sequence[Window]
) -> dict[str, Any]:
    scheduler = QuotaScheduler(catalog, _EXERCISE_BUDGET)
    cell, changed = catalog.cells[:2]
    training = Window(cell, "source", "segment", (0,))
    scheduler.commit([scheduler.reserve(training).id])
    training_result = ValidationObservation(
        cell.skill, cell.case, "source", True, recording="segment"
    )

    def evaluate(observation: ValidationObservation) -> ValidationRound:
        return evaluate_validation(catalog, 0, [observation], min_sources_per_case=1)

    held_out = "validation:left"
    held_out_recording = _validation_recording(held_out, cell.skill, cell.case)
    held_out_result = ValidationObservation(
        cell.skill,
        cell.case,
        held_out,
        True,
        recording=held_out_recording,
    )
    evaluate(held_out_result)
    sealed = ValidationObservation(cell.skill, cell.case, "sealed", True, recording="sealed")
    catalog.sources.require("sealed", "test", source_group="sealed", cell=cell)
    for window in contrast_windows:
        scheduler.commit([scheduler.reserve(window).id])
    recorded = [window.recording for window in contrast_windows]
    members = list(
        dict.fromkeys((window.cell.skill, window.cell.case) for window in contrast_windows)
    )
    following = scheduler.next_round(_EXERCISE_BUDGET)
    restored = QuotaScheduler.restore(catalog, following.checkpoint())
    restored.commit([restored.reserve(training).id])
    return {
        "contrast": catalog.sources.contrast_counts(members, recorded, purpose="train"),
        "training_then_validation_rejected": _require_rejection(
            lambda: evaluate(training_result),
            "not eligible for validation",
        ),
        "validation_then_training_rejected": _require_rejection(
            lambda: scheduler.reserve(Window(cell, held_out, held_out_recording, (0,))),
            "not eligible for train",
        ),
        "sealed_to_validation_rejected": _require_rejection(
            lambda: evaluate(sealed),
            "not eligible for validation",
        ),
        "sealed_to_training_rejected": _require_rejection(
            lambda: scheduler.reserve(Window(cell, "sealed", "sealed", (0,))),
            "not eligible for train",
        ),
        "recording_reassignment_after_restore_rejected": _require_rejection(
            lambda: restored.reserve(Window(changed, "source", "segment", (0,))),
            "ownership changed",
        ),
    }


def _exercise_feedback_admission(
    catalog: QuotaCatalog,
    baselines: Mapping[Cell, deque[Window]],
    scores: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> list[dict[str, Any]]:
    report = []
    ledger = QuotaScheduler(catalog, _EXERCISE_BUDGET)
    for case, pair in scores.items():
        cell = Cell(23, case, catalog._layouts[23][0])
        window = baselines[cell][0]
        # Skill 23 baselines are created only by window_from_score.
        window_range = cast(tuple[int, int], window.window_range)
        good, bad = pair["positive"], pair["negative"]
        feedback, stop = good["loss_feedback_tick"], good["elapsed_steps"] + 1
        lease = ledger.reserve(window)
        ledger.commit([lease.id])
        report.append(
            {
                "case": case,
                "feedback_tick": feedback,
                "window_range": list(window_range),
                "feedback_in_window": window_range[0] <= feedback < window_range[1],
                "supervised_steps": list(lease.window.loss_steps),
                "feedback_outside_rejected": _require_rejection(
                    window_from_score,
                    "feedback must be inside",
                    cell,
                    window.source_group,
                    window.recording,
                    (feedback + 1, stop),
                    range(feedback + 1, stop),
                    good,
                ),
                "failed_score_rejected": _require_rejection(
                    window_from_score,
                    "failed score",
                    cell,
                    window.source_group,
                    window.recording,
                    (0, stop),
                    range(stop),
                    bad,
                ),
            }
        )
    return report


def _exercise_recovery(catalog: QuotaCatalog) -> dict[str, Any]:
    scheduler = QuotaScheduler(catalog, _EXERCISE_BUDGET)
    cell, other, timeout = catalog.cells[:3]
    first = Window(cell, "source", "segment", tuple(range(8)))
    overlap = Window(cell, "source", "segment", tuple(range(4, 12)))
    scheduler.record_attempt(cell, usable_steps=8)
    scheduler.record_attempt(cell, reason="rejected")
    scheduler.record_attempt(cell, usable_steps=16)
    scheduler.record_attempt(other, reason="rejected")
    scheduler.record_attempt(timeout, usable_steps=4)
    scheduler.record_attempt(timeout, reason="timeout")
    estimates = {
        "mixed_qualified_lengths": scheduler.estimate(cell, segment_budget=3),
        "no_qualified_segments": scheduler.estimate(other, segment_budget=3),
        "timed_out": scheduler.estimate(timeout, segment_budget=3),
        "probe": scheduler.estimate(catalog.cells[3], segment_budget=3),
    }
    lease = scheduler.reserve(first)
    debt_reserved = scheduler.debt(cell)
    scheduler.release(lease.id)
    debt_returned = scheduler.debt(cell)
    initial = scheduler.reserve(first)
    scheduler.commit([initial.id], actual={initial.id: tuple(range(1, 8))})
    for _ in range(3):
        scheduler.commit([scheduler.reserve(overlap).id])
    pending = scheduler.schedule([overlap])
    if pending is None:
        raise ValueError("fixture did not reserve unsaturated targets in the overlap")
    restored = QuotaScheduler.restore(catalog, scheduler.checkpoint())
    resumed = restored.schedule([overlap])
    if resumed is None or pending.window != resumed.window:
        raise ValueError("interruption changed the next scheduled window")
    restored.commit([resumed.id])
    scheduler.commit([pending.id])
    result = restored.report()
    if result != scheduler.report():
        raise ValueError("interruption changed the committed quota results")
    return {
        "released_lease_restored_steps": debt_returned - debt_reserved,
        "released_after_interruption": restored.released_on_restore,
        "next_window_matches": resumed.window == pending.window,
        "resumed_loss_steps": list(resumed.window.loss_steps),
        "max_original_step_uses": result["max_original_step_uses"],
        "counts": result["totals"],
        "estimates": estimates,
    }


def _exercise_adaptation(catalog: QuotaCatalog) -> dict[str, Any]:
    weak = 11
    sources = ("validation:left", "validation:right")

    def evaluate(
        index: int,
        *,
        weak_complete: bool = True,
        enough_sources: bool = True,
        regress: bool = False,
    ) -> ValidationRound:
        observations = (
            ValidationObservation(
                skill,
                case,
                source,
                (skill != weak or weak_complete) and (skill != 1 or not regress),
                recording=_validation_recording(source, skill, case),
            )
            for skill, cases in catalog._cases.items()
            for case in cases
            for source in sources
            if skill != weak or enough_sources or source != "validation:right"
        )
        return evaluate_validation(catalog, index, observations, min_sources_per_case=2)

    initial = catalog.initial_weights
    targets = dict.fromkeys(initial, Fraction("0.8"))
    stable, previous, current = (
        evaluate(0),
        evaluate(1, weak_complete=False),
        evaluate(2, weak_complete=False),
    )
    met = evaluate(2)
    insufficient = evaluate(2, weak_complete=False, enough_sources=False)
    tolerance = Fraction("0.1")

    def recommend(
        first: ValidationRound, second: ValidationRound, confirmed: Iterable[int] = (weak,)
    ) -> tuple[dict[int, Fraction], dict[int, Fraction]]:
        return recommend_weights(
            catalog,
            first,
            second,
            targets=targets,
            stable=stable,
            decline_tolerance=tolerance,
            coverage_confirmed=confirmed,
        )

    adapted, gaps = recommend(previous, current)
    adjusted_round = QuotaScheduler(catalog, _EXERCISE_BUDGET, weights=adapted)
    exhausted, no_gain = review_adjustment(
        catalog,
        current,
        evaluate(3, weak_complete=False),
        weakest_skill=weak,
        old_weights=initial,
        adjusted_weights=adapted,
        decline_tolerance=tolerance,
    )
    reverted, declined = review_adjustment(
        catalog,
        current,
        evaluate(3, regress=True),
        weakest_skill=weak,
        old_weights=initial,
        adjusted_weights=adapted,
        decline_tolerance=tolerance,
    )
    kept, improved = review_adjustment(
        catalog,
        current,
        evaluate(3),
        weakest_skill=weak,
        old_weights=initial,
        adjusted_weights=adapted,
        decline_tolerance=tolerance,
    )
    return {
        "weak_skill": weak,
        "independent_sources_required_per_case": 2,
        "previous_completion": str(previous.rates[weak]),
        "current_completion": str(current.rates[weak]),
        "stable_completion": str(stable.rates[weak]),
        "all_meet_uses_initial": recommend(evaluate(1), met)[0] == initial,
        "one_weak_round_uses_initial": recommend(evaluate(1), current)[0] == initial,
        "insufficient_sources_uses_initial": recommend(previous, insufficient)[0] == initial,
        "unconfirmed_cause_uses_initial": recommend(previous, current, ())[0] == initial,
        "gaps": {str(skill): str(gap) for skill, gap in gaps.items()},
        "exact_weight_total": str(sum(adapted.values())),
        "rounded_total": sum(adjusted_round.quota.values()),
        "min_multiplier": str(min(adapted[skill] / base for skill, base in initial.items())),
        "max_multiplier": str(max(adapted[skill] / base for skill, base in initial.items())),
        "floor_respected": all(adapted[skill] >= _FLOOR * base for skill, base in initial.items()),
        "cap_respected": all(adapted[skill] <= _CAP * base for skill, base in initial.items()),
        "skills": adjusted_round.report()["skills"],
        "no_improvement_review": {"status": no_gain, "restored_previous": exhausted == initial},
        "regression_review": {"status": declined, "restored_previous": reverted == initial},
        "improvement_review": {"status": improved, "retained_adjustment": kept == adapted},
    }


def exercise(
    recipe: Recipe, feedback_scores: Mapping[str, Mapping[str, Mapping[str, Any]]]
) -> dict[str, Any]:
    """Exercise full-mode allocation using the preflight's scored skill 23 fixtures."""
    _check_full_profile(recipe.full)
    blueprint = QuotaCatalog(recipe)
    if len(blueprint._cases) != 32 or len(blueprint.families) != 6 or len(blueprint.cells) != 266:
        raise ValueError("fixed full exercise requires the 6-family, 32-skill, 266-cell recipe")
    expected = (
        (range(1, 8), 3700),
        (range(8, 11), 2500),
        (range(11, 19), 4000),
        (range(19, 24), 3100),
        (range(24, 28), 2800),
        (range(28, 33), 3100),
    )
    quotas = QuotaScheduler(blueprint, _EXERCISE_BUDGET).quota
    if not all(quotas.values()) or sum(map(len, blueprint._cases.values())) != 97:
        raise ValueError(
            "fixed full exercise requires positive quotas for all 97 cases and layouts"
        )
    for (family, skills), (expected_skills, expected_quota) in zip(
        blueprint.families, expected, strict=True
    ):
        quota = sum(count for cell, count in quotas.items() if cell.skill in skills)
        if skills != tuple(expected_skills) or quota != expected_quota:
            raise ValueError(f"full exercise did not match reference skills or quota for {family}")

    purposes: dict[str, SourcePurpose] = {}
    recordings: dict[str, tuple[str, Cell]] = {}

    def register(
        source: str, cell: Cell, *, purpose: SourcePurpose = "train", recording: str | None = None
    ) -> None:
        if purposes.setdefault(source, purpose) != purpose:
            raise ValueError("exercise source purpose changed")
        if recordings.setdefault(recording or source, (source, cell)) != (source, cell):
            raise ValueError("exercise recording ownership changed")

    baselines = _exercise_baseline_windows(quotas, feedback_scores, register)
    finite = _exercise_finite_windows(blueprint, register)
    register("source", blueprint.cells[0], recording="segment")
    register("sealed", blueprint.cells[0], purpose="test")
    for skill, cases in blueprint._cases.items():
        for case in cases:
            cell = Cell(skill, case, blueprint._layouts[skill][0])
            for source in ("validation:left", "validation:right"):
                register(
                    source,
                    cell,
                    purpose="validation",
                    recording=_validation_recording(source, skill, case),
                )
    contrasts = []
    for index, (group, case) in enumerate(
        (("paired", "coin"), ("paired", "key"), ("paired", "coin"), ("unmatched", "key"))
    ):
        cell = Cell(19, case, blueprint._layouts[19][0])
        recording = f"contrast:{index}"
        register(group, cell, recording=recording)
        contrasts.append(Window(cell, group, recording, (0,)))

    catalog = QuotaCatalog(recipe, sources=SourceTable(purposes, recordings))
    scheduler = QuotaScheduler(catalog, _EXERCISE_BUDGET)
    admission = _exercise_feedback_admission(catalog, baselines, feedback_scores)
    _exercise_drain(scheduler, baselines)
    run = scheduler.report()
    if any(cell["quota"] != cell["committed"] for cell in run["cells"]):
        raise ValueError("full accounting baseline could not meet its per-cell quotas")
    return {
        "mode": "full",
        "validation": "offline_synthetic",
        "training_eligible": False,
        **run,
        "recovery_and_supply": _exercise_recovery(catalog),
        "finite_supply": _exercise_finite_supply(catalog, finite),
        "source_isolation": _exercise_source_checks(catalog, contrasts),
        "skill_23_admission": admission,
        "adaptation": _exercise_adaptation(catalog),
    }
