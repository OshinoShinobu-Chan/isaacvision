"""Interleave the fixed smoke sources and charge only committed loss positions."""

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from math import ceil
from typing import TYPE_CHECKING, Any, TypedDict

from isaacvision.models.worldtoken.spec import HISTORY

from ..runtime.artifacts import canonical, digest

if TYPE_CHECKING:
    from ..scenario.schedule import Trial

SCENES = ("pickup", "chest", "switch_drop", "move_shoot")
_ORDER = ((1, 3, 2, 4, 5, 0), (0, 3, 2, 4, 5, 1), (1, 0, 5, 2, 4, 3), (0, 1, 2, 3, 4, 5))
UPDATES = 12
BATCH = 8
_REUSE = 4


def rounds(plan: Mapping[str, Sequence["Trial"]]) -> tuple[tuple["Trial", ...], ...]:
    """Return six batches of four dispatches, with no retries or substitutions."""
    groups = [[t for t in plan["train"] if t.scenario == name] for name in SCENES]
    return tuple(
        tuple(group[order[i]] for group, order in zip(groups, _ORDER, strict=True))
        for i in range(6)
    )


def roster(plan: Mapping[str, Sequence["Trial"]], stage: str) -> dict[str, "Trial"]:
    """List the exact trial and actor identities assigned to this stage, including previews."""
    if stage == "check":
        return {}
    if stage in ("screen", "evaluate"):
        scope = "screen" if stage == "screen" else "policy"
        return {f"{t.key}.{i}": t for t in plan[scope] for i in (0, 1)}
    cohorts = rounds(plan)
    if stage == "pause":
        trials = cohorts[0]
    else:
        start = {"train": 0, "resume": 1}[stage]
        training = cohorts[start:]
        trials = (*[t for group in training for t in group], *plan["debug"], *plan["preview"])
    return {t.key: t for t in trials}


@dataclass(frozen=True, slots=True)
class Window:
    """Select a nonempty slice of supervised decisions within one approved episode.

    Notes:
        The collector also reads up to 15 earlier observations from the same
        episode. Those context positions never incur loss or a quota charge.

    Attributes:
        key (str): Unique registered trial key, never a model feature.
        start (int): First supervised position, zero based, inclusive.
        stop (int): Exclusive decision bound, at most 96.
    """

    key: str
    start: int
    stop: int

    @property
    def context(self) -> int:
        return max(0, self.start - HISTORY + 1)

    def __len__(self) -> int:
        return self.stop - self.start


_Schedule = tuple[tuple["Trial", ...], ...]
_Pair = tuple[tuple[Window, ...], tuple[Window, ...]]
WindowCache = dict[tuple[_Schedule, int, tuple[int, ...]], _Pair]


def slices(key: str, steps: int, *, reverse: bool = False) -> Iterator[Window]:
    """Cover every decision once, optionally anchoring on the final release."""
    for i in range(0, steps, HISTORY):
        end = min(i + HISTORY, steps)
        yield Window(key, steps - end, steps - i) if reverse else Window(key, i, end)


def batches(trials: Sequence["Trial"], lengths: Mapping[str, int]) -> _Pair:
    """Prioritize coverage, then balance reuse within one four-episode cohort."""
    groups = [list(slices(t.key, lengths[t.key], reverse=t.case == "drop_card")) for t in trials]
    order = (0, 2, 1, 3)
    spans = [
        groups[j][i] for i in range(max(map(len, groups))) for j in order if len(groups[j]) > i
    ]
    if len(spans) > BATCH * 2:
        raise ValueError("cohort cannot fit in two updates")
    # Give less-used positions priority, breaking ties by the amount of
    # supervision their episode already receives. Preserve the same order at replay.
    uses = Counter(spans)
    charged = Counter(lengths)
    choices = tuple(spans)
    while len(spans) < BATCH * 2:
        window = min(choices, key=lambda w: (uses[w], charged[w.key]))
        if uses[window] >= _REUSE:
            raise ValueError("not enough accepted positions to fill the registered batch")
        uses[window] += 1
        charged[window.key] += len(window)
        spans.append(window)
    return tuple(spans[:BATCH]), tuple(spans[BATCH:])


def cohort_windows(
    schedule: _Schedule, cohort: int, lengths: Mapping[str, int], cache: WindowCache
) -> _Pair:
    """Share immutable batches within one live stream, keyed by frozen trials and lengths."""
    trials = schedule[cohort]
    key = schedule, cohort, tuple(lengths[t.key] for t in trials)
    if key not in cache:
        cache[key] = batches(trials, lengths)
    return cache[key]


class _EpisodeCounts(TypedDict):
    source: str
    scene: str
    case: str
    layout: str
    planned: int
    committed: int
    remaining: int
    unique: int
    approval: str


class _SceneCounts(TypedDict):
    committed: int
    unique: int
    sources: int
    segments: int
    remaining: int
    mean_update_share: float | None


class Accounting(TypedDict):
    """Quota and dispatch totals for an ordered ledger prefix.

    Notes:
        The accounting audit derives every count from the registered batches.
        The digest binds the rows actually supplied, including evidence fields.

    Attributes:
        step (int): Number of updates in the prefix.
        next_cohort (int): Zero-based index of the next cohort.
        next_batch (int): Zero-based batch index within that cohort.
        dispatched (int): Number of episodes whose first batch has been dispatched.
        remaining (list[str]): Registered episode keys not yet dispatched, in order.
        targets (int): Total charged positions, including reuse.
        unique (int): Number of distinct episode positions charged.
        sources (int): Number of independent sources charged.
        peak_uses (int): Largest charge count for one position, zero for an empty ledger.
        reuse (float | None): Mean charges per position, None if no positions were charged.
        scenes (dict[str, _SceneCounts]): Per-scene counts and contribution shares.
        episodes (dict[str, _EpisodeCounts]): Per-episode quotas, counts and approval digests.
        updates (str): Canonical digest of the ordered ledger prefix.
    """

    step: int
    next_cohort: int
    next_batch: int
    dispatched: int
    remaining: list[str]
    targets: int
    unique: int
    sources: int
    peak_uses: int
    reuse: float | None
    scenes: dict[str, _SceneCounts]
    episodes: dict[str, _EpisodeCounts]
    updates: str


def accounting(
    plan: Mapping[str, Sequence["Trial"]],
    commits: list[dict[str, Any]],
    cache: WindowCache | None = None,
) -> Accounting:
    """Rebuild the ledger prefix and audit usage per decision position.

    Only a live stream passes its cache. Replay independently regenerates every batch.
    """
    schedule = rounds(plan)
    if not isinstance(commits, list) or len(commits) > UPDATES:
        raise ValueError("invalid update ledger")
    order = [t for group in schedule for t in group]
    tasks = {t.key: t for t in order}
    counts, usage = Counter(), Counter()
    contributions = dict.fromkeys(SCENES, 0.0)
    signatures, traces, planned = {}, set(), Counter()
    for offset in range(0, len(commits), 2):
        cohort = schedule[offset // 2]
        updates = commits[offset : offset + 2]
        details = updates[0]["episodes"]
        lengths = {k: v["steps"] for k, v in details.items()}
        if set(lengths) != {t.key for t in cohort}:
            raise ValueError("four assigned training episodes required")
        if any(type(steps) is not int or not 1 <= steps <= 96 for steps in lengths.values()):
            raise ValueError("invalid episode length")
        pair = (
            batches(cohort, lengths)
            if cache is None
            else cohort_windows(schedule, offset // 2, lengths, cache)
        )
        approvals = {k: digest(v) for k, v in details.items()}
        if len(updates) == 2 and canonical(details) != canonical(updates[1]["episodes"]):
            raise ValueError("changed episode approval between updates")
        signatures.update(approvals)
        for trial in cohort:
            item = details[trial.key]
            if item["source"] != trial.source or item["trace"] in traces:
                raise ValueError("changed episode source or reused trace")
            traces.add(item["trace"])
        for batch in pair:
            for window in batch:
                planned[window.key] += len(window)
        for index, entry in enumerate(updates):
            expected = pair[index]
            n = sum(map(len, expected))
            if (
                type(entry["step"]) is not int
                or entry["step"] != offset + index + 1
                or canonical(entry["windows"]) != canonical([asdict(w) for w in expected])
                or type(entry["targets"]) is not int
                or entry["targets"] != n
            ):
                raise ValueError("changed window, update order, cursor or target count")
            for window in expected:
                counts[window.key] += len(window)
                usage.update((window.key, i) for i in range(window.start, window.stop))
                contributions[tasks[window.key].scenario] += len(window) / n
    peak_uses = max(usage.values(), default=0)
    # Different windows can charge the same position. The quota applies to positions.
    if peak_uses > _REUSE:
        raise ValueError("unregistered target reuse")
    seen = [t for t in order if t.key in signatures]
    row_counts = Counter(k for k, _ in usage)
    rows = {
        t.key: _EpisodeCounts(
            source=t.source,
            scene=t.scenario,
            case=t.case,
            layout=t.layout,
            planned=planned[t.key],
            committed=counts[t.key],
            remaining=planned[t.key] - counts[t.key],
            unique=row_counts[t.key],
            approval=signatures[t.key],
        )
        for t in seen
    }
    by_scene = {}
    for scene in SCENES:
        group = [t for t in seen if t.scenario == scene]
        by_scene[scene] = _SceneCounts(
            committed=sum(counts[t.key] for t in group),
            unique=sum(row_counts[t.key] for t in group),
            sources=len({t.source for t in group if counts[t.key]}),
            segments=len(group),
            remaining=6 - len(group),
            mean_update_share=contributions[scene] / len(commits) if commits else None,
        )
    targets = counts.total()
    return Accounting(
        step=len(commits),
        next_cohort=len(commits) // 2,
        next_batch=len(commits) % 2,
        dispatched=4 * ceil(len(commits) / 2),
        remaining=[t.key for t in order if t.key not in signatures],
        targets=targets,
        unique=len(usage),
        sources=len({t.source for t in seen if counts[t.key]}),
        peak_uses=peak_uses,
        reuse=targets / len(usage) if usage else None,
        scenes=by_scene,
        episodes=rows,
        updates=digest(commits),
    )
