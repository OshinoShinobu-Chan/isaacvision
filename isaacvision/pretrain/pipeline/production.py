"""Supply one cohort in bounded waves while the learner consumes its predecessor."""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic_ns

from ..data.admission import checked_episode, choose, inspect_episode
from ..data.packing import Episode
from ..data.pool import FramePool, Ticket
from ..runtime.artifacts import digest, publish, verify_file
from ..scenario.schedule import Trial
from .evaluate import consume_policy
from .session import authorize, received, release
from .workers import request, results

_Wave = list[tuple[dict, Trial, Ticket]]
_Preview = tuple[dict, Trial, dict, int]


@dataclass(slots=True)
class Cohort:
    """A group of approved demonstrations handed to the learner together.

    Notes:
        The reviewer populates these maps by ticket key before handing them to
        the training thread. Only details go into the persistent update ledger.

    Attributes:
        episodes (dict[str, Episode]): Read-only model inputs and frame tickets.
        samples (dict[str, dict]): Public projections and measured clocks for prefix tests.
        details (dict[str, dict]): Publication digests, step counts and timings.
    """

    episodes: dict[str, Episode] = field(default_factory=dict)
    samples: dict[str, dict] = field(default_factory=dict)
    details: dict[str, dict] = field(default_factory=dict)

    def verify(self, directory: Path) -> None:
        """Detect file replacement while this cohort waited in the queue."""
        for key, row in self.details.items():
            verify_file(directory / f"{key}.json", expected=row["trace"])
            verify_file(directory / f"{key}.approval.json", expected=row["approval"])

    def retire(self, pool: FramePool) -> None:
        """Reject further reads after the last synchronous copy."""
        for episode in self.episodes.values():
            pool.retire(episode.ticket)


def _priority(trial: Trial) -> int:
    # Keep the long tasks in the first wave. This affects assignment to
    # production lanes only, never the sample order or a teacher decision.
    if trial.case == "drop_card":
        return 0
    if trial.layout == "detour" or trial.case == "no_access":
        return 1
    return 3 if trial.case == "switch_active" else 2


def _waves(run, pool: FramePool, teachers: Sequence[dict], trials: Sequence[Trial]) -> list[_Wave]:
    ordered = sorted(trials, key=_priority)
    waves: list[_Wave] = []
    # There are never more than four in use plus these four reservations.
    # Do not start even the first actor if the whole cohort cannot fit.
    for i, trial in enumerate(ordered):
        slot = i % len(teachers)
        if not slot:
            waves.append([])
        ticket = pool.reserve(slot, trial.key, trial.binding(run.recipe)[1].max_steps + 1)
        if ticket is None:
            run.progress.alert("starved", "pool", digest(trial.key))
            raise RuntimeError("no space for a complete production cohort")
        waves[-1].append((teachers[slot], trial, ticket))
    return waves


def _start(run, table: dict, references: dict, wave: _Wave, preview: _Preview | None = None):
    turns = [request(run, worker, task, ticket=ticket) for worker, task, ticket in wave]
    model = None
    if preview is not None:
        client, trial, actor, number = preview
        model = request(run, client, trial, actor=actor, generation=number)
    authorize(run, turns + ([model] if model else []), references)
    for turn in turns:
        turn["selection"] = choose(run, table, turn)
    if model:
        run.progress.activity("policy", 1)
        release(run, model)
    for turn in turns:
        run.progress.activity("teacher", 1)
        release(run, turn, teacher=turn["selection"]["teacher"])
    return turns, model


def accept(run, pool: FramePool, request: dict, checksum: str) -> tuple[Episode, dict, dict]:
    """Publish the one verified sequence, retaining no RGB in the evidence directory."""
    start = monotonic_ns()
    trial = request["trial"]
    ledger, trace = received(run, request, checksum)
    checked = checked_episode(run, request, ledger, trace)
    verifying = monotonic_ns()
    with pool.publication(request["ticket"], checked.hashes):
        verified = monotonic_ns()
        run.budget.finish(request["key"], len(checked.rows) - 1, ledger["trace"])
        episode, sample, approval = inspect_episode(run, request, ledger, trace, checked)
        reviewed = monotonic_ns()
        run.guard()
        approval_id = publish(run.directory / f"{trial.key}.approval.json", approval)
    published = monotonic_ns()
    detail = dict(
        source=trial.source,
        steps=len(episode),
        trace=ledger["trace"],
        worker=checksum,
        stage=run.stage,
        granted_ns=request["granted_ns"],
        review_ns=(verifying - start) + (reviewed - verified),
        verify_rgb_ns=(verified - verifying) + (published - reviewed),
        approval=approval_id,
        published_ns=published,
    )
    run.progress.approved(trial, trace, trial.partition, ledger)
    run.guard()
    return episode, sample, detail


def _finish(run, pool, table, references, waves, turns, model):
    cohort = Cohort()
    try:
        for index, wave in enumerate(waves):
            if index:
                turns, _ = _start(run, table, references, wave)
            receipts = results(run, turns)
            for item, checksum in zip(turns, receipts, strict=True):
                run.progress.activity("teacher", -1, count=1)
                run.progress.activity("review", 1)
                try:
                    episode, sample, detail = accept(run, pool, item, checksum)
                except BaseException:
                    run.stopped.set()
                    run.progress.alert(
                        "rejected", "review", checksum, index=item["worker"]["index"]
                    )
                    run.event("rejected", checksum)
                    raise
                run.progress.activity("review", -1)
                key = episode.ticket.key
                cohort.episodes[key] = episode
                cohort.samples[key] = sample
                cohort.details[key] = detail
        ready = monotonic_ns()
        proof = None
        if model:
            (receipt,) = results(run, [model])
            proof = consume_policy(run, model, receipt, "preview")
            publish(run.directory / f"preview-{model['generation']:02d}.json", proof)
            run.progress.activity("policy", -1, count=1)
        run.guard()
        return cohort, proof, ready
    except BaseException:
        run.stopped.set()
        raise


def _concurrently(run, finish, train):
    # Only the main thread touches the learner, optimizer or its RNG. Each
    # port has one owner at a time; all worker waits have absolute deadlines.
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="iv-review") as executor:
        supply = executor.submit(finish)
        try:
            train()
            completed = monotonic_ns()
            return supply.result(timeout=run.settings.queue_timeout), completed
        except BaseException as error:
            run.stopped.set()
            if isinstance(error, InterruptedError) and supply.done():
                cause = supply.exception()
                if cause is not None:
                    raise cause from error
            raise


def produce(run, pool, table, teachers, references, trials, *, preview=None, train=None):
    """Return only reviewed episodes. Hand off the worker ports after the first grants."""
    run.guard()
    started = monotonic_ns()
    waves = _waves(run, pool, teachers, trials)
    turns, model = _start(run, table, references, waves[0], preview)
    granted = monotonic_ns()

    def finish():
        return _finish(run, pool, table, references, waves, turns, model)

    if train is None:
        result, training_end = finish(), granted
    else:
        result, training_end = _concurrently(run, finish, train)
    cohort, proof, ready = result
    end = monotonic_ns()
    wait = granted - started + max(0, ready - training_end)
    if trials[0].partition == "train":
        run.progress.wait(wait * 1e-9)
    times = dict(
        keys=[t.key for t in trials],
        dispatch=[[t.key for _, t, _ in wave] for wave in waves],
        started_ns=started,
        granted_ns=granted,
        ready_ns=ready,
        train_end_ns=training_end if train is not None else None,
        finished_ns=end,
        supply_wait_ns=wait,
        preview_wait_ns=max(0, end - max(ready, training_end)) if model else 0,
        pool=pool.stats(),
    )
    return cohort, proof, times
