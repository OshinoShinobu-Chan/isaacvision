"""Own the isolated teacher team, optional model lane and paired evaluation clients."""

from contextlib import ExitStack, contextmanager
from time import monotonic
from typing import overload

from ..data.pool import Ticket
from ..data.windows import roster
from ..runtime.artifacts import publish
from ..runtime.processes import check_isolation, collect, game_workers
from ..scenario.schedule import Trial
from .session import work


def _group(run, stack, count, tasks, writer, ready_by):
    params = dict(
        run=run.id,
        directory=run.directory,
        actors=run.models / "actors" if writer is None else None,
        bus=run.board.bus,
        stop=run.stopped,
        writer=writer,
        tasks=tasks,
        deadline=run.budget.deadline,
        ready_by=ready_by,
    )
    ports, workers = stack.enter_context(
        game_workers(
            run.config,
            count,
            work,
            params,
            recipe_digest=run.recipe.digest,
            deadline=run.budget.deadline,
            startup_deadline=ready_by,
        )
    )
    initialized = collect(ports, "initialized", ready_by)
    if any(type(value) is not int or value != i for i, value in enumerate(initialized)):
        raise ValueError("worker startup identity mismatch")
    return [
        dict(worker=worker, port=port, ordinal=0, role="teacher" if writer else "policy")
        for worker, port in zip(workers, ports, strict=True)
    ]


@contextmanager
def _groups(run):
    # Signal already running clients before unwinding either group, including
    # failures during preview startup and the cross-group identity check.
    with ExitStack() as stack:
        try:
            yield stack
        except BaseException:
            run.stopped.set()
            raise


@contextmanager
def team(run, pool=None):
    """Spawn disjoint process groups; no policy worker inherits a teacher sample channel."""
    tasks = roster(run.plan, run.stage)
    with _groups(run) as stack:
        ready_by = min(run.budget.deadline, monotonic() + run.config.timeouts.startup)
        teachers, actors = [], []
        if pool is None:
            actors = _group(run, stack, 2, tasks, None, ready_by)
        else:
            selected = {k: t for k, t in tasks.items() if t.partition != "preview"}
            teachers = _group(run, stack, run.settings.producers, selected, pool.writer, ready_by)
            preview = {k: t for k, t in tasks.items() if t.partition == "preview"}
            if preview:
                actors = _group(run, stack, 1, preview, None, ready_by)
        # Native indices are local to each spawn group. Display indices are global.
        clients = teachers + actors
        workers = [
            dict(row["worker"], local=row["worker"]["index"], index=i, role=row["role"])
            for i, row in enumerate(clients)
        ]
        if teachers and actors:
            check_isolation(workers)
        instances = [client["worker"]["instance"] for client in clients]
        if len({instance[:8] for instance in instances}) != len(instances):
            raise ValueError("ambiguous short dashboard identity")
        if monotonic() >= ready_by:
            raise TimeoutError("team startup deadline")
        ports = [client["port"] for client in clients]
        for port, instance in zip(ports, instances, strict=True):
            port.send(("begin", instance))
        if collect(ports, "admitted", ready_by) != instances:
            raise ValueError("team admission identity mismatch")
        publish(run.directory / "workers.json", dict(workers=workers))
        yield teachers, actors


@overload
def request(run, client: dict, trial: Trial, *, ticket: Ticket) -> dict: ...


@overload
def request(run, client: dict, trial: Trial, *, actor: dict, generation: int) -> dict: ...


def request(
    run,
    client: dict,
    trial: Trial,
    *,
    ticket: Ticket | None = None,
    actor: dict | None = None,
    generation: int | None = None,
) -> dict:
    """Send a construction ID. The worker resolves it in its own assigned roster."""
    run.guard()
    index = client["worker"]["index"]
    key = f"{trial.key}.{index}" if trial.partition == "policy" else trial.key
    if ticket is not None:
        generation = ticket.generation
        payload = dict(ticket=ticket)
    else:
        payload = dict(actor=actor)
    job = dict(key=key, worker=index, generation=generation, **payload)
    current = dict(client, key=key, trial=trial, generation=generation, **payload)
    client["port"].send(job)
    client["ordinal"] += 1
    return current


def results(run, items):
    """Wait once for all active peers, aborting promptly on a failed game worker."""
    return collect(
        [item["port"] for item in items],
        "result",
        min(run.budget.deadline, monotonic() + run.settings.queue_timeout),
        on_receive=lambda i: run.budget.reported(items[i]["key"]),
    )
