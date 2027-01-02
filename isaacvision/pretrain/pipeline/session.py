"""Open, verify and release local workers using bounded descriptor-only messages."""

from time import monotonic, monotonic_ns

from PIL import Image

from ..dashboard.preview import Preview
from ..data.pool import Ticket
from ..runtime.artifacts import canonical, digest, publish, read_json
from ..runtime.processes import collect, receive
from ..scenario.identity import summarize
from ..scenario.live import match, match_source, prepare
from ..scenario.permissions import permissions
from ..scenario.schedule import Trial


def verify_opening(config, trial: Trial, records: list[dict], worker: dict, ordinal: int) -> dict:
    """Audit a registered opening against its worker, private replica and native chronology."""
    info = records[0]["info"]
    proof = info["admission"]
    if (
        proof["instance"] != worker["instance"]
        or proof["save_id"] != worker["save_id"]
        or proof["run"] != ordinal + 2
        or ("cold_start" in info) != (ordinal == 0)
    ):
        raise ValueError("foreign opening or missing admission")
    return summarize(
        trial.placement,
        trial.seed,
        records,
        moving=bool(trial.setup),
        baseline=config.admission.baseline_sha256,
    )


def check_job(job: dict, params: dict, index: int) -> tuple[Trial, str, int]:
    """Bind a single descriptor to this process's registered task and role."""
    key = job["key"]
    trial = params["tasks"][key]
    generation = job["generation"]
    if (
        type(generation) is not int
        or generation < 1
        or type(job["worker"]) is not int
        or job["worker"] != index
    ):
        raise ValueError("unregistered rollout identity")
    keys = {"key", "generation", "worker"}
    if params["writer"] is not None:
        ticket = job.get("ticket")
        if (
            trial.partition not in ("train", "debug")
            or set(job) != keys | {"ticket"}
            or type(ticket) is not Ticket
            or (ticket.owner, ticket.key, ticket.generation) != (index, key, generation)
        ):
            raise ValueError("unauthorized producer job or reservation")
    elif (
        trial.partition not in ("policy", "preview")
        or set(job) != keys | {"actor"}
        or trial.partition == "policy"
        and key != f"{trial.key}.{index}"
    ):
        raise ValueError("unauthorized policy job or teacher payload")
    elif trial.partition == "preview" and (
        generation != tuple(params["tasks"]).index(key) + 1
        or job["actor"]["step"] != 2 * generation
    ):
        raise ValueError("preview snapshot differs from its registered turn")
    return trial, key, generation


def _perform(config, recipe, index, env, endpoint, job, params, model, store, journal):
    trial, key, generation = check_job(job, params, index)
    directory = params["directory"]
    deadline = params["deadline"]
    stop = params["stop"]
    writer = params["writer"]
    actor = job.get("actor")
    teacher = writer is not None
    settings = config.pretrain
    timings: dict[str, int | float] = dict(begin_ns=monotonic_ns())
    if not teacher:
        from isaacvision.models.worldtoken.weights import load_actor

        timings["load_seconds"] = load_actor(params["actors"], actor, model, params["run"])
    timings["prepare_ns"] = monotonic_ns()
    opening = prepare(env, recipe, trial, store=store)
    timings["prepared_ns"] = monotonic_ns()
    permission = dict(trial=trial.manifest(), records=opening.records, allowed=opening.allowed)
    start = publish(directory / f"{key}.opening.json", permission)
    endpoint.send(("opening", start))
    if not endpoint.poll(max(0, min(settings.queue_timeout, deadline - monotonic()))):
        raise TimeoutError("opening was not released")
    command = endpoint.recv()
    if command is None or stop.is_set():
        raise InterruptedError("opening cancelled")
    if command["opening"] != start or command["key"] != key:
        raise ValueError("unmatched opening authorization")
    goal = dict(trial.binding(recipe)[1].public_goal)
    lane = index if teacher else settings.producers
    preview = Preview(
        params["bus"],
        lane,
        generation,
        opening,
        goal,
        None if teacher else actor["step"],
        settings.preview_fps,
    )
    timings["released_ns"] = monotonic_ns()
    options = dict(
        deadline=deadline,
        cancel=lambda: stop.is_set() or endpoint.poll(),
        store=store,
        journal=journal,
    )
    if teacher:
        from ..data.demonstration import record_demonstration

        trace, counters = record_demonstration(
            config,
            recipe,
            env,
            opening,
            command["teacher"],
            writer,
            job["ticket"],
            preview,
            **options,
        )
        status = "accepted" if trace["score"]["success"] else "rejected"
    else:
        from ..evaluation.play import operate

        trace, counters = operate(
            config, recipe, env, opening, model, actor, observe=preview, **options
        )
        status = "success" if trace["score"]["success"] else "failure"
    timings["completed_ns"] = monotonic_ns()
    # A lost dashboard is a failed stage, but must not erase the last attempt.
    receipt = publish(directory / f"{key}.json", trace)
    timings["stored_ns"] = monotonic_ns()
    counters["preview"] = preview.finish(status, settings.queue_timeout)
    ledger = dict(
        key=key, opening=start, trace=receipt, times=timings, counts=counters, worker=index
    )
    return publish(directory / f"{key}.worker.json", ledger)


def work(config, recipe, index, env, endpoint, params):
    """Run one worker role. A policy worker receives neither a frame writer nor teacher files."""
    model = None
    wait = config.pretrain.queue_timeout
    if params["writer"] is None:
        from ..training.weights import configure

        model = configure(config.pretrain, training=False)
    endpoint.send(("initialized", index))
    # Starting the separate preview group can take longer than the queue's
    # idle timeout. All roles wait for one admission barrier before polling jobs.
    if receive(endpoint, "begin", params["ready_by"]) != env.instance:
        raise ValueError("wrong instance at team admission")
    endpoint.send(("admitted", env.instance))
    observed = set()
    while endpoint.poll(max(0, min(wait, params["deadline"] - monotonic()))):
        job = endpoint.recv()
        if job is None:
            return
        key = job["key"]
        if key in observed or key not in params["tasks"]:
            raise ValueError("unregistered or repeated worker trial")
        observed.add(key)
        latest, journal, pending = [], [], []

        def store(rgb, row, latest=latest, pending=pending):
            latest[:] = [rgb]
            pending.append(row)

        try:
            if params["stop"].is_set():
                raise InterruptedError("worker cancelled before setup")
            receipt = _perform(
                config, recipe, index, env, endpoint, job, params, model, store, journal
            )
            endpoint.send(("result", receipt))
        except BaseException:
            params["stop"].set()
            directory = params["directory"]
            publish(
                directory / f"{key}.fault.json",
                dict(key=key, records=pending, journal=journal, training_eligible=False),
            )
            if latest:
                with (directory / f"{key}.fault.png").open("xb") as stream:
                    Image.fromarray(latest[0]).save(stream, format="PNG", compress_level=1)
            raise
    raise TimeoutError("idle rollout worker")


def authorize(run, requests, references):
    """Match the full registered starts of all actors in this wave before any action."""
    ports = [request["port"] for request in requests]
    until = min(run.budget.deadline, monotonic() + run.settings.queue_timeout)
    starts = collect(ports, "opening", until)
    for item, checksum in zip(requests, starts, strict=True):
        key, trial = item["key"], item["trial"]
        data = read_json(run.directory / f"{key}.opening.json", expected=checksum)
        if canonical(data["trial"]) != canonical(trial.manifest()) or canonical(
            data["allowed"]
        ) != canonical(permissions(trial.binding(run.recipe)[1].actions)):
            raise ValueError("different opening or incorrect public permissions")
        summary = verify_opening(
            run.config, trial, data["records"], item["worker"], item["ordinal"]
        )
        match_source(references, trial, summary)
        item.update(opening=checksum, summary=summary, first=data["records"][-1])
    run.guard()


def release(run, request, **fields):
    """Debit immediately before the one allowed turn, and require the reviewed opening ID."""
    run.guard()
    key = request["key"]
    request["granted_ns"] = run.budget.begin(key)
    request["port"].send(dict(key=key, opening=request["opening"], **fields))


def received(run, request: dict, checksum: str) -> tuple[dict, dict]:
    """Correlate the worker ledger, the full chronology and every sampled preview draw."""
    run.guard()
    key, trial = request["key"], request["trial"]
    ledger = read_json(run.directory / f"{key}.worker.json", expected=checksum)
    trace = read_json(run.directory / f"{key}.json", expected=ledger["trace"])
    prefix = trace["records"][: 1 + len(trial.setup)]
    first = dict(trial=trace["trial"], records=prefix, allowed=trace["allowed"])
    times = ledger["times"]
    final = []
    if trace["decisions"]:
        final.append(trace["records"][-1]["checked_ns"])
    if trace.get("boundary") is not None:
        edge = trace["boundary"]["info"]
        final.append(edge["at_ns" if edge["terminated"] else "ready_ns"])
    marks = (
        times["begin_ns"],
        times["prepare_ns"],
        prefix[-1]["checked_ns"],
        times["prepared_ns"],
        request["granted_ns"],
        times["released_ns"],
        trace["goal_ready_ns"],
        *final,
        times["completed_ns"],
        times["stored_ns"],
        monotonic_ns(),
    )
    if (
        ledger["key"] != key
        or type(ledger["worker"]) is not int
        or ledger["worker"] != request["worker"]["index"]
        or ledger["opening"] != request["opening"]
        or digest(first) != request["opening"]
        or any(type(mark) is not int for mark in marks)
        or tuple(sorted(marks)) != marks
    ):
        raise ValueError("foreign, substituted or unordered rollout result")
    match(request["summary"], trace["summary"])
    verify_preview(run, request, ledger["counts"]["preview"], trace)
    return ledger, trace


def verify_preview(run, request: dict, preview: dict, trace: dict) -> None:
    """Reject a sampled frame attached to any other action, segment or policy version."""
    from ..dashboard.preview import goal_name

    trial = request["trial"]
    rows = trace["records"][len(trial.setup) :]
    actor = request.get("actor")
    lane = run.settings.producers if actor else request["worker"]["index"]
    expected = "success" if actor else "accepted"
    if not trace["score"]["success"]:
        expected = "failure" if actor else "rejected"
    # Paired policies act in sequence. The queued opening may already be stale,
    # and a first-action boundary has no publishable arrival image. That boundary
    # still needs the independent receipt check in check_policy.
    boundary_only = (
        actor is not None
        and trace.get("boundary") is not None
        and trial.partition == "policy"
        and len(rows) == 1
        and not trace["decisions"]
        and preview["rejected"] == 1
    )
    if (
        any(type(preview[k]) is not int for k in ("skipped", "rejected", "generation", "index"))
        or preview["skipped"] < 0
        or preview["rejected"] < 0
        or not isinstance(preview["draws"], list)
        or (not preview["draws"] and not boundary_only)
        or preview["generation"] != request["generation"]
        or preview["index"] != lane
        or preview["status"] != expected
        or len(preview["draws"]) + preview["skipped"] + preview["rejected"] != len(rows)
    ):
        raise ValueError("preview ownership, terminal status or sampling count differs")
    last = -1
    for draw in preview["draws"]:
        data = draw["meta"]
        n = data["step"]
        if type(n) is not int or not last < n < len(rows):
            raise ValueError("repeated or unavailable preview frame")
        last = n
        view = rows[n]["public"]
        meta = dict(
            instance=request["worker"]["instance"][:8],
            generation=request["generation"],
            segment=view["run"],
            present=view["present"],
            step=n,
            ready_ns=view["ready_ns"],
            scene=trial.scenario,
            goal=goal_name(trace["goal"]),
            action=trace["decisions"][n - 1]["suggested"] if n else None,
            received=rows[n]["info"]["received"] if n else None,
            snapshot=actor["step"] if actor else None,
            status="opening" if not n else "acting" if actor else "pending",
        )
        if canonical(data) != canonical(meta) or draw["rgb"] != rows[n]["rgb"]:
            raise ValueError("dashboard draw, action or receipt does not match its trace")
