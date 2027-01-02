"""Verify the registered transport, numerical update, and restart on known inputs."""

import random
from collections.abc import Mapping, Sequence
from dataclasses import replace
from time import monotonic
from typing import Literal, cast

import numpy as np
import torch

from isaacvision.models.worldtoken.n1 import N1
from isaacvision.models.worldtoken.weights import export_actor, fingerprint

from ..data.packing import Episode, Staging
from ..data.patterns import (
    committed_cursor,
    known_projection,
    pattern_cursor,
    pattern_windows,
    patterns,
)
from ..data.pool import FramePool, Ticket, exercise_pool
from ..data.windows import BATCH, Window
from ..runtime.artifacts import publish
from .causality import check_prefixes
from .learner import compare_updates, update
from .weights import (
    configure,
    load_restart,
    optimizer_for,
    random_state,
    restore_training,
    save_restart,
    training_state,
)


def _refusals(
    run,
    model: N1,
    optimizer: torch.optim.AdamW,
    pool: FramePool,
    staging: Staging,
    episodes: Mapping[str, Episode],
    windows: tuple[Window, ...],
):
    """Challenge the real learner, including its independent masked-loss check."""
    before = fingerprint(training_state(model, optimizer))
    first = windows[0]
    episode = episodes[first.key]
    labels = episode.labels.copy()
    labels[first.start] = next(i for i, ok in enumerate(episode.allowed) if not ok)
    wrong = {**episodes, first.key: replace(episode, labels=labels)}
    # patterns() keeps one extra slot for the two sequential interruption checks.
    ticket = cast(Ticket, pool.reserve(0, "synthetic.incomplete", 1))
    incomplete = {ticket.key: replace(episode, ticket=ticket)}
    foreign = (Window(ticket.key, 0, 1),) * BATCH
    cases = (
        ("empty", episodes, (), ValueError, "empty training batch"),
        ("illegal", wrong, windows, ValueError, "target not in the public action set"),
        ("pending", incomplete, foreign, RuntimeError, "not published"),
    )
    failures = {}
    for name, inputs, selections, error, expected in cases:
        try:
            update(
                model,
                optimizer,
                run.settings,
                pool,
                staging,
                inputs,
                selections,
                scope="synthetic",
                step=1,
                guard=run.guard,
                debit=run.debit,
            )
        except error as exc:
            if expected not in str(exc):
                raise
            failures[name] = str(exc)
        else:
            raise ValueError(f"invalid {name} batch admitted")
    pool.discard(ticket)
    if before != fingerprint(training_state(model, optimizer)):
        raise ValueError("refused batches changed training state")
    return dict(initial=before, unchanged=True, refused=failures)


def paired_update(
    run,
    model: N1,
    optimizer: torch.optim.AdamW,
    pool: FramePool,
    staging: Staging,
    episodes: Mapping[str, Episode],
    windows: Sequence[Window],
    scope: Literal["train", "synthetic"],
):
    """Run an isolated reference step, restore the exact boundary, then take the real step."""
    start = training_state(model, optimizer)
    args = model, optimizer, run.settings, pool, staging, episodes, windows
    guard, debit = run.guard, run.debit
    reference = update(
        *args, scope=scope, step=1, guard=guard, debit=debit, verify=True, simple=True
    )
    reference_hash = publish(run.directory / "reference.json", reference["report"])
    restore_training(model, optimizer, start)
    compact = update(
        *args, scope=scope, step=1, guard=guard, debit=debit, verify=True, simple=False
    )
    candidate_hash = publish(run.directory / "candidate.json", compact["report"])
    comparison = compare_updates(reference, compact)
    # Training with verify=True records a derivative error for every microbatch.
    calculus = dict(
        denominator=comparison["denominator"],
        max_abs=max(cast(float, m["derivative_error"]) for m in compact["report"]["microbatches"]),
        tolerance=1e-7,
        ignored_gradient_zero=True,
    )
    return compact["report"], dict(
        equivalence=comparison,
        derivative=calculus,
        reference=reference_hash,
        candidate=candidate_hash,
        initial=reference["report"]["initial"],
    )


def _repeat(
    run,
    model: N1,
    optimizer: torch.optim.AdamW,
    pool: FramePool,
    staging: Staging,
    episodes: Mapping[str, Episode],
    windows: Sequence[Window],
    name: str,
):
    result = update(
        model,
        optimizer,
        run.settings,
        pool,
        staging,
        episodes,
        windows,
        scope="synthetic",
        step=2,
        guard=run.guard,
        debit=run.debit,
        verify=True,
    )
    return result, publish(run.directory / f"{name}.json", result["report"])


def check(run):
    """Do not allow a game or a training source into this stage."""
    settings = run.settings
    ring = exercise_pool(timeout=settings.queue_timeout)
    publish(run.directory / "ring.json", ring)
    run.guard()
    begin = monotonic()
    model = configure(settings, training=True)
    optimizer = optimizer_for(model, settings)
    startup = monotonic() - begin
    inventory = model.inventory()
    hardware = dict(
        torch=str(torch.__version__),
        cuda=str(torch.version.cuda),
        cudnn=torch.backends.cudnn.version(),
        cpu_threads=torch.get_num_threads(),
        gpu=torch.cuda.get_device_name(),
        capability=list(torch.cuda.get_device_capability()),
        precision=settings.precision,
        deterministic=torch.are_deterministic_algorithms_enabled(),
    )
    initial = training_state(model, optimizer)
    actor = export_actor(run.models / "actors", model, run.id, 0)
    if actor["parameters"] != fingerprint(initial["weights"]):
        raise ValueError("untrained inference export mismatch")
    staging = Staging(settings.microbatch, settings.auxiliary_slots)
    first, second = pattern_windows()
    restart = run.models / "synthetic.pt"
    registration = dict(run=run.id, binding=run.binding, scope="synthetic")
    with patterns(settings, interrupted=True) as (pool, episodes, identifiers):
        rejected = _refusals(run, model, optimizer, pool, staging, episodes, first)
        causal = check_prefixes(
            model,
            settings,
            pool,
            staging,
            episodes,
            first[::2][:3],
            samples={key: known_projection(i) for i, key in enumerate(episodes)},
            scope="synthetic",
            guard=run.guard,
        )
        publish(run.directory / "causal.json", causal)
        report, comparison = paired_update(
            run, model, optimizer, pool, staging, episodes, first, "synthetic"
        )
        if comparison["initial"] != fingerprint(initial):
            raise ValueError("initial model or optimizer changed before synthetic training")
        cursor = committed_cursor(identifiers, [report])
        checkpoint = save_restart(restart, model, optimizer, registration, cursor)
        publish(run.directory / "restart.json", dict(checkpoint=checkpoint, cursor=cursor))
        consecutive, continuous_hash = _repeat(
            run, model, optimizer, pool, staging, episodes, second, "continuous"
        )
        abandoned = cast(Ticket, pool.reserve(1, "synthetic.interrupted", 1))
        pool.writer.put(abandoned, 0, staging.rgb[0])

    # Drop the unfinished ticket and rebuild every lease, including staged data.
    staging = Staging(settings.microbatch, settings.auxiliary_slots)
    with patterns(settings) as (pool, episodes, restored):
        recovered = pattern_cursor(restored, 1)
        if cursor != recovered:
            raise ValueError("sample identifiers or quotas changed after restart")
        try:
            with pool.read(abandoned, 0, 1):
                raise RuntimeError("retired reservation leaked across restart")
        except ValueError as exc:
            if "another pool" not in str(exc):
                raise
        random.random()
        np.random.random()
        torch.rand(1)
        torch.rand(1, device="cuda")
        disturbed = random_state()
        before = consecutive["state"]["random"]
        if any(fingerprint(disturbed[k]) == fingerprint(before[k]) for k in before):
            raise ValueError("RNG perturbation did not reach every generator")
        seconds = load_restart(restart, checkpoint, model, optimizer, registration, recovered)
        resumed, resumed_hash = _repeat(
            run,
            model,
            optimizer,
            pool,
            staging,
            episodes,
            tuple(Window(**row) for row in recovered["next"]),
            "resumed",
        )
        replay = compare_updates(consecutive, resumed)
        # The replay comparison already matched every executed window, step and target count.
        observed = committed_cursor(restored, [report, resumed["report"]])
        if fingerprint(resumed["state"]["weights"]) == actor["parameters"]:
            raise ValueError("synthetic optimizer did not change the model")
    restore_training(model, optimizer, initial)
    run.guard()
    return dict(
        scope="synthetic",
        training_eligible=False,
        device=hardware,
        startup_seconds=startup,
        inventory=inventory,
        initial=actor,
        initial_training=comparison["initial"],
        frozen=initial["frozen"],
        ring=ring,
        refusals=rejected,
        causal=causal,
        comparison=comparison,
        step_one=report,
        cursor=cursor,
        checkpoint=checkpoint,
        reload_seconds=seconds,
        continuous=continuous_hash,
        resumed=resumed_hash,
        replay=replay,
        retired_ticket_rejected=True,
        committed=observed,
        perturbed_rng=fingerprint(disturbed),
        restored_initial=True,
    )
