"""Bind each whole, reviewed episode to a teacher, an opening and a sealed RGB ticket."""

from typing import NamedTuple

from ..evaluation.live import Scorer
from ..evaluation.replay import checked_task
from ..runtime.artifacts import digest
from ..teacher.live import group_for, snapshot
from ..teacher.rollout import review_projection
from .packing import Episode, encode_episode


def choose(run, table: dict, request: dict) -> dict[str, str]:
    """Assign the screened primary using the registered task and admitted opening."""
    trial = request["trial"]
    branch = trial.binding(run.recipe)[1]
    goal = dict(branch.public_goal)
    group = group_for(snapshot(request["first"], opening=True), goal)
    if group == "pickup.empty.clear":
        if trial.partition != "debug" or trial.case != "solo_coin" or goal != {"empty": True}:
            raise ValueError("empty pickup has no training authorization")
        name = "grid_fsm"
    else:
        # The screen admitted each primary. Resolve the observed group against
        # this particular task without screening its teacher a second time.
        name = table["selected"].get(group)
    if name not in branch.teachers:
        raise ValueError(f"no registered primary for {group}")
    return dict(teacher=name, group=group)


class _CheckedEpisode(NamedTuple):
    scorer: Scorer
    rows: list[dict]
    hashes: list[str]


def checked_episode(run, request: dict, ledger: dict, trace: dict) -> _CheckedEpisode:
    """Bind the receipts and frame count to the teacher released for this turn."""
    if (
        trace["kind"] != "teacher"
        or any(trace[k] != v for k, v in request["selection"].items())
        or any(k in trace for k in ("approval", "table_hash", "actor", "training_eligible"))
    ):
        raise ValueError("changed teacher or private trial evidence")
    scorer, rows = checked_task(run.config, run.recipe, request["trial"], trace)
    frames = ledger["counts"]["frames"]
    if type(frames) is not int or frames != len(rows):
        raise ValueError("demonstration frame count differs from its receipts")
    return _CheckedEpisode(scorer, rows, [r["rgb"] for r in rows])


def inspect_episode(
    run, request: dict, ledger: dict, trace: dict, checked: _CheckedEpisode
) -> tuple[Episode, dict, dict]:
    """Score the confirmed actions and encode only a qualified demonstration."""
    scorer, rows, hashes = checked
    trial = scorer.trial
    ticket = request["ticket"]
    verdict, projection = review_projection(run.config, trace, scorer, rows)
    if ledger["counts"]["review"] != digest(verdict) or not verdict["qualified"]:
        raise ValueError(f"rejected demonstration {trial.key}: {verdict['score']['reason']}")
    binding = run.identity["execution"]["handoff"]
    approval = dict(
        run=run.id,
        stage=run.stage,
        g1=verdict["observations"],
        actions=binding["actions"],
        baseline=binding["baseline"],
        sources=binding["sources"],
        recipe=run.recipe.digest,
        table=run.history["screen"]["table"],
        projection=verdict["projection"],
        rgb=digest(hashes),
        trace=ledger["trace"],
        opening=request["opening"],
        owner=ticket.owner,
        generation=ticket.generation,
        reserved=list(ticket.slots),
        instance=request["worker"]["instance"],
        segment=trace["records"][0]["info"]["segment"],
        key=trial.key,
        source=trial.source,
        training_eligible=trial.partition == "train",
        **request["selection"],
    )
    episode = encode_episode(
        ticket, projection, slots=run.settings.auxiliary_slots, scope=trial.partition
    )
    # Keep the original decision clocks for the online-prefix comparison only.
    sample = dict(
        projection,
        evidence_ns=rows[0]["checked_ns"],
        ready_ns=trace["goal_ready_ns"],
        deadlines=[decision["begin_ns"] for decision in trace["decisions"]],
    )
    return episode, sample, approval
