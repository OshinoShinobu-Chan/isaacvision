"""Independent, matched deployment of two frozen actor exports."""

from collections import Counter
from time import monotonic_ns
from typing import Literal

from ..data.windows import UPDATES
from ..evaluation.replay import checked_task
from ..evaluation.review import check_policy, diagnostics, policy_score
from ..runtime.artifacts import canonical, digest, publish
from ..scenario.live import match
from .session import authorize, received, release
from .workers import request, results, team


def consume_policy(
    run, current: dict, checksum: str, scope: Literal["initial", "short_train", "preview"]
) -> dict:
    """Check the complete public decision history independently of the inference worker."""
    trial = current["trial"]
    actor = current["actor"]
    ledger, trace = received(run, current, checksum)
    counts = ledger["counts"]
    if counts["cache_cleared"] is not True:
        raise ValueError("policy history carryover")
    scorer, rows = checked_task(run.config, run.recipe, trial, trace)
    check_policy(run.config, trace, actor, scorer, rows)
    stats = diagnostics(trial, trace)
    if canonical(stats) != canonical({k: counts[k] for k in stats}):
        raise ValueError("policy accounting mismatch")
    # The boundary consumes a turn but has no ordinary draw to score.
    run.budget.finish(current["key"], stats["attempts"], ledger["trace"])
    score = policy_score(scorer, rows)
    if canonical(score) != canonical(trace["score"]):
        raise ValueError("independent policy adjudication mismatch")
    run.progress.approved(trial, trace, scope, ledger)
    return dict(
        scope=scope,
        key=current["key"],
        trace=ledger["trace"],
        worker=checksum,
        opening=current["opening"],
        snapshot=actor["step"],
        parameters=actor["parameters"],
        granted_ns=current["granted_ns"],
        verified_ns=monotonic_ns(),
        score=score,
        diagnostics=stats,
        training_eligible=False,
    )


def _turn(run, item, scope):
    run.progress.activity("policy", 1)
    release(run, item)
    (checksum,) = results(run, [item])
    row = consume_policy(run, item, checksum, scope)
    run.progress.activity("policy", -1, count=1)
    return row


def _paired(run, actors, snapshots, trial, references, number):
    prepared = [
        request(run, client, trial, actor=actor, generation=2 * number + i + 1)
        for i, (client, actor) in enumerate(zip(actors, snapshots, strict=True))
    ]
    # For a new source authorize compares the actors directly. Chest contrasts
    # allow access changes; later trials compare both actors to an earlier start.
    compare_pair = trial.scenario == "chest" or trial.source in references
    authorize(run, prepared, references)
    if compare_pair:
        match(prepared[0]["summary"], prepared[1]["summary"])
    initial = _turn(run, prepared[0], "initial")
    final = _turn(run, prepared[1], "short_train")
    changes = int(final["score"]["success"]) - int(initial["score"]["success"])
    return dict(
        source=trial.source,
        scene=trial.scenario,
        case=trial.case,
        layout=trial.layout,
        key=trial.key,
        initial=initial,
        short_train=final,
        outcome={1: "win", 0: "tie", -1: "loss"}[changes],
    )


def outcomes(rows):
    """Count paired success changes, retaining failure reasons separately for both versions."""
    groups = {}
    for scene in sorted({p["scene"] for p in rows}):
        sample = [p for p in rows if p["scene"] == scene]
        by_scope = {}
        for scope in ("initial", "short_train"):
            items = [p[scope] for p in sample]
            scores = [item["score"] for item in items]
            by_scope[scope] = dict(
                successes=sum(int(s["success"]) for s in scores),
                mistakes=sum(s["mistakes"] for s in scores),
                injuries=sum(s["metrics"].get("player_damage", 0) for s in scores),
                failures=dict(Counter(s["reason"] for s in scores if not s["success"])),
                interactions=sum(i["diagnostics"]["attempts"] for i in items),
                paired=sum(i["diagnostics"]["paired"] for i in items),
                stops=dict(Counter(i["diagnostics"]["stop"] for i in items)),
                released_segments=sum(bool(i["diagnostics"]["released"]) for i in items),
                final_neutral=sum(i["diagnostics"]["final_neutral"] for i in items),
            )
        groups[scene] = dict(
            pairs=len(sample),
            sources=len({p["source"] for p in sample}),
            outcomes=dict(Counter(p["outcome"] for p in sample)),
            **by_scope,
        )
    return groups


def evaluate(run):
    finished = run.history["resume" if "resume" in run.history else "train"]
    snapshots = (run.history["check"]["initial"], finished["actor"])
    if (
        [s["step"] for s in snapshots] != [0, UPDATES]
        or snapshots[0]["parameters"] == snapshots[1]["parameters"]
        or finished["checkpoint"]["weights"] != snapshots[1]["parameters"]
        or finished["cursor"]["remaining"]
    ):
        raise ValueError("missing distinct initial and trained actor exports")
    references, rows = {}, []
    with team(run) as (_, actors):
        for number, trial in enumerate(run.plan["policy"]):
            pair = _paired(run, actors, snapshots, trial, references, number)
            publish(run.directory / f"pair-{number:02d}.json", pair)
            rows.append(pair)
            print(
                f"policy {len(rows)}/{len(run.plan['policy'])} {trial.scenario}: "
                f"{pair['initial']['score']['reason']} / {pair['short_train']['score']['reason']}",
                flush=True,
            )
    return dict(
        training_eligible=False,
        actors=snapshots,
        sources=len(references),
        pairs=len(rows),
        outcomes=dict(Counter(row["outcome"] for row in rows)),
        scenes=outcomes(rows),
        evidence=digest(rows),
        **run.progress.history(),
    )
