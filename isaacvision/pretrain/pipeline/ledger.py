"""Tie approved public inputs, loss positions and restart boundaries to the same receipts."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import isfinite
from typing import TYPE_CHECKING, Any

from isaacvision.models.worldtoken.actions import ACTION_VERSION
from isaacvision.models.worldtoken.features import VERSION, goal_vector
from isaacvision.models.worldtoken.spec import MATRICES, MODEL_VERSION, trainable_shapes

from ..data.windows import UPDATES, Accounting, WindowCache, accounting, rounds
from ..runtime.artifacts import canonical, digest, publish, read_json, verify_file
from ..scenario.live import match_source
from ..teacher.rollout import review
from ..training.metrics import learning_rate

if TYPE_CHECKING:
    from ..data.windows import Window
    from ..scenario.schedule import Trial


@dataclass(frozen=True, slots=True)
class _PlannedUpdate:
    step: int
    checksum: str
    cursor: Accounting
    roster: tuple["Trial", ...]


def binding(run, table):
    """Register all sampling and model versions; no live leases or addresses are resumable."""
    return dict(
        run=run.id,
        binding=run.binding,
        scope="train",
        mode=run.settings.mode,
        recipe=run.recipe.digest,
        sources=run.identity["sources"],
        configuration=run.identity["execution"]["configuration"],
        teachers=table,
        model=MODEL_VERSION,
        features=VERSION,
        cache="native-rgb-ordered-blake2b128-v1",
        actions=ACTION_VERSION,
        initial=run.history["check"]["initial_training"],
        order=[[t.key for t in group] for group in rounds(run.plan)],
        rates=[learning_rate(run.settings, step) for step in range(1, UPDATES + 1)],
    )


def plan_update(
    run,
    commits: list[dict[str, Any]],
    details: dict[str, dict[str, Any]],
    windows: Sequence["Window"],
    *,
    cache: WindowCache | None = None,
) -> _PlannedUpdate:
    """Audit the batch of approved samples before charging an optimizer step."""
    step = len(commits) + 1
    row = dict(
        step=step,
        stage=run.stage,
        episodes=details,
        windows=[asdict(w) for w in windows],
        targets=sum(map(len, windows)),
    )
    roster = tuple(run.plan["train"])
    cursor = accounting(run.plan, [*commits, row], cache)
    run.guard()
    checksum = publish(run.directory / f"plan-{step:02d}.json", row)
    return _PlannedUpdate(step, checksum, cursor, roster)


def _match_batch(run, row: dict[str, Any], report: dict[str, Any]) -> None:
    """Reconcile the measured loss positions and optimizer run with the approved batch."""
    width = run.settings.microbatch
    micros = report["microbatches"]
    windows = row["windows"]
    if (
        report["targets"] != row["targets"]
        or len(micros) * width != len(windows)
        or any(
            canonical(micro["windows"]) != canonical(windows[i * width : (i + 1) * width])
            for i, micro in enumerate(micros)
        )
        or report["frozen"] != run.history["check"]["frozen"]
        or report["begin_ns"] < max(x["published_ns"] for x in row["episodes"].values())
        or not report["begin_ns"]
        <= report["compute_begin_ns"]
        < report["compute_end_ns"]
        <= report["end_ns"]
    ):
        raise ValueError("update differs from its approved batch or optimizer boundary")
    if report["grad"] == 0 or report["change"] == 0:
        raise ValueError("zero training signal")


def _check_saved_report(run, row: dict[str, Any], report: dict[str, Any]) -> None:
    """Rebuild the learner's numerical and schedule checks from persistent evidence."""
    step = row["step"]
    if (
        any(type(report[k]) is not int for k in ("step", "optimizer_step", "targets"))
        or any(
            type(m["targets"]) is not int
            or m["targets"] != sum(w["stop"] - w["start"] for w in m["windows"])
            for m in report["microbatches"]
        )
        or report["step"] != step
        or report["optimizer_step"] != step
        or report["lr"] != learning_rate(run.settings, step)
    ):
        raise ValueError("update differs from its approved batch or optimizer boundary")
    _match_batch(run, row, report)
    for metric in ("loss", "grad", "clipped", "change"):
        value = report[metric]
        if type(value) not in (int, float) or not isfinite(value) or value < 0:
            raise ValueError("invalid training metric")
    expected_names = trainable_shapes().keys()
    for name in ("gradients", "deltas"):
        values = report[name]
        if values.keys() != expected_names or any(
            type(v) not in (int, float) or not isfinite(v) or v < 0 for v in values.values()
        ):
            raise ValueError("unexpected or nonfinite parameter audit")
        if step == 1:
            if {k.split(".", 1)[0] for k, v in values.items() if v} != MATRICES.keys():
                raise ValueError("missing real first-step gradient or update")
        elif not any(values.values()):
            raise ValueError("zero training signal")


def commit(
    run, commits: list[dict[str, Any]], planned: _PlannedUpdate, report: dict[str, Any]
) -> None:
    """Publish metrics and quota changes only after validating the complete update."""
    run.guard()
    step = planned.step
    plan = read_json(run.directory / f"plan-{step:02d}.json", expected=planned.checksum)
    if plan["stage"] != run.stage:
        raise ValueError("unexpected update number or stage")
    if (
        tuple(run.plan["train"]) != planned.roster
        or digest([*commits, plan]) != planned.cursor["updates"]
    ):
        raise ValueError("changed batch, roster or ledger prefix after approving an update")
    _match_batch(run, plan, report)
    run.guard()
    report_hash = publish(run.directory / f"update-{step:02d}.json", report)
    result = dict(plan, plan=planned.checksum, report=report_hash)
    # Evidence fields change the ledger digest without changing the quota counts.
    cursor = planned.cursor.copy()
    cursor["updates"] = digest([*commits, result])
    checksum = publish(run.directory / f"commit-{step:02d}.json", result)
    commits.append(result)
    run.progress.commit(report, cursor, checksum)
    print(
        f"update {step}/{UPDATES} loss={report['loss']:.5f} "
        f"targets={cursor['targets']} unique={cursor['unique']}",
        flush=True,
    )


def _episode(run, directory, trial, detail, table, table_hash):
    key = trial.key
    trace = read_json(directory / f"{key}.json", expected=detail["trace"])
    approval = read_json(directory / f"{key}.approval.json", expected=detail["approval"])
    verdict = review(run.config, run.recipe, trial, trace)
    if (
        approval["table"] != table_hash
        or approval["stage"] != directory.name
        or approval["run"] != run.id
        or approval["key"] != key
        or approval["trace"] != detail["trace"]
        or approval["training_eligible"] is not True
        or approval["teacher"] != trace["teacher"]
        or trace["teacher"] != table["selected"][trace["group"]]
        or not verdict["qualified"]
        or verdict["projection"] != approval["projection"]
        or verdict["score"]["steps"] != detail["steps"]
    ):
        raise ValueError("untrusted real training source on restart")
    return trace


def _pickup(trial, trace):
    pixels = trace["records"][0]["pixels"]
    coin, key, player = (pixels[name][0] for name in ("coin", "key", "player"))
    if not min(coin, key) < player < max(coin, key):
        raise ValueError("pickup alternatives are not on opposite sides")
    return dict(
        key=trial.key,
        source=trial.source,
        layout=trial.layout,
        target=trial.case,
        coin_side=1 if coin > player else -1,
        encoding=sha256(goal_vector(trace["goal"]).tobytes()).hexdigest(),
        permissions=digest(trace["allowed"]),
        opening=digest(trace["summary"]),
        rgb=trace["records"][0]["rgb"],
    )


def contrasts(rows):
    """Verify same-start goal swaps and fixed-goal side swaps on independent real layouts."""
    grouped = {}
    for row in rows:
        grouped.setdefault(row["source"], []).append(row)
    if (
        len(rows) != 6
        or len(grouped) != 3
        or len({r["permissions"] for r in rows}) != 1
        or any(
            {r["target"] for r in group} != {"coin", "key"}
            or len({r["coin_side"] for r in group}) != 1
            or len({r["encoding"] for r in group}) != 2
            for group in grouped.values()
        )
    ):
        raise ValueError("missing same-opening public goal contrast")
    for goal in ("coin", "key"):
        fixed = [r for r in rows if r["target"] == goal]
        if len({r["encoding"] for r in fixed}) != 1 or {
            r["coin_side"] for r in fixed if r["layout"] == "clear_path"
        } != {-1, 1}:
            raise ValueError("target changed or no mirrored clear pickup layouts")
    return dict(same_opening=len(grouped), swapped_layout=2, rows=rows)


def boundary(run, commits, table):
    """Recompute a full restart boundary, including the first opening of each parent."""
    cursor = accounting(run.plan, commits)
    step = cursor["step"]
    if step not in (2, UPDATES):
        raise ValueError("a restart needs complete registered cohorts")
    schedule = rounds(run.plan)
    references, pickups = {}, []
    table_hash = digest(table)
    for i, entry in enumerate(commits, 1):
        stage = "pause" if run.stage == "resume" and i <= 2 else run.stage
        if entry["stage"] != stage:
            raise ValueError("wrong production stage for this update")
        directory = run.root / stage
        verify_file(directory / f"commit-{i:02d}.json", expected=digest(entry))
        plan = {k: v for k, v in entry.items() if k not in ("plan", "report")}
        if digest(plan) != entry["plan"]:
            raise ValueError("changed batch after approving an update")
        verify_file(directory / f"plan-{i:02d}.json", expected=entry["plan"])
        report = read_json(directory / f"update-{i:02d}.json", expected=entry["report"])
        _check_saved_report(run, entry, report)
        if i % 2 == 0:
            continue
        for trial in schedule[(i - 1) // 2]:
            detail = entry["episodes"][trial.key]
            trace = _episode(run, directory, trial, detail, table, table_hash)
            match_source(references, trial, trace["summary"])
            counts = cursor["episodes"][trial.key]
            if (
                detail["stage"] != stage
                or counts["unique"] != detail["steps"]
                or counts["remaining"]
            ):
                raise ValueError("training quota or unique step count is incomplete")
            if trial.scenario == "pickup":
                pickups.append(_pickup(trial, trace))
    if step == UPDATES:
        goals = contrasts(pickups)
    else:
        goals = None
    return dict(
        cursor=cursor,
        commits=list(commits),
        references=references,
        goals=goals,
        next_lr=learning_rate(run.settings, step + 1) if step < UPDATES else None,
    )
