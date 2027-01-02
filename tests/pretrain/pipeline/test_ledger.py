"""Exercise the training ledger with fabricated receipts and CPU-only projections."""

from collections import Counter
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

import pytest

from isaacvision.config import DEFAULT_CONFIG, load_config
from isaacvision.models.worldtoken.actions import ACTION_VERSION
from isaacvision.models.worldtoken.features import goal_vector
from isaacvision.models.worldtoken.spec import MODEL_VERSION, trainable_shapes
from isaacvision.pretrain.data.pool import Ticket
from isaacvision.pretrain.data.windows import UPDATES, accounting, batches, rounds
from isaacvision.pretrain.pipeline import ledger, stream
from isaacvision.pretrain.runtime.artifacts import canonical, digest, publish, read_json
from isaacvision.pretrain.scenario.permissions import public_actions
from isaacvision.pretrain.scenario.recipe import load_recipe
from isaacvision.pretrain.scenario.schedule import schedule
from isaacvision.pretrain.teacher.handoff import project_reviewed
from isaacvision.pretrain.training.metrics import learning_rate

_LENGTHS = (19, 8, 35, 10)


@pytest.fixture
def registered(tmp_path, monkeypatch):
    config = load_config(DEFAULT_CONFIG)
    recipe = load_recipe(config.pretrain.recipe)
    plan = schedule(recipe, config.pretrain)
    run = _stage(
        SimpleNamespace(
            id="a" * 20,
            root=tmp_path,
            config=config,
            settings=config.pretrain,
            recipe=recipe,
            plan=plan,
            identity={
                "sources": digest({p: [t.manifest() for t in ts] for p, ts in plan.items()}),
                "execution": {"configuration": digest("test configuration")},
            },
            binding=digest("test registration"),
            guard=lambda: None,
        ),
        "pause",
    )
    table = {
        "run": run.id,
        "binding": run.binding,
        "selected": {trial.scenario: "fixture_teacher" for trial in plan["train"]},
    }
    run.history = {
        "check": {"initial_training": digest("initial"), "frozen": digest("buffers")},
        "screen": {"table": digest(table)},
    }
    reviewed = []

    def review(config, recipe, trial, trace):
        assert config is run.config and recipe is run.recipe
        assert trial.manifest() == trace["trial"]
        assert trial in run.plan["train"]
        projected = project_reviewed(trace, len(trial.setup))
        reviewed.append((trial.key, deepcopy(trace["summary"])))
        return {
            "qualified": True,
            "projection": digest(projected),
            "score": {"steps": len(projected["steps"])},
        }

    monkeypatch.setattr(ledger, "review", review)
    return run, table, reviewed


def _stage(run, stage):
    directory = run.root / stage
    directory.mkdir(exist_ok=True)
    progress = []
    return SimpleNamespace(
        **(
            vars(run)
            | dict(
                stage=stage,
                directory=directory,
                recorded=progress,
                progress=SimpleNamespace(commit=lambda *args: progress.append(args)),
            )
        )
    )


def _trace(run, table, trial, length, *, changed_opening=False):
    goal = dict(trial.binding(run.recipe)[1].public_goal)
    allowed = list(public_actions(goal))
    active = next(mask for mask in allowed if mask)
    moves = [active, active, 0, *([0] * (length - 3))]
    records = []
    for i, mask in enumerate((0, *trial.setup, *moves)):
        checked = 100 + i * 20
        public = dict(observed_ns=checked - 4, ready_ns=checked - 2, coins=i, bombs=0, keys=0)
        info = dict(
            valid=True,
            paired=True,
            ready_ns=public["ready_ns"],
            source_ready_ns=checked - 22,
            selected_ns=checked - 10,
            dispatched_ns=checked - 9,
            response_ns=checked - 8,
            **dict.fromkeys(("proposed", "selected", "dispatched", "received"), mask),
        )
        records.append(
            dict(
                j=i,
                rgb=digest([trial.key, i])[:32],
                valid=[True, True, True],
                info=info,
                public=public,
                checked_ns=checked,
            )
        )
    if trial.scenario == "pickup":
        side = trial.placement.side
        records[0]["pixels"] = dict(
            player=[200, 120], coin=[200 + 30 * side, 120], key=[200 - 30 * side, 120]
        )
    first_task = records[len(trial.setup)]
    summary = {"frames": [{"state": {"seed": trial.seed, "position": trial.placement.x}}]}
    if changed_opening:
        summary["frames"][0]["state"]["seed"] += 1
    return dict(
        trial=trial.manifest(),
        teacher=table["selected"][trial.scenario],
        group=trial.scenario,
        goal=goal,
        actions=ACTION_VERSION,
        allowed=allowed,
        records=records,
        summary=summary,
        goal_ready_ns=first_task["checked_ns"] + 1,
        decisions=[
            dict(
                source=row["j"],
                rgb=row["rgb"],
                suggested=mask,
                begin_ns=row["checked_ns"] + 3,
                end_ns=row["checked_ns"] + 4,
            )
            for row, mask in zip(records[len(trial.setup) : -1], moves, strict=True)
        ],
    )


def _write_episode(run, table, trial, index, trace):
    projected = project_reviewed(trace, len(trial.setup))
    records = trace["records"][len(trial.setup) :]
    ticket = Ticket(index % 2, trial.key, index + 1, tuple(range(len(records))), "fixture pool")
    trace_hash = publish(run.directory / f"{trial.key}.json", trace)
    approval = dict(
        table=digest(table),
        stage=run.stage,
        run=run.id,
        key=trial.key,
        trace=trace_hash,
        training_eligible=True,
        teacher=trace["teacher"],
        projection=digest(projected),
        rgb=digest([row["rgb"] for row in records]),
        owner=ticket.owner,
        generation=ticket.generation,
        reserved=list(ticket.slots),
    )
    approval_hash = publish(run.directory / f"{trial.key}.approval.json", approval)
    return dict(
        source=trial.source,
        stage=run.stage,
        steps=len(projected["steps"]),
        trace=trace_hash,
        approval=approval_hash,
        published_ns=records[-1]["checked_ns"] + 10,
    )


def _cohort(run, table, number, *, changed_opening=None):
    trials = rounds(run.plan)[number]
    details = {}
    for i, (trial, length) in enumerate(zip(trials, _LENGTHS, strict=True)):
        trace = _trace(run, table, trial, length, changed_opening=trial.key == changed_opening)
        details[trial.key] = _write_episode(run, table, trial, i, trace)
    return trials, details


def _report(run, planned):
    row = read_json(run.directory / f"plan-{planned.step:02d}.json", expected=planned.checksum)
    start = max(detail["published_ns"] for detail in row["episodes"].values()) + 10
    audited = dict.fromkeys(trainable_shapes(), 0.1)
    width = run.settings.microbatch
    micros = [row["windows"][i : i + width] for i in range(0, len(row["windows"]), width)]
    return {
        "step": row["step"],
        "optimizer_step": row["step"],
        "targets": row["targets"],
        "microbatches": [
            {
                "windows": list(micro),
                "targets": sum(window["stop"] - window["start"] for window in micro),
            }
            for micro in micros
        ],
        "lr": learning_rate(run.settings, row["step"]),
        "frozen": run.history["check"]["frozen"],
        "begin_ns": start,
        "compute_begin_ns": start + 1,
        "compute_end_ns": start + 2,
        "end_ns": start + 3,
        "loss": 1.0,
        "grad": 1.0,
        "clipped": 0.5,
        "change": 0.5,
        "gradients": audited,
        "deltas": audited.copy(),
    }


def _append_cohort(run, commits, table, number, **kwargs):
    trials, details = _cohort(run, table, number, **kwargs)
    for batch in _batches(trials, details):
        planned = ledger.plan_update(run, commits, details, batch)
        ledger.commit(run, commits, planned, _report(run, planned))


def _batches(trials, details):
    return batches(trials, {key: row["steps"] for key, row in details.items()})


def test_binding_freezes_registered_order_versions_and_every_rate(registered):
    run, table, _ = registered
    bound = ledger.binding(run, table)
    assert bound["teachers"] == table
    assert bound["order"] == [[trial.key for trial in group] for group in rounds(run.plan)]
    assert bound["initial"] == run.history["check"]["initial_training"]
    assert bound["recipe"] == run.recipe.digest
    assert bound["model"] == MODEL_VERSION
    assert bound["actions"] == ACTION_VERSION
    assert bound["rates"] == [learning_rate(run.settings, step) for step in range(1, UPDATES + 1)]


@pytest.mark.parametrize(
    ("invalid", "message"),
    [
        ("order", "changed window"),
        ("replayed_trace", "changed episode"),
    ],
)
def test_plan_rejects_invalid_input_before_publishing(registered, invalid, message):
    run, table, _ = registered
    trials, details = _cohort(run, table, 0)
    first, second = [trial.key for trial in trials[:2]]
    windows, _ = _batches(trials, details)
    if invalid == "order":
        windows = windows[::-1]
    else:
        details[second]["trace"] = details[first]["trace"]
    with pytest.raises(ValueError, match=message):
        ledger.plan_update(run, [], details, windows)
    assert not (run.directory / "plan-01.json").exists()
    assert run.recorded == []


@pytest.mark.parametrize(
    ("invalid", "message"),
    [
        ("early_compute", "optimizer boundary"),
        ("frozen", "optimizer boundary"),
        ("bad_metric", "JSON"),
        ("microbatch_shape", None),
    ],
)
def test_commit_rejects_mismatched_device_reports_without_charging(registered, invalid, message):
    run, table, _ = registered
    trials, details = _cohort(run, table, 0)
    windows, _ = _batches(trials, details)
    commits = []
    planned = ledger.plan_update(run, commits, details, windows)
    report = _report(run, planned)
    if invalid == "early_compute":
        report["begin_ns"] = min(r["published_ns"] for r in details.values()) - 1
    elif invalid == "frozen":
        report["frozen"] = digest("different buffers")
    elif invalid == "bad_metric":
        report["loss"] = float("nan")
    else:
        first, second = report["microbatches"][:2]
        shifted = first["windows"].pop()
        second["windows"].insert(0, shifted)
        n = shifted["stop"] - shifted["start"]
        first["targets"] -= n
        second["targets"] += n

    with pytest.raises(ValueError, match=message):
        ledger.commit(run, commits, planned, report)
    assert read_json(run.directory / "plan-01.json", expected=planned.checksum)["step"] == 1
    assert not (run.directory / "update-01.json").exists()
    assert not (run.directory / "commit-01.json").exists()
    assert commits == run.recorded == []


@pytest.mark.parametrize("field", ["grad", "change"])
def test_commit_rejects_zero_training_signal_on_every_update(registered, field):
    run, table, _ = registered
    commits = []
    _append_cohort(run, commits, table, 0)
    trials, details = _cohort(run, table, 1)
    windows, _ = _batches(trials, details)
    planned = ledger.plan_update(run, commits, details, windows)
    report = _report(run, planned)
    report[field] = 0.0

    with pytest.raises(ValueError, match="zero training signal"):
        ledger.commit(run, commits, planned, report)
    assert not (run.directory / f"update-{planned.step:02d}.json").exists()
    assert len(commits) == len(run.recorded) == planned.step - 1


def test_only_the_persisted_update_needs_a_complete_parameter_inventory(registered, monkeypatch):
    run, table, _ = registered
    calls = []

    def inventory():
        calls.append(1)
        return trainable_shapes()

    monkeypatch.setattr(ledger, "trainable_shapes", inventory)
    commits = []
    _append_cohort(run, commits, table, 0)
    assert not calls
    ledger.boundary(run, commits, table)
    assert len(calls) == 2


@pytest.mark.parametrize("replace_checksum", [False, True])
def test_commit_rejects_details_changed_after_the_plan_was_published(registered, replace_checksum):
    run, table, _ = registered
    trials, details = _cohort(run, table, 0)
    windows, _ = _batches(trials, details)
    commits = []
    planned = ledger.plan_update(run, commits, details, windows)
    report = _report(run, planned)
    path = run.directory / "plan-01.json"
    changed = read_json(path, expected=planned.checksum)
    changed["episodes"][trials[0].key]["published_ns"] += 1
    path.write_bytes(canonical(changed))
    message = "wrong evidence hash"
    if replace_checksum:
        planned = replace(planned, checksum=digest(changed))
        message = "changed batch, roster or ledger prefix"

    with pytest.raises(ValueError, match=message):
        ledger.commit(run, commits, planned, report)
    assert not (run.directory / "update-01.json").exists()
    assert not (run.directory / "commit-01.json").exists()
    assert commits == run.recorded == []


def test_commit_rejects_a_changed_prefix_with_the_same_length(registered):
    run, table, _ = registered
    trials, details = _cohort(run, table, 0)
    first, second = _batches(trials, details)
    commits = []
    planned = ledger.plan_update(run, commits, details, first)
    ledger.commit(run, commits, planned, _report(run, planned))
    planned = ledger.plan_update(run, commits, details, second)
    report = _report(run, planned)
    changed = [dict(commits[0], report=digest("substituted report"))]

    with pytest.raises(ValueError, match="changed batch, roster or ledger prefix"):
        ledger.commit(run, changed, planned, report)
    assert not (run.directory / "update-02.json").exists()
    assert not (run.directory / "commit-02.json").exists()
    assert len(changed) == len(run.recorded) == 1


def test_commit_rejects_change_of_stage_after_planning(registered):
    run, table, _ = registered
    trials, details = _cohort(run, table, 0)
    first, _ = _batches(trials, details)
    planned = ledger.plan_update(run, [], details, first)
    report = _report(run, planned)
    run.stage = "resume"

    with pytest.raises(ValueError, match="unexpected update number or stage"):
        ledger.commit(run, [], planned, report)
    assert not (run.directory / "update-01.json").exists()
    assert run.recorded == []


def test_commit_rejects_change_of_registration_after_planning(registered):
    run, table, _ = registered
    trials, details = _cohort(run, table, 0)
    first, _ = _batches(trials, details)
    planned = ledger.plan_update(run, [], details, first)
    report = _report(run, planned)
    run.plan = dict(run.plan, train=run.plan["train"][::-1])

    with pytest.raises(ValueError, match="changed batch, roster or ledger prefix"):
        ledger.commit(run, [], planned, report)
    assert not (run.directory / "update-01.json").exists()
    assert run.recorded == []


@pytest.fixture
def paused(registered):
    run, table, reviewed = registered
    commits = []
    _append_cohort(run, commits, table, 0)
    return run, table, reviewed, commits


def _replace_report(run, commits, number, change):
    """Rebind the affected files so only the independent report audit can reject them."""
    entry = commits[number - 1]
    path = run.directory / f"update-{number:02d}.json"
    report = read_json(path, expected=entry["report"])
    change(report)
    path.write_bytes(canonical(report))
    entry["report"] = digest(report)
    (run.directory / f"commit-{number:02d}.json").write_bytes(canonical(entry))


@pytest.mark.parametrize("field", ["loss", "grad", "change", "clipped", "gradients", "deltas"])
def test_boundary_rejects_boolean_training_signal(paused, field):
    run, table, _, commits = paused

    def change(report):
        report[field] = (
            dict.fromkeys(report[field], True) if field in ("gradients", "deltas") else True
        )

    _replace_report(run, commits, 1, change)
    with pytest.raises(ValueError, match="invalid training metric|parameter audit"):
        ledger.boundary(run, commits, table)


@pytest.mark.parametrize("number", [1, 2])
@pytest.mark.parametrize("field", ["gradients", "deltas"])
def test_boundary_rejects_nonzero_total_with_zero_tensor(paused, number, field):
    run, table, _, commits = paused

    def zero(report):
        report[field] = dict.fromkeys(report[field], 0.0)

    _replace_report(run, commits, number, zero)
    with pytest.raises(ValueError, match="missing real first-step|zero training signal"):
        ledger.boundary(run, commits, table)


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r.update(step=True),
        lambda r: r.update(optimizer_step=2),
        lambda r: r.update(optimizer_step=1.0),
        lambda r: r.update(lr=r["lr"] * 2),
        lambda r: r.update(targets=float(r["targets"])),
        lambda r: r["microbatches"][0].update(targets=float(r["microbatches"][0]["targets"])),
        lambda r: r["microbatches"][0]["windows"][0].update(start=False),
    ],
    ids=["step", "optimizer", "float-step", "lr", "targets", "micro-targets", "window-start"],
)
def test_boundary_rejects_inconsistent_optimizer_or_batch_after_rebinding(paused, change):
    run, table, _, commits = paused
    _replace_report(run, commits, 1, change)
    with pytest.raises(ValueError, match="optimizer boundary"):
        ledger.boundary(run, commits, table)


def test_boundary_rejects_redistributed_targets_with_unchanged_total(paused):
    run, table, _, commits = paused

    def redistribute(report):
        first, second = report["microbatches"][:2]
        first["targets"] -= 1
        second["targets"] += 1

    _replace_report(run, commits, 1, redistribute)
    with pytest.raises(ValueError, match="optimizer boundary"):
        ledger.boundary(run, commits, table)


def test_pause_persists_every_plan_report_and_commit_before_auditing_the_boundary(paused):
    run, table, reviewed, commits = paused
    trials = rounds(run.plan)[0]
    assert (trials[0].case, trials[0].layout) == ("key", "detour")
    assert (trials[2].case, trials[2].layout) == ("drop_card", "moving_start")
    assert commits[0]["windows"][:2] == [
        {"key": trials[0].key, "start": 0, "stop": 16},
        {"key": trials[2].key, "start": 19, "stop": 35},
    ]
    for i, (report, cursor, checksum) in enumerate(run.recorded, 1):
        entry = read_json(run.directory / f"commit-{i:02d}.json", expected=checksum)
        assert entry == commits[i - 1]
        plan = read_json(run.directory / f"plan-{i:02d}.json", expected=entry["plan"])
        assert plan == {k: v for k, v in entry.items() if k not in ("plan", "report")}
        assert read_json(run.directory / f"update-{i:02d}.json", expected=entry["report"]) == report
        assert cursor["step"] == i
        assert cursor["targets"] == sum(item["targets"] for item in commits[:i])
        assert cursor == accounting(run.plan, commits[:i])
    with pytest.raises(ValueError, match="complete registered cohorts"):
        ledger.boundary(run, commits[:1], table)
    assert reviewed == []

    boundary = ledger.boundary(run, commits, table)
    assert boundary["commits"] == commits
    assert boundary["cursor"] == run.recorded[-1][1]
    assert boundary["cursor"]["unique"] == sum(_LENGTHS)
    assert boundary["cursor"]["next_cohort"] == 1
    assert boundary["next_lr"] == learning_rate(run.settings, 3)
    assert boundary["goals"] is None
    assert [key for key, _ in reviewed] == [trial.key for trial in trials]
    assert boundary["references"] == {
        trial.source: summary for trial, (_, summary) in zip(trials, reviewed, strict=True)
    }


@pytest.mark.parametrize("artifact", ["plan", "update", "commit", "trace", "approval"])
def test_boundary_rejects_tampered_on_disk_evidence(paused, artifact):
    run, table, _, commits = paused
    key = next(iter(commits[0]["episodes"]))
    name = {"trace": f"{key}.json", "approval": f"{key}.approval.json"}.get(
        artifact, f"{artifact}-01.json"
    )
    path = run.directory / name
    path.write_bytes(canonical(dict(read_json(path), changed=True)))
    with pytest.raises(ValueError, match="wrong evidence hash"):
        ledger.boundary(run, commits, table)


def test_boundary_rejects_a_replayed_commit_from_the_wrong_stage(paused):
    run, table, _, commits = paused
    resumed = _stage(run, "resume")
    replay = deepcopy(commits)
    replay[0]["stage"] = "resume"
    publish(resumed.directory / "commit-01.json", replay[0])
    with pytest.raises(ValueError, match="wrong production stage"):
        ledger.boundary(resumed, replay, table)


def test_boundary_requires_an_independently_qualified_pause_source(paused, monkeypatch):
    run, table, reviewed, commits = paused
    review = ledger.review

    def disqualify(*args):
        return dict(review(*args), qualified=False)

    monkeypatch.setattr(ledger, "review", disqualify)
    with pytest.raises(ValueError, match="untrusted real training source"):
        ledger.boundary(run, commits, table)
    assert [key for key, _ in reviewed] == [rounds(run.plan)[0][0].key]


def _resume(paused):
    run, table, reviewed, commits = paused
    snapshot = ledger.boundary(run, commits, table)
    registration = ledger.binding(run, table)
    checkpoint = {"weights": digest("checkpoint parameters")}
    restart = dict(registration=digest(registration), checkpoint=checkpoint, snapshot=snapshot)
    publish(run.directory / "restart-02.json", restart)
    path = run.directory / "result.json"
    publish(
        path,
        dict(
            registration=restart["registration"],
            checkpoint=checkpoint,
            actor={"step": 2, "parameters": checkpoint["weights"]},
            checks={"first_update": True},
            boundary=digest(snapshot),
            cursor=snapshot["cursor"],
            commits=commits,
        ),
    )
    resumed = _stage(run, "resume")
    saved = read_json(path)
    reviewed.clear()
    return resumed, table, reviewed, saved, registration


def test_resume_reopens_the_pause_receipts_and_finishes_source_quotas(paused):
    run, table, reviewed, saved, registration = _resume(paused)
    first = stream._resume(run, saved, table, registration)
    restored = list(first["commits"])
    schedule = rounds(run.plan)
    trials = [trial for group in schedule for trial in group]
    assert first["commits"] == paused[3]
    assert first["cursor"]["remaining"] == [trial.key for trial in trials[4:]]
    assert set(first["references"]) == {trial.source for trial in trials[:4]}
    assert run.recorded == []
    reviewed.clear()

    for i in range(first["cursor"]["next_cohort"], len(schedule)):
        _append_cohort(run, restored, table, i)
    final = ledger.boundary(run, restored, table)
    cursor = final["cursor"]
    assert [entry["stage"] for entry in restored] == ["pause"] * 2 + ["resume"] * (UPDATES - 2)
    assert [report["step"] for report, _, _ in run.recorded] == list(range(3, UPDATES + 1))
    assert [key for key, _ in reviewed] == [trial.key for trial in trials]
    assert {source: final["references"][source] for source in first["references"]} == (
        first["references"]
    )
    assert cursor["step"] == UPDATES
    assert cursor["remaining"] == []
    assert cursor["dispatched"] == len(trials)
    assert cursor["sources"] == len({trial.source for trial in trials})
    assert cursor["unique"] == sum(_LENGTHS) * len(schedule)
    assert cursor["targets"] == sum(entry["targets"] for entry in restored)
    assert final["next_lr"] is None

    charges = Counter(
        (window["key"], pos)
        for entry in restored
        for window in entry["windows"]
        for pos in range(window["start"], window["stop"])
    )
    assert cursor["peak_uses"] == max(charges.values())
    for group in schedule:
        for trial, length in zip(group, _LENGTHS, strict=True):
            counts = cursor["episodes"][trial.key]
            positions = [charges[trial.key, pos] for pos in range(length)]
            assert all(1 <= reuse <= 4 for reuse in positions)
            assert counts["unique"] == length
            assert counts["planned"] == counts["committed"] == sum(positions)
            assert counts["remaining"] == 0

    goals = final["goals"]
    assert goals["same_opening"] == 3
    assert goals["swapped_layout"] == 2
    pickups = {trial.key: trial for trial in trials if trial.scenario == "pickup"}
    assert {row["key"] for row in goals["rows"]} == pickups.keys()
    for row in goals["rows"]:
        trial = pickups[row["key"]]
        goal = dict(trial.binding(run.recipe)[1].public_goal)
        assert row["source"] == trial.source
        assert row["target"] == trial.case
        assert row["coin_side"] == trial.placement.side
        assert row["encoding"] == sha256(goal_vector(goal).tobytes()).hexdigest()


def test_resume_compares_the_later_goal_to_the_original_paused_opening(paused):
    run, table, reviewed, saved, registration = _resume(paused)
    first = stream._resume(run, saved, table, registration)
    restored = list(first["commits"])
    schedule = rounds(run.plan)
    original = schedule[0][0]
    counterpart = next(
        trial for group in schedule[1:] for trial in group if trial.source == original.source
    )
    assert counterpart.case != original.case
    for i in range(1, len(schedule)):
        _append_cohort(run, restored, table, i, changed_opening=counterpart.key)

    with pytest.raises(ValueError, match="starting state mismatch"):
        ledger.boundary(run, restored, table)
    assert dict(reviewed)[original.key]["frames"][0]["state"]["seed"] == original.seed
    assert dict(reviewed)[counterpart.key]["frames"][0]["state"]["seed"] == original.seed + 1


def test_resume_rejects_a_changed_saved_quota_even_with_intact_pause_files(paused):
    run, table, _, saved, registration = _resume(paused)
    key = next(iter(saved["cursor"]["episodes"]))
    saved["cursor"]["episodes"][key]["remaining"] += 1
    with pytest.raises(ValueError, match="changed quotas"):
        stream._resume(run, saved, table, registration)
    assert not list(run.directory.iterdir())


@pytest.fixture
def pickup_rows(registered):
    run, _, _ = registered
    return [
        dict(
            source=trial.source,
            key=trial.key,
            target=trial.case,
            layout=trial.layout,
            coin_side=trial.placement.side,
            encoding=digest(dict(trial.binding(run.recipe)[1].public_goal)),
            permissions=digest("identical pickup permissions"),
        )
        for trial in run.plan["train"]
        if trial.scenario == "pickup"
    ]


@pytest.mark.parametrize(
    ("invalid", "message"),
    [
        ("one_goal_moved_to_other_side", "same-opening"),
        ("clear_layouts_no_longer_mirror", "mirrored clear pickup"),
        ("goal_encoding_changes_with_layout", "target changed"),
        ("permissions_change_with_goal", "same-opening"),
    ],
)
def test_contrasts_reject_wrong_side_or_changed_goal_controls(pickup_rows, invalid, message):
    assert ledger.contrasts(pickup_rows)["swapped_layout"] == 2
    first = pickup_rows[0]
    if invalid == "one_goal_moved_to_other_side":
        first["coin_side"] *= -1
    elif invalid == "clear_layouts_no_longer_mirror":
        for row in pickup_rows:
            if row["layout"] == "clear_path":
                row["coin_side"] = 1
    elif invalid == "goal_encoding_changes_with_layout":
        first["encoding"] = digest("different encoding for this layout")
    else:
        first["permissions"] = digest("different permissions for this goal")
    with pytest.raises(ValueError, match=message):
        ledger.contrasts(pickup_rows)
