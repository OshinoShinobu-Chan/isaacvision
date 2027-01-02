"""Check committed progress and the public status boundary without live actors."""

import json
import multiprocessing
from dataclasses import asdict
from time import monotonic_ns
from types import SimpleNamespace

import pytest

from isaacvision.config import DEFAULT_CONFIG, load_config
from isaacvision.pretrain.dashboard import progress, quality
from isaacvision.pretrain.dashboard._http import _Web
from isaacvision.pretrain.dashboard._protocol import state_bytes
from isaacvision.pretrain.dashboard._transport import _Shared
from isaacvision.pretrain.data.windows import accounting, batches, rounds
from isaacvision.pretrain.runtime import budget
from isaacvision.pretrain.runtime.artifacts import digest
from isaacvision.pretrain.scenario.recipe import load_recipe
from isaacvision.pretrain.scenario.schedule import schedule

_RESOURCES = dict(
    cpu_percent=20.0, gpu_percent=None, memory_gib=1.0, disk_gib=0.25, memory_free_gib=32.0
)
_PRIVATE = "/private-test/frozen-source.json"
_NS = 1_000_000_000


@pytest.fixture
def offline(tmp_path, monkeypatch):
    settings = load_config(DEFAULT_CONFIG).pretrain
    recipe = load_recipe(settings.recipe)
    plan = schedule(recipe, settings)
    clock = SimpleNamespace(now_ns=monotonic_ns())

    def now():
        return clock.now_ns

    def timestamp():
        return {"monotonic_ns": now(), "wall_ns": now() + _NS}

    monkeypatch.setattr(budget, "timestamp", timestamp)
    monkeypatch.setattr(budget, "monotonic_ns", now)
    monkeypatch.setattr(progress, "monotonic_ns", now)
    epoch = timestamp()

    def build(stage, *, prior=None, history=None):
        directory = tmp_path / stage
        directory.mkdir()
        prior = prior or dict(segments=0, steps=0, setup=0, updates=0)
        run = SimpleNamespace(
            stage=stage,
            start=timestamp(),
            budget=budget.Budget(epoch, recipe, plan, stage, prior, directory),
            plan=plan,
            recipe=recipe,
            history=history or {},
            prior=prior,
        )
        return run, progress.Progress(run)

    return SimpleNamespace(build=build, clock=clock, settings=settings)


def _state(view, clock):
    payload, heartbeat = state_bytes(view.snapshot(_RESOURCES), now_ns=clock.now_ns)
    assert heartbeat == clock.now_ns
    return json.loads(payload)


def _lanes(state):
    return {row["name"]: row for row in state["pipeline"]}


def _collect(run, view, group, *, started=()):
    episodes = {}
    for trial in group:
        if trial.key not in started:
            run.budget.begin(trial.key)
        hud = dict(
            keys=int(trial.case == "ordinary_key"), golden_key=trial.case == "golden_key_only"
        )
        trace = dict(
            kind="teacher",
            trial=trial.manifest(),
            goal=dict(trial.binding(run.recipe)[1].public_goal),
            score=dict(success=True, steps=2, mistakes=0, recovery=None),
            decisions=[{"suggested": 1}, {"suggested": 0}],
            records=[
                *({"info": {}} for _ in trial.setup),
                {"hud": hud, "info": {"received": None}},
                {"info": {"received": 1}},
                {"info": {"received": 0}},
            ],
        )
        evidence = digest(trace)
        run.budget.finish(trial.key, 2, evidence)
        view.approved(trial, trace, "train", {"trace": evidence})
        episodes[trial.key] = dict(steps=2, source=trial.source, trace=evidence)
    return episodes


def _commit(run, view, commits, group, episodes):
    step = len(commits) + 1
    windows = batches(group, {key: item["steps"] for key, item in episodes.items()})[(step - 1) % 2]
    targets = sum(map(len, windows))
    commits.append(
        dict(
            step=step,
            windows=[asdict(window) for window in windows],
            targets=targets,
            episodes=episodes,
        )
    )
    cursor = accounting(run.plan, commits)
    report = dict(
        step=step,
        loss=0.5,
        lr=0.0003,
        grad=0.25,
        change=0.125,
        targets=targets,
        accuracy=0.75,
        press_f1=0.5,
        release_f1=0.25,
        costs={"seconds": {"gather": 0.002, "combine": 0.003, "h2d": 0.004, "sync": 0.001}},
        private_path=_PRIVATE,
    )
    run.budget.debit(step)
    view.commit(report, cursor, digest(commits[-1]))
    return report, cursor


def test_training_progress_distinguishes_pending_reviewed_and_committed_work(offline):
    run, view = offline.build("train")
    clock = offline.clock
    cold = _state(view, clock)
    assert cold["stage"] == "warmup"
    assert cold["segments"] == cold["steps"] == cold["updates"] == cold["model_step"] == 0
    assert cold["curves"] == []
    assert "throughput" not in cold and "update_rate" not in cold
    assert cold["max_segments"] == run.recipe.smoke.max_segments
    assert all(row["status"] == "warmup" for row in cold["pipeline"])

    view.stage = "stream"
    group = rounds(run.plan)[0]
    key = group[0].key
    run.budget.begin(key)
    view.activity("teacher", 1)
    pending = _state(view, clock)
    assert pending["segments"] == pending["queue"] == 1
    assert _lanes(pending)["scheduler"]["count"] == 0
    assert _lanes(pending)["teacher"]["status"] == "running"
    assert _lanes(pending)["teacher"]["queue"] == 1

    episodes = _collect(run, view, group, started=(key,))
    view.activity("teacher", -1, count=4)
    view.wait(0.125)
    view.diagnostic(initial_loss=1.0, debug_loss=0.75)
    run.budget.debit(1)  # The diagnostic optimizer invocation still spends budget.
    reviewed = _state(view, clock)
    assert (reviewed["steps"], reviewed["updates"], reviewed["model_step"]) == (8, 1, 0)
    assert reviewed["curves"] == [] and "throughput" not in reviewed
    assert not any(row["steps"] for row in reviewed["quality"] if row["scope"] == "train")
    assert reviewed["queue"] == 0
    assert _lanes(reviewed)["review"]["count"] == _lanes(reviewed)["pool"]["count"] == 4

    clock.now_ns += 2 * _NS
    _commit(run, view, [], group, episodes)
    updated = _state(view, clock)
    assert (updated["updates"], updated["model_step"], updated["update_rate"]) == (2, 1, 0.5)
    assert updated["throughput"] == 4  # Eight unique positions, sixteen total targets.
    assert len(updated["curves"]) == 1
    assert updated["curves"][0]["targets"] == 16
    assert updated["curves"][0]["gpu_percent"] is None
    assert updated["curves"][0]["cpu_percent"] == 20
    assert sum(row["steps"] for row in updated["quality"] if row["scope"] == "train") == 16
    assert updated["events"][-1]["kind"] == "update"
    assert updated["events"][-1]["step"] == 1
    assert updated["wait_seconds"] == 0.125
    assert (updated["initial_loss"], updated["debug_loss"]) == (1.0, 0.75)
    assert (updated["copy_ms"], updated["transfer_ms"], updated["sync_ms"]) == (5, 4, 1)
    assert _PRIVATE not in json.dumps(updated)
    assert key not in json.dumps(updated)

    with pytest.raises(ValueError, match="activity"):
        view.activity("teacher", -1)
    with pytest.raises(KeyError):
        view.activity("trainng", 1, count=2)
    view.diagnostic(initial_loss=1.0)
    assert _state(view, clock) == updated


def test_restore_preserves_prior_curves_without_recounting_them_in_live_rates(offline, monkeypatch):
    pause, view = offline.build("pause")
    clock = offline.clock
    first, second, *_ = rounds(pause.plan)
    _state(view, clock)
    episodes = _collect(pause, view, first)
    pause.budget.debit(1)
    commits = []
    _commit(pause, view, commits, first, episodes)
    clock.now_ns += _NS
    _commit(pause, view, commits, first, episodes)
    view.event("checkpoint", digest("prior checkpoint"))
    view.alert("late", "teacher", digest("prior warning"))
    before = _state(view, clock)
    history = {"pause": {**view.history(), "commits": commits.copy()}}
    prior = {key: value for key, value in pause.budget.totals().items() if key != "seconds"}

    clock.now_ns += _NS
    resume, resumed = offline.build("resume", prior=prior, history=history)
    monkeypatch.setattr(quality, "restore", lambda *_: pytest.fail("history checked again"))
    monkeypatch.setattr(quality, "targets", lambda *_: pytest.fail("plan resolved again"))
    history["pause"]["reviewed"][0]["mistakes"] = -1
    resumed.event("restore", digest("prior checkpoint"))
    restored = _state(resumed, clock)
    assert restored["stage"] == "restore"
    assert restored["model_step"] == 2 and restored["updates"] == 3
    assert restored["curves"] == before["curves"]
    assert restored["quality"] == before["quality"]
    assert restored["alerts"] == []
    assert "throughput" not in restored and "update_rate" not in restored
    assert [(event["kind"], event["step"]) for event in restored["events"]] == [("restore", 2)]

    resumed.stage = "stream"
    episodes = _collect(resume, resumed, second)
    clock.now_ns += 4 * _NS
    _commit(resume, resumed, commits, second, episodes)
    renewed = _state(resumed, clock)
    assert [point["step"] for point in renewed["curves"]] == [1, 2, 3]
    assert renewed["curves"][:2] == restored["curves"]
    assert renewed["model_step"] == 3 and renewed["updates"] == 4
    assert renewed["throughput"] == 2 and renewed["update_rate"] == 0.25
    assert sum(row["unique"] for row in renewed["quality"] if row["scope"] == "train") == 16


def test_heartbeat_reuses_quality_rows_without_sharing_mutable_state(offline, monkeypatch):
    run, view = offline.build("train")
    group = rounds(run.plan)[0]
    episodes = _collect(run, view, group)
    run.budget.debit(1)
    _commit(run, view, [], group, episodes)
    monkeypatch.setattr(
        quality, "rows", lambda *_: pytest.fail("recomputed unchanged quality rows")
    )
    snapshot = view.snapshot(_RESOURCES)
    snapshot["quality"][0]["steps"] = -1
    offline.clock.now_ns += _NS
    updated = _state(view, offline.clock)
    assert all(row["steps"] >= 0 for row in updated["quality"])
    assert sum(row["steps"] for row in updated["quality"] if row["scope"] == "train") == 16


def test_alerts_coalesce_and_fatal_stop_survives_history_eviction(offline):
    _, view = offline.build("train")
    clock = offline.clock
    stopped = digest("stop")
    repeated = digest("late")
    view.alert("resource", "scheduler", stopped, severity="fatal")
    view.alert("late", "producer", repeated, index=1)
    clock.now_ns += _NS
    view.alert("late", "producer", repeated, index=1)
    coalesced = _state(view, clock)["alerts"]
    warning = next(alert for alert in coalesced if alert["code"] == "late")
    assert (warning["first"], warning["last"], warning["count"]) == (0, 1, 2)

    for index in range(35):
        clock.now_ns += _NS
        evidence = digest(index)
        view.alert("rejected", "review", evidence)
        view.event("rejected", evidence)
    bounded = _state(view, clock)
    assert len(bounded["alerts"]) == 24
    assert {alert["evidence"] for alert in bounded["alerts"]} == {
        stopped,
        *(digest(i) for i in range(12, 35)),
    }
    assert [event["evidence"] for event in bounded["events"]] == [digest(i) for i in range(3, 35)]


def test_status_retains_last_valid_progress_when_private_or_invalid_data_is_rejected(offline):
    _, view = offline.build("train")
    settings = offline.settings
    shared = _Shared(multiprocessing.get_context("spawn"), settings.producers)
    web = _Web(
        SimpleNamespace(getsockname=lambda: ("127.0.0.1", 12345)),
        None,
        shared,
        "0123456789abcdef0123",
        (
            settings.producers,
            settings.preview_fps,
            settings.preview_width,
            settings.max_clients,
            settings.stale_seconds,
        ),
    )
    view.alert("late", "producer", digest("late"), index=0)
    good = _state(view, offline.clock)
    assert shared.update(good)

    for bad in (
        {**good, "private_path": _PRIVATE},
        {**good, "alerts": [{**good["alerts"][0], "evidence": _PRIVATE}]},
        {**good, "alerts": good["alerts"] * 25},
        {**good, "gpu_percent": float("inf")},
        {**good, "heartbeat_ns": 0},
        {**good, "heartbeat_ns": good["heartbeat_ns"] + 60 * _NS},
    ):
        with pytest.raises(ValueError, match="dashboard"):
            shared.update(bad)
    assert not shared.update({**good, "stage": "repair", "heartbeat_ns": good["heartbeat_ns"] - 1})

    response = web._route(b"/api/status")
    published = json.loads(response.content)["state"]
    assert published.pop("age_ms") >= 0
    assert published == good
    assert _PRIVATE not in response.content.decode("ascii")
