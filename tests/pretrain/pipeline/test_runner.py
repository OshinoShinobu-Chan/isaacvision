"""Exercise the offline runtime, including the resource watcher and final seal."""

import json
import multiprocessing
import threading
from dataclasses import replace
from time import monotonic_ns

import pytest

from isaacvision.config import DEFAULT_CONFIG, load_config
from isaacvision.pretrain.dashboard._transport import _Shared
from isaacvision.pretrain.data.windows import roster
from isaacvision.pretrain.pipeline import runner
from isaacvision.pretrain.runtime import registration
from isaacvision.pretrain.runtime.artifacts import digest, new_directory, read_json
from isaacvision.pretrain.runtime.budget import Budget, timestamp
from isaacvision.pretrain.scenario.recipe import load_recipe
from isaacvision.pretrain.scenario.schedule import schedule

_GIB = 1024**3
_RUN_ID = "0123456789abcdef0123"
_PRIVATE = "/private-test/actor.json"


class _Dashboard:
    """Use the real status publisher without starting a subprocess or listener."""

    def __init__(self, settings, run_id):
        assert run_id == _RUN_ID
        self._shared = _Shared(multiprocessing.get_context("spawn"), settings.producers)
        self.url = None
        self.closed = False
        self.drop_next = False
        self.states = []

    def __enter__(self):
        assert self.url is None and not self.closed
        self.url = "http://127.0.0.1:12345"
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        assert self.url is not None
        self.url = None
        self.closed = True

    def update(self, state):
        assert self.url is not None
        if self.drop_next:
            self.drop_next = False
            return False
        accepted = self._shared.update(state)
        if accepted:
            self.states.append(json.loads(self._shared.read_state()))
        return accepted

    def stats(self):
        assert self.closed
        return self._shared.stats(online=False)


@pytest.fixture
def make_run(tmp_path, monkeypatch):
    config = load_config(DEFAULT_CONFIG)
    settings = replace(
        config.pretrain,
        output_dir=tmp_path / "receipts",
        model_dir=tmp_path / "weights",
        stale_seconds=0.2,
        queue_timeout=5,
    )
    config = replace(config, pretrain=settings)
    recipe = load_recipe(settings.recipe)
    plan = schedule(recipe, settings)
    root = new_directory(settings.output_dir, _RUN_ID)
    models = new_directory(settings.model_dir, _RUN_ID)
    execution = {"mode": "smoke", "configuration": digest("fixed offline inputs")}
    binding = digest(execution)
    monkeypatch.setattr(runner, "Dashboard", _Dashboard)

    def check_execution(current_config, current_recipe, current_plan):
        assert (current_config, current_recipe, current_plan) == (config, recipe, plan)
        return execution

    monkeypatch.setattr(registration, "execution", check_execution)

    def create(stage, *, resource_overrides=None):
        def snapshot(sample_root, sample_models, *, gpu=False):
            assert (sample_root, sample_models) == (root, models)
            row = dict(
                at_ns=monotonic_ns(),
                available=(settings.memory_gib + 16) * _GIB,
                swap_used=0,
                shm_free=8 * _GIB,
                shm_used=0,
                disk_bytes=1024,
                disk_free=(settings.disk_gib + 2) * _GIB,
                cpu_idle=90,
                cpu_total=100,
                gpu_percent=15.0 if gpu else None,
                sm_mhz=200 if gpu else None,
                power_w=10 if gpu else None,
                temperature_c=30 if gpu else None,
                bandwidth_percent=5 if gpu else None,
                memory_psi={"some": dict(avg10=0.0, avg60=0.0, avg300=0.0, total=0)},
            )
            if resource_overrides is not None:
                row.update(resource_overrides(gpu))
            return row

        monkeypatch.setattr(runner.resources, "snapshot", snapshot)
        return runner._Run(
            config=config,
            recipe=recipe,
            plan=plan,
            stage=stage,
            root=root,
            models=models,
            identity={"run": _RUN_ID, "epoch": timestamp(), "execution": execution},
            binding=binding,
            previous=binding,
            prior=dict(segments=0, steps=0, setup=0, updates=0),
            history={},
        )

    return create


@pytest.mark.parametrize(
    ("stage", "phase", "debits"),
    [
        ("check", "warmup", (1, 1, 2, 2)),
        ("screen", "screen", ()),
        ("pause", "warmup", (1, 1, 2)),
        ("resume", "restore", tuple(range(3, 13))),
        ("train", "warmup", (1, *range(1, 13))),
        ("evaluate", "policy", ()),
    ],
)
def test_observe_execute_close_and_seal(make_run, monkeypatch, stage, phase, debits):
    run = make_run(stage)
    tasks = roster(run.plan, stage)

    def execute(current):
        assert current is run and isinstance(run.budget, Budget)
        assert run.board.states[0]["stage"] == phase
        assert run.board.states[0]["segments"] == run.board.states[0]["updates"] == 0
        if stage == "screen":
            assert not run.directory.exists()
            new_directory(run.root, stage)
        for key in tasks:
            run.budget.begin(key)
            run.budget.finish(key, 2, digest(key))
        for step in debits:
            run.debit(step)
        return {"fixture": stage}

    monkeypatch.setattr(runner, "_execute", execute)
    completion = run.execute()
    assert run.board.closed and not run.stopped.is_set()
    final = run.board.states[-1]
    assert final["stage"] == "finished"
    assert all(lane["status"] == "finished" and lane["queue"] == 0 for lane in final["pipeline"])
    assert (final["segments"], final["steps"], final["updates"]) == (
        len(tasks),
        2 * len(tasks),
        len(debits),
    )
    assert final["gpu_percent"] == 15
    assert not {"setup", "at_ns", "temperature_c", "memory_psi"} & final.keys()
    assert read_json(run.directory / "progress.json") == final
    receipt = read_json(run.directory / "result.json", expected=completion["sha256"])
    assert receipt["passed"] and receipt["data"] == {"fixture": stage}
    assert receipt["account"]["updates"] == list(debits)
    assert receipt["costs"]["missed_heartbeats"] == 0
    assert len(read_json(run.directory / "resources-00.json")["samples"]) >= 2
    assert read_json(run.models / f"{stage}.json") == {"sha256": completion["sha256"]}


def _assert_repair(run, code):
    failure_path = run.directory / "failure.json"
    assert failure_path.is_file(), "a stopped stage must publish the private failure receipt"
    assert run.board.closed and run.stopped.is_set()
    assert not (run.directory / "result.json").exists()
    assert not (run.models / f"{run.stage}.json").exists()
    failure = read_json(failure_path)
    state = run.board.states[-1]
    assert failure["passed"] is failure["training_eligible"] is False
    assert state["stage"] == "repair"
    assert all(lane["status"] == "stopped" for lane in state["pipeline"])
    assert not any(state["stage"] == "finished" for state in run.board.states)
    alert = state["alerts"][-1]
    assert (alert["severity"], alert["source"], alert["code"]) == ("fatal", "scheduler", code)
    assert alert["evidence"] == state["events"][-1]["evidence"] == digest(failure)
    assert state["events"][-1]["kind"] == "stop"
    assert _PRIVATE not in json.dumps(run.board.states)
    return failure


@pytest.mark.parametrize(
    ("error_type", "reason", "code"),
    [
        (InterruptedError, "interrupted", "interrupted"),
        (FloatingPointError, "nonfinite gradient", "nonfinite"),
        (ValueError, "invalid label", "bad_label"),
        (TimeoutError, "waiting for an actor", "timeout"),
    ],
)
def test_stage_failure_keeps_private_evidence_and_closes_dashboard(
    make_run, monkeypatch, error_type, reason, code
):
    run = make_run("screen")
    error = error_type(f"{reason}: {_PRIVATE}")

    def execute(current):
        assert not current.directory.exists()
        current.progress.alert("late", "producer", digest("late"), index=0)
        raise error

    monkeypatch.setattr(runner, "_execute", execute)
    with pytest.raises(error_type) as caught:
        run.execute()
    assert caught.value is error
    failure = _assert_repair(run, code)
    assert failure["reason"] == str(error)
    assert run.board.states[-1]["alerts"][0]["code"] == "late"


def test_preflight_dashboard_refusal_stops_before_stage_dispatch(make_run, monkeypatch):
    run = make_run("check")
    run.board.drop_next = True

    def execute(current):
        pytest.fail("stage dispatched without any accepted heartbeat")

    monkeypatch.setattr(runner, "_execute", execute)
    with pytest.raises(RuntimeError, match="dashboard preview"):
        run.execute()
    failure = _assert_repair(run, "preview")
    assert failure["account"] == {"attempts": {}, "pending": {}, "updates": []}
    assert failure["interactions"] == dict(
        settled_steps=0,
        unsettled_confirmed_steps=0,
        known_steps_lower_bound=0,
        pending_reserved_steps=0,
        unconfirmed_steps_upper_bound=0,
        pending={},
    )


def test_live_resource_stop_retains_the_pending_debit_and_original_error(make_run, monkeypatch):
    dispatched = threading.Event()
    run = make_run(
        "train",
        resource_overrides=lambda gpu: {"available": 7 * _GIB} if dispatched.is_set() else {},
    )
    task = next(iter(roster(run.plan, "train")))

    def execute(current):
        current.budget.begin(task)
        dispatched.set()
        assert current.stopped.wait(current.settings.queue_timeout)
        raise InterruptedError("actor stopped after supervisor cancellation")

    monkeypatch.setattr(runner, "_execute", execute)
    with pytest.raises(RuntimeError, match="available memory") as caught:
        run.execute()
    assert isinstance(caught.value.__cause__, InterruptedError)
    failure = _assert_repair(run, "resource")
    assert set(failure["account"]["pending"]) == {task}
    assert failure["account"]["updates"] == []
    assert failure["totals"]["segments"] == 1
    assert failure["interactions"] == dict(
        settled_steps=0,
        unsettled_confirmed_steps=0,
        known_steps_lower_bound=0,
        pending_reserved_steps=96,
        unconfirmed_steps_upper_bound=96,
        pending={
            task: dict(
                confirmed_steps=0,
                reserved_steps=96,
                unconfirmed_steps_upper_bound=96,
                evidence=None,
            )
        },
    )
    assert run.board.states[-1]["memory_free_gib"] == 7
    assert read_json(run.directory / "resources-00.json")["samples"][-1]["available"] == 7 * _GIB


def test_postflight_resource_stop_never_reports_success(make_run, monkeypatch):
    def postflight_sample(gpu):
        if not gpu and threading.current_thread() is threading.main_thread():
            return {"disk_bytes": run.settings.disk_gib * _GIB}
        return {}

    run = make_run("check", resource_overrides=postflight_sample)

    def execute(current):
        for step in (1, 1, 2, 2):
            current.debit(step)
        return {}

    monkeypatch.setattr(runner, "_execute", execute)
    with pytest.raises(RuntimeError, match="disk budget"):
        run.execute()
    failure = _assert_repair(run, "resource")
    assert failure["account"]["updates"] == [1, 1, 2, 2]
    assert run.board.states[-1]["disk_gib"] == run.settings.disk_gib
