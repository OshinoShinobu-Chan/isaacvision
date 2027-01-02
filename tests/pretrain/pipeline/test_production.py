"""Offline behavior tests for bounded production cohorts."""

import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest

from isaacvision.config import DEFAULT_CONFIG, load_config
from isaacvision.pretrain.data.windows import rounds
from isaacvision.pretrain.pipeline import production
from isaacvision.pretrain.scenario.recipe import load_recipe
from isaacvision.pretrain.scenario.schedule import schedule


class _FakePool:
    """Record reservations and expose deterministic capacity failures."""

    def __init__(self, capacity=100_000, fail_at=None):
        self.capacity = capacity
        self.fail_at = fail_at
        self.reservations = []
        self.retired = []

    def reserve(self, owner, key, frames):
        ordinal = len(self.reservations)
        self.reservations.append((owner, key, frames))
        if ordinal == self.fail_at:
            return None
        return SimpleNamespace(
            owner=owner, key=key, generation=ordinal + 1, slots=tuple(range(frames))
        )

    def stats(self):
        return {"capacity": self.capacity, "reserved": len(self.reservations)}

    def retire(self, ticket):
        self.retired.append(ticket)


@pytest.fixture
def production_case(tmp_path):
    config = load_config(DEFAULT_CONFIG)
    settings = replace(config.pretrain, output_dir=tmp_path, model_dir=tmp_path, producers=2)
    config = replace(config, pretrain=settings)
    recipe = load_recipe(settings.recipe)
    plan = schedule(recipe, settings)
    return config, recipe, plan


def _run(config, recipe, plan, producers):
    settings = replace(config.pretrain, producers=producers)
    events = []
    progress = SimpleNamespace(
        alert=lambda *args, **kwargs: events.append(("alert", args, kwargs)),
        event=lambda *args: events.append(("event", args)),
        activity=lambda *args, **kwargs: events.append(("activity", args, kwargs)),
        wait=lambda value: events.append(("wait", value)),
    )
    return SimpleNamespace(
        plan=plan,
        stage="train",
        settings=settings,
        recipe=recipe,
        progress=progress,
        stopped=threading.Event(),
        guard=lambda: None,
        events=events,
    )


def _teachers(count):
    return [{"worker": {"index": i}} for i in range(count)]


@pytest.mark.parametrize("producers", (2, 3, 4))
def test_entire_four_trial_cohort_is_reserved_before_any_dispatch(
    production_case, producers, monkeypatch
):
    config, recipe, plan = production_case
    run = _run(config, recipe, plan, producers)
    trials = rounds(plan)[0]
    pool = _FakePool()
    events = []
    original_reserve = pool.reserve

    def reserve(*args):
        events.append("reserve")
        return original_reserve(*args)

    pool.reserve = reserve
    monkeypatch.setattr(
        production,
        "request",
        lambda *a, **kw: (
            events.append("dispatch")
            or {"trial": a[2], "key": a[2].key, "worker": a[1]["worker"], "granted_ns": 1}
        ),
    )
    monkeypatch.setattr(production, "authorize", lambda *a: None)
    monkeypatch.setattr(production, "choose", lambda *a: {"teacher": "fake"})
    monkeypatch.setattr(production, "release", lambda *a, **kw: None)

    waves = production._waves(run, pool, _teachers(producers), trials)
    turns, _ = production._start(run, {}, {}, waves[0])
    assert events[:4] == ["reserve"] * 4
    assert events[4] == "dispatch"
    assert [len(wave) for wave in waves] == (
        [2, 2] if producers == 2 else [3, 1] if producers == 3 else [4]
    )
    assert len(pool.reservations) == 4
    assert len(turns) == min(producers, 4)


def test_reservation_failure_stops_before_first_worker_request(production_case, monkeypatch):
    config, recipe, plan = production_case
    run = _run(config, recipe, plan, 2)
    trials = rounds(plan)[0]
    pool = _FakePool(fail_at=3)
    dispatched = []
    monkeypatch.setattr(production, "request", lambda *a, **k: dispatched.append(a))
    with pytest.raises(RuntimeError, match="complete production cohort"):
        production.produce(run, pool, {}, _teachers(2), {}, trials)
    assert len(pool.reservations) == 4
    assert dispatched == []
    assert run.events[0][0] == "alert"
    assert run.events[0][1][:2] == ("starved", "pool")


def test_preview_and_teachers_are_authorized_together_before_release(production_case, monkeypatch):
    config, recipe, plan = production_case
    run = _run(config, recipe, plan, 2)
    trials = rounds(plan)[0]
    preview = plan["preview"][0]
    pool = _FakePool()
    calls = []

    def request(_run, client, trial, **kwargs):
        calls.append((trial, kwargs))
        return {
            "key": trial.key,
            "trial": trial,
            "worker": client["worker"],
            "granted_ns": 1,
            **kwargs,
        }

    monkeypatch.setattr(production, "request", request)
    monkeypatch.setattr(
        production, "authorize", lambda _run, turns, _refs: calls.append(("authorized", len(turns)))
    )
    monkeypatch.setattr(production, "choose", lambda *_: {"teacher": "fake"})
    monkeypatch.setattr(
        production,
        "release",
        lambda _run, item, **kw: calls.append(("release", item.get("generation"))),
    )
    waves = production._waves(run, pool, _teachers(2), trials)
    actor = {"step": 2}
    turns, model = production._start(
        run, {}, {}, waves[0], ({"worker": {"index": 0}}, preview, actor, 1)
    )
    assert model["trial"] is preview and model["generation"] == 1
    assert model["actor"] is actor
    assert calls[len(turns) + 1 :] == [
        ("authorized", len(turns) + 1),
        ("release", 1),
        *(("release", None) for _ in turns),
    ]


def test_predecessor_training_overlaps_next_wave_generation(production_case, monkeypatch):
    config, recipe, plan = production_case
    run = _run(config, recipe, plan, 2)
    trials = rounds(plan)[0]
    pool = _FakePool()
    next_wave_requested = threading.Event()
    monkeypatch.setattr(
        production,
        "request",
        lambda _r, client, trial, **kw: (
            (next_wave_requested.set() if trial is trials[3] else None)
            or {"key": trial.key, "trial": trial, "worker": client["worker"], "granted_ns": 1}
        ),
    )
    monkeypatch.setattr(production, "authorize", lambda *_: None)
    monkeypatch.setattr(production, "choose", lambda *_: {"teacher": "fake"})
    monkeypatch.setattr(production, "release", lambda *_a, **_k: None)
    monkeypatch.setattr(
        production, "results", lambda _r, turns: [f"receipt:{turn['key']}" for turn in turns]
    )
    monkeypatch.setattr(
        production,
        "accept",
        lambda _r, _p, item, _c: (
            SimpleNamespace(ticket=SimpleNamespace(key=item["key"])),
            {"goal": item["key"]},
            {"ok": True},
        ),
    )
    waves = production._waves(run, pool, _teachers(2), trials)
    first, _ = production._start(run, {}, {}, waves[0])

    def finish():
        return production._finish(run, pool, {}, {}, waves, first, None)

    def train():
        assert next_wave_requested.wait(2), "supply did not start the following wave"

    with_thread = production._concurrently(run, finish, train)
    cohort = with_thread[0][0]
    assert set(cohort.episodes) == set(cohort.details) == {trial.key for trial in trials}
    assert cohort.samples == {trial.key: {"goal": trial.key} for trial in trials}
    assert next_wave_requested.is_set()
    assert not run.stopped.is_set()


def test_both_failure_directions_cancel_and_executor_releases_resources(production_case):
    config, recipe, plan = production_case
    run = _run(config, recipe, plan, 2)
    entered = threading.Event()
    release_supply = threading.Event()

    def failed_supply():
        entered.set()
        assert release_supply.wait(2)
        raise ValueError("review failed")

    def healthy_train():
        assert entered.wait(2)
        release_supply.set()

    with pytest.raises(ValueError, match="review failed"):
        production._concurrently(run, failed_supply, healthy_train)
    assert run.stopped.is_set()

    run.stopped.clear()
    entered.clear()
    release_supply.clear()

    def healthy_supply():
        entered.set()
        assert entered.wait(2)
        assert release_supply.wait(2)
        return "reviewed"

    def failed_train():
        assert entered.wait(2)
        release_supply.set()
        raise RuntimeError("training failed")

    with pytest.raises(RuntimeError, match="training failed"):
        production._concurrently(run, healthy_supply, failed_train)
    assert run.stopped.is_set()
