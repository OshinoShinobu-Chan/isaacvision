from pathlib import Path
from types import SimpleNamespace

import pytest

from isaacvision.pretrain.pipeline import session
from isaacvision.pretrain.runtime import processes as channels
from isaacvision.pretrain.scenario import live


@pytest.mark.parametrize("release_at", [129, 150, 151])
def test_teacher_queue_timeout_only_starts_after_preview_is_ready(monkeypatch, release_at):
    now = 10
    waits = []
    sent = []
    messages = [("begin", "my-instance"), None]

    def poll(timeout):
        nonlocal now
        waits.append(timeout)
        if len(messages) == 2:
            now = release_at
            return release_at <= 10 + timeout
        return True

    monkeypatch.setattr(session, "monotonic", lambda: now)
    monkeypatch.setattr(channels, "monotonic", lambda: now)
    port = SimpleNamespace(send=sent.append, poll=poll, recv=lambda: messages.pop(0))
    params = dict(writer=object(), deadline=300, ready_by=150)
    config = SimpleNamespace(pretrain=SimpleNamespace(queue_timeout=100))
    env = SimpleNamespace(instance="my-instance")
    if release_at >= 150:
        with pytest.raises(TimeoutError, match="begin"):
            session.work(config, None, 1, env, port, params)
        assert sent == [("initialized", 1)]
    else:
        session.work(config, None, 1, env, port, params)
        assert sent == [("initialized", 1), ("admitted", "my-instance")]
        assert waits == [140, 100]


def test_team_startup_cannot_release_another_instance(monkeypatch):
    monkeypatch.setattr(channels, "monotonic", lambda: 0)
    monkeypatch.setattr(session, "monotonic", lambda: 0)
    sent = []
    port = SimpleNamespace(
        send=sent.append, poll=lambda _: True, recv=lambda: ("begin", "other-instance")
    )
    config = SimpleNamespace(pretrain=SimpleNamespace(queue_timeout=1))
    params = dict(writer=object(), deadline=300, ready_by=150)
    with pytest.raises(ValueError, match="instance"):
        session.work(config, None, 1, SimpleNamespace(instance="my-instance"), port, params)
    assert sent == [("initialized", 1)]


def test_authorize_matches_every_opening_before_release(monkeypatch):
    trials = [
        SimpleNamespace(
            key=f"train.source.case{index}",
            source="same-source",
            scenario="pickup",
            manifest=lambda index=index: {"case": index},
            binding=lambda recipe: (None, SimpleNamespace(actions=("move",))),
        )
        for index in range(2)
    ]
    requests = [
        {
            "key": trial.key,
            "trial": trial,
            "worker": {"instance": f"{index:032x}", "save_id": f"{index:064x}"},
            "ordinal": 0,
            "port": object(),
        }
        for index, trial in enumerate(trials)
    ]
    starts = ["a" * 64, "b" * 64]
    run = SimpleNamespace(
        budget=SimpleNamespace(deadline=10**12),
        settings=SimpleNamespace(queue_timeout=1),
        directory=Path("/tmp"),
        config=object(),
        recipe=object(),
        guard=lambda: None,
    )
    monkeypatch.setattr(session, "collect", lambda ports, kind, until: starts)
    monkeypatch.setattr(
        session,
        "read_json",
        lambda path, expected: {
            "trial": trials[starts.index(expected)].manifest(),
            "records": [{"opening": starts.index(expected)}],
            "allowed": session.permissions(("move",)),
        },
    )
    verified = []

    def verify(config, trial, *args):
        verified.append(trial)
        return {"canonical": 1}

    monkeypatch.setattr(session, "verify_opening", verify)
    seen = []
    compare = live.differences

    def differences(left, right):
        seen.append((left, right))
        return compare(left, right)

    monkeypatch.setattr(live, "differences", differences)

    session.authorize(run, requests, references := {})

    assert verified == trials
    assert len(seen) == 1
    assert seen[0][0] is requests[0]["summary"]
    assert seen[0][1] is requests[1]["summary"]
    assert all(request["summary"] == {"canonical": 1} for request in requests)
    assert all(request["opening"] == starts[index] for index, request in enumerate(requests))
    assert all(request["first"] == {"opening": index} for index, request in enumerate(requests))
    assert references == {"same-source": {"canonical": 1}}


def test_authorize_rejects_substituted_trial_before_any_action(monkeypatch):
    trial = SimpleNamespace(
        key="train.source.case",
        source="source",
        scenario="pickup",
        manifest=lambda: {"registered": True},
    )
    request = {
        "key": trial.key,
        "trial": trial,
        "worker": {"instance": "1" * 32, "save_id": "2" * 64},
        "ordinal": 0,
        "port": object(),
    }
    run = SimpleNamespace(
        budget=SimpleNamespace(deadline=10**12),
        settings=SimpleNamespace(queue_timeout=1),
        directory=Path("/tmp"),
        config=object(),
        recipe=object(),
    )
    monkeypatch.setattr(session, "collect", lambda *args: ["a" * 64])
    monkeypatch.setattr(
        session,
        "read_json",
        lambda *args, **kwargs: {
            "trial": {"registered": False},
            "records": [],
            "allowed": (),
        },
    )
    with pytest.raises(ValueError, match="different opening"):
        session.authorize(run, [request], {})
    assert "opening" not in request


def test_release_debits_once_and_binds_the_approved_opening():
    sent = []
    calls = []
    request = {
        "key": "train.source.case",
        "opening": "c" * 64,
        "port": SimpleNamespace(send=lambda message: sent.append(message)),
    }
    run = SimpleNamespace(
        budget=SimpleNamespace(begin=lambda key: calls.append(key) or 314),
        guard=lambda: None,
    )

    session.release(run, request, teacher="teacher-a")

    assert calls == [request["key"]]
    assert sent == [{"key": request["key"], "opening": "c" * 64, "teacher": "teacher-a"}]
    assert request["granted_ns"] == 314


def test_received_checks_worker_source_identity_and_release_clock(monkeypatch):
    key = "train.source.case"
    opening = "d" * 64
    prefix = {
        "trial": {"registered": True},
        "records": [{"step": 0, "checked_ns": 3}],
        "allowed": (0,),
    }
    trace = {
        "trial": prefix["trial"],
        "records": prefix["records"],
        "allowed": prefix["allowed"],
        "goal_ready_ns": 6,
        "summary": {"same": True},
        "score": {"success": True},
        "decisions": [],
    }
    ledger = {
        "key": key,
        "worker": 0,
        "opening": opening,
        "trace": "e" * 64,
        "times": {
            "begin_ns": 1,
            "prepare_ns": 2,
            "prepared_ns": 3,
            "released_ns": 5,
            "completed_ns": 7,
            "stored_ns": 8,
        },
        "counts": {"preview": {"generation": 9}},
    }
    request = {
        "key": key,
        "trial": SimpleNamespace(key=key, setup=()),
        "worker": {"index": 0},
        "opening": opening,
        "granted_ns": 4,
        "summary": {"same": True},
        "generation": 9,
    }
    run = SimpleNamespace(directory=Path("/tmp"), guard=lambda: None)
    monkeypatch.setattr(
        session,
        "read_json",
        lambda path, expected: ledger if path.name.endswith("worker.json") else trace,
    )
    monkeypatch.setattr(
        session, "digest", lambda value: opening if value == prefix else "different"
    )
    monkeypatch.setattr(session, "match", lambda left, right: None)
    monkeypatch.setattr(session, "verify_preview", lambda *args: None)
    monkeypatch.setattr(session, "monotonic_ns", lambda: 9)

    assert session.received(run, request, "f" * 64) == (ledger, trace)

    trace["records"] = [*prefix["records"], {"checked_ns": 8}]
    trace["decisions"] = [{}]
    with pytest.raises(ValueError, match="unordered rollout"):
        session.received(run, request, "f" * 64)
    trace["records"][-1]["checked_ns"] = 7
    assert session.received(run, request, "f" * 64) == (ledger, trace)
    for terminated, field in ((True, "at_ns"), (False, "ready_ns")):
        trace["boundary"] = {"info": {"terminated": terminated, field: 8}}
        with pytest.raises(ValueError, match="unordered rollout"):
            session.received(run, request, "f" * 64)
    trace["boundary"] = None
    prefix["records"][0]["checked_ns"] = 4
    with pytest.raises(ValueError, match="unordered rollout"):
        session.received(run, request, "f" * 64)
    prefix["records"][0]["checked_ns"] = 3

    ledger["times"]["released_ns"] = 2
    with pytest.raises(ValueError, match="unordered rollout"):
        session.received(run, request, "f" * 64)


def test_failed_preview_retirement_preserves_the_scored_attempt(monkeypatch, tmp_path):
    trial = SimpleNamespace(
        binding=lambda recipe: (None, SimpleNamespace(public_goal={"empty": True})),
        manifest=lambda: {"case": "solo_coin"},
    )
    opening = SimpleNamespace(records=[{}], allowed=(0,))
    trace = {"score": {"success": True}, "decisions": [{"suggested": 0}]}
    key = "debug.source.solo_coin"
    stop = SimpleNamespace(is_set=lambda: False)
    params = {
        "writer": object(),
        "deadline": 10**12,
        "stop": stop,
        "directory": tmp_path,
        "bus": None,
    }
    sent = []
    endpoint = SimpleNamespace(
        send=sent.append,
        poll=lambda *args: True,
        recv=lambda: {"opening": sent[0][1], "key": key, "teacher": "grid_fsm"},
    )
    config = SimpleNamespace(pretrain=SimpleNamespace(queue_timeout=1, preview_fps=6))

    def offline(*args):
        raise TimeoutError("lost preview")

    monkeypatch.setattr(session, "check_job", lambda *args: (trial, key, 3))
    monkeypatch.setattr(session, "prepare", lambda *args, **kwargs: opening)
    monkeypatch.setattr(session, "Preview", lambda *args: SimpleNamespace(finish=offline))
    monkeypatch.setattr(
        "isaacvision.pretrain.data.demonstration.record_demonstration",
        lambda *args, **kwargs: (trace, {}),
    )
    with pytest.raises(TimeoutError, match="lost preview"):
        session._perform(config, None, 0, None, endpoint, {"ticket": None}, params, None, None, [])
    assert session.read_json(tmp_path / f"{key}.json") == trace
    assert not (tmp_path / f"{key}.worker.json").exists()


@pytest.mark.parametrize(
    "field,value",
    [("snapshot", 11), ("present", 10), ("ready_ns", 100), ("action", 4), ("received", 4)],
)
def test_preview_publication_must_match_actor_version_and_source(field, value):
    trial = SimpleNamespace(setup=(), scenario="pickup")
    public = {"run": 2, "present": 11, "ready_ns": 101}
    row = {
        "public": public,
        "info": {"received": 6},
        "rgb": "rgb-digest",
    }
    trace = {
        "records": [row],
        "goal": {"empty": True},
        "decisions": [],
        "score": {"success": True},
    }
    request = {
        "trial": trial,
        "actor": {"step": 12},
        "worker": {"instance": "12345678" + "0" * 24},
        "generation": 4,
    }
    meta = {
        "instance": "12345678",
        "generation": 4,
        "segment": 2,
        "present": 11,
        "step": 0,
        "ready_ns": 101,
        "scene": "pickup",
        "goal": "empty",
        "action": None,
        "received": None,
        "snapshot": 12,
        "status": "opening",
    }
    preview = {
        "generation": 4,
        "index": 2,
        "status": "success",
        "draws": [{"meta": meta, "rgb": "rgb-digest"}],
        "skipped": 0,
        "rejected": 0,
    }
    run = SimpleNamespace(settings=SimpleNamespace(producers=2))
    session.verify_preview(run, request, preview, trace)

    preview["draws"][0]["meta"][field] = value
    with pytest.raises(ValueError, match="does not match"):
        session.verify_preview(run, request, preview, trace)


@pytest.mark.parametrize("counts", [(0, 1), (1, 0)])
def test_preview_rejects_when_no_draw_was_published(counts):
    trial = SimpleNamespace(setup=(), scenario="pickup")
    run = SimpleNamespace(settings=SimpleNamespace(producers=2))
    request = {
        "trial": trial,
        "actor": {"step": 12},
        "worker": {"instance": "12345678" + "0" * 24},
        "generation": 4,
    }
    preview = {
        "generation": 4,
        "index": 2,
        "status": "success",
        "draws": [],
        "skipped": counts[0],
        "rejected": counts[1],
    }
    trace = {"records": [{}], "goal": {"empty": True}, "decisions": [], "score": {"success": True}}

    with pytest.raises(ValueError):
        session.verify_preview(run, request, preview, trace)


@pytest.mark.parametrize("field", ["skipped", "rejected"])
@pytest.mark.parametrize("value", [-1, True, 1.5])
def test_preview_rejects_invalid_sampling_counts(field, value):
    trial = SimpleNamespace(setup=(), scenario="pickup")
    run = SimpleNamespace(settings=SimpleNamespace(producers=2))
    request = {
        "trial": trial,
        "actor": {"step": 12},
        "worker": {"instance": "12345678" + "0" * 24},
        "generation": 4,
    }
    preview = {
        "generation": 4,
        "index": 2,
        "status": "success",
        "draws": [],
        "skipped": 0,
        "rejected": 0,
    }
    preview[field] = value
    trace = {"records": [{}], "goal": {"empty": True}, "decisions": [], "score": {"success": True}}

    with pytest.raises(ValueError):
        session.verify_preview(run, request, preview, trace)


def test_only_immediate_policy_boundary_can_leave_just_one_stale_opening():
    run = SimpleNamespace(settings=SimpleNamespace(producers=2))
    request = dict(
        trial=SimpleNamespace(setup=(), scenario="pickup", partition="policy"),
        actor={"step": 12},
        worker={"index": 1},
        generation=2,
    )
    trace = dict(
        records=[{}],
        decisions=[],
        boundary={"info": {"terminated": True}},
        score={"success": False},
    )
    preview = dict(generation=2, index=2, status="failure", draws=[], skipped=0, rejected=1)
    session.verify_preview(run, request, preview, trace)
    for data, record in (
        (preview, dict(trace, boundary=None)),
        (dict(preview, skipped=1, rejected=0), trace),
        (dict(preview, rejected=2), dict(trace, records=[{}, {}], decisions=[{}])),
    ):
        with pytest.raises(ValueError, match="sampling"):
            session.verify_preview(run, request, data, record)
    request["trial"].partition = "preview"
    with pytest.raises(ValueError, match="sampling"):
        session.verify_preview(run, request, preview, trace)
