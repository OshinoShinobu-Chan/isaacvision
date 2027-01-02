from dataclasses import replace
from multiprocessing import Pipe
from types import SimpleNamespace

import pytest

from isaacvision.pretrain.data.pool import Ticket
from isaacvision.pretrain.pipeline import session, workers


def _trial(key, partition):
    return SimpleNamespace(key=key, partition=partition)


def test_worker_constructs_only_the_registered_policy_source():
    trial = _trial("policy.source.case", "policy")
    trial.seed = 123
    run = SimpleNamespace(guard=lambda: None, stage="evaluate", plan={"policy": [trial]})
    messages = []
    actor = dict(
        worker={"index": 0}, ordinal=0, role="policy", port=SimpleNamespace(send=messages.append)
    )
    current = workers.request(run, actor, trial, actor={"step": 0}, generation=1)
    assert current["ordinal"] == 0 and actor["ordinal"] == 1
    (job,) = messages
    assert job["key"] == "policy.source.case.0"
    params = dict(tasks={job["key"]: trial}, writer=None, actors=object())
    assert session.check_job(job, params, 0)[0] is trial
    with pytest.raises(ValueError, match="unauthorized policy job"):
        session.check_job(dict(job, seed=456), params, 0)


@pytest.mark.parametrize(("generation", "step"), [(1, 3), (True, 2), (3, 6), (0, 0), (9, 18)])
def test_preview_port_rejects_a_snapshot_for_another_turn(generation, step):
    trials = [_trial(f"preview.{i}", "preview") for i in range(4)]
    params = dict(tasks={t.key: t for t in trials}, writer=None, actors=object())
    job = dict(key=trials[0].key, worker=0, generation=1, actor={"step": 2})
    assert session.check_job(job, params, 0)[0] is trials[0]
    with pytest.raises(ValueError):
        session.check_job(dict(job, generation=generation, actor={"step": step}), params, 0)


def test_job_role_partition_and_instance_reservation_are_isolated():
    ticket = Ticket(1, "train.source.case", 3, (0, 1), "a" * 32)
    params = {
        "tasks": {"train.source.case": _trial("train.source.case", "train")},
        "writer": object(),
        "actors": None,
    }
    trial, key, generation = session.check_job(
        {"key": ticket.key, "generation": 3, "worker": 1, "ticket": ticket}, params, 1
    )
    assert (trial, key, generation) == (params["tasks"][ticket.key], ticket.key, 3)

    for bad in (
        {"key": ticket.key, "generation": 3, "worker": 0, "ticket": ticket},
        {"key": ticket.key, "generation": 3, "worker": True, "ticket": ticket},
        {"key": ticket.key, "generation": 3, "worker": 1.0, "ticket": ticket},
        {"key": ticket.key, "generation": True, "worker": 1, "ticket": ticket},
        {
            "key": ticket.key,
            "generation": 4,
            "worker": 1,
            "ticket": ticket,
        },
        {"key": ticket.key, "generation": 3, "worker": 1},
        {"key": ticket.key, "generation": 3, "worker": 1, "ticket": replace(ticket, owner=2)},
        {"key": ticket.key, "generation": 3, "worker": 1, "ticket": replace(ticket, key="other")},
    ):
        with pytest.raises(ValueError):
            session.check_job(bad, params, 1)


def test_worker_requires_a_deserialized_pool_ticket_before_setup():
    key = "train.source.case"
    params = dict(tasks={key: _trial(key, "train")}, writer=object())
    ticket = Ticket(1, key, 3, (0, 1), "a" * 32)
    job = dict(key=key, generation=3, worker=1, ticket=ticket)
    receiver, sender = Pipe(duplex=False)
    with receiver, sender:
        sender.send(job)
        assert session.check_job(receiver.recv(), params, 1)[0] is params["tasks"][key]
        sender.send(dict(job, ticket=SimpleNamespace(owner=True, key=key, generation=3.0)))
        with pytest.raises(ValueError, match="unauthorized producer"):
            session.check_job(receiver.recv(), params, 1)


def test_policy_job_cannot_receive_teacher_ticket_or_foreign_task():
    params = {
        "tasks": {"policy.source.2": _trial("policy.source", "policy")},
        "writer": None,
        "actors": object(),
    }
    actor = {"step": 8}
    trial, key, generation = session.check_job(
        {"key": "policy.source.2", "generation": 4, "worker": 2, "actor": actor},
        params,
        2,
    )
    assert (trial.partition, key, generation) == ("policy", "policy.source.2", 4)
    for job in (
        {
            "key": "policy.source.1",
            "generation": 4,
            "worker": 2,
            "actor": actor,
        },
        {
            "key": "policy.source.2",
            "generation": 4,
            "worker": 2,
            "actor": actor,
            "ticket": object(),
        },
        {
            "key": "policy.source.2",
            "generation": 4,
            "worker": 2,
            "actor": actor,
            "teacher": "grid_fsm",
        },
    ):
        with pytest.raises((KeyError, ValueError)):
            session.check_job(job, params, 2)


def test_policy_dispatch_rejects_training_partitions_at_the_worker_port():
    trial = _trial("train.source.coin", "train")
    params = dict(tasks={trial.key: trial}, writer=None, actors=object())
    job = dict(key=trial.key, generation=1, worker=0, actor={"step": 0})
    with pytest.raises(ValueError, match="unauthorized policy job"):
        session.check_job(job, params, 0)


def test_evaluation_opens_only_two_policy_lanes(tmp_path, monkeypatch):
    run = SimpleNamespace(
        plan={"policy": [_trial("policy.source", "policy")]},
        stage="evaluate",
        directory=tmp_path,
        stopped=SimpleNamespace(set=lambda: None),
        config=SimpleNamespace(timeouts=SimpleNamespace(startup=10)),
        budget=SimpleNamespace(deadline=10**12),
    )
    instances = ["a" * 32, "b" * 32]

    def open_group(run, stack, count, tasks, writer, ready_by):
        assert count == 2 and writer is None
        assert set(tasks) == {"policy.source.0", "policy.source.1"}
        return [
            dict(
                worker=dict(index=i, instance=instance),
                role="policy",
                port=SimpleNamespace(send=lambda _: None),
            )
            for i, instance in enumerate(instances)
        ]

    monkeypatch.setattr(workers, "_group", open_group)
    monkeypatch.setattr(workers, "check_isolation", lambda rows: None)
    monkeypatch.setattr(workers, "collect", lambda *_: instances)
    with workers.team(run) as (teachers, actors):
        assert teachers == []
        assert [actor["worker"]["instance"] for actor in actors] == instances


def test_team_publishes_distinct_global_roles_and_cleans_up_on_error(monkeypatch, tmp_path):
    run = SimpleNamespace(
        plan=object(),
        stage="train",
        settings=SimpleNamespace(producers=2),
        directory=tmp_path,
        board=SimpleNamespace(bus=object()),
        stopped=SimpleNamespace(set=lambda: setattr(run, "was_stopped", True)),
        config=SimpleNamespace(timeouts=SimpleNamespace(startup=10)),
        budget=SimpleNamespace(deadline=10**12),
        models=SimpleNamespace(),
        was_stopped=False,
    )
    fake_workers = [
        {"index": 0, "instance": "0" * 32, "save_id": "a" * 64},
        {"index": 1, "instance": "1" * 32, "save_id": "b" * 64},
    ]
    monkeypatch.setattr(workers, "roster", lambda plan, stage: {})
    monkeypatch.setattr(
        workers,
        "_group",
        lambda run, stack, count, tasks, writer, ready_by: [
            dict(worker=row, port=SimpleNamespace(send=lambda _: None), role="teacher")
            for row in fake_workers
        ],
    )
    monkeypatch.setattr(workers, "collect", lambda *_: [w["instance"] for w in fake_workers])
    monkeypatch.setattr(workers, "check_isolation", lambda rows: None)
    published = []
    monkeypatch.setattr(workers, "publish", lambda path, payload: published.append(payload))

    with pytest.raises(RuntimeError, match="consumer failed"):
        with workers.team(run, pool=SimpleNamespace(writer=object())) as (teachers, actors):
            assert len(teachers) == 2 and actors == []
            rows = published[0]["workers"]
            assert [row["index"] for row in rows] == [0, 1]
            assert [row["local"] for row in rows] == [0, 1]
            assert all(row["role"] == "teacher" for row in rows)
            raise RuntimeError("consumer failed")
    assert run.was_stopped


def test_team_rejects_colliding_short_instance_ids(monkeypatch, tmp_path):
    run = SimpleNamespace(
        plan=object(),
        stage="train",
        settings=SimpleNamespace(producers=2),
        directory=tmp_path,
        board=SimpleNamespace(bus=object()),
        stopped=SimpleNamespace(set=lambda: None),
        budget=SimpleNamespace(deadline=100),
        config=SimpleNamespace(timeouts=SimpleNamespace(startup=10)),
        models=SimpleNamespace(),
    )
    collision = [
        {"index": 0, "instance": "deadbeef" + "0" * 24},
        {"index": 1, "instance": "deadbeef" + "1" * 24},
    ]
    monkeypatch.setattr(workers, "roster", lambda *args: {})
    monkeypatch.setattr(
        workers,
        "_group",
        lambda *args: [{"worker": row, "port": object(), "role": "teacher"} for row in collision],
    )
    monkeypatch.setattr(workers, "check_isolation", lambda rows: None)
    with pytest.raises(ValueError, match="short dashboard"):
        with workers.team(run, pool=SimpleNamespace(writer=object())):
            pytest.fail("ambiguous workers must not become active")


def test_policy_boot_error_cancels_teachers_before_group_cleanup(monkeypatch, tmp_path):
    events = []
    run = SimpleNamespace(
        plan=object(),
        stage="resume",
        settings=SimpleNamespace(producers=2),
        config=SimpleNamespace(timeouts=SimpleNamespace(startup=10)),
        budget=SimpleNamespace(deadline=10**12),
        directory=tmp_path,
        stopped=SimpleNamespace(set=lambda: events.append("stop")),
    )

    def group(run, stack, count, tasks, writer, ready_by):
        if writer is None:
            raise RuntimeError("policy startup failed")
        stack.callback(events.append, "closed")
        return []

    monkeypatch.setattr(workers, "_group", group)
    monkeypatch.setattr(workers, "roster", lambda *_: {"preview": _trial("id", "preview")})
    with pytest.raises(RuntimeError, match="policy startup failed"):
        with workers.team(run, pool=SimpleNamespace(writer=object())):
            pytest.fail("pipeline started with partial team")
    assert events == ["stop", "closed"]
    assert not (tmp_path / "workers.json").exists()


@pytest.mark.parametrize("allow", [True, False])
def test_all_roles_share_one_startup_deadline_and_acknowledge_before_use(
    monkeypatch, tmp_path, allow
):
    now, events = 0, []
    run = SimpleNamespace(
        plan=object(),
        stage="resume",
        settings=SimpleNamespace(producers=2),
        config=SimpleNamespace(timeouts=SimpleNamespace(startup=150)),
        budget=SimpleNamespace(deadline=200),
        directory=tmp_path,
        stopped=SimpleNamespace(set=lambda: events.append("cancelled")),
    )
    ids = ["00000000", "11111111", "22222222"]

    def group(run, stack, count, tasks, writer, ready_by):
        nonlocal now
        assert ready_by == 150
        now += 15 if writer else 125
        events.append(("ready", count))
        rows = []
        for i, name in enumerate(ids[:2] if writer else ids[2:]):
            row = dict(index=i, instance=name, save_id=name, port=name, display=name, prefix=name)
            port = SimpleNamespace(send=events.append)
            rows.append(dict(port=port, worker=row, role="teacher" if writer else "policy"))
        return rows

    def acknowledge(ports, tag, until):
        assert len(ports) == 3 and tag == "admitted" and until == 150
        assert events == [("ready", 2), ("ready", 1), *(("begin", name) for name in ids)]
        return ids if allow else ids[::-1]

    monkeypatch.setattr(workers, "monotonic", lambda: now)
    monkeypatch.setattr(workers, "_group", group)
    monkeypatch.setattr(workers, "collect", acknowledge)
    monkeypatch.setattr(workers, "roster", lambda *_: {"preview": _trial("id", "preview")})
    group_context = workers.team(run, pool=SimpleNamespace(writer=object()))
    if allow:
        with group_context as (teachers, actors):
            assert len(teachers) == 2 and len(actors) == 1
            assert (tmp_path / "workers.json").is_file()
    else:
        with pytest.raises(ValueError, match="admission"):
            with group_context:
                pytest.fail("workers not bound to their own channels")
        assert events[-1] == "cancelled"
        assert not (tmp_path / "workers.json").exists()
