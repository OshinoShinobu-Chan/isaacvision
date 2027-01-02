from contextlib import contextmanager
from multiprocessing import Pipe
from time import monotonic
from types import SimpleNamespace

import pytest

from isaacvision.config import DEFAULT_CONFIG, load_config
from isaacvision.pretrain.runtime import processes
from isaacvision.pretrain.runtime.processes import check_roster, collect, receive
from isaacvision.pretrain.scenario.recipe import load_recipe


def test_wait_for_each_and_keep_instance_order():
    a, b = Pipe()
    c, d = Pipe()
    with a, b, c, d:
        d.send(("done", 2))
        b.send(("done", 1))
        assert collect([a, c], "done", monotonic() + 2) == [1, 2]
        with pytest.raises(TimeoutError):
            receive(a, "orphan", monotonic())
        d.send(("error", "isolated failure"))
        with pytest.raises(RuntimeError, match="isolated failure"):
            collect([a, c], "done", monotonic() + 2)
        b.send(("foreign", 1))
        with pytest.raises(RuntimeError, match="foreign"):
            receive(a, "done", monotonic() + 2)
        b.close()
        with pytest.raises(RuntimeError, match="closed"):
            receive(a, "done", monotonic() + 2)


def test_result_already_received_is_remembered_when_peer_fails():
    left, left_worker = Pipe(duplex=False)
    right, right_worker = Pipe(duplex=False)
    reported = []

    def record(index):
        reported.append(index)
        left_worker.send(("error", "peer failed"))

    with left, left_worker, right, right_worker:
        right_worker.send(("result", "unverified"))
        with pytest.raises(RuntimeError, match="peer failed"):
            collect([left, right], "result", monotonic() + 2, on_receive=record)
    assert reported == [1]


def test_a_late_result_is_unverified_but_a_worker_error_is_not_a_result():
    reader, writer = Pipe(duplex=False)
    reported = []
    with reader, writer:
        writer.send(("error", "aborted"))
        with pytest.raises(RuntimeError, match="aborted"):
            collect([reader], "result", monotonic() + 2, on_receive=reported.append)
        assert not reported
        writer.send(("result", "unverified"))
        with pytest.raises(TimeoutError, match="late"):
            collect([reader], "result", monotonic(), on_receive=reported.append)
        assert reported == [0]


def test_worker_identity_must_be_unique():
    first = dict(instance="a", display=":1", save_id="one", prefix="first", port=1, index=0)
    other = dict(instance="b", display=":2", save_id="two", prefix="second", port=2, index=1)
    check_roster([first, other], 2)
    for k, v in first.items():
        with pytest.raises(ValueError, match=k):
            check_roster([first, dict(other, **{k: v})], 2)


@pytest.mark.parametrize("message", [None, ("done",), ["done", 1], (3, 1), ("error", 2)])
def test_rejects_malformed_ipc_envelopes_and_errors(message):
    parent, child = Pipe()
    with parent, child:
        child.send(message)
        with pytest.raises(RuntimeError, match="malformed worker"):
            receive(parent, "done", monotonic() + 2)


def test_buffered_success_must_still_arrive_before_the_deadline():
    parent, child = Pipe()
    with parent, child:
        child.send(("initialized", 0))
        with pytest.raises(TimeoutError):
            receive(parent, "initialized", monotonic())


@pytest.fixture
def startup(monkeypatch):
    # Simulate the parent's channel events without booting a game or waiting on a timer.
    events = []
    state = SimpleNamespace(
        now=100.0,
        fail=None,
        lost=False,
        duplicate=False,
        swapped=False,
        bad_close=False,
        identity_overrides={},
        replies=[],
        events=events,
        children=[],
    )
    config = SimpleNamespace(
        paths=load_config(DEFAULT_CONFIG).paths,
        pretrain=SimpleNamespace(producers=2, recipe="test", queue_timeout=2),
        timeouts=SimpleNamespace(startup=10, stop=1, wineserver=1, step=1),
    )

    def pipe():
        index = len(state.children)
        messages = []

        def send(command):
            events.append(("command", index, command))
            if command is None:
                messages.append(("closed", False if state.bad_close else index))
            elif command == ("activate", index):
                messages.append(("activated", index + int(state.swapped)))

        def recv():
            tag, value = messages.pop(0)
            events.append((tag, index))
            return tag, value

        def poll(timeout):
            state.replies.append(timeout)
            return bool(messages)

        class _Port:
            pass

        parent = _Port()
        parent.send, parent.recv, parent.poll = send, recv, poll
        parent.close = lambda: events.append(("close", index))
        parent.messages = messages
        child = SimpleNamespace(messages=messages, close=lambda: None)
        state.children.append(child)
        return parent, child

    def process(*, target, args, name):
        index, child = args[1:3]
        child.run = lambda: target(*args)

        def start():
            events.append(("spawn", index))
            state.now += 1.0
            if state.lost and index == 1:
                state.children[0].messages.append(("error", "disconnected during startup"))
            if state.fail == index:
                child.messages.append(("error", "Wine exited during initialization (1)"))
                return
            item = dict(
                index=index,
                instance=str(index),
                prefix=f"prefix-{index}",
                port=100 + index,
                display=f":{index}",
                save_id="replica" if state.duplicate else f"replica-{index}",
            )
            item.update(state.identity_overrides)
            child.messages.append(("ready", item))

        return SimpleNamespace(
            start=start,
            join=lambda timeout: events.append(("join", index)),
            is_alive=lambda: False,
            close=lambda: events.append(("reap", index)),
            exitcode=0,
        )

    context = SimpleNamespace(Pipe=pipe, Process=process)
    monkeypatch.setattr(processes.mp, "get_context", lambda method: context)
    monkeypatch.setattr(processes, "monotonic", lambda: state.now)
    monkeypatch.setattr(processes, "wait", lambda ports, timeout: [p for p in ports if p.messages])
    state.config = config
    state.group = lambda deadline=120, count=3, recipe_digest="test", **kwargs: (
        processes.game_workers(
            config,
            count,
            lambda *_: events.append(("handler",)),
            recipe_digest=recipe_digest,
            deadline=deadline,
            **kwargs,
        )
    )
    return state


def test_cold_starts_share_one_deadline_and_all_workers_wait_for_release(startup):
    with startup.group() as (_, ready):
        assert [item["index"] for item in ready] == [0, 1, 2]
        assert startup.events[:6] == [(tag, i) for i in range(3) for tag in ("spawn", "ready")]
        assert startup.events[6:9] == [("command", i, ("activate", i)) for i in range(3)]
        assert sorted(startup.events[9:]) == [("activated", i) for i in range(3)]
        assert startup.replies == [9, 8, 7, 7, 7, 7]
    assert [e[1] for e in startup.events if e[0] == "reap"] == [0, 1, 2]


def test_process_budget_is_enforced_before_startup(startup):
    with pytest.raises(ValueError, match="process limit"):
        with startup.group(count=4):
            pytest.fail("worker group exceeded its process budget")
    assert not startup.children


@pytest.mark.parametrize("failed", [0, 1, 2])
def test_failed_boot_never_releases_peers_or_starts_more_clients(startup, failed):
    startup.fail = failed
    with pytest.raises(RuntimeError, match="Wine exited during initialization"):
        with startup.group():
            pytest.fail("an incomplete team received tasks")
    for event in ("spawn", "close", "reap"):
        assert [e[1] for e in startup.events if e[0] == event] == list(range(failed + 1))
    assert not any(e[0] == "command" for e in startup.events)


def test_duplicate_identity_stops_startup_before_the_next_spawn(startup):
    startup.duplicate = True
    with pytest.raises(ValueError, match="save_id"):
        with startup.group():
            pytest.fail("duplicate save copy")
    assert ("spawn", 2) not in startup.events
    assert not any(e[0] == "command" for e in startup.events)


@pytest.mark.parametrize(
    ("key", "value"), [("index", False), ("port", 65536), ("display", ""), ("save_id", [])]
)
def test_malformed_ready_identity_cancels_before_activation(startup, key, value):
    startup.identity_overrides[key] = value
    with pytest.raises(ValueError, match=key):
        with startup.group():
            pytest.fail("malformed readiness was accepted")
    assert ("spawn", 1) not in startup.events
    assert not any(e[0] == "command" for e in startup.events)
    assert ("reap", 0) in startup.events


def test_an_earlier_worker_failing_during_boot_aborts_the_group(startup):
    startup.lost = True
    with pytest.raises(RuntimeError, match="disconnected during startup"):
        with startup.group():
            pytest.fail("lost peer was ignored")
    assert ("spawn", 2) not in startup.events
    assert not any(e[0] == "command" for e in startup.events)


def test_swapped_activation_receipt_refuses_all_jobs(startup):
    startup.swapped = True
    with pytest.raises(ValueError, match="activation"):
        with startup.group():
            pytest.fail("foreign activation accepted")


def test_foreign_shutdown_confirmation_is_not_accepted(startup):
    startup.bad_close = True
    with pytest.raises(ValueError, match="shutdown identity"):
        with startup.group():
            pass
    assert [e[1] for e in startup.events if e[0] == "reap"] == [0, 1, 2]


@pytest.mark.parametrize("deadline, launched", [(100, 0), (102, 2), (103, 3)])
def test_expired_boot_never_dispatches_even_if_ready_is_buffered(startup, deadline, launched):
    with pytest.raises(TimeoutError):
        with startup.group(deadline):
            pytest.fail("late worker admitted")
    assert len(startup.children) == launched
    assert not any(e[0] == "command" for e in startup.events)


def test_preview_cannot_restart_the_team_startup_timer(startup):
    with pytest.raises(TimeoutError):
        with startup.group(startup_deadline=102):
            pytest.fail("preview extended the joint startup deadline")
    assert len(startup.children) == 2
    assert not any(e[0] == "command" for e in startup.events)


def test_parent_cancel_during_boot_closes_idle_game_before_any_handler(startup, monkeypatch):
    events = []

    @contextmanager
    def game(*, config):
        try:
            yield SimpleNamespace(instance="game", isolation={})
        finally:
            events.append("released")

    def disconnected():
        raise EOFError

    startup.fail = 1
    with pytest.raises(RuntimeError, match="Wine exited during initialization"):
        with startup.group():
            pytest.fail("late activation")
    monkeypatch.setattr(processes, "open_scenario", game)
    monkeypatch.setattr(processes, "load_recipe", lambda _, **kw: SimpleNamespace(digest="test"))
    peer = startup.children[0]
    peer.send = lambda value: events.append(value[0])
    peer.poll = lambda timeout: True
    peer.recv = disconnected
    peer.run()
    assert events == ["ready", "released"]
    assert ("handler",) not in startup.events


def test_worker_rejects_a_changed_recipe_before_opening_the_game(startup, tmp_path, monkeypatch):
    path = tmp_path / "recipe.toml"
    original = load_config(DEFAULT_CONFIG).pretrain.recipe.read_text()
    path.write_text(original)
    startup.config.pretrain.recipe = path
    frozen = load_recipe(path)
    with startup.group(count=1, recipe_digest=frozen.digest):
        child = startup.children[0]
        path.write_text(
            original.replace('id = "switch_active",', 'id = "switch_active", actions = ["Ctrl"],')
        )
        assert load_recipe(path).digest != frozen.digest
        child.send = lambda message: startup.events.append(message)
        monkeypatch.setattr(
            processes, "open_scenario", lambda **_: pytest.fail("opened a changed task")
        )
        with pytest.raises(ValueError, match="recipe changed"):
            child.run()
