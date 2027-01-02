"""Exercise policy dispatch against the real Gym adapter with scripted Lua events."""

import json
import sys
from contextlib import ExitStack
from dataclasses import replace
from hashlib import blake2b
from importlib.util import find_spec, module_from_spec
from threading import Thread
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from isaacvision.gym.bridge.actions import CTRL
from isaacvision.gym.env import IsaacEnv
from isaacvision.gym.observation import PublicView
from isaacvision.models.worldtoken.actions import CLASSES, MASKS
from isaacvision.models.worldtoken.spec import HISTORY
from isaacvision.pretrain.evaluation import play, replay, review
from isaacvision.pretrain.runtime.artifacts import canonical
from isaacvision.pretrain.scenario import live
from isaacvision.pretrain.scenario.permissions import permissions
from isaacvision.pretrain.scenario.schedule import schedule
from tests.gym.env import test_core as gym_fixture
from tests.gym.env.test_crossing import _CrossingPeer
from tests.pretrain.scenario.test_identity import _pickup

from .test_live import _CFG, _PLAYER, _RECIPE

_DOWN = 4
_RIGHT = 8
_SUMMARY = {"frames": [{"synthetic_opening": True}]}


def _registered_task(case, steps):
    # Keep the registered goal and permissions, shortening only the CPU fixture's budget.
    trial = next(t for t in schedule(_RECIPE, _CFG.pretrain)["policy"] if t.case == case)
    trial = replace(trial, layout="stationary_start") if trial.setup else trial
    scenarios = tuple(
        replace(s, cases=tuple(replace(c, max_steps=steps) for c in s.cases))
        if s.name == trial.scenario
        else s
        for s in _RECIPE.scenarios
    )
    recipe = replace(
        _RECIPE, scenarios=scenarios, smoke=replace(_RECIPE.smoke, max_steps_per_segment=steps)
    )
    return recipe, trial


@pytest.fixture
def policy_inference(monkeypatch):
    # Exercise the real Actor, Prefix and action selection. Only the GPU call
    # and its imports are replaced; even an installed Torch must not be loaded.
    blocked = {
        name: ModuleType(name) for name in ("torch", "torch.nn", "isaacvision.models.worldtoken.n1")
    }
    torch = blocked["torch"]
    torch.inference_mode = lambda: lambda fn: fn
    torch.nn = blocked["torch.nn"]
    torch.nn.functional = object()
    torch.cuda = SimpleNamespace(max_memory_allocated=lambda: 0, max_memory_reserved=lambda: 0)
    blocked["isaacvision.models.worldtoken.n1"].N1 = object
    blocked["isaacvision.models.worldtoken.n1"].encode = None
    blocked["isaacvision.models.worldtoken.n1"].preprocess = None
    for name, stub in blocked.items():
        monkeypatch.setitem(sys.modules, name, stub)
    spec = find_spec("isaacvision.models.worldtoken.actor")
    module = module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    actors = []
    construct = module.Actor.__init__

    def track(actor, *args, **kwargs):
        construct(actor, *args, **kwargs)
        actors.append(actor)

    def step_logits(model, rgb, fields, history):
        model.inputs.append((int(rgb[0, 0, 0]), fields.copy(), tuple(history)))
        key = next(model.choices)
        scores = np.zeros(len(MASKS), dtype=np.float32)
        scores[CLASSES[key]] = 1.0
        return SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: scores)), [
            *history,
            int(rgb[0, 0, 0]),
        ][-(HISTORY - 1) :]

    monkeypatch.setattr(module.Actor, "__init__", track)
    monkeypatch.setattr(module, "step_logits", step_logits)
    return actors


def _model(*choices):
    return SimpleNamespace(
        training=False,
        parameters=lambda: (),
        slots=_CFG.pretrain.auxiliary_slots,
        choices=iter(choices),
        inputs=[],
    )


@pytest.fixture
def arena(monkeypatch, policy_inference):
    # Opening admission and pixel recognition have dedicated suites; use a small
    # in-memory RGB pattern and attach synthetic, same-draw evidence here.
    monkeypatch.setattr(replay, "summarize", lambda *_a, **_kw: _SUMMARY)
    monkeypatch.setattr(
        live,
        "verify_hud",
        lambda _rgb, view, _state, _player: dict(
            zip(("coins", "bombs", "keys"), view.counts, strict=True), golden_key=False
        ),
    )
    monkeypatch.setattr(
        live,
        "visual_start",
        lambda rgb, hud: dict(primary="dice" if rgb[0, 0, 1] else "book", card=True, backpack=True),
    )
    with ExitStack() as cleanup:

        def make(case="coin", *, steps=3, instance="a" * 32, switch=False):
            recipe, trial = _registered_task(case, steps)
            branch = trial.binding(recipe)[1]
            allowed = permissions(branch.actions)
            window = gym_fixture._FakeWindow()
            window.image[0, 0, 0] = 7
            with monkeypatch.context() as bindings:
                bindings.setattr(gym_fixture, "INSTANCE", instance)
                peer = _CrossingPeer(window, "mod")
            cleanup.callback(peer.close)
            env = IsaacEnv(
                window,
                peer.peer,
                instance,
                control="mod",
                allowed=allowed,
                timeout=2,
                pause_renders=gym_fixture.PAUSE_RENDERS,
            )
            if switch:
                # Bind fake inventory callbacks before Lua blocks on the host handshake.
                peer.player.GetActiveItem = lambda _p, _slot: 34 if peer.frame == 30 else 105
                peer.player.GetActiveCharge = lambda _p, _slot: 3 if peer.frame == 30 else 6
            thread = Thread(target=peer.run)
            thread.start()

            def close():
                env.close()
                thread.join(timeout=4)
                assert not thread.is_alive()
                assert peer.errors == []

            cleanup.callback(close)
            native_draw, native_step = env.reset(seed=trial.seed)
            session = SimpleNamespace(
                env=env,
                peer=peer,
                window=window,
                recipe=recipe,
                sent=[],
                observed=[],
                stored=[],
                journal=[],
                replies=[],
                before_step=lambda _n: None,
                change_receipt=lambda reply: reply,
            )
            info = native_step

            def observe_public():
                state = env.get_state()
                return PublicView(
                    instance,
                    info.get("next_segment", info["segment"]),
                    *(state[k] for k in ("run", "step", "tick", "present")),
                    info.get("response_ns", info["ready_ns"]),
                    info["ready_ns"],
                    0,
                    state["bombs"],
                    0,
                )

            def scene_evidence():
                state = env.get_state()
                swapped = switch and bool(state["step"])
                entities = (
                    [
                        dict(_pickup(variant, variant, position, 214), y=0.0)
                        for variant, position in ((20, 120.0), (30, -120.0))
                    ]
                    if case == "coin"
                    else []
                )
                return dict(
                    stamp=dict(
                        ((k, state[k]) for k in ("run", "step", "tick", "present")),
                        locked=native_step["state"]["tick"],
                        begin=10,
                    ),
                    player=dict(
                        _PLAYER,
                        backpack=int(switch),
                        reserve=34 if swapped else 105,
                        reserve_charge=3 if swapped else 6,
                    ),
                    entities=entities,
                    notices=[],
                )

            def step(key):
                nonlocal info
                session.sent.append(key)
                n = len(session.sent)
                session.before_step(n)
                window.image[0, 0] = [8 if switch else 7 + n, int(switch), 0]
                reply = session.change_receipt(native_dispatch(key))
                session.replies.append(reply)
                info = reply[-1]
                return reply

            native_dispatch = env.step
            monkeypatch.setattr(env, "step", step)
            monkeypatch.setattr(env, "observe_public", observe_public)
            monkeypatch.setattr(env, "scene_evidence", scene_evidence)
            row = live.capture(env, native_draw, info, geometry=switch)
            session.opening = live.Opening(trial, [row], _SUMMARY, native_draw, allowed)
            return session

        yield make


def _operate(arena, model, snapshot=None, *, cancel=lambda: False, deadline=float("inf")):
    return play.operate(
        _CFG,
        arena.recipe,
        arena.env,
        arena.opening,
        model,
        {"step": 0, "sha256": "a" * 64} if snapshot is None else snapshot,
        observe=lambda n, rgb, row, decision: arena.observed.append((n, rgb, row, decision)),
        store=lambda rgb, row: arena.stored.append((rgb, row)),
        journal=arena.journal,
        deadline=deadline,
        cancel=cancel,
    )


def _check_clean(actors):
    assert actors
    for actor in actors:
        assert actor.pending is None
        assert actor.prefix.closed
        assert actor.prefix.previous == 0
        assert actor.prefix.held == [0] * 12
        assert not actor.prefix.tokens


@pytest.mark.parametrize("kind", ["room", "level"])
def test_native_crossing_consumes_one_attempt_and_ends_source_history(
    arena, policy_inference, kind
):
    game = arena(steps=2)
    game.before_step = lambda n: game.peer.arm_crossing(kind) if n == 2 else None
    model = _model(_RIGHT, _DOWN)

    trace, stats = _operate(game, model)

    edge = trace["boundary"]["info"]
    assert game.sent == [_RIGHT, _DOWN]
    assert edge == game.replies[-1][-1] == game.journal[-1]["info"]
    assert trace["stop"] == kind
    assert edge["paired"] is edge["valid"] is edge["training_eligible"] is False
    assert edge["next_segment"] == f"{edge['segment']}:1"
    assert edge["state"]["received"] == 0
    assert edge["received"] == (_DOWN if kind == "room" else None)
    assert edge["departure"]["present"] < edge["room_present"] < edge["state"]["present"]
    assert [decision["depth"] for decision in trace["decisions"]] == [1]
    assert trace["boundary"]["decision"]["depth"] == 2
    assert trace["boundary"]["decision"]["previous"] == _RIGHT
    assert trace["score"]["steps"] == stats["paired"] == 1
    assert stats["attempts"] == 2 and not stats["final_neutral"]
    assert [n for n, *_ in game.observed] == [0, 1]
    assert len(game.stored) == 1 and len(trace["records"]) == 2
    assert [sample[0] for sample in model.inputs] == [7, 8]
    _check_clean(policy_inference)


@pytest.mark.parametrize("reason", ["death", "ending", "ending_after_cross"])
def test_native_terminal_never_publishes_gym_fallback_pixels(arena, policy_inference, reason):
    game = arena(steps=2)
    invoke = game.peer.invoke
    tick = game.env.get_state()["tick"]
    sent_native_end = False

    def native_end(event, *args):
        nonlocal sent_native_end
        if sent_native_end or event != 1 or game.peer.frame != tick + 2:
            return invoke(event, *args)
        sent_native_end = True
        if reason == "death":
            game.peer.dead = True
            invoke(1, None)  # DYING; blocks until release is acknowledged.
        invoke(16, None, reason == "death")  # END.
        game.peer.dead = False

    def terminal_on_second_step(n):
        if n == 2:
            if reason == "ending_after_cross":
                game.peer.arm_crossing("room", "ending")
            else:
                game.peer.invoke = native_end

    game.before_step = terminal_on_second_step
    trace, stats = _operate(game, _model(_RIGHT, _DOWN))

    fallback, _, ended, cut, info = game.replies[-1]
    assert ended and not cut and info["kind"] == "close"
    assert trace["stop"] == ("death" if reason == "death" else "ending")
    assert ("dying_tick" in info) == (reason == "death")
    assert ("departure" in info) == (reason == "ending_after_cross")
    assert {"received", "state", "ready_ns", "next_segment"}.isdisjoint(info)
    assert info["response_ns"] <= info["at_ns"]
    assert trace["boundary"]["info"] == info
    assert stats["attempts"] == 2 and stats["paired"] == trace["score"]["steps"] == 1
    assert len(game.window.draws) == len(game.observed) == len(trace["records"]) == 2
    assert len(game.stored) == 1
    np.testing.assert_array_equal(fallback, game.observed[-1][1])
    assert trace["records"][-1]["rgb"] == blake2b(fallback, digest_size=16).hexdigest()
    assert game.window.mask == 0
    _check_clean(policy_inference)


def test_two_snapshots_independently_control_the_same_opening_without_teacher(
    arena, policy_inference
):
    initial, updated = arena(steps=2), arena(steps=2, instance="b" * 32)
    snapshots = ({"step": 0, "sha256": "a" * 64}, {"step": 4, "sha256": "b" * 64})
    before, after = _model(_RIGHT, _RIGHT), _model(_DOWN, 0)
    traces = [
        _operate(game, model, snap)
        for game, model, snap in ((initial, before, snapshots[0]), (updated, after, snapshots[1]))
    ]

    assert initial.opening.summary == updated.opening.summary
    assert initial.sent == [_RIGHT, _RIGHT] and updated.sent == [_DOWN, 0]
    assert before.inputs[0][2] == after.inputs[0][2] == ()
    np.testing.assert_array_equal(before.inputs[0][1], after.inputs[0][1])
    assert not np.array_equal(before.inputs[1][1], after.inputs[1][1])
    assert traces[0][0]["actor"] != traces[1][0]["actor"]
    for (trace, stats), game in zip(traces, (initial, updated), strict=True):
        assert trace["stop"] == "limit" and trace["boundary"] is None
        assert trace["training_eligible"] is False
        assert {"teacher", "snapshots", "projection", "approval"}.isdisjoint(trace)
        assert trace["records"][0]["info"]["instance"] == game.env.instance
        assert stats["attempts"] == stats["paired"] == 2
        assert trace["score"]["steps"] == 2 and trace["score"]["timeout"]
        assert len(game.journal) == 2 and len(game.observed) == 3
    assert [stats["released"] for _, stats in traces] == [0, 1]
    assert len(policy_inference) == 2
    _check_clean(policy_inference)


def test_ctrl_tap_is_a_full_native_action_and_release_is_a_separate_receipt(
    arena, policy_inference
):
    game = arena("switch_active", steps=2, switch=True)
    trace, stats = _operate(game, _model(CTRL, 0))

    assert game.sent == [CTRL, 0]
    press, release = [row["info"] for row in trace["records"][1:]]
    assert press["received"] == CTRL and press["state"]["received"] == 0
    assert press["state"]["buttons"] == press["state"]["triggered_received"] == CTRL
    assert release["received"] == release["state"]["buttons"] == 0
    assert trace["decisions"][1]["previous"] == CTRL
    assert trace["decisions"][1]["held"] == [0] * 8 + [1] + [0] * 3
    assert trace["score"]["success"] and trace["score"]["completed"] == 2
    assert stats["released"] == 1 and stats["final_neutral"]
    saved = json.loads(canonical(trace))
    scorer, rows = replay.checked_trace(_CFG, game.recipe, game.opening.trial, saved)
    assert scorer.score(rows) == saved["score"]
    del saved["records"][1]["audit"]["player"]["reserve"]
    with pytest.raises(ValueError, match="audit.player"):
        replay.checked_trace(_CFG, game.recipe, game.opening.trial, saved)
    _check_clean(policy_inference)


def test_ctrl_hold_outlives_token_window_without_fabricating_a_second_edge(arena, policy_inference):
    duration = HISTORY + 2
    game = arena("switch_active", steps=duration + 1, switch=True)
    trace, stats = _operate(game, _model(*([CTRL] * duration), 0))

    assert game.sent == [CTRL] * duration + [0]
    states = [row["info"]["state"] for row in trace["records"][1:]]
    assert [state["buttons"] for state in states] == game.sent
    assert [state["triggered_received"] for state in states] == [CTRL] + [0] * duration
    assert trace["records"][1]["rgb"] == trace["records"][2]["rgb"]
    assert states[1]["present"] > states[0]["present"]
    release = trace["decisions"][-1]
    assert release["depth"] == HISTORY
    assert release["previous"] == CTRL and release["held"][8] == duration
    assert trace["score"]["reason"] == "switch_not_single_clean_tap"
    assert stats["released"] == 1 and stats["final_neutral"]
    _check_clean(policy_inference)


@pytest.mark.parametrize("cross_at", [None, 1, 2])
def test_only_the_independent_reader_reconstructs_policy_evidence(arena, monkeypatch, cross_at):
    game = arena(steps=2)
    game.before_step = lambda n: game.peer.arm_crossing("room") if n == cross_at else None
    snapshot = {"step": 0, "sha256": "a" * 64}
    inspected = []
    check = review._verify_decision

    def inspect(decision, *args):
        inspected.append(decision["source"])
        check(decision, *args)

    monkeypatch.setattr(review, "_verify_decision", inspect)
    trace, stats = _operate(game, _model(_RIGHT, _DOWN), snapshot)
    assert not inspected
    saved = json.loads(canonical(trace))
    scorer, rows = replay.checked_trace(_CFG, game.recipe, game.opening.trial, saved)
    review.check_policy(_CFG, saved, snapshot, scorer, rows)
    score = review.policy_score(scorer, rows)
    assert inspected == list(range(stats["attempts"]))
    assert canonical(score) == canonical(trace["score"])
    if cross_at == 1:
        assert score["reason"] == "boundary_without_receipt"


def test_a_high_logit_outside_the_task_cannot_be_dispatched(arena, policy_inference):
    game = arena(steps=1)
    trace, _ = _operate(game, _model(CTRL))
    assert CTRL not in game.opening.allowed
    assert game.sent == [0]
    assert trace["decisions"][0]["suggested"] == 0
    _check_clean(policy_inference)


@pytest.mark.parametrize(
    "fault, error, dispatched",
    [
        pytest.param("cancel_before_decision", TimeoutError, 0, id="cancel-before-decision"),
        pytest.param("deadline_before_dispatch", TimeoutError, 0, id="deadline-before-dispatch"),
        pytest.param("wrong_receipt", ValueError, 1, id="wrong-receipt"),
        pytest.param("truncated", ValueError, 1, id="truncated"),
        pytest.param("late_last_receipt", TimeoutError, 1, id="late-last-receipt"),
    ],
)
def test_out_of_scope_or_interrupted_steps_are_not_published(
    arena, policy_inference, monkeypatch, fault, error, dispatched
):
    game = arena(steps=1)
    model = _model(_RIGHT)
    clock = iter((0, 2)) if fault == "deadline_before_dispatch" else None
    when = 0
    monkeypatch.setattr(play, "monotonic", lambda: next(clock) if clock else when)

    def change(reply):
        nonlocal when
        if fault == "wrong_receipt":
            return (*reply[:-1], dict(reply[-1], received=0))
        if fault == "truncated":
            return (*reply[:3], True, dict(reply[-1], truncated=True))
        if fault == "late_last_receipt":
            when = 2
        return reply

    game.change_receipt = change
    with pytest.raises(error):
        _operate(game, model, deadline=1, cancel=lambda: fault == "cancel_before_decision")
    assert len(game.sent) == len(game.journal) == dispatched
    if dispatched:
        assert game.journal[-1]["info"] == game.replies[-1][-1]
    _check_clean(policy_inference)
    assert [step for step, *_ in game.observed] == [0]
    assert not game.stored
