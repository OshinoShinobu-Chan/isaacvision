"""Replay policy-only evidence, exercising first-step and later native boundaries."""

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256

import pytest

from isaacvision.models.worldtoken.actions import ACTION_VERSION, CLASSES
from isaacvision.models.worldtoken.features import decision_fields, goal_vector
from isaacvision.pretrain.evaluation import replay, review
from isaacvision.pretrain.runtime.artifacts import digest
from isaacvision.pretrain.scenario.permissions import permissions

from .test_live import _CFG, _COIN, _RECIPE, _row

_RIGHT = 8
_SNAPSHOT = {"step": 4, "sha256": "b" * 64}
_TRIAL = replace(_COIN, partition="policy")
_BRANCH = _TRIAL.binding(_RECIPE)[1]
_GOAL = dict(_BRANCH.public_goal)
_ALLOWED = permissions(_BRANCH.actions)
_SUMMARY = {"frames": [{"synthetic_opening": True}]}


def _decision(row, *, raw=_RIGHT, previous=0, depth=1):
    held = [0] * 12
    if previous == _RIGHT:
        held[3] = 1
    counts = [row["public"][key] for key in ("coins", "bombs", "keys")]
    fields = decision_fields(
        counts, row["valid"], previous, held, _CFG.pretrain.auxiliary_slots, goal_vector(_GOAL)
    )
    return dict(
        source=row["j"],
        rgb=row["rgb"],
        suggested=raw,
        category=CLASSES[raw],
        begin_ns=row["checked_ns"],
        end_ns=row["checked_ns"] + 1,
        previous=previous,
        held=held,
        depth=depth,
        features=sha256(fields.tobytes()).hexdigest(),
        logits="d" * 64,
        legal_logits=[float(mask == raw) for mask in _ALLOWED],
    )


def _boundary(row, kind):
    source = row["info"]
    old = source["state"]
    decision = _decision(row, previous=_RIGHT if row["j"] else 0, depth=row["j"] + 1)
    chosen = decision["suggested"]
    now = decision["end_ns"]
    info = dict(
        kind="step",
        instance=source["instance"],
        segment=source["segment"],
        source_ready_ns=source["ready_ns"],
        source_tick=old["tick"],
        source_present=old["present"],
        selected_ns=now + 1,
        dispatched_ns=now + 2,
        response_ns=now + 3,
        proposed=chosen,
        selected=chosen,
        dispatched=chosen,
        paired=False,
        valid=False,
        truncated=False,
        terminated=False,
    )
    if kind in ("death", "ending"):
        info.update(kind="close", terminated=True, at_ns=now + 5, reason=kind)
        if kind == "death":
            info.update(dying_tick=old["tick"] + 1, released_ns=now + 4)
    else:
        edge = dict(
            old,
            step=old["step"] + 1,
            tick=old["tick"] + 1,
            input_tick=old["tick"] + 1,
            present=old["present"] + 1,
            paused=1,
            controls=0,
            queried=0 if kind == "level" else 255,
            received=0 if kind == "level" else chosen,
            interim_queried=255,
            interim_received=old["received"],
        )
        destination = dict(
            edge,
            tick=edge["tick"] + 1,
            input_tick=edge["tick"] + 1,
            present=edge["present"] + 3,
            paused=0,
            controls=1,
            queried=255,
            received=0,
            interim_received=0,
        )
        if kind == "level":
            destination["stage"] += 1
        else:
            destination["room"] += 1
        info.update(
            departure=edge,
            state=destination,
            transition=kind,
            paused=False,
            released_ns=now + 4,
            arrival_ns=now + 5,
            ready_ns=now + 6,
            room_present=edge["present"] + 1,
            level_present=edge["present"] + 2 if kind == "level" else None,
            leave_slot=-1 if kind == "level" else 3,
            enter_slot=-1 if kind == "level" else 1,
            next_segment=f"{source['segment']}:1",
            training_eligible=False,
            received=None if kind == "level" else chosen,
            intervening_renders=destination["present"] - old["present"] - 1,
        )
    return dict(decision=decision, info=info)


def _trace(*, ordinary=True, stop="death"):
    rows = [_row(0), _row(1)] if ordinary else [_row(0)]
    return dict(
        kind="policy",
        trial=_TRIAL.manifest(),
        actor=digest(_SNAPSHOT),
        actions=ACTION_VERSION,
        baseline=_CFG.admission.baseline_sha256,
        goal=_GOAL.copy(),
        goal_ready_ns=rows[0]["checked_ns"],
        allowed=list(_ALLOWED),
        summary=deepcopy(_SUMMARY),
        records=rows,
        decisions=[_decision(rows[0])] if ordinary else [],
        boundary=None if stop == "limit" else _boundary(rows[-1], stop),
        stop=stop,
        training_eligible=False,
    )


@pytest.fixture
def audit(monkeypatch):
    # Recompute policy features, IV2 receipts and the event score. Only the
    # preparation proof, which has its own suite, is replaced.
    monkeypatch.setattr(replay, "summarize", lambda *_a, **_kw: deepcopy(_SUMMARY))

    def judge(trace, *, budget=2, actor=_SNAPSHOT, trial=_TRIAL):
        scenario, branch = trial.binding(_RECIPE)
        bounded = replace(
            scenario,
            cases=tuple(replace(c, max_steps=budget) if c == branch else c for c in scenario.cases),
        )
        recipe = replace(
            _RECIPE,
            scenarios=tuple(bounded if s == scenario else s for s in _RECIPE.scenarios),
            smoke=replace(_RECIPE.smoke, max_steps_per_segment=budget),
        )
        scorer, rows = replay.checked_trace(_CFG, recipe, trial, trace)
        review.check_policy(_CFG, trace, actor, scorer, rows)
        return review.policy_score(scorer, rows)

    return judge


def _replace_at(row, path, value):
    *parents, key = path.split(".")
    for name in parents:
        row = row[int(name) if name.isdigit() else name]
    row[int(key) if key.isdigit() else key] = value


@pytest.mark.parametrize("stop", ["room", "level", "death", "ending"])
@pytest.mark.parametrize("ordinary", [False, True], ids=["first-turn", "after-receipt"])
def test_native_boundary_is_charged_but_never_scored_as_a_receipt(audit, stop, ordinary):
    trace = _trace(ordinary=ordinary, stop=stop)
    score = audit(trace, budget=1 + int(ordinary))
    stats = review.diagnostics(_TRIAL, trace)

    assert score["steps"] == stats["paired"] == int(ordinary)
    assert score["success"] is ordinary
    assert score["timeout"] is False
    assert stats["attempts"] == 1 + int(ordinary)
    assert stats["stop"] == stop
    assert stats["final_neutral"] is False
    info = trace["boundary"]["info"]
    assert info["response_ns"] <= stats["last_ns"] <= info.get("at_ns", info.get("ready_ns"))
    assert stats["latency_ns"] == [1] * (1 + int(ordinary))
    if not ordinary:
        assert score["completed"] is None
        assert score["reason"] == "boundary_without_receipt"


def test_action_selection_cannot_precede_the_decision_in_recorded_evidence(audit):
    trace = _trace(stop="limit")
    trace["records"][1]["info"]["selected_ns"] = trace["decisions"][0]["end_ns"] - 1
    with pytest.raises(ValueError, match="decision clock"):
        audit(trace, budget=1)


def test_limit_requires_exact_budget_and_boundary_cannot_exceed_it(audit):
    limit = _trace(stop="limit")
    assert audit(limit, budget=1)["steps"] == 1
    with pytest.raises(ValueError, match="incomplete"):
        audit(limit, budget=2)
    with pytest.raises(ValueError, match="incomplete"):
        audit(_trace(), budget=1)


@pytest.mark.parametrize("ordinary", [False, True])
def test_policy_replay_binds_and_encodes_the_fixed_task_once(audit, monkeypatch, ordinary):
    trace = _trace(ordinary=ordinary)
    bindings = []
    encodings = []
    binding = type(_TRIAL).binding
    encode = review.goal_vector

    def bind(trial, recipe):
        if recipe is not _RECIPE:
            bindings.append(trial)
        return binding(trial, recipe)

    def encode_goal(goal):
        encodings.append(goal)
        return encode(goal)

    monkeypatch.setattr(type(_TRIAL), "binding", bind)
    monkeypatch.setattr(review, "goal_vector", encode_goal)
    assert audit(trace)["steps"] == int(ordinary)
    assert bindings == [_TRIAL]
    assert encodings == [_GOAL]


@pytest.mark.parametrize("ordinary", [False, True])
@pytest.mark.parametrize(
    "path,value",
    [
        ("trial.seed", 7),
        ("actions", "other"),
        ("baseline", "other"),
        ("goal.object", "key"),
        ("goal_ready_ns", 3.0),
        ("allowed.0", False),
        ("boundary.decision.source", False),
        ("boundary.decision.rgb", "a" * 32),
        ("boundary.decision.end_ns", 4.0),
        ("boundary.decision.begin_ns", 3.0),
    ],
)
def test_first_and_later_boundary_review_the_same_binding(audit, ordinary, path, value):
    trace = _trace(ordinary=ordinary)
    _replace_at(trace, path, value)
    with pytest.raises(ValueError):
        audit(trace)


@pytest.mark.parametrize(
    "path,value",
    [
        ("boundary.info.source_present", 100),
        ("boundary.info.source_tick", 90),
        ("boundary.info.source_ready_ns", 2),
        ("boundary.info.segment", "foreign"),
        ("boundary.info.instance", "b" * 32),
        ("boundary.info.dispatched", 0),
        ("boundary.info.truncated", True),
        ("boundary.info.paired", True),
        ("boundary.info.valid", True),
        ("boundary.info.selected_ns", 13),
        ("boundary.info.dispatched_ns", 14),
        ("boundary.info.response_ns", 15),
        ("boundary.info.at_ns", 16),
        pytest.param("boundary.info.released_ns", 16, id="release-before-death-notice"),
        pytest.param("boundary.info.released_ns", 19, id="release-after-native-end"),
        pytest.param("boundary.info.response_ns", 17.0, id="noninteger-response-clock"),
        ("boundary.info.dying_tick", 91),
        ("boundary.info.dying_tick", 92.0),
        pytest.param("boundary.info.received", _RIGHT, id="forged-terminal-receipt"),
        ("boundary.info.state", {}),
        ("boundary.info.ready_ns", 20),
        ("boundary.info.reason", "disconnect"),
        ("stop", "limit"),
    ],
)
def test_terminal_rejects_foreign_receipts_and_impossible_clocks(audit, path, value):
    trace = _trace()
    _replace_at(trace, path, value)
    with pytest.raises(ValueError):
        audit(trace)


@pytest.mark.parametrize(
    "path,value",
    [
        ("received", 0),
        ("received", 8.0),
        ("released_ns", 16),
        ("arrival_ns", 17),
        ("ready_ns", 18),
        ("room_present", 103),
        ("room_present", 103.5),
        ("level_present", 104),
        ("leave_slot", -1),
        ("enter_slot", 8),
        ("next_segment", "foreign"),
        ("intervening_renders", 1),
        ("intervening_renders", 3.0),
        ("departure.interim_received", 0),
        ("departure.seed", "B91H PXV4"),
        ("state.step", 3),
        ("state.run", 3),
        ("state.seed", "AAAA AAAA"),
        ("state.present", 104),
        ("state.received", _RIGHT),
        ("state.room", 84),
    ],
)
def test_room_rejects_corrupt_arrival_and_release_receipts(audit, path, value):
    trace = _trace(stop="room")
    _replace_at(trace["boundary"]["info"], path, value)
    with pytest.raises(ValueError):
        audit(trace)


@pytest.mark.parametrize("field", ["departure", "state"])
@pytest.mark.parametrize("damage", ["missing_coordinate", "noninteger_clock"])
def test_boundary_requires_complete_native_frames(audit, field, damage):
    trace = _trace(stop="room")
    frame = trace["boundary"]["info"][field]
    if damage == "missing_coordinate":
        del frame["x"]
    else:
        frame["tick"] = float(frame["tick"])
    with pytest.raises(ValueError, match=field):
        audit(trace)


def test_level_cannot_claim_missing_direction_query_was_an_acknowledged_release(audit):
    trace = _trace(stop="level")
    assert trace["boundary"]["info"]["received"] is None
    trace["boundary"]["info"]["received"] = 0
    with pytest.raises(ValueError):
        audit(trace)


def test_level_requires_an_integer_render_number(audit):
    trace = _trace(stop="level")
    trace["boundary"]["info"]["level_present"] = 104.5
    with pytest.raises(ValueError):
        audit(trace)


def test_arrival_cannot_shift_both_tick_counters_together(audit):
    trace = _trace(stop="room")
    trace["boundary"]["info"]["state"].update(tick=94, input_tick=94)
    with pytest.raises(ValueError):
        audit(trace)


def test_terminal_fallback_cannot_be_appended_as_a_final_draw(audit):
    trace = _trace(stop="ending")
    trace["records"].append(deepcopy(trace["records"][-1]))
    with pytest.raises(ValueError, match="incomplete"):
        audit(trace)


def test_next_segment_advances_from_the_actual_native_source_segment():
    row = _row(1)
    row["info"]["segment"] += ":2"
    packet = _boundary(row, "room")
    packet["info"]["next_segment"] = f"{row['info']['instance']}:2:3"
    decision = packet["decision"]
    assert (
        review.boundary_reason(row, packet["info"], decision["suggested"], decision["end_ns"])
        == "room"
    )


@pytest.mark.parametrize(
    "path,value",
    [
        ("decisions.0.rgb", "e" * 32),
        ("decisions.0.source", 1),
        ("decisions.0.source", False),
        ("decisions.0.category", CLASSES[0]),
        ("decisions.0.previous", False),
        ("decisions.0.held.0", False),
        ("decisions.0.depth", True),
        ("decisions.0.legal_logits.0", float("nan")),
        pytest.param("decisions.0.logits", "?" * 64, id="not-a-hex-logit-digest"),
        ("boundary.decision.begin_ns", 12),
        ("boundary.decision.previous", 0),
        ("boundary.decision.previous", float(_RIGHT)),
        ("boundary.decision.held.3", 2),
        ("boundary.decision.held.3", 1.0),
        ("boundary.decision.depth", 1),
        ("boundary.decision.depth", 2.0),
        ("boundary.decision.features", "0" * 64),
        ("records.1.info.received", 0),
        ("records.1.info.selected_ns", 3),
    ],
)
def test_replay_rejects_changed_input_history_or_receipt(audit, path, value):
    trace = _trace()
    _replace_at(trace, path, value)
    with pytest.raises(ValueError):
        audit(trace)


def test_ties_must_choose_first_authorized_class(audit):
    trace = _trace(ordinary=False, stop="ending")
    boundary = trace["boundary"]
    boundary["decision"]["legal_logits"][0] = 1.0
    with pytest.raises(ValueError, match="first legal maximum"):
        audit(trace)

    boundary["decision"].update(suggested=0, category=CLASSES[0])
    boundary["info"].update(proposed=0, selected=0, dispatched=0)
    assert audit(trace)["steps"] == 0


@pytest.mark.parametrize("field", ["teacher", "snapshots", "projection", "approval"])
def test_mixed_teacher_payload_is_not_policy_evidence(audit, field):
    trace = _trace()
    trace[field] = {}
    with pytest.raises(ValueError, match="mixed"):
        audit(trace)


def test_snapshot_scope_and_late_goal_are_rejected(audit):
    trace = _trace()
    with pytest.raises(ValueError):
        audit(trace, actor=dict(_SNAPSHOT, step=0))
    with pytest.raises(ValueError):
        audit(trace, trial=replace(_TRIAL, partition="train"))
    trace["goal_ready_ns"] += 1
    with pytest.raises(ValueError):
        audit(trace)


def test_first_turn_boundary_must_still_match_the_verified_opening(audit):
    trace = _trace(ordinary=False)
    trace["summary"]["frames"][0]["synthetic_opening"] = False
    with pytest.raises(ValueError):
        audit(trace)
