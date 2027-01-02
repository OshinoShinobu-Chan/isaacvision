from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from isaacvision.pretrain.dashboard.preview import goal_name
from isaacvision.pretrain.data.windows import UPDATES
from isaacvision.pretrain.evaluation import review
from isaacvision.pretrain.evaluation.live import Scorer
from isaacvision.pretrain.pipeline import evaluate as evaluation
from isaacvision.pretrain.runtime.artifacts import digest, publish
from isaacvision.pretrain.runtime.budget import Budget, timestamp
from tests.pretrain.evaluation.test_review import _CFG, _RECIPE, _TRIAL, _trace


def _run(**changes):
    values = dict(
        config=object(),
        recipe=object(),
        progress=SimpleNamespace(
            approved=lambda *args: None,
            history=lambda: {"stage": "evaluate"},
            activity=lambda *args, **kwargs: None,
        ),
        budget=SimpleNamespace(finish=lambda *args: None),
        history={},
        plan={"policy": []},
        directory=None,
    )
    values.update(changes)
    return SimpleNamespace(**values)


def _current(*, step=0):
    return dict(
        role="policy",
        trial=SimpleNamespace(key="trial.key", source="source-a"),
        actor={"step": step, "parameters": f"parameters-{step}"},
        key="trial.key.0",
        worker={"instance": "a" * 32, "index": 0},
        opening="b" * 64,
        granted_ns=10,
    )


def _install_consumption(monkeypatch, *, steps=2):
    calls = {}
    trace = {
        "decisions": [object()] * steps,
        "boundary": None,
        "records": [{"info": {"instance": "a" * 32}}],
        "score": {"steps": steps, "opaque": "score"},
    }
    ledger = {
        "trace": "c" * 64,
        "counts": {
            "cache_cleared": True,
            "attempts": steps,
            "paired": steps,
            "released": 0,
            "stop": "limit",
        },
    }
    calls["trace"], calls["ledger"] = trace, ledger
    monkeypatch.setattr(evaluation, "received", lambda *args: (ledger, trace))
    monkeypatch.setattr(evaluation, "checked_task", lambda *args: (object(), trace["records"]))
    monkeypatch.setattr(evaluation, "check_policy", lambda *args: None)
    monkeypatch.setattr(
        evaluation, "policy_score", lambda *args: {"steps": steps, "opaque": "score"}
    )
    monkeypatch.setattr(
        evaluation,
        "diagnostics",
        lambda *args: {"attempts": steps, "paired": steps, "released": 0, "stop": "limit"},
    )
    return calls


@pytest.mark.parametrize(
    ("scope", "step"), [("initial", 0), ("preview", 2), ("short_train", UPDATES)]
)
def test_each_policy_scope_records_its_own_actor_checkpoint(monkeypatch, scope, step):
    evidence = _install_consumption(monkeypatch)
    approved = []
    run = _run(progress=SimpleNamespace(approved=lambda *args: approved.append(args)))
    current = _current(step=step)

    row = evaluation.consume_policy(run, current, "d" * 64, scope)
    assert row["scope"] == scope
    assert row["snapshot"] == step
    assert row["training_eligible"] is False
    assert len(approved) == 1
    assert approved[0][-1] is evidence["ledger"]
    assert approved[0][-1]["counts"]["released"] == row["diagnostics"]["released"]


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("cache_cleared", False, "carryover"),
        ("cache_cleared", 1, "carryover"),
        ("attempts", 1, "accounting"),
        ("attempts", 2.0, "accounting"),
        ("released", 1, "accounting"),
        ("paired", 1, "accounting"),
        ("stop", "room", "accounting"),
    ],
)
def test_consumer_rejects_changed_worker_counts(monkeypatch, field, value, reason):
    evidence = _install_consumption(monkeypatch)
    evidence["ledger"]["counts"][field] = value
    charged = []
    run = _run(budget=SimpleNamespace(finish=lambda *args: charged.append(args)))
    with pytest.raises(ValueError, match=reason):
        evaluation.consume_policy(run, _current(), "d" * 64, "initial")
    assert not charged


def test_attempt_with_rejected_score_remains_charged_but_never_approved(monkeypatch):
    evidence = _install_consumption(monkeypatch)
    evidence["trace"]["score"]["opaque"] = "different"
    charged, approved = [], []
    run = _run(
        budget=SimpleNamespace(finish=lambda *args: charged.append(args)),
        progress=SimpleNamespace(approved=lambda *args: approved.append(args)),
    )
    with pytest.raises(ValueError, match="adjudication"):
        evaluation.consume_policy(run, _current(), "d" * 64, "initial")
    assert charged == [("trial.key.0", 2, "c" * 64)]
    assert not approved


@pytest.mark.parametrize(
    "fault",
    [
        "first_boundary",
        "later_boundary",
        "score",
        "scorer_error",
        "string",
        "missing_decision",
        "bad_receipt",
        "boundary_clock",
        "boundary_source",
        "missing_boundary",
        "stop",
        "wrong_actor",
    ],
)
def test_policy_settlement_uses_confirmed_receipts_before_scoring(tmp_path, monkeypatch, fault):
    trace = _trace(ordinary=fault != "first_boundary", stop="room")
    rows = trace["records"]
    trace["score"] = review.policy_score(Scorer(_TRIAL, _RECIPE), rows)
    first = rows[0]
    key = f"{_TRIAL.key}.0"
    opening = dict(trial=trace["trial"], records=[first], allowed=trace["allowed"])
    current = dict(
        _current(),
        trial=_TRIAL,
        key=key,
        opening=digest(opening),
        summary=trace["summary"],
        granted_ns=3,
        generation=1,
    )
    trace["actor"] = digest(current["actor"])
    view = first["public"]
    meta = dict(
        instance="a" * 8,
        generation=1,
        segment=view["run"],
        present=view["present"],
        step=0,
        ready_ns=view["ready_ns"],
        scene=_TRIAL.scenario,
        goal=goal_name(trace["goal"]),
        action=None,
        received=None,
        snapshot=0,
        status="opening",
    )
    preview = dict(
        index=_CFG.pretrain.producers,
        generation=1,
        draws=[dict(meta=meta, rgb=first["rgb"])],
        status="success" if trace["score"]["success"] else "failure",
        skipped=len(rows) - 1,
        rejected=0,
    )
    counts = dict(review.diagnostics(_TRIAL, trace), preview=preview, cache_cleared=True)
    if fault == "string":
        trace["decisions"] = "ab"
    elif fault == "missing_decision":
        trace["decisions"].clear()
    elif fault == "bad_receipt":
        rows[1]["info"]["source_tick"] += 1
    elif fault == "boundary_clock":
        trace["boundary"]["info"]["source_tick"] = -1
    elif fault == "boundary_source":
        trace["boundary"]["decision"]["source"] = 0
    elif fault == "missing_boundary":
        trace["boundary"] = None
    elif fault == "stop":
        trace["stop"] = "limit"
    elif fault == "wrong_actor":
        trace["actor"] = "d" * 64
    elif fault == "score":
        trace["score"]["reason"] = "changed"
    elif fault == "scorer_error":

        def fail(*args):
            raise ValueError("cannot score this attempt")

        monkeypatch.setattr(Scorer, "score", fail)
    checksum = publish(tmp_path / f"{key}.json", trace)
    ledger = dict(
        key=key,
        opening=current["opening"],
        trace=checksum,
        worker=0,
        counts=counts,
        times=dict(
            begin_ns=1, prepare_ns=2, prepared_ns=3, released_ns=3, completed_ns=21, stored_ns=22
        ),
    )
    receipt = publish(tmp_path / f"{key}.worker.json", ledger)
    plan = {"policy": (_TRIAL,)}
    budget = Budget(
        timestamp(),
        _RECIPE,
        plan,
        "evaluate",
        dict(segments=0, steps=0, setup=0, updates=0),
        tmp_path,
    )
    budget.begin(key)
    before = budget.record()
    approved = []
    run = _run(
        directory=tmp_path,
        config=_CFG,
        settings=_CFG.pretrain,
        recipe=_RECIPE,
        budget=budget,
        guard=budget.check,
        progress=SimpleNamespace(approved=lambda *args: approved.append(args)),
    )
    if fault in ("first_boundary", "later_boundary"):
        result = evaluation.consume_policy(run, current, receipt, "initial")
        assert len(approved) == 1
        assert result["diagnostics"]["attempts"] == len(rows)
        assert result["score"]["steps"] == len(rows) - 1
    else:
        with pytest.raises(ValueError):
            evaluation.consume_policy(run, current, receipt, "initial")
        assert not approved
        if fault not in ("score", "scorer_error"):
            assert budget.record() == before
            return
    assert not budget.pending
    assert budget.attempts == {key: dict(steps=len(rows), setup=0, trace=checksum)}


@pytest.mark.parametrize(
    ("scene", "prior", "needs_pair"),
    [("pickup", False, False), ("pickup", True, True), ("chest", False, True)],
)
def test_pair_matches_both_openings_before_sequential_turns(monkeypatch, scene, prior, needs_pair):
    actors = [
        {"worker": {"index": 0}, "port": "left"},
        {"worker": {"index": 1}, "port": "right"},
    ]
    snapshots = [
        {"step": 0, "parameters": "initial"},
        {"step": UPDATES, "parameters": "trained"},
    ]
    trial = SimpleNamespace(
        key="source.key",
        source="source-a",
        scenario=scene,
        case="coin",
        layout="clear_path",
    )
    events = []

    def request(run, client, current_trial, *, actor, generation):
        item = {
            "port": client["port"],
            "worker": client["worker"],
            "trial": current_trial,
            "actor": actor,
            "generation": generation,
        }
        events.append(("request", actor["step"], generation))
        return item

    def authorize(run, prepared, references):
        events.append(("authorize", len(prepared)))
        for index, item in enumerate(prepared):
            item.update(
                opening=f"{index}" * 64,
                summary={"same_start": True},
                first={"index": index},
            )

    def turn(run, item, scope):
        events.append(("turn", scope, item["actor"]["step"]))
        return {
            "scope": scope,
            "key": f"source.key.{item['worker']['index']}",
            "trace": "c" * 64,
            "worker": "d" * 64,
            "opening": item["opening"],
            "snapshot": item["actor"]["step"],
            "parameters": item["actor"]["parameters"],
            "granted_ns": 20 if scope == "initial" else 30,
            "verified_ns": 25 if scope == "initial" else 35,
            "score": {"success": scope == "short_train"},
            "diagnostics": {"attempts": 2, "paired": 1},
            "training_eligible": False,
        }

    monkeypatch.setattr(evaluation, "request", request)
    monkeypatch.setattr(evaluation, "authorize", authorize)
    monkeypatch.setattr(evaluation, "match", lambda left, right: events.append(("match",)))
    monkeypatch.setattr(evaluation, "_turn", turn)
    references = {trial.source: {"earlier": True}} if prior else {}
    pair = evaluation._paired(_run(), actors, snapshots, trial, references, 2)
    assert [event[0] for event in events] == [
        "request",
        "request",
        "authorize",
        *(["match"] if needs_pair else []),
        "turn",
        "turn",
    ]
    assert [event[2] for event in events[:2]] == [5, 6]
    assert pair["outcome"] == "win"
    assert pair["initial"]["snapshot"] == 0
    assert pair["short_train"]["snapshot"] == UPDATES
    assert pair["initial"]["verified_ns"] <= pair["short_train"]["granted_ns"]


def test_pair_stops_after_first_operation_error(monkeypatch):
    trial = SimpleNamespace(
        key="source.key", source="source-a", scenario="pickup", case="coin", layout="clear_path"
    )
    events = []

    def request(run, client, trial, *, actor, generation):
        return {
            "port": client.get("port", "mock-port"),
            "worker": client["worker"],
            "trial": trial,
            "actor": actor,
        }

    def authorize(run, prepared, references):
        for item in prepared:
            item.update(summary={"same": True}, opening="a" * 64)
        events.append("authorize")

    def turn(run, current, scope):
        events.append(scope)
        raise RuntimeError("worker failed")

    monkeypatch.setattr(evaluation, "request", request)
    monkeypatch.setattr(evaluation, "authorize", authorize)
    monkeypatch.setattr(evaluation, "match", lambda *args: events.append("match"))
    monkeypatch.setattr(evaluation, "_turn", turn)
    with pytest.raises(RuntimeError, match="worker failed"):
        evaluation._paired(
            _run(),
            [{"worker": {"index": 0}}, {"worker": {"index": 1}}],
            [{"step": 0}, {"step": UPDATES}],
            trial,
            {},
            0,
        )
    assert events == ["authorize", "initial"]


def test_turn_releases_then_waits_for_result_and_consumes_exact_receipt(monkeypatch):
    current = {"key": "trial.key.0", "port": "worker-0"}
    run = _run()
    events = []
    expected = {"scope": "initial", "key": current["key"]}

    monkeypatch.setattr(
        evaluation,
        "release",
        lambda _run, item: events.append(("release", item["key"])),
    )
    monkeypatch.setattr(
        evaluation,
        "results",
        lambda _run, items: events.append(("results", items[0]["key"])) or ("f" * 64,),
    )

    def consume(_run, item, checksum, scope):
        events.append(("consume", item["key"], checksum, scope))
        return expected

    monkeypatch.setattr(evaluation, "consume_policy", consume)
    row = evaluation._turn(run, current, "initial")
    assert row is expected
    assert events == [
        ("release", "trial.key.0"),
        ("results", "trial.key.0"),
        ("consume", "trial.key.0", "f" * 64, "initial"),
    ]


def test_outcomes_reports_pair_and_group_accounting():
    def side(success, *, attempts, paired, stop, released, final_neutral, reason):
        return {
            "score": {
                "success": success,
                "mistakes": 2,
                "reason": reason,
                "metrics": {"player_damage": 3},
            },
            "diagnostics": {
                "attempts": attempts,
                "paired": paired,
                "stop": stop,
                "released": released,
                "final_neutral": final_neutral,
            },
        }

    rows = [
        {
            "source": "source-a",
            "scene": "pickup",
            "outcome": "win",
            "initial": side(
                False,
                attempts=4,
                paired=3,
                stop="room",
                released=1,
                final_neutral=True,
                reason="timeout",
            ),
            "short_train": side(
                True,
                attempts=5,
                paired=4,
                stop="success",
                released=2,
                final_neutral=False,
                reason="success",
            ),
        },
        {
            "source": "source-b",
            "scene": "pickup",
            "outcome": "tie",
            "initial": side(
                False,
                attempts=2,
                paired=1,
                stop="limit",
                released=0,
                final_neutral=False,
                reason="death",
            ),
            "short_train": side(
                False,
                attempts=3,
                paired=2,
                stop="limit",
                released=1,
                final_neutral=True,
                reason="death",
            ),
        },
    ]
    data = evaluation.outcomes(rows)["pickup"]
    assert data["pairs"] == 2
    assert data["sources"] == 2
    assert data["outcomes"] == {"win": 1, "tie": 1}
    assert data["initial"] == {
        "successes": 0,
        "mistakes": 4,
        "injuries": 6,
        "failures": {"timeout": 1, "death": 1},
        "interactions": 6,
        "paired": 4,
        "stops": {"room": 1, "limit": 1},
        "released_segments": 1,
        "final_neutral": 1,
    }
    assert data["short_train"]["successes"] == 1
    assert data["short_train"]["interactions"] == 8
    assert data["short_train"]["paired"] == 6
    assert data["short_train"]["released_segments"] == 2
    assert data["short_train"]["final_neutral"] == 1


def test_evaluate_requires_distinct_real_initial_and_finished_exports():
    run = _run(
        history={
            "check": {"initial": {"step": 0, "parameters": "same"}},
            "train": {
                "actor": {"step": UPDATES, "parameters": "same"},
                "checkpoint": {"weights": "same"},
                "cursor": {"remaining": 0},
            },
        }
    )
    with pytest.raises(ValueError, match="distinct initial and trained actor exports"):
        evaluation.evaluate(run)


def test_evaluate_requires_complete_update_cursor_and_checkpoint_binding():
    variants = [
        {
            "actor": {"step": 0, "parameters": "trained"},
            "checkpoint": {"weights": "trained"},
            "cursor": {"remaining": 0},
        },
        {
            "actor": {"step": UPDATES, "parameters": "trained"},
            "checkpoint": {"weights": "other"},
            "cursor": {"remaining": 0},
        },
        {
            "actor": {"step": UPDATES, "parameters": "trained"},
            "checkpoint": {"weights": "trained"},
            "cursor": {"remaining": 1},
        },
    ]
    for finished in variants:
        run = _run(
            history={"check": {"initial": {"step": 0, "parameters": "initial"}}, "train": finished}
        )
        with pytest.raises(ValueError, match="distinct initial and trained actor exports"):
            evaluation.evaluate(run)


def test_evaluate_counts_only_two_policy_workers_and_persists_each_pair(tmp_path, monkeypatch):
    trial = SimpleNamespace(
        source="source-a", scenario="pickup", case="coin", layout="clear_path", key="source.key"
    )
    run = _run(
        directory=tmp_path,
        plan={"policy": [trial]},
        history={
            "check": {"initial": {"step": 0, "parameters": "initial"}},
            "train": {
                "actor": {"step": UPDATES, "parameters": "trained"},
                "checkpoint": {"weights": "trained"},
                "cursor": {"remaining": 0},
            },
        },
    )

    @contextmanager
    def fake_team(_run):
        yield [], [{"worker": {"index": 0}}, {"worker": {"index": 1}}]

    def side():
        return {
            "score": {
                "success": False,
                "mistakes": 0,
                "reason": "timeout",
                "metrics": {},
            },
            "diagnostics": {
                "attempts": 1,
                "paired": 0,
                "stop": "limit",
                "released": 0,
                "final_neutral": False,
            },
        }

    pair = {
        "source": trial.source,
        "scene": trial.scenario,
        "outcome": "tie",
        "initial": side(),
        "short_train": side(),
    }
    writes = []
    monkeypatch.setattr(evaluation, "team", fake_team)

    def paired(_run, _actors, _snapshots, _trial, references, _number):
        references[trial.source] = {"matched": True}
        return pair

    monkeypatch.setattr(evaluation, "_paired", paired)
    monkeypatch.setattr(evaluation, "publish", lambda path, data: writes.append((path, data)))
    monkeypatch.setattr(evaluation, "digest", lambda data: "e" * 64)
    report = evaluation.evaluate(run)
    assert len(writes) == 1
    assert writes[0][0] == tmp_path / "pair-00.json"
    assert writes[0][1] is pair
    assert report["pairs"] == 1
    assert report["sources"] == 1
    assert report["outcomes"] == {"tie": 1}
    assert report["training_eligible"] is False


def test_evaluate_rejects_foreign_initial_checkpoint_before_deployment():
    run = _run(
        history={
            "check": {"initial": {"step": 1, "parameters": "initial"}},
            "train": {
                "actor": {"step": UPDATES, "parameters": "trained"},
                "checkpoint": {"weights": "trained"},
                "cursor": {"remaining": 0},
            },
        }
    )

    with pytest.raises(ValueError, match="distinct initial and trained actor exports"):
        evaluation.evaluate(run)
