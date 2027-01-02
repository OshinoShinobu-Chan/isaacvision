from copy import deepcopy
from multiprocessing import Pipe
from types import SimpleNamespace

import pytest

from isaacvision.config import DEFAULT_CONFIG, load_config
from isaacvision.gym.bridge.protocol import DIRECTION_MASK, FRAME_FIELDS, game_seed
from isaacvision.models.worldtoken.actions import ACTION_VERSION
from isaacvision.pretrain.pipeline import session
from isaacvision.pretrain.pipeline import workers as worker_team
from isaacvision.pretrain.pipeline.interruption import failure_interactions
from isaacvision.pretrain.runtime.artifacts import digest, publish
from isaacvision.pretrain.runtime.budget import Budget, timestamp
from isaacvision.pretrain.scenario.permissions import permissions
from isaacvision.pretrain.scenario.recipe import load_recipe
from isaacvision.pretrain.scenario.schedule import schedule

CONFIG = load_config(DEFAULT_CONFIG)
SETTINGS = CONFIG.pretrain
RECIPE = load_recipe(SETTINGS.recipe)
PLAN = schedule(RECIPE, SETTINGS)
ZERO = dict(segments=0, steps=0, setup=0, updates=0)


def _opening(trial, worker, ordinal):
    branch = trial.binding(RECIPE)[1]
    run = ordinal + 2
    info = dict(
        kind="reset",
        instance=worker["instance"],
        segment=f"{worker['instance']}:{run}",
        admission=dict(instance=worker["instance"], save_id=worker["save_id"], run=run),
        ready_ns=10,
        state=dict(
            dict.fromkeys(FRAME_FIELDS, 0),
            run=run,
            step=0,
            tick=25,
            present=100,
            seed=game_seed(trial.seed),
            room=84,
            stage=1,
            character=0,
            controls=1,
        ),
    )
    if ordinal == 0:
        info["cold_start"] = True
    return dict(
        trial=trial.manifest(),
        allowed=list(permissions(branch.actions)),
        records=[dict(j=0, rgb="a" * 32, checked_ns=11, info=info)],
    )


def _steps(records, count):
    journal = []
    first = records[-1]["j"] + 1
    for j in range(first, first + count):
        row = records[-1]
        source = row["info"]
        t = max(100, row["checked_ns"])
        turn = dict(source=j - 1, rgb=row["rgb"], suggested=0, begin_ns=t + 1, end_ns=t + 2)
        old = source["state"]
        state = dict(
            old,
            step=j,
            tick=old["tick"] + 1,
            present=old["present"] + 2,
            input_tick=old["tick"] + 1,
            queried=DIRECTION_MASK,
            interim_queried=DIRECTION_MASK,
            controls=1,
            frozen_renders=0,
            received=0,
            interim_received=0,
            pressed_received=0,
            pressed_queried=0,
            triggered_received=0,
            triggered_queried=0,
        )
        info = dict(
            kind="step",
            state=state,
            instance=source["instance"],
            segment=source["segment"],
            source_ready_ns=source["ready_ns"],
            source_tick=old["tick"],
            source_present=old["present"],
            selected_ns=t + 3,
            dispatched_ns=t + 4,
            response_ns=t + 5,
            ready_ns=t + 6,
            selected=0,
            proposed=0,
            dispatched=0,
            received=0,
            valid=True,
            paired=True,
            intervening_renders=1,
            terminated=False,
            truncated=False,
            dropped=0,
            paused=False,
        )
        journal.append(dict(decision=turn, info=info, terminated=False, truncated=False))
        records.append(dict(j=j, rgb=f"{j:032x}", checked_ns=t + 7, info=info))
    return journal


def _workers(role):
    return [
        dict(
            index=i,
            local=i,
            instance=f"{i:032x}",
            save_id=f"{i:064x}",
            display=f":{i}",
            prefix=f"test-{i}",
            port=1000 + i,
            role=role,
        )
        for i in range(2)
    ]


@pytest.mark.parametrize(
    ("defect", "known"),
    [("incomplete", 3), ("substituted_journal", 0), ("float_permission", 3)],
)
def test_journal_fallback_binds_both_prefixes_to_one_audited_opening(
    tmp_path, monkeypatch, defect, known
):
    checks = []

    def summarize(placement, seed, records, **kwargs):
        checks.append(records)
        return {"admitted": True}

    monkeypatch.setattr(session, "summarize", summarize)
    number, trial = next((i, t) for i, t in enumerate(PLAN["policy"]) if not t.setup)
    key = f"{trial.key}.0"
    workers = _workers("policy")
    publish(tmp_path / "workers.json", dict(workers=workers))
    opening = _opening(trial, workers[0], number)
    publish(tmp_path / f"{key}.opening.json", opening)
    records = deepcopy(opening["records"])
    journal = _steps(records, 96 if defect == "float_permission" else 3)
    allowed = opening["allowed"].copy()
    if defect == "float_permission":
        allowed[0] = float(allowed[0])
    publish(
        tmp_path / f"{key}.json",
        dict(
            trial=trial.manifest(),
            allowed=allowed,
            records=records,
            decisions=[row["decision"] for row in journal],
            kind="policy",
            boundary=None,
            baseline=CONFIG.admission.baseline_sha256,
            summary={"admitted": True},
            actions=ACTION_VERSION,
            training_eligible=False,
            goal=dict(trial.binding(RECIPE)[1].public_goal),
            goal_ready_ns=100,
            stop="limit",
        ),
    )
    if defect == "substituted_journal":
        records[0]["info"]["admission"]["save_id"] = workers[1]["save_id"]
    publish(
        tmp_path / f"{key}.fault.json",
        dict(key=key, records=records[:4], journal=journal[:3], training_eligible=False),
    )
    run = SimpleNamespace(
        config=CONFIG, recipe=RECIPE, plan=PLAN, stage="evaluate", directory=tmp_path
    )
    recorded = dict(pending={key: 100}, attempts={}, updates=[])
    pending = failure_interactions(run, ZERO, recorded)["pending"][key]
    assert pending["confirmed_steps"] == known
    if known:
        assert pending["evidence"]["kind"] == "journal"
    assert checks == [opening["records"]]


@pytest.mark.parametrize(
    ("case", "known", "unknown"),
    [
        ("hud_failure", 77, 19),
        ("forged_receipt", 2, 94),
        ("unpaired", 2, 94),
        ("invalid", 2, 94),
        ("missing_state_field", 2, 94),
        ("float_tick", 2, 94),
        ("impossible_buttons", 2, 94),
        ("different_record", 2, 94),
        ("render_gap", 2, 94),
        ("invalid_source_image", 2, 94),
        ("unconfirmed_source", 2, 94),
        ("early_decision", 2, 94),
        ("early_selection", 2, 94),
        ("late_response", 2, 94),
        ("float_ready", 2, 94),
        ("missed_final_check", 77, 19),
        ("foreign_opening", 0, 96),
        ("symlink", 0, 96),
        ("complete", 96, 0),
        ("contradictory_first_draw", 0, 96),
        ("contradictory_third_draw", 2, 94),
        ("boundary", 3, 0),
        ("matching_boundary", 3, 0),
        ("conflicting_boundary", 2, 94),
    ],
)
def test_failed_interactions_are_a_lower_bound_for_the_registered_dispatched_side(
    tmp_path, monkeypatch, case, known, unknown
):
    monkeypatch.setattr(session, "summarize", lambda *args, **kwargs: {"admitted": True})
    number, trial = next((i, t) for i, t in enumerate(PLAN["policy"]) if not t.setup)
    key = f"{trial.key}.0"
    workers = _workers("policy")
    publish(tmp_path / "workers.json", dict(workers=workers))
    opening = _opening(trial, workers[0], number)
    publish(tmp_path / f"{key}.opening.json", opening)
    records = deepcopy(opening["records"])
    boundary_case = case.endswith("boundary")
    contradictory_draw = case.startswith("contradictory")
    complete = case == "complete" or contradictory_draw
    count = 2 if boundary_case else 96 if complete else 77
    journal = _steps(records, count)
    report = dict(key=key, records=records, journal=journal, training_eligible=False)
    if complete or boundary_case:
        boundary = None
        if boundary_case:
            row = records[-1]
            info = row["info"]
            t = row["checked_ns"]
            decision = dict(source=row["j"], rgb=row["rgb"], suggested=0, begin_ns=t, end_ns=t)
            boundary = dict(
                decision=decision,
                info=dict(
                    kind="close",
                    reason="ending",
                    paired=False,
                    valid=False,
                    terminated=True,
                    truncated=False,
                    selected=0,
                    proposed=0,
                    dispatched=0,
                    source_tick=info["state"]["tick"],
                    source_present=info["state"]["present"],
                    instance=info["instance"],
                    segment=info["segment"],
                    source_ready_ns=info["ready_ns"],
                    selected_ns=t,
                    dispatched_ns=t,
                    response_ns=t,
                    at_ns=t,
                ),
            )
        trace_hash = publish(
            tmp_path / f"{key}.json",
            dict(
                opening,
                records=records,
                decisions=[row["decision"] for row in journal],
                kind="policy",
                boundary=boundary,
                baseline=CONFIG.admission.baseline_sha256,
                summary={"admitted": True},
                actions=ACTION_VERSION,
                training_eligible=False,
                goal=dict(trial.binding(RECIPE)[1].public_goal),
                goal_ready_ns=100,
                stop="ending" if boundary else "limit",
            ),
        )
        if case == "matching_boundary":
            assert boundary is not None
            journal.append(dict(**boundary, terminated=True, truncated=False))
            publish(tmp_path / f"{key}.fault.json", report)
        elif case == "conflicting_boundary":
            journal.extend(_steps(records, 1))
            publish(tmp_path / f"{key}.fault.json", report)
        elif contradictory_draw:
            index = 0 if case == "contradictory_first_draw" else 2
            receipt = journal[index]["info"]
            journal[index]["info"] = dict(receipt, response_ns=receipt["response_ns"] + 1)
            fault_hash = publish(tmp_path / f"{key}.fault.json", report)
    else:
        if case == "hud_failure":
            # The last action has a native receipt, even without a captured draw.
            records.pop()
            journal.append(dict(decision=journal[-1]["decision"], info=None))
        elif case == "forged_receipt":
            journal[2]["info"] = dict(journal[2]["info"], source_tick=-1)
        elif case in ("unpaired", "invalid"):
            journal[2]["info"]["paired" if case == "unpaired" else "valid"] = False
        elif case == "missing_state_field":
            del journal[2]["info"]["state"]["x"]
        elif case == "float_tick":
            journal[2]["info"]["state"]["tick"] = float(journal[2]["info"]["state"]["tick"])
        elif case == "impossible_buttons":
            journal[2]["info"]["state"]["pressed_queried"] = 1 << 30
        elif case == "different_record":
            records[3]["info"] = dict(journal[2]["info"], received=False)
        elif case == "render_gap":
            journal[2]["info"]["intervening_renders"] = 0
        elif case == "invalid_source_image":
            records[2]["rgb"] = journal[2]["decision"]["rgb"] = "not-an-image-digest"
        elif case == "unconfirmed_source":
            records[2]["checked_ns"] = records[2]["info"]["ready_ns"] - 1
        elif case == "early_decision":
            journal[2]["decision"]["begin_ns"] = records[2]["checked_ns"] - 1
        elif case == "early_selection":
            journal[2]["info"]["selected_ns"] = journal[2]["decision"]["end_ns"] - 1
        elif case == "late_response":
            journal[2]["info"]["response_ns"] = journal[2]["info"]["ready_ns"] + 1
        elif case == "float_ready":
            journal[2]["info"]["ready_ns"] = float(journal[2]["info"]["ready_ns"])
        elif case == "missed_final_check":
            del records[-1]["checked_ns"]
        elif case == "foreign_opening":
            records[0]["info"]["admission"]["save_id"] = workers[1]["save_id"]
        if case == "symlink":
            path = tmp_path / "unrelated.json"
            publish(path, report)
            (tmp_path / f"{key}.fault.json").symlink_to(path)
        else:
            publish(tmp_path / f"{key}.fault.json", report)
    publish(tmp_path / f"{trial.key}.1.fault.json", report)

    run = SimpleNamespace(
        config=CONFIG, recipe=RECIPE, plan=PLAN, stage="evaluate", directory=tmp_path
    )
    totals = dict(ZERO, steps=6503)
    recorded = dict(pending={key: 100}, attempts={}, updates=[])
    interactions = failure_interactions(run, totals, recorded)
    assert interactions["settled_steps"] == 6503
    assert interactions["unsettled_confirmed_steps"] == known
    assert interactions["known_steps_lower_bound"] == 6503 + known
    assert interactions["pending_reserved_steps"] == 96
    assert interactions["unconfirmed_steps_upper_bound"] == unknown
    assert set(interactions["pending"]) == {key}
    pending = interactions["pending"][key]
    assert pending["confirmed_steps"] == known
    assert pending["unconfirmed_steps_upper_bound"] == unknown
    if contradictory_draw:
        assert pending["evidence"] is None
        assert pending["evidence_conflict"] == dict(
            trajectory=dict(
                confirmed_steps=96,
                evidence=dict(file=f"{key}.json", sha256=trace_hash, kind="trajectory"),
            ),
            journal=dict(
                confirmed_steps=known,
                evidence=dict(file=f"{key}.fault.json", sha256=fault_hash, kind="journal"),
            ),
        )
    elif case == "conflicting_boundary":
        assert pending["evidence"] is None
        assert set(pending["evidence_conflict"]) == {"trajectory", "journal"}
    else:
        assert (pending["evidence"] is not None) == bool(known)
        assert "evidence_conflict" not in pending
    assert recorded == dict(pending={key: 100}, attempts={}, updates=[])


def _screen_attempt(tmp_path, monkeypatch, *, mode="matched", moving=False):
    monkeypatch.setattr(session, "summarize", lambda *args, **kwargs: {"admitted": True})
    number, trial = next((i, t) for i, t in enumerate(PLAN["screen"]) if bool(t.setup) == moving)
    workers = _workers("teacher")
    summary = {"admitted": True}
    teacher = trial.binding(RECIPE)[1].teachers[0]
    openings = [_opening(trial, worker, number) for worker in workers]
    for opening in openings:
        _steps(opening["records"], len(trial.setup))
    if mode == "foreign":
        openings[1]["records"][0]["info"]["admission"]["run"] += 1
    matched = [
        dict(
            trial=trial.key,
            group="visible.group",
            summary=summary,
            evidence=opening["records"][0]["info"]["admission"],
        )
        for opening in openings
    ]
    if mode == "substituted_draw":
        matched[0]["prefix"] = digest(openings[0]["records"])
        openings[0]["records"][0]["rgb"] = "b" * 32
    bindings = {"baseline": "approved"}
    publish(
        tmp_path / "matches.json",
        dict(
            stage="screen",
            bindings=bindings,
            requested=len(PLAN["screen"]),
            retained=False,
            training_eligible=False,
            workers=workers,
            pairs=[{}] * number,
            pending=dict(
                trial=trial.manifest(),
                started=[teacher] if mode != "undispatched" else [],
                matched=mode != "unmatched",
                openings=matched,
            ),
        ),
    )
    run = SimpleNamespace(
        config=CONFIG,
        recipe=RECIPE,
        plan=PLAN,
        stage="screen",
        directory=tmp_path,
        identity={"execution": {"handoff": bindings}},
    )
    return run, number, trial, teacher, summary, openings


@pytest.mark.parametrize(
    "mode",
    ("matched", "unmatched", "foreign", "undispatched", "extra_boundary", "substituted_draw"),
)
def test_screen_failure_only_recovers_a_dispatched_side_of_a_verified_match(
    tmp_path, monkeypatch, mode
):
    run, number, trial, teacher, summary, openings = _screen_attempt(
        tmp_path, monkeypatch, mode=mode
    )
    for i, opening in enumerate(openings):
        records = opening["records"]
        journal = _steps(records, 2 if mode == "extra_boundary" else 1)
        if mode == "extra_boundary":
            publish(
                tmp_path / f"{number:02d}-{i}.json",
                dict(
                    opening,
                    decisions=[entry["decision"] for entry in journal],
                    kind="teacher",
                    teacher=teacher,
                    boundary={"info": {"terminated": True}},
                    baseline=CONFIG.admission.baseline_sha256,
                    summary=summary,
                    actions=ACTION_VERSION,
                    goal=dict(trial.binding(RECIPE)[1].public_goal),
                    goal_ready_ns=100,
                ),
            )
        publish(
            tmp_path / f"{number:02d}-{i}.fault.json",
            dict(
                trial=trial.manifest(),
                records=records[:2],
                journal=journal[:1],
                teacher=teacher,
                training_eligible=False,
            ),
        )
    key = f"{trial.key}.0"
    recorded = dict(pending={key: 100}, attempts={}, updates=[])
    result = failure_interactions(run, ZERO, recorded)
    known = int(mode in ("matched", "extra_boundary"))
    assert result["unsettled_confirmed_steps"] == known
    assert result["pending_reserved_steps"] == 96
    assert set(result["pending"]) == {key}
    evidence = result["pending"][key]["evidence"]
    if known:
        assert evidence["file"] == f"{number:02d}-0.fault.json"
    else:
        assert evidence is None


@pytest.mark.parametrize(
    ("case", "moving", "fault_steps", "common"),
    [
        ("longer", False, 3, 2),
        ("later_receipt", True, 2, 1),
        ("first_receipt", False, 2, 0),
        ("source_draw", False, 2, 1),
        ("final_draw", False, 2, 1),
        ("short_final_draw", False, 1, 0),
        ("other_preparation", True, 2, 0),
        ("agree", False, 2, None),
        ("missing_final_draw", False, 2, None),
        ("unchecked_final_draw", False, 2, None),
        ("interrupted", False, 1, None),
        ("untrusted_opening", False, 2, None),
    ],
)
def test_screen_reconciles_complete_and_fault_evidence(
    tmp_path, monkeypatch, case, moving, fault_steps, common
):
    run, number, trial, teacher, summary, openings = _screen_attempt(
        tmp_path, monkeypatch, moving=moving
    )
    audited = []

    def summarize(placement, seed, records, **kwargs):
        audited.append(records)
        return summary

    monkeypatch.setattr(session, "summarize", summarize)
    key = f"{trial.key}.0"
    trajectory_file = f"{number:02d}-0.json"
    journal_file = f"{number:02d}-0.fault.json"
    opening = openings[0]
    records = deepcopy(opening["records"])
    turns = _steps(records, 2)
    released = max(100, records[len(trial.setup)]["checked_ns"])
    trajectory_hash = publish(
        tmp_path / trajectory_file,
        dict(
            opening,
            records=records,
            decisions=[entry["decision"] for entry in turns],
            kind="teacher",
            teacher=teacher,
            baseline=CONFIG.admission.baseline_sha256,
            summary=summary,
            actions=ACTION_VERSION,
            goal=dict(trial.binding(RECIPE)[1].public_goal),
            goal_ready_ns=released,
        ),
    )
    records = deepcopy(opening["records"])
    journal = _steps(records, fault_steps)
    if case == "later_receipt":
        journal[1]["info"]["response_ns"] += 1
    elif case == "first_receipt":
        journal[0]["info"]["response_ns"] += 1
    elif case == "source_draw":
        records[-2]["rgb"] = journal[-1]["decision"]["rgb"] = "b" * 32
    elif case in ("final_draw", "short_final_draw", "unchecked_final_draw"):
        records[-1]["rgb"] = "b" * 32
        if case == "unchecked_final_draw":
            del records[-1]["checked_ns"]
    elif case == "other_preparation":
        records[1]["rgb"] = "b" * 32
    elif case == "missing_final_draw":
        records.pop()
    elif case == "interrupted":
        journal.append(dict(decision=turns[-1]["decision"], info=None))
    elif case == "untrusted_opening":
        records[0]["info"]["admission"]["save_id"] = "f" * 64
    journal_hash = publish(
        tmp_path / journal_file,
        dict(
            trial=trial.manifest(),
            records=records,
            journal=journal,
            teacher=teacher,
            training_eligible=False,
        ),
    )
    account = dict(pending={key: released}, attempts={}, updates=[])
    totals = dict(ZERO, steps=17)
    result = failure_interactions(run, totals, account)

    assert result["settled_steps"] == 17
    assert set(result["pending"]) == {key}
    assert account == dict(pending={key: released}, attempts={}, updates=[])
    assert totals == dict(ZERO, steps=17)
    pending = result["pending"][key]
    trajectory = dict(file=trajectory_file, sha256=trajectory_hash, kind="trajectory")
    fault = dict(file=journal_file, sha256=journal_hash, kind="journal")
    reserved = RECIPE.smoke.max_steps_per_segment
    if common is None:
        assert pending == dict(
            confirmed_steps=2,
            reserved_steps=reserved,
            unconfirmed_steps_upper_bound=0,
            evidence=trajectory,
        )
        assert result["known_steps_lower_bound"] == 19
        assert result["unconfirmed_steps_upper_bound"] == 0
    else:
        assert pending == dict(
            confirmed_steps=common,
            reserved_steps=reserved,
            unconfirmed_steps_upper_bound=reserved - common,
            evidence=None,
            evidence_conflict=dict(
                trajectory=dict(confirmed_steps=2, evidence=trajectory),
                journal=dict(confirmed_steps=fault_steps, evidence=fault),
            ),
        )
        assert result["known_steps_lower_bound"] == 17 + common
        assert result["unconfirmed_steps_upper_bound"] == reserved - common
    if case == "agree":
        assert audited == [opening["records"]]
    elif case == "other_preparation":
        assert audited == [opening["records"], records[: 1 + len(trial.setup)]]


@pytest.mark.parametrize("with_journal", [False, True])
def test_a_rejected_result_cannot_be_recovered_as_an_unbound_trace(
    tmp_path, monkeypatch, with_journal
):
    monkeypatch.setattr(session, "summarize", lambda *args, **kwargs: {"admitted": True})
    number, trial = next((i, t) for i, t in enumerate(PLAN["policy"]) if not t.setup)
    key = f"{trial.key}.0"
    workers = _workers("policy")
    publish(tmp_path / "workers.json", dict(workers=workers))
    opening = _opening(trial, workers[0], number)
    start = publish(tmp_path / f"{key}.opening.json", opening)
    records = deepcopy(opening["records"])
    journal = _steps(records, 96)
    trace = dict(
        opening,
        records=records,
        decisions=[item["decision"] for item in journal],
        kind="policy",
        boundary=None,
        baseline=CONFIG.admission.baseline_sha256,
        summary={"admitted": True},
        actions=ACTION_VERSION,
        training_eligible=False,
        goal=dict(trial.binding(RECIPE)[1].public_goal),
        goal_ready_ns=100,
        stop="limit",
    )
    publish(tmp_path / f"{key}.json", trace)
    publish(tmp_path / f"{key}.worker.json", dict(key=key, opening=start, trace=digest(trace)))
    if with_journal:
        publish(
            tmp_path / f"{key}.fault.json",
            dict(key=key, records=records[:3], journal=journal[:2], training_eligible=False),
        )
    budget = Budget(timestamp(), RECIPE, PLAN, "evaluate", ZERO, tmp_path)
    run = SimpleNamespace(
        config=CONFIG,
        settings=SETTINGS,
        recipe=RECIPE,
        plan=PLAN,
        stage="evaluate",
        directory=tmp_path,
        budget=budget,
        guard=budget.check,
    )
    budget.begin(key)
    budget.pending[key] = 100
    assert failure_interactions(run, *budget.snapshot())["unsettled_confirmed_steps"] == 96
    reader, writer = Pipe(duplex=False)
    with reader, writer:
        item = dict(key=key, trial=trial, port=reader)
        writer.send(("result", "f" * 64))
        (claim,) = worker_team.results(run, [item])
        with pytest.raises(ValueError, match="hash"):
            session.received(run, item, claim)
    report = failure_interactions(run, *budget.snapshot())
    known = 2 if with_journal else 0
    assert report["unsettled_confirmed_steps"] == known
    assert report["unconfirmed_steps_upper_bound"] == 96 - known
    assert report["pending_reserved_steps"] == 96
    assert report["pending"][key]["unverified_result"] is True
    if with_journal:
        assert report["pending"][key]["evidence"]["kind"] == "journal"


def test_a_fault_file_prevents_settlement_even_if_a_result_arrives(tmp_path, monkeypatch):
    run, number, trial, teacher, summary, openings = _screen_attempt(tmp_path, monkeypatch)
    key = f"{trial.key}.0"
    stem = f"{number:02d}-0"
    opening = openings[0]
    records = deepcopy(opening["records"])
    journal = _steps(records, 3)
    trace = dict(
        opening,
        records=records[:3],
        decisions=[item["decision"] for item in journal[:2]],
        kind="teacher",
        teacher=teacher,
        baseline=CONFIG.admission.baseline_sha256,
        summary=summary,
        actions=ACTION_VERSION,
        goal=dict(trial.binding(RECIPE)[1].public_goal),
        goal_ready_ns=100,
    )
    checksum = publish(tmp_path / f"{stem}.json", trace)
    publish(
        tmp_path / f"{stem}.fault.json",
        dict(
            trial=trial.manifest(),
            records=records,
            journal=journal,
            teacher=teacher,
            training_eligible=False,
        ),
    )
    budget = Budget(timestamp(), RECIPE, PLAN, "screen", ZERO, tmp_path)
    budget.begin(key)
    budget.pending[key] = 100
    with pytest.raises(ValueError, match="fault"):
        budget.finish(key, 2, checksum)
    report = failure_interactions(run, *budget.snapshot())
    assert report["settled_steps"] == 0
    assert report["pending_reserved_steps"] == 96
    assert report["known_steps_lower_bound"] == 2
    assert report["unconfirmed_steps_upper_bound"] == 94
    assert report["pending"][key]["evidence_conflict"]["journal"]["confirmed_steps"] == 3
