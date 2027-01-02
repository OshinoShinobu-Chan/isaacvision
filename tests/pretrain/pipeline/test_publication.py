"""Exercise publication across session, admission, budget, progress and frame storage."""

from copy import deepcopy
from dataclasses import replace
from hashlib import blake2b
from types import SimpleNamespace

import numpy as np
import pytest

from isaacvision.config import DEFAULT_CONFIG, load_config
from isaacvision.gym.bridge.protocol import FRAME_FIELDS, game_seed
from isaacvision.models.worldtoken.actions import ACTION_VERSION, CLASSES
from isaacvision.models.worldtoken.features import goal_vector
from isaacvision.models.worldtoken.spec import FEATURES, RGB
from isaacvision.pretrain.dashboard.preview import goal_name
from isaacvision.pretrain.dashboard.progress import Progress
from isaacvision.pretrain.data.admission import checked_episode, choose, inspect_episode
from isaacvision.pretrain.data.packing import reference
from isaacvision.pretrain.data.pool import FramePool
from isaacvision.pretrain.data.windows import Window
from isaacvision.pretrain.evaluation.replay import adjudicate
from isaacvision.pretrain.pipeline import session
from isaacvision.pretrain.pipeline.production import Cohort, accept
from isaacvision.pretrain.pipeline.screen import intersect
from isaacvision.pretrain.pipeline.session import verify_opening
from isaacvision.pretrain.runtime.artifacts import canonical, digest, publish, read_json
from isaacvision.pretrain.runtime.budget import Budget, timestamp
from isaacvision.pretrain.runtime.registration import _teachers
from isaacvision.pretrain.scenario.permissions import public_actions
from isaacvision.pretrain.scenario.recipe import load_recipe
from isaacvision.pretrain.scenario.schedule import schedule
from isaacvision.pretrain.teacher import qualification
from isaacvision.pretrain.teacher import rollout as teacher_rollout
from isaacvision.pretrain.teacher.handoff import project_reviewed
from isaacvision.pretrain.teacher.live import VERSION, snapshot
from isaacvision.pretrain.teacher.rollout import observation_digest, review
from tests.pretrain.evaluation.test_live import _row
from tests.pretrain.scenario.test_identity import _BASELINE, _DETOUR, _layout, _records
from tests.pretrain.teacher.test_qualification import _matches


def _opening(trial):
    row = _records(_DETOUR)[0]
    placement = trial.placement
    seed = game_seed(trial.seed)
    info, audit = row["info"], row["audit"]
    tick = audit["stamp"]["begin"] + placement.settle_ticks
    info["state"] = state = dict(
        {key: info["state"].get(key, 0) for key in FRAME_FIELDS},
        seed=seed,
        tick=tick,
        x=float(placement.x),
        y=float(placement.y),
    )
    row.update(i=state["run"])
    info.update(seed=seed)
    info["admission"].update(seed=seed, tick=tick)
    row["public"].update(tick=tick)
    audit["stamp"].update(tick=tick, locked=tick)
    audit["room"].update(age=tick)
    audit["grid"], audit["doors"] = _layout(False)
    row["pixels"].update(key=None, rocks=[])
    if trial.case == "solo_coin":
        audit["entities"].pop()
    for entity in audit["entities"]:
        name, side = (
            ("coin", placement.side) if entity["variant"] == 20 else ("key", -placement.side)
        )
        screen_x = 214 + side * placement.distance * 26
        row["pixels"][name] = [screen_x, 120]
        entity.update(
            x=float(placement.x + side * placement.distance * 40),
            y=float(placement.y),
            screen_x=float(screen_x),
            age=placement.settle_ticks,
        )
    return row


def _after(before, first, index, action):
    # The score fixture models contact in one synthetic step followed by stopped draws.
    row = _row(index)
    prior = before["info"]
    start = first["info"]["state"]
    coin = first["audit"]["entities"][0]
    clock = dict(run=start["run"], step=index, tick=start["tick"] + index)
    clock["present"] = start["present"] + 2 * index
    ready = first["info"]["ready_ns"] + 20 * index
    state = row["info"]["state"]
    state.update(
        clock,
        seed=start["seed"],
        x=coin["x"],
        y=coin["y"],
        input_tick=clock["tick"],
        received=action,
        interim_received=prior["state"]["received"],
    )
    row["info"].update(
        instance=prior["instance"],
        segment=prior["segment"],
        source_tick=prior["state"]["tick"],
        source_present=prior["state"]["present"],
        source_ready_ns=prior["ready_ns"],
        proposed=action,
        selected=action,
        dispatched=action,
        received=action,
        selected_ns=ready - 10,
        dispatched_ns=ready - 8,
        response_ns=ready - 5,
        ready_ns=ready,
    )
    row["public"].update(clock, coins=1, observed_ns=ready - 3, ready_ns=ready)
    row["hud"]["coins"] = 1
    row["audit"]["player"]["coins"] = 1
    row["audit"]["stamp"].update(clock, locked=start["tick"])
    row["audit"]["entities"] = [
        dict(coin, dead=1, animation=2, collision=0),
        *first["audit"]["entities"][1:],
    ]
    if index == 1:
        row["audit"]["notices"][0].update(target_seed=coin["init_seed"], tick=clock["tick"])
    else:
        row["audit"]["notices"] = []
    return dict(row, pixels={}, checked_ns=ready + 2)


def _screened_run(tmp_path, capacity):
    config = load_config(DEFAULT_CONFIG)
    config = replace(config, admission=replace(config.admission, baseline_sha256=_BASELINE))
    original = load_recipe(config.pretrain.recipe)
    # Keep the registered allocation but use an eight-slot smoke fixture for offline CI.
    limit = capacity - 1
    recipe = replace(
        original,
        digest=digest([original.digest, limit]),
        smoke=replace(original.smoke, max_steps_per_segment=limit),
        scenarios=tuple(
            replace(scene, cases=tuple(replace(case, max_steps=limit) for case in scene.cases))
            for scene in original.scenarios
        ),
    )
    plan = schedule(recipe, config.pretrain)
    frozen = dict(
        baseline=_BASELINE,
        actions=digest(ACTION_VERSION),
        sources=digest({part: [t.manifest() for t in trials] for part, trials in plan.items()}),
    )
    execution = {"handoff": frozen}
    names = {t.scenario: t.binding(recipe)[1].teachers for t in plan["selection"]}

    def matches(stage):
        data = dict(_matches(stage), bindings=frozen)
        for pair in data["pairs"]:
            pair["teachers"] = list(names[pair["scenario"]])
            for name, side in zip(pair["teachers"], pair["sides"], strict=True):
                side["teacher"] = name
        return data

    handoff = None
    for stage in qualification.STAGES:
        handoff = qualification._table(recipe, stage, matches(stage), handoff)
    teachers = _teachers(handoff)
    screened = matches("screen")
    ranking = qualification._table(recipe, "selection", screened, None)["report"]
    identity = dict(execution=execution, teachers=teachers)
    run = SimpleNamespace(
        id="a" * 20,
        stage="train",
        binding=digest(identity),
        identity=identity,
        config=config,
        recipe=recipe,
        plan=plan,
        settings=config.pretrain,
        directory=tmp_path,
    )
    table = dict(
        intersect(teachers, ranking), run=run.id, binding=run.binding, matches=digest(screened)
    )
    run.history = {"screen": {"table": digest(table)}}
    prior = dict(segments=0, steps=0, setup=0, updates=0)
    run.budget = Budget(timestamp(), recipe, plan, run.stage, prior, tmp_path)
    run.guard = run.budget.check
    run.progress = Progress(run)
    return run, table


@pytest.fixture
def rollout(tmp_path):
    with FramePool(8, timeout=1) as pool:
        run, table = _screened_run(tmp_path, pool.capacity)

        def make(partition="train", *, wrong_last_frame=False, wrong_seed=False, short_seal=False):
            case = "coin" if partition == "train" else "solo_coin"
            trial = next(
                t
                for t in run.plan[partition]
                if (t.scenario, t.case, t.layout) == ("pickup", case, "clear_path")
            )
            if wrong_seed:
                other = next(t for t in run.plan[partition] if t.seed != trial.seed)
                trial = replace(trial, seed=other.seed)
            branch = trial.binding(run.recipe)[1]
            ticket = pool.reserve(0, trial.key, branch.max_steps + 1)
            assert ticket is not None
            first = _opening(trial)
            group = f"pickup.{case if partition == 'train' else 'empty'}.clear"
            teacher = table["selected"][group] if partition == "train" else "grid_fsm"
            move = 2 if trial.placement.side < 0 else 8
            actions = [move, 0, 0, 0, 0]
            records = [first]
            for index, action in enumerate(actions, 1):
                records.append(_after(records[-1], first, index, action))
            stored = records[:-1] if short_seal else records
            for index, row in enumerate(stored):
                frame = np.full(RGB, index, dtype=np.uint8)
                row["rgb"] = blake2b(frame, digest_size=16).hexdigest()
                if wrong_last_frame and index == len(records) - 1:
                    frame[0, 0, 0] ^= 1
                pool.writer.put(ticket, index, frame)
            pool.writer.seal(ticket, len(stored))
            goal = dict(branch.public_goal)
            allowed = list(public_actions(goal))
            worker = dict(
                index=ticket.owner,
                instance=first["info"]["instance"],
                save_id=first["info"]["admission"]["save_id"],
            )
            summary = verify_opening(run.config, trial, [first], worker, 0)
            opening = publish(
                tmp_path / f"{trial.key}.opening.json",
                dict(trial=trial.manifest(), records=[first], allowed=allowed),
            )
            request = dict(
                trial=trial,
                key=trial.key,
                role="teacher",
                worker=worker,
                ticket=ticket,
                generation=ticket.generation,
                opening=opening,
                summary=summary,
                first=first,
                selection=dict(teacher=teacher, group=group),
                granted_ns=1004,
            )
            decisions = [
                dict(
                    source=i,
                    rgb=row["rgb"],
                    suggested=action,
                    begin_ns=row["checked_ns"] + 4,
                    end_ns=row["checked_ns"] + 5,
                )
                for i, (row, action) in enumerate(zip(records[:-1], actions, strict=True))
            ]
            trace = dict(
                trial=trial.manifest(),
                group=group,
                teacher=teacher,
                kind="teacher",
                teacher_version=VERSION,
                actions=ACTION_VERSION,
                baseline=_BASELINE,
                goal=goal,
                goal_ready_ns=1006,
                allowed=allowed,
                summary=summary,
                records=records,
                decisions=decisions,
                observations=observation_digest(records),
                snapshots=[snapshot(row, opening=i == 0) for i, row in enumerate(records)],
            )
            trace["score"] = adjudicate(run.config, run.recipe, trial, trace)
            verdict = review(run.config, run.recipe, trial, trace)
            assert verdict["qualified"]
            end = records[-1]["checked_ns"]
            view = first["public"]
            opening_meta = dict(
                instance=worker["instance"][:8],
                generation=ticket.generation,
                segment=view["run"],
                present=view["present"],
                step=0,
                ready_ns=view["ready_ns"],
                scene=trial.scenario,
                goal=goal_name(goal),
                action=None,
                received=None,
                snapshot=None,
                status="opening",
            )
            ledger = dict(
                key=trial.key,
                worker=ticket.owner,
                opening=opening,
                trace=digest(trace),
                times=dict(
                    begin_ns=990,
                    prepare_ns=991,
                    prepared_ns=1003,
                    released_ns=1005,
                    completed_ns=end + 1,
                    stored_ns=end + 2,
                ),
                counts=dict(
                    frames=len(records),
                    review=digest(verdict),
                    preview=dict(
                        index=ticket.owner,
                        generation=ticket.generation,
                        status="accepted",
                        draws=[dict(meta=opening_meta, rgb=first["rgb"])],
                        skipped=len(records) - 1,
                        rejected=0,
                    ),
                ),
            )
            run.budget.begin(trial.key)
            return request, ledger, trace

        yield run, pool, table, make


def _receipt(run, request, ledger, trace):
    key = request["key"]
    assert publish(run.directory / f"{key}.json", trace) == ledger["trace"]
    return publish(run.directory / f"{key}.worker.json", ledger)


def _inspect(run, request, ledger, trace):
    checked = checked_episode(run, request, ledger, trace)
    return *inspect_episode(run, request, ledger, trace, checked), checked.hashes


def _unpublished(pool, request):
    assert pool.stats()["published"] == 0
    with pytest.raises((RuntimeError, ValueError)), pool.read(request["ticket"], 0, 1):
        pytest.fail("an unapproved ticket was readable")


def _rejected(run, pool, request):
    _unpublished(pool, request)
    assert not (run.directory / f"{request['key']}.approval.json").exists()
    assert run.progress.history()["reviewed"] == []


@pytest.mark.parametrize("bad_mask", [False, 4.0])
def test_opening_requires_integer_permissions_before_release(rollout, bad_mask, monkeypatch):
    run, pool, _, make = rollout
    request, _, trace = make()
    allowed = trace["allowed"].copy()
    allowed[allowed.index(bad_mask)] = bad_mask
    path = run.directory / f"{request['key']}.opening.json"
    opening = dict(read_json(path), allowed=allowed)
    path.write_bytes(canonical(opening))
    monkeypatch.setattr(session, "collect", lambda *_: [digest(opening)])
    with pytest.raises(ValueError, match="permissions"):
        session.authorize(run, [dict(request, port=object(), ordinal=0)], {})
    _rejected(run, pool, request)


@pytest.mark.parametrize("partition", ["train", "debug"])
def test_queued_samples_reuse_one_encoding_and_actual_decision_clocks(
    rollout, partition, monkeypatch
):
    from isaacvision.pretrain.data import admission
    from isaacvision.pretrain.runtime import artifacts

    run, pool, _, make = rollout
    request, ledger, trace = make(partition)
    seen, encoded = [], []
    project, encode = teacher_rollout.project_reviewed, admission.encode_episode

    def inspect(data, offset):
        seen.append(("score" in data, "audit" in data["records"][0]))
        return project(data, offset)

    def pack(ticket, projection, **kwargs):
        encoded.append(projection)
        return encode(ticket, projection, **kwargs)

    monkeypatch.setattr(teacher_rollout, "project_reviewed", inspect)
    monkeypatch.setattr(admission, "encode_episode", pack)
    episode, sample, detail = accept(run, pool, request, _receipt(run, request, ledger, trace))
    key = request["key"]
    cohort = Cohort({key: episode}, {key: sample}, {key: detail})
    with monkeypatch.context() as checking:
        checking.setattr(artifacts.json, "loads", lambda *_: pytest.fail("bytes already reviewed"))
        cohort.verify(run.directory)
    assert seen == [(True, True), (False, False)]
    assert encoded == [project_reviewed(trace, 0)]
    assert sample["steps"] is encoded[0]["steps"]
    assert sample["goal"] == dict(request["trial"].binding(run.recipe)[1].public_goal)
    assert sample["allowed"] == list(public_actions(sample["goal"]))
    records, decisions = trace["records"], trace["decisions"]
    received = [row["info"]["received"] for row in records[1:]]
    assert len(received) == len(decisions) == len(episode) == len(records) - 1
    assert sample["evidence_ns"] == records[0]["checked_ns"]
    assert sample["ready_ns"] == trace["goal_ready_ns"]
    assert sample["evidence_ns"] <= sample["ready_ns"] <= decisions[0]["begin_ns"]
    assert sample["deadlines"] == [decision["begin_ns"] for decision in decisions]
    assert [step["label"] for step in sample["steps"]] == [CLASSES[mask] for mask in received]
    assert [step["previous"] for step in sample["steps"]] == [0, *received[:-1]]
    assert [step["counts"][0] for step in sample["steps"]] == [
        row["public"]["coins"] for row in records[:-1]
    ]
    for array in (episode.labels, episode.previous, episode.fields, episode.allowed):
        with pytest.raises(ValueError):
            array.flags.writeable = True


@pytest.mark.parametrize(
    "marker", ["run", "g1", "actions", "sources", "baseline", "table", "projection", "rgb"]
)
def test_queued_cohort_rejects_changed_approval_markers(rollout, marker):
    run, pool, _, make = rollout
    request, worker, trace = make()
    episode, sample, detail = accept(run, pool, request, _receipt(run, request, worker, trace))
    key = request["key"]
    path = run.directory / f"{key}.approval.json"
    approval = read_json(path, expected=detail["approval"])
    approval[marker] = "changed"
    path.write_bytes(canonical(approval))
    with pytest.raises(ValueError, match="wrong evidence hash"):
        Cohort({key: episode}, {key: sample}, {key: detail}).verify(run.directory)


@pytest.mark.parametrize("field", ["owner", "generation", "reserved"])
@pytest.mark.parametrize("substitute", [bool, float])
def test_queued_cohort_binds_exact_slot_and_ticket_types(rollout, field, substitute):
    run, pool, _, make = rollout
    request, worker, trace = make()
    episode, sample, detail = accept(run, pool, request, _receipt(run, request, worker, trace))
    key = request["key"]
    path = run.directory / f"{key}.approval.json"
    approval = read_json(path, expected=detail["approval"])
    if field == "reserved":
        approval[field][0] = substitute(approval[field][0])
    else:
        approval[field] = substitute(approval[field])
    assert approval == read_json(path)
    path.write_bytes(canonical(approval))
    with pytest.raises(ValueError, match="wrong evidence hash"):
        Cohort({key: episode}, {key: sample}, {key: detail}).verify(run.directory)


@pytest.mark.parametrize("tamper", ["late_goal", "wrong_received", "changed_seed"])
def test_queued_cohort_rejects_trace_changes_before_training(rollout, tamper):
    run, pool, _, make = rollout
    request, worker, trace = make()
    episode, sample, detail = accept(run, pool, request, _receipt(run, request, worker, trace))
    key = request["key"]
    if tamper == "late_goal":
        trace["goal_ready_ns"] = sample["deadlines"][0] + 1
    elif tamper == "wrong_received":
        trace["records"][1]["info"]["received"] = 0
    else:
        trace["trial"]["seed"] = float(trace["trial"]["seed"])
    (run.directory / f"{key}.json").write_bytes(canonical(trace))
    with pytest.raises(ValueError, match="wrong evidence hash"):
        Cohort({key: episode}, {key: sample}, {key: detail}).verify(run.directory)


def test_authorized_prefix_is_bound_by_content_and_only_rebuilt_on_replay(rollout, monkeypatch):
    from isaacvision.pretrain.evaluation import replay

    run, pool, _, make = rollout
    request, ledger, trace = make()
    checks = []
    reconstruct = replay.summarize

    def count(*args, **kwargs):
        checks.append(args[1])
        return reconstruct(*args, **kwargs)

    monkeypatch.setattr(replay, "summarize", count)
    monkeypatch.setattr(session, "summarize", count)
    monkeypatch.setattr(session, "collect", lambda *_: [request["opening"]])
    request.update(ordinal=0, port=object())
    session.authorize(run, [request], {})
    checksum = _receipt(run, request, ledger, trace)
    accept(run, pool, request, checksum)
    assert checks == [request["trial"].seed]
    path = run.directory / f"{request['key']}.json"
    assert replay.replay(run.config, run.recipe, run.plan, path) == trace["score"]
    assert checks == [request["trial"].seed] * 2


def test_privacy_review_detects_projection_depending_on_private_fields(rollout, monkeypatch):
    run, pool, _, make = rollout
    request, ledger, trace = make()
    encode = teacher_rollout.project_reviewed

    def leaky(data, offset):
        result = encode(data, offset)
        if "teacher" in data:
            result["steps"][0]["private"] = data["teacher"]
        return result

    monkeypatch.setattr(teacher_rollout, "project_reviewed", leaky)
    with pytest.raises(ValueError, match="private evaluation"):
        accept(run, pool, request, _receipt(run, request, ledger, trace))
    _rejected(run, pool, request)


@pytest.mark.parametrize(
    "change",
    [
        lambda t: t["decisions"][0].update(end_ns=t["records"][1]["info"]["selected_ns"] + 1),
        lambda t: t["decisions"][0].update(suggested=16),
        lambda t: t["decisions"][0].update(source=1),
        lambda t: t.update(goal_ready_ns=t["records"][0]["checked_ns"] - 1),
        lambda t: t["records"][1]["info"].update(received=16),
        lambda t: t["records"][0].update(valid=[True, False, True]),
        lambda t: t["records"][-1]["info"].update(received=8),
        lambda t: t["records"][1]["info"].update(valid=False),
        lambda t: t["records"][1]["info"].update(paired=False),
        lambda t: t["records"][1]["info"].update(dispatched=True),
        lambda t: t["records"][0].pop("rgb"),
        lambda t: t["records"][1].update(j=9),
        lambda t: t["decisions"][0].update(begin_ns=t["decisions"][0]["end_ns"] + 1),
        lambda t: t["allowed"].remove(0),
        lambda t: t["decisions"].extend([t["decisions"][0]] * 95),
        lambda t: t["records"][1]["info"].update(source_ready_ns=10),
        lambda t: t["records"][1]["public"].update(ready_ns=21),
        lambda t: t["decisions"][0].update(source=False),
        lambda t: t["records"][0]["public"].update(coins=1000),
        lambda t: t["records"][1]["public"].update(bombs=100),
        lambda t: t["records"][1]["public"].update(keys=100),
        lambda t: t["decisions"][0].update(begin_ns=float(t["decisions"][0]["begin_ns"])),
        lambda t: t.update(goal_ready_ns=t["decisions"][0]["begin_ns"] + 1),
        lambda t: t["allowed"].append(256),
        lambda t: t["trial"].update(seed=float(t["trial"]["seed"])),
        lambda t: t["records"][-1]["info"].update(next_segment="another:2:1"),
        lambda t: t["records"][-1]["info"].update(transition="room"),
    ],
    ids=(
        "late-deadline",
        "wrong-action",
        "wrong-source",
        "early-goal",
        "bad-receipt",
        "bad-validity",
        "held-at-end",
        "invalid-receipt",
        "unpaired-receipt",
        "noninteger-action-stage",
        "missing-rgb",
        "discontinuous-source",
        "bad-clock-order",
        "no-release-permission",
        "too-many-decisions",
        "stale-source-clock",
        "late-public-view",
        "boolean-source",
        "coin-overflow",
        "bomb-overflow",
        "key-overflow",
        "floating-clock",
        "late-goal",
        "extra-ctrl",
        "floating-seed",
        "foreign-segment",
        "unpaired-transition",
    ),
)
def test_teacher_review_rejects_changed_receipts_before_projection(rollout, change, monkeypatch):
    run, _, _, make = rollout
    request, _, trace = make()
    change(trace)
    trace["score"]["binding"]["record_hash"] = digest(trace["records"])
    monkeypatch.setattr(teacher_rollout, "project_reviewed", lambda *_: pytest.fail("bad receipt"))
    with pytest.raises(ValueError):
        review(run.config, run.recipe, request["trial"], trace)


@pytest.mark.parametrize(
    "goal",
    [
        {"empty": False},
        {"empty": True, "verb": "switch"},
        {"verb": "pickup", "object": "coin", "layout": "detour"},
        {"verb": "pickup", "object": "bomb"},
        {"verb": "drop", "object": "trinket"},
        {"verb": "try_open", "object": "golden_chest"},
        {"verb": "approach", "object": "coin"},
    ],
)
def test_teacher_review_requires_the_registered_public_goal(rollout, goal):
    run, _, _, make = rollout
    request, _, trace = make()
    trace["goal"] = goal
    with pytest.raises(ValueError, match="goal"):
        review(run.config, run.recipe, request["trial"], trace)


@pytest.mark.parametrize("mask", [-1, 0.5, False, 16, 4096])
def test_unapproved_native_receipts_never_become_training_labels(rollout, mask):
    run, pool, _, make = rollout
    request, ledger, trace = make()
    trace["decisions"][0]["suggested"] = mask
    trace["records"][1]["info"].update(
        dict.fromkeys(("proposed", "selected", "dispatched", "received"), mask)
    )
    ledger["trace"] = digest(trace)
    with pytest.raises(ValueError, match="proposal|unregistered key"):
        accept(run, pool, request, _receipt(run, request, ledger, trace))
    _rejected(run, pool, request)


def test_even_a_paired_final_action_must_be_neutral(rollout):
    run, _, _, make = rollout
    request, _, trace = make()
    last = trace["records"][-1]["info"]
    last.update(dict.fromkeys(("proposed", "selected", "dispatched", "received"), 8))
    last["state"]["received"] = trace["decisions"][-1]["suggested"] = 8
    with pytest.raises(ValueError, match="final release"):
        review(run.config, run.recipe, request["trial"], trace)


def test_changed_trace_is_rejected_at_the_worker_receipt_boundary(rollout):
    run, pool, _, make = rollout
    request, ledger, trace = make()
    checksum = _receipt(run, request, ledger, trace)
    (run.directory / f"{request['key']}.json").write_bytes(canonical(dict(trace, forged=True)))
    with pytest.raises(ValueError, match="wrong evidence hash"):
        accept(run, pool, request, checksum)
    _rejected(run, pool, request)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("worker", False),
        ("worker", 0.0),
        ("index", False),
        ("index", 0.0),
        ("generation", True),
        ("generation", 1.0),
        ("frames", 6.0),
    ],
)
def test_numeric_worker_receipts_bind_exact_json_types(rollout, field, value):
    run, pool, _, make = rollout
    request, ledger, trace = make()
    counts = ledger["counts"]
    row = ledger if field == "worker" else counts if field == "frames" else counts["preview"]
    assert value == row[field] and type(value) is not type(row[field])
    row[field] = value
    with pytest.raises(ValueError):
        accept(run, pool, request, _receipt(run, request, ledger, trace))
    _rejected(run, pool, request)


def test_teacher_cannot_append_a_boundary_after_a_valid_release(rollout):
    run, pool, _, make = rollout
    request, ledger, trace = make()
    trace["boundary"] = dict(info=dict(terminated=True, at_ns=ledger["times"]["completed_ns"]))
    ledger["trace"] = digest(trace)
    with pytest.raises(ValueError, match="boundary"):
        review(run.config, run.recipe, request["trial"], trace)
    with pytest.raises(ValueError, match="boundary"):
        accept(run, pool, request, _receipt(run, request, ledger, trace))
    assert request["key"] in run.budget.pending
    _rejected(run, pool, request)


@pytest.mark.parametrize("fault", ["string", "mapping", "short", "bad_receipt", "frames", "role"])
def test_unconfirmed_teacher_steps_stay_reserved(rollout, fault):
    run, pool, _, make = rollout
    request, ledger, trace = make()
    if fault == "string":
        trace["decisions"] = "abcde"
    elif fault == "mapping":
        trace["decisions"] = {"wrong": 1}
    elif fault == "short":
        trace["decisions"].pop()
    elif fault == "bad_receipt":
        trace["records"][1]["info"]["source_tick"] += 1
    elif fault == "frames":
        ledger["counts"]["frames"] -= 1
    else:
        trace["kind"] = "control"
    ledger["trace"] = digest(trace)
    before = run.budget.record()
    with pytest.raises(ValueError):
        accept(run, pool, request, _receipt(run, request, ledger, trace))
    assert run.budget.record() == before
    assert run.budget.totals()["steps"] == 0
    _rejected(run, pool, request)


def test_rejected_teacher_score_keeps_confirmed_interactions(rollout):
    run, pool, _, make = rollout
    request, ledger, trace = make()
    trace["score"]["reason"] = "unverified"
    ledger["trace"] = digest(trace)
    with pytest.raises(ValueError, match="score changed"):
        accept(run, pool, request, _receipt(run, request, ledger, trace))
    assert run.budget.totals()["steps"] == len(trace["decisions"])
    assert not run.budget.pending
    _rejected(run, pool, request)


def test_replay_binds_first_draw_to_the_native_run_even_with_a_new_score_hash(rollout):
    from isaacvision.pretrain.evaluation.replay import replay

    run, _, _, make = rollout
    request, _, trace = make()
    trace["records"][0]["i"] = 99
    trace["score"]["binding"]["record_hash"] = digest(trace["records"])
    path = run.directory / f"{request['key']}.json"
    checksum = publish(path, trace)
    with pytest.raises(ValueError, match=r"record\.i"):
        replay(run.config, run.recipe, run.plan, path, expected=checksum)
    with pytest.raises(ValueError, match=r"record\.i"):
        review(run.config, run.recipe, request["trial"], trace)


def test_reviewed_training_episode_is_readable_only_after_accept(rollout):
    run, pool, table, make = rollout
    request, ledger, trace = make()
    assert choose(run, table, request) == request["selection"]
    _unpublished(pool, request)
    inspected, _, approval, hashes = _inspect(run, request, ledger, trace)
    _rejected(run, pool, request)

    checksum = _receipt(run, request, ledger, trace)
    episode, _, detail = accept(run, pool, request, checksum)
    assert episode.ticket == inspected.ticket == request["ticket"]
    assert episode.scope == "train"
    assert len(episode) == len(trace["decisions"]) == len(hashes) - 1
    np.testing.assert_array_equal(
        episode.labels, [CLASSES[d["suggested"]] for d in trace["decisions"]]
    )
    assert (
        read_json(run.directory / f"{request['key']}.approval.json", expected=detail["approval"])
        == approval
    )
    assert approval["training_eligible"] is True
    assert approval["projection"] == digest(project_reviewed(trace, 0))
    assert approval["opening"] == request["opening"]
    assert approval["instance"] == request["worker"]["instance"]
    assert approval["table"] == digest(table)
    assert approval["g1"] == trace["observations"]
    for field in ("actions", "baseline", "sources"):
        assert approval[field] == run.identity["execution"]["handoff"][field]
    assert run.budget.record()["attempts"][request["key"]]["trace"] == ledger["trace"]
    assert run.progress.history()["reviewed"][0]["scope"] == "train"
    assert not list(run.directory.glob("*.png"))
    with pool.read(episode.ticket, 0, len(episode) + 1) as frames:
        assert [blake2b(frame, digest_size=16).hexdigest() for frame in frames] == hashes
        assert all(not frame.flags.writeable for frame in frames)
    with pytest.raises(ValueError, match="terminal draw"):
        with pool.read(episode.ticket, 0, len(episode) + 1, decisions=len(episode)):
            pytest.fail("the final observation must not be read as a decision")


@pytest.mark.parametrize("field", ["source_tick", "source_present", "dropped"])
def test_bad_iv2_antecedent_cannot_publish_even_with_the_same_public_projection(rollout, field):
    run, pool, _, make = rollout
    request, ledger, trace = make()
    damaged = deepcopy(trace)
    damaged["records"][1]["info"][field] += 1
    assert [row["rgb"] for row in damaged["records"]] == [row["rgb"] for row in trace["records"]]
    assert project_reviewed(damaged, 0) == project_reviewed(trace, 0)
    # Keep both content digests coherent so only independent receipt review can catch this.
    damaged["score"]["binding"]["record_hash"] = digest(damaged["records"])
    verdict = review(run.config, run.recipe, request["trial"], trace)
    ledger["counts"]["review"] = digest(dict(verdict, score=damaged["score"]))
    ledger["trace"] = digest(damaged)
    checksum = _receipt(run, request, ledger, damaged)
    with pytest.raises(ValueError):
        accept(run, pool, request, checksum)
    _rejected(run, pool, request)


@pytest.mark.parametrize(
    "substitution",
    [
        "teacher",
        "group",
        "allowed",
        "instance",
        "observations",
        "baseline",
        "score",
        "approval",
        "summary",
        "seed",
    ],
)
def test_foreign_worker_evidence_cannot_publish_even_with_a_new_digest(rollout, substitution):
    run, pool, table, make = rollout
    request, ledger, trace = make()
    if substitution == "teacher":
        trace["teacher"] = table["backups"][trace["group"]][0]
    elif substitution == "group":
        trace["group"] = "pickup.key.clear"
    elif substitution == "allowed":
        trace["allowed"].append(256)
    elif substitution == "instance":
        trace["records"][0]["info"]["instance"] = "b" * 32
    elif substitution == "summary":
        trace["summary"] = dict(trace["summary"], frames=[])
    elif substitution == "seed":
        trace["trial"]["seed"] += 1
    elif substitution == "score":
        trace["score"]["binding"]["record_hash"] = "3" * 64
    elif substitution == "approval":
        trace["approval"] = {"training_eligible": True}
    else:
        trace[substitution] = "0" * 64
    assert digest(trace) != ledger["trace"]
    ledger["trace"] = digest(trace)
    checksum = _receipt(run, request, ledger, trace)
    with pytest.raises(ValueError):
        accept(run, pool, request, checksum)
    _rejected(run, pool, request)


def test_opening_rejects_a_substituted_seed_at_a_registered_key(rollout, monkeypatch):
    run, pool, _, make = rollout
    request, _, _ = make(wrong_seed=True)
    registered = next(t for t in run.plan["train"] if t.key == request["key"])
    assert registered.seed != request["trial"].seed
    monkeypatch.setattr(session, "collect", lambda *_: [request["opening"]])
    with pytest.raises(ValueError, match="different opening"):
        session.authorize(run, [dict(request, port=object(), trial=registered, ordinal=0)], {})
    _rejected(run, pool, request)


def test_a_replacement_opening_and_consistent_receipts_cannot_publish_after_release(rollout):
    run, pool, _, make = rollout
    request, ledger, trace = make(wrong_seed=True)
    registered = next(t for t in run.plan["train"] if t.key == request["key"])
    first = _opening(registered)
    request.update(
        trial=registered,
        first=first,
        summary=verify_opening(run.config, registered, [first], request["worker"], 0),
        opening=digest(
            dict(trial=registered.manifest(), records=[first], allowed=trace["allowed"])
        ),
    )
    ledger["opening"] = request["opening"]
    checksum = _receipt(run, request, ledger, trace)
    with pytest.raises(ValueError, match="substituted"):
        accept(run, pool, request, checksum)
    _rejected(run, pool, request)


def test_an_unpublished_preview_cannot_approve_a_teacher_episode(rollout):
    run, pool, _, make = rollout
    request, ledger, trace = make()
    ledger["counts"]["preview"].update(draws=[], rejected=1)
    with pytest.raises(ValueError, match="preview ownership"):
        accept(run, pool, request, _receipt(run, request, ledger, trace))
    _rejected(run, pool, request)


@pytest.mark.parametrize("defect", ["wrong_last_frame", "short_seal"])
def test_the_terminal_rgb_must_match_before_settlement_or_publication(rollout, defect):
    run, pool, _, make = rollout
    request, ledger, trace = make(**{defect: True})
    _inspect(run, request, ledger, trace)
    with pytest.raises(ValueError, match="sealed frame hashes"):
        accept(run, pool, request, _receipt(run, request, ledger, trace))
    assert request["key"] in run.budget.pending
    assert run.budget.totals()["steps"] == 0
    _rejected(run, pool, request)


def test_failed_approval_write_does_not_make_the_ticket_readable(rollout):
    run, pool, _, make = rollout
    request, ledger, trace = make()
    path = run.directory / f"{request['key']}.approval.json"
    prior = publish(path, {"existing": True})
    checksum = _receipt(run, request, ledger, trace)
    with pytest.raises((FileExistsError, ValueError)):
        accept(run, pool, request, checksum)
    assert run.budget.totals()["steps"] == len(trace["decisions"])
    assert read_json(path, expected=prior) == {"existing": True}
    with pytest.raises((RuntimeError, ValueError)), pool.read(request["ticket"], 0, 1):
        pytest.fail("a failed approval left a readable frame")
    assert pool.stats()["published"] == 0


def test_explicit_empty_debug_goal_is_forward_only(rollout):
    run, pool, table, make = rollout
    request, ledger, trace = make("debug")
    selection = choose(run, table, request)
    assert selection == {"teacher": "grid_fsm", "group": "pickup.empty.clear"}
    assert selection["group"] not in table["selected"]
    train = replace(request["trial"], partition="train")
    with pytest.raises(ValueError):
        choose(run, table, dict(request, trial=train, key=train.key))

    episode, _, approval, _ = _inspect(run, request, ledger, trace)
    assert trace["goal"] == {"empty": True}
    assert approval["training_eligible"] is False
    _unpublished(pool, request)
    episode, _, detail = accept(run, pool, request, _receipt(run, request, ledger, trace))
    saved = read_json(
        run.directory / f"{request['key']}.approval.json", expected=detail["approval"]
    )
    assert saved["training_eligible"] is False
    windows = (Window(episode.ticket.key, 0, len(episode)),)
    episodes = {episode.ticket.key: episode}
    batch = reference(pool, episodes, windows, scope="debug")
    assert batch.scope == episode.scope == "debug"
    assert len(batch.frames) == len(episode)
    expected_goal = goal_vector({"empty": True})
    assert not np.array_equal(expected_goal, goal_vector({"empty": True}, ready=False))
    np.testing.assert_array_equal(
        batch.fields[:, -FEATURES:], np.broadcast_to(expected_goal, (len(episode), FEATURES))
    )
    with pytest.raises(ValueError, match="foreign"):
        reference(pool, episodes, windows, scope="train")
    assert run.budget.record()["updates"] == []
