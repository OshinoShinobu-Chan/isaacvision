from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest

from isaacvision.pretrain.pipeline import screen as screening
from isaacvision.pretrain.pipeline.screen import intersect
from isaacvision.pretrain.pipeline.session import verify_opening
from isaacvision.pretrain.runtime.artifacts import digest, new_directory, publish, read_json
from isaacvision.pretrain.runtime.budget import Budget, timestamp
from isaacvision.pretrain.scenario.permissions import public_actions
from isaacvision.pretrain.teacher import competition
from isaacvision.pretrain.teacher.ranking import rank
from tests.pretrain.pipeline.test_interruption import ACTION_VERSION, CONFIG, PLAN, RECIPE, ZERO
from tests.pretrain.pipeline.test_publication import _after, _opening
from tests.pretrain.scenario.test_identity import _BASELINE

HANDOFF = dict(
    selected={"one": "primary", "two": "checked"},
    qualified={"one": ["primary", "alternate"], "two": ["checked"]},
    development=["earlier"],
    evidence="a" * 64,
)
SCREEN = dict(
    selected={"one": "alternate", "two": "new"},
    qualified={"one": ["alternate", "primary"], "two": ["new", "checked"]},
    sources=["fresh"],
    passed=True,
)


def test_primary_is_unchanged_and_newly_qualified_candidates_do_not_join():
    before = deepcopy(HANDOFF)
    result = intersect(HANDOFF, SCREEN)
    assert result["selected"] == before["selected"]
    assert result["qualified"] == before["qualified"]
    assert result["backups"] == {"one": ["alternate"], "two": []}
    assert HANDOFF == before and not result["training_eligible"]


@pytest.mark.parametrize("fault", ("primary", "absent", "recycled"))
def test_no_silent_fallback_or_reassignment(fault):
    report = deepcopy(SCREEN)
    if fault == "primary":
        report["qualified"]["one"].remove("primary")
    elif fault == "absent":
        del report["qualified"]["two"]
    else:
        report["sources"].append("earlier")
    with pytest.raises(ValueError):
        intersect(HANDOFF, report)


def test_screen_stops_if_a_group_has_no_qualified_teacher():
    report = rank([], {"one": 1, "two": 1})
    assert not report["passed"]
    with pytest.raises(ValueError, match="did not confirm every registered primary"):
        intersect(HANDOFF, report)


@pytest.mark.parametrize(
    "fault",
    [
        "grade",
        "wrong_score",
        "wrong_steps",
        "bool",
        "float",
        "zero",
        "over",
        "empty_trace",
        "excessive_trace",
        "bad_hash",
        "no_hash",
        "bad_receipt",
        "actor",
        "wrong_opening",
        "replaced_rgb",
        "before_release",
        "wrong_order",
        "string",
    ],
)
def test_screen_settles_only_draws_bound_to_the_matched_start(tmp_path, monkeypatch, fault):
    config = replace(CONFIG, admission=replace(CONFIG.admission, baseline_sha256=_BASELINE))
    trial = next(t for t in PLAN["screen"] if t.case == "coin" and t.layout == "clear_path")
    case = trial.binding(RECIPE)[1]
    group = "pickup.coin.clear"
    plan = {"screen": (trial,)}
    directory = tmp_path / "screen"
    budget = Budget(timestamp(), RECIPE, plan, "screen", ZERO, directory)
    run = SimpleNamespace(
        config=config,
        recipe=RECIPE,
        plan=plan,
        root=tmp_path,
        directory=directory,
        budget=budget,
        guard=budget.check,
        event=lambda *args: None,
        identity={
            "teachers": {"selected": {group: case.teachers[0]}},
            "execution": {"handoff": {}},
        },
    )
    first = _opening(trial)
    proof = first["info"]["admission"]
    worker = dict(instance=proof["instance"], save_id=proof["save_id"])
    summary = verify_opening(config, trial, [first], worker, 0)
    opening = dict(
        trial=trial.key, group=group, summary=summary, evidence=proof, prefix=digest([first])
    )

    @contextmanager
    def clients(*args, **kwargs):
        yield [SimpleNamespace(send=lambda _: None) for _ in range(2)], [worker, worker]

    def messages(ports, tag, deadline, *, on_receive=None):
        if tag == "opening":
            return [opening, opening]
        sides = []
        for index, teacher in enumerate(case.teachers):
            goal = dict(case.public_goal)
            trace = dict(
                trial=trial.manifest(),
                summary=summary,
                kind="teacher",
                teacher=teacher,
                group=group,
                goal=goal,
                allowed=list(public_actions(goal)),
                baseline=_BASELINE,
                actions=ACTION_VERSION,
                goal_ready_ns=1006 if index == 0 else 1030,
                records=[first, _after(first, first, 1, 0)],
                decisions=[
                    dict(source=0, suggested=0, rgb=first["rgb"], begin_ns=1006, end_ns=1007)
                ],
            )
            if index:
                row = trace["records"][1]
                info = row["info"]
                for name in ("selected_ns", "dispatched_ns", "response_ns", "ready_ns"):
                    info[name] += 25
                for name in ("observed_ns", "ready_ns"):
                    row["public"][name] += 25
                row["checked_ns"] += 25
                trace["decisions"][0].update(begin_ns=1030, end_ns=1031)
            else:
                if fault == "bad_receipt":
                    trace["records"][1]["info"]["source_tick"] = -1
                elif fault == "wrong_opening":
                    trace["records"] = deepcopy(trace["records"])
                    trace["records"][0]["info"]["admission"]["save_id"] = "9" * 64
                elif fault == "replaced_rgb":
                    trace["records"][0] = dict(first, rgb="b" * 32)
                    trace["decisions"][0]["rgb"] = "b" * 32
                elif fault == "actor":
                    trace["teacher"] = case.teachers[1]
                elif fault == "string":
                    trace["decisions"] = "a"
                elif fault in ("empty_trace", "excessive_trace"):
                    count = 0 if fault == "empty_trace" else case.max_steps + 1
                    trace["decisions"] *= count
                    trace["records"] = [first, *trace["records"][1:] * count]
            checksum = publish(directory / f"00-{index}.json", trace)
            sides.append(
                dict(
                    teacher=teacher,
                    score=dict(steps=1, success=False),
                    sha256=checksum,
                    qualified=False,
                )
            )
            on_receive(index)
        sides[0]["score"]["steps"] = {
            "wrong_steps": 2,
            "bool": True,
            "float": 1.0,
            "zero": 0,
            "over": 97,
            "empty_trace": 0,
            "excessive_trace": case.max_steps + 1,
        }.get(fault, 1)
        if fault in ("bad_hash", "no_hash"):
            sides[0]["sha256"] = None if fault == "no_hash" else "a" * 64
        return sides

    monkeypatch.setattr(competition, "game_workers", clients)
    grants = iter(
        [1008 if fault == "before_release" else 1004, 1018 if fault == "wrong_order" else 1028]
    )
    monkeypatch.setattr("isaacvision.pretrain.runtime.budget.timestamp", lambda: budget._epoch)
    monkeypatch.setattr("isaacvision.pretrain.runtime.budget.monotonic_ns", lambda: next(grants))
    monkeypatch.setattr(competition, "collect", messages)
    monkeypatch.setattr(competition, "receive", lambda *args: 0)

    def review(config, trace, scorer, rows):
        assert budget.totals()["steps"] == 2
        return dict(
            teacher=trace["teacher"],
            score=dict(steps=1, success=fault == "wrong_score"),
            qualified=False,
        ), {}

    monkeypatch.setattr(competition, "review_projection", review)
    with pytest.raises(ValueError, match="primary" if fault == "grade" else None):
        screening.screen(run)
    keys = {f"{trial.key}.{i}" for i in (0, 1)}
    if fault in ("grade", "wrong_score"):
        assert set(budget.attempts) == keys and not budget.pending
        assert "pending_results" not in budget.record()
        assert budget.totals()["steps"] == 2
    else:
        assert set(budget.pending) == keys and not budget.attempts
        assert budget.record()["pending_results"] == dict.fromkeys(keys)
        assert budget.totals()["steps"] == 0


@pytest.mark.parametrize("replace_file", [None, "matches.json", "00-1.json"])
def test_screen_checks_files_and_replays_only_on_later_admission(
    tmp_path, monkeypatch, replace_file
):
    calls = []
    trial = SimpleNamespace(key="screen.source.one")
    spent = []
    run = SimpleNamespace(
        id="1" * 20,
        root=tmp_path,
        directory=tmp_path / "screen",
        config=object(),
        recipe=object(),
        plan={"screen": [trial]},
        budget=SimpleNamespace(
            deadline=1.0,
            begin=lambda key: spent.append(key),
            reported=lambda key: None,
            finish=lambda *row: spent.append(row),
        ),
        event=lambda *args: None,
        guard=lambda: None,
        identity={"teachers": HANDOFF, "execution": {"handoff": {}}},
        binding="2" * 64,
        history={},
    )

    def collect(config, recipe, plan, directory, stage, *, deadline, bindings, account, progress):
        assert directory == tmp_path and stage == "screen"
        assert not spent
        folder = new_directory(directory, stage)
        sides = [
            dict(
                score=dict(steps=i + 1),
                sha256=publish(folder / f"00-{i}.json", {"side": i}),
                teacher=name,
                qualified=i == 1,
            )
            for i, name in enumerate(("alternate", "primary"))
        ]
        pair = dict(key=trial.key, group="one", sides=sides)
        for i in range(2):
            account.dispatch(f"{trial.key}.{i}")
        for i in range(2):
            account.settle(f"{trial.key}.{i}", i + 1, sides[i]["sha256"])
        progress(0, pair, 0.25)
        matches = dict(pairs=[pair], workers=[], elapsed=0.3, attempts={})
        publish(folder / "matches.json", matches)
        if replace_file:
            (folder / replace_file).write_text("{}")
        return matches

    def replay(config, recipe, plan, directory, stage, *, bindings):
        calls.append(directory / stage)
        return read_json(directory / stage / "matches.json")

    monkeypatch.setattr(screening, "collect_pairs", collect)
    monkeypatch.setattr(screening, "replay_pairs", replay)
    monkeypatch.setattr(screening, "group_weights", lambda recipe: {})
    monkeypatch.setattr(screening, "rank", lambda pairs, weights: SCREEN)
    if replace_file:
        with pytest.raises(ValueError, match="hash"):
            screening.screen(run)
        assert not (run.directory / "teachers.json").exists()
        return
    run.history["screen"] = screening.screen(run)
    assert run.history["screen"]["pairs"] == 1
    assert spent == [
        f"{trial.key}.0",
        f"{trial.key}.1",
        (f"{trial.key}.0", 1, digest({"side": 0})),
        (f"{trial.key}.1", 2, digest({"side": 1})),
    ]
    assert not calls
    assert screening.authorized(run)["selected"] == HANDOFF["selected"]
    assert calls == [run.directory]
    assert not (run.directory / "screen").exists()
    saved = run.history["screen"]["table"]
    run.history["screen"]["table"] = "1" * 64
    with pytest.raises(ValueError, match="untrusted production teacher table"):
        screening.authorized(run)
    run.history["screen"]["table"] = saved
    path = run.directory / "teachers.json"
    altered = read_json(path)
    altered["qualified"]["one"].remove("primary")
    path.unlink()
    publish(path, altered)
    with pytest.raises(ValueError, match="hash"):
        screening.authorized(run)


def test_ineligible_primary_stops_before_reserving_another_pair(tmp_path, monkeypatch):
    begun, completed = [], []
    plan = {"screen": [SimpleNamespace(key="first"), SimpleNamespace(key="next")]}
    run = SimpleNamespace(
        plan=plan,
        root=tmp_path,
        directory=tmp_path / "screen",
        config=object(),
        recipe=object(),
        identity={"teachers": HANDOFF, "execution": {"handoff": {}}},
        guard=lambda: None,
        event=lambda *a: None,
        budget=SimpleNamespace(
            deadline=1.0,
            begin=begun.append,
            reported=lambda key: None,
            finish=lambda *a: completed.append(a),
        ),
    )

    def collect(*args, progress, account, **kwargs):
        run.directory.mkdir(mode=0o700)
        assert not begun
        account.dispatch("first.0")
        account.dispatch("first.1")
        sides = [
            dict(score=dict(steps=2), sha256=str(i) * 64, teacher=name, qualified=i == 0)
            for i, name in enumerate(("alternate", "primary"))
        ]
        for i in range(2):
            account.settle(f"first.{i}", 2, str(i) * 64)
        progress(0, dict(key="first", group="one", sides=sides), 1.0)
        pytest.fail("a failed primary must stop the screen immediately")

    monkeypatch.setattr(screening, "collect_pairs", collect)
    with pytest.raises(ValueError, match="primary"):
        screening.screen(run)
    assert begun == ["first.0", "first.1"]
    assert len(completed) == 2


@pytest.mark.parametrize("dispatch_first", (False, True))
def test_interrupted_screen_reserves_only_the_side_released_to_act(monkeypatch, dispatch_first):
    begun = []
    trial = SimpleNamespace(key="first")
    run = SimpleNamespace(
        plan={"screen": [trial]},
        root=object(),
        config=object(),
        recipe=object(),
        identity={"execution": {"handoff": {}}},
        guard=lambda: None,
        budget=SimpleNamespace(
            deadline=1,
            begin=begun.append,
            reported=lambda key: None,
            finish=lambda *_: pytest.fail("settled"),
        ),
    )

    def collect(*args, account, **kwargs):
        if dispatch_first:
            account.dispatch("first.0")
        raise TimeoutError("match or first side interrupted")

    monkeypatch.setattr(screening, "collect_pairs", collect)
    with pytest.raises(TimeoutError, match="interrupted"):
        screening.screen(run)
    assert begun == (["first.0"] if dispatch_first else [])
