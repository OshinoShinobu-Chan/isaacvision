from copy import deepcopy
from hashlib import blake2b

import numpy as np
import pytest
from PIL import Image

from isaacvision.config import DEFAULT_CONFIG, load_config
from isaacvision.pretrain.scenario.recipe import load_recipe
from isaacvision.pretrain.scenario.schedule import schedule
from isaacvision.pretrain.teacher import competition
from isaacvision.pretrain.teacher.competition import (
    _check_origin,
    _check_pair,
    _names,
    _pair,
    collect_pairs,
    replay_pairs,
)

CFG = load_config(DEFAULT_CONFIG)
RECIPE = load_recipe(CFG.pretrain.recipe)
PLAN = schedule(RECIPE, CFG.pretrain)


def test_same_registered_start_is_required_and_both_sides_must_be_swapped():
    t = PLAN["selection"][0]
    teachers = t.binding(RECIPE)[1].teachers
    first = _names(t, teachers, 0, 0)
    assert len(first) == 2
    assert _names(t, teachers, 1, 7) == first[::-1]
    assert _names(t, teachers, 2, 8) == first
    assert set(first) == set(teachers) and first[0] != first[1]
    row = dict(group="pickup.coin.clear", summary={"held": 0})
    reference = {}
    assert _check_pair(t, [row, row], reference) == row["group"]
    for variant in (dict(group="chest.golden.clear"), dict(summary={"held": 1})):
        with pytest.raises(ValueError):
            _check_pair(t, [row, dict(row, **variant)], reference)
    with pytest.raises(ValueError):
        _check_pair(t, [dict(row, summary={"held": 1})] * 2, reference)
    with pytest.raises(ValueError, match="substituted"):
        _pair(t, teachers, row["group"], first, [dict(teacher=first[0])] * 2)


def test_continuous_instance_and_private_replica_cannot_be_replaced():
    worker = dict(instance="a", save_id="b")
    _check_origin(dict(worker, run=3), worker, 1)
    for field in ("instance", "save_id", "run"):
        with pytest.raises(ValueError):
            _check_origin(dict(worker, run=3) | {field: "x"}, worker, 1)


def test_openings_compare_each_opponent_and_each_later_contrast_once(monkeypatch):
    from isaacvision.pretrain.scenario import live

    trial = PLAN["selection"][0]
    row = dict(group="pickup.coin.clear", summary={"held": 0})
    reference = {}
    comparisons = []
    compare = live.differences

    def observe(left, right):
        assert left is not right
        comparisons.append((left, right))
        return compare(left, right)

    monkeypatch.setattr(live, "differences", observe)
    _check_pair(trial, [row, deepcopy(row)], reference)
    assert len(comparisons) == 1
    _check_pair(trial, [deepcopy(row) for _ in range(3)], reference)
    assert len(comparisons) == 4
    with pytest.raises(ValueError):
        _check_pair(trial, [dict(row, summary={}), deepcopy(row)], {})


def test_rule_controls_are_outside_the_ranking_and_must_reproduce():
    trial = PLAN["rules"][1]
    teachers = trial.binding(RECIPE)[1].teachers
    names = _names(trial, teachers, 1, 1)
    sides = [dict(teacher=k, qualified=True) for k in names]
    sides[-1].update(qualified=False, score=dict(success=False, timeout=True))
    pair = _pair(trial, teachers, "pickup.coin.clear", names, sides)
    assert pair["teachers"] == list(teachers)
    assert len(pair["sides"]) == 2 and pair["control"]["teacher"] == "inactive_control"
    invalid = deepcopy(sides)
    invalid[-1]["score"]["timeout"] = False
    with pytest.raises(ValueError, match="reference control"):
        _pair(trial, teachers, "pickup.coin.clear", names, invalid)


def test_wrong_partition_or_missing_pairs_fail_before_work(tmp_path):
    for stage, retain, until in (
        ("train", False, 999),
        ("screen", True, 1e12),
        ("handoff", False, 0),
    ):
        with pytest.raises(ValueError):
            collect_pairs(
                CFG, RECIPE, PLAN, tmp_path, stage, bindings={}, deadline=until, retain=retain
            )
    assert not list(tmp_path.iterdir())
    from isaacvision.pretrain.runtime.artifacts import publish

    archive = tmp_path / "selection"
    archive.mkdir()
    publish(
        archive / "matches.json",
        dict(
            complete=True,
            training_eligible=False,
            stage="selection",
            bindings={},
            workers=[{}, {}],
            requested=36,
            pairs=[],
        ),
    )
    with pytest.raises(ValueError, match="incomplete"):
        replay_pairs(CFG, RECIPE, PLAN, tmp_path, "selection", bindings={})


def test_a_retained_wrong_or_missing_rgb_fails_the_whole_replay(tmp_path, monkeypatch):
    from isaacvision.pretrain.runtime.artifacts import publish
    from isaacvision.pretrain.scenario import evidence

    trial = PLAN["selection"][0]
    workers = [
        dict(
            instance=str(i),
            display=f":{i}",
            save_id=str(i),
            prefix=f"test-{i}",
            port=1000 + i,
            index=i,
        )
        for i in range(2)
    ]
    root = tmp_path / "selection"
    root.mkdir()
    group = "pickup.coin.clear"
    frame = np.zeros((480, 854, 3), np.uint8)
    row = dict(
        j=0,
        rgb=blake2b(frame, digest_size=16).hexdigest(),
        checked_ns=4,
        public={},
        info={},
        audit={},
        pixels={},
        hud={"coins": 0},
    )
    monkeypatch.setattr(evidence, "read_hud", lambda rgb: {"coins": 0})
    monkeypatch.setattr(evidence, "visual_start", lambda rgb, hud: {"coin": [20, 14]})
    teachers = trial.binding(RECIPE)[1].teachers
    names = _names(trial, teachers, 0, 0)
    verified = []
    for i in range(2):
        stub = dict(
            teacher=names[i],
            summary={"held": 0},
            group=group,
            decisions=[dict(begin_ns=10 + i * 5)],
            records=[
                dict(
                    row,
                    pixels={"coin": [20, 14]},
                    info=dict(cold_start=True, admission=dict(workers[i], run=2)),
                ),
                dict(row, j=1, checked_ns=12 + i * 5),
            ],
        )
        verified.append(
            dict(
                teacher=names[i],
                score=dict(success=True),
                sha256=publish(root / f"00-{i}.json", stub),
            )
        )
        for j in range(2):
            Image.fromarray(frame).save(root / f"00-{i}-{j:03d}.png")
    monkeypatch.setattr(
        competition,
        "review",
        lambda *args: dict(teacher=args[-1]["teacher"], score=dict(success=True)),
    )
    pair = _pair(trial, teachers, group, names, verified)
    ledger = dict(
        complete=True,
        training_eligible=False,
        stage="selection",
        bindings={},
        workers=workers,
        requested=1,
        pairs=[pair],
        retained=True,
        attempts=dict(started=2, successes=2, unknown=0, completion_rate=1.0),
    )
    publish(root / "matches.json", ledger)

    def replay():
        return replay_pairs(
            CFG, RECIPE, {"selection": (trial,)}, tmp_path, "selection", bindings={}
        )

    assert replay()["complete"]
    with monkeypatch.context() as bad:
        bad.setattr(competition, "review", lambda *_: pytest.fail("read an unbound opponent"))
        from isaacvision.pretrain.runtime.artifacts import canonical

        bad_ledger = deepcopy(ledger)
        bad_ledger["workers"][0]["index"] = False
        (root / "matches.json").write_bytes(canonical(bad_ledger))
        with pytest.raises(ValueError, match="worker index"):
            replay()

        bad_ledger = deepcopy(ledger)
        bad_ledger["pairs"][0]["sides"][0]["sha256"] = None
        (root / "matches.json").write_bytes(canonical(bad_ledger))
        with pytest.raises(ValueError, match="hash"):
            replay()
        (root / "matches.json").write_bytes(canonical(ledger))
    with monkeypatch.context() as bad:
        bad.setattr(evidence, "read_hud", lambda rgb: {"coins": 1})
        with pytest.raises(ValueError, match="RGB"):
            replay()
    with monkeypatch.context() as bad:
        bad.setattr(evidence, "visual_start", lambda rgb, hud: {"coin": [20, 15]})
        with pytest.raises(ValueError, match="RGB"):
            replay()
    missing = root / "00-1-001.png"
    missing.unlink()
    with pytest.raises(ValueError, match="RGB"):
        replay()
    Image.fromarray(frame + 1).save(missing)
    with pytest.raises(ValueError, match="RGB"):
        replay()


def test_stopped_match_counts_both_started_sides_without_inventing_a_score(tmp_path, monkeypatch):
    from contextlib import contextmanager

    from isaacvision.pretrain.runtime.artifacts import read_json

    class _Port:
        def send(self, value):
            pass

    trial = PLAN["selection"][0]
    workers = [dict(instance=k, save_id=k) for k in range(2)]

    @contextmanager
    def clients(*args, **kwargs):
        yield [_Port(), _Port()], workers

    def collect(ports, what, deadline):
        if what == "result":
            raise RuntimeError("interrupted after activation")
        return [
            dict(
                trial=trial.key,
                group="pickup.coin.clear",
                summary={"x": 1},
                evidence=dict(w, run=2),
            )
            for w in workers
        ]

    monkeypatch.setattr(competition, "game_workers", clients)
    monkeypatch.setattr(competition, "collect", collect)
    monkeypatch.setattr(competition, "receive", lambda *args: 0)
    with pytest.raises(RuntimeError, match="interrupted"):
        collect_pairs(CFG, RECIPE, PLAN, tmp_path, "selection", bindings={}, deadline=1e12)
    data = read_json(tmp_path / "selection/matches.json")
    assert data["complete"] is False and data["pending"]["matched"]
    assert data["attempts"] == dict(started=2, successes=0, unknown=2, completion_rate=0)


@pytest.mark.parametrize(
    ("fault", "error"),
    [
        ("summary", "mismatch"),
        ("first", "wrong comparison task"),
        ("second", "wrong comparison task"),
        ("group", "wrong visible group"),
    ],
)
def test_aborted_start_keeps_both_summaries_and_never_dispatches_a_candidate(
    tmp_path, monkeypatch, fault, error
):
    from contextlib import contextmanager

    from isaacvision.pretrain.runtime.artifacts import read_json

    sent = []

    class _Port:
        def send(self, value):
            sent.append(value)

    trial = PLAN["selection"][0]
    workers = [dict(instance=k, save_id=k) for k in range(2)]

    @contextmanager
    def clients(*args, **kwargs):
        yield [_Port(), _Port()], workers

    openings = [
        dict(trial=trial.key, group="pickup.coin.clear", summary={"x": 0}, evidence=dict(w, run=2))
        for w in workers
    ]
    if fault == "summary":
        openings[1]["summary"]["x"] = 1
    elif fault == "group":
        for opening in openings:
            opening["group"] = "chest.golden.clear"
    else:
        openings[("first", "second").index(fault)]["trial"] = "other"
    monkeypatch.setattr(competition, "game_workers", clients)
    monkeypatch.setattr(competition, "collect", lambda *_: openings)
    with pytest.raises(ValueError, match=error):
        collect_pairs(CFG, RECIPE, PLAN, tmp_path, "selection", bindings={}, deadline=1e12)
    data = read_json(tmp_path / "selection/matches.json")
    assert sent == [0, 0]
    assert not data["complete"] and not data["pending"]["matched"]
    assert data["pending"]["openings"] == openings
    assert data["attempts"] == dict(started=0, successes=0, unknown=0, completion_rate=None)


def test_attempt_summary_does_not_remove_a_failure_or_a_missing_opponent():
    data = dict(
        pairs=[dict(sides=[dict(score=dict(success=x)) for x in (True, False)])],
        pending=dict(started=["first"]),
    )
    assert competition._attempts(data) == dict(
        started=3, successes=1, unknown=1, completion_rate=1 / 3
    )


@pytest.mark.parametrize("mismatched", (False, True))
def test_screen_dispatch_callback_only_after_matching_and_before_each_send(
    tmp_path, monkeypatch, mismatched
):
    from contextlib import contextmanager

    from isaacvision.pretrain.runtime.artifacts import read_json

    trial = PLAN["screen"][0]
    workers = [dict(instance=k, save_id=k) for k in range(2)]
    order = []

    class Port:
        def __init__(self, index):
            self.index = index

        def send(self, value):
            order.append(("send", self.index, value))

    @contextmanager
    def clients(*args, **kwargs):
        yield [Port(0), Port(1)], workers

    def openings(*args):
        return [
            dict(
                trial=trial.key,
                group=f"{trial.scenario}.group",
                summary={"x": i if mismatched else 1},
                evidence=dict(worker, run=2),
            )
            for i, worker in enumerate(workers)
        ]

    def acting(*args):
        order.append(("acting",))
        raise TimeoutError("first side never acknowledged")

    monkeypatch.setattr(competition, "game_workers", clients)
    monkeypatch.setattr(competition, "collect", openings)
    monkeypatch.setattr(competition, "receive", acting)
    with pytest.raises(ValueError if mismatched else TimeoutError):
        collect_pairs(
            CFG,
            RECIPE,
            PLAN,
            tmp_path,
            "screen",
            bindings={},
            deadline=1e12,
            account=competition.ScreenAccounting(
                lambda key: order.append(("begin", key)) or 10,
                lambda key: pytest.fail("unexpected result"),
                lambda *args: pytest.fail("unexpected settlement"),
            ),
        )
    assert order[:2] == [("send", 0, 0), ("send", 1, 0)]
    data = read_json(tmp_path / "screen/matches.json")
    if mismatched:
        assert not order[2:]
        assert data["attempts"]["started"] == 0
    else:
        name = _names(trial, trial.binding(RECIPE)[1].teachers, 0, 0)[0]
        assert order[2:] == [("begin", f"{trial.key}.0"), ("send", 0, name), ("acting",)]
        assert data["attempts"] == dict(started=1, successes=0, unknown=1, completion_rate=0)
