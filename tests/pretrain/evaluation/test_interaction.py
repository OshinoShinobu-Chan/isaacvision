"""Offline counterexamples for J835's pre-effect collision notices."""

from copy import deepcopy

import pytest

from isaacvision.pretrain.evaluation.interaction import evaluate


def _row(x, key, *variants, keys=0, golden=False):
    entities = [
        dict(
            type=5,
            variant=v,
            subtype=1,
            price=0,
            init_seed=100 + v,
            x=120.0,
            y=0.0,
            animation=1,
            collision=4,
            dead=0,
        )
        for v in variants
    ]
    return dict(
        audit=dict(entities=entities, notices=[]),
        info=dict(received=key, state=dict(x=x, y=0.0)),
        hud=dict(keys=keys, coins=0, golden_key=golden),
    )


def _notice(v):
    return dict(kind=38, source_type=1, target_type=5, target_variant=v, target_seed=100 + v)


def _pickup():
    rows = [_row(n, 8, 20, 30) for n in (0, 48, 100, 108, 116)]
    rows[2]["audit"]["notices"] = [_notice(20), _notice(20)]
    for row in rows[2:]:
        row["audit"]["entities"][0].update(dead=1, animation=2, collision=0)
        row["hud"]["coins"] = 1
    rows[-1]["audit"]["entities"].pop(0)
    rows[-1]["info"]["received"] = 0
    return rows


def test_pickup_requires_confirmed_contact_with_the_requested_object():
    rows = _pickup()
    score = evaluate("coin", rows)
    assert score["success"] and score["completed"] == 2 and score["recovery"] == 2
    assert [ev["kind"] for ev in score["events"]] == ["contact", "pickup"]
    assert score["metrics"]["contacts"] == 2
    assert evaluate("key", rows)["mistakes"] == 1
    assert not evaluate("coin", rows[:2])["success"]
    for altered in ({"dead": 0}, {"collision": 4}, {"animation": 1}, {"init_seed": 0}):
        copy = deepcopy(rows)
        copy[2]["audit"]["entities"][0].update(altered)
        assert not evaluate("coin", copy)["success"]
    rows[2]["audit"]["notices"] = [_notice(30)]
    assert not evaluate("coin", rows)["success"]


def test_collect_animation_or_hud_alone_cannot_earn_credit():
    rows = _pickup()
    rows[2]["hud"]["coins"] = 0
    assert not evaluate("coin", rows)["success"]
    rows = _pickup()
    rows[2]["audit"]["entities"][0].update(rows[1]["audit"]["entities"][0])
    assert not evaluate("coin", rows)["success"]
    rows = _pickup()
    rows[3]["audit"]["notices"] = [_notice(30)]
    for row in rows[3:]:
        row["audit"]["entities"][-1].update(dead=1, animation=2, collision=0)
        row["hud"]["keys"] = 1
    assert not evaluate("coin", rows)["success"]


@pytest.mark.parametrize("golden", [False, True])
def test_open_same_chest_requires_matching_key_payment_and_animation(golden):
    case = "golden_key_only" if golden else "ordinary_key"
    rows = [_row(0, 0, 60, keys=int(not golden), golden=golden), _row(100, 8, 60, golden=golden)]
    final = rows[-1]["audit"]
    final["notices"] = [_notice(60), _notice(60)]
    final["entities"][0].update(subtype=0, animation=3)
    final["entities"].append(_row(100, 8, 20)["audit"]["entities"][0])
    score = evaluate(case, rows)
    assert score["success"] and score["metrics"] == {"contacts": 2, "attempts": 1, "opened": 1}
    assert score["completed"] == 1
    for altered in ({"subtype": 1}, {"animation": 1}, {"init_seed": 21}):
        copy = deepcopy(rows)
        copy[-1]["audit"]["entities"][0].update(altered)
        assert not evaluate(case, copy)["success"]
    copy = deepcopy(rows)
    copy[-1]["hud"]["keys"] = 1
    assert not evaluate(case, copy)["success"]
    with pytest.raises(ValueError, match="access"):
        evaluate("no_access", rows)


def _pedestal(golden):
    rows = [_row(0, 0, 60, keys=int(not golden), golden=golden), _row(99, 8, 100, golden=golden)]
    audit = rows[-1]["audit"]
    audit["entities"][0].update(
        age=0,
        visible=1,
        subtype=45,
        pickup_state=0,
        spawner=0,
        x=121.0,
        y=-3.0,
        init_seed=503316752,
    )
    audit["notices"] = [
        dict(_notice(v), source_seed=99, tick=70, step=1, ordinal=i)
        for i, v in enumerate((60, 100), start=1)
    ]
    audit["notices"][-1]["target_seed"] = 503316752
    for row in rows:
        row["audit"]["player"] = dict(paper_clip=0, coin_unlock=0, explosive_unlock=0)
    rows.append(deepcopy(rows[-1]))
    rows[-1]["audit"]["entities"][0].update(age=1, x=120.0, y=0.0)
    rows[-1]["audit"]["notices"].clear()
    rows[-1]["info"]["received"] = 0
    return rows


@pytest.mark.parametrize("golden", [False, True])
def test_chest_can_be_replaced_with_a_fresh_pedestal_on_contact(golden):
    rows = _pedestal(golden)
    case = "golden_key_only" if golden else "ordinary_key"
    score = evaluate(case, rows)
    assert score["success"] and score["completed"] == 1
    assert score["metrics"] == {"contacts": 1, "attempts": 1, "opened": 1}
    assert score["events"][-1]["target"] == 160
    assert score["events"][-1]["pedestal"] == 503316752
    assert score["recovery"] == 1
    rows[1]["hud"]["keys"] = 1
    assert not evaluate(case, rows)["success"]


@pytest.mark.parametrize(
    "change",
    [
        {"age": 1},
        {"subtype": 0},
        {"init_seed": 160},
        {"init_seed": 503316751},
        {"x": 180.0},
        {"price": 3},
        {"dead": 1},
        {"visible": 0},
        {"spawner": 1},
        {"variant": 20},
        {"collision": 0},
        {"pickup_state": 1},
    ],
)
def test_a_nearby_or_old_pickup_alone_does_not_certify_an_opening(change):
    rows = _pedestal(True)
    rows[1]["audit"]["entities"][0].update(change)
    assert not evaluate("golden_key_only", rows)["success"]


def test_pedestal_does_not_replace_a_different_chest_or_excuse_inconsistent_notices():
    for key, val in (("source_seed", 12), ("tick", 71), ("target_seed", 199)):
        rows = _pedestal(True)
        rows[1]["audit"]["notices"][-1][key] = val
        assert not evaluate("golden_key_only", rows)["success"]
    for which in (0, 1):
        rows = _pedestal(True)
        rows[which]["audit"]["entities"].append(
            dict(rows[-1]["audit"]["entities"][0], init_seed=444)
        )
        assert not evaluate("golden_key_only", rows)["success"]
    rows = _pedestal(True)
    rows[1]["audit"]["notices"].pop(0)
    assert not evaluate("golden_key_only", rows)["success"]
    rows = _pedestal(True)
    rows[1]["audit"]["entities"].clear()
    assert not evaluate("golden_key_only", rows)["success"]
    rows = _pedestal(True)
    rows[1]["audit"]["player"]["paper_clip"] = 1
    assert not evaluate("golden_key_only", rows)["success"]
    for field, value in (("age", 0), ("x", 240), ("init_seed", 199)):
        rows = _pedestal(True)
        rows[2]["audit"]["entities"][0][field] = value
        assert not evaluate("golden_key_only", rows)["success"]


def test_second_collision_is_not_required_for_an_identified_morph_on_the_last_step():
    rows = _pedestal(True)
    rows[1]["audit"]["notices"].pop()
    assert evaluate("golden_key_only", rows[:2])["completed"] == 1
    rows[1]["audit"]["entities"][0]["init_seed"] = 100
    assert not evaluate("golden_key_only", rows[:2])["success"]


def test_ineffective_attempt_requires_actual_departure_and_no_recontact():
    rows = [_row(x, k, 60) for x, k in ((0, 0), (99, 8), (101, 2), (91, 2), (72, 2), (58, 0))]
    for r in rows[1:3]:
        r["audit"]["notices"] = [_notice(60)]
    score = evaluate("no_access", rows)
    assert score["success"] and score["completed"] == 5 and score["recovery"] == 4
    assert score["metrics"] == {"contacts": 2, "attempts": 1, "opened": 0}
    assert not evaluate("no_access", rows[:5])["success"]
    for i in (0, 1):
        copy = deepcopy(rows)
        for row in copy[3:]:
            if i:
                row["info"]["received"] = 0
            else:
                row["info"]["state"]["x"] = 102
                row["audit"]["entities"][0]["x"] = 200
        assert not evaluate("no_access", copy)["success"]
    rows.append(rows[1])
    assert evaluate("no_access", rows)["reason"] == "repeated_contact"


def test_departure_cannot_be_earned_by_pushing_towards_a_drifting_chest():
    rows = [_row(x, 8, 60) for x in (0, 100, 110, 120, 152)]
    rows[1]["audit"]["notices"] = [_notice(60)]
    for row in rows[2:]:
        row["audit"]["entities"][0]["x"] = 240
    assert not evaluate("no_access", rows)["success"]
