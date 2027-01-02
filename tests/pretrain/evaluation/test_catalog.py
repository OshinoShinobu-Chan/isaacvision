"""Exercise the full recipe and replay independently authored evidence ledgers."""

import json
import tomllib
from copy import deepcopy
from pathlib import Path

import pytest

from isaacvision.pretrain.evaluation.catalog import exercise, resolve, score

_RECIPE = Path(__file__).resolve().parents[3] / "recipes/pretraining.toml"
_SOURCE = ["instance-19", "run-8", "fragment-43"]
_INPUTS = ["W", "A", "S", "D", "Up", "Left", "Down", "Right", "Space", "Ctrl", "Q", "E"]


def test_all_recipe_combinations():
    recipe = tomllib.loads(_RECIPE.read_text())
    cases = layouts = 0
    for scenario in recipe["scenario"]:
        for case in scenario["cases"]:
            cases += 1
            layouts += len(scenario["layout"])
            binding = scenario["name"], case["id"], scenario["evaluator"]
            check = exercise(*binding)
            assert check["positive"] is True, binding
            assert check["negative"] is False, binding
            assert check["rules"]["actions"] == case.get("actions", scenario["actions"])
            assert check["rules"]["max_steps"] == case.get(
                "max_steps", scenario.get("max_steps", recipe["defaults"]["max_steps"])
            ), binding
            bound = resolve(*binding)
            assert callable(bound)
            replay = json.loads(json.dumps(check, allow_nan=False))
            for case_name, expected in (("positive", True), ("negative", False)):
                result = score(*binding, replay["traces"][case_name])
                assert result["success"] is expected
                assert result == check["results"][case_name]
                assert result == bound(replay["traces"][case_name])
    assert len(recipe["families"]) == 6
    assert len(recipe["scenario"]) == 32
    assert (cases, layouts) == (97, 266)


@pytest.mark.parametrize(
    "binding",
    [
        ("invented", "key", "pickup_v1"),
        ("pickup", "invented", "pickup_v1"),
        ("pickup", "key", "chest_v1"),
    ],
)
def test_unknown_or_mismatched_binding(binding):
    assert resolve(*binding) is None
    with pytest.raises(ValueError):
        exercise(*binding)
    with pytest.raises(ValueError):
        score(*binding, {})


def _step(tick, position, *, keys=(), observed=_INPUTS, room="base", floor=1, segment=6):
    return {
        "source": list(_SOURCE),
        "tick": tick,
        "position": position,
        "room": room,
        "floor": floor,
        "segment": segment,
        "valid": True,
        "paired": True,
        "sent": list(keys),
        "queried": list(observed),
        "received": [key for key in keys if key in observed],
        "events": [],
    }


def _event(step, kind, identity, target, payload, order):
    item = {
        "source": list(_SOURCE),
        "tick": step["tick"],
        "order": order,
        "kind": kind,
        "target": target,
        "id": identity,
        "data": payload,
    }
    step["events"].append(item)
    return item


def _ledger(kind, steps, **state):
    steps[0]["visible"] = [{"id": "J", "kind": kind, "position": [0, 3], **state}]
    return {"source": list(_SOURCE), "target": {"id": "J", "kind": kind}, "steps": steps}


def _key_pickup():
    # Deliberately vertical and southward, with different IDs and event order
    # values from the exercise fixtures.
    initial, touch, final = _step(0, [0, 0]), _step(1, [0, 3], keys=["S"]), _step(2, [0, 3])
    _event(touch, "contact", "collider-J", "J", {}, 4)
    _event(
        touch,
        "pickup",
        "pickup-J",
        "J",
        {
            "ground_before": True,
            "ground_after": False,
            "counter": "keys",
            "before": 3,
            "after": 4,
            "cause": "collider-J",
        },
        7,
    )
    trace = _ledger("key", [initial, touch, final])
    initial["visible"].append({"id": "K", "kind": "coin", "position": [4, -4]})
    return trace


def test_independent_pickup_rejects_nearness_wrong_target_and_counter_only():
    binding = "pickup", "key", "pickup_v1"
    trace = _key_pickup()
    assert score(*binding, trace)["success"]
    near = deepcopy(trace)
    near["steps"][1]["position"] = [0, 1]
    assert not score(*binding, near)["success"]
    wrong = deepcopy(trace)
    wrong["steps"][1]["events"][-1]["target"] = "K"
    assert not score(*binding, wrong)["success"]
    swapped = deepcopy(trace)
    swapped["target"]["id"] = "K"
    assert not score(*binding, swapped)["success"]
    counter = deepcopy(trace)
    counter["steps"][1]["events"][-1]["data"]["ground_after"] = True
    assert not score(*binding, counter)["success"]


def test_event_dedup_rejects_conflict_stale_forgery_and_out_of_order():
    binding = "pickup", "key", "pickup_v1"
    trace = _key_pickup()
    touch = trace["steps"][1]["events"]
    touch.extend([deepcopy(touch[0]), deepcopy(touch[1])])
    duplicate = deepcopy(touch[1])
    duplicate.update(id="alternate-notification-id", order=8)
    touch.append(duplicate)
    result = score(*binding, trace)
    assert result["event_counts"] == {"contact": 1, "pickup": 1}
    assert result["deduplicated_notifications"] == 3
    conflicting = deepcopy(trace)
    conflicting["steps"][1]["events"][-1]["data"]["after"] = 5
    assert not score(*binding, conflicting)["success"]
    stale = deepcopy(trace)
    stale["steps"][2]["events"].append(stale["steps"][1]["events"][1])
    assert not score(*binding, stale)["success"]
    forged_source = deepcopy(trace)
    forged_source["steps"][1]["events"][1]["source"][1] = "old-run"
    assert not score(*binding, forged_source)["success"]
    out_of_order = _key_pickup()
    out_of_order["steps"][1]["events"].reverse()
    assert not score(*binding, out_of_order)["success"]


def test_causal_reference_to_same_contact_notification_is_deduplicated():
    binding = "pickup", "key", "pickup_v1"
    trace = _key_pickup()
    touch = trace["steps"][1]["events"]
    touch.insert(1, dict(touch[0], id="second-contact-notification", order=5))
    touch[2]["data"]["cause"] = "second-contact-notification"
    result = score(*binding, trace)
    assert result["event_counts"] == {"contact": 1, "pickup": 1}
    assert result["deduplicated_notifications"] == 1


def test_contact_cannot_borrow_an_unrelated_earlier_movement_receipt():
    binding = "pickup", "key", "pickup_v1"
    trace = _key_pickup()
    trace["steps"][1]["position"] = [0, 1]
    trace["steps"][2]["events"] = [dict(event, tick=2) for event in trace["steps"][1]["events"]]
    trace["steps"][1]["events"] = []
    assert not score(*binding, trace)["success"]


def test_no_effect_starts_loss_only_after_feedback_and_verifiable_release():
    steps = [
        _step(0, [0, 0]),
        _step(1, [0, 0], keys=["E"]),
        _step(2, [0, 0]),
        _step(3, [0, -3], keys=["W"]),
    ]
    trace = _ledger("bomb", steps, stock=0, golden=False)
    feedback = _event(
        steps[1],
        "no_effect",
        "nothing-spawned",
        "J",
        {"visible": True, "operation": "bomb", "before": 0, "after": 0},
        9,
    )
    binding = "stop_after_no_effect", "bomb", "attempt_stop_resume_v1"
    result = score(*binding, trace)
    assert result["success"]
    assert result["loss_feedback_tick"] == 1
    assert result["loss_start_tick"] == 2
    reordered = deepcopy(trace)
    reordered["steps"][0]["events"] = [dict(feedback, tick=0)]
    reordered["steps"][1]["events"] = []
    assert not score(*binding, reordered)["success"]
    steps[2]["queried"].remove("E")
    assert not score(*binding, trace)["success"]


def test_independent_ctrl_switch_requires_known_release_and_no_drop():
    steps = [_step(0, [0, 0]), _step(1, [0, 0], keys=["Ctrl"]), _step(2, [0, 0])]
    trace = _ledger("active_slot", steps, slot="first", alternate="second")
    _event(steps[2], "switch", "switch-slot", "J", {"before": "first", "after": "second"}, 2)
    binding = "switch_drop", "switch_active", "switch_drop_v1"
    assert score(*binding, trace)["success"]
    _event(steps[2], "drop", "unintended-drop", "J", {}, 3)
    assert not score(*binding, trace)["success"]
    steps[2]["events"].pop()
    steps[2]["queried"].remove("Ctrl")
    assert not score(*binding, trace)["success"]


def test_independent_transition_requires_new_segment_new_control_and_later_movement():
    steps = [
        _step(0, [0, 0]),
        _step(1, [0, 3], keys=["S"]),
        _step(2, [9, 3], room="next", floor=2, segment=7),
        _step(3, [9, 1], keys=["W"], room="next", floor=2, segment=7),
    ]
    trace = _ledger("next_floor_exit", steps, available=True)
    steps[2]["window_continues"] = False
    _event(steps[1], "contact", "entry-touch", "J", {}, 4)
    _event(
        steps[1],
        "transition",
        "level-edge",
        "J",
        {"from_room": "base", "to_room": "next", "from_floor": 1, "to_floor": 2},
        5,
    )
    _event(steps[2], "control", "new-controls", "J", {"available": True}, 2)
    binding = "descend", "directed", "descend_recover_v1"
    result = score(*binding, trace)
    assert result["success"]
    assert result["recovery_ticks"] == [3]
    spanning = deepcopy(trace)
    spanning["steps"][2]["window_continues"] = True
    assert not score(*binding, spanning)["success"]
    old = deepcopy(trace)
    old["steps"][2]["segment"] = 6
    assert not score(*binding, old)["success"]
    assert not score(*binding, {**trace, "steps": steps[:-1]})["success"]


def test_purchase_uses_latest_bound_price_and_both_payment_and_acquisition():
    steps = [
        _step(0, [0, 0]),
        _step(1, [0, 1], keys=["S"]),
        _step(2, [0, 3], keys=["S"]),
    ]
    trace = _ledger(
        "coin_offer",
        steps,
        displayed=True,
        label_for="J",
        price=5,
        stock=6,
        unit="coins",
        item="boots",
    )
    steps[1]["offer"] = {"target": "J", "displayed": True, "price": 3, "stock": 6, "unit": "coins"}
    _event(steps[2], "contact", "offer-touch", "J", {}, 2)
    payment = _event(
        steps[2],
        "buy",
        "offer-paid",
        "J",
        {
            "price": 3,
            "before": 6,
            "after": 3,
            "unit": "coins",
            "item": "boots",
            "acquisition": True,
            "available_before": True,
            "available_after": False,
            "cause": "offer-touch",
        },
        6,
    )
    binding = "buy_or_pass", "affordable", "purchase_or_pass_v1"
    assert score(*binding, trace)["success"]
    wrong_label = deepcopy(trace)
    wrong_label["steps"][1]["offer"]["target"] = "neighbour"
    assert not score(*binding, wrong_label)["success"]
    wrong_contact = deepcopy(trace)
    wrong_contact["steps"][2]["events"][-1]["data"]["cause"] = "neighbour-touch"
    assert not score(*binding, wrong_contact)["success"]
    payment["data"]["acquisition"] = False
    assert not score(*binding, trace)["success"]


def test_again_requires_intervening_settlement_and_accepts_visible_failure_then_departure():
    steps = [
        _step(0, [0, 0]),
        _step(1, [0, 3], keys=["S"]),
        _step(2, [0, 3]),
        _step(3, [0, 1], keys=["W"]),
        _step(4, [0, 3], keys=["S"]),
        _step(5, [0, 0], keys=["W"]),
    ]
    trace = _ledger("machine", steps, stock=4, cost=1)
    _event(steps[1], "contact", "first-touch", "J", {}, 1)
    _event(
        steps[1],
        "contribution",
        "first-payment",
        "J",
        {"before": 4, "after": 3, "unit": "coins"},
        2,
    )
    _event(steps[2], "settled", "first-finished", "J", {"cause": "first-payment", "ready": True}, 1)
    _event(steps[4], "contact", "second-touch", "J", {}, 3)
    _event(
        steps[4],
        "no_effect",
        "second-refused",
        "J",
        {"operation": "machine", "visible": True, "before": 3, "after": 3},
        4,
    )
    binding = "repeat_or_leave", "again", "interaction_sequence_v1"
    result = score(*binding, trace)
    assert result["success"]
    assert result["event_counts"] == {"contact": 2, "contribution": 1, "settled": 1, "no_effect": 1}
    assert not score("repeat_or_leave", "leave", binding[2], trace)["success"]
    steps[2]["events"].clear()
    assert not score(*binding, trace)["success"]


@pytest.mark.parametrize("direction", ("left", "right", "up", "down"))
def test_geometric_door_side_is_independent_of_direction_label(direction):
    binding = "choose_door", direction, "directed_door_v1"
    trace = exercise(*binding)["traces"]["positive"]
    assert score(*binding, trace)["success"]
    axis = 0 if direction in {"left", "right"} else 1
    center = deepcopy(trace["steps"][0].get("screen_center", [0, 0]))
    wrong = deepcopy(trace)
    flip = {"A": "D", "D": "A"} if axis == 0 else {"W": "S", "S": "W"}
    for step in wrong["steps"]:
        step["position"][axis] = 2 * center[axis] - step["position"][axis]
        for field in ("sent", "received"):
            step[field] = [flip.get(key, key) for key in step[field]]
    for obj in wrong["steps"][0]["visible"]:
        obj["position"][axis] = 2 * center[axis] - obj["position"][axis]
    assert not score(*binding, wrong)["success"]


def test_door_direction_is_screen_relative_when_initial_move_is_opposite():
    steps = [
        _step(0, [7, 13]),
        _step(1, [9, 15], keys=["D", "S"]),
        _step(2, [10, 10], room="next", segment=7),
    ]
    trace = _ledger("door", steps, position=[9, 15], direction="left", state="open")
    steps[0]["screen_center"] = [15, 15]
    steps[0]["visible"].append(
        {"id": "K", "kind": "door", "position": [21, 15], "direction": "right", "state": "open"}
    )
    steps[2]["window_continues"] = False
    _event(steps[1], "contact", "left-door-touch", "J", {}, 1)
    change = _event(
        steps[1],
        "transition",
        "left-door-cross",
        "J",
        {"from_room": "base", "to_room": "next", "from_floor": 1, "to_floor": 1},
        2,
    )
    binding = "choose_door", "left", "directed_door_v1"
    assert score(*binding, trace)["success"]
    ambiguous = deepcopy(trace)
    ambiguous["steps"][0]["visible"].append(
        {
            "id": "other-left",
            "kind": "door",
            "position": [9, 16],
            "direction": "left",
            "state": "open",
        }
    )
    assert not score(*binding, ambiguous)["success"]
    change["target"] = "K"
    assert not score(*binding, trace)["success"]


def test_red_heart_requires_consistent_hud_and_unambiguous_cause():
    steps = [_step(0, [0, 0]), _step(1, [0, 1], keys=["S"]), _step(2, [0, 3], keys=["S"])]
    trace = _ledger("red_heart", steps, full=False, maximum=6)
    for step, health in zip(steps, (4, 4, 6), strict=True):
        step["hud"] = {"red_health": health, "red_health_max": 6}
    _event(steps[2], "contact", "heart-touch", "J", {}, 4)
    _event(
        steps[2],
        "pickup",
        "heart-taken",
        "J",
        {
            "ground_before": True,
            "ground_after": False,
            "counter": "red_health",
            "before": 4,
            "after": 6,
            "health_before": 4,
            "health_after": 6,
            "cause": "heart-touch",
        },
        7,
    )
    binding = "pickup", "heart_missing", "pickup_v1"
    assert score(*binding, trace)["success"]
    contradictory_alias = deepcopy(trace)
    contradictory_alias["steps"][2]["events"][1]["data"]["health_before"] = 6
    assert not score(*binding, contradictory_alias)["success"]
    for index in range(3):
        contradictory_hud = deepcopy(trace)
        contradictory_hud["steps"][index]["hud"]["red_health"] = 5
        assert not score(*binding, contradictory_hud)["success"]
    misattributed = deepcopy(trace)
    misattributed["steps"][2]["events"][1]["data"]["cause"] = "other-heart-touch"
    assert not score(*binding, misattributed)["success"]


def test_jar_and_full_heart_branches_cannot_forge_hud_capacity_or_outcome():
    binding = "pickup", "heart_jar", "pickup_v1"
    trace = exercise(*binding)["traces"]["positive"]
    assert score(*binding, trace)["success"]
    trace["steps"][1]["hud"]["jar_hearts"] = 0
    assert not score(*binding, trace)["success"]

    binding = "stop_after_no_effect", "pickup", "attempt_stop_resume_v1"
    trace = exercise(*binding)["traces"]["positive"]
    assert score(*binding, trace)["success"]
    trace["steps"][0]["hud"]["red_health"] -= 1
    assert not score(*binding, trace)["success"]


def test_exercise_reports_counterexamples_with_real_but_misattributed_feedback():
    fixtures = [
        ("choose_door", "left", "directed_door_v1", "transition"),
        ("pickup", "heart_missing", "pickup_v1", "pickup"),
        ("buy_or_pass", "buy_coin", "purchase_or_pass_v1", "buy"),
        ("buy_or_pass", "pass_health", "purchase_or_pass_v1", "buy"),
    ]
    for scenario, branch, evaluator, witness in fixtures:
        result = exercise(scenario, branch, evaluator)
        assert result["negative"] is False
        assert any(
            event["kind"] == witness
            for step in result["traces"]["negative"]["steps"]
            for event in step["events"]
        )


@pytest.mark.parametrize(
    ("buy", "leave"), (("buy_coin", "pass_coin"), ("buy_health", "pass_health"))
)
def test_buy_and_pass_share_one_visible_start_but_require_opposite_actions(buy, leave):
    evaluator = "purchase_or_pass_v1"
    bought = exercise("buy_or_pass", buy, evaluator)["traces"]["positive"]
    passed = exercise("buy_or_pass", leave, evaluator)["traces"]["positive"]
    assert bought["target"] == passed["target"]
    assert bought["source"][:2] == passed["source"][:2]
    assert bought["source"][2] != passed["source"][2]
    assert {k: v for k, v in bought["steps"][0].items() if k != "source"} == {
        k: v for k, v in passed["steps"][0].items() if k != "source"
    }
    assert not score("buy_or_pass", buy, evaluator, passed)["success"]
    assert not score("buy_or_pass", leave, evaluator, bought)["success"]


def test_affordability_contrast_only_changes_one_price():
    evaluator = "purchase_or_pass_v1"
    affordable = exercise("buy_or_pass", "affordable", evaluator)["traces"]["positive"]
    expensive = exercise("buy_or_pass", "over_budget", evaluator)["traces"]["positive"]
    assert affordable["source"][:2] == expensive["source"][:2]
    assert affordable["target"] == expensive["target"]
    baseline, changed = affordable["steps"][0], expensive["steps"][0]
    assert changed["offer"]["price"] > changed["offer"]["stock"] >= baseline["offer"]["price"]
    changed["visible"][0]["price"] = baseline["visible"][0]["price"]
    changed["offer"]["price"] = baseline["offer"]["price"]
    changed["source"] = baseline["source"]
    assert changed == baseline


@pytest.mark.parametrize("branch", ("directed", "undirected"))
def test_descend_accepts_192_actions_but_rejects_193(branch):
    binding = "descend", branch, "descend_recover_v1"
    trace = exercise(*binding)["traces"]["positive"]
    steps = trace["steps"]
    while len(steps) < 193:
        previous = deepcopy(steps[-1])
        steps.append(dict(previous, tick=len(steps), sent=[], received=[]))
    assert score(*binding, trace)["elapsed_steps"] == 192
    steps.append(dict(steps[-1], tick=193))
    assert not score(*binding, trace)["success"]
