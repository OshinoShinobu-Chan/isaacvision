from copy import deepcopy

import pytest

from isaacvision.config import DEFAULT_CONFIG, load_config
from isaacvision.gym.bridge.actions import CTRL
from isaacvision.pretrain.scenario.permissions import permissions, public_actions
from isaacvision.pretrain.scenario.recipe import load_recipe
from isaacvision.pretrain.scenario.schedule import schedule
from isaacvision.pretrain.teacher.live import (
    group_for,
    group_weights,
    snapshot,
    suggest,
)

CFG = load_config(DEFAULT_CONFIG)
RECIPE = load_recipe(CFG.pretrain.recipe)
PLAN = schedule(RECIPE, CFG.pretrain)


def _start(trial):
    p = trial.placement
    x, y = 214, 120
    offset = 26 * p.side * p.distance
    pos = [x + offset, y]
    return {
        "counts": [0, 1, int(trial.case == "ordinary_key")],
        "golden_key": trial.case == "golden_key_only",
        "player": [x, y],
        "coin": pos if p.family == "pickup" else None,
        "key": [x - offset, y] if p.family == "pickup" and trial.case != "solo_coin" else None,
        "golden_chest": pos if p.family == "chest" else None,
        "enemy": pos if p.family == "combat" else None,
        "projectile": [x, y - 60] if p.condition == "threat" else None,
        "primary": "book" if p.family == "ctrl" else "dice",
        "card": p.family == "ctrl",
        "backpack": p.family == "ctrl",
        "rocks": [[162, y], [266, y]] if trial.layout == "detour" else [],
    }


def _simulate(t, name, *, start=None, drop_at=None, change_at=None):
    b = t.binding(RECIPE)[1]
    allowed = permissions(b.actions)
    observations, keys = [start or _start(t)], []
    for i in range(97):
        key = suggest(name, dict(b.public_goal), observations)
        if key is None:
            assert keys[-1] == 0
            return keys
        assert type(key) is int and key in allowed
        keys.append(key)
        obs = deepcopy(observations[-1])
        if i + 1 == drop_at:
            obs["card"] = False
        if i + 1 == change_at:
            obs["counts"][0 if t.case in ("coin", "solo_coin") else 2] += 1
        observations.append(obs)
    pytest.fail("teacher overran 96 decisions")


def test_only_public_hud_and_pixels_reach_the_teacher():
    image = _start(PLAN["selection"][0])
    row = {
        "valid": [True] * 3,
        "public": dict(coins=1, bombs=2, keys=3, run=5, instance="never"),
        "pixels": dict(image, private=True),
        "score": 1,
    }
    public = snapshot(row, opening=True)
    assert public == dict(image, counts=[1, 2, 3])
    coin = row["pixels"]["coin"]
    assert isinstance(coin, list)
    coin[0] = 999
    assert public["coin"][0] != 999
    assert snapshot(row, opening=False) == dict(
        counts=[1, 2, 3], primary="dice", backpack=False, card=False
    )


def test_all_registered_candidates_terminate_with_legal_keys_and_visible_group_coverage():
    weights = group_weights(RECIPE)
    assert len(weights) == 16 and sum(weights.values()) == 24
    for partition in ("selection", "confirmation", "screen", "train"):
        groups = set()
        for t in PLAN[partition]:
            b = t.binding(RECIPE)[1]
            groups.add(group_for(_start(t), dict(b.public_goal)))
            if partition == "selection":
                for name in b.teachers:
                    _simulate(t, name)
        assert groups == set(weights)
    t = PLAN["debug"][0]
    assert group_for(_start(t), {"empty": True}) == "pickup.empty.clear"
    _simulate(t, "grid_fsm")


def test_every_live_authorization_is_a_function_of_the_public_task_alone():
    for trials in PLAN.values():
        for trial in trials:
            branch = trial.binding(RECIPE)[1]
            allowed = public_actions(dict(branch.public_goal))
            assert allowed == permissions(branch.actions)
            assert allowed[0] == 0
            assert set(trial.setup) <= set(allowed)


def test_public_goal_mirror_obstacle_and_hud_revision_are_independent():
    a = PLAN["selection"][0]
    b = next(t for t in PLAN["selection"] if t.source == a.source and t != a)
    aa = _simulate(a, "grid_fsm")
    bb = _simulate(b, "grid_fsm")
    assert {aa[0], bb[0]} == {2, 8}
    flipped = _start(a)
    flipped["coin"], flipped["key"] = flipped["key"], flipped["coin"]
    assert _simulate(a, "grid_fsm", start=flipped) == bb
    assert _simulate(a, "direct_fsm", change_at=9) == [aa[0]] * 9 + [0] * 4
    wall = PLAN["selection"][1]
    assert _simulate(wall, "direct_fsm")[0] in (2, 8)
    assert _simulate(wall, "grid_fsm")[0] in (1, 4)


def test_no_key_and_gold_do_not_route_on_later_random_loot():
    for t in PLAN["selection"]:
        if t.case in ("golden_key_only", "no_access"):
            assert _simulate(t, "grid_fsm", change_at=16) == _simulate(t, "grid_fsm")


def test_slot_candidate_responds_to_the_observed_icon_and_fails_safe():
    t = next(t for t in PLAN["selection"] if t.case == "drop_card")
    for moment in (55, 62, 76):
        keys = _simulate(t, "slot_fsm", drop_at=moment)
        assert keys.count(CTRL) == min(74, moment)
        assert _simulate(t, "timing_fsm", drop_at=moment).count(CTRL) == 68


def test_refuse_ambiguous_target():
    t = PLAN["selection"][0]
    start = _start(t)
    branch = t.binding(RECIPE)[1]
    goal = dict(branch.public_goal)
    with pytest.raises(ValueError):
        group_for(dict(start, coin=None), goal)


def test_prior_rooms_seeds_and_future_feedback_do_not_change_suggestions():
    trial = next(t for t in PLAN["selection"] if t.case == "no_access")
    b = trial.binding(RECIPE)[1]
    goal = dict(b.public_goal)
    visual = _start(trial)
    base = {
        "public": dict(coins=0, bombs=1, keys=0),
        "pixels": visual,
        "valid": [True] * 3,
    }
    altered = dict(
        base,
        outcome="open",
        future={"keys": 8},
        audit={"seed": 0, "loot": ["coin"]},
        info={"last_room": 3},
        public=dict(base["public"], run=42, segment="different", instance="unused"),
    )
    a, z = [snapshot(record, opening=True) for record in (base, altered)]
    assert a == z
    assert group_for(a, goal) == group_for(z, goal) == "chest.none.clear"
    for name in b.teachers:
        assert _simulate(trial, name, start=a) == _simulate(trial, name, start=z)
    altered["pixels"] = dict(visual, golden_key=True)
    golden = snapshot(altered, opening=True)
    assert group_for(golden, goal) == "chest.golden.clear"
    assert _simulate(trial, "grid_fsm", start=a) != _simulate(trial, "grid_fsm", start=golden)
