"""Exercise policies on synthetic public views, without a game or a blueprint."""

from copy import deepcopy
from pathlib import Path

import pytest

from isaacvision.gym.bridge.actions import (
    CANDIDATES,
    CTRL,
    ESC,
    MOVE_MASK,
    SHOOT_MASK,
    SPACE,
    E,
    Q,
)
from isaacvision.pretrain.scenario.blueprint import VisibleStart
from isaacvision.pretrain.scenario.recipe import load_recipe
from isaacvision.pretrain.teacher.catalog import VERSION, exercise, resolve

W, A, S, D = 1, 2, 4, 8
UP, LEFT, DOWN, RIGHT = (key << 4 for key in (W, A, S, D))
STEPS = {W: (0, -1), A: (-1, 0), S: (0, 1), D: (1, 0)}
GROUPS = {"move": MOVE_MASK, "shoot": SHOOT_MASK, "Space": SPACE, "Ctrl": CTRL, "Q": Q, "E": E}
RECIPE = Path(__file__).resolve().parents[3] / "recipes" / "pretraining.toml"


def moves(*groups: str) -> tuple[int, ...]:
    bits = sum(GROUPS[group] for group in groups)
    return tuple(action for action in CANDIDATES if action != ESC and action & ~bits == 0)


def view(player=(7, 7), objects=(), blocks=(), **signals) -> VisibleStart:
    hud: dict[str, int | bool | str] = {
        "coins": 0,
        "keys": 0,
        "bombs": 0,
        "golden_key": False,
        "golden_bomb": False,
        "red_hearts": 6,
        "max_red_hearts": 6,
    }
    hud.update(signals)
    return {
        "player": player,
        "objects": tuple(sorted(objects, key=lambda item: (item[2], item[1]))),
        "blocks": tuple(sorted(blocks, key=lambda point: (point[1], point[0]))),
        "signals": hud,
    }


def goal(verb, kind, **extras) -> dict:
    return {"verb": verb, "object": kind, **extras}


def test_full_manifest_candidates_are_distinct_versioned_and_stay_in_authorized_masks():
    # The loader verifies exact recipe coverage; this test intentionally supplies only a
    # featureless public frame and does not assume any constructor's target or geometry.
    entries = load_recipe(RECIPE).manifest("full")["entries"]
    assert isinstance(entries, list)
    assert len(entries) == 266
    assert len({(entry["scenario"], entry["case"]) for entry in entries}) == 97
    assert len({entry["skill"] for entry in entries}) == 32
    names = {name for entry in entries for name in entry["teachers"]}
    assert len(names) == 27
    for entry in entries:
        first, second = map(resolve, entry["teachers"])
        assert first is not second, entry
        allowed = moves(*entry["actions"])
        for candidate in (first, second):
            assert candidate.version == VERSION == "offline_teacher_v2"
            assert resolve(candidate.name) is candidate
            for history in ((), (allowed[-1], 0)):
                snapshot = view()
                before = deepcopy(snapshot), deepcopy(entry["public_goal"])
                action = candidate(snapshot, entry["public_goal"], allowed, history)
                assert type(action) is int and action in allowed, (entry, candidate, action)
                assert candidate(snapshot, entry["public_goal"], allowed[::-1], history) == action
                assert (snapshot, entry["public_goal"]) == before


@pytest.mark.parametrize("name", ["direct_fsm", "grid_fsm"])
def test_pickup_follows_public_goal_and_mirrors_same_inputs(name):
    candidate = resolve(name)
    allowed = moves("move")
    original = view(objects=(("coin", 4, 7), ("key", 10, 7)))
    mirror = view(objects=(("coin", 10, 7), ("key", 4, 7)))
    history = (W, 0)
    assert candidate(original, goal("pickup", "coin"), allowed, history) == A
    assert candidate(original, goal("pickup", "key"), allowed, history) == D
    assert candidate(mirror, goal("pickup", "coin"), allowed, history) == D
    assert candidate(mirror, goal("pickup", "key"), allowed, history) == A
    assert candidate(original, {"empty": True}, allowed, ()) == 0
    assert candidate(view(objects=(("coin", 4, 7),)), {"empty": True}, allowed, ()) == A
    assert candidate(view(objects=(("next_floor_exit", 10, 7),)), {"empty": True}, allowed, ()) == D


def test_grid_plans_around_a_wall_without_entering_the_other_pickup():
    candidate = resolve("grid_fsm")
    player = (3, 6)
    target = (8, 6)
    blocks = {(4, y) for y in range(2, 11)}
    wrong_pickup = (3, 11)
    objects = (("coin", *target), ("key", *wrong_pickup))
    allowed = moves("move")
    history = ()
    for _ in range(20):
        action = candidate(view(player, objects, blocks), goal("pickup", "coin"), allowed, history)
        if player == target:
            assert action == 0
            break
        dx, dy = STEPS[action]
        player = (player[0] + dx, player[1] + dy)
        assert player not in blocks | {wrong_pickup}
        history += (action,)
    else:
        pytest.fail("planned route did not reach the public target")
    assert len(history) > 5
    assert (
        candidate(
            view((3, 6), objects, {(4, y) for y in range(1, 14)}),
            goal("pickup", "coin"),
            allowed,
            (),
        )
        == 0
    )


def test_door_direction_is_edge_relative_and_a_closed_door_is_not_forced():
    candidate = resolve("grid_door_fsm")
    allowed = moves("move")
    both_doors = view((4, 7), (("door", 0, 7), ("door", 14, 7)), door_state="open")
    assert candidate(both_doors, goal("cross", "door", direction="left"), allowed, ()) == A
    assert candidate(both_doors, goal("cross", "door", direction="right"), allowed, ()) == D
    assert candidate(both_doors, goal("cross", "door"), allowed, ()) == 0
    locked = view((1, 7), (("door", 0, 7),), door_state="locked", keys=1)
    assert candidate(locked, goal("cross_if_open", "door", on_failure="leave"), allowed, ()) == D
    assert candidate(locked, goal("unlock_cross", "door", key_limit=1), allowed, ()) == A
    assert (
        candidate(
            locked, goal("approach_if_locked", "door", key_limit=0, on_failure="leave"), allowed, ()
        )
        == 0
    )
    unseen_state = view((1, 7), (("door", 0, 7),), keys=1)
    assert candidate(unseen_state, goal("unlock_cross", "door", key_limit=1), allowed, ()) == 0


@pytest.mark.parametrize("name,gap", [("timing_fsm", 1), ("feedback_fsm", 2)])
def test_repeated_shooting_has_two_rises_with_a_release_in_between(name, gap):
    snapshot = view(objects=(("enemy", 11, 7),))
    candidate = resolve(name)
    allowed = moves("move", "shoot")
    request = goal("fire_twice", "enemy")
    history = ()
    for _ in range(8):
        history += (candidate(snapshot, request, allowed, history),)
    assert history[: gap + 2] == (RIGHT,) + (0,) * gap + (RIGHT,)
    assert not any(history[gap + 2 :])


@pytest.mark.parametrize("name,gap", [("two_stage_fsm", 1), ("feedback_fsm", 2)])
def test_prepare_then_cancel_waits_for_visible_readiness_and_never_fires(name, gap):
    candidate = resolve(name)
    allowed = moves("move", "shoot", "Space")
    request = goal("prepare_cancel", "active_slot")
    enemy = (("enemy", 4, 7),)
    unknown = view(objects=enemy, active_item="blue_candle", active_prepared=False)
    ready = view(
        objects=enemy,
        active_item="blue_candle",
        active_prepared=False,
        active_charge=4,
        active_charge_max=4,
    )
    prepared = view(objects=enemy, active_item="blue_candle", active_prepared=True)
    assert candidate(unknown, request, allowed, ()) == 0
    assert candidate(ready, request, allowed, ()) == SPACE
    assert candidate(ready, request, allowed, (SPACE, 0, 0)) == 0
    history = (SPACE,)
    for _ in range(gap):
        action = candidate(prepared, request, allowed, history)
        assert action == 0
        history += (action,)
    assert candidate(prepared, request, allowed, history) == SPACE
    assert candidate(prepared, goal("prepare_fire", "enemy"), allowed, history) == LEFT
    assert candidate(ready, request, allowed, (*history, SPACE)) == 0
    assert candidate(prepared, goal("cancel", "active_slot"), allowed, ()) == SPACE


@pytest.mark.parametrize("name", ["timing_fsm", "slot_fsm"])
def test_switch_taps_but_drop_holds_until_visible_slot_clears(name):
    candidate = resolve(name)
    allowed = moves("move", "Ctrl")
    slots = view(active_item="d6", secondary_active_item="yum_heart", pocket_item="card")
    switch = goal("switch", "active_slot")
    drop = goal("drop", "card")
    assert candidate(slots, switch, allowed, ()) == CTRL
    assert candidate(slots, switch, allowed, (CTRL,)) == 0
    assert candidate(slots, drop, allowed, ()) == CTRL
    assert candidate(slots, drop, allowed, (CTRL,) * 5) == CTRL
    assert candidate(view(), drop, allowed, (CTRL,) * 6) == 0
    assert candidate(slots, drop, allowed, (CTRL, 0, 0)) in STEPS
    assert candidate(slots, drop, allowed, (CTRL,) * 65) == 0


@pytest.mark.parametrize("name", ["feedback_fsm", "grid_recovery_fsm"])
def test_failed_chest_contact_stops_pushing_and_resumes_in_valid_space(name):
    candidate = resolve(name)
    allowed = moves("move")
    request = goal("try_open", "golden_chest", on_failure="leave")
    chest = (("golden_chest", 9, 7),)
    start = view((7, 7), chest)
    adjacent = view((8, 7), chest, player_dx=1, player_dy=0)
    stalled = view((8, 7), chest, player_dx=0, player_dy=0)
    assert candidate(start, request, allowed, ()) == D
    assert candidate(adjacent, request, allowed, (D,)) == D
    assert candidate(stalled, request, allowed, (D, D)) == 0
    history = (D, D, 0)
    player = (8, 7)
    for distance in (2, 3):
        retreat = candidate(view(player, chest), request, allowed, history)
        dx, dy = STEPS[retreat]
        player = (player[0] + dx, player[1] + dy)
        assert abs(player[0] - 9) + abs(player[1] - 7) == distance
        history += (retreat,)
    assert candidate(view(player, chest), request, allowed, history) == 0


@pytest.mark.parametrize("name", ["feedback_fsm", "grid_contact_fsm"])
@pytest.mark.parametrize("repeat", [False, True])
def test_machine_attempts_are_separated_by_withdrawal(name, repeat):
    candidate = resolve(name)
    request = (
        goal("use_twice", "machine", on_failure="leave")
        if repeat
        else goal("use_once_leave", "machine")
    )
    allowed = moves("move")
    player = (7, 7)
    machine = (9, 7)
    displacement = (0, 0)
    objects = (("slot_machine", *machine),)
    history = ()
    attempts = []
    for tick in range(16):
        snapshot = view(player, objects, player_dx=displacement[0], player_dy=displacement[1])
        action = candidate(snapshot, request, allowed, history)
        history += (action,)
        dx, dy = STEPS.get(action, (0, 0))
        step = (player[0] + dx, player[1] + dy)
        # The synthetic machine is impassable; a request towards it from a
        # neighboring tile leaves the public displacement at zero.
        if step == machine:
            attempts.append(tick)
            displacement = (0, 0)
        else:
            player, displacement = step, (dx, dy)
    assert len(attempts) == (2 if repeat else 1)
    if repeat:
        between = history[attempts[0] + 1 : attempts[1]]
        assert between[0] == 0
        assert between.count(0) >= 2
        assert any(action in STEPS for action in between)
    assert abs(player[0] - machine[0]) + abs(player[1] - machine[1]) >= 3


def test_attempted_bomb_with_empty_inventory_releases_without_repeating():
    candidate = resolve("grid_recovery_fsm")
    request = goal("try_place", "bomb", bomb_limit=1, on_failure="leave")
    allowed = moves("move", "E")
    no_bombs = view()
    assert candidate(no_bombs, request, allowed, ()) == E
    retreat = candidate(no_bombs, request, allowed, (E,))
    assert retreat in STEPS
    assert candidate(no_bombs, request, allowed, (E,) + (retreat,) * 7) == 0
    assert candidate(no_bombs, request, (0,), ()) == 0


def test_recovery_waits_for_animation_then_changes_blocked_direction():
    candidate = resolve("recovery_fsm")
    request = goal("reach", "key")
    allowed = moves("move")
    target = (("key", 10, 7),)
    assert candidate(view(objects=target, recovering=True), request, allowed, (D,)) == 0
    assert candidate(view(objects=target), request, allowed, (D, 0)) == D
    blocked = view(objects=target, blocks=((8, 7), (7, 6)), player_dx=0, player_dy=0)
    assert candidate(blocked, request, allowed, (D, D)) == S


def test_visible_motion_changes_predictive_aim_and_retreat_combo_is_atomic():
    stationary = view(objects=(("enemy", 10, 7),))
    crossing = view(objects=(("enemy", 10, 7),), enemy_dx=0, enemy_dy=-1)
    fire = goal("hit", "enemy")
    allowed = moves("move", "shoot")
    assert resolve("aim_fsm")(crossing, fire, allowed, ()) == RIGHT
    predictive = resolve("predictive_aim_fsm")
    assert predictive(stationary, fire, allowed, ()) == RIGHT
    assert predictive(crossing, fire, allowed, ()) == W
    retreat = goal("retreat_fire", "enemy")
    assert predictive(stationary, retreat, allowed, ()) == A | RIGHT
    assert predictive(stationary, retreat, (0, A, RIGHT), ()) == 0


def test_use_while_moving_compares_immediate_and_timed_combination():
    frame = view(active_item="d6", active_charge=3, active_charge_max=3)
    goal_use = goal("use_while_moving", "active_slot")
    allowed = moves("move", "Space")
    immediate = resolve("combo_fsm")
    timed = resolve("timed_combo_fsm")
    assert immediate(frame, goal_use, allowed, ()) & SPACE
    first_step = timed(frame, goal_use, allowed, ())
    assert first_step in STEPS
    assert timed(frame, goal_use, allowed, (first_step,)) == first_step | SPACE
    assert timed(frame, goal_use, allowed, (first_step, first_step | SPACE)) in STEPS
    assert immediate(frame, goal_use, (0, SPACE, D), ()) == 0


def test_active_readiness_and_visible_crosshair_are_required_for_their_respective_keys():
    slots = resolve("slot_fsm")
    use = goal("use_if_ready", "active_slot", on_failure="leave")
    allowed = moves("move", "Space")
    assert slots(view(active_item="d6"), use, allowed, ()) == 0
    assert (
        slots(view(active_item="d6", active_charge=0, active_charge_max=3), use, allowed, ())
        in STEPS
    )
    assert (
        slots(view(active_item="d6", active_charge=3, active_charge_max=3), use, allowed, ())
        == SPACE
    )
    steer = resolve("steer_fsm")
    steer_goal = goal("steer_crosshair", "enemy")
    allowed = moves("move", "shoot", "Space")
    enemy = (("enemy", 11, 7),)
    ready = view(objects=enemy, active_item="doctors_remote", active_charge=2, active_charge_max=2)
    assert steer(ready, steer_goal, allowed, ()) == SPACE
    assert steer(ready, steer_goal, allowed, (SPACE, 0)) == 0
    visible_cursor = view(objects=(*enemy, ("steerable_tear", 12, 7)))
    assert steer(visible_cursor, steer_goal, allowed, (SPACE, 0)) == LEFT


def test_slot_timer_and_feedback_policy_diverge_when_active_feedback_is_delayed():
    frame = view(active_item="d6", active_charge=3, active_charge_max=3)
    request = goal("use_once", "active_slot")
    allowed = moves("move", "Space")
    history = (SPACE, 0, 0)
    assert resolve("slot_fsm")(frame, request, allowed, history) in STEPS
    assert resolve("feedback_fsm")(frame, request, allowed, history) == 0


def test_moving_fire_timed_candidate_uses_a_distinct_movement_prelude():
    frame = view(objects=(("enemy", 11, 7),))
    request = goal("strafe_fire", "enemy")
    allowed = moves("move", "shoot")
    immediate = resolve("combo_fsm")(frame, request, allowed, ())
    timed = resolve("timed_combo_fsm")(frame, request, allowed, ())
    assert immediate & SHOOT_MASK and immediate & MOVE_MASK
    assert timed == immediate & MOVE_MASK


def test_multistep_exercise_rejects_an_idle_stub_on_a_clear_pickup():
    frame = view(objects=(("coin", 10, 7),))
    request = goal("pickup", "coin")
    allowed = moves("move")
    result = exercise(lambda *_: 0, frame, request, allowed)
    assert not result["passed"]
    assert result["checks"]["acted_on_opportunity"] is False
    assert not any(result["actions"])


def test_multistep_exercise_keeps_input_and_candidate_histories_independent():
    frame = view(objects=(("coin", 10, 7),), recovering=True)
    request = goal("pickup", "coin")
    allowed = moves("move")
    original = deepcopy(frame), request.copy()
    result = exercise(resolve("grid_fsm"), frame, request, allowed)
    assert result["passed"]
    assert result["validation"] == "offline_synthetic" and not result["qualified"]
    assert result["actions"][:5] == [0, 0, D, D, D]
    assert result["recovery_actions"] == [0, 0]
    assert result["feedback_at"] == 5 and not any(result["feedback_actions"])
    assert result == exercise(resolve("grid_fsm"), frame, request, allowed)
    assert (frame, request) == original

    def mutator(snapshot, *_):
        snapshot["signals"]["coins"] += 9
        return 0

    bad = exercise(mutator, frame, request, allowed)
    assert not bad["passed"]
    assert "modified" in bad["issues"][0]
    assert (frame, request) == original


def test_multistep_exercise_distinguishes_recovery_and_post_feedback_faults():
    frame = view(pocket_item="card")
    request = goal("use_once", "pocket_slot")
    allowed = moves("move", "Q")
    normal = exercise(resolve("slot_fsm"), frame, request, allowed)
    assert normal["passed"] and normal["actions"][0] == Q
    assert normal["checks"]["released_after_feedback"] is True

    def sticks_after_recovery(snapshot, *_):
        return 0 if snapshot["signals"].get("recovering") else Q

    stuck = exercise(sticks_after_recovery, frame, request, allowed)
    assert not stuck["passed"]
    assert stuck["checks"] == {
        "acted_on_opportunity": True,
        "quiet_while_recovering": True,
        "released_after_feedback": False,
    }
    assert Q in stuck["feedback_actions"]
    reckless = exercise(lambda *_: Q, frame, request, allowed)
    assert not reckless["passed"] and reckless["recovery_actions"] == [Q, Q]


def test_exercise_distinguishes_visible_not_ready_from_an_activation_opportunity():
    frame = view(active_item="d6", active_charge=0, active_charge_max=3)
    request = goal("use_if_ready", "active_slot", on_failure="leave")
    allowed = moves("move", "Space")
    normal = exercise(resolve("slot_fsm"), frame, request, allowed)
    assert normal["passed"] and normal["checks"]["acted_on_opportunity"] is True
    assert not any(action & SPACE for action in normal["actions"])

    def activates_while_leaving(snapshot, *_):
        return 0 if snapshot["signals"].get("recovering") else D | SPACE

    premature = exercise(activates_while_leaving, frame, request, allowed)
    assert not premature["passed"]
    assert premature["checks"]["acted_on_opportunity"] is True
    assert any("readiness" in issue for issue in premature["issues"])


def test_multistep_exercise_reports_raw_different_slot_and_combo_sequences():
    ready = view(active_item="d6", active_charge=3, active_charge_max=3)
    request = goal("use_once", "active_slot")
    allowed = moves("move", "Space")
    slot, feedback = (
        exercise(resolve(name), ready, request, allowed) for name in ("slot_fsm", "feedback_fsm")
    )
    assert slot["passed"] and feedback["passed"]
    assert slot["actions"][:3] == feedback["actions"][:3] == [SPACE, 0, 0]
    assert slot["actions"][3] in STEPS and feedback["actions"][3] == 0
    assert slot["feedback_at"] == feedback["feedback_at"] == 4

    enemy = view(objects=(("enemy", 11, 7),))
    request = goal("strafe_fire", "enemy")
    allowed = moves("move", "shoot")
    combo, timed = (
        exercise(resolve(name), enemy, request, allowed)
        for name in ("combo_fsm", "timed_combo_fsm")
    )
    assert combo["passed"] and timed["passed"]
    assert combo["actions"][0] & SHOOT_MASK
    assert timed["actions"][0] in STEPS and timed["actions"][1] & SHOOT_MASK


def test_multistep_exercise_requires_charge_release_and_separated_shot_edges():
    frame = view(objects=(("enemy", 11, 7),))
    allowed = moves("move", "shoot")
    charge = goal("charge_release", "enemy")
    assert exercise(resolve("charge_fsm"), frame, charge, allowed)["passed"]

    def held_forever(snapshot, *_):
        return 0 if snapshot["signals"].get("recovering") else RIGHT

    stuck = exercise(held_forever, frame, charge, allowed)
    assert stuck["checks"]["acted_on_opportunity"]
    assert not stuck["passed"] and stuck["feedback_at"] is None
    twice = goal("fire_twice", "enemy")
    assert exercise(resolve("timing_fsm"), frame, twice, allowed)["passed"]
    assert not exercise(held_forever, frame, twice, allowed)["passed"]


def test_feedback_nudge_does_not_retry_after_observed_motion_and_release():
    request = goal("nudge", "pickup")
    allowed = moves("move", "shoot")
    frame = view(objects=(("coin", 10, 7),))
    result = exercise(resolve("feedback_fsm"), frame, request, allowed)
    assert result["passed"]
    assert result["actions"][0] == D
    assert not any(result["feedback_actions"])


def test_every_recipe_pair_has_a_public_behavioral_witness():
    cul_de_sac = tuple((x, y) for y in (6, 8) for x in (5, 6, 7)) + ((7, 7),)
    movement = moves("move")
    shooting = moves("move", "shoot")
    active = moves("move", "Space")
    control = moves("move", "Ctrl")
    candle_keys = moves("move", "Space", "shoot")
    aligned = view(objects=(("enemy", 11, 7),))
    crossing = view(objects=(("enemy", 9, 8),), enemy_dx=0, enemy_dy=2)
    ready = view(active_item="d6", active_charge=3, active_charge_max=3)
    blocked_cases = [
        ("direct", "grid", "pickup", "coin"),
        ("wall_follow", "grid", "reach", "coin"),
        ("recovery", "grid", "reach", "key"),
        ("aim", "grid_aim", "destroy", "fire"),
        ("feedback", "grid_recovery", "try_pickup", "red_heart"),
        ("contact", "grid_contact", "give_once", "beggar"),
        ("feedback", "grid_contact", "use_once_leave", "machine"),
        ("door", "grid_door", "cross", "door"),
        ("exit", "grid_exit", "enter", "next_floor_exit"),
    ]
    witnesses: list[tuple[str, str, VisibleStart, dict, tuple[int, ...], tuple[int, ...]]] = []
    for first, second, verb, kind in blocked_cases:
        x = 14 if kind == "door" else 9
        actual_kind = "slot_machine" if kind == "machine" else kind
        snapshot = view((5, 7), ((actual_kind, x, 7),), cul_de_sac)
        if kind == "door":
            snapshot["signals"]["door_state"] = "open"
        request = goal(verb, kind, **({"on_failure": "leave"} if verb == "try_pickup" else {}))
        witnesses.append(
            (first, second, snapshot, request, shooting if verb == "destroy" else movement, ())
        )
    witnesses += [
        ("combo", "timed_combo", aligned, goal("strafe_fire", "enemy"), shooting, ()),
        ("timing", "feedback", aligned, goal("fire_twice", "enemy"), shooting, (RIGHT, 0)),
        ("slot", "feedback", ready, goal("use_once", "active_slot"), active, (SPACE, 0, 0)),
        (
            "aim",
            "predictive_aim",
            view(objects=(("enemy", 10, 7),), enemy_dx=0, enemy_dy=-1),
            goal("hit", "enemy"),
            shooting,
            (),
        ),
        ("strafe", "predictive_aim", crossing, goal("strafe_fire", "enemy"), shooting, ()),
        (
            "evade",
            "predictive_evade",
            view(objects=(("enemy", 9, 7),), blocks=((7, 6), (7, 8)), enemy_dx=-4, enemy_dy=0),
            goal("avoid", "enemy"),
            movement,
            (),
        ),
        (
            "two_stage",
            "feedback",
            view(active_item="blue_candle", active_prepared=True),
            goal("prepare_cancel", "active_slot"),
            candle_keys,
            (SPACE, 0),
        ),
        (
            "steer",
            "predictive_aim",
            view(objects=(("enemy", 9, 8), ("steerable_tear", 7, 7)), enemy_dx=0, enemy_dy=2),
            goal("steer_while_moving", "enemy"),
            shooting,
            (),
        ),
        ("charge", "feedback", aligned, goal("charge_release", "enemy"), shooting, (RIGHT,) * 8),
        (
            "timing",
            "slot",
            view(active_item="d6", secondary_active_item="yum_heart"),
            goal("switch", "active_slot"),
            control,
            (CTRL, 0),
        ),
        (
            "bomb_retreat",
            "grid_retreat",
            view((5, 7), blocks=((7, 7),), player_dx=1, player_dy=0),
            goal("try_place", "bomb", bomb_limit=1, on_failure="leave"),
            moves("move", "E"),
            (E,),
        ),
    ]
    entries = load_recipe(RECIPE).manifest("full")["entries"]
    assert isinstance(entries, list)
    pairs = {tuple(entry["teachers"]) for entry in entries}
    checked = set()
    for first, second, snapshot, request, allowed, history in witnesses:
        names = (f"{first}_fsm", f"{second}_fsm")
        pair = tuple(resolve(name)(snapshot, request, allowed, history) for name in names)
        assert pair[0] != pair[1], (names, request, pair)
        checked.add(names)
    assert checked == pairs


def test_affordability_uses_matching_visible_price_and_routing_avoids_contact():
    candidate = resolve("grid_fsm")
    request = goal("buy_if_affordable", "coin_offer", on_failure="pass")
    allowed = moves("move")
    player = (4, 7)
    objects = (("coin_offer", 7, 7), ("other_coin_offer", 3, 7))
    ready = view(player, objects, coins=5, displayed_coin_price=5, displayed_other_coin_price=1)
    missing_price = view(player, objects, coins=5, displayed_other_coin_price=1)
    assert candidate(ready, request, allowed, ()) == D
    assert candidate(missing_price, request, allowed, ()) == 0
    history = ()
    for _ in range(10):
        expensive = view(
            player, objects, coins=5, displayed_coin_price=8, displayed_other_coin_price=1
        )
        code = candidate(expensive, request, allowed, history)
        if not code:
            break
        dx, dy = STEPS[code]
        player = (player[0] + dx, player[1] + dy)
        assert player not in {(7, 7), (3, 7)}
        history += (code,)
    assert player[0] >= 9


def test_unknown_names_and_bounded_segment_stop():
    for name in ("unknown", " grid_fsm"):
        with pytest.raises(ValueError, match="unknown offline teacher"):
            resolve(name)
    candidate = resolve("direct_fsm")
    goal_pickup = goal("pickup", "coin")
    snapshot = view(objects=(("coin", 3, 7),))
    assert candidate(snapshot, goal_pickup, (0, A), (D,)) == A
    for length in (192, 193):
        assert candidate(snapshot, goal_pickup, (0, A), (0,) * length) == 0
