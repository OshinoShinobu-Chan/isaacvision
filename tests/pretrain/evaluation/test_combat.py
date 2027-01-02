import json
from copy import deepcopy

import pytest

from isaacvision.pretrain.evaluation.combat import evaluate


def _enemy(seed=20, *, hp=10, x=145, y=100):
    return dict(
        type=12,
        variant=0,
        init_seed=seed,
        x=x,
        y=y,
        active=1,
        dead=0,
        visible=1,
        vulnerable=1,
        hp=hp,
        spawner=0,
    )


def _tear(seed=30, age=0, *, x=110, y=100, vx=10, vy=0, spawner=1):
    return dict(
        type=2,
        variant=0,
        init_seed=seed,
        age=age,
        x=x,
        y=y,
        vx=vx,
        vy=vy,
        spawner=spawner,
        active=0,
        dead=0,
    )


def _draw(
    step,
    *,
    pos=(100, 100),
    velocity=(0, 0),
    mask=0,
    aim=-1,
    actors=(),
    notices=(),
    hearts=6,
    cooldown=0,
    clear=0,
):
    return {
        "i": 999,
        "j": step + 5,
        "info": {
            "state": {
                "x": pos[0],
                "y": pos[1],
                "vx": velocity[0],
                "vy": velocity[1],
                "controls": 1,
                "received": mask,
                "held_shoot": mask & 0xF0,
                "fire_direction": aim,
                "red_hearts": hearts,
                "soul_hearts": 0,
                "clear": clear,
            },
        },
        "audit": {
            "player": {"damage_cooldown": cooldown},
            "entities": list(actors),
            "notices": list(notices),
        },
    }


def _notice(
    step,
    *,
    source=30,
    source_type=2,
    spawner=1,
    target=20,
    target_type=12,
    amount=3.5,
    ordinal=1,
):
    return dict(
        kind=11,
        ordinal=ordinal,
        tick=90 + step,
        step=step + 5,
        target_type=target_type,
        target_variant=0,
        target_seed=target,
        source_type=source_type,
        source_seed=source,
        source_spawner=spawner,
        amount=amount,
    )


def _moving_hit(case):
    move, velocity = (1, (0, -1)) if case == "strafe" else (2, (-1, 0))
    moved = 100 + velocity[0], 100 + velocity[1]
    return [
        _draw(0, actors=[_enemy()]),
        _draw(1, mask=move | 128, aim=2, velocity=velocity, actors=[_enemy(), _tear()]),
        _draw(
            2,
            pos=moved,
            mask=move | 128,
            aim=2,
            velocity=velocity,
            actors=[_enemy(), _tear(age=1, x=120)],
        ),
        _draw(3, pos=moved, actors=[_enemy(), _tear(age=2, x=130)], notices=[_notice(3)]),
        _draw(4, pos=moved, actors=[_enemy(hp=6.5)]),
    ]


def _events(result, kind):
    return [event for event in result["events"] if event["kind"] == kind]


@pytest.mark.parametrize(("case", "wrong_case"), [("strafe", "retreat"), ("retreat", "strafe")])
def test_confirmed_next_draw_motion_and_hp_are_attributed_to_birth(case, wrong_case):
    records = _moving_hit(case)
    result = evaluate(case, records)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert (result["success"], result["reason"], result["completed"]) == (True, "completed", 4)
    assert result["mistakes"] == 0
    assert result["recovery"] is None
    (shot,) = _events(result, "shot")
    assert (shot["step"], shot["source"], shot["movement_step"]) == (1, 30, 2)
    (hit,) = _events(result, "hit")
    assert (hit["shot_step"], hit["impact_step"], hit["step"]) == (1, 3, 4)
    assert hit["impact_tick"] == 93
    assert (hit["target"], hit["source"], hit["before"], hit["after"]) == (20, 30, 10, 6.5)
    assert evaluate(wrong_case, records)["success"] is False


@pytest.mark.parametrize(
    "variant", ["stopped", "blocked", "changed_shoot", "changed_move", "opposite_motion"]
)
def test_velocity_without_matching_actual_motion_is_insufficient(variant):
    records = _moving_hit("strafe")
    motion = records[2]["info"]["state"]
    if variant == "stopped":
        motion.update(received=0, held_shoot=0)
    elif variant == "blocked":
        motion.update(y=100)
    elif variant == "changed_shoot":
        motion.update(received=33, held_shoot=32, fire_direction=0)
    elif variant == "changed_move":
        motion.update(received=132)
    else:
        records[1]["info"]["state"]["y"] = 101
    result = evaluate("strafe", records)
    assert (result["success"], result["completed"], result["mistakes"]) == (False, None, 1)
    assert result["metrics"]["target_hits"] == 1
    assert result["metrics"]["moving_hits"] == 0


def test_same_draw_motion_can_qualify_even_if_the_next_action_releases():
    records = _moving_hit("strafe")
    records[1]["info"]["state"]["y"] = 99
    records[2]["info"]["state"].update(received=0, held_shoot=0)
    result = evaluate("strafe", records)
    assert result["success"]
    assert _events(result, "shot")[0]["movement_step"] == 1


def test_aim_away_from_the_target_cannot_qualify_even_with_a_later_hit():
    records = _moving_hit("strafe")
    for record in records[1:3]:
        record["info"]["state"].update(received=33, held_shoot=32, fire_direction=0)
    records[1]["audit"]["entities"][1].update(x=90, vx=-10)
    result = evaluate("strafe", records)
    assert not result["success"]
    assert _events(result, "shot")[0]["reason"] == "wrong_aim"
    assert result["metrics"]["moving_hits"] == 0


def test_later_simultaneous_movement_is_not_the_original_stationary_shot():
    records = _moving_hit("strafe")
    records[1]["info"]["state"].update(received=128, vy=0)
    records[3]["info"]["state"].update(received=129, held_shoot=128, fire_direction=2, y=97, vy=-2)
    result = evaluate("strafe", records)
    assert not result["success"]
    assert result["metrics"]["combo_receipts"] == 2
    (hit,) = _events(result, "hit")
    assert (hit["shot_step"], hit["impact_step"], hit["moving"]) == (1, 3, False)


@pytest.mark.parametrize(
    "variant",
    [
        "other_source",
        "other_owner",
        "other_target",
        "no_hp_drop",
        "no_callback",
        "cleared_and_gone",
        "too_late",
        "already_flying",
        "source_gone",
    ],
)
def test_partial_or_wrong_hit_evidence_does_not_complete(variant):
    records = _moving_hit("retreat")
    notice = records[3]["audit"]["notices"][0]
    if variant == "other_source":
        notice["source_seed"] = 32
    elif variant == "other_owner":
        notice["source_spawner"] = 12
    elif variant == "other_target":
        notice["target_seed"] = 23
    elif variant == "no_hp_drop":
        records[4]["audit"]["entities"][0]["hp"] = 10
    elif variant == "no_callback":
        records[3]["audit"]["notices"].clear()
    elif variant == "cleared_and_gone":
        records[4]["audit"]["entities"].clear()
        records[4]["info"]["state"]["clear"] = 1
    elif variant == "too_late":
        records[4]["audit"]["entities"][0]["hp"] = 10
        records.append(_draw(5, actors=[_enemy(hp=6.5)]))
    elif variant == "already_flying":
        records[0]["audit"]["entities"].append(_tear(age=2))
    else:
        for record in records[2:4]:
            record["audit"]["entities"].pop()
    result = evaluate("retreat", records)
    assert not result["success"]
    assert result["completed"] is None
    assert not _events(result, "hit")


def test_no_rebind_to_another_enemy_and_ambiguous_opening_stays_unscored():
    records = _moving_hit("retreat")
    records[0]["audit"]["entities"].append(_enemy(seed=21))
    assert evaluate("retreat", records)["reason"] == "no_unique_target"
    records[0]["audit"]["entities"].pop()
    for record in records[1:]:
        record["audit"]["entities"][0]["init_seed"] = 21
    records[3]["audit"]["notices"][0]["target_seed"] = 21
    assert not evaluate("retreat", records)["success"]


def test_duplicate_notices_preserve_distinct_simultaneous_and_later_tears():
    records = _moving_hit("strafe")
    for step in range(1, 4):
        records[step]["audit"]["entities"].append(_tear(seed=31, age=step - 1))
    records[3]["audit"]["notices"].extend([_notice(3, ordinal=2), _notice(3, source=31, ordinal=3)])
    remaining = records[4]["audit"]
    remaining["entities"] = [_enemy(hp=3), _tear(seed=32)]
    remaining["notices"] = [_notice(3, ordinal=1) | {"step": 9}]
    records[4]["info"]["state"].update(received=129, held_shoot=128, fire_direction=2, y=98, vy=-1)
    records.extend(
        [
            _draw(
                5,
                pos=(100, 98),
                actors=[_enemy(hp=3), _tear(seed=32, age=1)],
                notices=[
                    _notice(5, source=32, amount=2),
                ],
            ),
            _draw(6, pos=(100, 98), actors=[_enemy(hp=1)]),
        ]
    )
    result = evaluate("strafe", records)
    assert (result["completed"], result["mistakes"]) == (4, 0)
    assert result["metrics"]["duplicate_callbacks"] == 2
    assert [
        (e["source"], e["shot_step"], e["step"], e["moving"]) for e in _events(result, "hit")
    ] == [
        (30, 1, 4, True),
        (31, 1, 4, True),
        (32, 4, 6, True),
    ]


def test_simultaneous_callback_batch_cannot_claim_a_partial_or_ambiguous_hp_drop():
    records = _moving_hit("strafe")
    for step in range(1, 4):
        records[step]["audit"]["entities"].append(_tear(seed=31, age=step - 1))
    records[3]["audit"]["notices"].append(_notice(3, source=31, ordinal=2))
    assert not evaluate("strafe", records)["success"]


def _damage_trace():
    projectile = dict(type=9, init_seed=90, spawner=12, active=0, dead=0)
    notice = _notice(1, source=90, target=10, source_type=9, target_type=1, spawner=12, amount=1)
    return [
        _draw(0, actors=[_enemy(), projectile]),
        _draw(
            1,
            actors=[_enemy(), projectile | {"dead": 1}],
            hearts=5,
            cooldown=60,
            notices=[notice, notice | {"ordinal": 2}],
        ),
        _draw(2, pos=(101, 100), velocity=(1, 0), actors=[_enemy()], hearts=5, cooldown=58),
        _draw(3, pos=(101, 100), velocity=(0, 1), mask=4, actors=[_enemy()], hearts=5, cooldown=56),
        _draw(4, pos=(101, 101), velocity=(0, 1), mask=4, actors=[_enemy()], hearts=5, cooldown=54),
    ]


def test_player_damage_and_resumption_are_independent_from_completion():
    records = _damage_trace()
    result = evaluate("retreat", records)
    assert (result["success"], result["completed"], result["recovery"]) == (False, None, 3)
    (damage,) = _events(result, "player_damage")
    assert (damage["step"], damage["source"], damage["before"], damage["after"]) == (1, 90, 6, 5)
    assert result["metrics"]["player_damage"] == 1
    assert result["metrics"]["duplicate_callbacks"] == 1
    assert result["metrics"]["player_damage_recovery"] == [{"step": 1, "delay": 3}]
    assert evaluate("retreat", records[:3])["recovery"] is None


def test_hurt_and_a_confirmed_moving_hit_can_both_be_reported():
    records = _moving_hit("strafe")
    projectile = _damage_trace()[1]["audit"]["entities"][1]
    records[3]["audit"]["entities"].append(projectile)
    records[3]["audit"]["notices"].append(
        _notice(
            3, source=90, target=10, source_type=9, target_type=1, spawner=12, amount=1, ordinal=2
        )
    )
    for step in (3, 4):
        records[step]["info"]["state"]["red_hearts"] = 5
        records[step]["audit"]["player"]["damage_cooldown"] = 60 - (step - 3) * 2
    result = evaluate("strafe", records)
    assert result["success"]
    assert result["metrics"]["player_damage"] == result["metrics"]["moving_hits"] == 1


@pytest.mark.parametrize("effect_missing", ["hearts", "cooldown", "source"])
def test_player_damage_notice_alone_cannot_confirm_injury(effect_missing):
    records = _damage_trace()
    if effect_missing == "hearts":
        records[1]["info"]["state"]["red_hearts"] = 6
    elif effect_missing == "cooldown":
        records[1]["audit"]["player"]["damage_cooldown"] = 0
    else:
        for record in records[:2]:
            record["audit"]["entities"].pop()
    result = evaluate("retreat", records[:2])
    assert result["metrics"]["player_damage"] == 0
    assert result["recovery"] is None


@pytest.mark.parametrize("steps", [0, 8, 96])
def test_legal_ineffective_steps_are_normal_noncompletion(steps):
    opening = _draw(0, actors=[_enemy()])
    receipts = [
        _draw(step, actors=[_enemy()], mask=4 if 9 <= step <= 11 else 0)
        for step in range(1, steps + 1)
    ]
    result = evaluate("strafe", [opening, *receipts])
    assert (result["success"], result["completed"], result["mistakes"]) == (False, None, 0)
    assert result["events"] == []
    assert result["metrics"]["steps"] == steps


def test_cut_trace_conservatively_and_ignore_all_opening_effects():
    records = _moving_hit("strafe")
    records[0]["audit"]["notices"] = [deepcopy(records[3]["audit"]["notices"][0])]
    assert evaluate("strafe", records)["metrics"]["damage_callbacks"] == 1
    assert not evaluate("strafe", records[:-1])["success"]
    last = [_draw(step, actors=[_enemy()]) for step in range(92)]
    assert evaluate("strafe", [*last, *_moving_hit("strafe")])["completed"] == 96
