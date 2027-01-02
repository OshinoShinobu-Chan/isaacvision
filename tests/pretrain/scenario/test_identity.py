"""Offline, fabricated first-draw records for the G2 evidence contract."""

import json
import sys
from copy import deepcopy
from functools import reduce

import pytest

from isaacvision.gym.bridge.protocol import game_seed
from isaacvision.gym.bridge.scene import Placement
from isaacvision.pretrain.scenario import identity
from isaacvision.pretrain.scenario.identity import differences, live_start, summarize

_SEED = 123
_BASELINE = "b" * 64
_CHEST = Placement("chest", "ordinary_key", 1, 3, 320, 280, 80)
_DETOUR = Placement("pickup", "detour", 1, 4, 320, 280, 80)
_CTRL = Placement("ctrl", "backpack", 0, 0, 320, 280, 80)


def _pickup(variant, seed, x, screen_x):
    return dict(
        type=5,
        variant=variant,
        subtype=1,
        init_seed=seed,
        age=80,
        x=float(x),
        y=280.0,
        vx=0.0,
        vy=0.0,
        screen_x=float(screen_x),
        screen_y=120.0,
        hp=0.0,
        max_hp=0.0,
        dead=0,
        visible=1,
        spawner=0,
        pickup_state=0,
        price=0,
        collision=4,
        damage=0.0,
        champion=0,
        active=0,
        vulnerable=0,
        npc_state=-1,
        state_age=-1,
        cooldown=-1,
        height_z=0.0,
        fall_speed=0.0,
        fall_accel=0.0,
        animation=1,
    )


def _layout(detour):
    doors = [dict(slot=slot, direction=slot, open=1, locked_door=0, variant=8) for slot in (2, 3)]
    grid = []
    for y in range(9):
        for x in range(15):
            index = 15 * y + x
            if index in (74, 127):
                kind, variant, collision = 16, 8, 5
            elif x in (0, 14) or y in (0, 8):
                kind, variant, collision = 15, 0, 4
            elif detour and index in (65, 69):
                kind, variant, collision = 2, 1, 3
            else:
                continue
            grid.append(
                dict(
                    index=index,
                    x=40 + 40.0 * x,
                    y=120 + 40.0 * y,
                    type=kind,
                    variant=variant,
                    collision=collision,
                )
            )
    return grid, doors


def _records(placement, *, moving=False, cold=True, instance="a" * 32, first_present=400, now=1000):
    ctrl, detour = placement == _CTRL, placement == _DETOUR
    keys = int(placement.condition == "ordinary_key")
    golden = placement.condition == "golden_key_only"
    seed = game_seed(_SEED)
    run = 2 if cold else 8
    segment = f"{instance}:{run}"
    proof = dict(
        version="Binding of Isaac: Repentance v1.7.9b.J835",
        slot=1,
        storage="local",
        file="persistentgamedata1.dat",
        native_loads=2,
        chunks=11,
        players=1,
        character=0,
        difficulty=1,
        challenge=0,
        greed=0,
        controller=0,
        controls=1,
        paused=0,
        unlocked=637,
        instance=instance,
        save_id=instance[0] * 64,
        run=run,
        seed=seed,
        tick=90,
        selection_line=131,
        new_run_line=223,
        log_bytes=3444,
        log_sha256="a" * 64,
        baseline_sha256=_BASELINE,
        replica_sha256=instance[1] * 64,
        saved_difficulty=1,
    )
    player = dict(
        screen_x=214.0,
        screen_y=120.0,
        coins=0,
        keys=keys,
        golden_key=int(golden),
        golden_bomb=0,
        reserve=105 if ctrl else 0,
        reserve_charge=6 if ctrl else 0,
        reserve_card=0,
        reserve_pill=0,
        trinket=0,
        second_trinket=0,
        paper_clip=0,
        backpack=int(ctrl),
        collectibles=3 if ctrl else 1,
        speed=1.0,
        max_delay=10.0,
        delay=-1.0,
        damage_cooldown=0,
        explosive_unlock=0,
        coin_unlock=0,
    )
    pixels = dict(
        player=(214, 120),
        enemy=None,
        coin=None,
        key=None,
        golden_chest=None,
        rocks=[],
        backpack=ctrl,
        primary="book" if ctrl else "dice",
        card=ctrl,
        projectile=None,
        golden_key=golden,
    )
    if detour:
        pixels.update(coin=(318, 120), key=(110, 120), rocks=[(162, 120), (266, 120)])
        entities = [_pickup(20, 51301, 480, 318), _pickup(30, 51311, 160, 110)]
    elif not ctrl:
        pixels["golden_chest"] = (292, 120)
        entities = [_pickup(60, 51341, 440, 292)]
    else:
        entities = []
    grid, doors = _layout(detour)

    records = []
    actions = (None, 4, 4, 4, 4, 0) if moving else (None,)
    for j, action in enumerate(actions):
        stamp = dict(run=run, step=j, tick=90 + j, present=first_present + 2 * j)
        state = dict(
            **stamp,
            seed=seed,
            character=0,
            stage=1,
            room=84,
            x=320.0,
            y=280.0 + max(0, j - 1),
            vx=0.0,
            vy=0.5 * j,
            red_hearts=6,
            soul_hearts=0,
            fire_direction=-1,
            clear=1,
            controls=1,
            queried=255 if j else 0,
            received=action or 0,
            interim_queried=255 if j else 0,
            interim_received=4 if j > 1 else 0,
            input_tick=90 + j if j else 0,
            pressed_queried=1008 if j else 0,
            pressed_received=0,
            triggered_queried=3840 if j else 0,
            triggered_received=0,
            buttons=0,
            bombs=1,
            active=34 if ctrl else 105,
            charge=3 if ctrl else 6,
            card=2 if ctrl else 0,
            pill=0,
            paused=0,
            held_shoot=0,
            extra_animation=0,
            frozen_renders=0,
        )
        ready = now + 20 * j
        info = dict(
            kind="step" if j else "reset",
            instance=instance,
            segment=segment,
            paused=False,
            state=state,
            ready_ns=ready,
            identical_pixels=False,
        )
        if j:
            info.update(
                source_ready_ns=ready - 20,
                source_tick=stamp["tick"] - 1,
                source_present=stamp["present"] - 2,
                proposed=action,
                selected=action,
                dispatched=action,
                received=action,
                selected_ns=ready - 10,
                dispatched_ns=ready - 8,
                response_ns=ready - 4,
                terminated=False,
                truncated=False,
                paired=True,
                valid=True,
                dropped=0,
                intervening_renders=1,
            )
        else:
            info.update(seed=seed, admission=proof)
            if cold:
                info["cold_start"] = dict(
                    proof,
                    run=1,
                    seed=game_seed(224982),
                    tick=10,
                    new_run_line=166,
                    log_bytes=2500,
                    log_sha256="f" * 64,
                )
        counts = dict(coins=0, bombs=1, keys=keys)
        records.append(
            dict(
                i=run,
                j=j,
                training_eligible=False,
                info=info,
                rgb="4" * 32,
                checked_ns=ready + 2,
                public=dict(
                    **stamp,
                    **counts,
                    instance=instance,
                    segment=segment,
                    observed_ns=ready - 3,
                    ready_ns=ready,
                ),
                valid=(True, True, True),
                hud=dict(**counts, golden_key=golden),
                pixels=dict(pixels, player=None if j else pixels["player"]),
                audit=dict(
                    stamp=dict(**stamp, begin=10, locked=90),
                    room=dict(
                        shape=1,
                        type=1,
                        width=15,
                        height=9,
                        spawn_seed=50000,
                        decoration_seed=40000,
                        backdrop=1,
                        stage_type=0,
                        age=stamp["tick"],
                        enemies=0,
                    ),
                    player=dict(player, screen_y=120.0 + max(0, j - 1)),
                    grid=grid if not j else [],
                    doors=doors if not j else [],
                    entities=entities,
                    notices=[],
                ),
            )
        )
    return json.loads(json.dumps(records))


def _summarize(placement, records, *, moving=False):
    return summarize(placement, _SEED, records, moving=moving, baseline=_BASELINE)


def test_independent_provenance_and_json_normalization():
    original = _records(_DETOUR)
    first = _summarize(_DETOUR, original)
    second = _records(_DETOUR, cold=False, instance="c" * 32, first_present=820, now=30000)
    assert second[0]["i"] != original[0]["i"]
    second[0]["rgb"] = "8" * 32
    second[0]["info"]["identical_pixels"] = True
    second[0]["audit"]["grid"].reverse()
    second[0]["audit"]["doors"].reverse()
    second[0]["audit"]["entities"].reverse()
    second[0]["pixels"]["rocks"].reverse()
    second = _summarize(_DETOUR, second)

    assert first == second
    assert not differences(first, json.loads(json.dumps(second)))
    assert first["frames"][0]["state"]["tick"] == 90
    assert first["frames"][0]["audit"]["entities"]["5:20:1"]["init_seed"] == 51301
    assert first["frames"][0]["audit"]["doors"]["2"]["variant"] == 8


def test_same_source_chest_conditions_change_only_the_observed_access():
    no_key = Placement("chest", "no_access", 1, 3, 320, 280, 80)
    golden = Placement("chest", "golden_key_only", 1, 3, 320, 280, 80)
    ordinary_start, no_key_start, golden_start = (
        _summarize(p, _records(p)) for p in (_CHEST, no_key, golden)
    )
    assert set(differences(ordinary_start, no_key_start)) == {
        "frames[0].audit.player.keys",
        "frames[0].hud.keys",
        "frames[0].public.keys",
    }
    assert set(differences(no_key_start, golden_start)) == {
        "frames[0].audit.player.golden_key",
        "frames[0].hud.golden_key",
        "frames[0].pixels.golden_key",
    }
    with pytest.raises(ValueError, match=r"audit\.player\.keys"):
        _summarize(no_key, _records(_CHEST))


def test_pair_tolerances_are_per_axis_and_only_at_qualified_paths():
    first = _summarize(_DETOUR, _records(_DETOUR))
    second = deepcopy(first)
    frame = second["frames"][0]
    frame["state"].update(x=320.0001, y=279.9999)
    frame["audit"]["entities"]["5:20:1"]["vx"] = 0.0001
    frame["pixels"]["rocks"][0] = [161, 121]
    assert not differences(first, second)

    frame["state"]["x"] = 320.00011
    frame["state"]["tick"] += 1
    frame["audit"]["entities"]["5:20:1"]["hp"] = 0.000001
    frame["audit"]["entities"]["5:20:1"]["screen_x"] += 0.000001
    frame["pixels"]["coin"][0] += 1
    frame["pixels"]["rocks"][0][0] -= 1
    del frame["pixels"]["enemy"]
    assert differences(first, second) == {
        "frames[0].state.x": (320.0, 320.00011),
        "frames[0].state.tick": (90, 91),
        "frames[0].audit.entities.5:20:1.hp": (0.0, 0.000001),
        "frames[0].audit.entities.5:20:1.screen_x": (318.0, 318.000001),
        "frames[0].pixels.coin[0]": (318, 319),
        "frames[0].pixels.rocks[0][0]": (162, 160),
        "frames[0].pixels.enemy": (None, "<missing>"),
    }


@pytest.mark.parametrize(
    ("path", "value", "error"),
    [
        (("info", "admission", "difficulty"), 0, "admission: inconsistent difficulty"),
        (("info", "admission", "instance"), "f" * 32, "admission: inconsistent instance"),
        (("info", "admission", "tick"), 91, "admission: inconsistent tick"),
        (
            ("info", "admission", "baseline_sha256"),
            "f" * 64,
            "admission: inconsistent baseline_sha256",
        ),
        (("info", "cold_start", "save_id"), "c" * 64, "cold_start: inconsistent save_id"),
        (("info", "cold_start", "log_sha256"), "a" * 64, "log did not advance"),
        (("info", "admission", "log_bytes"), sys.maxsize + 1, "log_bytes"),
        (("info", "admission", "saved_difficulty"), True, "saved_difficulty"),
        (("info", "cold_start", "controller"), False, "controller"),
        (("info", "cold_start", "selection_line"), 132, "selection_line"),
        (("info", "seed"), "AAAA AAAA", r"info\.seed"),
        (("info", "state", "x"), 320.00011, r"state\.x"),
        (("info", "state", "vx"), float("nan"), r"state\.vx"),
        (("info", "state", "controls"), True, r"state\.controls"),
        (("info", "state", "buttons"), 256, "clean reset"),
        (("public", "present"), 432, "draw identity"),
        (("audit", "stamp", "locked"), 89, r"state\.tick"),
        (("audit", "room", "shape"), 2, r"audit\.room\.shape"),
        (("audit", "entities", 0, "variant"), 50, r"audit\.entities\.variant"),
        (("audit", "entities", 0, "pickup_state"), 1, r"audit\.entities\.pickup_state"),
        (("audit", "entities", 0, "x"), 420.0, r"audit\.entities\.x"),
        (("audit", "grid", 0, "collision"), 5, r"audit\.grid\.collision"),
        (("audit", "doors", 0, "open"), 0, r"audit\.grid\.collision"),
        (("audit", "player", "paper_clip"), 1, r"audit\.player\.paper_clip"),
        (("pixels", "golden_chest"), None, "missing visible golden_chest"),
    ],
)
def test_rejects_incompatible_start_or_unbound_evidence(path, value, error):
    records = _records(_CHEST)
    parent = reduce(lambda node, key: node[key], path[:-1], records[0])
    parent[path[-1]] = value
    with pytest.raises(ValueError, match=error):
        _summarize(_CHEST, records)


def test_start_needs_all_expected_fields_and_rocks():
    records = _records(_DETOUR)
    del records[0]["audit"]["room"]["decoration_seed"]
    with pytest.raises(ValueError, match=r"audit\.room: missing"):
        _summarize(_DETOUR, records)

    records = _records(_DETOUR)
    records[0]["audit"]["grid"] = [
        cell for cell in records[0]["audit"]["grid"] if cell["index"] != 65
    ]
    with pytest.raises(ValueError, match="obstacle footprint"):
        _summarize(_DETOUR, records)

    records = _records(_DETOUR)
    records[0]["pixels"]["rocks"].pop()
    with pytest.raises(ValueError, match="rock collision and visible count"):
        _summarize(_DETOUR, records)


@pytest.mark.parametrize("table", ["grid", "doors", "entities"])
def test_saved_opening_cannot_repeat_a_native_key(table):
    records = _records(_DETOUR)
    rows = records[0]["audit"][table]
    rows.append(rows[0].copy())
    with pytest.raises(ValueError, match="duplicate"):
        _summarize(_DETOUR, records)


def test_live_opening_still_compares_the_decoded_terrain_to_its_assignment():
    records = _records(_DETOUR)
    records[0]["audit"]["grid"] = _layout(False)[0]
    with pytest.raises(ValueError, match="obstacle footprint"):
        live_start(_DETOUR, records)


def test_moving_preparation_binds_both_sides_of_the_observation_clock():
    for damage in ("source", "target"):
        records = _records(_CTRL, moving=True)
        step = records[1]
        if damage == "source":
            step["info"]["selected_ns"] = records[0]["checked_ns"] - 1
        else:
            step["public"]["observed_ns"] = step["info"]["response_ns"] - 1
        with pytest.raises(ValueError, match="preparation frame 1"):
            _summarize(_CTRL, records, moving=True)


def test_ctrl_movement_accepts_release_without_later_rgb_player_location():
    records = _records(_CTRL, moving=True)
    result = _summarize(_CTRL, records, moving=True)
    assert [frame["action"] for frame in result["frames"]] == [None, 4, 4, 4, 4, 0]
    assert result["frames"][5]["state"]["received"] == 0
    assert result["frames"][5]["state"]["vy"] > 0
    assert result["frames"][5]["pixels"]["primary"] == "book"
    assert result["frames"][5]["pixels"]["card"] is True
    assert "player" not in result["frames"][5]["pixels"]
    with pytest.raises(ValueError, match="wrong preparation length"):
        _summarize(_CTRL, records)
    with pytest.raises(ValueError, match="wrong preparation length"):
        _summarize(_CTRL, records[:-1], moving=True)


@pytest.mark.parametrize("field", ["grid", "doors"])
def test_saved_moving_steps_cannot_repeat_the_opening_layout(field):
    records = _records(_CTRL, moving=True)
    records[1]["audit"][field] = records[0]["audit"][field]
    with pytest.raises(ValueError, match="preparation frame 1"):
        _summarize(_CTRL, records, moving=True)


@pytest.mark.parametrize("moving", [False, True])
def test_preparation_indices_must_identify_the_recorded_native_run(moving):
    records = _records(_CTRL, moving=moving)
    for record in records:
        record["i"] = 99
    with pytest.raises(ValueError, match=r"record\.i"):
        _summarize(_CTRL, records, moving=moving)


@pytest.mark.parametrize(
    ("frame", "group", "key", "value", "error"),
    [
        (0, "pixels", "player", None, "missing visible player"),
        (1, "info", "source_present", 1, r"info\.source_present"),
        (2, "info", "received", 0, r"info\.received"),
        (2, "info", "valid", False, r"info\.valid"),
        (4, "pixels", "primary", "dice", r"pixels\.primary"),
        (5, "pixels", "card", None, r"pixels\.card"),
        (5, "info", "selected", 4, r"info\.selected"),
    ],
)
def test_ctrl_rejects_wrong_first_draw_sequence_or_slot_hud(frame, group, key, value, error):
    records = _records(_CTRL, moving=True)
    records[frame][group][key] = value
    with pytest.raises(ValueError, match=error):
        _summarize(_CTRL, records, moving=True)


def test_ctrl_rejects_no_motion_or_held_key_on_release_frame():
    records = _records(_CTRL, moving=True)
    records[5]["info"]["state"]["received"] = 4
    with pytest.raises(ValueError, match="unconfirmed task action"):
        _summarize(_CTRL, records, moving=True)

    for frame in records[1:]:
        frame["info"]["state"].update(received=frame["info"]["received"], y=280.0)
    with pytest.raises(ValueError, match="player did not move"):
        _summarize(_CTRL, records, moving=True)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("queried", 15),
        ("interim_queried", 15),
        ("interim_received", 0),
        ("pressed_received", 16),
        ("triggered_received", 256),
        ("input_tick", 91),
    ],
)
def test_preparation_needs_the_actual_iv2_queries_and_intermediate_receipts(field, value):
    records = _records(_CTRL, moving=True)
    records[2]["info"]["state"][field] = value
    with pytest.raises(ValueError, match="preparation frame 2"):
        _summarize(_CTRL, records, moving=True)


@pytest.mark.parametrize(
    ("placement", "moving"), [(_DETOUR, False), (_CHEST, False), (_CTRL, True)]
)
def test_live_start_matches_receipt_reconstruction_without_decoding_again(
    monkeypatch, placement, moving
):
    records = _records(placement, moving=moving)
    reads, steps = [], []
    decode, check = identity.recorded_frame, identity.check_update

    def read_frame(raw, seed):
        reads.append(raw["step"])
        return decode(raw, seed)

    def check_step(origin, state, key):
        steps.append(key)
        return check(origin, state, key)

    monkeypatch.setattr(identity, "recorded_frame", read_frame)
    monkeypatch.setattr(identity, "check_update", check_step)
    with monkeypatch.context() as live:
        live.setattr(identity, "_keys", lambda *a: pytest.fail("rechecked a decoded field set"))
        summary = live_start(placement, records)
    assert not reads and not steps
    assert summary == _summarize(placement, records, moving=moving)
    assert reads == list(range(len(records)))
    assert steps == ([4, 4, 4, 4, 0] if moving else [])
