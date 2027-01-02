"""Challenge live scoring with reordered clocks, corrupt scope and late events."""

from copy import deepcopy

import pytest

from isaacvision.config import DEFAULT_CONFIG, load_config
from isaacvision.gym.bridge.protocol import FRAME_FIELDS, game_seed
from isaacvision.pretrain.evaluation.live import judge, score
from isaacvision.pretrain.scenario.recipe import load_recipe
from isaacvision.pretrain.scenario.schedule import schedule
from tests.pretrain.scenario.test_identity import _DETOUR, _pickup, _records

_CFG = load_config(DEFAULT_CONFIG)
_RECIPE = load_recipe(_CFG.pretrain.recipe)
_COIN = schedule(_RECIPE, _CFG.pretrain)["rules"][0]
_PLAYER = _records(_DETOUR)[0]["audit"]["player"]


def _row(i):
    clock = dict(run=2, step=i, tick=90 + i, present=100 + i * 2)
    state = dict.fromkeys(FRAME_FIELDS, 0)
    state.update(
        clock,
        x=i * 100.0,
        y=0.0,
        vx=0.0,
        vy=0.0,
        controls=1,
        stage=1,
        room=84,
        seed=game_seed(_COIN.seed),
        bombs=1,
        fire_direction=-1,
    )
    info = dict(
        kind="reset",
        instance="a" * 32,
        segment="a" * 32 + ":2",
        state=state,
        ready_ns=i * 10 + 2,
        paused=False,
    )
    if i:
        state.update(
            received=8,
            queried=255,
            interim_queried=255,
            input_tick=91,
            pressed_queried=1008,
            triggered_queried=3840,
        )
        info.update(
            kind="step",
            source_tick=90,
            source_present=100,
            source_ready_ns=2,
            received=8,
            valid=True,
            paired=True,
            proposed=8,
            selected=8,
            dispatched=8,
            dropped=0,
            intervening_renders=1,
            selected_ns=4,
            dispatched_ns=5,
            response_ns=6,
            terminated=False,
            truncated=False,
        )
    counts = dict(keys=0, coins=i, bombs=1)
    view = dict(
        clock,
        **counts,
        instance=info["instance"],
        segment=info["segment"],
        observed_ns=1 + i * 10,
        ready_ns=info["ready_ns"],
    )
    coin = dict(_pickup(20, 100, 120, 292), dead=i, animation=1 + i, collision=0 if i else 4, y=0.0)
    key = dict(coin, variant=30, init_seed=101, dead=0, animation=1, collision=4, x=-120.0)
    contact = dict(
        kind=38,
        target_type=5,
        target_variant=20,
        target_seed=100,
        source_type=1,
        source_seed=20,
        source_spawner=0,
        ordinal=1,
        step=i,
        tick=90 + i,
        amount=0.0,
    )
    audit = dict(
        stamp=dict(clock, locked=90, begin=10),
        player=dict(_PLAYER, coins=i, keys=0, golden_key=0),
        entities=[coin, key],
        notices=[contact] if i else [],
    )
    return dict(
        i=2,
        j=i,
        info=info,
        public=view,
        valid=[True] * 3,
        audit=audit,
        rgb="0" * 32,
        hud=dict(counts, golden_key=False),
        checked_ns=3 + i * 10,
    )


def test_full_live_result_binds_the_task_and_frame_history():
    rows = [_row(0), _row(1)]
    result = score(_COIN, _RECIPE, rows)
    assert result["success"] and result["binding"]["trial"] == _COIN.key
    assert result["binding"]["goal"] == {"verb": "pickup", "object": "coin"}
    assert result == score(_COIN, _RECIPE, deepcopy(rows))
    rows[-1]["rgb"] = "1" * 32
    assert result["binding"] != score(_COIN, _RECIPE, rows)["binding"]
    last = judge("pickup", "coin", rows, max_steps=1)
    assert last["success"] and not last["timeout"]
    assert judge("pickup", "key", rows, max_steps=1)["timeout"]
    with pytest.raises(ValueError):
        score(_COIN, _RECIPE, rows[:1])


@pytest.mark.parametrize(
    "path,value",
    [
        ("i", 1),
        ("j", 0),
        ("rgb", ""),
        ("checked_ns", 1),
        ("public.instance", "foreign"),
        ("public.segment", "another:2"),
        ("public.ready_ns", 11),
        ("public.step", 0),
        ("public.present", 100),
        ("public.coins", 0),
        ("public.keys", None),
        ("public.keys", 1),
        ("valid", [True] * 2),
        ("hud.keys", 2),
        ("hud.keys", False),
        ("hud.golden_key", 0),
        ("audit.player.keys", 2),
        ("audit.player.keys", False),
        ("audit.stamp.present", 100),
        ("audit.stamp.present", 102.0),
        ("audit.stamp.locked", 89),
        ("audit.stamp.begin", 11),
        ("audit.stamp.locked", 91),
        ("audit.entities.0.init_seed", 100.0),
        ("audit.entities.0.dead", True),
        ("audit.entities.0.x", float("inf")),
        ("audit.entities.0.hp", float("nan")),
        ("audit.entities.0.subtype", True),
        ("audit.entities.0.animation", 6),
        ("audit.notices.0.step", 0),
        ("audit.notices.0.ordinal", 2),
        ("audit.notices.0.kind", 38.0),
        ("audit.notices.0.amount", -1),
        ("audit.notices.0.amount", True),
        ("audit.notices.0.source_type", True),
        ("audit.notices.0.tick", 92),
        ("info.intervening_renders", 2),
        ("info.intervening_renders", True),
        ("info.paired", 1),
        ("info.valid", 1),
        ("info.selected_ns", 1),
        ("info.selected_ns", 2),
        ("public.observed_ns", 5),
        ("info.source_tick", 90.0),
        ("info.ready_ns", 12.0),
        ("info.terminated", 0),
        ("info.dispatched_ns", 5.5),
        ("checked_ns", 13.0),
        ("info.dispatched", 0),
        ("info.received", 8.0),
        ("info.state.buttons", 256),
        ("info.state.interim_received", 8),
        ("info.state.received", 160),
        ("info.state.x", "100.0"),
        ("info.state.card", "0"),
        ("info.state.vy", float("inf")),
    ],
)
def test_foreign_or_inconsistent_records_are_not_outcomes(path, value):
    rows = [_row(0), _row(1)]
    cur = rows[-1]
    *parts, field = path.split(".")
    for part in parts:
        cur = cur[int(part) if part.isdigit() else part]
    cur[field] = value
    with pytest.raises(ValueError):
        score(_COIN, _RECIPE, rows)


@pytest.mark.parametrize("field", ["entities", "notices"])
def test_empty_objects_cannot_replace_callback_or_entity_arrays(field):
    rows = [_row(0), _row(1)]
    rows[1]["audit"][field] = {}
    with pytest.raises(ValueError):
        score(_COIN, _RECIPE, rows)


def test_task_admission_rejects_duplicate_entity_identity():
    rows = [_row(0), _row(1)]
    rows[1]["audit"]["entities"].append(rows[1]["audit"]["entities"][1].copy())
    with pytest.raises(ValueError):
        score(_COIN, _RECIPE, rows)


def test_pickup_cannot_claim_a_shooting_action_even_with_a_matching_receipt():
    rows = [_row(0), _row(1)]
    info = rows[1]["info"]
    info.update(dict.fromkeys(("proposed", "selected", "dispatched", "received"), 16))
    info["state"].update(received=16, pressed_received=16, held_shoot=16)
    with pytest.raises(ValueError, match="unregistered key"):
        score(_COIN, _RECIPE, rows)


def test_missing_task_rows_are_malformed_evidence():
    with pytest.raises(ValueError, match="malformed task record"):
        score(_COIN, _RECIPE, None)


def test_wrong_native_seed_or_run_cannot_borrow_a_trial():
    rows = [_row(0), _row(1)]
    for r in rows:
        r["info"]["state"]["seed"] = game_seed(3)
    with pytest.raises(ValueError, match="start"):
        score(_COIN, _RECIPE, rows)
    rows = [_row(0), _row(1)]
    for r in rows:
        r["i"] = 44
    with pytest.raises(ValueError):
        score(_COIN, _RECIPE, rows)


@pytest.mark.parametrize(
    "field", ["audit", "info", "state", "public", "valid", "hud", "checked_ns"]
)
def test_missing_provenance_is_not_a_scored_failure(field):
    rows = [_row(0), _row(1)]
    if field == "state":
        del rows[1]["info"][field]
    else:
        del rows[1][field]
    with pytest.raises(ValueError, match="record"):
        score(_COIN, _RECIPE, rows)
