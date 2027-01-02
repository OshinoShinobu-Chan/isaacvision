"""Check that the two ends agree on the complete preparation vocabulary."""

from dataclasses import replace
from pathlib import Path

import pytest
from lupa.lua53 import LuaError, LuaRuntime

from isaacvision.gym.bridge.protocol import game_seed
from isaacvision.gym.bridge.scene import Placement, decode_scene

BASE = Placement("pickup", "clear_path", -1, 4, 320, 280, 80)


@pytest.fixture
def module():
    path = Path(__file__).resolve().parents[3] / "isaacvision/gym/mod/iv_scene.lua"
    return LuaRuntime(unpack_returned_tuples=True).execute(path.read_text())


def test_all_kinds_bound_to_their_exact_wire_number(module):
    for i, (family, condition) in enumerate(
        [
            ("pickup", "clear_path"),
            ("pickup", "detour"),
            ("chest", "ordinary_key"),
            ("chest", "no_access"),
            ("chest", "golden_key_only"),
            ("ctrl", "backpack"),
            ("combat", "clear_path"),
            ("combat", "threat"),
            ("pickup", "solo_coin"),
            ("chest", "ordinary_key_detour"),
            ("chest", "no_access_detour"),
            ("chest", "golden_key_only_detour"),
        ],
        1,
    ):
        for seed in (1, 0xFFFFFFFF, 12345, 705, 0xABCDEF01):
            ctrl = family == "ctrl"
            spec = Placement(family, condition, 0 if ctrl else -1, 0 if ctrl else 4, 320, 280, 80)
            seed_text, cmd = spec.prepared_reset(seed)
            parsed = module.parse(cmd)
            assert cmd == spec.command(seed)
            assert len(cmd) < 64 and cmd == f"PREP {game_seed(seed)} {parsed.code}"
            assert parsed.seed == seed_text == game_seed(seed)
            assert (parsed.kind, parsed.x, parsed.y, parsed.dx, parsed.ticks) == (
                i,
                320,
                280,
                0 if ctrl else -160,
                80,
            )


@pytest.mark.parametrize(
    "change",
    [
        {"condition": "ordinary_key"},
        {"family": "ctrl", "condition": "backpack"},
        {"family": "custom"},
        {"side": True},
        {"side": 0},
        {"side": 2},
        {"distance": 2},
        {"distance": 3.0},
        {"distance": 6},
        {"x": 330},
        {"x": 240},
        {"x": 400},
        {"y": 199},
        {"y": 400},
        {"settle_ticks": 69},
        {"settle_ticks": 151},
    ],
)
def test_reject_out_of_scope_preparation_commands(change):
    placement = replace(BASE, **change)
    with pytest.raises(ValueError):
        placement.command(1)


@pytest.mark.parametrize(
    "line",
    [
        "PREP B91Y 9THH 1 1 4 320 280 80\nSTEP 1 0",
        "PREP 0000 1I15 1 1 4 320 280 80",
        "PREP B91Y 9THH 0 1 3 320 280 80",
        "PREP B91Y 9THH 13 1 3 320 280 80",
        "PREP B91Y 9THH 6 1 3 320 280 80",
        "PREP B91Y 9THH 6 -0 0 320 280 80",
        "PREP B91Y 9THH 6 0 0 320 280 070",
        "PREP B91Y 9THH 7 2 3 320 280 80",
        "PREP B91Y 9THH 8 1 5 360 280 80",
        "PREP B91Y 9THH 2 1 4 320 280 69",
        "PREP B91Y 9THH 2 1 4 320 280 151",
        "RESET_ITEMS B91Y 9THH",
        "STEP 1 0",
    ],
)
def test_lua_rejects_malformed_or_out_of_scope_requests(module, line):
    with pytest.raises(LuaError):
        module.parse(line)


STAMP = dict(run=2, step=0, tick=90, present=417, paused=0)
_ENTITY = "5,20,1,12457,80,160.0,280.0,0.0,0.0,110,120,0,0,0,1,0,0,0,4,0,0,0,0,-1,-1,-1,0,0,0,1"
_BODY = (
    "SCENE2:2,0,90,417,10,90:1 -1 4 320 280 80:1,1,15,9,3555555555,2,2,1,90,0:"
    "214,120,0,0,0,0,0,0,0,0,0,0,0,0,1,1.0,10.0,-1.0,0,0,0:"
    "2,120,120,15,0,4;1,80,120,15,0,4:3,3,1,0,8:"
)


def test_scene_fields_are_typed_and_canonicalized():
    data = decode_scene(_BODY + _ENTITY + ":-", BASE, STAMP)
    assert data["stamp"] == dict(run=2, step=0, tick=90, present=417, begin=10, locked=90)
    assert data["room"]["spawn_seed"] == 3555555555
    assert data["player"]["reserve"] == data["player"]["golden_key"] == 0
    assert data["player"]["delay"] == -1.0
    assert [c["index"] for c in data["grid"]] == [1, 2]
    assert data["doors"][0]["slot"] == 3
    assert data["entities"][0]["screen_x"] == 110
    assert data["entities"][0]["visible"] == 1
    assert decode_scene(_BODY + "-:-", BASE, STAMP)["entities"] == ()


@pytest.mark.parametrize("field", ["run", "step", "tick", "present"])
def test_scene_clock_must_match_frame(field):
    with pytest.raises(ValueError, match="stale"):
        decode_scene(_BODY + _ENTITY + ":-", BASE, dict(STAMP, **{field: STAMP[field] + 1}))


@pytest.mark.parametrize(
    "text",
    [
        "",
        _BODY,
        _BODY + _ENTITY + ";" + _ENTITY,
        _BODY + _ENTITY + "|FRAME",
        _BODY + _ENTITY.replace("160.0", "nan"),
        _BODY + _ENTITY.replace("160.0", "1e9999"),
        _BODY + _ENTITY.replace("160.0", "1_60"),
        _BODY + _ENTITY.replace("12457", "4294967296"),
        _BODY + _ENTITY.replace("12457", "00007"),
        _BODY + _ENTITY.replace("12457", "1" * 25),
        _BODY + ";".join(_ENTITY.replace("12457", str(i)) for i in range(65)),
        _BODY.replace("SCENE2", "SCENE1") + "-",
        _BODY.replace("10,90:", "11,90:") + "-",
        _BODY.replace("1 -1 4", "2 -1 4") + "-",
        _BODY.replace("15,9,", "0,9,") + "-",
        _BODY.replace("2,120,120", "1,120,120") + "-",
        _BODY.replace("2,120,120", "135,120,120") + "-",
        _BODY.replace("3,3,1,0,8", "3,3,2,0,8") + "-",
        _BODY.replace("3,3,1,0,8", "8,3,1,0,8") + "-",
        _BODY.replace("3,3,1,0,8", "3,4,1,0,8") + "-",
        _BODY.replace("3,3,1,0,8", "3,3,1,0,8;3,3,1,0,8") + "-",
    ],
)
def test_scene_malformed_evidence_is_never_interpreted_as_empty(text):
    with pytest.raises(ValueError):
        decode_scene(text + ":-", BASE, STAMP)


def test_layout_is_required_exactly_at_reset():
    short = _BODY.rsplit(":", 3)[0] + ":-:-:-:-"
    with pytest.raises(ValueError, match="layout"):
        decode_scene(short, BASE, STAMP)
    frame = dict(STAMP, step=1, tick=91, present=419)
    stamp = "2,1,91,419"
    assert not decode_scene(short.replace("2,0,90,417", stamp), BASE, frame)["grid"]
    with pytest.raises(ValueError, match="layout"):
        decode_scene(_BODY.replace("2,0,90,417", stamp) + "-:-", BASE, frame)


def test_notices_are_private_and_ordered_in_their_own_step():
    prefix = _BODY.rsplit(":", 3)[0].replace("2,0,90,417", "2,1,91,419") + ":-:-:-:"
    stamp = dict(STAMP, step=1, tick=91, present=419)
    contact = "1,91,1,38,5,20,12457,1,555,0,0"
    damage = "2,91,1,11,12,0,444,2,222,1,3.5"
    rows = decode_scene(prefix + contact + ";" + damage, BASE, stamp)["notices"]
    assert [r["amount"] for r in rows] == [0, 3.5]
    for text in (
        damage,
        damage + ";" + contact,
        contact.replace("91", "89"),
        contact.replace("38", "9"),
        contact + ";" + contact,
    ):
        with pytest.raises(ValueError):
            decode_scene(prefix + text, BASE, stamp)
