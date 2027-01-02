from __future__ import annotations

import pytest

from isaacvision.pretrain.evaluation.ctrl import evaluate


def row(
    *,
    active=34,
    reserve=None,
    charge=None,
    reserve_charge=None,
    card=2,
    primary="book",
    card_pixel=True,
    backpack=True,
    action=0,
    ctrl_queried=True,
    press_ack=True,
    edge_ack=True,
    direction_queried=255,
    x=320.0,
    y=280.0,
    vx=None,
    vy=None,
    entities=(),
    notices=(),
):
    reserve = (34 if active == 105 else 105) if reserve is None else reserve
    charge = (6 if active == 105 else 3) if charge is None else charge
    reserve_charge = (3 if active == 105 else 6) if reserve_charge is None else reserve_charge
    ctrl_down = bool(action & 256)
    movement = action & 0x0F
    return {
        "info": {
            "received": action,
            "state": {
                "active": active,
                "charge": charge,
                "card": card,
                "buttons": 256 if ctrl_down else 0,
                "queried": direction_queried,
                "received": movement,
                "pressed_queried": 256 if ctrl_down and ctrl_queried else 0,
                "pressed_received": 256 if ctrl_down and press_ack else 0,
                "triggered_queried": 256 if ctrl_down and edge_ack else 0,
                "triggered_received": 256 if ctrl_down and edge_ack else 0,
                "x": x,
                "y": y,
                "vx": (1.0 if movement & 8 else (-1.0 if movement & 2 else 0.0))
                if vx is None
                else vx,
                "vy": (1.0 if movement & 4 else (-1.0 if movement & 1 else 0.0))
                if vy is None
                else vy,
            },
        },
        "pixels": {
            "primary": primary,
            "card": card_pixel,
            "backpack": backpack,
            "player": [214, 120],
        },
        "audit": {
            "player": {"reserve": reserve, "reserve_charge": reserve_charge},
            "entities": list(entities),
            "notices": list(notices),
        },
    }


def card_entity(seed=7):
    return {"type": 5, "variant": 300, "subtype": 2, "init_seed": seed, "visible": 1}


def test_switch_active_accepts_single_tap_and_one_visible_swap():
    records = [row(), row(active=105, primary="dice", action=256), row(active=105, primary="dice")]
    result = evaluate("switch_active", records)
    assert result["success"] is True
    assert result["completed"] == 2
    assert result["mistakes"] == 0
    assert result["metrics"]["ctrl_press_edges"] == 1


def test_switch_active_rejects_hold_and_repeat_switch():
    records = [
        row(),
        row(active=105, primary="dice", action=256),
        row(active=34, primary="book", action=256),
        row(active=34, primary="book"),
    ]
    result = evaluate("switch_active", records)
    assert result["success"] is False
    assert result["completed"] is None
    assert result["mistakes"] >= 1


def test_switch_active_rejects_more_than_one_held_step():
    records = [
        row(),
        row(active=105, primary="dice", action=256),
        row(active=105, primary="dice", action=256),
        row(active=105, primary="dice"),
    ]
    result = evaluate("switch_active", records)
    assert result["success"] is False
    assert result["completed"] is None
    assert result["metrics"]["hold_length"] == 2
    assert result["metrics"]["release_delay"] == 2


def test_overlapping_edge_and_slot_change_are_one_extra_operation():
    records = [
        row(),
        row(active=105, primary="dice", action=256),
        row(active=105, primary="dice"),
        row(action=256),
        row(),
    ]
    result = evaluate("switch_active", records)
    assert not result["success"]
    assert result["metrics"]["active_changes"] == 2
    assert result["mistakes"] == 1


def test_early_release_is_recorded_even_without_an_effect():
    rows = [row()] + [row(active=105, primary="dice", action=256) for _ in range(4)]
    rows.append(row(active=105, primary="dice"))
    result = evaluate("drop_card", rows)
    assert not result["success"]
    assert result["metrics"]["hold_length"] == 4
    assert result["metrics"]["release_step"] == 5


def test_switch_active_rejects_missing_edge_without_index_error():
    records = [row(), row(active=105, primary="dice", action=0)]
    result = evaluate("switch_active", records)
    assert result["success"] is False
    assert result["completed"] is None


@pytest.mark.parametrize(
    "changed",
    [
        {"reserve": 999},
        {"reserve_charge": 4},
        {"charge": 3},
        {"after_primary": "book"},
        {"ctrl_queried": False},
        {"press_ack": False},
        {"edge_ack": False},
    ],
)
def test_switch_active_rejects_unverified_slot_charge_icon_or_ctrl_receipt(changed):
    before = row()
    after = row(
        active=105,
        primary=changed.get("after_primary", "dice"),
        action=256,
        **{key: value for key, value in changed.items() if key != "after_primary"},
    )
    result = evaluate("switch_active", [before, after, row(active=105, primary="dice")])
    assert result["success"] is False


def test_drop_card_requires_drop_feedback_release_and_recovery():
    records = [row()]
    records += [row(active=105, primary="dice", action=256) for _ in range(3)]
    records += [
        row(
            active=105,
            primary="dice",
            card=0,
            card_pixel=False,
            backpack=False,
            action=256,
            entities=[card_entity()],
        )
    ]
    records += [row(active=105, primary="dice", card=0, card_pixel=False, backpack=False, action=0)]
    records += [row(active=105, primary="dice", card=0, card_pixel=False, backpack=False, action=1)]
    result = evaluate("drop_card", records)
    assert result["success"] is True
    assert result["completed"] == 6
    assert result["recovery"] == 2
    assert [event["kind"] for event in result["events"]] == ["active_switch", "card_drop"]


def test_drop_card_does_not_count_movement_before_release_as_recovery():
    records = [row()]
    records += [row(active=105, primary="dice", action=256) for _ in range(2)]
    records += [
        row(
            active=105,
            primary="dice",
            card=0,
            card_pixel=False,
            backpack=False,
            action=256 | 1,
            entities=[card_entity()],
        ),
        row(active=105, primary="dice", card=0, card_pixel=False, backpack=False),
    ]
    result = evaluate("drop_card", records)
    assert result["success"] is False
    assert result["recovery"] is None


@pytest.mark.parametrize("actions", [[256, 0, 256, 256], [256]])
def test_drop_card_rejects_second_or_same_frame_press_edge(actions):
    records = [row()]
    drop_index = len(actions)
    for index, action in enumerate(actions, 1):
        dropped = index == drop_index
        records.append(
            row(
                active=105,
                primary="dice",
                card=0 if dropped else 2,
                card_pixel=not dropped,
                backpack=not dropped,
                action=action,
                entities=[card_entity()] if dropped else [],
            )
        )
    records.append(row(active=105, primary="dice", card=0, card_pixel=False, backpack=False))
    result = evaluate("drop_card", records)
    assert result["success"] is False


@pytest.mark.parametrize("motion", [{"direction_queried": 0}, {"vy": 0.0}])
def test_drop_card_requires_actual_directional_motion_evidence(motion):
    records = [row(), row(active=105, primary="dice", action=256)]
    records.append(
        row(
            active=105,
            primary="dice",
            card=0,
            card_pixel=False,
            backpack=False,
            action=256,
            entities=[card_entity()],
        )
    )
    records.append(row(active=105, primary="dice", card=0, card_pixel=False, backpack=False))
    records.append(
        row(
            active=105,
            primary="dice",
            card=0,
            card_pixel=False,
            backpack=False,
            action=4,
            **motion,
        )
    )
    result = evaluate("drop_card", records)
    assert result["success"] is False
    assert result["recovery"] is None


def test_integer_json_coordinates_cannot_create_motion_lost_in_the_native_frame():
    dropped = dict(card=0, card_pixel=False, backpack=False)
    records = [
        row(),
        row(action=256),
        row(action=256, entities=[card_entity()], **dropped),
        row(x=2**53, **dropped),
        row(action=8, x=2**53 + 1, vx=0, **dropped),
    ]
    result = evaluate("drop_card", records)
    assert not result["success"]
    assert result["metrics"]["movement_step"] is None
    records[-1]["info"]["state"]["x"] += 1
    assert evaluate("drop_card", records)["completed"] == 4


def test_duplicate_callback_ordinal_does_not_create_two_effects():
    notice = {
        "ordinal": 1,
        "tick": 10,
        "kind": 38,
        "target_type": 5,
        "target_variant": 300,
        "target_seed": 7,
    }
    duplicate = {**notice, "ordinal": 2}
    records = [
        row(),
        row(action=256, active=105, primary="dice", notices=[notice, duplicate]),
        row(action=0, active=105, primary="dice"),
    ]
    result = evaluate("switch_active", records)
    assert result["success"] is True
    assert result["metrics"]["duplicate_notices"] == 1
    assert result["mistakes"] == 0
