"""Receipt-level checks for the two-phase cross-room protocol."""

import pytest

from isaacvision.gym.bridge.protocol import check_arrival, check_departure, check_step


def _receipt(**changes):
    state = dict(
        run=2,
        seed="B91Y 9THH",
        character=0,
        step=10,
        room=1,
        stage=1,
        tick=20,
        present=256,
        controls=1,
        paused=0,
        input_tick=20,
        extra_animation=0,
        queried=255,
        received=4,
        interim_queried=255,
        interim_received=4,
        held_shoot=0,
        buttons=0,
        pressed_queried=0,
        pressed_received=0,
        triggered_queried=0,
        triggered_received=0,
        frozen_renders=0,
    )
    return state | changes


def _edge(**changes):
    return _receipt(
        **(dict(tick=21, input_tick=21, step=11, present=257, controls=0, paused=1) | changes)
    )


def _arrived(**changes):
    return _receipt(
        **(
            dict(
                tick=22,
                input_tick=22,
                step=11,
                present=278,
                room=2,
                received=0,
                interim_received=0,
            )
            | changes
        )
    )


def test_crossing_receipts_leave_ordinary_step_timing_unchanged():
    old, edge, arrived = _receipt(), _edge(), _arrived()
    assert check_step(old, edge, 4, 24) == (False, False)
    assert check_step(old, arrived, 4, 24) == (False, False)
    check_departure(old, edge, 4)
    check_arrival(edge, arrived, "room")
    check_arrival(edge, _arrived(stage=2, room=1), "level")
    with pytest.raises(ValueError):
        check_arrival(edge, _arrived(), "level")


def test_level_candidate_requires_a_queried_movement_receipt():
    edge = _edge(queried=0, received=0)
    with pytest.raises(ValueError):
        check_departure(_receipt(), edge, 4)
    check_departure(_receipt(), edge, 4, level_candidate=True)
    check_arrival(edge, _arrived(room=1, stage=2), "level")
    with pytest.raises(ValueError):
        check_arrival(edge, _arrived(), "room")
    with pytest.raises(ValueError):
        check_departure(_receipt(), _edge(queried=0), 4, level_candidate=True)
    with pytest.raises(ValueError):
        check_departure(_receipt(), edge, 4 | 256, level_candidate=True)


@pytest.mark.parametrize(
    "changes",
    [
        dict(run=1),
        dict(seed="B91H PXV4"),
        dict(step=10),
        dict(present=258),
        dict(controls=1),
        dict(paused=0),
        dict(input_tick=20),
        dict(queried=15),
        dict(received=1),
        dict(interim_received=0),
        dict(room=2),
        dict(stage=2),
        dict(frozen_renders=3),
    ],
)
def test_invalid_or_stale_departure_is_rejected(changes):
    with pytest.raises(ValueError):
        check_departure(_receipt(), _edge(**changes), 4)


@pytest.mark.parametrize(
    "changes",
    [
        dict(run=1),
        dict(step=12),
        dict(present=258),
        dict(tick=23),
        dict(input_tick=21),
        dict(controls=0),
        dict(paused=1),
        dict(room=1),
        dict(stage=2),
        dict(queried=0),
        dict(interim_queried=0),
        dict(received=4),
        dict(interim_received=4),
        dict(held_shoot=16),
        dict(buttons=256),
        dict(triggered_received=256, triggered_queried=256),
        dict(pressed_received=4, pressed_queried=4),
    ],
)
def test_non_neutral_or_unconfirmed_arrival_is_rejected(changes):
    with pytest.raises(ValueError):
        check_arrival(_edge(), _arrived(**changes), "room")
