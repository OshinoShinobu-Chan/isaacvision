"""Check the public projection after the supervisor has admitted the native receipts."""

from isaacvision.models.worldtoken.actions import MASKS
from isaacvision.pretrain.scenario.permissions import permissions
from isaacvision.pretrain.scenario.schedule import MOVING_SETUP
from isaacvision.pretrain.teacher.handoff import project_reviewed


def _project(masks, *, setup=()):
    trace = dict(
        goal={"verb": "switch", "object": "active_slot"},
        allowed=list(permissions(("move", "Ctrl"))),
        records=[
            dict(
                public=dict(coins=j, bombs=2, keys=1),
                valid=[True, True, True],
                info=dict(received=mask),
                audit={"private": "must not escape"},
                pixels="private",
            )
            for j, mask in enumerate((0, *setup, *masks))
        ],
        secret="private",
    )
    return project_reviewed(trace, len(setup))


def test_project_features_precede_each_actual_label_and_track_holds():
    masks = (256, 264, 8, 0)
    result = _project(masks)
    assert set(result) == {"goal", "allowed", "steps"}
    steps = result["steps"]
    assert [step["previous"] for step in steps] == [0, 256, 264, 8]
    assert [step["held"] for step in steps] == [
        [0] * 12,
        [0] * 8 + [1] + [0] * 3,
        [0] * 3 + [1] + [0] * 4 + [2] + [0] * 3,
        [0] * 3 + [2] + [0] * 8,
    ]
    assert [step["label"] for step in steps] == [MASKS.index(mask) for mask in masks]
    assert all(set(step) == {"counts", "valid", "previous", "held", "label"} for step in steps)


def test_current_label_cannot_change_current_features_after_long_hold():
    first, second = [_project([256] * 16 + [last, 0])["steps"][16] for last in (264, 8)]
    assert first["label"] != second["label"]
    assert first["previous"] == second["previous"] == 256
    assert first["held"] == second["held"]
    assert first["held"][8] == 16


def test_moving_preparation_does_not_leak_into_the_public_action_history():
    (first,) = _project([0], setup=MOVING_SETUP)["steps"]
    assert first["label"] == MASKS.index(0)
    assert first["previous"] == 0 and first["held"] == [0] * 12
    assert first["counts"] == [5, 2, 1]
