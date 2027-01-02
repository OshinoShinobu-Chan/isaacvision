import numpy as np
import pytest

from isaacvision.gym.bridge.actions import CANDIDATES, ESC
from isaacvision.models.worldtoken.actions import MASKS
from isaacvision.models.worldtoken.features import (
    auxiliary,
    goal_vector,
    legal,
    timed_goal,
)


def test_goal_status_empty_resource_limits_and_remaining_are_distinct():
    goal = {"verb": "try_place", "object": "bomb", "on_failure": "leave", "bomb_limit": 1}
    present = goal_vector(goal, remaining=0)
    assert present[0] == 1 and present[106] == 1 and present[116] == 1
    assert not np.array_equal(present, goal_vector(goal, remaining=1))
    assert np.array_equal(goal_vector(goal, ready=False), np.zeros(128, np.float32))
    assert goal_vector(goal, expired=True)[3] == 1
    assert goal_vector({"empty": True})[:4].tolist() == [0, 1, 1, 0]
    assert not np.array_equal(goal_vector({"empty": True}), goal_vector(goal))


@pytest.mark.parametrize(
    ("evidence", "ready", "decision", "usable"),
    [(10, 10, 10, True), (10, 11, 11, True), (12, 11, 13, False), (10, 12, 11, False)],
)
def test_timed_goal_uses_only_publicly_ready_goal(evidence, ready, decision, usable):
    goal = {"verb": "pickup", "object": "key"}
    vector, actual = timed_goal(goal, evidence_ns=evidence, ready_ns=ready, decision_ns=decision)
    assert actual is usable
    assert bool(vector[0] == 1) is usable


def test_timed_goal_not_ready_and_expired_hide_the_task():
    goal = {"verb": "pickup", "object": "coin"}
    vector, usable = timed_goal(goal, evidence_ns=1, ready_ns=None, decision_ns=2)
    assert not usable and not vector.any()
    expired, usable = timed_goal(goal, evidence_ns=1, ready_ns=1, decision_ns=2, expired=True)
    assert not usable and expired[3] == 1
    assert expired.sum() == 1


def test_auxiliary_unknown_counts_prior_raw_code_durations_and_types():
    action = MASKS[-1]
    held = [1 if action & (1 << bit) else 0 for bit in range(12)]
    values, valid = auxiliary([0, None, 7], [True, False, True], action, held, 32)
    assert values.shape == (32, 128) and values.dtype == np.float32
    assert valid.dtype == np.bool_
    assert valid[:4].tolist() == [True, True, True, True]
    assert values[0, 0] == 1 and values[0, 4] == 1 and values[0, 5] == 0
    assert values[1, 1] == 1 and values[1, 4] == 0 and values[1, 5] == 0
    assert values[0, :3].tolist() != values[1, :3].tolist()
    assert values[3, 6:18].tolist() == [float(bool(action & (1 << bit))) for bit in range(12)]
    np.testing.assert_allclose(values[3, 18:30], np.asarray(held, dtype=np.float32) / 96)
    assert values[3, 30] == action / 4095


def test_legal_tracks_only_allowed_mask_subset_in_mask_order():
    allowed = (0, MASKS[9], MASKS[-1])
    result = legal(allowed)
    assert result.shape == (720,) and result.dtype == np.bool_
    assert np.flatnonzero(result).tolist() == [MASKS.index(mask) for mask in allowed]
    assert ESC not in MASKS
    assert legal(MASKS).all()
    assert len(CANDIDATES) == 721


@pytest.mark.parametrize("slots", [4, 8, 32])
def test_auxiliary_pads_unused_slots_and_scales_hud_by_public_limits(slots):
    values, mask = auxiliary([999, 99, 99], [True] * 3, 0, [0] * 12, slots)
    assert mask[:4].all()
    assert not mask[4:].any() and not values[4:].any()
    assert values[0, 5] == 1 and values[1, 5] == 1 and values[2, 5] == 1


def test_zero_key_budget_keeps_its_limit_and_balance_presence_bits():
    goal = {"verb": "approach_if_locked", "object": "door", "on_failure": "leave", "key_limit": 0}
    expected = goal_vector(goal)
    assert expected[106:120].tolist() == [0] * 5 + [1, 1, 0, 0, 0, 0, 0, 1, 0]
    assert np.array_equal(goal_vector(goal, remaining=0), expected)
