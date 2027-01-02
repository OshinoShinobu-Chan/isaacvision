"""The action dictionary is shared by all users of the N1 action head."""

import pytest

from isaacvision.gym.bridge.actions import CANDIDATES, CTRL, ESC
from isaacvision.models.worldtoken.actions import ACTION_VERSION, CLASSES, MASKS, advance


def test_sparse_model_dictionary_excludes_pause_and_preserves_class_order():
    assert MASKS == CANDIDATES[:-1]
    assert len(MASKS) == len(CLASSES) == 720
    assert all(MASKS[CLASSES[m]] == m for m in MASKS)
    assert CLASSES[CTRL] == 45
    assert ESC not in CLASSES
    assert (
        ACTION_VERSION
        == "iv720-v1-b032e2c55c7fec6ef76d8ed4c53b4c1ffe442f5979746d1faf911b0bda64eff2"
    )
    with pytest.raises(TypeError):
        CLASSES[CTRL] = 1


def test_advance_preserves_full_raw_action_and_caps_continuous_hold_at_96():
    action = MASKS[-1]
    assert advance([0] * 12, action) == [int(bool(action & (1 << bit))) for bit in range(12)]
    held = [96 if action & (1 << bit) else 3 for bit in range(12)]
    assert advance(held, action) == [96 if action & (1 << bit) else 0 for bit in range(12)]
    assert advance(held, 0) == [0] * 12
