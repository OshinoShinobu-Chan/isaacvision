from hashlib import sha256

import numpy as np
import pytest

from isaacvision.gym.bridge.actions import CTRL
from isaacvision.models.worldtoken.history import Prefix, counters


def _new():
    return Prefix({"verb": "drop", "object": "card"}, (0, 8, CTRL), 4, evidence_ns=1, ready_ns=3)


def test_held_outlives_cache_and_reset_erases_all_context():
    prefix = _new()
    fields = []
    for i, action in enumerate((CTRL,) * 28 + (0, 8, 8, 0)):
        fields.append(prefix.fields([i, 1, 0], [True] * 3, 3 + i))
        expected = [0] * 12
        expected[8] = i if i <= 28 else 0
        expected[3] = max(i - 29, 0)
        assert prefix.held == expected
        prefix.tokens.append(i)
        prefix.tokens = prefix.tokens[-15:]
        prefix.confirm(action)
    # Pin the input layout used by the released public-features-v2 actors.
    assert sha256(np.asarray(fields, dtype="<f4").tobytes()).hexdigest() == (
        "183bbde7eca691073c869b1c45c338d150ae45c0959371ebb90039dfb1c0c158"
    )
    prefix.close()
    assert prefix.closed and prefix.previous == 0 and prefix.held == [0] * 12 and not prefix.tokens
    with pytest.raises(ValueError):
        prefix.fields([0, 1, 0], [True] * 3, 100)
    assert np.array_equal(_new().fields([0, 1, 0], [True] * 3, 100), fields[0])


def test_segment_goal_is_encoded_once(monkeypatch):
    from isaacvision.models.worldtoken import history

    calls = []
    encode = history.goal_vector

    def record(goal):
        calls.append(goal)
        return encode(goal)

    monkeypatch.setattr(history, "goal_vector", record)
    prefix = _new()
    for now in range(3, 99):
        fields = prefix.fields([0, 0, 0], [True] * 3, now)
        np.testing.assert_array_equal(fields[-128:], prefix.goal)
        prefix.confirm(0)
    assert calls == [{"verb": "drop", "object": "card"}]


@pytest.mark.parametrize("fault", ["early", "extra", "missing", "clock"])
def test_reject_invalid_prefix_or_receipt(fault):
    p = _new()
    if fault not in ("early", "extra"):
        p.fields([0, 0, 0], [True] * 3, 4)
    if fault == "clock":
        p.confirm(0)
    with pytest.raises(ValueError):
        if fault in ("early", "missing", "clock"):
            p.fields([0, 0, 0], [True] * 3, {"early": 2, "missing": 5, "clock": 4}[fault])
        else:
            p.confirm(0)
    assert p.closed


def test_private_fields_are_irrelevant_to_readings():
    row = dict(public=dict(coins=0, bombs=1, keys=2), valid=[True] * 3)
    assert (
        counters(row)
        == counters(dict(row, audit=1, text="b", scene="y"))
        == ([0, 1, 2], [True] * 3)
    )
