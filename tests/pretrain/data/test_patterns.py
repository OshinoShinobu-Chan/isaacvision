from dataclasses import asdict
from types import SimpleNamespace

import pytest

from isaacvision.models.worldtoken.actions import MASKS
from isaacvision.pretrain.data.patterns import (
    committed_cursor,
    known_projection,
    pattern,
    pattern_cursor,
    pattern_windows,
    patterns,
)


def test_replay_starts_at_the_next_update_without_spending_the_pending_one():
    ids = {"synthetic.0": "sample"}
    first, next_batch = pattern_windows()
    assert len(first) == len(next_batch) == 8
    assert max(sum(w.stop - w.context for w in first[i : i + 2]) for i in range(0, 8, 2)) == 62
    assert pattern_cursor(ids, 0)["next"] == list(map(asdict, first))
    current = pattern_cursor(ids, 1)
    assert current["targets"] == sum(map(len, first))
    assert current["next"] == list(map(asdict, next_batch))
    assert not current["training_eligible"]
    assert pattern_cursor(ids, 2)["unique"] == current["unique"] == 57
    assert pattern_cursor(ids, 2)["targets"] == 2 * current["targets"]
    assert pattern_cursor(ids, 2)["next"] == []
    executed_windows = list(map(asdict, first))
    report = {
        "targets": current["targets"],
        "step": 1,
        "microbatches": [{"windows": executed_windows}],
    }
    assert committed_cursor(ids, [report]) == current
    with pytest.raises(ValueError, match="count"):
        committed_cursor(ids, [dict(report, targets=report["targets"] + 1)])
    executed_windows[0]["start"] = False
    with pytest.raises(ValueError, match="order"):
        committed_cursor(ids, [report])
    executed_windows[0]["start"] = 0
    executed_windows.reverse()
    with pytest.raises(ValueError, match="order"):
        committed_cursor(ids, [report])


def test_patterns_have_independent_channels_and_known_hold_and_release():
    rgb = pattern(0, 0)
    assert rgb.shape == (480, 854, 3)
    assert rgb[0, 0].tolist() == [0, 0, 255]
    assert (pattern(1, 0) != rgb).any() and (pattern(0, 1) != rgb).any()
    data = known_projection(1)
    assert data["steps"][28]["held"][8] == 28
    assert data["steps"][29]["held"][8] == 0
    for i in range(4):
        trial = known_projection(i)
        assert all(MASKS[s["label"]] in trial["allowed"] for s in trial["steps"])
        assert trial["steps"][-1]["label"] == 0
    assert known_projection(2)["goal"] == {"empty": True}


def test_interrupted_synthetic_write_is_discarded_before_rebuilding_the_pool():
    settings = SimpleNamespace(queue_timeout=3, auxiliary_slots=4)
    with patterns(settings, interrupted=True) as (old, episodes, saved_ids):
        pending = old.reserve(1, "synthetic.interrupted", 1)
        assert pending is not None
        old.writer.put(pending, 0, pattern(1, 1))
        with pytest.raises(RuntimeError, match="not published"):
            with old.read(pending, 0, 1):
                pytest.fail("an incomplete write was readable")
        assert old.stats()["reserved"] == 1
    assert old.stats()["free"] == old.capacity
    with patterns(settings) as (fresh, resumed, new_ids):
        assert saved_ids == new_ids
        assert all(resumed[key].ticket != episode.ticket for key, episode in episodes.items())
        with pytest.raises(ValueError, match="another pool"):
            with fresh.read(pending, 0, 1):
                pytest.fail("uncommitted reservation survived restart")
