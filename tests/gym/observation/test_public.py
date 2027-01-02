"""Verify availability and the public allowlist without a game."""

from dataclasses import asdict, replace

import pytest

from isaacvision.gym.observation import PublicView, counts_at
from isaacvision.gym.observation.public import decode_hud

_STATE = dict(run=7, step=1, tick=21, present=120, paused=0, controls=1)
_STAMP = ["7", "1", "21", "120"]
_VIEW = PublicView("a", "a:7", 7, 1, 21, 120, 10, 15, 1, 0, None)


def test_late_missing_foreign_or_reset_values_do_not_become_zero():
    unknown = (None, None, None)
    assert counts_at(_VIEW, _VIEW.identity, 15) == (1, 0, None)
    assert _VIEW.valid == (True, True, False)
    assert counts_at(_VIEW, _VIEW.identity, 14) == unknown
    assert counts_at(None, _VIEW.identity, 22) == unknown
    for key, value in zip(
        ("instance", "segment", "run", "step", "tick", "present"),
        ("b", "a:7:1", 8, 2, 22, 122),
        strict=True,
    ):
        other = replace(_VIEW, **{key: value})
        assert counts_at(_VIEW, other.identity, 30) == unknown
    assert decode_hud([*_STAMP, "?"], _STATE) == unknown


@pytest.mark.parametrize(
    "field", ["1", "01,0,0", "1000,0,0", "0,100,0", "0,0,100", "-1,2,3", "a,2,3", "0,1,2,3"]
)
def test_exact_count_shape_and_bounds(field):
    with pytest.raises(ValueError):
        decode_hud([*_STAMP, field], _STATE)


def test_hidden_replacements_cannot_change_order_or_content():
    fields = [*_STAMP, "999,98,0"]
    for private in ({}, {"room": 31, "seed": "hidden", "rewards": ["future"]}):
        assert decode_hud(fields, {**_STATE, **private}) == (999, 98, 0)


def test_recorded_readings_are_checked_when_reopened():
    record = asdict(_VIEW)
    assert PublicView.from_record(record) == _VIEW
    for bad in (dict(ready_ns=9), dict(keys=False), dict(run=True), dict(coins=-1), dict(extra=0)):
        with pytest.raises(ValueError):
            PublicView.from_record(record | bad)
    del record["present"]
    with pytest.raises(ValueError):
        PublicView.from_record(record)
