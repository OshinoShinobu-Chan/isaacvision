"""Check the action history boundary independently of the native window."""

import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from isaacvision.gym.observation import PublicView
from isaacvision.pretrain.observation import verify
from isaacvision.pretrain.runtime.artifacts import canonical
from isaacvision.pretrain.scenario import live
from isaacvision.pretrain.scenario.identity import check_receipt
from isaacvision.pretrain.scenario.live import capture, match, match_contrast


def pair():
    state = dict(
        run=2,
        seed="AAAA AAAA",
        stage=1,
        room=84,
        character=0,
        step=0,
        tick=90,
        present=511,
        controls=1,
        paused=0,
        queried=0,
        received=0,
        held_shoot=0,
        buttons=0,
        extra_animation=0,
        frozen_renders=0,
        pressed_queried=0,
        pressed_received=0,
        triggered_queried=0,
        triggered_received=0,
    )
    before = dict(instance="test", segment="test:2", ready_ns=1, state=state)
    stepped = dict(
        state,
        step=1,
        tick=91,
        present=513,
        input_tick=91,
        received=8,
        queried=255,
        interim_received=0,
        interim_queried=255,
        pressed_queried=1008,
        triggered_queried=3840,
    )
    after = dict(
        before,
        state=stepped,
        kind="step",
        source_tick=90,
        source_present=511,
        source_ready_ns=1,
        valid=True,
        paired=True,
        terminated=False,
        truncated=False,
        dropped=0,
        intervening_renders=1,
        paused=False,
        proposed=8,
        selected=8,
        dispatched=8,
        received=8,
        selected_ns=2,
        dispatched_ns=3,
        response_ns=4,
        ready_ns=5,
    )
    return before, after


@pytest.mark.parametrize(
    "field,value",
    [
        ("proposed", 2),
        ("selected", 2),
        ("dispatched", 2),
        ("received", 2),
        ("received", 8.0),
        ("valid", False),
        ("paired", False),
        ("dropped", 1),
        ("source_ready_ns", 2),
        ("source_tick", 91),
        ("source_present", 513),
        ("instance", "other"),
        ("segment", "test:3"),
        ("response_ns", 6),
        ("selected_ns", 4),
        ("state.tick", 92),
        ("state.input_tick", 90),
        ("state.room", 85),
        ("state.interim_received", 1),
        ("state.received", 2),
        ("state.step", 10),
        ("state.controls", 0),
    ],
)
def test_step_cannot_be_its_own_antecedent(field, value):
    before, after = pair()
    window = before["ready_ns"], after["ready_ns"]
    check_receipt(before, after, 8, window=window)
    altered = deepcopy(after)
    if field.startswith("state."):
        altered["state"][field.split(".")[1]] = value
    else:
        altered[field] = value
    with pytest.raises(ValueError):
        check_receipt(before, altered, 8, window=window)


def test_invalid_summaries_cannot_be_paired():
    with pytest.raises(ValueError):
        match({}, {})


@pytest.mark.parametrize(
    ("end", "cut", "receipt"),
    [
        (True, False, {"reason": "death"}),
        (False, True, {"reason": "fault"}),
        (False, False, {"transition": "room"}),
    ],
)
def test_preparation_stops_on_the_first_invalid_step(monkeypatch, end, cut, receipt):
    calls = []

    def step(mask):
        calls.append(mask)
        return None, 0, end, cut, dict(receipt, valid=False)

    trial = SimpleNamespace(seed=1, placement=object(), setup=(4, 4, 0))
    env = SimpleNamespace(reset=lambda **kwargs: (None, {}), step=step)
    monkeypatch.setattr(live, "capture", lambda *args, **kwargs: {})
    with pytest.raises(ValueError, match="preparation interrupted"):
        live.capture_start(env, trial)
    assert calls == [4]


def test_capture_binds_private_run_and_step_for_replay(monkeypatch):
    before, _ = pair()
    before["state"]["bombs"] = 1
    view = PublicView("test", "test:2", 2, 0, 90, 511, 1, 1, 0, 1, 0)
    audit = dict(stamp=before["state"], player=dict(coins=0, keys=0, golden_key=0), notices=())
    env = SimpleNamespace(observe_public=lambda: view, scene_evidence=lambda: audit)
    pending, snapshots = [], []
    hud = dict(coins=0, bombs=1, keys=0, golden_key=False)
    monkeypatch.setattr(verify, "read_hud", lambda rgb: hud)
    monkeypatch.setattr(live, "visual_start", lambda rgb, hud: {"player": (12, 13)})

    def store(rgb, row):
        pending.append(row)
        snapshots.append(canonical(row))

    record = capture(env, np.zeros((1, 1, 3), dtype=np.uint8), before, geometry=True, store=store)
    assert (record["i"], record["j"]) == (2, 0)
    assert record["training_eligible"] is False
    assert pending[0] is record
    assert snapshots == [canonical(record)]
    saved = json.loads(snapshots[0])
    assert saved["checked_ns"] >= view.ready_ns
    assert saved["audit"]["notices"] == [] and saved["pixels"]["player"] == [12, 13]
    assert saved["hud"] == hud


@pytest.mark.parametrize("failure", ["digits", "geometry"])
def test_capture_preserves_unconfirmed_draw_before_visual_failure(monkeypatch, failure):
    before, _ = pair()
    before["state"]["bombs"] = 1
    view = PublicView("test", "test:2", 2, 0, 90, 511, 1, 1, 0, 1, 0)
    audit = dict(stamp=before["state"], player=dict(coins=0, keys=0, golden_key=0))
    env = SimpleNamespace(observe_public=lambda: view, scene_evidence=lambda: audit)
    rgb = np.zeros((1, 1, 3), dtype=np.uint8)
    pending = []
    hud = dict(coins=int(failure == "digits"), bombs=1, keys=0, golden_key=False)

    def store(image, row):
        assert image is rgb
        pending.append(row)

    def fail_geometry(*_):
        raise ValueError("geometry")

    monkeypatch.setattr(verify, "read_hud", lambda rgb: hud)
    monkeypatch.setattr(live, "visual_start", fail_geometry)
    with pytest.raises(ValueError, match=failure):
        capture(env, rgb, before, geometry=True, store=store)
    (record,) = pending
    assert record["info"] == before and record["audit"] == audit
    assert record["training_eligible"] is False
    assert "checked_ns" not in record and "pixels" not in record
    assert ("hud" in record) == (failure == "geometry")


def test_chest_contrast_permits_resource_change_only():
    frame: dict = {
        "public": {"keys": 1},
        "hud": {"keys": 1, "golden_key": False},
        "pixels": {"golden_key": False},
        "audit": {"player": {"keys": 1, "golden_key": 0}},
        "state": {"x": 320.0},
    }
    left = {"frames": [frame]}
    other = deepcopy(frame)
    other["public"]["keys"] = other["hud"]["keys"] = other["audit"]["player"]["keys"] = 0
    other["hud"]["golden_key"] = other["pixels"]["golden_key"] = True
    other["audit"]["player"]["golden_key"] = 1
    right = {"frames": [other]}
    match_contrast("chest", left, right)
    with pytest.raises(ValueError):
        match_contrast("pickup", left, right)
    other["state"]["x"] += 1
    with pytest.raises(ValueError, match="state.x"):
        match_contrast("chest", left, right)
