"""Acceptance checks for the separately audited four-task viewport."""

from dataclasses import replace

import numpy as np
import pytest

from isaacvision.gym.observation import PublicView
from isaacvision.pretrain.observation import verify
from isaacvision.pretrain.observation.pixels import _UNKNOWN

from .test_check_hud import _counts


def _evidence():
    clock = dict(run=2, step=0, tick=90, present=425)
    profile = dict(instance="screen", segment="screen:2", ready_ns=11)
    view = PublicView(**profile, **clock, observed_ns=5, coins=0, bombs=1, keys=0)
    info = dict(**profile, state=dict(**clock, bombs=1, controls=1, paused=0))
    audit = dict(
        stamp=clock,
        player=dict(coins=0, keys=0, golden_key=1, screen_x=214, screen_y=120),
        grid=[dict(type=2, x=400, y=280)],
        entities=[
            dict(type=5, variant=30, screen_x=110, screen_y=120),
            dict(type=5, variant=20, screen_x=318, screen_y=120),
        ],
    )
    visible = dict(
        key=(110, 120),
        coin=(318, 120),
        player=(214, 120),
        rocks=((265, 120),),
        golden_key=True,
        enemy=None,
        projectile=None,
        golden_chest=None,
    )
    return view, info, audit, visible


def test_verified_digits_do_not_depend_on_private_room_metadata(monkeypatch):
    view, info, audit, _ = _evidence()
    row = dict(coins=0, bombs=1, keys=0, golden_key=True)
    monkeypatch.setattr(verify, "read_hud", lambda rgb: row)
    assert row == verify.verify_hud(None, view, info["state"], audit["player"])
    audit.update(reward="future", seed=1, entities=[], grid=[], other_room="secret")
    assert row == verify.verify_hud(None, view, info["state"], audit["player"])
    audit["player"]["golden_key"] = 0
    with pytest.raises(ValueError, match="icon"):
        verify.verify_hud(None, view, info["state"], audit["player"])


def test_two_missing_readings_cannot_confirm_a_native_resource_count(monkeypatch):
    view, info, audit, _ = _evidence()
    monkeypatch.setattr(
        verify, "read_hud", lambda rgb: dict(coins=0, bombs=1, keys=None, golden_key=True)
    )
    with pytest.raises(ValueError, match="disagree"):
        verify.verify_hud(None, replace(view, keys=None), info["state"], audit["player"])


def test_erased_optional_digit_cannot_admit_a_different_count(monkeypatch):
    # A pixel-only reader cannot distinguish a perfectly repainted background
    # from an absent glyph. Both independent same-draw values must still agree.
    view, info, audit, _ = _evidence()
    rgb = _counts("100")
    rgb[122:136] = _counts("01")[98:112]
    rgb[146:160] = _counts("00")[98:112]
    monkeypatch.setattr("isaacvision.pretrain.observation.check_hud._key_icon", lambda rgb: True)
    audit["player"]["coins"] = 100
    view = replace(view, coins=100)
    assert verify.verify_hud(rgb, view, info["state"], audit["player"])["coins"] == 100
    rgb[98:112, 92:102] = (7, 0, 0)
    with pytest.raises(ValueError, match="digits"):
        verify.verify_hud(rgb, view, info["state"], audit["player"])
    with pytest.raises(ValueError, match="disagree"):
        verify.verify_hud(rgb, replace(view, coins=10), info["state"], audit["player"])


def test_visual_start_reuses_hud_and_one_validated_room_crop(monkeypatch):
    rgb = np.zeros((480, 854, 3), dtype=np.uint8)
    hud = {"coins": 1, "bombs": 2, "keys": 3, "golden_key": True}
    calls = []
    visible = {"player": (214, 120), "rocks": ()}

    monkeypatch.setattr(verify, "_room_visible", lambda frame, floor: calls.append("room") or True)
    monkeypatch.setattr(
        verify, "inspect_start", lambda frame, floor: calls.append("geometry") or visible
    )
    monkeypatch.setattr(verify, "incoming", lambda floor: calls.append("projectile") or None)

    assert verify.visual_start(rgb, hud) == {
        **visible,
        "projectile": None,
        "golden_key": True,
    }
    assert calls == ["room", "geometry", "projectile"]

    rgb[1, 1] = 1
    calls.clear()
    result = verify.visual_start(rgb, hud)
    assert result == {**_UNKNOWN, "projectile": None, "golden_key": True}
    assert calls == []


def test_collision_without_a_visible_rock_is_not_a_clear_path():
    _, _, audit, visible = _evidence()
    verify.check_anchors(visible, audit)
    verify.check_anchors(dict(visible, rocks=((264, 120),)), audit)
    with pytest.raises(ValueError, match="rock"):
        verify.check_anchors(dict(visible, rocks=()), audit)
    with pytest.raises(ValueError, match="rock"):
        verify.check_anchors(dict(visible, rocks=((263, 120),)), audit)
    for name in ("player", "coin", "key"):
        with pytest.raises(ValueError, match=name):
            verify.check_anchors(dict(visible, **{name: None}), audit)
    with pytest.raises(ValueError, match="projectile"):
        verify.check_anchors(dict(visible, projectile=(150, 120)), audit)
