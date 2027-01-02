"""Synthetic contract tests for the independent HUD checker."""

from hashlib import blake2s

import numpy as np
import pytest

from isaacvision.pretrain.observation.check_hud import read_hud


def _counts(digits="00"):
    """Draw simple synthetic numerals with the native 2x scale and column spacing."""
    logical = np.zeros((240, 427, 3), dtype=np.uint8)
    logical[49:56, 36:54] = (65, 36, 30)
    x = 36
    for digit in digits:
        width = 3 if digit == "1" else 5
        area = logical[49:56, x : x + width]
        area[:] = 255
        if digit == "1":
            area[1:, 0] = 0
        else:
            area[1:-1, 2] = 0
            area[[0, -1], 0] = 0
            area[[0, -1], -1] = 0
        logical[49:56, x + width] = 0
        x += width + 1
    return logical.repeat(2, axis=0).repeat(2, axis=1)


@pytest.mark.parametrize(("digits", "expected"), [("00", 0), ("01", 1), ("11", 11), ("101", 101)])
def test_background_beside_complete_digits_is_not_an_overlay(digits, expected):
    rgb = _counts(digits)
    assert read_hud(rgb)["coins"] == expected
    # A nearby object's dark edge can enter the unused part of the 18-column ROI.
    rgb[98:108, 106:108] = (8, 0, 0)
    rgb[102:106, 104:106] = (8, 0, 0)
    assert read_hud(rgb)["coins"] == expected


@pytest.mark.parametrize("digits", ["", "0", "1"])
def test_truncated_count_is_unknown_even_if_the_remaining_digit_is_recognized(digits):
    assert read_hud(_counts(digits))["coins"] is None


@pytest.mark.parametrize(
    ("x", "color"),
    [
        (36, (8, 0, 0)),  # missing stroke
        (38, (8, 0, 0)),  # inside the numeral
        (41, (255, 255, 255)),  # merged numerals
        (41, (8, 0, 0)),  # overlay in the internal separator
        (47, (255, 255, 255)),  # no final separator
        (52, (255, 255, 255)),  # unreadable extra glyph
    ],
)
def test_background_rule_cannot_hide_bad_strokes_or_spacing(x, color):
    rgb = _counts()
    rgb[102:104, x * 2 : x * 2 + 2] = color
    assert read_hud(rgb)["coins"] is None


def test_hidden_third_digit_and_non_native_blocks_remain_unknown():
    rgb = _counts("001")
    rgb[98:112, 96:104] = (8, 0, 0)
    assert read_hud(rgb)["coins"] is None
    rgb = _counts()
    rgb[102, 72] = 0
    assert read_hud(rgb)["coins"] is None


def test_key_icon_uses_its_entire_silhouette_but_no_neighboring_pixels(monkeypatch):
    import isaacvision.pretrain.observation.check_hud as checker

    # Test the footprint with a synthetic solid signature, independent of game assets.
    rgb = np.full((480, 854, 3), 19, dtype=np.uint8)
    signature = blake2s(bytes([19]) * (71 * 4 * 3), digest_size=16).hexdigest()
    monkeypatch.setattr(checker, "_KEY_ICONS", {signature: False})
    assert read_hud(rgb)["golden_key"] is False
    rgb[164:166, 46:50] = (8, 0, 0)
    assert read_hud(rgb)["golden_key"] is False
    rgb[142, 52] = (8, 0, 0)
    assert read_hud(rgb)["golden_key"] is None


def test_synthetic_unrecognized_frame_stays_unknown() -> None:
    rgb = np.zeros((480, 854, 3), dtype=np.uint8)
    assert read_hud(rgb) == {
        "coins": None,
        "bombs": None,
        "keys": None,
        "golden_key": None,
    }


def test_fields_are_independently_unknown_when_their_evidence_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import isaacvision.pretrain.observation.check_hud as checker

    monkeypatch.setattr(checker, "_count", lambda _rgb, resource, _digits: (12, None, 0)[resource])
    monkeypatch.setattr(checker, "_key_icon", lambda _rgb: False)
    result = read_hud(np.zeros((480, 854, 3), dtype=np.uint8))
    assert result == {"coins": 12, "bombs": None, "keys": 0, "golden_key": False}
