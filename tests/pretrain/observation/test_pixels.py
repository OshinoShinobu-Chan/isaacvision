import numpy as np
import pytest

from isaacvision.pretrain.observation.pixels import _FLOOR_LEFT, _FLOOR_TOP, inspect_start

_UNKNOWN = {
    "player": None,
    "enemy": None,
    "coin": None,
    "key": None,
    "golden_chest": None,
    "rocks": (),
    "backpack": None,
    "primary": None,
    "card": None,
}


def _room():
    # Procedural color blocks exercise the visible features without game art.
    y, x = np.indices((240, 427))
    tone = 80 + (3 * x + 2 * y) % 31
    frame = np.stack((tone, tone - 20, tone - 34), axis=2).astype(np.uint8)
    heart = frame[17:28, 61:74]
    heart[1, [3, 4, 8, 9]] = 31
    heart[2:7, 3:10] = (210, 8, 8)
    heart[3:6, [1, 11]] = 31
    return frame


def _native(frame):
    return frame.repeat(2, axis=0).repeat(2, axis=1)


def _inspect(rgb):
    frame = rgb[::2, ::2].astype(np.int16)
    return inspect_start(frame, frame[_FLOOR_TOP:208, _FLOOR_LEFT:381])


def _draw_coin(frame, x, y):
    for row, width in enumerate((6, 12, 14, 16, 18, 18, 18, 18, 16, 14, 12, 6), start=y - 9):
        frame[row, x - width // 2 : x + width // 2] = (7, 0, 0)
    for row, width in enumerate((6, 10, 12, 14, 14, 12, 10, 6), start=y - 7):
        frame[row, x - width // 2 : x + width // 2] = (160, 116, 48)


def _draw_key(frame, x, y):
    key = frame[y - 18 : y + 2, x - 6 : x + 8]
    key[:2, 3:11] = 0
    key[2:9, :] = 0
    key[9:14, 4:11] = 0
    key[14:18, 2:12] = 0
    key[18, 1:12] = 0
    key[19, 3:10] = 0
    key[2, 4:10] = (180, 181, 183)
    key[3:8, 1:13] = (180, 181, 183)
    key[8, 5:9] = (180, 181, 183)
    key[4:8, 4:10] = 0
    key[9:14, 7:10] = (180, 181, 183)
    key[14, 7:10] = (203, 204, 206)
    key[15:18, 3:11] = (203, 204, 206)


def _draw_chest(frame, x, y):
    chest = frame[y - 19 : y + 4, x - 15 : x + 15]
    chest[0, 1:-1] = 29
    chest[1:14, :] = 28
    chest[14:22, 1:-1] = 28
    chest[22, 2:-2] = 30
    chest[1:14, 1:-1] = (102, 59, 46)
    chest[14:22, 2:-2] = (104, 70, 19)
    chest[20:22, 1:-1] = (104, 70, 19)
    chest[20:22, [1, -2]] = 28
    chest[1:10, 2:6] = (143, 99, 1)
    chest[1:10, -6:-2] = (143, 99, 1)
    chest[11:15, 13:17] = 10


def _draw_actor(frame, x, head_top, *, horf):
    pale = (206, 165, 162)
    frame[head_top : head_top + 2, x - 7 : x + 7] = pale
    frame[head_top + 2 : head_top + 8, x - 11 : x + 11] = pale
    frame[head_top - 2 : head_top, x - 6 : x + 6] = 0
    if horf:
        frame[head_top + 8 : head_top + 16, x - 10 : x - 8] = pale
        frame[head_top + 8 : head_top + 18, x - 8 : x - 5] = (99, 13, 12)
        frame[head_top + 8 : head_top + 18, x + 4 : x + 7] = (99, 13, 12)
        frame[head_top + 12 : head_top + 23, x - 4 : x + 4] = 0
        return
    frame[head_top + 8 : head_top + 20, x - 3 : x + 3] = pale
    for offset in (-8, 5):
        frame[head_top + 9 : head_top + 12, x + offset : x + offset + 3] = 255
        frame[head_top + 14 : head_top + 20, x + offset : x + offset + 3] = (97, 159, 170)
    frame[head_top + 22 : head_top + 27, x - 5 : x + 5] = pale
    frame[head_top + 27 : head_top + 31, x - 5 : x + 5] = 0


def _draw_rock(frame, x, y):
    frame[y - 16 : y + 10, x - 12 : x + 12] = (53, 40, 20)
    frame[y - 15 : y - 3, x - 11 : x - 2] = (87, 64, 45)


@pytest.mark.parametrize(
    ("coin", "key"),
    [((136, 120), (292, 120)), ((110, 120), (344, 120)), ((344, 94), (84, 94))],
)
def test_pickup_anchors_follow_sprite_location(coin, key):
    frame = _room()
    _draw_coin(frame, *coin)
    _draw_key(frame, *key)
    _draw_chest(frame, 292, 162)
    result = _inspect(_native(frame))
    assert (result["coin"], result["key"], result["golden_chest"]) == (coin, key, (292, 162))
    assert result["player"] is result["enemy"] is None
    assert result["rocks"] == ()


def test_recognizes_stationary_actors_and_reports_only_confirmed_rocks():
    frame = _room()
    _draw_actor(frame, 214, 91, horf=False)
    _draw_actor(frame, 346, 93, horf=True)
    _draw_rock(frame, 266, 120)
    _draw_rock(frame, 162, 120)
    result = _inspect(_native(frame))
    assert result["player"] == (214, 120)
    assert result["enemy"] == (344, 120)
    assert result["rocks"] == ((162, 120), (266, 120))

    frame[105:132, 257:275] = (230, 172, 169)
    assert _inspect(_native(frame))["rocks"] == ((162, 120),)


@pytest.mark.parametrize("x", [86, 346])
def test_shaded_face_edge_must_still_have_two_sockets_and_a_rim(x):
    frame = _room()
    _draw_actor(frame, x, 93, horf=True)
    # The dimmer outline and cheeks keep the same hue as the forehead.
    frame[93, x - 7 : x + 7] = (160, 122, 123)
    frame[101:109, x - 10 : x - 8] = (161, 123, 123)
    assert _inspect(_native(frame))["enemy"] == (x - 2, 120)
    for patch in (
        np.s_[101:111, x - 8 : x - 5],
        np.s_[101:111, x + 4 : x + 7],
        np.s_[91:93, x - 6 : x + 6],
    ):
        covered = frame.copy()
        covered[patch] = (88, 60, 51)
        assert _inspect(_native(covered))["enemy"] is None
    _draw_actor(frame, 214, 93, horf=True)
    assert _inspect(_native(frame))["enemy"] is None


def test_ignores_resource_hud_and_clipped_sprites():
    frame = _room()
    _draw_coin(frame, 24, 70)  # A sprite in the resource HUD column.
    _draw_coin(frame, 50, 110)  # This silhouette crosses the playfield boundary.
    _draw_key(frame, 377, 110)
    _draw_chest(frame, 365, 40)
    result = _inspect(_native(frame))
    assert result["coin"] is result["key"] is result["golden_chest"] is None


def test_singular_pickup_is_unknown_when_two_sprites_qualify():
    frame = _room()
    _draw_coin(frame, 180, 120)
    _draw_coin(frame, 301, 133)
    assert _inspect(_native(frame))["coin"] is None


@pytest.mark.parametrize("x,y,offset,side", [(110, 94, 8, -1), (292, 146, -5, 1)])
def test_lit_chest_rim_requires_a_complete_local_speck(x, y, offset, side):
    frame = _room()
    _draw_chest(frame, x, y)
    col, row = x + offset, y + 3
    frame[row, col] = (119, 119, 121)
    frame[row + 1, col] = (7, 0, 0)
    frame[row + 1, col + side] = (146, 134, 125)
    assert _inspect(_native(frame))["golden_chest"] == (x, y)

    for patch, color in (
        (np.s_[row + 1, col], (75, 55, 37)),  # No dark center.
        (np.s_[row + 1, col + side], (75, 55, 37)),  # Missing second highlight.
        (np.s_[row + 1, col - side], (146, 134, 125)),  # Extra highlight.
        (np.s_[row, col], (0, 0, 0)),
        (np.s_[row, col], (115, 98, 81)),
        (np.s_[row, col], (255, 255, 255)),
        (np.s_[row, col + 1], (119, 119, 121)),  # Two missing rim samples.
        (np.s_[row - 1, col], (230, 172, 169)),  # Interrupted brass edge.
        (np.s_[row - 4, x - 14], (230, 172, 169)),
        (np.s_[y - 7 : y - 3, x - 3 : x + 3], (230, 172, 169)),
        (np.s_[y - 18 : y - 9, x - 13 : x - 9], (230, 172, 169)),
    ):
        damaged = frame.copy()
        damaged[patch] = color
        assert _inspect(_native(damaged))["golden_chest"] is None
    _draw_chest(frame, 203, 118)
    assert _inspect(_native(frame))["golden_chest"] is None


def test_one_unexplained_bright_pixel_is_not_a_chest_rim():
    frame = _room()
    _draw_chest(frame, 238, 94)
    frame[97, 241] = (119, 119, 121)
    assert _inspect(_native(frame))["golden_chest"] is None


@pytest.mark.parametrize("x, ink", [(110, (50, 34, 35)), (344, (45, 32, 32))])
def test_coin_over_dark_printed_floor_legend(x, ink):
    frame = _room()
    _draw_coin(frame, x, 146)
    area = frame[150:154, x - 6 : x + 6]
    area[::2] = ink
    assert _inspect(_native(frame))["coin"] == (x, 146)
    area[1::2] = (10, 10, 10)
    assert _inspect(_native(frame))["coin"] is None


@pytest.mark.parametrize("row", [2, 3])
def test_coin_over_shaded_floor_letters_requires_a_stroke_and_exposed_wood(row):
    frame = _room()
    _draw_coin(frame, 84, 146)
    area = frame[150:154, 78:90]
    area[:, 1] = (37, 25, 25)
    area[3, 0:2] = (36, 25, 25)
    area[:, 4] = (37, 26, 26)
    area[row:, 5] = (37, 26, 26)
    area[row:, 6:] = (38, 26, 26)
    assert _inspect(_native(frame))["coin"] == (84, 146)
    # A solid dark object does not qualify as the floor legend.
    area[:] = (36, 25, 25)
    assert _inspect(_native(frame))["coin"] is None
    # Exactly ten covered pixels must still exclude this candidate.
    area[:] = (60, 41, 30)
    area[:, 1] = (37, 25, 25)
    area[3, 2:6] = (38, 26, 26)
    area[:2, 7:12] = (7, 0, 0)
    assert _inspect(_native(frame))["coin"] is None


def test_overlapping_sprites_require_visible_class_features():
    frame = _room()
    _draw_key(frame, 126, 118)
    frame[105:109, 126:133] = (230, 172, 169)  # Foreground covers the key ring.
    _draw_chest(frame, 273, 153)
    frame[145:150, 266:280] = (230, 172, 169)  # Foreground covers the clasp.
    _draw_coin(frame, 210, 120)
    frame[124:128, 204:216] = (230, 172, 169)
    result = _inspect(_native(frame))
    assert result["coin"] is result["key"] is result["golden_chest"] is None


def _draw_ctrl_hud(frame, *, primary, card):
    slot = frame[16:40, 31:52]
    slot[:] = 255
    slot[1:-1, 1:-1] = (100, 32, 48) if primary == "dice" else 81
    slot[6:11, 7:12] = 22
    if primary == "book":
        slot[17, 3:17] = 178
    reserve = frame[13:29, 17:29]
    if primary == "book":
        reserve[3:10, 2:10] = (100, 32, 48)
        reserve[11:13, 3:9] = 255
    else:
        reserve[3:12, 2:10] = 77
        reserve[5:7, 4:6] = 15
        reserve[13, 2:10] = 255
    if card:
        frame[211:227, 390:402] = (181, 173, 137)
        frame[214:224, 392:400] = (98, 81, 98)
        frame[217:220, 340:367] = 255


@pytest.mark.parametrize(("primary", "card"), [("book", True), ("dice", True), ("dice", False)])
def test_ctrl_hud_exposes_the_visible_slot_and_card(primary, card):
    frame = _room()
    _draw_ctrl_hud(frame, primary=primary, card=card)
    result = _inspect(_native(frame))
    assert (result["primary"], result["card"], result["backpack"]) == (primary, card, card)
    assert result["coin"] is result["key"] is result["golden_chest"] is None


def test_card_feedback_is_independent_of_an_unreadable_active_slot():
    frame = _room()
    _draw_ctrl_hud(frame, primary="book", card=True)
    frame[17:36, 33:49] = (51, 45, 158)
    result = _inspect(_native(frame))
    assert result["card"] is True
    assert result["primary"] is result["backpack"] is None
