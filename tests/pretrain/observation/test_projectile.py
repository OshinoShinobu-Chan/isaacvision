import numpy as np
import pytest

from isaacvision.pretrain.observation.pixels import _FLOOR_LEFT, _FLOOR_TOP
from isaacvision.pretrain.observation.projectile import incoming

_PALETTES = (
    ((3, 0, 0), (66, 5, 8), (99, 11, 16), (105, 105, 106)),
    ((7, 0, 0), (116, 8, 12), (181, 22, 29), (199, 199, 200)),
    ((11, 0, 0), (204, 15, 22), (237, 35, 48), (244, 244, 245)),
)


def _room():
    y, x = np.indices((240, 427))
    tone = 77 + (3 * x + 2 * y) % 33
    frame = np.stack((tone, tone - 21, tone - 34), axis=2).astype(np.uint8)
    heart = frame[17:28, 61:74]
    heart[1, [3, 4, 8, 9]] = 31
    heart[2:7, 3:10] = (210, 8, 8)
    heart[3:6, [1, 11]] = 31
    return frame


def _native(frame):
    return frame.repeat(2, axis=0).repeat(2, axis=1)


def _incoming(rgb):
    native = rgb[::2, ::2].astype(np.int16)
    return incoming(native[_FLOOR_TOP:208, _FLOOR_LEFT:381])


def _draw_orb(frame, x, y, palette=_PALETTES[1]):
    # Abstract concentric disks with a square highlight.
    rows, cols = np.indices((12, 12))
    distance = (rows - 5.5) ** 2 + (cols - 5.5) ** 2
    on_screen = (0 <= cols + x - 6) & (cols + x - 6 < frame.shape[1])
    on_screen &= (0 <= rows + y - 6) & (rows + y - 6 < frame.shape[0])
    layers = (
        distance < 32,
        distance < 14,
        distance < 8.5,
        (3 <= rows) & (rows < 5) & (4 <= cols) & (cols < 6),
    )
    for layer, color in zip(layers, palette, strict=True):
        r, c = np.where(layer & on_screen)
        frame[y - 6 + r, x - 6 + c] = color


@pytest.mark.parametrize("palette", _PALETTES)
@pytest.mark.parametrize("center", [(105, 111), (309, 164)])
def test_finds_a_single_red_orb_on_either_side_in_each_brightness_phase(center, palette):
    frame = _room()
    _draw_orb(frame, *center, palette)
    assert _incoming(_native(frame)) == center


def test_locates_the_sprite_independently_of_shadows_and_other_frames():
    frame = _room()
    frame[150:153, 191:205] = (49, 32, 29)
    assert _incoming(_native(frame)) is None
    _draw_orb(frame, 198, 133)
    assert _incoming(_native(frame)) == (198, 133)
    frame[150:153, 191:205] = (100, 65, 58)  # Remove the shadow.
    assert _incoming(_native(frame)) == (198, 133)
    assert _incoming(_native(_room())) is None


def test_ignores_thin_red_hud_edge_beside_the_playfield():
    frame = _room()
    frame[86:94, 39:49] = (158, 11, 15)
    _draw_orb(frame, 198, 133)
    assert _incoming(_native(frame)) == (198, 133)


@pytest.mark.parametrize(
    "palette",
    [
        ((7, 0, 0), (18, 84, 129), (22, 136, 178), (199, 199, 200)),
        ((7, 0, 0), (116, 0, 0), (181, 0, 0), (199, 199, 200)),
        ((7, 0, 0), (116, 8, 12), (181, 22, 29), (181, 22, 29)),
    ],
    ids=["blue-tear", "blood-red", "no-glint"],
)
def test_round_color_and_outline_are_not_sufficient(palette):
    frame = _room()
    _draw_orb(frame, 198, 133, palette)
    assert _incoming(_native(frame)) is None


def test_red_patch_without_outline_is_not_a_projectile():
    frame = _room()
    frame[124:128, 243:249] = (180, 12, 18)
    assert _incoming(_native(frame)) is None


@pytest.mark.parametrize(
    "center", [(3, 111), (52, 111), (53, 111), (364, 34), (376, 175), (260, 204)]
)
def test_rejects_a_clipped_or_boundary_sprite(center):
    frame = _room()
    _draw_orb(frame, *center)
    assert _incoming(_native(frame)) is None


@pytest.mark.parametrize("cover", ["outline", "interior", "adjacent"])
def test_rejects_an_occluded_or_overlapping_sprite(cover):
    frame = _room()
    x, y = 202, 134
    _draw_orb(frame, x, y)
    if cover == "outline":
        frame[y - 6, x - 1] = (105, 78, 64)
    elif cover == "interior":
        frame[y, x + 1] = (222, 168, 166)
    else:
        frame[y - 2 : y + 3, x + 6 : x + 13] = (222, 168, 166)
    assert _incoming(_native(frame)) is None


@pytest.mark.parametrize("second", [(285, 165), (179, 115), (168, 115), (51, 98)])
def test_rejects_two_orbs_even_if_touching_overlapping_or_clipped(second):
    frame = _room()
    _draw_orb(frame, 167, 115)
    _draw_orb(frame, *second)
    assert _incoming(_native(frame)) is None


def test_only_reads_complete_native_rgb_frames():
    frame = _room()
    _draw_orb(frame, 150, 107)
    rgb = _native(frame)
    rgb.flags.writeable = False
    assert _incoming(rgb) == (150, 107)
    assert np.array_equal(rgb, _native(frame))
