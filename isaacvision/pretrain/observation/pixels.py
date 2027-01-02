"""Read independently visible start-scene evidence from a native J835 frame."""

from collections.abc import Iterator

import numpy as np

_FLOOR_LEFT, _FLOOR_TOP = 47, 32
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


def _components(mask: np.ndarray, min_size: int, max_size: int) -> Iterator[np.ndarray]:
    # Padding keeps the four-neighbor search inside the array.
    padded = np.pad(mask, 1)
    pending = bytearray(padded.tobytes())
    stride = padded.shape[1]
    for start in np.flatnonzero(padded).tolist():
        if not pending[start]:
            continue
        pending[start] = 0
        points = [start]
        for point in points:
            for neighbor in (point - stride, point + stride, point - 1, point + 1):
                if pending[neighbor]:
                    pending[neighbor] = 0
                    points.append(neighbor)
        if min_size <= len(points) <= max_size:
            rows, columns = np.divmod(points, stride)
            yield np.column_stack((rows, columns)) - 1


def _actors(
    skin: np.ndarray, ink: np.ndarray, white: np.ndarray, blue: np.ndarray, blood: np.ndarray
) -> tuple[tuple[int, int] | None, tuple[int, int] | None]:
    players = []
    enemies = []
    for points in _components(skin, 155, 325):
        top, left = points.min(axis=0).tolist()
        bottom, right = points.max(axis=0).tolist()
        x = (left + right + 1) // 2
        if not (20 <= right - left <= 25 and 13 <= bottom - top <= 23):
            continue
        if x < 15 or x + 15 > skin.shape[1] or top < 2 or top + 31 > skin.shape[0]:
            continue
        # Require a pale forehead under a dark rim. Blood color by itself is
        # not enemy evidence; a projectile has neither this forehead nor sockets.
        if (
            skin[top + 3 : top + 8, x - 9 : x + 9].sum() < 67
            or ink[top - 2 : top, x - 6 : x + 6].sum() < 12
        ):
            continue

        left_face = slice(x - 11, x - 3)
        right_face = slice(x + 3, x + 11)
        face = slice(top + 8, top + 20)
        if (
            all(blood[face, side].sum() >= 14 for side in (left_face, right_face))
            and ink[top + 12 : top + 19, x - 4 : x + 4].sum() >= 17
            and ink[top + 20 : top + 23, x - 5 : x + 5].sum() >= 12
        ):
            # The native Horf head is offset from its floor anchor.
            enemies.append((x - 2, top + 27))
        elif (
            bottom - top >= 18
            and all(white[top + 9 : top + 13, side].sum() >= 3 for side in (left_face, right_face))
            and all(blue[top + 14 : top + 21, side].sum() >= 7 for side in (left_face, right_face))
            and skin[top + 22 : top + 29, x - 6 : x + 6].sum() >= 27
            and ink[top + 27 : top + 31, x - 6 : x + 6].sum() >= 16
        ):
            players.append((x, top + 29))
    return (
        players[0] if len(players) == 1 else None,
        enemies[0] if len(enemies) == 1 else None,
    )


def _rocks(core: np.ndarray, facet: np.ndarray, ink: np.ndarray) -> tuple[tuple[int, int], ...]:
    centers = []
    for points in _components(core, 245, 600):
        top, left = points.min(axis=0).tolist()
        bottom, right = points.max(axis=0).tolist()
        width, height = right - left + 1, bottom - top + 1
        if not (22 <= width <= 32 and 23 <= height <= 34):
            continue
        if left == 0 or top == 0 or right == core.shape[1] - 1 or bottom == core.shape[0] - 1:
            continue
        # A rock has a sloped, brighter face and a broad dark base. Estimate
        # from the base rather than the tip of the rock or its trailing shadow.
        mid = (left + right + 1) // 2
        if (
            facet[top : bottom - 5, left:mid].sum() < 80
            or ink[top + 6 : bottom - 2, left + 4 : right - 3].sum() > 10
        ):
            continue
        row_counts = np.bincount(points[:, 0] - top, minlength=height)
        base_rows = np.flatnonzero(row_counts >= 10)
        if not len(base_rows) or base_rows[-1] < height - 4:
            continue
        base = int(base_rows[-1]) + top
        if core[base - 5 : base + 1, left : right + 1].sum() >= 100:
            centers.append((mid, base - 9))
    return tuple(sorted(centers))


def _coin(frame: np.ndarray) -> tuple[int, int] | None:
    red, green, blue = frame.transpose(2, 0, 1)
    rim = (red >= 5) & (red <= 11) & (green <= 2) & (blue <= 2)
    copper = (red >= 105) & (abs(100 * green - 72 * red) <= 3 * red)
    copper &= (100 * blue >= 26 * red) & (100 * blue <= 34 * red)
    anchors = []
    for points in _components(rim, 78, 90):
        top, left = points.min(axis=0).tolist()
        bottom, right = points.max(axis=0).tolist()
        if (bottom - top, right - left) != (11, 17):
            continue
        if not (top > 0 and left > 0 and bottom + 5 < rim.shape[0] and right + 1 < rim.shape[1]):
            continue
        # The outer rim encircles the copper face, even when its highlights vary.
        patch = rim[top : bottom + 1, left : right + 1]
        x = (left + right + 1) // 2
        # Require clear floor below the apparent base, away from the shadow.
        # Among other overlaps, this rejects a coin superimposed on a loot pile.
        beneath = np.s_[bottom + 2 : bottom + 6, x - 6 : x + 6]
        floor_tone = (red[beneath] >= green[beneath] + 4) & (green[beneath] >= blue[beneath] + 3)
        floor_tone &= (red[beneath] >= 24) & (red[beneath] < 120)
        # Printed key legends on the tutorial floor have much less green-blue
        # separation than bare wood. Their dark brown ink is still distinguishable
        # from black item rims, actors, metallic highlights and the coin face.
        r, g, b = red[beneath], green[beneath], blue[beneath]
        print_ink = (r >= 38) & (r <= 67) & (r - g >= 10) & (r - g <= 23) & (abs(g - b) <= 2)
        # Near the shaded side of the room the vertical strokes dim before
        # the rest of the letter. Require both exposed wood and lighter ink.
        if floor_tone.any() and print_ink.any():
            dim = (r >= 36) & (r < 38) & (r - g >= 11) & (r - g <= 12) & (g == b)
            print_ink |= dim & dim.all(axis=0)
        floor_tone |= print_ink
        if (
            patch[0, 6:12].all()
            and patch[-1, 6:12].all()
            and patch[3:8, [0, 1, 16, 17]].sum() >= 12
            and copper[top + 2 : bottom - 1, left + 2 : right - 1].sum() >= 43
            and floor_tone.sum() >= 39
        ):
            anchors.append((x, bottom - 2))
    return anchors[0] if len(anchors) == 1 else None


def _key(frame: np.ndarray) -> tuple[int, int] | None:
    red, green, blue = frame.transpose(2, 0, 1)
    black = (red == 0) & (green == 0) & (blue == 0)
    silver = (red >= 75) & (abs(red - green) <= 2) & (abs(green - blue) <= 4)
    anchors = []
    for points in _components(black, 85, 126):
        top, left = points.min(axis=0).tolist()
        bottom, right = points.max(axis=0).tolist()
        if (bottom - top, right - left) != (19, 13):
            continue
        if not (
            top > 0 and left > 1 and bottom + 1 < black.shape[0] and right + 1 < black.shape[1]
        ):
            continue
        x = (left + right) // 2
        # Check the black hole, bright shoulders, shaft and bit separately.
        if (
            black[top + 5 : top + 7, x - 2 : x + 4].all()
            and silver[top + 2 : top + 9, left : x - 2].sum() >= 10
            and silver[top + 2 : top + 9, x + 4 : right + 1].sum() >= 9
            and silver[top + 10 : top + 13, x + 1 : x + 4].sum() >= 6
            and silver[bottom - 3 : bottom - 1, x - 4 : x].sum() >= 6
            and black[bottom, x - 3 : x + 4].sum() >= 6
        ):
            anchors.append((x, bottom - 1))
    return anchors[0] if len(anchors) == 1 else None


def _chest_base(
    frame: np.ndarray,
    rim: np.ndarray,
    brass: np.ndarray,
    bottom: int,
    left: int,
    right: int,
) -> bool:
    edge = rim[bottom, left + 1 : right]
    if edge.all():
        return True

    # A small foreground speck can light one rim sample. Require its entire
    # three-pixel pattern, with an intact chest around it. A gap alone fails.
    missing = np.flatnonzero(~edge)
    if len(missing) != 1 or missing[0] in (0, len(edge) - 1):
        return False
    col = left + 1 + int(missing[0])
    light = frame[bottom, col]
    red, green, blue = frame[bottom + 1, col]
    if not (
        110 <= light.min() <= light.max() <= 130
        and np.ptp(light) <= 3
        and 6 <= red <= 8
        and green == blue == 0
        and rim[bottom - 21 : bottom - 8, [left - 1, right + 1]].all()
        and rim[bottom - 8 : bottom, [left, right]].all()
        and brass[bottom - 2 : bottom, left + 1 : right].all()
    ):
        return False
    # Exactly one side of the dark center has a warm highlight; the other
    # side must still show the darker floor. Either orientation is possible.
    sides = frame[bottom + 1, [col - 1, col + 1]]
    (r, g, b), (lr, lg, lb) = sides[np.argsort(sides[:, 0])]
    return bool(
        24 <= r < 120
        and r > g >= b
        and 120 <= lr <= 180
        and lr > lg >= lb >= 102
        and 6 <= lr - lb <= 42
    )


def _golden_chest(frame: np.ndarray) -> tuple[int, int] | None:
    red, green, blue = frame.transpose(2, 0, 1)
    neutral = (abs(red - green) <= 2) & (abs(green - blue) <= 2)
    rim = neutral & (red >= 23) & (red <= 41)
    dark = neutral & (red <= 17)
    bands = (red >= 74) & (abs(100 * green - 69 * red) <= 3 * red) & (blue <= 3)
    brass = (red >= 73) & (abs(100 * green - 68 * red) <= 2 * red)
    brass &= abs(100 * blue - 18 * red) <= 2 * red
    anchors = []
    for points in _components(rim, 28, 28):
        # Look for the lid rim first. The bottom and the clasp must also
        # be visible in the right relation to it.
        top, left = points.min(axis=0).tolist()
        end, right = points.max(axis=0).tolist()
        if top != end or right - left != 27:
            continue
        if not (top > 0 and left > 1 and top + 23 < rim.shape[0] and right + 2 < rim.shape[1]):
            continue
        x = (left + right + 1) // 2
        bottom = top + 22
        if (
            _chest_base(frame, rim, brass, bottom, left, right)
            and rim[top + 1 : top + 14, [left - 1, right + 1]].sum() >= 24
            and rim[top + 14 : bottom, [left, right]].sum() >= 15
            and bands[top + 1 : top + 10, left : left + 5].sum() >= 20
            and bands[top + 1 : top + 10, right - 4 : right + 1].sum() >= 20
            and dark[top + 11 : top + 15, x - 2 : x + 2].sum() >= 9
            and brass[bottom - 2 : bottom, left : right + 1].sum() >= 51
        ):
            anchors.append((x, top + 19))
    return anchors[0] if len(anchors) == 1 else None


def _white(frame: np.ndarray) -> np.ndarray:
    return (frame >= 235).all(axis=2)


def _visible_background(frame: np.ndarray) -> bool:
    red, green, blue = frame.transpose(2, 0, 1)
    warm = (red >= green + 3) & (green >= blue + 2)
    return bool(warm.mean() >= 0.6 and np.unique(red[warm]).size >= 12)


def _active_icon(slot: np.ndarray) -> str | None:
    red, green, blue = slot.transpose(2, 0, 1)
    outline = _white(slot)
    magenta = (red >= 64) & (red >= green + 42) & (green <= 65)
    magenta &= (blue >= green + 5) & (blue <= green + 27)
    gray = (np.ptp(slot, axis=2) <= 3) & (red >= 21) & (red <= 210)
    if outline.sum() < 4:
        if magenta.sum() < 5 and _visible_background(slot):
            return "empty"
        return None

    yy, xx = np.where(outline)
    top, bottom, left, right = yy.min(), yy.max(), xx.min(), xx.max()
    width, height = right - left + 1, bottom - top + 1
    if not (19 <= width <= 25 and 19 <= height <= 27):
        return None

    inner = np.s_[top + 2 : bottom - 1, left + 2 : right - 1]
    # A white outline, wine-colored die faces and dark pips identify the D6.
    if magenta[inner].mean() >= 0.39 and (red[inner] < 37).sum() >= 3:
        return "dice"
    # The Book of Belial has a gray cover, dark central emblem, and a
    # bright gray horizontal page edge below the emblem.
    cover = gray[inner]
    tone = red[inner]
    quarter = tone.shape[1] // 4
    middle = tone[len(tone) // 5 : len(tone) // 2, quarter:-quarter]
    page_edge = cover & (tone >= 135)
    if (
        cover.mean() >= 0.65
        and (middle <= 26).sum() >= 10
        and page_edge[len(tone) // 2 :].sum(axis=1).max() >= 9
    ):
        return "book"
    return None


def _reserve_icon(slot: np.ndarray) -> str | None:
    # The smaller reserve artwork has a different outline/detail from the
    # primary slot. Its right edge abuts the primary slot and is not needed.
    red, green, blue = slot.transpose(2, 0, 1)
    white = _white(slot)
    magenta = (red >= 64) & (red >= green + 42) & (green <= 65)
    magenta &= (blue >= green + 5) & (blue <= green + 27)
    gray = (np.ptp(slot, axis=2) <= 3) & (red >= 21) & (red <= 210)
    if white.sum() < 4 and magenta.sum() < 5 and gray.sum() < 8 and _visible_background(slot):
        return "empty"
    if magenta[3:10, 2:10].sum() >= 39 and white[11:13, 3:9].sum() >= 6:
        return "dice"
    if white[13, 2:10].all() and gray[3:12, 2:10].sum() >= 61 and (red[5:7, 3:8] <= 26).sum() >= 4:
        return "book"
    return None


def _card_state(frame: np.ndarray) -> bool | None:
    slot = frame[207:231, 387:405]
    red, green, blue = slot.transpose(2, 0, 1)
    paper = (red >= 148) & (green >= 132) & (blue >= 90)
    paper &= (red >= green - 8) & (red <= green + 20) & (green >= blue - 5)
    # Accept different printed faces; the two horizontal card edges and the
    # text label must be visible as well as detail in the interior.
    art = (red <= 133) & (blue >= green - 4) & (red <= blue + 36)
    label = _white(frame[214:225, 300:386]).sum()
    if label < 12 and paper.sum() < 10 and _visible_background(slot):
        return False
    yy, xx = np.where(paper)
    if label < 32 or len(xx) < 45:
        return None
    height, width = int(np.ptp(yy)) + 1, int(np.ptp(xx)) + 1
    if 15 <= height <= 17 and 11 <= width <= 13:
        top, bottom = yy.min(), yy.max()
        left, right = xx.min(), xx.max()
        if (
            paper[top, left : right + 1].sum() >= 7
            and paper[bottom, left : right + 1].sum() >= 7
            and art[top + 2 : bottom - 1, left + 2 : right - 1].sum() >= 18
        ):
            return True
    return None


def _room_visible(frame: np.ndarray, floor: np.ndarray) -> bool:
    # Native-size desktop captures can also have 2x2 blocks. Require the
    # calibrated two-lobed heart outline and textured room floor independently.
    heart = frame[17:28, 61:74]
    red, green, blue = heart.transpose(2, 0, 1)
    filled = (red >= 170) & (green <= 70) & (blue <= 55)
    outline = (red == green) & (red == blue) & (red >= 23) & (red <= 45)
    return bool(
        filled.sum() >= 20
        and filled[2, [3, 4, 8, 9]].sum() >= 3
        and outline[1, [3, 4, 8, 9]].all()
        and outline[3:6, [1, 11]].sum() >= 4
        and _visible_background(floor[::4, ::4])
    )


def _hud(frame: np.ndarray) -> tuple[bool | None, str | None, bool | None]:
    reserve = _reserve_icon(frame[13:29, 17:29])
    primary = _active_icon(frame[14:42, 29:53])
    card = _card_state(frame)
    backpack = None
    if card is False or reserve == "empty" or primary == "empty":
        backpack = False
    elif card is True and reserve is not None and primary is not None:
        backpack = {reserve, primary} == {"dice", "book"}
    return backpack, primary if primary in {"book", "dice"} else None, card


def _room_anchor(anchor: tuple[int, int] | None) -> tuple[int, int] | None:
    if anchor is None:
        return None
    x, y = anchor
    return x + _FLOOR_LEFT, y + _FLOOR_TOP


def inspect_start(frame: np.ndarray, floor: np.ndarray) -> dict:
    """Inspect one prepared native RGB start frame without game state.

    Coordinates are logical (x, y) render anchors. Each singular object must
    be distinguishable and unique; ``rocks`` lists confirmed tile centers in
    (x, y) order. Unknown geometry is not evidence of absence. ``backpack``
    describes the visible D6/Book of Belial and card combination. ``primary``
    distinguishes those two active items, and ``card`` reads the pocket slot.
    The caller has already checked the native 2×2 raster and room visibility.
    No object coordinate, room seed, previous frame, or reference image is used.
    """
    red, green, blue = floor.transpose(2, 0, 1)
    skin = (red >= 170) & (red >= green + 15) & (red <= green + 70)
    skin &= (green >= 125) & (np.abs(blue - green) <= 12)
    ink = (red <= 25) & (green <= 14) & (blue <= 14)
    tears = (green >= 120) & (blue >= 125) & (green >= red + 13) & (np.abs(green - blue) <= 24)
    blood = (red >= 65) & (red >= green + 55) & (green < 28) & (blue < 28)
    white = _white(floor)
    player, _ = _actors(skin, ink, white, tears, blood)
    # Near a wall the darker part of a Horf's face can fall below the
    # forehead's brightness. Recover that contour by chroma before testing
    # size, both sockets, the mouth and the jaw. Search all candidates
    # together so a bright face never hides a second, more shaded one.
    cheek = (red >= 145) & (green >= 105) & (np.abs(blue - green) <= 5)
    cheek &= (100 * green >= 72 * red) & (100 * green <= 80 * red)
    _, enemy = _actors(skin | cheek, ink, white, tears, blood)

    core = (red >= 32) & (red <= 65) & (red - green >= 6) & (red - green <= 22)
    core &= (green - blue >= 10) & (green - blue <= 22) & (blue >= 11) & (blue <= 29)
    facet = (red >= 68) & (red <= 101) & (red - green >= 17) & (red - green <= 30)
    facet &= (green - blue >= 13) & (green - blue <= 23)
    rocks = _rocks(core, facet, ink)
    backpack, primary, card = _hud(frame)
    return {
        "player": _room_anchor(player),
        "enemy": _room_anchor(enemy),
        "coin": _room_anchor(_coin(floor)),
        "key": _room_anchor(_key(floor)),
        "golden_chest": _room_anchor(_golden_chest(floor)),
        "rocks": tuple((x + _FLOOR_LEFT, y + _FLOOR_TOP) for x, y in rocks),
        "backpack": backpack,
        "primary": primary,
        "card": card,
    }
