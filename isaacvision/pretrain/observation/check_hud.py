"""Conservative pixel-only HUD checks for J835 acceptance frames."""

from hashlib import blake2s

import numpy as np

_SCREEN = (854, 480)
_SCALE = 2
_ROWS = (49, 61, 73)
_BANNER = (8, 0, 0)
_DIGITS = (
    "bde49f10af2f5628",
    "162966ca8470382e",
    "7463d0009ced4e91",
    "5a3cd7cfb5f8756b",
    "67b72465fb1c1211",
    "c8c24a7a4245d6f7",
    "4343d7e47a879a98",
    "207f9ccde2532e8c",
    "38d4141cb2029e31",
    "1e75ed2ffb905f39",
)
# Half-open spans of the opaque key icon, including its black outline. The
# neighboring game pixels can have the exact colors of both the icon and a banner.
_KEY_SPANS = (
    (3, 8),
    (2, 9),
    (1, 10),
    (1, 10),
    (2, 9),
    (2, 8),
    (1, 8),
    (2, 8),
    (1, 8),
    (2, 7),
    (3, 6),
)
_KEY_ICONS = {
    "bcad31872ab4909ab3c3f455d91a1b90": False,
    "617ed12b654f8128be604bef691956af": True,
}


def _mask(rgb: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    return np.all(rgb == color, axis=2)


def _native(mask: np.ndarray) -> np.ndarray | None:
    # The HUD crop spans whole native pixels in the validated frame.
    native = mask[::_SCALE, ::_SCALE]
    blocks = mask.reshape(native.shape[0], _SCALE, native.shape[1], _SCALE)
    return native if np.all(blocks == native[:, None, :, None]) else None


def _digest(mask: np.ndarray) -> str:
    return blake2s(np.packbits(mask), digest_size=8).hexdigest()


def _key_icon(rgb: np.ndarray) -> bool | None:
    pixels = rgb[(_ROWS[2] - 2) * 2 : (_ROWS[2] + 10) * 2, 23 * 2 : 35 * 2]
    icon = b"".join(
        pixels[y * _SCALE : (y + 1) * _SCALE, left * _SCALE : right * _SCALE].tobytes()
        for y, (left, right) in enumerate(_KEY_SPANS)
    )
    return _KEY_ICONS.get(blake2s(icon, digest_size=16).hexdigest())


def _digit_at(mask: np.ndarray, start: int) -> tuple[int, int] | None:
    for digit, signature in enumerate(_DIGITS):
        width = 3 if digit == 1 else 5
        end = start + width
        if end <= mask.shape[1] and _digest(mask[:, start:end]) == signature:
            return digit, end + 1
    return None


def _count(rgb: np.ndarray, resource: int, max_digits: int) -> int | None:
    pixels = rgb[_ROWS[resource] * 2 : (_ROWS[resource] + 7) * 2, 36 * 2 : 54 * 2]
    foreground = _native(_mask(pixels, (255, 255, 255)))
    if foreground is None:
        return None
    digits: list[int] = []
    column = 0
    for _ in range(max_digits):
        match = _digit_at(foreground, column)
        if match is None:
            break
        digit, column = match
        if foreground[:, column - 1].any():
            return None
        digits.append(digit)
    # J835 zero-pads every count to at least two digits. Require all strokes
    # and separators, but do not mistake a sprite beside the text for clipping.
    if len(digits) < 2 or foreground[:, column:].any():
        return None
    banner = _mask(pixels, _BANNER)
    if banner[:, : column * _SCALE].any():
        return None
    if len(digits) < max_digits:
        # A completely obscured optional third numeral would leave no white
        # pixels. Every possible numeral spans seven rows and at least three columns.
        tail = banner[:, column * _SCALE : (column + 5) * _SCALE]
        obscured = tail.reshape(7, _SCALE, 5, _SCALE).any(axis=(1, 3))
        if obscured.any(axis=1).all() and obscured[:, :3].any(axis=0).all():
            return None
    return int("".join(map(str, digits)))


def read_hud(rgb: np.ndarray) -> dict[str, int | bool | None]:
    """Read independently confirmed resource values from one 854x480 RGB frame.

    Animation or unfamiliar glyph/icon masks produce ``None`` for the affected
    field rather than a guessed value.
    """
    values = [_count(rgb, resource, 3 if resource == 0 else 2) for resource in range(3)]
    icon = _key_icon(rgb)
    return {"coins": values[0], "bombs": values[1], "keys": values[2], "golden_key": icon}
