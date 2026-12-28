"""Read and inspect HUD resource counters in the 480p frame."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from struct import Struct

import numpy as np
from PIL import Image

from ...io import read

__all__ = [
    "DIGIT_COMPACT_SPACING",
    "DIGIT_GLYPH_TOP",
    "DIGIT_SPACING",
    "DIGIT_TOP",
    "DIGIT_WIDTH",
    "DIGIT_X",
    "digit_font",
    "inspect_digits",
    "load_digits",
]

_BLOCK = Struct("<BI")
_CHAR = Struct("<I4H3h2B")
DIGIT_X = 66
DIGIT_WIDTH = 52
# Widest rendered two-digit template and counter text box: x=66..104
# (exclusive right edge 104).  Character 25's slot-0 poop HUD icon starts at
# x=108, so only the actual rendered glyph field is inspected, never the legacy
# 52px layout margin that overhangs that HUD icon.
_GLYPH_WIDTH = 38
DIGIT_TOP = 92
DIGIT_SPACING = 24
DIGIT_COMPACT_SPACING = 22
DIGIT_GLYPH_TOP = 6
_NAMES = ("coins", "bombs", "keys")
_LIMIT = 8 * 1024 * 1024


def digit_font(data: bytes) -> tuple[int, dict[int, tuple[int, int, int, int, int, int, int]]]:
    if data[:4] != b"BMF\x03":
        raise ValueError("unsupported BMF font header")
    offset, line_height, chars = 4, None, {}
    seen = set()
    while offset < len(data):
        if len(data) - offset < _BLOCK.size:
            raise ValueError("truncated BMF block header")
        kind, size = _BLOCK.unpack_from(data, offset)
        offset += _BLOCK.size
        end = offset + size
        if end > len(data):
            raise ValueError("truncated BMF block")
        block = data[offset:end]
        if kind not in (1, 2, 3, 4, 5) or kind in seen:
            raise ValueError("unrecognized or repeated BMF block")
        seen.add(kind)
        if kind == 2:
            if len(block) != 15 or block[4:8] != b"\x00\x02\x00\x01":
                raise ValueError("invalid BMF common block or atlas dimensions")
            line_height = int.from_bytes(block[:2], "little")
            pages = int.from_bytes(block[8:10], "little")
            if line_height <= 0 or pages != 1:
                raise ValueError("unsupported BMF line height or page count")
        elif kind == 3:
            if block.lower() != b"pftempestasevencondensed_0.png\0":
                raise ValueError("invalid BMF page name")
        elif kind == 4:
            if len(block) % _CHAR.size:
                raise ValueError("invalid BMF character block length")
            for pos in range(0, len(block), _CHAR.size):
                code, x, y, width, height, xoff, yoff, advance, page, _ = _CHAR.unpack_from(block, pos)
                if code in chars or page != 0:
                    raise ValueError("duplicate character or unsupported BMF page")
                chars[code] = (x, y, width, height, xoff, yoff, advance)
        offset = end
    if offset != len(data) or not {1, 2, 3, 4} <= seen:
        raise ValueError("incomplete BMF font")
    if any(ord(char) not in chars for char in "0123456789"):
        raise ValueError("font does not contain all decimal digits")
    return line_height, chars


def _compose(glyphs: dict, text: str) -> np.ndarray:
    cursor = 0
    bounds = []
    for char in text:
        glyph, xoff, yoff, advance = glyphs[char]
        bounds.append((cursor + xoff, yoff, glyph))
        cursor += advance
    left_edge = min(left for left, _, _ in bounds)
    right_edge = max(left + glyph.shape[1] for left, _, glyph in bounds)
    top_edge = min(top for _, top, _ in bounds)
    bottom_edge = max(top + glyph.shape[0] for _, top, glyph in bounds)
    mask = np.zeros((bottom_edge - top_edge, right_edge - left_edge), dtype=bool)
    for left, top, glyph in bounds:
        left, top = left - left_edge, top - top_edge
        mask[top:top + glyph.shape[0], left:left + glyph.shape[1]] |= glyph
    return mask


def load_digits(game: Path) -> dict:
    """Load the local HUD bitmap font and build exact 2x digit templates.

    Notes:
        This only supplies diagnostic image candidates. It does not certify
        labels or authorize training. Resource files are read-only.

    Args:
        game: Extracted v1.7.9b game resource root containing ``resources/font``.

    Returns:
        A private table consumed by :func:`inspect_digits`. It contains both
        two-digit templates (``00..99``) and single-digit templates (``0..9``).

    Raises:
        OSError: A font resource cannot be read.
        ValueError: The font or atlas is malformed or unsupported.
    """
    root = Path(game) / "resources" / "font"
    font_data = read(root / "pftempestasevencondensed.fnt", _LIMIT)
    line_height, chars = digit_font(font_data)
    png_data = read(root / "pftempestasevencondensed_0.png", _LIMIT)
    with Image.open(BytesIO(png_data), formats=["PNG"]) as image:
        if image.mode != "RGBA" or image.size != (512, 256):
            raise ValueError("unexpected font atlas size or format")
        atlas = np.asarray(image, dtype=np.uint8).copy()
    glyphs = {}
    for digit in "0123456789":
        x, y, width, height, xoff, yoff, advance = chars[ord(digit)]
        if (not 1 <= width <= 26 or not 1 <= height <= 15 or x + width > atlas.shape[1]
                or y + height > atlas.shape[0] or not 1 <= advance <= 26
                or abs(xoff) > 26 or abs(yoff) > 15):
            raise ValueError(f"invalid atlas bounds for digit {digit}")
        tile = atlas[y:y + height, x:x + width]
        mask = (tile[:, :, 0] == 255) & (tile[:, :, 1] == 255) & (tile[:, :, 2] == 255) & (tile[:, :, 3] == 255)
        if not mask.any():
            raise ValueError("empty digit")
        glyphs[digit] = (mask.repeat(2, 0).repeat(2, 1), xoff * 2, yoff * 2, advance * 2)

    templates = {value: _compose(glyphs, f"{value:02d}") for value in range(100)}
    single_templates = {value: _compose(glyphs, str(value)) for value in range(10)}
    return {"templates": templates, "single_templates": single_templates, "line_height": line_height}


def _image_value(templates: dict, crop: np.ndarray, shape: tuple[int, int, int]) -> tuple[int | None, str]:
    if crop.shape != shape:
        return None, "invalid crop"
    # The supplied font uses opaque pure-white pixels. Other bright/partial
    # pixels are deliberately not rounded into glyph pixels.
    white = np.all(crop == 255, axis=2)
    ys, xs = np.nonzero(white)
    if not xs.size:
        return None, "no glyph pixels"
    if int(ys.min()) != DIGIT_GLYPH_TOP:
        return None, "glyph is not at expected base position"
    candidates, shifted = [], False
    for value, glyph in templates.items():
        gy, gx = np.nonzero(glyph)
        if not gx.size or gx.size != xs.size:
            continue
        # Templates include fixed glyph margins. Match the complete non-empty
        # mask only at its expected base: template origin at the crop edge and
        # complete glyph pixels starting at _GLYPH_TOP. Zero padding outside
        # the non-empty mask does not need to fit inside the fixed row crop.
        left, top = int(xs.min() - gx.min()), int(ys.min() - gy.min())
        if left != 0:
            shifted = True
            continue
        y0, y1 = top + int(gy.min()), top + int(gy.max()) + 1
        x0, x1 = left + int(gx.min()), left + int(gx.max()) + 1
        if (0 <= y0 < y1 <= white.shape[0] and 0 <= x0 < x1 <= white.shape[1]
                and np.array_equal(white[y0:y1, x0:x1],
                                   glyph[int(gy.min()):int(gy.max()) + 1,
                                         int(gx.min()):int(gx.max()) + 1])):
            candidates.append(value)
    if len(candidates) == 1:
        return candidates[0], "unique exact font-mask match"
    if not candidates:
        if shifted:
            return None, "glyph is not at expected base position"
        return None, "no exact complete glyph match"
    return None, "ambiguous exact glyph matches"


def _compare(image_value: int | None, reason: str, observed: object, maximum: int) -> dict:
    if type(observed) is not int or not 0 <= observed <= maximum:
        return {"status": "unresolved", "value": None, "reason": "missing or out-of-range observation"}
    if image_value is None:
        return {"status": "unresolved", "value": None, "reason": reason}
    if image_value != observed:
        return {"status": "conflict", "value": image_value,
                "reason": f"image value {image_value} disagrees with observation {observed}"}
    return {"status": "matched", "value": image_value, "reason": reason}


def inspect_digits(table: dict, rgb: bytes, obs: dict) -> dict:
    """Independently decode HUD counters, then compare them with same-frame data.

    Args:
        table: Value returned by :func:`load_digits`.
        rgb: Top-down packed RGB8 image, exactly 854×480 pixels.
        obs: Same-frame ``offline_candidates`` object containing ``hud``.

    Returns:
        A diagnostic mapping for coins, bombs and keys. Characters 18 and 36
        also get ``character_specific.soul_charges`` / ``blood_charges``, and
        character 25 gets ``character_specific.poop_mana`` while its bomb row
        remains ``not_applicable``. Other characters get no character-specific
        key. Each result has ``status``, ``value`` and ``reason``; ambiguous,
        shifted or incomplete visual evidence is unresolved, disagreement with
        a valid observation conflicts, and no result certifies training labels.
    """
    if type(rgb) is not bytes or len(rgb) != 854 * 480 * 3:
        raise ValueError("rgb must be exactly 854x480 packed RGB8")
    if (type(table) is not dict or type(table.get("templates")) is not dict
            or ("single_templates" in table and type(table["single_templates"]) is not dict)):
        raise ValueError("invalid digit table")
    single = table.get("single_templates", {})
    hud = obs.get("hud") if type(obs) is dict else None
    layout_ok = (type(hud) is dict and type(obs.get("players")) is int and obs["players"] == 1
                 and type(obs.get("hud_offset")) in (int, float) and obs["hud_offset"] == 1.0)
    character = hud.get("character") if layout_ok and type(hud.get("character")) is int else None
    spacing = DIGIT_COMPACT_SPACING if character in (18, 36) else DIGIT_SPACING
    pixels = np.frombuffer(rgb, dtype=np.uint8).reshape(480, 854, 3)
    template_widths = [glyph.shape[1] for group in (table["templates"], single)
                       for glyph in group.values()
                       if isinstance(glyph, np.ndarray) and glyph.ndim == 2]
    width = min(DIGIT_WIDTH, max([_GLYPH_WIDTH, *template_widths]))

    def read_row(base: int, templates: dict) -> tuple[int | None, str]:
        crop = pixels[base:base + spacing, DIGIT_X:DIGIT_X + width]
        return _image_value(templates, crop, (spacing, width, 3))

    results = {}
    for index, name in enumerate(_NAMES):
        if name == "bombs" and layout_ok and character == 25:
            # Protocol 2.0: this row displays a different resource for character 25.
            results[name] = {"status": "not_applicable", "value": None,
                             "reason": "player-specific resource replaces bomb row"}
            continue
        image_value, reason = read_row(DIGIT_TOP + spacing * index, table["templates"])
        if not layout_ok:
            results[name] = {"status": "unresolved", "value": None,
                             "reason": "missing or unsupported same-frame HUD layout"}
        else:
            results[name] = _compare(image_value, reason, hud.get(name), 99)

    if character in (18, 36):
        field = "soul_charges" if character == 18 else "blood_charges"
        key = f"character_specific.{field}"
        image_value, reason = read_row(DIGIT_TOP + spacing * 3, table["templates"])
        results[key] = _compare(image_value, reason, hud.get(field), 99)
    elif character == 25:
        image_value, reason = read_row(DIGIT_TOP + spacing * 1, single)
        results["character_specific.poop_mana"] = _compare(
            image_value, reason, hud.get("poop_mana"), 9)
    return results
