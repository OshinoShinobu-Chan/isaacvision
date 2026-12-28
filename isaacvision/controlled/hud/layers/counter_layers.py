"""Verify same-frame HUD resource counter glyph primitives from IVG1.

Only glyphs sampled from the pinned v1.7.9b condensed bitmap font in the
fixed 480p resource rows are checked.  HUD icons, other text, observations and
scene commands are outside this module; no result certifies training labels.
"""

from __future__ import annotations

import re
import struct
from io import BytesIO
from pathlib import Path

from PIL import Image

from ...capture.graphics import records
from ...io import digest, read
from ...replay import materials
from ...replay.validation import require_type
from ...visual.assets import asset_name
from ..hud_atlas import (
    HUD_VIEWPORT,
    MAX_ALIASES,
    AtlasError,
    draw_inventory,
    projected_box,
    quad_geometry,
    single_sampler,
    uniform_matrix,
    upload_aliases,
    vertex_layout,
)
from .digits import (
    DIGIT_COMPACT_SPACING,
    DIGIT_GLYPH_TOP,
    DIGIT_SPACING,
    DIGIT_TOP,
    DIGIT_WIDTH,
    DIGIT_X,
    digit_font,
)

__all__ = ["counter_index", "inspect_counters"]

_SHEET = "font/pftempestasevencondensed_0.png"
_FNT = "font/pftempestasevencondensed.fnt"
_SOURCE_PNG = "resources/font/pftempestasevencondensed_0.png"
_SOURCE_FNT = "resources/font/pftempestasevencondensed.fnt"
_FORMAT = "iv-counter-index/1"
_FLOAT = 0x1406
_VERTEX_STAGE = 0x8B31
_FRAGMENT_STAGE = 0x8B30
_MAX_BYTES = 8 << 20
_MAX_DRAWS = 16384
_MAX_GLYPHS = 4096
_HEX = re.compile(r"[0-9a-f]{64}\Z")
_LAYOUT = {
    "x": DIGIT_X,
    "width": DIGIT_WIDTH,
    "top": DIGIT_TOP,
    "spacing": DIGIT_SPACING,
    "compact_spacing": DIGIT_COMPACT_SPACING,
    "glyph_top": DIGIT_GLYPH_TOP,
}
_DIGITS = "0123456789"


def _texture_meta(meta: object) -> tuple[str, tuple[int, int], tuple[int, int], str, str, str]:
    meta = require_type(meta, dict, "invalid font texture metadata")

    def pair(key: str) -> tuple[int, int]:
        value = meta.get(key)
        if (not isinstance(value, (list, tuple)) or len(value) != 2
                or any(type(n) is not int or not 0 < n <= 4096 for n in value)):
            raise ValueError("invalid font texture dimensions")
        return value[0], value[1]

    path = meta.get("path")
    source_size = pair("size")
    upload_size = pair("upload_size")
    if not isinstance(path, str) or not path:
        raise ValueError("invalid font texture path")
    hashes = []
    for key in ("sha256", "rgba_sha256", "upload_sha256"):
        value = meta.get(key)
        if not isinstance(value, str) or _HEX.fullmatch(value) is None:
            raise ValueError("invalid font texture digest")
        hashes.append(value)
    return path, source_size, upload_size, hashes[0], hashes[1], hashes[2]


def _textures(visual: dict) -> dict:
    visual = require_type(visual, dict, "incomplete visual inventory")
    textures = require_type(visual.get("textures"), dict, "incomplete visual inventory")
    result = {}
    for raw_name, meta in textures.items():
        if not isinstance(raw_name, str):
            continue
        try:
            name = asset_name(raw_name, ".png")
        except ValueError:
            continue
        if name in result:
            raise ValueError("duplicate normalized texture inventory")
        result[name] = meta
    return result


def counter_index(game: Path, visual: dict) -> dict:
    """Load the pinned BMF3 digits and verified atlas upload metadata.

    The local v1.7.9b ``pftempestasevencondensed`` bitmap font table supplies
    each decimal digit's exact atlas crop, offsets and advance.  The manifest
    entry for the font atlas must match the local PNG bytes and its RGBA
    upload digest.  Fixed 480p row origins come from :mod:`digits`.

    Args:
        game: Local extracted game root containing ``resources/font``.
        visual: ``assets.visual_inventory``-compatible manifest dictionary.

    Returns:
        A deterministic, JSON-compatible index consumed by
        :func:`inspect_counters`.  It records the verified font hashes, exact
        digit glyph table, fixed 480p layout and same-frame upload aliases.

    Raises:
        ValueError: The manifest, font table, atlas or upload metadata is
            missing, malformed or ambiguous.
        OSError: A local font resource cannot be read.
    """
    game = require_type(game, Path, "invalid game directory")
    textures = _textures(visual)
    if _SHEET not in textures:
        raise ValueError(f"missing {_SHEET} texture entry")
    path, source_size, upload_size, png_sha, rgba_sha, upload_sha = _texture_meta(
        textures[_SHEET])
    if (path != _SOURCE_PNG or source_size != (512, 256)
            or upload_size != (512, 256) or upload_sha != rgba_sha):
        raise ValueError("invalid font atlas metadata")

    font_data = read(game / _SOURCE_FNT, _MAX_BYTES)
    line_height, chars = digit_font(font_data)
    glyphs = {}
    crops = {}
    for digit in _DIGITS:
        if ord(digit) not in chars:
            raise ValueError("font does not contain all decimal digits")
        x, y, width, height, xoff, yoff, advance = chars[ord(digit)]
        if (not 1 <= width <= 26 or not 1 <= height <= 15
                or x < 0 or y < 0 or x + width > 512 or y + height > 256
                or not 1 <= advance <= 26 or abs(xoff) > 26 or abs(yoff) > 15):
            raise ValueError(f"invalid atlas bounds for digit {digit}")
        crop = (x, y, x + width, y + height)
        if crop in crops:
            raise ValueError("duplicate digit glyph crop")
        crops[crop] = digit
        glyphs[digit] = [x, y, width, height, xoff, yoff, advance]

    png_data = read(game / _SOURCE_PNG, _MAX_BYTES)
    if digest(png_data) != png_sha:
        raise ValueError("font atlas does not match visual manifest")
    with Image.open(BytesIO(png_data), formats=["PNG"]) as image:
        if image.mode != "RGBA" or image.size != (512, 256):
            raise ValueError("unexpected font atlas size or format")
        rgba = image.convert("RGBA").convert("RGBa")
        if digest(rgba.tobytes()) != rgba_sha:
            raise ValueError("unexpected font atlas texels")
        if (rgba.width, rgba.height) != upload_size:
            raise ValueError("unexpected font upload dimensions")

    upload_key = (*upload_size, upload_sha)
    aliases = set()
    for name, meta in textures.items():
        try:
            _, _, size, _, _, sha = _texture_meta(meta)
        except ValueError:
            continue
        if (*size, sha) == upload_key:
            aliases.add(name)
    collisions = visual.get("upload_collisions")
    if isinstance(collisions, dict):
        listed = collisions.get(f"{upload_size[0]}x{upload_size[1]}:{upload_sha}")
        if listed is not None:
            if (not isinstance(listed, (list, tuple))
                    or any(not isinstance(name, str) for name in listed)):
                raise ValueError("invalid upload collision inventory")
            for name in listed:
                aliases.add(asset_name(name, ".png"))
    if _SHEET not in aliases:
        raise ValueError(f"{_SHEET} missing from exact upload dictionary")

    return {
        "format": _FORMAT,
        "font": _FNT,
        "font_sha256": digest(font_data),
        "line_height": line_height,
        "sheet": _SHEET,
        "upload_key": list(upload_key),
        "upload_aliases": sorted(aliases),
        "texture": {
            "size": list(source_size),
            "upload_size": list(upload_size),
            "upload_sha256": upload_sha,
        },
        "glyphs": glyphs,
        "layout": dict(_LAYOUT),
    }


def _index(index: object):
    if not isinstance(index, dict) or index.get("format") != _FORMAT:
        raise AtlasError("invalid_index")
    sheet = index.get("sheet")
    if not isinstance(sheet, str):
        raise AtlasError("invalid_index")
    try:
        if asset_name(sheet, ".png") != _SHEET:
            raise AtlasError("invalid_index")
    except ValueError:
        raise AtlasError("invalid_index") from None
    raw_key = index.get("upload_key")
    if (not isinstance(raw_key, (list, tuple)) or len(raw_key) != 3
            or type(raw_key[0]) is not int or type(raw_key[1]) is not int
            or not 0 < raw_key[0] <= 4096 or not 0 < raw_key[1] <= 4096
            or not isinstance(raw_key[2], str) or _HEX.fullmatch(raw_key[2]) is None):
        raise AtlasError("invalid_index")
    upload_key = (raw_key[0], raw_key[1], raw_key[2])
    texture = index.get("texture")
    if not isinstance(texture, dict):
        raise AtlasError("invalid_index")
    upload_size = texture.get("upload_size")
    source_size = texture.get("size")
    for size in (upload_size, source_size):
        if (not isinstance(size, (list, tuple)) or len(size) != 2
                or any(type(n) is not int or not 0 < n <= 4096 for n in size)):
            raise AtlasError("invalid_index")
    if (tuple(upload_size) != upload_key[:2]
            or texture.get("upload_sha256") != upload_key[2]):
        raise AtlasError("invalid_index")
    raw_aliases = index.get("upload_aliases")
    if (not isinstance(raw_aliases, (list, tuple)) or not raw_aliases
            or len(raw_aliases) > MAX_ALIASES):
        raise AtlasError("invalid_index")
    try:
        aliases = tuple(sorted({asset_name(name, ".png") for name in raw_aliases}))
    except (TypeError, ValueError):
        raise AtlasError("invalid_index") from None
    if _SHEET not in aliases:
        raise AtlasError("invalid_index")
    if index.get("layout") != _LAYOUT:
        raise AtlasError("invalid_index")
    raw_glyphs = index.get("glyphs")
    if not isinstance(raw_glyphs, dict) or set(raw_glyphs) != set(_DIGITS):
        raise AtlasError("invalid_index")
    glyphs = {}
    crops = set()
    for digit in _DIGITS:
        value = raw_glyphs[digit]
        if (not isinstance(value, (list, tuple)) or len(value) != 7
                or any(type(n) is not int for n in value)):
            raise AtlasError("invalid_index")
        x, y, width, height, xoff, yoff, advance = value
        if (not 1 <= width <= 26 or not 1 <= height <= 15
                or x < 0 or y < 0 or x + width > upload_key[0]
                or y + height > upload_key[1] or not 1 <= advance <= 26
                or abs(xoff) > 26 or abs(yoff) > 15):
            raise AtlasError("invalid_index")
        crop = (x, y, x + width, y + height)
        if crop in crops:
            raise AtlasError("invalid_index")
        crops.add(crop)
        glyphs[digit] = (x, y, width, height, xoff, yoff, advance)
    return glyphs, upload_key, aliases


def _add_program(programs: dict, pid, shaders, attrs) -> None:
    if pid in programs:
        raise AtlasError("ambiguous_program")
    names = {}
    slots = set()
    valid_attrs = True
    for slot, name in attrs:
        if slot in slots or name in names:
            valid_attrs = False
            break
        slots.add(slot)
        names[name] = slot
    expected = materials.SURFACE_SHADER
    valid_shaders = False
    if len(shaders) == 2:
        first, second = shaders
        if (first[0] == _VERTEX_STAGE and second[0] == _FRAGMENT_STAGE
                and isinstance(expected, (list, tuple)) and len(expected) == 2):
            try:
                valid_shaders = (digest(first[1]), digest(second[1])) == tuple(expected)
            except (TypeError, AttributeError):
                valid_shaders = False
    programs[pid] = (valid_attrs and valid_shaders, names)


def _surface_slots(programs: dict, pid):
    program = programs.get(pid)
    if program is None or not program[0]:
        raise AtlasError("unsupported_program")
    slots = program[1]
    if set(slots) != {b"Position", b"Color", b"TexCoord"}:
        raise AtlasError("unsupported_program")
    return slots


def _inspect_font_draw(draw, entry, pid, vertices, arrays, state, programs,
                       uniforms, upload_key, index_aliases):
    sampler = single_sampler(entry)
    width = sampler.get("width")
    height = sampler.get("height")
    sha = sampler.get("rgba_sha256")
    if (type(width) is not int or type(height) is not int
            or not 0 < width <= 4096 or not 0 < height <= 4096
            or not isinstance(sha, str) or _HEX.fullmatch(sha) is None
            or type(sampler.get("texture")) is not int):
        raise AtlasError("invalid_sampler")
    if (width, height, sha) != upload_key:
        raise AtlasError("upload_mismatch")
    if len(index_aliases) != 1 or index_aliases[0] != _SHEET:
        raise AtlasError("ambiguous_upload")
    if state is None or tuple(state[2:6]) != HUD_VIEWPORT:
        raise AtlasError("unsupported_viewport")
    if type(state[0]) is not int or state[0] <= 0:
        raise AtlasError("unsupported_target")
    slots = _surface_slots(programs, pid)
    if set(arrays) != set(slots.values()):
        raise AtlasError("invalid_vertex_layout")
    color = arrays[slots[b"Color"]]
    if (color[:3] != (4, _FLOAT, 0) or len(color[3]) != vertices * 16
            or any(values != (1.0, 1.0, 1.0, 1.0)
                   for values in struct.iter_unpack("<4f", color[3]))):
        raise AtlasError("invalid_color")
    matrix = uniform_matrix(uniforms, pid, sampler)
    pos_data, uv_data, quads = vertex_layout(arrays, slots, vertices, _MAX_GLYPHS)
    result = []
    for quad_no in range(quads):
        positions, crop, points = quad_geometry(
            pos_data, uv_data, quad_no, width, height)
        box = projected_box(matrix, positions, points, crop)
        result.append({
            "first": quad_no * 2,
            "crop": crop,
            "box": box,
        })
    return state[0], result


def _rows_for_character(character, layout):
    if character in (18, 36):
        spacing = layout["compact_spacing"]
        field = ("character_specific.soul_charges" if character == 18
                 else "character_specific.blood_charges")
        specs = [
            {"field": "coins", "glyphs": 2, "row": 0},
            {"field": "bombs", "glyphs": 2, "row": 1},
            {"field": "keys", "glyphs": 2, "row": 2},
            {"field": field, "glyphs": 2, "row": 3},
        ]
    elif character == 25:
        spacing = layout["spacing"]
        specs = [
            {"field": "coins", "glyphs": 2, "row": 0},
            {"field": "character_specific.poop_mana", "glyphs": 1, "row": 1},
            {"field": "keys", "glyphs": 2, "row": 2},
        ]
    else:
        spacing = layout["spacing"]
        specs = [
            {"field": "coins", "glyphs": 2, "row": 0},
            {"field": "bombs", "glyphs": 2, "row": 1},
            {"field": "keys", "glyphs": 2, "row": 2},
        ]
    for spec in specs:
        spec["top"] = layout["top"] + spacing * spec["row"]
    return specs


def _text_right(glyphs, count):
    right = DIGIT_X
    texts = [""]
    for _ in range(count):
        texts = [prefix + digit for prefix in texts for digit in _DIGITS]
    for text in texts:
        cursor = 0
        first_xoff = None
        for char in text:
            _, _, width, _, xoff, _, advance = glyphs[char]
            if first_xoff is None:
                first_xoff = xoff
            left = DIGIT_X + 2 * (cursor + xoff - first_xoff)
            right = max(right, left + 2 * width)
            cursor += advance
    return right


def _process_resource_draw(draw_no, quads, specs, glyphs, crop_to_digit,
                           layout, seen):
    top = quads[0]["box"][1]
    if any(quad["box"][1] != top for quad in quads):
        raise AtlasError("mixed_draw")
    matches = [spec for spec in specs if spec["top"] == top]
    if len(matches) != 1:
        raise AtlasError("wrong_row")
    spec = matches[0]
    if spec["row"] in seen:
        raise AtlasError("duplicate_row")
    if len(quads) < spec["glyphs"]:
        raise AtlasError("incomplete_row")
    if len(quads) > spec["glyphs"]:
        raise AtlasError("extra_glyph")
    cursor = 0
    first_xoff = None
    chars = []
    boxes = []
    for quad in quads:
        char = crop_to_digit.get(quad["crop"])
        if char is None:
            raise AtlasError("unknown_character")
        _, _, width, height, xoff, _, advance = glyphs[char]
        if first_xoff is None:
            first_xoff = xoff
        left = layout["x"] + 2 * (cursor + xoff - first_xoff)
        expected = (left, spec["top"], left + 2 * width,
                    spec["top"] + 2 * height)
        if quad["box"] != expected:
            if quad["box"][1] != spec["top"]:
                raise AtlasError("wrong_row")
            raise AtlasError("misplaced_glyph")
        chars.append(char)
        boxes.append(quad["box"])
        cursor += advance
    text = "".join(chars)
    seen[spec["row"]] = {
        "field": spec["field"],
        "text": text,
        "value": int(text),
        "draw": draw_no,
        "first": quads[0]["first"],
        "count": len(quads) * 2,
        "box_px": [
            min(box[0] for box in boxes),
            min(box[1] for box in boxes),
            max(box[2] for box in boxes),
            max(box[3] for box in boxes),
        ],
    }


def inspect_counters(index, trace: bytes, draws: list, uploads: dict,
                     character) -> dict:
    """Verify every visible HUD resource counter row in one IVG1 frame.

    Each expected row must be one complete, non-overlapping white-text draw
    using the pinned BMF3 digit tiles, fixed 480p layout, exact per-glyph
    advance/inks, materials._SURFACE shader, projection and upload identity.
    Wrong rows, clipped or partial rows, misplaced, overlapping, hidden,
    duplicated or unknown resource glyphs are unresolved.

    Args:
        index: Verified index returned by :func:`counter_index`.
        trace: Recorded IVG1 draw stream for one presentation.
        draws: Draw inventory matching the trace, from ``draw_groups``.
        uploads: Exact upload dictionary from ``assets.upload_index``.
        character: External player character ID, or ``None`` when unknown.
            Characters 18 and 36 select the compact four-row layout with
            ``character_specific.soul_charges`` / ``blood_charges``; character
            25 replaces the second row with single-digit
            ``character_specific.poop_mana``; other values use three rows.

    Returns:
        A JSON-compatible mapping with ``status`` (``"candidate"`` or
        ``"unresolved"``), a non-empty ``reason`` and ``rows``.  Every row has
        ``field``, decoded ``text`` and integer ``value``, source ``draw``,
        first triangle ``first``, triangle ``count`` and projected 854x480
        ``box_px``.  Unresolved results carry no rows.

    Notes:
        This verifies primitive geometry and material identity only.  It does
        not inspect pixels, observations, icons or other text, and never emits
        a training-label or certification conclusion.
    """
    try:
        if (type(trace) is not bytes or not isinstance(draws, list)
                or not isinstance(uploads, dict) or len(draws) > _MAX_DRAWS):
            raise AtlasError("invalid_input")
        if character is not None and (
                type(character) is not int or not 0 <= character <= 40):
            raise AtlasError("invalid_character")
        glyphs, upload_key, index_aliases = _index(index)
        upload_names, upload_error = upload_aliases(uploads, upload_key)
        if upload_error is not None:
            raise AtlasError(upload_error)
        if len(upload_names) != 1 or upload_names[0] != _SHEET:
            raise AtlasError("ambiguous_upload" if len(upload_names) > 1
                          else "upload_mismatch")
        if len(index_aliases) != 1 or index_aliases[0] != _SHEET:
            raise AtlasError("ambiguous_upload")

        layout = _LAYOUT
        specs = _rows_for_character(character, layout)
        crop_to_digit = {
            (x, y, x + width, y + height): digit
            for digit, (x, y, width, height, xoff, yoff, advance) in glyphs.items()
        }
        max_height = max(2 * glyph[3] for glyph in glyphs.values())
        max_right = max(_text_right(glyphs, spec["glyphs"]) for spec in specs)
        min_top = min(spec["top"] for spec in specs)
        max_bottom = max(spec["top"] + max_height for spec in specs)
        margin = 24
        area = (layout["x"] - margin, min_top - margin,
                max_right + margin, max_bottom + margin)

        programs = {}
        uniforms = {}
        state = None
        upload_cache = {}
        seen = {}
        resource_targets = set()
        font_draws = 0
        draw_number = 0

        for kind, args in records(trace):
            if kind == "program":
                pid, shaders, attrs = args
                _add_program(programs, pid, shaders, attrs)
            elif kind == "state":
                state = args
                uniforms = {}
            elif kind == "uniform":
                pid, uniform_type, name, value = args
                key = (pid, name)
                if key in uniforms:
                    raise AtlasError("duplicate_uniform")
                uniforms[key] = (uniform_type, value)
            elif kind == "draw":
                pid, vertices, arrays = args
                if draw_number >= len(draws):
                    raise AtlasError("draw_inventory_mismatch")
                entry = draws[draw_number]
                samplers = draw_inventory(
                    entry, draw_number, pid, vertices, state)

                relevant = False
                for sampler in samplers.values():
                    width = sampler.get("width")
                    height = sampler.get("height")
                    sha = sampler.get("rgba_sha256")
                    if (type(width) is int and type(height) is int
                            and 0 < width <= 4096 and 0 < height <= 4096
                            and isinstance(sha, str) and _HEX.fullmatch(sha)):
                        sampler_key = (width, height, sha)
                        if sampler_key == upload_key:
                            relevant = True
                            break
                        aliases = upload_cache.get(sampler_key)
                        if aliases is None:
                            aliases, _ = upload_aliases(uploads, sampler_key)
                            upload_cache[sampler_key] = aliases
                        if aliases and _SHEET in aliases:
                            relevant = True
                            break
                if relevant:
                    font_draws += 1
                    target, quads = _inspect_font_draw(
                        draw_number, entry, pid, vertices, arrays, state,
                        programs, uniforms, upload_key, index_aliases)
                    inside = [
                        (quad["box"][0] < area[2] and quad["box"][2] > area[0]
                         and quad["box"][1] < area[3] and quad["box"][3] > area[1])
                        for quad in quads
                    ]
                    if any(inside):
                        if not all(inside):
                            raise AtlasError("mixed_draw")
                        resource_targets.add(target)
                        _process_resource_draw(
                            draw_number, quads, specs, glyphs, crop_to_digit,
                            layout, seen)
                draw_number += 1
        if draw_number != len(draws):
            raise AtlasError("draw_inventory_mismatch")
        if not font_draws:
            raise AtlasError("no_counter_draws")
        for spec in specs:
            if spec["row"] not in seen:
                raise AtlasError("missing_row")
        if len(resource_targets) != 1:
            raise AtlasError("unsupported_target")
        target = next(iter(resource_targets))
        last = draws[-1] if draws else None
        if isinstance(last, dict) and last.get("target") == 0:
            samplers = last.get("samplers")
            if (isinstance(samplers, dict) and set(samplers) == {"0"}
                    and isinstance(samplers["0"], dict)):
                texture = samplers["0"].get("texture")
                if type(texture) is int and texture != target:
                    raise AtlasError("unsupported_target")
        return {
            "status": "candidate",
            "reason": "resource_counter_glyphs_match",
            "rows": [seen[spec["row"]] for spec in specs],
        }
    except AtlasError as exc:
        return {"status": "unresolved", "reason": exc.args[0], "rows": []}
    except (OSError, OverflowError, struct.error):
        return {"status": "unresolved", "reason": "invalid_trace", "rows": []}
    except ValueError:
        return {"status": "unresolved", "reason": "invalid_trace", "rows": []}
    except (KeyError, TypeError, IndexError, AttributeError):
        return {"status": "unresolved", "reason": "invalid_input", "rows": []}
