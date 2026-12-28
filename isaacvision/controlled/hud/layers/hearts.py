"""Verify UI heart atlas quads against the controlled health HUD layout.

Only static, exact atlas evidence is reported.  Animation names and draw
identifiers are descriptive candidates, never semantic training labels.
"""

from __future__ import annotations

import re
import struct
from collections import defaultdict
from math import isclose, isfinite
from pathlib import Path
from xml.etree import ElementTree as ET

from isaacvision.dataset.views import native_hud_box

from ...capture.graphics import records
from ...io import digest, read
from ...replay.validation import require_type
from ...visual.assets import RESOURCE_TREES, asset_name
from ..hud_atlas import (
    HUD_VIEWPORT,
    MAX_ALIASES,
    MAX_TILES,
    AtlasError,
    add_program,
    draw_inventory,
    program_slots,
    projected_box,
    quad_geometry,
    single_sampler,
    uniform_matrix,
    upload_aliases,
    vertex_layout,
)

__all__ = ["heart_index", "inspect_hearts"]

_SOURCE = "gfx/ui/ui_hearts.anm2"
_SHEET = "gfx/ui/ui_hearts.png"
_STATIC_ANIMATIONS = 24
_MAX_XML = 16 << 20
_MAX_DRAWS = 16384
_HEX = re.compile(r"[0-9a-f]{64}\Z")

# FUN_008fb8d0: normal 6-column, 4-row health anchors.  Logical anchors are
# (68 + 12*col, 24 + 10*row), projected to (136 + 24*col, 48 + 20*row).
_HEALTH_ANCHORS = frozenset(
    (136 + 24 * col, 48 + 20 * row)
    for row in range(4)
    for col in range(6)
)
def _upload_info(meta: object) -> tuple[tuple[int, int], str, tuple[int, int] | None]:
    meta = require_type(meta, dict, "invalid heart texture metadata")
    size = meta.get("upload_size")
    sha = meta.get("upload_sha256")
    if (not isinstance(size, (list, tuple)) or len(size) != 2
            or any(type(n) is not int or not 0 < n <= 4096 for n in size)
            or not isinstance(sha, str) or _HEX.fullmatch(sha) is None):
        raise ValueError("invalid heart upload metadata")
    source_size = meta.get("size")
    if source_size is None:
        normalized_size = None
    else:
        if (not isinstance(source_size, (list, tuple)) or len(source_size) != 2
                or any(type(n) is not int or not 0 < n <= 4096 for n in source_size)):
            raise ValueError("invalid heart texture size")
        normalized_size = (source_size[0], source_size[1])
    return (size[0], size[1]), sha, normalized_size


def _sheet_path(animation: str, relative: object) -> str:
    relative = require_type(relative, str, "invalid heart spritesheet path")
    parts = animation.split("/")[:-1]
    for part in relative.lower().replace("\\", "/").split("/"):
        if part == ".." and len(parts) > 1:
            parts.pop()
        elif part not in ("", "."):
            parts.append(part)
    return asset_name("/".join(parts), ".png")


def _number(frame: ET.Element, key: str, expected: float) -> None:
    raw = frame.get(key)
    if raw is None:
        return
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError("invalid static heart transform") from None
    if not isfinite(value) or not isclose(value, expected, rel_tol=0, abs_tol=1e-5):
        raise ValueError("unsupported static heart transform")


def _static_crop(frame: ET.Element, texture_size: tuple[int, int] | None) -> tuple[int, int, int, int]:
    try:
        left = int(frame.attrib["XCrop"])
        top = int(frame.attrib["YCrop"])
        width = int(frame.attrib["Width"])
        height = int(frame.attrib["Height"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("invalid heart crop") from None
    if not (0 <= left < left + width <= 4096
            and 0 <= top < top + height <= 4096):
        raise ValueError("invalid heart crop")
    if texture_size is not None and not (
            left + width <= texture_size[0] and top + height <= texture_size[1]):
        raise ValueError("heart crop exceeds source texture")
    if frame.get("Interpolated", "false") != "false":
        raise ValueError("interpolated heart animation")
    if frame.get("Visible", "true") != "true":
        raise ValueError("invisible heart animation")
    for key, expected in (("XPosition", 0), ("YPosition", 0),
                          ("XScale", 100), ("YScale", 100), ("Rotation", 0)):
        _number(frame, key, expected)
    if "Delay" in frame.attrib:
        try:
            delay = int(frame.attrib["Delay"])
        except (TypeError, ValueError):
            raise ValueError("invalid heart delay") from None
        if not 1 <= delay <= 4096:
            raise ValueError("invalid heart delay")
    return left, top, left + width, top + height


def _single_frame(parent: ET.Element) -> ET.Element:
    frames = parent.findall("Frame")
    if len(frames) != 1:
        raise ValueError("heart animation is not static")
    return frames[0]


def _parse_atlas(root: ET.Element, source: str, texture_size: tuple[int, int] | None):
    if root.tag != "AnimatedActor":
        raise ValueError("unexpected heart animation root")
    sheets = {}
    for node in root.findall("./Content/Spritesheets/Spritesheet"):
        key = node.attrib.get("Id")
        if not key or key in sheets:
            raise ValueError("invalid or duplicate heart sheet id")
        sheets[key] = _sheet_path(source, node.attrib.get("Path"))
    if len(sheets) != 1 or set(sheets.values()) != {_SHEET}:
        raise ValueError("unexpected ui_hearts spritesheet")
    layers = {}
    for node in root.findall("./Content/Layers/Layer"):
        key = node.attrib.get("Id")
        sheet = node.attrib.get("SpritesheetId")
        if not key or key in layers or sheet not in sheets:
            raise ValueError("invalid or duplicate heart layer id")
        layers[key] = sheet
    if len(layers) != 1:
        raise ValueError("ui_hearts must have one atlas layer")

    nodes = root.findall("./Animations/Animation")
    if len(nodes) != _STATIC_ANIMATIONS:
        raise ValueError(f"ui_hearts must contain {_STATIC_ANIMATIONS} static animations")
    animations = {}
    for node in nodes:
        name = node.get("Name")
        if not isinstance(name, str) or not name.strip() or name in animations:
            raise ValueError("invalid or duplicate heart animation name")
        try:
            frame_num = int(node.attrib["FrameNum"])
        except (KeyError, TypeError, ValueError):
            raise ValueError("invalid heart animation frame count") from None
        if frame_num != 1:
            raise ValueError("heart animation is not static")
        roots = node.findall("RootAnimation")
        if len(roots) != 1:
            raise ValueError("invalid heart root animation")
        root_frame = _single_frame(roots[0])
        if root_frame.get("Interpolated", "false") != "false":
            raise ValueError("interpolated heart root animation")
        if root_frame.get("Visible", "true") != "true":
            raise ValueError("invisible heart root animation")
        for key in ("XPosition", "YPosition", "Rotation"):
            _number(root_frame, key, 0)
        for key in ("XScale", "YScale"):
            _number(root_frame, key, 100)
        if "Delay" in root_frame.attrib:
            try:
                delay = int(root_frame.attrib["Delay"])
            except (TypeError, ValueError):
                raise ValueError("invalid heart delay") from None
            if not 1 <= delay <= 4096:
                raise ValueError("invalid heart delay")

        tracks = node.findall("./LayerAnimations/LayerAnimation")
        if len(tracks) != 1 or tracks[0].attrib.get("LayerId") not in layers:
            raise ValueError("invalid or ambiguous heart layer animation")
        if tracks[0].get("Visible", "true") != "true":
            raise ValueError("invisible heart layer animation")
        frame = _single_frame(tracks[0])
        animations[name] = _static_crop(frame, texture_size)
    return animations


def heart_index(game: Path, visual: dict) -> dict:
    """Load and verify the pinned ui_hearts atlas into a static crop index.

    The source ANM2 must match ``visual['animations']`` byte-for-byte and
    expose exactly 24 unique single-frame animations using one
    ``gfx/ui/ui_hearts.png`` sheet.  Its texture manifest entry supplies the
    exact upload dictionary keyed by padded dimensions and RGBA digest.

    Args:
        game: Local extracted game root containing ``resources`` trees.
        visual: ``assets.visual_inventory``-compatible manifest dictionary.

    Returns:
        A private deterministic index consumed by :func:`inspect_hearts`.
        It maps each exact crop to its animation-name candidates and carries
        only the verified upload entry for this atlas.

    Raises:
        ValueError: The manifest, source hash, atlas structure or texture
            metadata is missing, malformed or ambiguous.
        OSError: The verified ANM2 source cannot be read.
    """
    game = require_type(game, Path, "invalid game directory")
    visual = require_type(visual, dict, "incomplete visual inventory")
    require_type(visual.get("animations"), dict, "incomplete visual inventory")
    require_type(visual.get("textures"), dict, "incomplete visual inventory")
    entries = []
    for raw_name, spec in visual["animations"].items():
        if not isinstance(raw_name, str):
            continue
        try:
            name = asset_name(raw_name, ".anm2")
        except ValueError:
            continue
        if name == _SOURCE:
            entries.append(spec)
    if len(entries) != 1 or not isinstance(entries[0], dict):
        raise ValueError("missing or ambiguous ui_hearts animation entry")
    spec = entries[0]
    sha = spec.get("sha256")
    if not isinstance(sha, str) or _HEX.fullmatch(sha) is None:
        raise ValueError("invalid ui_hearts manifest hash")

    textures = {}
    for raw_name, meta in visual["textures"].items():
        if not isinstance(raw_name, str):
            continue
        try:
            name = asset_name(raw_name, ".png")
        except ValueError:
            continue
        if name in textures:
            raise ValueError("duplicate normalized texture inventory")
        textures[name] = meta
    if _SHEET not in textures:
        raise ValueError("missing ui_hearts texture entry")
    upload_size, upload_sha, texture_size = _upload_info(textures[_SHEET])
    upload_key = (*upload_size, upload_sha)

    aliases = set()
    for name, meta in textures.items():
        try:
            size, digest_sha, _ = _upload_info(meta)
        except ValueError:
            continue
        if (*size, digest_sha) == upload_key:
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
        raise ValueError("ui_hearts missing from exact upload dictionary")

    path = None
    for tree in reversed(RESOURCE_TREES):
        candidate = game / tree / _SOURCE
        try:
            if candidate.is_file():
                path = candidate
                break
        except OSError:
            pass
    if path is None:
        raise FileNotFoundError(_SOURCE)
    raw = read(path, _MAX_XML)
    if digest(raw) != sha:
        raise ValueError("ui_hearts ANM2 does not match visual manifest")
    if b"<!DOCTYPE" in raw or b"<!ENTITY" in raw:
        raise ValueError("unexpected XML declaration")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        raise ValueError("invalid ui_hearts XML") from None
    animations = _parse_atlas(root, _SOURCE, texture_size)

    phases = spec.get("phases")
    if phases is not None:
        if not isinstance(phases, (list, tuple)) or len(phases) != _STATIC_ANIMATIONS:
            raise ValueError("ui_hearts manifest phase list mismatch")
        seen = set()
        for phase in phases:
            if (not isinstance(phase, (list, tuple)) or len(phase) != 2
                    or not isinstance(phase[0], str) or phase[0] in seen
                    or type(phase[1]) is not int or phase[1] != 1):
                raise ValueError("ui_hearts manifest does not list 24 static animations")
            seen.add(phase[0])
        if seen != set(animations):
            raise ValueError("ui_hearts manifest phases differ from source")
    listed_textures = spec.get("textures")
    if listed_textures is not None:
        if (not isinstance(listed_textures, (list, tuple))
                or any(not isinstance(name, str) for name in listed_textures)):
            raise ValueError("invalid ui_hearts texture list")
        normalized = set()
        for name in listed_textures:
            normalized.add(asset_name(name, ".png"))
        if normalized != {_SHEET}:
            raise ValueError("ui_hearts manifest references unexpected textures")

    crops = defaultdict(list)
    for name, crop in animations.items():
        crops[crop].append(name)
    ordered_crops = {
        crop: tuple(sorted(names)) for crop, names in sorted(crops.items())
    }
    ordered_animations = {
        name: list(crop) for name, crop in sorted(animations.items())
    }
    return {
        "format": "iv-heart-index/1",
        "source": _SOURCE,
        "sha256": sha,
        "sheet": _SHEET,
        "upload_key": upload_key,
        "uploads": {upload_key: sorted(aliases)},
        "crops": ordered_crops,
        "animations": ordered_animations,
        "texture": {
            "size": list(texture_size) if texture_size is not None else None,
            "upload_size": list(upload_size),
            "upload_sha256": upload_sha,
        },
    }


def _index(index: object):
    if not isinstance(index, dict) or index.get("format") != "iv-heart-index/1":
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
    raw_crops = index.get("crops")
    raw_uploads = index.get("uploads")
    if not isinstance(raw_crops, dict) or not raw_crops or not isinstance(raw_uploads, dict):
        raise AtlasError("invalid_index")
    crops = {}
    for raw_crop, names in raw_crops.items():
        if (not isinstance(raw_crop, (list, tuple)) or len(raw_crop) != 4
                or any(type(n) is not int for n in raw_crop)):
            raise AtlasError("invalid_index")
        left, top, right, bottom = raw_crop
        if not (0 <= left < right <= 4096 and 0 <= top < bottom <= 4096):
            raise AtlasError("invalid_index")
        crop = (left, top, right, bottom)
        if crop in crops:
            raise AtlasError("invalid_index")
        if (not isinstance(names, (list, tuple)) or not names
                or any(not isinstance(name, str) or not name for name in names)):
            raise AtlasError("invalid_index")
        crops[crop] = tuple(names)
    raw_aliases = raw_uploads.get(upload_key)
    if (not isinstance(raw_aliases, (list, tuple)) or not raw_aliases
            or len(raw_aliases) > MAX_ALIASES):
        raise AtlasError("invalid_index")
    try:
        index_aliases = tuple(sorted({asset_name(name, ".png") for name in raw_aliases}))
    except ValueError:
        raise AtlasError("invalid_index") from None
    if _SHEET not in index_aliases:
        raise AtlasError("invalid_index")
    return crops, upload_key, index_aliases


def _in_health_layout(box):
    left, top, right, bottom = box
    x0, y0, x1, y1 = native_hud_box(*HUD_VIEWPORT[2:], "health")
    if left >= x0 and top >= y0 and right <= x1 and bottom <= y1:
        return True
    # The 32x32 CurseHeart icon is centered on the first slot anchor and
    # extends 8px beyond the standard 16x16 heart crop envelope.
    if (left + right) % 2 == 0 and (top + bottom) % 2 == 0:
        center = ((left + right) // 2, (top + bottom) // 2)
        return center in _HEALTH_ANCHORS
    return False


def _inspect_heart_draw(draw, entry, pid, vertices, arrays, state, programs,
                        uniforms, crops, upload_key, index_aliases):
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
    slots = program_slots(programs, pid)
    matrix = uniform_matrix(uniforms, pid, sampler)
    pos_data, uv_data, quads = vertex_layout(arrays, slots, vertices, MAX_TILES)

    tiles = []
    error = None
    for quad_no in range(quads):
        try:
            positions, crop, points = quad_geometry(
                pos_data, uv_data, quad_no, width, height)
            if crop not in crops:
                raise AtlasError("unknown_crop")
            box = projected_box(matrix, positions, points, crop)
            if not _in_health_layout(box):
                raise AtlasError("outside_health_layout")
            tiles.append({
                "draw": draw,
                "first": quad_no * 2,
                "animations": list(crops[crop]),
                "box_px": list(box),
            })
        except AtlasError as exc:
            error = error or exc
    if error is not None:
        if tiles:
            raise AtlasError("mixed_draw")
        raise error
    return tiles


def inspect_hearts(index, trace: bytes, draws: list, uploads: dict) -> dict:
    """Verify every visible quad drawn from the UI heart atlas.

    Args:
        index: Verified index returned by :func:`heart_index`.
        trace: Recorded IVG1 draw stream for one presentation.
        draws: Draw inventory matching the trace, from ``draw_groups``.
        uploads: Exact upload dictionary from ``assets.upload_index``.

    Returns:
        JSON-compatible dictionary with ``status`` (``"candidate"`` or
        ``"unresolved"``), a non-empty ``reason`` and ``tiles``.  Each tile
        gives ``draw``, its first triangle index ``first`` (two per quad),
        every matching animation name and the projected 854x480 ``box_px``.
        Unresolved results carry no tiles.

    Notes:
        This only checks static atlas geometry, exact RGBA upload identity,
        recorded projection and health HUD layout placement.  It never emits
        training labels, slot numbers or gameplay meanings.  Unknown UVs,
        ambiguous uploads and draws mixing valid and invalid heart geometry
        are rejected conservatively.
    """
    try:
        if (type(trace) is not bytes or not isinstance(draws, list)
                or not isinstance(uploads, dict) or len(draws) > _MAX_DRAWS):
            raise AtlasError("invalid_input")
        crops, upload_key, index_aliases = _index(index)
        upload_names, upload_error = upload_aliases(uploads, upload_key)
        if upload_error is not None:
            raise AtlasError(upload_error)
        if len(upload_names) != 1 or upload_names[0] != _SHEET:
            raise AtlasError("ambiguous_upload" if len(upload_names) > 1
                          else "upload_mismatch")
        if len(index_aliases) != 1 or index_aliases[0] != _SHEET:
            raise AtlasError("ambiguous_upload")

        programs = {}
        uniforms = {}
        state = None
        heart_draws = 0
        tiles = []
        draw_number = 0
        upload_cache = {}

        for kind, args in records(trace):
            if kind == "program":
                pid, shaders, attrs = args
                add_program(programs, pid, shaders, attrs)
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
                samplers = draw_inventory(entry, draw_number, pid, vertices, state)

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
                        if uploads is not None:
                            aliases = upload_cache.get(sampler_key)
                            if aliases is None:
                                aliases, _ = upload_aliases(uploads, sampler_key)
                                upload_cache[sampler_key] = aliases
                            if aliases and _SHEET in aliases:
                                relevant = True
                                break
                if relevant:
                    heart_draws += 1
                    new_tiles = _inspect_heart_draw(
                        draw_number, entry, pid, vertices, arrays, state,
                        programs, uniforms, crops, upload_key, index_aliases)
                    if len(tiles) + len(new_tiles) > MAX_TILES:
                        raise AtlasError("excessive_quads")
                    tiles.extend(new_tiles)
                draw_number += 1
        if draw_number != len(draws):
            raise AtlasError("draw_inventory_mismatch")
        if not heart_draws:
            raise AtlasError("no_heart_draws")
        tiles.sort(key=lambda tile: (tile["draw"], tile["first"]))
        return {
            "status": "candidate",
            "reason": "ui_hearts_quad_upload_layout_match",
            "tiles": tiles,
        }
    except AtlasError as exc:
        return {"status": "unresolved", "reason": exc.args[0], "tiles": []}
    except (OSError, OverflowError, struct.error, ET.ParseError):
        return {"status": "unresolved", "reason": "invalid_trace", "tiles": []}
    except ValueError:
        return {"status": "unresolved", "reason": "invalid_trace", "tiles": []}
    except (KeyError, TypeError, IndexError, AttributeError):
        return {"status": "unresolved", "reason": "invalid_input", "tiles": []}
