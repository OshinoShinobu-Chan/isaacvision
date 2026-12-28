"""Verify card and pill HUD pocket atlas layers against the 480p layout.

Only exact atlas crops, recorded upload identity, projection and physical
pocket slot regions are reported.  Animation names and source paths are
descriptive candidates, never identity, gameplay or training labels.
"""

from __future__ import annotations

import re
import struct
from collections import defaultdict
from math import isclose, isfinite
from pathlib import Path
from xml.etree import ElementTree as ET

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

__all__ = [
    "check_manifest_phases",
    "inspect_pocket",
    "phase_by_name",
    "phase_frames",
    "pocket_index",
    "pocket_number",
    "sheet_path",
    "single_root_frame",
    "source_bytes",
    "upload_info",
    "validated_sheets",
    "visibility",
]

_SOURCE_SPILLS = "gfx/ui/ui_cardspills.anm2"
_SOURCE_FRONTS = "gfx/ui/ui_cardfronts.anm2"
_SHEET_SPILLS = "gfx/ui/ui_cardspills.png"
_SHEET_FRONTS = "gfx/ui/ui_cardfronts.png"
_SHEETS = (_SHEET_SPILLS, _SHEET_FRONTS)
_TARGET_SHEETS = frozenset(_SHEETS)
_FRONT_SLOTS = ("pocket_slot_0",)
_BACK_SLOTS = ("pocket_slot_1", "pocket_slot_2", "pocket_slot_3")
_SLOT_IDS = _FRONT_SLOTS + _BACK_SLOTS
# Measured 854x480 full-image boxes for the two front layers and the three
# rear HUDSmall layers (rear rows step upward by 20 logical/projected pixels).
_EXPECTED_BOXES = {
    "pocket_slot_0": frozenset({
        (776, 420, 808, 468),
        (766, 412, 830, 476),
    }),
    "pocket_slot_1": frozenset({(790, 396, 822, 428)}),
    "pocket_slot_2": frozenset({(790, 376, 822, 408)}),
    "pocket_slot_3": frozenset({(790, 356, 822, 388)}),
}
_MAX_XML = 16 << 20
_MAX_DRAWS = 16384
_HEX = re.compile(r"[0-9a-f]{64}\Z")


def upload_info(meta: object, label: str) -> tuple[tuple[int, int], str, tuple[int, int] | None]:
    meta = require_type(meta, dict, f"invalid {label} texture metadata")
    size = meta.get("upload_size")
    sha = meta.get("upload_sha256")
    if (not isinstance(size, (list, tuple)) or len(size) != 2
            or any(type(n) is not int or not 0 < n <= 4096 for n in size)
            or not isinstance(sha, str) or _HEX.fullmatch(sha) is None):
        raise ValueError(f"invalid {label} upload metadata")
    source_size = meta.get("size")
    if source_size is None:
        normalized_size = None
    else:
        if (not isinstance(source_size, (list, tuple)) or len(source_size) != 2
                or any(type(n) is not int or not 0 < n <= 4096 for n in source_size)):
            raise ValueError(f"invalid {label} texture size")
        normalized_size = (source_size[0], source_size[1])
    return (size[0], size[1]), sha, normalized_size


def sheet_path(animation: str, relative: object) -> str:
    relative = require_type(relative, str, "invalid pocket spritesheet path")
    parts = animation.split("/")[:-1]
    for part in relative.lower().replace("\\", "/").split("/"):
        if part == ".." and len(parts) > 1:
            parts.pop()
        elif part not in ("", "."):
            parts.append(part)
    return asset_name("/".join(parts), ".png")


def pocket_number(frame: ET.Element, key: str, expected: float) -> None:
    raw = frame.get(key)
    if raw is None:
        return
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError("invalid static pocket transform") from None
    if not isfinite(value) or not isclose(value, expected, rel_tol=0, abs_tol=1e-5):
        raise ValueError("unsupported static pocket transform")


def visibility(raw: object) -> bool:
    if raw not in ("true", "false"):
        raise ValueError("invalid pocket animation visibility")
    return raw == "true"


def _static_crop(frame: ET.Element, texture_size: tuple[int, int] | None) -> tuple[int, int, int, int]:
    try:
        left = int(frame.attrib["XCrop"])
        top = int(frame.attrib["YCrop"])
        width = int(frame.attrib["Width"])
        height = int(frame.attrib["Height"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("invalid pocket crop") from None
    if not (0 <= left < left + width <= 4096
            and 0 <= top < top + height <= 4096):
        raise ValueError("invalid pocket crop")
    if texture_size is not None and not (
            left + width <= texture_size[0] and top + height <= texture_size[1]):
        raise ValueError("pocket crop exceeds source texture")
    if frame.get("Interpolated", "false") != "false":
        raise ValueError("interpolated pocket animation")
    if frame.get("Visible", "true") != "true":
        raise ValueError("invisible pocket animation")
    for key, expected in (("XPosition", 0), ("YPosition", 0),
                          ("XScale", 100), ("YScale", 100), ("Rotation", 0)):
        pocket_number(frame, key, expected)
    if "Delay" in frame.attrib:
        try:
            delay = int(frame.attrib["Delay"])
        except (TypeError, ValueError):
            raise ValueError("invalid pocket delay") from None
        if not 1 <= delay <= 4096:
            raise ValueError("invalid pocket delay")
    return left, top, left + width, top + height


def single_root_frame(phase: ET.Element) -> ET.Element:
    roots = phase.findall("RootAnimation")
    if len(roots) != 1:
        raise ValueError("invalid pocket root animation")
    frames = roots[0].findall("Frame")
    if len(frames) != 1:
        raise ValueError("pocket root animation is not static")
    frame = frames[0]
    if frame.get("Interpolated", "false") != "false":
        raise ValueError("interpolated pocket root animation")
    if not visibility(frame.get("Visible", "true")):
        raise ValueError("invisible pocket root animation")
    for key, expected in (("XPosition", 0), ("YPosition", 0),
                          ("XScale", 100), ("YScale", 100), ("Rotation", 0)):
        pocket_number(frame, key, expected)
    if "Delay" in frame.attrib:
        try:
            delay = int(frame.attrib["Delay"])
        except (TypeError, ValueError):
            raise ValueError("invalid pocket delay") from None
        if not 1 <= delay <= 4096:
            raise ValueError("invalid pocket delay")
    return frame


def _parse_structure(root: ET.Element, source: str):
    if root.tag != "AnimatedActor":
        raise ValueError("unexpected pocket animation root")
    sheets = {}
    for node in root.findall("./Content/Spritesheets/Spritesheet"):
        key = node.attrib.get("Id")
        if not key or key in sheets:
            raise ValueError("invalid or duplicate pocket sheet id")
        sheets[key] = sheet_path(source, node.attrib.get("Path"))
    layers = {}
    for node in root.findall("./Content/Layers/Layer"):
        key = node.attrib.get("Id")
        sheet = node.attrib.get("SpritesheetId")
        if not key or key in layers or sheet not in sheets:
            raise ValueError("invalid or duplicate pocket layer id")
        layers[key] = sheets[sheet]
    if not layers:
        raise ValueError("pocket source has no layers")
    return sheets, layers


def phase_by_name(root: ET.Element) -> dict[str, list[ET.Element]]:
    found = defaultdict(list)
    for node in root.findall("./Animations/Animation"):
        name = node.get("Name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("invalid pocket animation name")
        found[name].append(node)
    return found


def phase_frames(phase: ET.Element) -> int:
    try:
        frames = int(phase.attrib["FrameNum"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("invalid pocket animation frame count") from None
    if not 1 <= frames <= 4096:
        raise ValueError("invalid pocket animation frame count")
    return frames


def check_manifest_phases(spec: dict, parsed: dict[str, int]) -> None:
    phases = spec.get("phases")
    if phases is None:
        return
    phases = require_type(phases, (list, tuple), "invalid pocket manifest phase list")
    listed = {}
    for phase in phases:
        if (not isinstance(phase, (list, tuple)) or len(phase) != 2
                or not isinstance(phase[0], str) or not phase[0] or phase[0] in listed
                or type(phase[1]) is not int or not 1 <= phase[1] <= 4096):
            raise ValueError("invalid pocket manifest phase entry")
        listed[phase[0]] = phase[1]
    for name, count in parsed.items():
        if listed.get(name) != count:
            raise ValueError("pocket manifest phases differ from source")


def _static_single_crop(phase: ET.Element, sheets: dict[str, str],
                        layers: dict[str, str], target: str, texture_sizes: dict[str, tuple[int, int] | None]):
    if phase_frames(phase) != 1:
        raise ValueError("pocket HUD animation is not static")
    single_root_frame(phase)
    found = []
    seen = set()
    for track in phase.findall("./LayerAnimations/LayerAnimation"):
        key = track.attrib.get("LayerId")
        if key not in layers or key in seen:
            raise ValueError("invalid or ambiguous pocket layer track")
        seen.add(key)
        sheet = layers[key]
        frames = track.findall("Frame")
        layer_visible = track.get("Visible", "true")
        if layer_visible not in ("true", "false"):
            raise ValueError("invalid pocket animation visibility")
        for frame in frames:
            visible = frame.get("Visible", "true")
            if visible not in ("true", "false"):
                raise ValueError("invalid pocket animation visibility")
            if not visibility(visible):
                continue
            if sheet != target or layer_visible != "true":
                raise ValueError("unsupported pocket mirror layer")
            found.append(_static_crop(frame, texture_sizes.get(sheet)))
    if len(found) != 1:
        raise ValueError("pocket HUD animation must have one visible layer")
    return found[0]


def _parse_cardfronts(root: ET.Element, sheets: dict[str, str], layers: dict[str, str],
                      texture_sizes: dict[str, tuple[int, int] | None]):
    phases = phase_by_name(root)
    entries = phases.get("CardFronts")
    if entries is None or len(entries) != 1:
        raise ValueError("missing or duplicate CardFronts animation")
    phase = entries[0]
    frame_num = phase_frames(phase)
    single_root_frame(phase)
    tracks = phase.findall("./LayerAnimations/LayerAnimation")
    seen = set()
    target_tracks = []
    for track in tracks:
        key = track.attrib.get("LayerId")
        if key not in layers or key in seen:
            raise ValueError("invalid or ambiguous pocket layer track")
        seen.add(key)
        sheet = layers[key]
        frames = track.findall("Frame")
        layer_visible = track.get("Visible", "true")
        if layer_visible not in ("true", "false"):
            raise ValueError("invalid pocket animation visibility")
        if sheet == _SHEET_FRONTS:
            target_tracks.append((track, layer_visible, frames))
        elif layer_visible == "true" and any(
                f.get("Visible", "true") not in ("true", "false") for f in frames):
            raise ValueError("invalid pocket animation visibility")
    if len(target_tracks) != 1:
        raise ValueError("CardFronts must have one card-front atlas layer")
    track, layer_visible, frames = target_tracks[0]
    if layer_visible != "true":
        raise ValueError("invisible CardFronts layer")
    crops = []
    for frame in frames:
        visible = frame.get("Visible", "true")
        if visible not in ("true", "false"):
            raise ValueError("invalid pocket animation visibility")
        if visibility(visible):
            crop = _static_crop(frame, texture_sizes.get(_SHEET_FRONTS))
            crops.append(crop)
    if not crops:
        raise ValueError("CardFronts has no visible frames")
    return frame_num, crops


def source_bytes(game: Path, name: str) -> bytes:
    path = None
    for tree in reversed(RESOURCE_TREES):
        candidate = game / tree / name
        try:
            if candidate.is_file():
                path = candidate
                break
        except OSError:
            pass
    if path is None:
        raise FileNotFoundError(name)
    return read(path, _MAX_XML)


def _crop_key(crop: tuple[int, int, int, int]) -> str:
    return ",".join(str(value) for value in crop)


def _parse_crop_key(raw: object) -> tuple[int, int, int, int]:
    raw = require_type(raw, str, "invalid pocket crop key")
    parts = raw.split(",")
    if len(parts) != 4:
        raise ValueError("invalid pocket crop key")
    try:
        values = tuple(int(part) for part in parts)
    except ValueError:
        raise ValueError("invalid pocket crop key") from None
    left, top, right, bottom = values
    if not (0 <= left < right <= 4096 and 0 <= top < bottom <= 4096):
        raise ValueError("invalid pocket crop")
    return values


def pocket_index(game: Path, visual: dict) -> dict:
    """Load and verify card/pill pocket ANM2 atlases into a crop index.

    The source ANM2 files are discovered from the verified visual inventory
    entries that reference ``gfx/ui/ui_cardspills.png`` or
    ``gfx/ui/ui_cardfronts.png``.  Every discovered source must match its
    manifest SHA-256 byte-for-byte and expose only supported static HUD,
    HUDSmall or CardFronts layers.  The two HUD texture manifest entries supply
    exact upload keys and same-frame aliases.

    Args:
        game: Local extracted game root containing resource trees.
        visual: ``assets.visual_inventory``-compatible manifest dictionary.

    Returns:
        A deterministic, JSON-compatible index consumed by
        :func:`inspect_pocket`.  It records verified source hashes, per-sheet
        texture upload identity and aliases, exact crops, animation-name
        candidates and the physical slot IDs supported by each crop.

    Raises:
        ValueError: The manifest, source hash, atlas structure or texture
            metadata is missing, malformed or ambiguous.
        OSError: A verified ANM2 source cannot be read.
    """
    game = require_type(game, Path, "invalid game directory")
    visual = require_type(visual, dict, "incomplete visual inventory")
    require_type(visual.get("animations"), dict, "incomplete visual inventory")
    require_type(visual.get("textures"), dict, "incomplete visual inventory")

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
    upload_keys = {}
    texture_sizes = {}
    for sheet in _SHEETS:
        if sheet not in textures:
            raise ValueError(f"missing {sheet} texture entry")
        upload_size, upload_sha, source_size = upload_info(textures[sheet], sheet)
        upload_keys[sheet] = (*upload_size, upload_sha)
        texture_sizes[sheet] = source_size

    animations = {}
    for raw_name, spec in visual["animations"].items():
        if not isinstance(raw_name, str):
            continue
        try:
            name = asset_name(raw_name, ".anm2")
        except ValueError:
            continue
        if name in animations:
            raise ValueError("duplicate normalized animation inventory")
        animations[name] = spec

    selected = []
    for name, spec in sorted(animations.items()):
        if not isinstance(spec, dict):
            continue
        listed = spec.get("textures")
        referenced = set()
        if isinstance(listed, (list, tuple)):
            for raw in listed:
                raw = require_type(raw, str, "invalid pocket texture list")
                try:
                    referenced.add(asset_name(raw, ".png"))
                except ValueError:
                    raise ValueError("invalid pocket texture list") from None
        if name in (_SOURCE_SPILLS, _SOURCE_FRONTS) or referenced & _TARGET_SHEETS:
            selected.append(name)
    if not selected:
        raise ValueError("missing card/pill pocket animation sources")

    crops = {sheet: defaultdict(lambda: {"animations": set(), "sources": set(), "slots": set()})
             for sheet in _SHEETS}
    animation_index = {}
    source_hashes = {}

    def add(sheet, crop, animation, source, slots):
        entry = crops[sheet][crop]
        entry["animations"].add(animation)
        entry["sources"].add(source)
        entry["slots"].update(slots)

    for source in selected:
        spec = animations[source]
        sha = spec.get("sha256")
        if not isinstance(sha, str) or _HEX.fullmatch(sha) is None:
            raise ValueError("invalid pocket animation manifest hash")
        raw = source_bytes(game, source)
        if digest(raw) != sha:
            raise ValueError(f"{source} does not match visual manifest")
        if b"<!DOCTYPE" in raw or b"<!ENTITY" in raw:
            raise ValueError("unexpected XML declaration")
        try:
            root = ET.fromstring(raw)
        except ET.ParseError:
            raise ValueError("invalid pocket XML") from None
        sheets, layers = _parse_structure(root, source)
        source_hashes[source] = sha

        listed = spec.get("textures")
        if isinstance(listed, (list, tuple)):
            normalized = set()
            for name in listed:
                name = require_type(name, str, "invalid pocket texture list")
                try:
                    normalized.add(asset_name(name, ".png"))
                except ValueError:
                    raise ValueError("invalid pocket texture list") from None
            used = {sheet for sheet in sheets.values() if sheet in _TARGET_SHEETS}
            if not used <= normalized:
                raise ValueError("pocket source references unexpected textures")

        phases = phase_by_name(root)
        if source == _SOURCE_SPILLS:
            frame_num, found = _parse_cardfronts(root, sheets, layers, texture_sizes)
            check_manifest_phases(spec, {"CardFronts": frame_num})
            for crop in found:
                add(_SHEET_FRONTS, crop, "CardFronts", source, _FRONT_SLOTS)
                key = f"{source}#CardFronts"
                item = animation_index.setdefault(key, {
                    "sheet": _SHEET_FRONTS, "crops": set(), "slots": set(),
                })
                item["crops"].add(crop)
                item["slots"].update(_FRONT_SLOTS)
        elif source == _SOURCE_FRONTS:
            if not phases:
                raise ValueError("missing card-front animations")
            parsed_counts = {}
            for name, nodes in sorted(phases.items()):
                if len(nodes) != 1:
                    raise ValueError("duplicate card-front animation name")
                phase = nodes[0]
                crop = _static_single_crop(phase, sheets, layers, _SHEET_FRONTS, texture_sizes)
                parsed_counts[name] = phase_frames(phase)
                add(_SHEET_FRONTS, crop, name, source, _FRONT_SLOTS)
                item = animation_index.setdefault(f"{source}#{name}", {
                    "sheet": _SHEET_FRONTS, "crops": set(), "slots": set(),
                })
                item["crops"].add(crop)
                item["slots"].update(_FRONT_SLOTS)
            check_manifest_phases(spec, parsed_counts)
        else:
            if _SHEET_SPILLS not in sheets.values():
                raise ValueError("unsupported pocket animation sheet")
            selected_phases = {name: nodes for name, nodes in phases.items()
                               if name in ("HUD", "HUDSmall")}
            if not selected_phases:
                raise ValueError("pocket source has no HUD or HUDSmall animation")
            parsed_counts = {}
            for name, nodes in sorted(selected_phases.items()):
                if len(nodes) != 1:
                    raise ValueError("duplicate pocket HUD animation name")
                phase = nodes[0]
                crop = _static_single_crop(phase, sheets, layers, _SHEET_SPILLS, texture_sizes)
                parsed_counts[name] = phase_frames(phase)
                slots = _FRONT_SLOTS if name == "HUD" else _BACK_SLOTS
                add(_SHEET_SPILLS, crop, name, source, slots)
                item = animation_index.setdefault(f"{source}#{name}", {
                    "sheet": _SHEET_SPILLS, "crops": set(), "slots": set(),
                })
                item["crops"].add(crop)
                item["slots"].update(slots)
            check_manifest_phases(spec, parsed_counts)

    sheet_index = {}
    for sheet in _SHEETS:
        upload_size, upload_sha, source_size = upload_info(textures[sheet], sheet)
        upload_key = (*upload_size, upload_sha)
        aliases = set()
        for name, meta in textures.items():
            try:
                size, sha, _ = upload_info(meta, name)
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
        if sheet not in aliases:
            raise ValueError(f"{sheet} missing from exact upload dictionary")
        crop_entries = {}
        for crop, data in sorted(crops[sheet].items()):
            if not data["animations"]:
                continue
            crop_entries[_crop_key(crop)] = {
                "animations": sorted(data["animations"]),
                "sources": sorted(data["sources"]),
                "slots": [slot for slot in _SLOT_IDS if slot in data["slots"]],
            }
        sheet_index[sheet] = {
            "upload_key": list(upload_key),
            "upload_aliases": sorted(aliases),
            "texture": {
                "size": list(source_size) if source_size is not None else None,
                "upload_size": list(upload_size),
                "upload_sha256": upload_sha,
            },
            "crops": crop_entries,
        }

    return {
        "format": "iv-pocket-index/1",
        "sources": dict(sorted(source_hashes.items())),
        "sheets": sheet_index,
        "animations": {
            key: {
                "sheet": value["sheet"],
                "crops": [list(crop) for crop in sorted(value["crops"])],
                "slots": [slot for slot in _SLOT_IDS if slot in value["slots"]],
            }
            for key, value in sorted(animation_index.items())
        },
    }


def validated_sheets(index: object):
    if not isinstance(index, dict) or index.get("format") != "iv-pocket-index/1":
        raise AtlasError("invalid_index")
    raw_sheets = index.get("sheets")
    if not isinstance(raw_sheets, dict) or set(raw_sheets) != set(_SHEETS):
        raise AtlasError("invalid_index")
    result = {}
    for sheet in _SHEETS:
        data = raw_sheets[sheet]
        if not isinstance(data, dict):
            raise AtlasError("invalid_index")
        raw_key = data.get("upload_key")
        if (not isinstance(raw_key, (list, tuple)) or len(raw_key) != 3
                or type(raw_key[0]) is not int or type(raw_key[1]) is not int
                or not 0 < raw_key[0] <= 4096 or not 0 < raw_key[1] <= 4096
                or not isinstance(raw_key[2], str) or _HEX.fullmatch(raw_key[2]) is None):
            raise AtlasError("invalid_index")
        upload_key = (raw_key[0], raw_key[1], raw_key[2])
        texture = data.get("texture")
        if not isinstance(texture, dict):
            raise AtlasError("invalid_index")
        try:
            size, sha, _ = upload_info(texture, sheet)
        except ValueError:
            raise AtlasError("invalid_index") from None
        if size != upload_key[:2] or sha != upload_key[2]:
            raise AtlasError("invalid_index")
        raw_aliases = data.get("upload_aliases")
        if (not isinstance(raw_aliases, (list, tuple)) or not raw_aliases
                or len(raw_aliases) > MAX_ALIASES):
            raise AtlasError("invalid_index")
        try:
            aliases = tuple(sorted({asset_name(name, ".png") for name in raw_aliases}))
        except (TypeError, ValueError):
            raise AtlasError("invalid_index") from None
        if sheet not in aliases:
            raise AtlasError("invalid_index")
        raw_crops = data.get("crops")
        if not isinstance(raw_crops, dict):
            raise AtlasError("invalid_index")
        crops = {}
        for raw_crop, entry in raw_crops.items():
            try:
                crop = _parse_crop_key(raw_crop)
            except ValueError:
                raise AtlasError("invalid_index") from None
            if crop in crops or not isinstance(entry, dict):
                raise AtlasError("invalid_index")
            animations = entry.get("animations")
            sources = entry.get("sources")
            slots = entry.get("slots")
            if (not isinstance(animations, (list, tuple)) or not animations
                    or any(not isinstance(name, str) or not name for name in animations)
                    or not isinstance(sources, (list, tuple))
                    or any(not isinstance(name, str) or not name for name in sources)
                    or not isinstance(slots, (list, tuple)) or not slots
                    or any(slot not in _SLOT_IDS for slot in slots)
                    or len(set(slots)) != len(slots)):
                raise AtlasError("invalid_index")
            crops[crop] = {
                "animations": tuple(animations),
                "sources": tuple(sources),
                "slots": tuple(slots),
            }
        if not crops:
            raise AtlasError("invalid_index")
        result[sheet] = {
            "upload_key": upload_key,
            "aliases": aliases,
            "crops": crops,
        }
    return result


def _slot_for(box, allowed):
    matches = [
        slot for slot in _SLOT_IDS
        if slot in allowed and box in _EXPECTED_BOXES[slot]
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise AtlasError("ambiguous_slot")
    if any(box in _EXPECTED_BOXES[slot] for slot in _SLOT_IDS):
        raise AtlasError("unsupported_slot")
    raise AtlasError("outside_pocket_layout")


def _sheet_for_key(key, uploads, sheet_by_key, upload_cache):
    if key in sheet_by_key:
        return sheet_by_key[key], None
    aliases = upload_cache.get(key)
    if aliases is None:
        aliases, _ = upload_aliases(uploads, key)
        upload_cache[key] = aliases
    if aliases:
        matches = [sheet for sheet in _SHEETS if sheet in aliases]
        if len(matches) == 1:
            return None, "upload_mismatch"
        if len(matches) > 1:
            return None, "ambiguous_upload"
    return None, "upload_mismatch"


def _inspect_draw(draw, entry, pid, vertices, arrays, state, programs,
                  uniforms, sheet_data, sheet_by_key, uploads, upload_cache):
    sampler = single_sampler(entry)
    width = sampler.get("width")
    height = sampler.get("height")
    sha = sampler.get("rgba_sha256")
    if (type(width) is not int or type(height) is not int
            or not 0 < width <= 4096 or not 0 < height <= 4096
            or not isinstance(sha, str) or _HEX.fullmatch(sha) is None
            or type(sampler.get("texture")) is not int):
        raise AtlasError("invalid_sampler")
    key = (width, height, sha)
    sheet, error = _sheet_for_key(key, uploads, sheet_by_key, upload_cache)
    if error is not None:
        raise AtlasError(error)
    data = sheet_data[sheet]
    if len(data["aliases"]) != 1 or data["aliases"][0] != sheet:
        raise AtlasError("ambiguous_upload")
    if state is None or tuple(state[2:6]) != HUD_VIEWPORT:
        raise AtlasError("unsupported_viewport")
    slots = program_slots(programs, pid)
    matrix = uniform_matrix(uniforms, pid, sampler)
    pos_data, uv_data, quads = vertex_layout(arrays, slots, vertices, MAX_TILES)

    crops = data["crops"]
    tiles = []
    error = None
    for quad_no in range(quads):
        try:
            positions, crop, points = quad_geometry(
                pos_data, uv_data, quad_no, width, height)
            if crop not in crops:
                raise AtlasError("unknown_crop")
            box = projected_box(matrix, positions, points, crop)
            crop_data = crops[crop]
            slot = _slot_for(box, crop_data["slots"])
            tiles.append({
                "draw": draw,
                "first": quad_no * 2,
                "slot": slot,
                "sheet": sheet,
                "crop": list(crop),
                "animations": list(crop_data["animations"]),
                "sources": list(crop_data["sources"]),
                "box_px": list(box),
            })
        except AtlasError as exc:
            error = error or exc
    if error is not None:
        if tiles:
            raise AtlasError("mixed_draw")
        raise error
    return tiles


def inspect_pocket(index, trace: bytes, draws: list, uploads: dict) -> dict:
    """Verify every visible card/pill pocket atlas quad in one recorded frame.

    Args:
        index: Verified index returned by :func:`pocket_index`.
        trace: Recorded IVG1 draw stream for one presentation.
        draws: Draw inventory matching the trace, from ``draw_groups``.
        uploads: Exact upload dictionary from ``assets.upload_index``.

    Returns:
        JSON-compatible dictionary with ``status`` (``"candidate"`` or
        ``"unresolved"``), a non-empty ``reason`` and ``tiles``.  Each tile
        gives ``draw``, the first triangle index ``first`` (two triangles per
        quad), the physical ``slot`` ID from the 480p layout, the atlas
        ``sheet``, exact ``crop`` bounds, candidate ``animations`` and
        ``sources``, and the projected 854x480 ``box_px``.  Geometry errors
        return unresolved with no tiles; duplicate exact positions or extra
        layers sharing a slot return unresolved while retaining per-primitive
        tiles.

    Notes:
        This only checks static atlas geometry, exact RGBA upload identity,
        recorded projection and measured physical pocket positions.  It never
        reads observations or scene requests and never emits identities,
        card/pill meanings or training labels.  Unknown UVs, ambiguous
        uploads, unsupported animations, shifted or wrong-slot layers and
        draws mixing valid and invalid geometry are rejected conservatively.
    """
    try:
        if (type(trace) is not bytes or not isinstance(draws, list)
                or not isinstance(uploads, dict) or len(draws) > _MAX_DRAWS):
            raise AtlasError("invalid_input")
        sheet_data = validated_sheets(index)
        sheet_by_key = {}
        for sheet in _SHEETS:
            data = sheet_data[sheet]
            aliases, upload_error = upload_aliases(uploads, data["upload_key"])
            if upload_error is not None:
                raise AtlasError(upload_error)
            if len(data["aliases"]) != 1 or data["aliases"][0] != sheet:
                raise AtlasError("ambiguous_upload")
            if len(aliases) != 1 or aliases[0] != sheet:
                raise AtlasError("ambiguous_upload" if len(aliases) > 1
                              else "upload_mismatch")
            sheet_by_key[data["upload_key"]] = sheet

        programs = {}
        uniforms = {}
        state = None
        pocket_draws = 0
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
                        if sampler_key in sheet_by_key:
                            relevant = True
                            break
                        aliases = upload_cache.get(sampler_key)
                        if aliases is None:
                            aliases, _ = upload_aliases(uploads, sampler_key)
                            upload_cache[sampler_key] = aliases
                        if aliases and any(sheet in aliases for sheet in _SHEETS):
                            relevant = True
                            break
                if relevant:
                    pocket_draws += 1
                    new_tiles = _inspect_draw(
                        draw_number, entry, pid, vertices, arrays, state,
                        programs, uniforms, sheet_data, sheet_by_key,
                        uploads, upload_cache)
                    if len(tiles) + len(new_tiles) > MAX_TILES:
                        raise AtlasError("excessive_quads")
                    tiles.extend(new_tiles)
                draw_number += 1
        if draw_number != len(draws):
            raise AtlasError("draw_inventory_mismatch")
        if not pocket_draws:
            raise AtlasError("no_pocket_draws")
        tiles.sort(key=lambda tile: (tile["draw"], tile["first"]))
        boxes = [tuple(tile["box_px"]) for tile in tiles]
        slot_ids = [tile["slot"] for tile in tiles]
        if len(set(boxes)) != len(boxes) or len(set(slot_ids)) != len(slot_ids):
            return {
                "status": "unresolved",
                "reason": "ambiguous_pocket_occupancy",
                "tiles": tiles,
            }
        return {
            "status": "candidate",
            "reason": "pocket_atlas_upload_layout_match",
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
