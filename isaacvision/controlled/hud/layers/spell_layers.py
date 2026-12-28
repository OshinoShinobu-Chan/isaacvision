"""Verify static HUD poop-spell atlas layers against the 480p layout.

Only the locked v1.7.9b ``resources-dlc3/gfx/ui/ui_poops.png`` upload, its
static ``gfx/ui/ui_poops.anm2`` Back/Front template frames, recorded 854x480
projection and six measured physical spell-slot regions are reported.  Frame
numbers come from the ANM2 template only, never from internal game queues.
"""

from __future__ import annotations

import re
import struct
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image

from ...capture.graphics import records
from ...io import canonical, digest, read
from ...replay.atlas_edits import atlas_quad, recorded_corners, uv_edit
from ...replay.validation import require_type
from ...visual.assets import asset_name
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
from .pocket_layers import (
    check_manifest_phases,
    phase_by_name,
    phase_frames,
    pocket_number,
    sheet_path,
    single_root_frame,
    source_bytes,
    upload_info,
    visibility,
)

__all__ = ["inspect_spells", "locked_index", "spell_edits", "spell_index"]

_FORMAT = "iv-spell-index/1"
_SOURCE = "gfx/ui/ui_poops.anm2"
_SHEET = "gfx/ui/ui_poops.png"
_TEXTURE_PATH = "resources-dlc3/gfx/ui/ui_poops.png"
_ANIMATIONS = ("Idle", "IdleSmall")
# Independently measured draw quads on the controlled 854×480 surface.
# The model crop is resolved separately by hud_spells.
_SLOT_BOXES = {
    0: (108, 82, 156, 130),
    1: (140, 90, 172, 122),
    2: (164, 90, 196, 122),
    3: (188, 90, 220, 122),
    4: (212, 90, 244, 122),
    5: (236, 90, 268, 122),
}
# FUN_00901210 draws slot 5..1 small fronts, then slot 0 bracket and front.
_EXPECTED_ORDER = (
    (5, "front"), (4, "front"), (3, "front"), (2, "front"),
    (1, "front"), (0, "bracket"), (0, "front"),
)
_TEXTURE_FORMAT = (6408, 9728, 9728, 33071, 33071)
_MAX_PNG = 16 << 20
_MAX_DRAWS = 16384
_FLOAT = 0x1406
_HEX = re.compile(r"[0-9a-f]{64}\Z")
# Complete canonical digest of the verified v1.7.9b ui_poops index.
_INDEX_SHA256 = "494a58033834493ff3a6a539e943a50d85ff1b7f93b9599848ee2654380b3529"


def _frame_entry(frame: ET.Element, texture_size: tuple[int, int]) -> dict:
    try:
        left = int(frame.attrib["XCrop"])
        top = int(frame.attrib["YCrop"])
        width = int(frame.attrib["Width"])
        height = int(frame.attrib["Height"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("invalid spell frame crop") from None
    if not (0 <= left < left + width <= texture_size[0]
            and 0 <= top < top + height <= texture_size[1]):
        raise ValueError("spell frame crop out of range")
    if frame.get("Interpolated", "false") != "false":
        raise ValueError("interpolated spell frame")
    visible = visibility(frame.get("Visible", "true"))
    for key, expected in (
            ("XPosition", 0), ("YPosition", 0), ("XScale", 100),
            ("YScale", 100), ("Rotation", 0), ("RedTint", 255),
            ("GreenTint", 255), ("BlueTint", 255), ("AlphaTint", 255),
            ("RedOffset", 0), ("GreenOffset", 0), ("BlueOffset", 0)):
        pocket_number(frame, key, expected)
    if "Delay" in frame.attrib:
        try:
            delay = int(frame.attrib["Delay"])
        except (TypeError, ValueError):
            raise ValueError("invalid spell delay") from None
        if not 1 <= delay <= 4096:
            raise ValueError("invalid spell delay")
    return {"visible": visible, "crop": [left, top, left + width, top + height]}


def _parse_template(root: ET.Element, texture_size: tuple[int, int]):
    if root.tag != "AnimatedActor":
        raise ValueError("unexpected spell animation root")
    sheets = {}
    for node in root.findall("./Content/Spritesheets/Spritesheet"):
        key = node.attrib.get("Id")
        if not key or key in sheets:
            raise ValueError("invalid or duplicate spell sheet id")
        path = sheet_path(_SOURCE, node.attrib.get("Path"))
        if path != _SHEET:
            raise ValueError("unsupported spell sheet")
        sheets[key] = path
    if len(sheets) != 1:
        raise ValueError("spell source must bind one sheet")
    layers = {}
    order = []
    for node in root.findall("./Content/Layers/Layer"):
        key = node.attrib.get("Id")
        name = node.attrib.get("Name")
        sheet = node.attrib.get("SpritesheetId")
        if (not key or key in layers or name not in ("Back", "Front")
                or sheet not in sheets):
            raise ValueError("invalid or duplicate spell layer")
        layers[key] = name
        order.append(name)
    if order != ["Back", "Front"]:
        raise ValueError("spell layers must be ordered Back then Front")

    phases = phase_by_name(root)
    if set(phases) != set(_ANIMATIONS):
        raise ValueError("missing or unexpected spell animation")
    parsed = {}
    counts = {}
    for name in _ANIMATIONS:
        nodes = phases[name]
        if len(nodes) != 1:
            raise ValueError("duplicate spell animation")
        phase = nodes[0]
        frame_num = phase_frames(phase)
        single_root_frame(phase)
        tracks = phase.findall("./LayerAnimations/LayerAnimation")
        if len(tracks) != len(layers):
            raise ValueError("missing or duplicate spell layer track")
        seen_layers = set()
        track_frames = {}
        track_visible = {}
        for track in tracks:
            layer_id = track.attrib.get("LayerId")
            if layer_id not in layers or layer_id in seen_layers:
                raise ValueError("invalid or ambiguous spell layer track")
            seen_layers.add(layer_id)
            layer_name = layers[layer_id]
            raw_visible = track.get("Visible", "true")
            if raw_visible not in ("true", "false"):
                raise ValueError("invalid spell layer visibility")
            layer_visible = raw_visible == "true"
            frame_nodes = track.findall("Frame")
            if not layer_visible:
                if frame_nodes:
                    raise ValueError("invisible spell layer has frames")
                frames = []
            else:
                if layer_name == "Front":
                    if len(frame_nodes) != frame_num:
                        raise ValueError("spell front frame count mismatch")
                elif len(frame_nodes) not in (1, frame_num):
                    raise ValueError("spell back frame count mismatch")
                if not frame_nodes:
                    raise ValueError("visible spell layer has no frames")
                frames = []
                for frame_index, frame in enumerate(frame_nodes):
                    entry = _frame_entry(frame, texture_size)
                    entry["frame"] = frame_index
                    frames.append(entry)
            track_frames[layer_name] = frames
            track_visible[layer_name] = layer_visible
        if set(track_frames) != {"Back", "Front"}:
            raise ValueError("missing spell layer track")
        front = track_frames["Front"]
        if not track_visible["Front"]:
            raise ValueError("invisible spell front layer")
        front_sizes = {
            (frame["crop"][2] - frame["crop"][0],
             frame["crop"][3] - frame["crop"][1])
            for frame in front
        }
        if len(front_sizes) != 1:
            raise ValueError("mixed spell front frame sizes")
        if not any(frame["visible"] for frame in front):
            raise ValueError("spell front has no visible frame")
        if track_visible["Back"] and not any(
                frame["visible"] for frame in track_frames["Back"]):
            raise ValueError("spell back has no visible frame")
        if not track_visible["Back"] and track_frames["Back"]:
            raise ValueError("invisible spell back has frames")
        seen_crops = set()
        for layer_name in ("Back", "Front"):
            for frame in track_frames[layer_name]:
                if not frame["visible"]:
                    continue
                crop = tuple(frame["crop"])
                if crop in seen_crops:
                    raise ValueError("duplicate visible spell crop")
                seen_crops.add(crop)
        parsed[name] = {
            "frame_num": frame_num,
            "size": list(next(iter(front_sizes))),
            "tracks": {
                "back": {
                    "visible": track_visible["Back"],
                    "frames": [
                        {"frame": frame["frame"], "visible": frame["visible"],
                         "crop": frame["crop"]}
                        for frame in track_frames["Back"]
                    ],
                },
                "front": {
                    "visible": True,
                    "frames": [
                        {"frame": frame["frame"], "visible": frame["visible"],
                         "crop": frame["crop"]}
                        for frame in front
                    ],
                },
            },
        }
        counts[name] = frame_num
    return parsed, counts


def _texture_metadata(visual: dict):
    visual = require_type(visual, dict, "incomplete visual inventory")
    raw_textures = require_type(visual.get("textures"), dict, "incomplete visual inventory")
    require_type(visual.get("animations"), dict, "incomplete visual inventory")
    textures = {}
    for raw_name, meta in sorted(raw_textures.items(),
                                 key=lambda item: str(item[0])):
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
        raise ValueError(f"missing {_SHEET} texture entry")
    meta = textures[_SHEET]
    upload_size, upload_sha, source_size = upload_info(meta, _SHEET)
    if source_size is None:
        raise ValueError("missing spell texture size")
    if (not isinstance(meta, dict)
            or meta.get("path") != _TEXTURE_PATH
            or any(not isinstance(meta.get(key), str)
                   or _HEX.fullmatch(meta[key]) is None
                   for key in ("sha256", "rgba_sha256"))):
        raise ValueError("invalid spell texture metadata")
    upload_key = (upload_size[0], upload_size[1], upload_sha)
    aliases = set()
    for name, other in textures.items():
        try:
            size, sha, _ = upload_info(other, name)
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
    return textures, meta, source_size, upload_size, upload_sha, upload_key, aliases


def _verify_texture_pixels(game: Path, meta: dict, source_size: tuple[int, int],
                           upload_size: tuple[int, int], upload_sha: str) -> None:
    raw = read(game / _TEXTURE_PATH, _MAX_PNG)
    if digest(raw) != meta["sha256"]:
        raise ValueError("spell atlas does not match visual manifest")
    try:
        with Image.open(BytesIO(raw), formats=["PNG"]) as image:
            if image.size != source_size:
                raise ValueError("unexpected spell atlas dimensions")
            rgba = image.convert("RGBA").convert("RGBa")
            if digest(rgba.tobytes()) != meta["rgba_sha256"]:
                raise ValueError("unexpected spell atlas texels")
            if (not source_size[0] <= upload_size[0] <= 4096
                    or not source_size[1] <= upload_size[1] <= 4096):
                raise ValueError("invalid spell upload dimensions")
            pixels = np.zeros((upload_size[1], upload_size[0], 4),
                              dtype=np.uint8)
            pixels[:source_size[1], :source_size[0]] = np.asarray(
                rgba, dtype=np.uint8)
            if digest(pixels.tobytes()) != upload_sha:
                raise ValueError("unexpected spell upload texels")
    except ValueError:
        raise
    except (OSError, SyntaxError):
        raise ValueError("invalid spell PNG") from None


def spell_index(game: Path, visual: dict) -> dict:
    """Load and verify the static ui_poops atlas and its Back/Front template.

    The local ``resources-dlc3/gfx/ui/ui_poops.png`` bytes, premultiplied RGBA
    digest and padded upload digest must match the complete visual inventory.
    The verified ``gfx/ui/ui_poops.anm2`` source must expose one sheet, layers
    Back then Front, and Idle/IdleSmall animations with static transforms.
    Both layer tracks' frames, visibility flags and unique visible crops are
    recorded so frame numbers are resolved only from this template.

    Args:
        game: Local extracted game root containing ``resources-dlc3``.
        visual: ``assets.visual_inventory``-compatible manifest dictionary.

    Returns:
        A deterministic JSON-compatible ``iv-spell-index/1`` dictionary with
        verified source/texture hashes, upload key and exact same-frame aliases,
        and all Idle/IdleSmall Back/Front template frame crops and visibility.

    Raises:
        ValueError: The manifest, PNG or ANM2 source is missing, malformed,
            ambiguous, truncated or inconsistent with its recorded hashes.
        OSError: A verified local source or texture cannot be read.
    """
    game = require_type(game, Path, "invalid game directory")
    _textures, meta, source_size, upload_size, upload_sha, upload_key, aliases = (
        _texture_metadata(visual))
    _verify_texture_pixels(game, meta, source_size, upload_size, upload_sha)

    animations = {}
    for raw_name, spec in sorted(visual["animations"].items(),
                                 key=lambda item: str(item[0])):
        if not isinstance(raw_name, str):
            continue
        try:
            name = asset_name(raw_name, ".anm2")
        except ValueError:
            continue
        if name in animations:
            raise ValueError("duplicate normalized animation inventory")
        animations[name] = spec
    if _SOURCE not in animations:
        raise ValueError(f"missing {_SOURCE} animation source")
    spec = require_type(animations[_SOURCE], dict,
                        "invalid spell animation manifest entry")
    sha = spec.get("sha256")
    if not isinstance(sha, str) or _HEX.fullmatch(sha) is None:
        raise ValueError("invalid spell animation manifest hash")
    listed = require_type(spec.get("textures"), (list, tuple),
                          "invalid spell texture list")
    normalized = set()
    for raw in listed:
        raw = require_type(raw, str, "invalid spell texture list")
        try:
            normalized.add(asset_name(raw, ".png"))
        except ValueError:
            raise ValueError("invalid spell texture list") from None
    if normalized != {_SHEET}:
        raise ValueError("spell source references unexpected textures")

    raw = source_bytes(game, _SOURCE)
    if digest(raw) != sha:
        raise ValueError(f"{_SOURCE} does not match visual manifest")
    if b"<!DOCTYPE" in raw or b"<!ENTITY" in raw:
        raise ValueError("unexpected XML declaration")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        raise ValueError("invalid spell XML") from None
    parsed, counts = _parse_template(root, source_size)
    check_manifest_phases(spec, counts)

    return {
        "format": _FORMAT,
        "source": _SOURCE,
        "source_sha256": sha,
        "sheet": _SHEET,
        "texture": {
            "path": _TEXTURE_PATH,
            "size": list(source_size),
            "upload_size": list(upload_size),
            "sha256": meta["sha256"],
            "rgba_sha256": meta["rgba_sha256"],
            "upload_sha256": upload_sha,
        },
        "upload_key": list(upload_key),
        "upload_aliases": sorted(aliases),
        "animations": parsed,
    }


def _parse_index(index: object) -> dict:
    if not isinstance(index, dict) or index.get("format") != _FORMAT:
        raise AtlasError("invalid_index")
    if index.get("source") != _SOURCE or index.get("sheet") != _SHEET:
        raise AtlasError("invalid_index")
    source_sha = index.get("source_sha256")
    if not isinstance(source_sha, str) or _HEX.fullmatch(source_sha) is None:
        raise AtlasError("invalid_index")
    texture = index.get("texture")
    if not isinstance(texture, dict) or texture.get("path") != _TEXTURE_PATH:
        raise AtlasError("invalid_index")
    sizes = {}
    for key in ("size", "upload_size"):
        value = texture.get(key)
        if (not isinstance(value, (list, tuple)) or len(value) != 2
                or any(type(n) is not int or not 0 < n <= 4096 for n in value)):
            raise AtlasError("invalid_index")
        sizes[key] = (value[0], value[1])
    source_size = sizes["size"]
    upload_size = sizes["upload_size"]
    for key in ("sha256", "rgba_sha256", "upload_sha256"):
        value = texture.get(key)
        if not isinstance(value, str) or _HEX.fullmatch(value) is None:
            raise AtlasError("invalid_index")
    raw_key = index.get("upload_key")
    if (not isinstance(raw_key, (list, tuple)) or len(raw_key) != 3
            or type(raw_key[0]) is not int or type(raw_key[1]) is not int
            or not 0 < raw_key[0] <= 4096 or not 0 < raw_key[1] <= 4096
            or not isinstance(raw_key[2], str)
            or _HEX.fullmatch(raw_key[2]) is None):
        raise AtlasError("invalid_index")
    upload_key = (raw_key[0], raw_key[1], raw_key[2])
    if (upload_key != (*upload_size, texture["upload_sha256"])
            or upload_size[0] < source_size[0]
            or upload_size[1] < source_size[1]):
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

    raw_animations = index.get("animations")
    if (not isinstance(raw_animations, dict)
            or set(raw_animations) != set(_ANIMATIONS)):
        raise AtlasError("invalid_index")
    templates = {}
    for name in _ANIMATIONS:
        data = raw_animations[name]
        if not isinstance(data, dict):
            raise AtlasError("invalid_index")
        frame_num = data.get("frame_num")
        if type(frame_num) is not int or not 1 <= frame_num <= 4096:
            raise AtlasError("invalid_index")
        size = data.get("size")
        if (not isinstance(size, (list, tuple)) or len(size) != 2
                or any(type(n) is not int or not 0 < n <= 4096 for n in size)):
            raise AtlasError("invalid_index")
        tracks_raw = data.get("tracks")
        if (not isinstance(tracks_raw, dict)
                or set(tracks_raw) != {"back", "front"}):
            raise AtlasError("invalid_index")
        frames_by_track = {}
        visible_by_track = {}
        for track_name in ("back", "front"):
            track = tracks_raw[track_name]
            if not isinstance(track, dict):
                raise AtlasError("invalid_index")
            layer_visible = track.get("visible")
            frames_raw = track.get("frames")
            if (not isinstance(layer_visible, bool)
                    or not isinstance(frames_raw, (list, tuple))
                    or len(frames_raw) > frame_num):
                raise AtlasError("invalid_index")
            if track_name == "front":
                if not layer_visible or len(frames_raw) != frame_num:
                    raise AtlasError("invalid_index")
            else:
                if layer_visible:
                    if len(frames_raw) not in (1, frame_num):
                        raise AtlasError("invalid_index")
                elif frames_raw:
                    raise AtlasError("invalid_index")
            frames = []
            visible_crops = {}
            for expected_frame, entry in enumerate(frames_raw):
                if not isinstance(entry, dict):
                    raise AtlasError("invalid_index")
                frame_no = entry.get("frame")
                frame_visible = entry.get("visible")
                crop = entry.get("crop")
                if (type(frame_no) is not int or frame_no != expected_frame
                        or type(frame_visible) is not bool
                        or not isinstance(crop, (list, tuple)) or len(crop) != 4
                        or any(type(n) is not int for n in crop)):
                    raise AtlasError("invalid_index")
                left, top, right, bottom = crop
                if not (0 <= left < right <= source_size[0]
                        and 0 <= top < bottom <= source_size[1]):
                    raise AtlasError("invalid_index")
                if track_name == "front" and (
                        (right - left, bottom - top) != (size[0], size[1])):
                    raise AtlasError("invalid_index")
                crop_tuple = (left, top, right, bottom)
                frames.append({
                    "frame": frame_no, "visible": frame_visible,
                    "crop": list(crop_tuple),
                })
                if frame_visible:
                    if crop_tuple in visible_crops:
                        raise AtlasError("invalid_index")
                    visible_crops[crop_tuple] = frame_no
            if layer_visible and not visible_crops:
                raise AtlasError("invalid_index")
            frames_by_track[track_name] = frames
            visible_by_track[track_name] = visible_crops
        if not visible_by_track["front"]:
            raise AtlasError("invalid_index")
        if set(visible_by_track["back"]) & set(visible_by_track["front"]):
            raise AtlasError("invalid_index")
        templates[name] = {
            "size": (size[0], size[1]),
            "front_frames": frames_by_track["front"],
            "front_map": visible_by_track["front"],
            "back_map": visible_by_track["back"],
        }
    return {
        "key": upload_key,
        "aliases": aliases,
        "templates": templates,
    }


def _slot_for_box(box):
    matches = [slot for slot, expected in _SLOT_BOXES.items()
               if expected == box]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise AtlasError("ambiguous_spell_occupancy")
    raise AtlasError("outside_spell_layout")


def _quad_brightness(color_data: bytes, quad_no: int) -> bool:
    offset = quad_no * 6 * 4 * 4
    if len(color_data) < offset + 96:
        raise AtlasError("invalid_vertex_layout")
    values = struct.unpack_from("<24f", color_data, offset)
    first = values[0]
    if any(not (abs(value - first) <= 1e-6) for value in values):
        raise AtlasError("unsupported_color")
    if abs(first - 1.0) <= 1e-6:
        return True
    if abs(first - 0.1) <= 1e-6:
        return False
    raise AtlasError("unsupported_color")


def _recorded_uv(size, crop, raw) -> bool:
    """Validate recorded UV bytes against one exact ANM2 atlas crop.

    Exact ``_quad(size, crop)`` bytes always pass.  Finite float32 coordinates
    in [0, 1] may differ from their exact component by at most one ULP; this
    includes the measured 0x3ee00000 -> 0x3ee00001 deviation while rejecting
    non-finite values, out-of-range UVs, larger errors and distorted quads.
    """
    try:
        recorded_corners(size, crop, raw)
    except (TypeError, ValueError, struct.error, OverflowError):
        return False
    return True


def _check_texture(textures: dict, sampler: dict, key):
    texture_id = sampler.get("texture")
    if type(texture_id) is not int:
        raise AtlasError("invalid_sampler")
    texture = textures.get(texture_id)
    if texture is None:
        raise AtlasError("invalid_sampler")
    if tuple(texture[:7]) != (*key[:2], *_TEXTURE_FORMAT):
        raise AtlasError("unsupported_texture")
    pixels = texture[7]
    if not isinstance(pixels, bytes) or digest(pixels) != key[2]:
        raise AtlasError("texture_mismatch")


def _inspect_draw(draw, entry, pid, vertices, arrays, state, programs,
                  uniforms, textures, data):
    key = data["key"]
    sampler = single_sampler(entry)
    if (sampler.get("width"), sampler.get("height"),
            sampler.get("rgba_sha256")) != key:
        raise AtlasError("upload_mismatch")
    if state is None or tuple(state[2:6]) != HUD_VIEWPORT:
        raise AtlasError("unsupported_viewport")
    _check_texture(textures, sampler, key)
    slots = program_slots(programs, pid)
    if b"Color" not in slots:
        raise AtlasError("unsupported_program")
    if set(arrays) != set(slots.values()):
        raise AtlasError("invalid_vertex_layout")
    color = arrays.get(slots[b"Color"])
    if (not isinstance(color, tuple) or len(color) != 4
            or color[:3] != (4, _FLOAT, 0)
            or len(color[3]) != vertices * 16):
        raise AtlasError("invalid_vertex_layout")
    matrix = uniform_matrix(uniforms, pid, sampler)
    pos_data, uv_data, quads = vertex_layout(
        arrays, slots, vertices, MAX_TILES)
    size = key[:2]
    if quads < len(_EXPECTED_ORDER):
        raise AtlasError("incomplete_spell_draw")
    if quads > len(_EXPECTED_ORDER):
        raise AtlasError("excessive_spell_quads")

    templates = data["templates"]
    tiles = []
    for quad_no in range(quads):
        positions, crop, points = quad_geometry(
            pos_data, uv_data, quad_no, *size)
        if not _recorded_uv(size, crop, uv_data[quad_no * 48:quad_no * 48 + 48]):
            raise AtlasError("invalid_uv")
        box = projected_box(matrix, positions, points, crop)
        bright = _quad_brightness(color[3], quad_no)
        slot = _slot_for_box(box)
        if slot == 0:
            front_map = templates["Idle"]["front_map"]
            back_map = templates["Idle"]["back_map"]
            if crop in front_map:
                layer, frame = "front", front_map[crop]
            elif crop in back_map:
                layer, frame = "bracket", back_map[crop]
            else:
                raise AtlasError("unknown_crop")
        else:
            front_map = templates["IdleSmall"]["front_map"]
            if crop not in front_map:
                if (crop in templates["Idle"]["front_map"]
                        or crop in templates["Idle"]["back_map"]
                        or crop in templates["IdleSmall"]["back_map"]):
                    raise AtlasError("unsupported_spell_layout")
                raise AtlasError("unknown_crop")
            layer, frame = "front", front_map[crop]
        tiles.append({
            "draw": draw,
            "first": quad_no * 2,
            "slot": slot,
            "layer": layer,
            "frame": frame,
            "bright": bright,
            "box_px": list(box),
            "crop": list(crop),
        })

    actual = [(tile["slot"], tile["layer"]) for tile in tiles]
    if actual != list(_EXPECTED_ORDER):
        if len(set(actual)) != len(actual):
            raise AtlasError("ambiguous_spell_occupancy")
        if set(actual) != set(_EXPECTED_ORDER):
            raise AtlasError("missing_spell_slots")
        raise AtlasError("unsupported_spell_order")
    return tiles


def inspect_spells(index, trace: bytes, draws: list, uploads: dict) -> dict:
    """Verify the complete six-slot poop-spell HUD stack in one frame.

    One draw must contain the exact seven quads from FUN_00901210: Front
    IdleSmall quads for physical slots 5..1, then slot 0 Back bracket and Front
    Idle quads.  Template crops supply every frame number; recorded upload
    identity, texture bytes, projection, vertices, UV bytes, colors and the
    measured 480p boxes are all checked.

    Args:
        index: ``spell_index`` dictionary for the locked ui_poops template.
        trace: Recorded IVG1 draw stream for one presentation.
        draws: Draw inventory matching the trace, from ``draw_groups``.
        uploads: Exact upload dictionary from ``assets.upload_index``.

    Returns:
        ``{"status": "candidate", "reason": ..., "tiles": [...]}`` where each
        tile has ``draw``, ``first``, integer ``slot`` 0..5, ``layer``
        ``"front"``/``"bracket"``, template ``frame``, ``bright``, projected
        ``box_px`` and template ``crop``.  Unresolved results always have
        ``tiles == []`` and a descriptive ambiguity/mismatch reason.

    Raises:
        Nothing; malformed inputs and rejected geometry are returned as
        unresolved dictionaries.
    """
    try:
        if (type(trace) is not bytes or not isinstance(draws, list)
                or not isinstance(uploads, dict) or len(draws) > _MAX_DRAWS):
            raise AtlasError("invalid_input")
        data = _parse_index(index)
        key = data["key"]
        if len(data["aliases"]) != 1 or data["aliases"][0] != _SHEET:
            raise AtlasError("ambiguous_upload")
        aliases, error = upload_aliases(uploads, key)
        if error is not None:
            raise AtlasError(error)
        if len(aliases) != 1 or aliases[0] != _SHEET:
            raise AtlasError("ambiguous_upload" if len(aliases) > 1
                          else "upload_mismatch")

        programs = {}
        uniforms = {}
        textures = {}
        state = None
        spell_draws = 0
        tiles = []
        draw_number = 0
        alias_cache = {}
        for kind, args in records(trace):
            if kind == "texture":
                uid = args[0]
                if uid in textures:
                    raise AtlasError("ambiguous_texture")
                textures[uid] = args[1:]
            elif kind == "program":
                pid, shaders, attrs = args
                add_program(programs, pid, shaders, attrs)
            elif kind == "state":
                state = args
                uniforms = {}
            elif kind == "uniform":
                pid, uniform_type, name, value = args
                uniform_key = (pid, name)
                if uniform_key in uniforms:
                    raise AtlasError("duplicate_uniform")
                uniforms[uniform_key] = (uniform_type, value)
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
                        if sampler_key == key:
                            relevant = True
                            break
                        aliases2 = alias_cache.get(sampler_key)
                        if aliases2 is None:
                            aliases2, _ = upload_aliases(uploads, sampler_key)
                            alias_cache[sampler_key] = aliases2
                        if aliases2 and _SHEET in aliases2:
                            relevant = True
                            break
                if relevant:
                    spell_draws += 1
                    if spell_draws > 1:
                        raise AtlasError("ambiguous_spell_draw")
                    new_tiles = _inspect_draw(
                        draw_number, entry, pid, vertices, arrays, state,
                        programs, uniforms, textures, data)
                    if len(tiles) + len(new_tiles) > MAX_TILES:
                        raise AtlasError("excessive_quads")
                    tiles.extend(new_tiles)
                draw_number += 1
        if draw_number != len(draws):
            raise AtlasError("draw_inventory_mismatch")
        if not spell_draws:
            raise AtlasError("no_spell_draws")
        return {
            "status": "candidate",
            "reason": "spell_atlas_upload_layout_match",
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


def _choices(data: dict, slot: int, crop) -> dict:
    name = "Idle" if slot == 0 else "IdleSmall"
    template = data["templates"][name]
    width = crop[2] - crop[0]
    height = crop[3] - crop[1]
    return {
        f"spell-{frame['frame']}": list(frame["crop"])
        for frame in template["front_frames"]
        if frame["visible"]
        and (frame["crop"][2] - frame["crop"][0],
             frame["crop"][3] - frame["crop"][1]) == (width, height)
    }


def locked_index(index):
    if type(index) is not dict:
        raise ValueError("invalid spell index")
    try:
        if digest(canonical(index)) != _INDEX_SHA256:
            raise ValueError("invalid spell index")
        return _parse_index(index)
    except (AtlasError, TypeError, ValueError, KeyError, AttributeError,
            OverflowError):
        raise ValueError("invalid spell index") from None


def _draw_edits(number, entry, pid, vertices, arrays, state, programs,
                uniforms, textures, data, tiles):
    try:
        key = data["key"]
        sampler = single_sampler(entry)
        if (sampler.get("width"), sampler.get("height"),
                sampler.get("rgba_sha256")) != key:
            return None
        if state is None or tuple(state[2:6]) != HUD_VIEWPORT:
            return None
        _check_texture(textures, sampler, key)
        slots = program_slots(programs, pid)
        if b"Color" not in slots:
            return None
        if set(arrays) != set(slots.values()):
            return None
        matrix = uniform_matrix(uniforms, pid, sampler)
        pos_data, uv_data, quads = vertex_layout(
            arrays, slots, vertices, MAX_TILES)
    except (AtlasError, KeyError, TypeError, ValueError, struct.error):
        return None

    size = (key[0], key[1])
    produced = {}
    for tile in tiles:
        try:
            crop = tuple(tile["crop"])
            first = tile["first"]
            if first // 2 >= quads:
                return None
            quad_no = first // 2
            raw = uv_data[quad_no * 48:quad_no * 48 + 48]
            corners = recorded_corners(size, crop, raw)
            positions, parsed_crop, points = quad_geometry(
                pos_data, uv_data, quad_no, *size)
            if parsed_crop != crop:
                return None
            box = projected_box(matrix, positions, points, crop)
            if tuple(tile["box_px"]) != box:
                return None
            slot = tile["slot"]
            layer = tile["layer"]
            if layer == "bracket":
                if slot != 0 or crop not in data["templates"]["Idle"]["back_map"]:
                    return None
                continue
            if layer != "front":
                return None
            exact = raw == atlas_quad(size, crop)
            name = "Idle" if slot == 0 else "IdleSmall"
            if crop not in data["templates"][name]["front_map"]:
                return None
            choices = _choices(data, slot, crop)
            if not choices:
                return None
            address = (number, first)
            if address in produced:
                return None
            requests = {}
            for candidate, replacement in choices.items():
                request = {
                    "uv": [number, first, slots[b"TexCoord"]],
                    "size": [size[0], size[1]],
                    "original": list(crop),
                    "replacement": list(replacement),
                }
                if not exact:
                    request["uv_bits"] = corners.copy()
                uv_edit(request)
                requests[candidate] = request
            produced[address] = requests
        except (AtlasError, KeyError, TypeError, ValueError, struct.error):
            return None
    return produced


def spell_edits(trace: bytes, draws: list, index: dict,
                uploads: dict) -> dict:
    """Return isolated UV-only candidates for all spell Front frames.

    Every rendered Front tile (including blank template frames) is addressed;
    the fixed Back bracket is never offered as an editable Front.  Each
    candidate key is ``spell-<template frame>`` and maps to a request accepted
    by ``atlas_edits.uv_edit``, matching the ``pocket_edits`` interface.

    Args:
        trace: Recorded IVG1 draw stream for one presentation.
        draws: Exact draw inventory matching the trace, from ``draw_groups``.
        index: Locked ``spell_index`` dictionary whose canonical digest
            matches ``_INDEX_SHA256``.
        uploads: Exact upload dictionary from ``assets.upload_index``.

    Returns:
        A deterministic mapping from ``(draw, first)`` triangle-pair addresses
        to candidate mappings ``spell-<frame> -> uv request``.  Returns ``{}``
        for malformed inputs, a non-candidate inspection, a non-locked index,
        or an incomplete or distorted stack. For a bounded one-ULP deviation,
        carry the original corner bits through to the exact renderer check.
    """
    if (type(trace) is not bytes or not isinstance(draws, list)
            or len(draws) > _MAX_DRAWS or not isinstance(uploads, dict)):
        return {}
    try:
        data = locked_index(index)
        inspected = inspect_spells(index, trace, draws, uploads)
    except (TypeError, ValueError, KeyError, AttributeError, OverflowError):
        return {}
    if (not isinstance(inspected, dict)
            or inspected.get("status") != "candidate"
            or not isinstance(inspected.get("tiles"), list)
            or not inspected["tiles"]):
        return {}

    by_draw = {}
    seen = set()
    front_count = 0
    try:
        for tile in inspected["tiles"]:
            if not isinstance(tile, dict):
                return {}
            draw = tile.get("draw")
            first = tile.get("first")
            slot = tile.get("slot")
            layer = tile.get("layer")
            crop = tile.get("crop")
            box = tile.get("box_px")
            if (type(draw) is not int or not 0 <= draw < len(draws)
                    or type(first) is not int or not 0 <= first < 65536
                    or first % 2 or type(slot) is not int
                    or not 0 <= slot <= 5
                    or layer not in ("front", "bracket")
                    or not isinstance(crop, (list, tuple)) or len(crop) != 4
                    or any(type(n) is not int for n in crop)
                    or not isinstance(box, (list, tuple)) or len(box) != 4
                    or any(type(n) is not int for n in box)):
                return {}
            if (draw, first) in seen:
                return {}
            seen.add((draw, first))
            if layer == "front":
                front_count += 1
            by_draw.setdefault(draw, []).append(tile)
    except (KeyError, TypeError, ValueError, AttributeError):
        return {}
    if front_count != 6:
        return {}

    programs, textures, uniforms = {}, {}, {}
    state = None
    result = {}
    draw_number = 0
    try:
        for kind, args in records(trace):
            if kind == "texture":
                uid = args[0]
                if uid in textures:
                    return {}
                textures[uid] = args[1:]
            elif kind == "program":
                pid, shaders, attrs = args
                add_program(programs, pid, shaders, attrs)
            elif kind == "state":
                state = args
                uniforms = {}
            elif kind == "uniform":
                pid, uniform_type, name, value = args
                uniform_key = (pid, name)
                if uniform_key in uniforms:
                    return {}
                uniforms[uniform_key] = (uniform_type, value)
            elif kind == "draw":
                if draw_number >= len(draws):
                    return {}
                if draw_number in by_draw:
                    pid, vertices, arrays = args
                    edits = _draw_edits(
                        draw_number, draws[draw_number], pid, vertices, arrays,
                        state, programs, uniforms, textures, data,
                        by_draw[draw_number])
                    if edits is None:
                        return {}
                    result.update(edits)
                draw_number += 1
        if draw_number != len(draws) or len(result) != front_count:
            return {}
        return result
    except (AtlasError, ValueError, TypeError, KeyError, IndexError,
            AttributeError, struct.error, OverflowError):
        return {}
