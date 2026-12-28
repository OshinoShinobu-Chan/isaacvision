"""Compare static ANM2 layer crops with recorded uploads and UV quads."""

from __future__ import annotations

import struct
from collections import Counter, OrderedDict
from pathlib import Path
from xml.etree import ElementTree as ET

from ..capture.graphics import records
from ..io import digest, read
from ..replay.validation import require_type
from ..room import doors
from .assets import RESOURCE_TREES, asset_name, supplements

_CACHE_LIMIT = 256
_MAX_LAYERS = 128
_MAX_ANIMATION_NAME = 256
_MAX_GROUPS = 8192
_MAX_GROUP_QUADS = 256
_MAX_ALIASES = 256
_MAX_XML = 16 << 20


class _Reject(ValueError):
    """Internal control flow carrying one stable unresolved reason."""


def _sheet_path(animation, relative):
    parts = animation.split("/")[:-1]
    if not isinstance(relative, str):
        raise _Reject("invalid_sheet")
    for part in relative.lower().replace("\\", "/").split("/"):
        if part == ".." and len(parts) > 1:
            parts.pop()
        elif part not in ("", "."):
            parts.append(part)
    try:
        return asset_name("/".join(parts), ".png")
    except ValueError:
        raise _Reject("invalid_sheet")


def _crop(frame):
    try:
        x, y, width, height = (
            int(frame.attrib[key]) for key in ("XCrop", "YCrop", "Width", "Height")
        )
    except (KeyError, TypeError, ValueError):
        raise _Reject("invalid_crop")
    if not (0 <= x < x + width <= 4096 and 0 <= y < y + height <= 4096):
        raise _Reject("invalid_crop")
    return (x, y, x + width, y + height)


def _static_layers(root, sprite, animation, frame):
    if root.tag != "AnimatedActor":
        raise _Reject("invalid_source")
    phases = [
        node for node in root.findall("./Animations/Animation")
        if node.get("Name") == animation
    ]
    if not phases:
        raise _Reject("missing_animation")
    if len(phases) != 1:
        raise _Reject("duplicate_animation")
    phase = phases[0]
    try:
        frame_num = int(phase.attrib["FrameNum"])
    except (KeyError, TypeError, ValueError):
        raise _Reject("invalid_animation")
    if frame_num <= 0:
        raise _Reject("empty_animation")
    if frame_num > 4096:
        raise _Reject("invalid_animation")
    if frame >= frame_num:
        raise _Reject("frame_out_of_range")

    roots = phase.findall("RootAnimation")
    if not roots:
        raise _Reject("missing_root")
    if len(roots) != 1:
        raise _Reject("ambiguous_root")
    try:
        root_frame = doors.at_frame(roots[0], frame)
    except (KeyError, TypeError, ValueError):
        raise _Reject("invalid_track")
    if root_frame is None:
        raise _Reject("missing_root")
    # FUN_00409b40:1970,2965 expands transforms on both tracks. The
    # layer expansion (0040ff10:145–195) copies all four crop fields from
    # the current key, even while position, scale and color interpolate.
    if root_frame.get("Interpolated", "false") not in ("true", "false"):
        raise _Reject("invalid_interpolation")

    sheets = {}
    for node in root.findall("./Content/Spritesheets/Spritesheet"):
        key = node.attrib.get("Id")
        if not key:
            raise _Reject("invalid_id")
        if key in sheets:
            raise _Reject("duplicate_id")
        sheets[key] = _sheet_path(sprite, node.attrib.get("Path"))
    layers = {}
    for node in root.findall("./Content/Layers/Layer"):
        key = node.attrib.get("Id")
        if not key:
            raise _Reject("invalid_id")
        if key in layers:
            raise _Reject("duplicate_id")
        sheet = node.attrib.get("SpritesheetId")
        if sheet not in sheets:
            raise _Reject("unknown_sheet")
        layers[key] = sheet

    result = Counter()
    seen = set()
    for track in phase.findall("./LayerAnimations/LayerAnimation"):
        key = track.attrib.get("LayerId")
        if key not in layers or key in seen:
            raise _Reject("ambiguous_track")
        seen.add(key)
        try:
            current = doors.at_frame(track, frame)
        except (KeyError, TypeError, ValueError):
            raise _Reject("invalid_track")
        if current is None:
            continue
        if current.get("Interpolated", "false") not in ("true", "false"):
            raise _Reject("invalid_interpolation")
        crop = _crop(current)
        result[(sheets[layers[key]], crop)] += 1
    if not result:
        raise _Reject("no_visible_layers")
    if result.total() > _MAX_LAYERS:
        raise _Reject("excessive_layers")
    return result


def _public(result):
    status, reason, layers = result
    return {
        "status": status,
        "reason": reason,
        "layers": [{"sheet": sheet, "crop": list(crop)} for sheet, crop in layers],
    }


def layer_index(game: Path, visual: dict):
    """Build a bounded on-demand lookup for static visible ANM2 layers.

    Args:
        game: Local game directory containing the installed resource trees.
        visual: ``assets.visual_inventory`` dictionary with an ``animations``
            map whose entries contain the verified source ``sha256``.

    Returns:
        Callable ``(sprite, animation, animation_frame) -> dict`` returning
        ``status``, non-empty ``reason`` and normalized static layer
        candidates as ``{"sheet": path, "crop": [left, top, right, bottom]}``.
        Only keyframes with valid crops are candidates. Interpolation of
        position and scale is outside this UV comparison. Unresolved
        results have an empty ``layers`` list.

    Notes:
        Source files are read only when a normalized triple misses the bounded
        cache, and their bytes must match the visual inventory hash before
        XML parsing. Invalid paths, duplicate IDs and ambiguous tracks are
        rejected before any comparison with the actual uploads.
    """
    game = require_type(game, Path, "invalid game directory")
    visual = require_type(visual, dict, "incomplete visual inventory")
    require_type(visual.get("animations"), dict, "incomplete visual inventory")
    animations = {}
    duplicates = set()
    for raw_name, spec in sorted(visual["animations"].items(),
                                 key=lambda item: str(item[0])):
        if not isinstance(raw_name, str):
            continue
        try:
            name = asset_name(raw_name, ".anm2")
        except ValueError:
            continue
        if name in animations or name in duplicates:
            duplicates.add(name)
            continue
        animations[name] = spec.get("sha256") if isinstance(spec, dict) else None

    cache = OrderedDict()
    extra = None

    def source_path(name):
        nonlocal extra
        for tree in reversed(RESOURCE_TREES):
            path = game / tree / name
            try:
                if path.is_file():
                    return path
            except OSError:
                pass
        if extra is None:
            try:
                extra = supplements(game)
            except (OSError, ValueError, ET.ParseError):
                extra = {}
        for tree in reversed(RESOURCE_TREES):
            path = extra.get(f"{tree}/{name}")
            if path is not None:
                return path
        return None

    def resolve(name, animation, frame):
        if name in duplicates:
            return ("unresolved", "duplicate_sprite", ())
        if name not in animations:
            return ("unresolved", "missing_sprite", ())
        sha = animations[name]
        if not isinstance(sha, str) or len(sha) != 64:
            return ("unresolved", "invalid_visual", ())
        path = source_path(name)
        if path is None:
            return ("unresolved", "missing_sprite", ())
        try:
            raw = read(path, _MAX_XML)
        except (OSError, ValueError):
            return ("unresolved", "invalid_source", ())
        if digest(raw) != sha:
            return ("unresolved", "source_mismatch", ())
        if b"<!DOCTYPE" in raw or b"<!ENTITY" in raw:
            return ("unresolved", "invalid_source", ())
        try:
            root = ET.fromstring(raw)
        except ET.ParseError:
            return ("unresolved", "invalid_source", ())
        try:
            counts = _static_layers(root, name, animation, frame)
        except _Reject as exc:
            return ("unresolved", exc.args[0], ())
        except (KeyError, TypeError, ValueError):
            return ("unresolved", "invalid_source", ())
        layers = []
        for (sheet, crop), count in sorted(counts.items()):
            layers.extend([(sheet, crop)] * count)
        return ("candidate", "static_layer_candidates", tuple(layers))

    def lookup(sprite, animation, animation_frame):
        """Look up normalized static layers for one observed animation frame."""
        try:
            name = asset_name(sprite, ".anm2")
        except ValueError:
            return _public(("unresolved", "invalid_path", ()))
        if not isinstance(animation, str) or not animation.strip():
            return _public(("unresolved", "empty_animation", ()))
        if len(animation) > _MAX_ANIMATION_NAME:
            return _public(("unresolved", "invalid_animation", ()))
        if type(animation_frame) is not int:
            return _public(("unresolved", "invalid_frame", ()))
        if animation_frame < 0:
            return _public(("unresolved", "negative_frame", ()))
        key = (name, animation, animation_frame)
        result = cache.get(key)
        if result is not None:
            cache.move_to_end(key)
            return _public(result)
        result = resolve(name, animation, animation_frame)
        cache[key] = result
        while len(cache) > _CACHE_LIMIT:
            cache.popitem(last=False)
        return _public(result)

    return lookup


def _trace_geometry(trace, draws):
    programs = {}
    info = []
    state_target = None
    state_seen = False
    for kind, args in records(trace):
        if kind == "program":
            pid, _shaders, attrs = args
            if pid in programs:
                raise _Reject("ambiguous_program")
            slots = {}
            for slot, name in attrs:
                if name in slots:
                    raise _Reject("ambiguous_program")
                slots[name] = slot
            programs[pid] = (slots.get(b"Position"), slots.get(b"TexCoord"))
        elif kind == "state":
            state_target = args[0]
            state_seen = True
        elif kind == "draw":
            pid, vertices, arrays = args
            index = len(info)
            if index >= len(draws) or not isinstance(draws[index], dict):
                raise _Reject("draw_inventory_mismatch")
            entry = draws[index]
            if state_seen:
                target = state_target
                if "target" in entry and entry["target"] != target:
                    raise _Reject("draw_inventory_mismatch")
            else:
                target = entry.get("target")
            if type(target) is not int:
                raise _Reject("draw_inventory_mismatch")
            if (("id" in entry and entry["id"] != f"draw-{index}")
                    or ("program" in entry and entry["program"] != pid)
                    or ("triangles" in entry and entry["triangles"] != vertices // 3)):
                raise _Reject("draw_inventory_mismatch")
            pos = uv = None
            error = None
            if pid not in programs:
                error = "invalid_draw"
            else:
                pos_slot, uv_slot = programs[pid]
                pos_attr = arrays.get(pos_slot)
                uv_attr = arrays.get(uv_slot)
                if (pos_attr is None or uv_attr is None
                        or pos_attr[:3] != (3, 0x1406, 0)
                        or uv_attr[:3] != (2, 0x1406, 0)
                        or len(pos_attr[3]) != vertices * 12
                        or len(uv_attr[3]) != vertices * 8):
                    error = "invalid_vertex_layout"
                else:
                    pos, uv = pos_attr[3], uv_attr[3]
            info.append({"triangles": vertices // 3, "target": target,
                         "pos": pos, "uv": uv, "error": error})
    if len(info) != len(draws):
        raise _Reject("draw_inventory_mismatch")
    return info


def _observations(obs):
    index = {}
    for section in ("entities", "grid"):
        items = obs.get(section)
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            source = item.get("source")
            if type(source) is int:
                index.setdefault(source, []).append(item)
    return index


def _upload_aliases(draws, index, uploads, cache):
    if cache[index] is not None:
        return cache[index]
    entry = draws[index]
    samplers = entry.get("samplers")
    sampler = samplers.get("0") if isinstance(samplers, dict) else None
    result = (None, None, None, "invalid_sampler")
    if isinstance(sampler, dict):
        width, height = sampler.get("width"), sampler.get("height")
        sha = sampler.get("rgba_sha256")
        if (type(width) is int and type(height) is int
                and 0 < width <= 4096 and 0 < height <= 4096
                and isinstance(sha, str) and len(sha) == 64):
            raw = uploads.get((width, height, sha))
            if isinstance(raw, (list, tuple)) and 0 < len(raw) <= _MAX_ALIASES:
                aliases = []
                for name in raw:
                    try:
                        aliases.append(asset_name(name, ".png"))
                    except ValueError:
                        result = (None, None, None, "invalid_upload_alias")
                        break
                else:
                    aliases = tuple(sorted(set(aliases)))
                    if aliases:
                        result = (width, height, aliases, None)
                    else:
                        result = (None, None, None, "unknown_upload")
            else:
                result = (None, None, None, "unknown_upload")
    cache[index] = result
    return result


def _group_quads(group, draw_info, draws, uploads, upload_cache):
    ranges = group.get("ranges")
    if not isinstance(ranges, list) or not ranges:
        raise _Reject("invalid_range")
    parsed = []
    total = 0
    for entry in ranges:
        if not isinstance(entry, dict):
            raise _Reject("invalid_range")
        draw, first, count = entry.get("draw"), entry.get("first"), entry.get("count")
        if (type(draw) is not int or type(first) is not int or type(count) is not int
                or not 0 <= draw < len(draw_info) or first < 0 or count <= 0
                or first + count > draw_info[draw]["triangles"]):
            raise _Reject("invalid_range")
        if count % 2:
            raise _Reject("invalid_range")
        total += count // 2
        if total > _MAX_GROUP_QUADS:
            raise _Reject("excessive_quads")
        parsed.append((draw, first, count))

    grouped = {}
    for draw, first, count in parsed:
        info = draw_info[draw]
        if info["error"] is not None:
            raise _Reject(info["error"])
        width, height, aliases, error = _upload_aliases(
            draws, draw, uploads, upload_cache)
        if error is not None:
            raise _Reject(error)
        for offset in range(0, count, 2):
            start = (first + offset) * 3
            pos = info["pos"][start * 12:(start + 6) * 12]
            uv = info["uv"][start * 8:(start + 6) * 8]
            if len(pos) != 72 or len(uv) != 48:
                raise _Reject("invalid_vertex_layout")
            positions = list(struct.iter_unpack("<3f", pos))
            texels = list(struct.iter_unpack("<2f", uv))
            quad = doors.project_quad(positions, texels, width, height)
            if quad is None:
                raise _Reject("invalid_quad")
            grouped.setdefault(info["target"], []).append((aliases, quad[0]))
    return grouped


def _match_target(actual, expected):
    total = expected.total()
    if len(actual) != total:
        return "unmatched_layer" if len(actual) < total else "unmatched_quad"
    matched = Counter()
    for aliases, crop in actual:
        matches = [
            key for key, count in expected.items()
            if count and key[1] == crop and key[0] in aliases
        ]
        if not matches:
            if any(key[1] == crop for key in expected):
                return "texture_substitution"
            return "unmatched_quad"
        if len(matches) != 1:
            return "ambiguous_match"
        matched[matches[0]] += 1
    if matched != expected:
        return "layer_multiset_mismatch"
    return None


def _lookup_layers(lookup, item):
    try:
        result = lookup(item.get("sprite"), item.get("animation"),
                        item.get("animation_frame"))
    except (OSError, TypeError, ValueError, KeyError):
        raise _Reject("lookup_error")
    if not isinstance(result, dict) or result.get("status") not in ("candidate", "unresolved"):
        raise _Reject("invalid_lookup")
    reason = result.get("reason")
    if not isinstance(reason, str) or not reason:
        raise _Reject("invalid_lookup")
    if result["status"] == "unresolved":
        raise _Reject(reason)
    raw_layers = result.get("layers")
    if (not isinstance(raw_layers, (list, tuple))
            or not 0 < len(raw_layers) <= _MAX_LAYERS):
        raise _Reject("invalid_lookup")
    counts = Counter()
    for entry in raw_layers:
        if not isinstance(entry, dict):
            raise _Reject("invalid_lookup")
        try:
            sheet = asset_name(entry.get("sheet"), ".png")
        except ValueError:
            raise _Reject("invalid_lookup")
        crop = entry.get("crop")
        if (not isinstance(crop, (list, tuple)) or len(crop) != 4
                or any(type(value) is not int for value in crop)):
            raise _Reject("invalid_lookup")
        left, top, right, bottom = crop
        if not (0 <= left < right <= 4096 and 0 <= top < bottom <= 4096):
            raise _Reject("invalid_lookup")
        counts[(sheet, (left, top, right, bottom))] += 1
    return counts


def _inspect_group(group, lookup, draw_info, draws, uploads, obs_index,
                   upload_cache):
    source = group.get("source")
    if type(source) is not int:
        raise _Reject("invalid_source")
    items = obs_index.get(source)
    if not items:
        raise _Reject("missing_observation")
    if len(items) != 1:
        raise _Reject("ambiguous_observation")
    item = items[0]
    if "visible" in item and item["visible"] is not True:
        raise _Reject("observation_invisible")
    expected = _lookup_layers(lookup, item)
    # FUN_004051e0 draws both tracks, e.g. FUN_00721d00 sets WalkDown
    # and HeadDown on the same actor. FUN_007fa400 / 00405d10 return
    # "" / -1 for a missing track. A named track at -1 is not empty.
    if "overlay_animation" in item or "overlay_frame" in item:
        name, frame = item.get("overlay_animation"), item.get("overlay_frame")
        if (type(name) is not str or type(frame) is not int
                or (not name and frame != -1) or (name and frame < 0)):
            raise _Reject("invalid_overlay")
        if name:
            expected.update(_lookup_layers(lookup, {"sprite": item.get("sprite"),
                                                     "animation": name, "animation_frame": frame}))
            if expected.total() > _MAX_LAYERS:
                raise _Reject("excessive_layers")
    grouped = _group_quads(group, draw_info, draws, uploads, upload_cache)
    for _target, actual in sorted(grouped.items(), key=lambda pair: repr(pair[0])):
        failure = _match_target(actual, expected)
        if failure is not None:
            raise _Reject(failure)
    return {"status": "candidate", "reason": "static_layer_crop_upload_match"}


def inspect_layers(lookup, trace: bytes, draws: list, draw_groups: list,
                   obs: dict, uploads: dict) -> dict[str, dict]:
    """Inspect sourced draw groups by static layer crops and upload aliases.

    Args:
        lookup: Callable returned by :func:`layer_index`.
        trace: Recorded IVG1 stream for the observed frame.
        draws: Draw inventory matching the trace draw order and targets.
        draw_groups: Recorded source groups, each with ``id``, ``source`` and
            triangle ``ranges`` in draw order.
        obs: Frame-local observation containing ``entities`` and/or ``grid``
            entries with current sprite, animation and animation frame. Newer
            captures also include overlay_animation and its own overlay_frame.
        uploads: Exact RGBA upload alias index from ``assets.upload_index``.

    Returns:
        Mapping from each sourced group ID to ``{"status": ..., "reason": ...}``.
        Groups without a source, and unresolved groups, are never promoted to a
        candidate; complete static matches only report ``status="candidate"``.

    Notes:
        Only static visible layers, UV-derived crops and upload aliases are
        compared. Transform, shader and gameplay semantics are outside this
        check, and no negative examples or training labels are produced.
    """
    if not isinstance(draw_groups, list):
        return {}
    sourced = []
    counts = Counter()
    for group in draw_groups:
        if not isinstance(group, dict):
            continue
        group_id = group.get("id")
        if not isinstance(group_id, str) or not group_id:
            continue
        if group.get("source") is None:
            continue
        sourced.append((group_id, group))
        counts[group_id] += 1
    if not sourced:
        return {}
    if len(sourced) > _MAX_GROUPS:
        return {group_id: {"status": "unresolved", "reason": "excessive_groups"}
                for group_id, _ in sourced}
    duplicate_ids = {key for key, count in counts.items() if count > 1}

    def fail_all(reason):
        return {group_id: {"status": "unresolved", "reason": reason}
                for group_id, _ in sourced}

    if (not callable(lookup) or type(trace) is not bytes
            or not isinstance(draws, list) or not isinstance(obs, dict)
            or not isinstance(uploads, dict)):
        return fail_all("invalid_input")
    if "bind_token" in obs:
        token = obs.get("bind_token")
        if not isinstance(token, str) or len(token) != 64 or len(trace) < 68:
            return fail_all("bind_mismatch")
        try:
            expected_token = token.encode("ascii")
        except UnicodeEncodeError:
            return fail_all("bind_mismatch")
        if trace[4:68] != expected_token:
            return fail_all("bind_mismatch")
    try:
        draw_info = _trace_geometry(trace, draws)
    except _Reject as exc:
        return fail_all(exc.args[0])
    except (KeyError, TypeError, ValueError, struct.error):
        return fail_all("invalid_trace")

    obs_index = _observations(obs)
    upload_cache = [None] * len(draws)
    results = {}
    for group_id, group in sourced:
        if group_id in duplicate_ids:
            results[group_id] = {"status": "unresolved", "reason": "duplicate_group_id"}
            continue
        try:
            results[group_id] = _inspect_group(
                group, lookup, draw_info, draws, uploads, obs_index, upload_cache)
        except _Reject as exc:
            results[group_id] = {"status": "unresolved", "reason": exc.args[0]}
        except (IndexError, KeyError, TypeError, ValueError):
            results[group_id] = {"status": "unresolved", "reason": "invalid_input"}
    return results
