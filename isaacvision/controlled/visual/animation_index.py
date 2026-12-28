"""Inspect static animation, frame and upload-alias evidence for one entry.

The module only compares already extracted visual inventory metadata with
observation entries and material-report upload paths.  It never promotes an
internal identifier, a shared upload or a texture intersection into proof of
what an individual draw layer rendered.
"""

from __future__ import annotations

from collections import defaultdict

from ..replay.validation import require_type

_MAX_ANIMATIONS = 8192
_MAX_TEXTURES = 32768
_MAX_ACTORS = 16384
_MAX_TEXTURES_PER_ANIMATION = 256
_MAX_PHASES_PER_ANIMATION = 512
_MAX_PATHS = 4096

_CANDIDATE_REASON = "sprite_animation_upload_overlap"


def _normalize(value: object, suffix: str) -> str:
    """Normalize one asset path with the same conservative rules as assets."""
    value = require_type(value, str, "asset path is not a string")
    name = value.replace("\\", "/").lower()
    if (not name.endswith(suffix) or len(name) > 255 or ":" in name or "\0" in name
            or any(part in ("", ".", "..") for part in name.split("/"))):
        raise ValueError("invalid asset path")
    return name


def _upload_key(name: str, meta: object) -> tuple:
    if isinstance(meta, dict):
        size = meta.get("upload_size")
        sha = meta.get("upload_sha256")
        if (isinstance(size, (list, tuple)) and len(size) == 2
                and all(type(n) is int and not isinstance(n, bool) and n > 0 for n in size)
                and isinstance(sha, str) and len(sha) == 64):
            return ("upload", tuple(size), sha)
    # Keep malformed legacy metadata deterministic and path-local so it can
    # never create an inferred upload alias relationship.
    return ("path", name)


def animation_index(visual: dict) -> dict:
    """Build a reusable static lookup from ``assets.visual_inventory`` data.

    Args:
        visual: Visual inventory dictionary exposing ``animations``,
            ``phases`` inside each animation entry, ``textures`` and
            ``actors``.  No game files or mutation of the input are used.

    Returns:
        A deterministic dictionary containing normalized animation records,
        their static textures and phase frame counts, duplicate normalized
        sprite names, actor identifier triples by normalized sprite, texture
        upload keys, and per-upload static path usage by animation.

    Notes:
        Invalid or duplicate asset paths are not interpreted as aliases.
        Bounds reject unexpectedly large inventories before indexing.
    """
    visual = require_type(visual, dict, "visual inventory is not a dictionary")
    raw_animations = visual.get("animations")
    raw_textures = visual.get("textures")
    raw_actors = visual.get("actors")
    raw_animations = require_type(raw_animations, dict, "incomplete visual inventory")
    raw_textures = require_type(raw_textures, dict, "incomplete visual inventory")
    raw_actors = require_type(raw_actors, list, "incomplete visual inventory")
    if (len(raw_animations) > _MAX_ANIMATIONS or len(raw_textures) > _MAX_TEXTURES
            or len(raw_actors) > _MAX_ACTORS):
        raise ValueError("excessive visual inventory")

    texture_uploads = {}
    for raw_name, meta in sorted(raw_textures.items(), key=lambda item: str(item[0])):
        try:
            name = _normalize(raw_name, ".png")
        except ValueError:
            continue
        texture_uploads.setdefault(name, _upload_key(name, meta))

    animations = {}
    duplicates = set()
    for raw_name, info in sorted(raw_animations.items(), key=lambda item: str(item[0])):
        try:
            name = _normalize(raw_name, ".anm2")
        except ValueError:
            continue
        if name in animations or name in duplicates:
            duplicates.add(name)
            continue
        if not isinstance(info, dict):
            continue
        raw_textures_for_anim = info.get("textures")
        if not isinstance(raw_textures_for_anim, (list, tuple)):
            raw_textures_for_anim = ()
        if len(raw_textures_for_anim) > _MAX_TEXTURES_PER_ANIMATION:
            raise ValueError("excessive animation textures")
        textures, missing, invalid_path = set(), set(), False
        for raw_texture in raw_textures_for_anim:
            try:
                texture = _normalize(raw_texture, ".png")
            except ValueError:
                invalid_path = True
                continue
            if texture in texture_uploads:
                textures.add(texture)
            else:
                missing.add(texture)
        raw_phases = info.get("phases")
        if not isinstance(raw_phases, (list, tuple)):
            raw_phases = ()
        if len(raw_phases) > _MAX_PHASES_PER_ANIMATION:
            raise ValueError("excessive animation phases")
        phases = {}
        for phase in raw_phases:
            if not isinstance(phase, (list, tuple)) or len(phase) != 2:
                continue
            phase_name, frame_num = phase
            if not isinstance(phase_name, str) or not phase_name.strip():
                continue
            phases.setdefault(phase_name, []).append(frame_num)
        animations[name] = {
            "textures": tuple(sorted(textures)),
            "missing_textures": tuple(sorted(missing)),
            "invalid_texture_path": invalid_path,
            "phases": {key: tuple(values) for key, values in sorted(phases.items())},
        }

    actors = defaultdict(set)
    for item in raw_actors:
        if not isinstance(item, dict):
            continue
        try:
            animation = _normalize(item.get("animation"), ".anm2")
        except ValueError:
            continue
        ident = item.get("id")
        if (isinstance(ident, (list, tuple)) and len(ident) == 3
                and all(type(n) is int and not isinstance(n, bool) for n in ident)):
            actors[animation].add(tuple(ident))

    usage = defaultdict(lambda: defaultdict(set))
    for animation, record in animations.items():
        for texture in record["textures"]:
            key = texture_uploads.get(texture)
            if key is not None:
                usage[key][animation].add(texture)
    upload_usage = {
        key: {animation: tuple(sorted(paths)) for animation, paths in sorted(by_anim.items())}
        for key, by_anim in sorted(usage.items(), key=lambda item: repr(item[0]))
    }
    return {
        "format": "iv-animation-index/1",
        "animations": animations,
        "duplicates": tuple(sorted(duplicates)),
        "actors": {key: tuple(sorted(values)) for key, values in sorted(actors.items())},
        "texture_uploads": texture_uploads,
        "upload_usage": upload_usage,
    }


def _result(status: str, reason: str, sprite: str | None, matched: list[str],
            actors: list[list[int]], alternatives: int) -> dict:
    return {
        "status": status,
        "reason": reason,
        "sprite": sprite,
        "matched_sheets": matched,
        "actor_candidates": actors,
        "alternative_count": alternatives,
    }


def _actor_list(index: dict, sprite: str | None) -> list[list[int]]:
    if sprite is None or not isinstance(index.get("actors"), dict):
        return []
    return [list(ident) for ident in index["actors"].get(sprite, ())]


def inspect_animation(index: dict, entry: dict, paths: set[str]) -> dict:
    """Compare one observed animation entry with one group's upload aliases.

    Args:
        index: Dictionary returned by :func:`animation_index`.
        entry: Candidate observation entity or grid entry containing ``sprite``,
            ``animation`` and ``animation_frame``.
        paths: Static upload-alias path names from the material report for the
            draw group attributed to this entry.

    Returns:
        Dictionary with ``status`` (``"candidate"`` or ``"unresolved"``),
        ``reason``, normalized ``sprite``, sorted ``matched_sheets``,
        ``actor_candidates`` identifier triples from the index and
        ``alternative_count``, the number of static alias references belonging
        to the matched uploads in *other* animations.

    Notes:
        A candidate only records that the normalized sprite, unique animation
        name/frame range, and at least one static texture overlap are valid.
        It does not prove current-frame layer ownership, replacement handling,
        or gameplay meaning from numeric identifiers.
    """
    if (not isinstance(index, dict) or index.get("format") != "iv-animation-index/1"
            or not isinstance(index.get("animations"), dict)
            or not isinstance(index.get("texture_uploads"), dict)
            or not isinstance(index.get("upload_usage"), dict)
            or not isinstance(index.get("duplicates"), (tuple, list, set))):
        return _result("unresolved", "invalid_index", None, [], [], 0)
    if not isinstance(entry, dict):
        return _result("unresolved", "invalid_input", None, [], [], 0)
    if not isinstance(paths, (set, frozenset)) or not all(isinstance(p, str) for p in paths):
        return _result("unresolved", "invalid_input", None, [], [], 0)
    if len(paths) > _MAX_PATHS:
        return _result("unresolved", "input_limit", None, [], [], 0)

    try:
        sprite = _normalize(entry.get("sprite"), ".anm2")
    except ValueError:
        return _result("unresolved", "invalid_path", None, [], [], 0)
    actors = _actor_list(index, sprite)

    animation = entry.get("animation")
    if not isinstance(animation, str) or not animation.strip():
        return _result("unresolved", "empty_animation", sprite, [], actors, 0)

    normalized_paths = set()
    for path in paths:
        try:
            normalized_paths.add(_normalize(path, ".png"))
        except ValueError:
            return _result("unresolved", "invalid_path", sprite, [], actors, 0)

    if sprite in index["duplicates"]:
        return _result("unresolved", "duplicate_sprite", sprite, [], actors, 0)
    record = index["animations"].get(sprite)
    if record is None:
        return _result("unresolved", "missing_sprite", sprite, [], actors, 0)
    textures = tuple(record.get("textures", ()))
    matched = sorted(set(textures).intersection(normalized_paths))
    alternatives = 0
    matched_uploads = {
        index["texture_uploads"][texture] for texture in matched
        if texture in index["texture_uploads"]
    }
    pairs = set()
    for key in matched_uploads:
        for other, aliases in index["upload_usage"].get(key, {}).items():
            if other == sprite:
                continue
            for alias in aliases:
                pairs.add((other, alias))
    alternatives = len(pairs)

    if record.get("invalid_texture_path"):
        return _result("unresolved", "invalid_path", sprite, matched, actors, alternatives)
    if record.get("missing_textures"):
        return _result("unresolved", "missing_texture", sprite, matched, actors, alternatives)
    if not textures:
        return _result("unresolved", "empty_animation", sprite, matched, actors, alternatives)
    phases = record.get("phases")
    if not isinstance(phases, dict) or not phases:
        return _result("unresolved", "empty_animation", sprite, matched, actors, alternatives)
    frame_nums = phases.get(animation)
    if frame_nums is None:
        return _result("unresolved", "missing_animation", sprite, matched, actors, alternatives)
    if len(frame_nums) != 1:
        return _result("unresolved", "duplicate_animation", sprite, matched, actors, alternatives)
    frame_num = frame_nums[0]
    if type(frame_num) is not int or isinstance(frame_num, bool):
        return _result("unresolved", "invalid_frame", sprite, matched, actors, alternatives)
    if frame_num <= 0:
        return _result("unresolved", "empty_animation", sprite, matched, actors, alternatives)

    frame = entry.get("animation_frame")
    if type(frame) is not int or isinstance(frame, bool):
        return _result("unresolved", "invalid_frame", sprite, matched, actors, alternatives)
    if frame < 0:
        return _result("unresolved", "negative_frame", sprite, matched, actors, alternatives)
    if frame >= frame_num:
        return _result("unresolved", "frame_out_of_range", sprite, matched, actors, alternatives)
    if not matched:
        return _result("unresolved", "no_intersection", sprite, matched, actors, alternatives)
    return _result("candidate", _CANDIDATE_REASON, sprite, matched, actors, alternatives)
