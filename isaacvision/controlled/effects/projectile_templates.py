"""Validate measured type-9.0.0 RegularTear6 projectile draw templates.

This module recognizes only the bounded projectile layer measured in the
sealed ``probe-10``, ``window-17``, ``probe-16`` and ``pilot-check-20``
frames: the basic stationary character entity plus optional ordinary
projectile entities ``9.0.0`` animating ``RegularTear6`` animation frames
1..5 from ``gfx/bulletatlas.png`` crop ``(160, 64, 192, 96)``.  On the
measured ``pilot-check-20`` mixed path, callers may additionally pass an
immutable frozenset of independently proven ``4.0.0`` bomb and
``1000.21``/``33``/``68`` bug decoration sources. Two independently
measured world stacks also contain frame-0 flies or ``1000.63.1`` worms.
These extra sources still require a complete partition. Mixed scenes admit
measured ``RegularTear6`` frame 0 and the measured mixed frame-4 offset.
It verifies the unique atlas upload, sprite shader and attribute layout,
exact projection, axis-aligned 64x64 quad geometry, per-source per-vertex
tint, texel coordinates, projected origin correspondence with the observed
entity, snapshot source ownership, all raw markers for admitted additional
sources and one-to-one source/quad correspondence.  A basic frame with no
projectile entities and no projectile atlas draw is accepted with an empty
list.  An independent, whole-stack-calibrated single-effect plus volley branch
admits only measured ``effect_volleys.find`` stacks with one player, one
measured effect and a fixed frame-2 projectile batch at tick 8. A separate
``pure_volleys`` table binds eight effect-free tick-8 batches. The result is
candidate geometric evidence for later joint-world enumeration; it makes no
game-state, ablation or certification claim.

Mechanism evidence:
    * ``runs/decompiled/pseudocode/functions/00651770_FUN_00651770.c`` emits
      ``RegularTear%d`` animation names from the projectile variant (v1.7.9b).
    * The pinned ``resources/gfx/009.000_projectile.anm2`` sheet references
      ``BulletAtlas.png``; its ``RegularTear6`` layer keyframes use crop
      ``160,64,32,32`` with pivot ``16,16`` and scale ``100`` for every frame.
      The six-frame two-tick cycle has key tints ``210`` (frame 0/1), ``360``
      (frame 2/3) and ``100`` (frame 4/5).  Base frames 1, 2, 3, 4 and 5 use
      measured per-vertex tints 210, 360, 360, 100 and 100.  Measured screen
      origins place the quad centre at twice ``screen_x`` and 29-30 (frames
      1..3), 17-20 (frame 4) or 28-29 (frame 5) pixels above twice
      ``screen_y``.  Only measured mixed pilot frames admit frame 0 with tint
      210 and gaps 21, 22, 27 or 28, and frame 4 gap 29.
"""

from __future__ import annotations

import re
import struct
from collections import defaultdict
from math import isfinite

from ..capture.graphics import MAX_TRACE, records
from ..io import canonical, digest
from ..replay.draw_templates import draw_signatures
from ..replay.materials import SPRITE_SHADER
from ..room.ambient import PROJECTILE_STACKS
from . import effect_volleys, pure_volleys

__all__ = ["inspect_projectiles", "origin_matches"]

_ATLAS_PATH = "gfx/bulletatlas.png"
_ATLAS_SIZE = (1024, 512)
_ATLAS_SHA = "935b65999c00b7de0d8902724d9902b482fabaf3c526deab0d986589e1c82813"
_TEXTURE_SPEC = (0x1908, 0x2600, 0x2600, 0x812F, 0x812F)
_UV = (160, 64, 192, 96)
_FRAME_COLORS = {
    0: (210 / 255, 210 / 255, 210 / 255, 1.0),
    1: (210 / 255, 210 / 255, 210 / 255, 1.0),
    2: (360 / 255, 360 / 255, 360 / 255, 1.0),
    3: (360 / 255, 360 / 255, 360 / 255, 1.0),
    4: (100 / 255, 100 / 255, 100 / 255, 1.0),
    5: (100 / 255, 100 / 255, 100 / 255, 1.0),
}
_ORIGIN_Y_GAPS = {
    1: (29.0, 30.0),
    2: (29.0, 30.0),
    3: (29.0, 30.0),
    4: (17.0, 18.0, 19.0, 20.0),
    5: (28.0, 29.0),
}
_MIXED_ORIGIN_Y_GAPS = {
    0: (21.0, 22.0, 27.0, 28.0),
    4: (29.0,),
}
_TICK8_ORIGIN_Y_GAPS = (25.0, 26.0, 27.0)
_EFFECT_TRACKS = {
    30: {
        "lane": "indicator",
        "sprite": "gfx/1000.030_Dr. Fetus Target.anm2",
        "animation": "Blink",
        "frame": 1,
        "layers": 2,
    },
    153: {
        "lane": "indicator",
        "sprite": "gfx/1000.153_occult target.anm2",
        "animation": "Blink",
        "frame": 1,
        "layers": 2,
    },
    29: {
        "lane": "landing_shadows",
        "sprite": "gfx/1000.029_Mom Foot Stomp.anm2",
        "animation": "Stomp",
        "frame": 8,
        "layers": 3,
    },
    22: {
        "lane": "creeps",
        "sprite": "gfx/1000.022_Creep (Red).anm2",
        "animation": "Blood04",
        "frame": 17,
        "layers": 1,
    },
}
_QUAD_PIXELS = 64

_LOGICAL_VIEWPORT = (854, 480)
_STATE_TAIL = (1, 0, 0, 854, 480, 1, 771, 1, 771, 1028, 516, 516, 1, 1, 1, 1, 1)
_PROJECTION = (
    2 / 427, 0.0, 0.0, 0.0,
    0.0, 2 / 240, 0.0, 0.0,
    0.0, 0.0, -0.001, 0.0,
    -1.0, -1.0, 0.0, 1.0,
)
_FLOAT = 0x1406
_MAT4 = 0x8B5C
_SAMPLER_2D = 0x8B5E
_VERTEX_STAGE = 0x8B31
_FRAGMENT_STAGE = 0x8B30
_ATTRS = (
    (0, b"Position", 3),
    (1, b"Color", 4),
    (2, b"TexCoord", 2),
    (3, b"ColorizeIn", 4),
    (4, b"ColorOffsetIn", 3),
    (5, b"TextureSize", 2),
    (6, b"PixelationAmount", 1),
    (7, b"ClipPlane", 3),
)
_PROGRAM_ATTRS = tuple((slot, name) for slot, name, _ in _ATTRS)
_SLOTS = frozenset(slot for slot, _, _ in _ATTRS)
_PLAYER_SPRITE = "gfx/001.000_Player.anm2"
_PROJECTILE_SPRITE = "gfx/009.000_Projectile.anm2"
_BOMB_SPRITE = "gfx/004.000_Bomb.anm2"
_BUG_SPRITE = "gfx/1000.021_Tiny Bug.anm2"
_FLY_SPRITE = "gfx/1000.033_Tiny Fly.anm2"
_BUG_TRACKS = {
    (1000, 21, 0): (_BUG_SPRITE, "Idle", frozenset((0,))),
    (1000, 68, 0): (_BUG_SPRITE, "Idle", frozenset((0,))),
}
_ADDITIONAL_TRACKS = {
    **_BUG_TRACKS,
    (4, 0, 0): (_BOMB_SPRITE, "Pulse", frozenset((17, 19, 25))),
    (1000, 33, 0): (_FLY_SPRITE, "Idle", frozenset((1,))),
}
_AMBIENT_TRACKS = {
    1: {**_BUG_TRACKS, (1000, 33, 0): (_FLY_SPRITE, "Idle", frozenset((0,)))},
    2: {**_BUG_TRACKS, (1000, 33, 0): (_FLY_SPRITE, "Idle", frozenset((1,))),
        (1000, 63, 1): ("gfx/1000.063_Worms.anm2", "MaggotHori", frozenset((1,)))},
}
_MAX_DRAWS = 8192
_MAX_GROUPS = 8192
_MAX_ENTITIES = 129  # one player plus at most 128 other controlled entities
_HEX = re.compile(r"[0-9a-f]{64}\Z")
_GEOMETRY_EPSILON = 1e-3
_CONSTANT_EPSILON = 1e-6
_PROJECTION_EPSILON = 1e-7
_Z_EPSILON = 1e-6


class _Reject(ValueError):
    """Internal rejection carrying one stable unresolved reason."""


def _number(value):
    return (type(value) in (int, float) and isfinite(value)
            and -10000 <= value <= 10000)


def _origin_gaps(frame, mixed, effect, pure):
    if (type(frame) is not int or any(type(v) is not bool for v in (mixed, effect, pure))
            or mixed + effect + pure > 1):
        return None
    if effect or pure:
        return _TICK8_ORIGIN_Y_GAPS if frame == 2 else None
    if frame == 0:
        return _MIXED_ORIGIN_Y_GAPS[0] if mixed else None
    gaps = _ORIGIN_Y_GAPS.get(frame)
    if gaps is None:
        return None
    if mixed and frame == 4:
        return gaps + _MIXED_ORIGIN_Y_GAPS[4]
    return gaps


def origin_matches(box, frame, screen_x, screen_y, *, mixed=False, effect=False, pure=False):
    """Check one 64px projected quad against its phase-specific measured origin.

    Args:
        box: Integer ``[left, top, right, bottom]`` projected quad rectangle.
        frame: Measured ``RegularTear6`` animation frame.
        screen_x: Observed entity screen x coordinate.
        screen_y: Observed entity screen y coordinate.
        mixed: When true, admit only the measured mixed-scene frame-0 gaps and
            frame-4 gap 29 observed in ``pilot-check-20``.
        effect: When true and ``mixed`` is false, admit only the measured
            effect-volley frame-2 vertical gaps 25, 26 and 27. No other frame
            or mixed combination is admitted.
        pure: Use the separately calibrated effect-free tick-8 offsets. This
            mode is mutually exclusive with both ``mixed`` and ``effect``.

    Returns:
        Whether the box is a 64x64 quad whose projected centre and measured
        vertical gap match the given frame and origin.
    """
    gaps = _origin_gaps(frame, mixed, effect, pure)
    if (gaps is None or not _number(screen_x) or not _number(screen_y)
            or not isinstance(box, (list, tuple)) or len(box) != 4
            or any(type(v) is not int for v in box)):
        return False
    x, y, r, b = box
    gap = screen_y * 2 - (y + b) / 2
    return (r - x == b - y == _QUAD_PIXELS
            and abs((x + r) / 2 - screen_x * 2) <= _GEOMETRY_EPSILON
            and any(abs(gap - n) <= _GEOMETRY_EPSILON for n in gaps))


def _bind_observation(trace, obs, additional_sources, ambient):
    if type(trace) is not bytes or not 0 < len(trace) <= MAX_TRACE:
        raise _Reject("invalid_trace")
    if not isinstance(obs, dict):
        raise _Reject("invalid_observation")
    token = obs.get("bind_token")
    if not isinstance(token, str) or _HEX.fullmatch(token) is None:
        raise _Reject("invalid_bind_token")
    if len(trace) < 68 or trace[4:68] != token.encode("ascii"):
        raise _Reject("unbound_trace")
    if obs.get("binding") != "egl-swap-mailbox-v1":
        raise _Reject("unsupported_observation")
    if (type(obs.get("players")) is not int or obs["players"] != 1
            or obs.get("greedy") is not False or obs.get("paused") is not False
            or obs.get("player_dead") is not False or obs.get("hud_visible") is not True):
        raise _Reject("unsupported_observation")
    hud = obs.get("hud")
    if (not isinstance(hud, dict) or type(hud.get("character")) is not int
            or hud["character"] != 0):
        raise _Reject("unsupported_character")
    entities = obs.get("entities")
    if (not isinstance(entities, list)
            or not 1 <= len(entities) <= _MAX_ENTITIES):
        raise _Reject("unsupported_entities")
    mixed = bool(additional_sources) and ambient is None
    tracks = _ADDITIONAL_TRACKS if ambient is None else _AMBIENT_TRACKS[ambient.frame]
    players = 0
    sources = set()
    projectiles = {}
    additional = set()
    for entity in entities:
        if not isinstance(entity, dict):
            raise _Reject("unsupported_entity")
        source = entity.get("source")
        if type(source) is not int or source < 1 or source in sources:
            raise _Reject("invalid_entity_source")
        sources.add(source)
        if entity.get("visible") is not True:
            raise _Reject("unsupported_entity")
        kind = (entity.get("type"), entity.get("variant"), entity.get("subtype"))
        if any(type(value) is not int for value in kind):
            raise _Reject("unsupported_entity")
        if (not _number(entity.get("screen_x"))
                or not _number(entity.get("screen_y"))):
            raise _Reject("invalid_entity_position")
        if kind == (1, 0, 0):
            if source in additional_sources:
                raise _Reject("invalid_additional_source")
            if (type(entity.get("animation_frame")) is not int
                    or entity.get("animation_frame") != 0
                    or entity.get("sprite") != _PLAYER_SPRITE
                    or entity.get("animation") != "WalkDown"
                    or not _number(entity.get("vx")) or entity["vx"] != 0
                    or not _number(entity.get("vy")) or entity["vy"] != 0):
                raise _Reject("unsupported_entity")
            players += 1
        elif kind == (9, 0, 0):
            if source in additional_sources:
                raise _Reject("invalid_additional_source")
            frame = entity.get("animation_frame")
            if (entity.get("sprite") != _PROJECTILE_SPRITE
                    or entity.get("animation") != "RegularTear6"
                    or type(frame) is not int or frame not in _FRAME_COLORS
                    or (frame == 0 and not mixed)
                    or (ambient is not None and (frame != ambient.frame or type(entity.get("layers")) is not int
                                                 or entity["layers"] != 1))
                    or not _number(entity.get("vx"))
                    or not _number(entity.get("vy"))):
                raise _Reject("unsupported_entity")
            projectiles[source] = {
                "frame": frame,
                "screen_x": float(entity["screen_x"]),
                "screen_y": float(entity["screen_y"]),
            }
        elif kind in tracks:
            if source not in additional_sources:
                raise _Reject("unsupported_entity")
            sprite, animation, frames = tracks[kind]
            frame = entity.get("animation_frame")
            if (entity.get("sprite") != sprite
                    or entity.get("animation") != animation
                    or type(frame) is not int or frame not in frames
                    or not _number(entity.get("vx"))
                    or not _number(entity.get("vy"))):
                raise _Reject("unsupported_entity")
            additional.add(source)
        else:
            raise _Reject("unsupported_entity")
    if players != 1:
        raise _Reject("unsupported_entities")
    if (additional != additional_sources or ambient is not None and
            (len(additional) != ambient.sources or len(projectiles) != ambient.shots)):
        raise _Reject("invalid_additional_source")
    return sources, projectiles


def _bind_effect_observation(trace, obs, effect):
    if type(trace) is not bytes or not 0 < len(trace) <= MAX_TRACE:
        raise _Reject("invalid_trace")
    if not isinstance(obs, dict):
        raise _Reject("invalid_observation")
    token = obs.get("bind_token")
    if not isinstance(token, str) or _HEX.fullmatch(token) is None:
        raise _Reject("invalid_bind_token")
    if len(trace) < 68 or trace[4:68] != token.encode("ascii"):
        raise _Reject("unbound_trace")
    if obs.get("binding") != "egl-swap-mailbox-v1":
        raise _Reject("unsupported_observation")
    if (type(obs.get("players")) is not int or obs["players"] != 1
            or obs.get("greedy") is not False or obs.get("paused") is not False
            or obs.get("player_dead") is not False or obs.get("hud_visible") is not True):
        raise _Reject("unsupported_observation")
    hud = obs.get("hud")
    if (not isinstance(hud, dict) or type(hud.get("character")) is not int
            or hud["character"] != 0):
        raise _Reject("unsupported_character")
    if type(obs.get("tick")) is not int or obs["tick"] != effect["tick"]:
        raise _Reject("unsupported_observation")
    entities = obs.get("entities")
    if (not isinstance(entities, list)
            or not 1 <= len(entities) <= _MAX_ENTITIES):
        raise _Reject("unsupported_entities")
    track = _EFFECT_TRACKS[effect["variant"]]
    sources = set()
    projectiles = {}
    players = effects = 0
    for entity in entities:
        if not isinstance(entity, dict):
            raise _Reject("unsupported_entity")
        source = entity.get("source")
        if type(source) is not int or source < 1 or source in sources:
            raise _Reject("invalid_entity_source")
        sources.add(source)
        if entity.get("visible") is not True:
            raise _Reject("unsupported_entity")
        kind = (entity.get("type"), entity.get("variant"), entity.get("subtype"))
        if any(type(value) is not int for value in kind):
            raise _Reject("unsupported_entity")
        if (not _number(entity.get("screen_x"))
                or not _number(entity.get("screen_y"))):
            raise _Reject("invalid_entity_position")
        if kind == (1, 0, 0):
            if source != 1:
                raise _Reject("unsupported_entity")
            if (type(entity.get("animation_frame")) is not int
                    or entity.get("animation_frame") != 0
                    or entity.get("sprite") != _PLAYER_SPRITE
                    or entity.get("animation") != "WalkDown"
                    or not _number(entity.get("vx")) or entity["vx"] != 0
                    or not _number(entity.get("vy")) or entity["vy"] != 0):
                raise _Reject("unsupported_entity")
            players += 1
        elif kind == (9, 0, 0):
            if source == 2:
                raise _Reject("invalid_additional_source")
            if source == 1:
                raise _Reject("unsupported_entity")
            frame = entity.get("animation_frame")
            if (entity.get("sprite") != _PROJECTILE_SPRITE
                    or entity.get("animation") != "RegularTear6"
                    or type(frame) is not int or frame != 2
                    or type(entity.get("layers")) is not int
                    or entity["layers"] != 1
                    or entity.get("overlay_animation") != ""
                    or type(entity.get("overlay_frame")) is not int
                    or entity["overlay_frame"] != -1
                    or type(entity.get("frame")) is not int
                    or entity["frame"] != effect["tick"]
                    or not _number(entity.get("vx")) or entity["vx"] != 0
                    or not _number(entity.get("vy")) or entity["vy"] != 0):
                raise _Reject("unsupported_entity")
            projectiles[source] = {
                "frame": frame,
                "screen_x": float(entity["screen_x"]),
                "screen_y": float(entity["screen_y"]),
            }
        elif kind == (1000, effect["variant"], 0):
            if source != 2:
                raise _Reject("unsupported_entity")
            if (entity.get("sprite") != track["sprite"]
                    or entity.get("animation") != track["animation"]
                    or type(entity.get("animation_frame")) is not int
                    or entity["animation_frame"] != track["frame"]
                    or type(entity.get("layers")) is not int
                    or entity["layers"] != track["layers"]
                    or entity.get("overlay_animation") != ""
                    or type(entity.get("overlay_frame")) is not int
                    or entity["overlay_frame"] != -1
                    or type(entity.get("frame")) is not int
                    or entity["frame"] != effect["tick"]
                    or not _number(entity.get("vx")) or entity["vx"] != 0
                    or not _number(entity.get("vy")) or entity["vy"] != 0):
                raise _Reject("unsupported_entity")
            effects += 1
        else:
            raise _Reject("unsupported_entity")
    if players != 1:
        raise _Reject("unsupported_entities")
    if effects != 1 or len(projectiles) != effect["shots"]:
        raise _Reject("invalid_effect_stack")
    return sources, projectiles


def _resolve_effect_volley(trace, draws, effect_stack):
    if type(effect_stack) is not str:
        raise _Reject("invalid_effect_stack")
    try:
        found = effect_volleys.find(trace, draws)
    except (ValueError, TypeError, KeyError, IndexError, OverflowError, struct.error) as exc:
        raise _Reject("invalid_effect_stack") from exc
    if found is None:
        raise _Reject("invalid_effect_stack")
    try:
        stack = found.stack
        lane = found.lane
        variant = found.variant
        shots = found.shots
        tick = found.tick
    except AttributeError:
        raise _Reject("invalid_effect_stack") from None
    if type(stack) is not str or stack != effect_stack:
        raise _Reject("invalid_effect_stack")
    track = _EFFECT_TRACKS.get(variant) if type(variant) is int else None
    if (track is None or type(lane) is not str or lane != track["lane"]
            or type(shots) is not int or not 1 <= shots <= _MAX_ENTITIES - 2
            or type(tick) is not int or tick != 8):
        raise _Reject("invalid_effect_stack")
    return {"lane": lane, "variant": variant, "shots": shots, "tick": tick}


def _verify_uploads(uploads, required):
    if not isinstance(uploads, dict):
        raise _Reject("invalid_uploads")
    key = (*_ATLAS_SIZE, _ATLAS_SHA)
    aliases = uploads.get(key)
    mentions = [item for item, names in uploads.items()
                if isinstance(names, (list, tuple)) and _ATLAS_PATH in names]
    if not required and aliases is None and not mentions:
        return
    if (not isinstance(aliases, (list, tuple)) or len(aliases) != 1
            or aliases[0] != _ATLAS_PATH):
        raise _Reject("ambiguous_projectile_upload")
    if mentions != [key]:
        raise _Reject("ambiguous_projectile_upload")


def _scan_trace(trace, draws):
    if not isinstance(draws, list) or not 0 < len(draws) <= _MAX_DRAWS:
        raise _Reject("invalid_draw_inventory")
    textures, programs, events = {}, {}, []
    state, uniforms, bindings = None, {}, {}
    try:
        for kind, args in records(trace):
            if kind == "texture":
                uid, width, height, *rest, raw = args
                if uid in textures or len(rest) != 5:
                    raise _Reject("duplicate_projectile_texture")
                textures[uid] = {
                    "texture": uid,
                    "width": width,
                    "height": height,
                    "spec": tuple(rest),
                    "raw": raw is not None,
                    "rgba_sha256": digest(raw) if raw is not None else None,
                }
            elif kind == "program":
                pid, shaders, attrs = args
                if pid in programs:
                    raise _Reject("ambiguous_projectile_program")
                slots, names = set(), set()
                for slot, name in attrs:
                    if slot in slots or name in names:
                        raise _Reject("ambiguous_projectile_program")
                    slots.add(slot)
                    names.add(name)
                programs[pid] = {
                    "stages": tuple(stage for stage, _ in shaders),
                    "shaders": tuple(digest(source) for _, source in shaders),
                    "attrs": tuple(attrs),
                }
            elif kind == "state":
                state = tuple(args)
                uniforms, bindings = {}, {}
            elif kind == "clear":
                continue
            elif kind == "uniform":
                if state is None:
                    raise _Reject("uniform_before_state")
                pid, uniform_type, name, data = args
                key = (pid, name)
                if key in uniforms:
                    raise _Reject("ambiguous_projectile_uniform")
                uniforms[key] = (uniform_type, data)
                if uniform_type == _SAMPLER_2D:
                    if len(data) < 8:
                        raise _Reject("invalid_projectile_sampler")
                    unit, texture = struct.unpack_from("<2I", data)
                    if texture not in textures:
                        raise _Reject("invalid_projectile_sampler")
                    bindings[str(unit)] = texture
            elif kind == "draw":
                pid, vertices, arrays = args
                if state is None or len(events) >= len(draws):
                    raise _Reject("draw_inventory_mismatch")
                target = state[0]
                samplers = {
                    unit: {key: textures[texture][key] for key in
                           ("texture", "width", "height", "rgba_sha256")}
                    for unit, texture in bindings.items()
                }
                entry = {
                    "id": f"draw-{len(events)}",
                    "program": pid,
                    "target": target,
                    "samplers": samplers,
                    "triangles": vertices // 3,
                }
                if draws[len(events)] != entry:
                    raise _Reject("draw_inventory_mismatch")
                events.append({
                    "index": len(events),
                    "program": pid,
                    "vertices": vertices,
                    "arrays": arrays,
                    "state": state,
                    "uniforms": dict(uniforms),
                    "bindings": dict(bindings),
                    "target": target,
                })
    except _Reject:
        raise
    except (ValueError, TypeError, KeyError, IndexError, OverflowError, struct.error):
        raise _Reject("invalid_trace") from None
    if len(events) != len(draws):
        raise _Reject("draw_inventory_mismatch")
    return textures, programs, events


def _validate_groups(groups, draws, programs, events, known_sources,
                     additional_sources):
    if not isinstance(groups, list) or not 0 < len(groups) <= _MAX_GROUPS:
        raise _Reject("invalid_groups")
    by_draw = defaultdict(list)
    by_source = {}
    for group in groups:
        if not isinstance(group, dict):
            raise _Reject("invalid_groups")
        source = group.get("source")
        if source is not None:
            if type(source) is not int or source <= 0:
                raise _Reject("invalid_group_source")
            if source not in known_sources or source in by_source:
                raise _Reject("invalid_group_source")
            by_source[source] = []
        ranges = group.get("ranges")
        if not isinstance(ranges, list) or not ranges:
            raise _Reject("invalid_group_range")
        for span in ranges:
            if not isinstance(span, dict):
                raise _Reject("invalid_group_range")
            draw, first, count = span.get("draw"), span.get("first"), span.get("count")
            if (type(draw) is not int or type(first) is not int
                    or type(count) is not int or not 0 <= draw < len(draws)
                    or first < 0 or count <= 0
                    or first + count > draws[draw]["triangles"]):
                raise _Reject("invalid_group_range")
            shaders = span.get("shaders")
            if shaders is not None:
                program = programs.get(events[draw]["program"])
                if (not isinstance(shaders, (list, tuple)) or len(shaders) != 2
                        or any(not isinstance(value, str) for value in shaders)
                        or program is None or tuple(shaders) != program["shaders"]):
                    raise _Reject("group_shader_mismatch")
            by_draw[draw].append((first, count, source))
            if source is not None:
                by_source[source].append(span)
    for index, draw in enumerate(draws):
        offset = 0
        for first, count, _ in sorted(by_draw.get(index, []), key=lambda item: item[0]):
            if first != offset:
                raise _Reject("invalid_group_partition")
            offset += count
        if offset != draw["triangles"]:
            raise _Reject("invalid_group_partition")
    # Bind source ranges back to the raw tint markers where the program
    # exposes the standard ColorizeIn channel. This prevents a player source
    # marker from masquerading as a projectile source (or vice versa) in a
    # snapshot whose group labels were stale or reassigned. Additional
    # non-projectile sources must never skip this check for any of their
    # ranges or draws.
    for index, event in enumerate(events):
        source_ranges = by_draw.get(index, [])
        requires_markers = any(
            source in additional_sources for _, _, source in source_ranges)
        program = programs.get(event["program"])
        slot = (next((slot for slot, name in program["attrs"]
                      if name == b"ColorizeIn"), None)
                if program is not None else None)
        attr = event["arrays"].get(slot) if slot is not None else None
        if (slot is None or attr is None or attr[:3] != (4, _FLOAT, 0)
                or len(attr[3]) != event["vertices"] * 16):
            if requires_markers:
                raise _Reject("invalid_projectile_source")
            continue
        if requires_markers and event["vertices"] % 3:
            raise _Reject("invalid_projectile_source")
        values = list(struct.iter_unpack("<4f", attr[3]))
        owners = []
        for start in range(0, event["vertices"], 3):
            marks = values[start:start + 3]
            markers = []
            for red, green, blue, weight in marks:
                if red != 137.125:
                    markers.append(None)
                elif (blue != 0.625 or weight != 0.0
                      or not isfinite(green) or not green.is_integer()
                      or int(green) not in known_sources):
                    raise _Reject("invalid_projectile_source")
                else:
                    markers.append(int(green))
            if len(set(markers)) != 1:
                raise _Reject("invalid_projectile_source")
            owners.append(markers[0])
        for first, count, source in source_ranges:
            if any(owners[triangle] != source
                   for triangle in range(first, first + count)):
                raise _Reject("invalid_projectile_source")
    for source in additional_sources:
        if not by_source.get(source):
            raise _Reject("invalid_additional_source")
    return by_source


def _constant(arrays, slot, values, vertices):
    attr = arrays.get(slot)
    width = len(values)
    if (attr is None or attr[:3] != (width, _FLOAT, 0)
            or len(attr[3]) != vertices * width * 4):
        raise _Reject("nonstandard_projectile_attributes")
    actual = struct.unpack(f"<{vertices * width}f", attr[3])
    for index in range(0, len(actual), width):
        if any(not isfinite(actual[index + offset])
               or abs(actual[index + offset] - values[offset])
               > _CONSTANT_EPSILON for offset in range(width)):
            raise _Reject("nonstandard_projectile_attributes")


def _project(matrix, point, viewport):
    x, y, z = point
    clip_x = matrix[0] * x + matrix[4] * y + matrix[8] * z + matrix[12]
    clip_y = matrix[1] * x + matrix[5] * y + matrix[9] * z + matrix[13]
    clip_z = matrix[2] * x + matrix[6] * y + matrix[10] * z + matrix[14]
    clip_w = matrix[3] * x + matrix[7] * y + matrix[11] * z + matrix[15]
    if (not all(isfinite(value) for value in (clip_x, clip_y, clip_z, clip_w))
            or abs(clip_w) <= 1e-12):
        raise _Reject("invalid_projectile_projection")
    width, height = viewport
    return ((clip_x / clip_w + 1) * width / 2,
            (clip_y / clip_w + 1) * height / 2,
            clip_z / clip_w)


def _quad(left, top, right, bottom):
    return ((left, top), (left, bottom), (right, top),
            (right, top), (left, bottom), (right, bottom))


def _owner(values):
    red, green, blue, weight = values
    if (red != 137.125 or blue != 0.625 or weight != 0.0
            or not isfinite(green) or not green.is_integer()):
        raise _Reject("invalid_projectile_source")
    return int(green)


def _expected_uv():
    left, top, right, bottom = (float(value) for value in _UV)
    corners = ((left, top), (left, bottom), (right, top), (right, bottom))
    return tuple(corners[index]
                 for index in (0, 1, 2, 2, 1, 3))


def _colors(arrays, vertices):
    attr = arrays.get(1)
    if (attr is None or attr[:3] != (4, _FLOAT, 0)
            or len(attr[3]) != vertices * 16):
        raise _Reject("nonstandard_projectile_attributes")
    colors = list(struct.iter_unpack("<4f", attr[3]))
    if not all(all(isfinite(value) for value in color) for color in colors):
        raise _Reject("nonstandard_projectile_attributes")
    return colors


def _projectile_draw(event, draw_entry, program, textures, atlas_id, claims,
                     projectiles, mixed, effect=False, pure=False):
    pid = event["program"]
    if (program is None
            or program["stages"] != (_VERTEX_STAGE, _FRAGMENT_STAGE)
            or program["shaders"] != tuple(SPRITE_SHADER)
            or program["attrs"] != _PROGRAM_ATTRS):
        raise _Reject("unsupported_projectile_program")
    state = event["state"]
    if (len(state) != 18 or state[0] != draw_entry.get("target")
            or state[1:] != _STATE_TAIL):
        raise _Reject("unsupported_projectile_state")
    transform = event["uniforms"].get((pid, b"Transform"))
    if transform is None or transform[0] != _MAT4 or len(transform[1]) != 64:
        raise _Reject("unsupported_projectile_projection")
    matrix = struct.unpack("<16f", transform[1])
    if (not all(isfinite(value) for value in matrix)
            or any(abs(value - expected) > _PROJECTION_EPSILON
                   for value, expected in zip(matrix, _PROJECTION, strict=True))):
        raise _Reject("unsupported_projectile_projection")

    sampler = event["uniforms"].get((pid, b"Texture0"))
    if sampler is None or sampler[0] != _SAMPLER_2D or len(sampler[1]) < 8:
        raise _Reject("invalid_projectile_sampler")
    unit, texture_id = struct.unpack_from("<2I", sampler[1])
    if unit != 0 or texture_id != atlas_id or event["bindings"] != {"0": atlas_id}:
        raise _Reject("invalid_projectile_sampler")
    samplers = draw_entry.get("samplers")
    if not isinstance(samplers, dict) or set(samplers) != {"0"}:
        raise _Reject("invalid_projectile_sampler")
    bound = samplers["0"]
    if (not isinstance(bound, dict) or type(bound.get("texture")) is not int
            or bound["texture"] != atlas_id
            or bound.get("width") != _ATLAS_SIZE[0]
            or bound.get("height") != _ATLAS_SIZE[1]
            or bound.get("rgba_sha256") != _ATLAS_SHA):
        raise _Reject("invalid_projectile_sampler")
    texture = textures.get(atlas_id)
    if (texture is None or not texture["raw"]
            or texture["width"] != _ATLAS_SIZE[0]
            or texture["height"] != _ATLAS_SIZE[1]
            or texture["spec"] != _TEXTURE_SPEC
            or texture["rgba_sha256"] != _ATLAS_SHA):
        raise _Reject("invalid_projectile_atlas")

    vertices = event["vertices"]
    arrays = event["arrays"]
    if vertices <= 0 or vertices % 6 or set(arrays) != _SLOTS:
        raise _Reject("nonstandard_projectile_attributes")
    position = arrays.get(0)
    texcoord = arrays.get(2)
    source_attr = arrays.get(3)
    if (position is None or position[:3] != (3, _FLOAT, 0)
            or len(position[3]) != vertices * 12
            or texcoord is None or texcoord[:3] != (2, _FLOAT, 0)
            or len(texcoord[3]) != vertices * 8
            or source_attr is None or source_attr[:3] != (4, _FLOAT, 0)
            or len(source_attr[3]) != vertices * 16):
        raise _Reject("nonstandard_projectile_attributes")
    for slot, values in (
        (4, (0.0, 0.0, 0.0)),
        (5, (float(_ATLAS_SIZE[0]), float(_ATLAS_SIZE[1]))),
        (6, (0.0,)),
        (7, (0.0, 0.0, 0.0)),
    ):
        _constant(arrays, slot, values, vertices)
    colors = _colors(arrays, vertices)

    points = list(struct.iter_unpack("<3f", position[3]))
    texels = list(struct.iter_unpack("<2f", texcoord[3]))
    if (not all(all(isfinite(value) for value in point) for point in points)
            or not all(all(isfinite(value) for value in uv) for uv in texels)):
        raise _Reject("nonstandard_projectile_attributes")
    expected_uv = _expected_uv()
    width, height = _ATLAS_SIZE
    expected_quads = set(range(0, vertices // 3, 2))
    if set(claims) != expected_quads:
        raise _Reject("unclaimed_projectile_geometry")
    owners = [_owner(values) for values in struct.iter_unpack("<4f", source_attr[3])]
    viewport = state[4], state[5]
    result = []
    for start in range(0, vertices, 6):
        first = start // 3
        source = claims[first]
        if any(owner != source for owner in owners[start:start + 6]):
            raise _Reject("invalid_projectile_source")
        projectile = projectiles[source]
        expected_color = _FRAME_COLORS[projectile["frame"]]
        if any(any(abs(actual - expected) > _CONSTANT_EPSILON
                   for actual, expected in zip(color, expected_color, strict=True))
               for color in colors[start:start + 6]):
            raise _Reject("nonstandard_projectile_attributes")
        quad_points = points[start:start + 6]
        quad_texels = texels[start:start + 6]
        z = quad_points[0][2]
        if any(abs(point[2] - z) > _Z_EPSILON for point in quad_points):
            raise _Reject("unsupported_projectile_geometry")
        projected = [_project(matrix, point, viewport) for point in quad_points]
        if any(abs(point[2] - projected[0][2]) > _Z_EPSILON for point in projected):
            raise _Reject("unsupported_projectile_geometry")
        xy = [(point[0], point[1]) for point in projected]
        if any(abs(value - round(value)) > _GEOMETRY_EPSILON
               for point in xy for value in point):
            raise _Reject("projectile_projection_not_integral")
        left, right = min(x for x, _ in xy), max(x for x, _ in xy)
        top, bottom = min(y for _, y in xy), max(y for _, y in xy)
        if right <= left or bottom <= top:
            raise _Reject("unsupported_projectile_geometry")
        box = (round(left), round(top),
               round(right), round(bottom))
        if not (0 <= box[0] < box[2] <= _LOGICAL_VIEWPORT[0]
                and 0 <= box[1] < box[3] <= _LOGICAL_VIEWPORT[1]):
            raise _Reject("projectile_out_of_frame")
        if box[2] - box[0] != _QUAD_PIXELS or box[3] - box[1] != _QUAD_PIXELS:
            raise _Reject("unsupported_projectile_geometry")
        if not origin_matches(box, projectile["frame"], projectile["screen_x"],
                              projectile["screen_y"], mixed=mixed,
                              effect=effect, pure=pure):
            raise _Reject("projectile_origin_mismatch")
        expected_xy = _quad(*(float(value) for value in box))
        if any(abs(actual[0] - expected[0]) > _GEOMETRY_EPSILON
               or abs(actual[1] - expected[1]) > _GEOMETRY_EPSILON
               for actual, expected in zip(xy, expected_xy, strict=True)):
            raise _Reject("unsupported_projectile_geometry")
        scaled = [(u * width, v * height) for u, v in quad_texels]
        if any(abs(actual[0] - expected[0]) > _GEOMETRY_EPSILON
               or abs(actual[1] - expected[1]) > _GEOMETRY_EPSILON
               for actual, expected in zip(scaled, expected_uv, strict=True)):
            raise _Reject("unsupported_projectile_uv")
        result.append({
            "draw": event["index"],
            "first": first,
            "source": source,
            "box": list(box),
        })
    return result


def _inspect(trace, draws, obs, uploads, groups, additional_sources,
             ambient_stack, effect_stack, pure_stack):
    ambient = None
    effect = None
    if effect_stack is not None:
        if ambient_stack is not None or additional_sources != frozenset({2}):
            raise _Reject("invalid_effect_stack")
        effect = _resolve_effect_volley(trace, draws, effect_stack)
        mixed = False
        sources, projectiles = _bind_effect_observation(trace, obs, effect)
    else:
        if ambient_stack is not None:
            ambient = PROJECTILE_STACKS.get(ambient_stack) if type(ambient_stack) is str else None
            if (ambient is None or type(draws) is not list or len(draws) not in (34, 38)
                    or digest(canonical(draw_signatures(trace, draws))) != ambient_stack):
                raise _Reject("invalid_ambient_stack")
        sources, projectiles = _bind_observation(trace, obs, additional_sources, ambient)
        mixed = bool(additional_sources) and ambient is None
        if pure_stack is not None:
            pure_volleys.check_sources(pure_stack, trace, draws, obs, groups)
        elif not mixed and ambient is None and len(draws) in (25, 26) and projectiles:
            # In these basic batches the ordinary frame-2 offsets were measured
            # at tick 2. A miss on the independent tick-8 table cannot fall
            # back to those offsets, even when the vertices have been moved.
            tick = obs.get("tick")
            if type(tick) is not int or tick == 8:
                raise _Reject("unverified_projectile_clock")
            for entity in obs["entities"]:
                if entity["type"] != 9:
                    continue
                age = entity.get("frame")
                if (type(age) is not int or age != tick
                        or (entity["animation_frame"] == 2 and tick != 2)):
                    raise _Reject("unverified_projectile_clock")
    projectile_sources = set(projectiles)
    known_sources = set(sources)
    grid = obs.get("grid")
    if isinstance(grid, list):
        for cell in grid:
            if (isinstance(cell, dict) and type(cell.get("source")) is int
                    and cell["source"] > 0):
                known_sources.add(cell["source"])
    textures, programs, events = _scan_trace(trace, draws)
    atlas_ids = [uid for uid, texture in textures.items()
                 if texture["rgba_sha256"] == _ATLAS_SHA]
    if len(atlas_ids) > 1:
        raise _Reject("redundant_projectile_atlas")
    atlas_id = atlas_ids[0] if atlas_ids else None
    if atlas_id is not None:
        texture = textures[atlas_id]
        if (texture["width"], texture["height"]) != _ATLAS_SIZE \
                or texture["spec"] != _TEXTURE_SPEC or not texture["raw"]:
            raise _Reject("invalid_projectile_atlas")
    atlas_draws = {
        index for index, draw in enumerate(draws)
        if atlas_id is not None and any(
            isinstance(sampler, dict) and sampler.get("texture") == atlas_id
            for sampler in draw.get("samplers", {}).values()
        )
    }
    _verify_uploads(uploads, bool(projectile_sources) or atlas_id is not None)
    by_source = _validate_groups(
        groups, draws, programs, events, known_sources, additional_sources)

    if not projectile_sources:
        if atlas_id is not None or atlas_draws:
            raise _Reject("unexpected_projectile_geometry")
        return {
            "status": "candidate",
            "reason": "basic_character_without_projectiles",
            "projectiles": [],
        }
    if atlas_id is None:
        raise _Reject("missing_projectile_atlas")

    claims_by_draw = defaultdict(dict)
    for source in sorted(projectile_sources):
        spans = by_source.get(source)
        if spans is None:
            raise _Reject("missing_projectile_source")
        if len(spans) != 1:
            raise _Reject("projectile_source_not_one_quad")
        span = spans[0]
        if span["count"] != 2 or span["first"] % 2:
            raise _Reject("projectile_source_not_one_quad")
        claims_by_draw[span["draw"]][span["first"]] = source
    relevant = set(claims_by_draw)
    if atlas_draws - relevant:
        raise _Reject("unclaimed_projectile_geometry")
    if relevant - atlas_draws:
        raise _Reject("invalid_projectile_sampler")

    result = []
    for draw_index in sorted(relevant):
        event = events[draw_index]
        program = programs.get(event["program"])
        result.extend(_projectile_draw(
            event, draws[draw_index], program, textures, atlas_id,
            claims_by_draw[draw_index], projectiles, mixed, effect=effect is not None, pure=pure_stack is not None,
        ))
    result.sort(key=lambda item: (item["draw"], item["first"]))
    return {
        "status": "candidate",
        "reason": "basic_character_and_type9_regular_tear_match",
        "projectiles": result,
    }


def inspect_projectiles(trace: bytes, draws: list, obs: dict, uploads: dict,
                        groups: list, *, additional_sources=frozenset(),
                        ambient_stack=None, effect_stack=None, pure_stack=None) -> dict:
    """Validate measured projectile quads for one bound basic-world IVG1 frame.

    Only the basic character (single visible stationary type-1.0.0 Isaac
    ``WalkDown`` frame 0), optional ordinary projectiles (type 9.0.0,
    ``RegularTear6`` animation frames 1, 2, 3, 4 or 5, plus measured mixed-
    path frame 0) and, only when explicitly listed in ``additional_sources``,
    measured non-projectile decorations are admitted.  Projectile draw ranges
    come from the snapshot's ``draw_groups`` source partition and remain bound
    to the raw trace's ``ColorizeIn`` source markers.  A frame without
    projectile entities, and without any projectile atlas draw, is a valid
    baseline.  An independent whole-stack-calibrated branch, selected only by
    a non-``None`` ``effect_stack``, admits one player, one measured effect
    and a measured frame-2 projectile batch at tick 8.

    Args:
        trace: Bound raw IVG1 command stream for one pinned frame.
        draws: Exact draw inventory from ``segment.draw_groups(trace)``.
        obs: Same-frame ``offline_candidates`` observation dictionary.
        uploads: Exact upload index mapping ``(width, height, rgba_sha256)``
            to resource path lists from ``assets.upload_index``.
        groups: Same-frame snapshot ``draw_groups`` partition of every
            triangle into source or unresolved ranges.
        additional_sources: Immutable ``frozenset`` of observed entity source
            identifiers independently proven to be measured non-projectile
            decorations. It must match one-to-one the observed allowed
            bombs and decorations of the selected composition, and
            must not contain the player source or any type-9 source. The
            effect branch requires exactly ``frozenset({2})``.
        ambient_stack: Complete draw signature for a measured dry world stack.
            These compositions have their own fly and worm frames. They never
            admit bombs or mixed-pilot projectile offsets. ``None`` retains
            the original basic or mixed-pilot controls.
        effect_stack: Exact complete draw stack digest returned by the
            lazily imported ``effect_volleys.find(trace, draws)``. When set,
            it is mutually exclusive with ``ambient_stack`` and requires
            ``additional_sources == frozenset({2})``. Only the measured
            variant/lane pairs and tick-8 frame-2 volley are admitted, with
            the effect branch's own vertical gaps 25, 26 and 27.
        pure_stack: Exact new-run or single-door effect-free tick-8 stack.
            Forbids additional sources, ambient or effect controls. Verifies
            the unnormalized stream and the complete source and spawn lists.

    Returns:
        JSON-compatible mapping with ``status`` (``"candidate"`` or
        ``"unresolved"``), a non-empty ``reason`` and ``projectiles``.  A
        candidate item has exactly ``draw`` (draw index), ``first`` (first
        triangle index), ``source`` (observed entity source) and ``box`` as
        the unclipped integer 854x480 projected half-open rectangle
        ``[left, top, right, bottom]``.  Projectiles are ordered by draw and
        first triangle.  Any failure returns an empty ``projectiles`` list.

    Notes:
        Only the unique ``gfx/bulletatlas.png`` upload (1024x512, measured
        RGBA digest), sprite shader and finite attributes, exact projection,
        64x64 axis-aligned two-triangle quads, crop ``(160,64,192,96)``,
        measured frame tints applied to every vertex of every source, measured
        entity-origin correspondence, source markers and one-to-one projectile
        source/quad mapping are accepted.  Extra unclaimed projectile-atlas
        quads, mixed player/projectile sources, ambiguous draws/uploads,
        clipped boxes, bool frame/type values and unsupported entities or
        animation frames are rejected; missing atlas draws are never invented.
        Measured mixed-path exceptions are admitted only when
        ``additional_sources`` is non-empty and ``ambient_stack`` is absent:
        ``RegularTear6`` frame 0 with
        measured vertical gaps 21, 22, 27 or 28, and frame 4 with the measured
        mixed gap 29.  Every admitted additional source must retain raw
        ``ColorizeIn`` source markers on all of its grouped draw ranges, and
        every projectile-atlas primitive remains subject to projectile
        validation. The frame-2 gaps 25, 26 and 27 require exactly one
        calibrated tick-8 stack. All other frames and the ordinary 29/30
        gaps remain rejected in both tick-8 branches.
    """
    try:
        if not isinstance(groups, list):
            raise _Reject("invalid_input")
        if (type(additional_sources) is not frozenset
                or any(type(source) is not int or source <= 0
                       for source in additional_sources)):
            raise _Reject("invalid_additional_source")
        if (effect_stack is not None
                and (type(effect_stack) is not str or ambient_stack is not None
                     or additional_sources != frozenset({2}))):
            raise _Reject("invalid_effect_stack")
        if (pure_stack is not None and (type(pure_stack) is not str or additional_sources
                                       or ambient_stack is not None or effect_stack is not None)):
            raise _Reject("invalid_pure_stack")
        return _inspect(trace, draws, obs, uploads, groups, additional_sources,
                        ambient_stack, effect_stack, pure_stack)
    except _Reject as exc:
        return {"status": "unresolved", "reason": exc.args[0], "projectiles": []}
    except (ValueError, TypeError, KeyError, IndexError, OverflowError,
            OSError, struct.error):
        return {"status": "unresolved", "reason": "invalid_trace", "projectiles": []}
