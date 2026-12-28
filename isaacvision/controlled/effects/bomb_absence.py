"""Prove the absence of a visible bomb in measured Appear compositions.

The independent v24 and v28 IVG1 captures agree on all 19 stacks. Thirteen
sample a fully transparent tile; six have no body draw at all. A shadow or
glow by itself never establishes the absence, identity or phase of a body.
"""

from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType

import numpy as np

from isaacvision.dataset.replay import ReplayError
from isaacvision.dataset.views import tight_box

from .. import CONFIG
from ..capture.segment import draw_groups
from ..io import canonical, decode, digest, read
from ..replay.draw_templates import draw_signatures
from ..replay.validation import effect_mask, isolated_effect, matches_json
from . import bomb_phases

_TABLE = CONFIG / "bomb-absence.jsonl"
_SHA = "880b73555656503de5047499d1a0437e49f0614258d737d96a823b0254357634"
# Pin the ANM2 and every referenced PNG (source, unpadded RGBA and upload)
# even on poses for which there is no sampler to check in the trace.
_RESOURCES = {
    3: "9754feaf07833bce72fae5fec126c5d2975d0b72ed35ce139e25cfe847aeac5c",
    4: "143f212cd7f7b653acbd91d84ca94bf51fb2df5249b71feffa8d2c54dac9b545",
    8: "719cb4d59cb03fe18a054aae99a83619cf005269306e78454e63bc4b606394d0",
    18: "33a19f25ed12b6318c61720911ffe0ed646f9cab3356aa70a497473ea79e7c84",
}
_PLAYER = (216, "ecf7b576b612bbcdca534c400f42a634fc38d651e321dfdcb8689cd77e2667c6",
           "ec9f5c0314fc71e6ca9e7ec98b3ea834d23c560d68b68033e58fc2df9b94314a")
_EMPTY = "b41a6808b76d1ab400c284be82640bc3c75f619209f99d6a085eb77334845718"
_SHADOW_ONLY = "0a52654a3f73c5bd99b0f35ab92ce3bf51d5b8d070f802d593271134053d9483"
_SHADOW, _RESIDENT, _LIGHT, _BODY = "d0-t0-n2", "d0-t2-n2", "d3-t2-n2", "d11-t0-n2"
_CROP = (64, 32, 96, 64)


@dataclass(frozen=True, slots=True)
class _Pose:
    origin: tuple
    shadow: tuple
    body: tuple
    projection: tuple
    halo: tuple
    ink: str

    @property
    def ranges(self):
        return ((11, 0, 2),) if self.body else ()


@lru_cache(maxsize=1)
def _calibration(raw):
    if digest(raw) != _SHA:
        raise ReplayError("AL-SYS-02", "changed bomb absence calibration")
    stacks, origins = {}, {}
    for line in raw.splitlines():
        row = decode(line)
        pose = _Pose(tuple(row["origin"]), tuple(row["shadow"]), tuple(row.get("body", ())),
                     tuple(row["projection"]), tuple(row.get("halo", ())), row["ink"])
        stacks[row["stack"]] = pose
        origins[pose.origin] = pose.shadow
    if (len(stacks) != 19 or len(origins) != 19 or sum(bool(p.body) for p in stacks.values()) != 13
            or sum(bool(p.halo) for p in stacks.values()) != 5):
        raise ReplayError("AL-SYS-02", "incomplete bomb absence calibration")
    return MappingProxyType(stacks), MappingProxyType(origins)


def shadow_projection(actor):
    """Return a candidate for the independent shadow pass, without authorizing labels."""
    origin = bomb_phases.pose_origin(actor)
    if origin is None or type(actor.get("x")) is not float or type(actor.get("y")) is not float:
        return None
    return _calibration(read(_TABLE, 16 << 10))[1].get((*origin, actor["x"], actor["y"]))


def match(trace, snapshot, materials):
    """Recognize all producers and transfers, including any transparent body."""
    try:
        draws = snapshot["draws"]
        if len(draws) not in (25, 26) or draws[0]["triangles"] != 4:
            return None
        pose = _calibration(read(_TABLE, 16 << 10))[0].get(digest(canonical(draw_signatures(trace, draws))))
        if pose is None:
            return None
        if (not matches_json(draws, draw_groups(trace))
                or not bomb_phases.absence_materials(materials["draws"], transparent=bool(pose.body))
                or len(draws) != 25 + len(pose.ranges)
                or draws[3]["triangles"] != (4 if pose.halo else 2)):
            raise ReplayError("AL-SCR-01", "unverified bomb absence materials")
        return pose
    except ReplayError:
        raise
    except (ValueError, KeyError, AttributeError, IndexError, TypeError) as exc:
        raise ReplayError("AL-SCR-01", "invalid bomb absence stack") from exc


def _layers(pose, trace, snapshot, obs, visual, lookup):
    actor = isolated_effect(trace, snapshot, obs)
    variant, frame = pose.origin[:2]
    origin = bomb_phases.pose_origin(actor)
    expected = {"type": 4, "subtype": 0, "visible": True, "overlay_animation": "", "overlay_frame": -1}
    if (origin is None or not matches_json([*origin, actor.get("x"), actor.get("y")], list(pose.origin))
            or not matches_json({k: actor.get(k) for k in expected}, expected)):
        raise ReplayError("AL-ENU-01", "conflicting bomb absence origin or track")
    sprite = actor["sprite"]
    animations = visual.get("animations")
    spec = animations.get(sprite.lower()) if type(animations) is dict else None
    if type(spec) is not dict:
        raise ReplayError("AL-ENU-01", "unverified bomb animation resource")
    sheets, textures = spec.get("textures"), visual.get("textures")
    if (type(sheets) is not list or len(sheets) not in (2, 3) or type(textures) is not dict
            or not all(type(path) is str and type(textures.get(path)) is dict for path in sheets)
            or digest(canonical([spec, {path: textures[path] for path in sheets}])) != _RESOURCES[variant]):
        raise ReplayError("AL-SYS-02", "incomplete or changed bomb appearance resources")
    layers = lookup(sprite, "Appear", frame)
    if not pose.body:
        # Only the exact track with every layer absent is eligible. Missing
        # files, incomplete lookup and other unresolved results must fail.
        if (not matches_json(layers, {"status": "unresolved", "reason": "no_visible_layers", "layers": []})
                or any(g["source"] == 2 for g in snapshot["draw_groups"])):
            raise ReplayError("AL-ENU-01", "unverified absence of bomb layers")
        return
    sheet = bomb_phases.transparent_quad(trace, snapshot["draws"], pose.body, _CROP)
    if not matches_json(layers, {"status": "candidate", "reason": "static_layer_candidates",
                                 "layers": [{"sheet": sheet, "crop": list(_CROP)}]}):
        raise ReplayError("AL-ENU-01", "unverified transparent bomb track")


def _proof(mask, rgb):
    return int(mask.sum()), digest(mask.tobytes()), digest(rgb[mask].tobytes())


def measure(pose, trace, snapshot, obs, visual, lookup, replay):
    """Check all body, shadow and light edits and return the tutorial floor control."""
    _layers(pose, trace, snapshot, obs, visual, lookup)
    rgb = np.frombuffer(replay.model_rgb, np.uint8).reshape(480, 854, 3)

    def remove(*ids):
        mask = effect_mask(replay.ablate_primitives(*ids), "bomb absence")
        background = replay.without_primitives_rgb(*ids)
        if (type(background) is not bytes or len(background) != rgb.size
                or not np.array_equal(np.any(np.frombuffer(background, np.uint8).reshape(rgb.shape) != rgb,
                                             axis=2), mask)):
            raise ReplayError("AL-RPL-02", "inconsistent bomb absence background")
        return mask, background

    shadow, exposed = remove(_SHADOW)
    player, _ = remove(_RESIDENT)
    if (_proof(shadow, rgb) != pose.projection or _proof(player, rgb) != _PLAYER
            or tight_box(shadow) != tuple(2 * x for x in pose.shadow)
            or not np.all(rgb[shadow] < np.frombuffer(exposed, np.uint8).reshape(rgb.shape)[shadow])
            or (shadow & player).any() or not np.array_equal(remove(_SHADOW, _RESIDENT)[0], shadow | player)):
        raise ReplayError("AL-RPL-02", "unverified persistent shadow pair")
    empty = exposed
    if pose.body:
        if (effect_mask(replay.ablate("entity-2"), "bomb absence").any() or remove(_BODY)[0].any()
                or remove(_SHADOW, _BODY)[1] != exposed):
            raise ReplayError("AL-RPL-03", "unexpected bomb body contribution")
    elif pose.halo:
        halo, unlit = remove(_LIGHT)
        joint, empty = remove(_SHADOW, _LIGHT)
        if (_proof(halo, rgb) != pose.halo or digest(unlit) != _SHADOW_ONLY
                or not np.array_equal(joint, halo) or (shadow & ~halo).any()):
            raise ReplayError("AL-RPL-02", "unexpected bomb halo contribution")
    if digest(empty) != _EMPTY:
        raise ReplayError("AL-RPL-02", "bomb absence does not recover the empty control")
    return empty, pose.ink
