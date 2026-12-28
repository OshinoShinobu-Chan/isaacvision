"""Isolate the Stomp warning in six measured, empty-room compositions.

The v1.7.9b effect created at FUN_00776b80:316-326 has an independent
shadow track. In the measured poses both leg quads are transparent. The
game batches the warning with the player's persistent shadow, outside the
tagged leg draw. Neither the actor observation nor the shared shadow.png
upload identifies a visible warning on its own.
"""

from dataclasses import dataclass

import numpy as np

from isaacvision.dataset.replay import ReplayError
from isaacvision.dataset.views import tight_box

from ..capture.graphics import records
from ..io import canonical, digest
from ..replay.draw_templates import draw_signatures
from ..replay.materials import rectangles
from ..replay.validation import effect_mask, isolated_effect, matches_json

LEG = "gfx/bosses/classic/boss_054_momleg.png"
_SPRITE = "gfx/1000.029_Mom Foot Stomp.anm2"
_MATERIALS = "11e243a153a3c5228517a244d7a9617d1c8f76e4b9b6a6c55aa7a56808ad0e2d"
_UPLOAD = "2f9320c0c193ecb097b2139014683c76226f4f6ea5a0beacf28226f7fac5c5f4"
_EMPTY = "b41a6808b76d1ab400c284be82640bc3c75f619209f99d6a085eb77334845718"
_WARNING, _PLAYER = "d0-t0-n2", "d0-t2-n2"
_BODY = ("d11-t0-n2", "d11-t2-n2")
_CROP = (176, 167, 320, 176)


@dataclass(frozen=True)
class _Pose:
    frame: int
    # Position on the 427x240 shadow target, before the composite.
    quad: tuple[int, int, int, int]
    mask: str
    color: str


# Full 26-draw stacks include both quads' UV, depth, color, interpolation
# and the exact composition of all world, lighting, player and HUD layers.
LANDING_STACKS = {
    "90909ea59f47216e105157e68caf4ac1d4575944c7e4b15d15fb3f662b3c1879": _Pose(
        0, (264, 174, 328, 206),
        "486fdf0358ffb1a65fce6c8afd9d6bfdce5cd6117d220166f8d305557bd4b74e",
        "300fbf6bff43c93ce6ef9ceec5657b2c9261fb6f2c42b75dc2aa2e984ac960fd"),
    "c7dbad17d8232bc517b758eb08887b74d6a1d383c592c2c3f88af5e45925f218": _Pose(
        8, (262, 173, 330, 207),
        "13dbee30bd820636032bbbe924a3c9c7e1169c969f3d391bd1a11ba41d2b9c64",
        "534e5e1adc1e5bbb945c6703d1215bff1ded0d98025dbb5ed846b678434334ff"),
    "1e21e25cef59966cd324861598666e0e1c24b8bf59ceba9712081ec96a4c1a1b": _Pose(
        16, (260, 172, 332, 208),
        "4db78f930c2ffefa42c7c24eea22513973cab955cf2941c71b540cbadafe50fe",
        "f9be2d17463d7a90c5c2d825611c97db1c77f17beea576ac9429a11c2d0d9b56"),
    "0ab0f3b09415905d00904f221c9ac5691cf3770183f889813d3406cc96243edd": _Pose(
        8, (106, 173, 174, 207),
        "23d7f7a5a501f9214ef1223e8368fb22dc081eb6075b12994132140b38746856",
        "810d87c5672710aae980807829e404a3fece9d1a68080714808311f9617e4729"),
    # The next pose has the same right-hand warning mask but visible leg pixels.
    "e62cbc3b2788e3a1abcbe66643ce5bda287a5abb82928a6d3e4169edc34f3bfb": _Pose(
        25, (258, 171, 334, 209),
        "75715e1fa9e42620e3887147bc24ac81602654e182aac7f762c5cbefe63abbd7",
        "ad206f4723fb5a69cbf35f3f516687fd8fc426a561f2267e115834cac057ce58"),
    "bcbaf1c4fcd2a2ca0eb0901ce524133931a347904ae31ffb314c141e397807f0": _Pose(
        25, (102, 171, 178, 209),
        "41a9586a264d0ed921f197e6aa2349ea0baf2a97925abaa7eb80b9191ac15502",
        "ceba1ea9a9e4a378b1be408e483df11314f691e1ae5fd65e435904f8cb7526f6"),
}


def stack(trace, draws):
    """Return a pose only for an exact draw sequence, without using entity IDs."""
    try:
        if len(draws) == 26 and draws[11]["samplers"].get("0", {}).get("rgba_sha256") == _UPLOAD:
            return LANDING_STACKS.get(digest(canonical(draw_signatures(trace, draws))))
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ReplayError("AL-SCR-01", "invalid stomp stack") from exc
    return None


def match(trace, snapshot, materials):
    """Bind the full material inventory before permitting this screen layout."""
    pose = stack(trace, snapshot["draws"])
    if (pose is None or type(materials.get("draws")) is not list
            or digest(canonical(materials["draws"])) != _MATERIALS):
        raise ReplayError("AL-SCR-01", "unverified stomp stack")
    return pose


def actor_matches(pose, actor):
    """Use observations to veto contradicted poses, never to choose a class."""
    left = pose.quad[0] + pose.quad[2] == 280
    expected = {"source": 2, "type": 1000, "variant": 29, "subtype": 0, "sprite": _SPRITE,
                "layers": 3, "animation": "Stomp", "animation_frame": pose.frame, "frame": pose.frame,
                "visible": True, "overlay_animation": "", "overlay_frame": -1,
                "vx": 0., "vy": 0., "x": 200. if left else 440., "y": 370.,
                "screen_x": 135.50001525879 if left else 291.5, "screen_y": 178.5}
    return type(actor) is dict and matches_json({k: actor.get(k) for k in expected}, expected)


def _layers(trace, snapshot, pose, obs, lookup, uploads, *, volley=None):
    actor = isolated_effect(trace, snapshot, obs) if volley is None else obs["entities"][1]
    address = 11 if volley is None else 12
    offset = 0 if volley is None else volley.shots
    layers = lookup(_SPRITE, "Stomp", pose.frame)
    if (not actor_matches(pose, actor)
            or layers.get("status") != "candidate"
            or not matches_json(layers.get("layers"), [
                {"sheet": LEG, "crop": list(_CROP)}, {"sheet": LEG, "crop": list(_CROP)},
                {"sheet": "gfx/shadow.png", "crop": [0, 0, 128, 64]}])
            or uploads.get((256, 256, _UPLOAD)) != [LEG]):
        raise ReplayError("AL-ENU-01", "unverified stomp source or layers")
    tex = snapshot["draws"][address]["samplers"]["0"]["texture"]
    raw, arrays = None, []
    for kind, data in records(trace):
        if kind == "texture" and data[0] == tex:
            raw = data[-1]
        elif kind == "draw":
            arrays.append(data[2])
    # The ordinary atlas checker rejects these out-of-bounds body UVs.
    # Both identically sampled quads clamp to transparent texels, including
    # the last column. Never relax that checker for other uploads or UVs.
    if (not raw or digest(raw) != _UPLOAD
            or np.frombuffer(raw, np.uint8).reshape(256, 256, 4)[167:176, 176:, 3].any()
            or rectangles(arrays[address][2], 2, (256, 256)) != [_CROP, _CROP]
            or rectangles(arrays[0][2], 2, (128, 64)) !=
            [(0, 0, 120, 49)] * offset + [(0, 0, 128, 64), (0, 0, 120, 49)]
            or rectangles(arrays[0][0], 3, (1, 1))[offset:] != [pose.quad, (204, 181, 223, 189)]):
        raise ReplayError("AL-FX-05", "unverified stomp crops or shadow pass")


def _mask(pair):
    return effect_mask(pair, "stomp")


def measure(trace, snapshot, materials, obs, lookup, uploads, replay, *, volley=None, shots=()):
    """Prove the visible warning apart from every persistent shadow and both leg layers."""
    if volley is None:
        if type(shots) is not tuple or shots:
            raise ReplayError("AL-ENU-01", "unexpected stomp projectile controls")
        pose = match(trace, snapshot, materials)
        body, warning, shadow = _BODY, _WARNING, _PLAYER
    else:
        from . import effect_volleys

        effect_volleys.check_control(volley, "landing_shadows", trace, snapshot, materials, obs, shots)
        pose = LANDING_STACKS.get(volley.control)
        if pose is None or pose.frame != volley.tick or volley.variant != 29:
            raise ReplayError("AL-FX-05", "unverified static stomp control")
        body = ("d12-t0-n2", "d12-t2-n2")
        warning, shadow = f"d0-t{2 * volley.shots}-n2", f"d0-t{2 * volley.shots + 2}-n2"
    _layers(trace, snapshot, pose, obs, lookup, uploads, volley=volley)
    if (_mask(replay.ablate("entity-2")).any()
            or any(_mask(replay.ablate_primitives(key)).any() for key in body)
            or replay.without_primitives_rgb(*body) != replay.model_rgb):
        raise ReplayError("AL-RPL-03", "unexpected visible stomp body")
    mask = _mask(replay.ablate_primitives(warning))
    player = _mask(replay.ablate_primitives(shadow))
    rgb = np.frombuffer(replay.model_rgb, np.uint8).reshape(480, 854, 3)
    empty = replay.without_primitives_rgb(warning)
    original = np.frombuffer(empty, np.uint8).reshape(rgb.shape)
    if shots and (digest(replay.without_primitives_rgb(*shots)) != volley.clean
                  or digest(replay.without_primitives_rgb(warning, *body, *shots)) != _EMPTY):
        raise ReplayError("AL-RPL-02", "inconsistent stomp volley controls")
    if (digest(mask.tobytes()) != pose.mask or digest(rgb[mask].tobytes()) != pose.color
            or digest(player.tobytes()) != "ecf7b576b612bbcdca534c400f42a634fc38d651e321dfdcb8689cd77e2667c6"
            or (mask & player).any() or not np.all(rgb[mask] < original[mask])
            or not np.array_equal(np.any(rgb != original, axis=2), mask)
            or not np.array_equal(_mask(replay.ablate_primitives(warning, *body)), mask)
            or not np.array_equal(_mask(replay.ablate_primitives(warning, shadow)), mask | player)
            or digest(empty) != (volley.bare if shots else _EMPTY)
            or replay.without_primitives_rgb(warning, *body) != empty):
        raise ReplayError("AL-RPL-02", "unverified joint stomp ablation or empty control")
    return tight_box(mask)
