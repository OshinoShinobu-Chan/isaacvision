"""Measured static reticles with a separate light pass on Linux v1.7.9b.

FUN_005e9810:775-789 and FUN_005b79c0:2492-2511 cover the two target
actors. Only the visible body is present in these Idle and Blink poses.
The shared Line track has no projection here. No source, allegiance or
subsequent attack is inferred.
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

LAYOUT = (15, 11, 13)
BODY = "d12-t0-n2"
_LIGHT = "d4-t0-n2"
_EMPTY = "b41a6808b76d1ab400c284be82640bc3c75f619209f99d6a085eb77334845718"
_TRACKS = {
    30: ("gfx/1000.030_Dr. Fetus Target.anm2",
         "1744dfc09c7135781bdefbd1dfa80774dd9300af7bd43838cfdaa2ff1b506ce3",
         "30a3dd3ecb6e6f4b60c07def35ec43f36c5d96e657999ae18905fb1782909957"),
    153: ("gfx/1000.153_occult target.anm2",
          "031123a70ffd73b6e684ba0a5d04548b19dd2228e0c887b35157ec9da1c6107b",
          "694b6da6809e2edd5cce884ccb703ccfb79870868ce2abf57bf9e10673244703"),
}
# Each key binds all 27 draws, including clears, shaders, attributes, tint,
# upload bytes, depth, shadow pass, light pass and all following transfers.
_STACKS = {
    "a6f27c9d6425d68369cf64b2480d12ee3631ba0d1665d9357e7972e7956990aa": (30, 551, 0),
    "86849dbb7d967b258d3486410526f5d4fd8b1c7d55dd97bece7cb48557773011": (153, 551, 0),
    "134e12150ced8039fcbcf4d725dd1ebb30f4823cc558bc517f2e2515a5393d8d": (30, 551, 8),
    "d769767820e440d4411c36eca0a03d1dbf75385a5ca342842065cf2980d275f5": (153, 551, 8),
    "4ab4cf78e04e3ad68c1f423ce3efe78b81bb71657d5a3c46948b4a1516128f24": (30, 239, 8),
    "1a2c26ea0cedf588bee2cdf1b7eb0cc2455637cafa4dd05117b3b17d9b7256fa": (153, 239, 8),
    "c462041267bb65dbdf95c9805c819d9e71c21696a0c8e5ae901a63063a5b2572": (30, 239, 0),
    "4ecc7f326494824e8daef74ca35d0a91d218716701e47402c3bd15a7bb93843c": (153, 239, 0),
}
# Light mask, RGB with the sprite removed, and final lit tutorial strokes.
_LIGHTS = {
    551: ("7271b6f0088a9e9620bd66daaa57cd48c39c9d999b57e2e27ccc111edb726ed2",
          "7810d95dfdbc84ecb5614800837be679a4adfb37f4ce7f9dfd801cec44cf82d0",
          "eb4165a520b13f9129cddade65df012b75cd8caa355a14af113df4cb100b2cdf"),
    239: ("c55786eb43f1f8a4f06fd6382cba52b1dcf66894ec98ba767532c3c7a483c483",
          "170a218e7deefe14cd07fa8188e6987382acdeabab9c7a7225fbe0a9c789bdab",
          "b51f5ffe2a537abd312bdc8af7c1bc423112a764f7de6e5b2f50a0d75dc7402e"),
}
_COLORS = {
    (30, 551, 0): "72d2593a0e108e888c9ec7ea62b0faa2de16767b821ad855711cf4b7d98697ca",
    (153, 551, 0): "57776b2f12db5cb1b28fa13c01b15c3431ed8e35cc3fd834d70fa663fa13148f",
    (30, 551, 8): "4ce225fc67b846935487ea606564ce9153d45ddb7244ce33ff38e99410771663",
    (153, 551, 8): "2fdbbe9b625dcca5c3c9efad6cffc80ba4b75e27e848533b544debb7b004e60f",
    (30, 239, 8): "4ce225fc67b846935487ea606564ce9153d45ddb7244ce33ff38e99410771663",
    (153, 239, 8): "af27f241842d19f87c11fc862c8a61c43ed4125be198d588c359fc11734aa61e",
    (30, 239, 0): "72d2593a0e108e888c9ec7ea62b0faa2de16767b821ad855711cf4b7d98697ca",
    (153, 239, 0): "bf1043159b89a7347082074162acf975b0d98c02a34ae40f84cb2152aef037f2",
}


@dataclass(frozen=True)
class _Reticle:
    box: tuple[int, int, int, int]
    unlit: bytes
    stroke_rgb: str


def body_upload(draws, *, draw=12):
    """Identify the original whole upload, without authorizing any semantic label."""
    if (type(draw) is not int or draw not in (12, 13) or type(draws) is not list
            or len(draws) != draw + 15 or type(draws[draw]) is not dict):
        return None
    entry = draws[draw]
    samplers = entry.get("samplers")
    if (entry.get("id") != f"draw-{draw}" or not matches_json(entry.get("triangles"), 2)
            or type(samplers) is not dict or samplers.keys() != {"0"}):
        return None
    source = samplers["0"]
    if (type(source) is not dict or not matches_json(source.get("width"), 32)
            or not matches_json(source.get("height"), 32)
            or not any(source.get("rgba_sha256") == row[1] for row in _TRACKS.values())):
        return None
    return source["rgba_sha256"]


def stack(trace, draws):
    """Recognize a complete draw stack independently of any observations."""
    try:
        if len(draws) == 27:
            key = digest(canonical(draw_signatures(trace, draws)))
            if key in _STACKS:
                return _STACKS[key]
    except (KeyError, TypeError, ValueError) as exc:
        raise ReplayError("AL-SCR-01", "invalid target stack") from exc
    raise ReplayError("AL-SCR-01", "unverified target stack")


def match(trace, snapshot, materials):
    """Bind both light producers and the body to the actual material inventory."""
    pose = stack(trace, snapshot["draws"])
    if type(materials.get("draws")) is not list or digest(canonical(materials["draws"])) != _TRACKS[pose[0]][2]:
        raise ReplayError("AL-SCR-01", "unverified target materials")
    return pose


def _support(trace, snapshot, pose, obs, *, volley=None):
    variant, left, frame = pose
    sprite, upload, _ = _TRACKS[variant]
    actor = {"source": 2, "type": 1000, "variant": variant, "subtype": 0, "sprite": sprite,
             "layers": 2, "animation": "Blink" if frame else "Idle", "animation_frame": int(bool(frame)),
             "frame": frame, "visible": True, "overlay_animation": "", "overlay_frame": -1,
             "vx": 0., "vy": 0., "x": 440. if left == 551 else 200., "y": 370.,
             "screen_x": 291.5 if left == 551 else 135.50001525879, "screen_y": 178.5}
    address = 12 if volley is None else 13
    effect = isolated_effect(trace, snapshot, obs) if volley is None else obs["entities"][1]
    if not matches_json({k: effect.get(k) for k in actor}, actor):
        raise ReplayError("AL-ENU-01", "unexpected target source or pose")
    sampler = snapshot["draws"][address]["samplers"]["0"]
    data, arrays = None, []
    for kind, args in records(trace):
        if kind == "texture" and args[0] == sampler["texture"]:
            data = args[-1]
        if kind == "draw":
            arrays.append(args[2])
    if (data is None or len(data) != 32 * 32 * 4 or digest(data) != upload
            or sampler.get("rgba_sha256") != upload
            or rectangles(arrays[address][0], 3, (2, 2)) != [(left, 325, left + 64, 389)]
            or rectangles(arrays[address][2], 2, (32, 32)) != [(0, 0, 32, 32)]):
        raise ReplayError("AL-IND-01", "unverified reticle upload or projection")
    alpha = np.frombuffer(data, np.uint8).reshape(32, 32, 4)[:, :, 3]
    support = np.zeros((480, 854), np.bool_)
    support[325:389, left:left + 64] = (alpha == 255).repeat(2, axis=0).repeat(2, axis=1)
    return support


def _mask(pair):
    return effect_mask(pair, "target")


def measure(trace, snapshot, materials, obs, replay, *, volley=None, shots=()):
    """Separate the actor from its halo, recovering the actual empty control."""
    if volley is None:
        if type(shots) is not tuple or shots:
            raise ReplayError("AL-ENU-01", "unexpected target projectile controls")
        pose = match(trace, snapshot, materials)
        address = BODY
    else:
        from . import effect_volleys

        effect_volleys.check_control(volley, "indicator", trace, snapshot, materials, obs, shots)
        pose = _STACKS.get(volley.control)
        if not pose or pose[0] != volley.variant or pose[2] != volley.tick:
            raise ReplayError("AL-IND-01", "unverified static reticle control")
        address = "d13-t0-n2"
    support = _support(trace, snapshot, pose, obs, volley=volley)
    body = _mask(replay.ablate_primitives(address))
    rgb = np.frombuffer(replay.model_rgb, np.uint8).reshape(480, 854, 3)
    if (not np.array_equal(body, support) or digest(rgb[body].tobytes()) != _COLORS[pose]
            or not np.array_equal(body, _mask(replay.ablate("entity-2")))):
        raise ReplayError("AL-RPL-03", "incomplete visible target")
    halo, background, strokes = _LIGHTS[pose[1]]
    light = _mask(replay.ablate_primitives(_LIGHT))
    joint = _mask(replay.ablate_primitives(_LIGHT, address))
    unlit = replay.without_primitives_rgb(_LIGHT)
    if shots:
        # A shot may cross the halo. Compare the complete reference light
        # support only after removing all shots *and* their personal shadows.
        clean = replay.without_primitives_rgb(*shots)
        dim = replay.without_primitives_rgb(_LIGHT, *shots)
        baseline = np.frombuffer(clean, np.uint8).reshape(rgb.shape)
        clean_light = np.any(baseline != np.frombuffer(dim, np.uint8).reshape(rgb.shape), axis=2)
        if (digest(clean) != volley.clean or not np.array_equal(baseline[body], rgb[body])
                or digest(replay.without_primitives_rgb(_LIGHT, address)) != volley.bare):
            raise ReplayError("AL-RPL-02", "inconsistent target volley controls")
    else:
        clean_light = light
    if (digest(clean_light.tobytes()) != halo or not light.any() or not np.array_equal(joint, light | body)
            or digest(replay.without_primitives_rgb(address, *shots)) != background
            or digest(replay.without_primitives_rgb(_LIGHT, address, *shots)) != _EMPTY
            or not np.array_equal(np.any(np.frombuffer(unlit, np.uint8).reshape(rgb.shape) != rgb, axis=2), light)):
        raise ReplayError("AL-RPL-02", "inconsistent target light or empty control")
    return _Reticle(tight_box(body), unlit, strokes)
