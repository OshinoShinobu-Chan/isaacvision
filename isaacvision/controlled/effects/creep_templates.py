"""Verify visible colors and RGB attribution for the measured dry-floor pools."""

import numpy as np

from isaacvision.dataset.replay import ReplayError
from isaacvision.dataset.views import creep_components

from ..io import canonical, digest
from ..replay.backend import primitive_id
from ..replay.draw_templates import draw_signatures
from ..replay.validation import isolated_effect, matches_json
from . import effect_volleys
from .creep_edits import POOL_KEYS
from .effect_stacks import POOL_CONTROL

_RULE = "AL-FX-04"
_EMPTY = "b41a6808b76d1ab400c284be82640bc3c75f619209f99d6a085eb77334845718"
_LOWER_POOL = "a2c9792ebfb1af38d9d2bd29159dbeb658a8709b9e3d3e8616b96c316214ddd2"
_LOWER_MATERIALS = "1d6cdec4182bdccdc5e80b62fb5ba3cb239851916f686a94c78dec7dda14475e"
_LOWER_SOURCES = "3027aa9b9bb26593e51060d699cbe45e66bb5f3e2130e76e1a23349c26074333"
# Per-source RGB support measured independently at these exact projections.
# The 54-pixel projections have fractional texel boundaries. Nearest resizing
# a PNG loses the actual rasterizer's boundary decisions. These templates
# only veto a displaced/occluded contribution; the RLE comes from replay.
_SUPPORT = {
    (54, 0): "d71dc002540656d8478f1dd37f73ce29aa429bc5ac7cb1e0e955dcc5a71b1b33",
    (64, 0): "b50a366a0901e010f8ce44a19a05a837a3edc09d25bd2cd721e8faaa3e214ce4",
    (54, 1): "7f108198b0fda6d63d149805a87535970cf25030d5ef72dc8e1832352c6d9355",
}
# The recorded subimages are shared by several animation positions. Require
# a measured phase as well as the independent ANM2 crop and UV check.
_PHASES = {(54, 0): (0, 17), (54, 1): (0, 17), (64, 0): (0, 2, 7)}
# Bounds on ALL final RGB samples outside the other layer. Only disjoint
# measured color ranges are allowed. A match still requires exact full-input
# comparison against all 13 Color/ColorOffsetIn alternatives.
_COLORS = {
    "red": ((120, 10, 10), (155, 19, 19)),
    "green": ((0, 95, 10), (22, 134, 19)),
    "yellow": ((184, 179, 9), (202, 192, 10)),
    "white": ((190, 187, 188), (244, 244, 246)),
    "black": ((5, 5, 5), (30, 20, 18)),
    "brown": ((123, 83, 0), (150, 98, 42)),
    "blue": ((120, 147, 181), (129, 158, 194)),
}
_OVERLAP = {
    ("red", "red"): ((134, 10, 12), (139, 10, 13)),
    ("red", "brown"): ((147, 81, 34), (153, 83, 36)),
    ("red", "green"): ((25, 92, 12), (26, 94, 13)),
}
_APPEARANCES = {
    54: dict(zip(POOL_KEYS[:7], ("red", "green", "yellow", "white", "black", "brown", "brown"), strict=True)),
    64: dict(zip(POOL_KEYS[7:], ("white", "black", "red", "green", "blue", "brown"), strict=True)),
}


def _require(condition, message):
    if not condition:
        raise ReplayError(_RULE, message)


def _within(pixels, limits):
    return bool(len(pixels) and np.all(pixels >= limits[0]) and np.all(pixels <= limits[1]))


def _color(pixels):
    matches = [kind for kind, bounds in _COLORS.items() if _within(pixels, bounds)]
    _require(len(pixels) >= 600 and len(matches) == 1, "unverified exclusive pool appearance")
    return matches[0]


def _owner(entry, i, side):
    """Use observation and sprite binding only to veto a contradictory source."""
    _require(type(entry) is dict and type(side) is int
             and all(type(entry.get(k)) is int for k in (
                 "type", "variant", "subtype", "layers", "animation_frame", "overlay_frame"))
             and entry["type"] == 1000 and entry["subtype"] == 0
             and entry["variant"] in (22, 23, 24, 25, 26, 44, 45, 46, 53, 54, 56, 94, 195)
             and entry.get("visible") is True and entry["layers"] == 1
             and entry.get("animation") == ("Blood04" if i == 0 else "Blood02")
             and entry["animation_frame"] in _PHASES.get((side, i), ())
             and entry.get("overlay_animation") == "" and entry["overlay_frame"] == -1,
             "unexpected pool source or animation")
    for key, expected in (("screen_x", 165 + 6.5 * i), ("screen_y", 113.5)):
        value = entry.get(key)
        _require(type(value) in (int, float) and abs(value - expected) < .001,
                 "pool projection disagrees with its marked origin")


def _palette(replay, index):
    address = primitive_id(5, index * 2, 2)
    owner = f"entity-{index + 2}"
    inventory = [(g.id, p.source_id, p.id, p.replacements) for g in replay.inventory for p in g.primitives
                 if g.id == owner or p.source_id == owner or p.id == address]
    _require(inventory == [(owner, owner, address, POOL_KEYS)], "incomplete or misbound pool palette")
    return address


def _mask(replay, indices):
    native, mask = replay.ablate(*(f"entity-{i + 2}" for i in indices))
    other, projected = replay.ablate_primitives(*(primitive_id(5, i * 2, 2) for i in indices))
    if (not all(isinstance(m, np.ndarray) and m.shape == (480, 854) and m.dtype == np.bool_
                and np.array_equal(m, mask) for m in (native, mask, other, projected))):
        raise ReplayError("AL-RPL-02", "pool source and triangle interventions disagree")
    return mask


def measure_lower_pool(trace, snapshot, materials, obs, replay, batch, *, volley=None, shots=()):
    """Check the dark lower floor independently of the brighter central pool.

    The independent shot-free photo has different rasterization and shading
    than the central pool. Neither its support nor its RGB bounds can be
    borrowed from the earlier 54px projection.
    """
    if volley is None:
        from ..capture.segment import draw_groups

        try:
            draws = snapshot["draws"]
            valid = (type(shots) is tuple and not shots and type(draws) is list
                     and digest(canonical(draw_signatures(trace, draws))) == POOL_CONTROL
                     and matches_json(draws, draw_groups(trace)))
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise ReplayError(_RULE, "unsupported lower pool control") from exc
        _require(valid, "unsupported lower pool control")
        effect_volleys.check_materials(materials, _LOWER_MATERIALS)
        actor = isolated_effect(trace, snapshot, obs)
    else:
        effect_volleys.check_control(volley, "creeps", trace, snapshot, materials, obs, shots)
        _require(volley.control == POOL_CONTROL and volley.clean == _LOWER_POOL, "changed lower pool control")
        actor = obs["entities"][1]
    expected = {
        "source": 2, "type": 1000, "variant": 22, "subtype": 0, "visible": True, "layers": 1,
        "animation": "Blood04", "animation_frame": 17, "overlay_animation": "", "overlay_frame": -1,
        "frame": 8, "sprite": "gfx/1000.022_Creep (Red).anm2", "x": 200., "y": 370.,
        "screen_x": 135.50001525879, "screen_y": 178.5, "vx": 0., "vy": 0.,
    }
    _require(matches_json({key: actor.get(key) for key in expected}, expected)
             and type(batch) is tuple and batch == ((54, "pool-0"),) and type(batch[0][0]) is int,
             "unverified lower pool source or palette")
    if volley is None:
        effect_volleys.check_observation(trace, obs, variant=22, shots=0, sources=_LOWER_SOURCES)
        clean, bare = replay.model_rgb, _EMPTY
    else:
        clean, bare = replay.without_primitives_rgb(*shots), volley.bare
    address = _palette(replay, 0)
    mask = _mask(replay, [0])
    without = replay.without_primitives_rgb(address)
    rgb = np.frombuffer(replay.model_rgb, np.uint8).reshape(480, 854, 3)
    pixels = rgb[mask]
    if (digest(clean) != _LOWER_POOL or digest(without) != bare
            or digest(replay.without_primitives_rgb(address, *shots)) != _EMPTY
            or not np.array_equal(np.any(rgb != np.frombuffer(without, np.uint8).reshape(rgb.shape), axis=2), mask)
            or not np.array_equal(np.frombuffer(clean, np.uint8).reshape(rgb.shape)[mask], pixels)):
        raise ReplayError("AL-RPL-02", "inconsistent lower pool controls")
    _require(digest(mask.tobytes()) == "56450df425ebd98046928b83c6b1870f7b28e0e9306724a3fe1cb4878bb5ade5"
             and digest(pixels.tobytes()) == "edb176d27c78ef420c76e473cab1eada950382ccdd47defb4af7f0bab01c8ef8"
             and _within(pixels, ((93, 14, 14), (110, 16, 15)))
             and replay.matching_candidates(address, "world", lambda image: image) == ("pool-0",),
             "unverified lower pool visible color or mask")
    return creep_components({"red": mask}, 854, 480)


def measure_pools(replay, obs, batch):
    """Measure a complete, already bound pool batch on this one restoration.

    Call only after the stack, unique sources, actual uploads and all ANM2
    layers are checked. Nonempty masks cannot by themselves establish color.
    """
    _require(type(batch) is tuple and len(batch) in (1, 2)
             and all(type(pair) is tuple and len(pair) == 2 and type(pair[0]) is int
                     and type(pair[1]) is str and pair[1] in _APPEARANCES.get(pair[0], {})
                     for pair in batch), "unsupported pool batch")
    entities = obs.get("entities") if type(obs) is dict else None
    _require(type(entities) is list and len(entities) == len(batch) + 1
             and all(type(e) is dict and type(e.get("source")) is int for e in entities)
             and {e["source"] for e in entities} == set(range(1, len(batch) + 2)),
             "incomplete pool inventory")
    entries = {e["source"]: e for e in entities}
    rgb = np.frombuffer(replay.model_rgb, np.uint8).reshape(480, 854, 3)
    masks = []
    for i, (side, _) in enumerate(batch):
        _owner(entries[i + 2], i, side)
        _palette(replay, i)
        mask = _mask(replay, [i])
        _require(digest(mask.tobytes()) == _SUPPORT.get((side, i)), "unverified pool visible support")
        masks.append(mask)

    overlap = masks[0] & masks[1] if len(batch) == 2 else np.zeros_like(masks[0])
    colors = []
    for i, (side, original) in enumerate(batch):
        color = _color(rgb[masks[i] & ~overlap])
        matches = replay.matching_candidates(primitive_id(5, i * 2, 2), "world", lambda image: image)
        _require(matches == (original,) and _APPEARANCES[side].get(original) == color,
                 "pool color disagrees with the complete rendered input")
        colors.append(color)

    if len(batch) == 2:
        limits = _OVERLAP.get(tuple(colors))
        _require(limits is not None and overlap.sum() == 819 and _within(rgb[overlap], limits),
                 "unverified pool overlap")
        joint = _mask(replay, [0, 1])
        _require(np.array_equal(joint, masks[0] | masks[1]), "unexplained joint pool contribution")
        if colors[0] == colors[1]:
            return creep_components({colors[0]: joint}, 854, 480)
    # Preserve a translucent pixel in both colors when both edits affect it.
    return creep_components(dict(zip(colors, masks, strict=True)), 854, 480)
