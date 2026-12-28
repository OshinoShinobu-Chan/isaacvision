"""Verify the three fixed HUD charge bars in controlled frame ``hud-11`` 5.

Only the measured composition is accepted: the primary active-item bar
(draw 31), the secondary active-item bar (draw 29) and pocket slot 0
(draw 33).  Each draw must contain exactly the three original quads emitted
by ``FUN_008fc950``: ``BarEmpty``, one ``BarFull`` fill slice and the
``BarOverlay`` maximum-charge grid.  The charge fill and maximum charge are
read from the verified UV projection, never from game inventory or an
internal charge field.  Each original primitive is additionally ablated and
its changed pixels are checked against the authoritative HUD crop for that
slot.  No other frame, draw layout or charge-bar appearance is claimed;
``inspect_mixed_bars`` extends the same checks to six mixed HUDs with five
``(len(draws), last heart draw)`` keys.  A maximum-charge-one
overlay is reported only as the visible atlas geometry value, never as a
claim about visible ticks.
"""

from __future__ import annotations

import struct
from fractions import Fraction

import numpy as np

from isaacvision.dataset.replay import ReplayError
from isaacvision.dataset.views import FRAME_HEIGHT, FRAME_WIDTH, hud_crop_index

from ..capture.graphics import records
from ..io import digest
from ..replay.backend import primitive_id
from ..replay.materials import SPRITE_SHADER, rectangles
from ..room.floor import FLOOR_ROOM_TRANSFORM
from .hud_composite import verify_stack

CHARGE_RULE = "AL-HUD-02"
_WIDTH = FRAME_WIDTH
_HEIGHT = FRAME_HEIGHT
_UPLOAD_SIZE = (128, 64)
# SHA-256 of the captured, padded RGBA upload of gfx/ui/ui_chargebar.png.
_UPLOAD_SHA256 = "9b15273212a6365a79a8c5fa307e0ac5c31c7707c6be37e38ba172a9904f4407"
_STATE = (1, 0, 0, 854, 480, 1, 771, 1, 771, 1028, 516, 516, 1, 1, 1, 1)
_ATTRIBUTES = frozenset({
    b"Position", b"Color", b"TexCoord", b"ColorizeIn", b"ColorOffsetIn",
    b"TextureSize", b"PixelationAmount", b"ClipPlane",
})
# BarOverlay cell in ui_chargebar.anm2 -> maximum charge.  FUN_008fc950:
# 745-769 selects the animation from the item's maximum charge.
_OVERLAYS = {
    (48, 32, 64, 64): 1,
    (32, 32, 48, 64): 2,
    (16, 32, 32, 64): 3,
    (0, 32, 16, 64): 4,
    (64, 0, 80, 32): 5,
    (48, 0, 64, 32): 6,
    (64, 32, 80, 64): 8,
    (32, 0, 48, 32): 12,
}
# FUN_008fc950:796/818/847/867/890/916/938 computes the BarFull top row as
# (1 - fill) * 23 + 3, so zero fill is row 26 and full fill is row 3.
_ZERO_FILL_ROW = 26
_FULL_ROW = 3
BAR_TARGETS = {
    "primary": {
        "draw": 31,
        "bar": (100, 26, 132, 90),
        "full_top": _ZERO_FILL_ROW,
        "overlay": (0, 32, 16, 64),
        "max_charge": 4,
        "crop": ("active_items_top_left", "active_primary"),
    },
    "secondary": {
        "draw": 29,
        "bar": (20, 25, 36, 57),
        "full_top": _ZERO_FILL_ROW,
        "overlay": (32, 32, 48, 64),
        "max_charge": 2,
        "crop": ("active_items_top_left", "active_secondary"),
    },
    "pocket_slot_0": {
        "draw": 33,
        "bar": (802, 410, 834, 474),
        "full_top": _FULL_ROW,
        "overlay": (0, 32, 16, 64),
        "max_charge": 4,
        "crop": ("pocket", "pocket_slot_0"),
    },
}
_OVERLAY_UV = {value: uv for uv, value in _OVERLAYS.items()}


def _mixed_spec(name, draw, full_top, *, max_charge=None, max_charges=None):
    base = BAR_TARGETS[name]
    spec = {"draw": draw, "bar": base["bar"], "full_top": full_top,
            "crop": base["crop"]}
    if max_charge is not None:
        spec["max_charge"] = max_charge
    else:
        spec["max_charges"] = max_charges
    return spec


# Complete measured mixed-HUD bar layouts keyed by (len(draws), last heart draw).
# Only slots present in the selected layout are parsed, proved and returned.
MIXED_LAYOUTS = {
    (41, 32): {
        "specs": {
            "primary": _mixed_spec("primary", 35, _ZERO_FILL_ROW, max_charge=2),
            "pocket_slot_0": _mixed_spec("pocket_slot_0", 38, _FULL_ROW, max_charge=3),
        },
    },
    (39, 29): {
        "specs": {
            "primary": _mixed_spec("primary", 33, _ZERO_FILL_ROW, max_charges=(2, 4)),
            "secondary": _mixed_spec("secondary", 31, _ZERO_FILL_ROW, max_charges=(4, 6)),
            "pocket_slot_0": _mixed_spec("pocket_slot_0", 36, _FULL_ROW, max_charges=(3, 4)),
        },
        "pairs": ((2, 6, 4), (4, 4, 3)),
    },
    (40, 29): {
        "specs": {
            "primary": _mixed_spec("primary", 33, _ZERO_FILL_ROW, max_charge=4),
            "secondary": _mixed_spec("secondary", 31, _ZERO_FILL_ROW, max_charge=4),
            "pocket_slot_0": _mixed_spec("pocket_slot_0", 37, _FULL_ROW, max_charge=1),
        },
    },
    (44, 34): {
        "specs": {
            "primary": _mixed_spec("primary", 38, _ZERO_FILL_ROW, max_charge=2),
            "secondary": _mixed_spec("secondary", 36, _ZERO_FILL_ROW, max_charge=6),
            "pocket_slot_0": _mixed_spec("pocket_slot_0", 41, _FULL_ROW, max_charge=1),
        },
    },
    (42, 32): {
        "specs": {
            "primary": _mixed_spec("primary", 36, _ZERO_FILL_ROW, max_charge=3),
            "secondary": _mixed_spec("secondary", 34, _ZERO_FILL_ROW, max_charge=4),
        },
    },
}


def _require(condition, reason):
    if not condition:
        raise ReplayError(CHARGE_RULE, reason)


def _crops(uid, specs=None):
    """Resolve the authoritative 480p-v1 HUD crops for the requested slots."""
    if specs is None:
        specs = BAR_TARGETS
    result = {}
    for name, spec in specs.items():
        region, slot = spec["crop"]
        try:
            crop = hud_crop_index(uid, region, slot)
            left, top, right, bottom = crop["roi_px"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ReplayError(CHARGE_RULE, "invalid authoritative HUD crop") from exc
        _require(
            all(type(edge) is int for edge in (left, top, right, bottom))
            and 0 <= left < right <= _WIDTH and 0 <= top < bottom <= _HEIGHT,
            f"invalid authoritative HUD crop: {name}",
        )
        result[name] = (left, top, right, bottom)
    return result


def _constant(arrays, slots, name, values, vertices):
    """Require one constant vertex attribute across every recorded vertex."""
    data = (len(values), 0x1406, 0, struct.pack(f"<{len(values)}f", *values) * vertices)
    _require(arrays.get(slots.get(name)) == data,
             "unverified charge-bar attribute: " + name.decode("ascii"))


def _prove_maximum_one_tile(payload, spec, scale):
    """Prove the maximum-charge-one overlay only repeats the empty outline."""
    _require(
        type(payload) is bytes
        and len(payload) == _UPLOAD_SIZE[0] * _UPLOAD_SIZE[1] * 4,
        "unverified maximum-charge-one texture",
    )
    texture = np.frombuffer(payload, dtype=np.uint8).reshape(
        _UPLOAD_SIZE[1], _UPLOAD_SIZE[0], 4)
    outline = np.array((8, 0, 0, 255), dtype=np.uint8)
    clear = np.array((0, 0, 0, 0), dtype=np.uint8)
    empty = texture[0:32, 0:16]
    overlay = texture[32:64, 48:64]
    full_top = spec["full_top"]
    full = texture[full_top:32, 16:32]
    opaque = np.all(overlay == outline, axis=2)
    transparent = np.all(overlay == clear, axis=2)
    _require(
        bool(np.all(opaque | transparent)) and int(opaque.sum()) == 70,
        "unverified maximum-charge-one overlay tile",
    )
    _require(
        np.array_equal(opaque, np.all(empty == outline, axis=2)),
        "maximum-charge-one overlay differs from empty outline",
    )
    _require(
        not bool(opaque[4:25, 5:9].any()),
        "maximum-charge-one overlay has separator ticks",
    )
    for row, column in zip(*np.where(opaque)):
        if row >= full_top:
            _require(
                tuple(int(value) for value in full[row - full_top, column])
                == (8, 0, 0, 255),
                "maximum-charge-one overlay differs from full fill",
            )
    _require(scale in (1, 2), "unsupported maximum-charge-one geometry")


def parse_bars(trace, draws, specs=None, pairs=None):
    """Bind the requested charge draws to their exact trace geometry."""
    if specs is None:
        specs = BAR_TARGETS
    _require(type(trace) is bytes, "invalid trace bytes")
    _require(isinstance(draws, list), "invalid draw inventory")
    by_draw = {spec["draw"]: (name, spec) for name, spec in specs.items()}
    _require(len(draws) > max(by_draw), "incomplete draw inventory")

    programs = {}
    textures = {}
    layers = {}
    locked_uploads = set()
    locked_payloads = {}
    current_state = None
    uniforms = []
    samplers = {}
    draw_number = -1

    try:
        stream = records(trace)
        for kind, args in stream:
            if kind == "program":
                pid, shaders, attributes = args
                _require(pid not in programs, "redefined charge-bar program")
                slots = {}
                for slot, name in attributes:
                    _require(name not in slots and slot not in slots.values(),
                             "ambiguous charge-bar program attributes")
                    slots[name] = slot
                programs[pid] = (
                    tuple((stage, digest(raw)) for stage, raw in shaders), slots)
            elif kind == "texture":
                uid, width, height, *rest = args
                payload = rest[-1]
                _require(uid not in textures, "redefined charge-bar texture")
                sha = digest(payload) if payload is not None else None
                textures[uid] = (width, height, sha)
                if sha == _UPLOAD_SHA256:
                    _require((width, height) == _UPLOAD_SIZE,
                             "unexpected charge-bar upload dimensions")
                    locked_uploads.add(uid)
                    locked_payloads[uid] = payload
            elif kind == "state":
                current_state = tuple(args)
                uniforms = []
                samplers = {}
            elif kind == "uniform":
                pid, datatype, name, value = args
                uniforms.append((pid, datatype, name, value))
                if datatype == 0x8B5E:
                    _require(len(value) >= 8, "invalid sampler uniform")
                    unit, texture = struct.unpack_from("<II", value, 0)
                    _require(unit not in samplers, "duplicate charge-bar sampler")
                    samplers[unit] = (pid, name, texture)
            elif kind == "draw":
                draw_number += 1
                pid, vertices, arrays = args
                if draw_number not in by_draw:
                    if any(binding[2] in locked_uploads for binding in samplers.values()):
                        raise ReplayError(CHARGE_RULE, "unexpected extra charge-bar draw")
                    continue
                name, spec = by_draw[draw_number]
                _require(name not in layers, "duplicate charge-bar draw")
                _require(draw_number < len(draws) and type(draws[draw_number]) is dict,
                         "missing charge-bar draw entry")
                entry = draws[draw_number]
                _require(entry.get("triangles") == 6 and vertices == 18,
                         f"incomplete or extra charge-bar primitives: {name}")
                _require(entry.get("program") == pid,
                         f"charge-bar program differs from draw inventory: {name}")
                _require(current_state is not None and len(current_state) == 18
                         and current_state[0] == entry.get("target")
                         and current_state[1:17] == _STATE,
                         f"unverified charge-bar state or target: {name}")
                _require(all(u[0] == pid for u in uniforms),
                         f"charge-bar uniform from another program: {name}")
                transforms = [
                    u for u in uniforms
                    if u[2] == b"Transform" and u[1] == 0x8B5C
                ]
                sampler_uniforms = [
                    u for u in uniforms
                    if u[2] == b"Texture0" and u[1] == 0x8B5E
                ]
                _require(len(uniforms) == 2 and len(sampler_uniforms) == 1,
                         f"unknown charge-bar uniform: {name}")
                _require(
                    len(transforms) == 1 and len(transforms[0][3]) == 64
                    and struct.unpack("<16f", transforms[0][3]) == FLOOR_ROOM_TRANSFORM,
                    f"unverified charge-bar projection: {name}",
                )
                _require(set(samplers) == {0},
                         f"unexpected charge-bar sampler bindings: {name}")
                sampler_pid, sampler_name, texture_id = samplers[0]
                _require(sampler_pid == pid and sampler_name == b"Texture0"
                         and texture_id in textures,
                         f"missing charge-bar texture binding: {name}")
                width, height, sha = textures[texture_id]
                _require((width, height) == _UPLOAD_SIZE and sha == _UPLOAD_SHA256,
                         f"unverified charge-bar texture upload: {name}")
                snapshot_samplers = entry.get("samplers")
                _require(type(snapshot_samplers) is dict
                         and set(snapshot_samplers) == {"0"}
                         and type(snapshot_samplers["0"]) is dict,
                         f"incomplete charge-bar sampler inventory: {name}")
                sampler = snapshot_samplers["0"]
                _require(
                    sampler.get("texture") == texture_id
                    and sampler.get("width") == width
                    and sampler.get("height") == height
                    and sampler.get("rgba_sha256") == sha,
                    f"charge-bar sampler differs from upload: {name}",
                )

                _require(pid in programs, f"unknown charge-bar program: {name}")
                shaders, slots = programs[pid]
                _require(
                    tuple(stage for stage, _ in shaders) == (0x8B31, 0x8B30)
                    and tuple(value for _, value in shaders) == SPRITE_SHADER
                    and frozenset(slots) == _ATTRIBUTES,
                    f"unverified charge-bar shader: {name}",
                )
                _require(set(arrays) == set(slots.values()),
                         f"unknown charge-bar vertex attribute: {name}")
                _constant(arrays, slots, b"Color", (1., 1., 1., 1.), vertices)
                _constant(arrays, slots, b"ColorizeIn", (0., 0., 0., 0.), vertices)
                _constant(arrays, slots, b"ColorOffsetIn", (0., 0., 0.), vertices)
                _constant(arrays, slots, b"PixelationAmount", (0.,), vertices)
                _constant(arrays, slots, b"ClipPlane", (0., 0., 0.), vertices)
                _constant(arrays, slots, b"TextureSize",
                          (float(width), float(height)), vertices)
                xy = rectangles(arrays.get(slots.get(b"Position")), 3, (2, 2))
                uv = rectangles(arrays.get(slots.get(b"TexCoord")),
                                 2, _UPLOAD_SIZE)
                _require(len(xy) == len(uv) == 3,
                         f"unpaired charge-bar quads: {name}")
                empty_xy, full_xy, overlay_xy = xy
                empty_uv, full_uv, overlay_uv = uv
                bar = spec["bar"]
                scale, remainder = divmod(bar[2] - bar[0], 16)
                _require(remainder == 0 and scale in (1, 2)
                         and bar[3] - bar[1] == 32 * scale,
                         f"unsupported charge-bar box: {name}")
                _require(empty_xy == bar and empty_uv == (0, 0, 16, 32),
                         f"unexpected BarEmpty quad: {name}")
                _require(full_uv == (16, spec["full_top"], 32, 32),
                         f"unexpected BarFull UV: {name}")
                expected_full = (
                    bar[0], bar[3] - (32 - spec["full_top"]) * scale,
                    bar[2], bar[3],
                )
                _require(full_xy == expected_full,
                         f"displaced BarFull projection: {name}")
                allowed_max = (spec["max_charges"] if "max_charges" in spec
                               else (spec["max_charge"],))
                if "overlay" in spec:
                    expected_overlays = (spec["overlay"],)
                else:
                    expected_overlays = tuple(_OVERLAY_UV[value] for value in allowed_max)
                _require(overlay_xy == bar and overlay_uv in expected_overlays,
                         f"unexpected BarOverlay quad: {name}")
                maximum = _OVERLAYS.get(overlay_uv)
                _require(maximum in allowed_max,
                         f"unexpected maximum-charge overlay: {name}")
                fill = Fraction(_ZERO_FILL_ROW - spec["full_top"], 23)
                charge = fill * maximum
                _require(0 <= fill <= 1 and charge.denominator == 1,
                         f"unresolved charge-bar fill: {name}")
                if maximum == 1:
                    _prove_maximum_one_tile(
                        locked_payloads.get(texture_id), spec, scale)
                layers[name] = {
                    "draw": draw_number,
                    "target": current_state[0],
                    "bar": bar,
                    "payload": locked_payloads[texture_id],
                    "quads": tuple(zip(xy, uv, strict=True)),
                    "charge": charge.numerator,
                    "max_charge": maximum,
                }
    except ReplayError:
        raise
    except (IndexError, KeyError, struct.error, TypeError, ValueError) as exc:
        raise ReplayError(CHARGE_RULE, "invalid charge-bar trace") from exc

    _require(set(layers) == set(specs), "missing charge-bar draws")
    _require(len({layer["target"] for layer in layers.values()}) == 1,
             "charge bars on conflicting render targets")
    _require(len(locked_uploads) == 1
             and all(layer["draw"] in by_draw for layer in layers.values()),
             "ambiguous charge-bar texture upload")
    if pairs is not None:
        actual = tuple(layers[name]["max_charge"] for name in specs)
        _require(actual in pairs, "unverified maximum-charge pairing")
    return layers


def primary_stack(trace, draws, heart):
    """Return the exact primary bar layers drawn after the measured heart row.

    The health proof independently composites and ablates these three quads,
    including the shadow that falls inside the first heart. This grants no
    active-item identity or charge label.
    """
    if (len(draws), heart) == (36, 27):
        layout = {"specs": BAR_TARGETS}
    else:
        layout = MIXED_LAYOUTS.get((len(draws), heart))
    _require(layout is not None, "unverified heart and primary bar order")
    layer = parse_bars(trace, draws, layout["specs"], layout.get("pairs"))["primary"]
    _require(layer["draw"] > heart and layer["target"] == draws[heart]["target"],
             "health and primary bar on different surfaces")
    return _projected_stack(layer)


def _projected_stack(layer):
    texture = np.frombuffer(layer["payload"], np.uint8).reshape(64, 128, 4)
    scale = (layer["bar"][2] - layer["bar"][0]) // 16
    return [(primitive_id(layer["draw"], i * 2, 2), box,
             texture[t:b, l:r].repeat(scale, 0).repeat(scale, 1))
            for i, (box, (l, t, r, b)) in enumerate(layer["quads"])]


def _ablation_mask(replay, key):
    """Read one checked model-grid ablation mask from the replay adapter."""
    try:
        result = replay.ablate_primitives(key)
        native, mask = result
    except ReplayError:
        # The task gate must distinguish a lost restore from a local HUD rejection.
        raise
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ReplayError(CHARGE_RULE, f"invalid charge-bar ablation: {key}") from exc
    _require(all(isinstance(m, np.ndarray) and m.dtype == np.bool_ and m.shape == (_HEIGHT, _WIDTH)
                 for m in (native, mask)) and np.array_equal(native, mask),
             f"invalid charge-bar ablation mask: {key}")
    return mask


def _region(box):
    mask = np.zeros((_HEIGHT, _WIDTH), dtype=bool)
    left, top, right, bottom = box
    mask[top:bottom, left:right] = True
    return mask


def _visible_fill(layer, masks, rgb):
    """Check every opaque interior texel and separator on the final input.

    The pinned atlas contains 88 grey texels in the empty bar. A full
    green fill covers precisely that interior before the grid is drawn.
    These projections have no partial charges or additional fill layers.
    """
    x, y, r, b = layer["bar"]
    scale = (r - x) // 16
    texture = np.frombuffer(layer["payload"], np.uint8).reshape(64, 128, 4)
    background, filled = texture[:32, :16], texture[:32, 16:32]
    u, v, t, d = layer["quads"][2][1]
    overlay = texture[v:d, u:t]
    interior = (background == (54, 54, 54, 255)).all(axis=2)
    ticks = interior & (overlay[:, :, 3] == 255)
    fill = interior & ~ticks
    maximum = layer["max_charge"]
    _require(interior.sum() == 88 and (filled[interior, 3] == 255).all()
             and (filled[interior, 1] >= 150).all()
             and (overlay[fill] == 0).all() and (overlay[ticks] == (8, 0, 0, 255)).all()
             and ticks.sum() == (maximum - 1) * 4
             and (ticks.sum(axis=1) == 4).sum() == maximum - 1,
             "unexpected charge-bar interior or separator pattern")
    full = layer["charge"] == maximum
    _require(full or layer["charge"] == 0, "unverified partial charge")
    colors = (filled if full else background)[:, :, :3].copy()
    colors[ticks] = overlay[ticks, :3]

    def project(array):
        return array.repeat(scale, 0).repeat(scale, 1)

    active = project(interior)
    ink = project(ticks)
    surface = project(fill)
    empty_mask, full_mask, overlay_mask = (mask[y:b, x:r] for mask in masks)
    _require(np.array_equal(overlay_mask, ink)
             and np.array_equal(full_mask, surface & full)
             and np.array_equal(empty_mask & active, surface & (not full))
             and np.array_equal(rgb[y:b, x:r][active], project(colors)[active]),
             "incomplete visible charge-bar fill or ticks")


def _prove_contributions(replay, layers, rois, specs=None, *, rgb=None):
    """Ablate every original quad and verify its observed crop contribution."""
    if specs is None:
        specs = BAR_TARGETS
    for name in specs:
        layer = layers[name]
        draw = layer["draw"]
        crop = _region(rois[name])
        bar = _region(layer["bar"])
        keys = [primitive_id(draw, first, 2) for first in (0, 2, 4)]
        masks = [_ablation_mask(replay, key) for key in keys]
        empty, full, overlay = masks

        _require(bool(empty.any()),
                 f"missing BarEmpty contribution: {name}")
        _require(not np.any(empty & ~bar),
                 f"displaced BarEmpty contribution: {name}")
        _require(not np.any(empty & ~crop)
                 and int(empty[rois[name][1]:rois[name][3],
                              rois[name][0]:rois[name][2]].sum()) == int(empty.sum()),
                 f"BarEmpty does not reach authoritative crop: {name}")
        if layer["max_charge"] == 1:
            # The maximum-charge-one overlay is accepted only when its whole
            # mask is empty; bar base and fill still have to be visible.
            _require(not overlay.any(),
                     f"unexpected contribution from maximum-charge-one overlay: {name}")
        else:
            _require(bool(overlay.any()),
                     f"missing BarOverlay contribution: {name}")
            _require(not np.any(overlay & ~bar),
                     f"displaced BarOverlay contribution: {name}")
            _require(not np.any(overlay & ~crop)
                     and int(overlay[rois[name][1]:rois[name][3],
                                     rois[name][0]:rois[name][2]].sum()) == int(overlay.sum()),
                     f"BarOverlay does not reach authoritative crop: {name}")

        if layer["charge"] == 0:
            # Zero fill is proven by the BarFull top row from the decompiled
            # formula; the zero ablation is checked for consistency, never
            # used by itself as the value.
            _require(not full.any(),
                     f"unexpected contribution from zero charge fill: {name}")
        else:
            _require(bool(full.any()),
                     f"zero contribution cannot prove a non-zero charge: {name}")
            _require(not np.any(full & ~bar),
                     f"displaced BarFull contribution: {name}")
            _require(not np.any(full & ~crop)
                     and int(full[rois[name][1]:rois[name][3],
                                  rois[name][0]:rois[name][2]].sum()) == int(full.sum()),
                     f"BarFull does not reach authoritative crop: {name}")
        if rgb is not None:
            _visible_fill(layer, masks, rgb)
            verify_stack(replay, _projected_stack(layer), CHARGE_RULE, masks=masks)


def measure_slots(trace, draws, replay, uid, heart, positions, slots):
    """Verify the complete structure and measure just one HUD task's slots.

    Each ordinary icon must be immediately followed by its three charge
    layers. The complete signature was checked by the caller. Only the
    requested slots can contribute a visible fill, tick or crop veto.
    """
    layout = ({"specs": BAR_TARGETS} if (len(draws), heart) == (36, 27)
              else MIXED_LAYOUTS.get((len(draws), heart)))
    _require(layout is not None and slots in (("primary", "secondary"), ("pocket_slot_0",)),
             "unsupported active slot group")
    specs = layout["specs"]
    # The 41-draw signature has an independently measured secondary state
    # icon and no secondary bar. Scan all draws for extra bar samplers below.
    measured = (("primary",) if (len(draws), heart) == (41, 32)
                and slots == ("primary", "secondary") else slots)
    _require(positions.keys() == specs.keys() and set(measured) <= specs.keys()
             and all(positions[k] + 1 == s["draw"] for k, s in specs.items()),
             "unverified charge bar inventory")
    layers = parse_bars(trace, draws, specs, layout.get("pairs"))
    requested = {slot: specs[slot] for slot in measured}
    rgb = np.frombuffer(replay.model_rgb, np.uint8).reshape(_HEIGHT, _WIDTH, 3)
    _prove_contributions(replay, layers, _crops(uid, requested), requested, rgb=rgb)
    return {slot: {"charge": layers[slot]["charge"], "max_charge": layers[slot]["max_charge"],
                   "overcharge": 0} for slot in measured}


def inspect_bars(trace: bytes, draws: list, replay, uid: str) -> dict:
    """Prove and report the three fixed frame-5 HUD charge bars.

    Args:
        trace: Complete IVG1 stream for the sealed presentation.
        draws: Same-frame recorded draw inventory (at least through draw 33).
        replay: Restore-scoped replay object providing
            ``ablate_primitives(id) -> (native_mask, model_mask)``.
        uid: Exact frame UID used to resolve 480p-v1 HUD crops.

    Returns:
        The measured labels keyed by ``primary``, ``secondary`` and
        ``pocket_slot_0``; each value contains integer ``charge``,
        ``max_charge`` and ``overcharge`` fields.

    Raises:
        ReplayError: With rule ``AL-HUD-02`` for an unverified layer.
            Replay failures retain the original rule and abort the pass.
    """
    rois = _crops(uid)
    layers = parse_bars(trace, draws)
    _prove_contributions(replay, layers, rois)
    return {
        name: {
            "charge": layers[name]["charge"],
            "max_charge": layers[name]["max_charge"],
            # Exactly Empty + one main BarFull + BarOverlay were verified;
            # the decompiled overcharge branch (008fc950:921-941) adds another
            # BarFull primitive, which would be rejected as unknown/extra.
            "overcharge": 0,
        }
        for name in BAR_TARGETS
    }


def inspect_mixed_bars(trace: bytes, draws: list, replay, uid: str, heart: int) -> dict:
    """Prove and report the measured mixed-HUD charge-bar layouts.

    Args:
        trace: Complete IVG1 stream for the sealed presentation.
        draws: Same-frame recorded draw inventory.
        replay: Restore-scoped replay object providing
            ``ablate_primitives(id) -> (native_mask, model_mask)``.
        uid: Exact frame UID used to resolve 480p-v1 HUD crops.
        heart: Integer ordinal of the last heart draw in this frame. Together
            with ``len(draws)`` it selects one measured allowed layout.

    Returns:
        A mapping containing only slots with a charge bar in the selected
        layout. Each value has integer ``charge``, ``max_charge`` and
        ``overcharge`` fields, matching :func:`inspect_bars`. ``max_charge``
        is the visible ``BarOverlay`` atlas key; value 1 is reported only as
        visual geometry and never asserts visible tick marks.

    Raises:
        ReplayError: With rule ``AL-HUD-02`` for an unverified selection,
            layout, layer or contribution. Replay failures retain their rule
            and abort the pass.
    """
    _require(type(trace) is bytes, "invalid trace bytes")
    _require(isinstance(draws, list), "invalid draw inventory")
    _require(type(heart) is int, "invalid heart draw")
    layout = MIXED_LAYOUTS.get((len(draws), heart))
    _require(layout is not None, "unverified mixed charge-bar layout")
    specs = layout["specs"]
    rois = _crops(uid, specs)
    layers = parse_bars(trace, draws, specs, layout.get("pairs"))
    _prove_contributions(replay, layers, rois, specs)
    return {
        name: {
            "charge": layers[name]["charge"],
            "max_charge": layers[name]["max_charge"],
            "overcharge": 0,
        }
        for name in specs
    }
