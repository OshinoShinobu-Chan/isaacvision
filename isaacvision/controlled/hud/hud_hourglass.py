"""Verify the glowing, barless secondary icon in the measured two-active HUD."""

import numpy as np

from isaacvision.dataset.replay import ReplayError
from isaacvision.dataset.views import hud_crop_index, restore_crop

from ..capture.graphics import records
from ..io import digest
from ..replay.draw_templates import draw_signatures
from ..replay.ownership import spans
from ..visual.icon_layers import item_candidates
from .hud_composite import verify_stack
from .secondary_atlas import exclude_controls, validate_controls

_RULE = "AL-HUD-02"
_SLOT = ("active_items_top_left", "active_secondary")
# FUN_008f9cc0:268-279, FUN_008fc950:372-383,424-479. The measured draw
# binds both rectangles, tint, sampler, transform, program and blend state.
# Only the observed top-row icon is supported. The eight repeated tiles
# below it are negative controls, not eight further selectable states.
_UPLOAD = "d432fb296e12c5adb9b612586ee954c2016df4f644ca74d62e4fddc80c608820"
_DRAW = "89aa5b4990746e3dcb7738ea4d1ac06ab146f229746478b76b385e6e1be4379d"
_OPAQUE_RGB = "634cabeefeb2d38b727ce8b9f1984e9732189df1b113c4ed88e5d5241767d6cc"
_MATCH = "state-hourglass-3"


def _require(condition, reason):
    if not condition:
        raise ReplayError(_RULE, reason)


def replacement_layer(trace, draws, groups, icons, controls=None):
    """Bind a whole, untagged shadow and foreground to their shared atlas."""
    if not icons or len(draws) != 41:
        return None
    entry = draws[33]
    sampler = entry["samplers"].get("0", {})
    if (entry["samplers"].keys() != {"0"} or sampler.get("rgba_sha256") != _UPLOAD
            or (sampler.get("width"), sampler.get("height")) != (256, 64)):
        return None
    owners = [g for g in groups if any(r["draw"] == 33 for r in g["ranges"])]
    if (len(owners) != 1 or owners[0]["source"] is not None or spans(owners[0]) != ((33, 0, 4),)
            or draw_signatures(trace, draws)[33] != _DRAW):
        return None
    raw = next((data[-1] for kind, data in records(trace)
                if kind == "texture" and data[0] == sampler.get("texture")), None)
    if raw is None or digest(raw) != _UPLOAD:
        return None
    sheet = np.frombuffer(raw, np.uint8).reshape(64, 256, 4)
    tiles = {f"state-hourglass-{8*y+x}": sheet[32*y:32*y+32, 32*x:32*x+32].tobytes()
             for y in range(2) for x in range(8)}
    keys = item_candidates(icons)
    if controls is not None:
        tiles.update(validate_controls(controls))
    if icons.keys() & tiles.keys():
        raise ValueError("duplicate secondary atlas candidates")
    return {"draws": (33,), "slot": _SLOT, "keys": (*sorted(keys), *sorted(tiles)), "tiles": tiles}


def _highlight(replay, primitive, tiles, face, rgb):
    """Prove the visible cyan highlight against the unlit variant in this crop."""
    plain = "state-hourglass-0"
    unlit = np.frombuffer(tiles[plain], np.uint8).reshape(32, 32, 4)
    comparison = np.frombuffer(replay.candidate_rgb(primitive, plain), np.uint8).reshape(480, 854, 3)

    def cyan(image):
        red, green, blue = image.astype(np.int16).transpose(2, 0, 1)
        return (green - red >= 50) & (blue - red >= 50)

    # Restrict both observations to common opaque texels in [12,16,60,66].
    # This measures appearance only; no uses, cooldown or VarData are read.
    shared = (face[:, :30, 3] == 255) & (unlit[:, :30, 3] == 255)
    lit = shared & cyan(face[:, :30, :3])
    original = rgb[24:56, 30:60]
    control = comparison[24:56, 30:60]
    _require(lit.sum() == 75 and np.array_equal(shared & cyan(original), lit)
             and not (shared & cyan(control)).any()
             and np.array_equal(control[shared], unlit[:, :30, :3][shared]),
             "unverified secondary icon highlight")


def measure(evidence, replay, trace, icons, controls):
    """Prove identity and glow on the actual crop, after checking the entire HUD."""
    from ..replay.backend import primitive_id

    snap = evidence.snapshot
    try:
        layer = replacement_layer(trace, snap["draws"], snap["draw_groups"], icons, controls)
    except ReplayError:
        raise
    except ValueError as exc:
        raise ReplayError(_RULE, "invalid secondary state atlas or candidate inventory") from exc
    _require(layer is not None, "missing secondary state icon")
    _require(controls is not None, "missing secondary control inventory")
    ids = tuple(primitive_id(33, first, 2) for first in (0, 2))
    inventory = {p.id: p.replacements for group in replay.inventory for p in group.primitives}
    _require(inventory.get(ids[0]) == layer["keys"] and inventory.get(ids[1]) == (),
             "ambiguous or incomplete secondary state edits")
    crop = hud_crop_index(evidence.row["frame_uid"], *_SLOT)
    # The ablation counts below apply only to the measured calibration frame.
    _require(crop["roi_px"] == [12, 16, 60, 66], "unverified secondary state crop")
    left, top, right, bottom = crop["roi_px"]
    masks = []
    for targets, count, inside in ((ids[:1], 269, 269), (ids[1:], 758, 753), (ids, 763, 758)):
        native, mask = replay.ablate_primitives(*targets)
        _require(np.array_equal(native, mask) and mask.sum() == count
                 and mask[top:bottom, left:right].sum() == inside, "unexpected secondary icon contribution")
        masks.append(mask)
    face = np.frombuffer(layer["tiles"][_MATCH], np.uint8).reshape(32, 32, 4)
    shadow = np.zeros_like(face)
    shadow[:, :, 3] = np.rint(face[:, :, 3] * 0.3)
    verify_stack(replay, [(ids[0], (32, 26, 64, 58), shadow), (ids[1], (30, 24, 62, 56), face)],
                 _RULE, masks=masks[:2])
    # Five translucent halo pixels fall outside the physical crop. Neither
    # the state evidence nor the comparisons may use them to disambiguate.
    opaque = face[:, :, 3] == 255
    rgb = np.frombuffer(replay.model_rgb, np.uint8).reshape(480, 854, 3)
    _require(not opaque[:, 30:].any() and opaque.sum() == 307
             and masks[1][24:56, 30:62][opaque].all() and masks[2][24:56, 30:62][opaque].all()
             and digest(rgb[24:56, 30:62][opaque].tobytes()) == _OPAQUE_RGB,
             "missing or obscured glowing icon template")
    _highlight(replay, ids[0], layer["tiles"], face, rgb)
    exclude_controls(controls, replay.model_rgb)
    # FUN_008fc950:307-323 draws Hold's optional IdleSmall layer *before*
    # its icon. Opaque foreground contradictions survive every such underlay.
    hold = np.frombuffer(icons["item-715"], np.uint8).reshape(32, 32, 4)[:, :30]
    _require(((hold[:, :, 3] == 255) &
              (hold[:, :, :3] != rgb[24:56, 30:60]).any(axis=2)).any(),
             "cannot exclude the Hold icon with a small underlay")
    matches = replay.matching_candidates(
        ids[0], _SLOT[1], lambda image: restore_crop(image, crop, expected=crop))
    _require(matches == (_MATCH,), "ambiguous secondary icon or state")
    return 422
