"""Verify final shot masks against unobstructed controls on calibrated dry backgrounds."""

import numpy as np

from isaacvision.dataset.replay import ReplayError
from isaacvision.dataset.views import tight_box

from ..io import canonical, digest
from ..replay.backend import primitive_id
from ..replay.validation import effect_mask


def _require(value, message):
    if not value:
        raise ReplayError("AL-RPL-03", message)


def _layers(boxes, keys, support):
    """Separate overlapping quads into at most two nonintersecting controls."""
    layers = []
    for source, key in keys.items():
        x, y, r, b = boxes[source]
        _require(0 <= x < r <= 854 and 0 <= y < b <= 480 and (b-y, r-x) == support.shape,
                 "unsupported shot envelope")
        for mask, members in layers:
            if not (mask[y:b, x:r] & support).any():
                break
        else:
            _require(len(layers) < 2, "unverified projectile overlap")
            mask, members = np.zeros((480, 854), bool), set()
            layers.append((mask, members))
        mask[y:b, x:r] |= support
        members.add(key)
    return layers


def measure(stack, draws, grade, replay, boxes, keys, ambient, stencils):
    """Prove each shot's support, then keep only actual final RGB changes.

    Controls remove the HUD and the independently checked decorative sprites.
    They never supply any pixels for a box. At crossings a shared pixel can
    disappear from both individual masks while remaining in the joint mask.
    """
    hud, support = stencils
    _require(len(boxes) == len(keys) == len(set(keys.values())) == stack.shots
             and boxes.keys() == keys.keys(), "incomplete projectile inventory")
    layers = _layers(boxes, keys, support)
    counts = np.sum([mask for mask, _ in layers], axis=0, dtype=np.uint8)
    shots = tuple(keys.values())
    overlays = tuple(primitive_id(i, j, 2) for i in range(grade + 1, len(draws) - 1)
                     for j in range(0, draws[i]["triangles"], 2))
    rgb = np.frombuffer(replay.model_rgb, np.uint8).reshape(480, 854, 3)

    def without(*removed):
        return np.frombuffer(replay.without_primitives_rgb(*removed), np.uint8).reshape(rgb.shape)

    clear = without(*overlays, *ambient, *shots)
    for expected, members in layers:
        visible = without(*overlays, *ambient, *(p for p in shots if p not in members))
        _require(np.array_equal(np.any(clear != visible, axis=2), expected),
                 "incomplete unobstructed projectile support")
    behind = np.any(without(*overlays) != without(*overlays, *shots), axis=2)
    joint = effect_mask(replay.ablate_primitives(*shots), "joint projectile")
    _require(not (behind & (counts == 0)).any() and np.array_equal(joint, behind & ~hud),
             "unverified HUD overlap with projectiles")
    covered = (counts > 0) & ~behind
    if covered.any():
        decoration = effect_mask(replay.ablate_primitives(*ambient), "joint ambient")
        _require(decoration[covered].all(), "unaccounted occluder over projectiles")

    records, result = [], []

    def record(name, mask):
        records.append((name, int(mask.sum()), digest(mask.tobytes()), digest(rgb[mask].tobytes())))

    assigned = np.zeros_like(joint)
    for source, key in keys.items():
        name = f"entity-{source}"
        mask = effect_mask(replay.ablate_primitives(key), "projectile")
        if not np.array_equal(mask, effect_mask(replay.ablate(name), "projectile group")):
            raise ReplayError("AL-RPL-02", "body group and primitive masks disagree")
        x, y, r, b = boxes[source]
        part = mask[y:b, x:r]
        _require(0 < mask.sum() == part.sum() and not (part & ~support).any()
                 and not (mask & (~joint | assigned)).any(), "unverified shot contribution")
        assigned |= mask
        record(name, mask)
        result.append(tight_box(mask))
    record("projectile", joint)
    _require(not (joint & ~assigned & (counts != 2)).any()
             and digest(canonical(records)) == stack.masks, "changed projectile occlusion")
    return result
