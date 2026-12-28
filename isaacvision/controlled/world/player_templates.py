"""Measure a visible player pair and its ground support on the sealed frame.

The recorded atlas includes a Glitch pose with the same pixels as an
ordinary head and body. This probe exposes the visual ambiguity without
assigning a role, action, movement ability or character from hidden state.
"""

import numpy as np

from isaacvision.dataset.index import crop_input_bytes
from isaacvision.dataset.replay import ReplayError, TaskRule
from isaacvision.dataset.views import (
    WorldCropPolicy,
    restore_crop,
    tight_box,
    world_crop_index,
)

from ..io import canonical, digest
from ..replay.backend import primitive_id
from ..room.surface_evidence import geometry
from . import player_edits
from .basic_world import world_lanes

TASK = "TG-3A-PLAYER"
POLICY = WorldCropPolicy("player-probe-v1", (8,) * 4, (128, 128))
_BOX = (399, 308, 455, 374)
_MASKS = (
    "f07dfd1da26eae3b753bbc0f9c89c6790a54475a488cbdc946caa08f025e9a02",
    "60a2cb5274510fc70ddffdff0c200c7154400bf77ea4f9b1d0ea52656b0ce0b9",
    "5881b01ccdd018cb562a3a25536f396fe223bd9e314df0b84936186a751dca78",
)
_SHADOW = "ecf7b576b612bbcdca534c400f42a634fc38d651e321dfdcb8689cd77e2667c6"
_VISIBLE = "7e90a84bc87d3ff8a6c22b19139501ee31e2aebb932daccb992f503806f2bdb3"
_ALIASES = ("pose-0", "pose-1", "pose-159")


def _require(condition, detail, rule="AL-POSE-01"):
    if not condition:
        raise ReplayError(rule, detail)


def _pair(replay):
    groups = [g for g in replay.inventory if g.id == "entity-1"]
    _require(len(groups) == 1 and len(groups[0].primitives) == 2,
             "no isolated player body and head", "AL-FRD-01")
    body, face = groups[0].primitives
    ids = body.id, face.id
    _require(body.source_id == face.source_id == "entity-1"
             and ids in {(primitive_id(n, 0, 2), primitive_id(n, 2, 2)) for n in (11, 12, 16)}
             and body.replacements == player_edits.KEYS and face.replacements == (),
             "incomplete joint player pose inventory", "AL-RPL-04")
    return ids


def _mask(replay, *ids):
    native, model = replay.ablate_primitives(*ids)
    _require(native.dtype == model.dtype == np.bool_ and native.shape == (480, 854)
             and np.array_equal(native, model), "player contribution differs across grids", "AL-RPL-02")
    return native


def _support(replay, proof, ids, player, rgb):
    floor, shadows = proof.get("floor"), proof.get("shadows")
    _require(type(floor) is dict and floor.get("status") == "matched" and floor.get("draw") == 4
             and floor.get("water_transfer") is None and type(shadows) is dict
             and shadows.get("status") == "candidate" and type(shadows.get("shadows")) is list,
             "missing player floor or shadow evidence")
    items = [s for s in shadows["shadows"] if type(s) is dict and type(s.get("source")) is int
             and s["source"] == 1]
    _require(len(items) == 1 and items[0].get("box") == [408, 362, 446, 378]
             and type(items[0].get("draw")) is int and items[0]["draw"] == 0
             and type(items[0].get("first")) is int and items[0]["first"] in range(0, 257, 2),
             "missing or displaced player shadow")
    shadow_id = primitive_id(0, items[0]["first"], 2)
    shadow = _mask(replay, shadow_id)
    _require(digest(shadow.tobytes()) == _SHADOW
             and canonical(geometry(shadow, shadow)) == canonical(items[0].get("contribution")),
             "shadow differs from the measured surface")
    ground = _mask(replay, "d4-t0-n2")
    _require(tight_box(ground) == (89, 58, 765, 422)
             and not (player & (shadow | ground)).any() and not (shadow & ~ground).any()
             and np.array_equal(_mask(replay, *ids, shadow_id), player | shadow)
             and np.array_equal(_mask(replay, *ids, shadow_id, "d4-t0-n2"), player | ground),
             "overlap or occlusion at the player support")

    # The last two native rows have two six-pixel contact strips. Their
    # bottom edge meets the visible floor. Area resampling in the expert
    # crop mixes the edge, so no coordinate is recovered from that crop.
    bottom = tight_box(player)[3]
    band = player[bottom - 2:bottom]
    columns = np.flatnonzero(band.all(axis=0))
    _require(columns.tolist() == [*range(419, 425), *range(429, 435)] and band.sum() == 24
             and (rgb[bottom - 2:bottom][band] == (8, 0, 0)).all(),
             "unverified lowest visible band")
    left, right = int(columns[0]), int(columns[-1]) + 1
    area = np.s_[bottom:bottom + 6, left:right]
    _require(ground[area].all() and shadow[area].sum() == 64,
             "missing floor or persistent shadow below the contact band")
    return {"contact_band_px": [left, bottom - 2, right, bottom],
            "contact_pixels": int(band.sum()), "midpoint_x_px": (left + right) / 2,
            "shadow_primitive": shadow_id, "support_pixels": int(ground[area].sum())}


def measure(uid, replay, proof):
    """Check the candidate on the native grid and independently derived D crop."""
    box, = world_lanes(proof)["player"]
    _require((replay.width, replay.height) == (854, 480) and box == _BOX,
             "unsupported player detector box", "AL-RPL-03")
    ids = _pair(replay)
    body, face, joint = [_mask(replay, *keys) for keys in (ids[:1], ids[1:], ids)]
    native, model = replay.ablate("entity-1")
    _require(np.array_equal(native, joint) and np.array_equal(model, joint),
             "player group and joint mask disagree", "AL-RPL-02")
    _require(tuple(digest(m.tobytes()) for m in (body, face, joint)) == _MASKS
             and tight_box(joint) == box, "occluded or displaced player contribution", "AL-RPL-03")
    rgb = np.frombuffer(replay.model_rgb, np.uint8).reshape(480, 854, 3)
    _require(digest(rgb[joint].tobytes()) == _VISIBLE, "unverified player colors", "AL-FRD-01")
    support = _support(replay, proof, ids, joint, rgb)
    crop = world_crop_index(uid, "player-0", "player", box, POLICY)
    actual = world_crop_index(uid, "player-0", "player", tight_box(joint), POLICY)

    def transform(image):
        return crop_input_bytes(image, crop, expected=actual)

    matches = replay.matching_candidates(ids[0], "player-0", transform)
    _require(matches == _ALIASES, "unexpected joint player pose matches", "AL-RPL-04")
    return {"status": "candidate", "primitives": ids, "tested": len(player_edits.KEYS),
            "matches": matches, "crop": crop,
            "crop_rgb_sha256": digest(restore_crop(replay.model_rgb, crop, expected=actual)),
            "input_sha256": digest(transform(replay.model_rgb)),
            "joint_only_pixels": int((joint & ~(body | face)).sum()), **support}


def player_rule(prove, *, report=None):
    """Retain a measured diagnostic even when the complete task must fail.

    Neither the pose subset nor a floor-adjacent contour rules out the
    other character, flight, action, shield and control-state appearances.
    No partial TaskLabels or D supervision may escape this rule.
    """
    def check(evidence, replay, *, record=False):
        facts = measure(evidence.row["frame_uid"], replay, prove(evidence, replay))
        if record and report is not None:
            report(facts)
        raise ReplayError("AL-FRD-01", "player role, control and action alternatives incomplete")

    def validate(evidence, replay, result):
        check(evidence, replay)

    return TaskRule(lambda: lambda e, r: check(e, r, record=True), validate)
