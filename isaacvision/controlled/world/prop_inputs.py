"""Compare single-quad furniture on the whole frame and the actual prop input.

The comparison covers both beds, the Barren sheet, both Mom bed crops,
the visible single-quad tracks of 960.1–4 and a bedroom carpet control.
Multi-layer animations (including the lit TV, both minecarts and Mom's
chest) are outside the admitted layout. None of the controls supplies
additional positive classes.
"""

from dataclasses import asdict

from isaacvision.dataset.index import Projection, crop_input_bytes
from isaacvision.dataset.replay import (
    DrawPrimitive,
    LeafConclusion,
    ReplayError,
    TaskLabels,
)
from isaacvision.dataset.views import WorldCropPolicy, frame_norm_box, world_crop_index

from ..io import canonical
from . import bed_templates

TASK = "TG-D-PROP"
EXPERT = "TG-7A-OBST-MECH-PROP"
SUBJECT = "prop-0"
POLICY = WorldCropPolicy("prop-probe-v1", (8,) * 4, (192, 192))
_RULE = "AL-OBJ-05"
_KEYS = ("bed-isaac", "bed-barren", "bed-mom", "bed-mom-alt", "dresser", "vanity",
         "couch", "couch-alt-0", "couch-alt-1", "tv", "carpet")
_TYPES = {"bed-isaac": "isaacs_bed", "bed-mom": "moms_bed"}
_TYPE = "/scene_objects/props/0/type"


def _crop(uid, box):
    return world_crop_index(uid, SUBJECT, "prop", box, POLICY)


def _labels(box, kind):
    if type(kind) is not str or not any(
            name == kind and bed_templates.supported(box, key) for key, name in _TYPES.items()):
        raise ReplayError(_RULE, "unsupported furniture appearance or parent geometry")
    projected = asdict(frame_norm_box(box, 854, 480))
    leaves = {f"/scene_objects/{k}": LeafConclusion("VALUE", "AL-OBJ-01") for k in ("obstacles", "mechanisms")}
    leaves[_TYPE] = LeafConclusion("VALUE", _RULE)
    for edge in projected:
        leaves[f"/scene_objects/props/0/box/{edge}"] = LeafConclusion("VALUE", "AL-RPL-03")
    return TaskLabels({"scene_objects": {"obstacles": [], "mechanisms": [],
                                         "props": [{"type": kind, "box": projected}]}}, leaves)


def measure(uid, replay, box):
    """Require the same unique positive appearance on both exact model inputs."""
    body = bed_templates.BODY
    primitives = [(g.id, p) for g in replay.inventory for p in g.primitives
                  if g.id == "entity-2" or p.source_id == "entity-2" or p.id == body]
    if primitives != [("entity-2", DrawPrimitive(body, "entity-2", _KEYS))]:
        raise ReplayError("AL-RPL-04", "incomplete furniture replacement inventory")
    spec = _crop(uid, box)
    full = replay.matching_candidates(body, "prop-frame", lambda rgb: rgb)
    local = replay.matching_candidates(body, SUBJECT, lambda rgb: crop_input_bytes(rgb, spec, expected=spec))
    if len(full) != 1 or full != local or full[0] not in _TYPES:
        raise ReplayError(_RULE, "ambiguous or contradictory furniture inputs")
    return _labels(box, _TYPES[full[0]])


def checked_crop(uid, box, result):
    """Recheck all three 7A arrays and leaf rules before discarding the B box."""
    try:
        item, = result.labels["scene_objects"]["props"]
        kind = item["type"]
        observed = canonical(result.labels)
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ReplayError(_RULE, "invalid furniture siblings") from exc
    expected = _labels(box, kind)
    if (type(result) is not TaskLabels or result.leaves != expected.leaves
            or observed != canonical(expected.labels)):
        raise ReplayError(_RULE, "furniture siblings disagree with the measured parent")
    target = TaskLabels({"type": kind}, {"/type": expected.leaves[_TYPE]})
    return Projection("D", SUBJECT, "prop", target, _crop(uid, box))
