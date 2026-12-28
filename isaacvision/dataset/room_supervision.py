"""Bind room-type loss to independent geometry, doorway and room proofs."""

from . import coverage, domains, replay

ROOM = "TG-6A-ROOM"
DOORS = "TG-6B-DOORS-ENTR"
WORLD = "TG-B-WORLD"
TYPE = "/room/room_type_id"
DRY_DECLINE = "missing tutorial room proof"
PHASE_DECLINE = "tutorial strokes obscured in measured single-bomb scene"
DECLINES = frozenset((ROOM, "AL-ROOM-04", detail) for detail in (DRY_DECLINE, PHASE_DECLINE))
_GEOMETRY = {"floor_box", "floor_outline", "shape", "functional_decorations", "water_current_direction"}


def check_domain(labels):
    """Enforce the non-Greed training domain on task labels and room projections."""
    room = labels.get("room")
    if room is None:
        return
    if type(room) is not dict:
        raise ValueError("invalid room supervision")
    kind = room.get("room_type_id")
    if kind is not None and (type(kind) is not int or kind not in domains.TRAINING_ROOM_TYPES):
        raise ValueError("room type outside the training domain")
    doors = room.get("doors")
    if doors is not None and (type(doors) is not list or any(
            type(door) is not dict or door.get("type") == "greed_exit" for door in doors)):
        raise ValueError("invalid or excluded training door type")


def check_tasks(tasks):
    """A checked excluded room cannot supply other training views on that frame."""
    for task in (ROOM, DOORS, coverage.ROOM_GEOMETRY_TASK):
        if task in tasks:
            check_domain(tasks[task].labels)


def _room(result, fields):
    labels = result.labels
    if (labels.keys() != {"room"} or type(labels["room"]) is not dict
            or labels["room"].keys() != fields):
        raise ValueError("incomplete or unexpected room supervision fields")
    return labels["room"]


def valid_type_leaf(leaf):
    """A visible room type can carry a nonblank explanation of the checked value."""
    return (type(leaf) is replay.LeafConclusion and leaf.state == "VALUE"
            and leaf.rule_id == "AL-ROOM-04"
            and (leaf.reason is None or type(leaf.reason) is str and bool(leaf.reason.strip())))


def _matches_decline(detail, room, world):
    """Cross-check the two approved compositions, including on policy-free reads.

    Pixel calibration, exact boxes and the cause of occlusion remain the
    responsibility of the local validators. A reason alone cannot replace
    the corresponding checked door inventory and detector lanes.
    """
    doors = room["doors"]
    lanes = world.labels.get("world")
    if (room["shape"] != "normal" or room["water_current_direction"] != "none"
            or room["functional_decorations"] != [] or room["entrances"] != []
            or type(doors) is not list or any(
                type(d) is not dict or type(d.get("slot")) is not int for d in doors)
            or type(lanes) is not dict or lanes.keys() != set(coverage.WORLD_LANES)
            or any(type(items) is not list for items in lanes.values()) or len(lanes["player"]) != 1):
        return False
    actors = {key for key, items in lanes.items() if items and key != "player"}
    if detail == DRY_DECLINE:
        return (len(doors) == 1 and doors[0].get("type") == "normal" and doors[0]["slot"] in range(4)
                and actors in (set(), {"projectile"}, {"projectile", "bomb"}, {"pedestal_item"}))
    return (detail == PHASE_DECLINE and actors == {"bomb"} and len(lanes["bomb"]) == 1
            and len(doors) == 3 and {d["slot"]: d.get("type") for d in doors}
            == {0: "curse", 2: "treasure", 3: "normal"})


def loss_mask(subject, result, tasks, checks):
    """Rebuild the mask and require the exact union of independently checked labels."""
    geometry = tasks.get(coverage.ROOM_GEOMETRY_TASK)
    doors = tasks.get(DOORS)
    if geometry is None or doors is None or WORLD not in tasks:
        raise ValueError("missing checked room geometry, doors or world")
    fields = {**_room(geometry, _GEOMETRY), **_room(doors, {"doors", "entrances"})}
    leaves = {**geometry.leaves, **doors.leaves}
    full = subject == "frame"
    if full:
        room = tasks.get(ROOM)
        if room is None:
            raise ValueError("missing checked room type")
        labels = _room(room, _GEOMETRY | {"room_type_id"})
        kind = labels["room_type_id"]
        leaf = room.leaves.get(TYPE)
        if (type(kind) is not int or kind not in domains.TRAINING_ROOM_TYPES
                or not valid_type_leaf(leaf)
                or replay.canonical_json(labels) != replay.canonical_json({**geometry.labels["room"], "room_type_id": kind})
                or room.leaves != {**geometry.leaves, TYPE: leaf}):
            raise ValueError("room type or independent geometry disagrees with checked room")
        fields["room_type_id"] = kind
        leaves[TYPE] = leaf
    else:
        reason = checks.get(ROOM, {})
        if (subject != coverage.ROOM_GEOMETRY_SUBJECT or ROOM in tasks
                or reason.get("status") != "rejected"
                or (ROOM, reason.get("rule"), reason.get("detail")) not in DECLINES):
            raise ValueError("unapproved room type decline for auxiliary supervision")
        if not _matches_decline(reason["detail"], fields, tasks[WORLD]):
            raise ValueError("room type decline disagrees with checked geometry, doors or world")
    if (replay.canonical_json(result.labels) != replay.canonical_json({"room": fields})
            or result.leaves != leaves):
        raise ValueError("room supervision differs from checked room and door tasks")
    return {TYPE: full}
