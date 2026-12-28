"""Project the measured basic v1.7.9b room proof onto room task labels.

The callback supplied to :func:`room_rules` owns the world-layer enumeration,
source/ablation trust and proof that only the measured basic room is present.
This module never reads the observation or hidden game fields.  It only
checks the returned geometric contract against the exact measured screen
layout and independently builds both task-label sets from that proof.
"""

from __future__ import annotations

from math import isfinite

from isaacvision.dataset import room_supervision
from isaacvision.dataset.replay import (
    LeafConclusion,
    ReplayError,
    TaskDeclined,
    TaskLabels,
    TaskRule,
)
from isaacvision.dataset.room_supervision import DRY_DECLINE, PHASE_DECLINE

from ..effects import bomb_floor, bomb_phases
from ..io import canonical, digest
from ..world import basic_world
from . import door_edits, door_poses, dry_room

__all__ = ["PHASE_DECLINE", "check_geometry", "check_projectile_transition", "check_room_views",
           "check_single_door", "check_three_doors", "geometry_rule", "room_rules"]

_WIDTH, _HEIGHT = 854, 480
_LOGICAL_WIDTH, _LOGICAL_HEIGHT = 427, 240

_ROOM = "AL-ROOM-01"
_DOOR = "AL-ROOM-02"
_ENTRANCE = "AL-ROOM-03"
_TYPE = "AL-ROOM-04"
_DECOR = "AL-ROOM-05"
_GEOMETRY = "AL-RPL-03"

_TASK_ROOM = "TG-6A-ROOM"
_TASK_DOOR = "TG-6B-DOORS-ENTR"

_FLOOR_BOX_PX = (89, 58, 765, 422)
_FLOOR_BOX = {
    "x_min": 89 / _WIDTH,
    "y_min": 58 / _HEIGHT,
    "x_max": 765 / _WIDTH,
    "y_max": 422 / _HEIGHT,
}
_FLOOR_OUTLINE = (
    {"x": 89 / _WIDTH, "y": 58 / _HEIGHT},
    {"x": 765 / _WIDTH, "y": 58 / _HEIGHT},
    {"x": 765 / _WIDTH, "y": 422 / _HEIGHT},
    {"x": 89 / _WIDTH, "y": 422 / _HEIGHT},
)
_WALLS = {
    "left": (-15, -46, 89, 526),
    "right": (765, -46, 869, 526),
    "up": (89, -46, 765, 58),
    "down": (89, 422, 765, 526),
}
_WALL_ORDER = ("left", "right", "up", "down")
_DOOR_BOXES_PX = {
    0: (27, 190, 93, 288),
    2: (761, 192, 837, 290),
    3: (377, 418, 475, 480),
}
_DOOR_TYPES = {0: "curse", 2: "treasure", 3: "normal"}
_DOOR_SLOTS = frozenset(_DOOR_BOXES_PX)
_EPSILON = 1e-9


def _fail(rule: str, reason: str) -> None:
    raise ReplayError(rule, reason)


def _number(value: object) -> bool:
    return type(value) in (int, float) and isfinite(value)


def _close(first: object, second: float) -> bool:
    return _number(first) and abs(float(first) - second) <= _EPSILON


def _sha(value: object) -> bool:
    return (type(value) is str and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


def _projected_box(value: object, rule: str, where: str) -> tuple[int, int, int, int]:
    if type(value) not in (list, tuple) or len(value) != 4:
        _fail(rule, f"invalid {where} pixel box")
    if any(type(item) is not int for item in value):
        _fail(rule, f"invalid {where} pixel box")
    left, top, right, bottom = value
    if not (left < right and top < bottom):
        _fail(rule, f"empty {where} pixel box")
    return left, top, right, bottom


def _box_px(value: object, rule: str, where: str) -> tuple[int, int, int, int]:
    left, top, right, bottom = _projected_box(value, rule, where)
    if not (0 <= left < right <= _WIDTH and 0 <= top < bottom <= _HEIGHT):
        _fail(rule, f"invalid or empty {where} pixel box")
    return left, top, right, bottom


def _normalized_box(value: object, px: tuple[int, int, int, int],
                    rule: str, where: str) -> None:
    if type(value) is not dict or set(value) != {"x_min", "y_min", "x_max", "y_max"}:
        _fail(rule, f"invalid {where} normalized box")
    left, top, right, bottom = px
    expected = (left / _WIDTH, top / _HEIGHT, right / _WIDTH, bottom / _HEIGHT)
    observed = (value["x_min"], value["y_min"], value["x_max"], value["y_max"])
    if not all(_close(actual, wanted) for actual, wanted in zip(observed, expected, strict=True)):
        _fail(rule, f"{where} normalized box is not a half-open projection of box_px")


def _contribution(value: object, rule: str, where: str) -> tuple[int, int, int, int]:
    if type(value) is not dict:
        _fail(rule, f"missing {where} contribution")
    for key in ("changed_rgb", "box_px", "box"):
        if key not in value:
            _fail(rule, f"incomplete {where} contribution")
    changed = value["changed_rgb"]
    if type(changed) is not int or changed <= 0:
        _fail(rule, f"empty {where} contribution")
    px = _box_px(value["box_px"], rule, where)
    area = (px[2] - px[0]) * (px[3] - px[1])
    if changed > area:
        _fail(rule, f"impossible {where} contribution count")
    _normalized_box(value["box"], px, rule, where)
    for key in ("native_mask_sha256", "mask_sha256"):
        if key in value and not _sha(value[key]):
            _fail(rule, f"invalid {where} contribution digest")
    return px


def _floor(proof: dict) -> tuple[int, int, int, int]:
    if "floor" not in proof or type(proof["floor"]) is not dict:
        _fail(_ROOM, "missing floor proof")
    floor = proof["floor"]
    if floor.get("status") != "matched":
        _fail(_ROOM, "floor geometry is not matched")
    reason = floor.get("reason")
    if type(reason) is not str or not reason.strip():
        _fail(_ROOM, "floor proof requires a reason")
    if floor.get("water_transfer") is not None:
        _fail(_ROOM, "water transfer is outside the measured basic room")
    if type(floor.get("draw")) is not int or floor["draw"] < 0:
        _fail(_ROOM, "invalid floor draw proof")
    box = floor.get("floor_box")
    if type(box) is not dict or set(box) != set(_FLOOR_BOX):
        _fail(_ROOM, "invalid floor_box")
    if not all(_close(box[key], _FLOOR_BOX[key]) for key in _FLOOR_BOX):
        _fail(_ROOM, "floor_box differs from the measured basic room")

    outline = floor.get("floor_outline")
    if type(outline) is not list or len(outline) != len(_FLOOR_OUTLINE):
        _fail(_ROOM, "floor_outline is not the measured complete rectangle")
    for point, expected in zip(outline, _FLOOR_OUTLINE, strict=True):
        if (type(point) is not dict or set(point) != {"x", "y"}
                or not _close(point["x"], expected["x"])
                or not _close(point["y"], expected["y"])):
            _fail(_ROOM, "floor_outline differs from the clockwise measured rectangle")
    return _FLOOR_BOX_PX


def _walls(proof: dict, floor_px: tuple[int, int, int, int]) -> None:
    if "walls" not in proof or type(proof["walls"]) is not dict:
        _fail(_ROOM, "missing walls proof")
    walls = proof["walls"]
    if walls.get("status") != "candidate":
        _fail(_ROOM, "walls are not a closed basic-room candidate")
    reason = walls.get("reason")
    if type(reason) is not str or not reason.strip():
        _fail(_ROOM, "walls proof requires a reason")
    items = walls.get("walls")
    if type(items) is not list or len(items) != 4:
        _fail(_ROOM, "walls proof must contain exactly four strips")
    seen = set()
    for item in items:
        if type(item) is not dict or item.get("side") not in _WALLS:
            _fail(_ROOM, "invalid wall strip")
        side = item["side"]
        if side in seen:
            _fail(_ROOM, "duplicate wall side")
        seen.add(side)
        if (type(item.get("draw")) is not int or item["draw"] < 0
                or type(item.get("first")) is not int or item["first"] < 0
                or item["first"] % 2):
            _fail(_ROOM, "invalid wall primitive")
        projected = _projected_box(item.get("box"), _ROOM, f"{side} wall projected")
        if projected != _WALLS[side]:
            _fail(_ROOM, f"{side} wall projection differs from the measured room")
        px = _contribution(item.get("contribution"), _GEOMETRY, f"{side} wall")
        left, top, right, bottom = _WALLS[side]
        clip = (max(0, left), max(0, top), min(_WIDTH, right), min(_HEIGHT, bottom))
        if not (clip[0] <= px[0] < px[2] <= clip[2]
                and clip[1] <= px[1] < px[3] <= clip[3]):
            _fail(_GEOMETRY, f"{side} wall contribution is displaced from its projection")
    if seen != set(_WALLS):
        _fail(_ROOM, "walls do not contain all four sides")

    left, right, up, down = (_WALLS[side] for side in _WALL_ORDER)
    floor_left, floor_top, floor_right, floor_bottom = floor_px
    if not (
        left[0] < floor_left < floor_right < right[2]
        and up[1] < floor_top < floor_bottom < down[3]
        and left[2] == up[0] == down[0] == floor_left
        and right[0] == up[2] == down[2] == floor_right
        and up[3] == floor_top
        and down[1] == floor_bottom
        and left[1] == right[1] == up[1]
        and left[3] == right[3] == down[3]
    ):
        _fail(_ROOM, "four wall projections do not close the measured floor")


def _floor_geometry(proof: dict) -> tuple[int, int, int, int]:
    if type(proof) is not dict:
        _fail(_ROOM, "proof callback did not return a mapping")
    floor_px = _floor(proof)
    _walls(proof, floor_px)
    return floor_px


def _single_door_inventory(proof):
    if {"open_doors", "tutorial", "lower_door", "bomb_floor", "isolated_bomb", "creeps"} & proof.keys():
        _fail(_DOOR, "conflicting single-door evidence")
    dry_room.check_address(proof["single_door"])
    basic_world.check_dry_inventory(proof.get("world"), proof["single_door"][1], proof=proof)


def _tutorial_room_type(proof: dict) -> int:
    if "single_door" in proof:
        _single_door_inventory(proof)
        raise TaskDeclined(_TYPE, DRY_DECLINE)
    world = proof.get("world")
    if ("isolated_bomb" in proof or "bomb_floor" in proof
            or type(world) is dict and world.get("bomb") and "tutorial" in proof):
        # Only the individually measured isolated bomb stacks can reach this
        # branch. A missing asset, a failed start check or a different world
        # is never a local decline. 6B still has to compare every door pose.
        if (proof.get("isolated_bomb") is not True or "lower_door" in proof
                or not bomb_phases.isolated_geometry(world)):
            _fail(_TYPE, "unexpected isolated bomb room evidence")
        _door_geometry(proof, _FLOOR_BOX_PX)
        stack = bomb_floor.expected_stack(world["bomb"][0])
        if stack is None:
            if ("bomb_floor" in proof or proof.get("tutorial") != {
                    "status": "unresolved", "room_type_id": None,
                    "reason": "tutorial_strokes_occluded_or_changed"}):
                _fail(_TYPE, "unexpected isolated bomb room evidence")
            raise TaskDeclined(_TYPE, PHASE_DECLINE)
        if (proof.get("bomb_floor") != stack or proof.get("tutorial") != {
                "status": "candidate", "reason": "visible_new_run_controls_and_closed_room",
                "room_type_id": 1}):
            _fail(_TYPE, "missing isolated bomb floor proof")
    if "tutorial" not in proof or type(proof["tutorial"]) is not dict:
        _fail(_TYPE, "missing tutorial room proof")
    tutorial = proof["tutorial"]
    if tutorial.get("status") != "candidate":
        _fail(_TYPE, "tutorial room type is not a candidate")
    reason = tutorial.get("reason")
    if type(reason) is not str or not reason.strip():
        _fail(_TYPE, "tutorial proof requires a reason")
    room_type = tutorial.get("room_type_id")
    if type(room_type) is not int or room_type != 1:
        _fail(_TYPE, "tutorial room type 1 is not proven")
    return 1


def _ranges(value: object, rule: str, claimed: set[tuple[int, int, int]], layers: int) -> None:
    if type(value) is not list or len(value) != layers:
        _fail(rule, "unexpected door layer count")
    for span in value:
        if (type(span) not in (list, tuple) or len(span) != 3
                or any(type(number) is not int for number in span)):
            _fail(rule, "invalid open door layer range")
        draw, first, count = span
        if draw < 0 or first < 0 or first % 2 or count != 2:
            _fail(rule, "invalid open door layer range")
        spread = (draw, first, count)
        if spread in claimed:
            _fail(rule, "duplicate open door layer range")
        claimed.add(spread)


def _door_slot(px: tuple[int, int, int, int],
               floor_px: tuple[int, int, int, int]) -> int:
    left, top, right, bottom = px
    cx, cy = (left + right) / 2, (top + bottom) / 2
    floor_left, floor_top, floor_right, floor_bottom = floor_px
    if cx < floor_left and floor_top < cy < floor_bottom:
        return 0
    if cx > floor_right and floor_top < cy < floor_bottom:
        return 2
    if floor_left < cx < floor_right and cy < floor_top:
        return 1
    if floor_left < cx < floor_right and cy > floor_bottom:
        return 3
    _fail(_DOOR, "door slot cannot be proven from its visible geometry")


def _door_geometry(proof: dict, floor_px: tuple[int, int, int, int]):
    if "open_doors" not in proof or type(proof["open_doors"]) is not dict:
        _fail(_DOOR, "missing open door proof")
    proof_doors = proof["open_doors"]
    if proof_doors.get("status") != "candidate":
        _fail(_DOOR, "open door templates are not candidate")
    reason = proof_doors.get("reason")
    if type(reason) is not str or not reason.strip():
        _fail(_DOOR, "open door proof requires a reason")
    window = None
    if "stack" in proof_doors or reason == "door_window_templates_match":
        stack = proof_doors.get("stack")
        window = door_poses.lookup(stack) if _sha(stack) else None
        if (window is None or reason != "door_window_templates_match"
                or {"isolated_bomb", "single_door", "lower_door"} & proof.keys()):
            _fail(_DOOR, "unverified door window")
        if window.world is not None and digest(canonical(proof.get("world"))) != window.world:
            _fail(_DOOR, "shutter stack differs from measured world")
    raw = proof_doors.get("doors")
    if type(raw) is not list or len(raw) != len(_DOOR_SLOTS):
        _fail(_DOOR, "open door proof must contain exactly the three measured doors")
    seen, claimed = set(), set()
    for item in raw:
        if type(item) is not dict or "contribution" not in item:
            _fail(_DOOR, "missing open door contribution")
        px = _contribution(item["contribution"], _GEOMETRY, "open door")
        slot = _door_slot(px, floor_px)
        shutters = window is not None and window.slot == slot
        if px != (window.box if shutters else _DOOR_BOXES_PX.get(slot)):
            _fail(_GEOMETRY, "door contribution differs from the measured visible box")
        declared = item.get("slot")
        if type(declared) is not int or declared != slot or slot in seen:
            _fail(_DOOR, "reported door slot disagrees with visible geometry")
        seen.add(slot)
        if item.get("type") != _DOOR_TYPES[slot] or item.get("state") != ("shutters" if shutters else "open"):
            _fail(_DOOR, "door type or state differs from the measured appearance")
        _ranges(item.get("ranges"), _DOOR, claimed, 4 if shutters else 2)
        if window and item["ranges"][0][0] != 6 + door_poses.SLOTS.index(slot):
            _fail(_DOOR, "displaced door in measured window")
    if seen != _DOOR_SLOTS:
        _fail(_DOOR, "visible door slots are incomplete")
    return raw, window


def _doors(proof: dict, floor_px: tuple[int, int, int, int], replay) -> TaskLabels:
    raw, window = _door_geometry(proof, floor_px)
    # Only 6B needs these substitutions. A failed door comparison should
    # not remove otherwise valid world or floor evidence from the frame.
    inventory = {p.id: p.replacements for g in replay.inventory for p in g.primitives}
    for item in raw:
        slot = item["slot"]
        ranges = item["ranges"]
        draw = ranges[0][0]
        if any(tuple(r) != (draw, 2 * i, 2) for i, r in enumerate(ranges)):
            _fail(_DOOR, "unverified door address")
        address = f"d{draw}-t0-n2"
        pose = window.pose if window and slot == window.slot else 0
        if (inventory.get(address) != door_edits.KEYS[slot]
                or any(inventory.get(f"d{draw}-t{first}-n2") != () for _, first, _ in ranges[1:])
                or replay.matching_candidates(address, f"door-{slot}", lambda rgb: rgb) != (f"door-{pose}",)):
            _fail(_DOOR, "missing or ambiguous full-input door pose")
    return _three_projection(window)


def _door(slot):
    return _door_box(slot, _DOOR_TYPES[slot], _DOOR_BOXES_PX[slot])


def _door_box(slot, kind, box):
    left, top, right, bottom = box
    return {"slot": slot, "type": kind, "state": None,
            "box": {"x_min": left / _WIDTH, "y_min": top / _HEIGHT,
                    "x_max": right / _WIDTH, "y_max": bottom / _HEIGHT}}


def _room_labels(proof: dict) -> TaskLabels:
    _floor_geometry(proof)
    return _room_projection(_tutorial_room_type(proof))


def _geometry_projection():
    labels = {
        "room": {
            "shape": "normal",
            "floor_box": dict(_FLOOR_BOX),
            "floor_outline": [dict(point) for point in _FLOOR_OUTLINE],
            "functional_decorations": [],
            "water_current_direction": "none",
        }
    }
    leaves = {
        "/room/shape": LeafConclusion("VALUE", _ROOM),
        "/room/functional_decorations": LeafConclusion("VALUE", _DECOR),
        "/room/water_current_direction": LeafConclusion("VALUE", _DECOR),
    }
    for key in _FLOOR_BOX:
        leaves[f"/room/floor_box/{key}"] = LeafConclusion("VALUE", _ROOM)
    for index in range(len(_FLOOR_OUTLINE)):
        for key in ("x", "y"):
            leaves[f"/room/floor_outline/{index}/{key}"] = LeafConclusion("VALUE", _ROOM)
    return TaskLabels(labels, leaves)


def _room_projection(room_type):
    result = _geometry_projection()
    result.labels["room"]["room_type_id"] = room_type
    result.leaves[room_supervision.TYPE] = LeafConclusion("VALUE", _TYPE)
    return result


def _door_labels(proof: dict, replay) -> TaskLabels:
    if type(proof) is dict and proof.keys() == {"lower_door"}:
        item = proof["lower_door"]
        if (type(item) is not dict or item.keys() != {"floor_px", "contribution"}
                or _box_px(item["floor_px"], _DOOR, "floor") not in (_FLOOR_BOX_PX, (89, 0, 765, 422))):
            _fail(_DOOR, "unverified lower edge")
        px = _contribution(item["contribution"], _GEOMETRY, "closed door")
        # Either measured boundary shows the entire bottom edge between
        # both corners, exactly one normal room-width across.
        slot = _door_slot(px, item["floor_px"])
        if slot != 3 or px != _DOOR_BOXES_PX[slot]:
            _fail(_DOOR, "unsupported or displaced lower door")
        return _door_projection([_door(slot)])
    floor_px = _floor_geometry(proof)
    if "single_door" in proof:
        _single_door_inventory(proof)
        slot, box = dry_room.normal_door(proof["single_door"], replay, empty_stack=proof.get("empty_stack"),
                                          projectile_stack=proof.get("projectile_stack"),
                                          pure_stack=proof.get("pure_stack"))
        if _door_slot(box, floor_px) != slot:
            _fail(_DOOR, "ordinary door disagrees with visible boundary")
        return _door_projection([_door_box(slot, "normal", box)])
    return _doors(proof, floor_px, replay)


def _three_projection(window=None):
    doors = [_door_box(slot, _DOOR_TYPES[slot], window.box) if window and slot == window.slot
             else _door(slot) for slot in door_poses.SLOTS]
    return _door_projection(doors, intermediate=window.slot if window and window.pose > 1 else None)


def _door_projection(doors, *, intermediate=None):
    labels = {"room": {"doors": doors, "entrances": []}}
    leaves = {"/room/entrances": LeafConclusion("VALUE", _ENTRANCE)}
    for index, door in enumerate(doors):
        base = f"/room/doors/{index}"
        for key in ("slot", "type"):
            leaves[f"{base}/{key}"] = LeafConclusion("VALUE", _DOOR)
        # The stable-state enum is inapplicable to a proven transition.
        # Endpoint silhouettes instead have both static and transition
        # aliases with identical inputs. Neither case establishes traversal.
        leaves[f"{base}/state"] = (
            LeafConclusion("NA", _DOOR, "visible_door_transition") if door["slot"] == intermediate
            else LeafConclusion("UNK", _DOOR, "stable_and_transition_poses_match"))
        for key in ("x_min", "y_min", "x_max", "y_max"):
            leaves[f"{base}/box/{key}"] = LeafConclusion("VALUE", _GEOMETRY)
    return TaskLabels(labels, leaves)


def _same_labels(result: TaskLabels, expected: TaskLabels) -> bool:
    if type(result) is not TaskLabels:
        return False
    try:
        return (canonical(result.labels) == canonical(expected.labels)
                and result.leaves == expected.leaves)
    except (TypeError, ValueError):
        return False


def _same_room(result, expected):
    # The optional explanation is annotation metadata. The visible type,
    # its rule, independent geometry and all other leaves must still match.
    if type(result) is not TaskLabels or type(result.leaves) is not dict:
        return False
    leaf = result.leaves.get(room_supervision.TYPE)
    if not room_supervision.valid_type_leaf(leaf):
        return False
    return _same_labels(result, TaskLabels(expected.labels, {**expected.leaves, room_supervision.TYPE: leaf}))


def check_room_views(room: TaskLabels, doors: TaskLabels) -> bool:
    """Validate both projections; return whether one door is visibly intermediate."""
    if not _same_room(room, _room_projection(1)):
        _fail(_ROOM, "unsupported checked room projection")
    if _same_labels(doors, _three_projection()):
        return False
    if any(p.pose > 1 and _same_labels(doors, _three_projection(p))
           for p in door_poses.measurements().values()):
        return True
    _fail(_DOOR, "unsupported checked door projection")


def check_projectile_transition(doors: TaskLabels, lanes: dict) -> None:
    """Cross-check a validated non-endpoint 6B against all 21 checked B lanes.

    Only real replay supplies the door pose and evidence of visibility. On
    re-projection, bind the complete door labels and leaves to one of the
    measured full detector inventories, including the player's exact box.
    """
    world = digest(canonical(lanes))
    if not any(p.pose > 1 and p.world == world and _same_labels(doors, _three_projection(p))
               for p in door_poses.shot_measurements().values()):
        _fail(_DOOR, "door transition disagrees with measured world")


def check_three_doors(doors: TaskLabels) -> None:
    """Require the three static silhouettes in the isolated bomb composition."""
    if not _same_labels(doors, _three_projection()):
        _fail(_DOOR, "unsupported checked door projection")


def check_single_door(doors: TaskLabels, lanes: dict) -> None:
    """Validate dry-room 6B against the checked B inventory without supplying a type."""
    for slot, box in dry_room.normal_door_boxes():
        if _same_labels(doors, _door_projection([_door_box(slot, "normal", box)])):
            basic_world.check_dry_inventory(lanes, slot)
            return
    _fail(_DOOR, "expected a measured ordinary single door")


def check_geometry(result: TaskLabels) -> None:
    """Require every measured non-type field and conclusion, and nothing else."""
    if not _same_labels(result, _geometry_projection()):
        _fail(_ROOM, "unsupported checked room geometry")


def geometry_rule(prove) -> TaskRule:
    """Build the training-only rule for closed, fully enumerated dry rooms.

    The scene measurement verifies the dry surface, decorations, world
    inventory and floor ablation. A lower-edge crop is insufficient. The
    independent 6B task must still prove the entire door inventory. Neither
    the result nor the rejection of the type classifier supplies this proof.
    """
    if not callable(prove):
        raise TypeError("geometry_rule requires a callable proof")

    def measure(evidence, replay):
        proof = prove(evidence, replay)
        floor = _floor_geometry(proof)
        if "lower_door" in proof or type(proof.get("world")) is not dict:
            _fail(_ROOM, "incomplete basic-room inventory")
        if "single_door" in proof:
            _single_door_inventory(proof)
        else:
            _door_geometry(proof, floor)
        return _geometry_projection()

    def validate(evidence, replay, result):
        expected = measure(evidence, replay)
        if not _same_labels(result, expected):
            _fail(_ROOM, "room geometry differs from independent measurement")
        return frozenset(expected.leaves)

    return TaskRule(lambda: lambda e, r: measure(e, r), validate)


def room_rules(prove):
    """Build the two room task rules over one trusted scene-proof callback.

    ``prove(evidence, replay)`` supplies the caller's measured basic-room
    proof or a separate lower doorway proof with no room type. The latter
    can only be used for 6B. Both the labeler and validator invoke it
    independently; the validator never trusts the labeler's values or keys.

    Args:
        prove: Callable ``(ReplayEvidence, ReplayPass) -> dict`` that proves
            the measured v1.7.9b basic scene and rejects every other frame.

    Returns:
        A mapping with ``TG-6A-ROOM`` and ``TG-6B-DOORS-ENTR`` local
        ``TaskRule`` objects.  Their labels cover only the measured scene and
        door state is null: ``UNK`` for stable/transition aliases and
        ``NA`` for a uniquely identified interior appearance.
    """
    if not callable(prove):
        raise TypeError("room_rules requires a callable proof")

    def build_room(evidence, replay):
        return _room_labels(prove(evidence, replay))

    def build_doors(evidence, replay):
        return _door_labels(prove(evidence, replay), replay)

    def validate_room(evidence, replay, result):
        expected = build_room(evidence, replay)
        if not _same_room(result, expected):
            _fail(_ROOM, "room labels differ from the visible proof")
        return frozenset(expected.leaves)

    def validate_doors(evidence, replay, result):
        expected = build_doors(evidence, replay)
        if not _same_labels(result, expected):
            _fail(_DOOR, "door labels differ from the visible proof")
        return frozenset(expected.leaves)

    return {
        _TASK_ROOM: TaskRule(lambda: lambda e, r: build_room(e, r), validate_room),
        _TASK_DOOR: TaskRule(lambda: lambda e, r: build_doors(e, r), validate_doors),
    }
