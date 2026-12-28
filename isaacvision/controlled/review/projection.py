"""Project measured Linux tasks onto the exact B, E, A and D model inputs.

These functions operate on independently checked ``TaskLabels``. They have
no access to requested objects, split, scene state, report files or pixels.
Input hashing and duplicate/conflict handling belong to the dataset index.
"""

import re
from copy import deepcopy

from isaacvision.dataset.coverage import (
    DOOR_TRANSITION,
    ROOM_GEOMETRY_SUBJECT,
    ROOM_GEOMETRY_TASK,
)
from isaacvision.dataset.index import Projection
from isaacvision.dataset.replay import LeafConclusion, ReplayError, TaskLabels, TaskRule
from isaacvision.dataset.room_supervision import DECLINES, DRY_DECLINE

from ..effects import bomb_floor, bomb_phases, target_inputs
from ..io import canonical
from ..room import basic_room
from ..world import basic_world, pedestals, prop_inputs
from .hud_projection import hud_projections
from .task_batch import SCREEN

WORLD = "TG-B-WORLD"
ROOM_TASK = "TG-6A-ROOM"
DOOR_TASK = "TG-6B-DOORS-ENTR"
DISPLAY_TASK = "TG-D-PEDESTAL-ITEM"
HUD_TASKS = ("TG-2B-ACTIVE", "TG-2C-POCKET", "TG-2D-TRINKET", "TG-2E-RESOURCES")
_UNRESOLVED = (("bomb", "TG-8C-BOMB-AREA-ENV", "AL-FX-03"), ("projectile", "TG-8A-PROJECTILE", "AL-FX-01"))
_MEASURED = (("TG-8D-CREEP", "AL-FX-04", "creep"), ("TG-8E-SHADOW", "AL-FX-05", "landing shadow"),
             (target_inputs.EXPERT, "AL-IND-01", "reticle"))
MEASURED_TASKS = tuple(task for task, _, _ in _MEASURED)
EFFECT_TASKS = tuple(task for _, task, _ in _UNRESOLVED) + MEASURED_TASKS
PROJECTION_TASKS = (WORLD, ROOM_TASK, DOOR_TASK, ROOM_GEOMETRY_TASK, *HUD_TASKS, DISPLAY_TASK,
                    *MEASURED_TASKS, target_inputs.TASK, prop_inputs.TASK)
TASK_REJECTIONS = frozenset({
    *DECLINES,
    (DISPLAY_TASK, "AL-OBJ-03", "unverified or ambiguous display identity"),
})


def _same(actual, expected):
    return (type(actual) is TaskLabels and actual.leaves == expected.leaves
            and canonical(actual.labels) == canonical(expected.labels))


def check_world(world, tasks):
    """Verify the joint detector result and any simultaneously checked effects."""
    basic_world.detector_load(world.labels)
    if not _same(world, basic_world.expected_labels(WORLD, world.labels)):
        raise ReplayError("AL-ENU-01", "checked world labels or leaves disagree with detector proof")
    for lane, task, rule in _UNRESOLVED:
        if world.labels["world"][lane] and task in tasks:
            raise ReplayError(rule, f"visible {lane} has no verified expert projection")
    for task, rule, kind in _MEASURED:
        if task in tasks and not _same(tasks[task], basic_world.expected_labels(task, world.labels)):
            raise ReplayError(rule, f"checked {kind} labels or leaves differ from detector proof")
    if target_inputs.TASK in tasks:
        if target_inputs.EXPERT not in tasks:
            raise ReplayError("AL-LBL-01", "missing indicator expert for local crop")
        if not _same(tasks[target_inputs.TASK], tasks[target_inputs.EXPERT]):
            raise ReplayError("AL-IND-01", "local crop differs from checked reticle family")


def world_box(labels, subject, route):
    """Resolve a D subject from verified B geometry alone, ignoring stored crops."""
    if route == "prop" and type(subject) is str and subject == prop_inputs.SUBJECT:
        boxes = basic_world.detector_boxes(labels)["prop"]
        if len(boxes) != 1:
            raise ReplayError("AL-LBL-01", "furniture crop has no unique parent target")
        return boxes[0], prop_inputs.POLICY
    if route == "indicator" and type(subject) is str and subject == target_inputs.SUBJECT:
        boxes = basic_world.detector_boxes(labels)["indicator"]
        if len(boxes) != 1:
            raise ReplayError("AL-LBL-01", "reticle crop has no unique parent target")
        return boxes[0], target_inputs.POLICY
    if route != "pedestal_item" or type(subject) is not str or not re.fullmatch(r"pedestal-[012]", subject):
        raise ReplayError("AL-LBL-01", "unsupported world crop subject or route")
    boxes = basic_world.detector_boxes(labels)["pedestal_item"]
    number = int(subject[-1])
    if number >= len(boxes):
        raise ReplayError("AL-LBL-01", "world crop has no parent target")
    return boxes[number], pedestals.ICON_POLICY


def _display_crops(uid, world, objects):
    if not world.labels["world"]["pedestal_item"]:
        # An empty detector lane must agree with the *entire* empty 7B
        # result, including both neighboring object arrays and leaf rules.
        empty = basic_world.expected_labels(pedestals.TASK, world.labels)
        if not _same(objects, empty):
            raise ReplayError("AL-LBL-01", "unexpected display supervision without a detector target")
        return []
    return pedestals.pedestal_crops(uid, world, objects)


def display_rule(prove):
    """Re-measure the complete 7B sibling set on the actual D inputs.

    Both the labeler and validator independently resolve every body, compare
    all display alternatives in its B-derived crop and check object geometry.
    A rejected display cannot be dropped to keep another one in the frame.
    """
    def measure(evidence, replay):
        proof = prove(evidence, replay)
        world = basic_world.world_labels(WORLD, proof)
        objects = basic_world.world_labels(pedestals.TASK, proof, evidence, replay)
        _display_crops(evidence.row["frame_uid"], world, objects)
        return objects

    def validate(evidence, replay, result):
        expected = measure(evidence, replay)
        if not _same(result, expected):
            raise ReplayError("AL-LBL-01", "display siblings differ from independent measurement")
        return frozenset(expected.leaves)

    return TaskRule(lambda: lambda e, r: measure(e, r), validate)


def _displays(uid, world, objects):
    crops = _display_crops(uid, world, objects)
    for i, crop in enumerate(crops):
        subject = crop["subject"]
        item = objects.labels["scene_objects"]["pedestal_items"][i]
        # The B box is already expressed by the crop transform/context.
        # Preserve all other sibling fields, including the two NA reasons.
        prefix = f"/scene_objects/pedestal_items/{i}/"
        target = {k: v for k, v in item.items() if k != "box"}
        leaves = {"/" + k: objects.leaves[prefix + k] for k in target}
        yield Projection("D", subject, crop["route"], TaskLabels(target, leaves), crop)


def checked_indicator(uid, world, tasks):
    """Check all B/effect results and project any independently measured D reticle."""
    check_world(world, tasks)
    if target_inputs.TASK not in tasks or not world.labels["world"]["indicator"]:
        return None
    box, _ = world_box(world.labels, target_inputs.SUBJECT, "indicator")
    crop = target_inputs.crop(uid, box)
    local = tasks[target_inputs.TASK]
    item, = local.labels["combat_effects"]["indicators"]
    fields = {k: item[k] for k in ("kind", "start", "end")}
    leaves = {"/" + k: local.leaves[f"/combat_effects/indicators/0/{k}"] for k in fields}
    return Projection("D", crop["subject"], crop["route"], TaskLabels(fields, leaves), crop)


def checked_prop(uid, world, objects):
    """Bind the complete checked 7A family to the same-frame B geometry."""
    if not world.labels["world"]["prop"]:
        if not _same(objects, basic_world.expected_labels(prop_inputs.EXPERT, world.labels)):
            raise ReplayError("AL-OBJ-05", "unexpected furniture without a detector target")
        return None
    box, _ = world_box(world.labels, prop_inputs.SUBJECT, "prop")
    return prop_inputs.checked_crop(uid, box, objects)


def room_conditions(room, doors, world):
    """Validate the E pair and record a B door transition for audit.

    Only a calibrated interior silhouette proved by all 6B replacements
    qualifies. Endpoints, missing B results and single-door diagnostics
    contribute nothing. The condition describes only the door silhouette on
    this input and does not grant selection priority.
    """
    transition = basic_room.check_room_views(room, doors)
    if world is None:
        return ()
    lanes = basic_world.detector_boxes(world.labels)
    if lanes["bomb"] and (not bomb_phases.isolated_geometry(lanes)
                          or not bomb_floor.expected_stack(lanes["bomb"][0])):
        raise ReplayError("AL-ROOM-04", "unproven room type for bomb composition")
    if not transition:
        return ()
    if not basic_world.isolated_start_player(world.labels):
        basic_room.check_projectile_transition(doors, lanes)
    return (DOOR_TRANSITION,)


def project(uid: str, tasks: dict[str, TaskLabels]) -> list[Projection]:
    """Resolve model supervision from a trusted, complete set of replay tasks.

    The index binds the explicit TG-D task separately from the B parent.
    Diagnostic 7B observations alone cannot generate a D training projection.
    """
    if (type(tasks) is not dict or any(type(v) is not TaskLabels for v in tasks.values())
            or tasks.keys() - {SCREEN, *PROJECTION_TASKS}):
        raise ReplayError("AL-LBL-01", "unexpected or invalid model projection task")
    screen = TaskLabels({"screen": {"playable": True}},
                        {"/screen/playable": LeafConclusion("VALUE", "AL-SCR-01")})
    if not _same(tasks.get(SCREEN), screen):
        raise ReplayError("AL-SCR-01", "expected a checked playable screen")
    if bool({ROOM_TASK, ROOM_GEOMETRY_TASK} & tasks.keys()) != (DOOR_TASK in tasks):
        raise ReplayError("AL-LBL-01", "incomplete room task pair")
    if tasks.keys() & {DISPLAY_TASK, *MEASURED_TASKS, target_inputs.TASK, prop_inputs.TASK} and WORLD not in tasks:
        raise ReplayError("AL-LBL-01", "world task requires the detector")
    result = []
    indicator = None
    conditions = ()
    subject = "frame"
    if ROOM_GEOMETRY_TASK in tasks:
        basic_room.check_geometry(tasks[ROOM_GEOMETRY_TASK])
    if ROOM_TASK in tasks:
        room, doors = tasks[ROOM_TASK], tasks[DOOR_TASK]
        conditions = room_conditions(room, doors, tasks.get(WORLD))
    elif ROOM_GEOMETRY_TASK in tasks:
        if WORLD not in tasks:
            raise ReplayError("AL-LBL-01", "missing world for partial room supervision")
        room, doors = tasks[ROOM_GEOMETRY_TASK], tasks[DOOR_TASK]
        subject = ROOM_GEOMETRY_SUBJECT
        lanes = basic_world.detector_boxes(tasks[WORLD].labels)
        if bomb_phases.isolated_geometry(lanes):
            if bomb_floor.expected_stack(lanes["bomb"][0]):
                raise ReplayError("AL-ROOM-04", "missing measured bomb room task")
            basic_room.check_three_doors(doors)
        else:
            basic_room.check_single_door(doors, lanes)
    if WORLD in tasks:
        world = tasks[WORLD]
        indicator = checked_indicator(uid, world, tasks)
        result.append(Projection("B", "frame", "world", deepcopy(world), conditions=conditions))
    if DOOR_TASK in tasks:
        merged = TaskLabels({"room": deepcopy({**room.labels["room"], **doors.labels["room"]})},
                            {**room.leaves, **doors.leaves})
        result.append(Projection("E", subject, "room", merged))
    result.extend(hud_projections(uid, tasks))
    if DISPLAY_TASK in tasks:
        result.extend(_displays(uid, tasks[WORLD], tasks[DISPLAY_TASK]))
    if indicator is not None:
        result.append(indicator)
    if prop_inputs.TASK in tasks:
        prop = checked_prop(uid, tasks[WORLD], tasks[prop_inputs.TASK])
        if prop is not None:
            result.append(prop)
    return result


def validate_rejections(tasks, rejected):
    """Bind the actual room decline to the measured actors, even on import."""
    if ROOM_TASK not in tasks:
        lanes = basic_world.detector_boxes(tasks[WORLD].labels)
        isolated = bomb_phases.isolated_geometry(lanes)
        if isolated and bomb_floor.expected_stack(lanes["bomb"][0]):
            raise ReplayError("AL-ROOM-04", "room decline disagrees with measured world")
        detail = basic_room.PHASE_DECLINE if isolated else DRY_DECLINE
        if (ROOM_TASK, "AL-ROOM-04", detail) not in rejected:
            raise ReplayError("AL-ROOM-04", "room decline disagrees with measured world")


def project_checked_groups(uid: str, tasks: dict[str, TaskLabels]) -> list[Projection]:
    """Project the accepted groups of the fixed Linux release rule set.

    The index has checked the exact recorded decline and both restores.
    An isolated bomb requires the three measured doors; a dry room requires
    one ordinary door. Geometry must be independently measured even if the
    room type passes. An ambiguous display suppresses the entire D group.
    """
    required = {SCREEN, WORLD, DOOR_TASK, ROOM_GEOMETRY_TASK, *HUD_TASKS, *MEASURED_TASKS,
                target_inputs.TASK, prop_inputs.TASK}
    if (type(tasks) is not dict or not required <= tasks.keys()
            or type(tasks[WORLD]) is not TaskLabels):
        raise ReplayError("AL-LBL-01", "incomplete controlled task set")
    result = project(uid, tasks)
    if DISPLAY_TASK not in tasks and not tasks[WORLD].labels["world"]["pedestal_item"]:
        raise ReplayError("AL-LBL-01", "declined display task has no detector target")
    return result
