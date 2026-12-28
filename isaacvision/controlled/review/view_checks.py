"""Reconstruct model input references inside each independent diagnostic pass."""

import re

from isaacvision.dataset.index import model_input_key
from isaacvision.dataset.observations import checked_labels
from isaacvision.dataset.replay import LeafConclusion, ReplayError, TaskLabels
from isaacvision.dataset.views import FRAME_HEIGHT, FRAME_WIDTH

from ..effects import target_inputs
from ..world import pedestals, prop_inputs
from .hud_projection import hud_projections
from .projection import (
    DOOR_TASK,
    EFFECT_TASKS,
    HUD_TASKS,
    ROOM_TASK,
    WORLD,
    checked_indicator,
    checked_prop,
    room_conditions,
)
from .task_batch import SCREEN

_STATUSES = ("checked", "rejected", "blocked")


def _valid_outcome(outcome):
    if type(outcome) is not dict:
        raise ValueError("invalid task result")
    if outcome.get("status") not in _STATUSES:
        raise ValueError("invalid task result status")


def _checked(outcomes, task):
    if task not in outcomes:
        return None
    outcome = outcomes[task]
    if outcome["status"] == "checked":
        return TaskLabels(*checked_labels(outcome))
    return None


def check_world_conditions(outcomes: dict, views: dict) -> tuple[str, ...]:
    """Recompute the same-frame door transition from checked B and full E tasks."""
    world = _checked(outcomes, WORLD)
    room, doors = _checked(outcomes, ROOM_TASK), _checked(outcomes, DOOR_TASK)
    expected = ()
    if world is not None and room is not None and doors is not None:
        # Historical audits used explicit open/closed states. They carry
        # no transition proof and cannot contribute to this counter.
        if "world_conditions" not in views and all(
                leaf.state == "VALUE" for key, leaf in doors.leaves.items() if key.endswith("/state")):
            return ()
        expected = room_conditions(room, doors, world)
    if not expected and "world_conditions" not in views:
        return ()
    if (not expected or views.get("world_conditions") != list(expected)
            or not {"B", "E"} <= {v["view"] for v in views["entries"]}):
        raise ValueError("unbound diagnostic world condition")
    return expected


def check_views(uid: str, model_rgb: bytes, outcomes: dict) -> dict:
    """List B, E and measured HUD and world crops of one verified presentation.

    Truly absent or legally rejected/blocked tasks supply no references, while
    malformed outcomes are rejected. Checked world and creep results must match
    the proof-derived labels and every leaf rule/reason. E requires both
    complete room groups. The optional ``world_conditions`` records the
    measured door transition on this input. References, input hashes and
    diagnostic conditions confer no training authorization.
    """
    if type(uid) is not str or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,775}", uid):
        raise ValueError("invalid frame UID")
    if type(model_rgb) is not bytes or len(model_rgb) != FRAME_WIDTH * FRAME_HEIGHT * 3:
        raise ValueError("expected complete 854×480 RGB8 model input")
    if type(outcomes) is not dict:
        raise ValueError("invalid task results")
    for outcome in outcomes.values():
        _valid_outcome(outcome)

    entries = []
    result = {"training_eligible": False, "entries": entries, "three_views": False}
    screen = _checked(outcomes, SCREEN)
    if screen is None:
        return result
    if (screen.leaves != {"/screen/playable": LeafConclusion("VALUE", "AL-SCR-01")}
            or type(screen.labels["screen"]["playable"]) is not bool):
        raise ReplayError("AL-SCR-01", "invalid screen result")
    if not screen.labels["screen"]["playable"]:
        return result

    def append(view, route, crop=None):
        entries.append({"view": view, "subject": crop["subject"] if crop else "frame",
                        "route": route, "input": model_input_key(model_rgb, view, route, crop),
                        "crop": crop})

    world = _checked(outcomes, WORLD)
    indicator = None
    if world is not None:
        effects = {k: v for k in (*EFFECT_TASKS, target_inputs.TASK) if (v := _checked(outcomes, k)) is not None}
        indicator = checked_indicator(uid, world, effects)
        append("B", "world")
    room, doors = _checked(outcomes, ROOM_TASK), _checked(outcomes, DOOR_TASK)
    if room is not None and doors is not None:
        conditions = room_conditions(room, doors, world)
        if conditions:
            result["world_conditions"] = list(conditions)
        append("E", "room")
    hud = {k: v for k in HUD_TASKS if (v := _checked(outcomes, k)) is not None}
    for item in hud_projections(uid, hud):
        append("A", item.route, item.crop)
    if world is not None:
        objects = _checked(outcomes, pedestals.TASK)
        if objects is not None and (world.labels["world"]["pedestal_item"]
                                    or objects.labels.get("scene_objects", {}).get("pedestal_items")):
            for crop in pedestals.pedestal_crops(uid, world, objects):
                append("D", crop["route"], crop)
    if indicator is not None:
        append("D", indicator.route, indicator.crop)
    if world is not None and (objects := _checked(outcomes, prop_inputs.EXPERT)) is not None:
        prop = checked_prop(uid, world, objects)
        if prop is not None:
            append("D", prop.route, prop.crop)
    present = {entry["view"] for entry in entries}
    result["three_views"] = {"B", "E"} <= present and bool(present & {"A", "D"})
    return result
