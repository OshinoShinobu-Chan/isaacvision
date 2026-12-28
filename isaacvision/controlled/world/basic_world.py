"""Complete detector supervision and verified empty arrays for the basic scene."""

from dataclasses import asdict

from isaacvision.dataset.coverage import WORLD_LANES, world_load
from isaacvision.dataset.replay import LeafConclusion, ReplayError, TaskLabels, TaskRule
from isaacvision.dataset.views import (
    creep_components,
    decode_creep_mask,
    frame_norm_box,
)

from ..effects import bomb_templates, effect_volleys, pure_volleys, target_inputs
from ..io import canonical
from ..room import dry_room
from . import bed_templates, pedestal_geometry, pedestals, prop_inputs

_WORLD = "TG-B-WORLD"
_INDICATOR = target_inputs.EXPERT
_SHADOW = "TG-8E-SHADOW"
_ENUM = "AL-ENU-01"
_EMPTY = "AL-ENU-02"
_BOX = "AL-RPL-03"
_CREEP = "AL-FX-04"
_INDICATOR_RULE = "AL-IND-01"
_SHADOW_RULE = "AL-FX-05"
_PLAYER_BOX = (399, 308, 455, 374)
_INDICATOR_BOXES = (
    (557, 339, 611, 375),
    (551, 337, 615, 377),
    (245, 339, 299, 375),
    (239, 337, 303, 377),
)
_SHADOW_BOXES = (
    (528, 348, 648, 396),
    (524, 346, 652, 398),
    (520, 344, 654, 400),
    (212, 346, 340, 398),
    (516, 342, 658, 400),
    (204, 342, 346, 400),
)
_CREEP_KINDS = ("red", "green", "yellow", "white", "black", "brown", "blue")
_CREEP_LIMIT = 6
_CREEP_COUNTS = 4096
_CREEP_WIDTH = 854
_CREEP_HEIGHT = 480
_ARRAYS = {
    "TG-3B-FAMILIAR": ("friendly_units", {"familiars": "AL-FRD-02"}),
    "TG-4A-ENEMY": ("enemy_units", {"normal_enemies": "AL-ENM-01"}),
    "TG-4B-BOSS": ("enemy_units", {"bosses": "AL-ENM-02"}),
    "TG-5-NEUTRAL": (None, {"neutral_units": "AL-NEU-01"}),
    prop_inputs.EXPERT: ("scene_objects", {
        "obstacles": "AL-OBJ-01", "mechanisms": "AL-OBJ-01", "props": "AL-OBJ-05"}),
    "TG-7B-PICKUP-CHEST-PEDESTAL": ("scene_objects", {
        "pickups": "AL-OBJ-02", "chests": "AL-OBJ-02", "pedestal_items": "AL-OBJ-03"}),
    "TG-7C-INTERACT": ("scene_objects", {"interactables": "AL-OBJ-04"}),
    "TG-8A-PROJECTILE": ("combat_effects", {"projectiles": "AL-FX-01"}),
    "TG-8B-BEAM": ("combat_effects", {"beams_and_melee": "AL-FX-02"}),
    "TG-8C-BOMB-AREA-ENV": ("combat_effects", {
        "bombs": "AL-FX-03", "area_effects": "AL-FX-03", "environmental_effects": "AL-FX-03"}),
    "TG-8D-CREEP": ("combat_effects", {"creeps": "AL-FX-04"}),
    "TG-8E-SHADOW": ("combat_effects", {"landing_shadows": _SHADOW_RULE}),
    "TG-8F-INDICATOR": ("combat_effects", {"indicators": "AL-IND-01"}),
}


def _validated(proof):
    # Do not let a newly supported composition silently acquire empty arrays.
    lanes = proof.get("world") if type(proof) is dict else None
    if (type(lanes) is not dict or lanes.keys() != set(WORLD_LANES)
            or any(type(items) is not list for items in lanes.values())
            or len(lanes["player"]) != 1 or len(lanes["projectile"]) > 128
            or len(lanes["creeps"]) > _CREEP_LIMIT
            or (lanes["pedestal_item"] and (
                lanes["bomb"] or lanes["projectile"] or (tuple(lanes["pedestal_item"]) != pedestals.OCCLUDED
                                        and not pedestal_geometry.supported(tuple(lanes["pedestal_item"])))))
            or any(items for lane, items in lanes.items()
                   if lane not in ("player", "projectile", "bomb", "pedestal_item", "creeps",
                                   "landing_shadows", "indicator", "prop"))
            or (lanes["prop"] and (
                lanes["player"] != [_PLAYER_BOX] or len(lanes["prop"]) != 1
                or not bed_templates.supported(lanes["prop"][0])
                or any(items for lane, items in lanes.items() if lane not in ("player", "prop"))))
            or len(lanes["bomb"]) > 9
            or (lanes["indicator"] and (
                lanes["player"] != [_PLAYER_BOX]
                or len(lanes["indicator"]) != 1
                or lanes["indicator"][0] not in _INDICATOR_BOXES
                or any(lanes[lane] for lane in WORLD_LANES
                       if lane not in ("player", "indicator", "projectile"))))
            or (lanes["landing_shadows"] and (
                lanes["player"] != [_PLAYER_BOX]
                or len(lanes["landing_shadows"]) != 1
                or type(lanes["landing_shadows"][0]) is not tuple
                or len(lanes["landing_shadows"][0]) != 4
                or any(type(edge) is not int for edge in lanes["landing_shadows"][0])
                or lanes["landing_shadows"][0] not in _SHADOW_BOXES
                or any(lanes[lane] for lane in WORLD_LANES
                       if lane not in ("player", "landing_shadows", "projectile"))))
            or (lanes["creeps"] and any(
                lanes[lane] for lane in WORLD_LANES if lane not in ("player", "creeps", "projectile")))):
        raise ReplayError(_ENUM, "incomplete or unsupported basic-scene inventory")
    try:
        world_load(lanes)
    except ValueError as exc:
        raise ReplayError(_BOX, "invalid visible world geometry") from exc
    if len(set(lanes["projectile"])) != len(lanes["projectile"]):
        raise ReplayError(_ENUM, "duplicated basic-scene projectile projection")
    if lanes["bomb"]:
        bomb_templates.check_geometry(lanes)
    if "pure_stack" in proof:
        pure_volleys.check_geometry(proof["pure_stack"], lanes)
    components = _creep_components(proof, lanes)
    if lanes["projectile"] and (lanes["indicator"] or lanes["landing_shadows"] or components):
        effect_volleys.check_geometry(lanes, components)
    return lanes, components


def _creep_components(proof, lanes):
    boxes = lanes["creeps"]
    if not boxes:
        if "creeps" in proof:
            raise ReplayError(_ENUM, "unexpected creep proof without visible creeps")
        return []
    components = proof.get("creeps")
    if (type(components) is not list or len(components) != len(boxes)
            or not 1 <= len(components) <= _CREEP_LIMIT):
        raise ReplayError(_ENUM, "incomplete or excessive creep component proof")
    prepared = []
    total_counts = 0
    for component in components:
        if (type(component) is not dict
                or component.keys() != {"kind", "box_px", "box", "mask"}):
            raise ReplayError(_ENUM, "invalid creep component fields")
        kind, box_px, box, mask = (component[key] for key in
                                   ("kind", "box_px", "box", "mask"))
        if type(kind) is not str or kind not in _CREEP_KINDS:
            raise ReplayError(_ENUM, "unsupported creep color kind")
        if (type(box_px) is not tuple or len(box_px) != 4
                or any(type(edge) is not int for edge in box_px)):
            raise ReplayError(_ENUM, "invalid creep pixel box type")
        if (type(box) is not dict
                or box.keys() != {"x_min", "y_min", "x_max", "y_max"}):
            raise ReplayError(_ENUM, "invalid creep normalized box")
        if type(mask) is not dict or mask.keys() != {"width", "height", "counts"}:
            raise ReplayError(_ENUM, "invalid creep mask fields")
        width, height, counts = mask["width"], mask["height"], mask["counts"]
        if (type(width) is not int or type(height) is not int
                or width != _CREEP_WIDTH or height != _CREEP_HEIGHT):
            raise ReplayError(_ENUM, "creep mask must cover the complete 854x480 frame")
        if type(counts) is not list:
            raise ReplayError(_ENUM, "invalid creep mask counts type")
        total_counts += len(counts)
        if len(counts) > _CREEP_COUNTS or total_counts > _CREEP_COUNTS:
            raise ReplayError(_ENUM, "excessive creep mask RLE counts")
        prepared.append((kind, box_px, mask))
    if list(boxes) != [box_px for _, box_px, _ in prepared]:
        raise ReplayError(_ENUM, "creep components disagree with world boxes")
    decoded = {}
    for kind, box_px, mask in prepared:
        try:
            part = decode_creep_mask(mask, box_px)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ReplayError(_BOX, "invalid creep mask RLE or tight box") from exc
        decoded[kind] = decoded[kind] | part if kind in decoded else part
    try:
        recomputed = creep_components(decoded, _CREEP_WIDTH, _CREEP_HEIGHT)
        matched = canonical(recomputed) == canonical(components)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ReplayError(_ENUM, "invalid creep component proof encoding") from exc
    if not matched:
        raise ReplayError(_BOX, "creep components disagree with decoded masks")
    return recomputed


def world_lanes(proof):
    return _validated(proof)[0]


def check_dry_inventory(lanes, slot, *, proof=None):
    """Veto a single-door proof inconsistent with its same-frame detector inventory."""
    if type(slot) is not int or slot not in range(4) or proof is not None and type(proof) is not dict:
        raise ReplayError("AL-ROOM-02", "invalid single-door evidence")
    if proof is not None:
        dry_room.check_address(proof.get("single_door"))
        if proof["single_door"][1] != slot:
            raise ReplayError("AL-ROOM-02", "single door disagrees with measured world")
    lanes = world_lanes({"world": lanes})
    if proof is not None and ("pure_stack" in proof or (
            proof["single_door"] == (7, 1) and lanes["projectile"] and not lanes["bomb"])):
        pure_volleys.check_single_door(proof, lanes)
        return
    if any(items for lane, items in lanes.items()
           if lane not in ("player", "projectile", "bomb", "pedestal_item")):
        raise ReplayError("AL-ROOM-02", "single door disagrees with measured world")
    if proof is not None and "projectile_stack" in proof:
        if {"empty_stack", "empty_props"} & proof.keys():
            raise ReplayError("AL-ROOM-02", "conflicting projectile and empty stacks")
        dry_room.check_projectile_stack(proof["projectile_stack"], proof["single_door"],
                                        proof.get("walls"), lanes)
        return
    if not (lanes["bomb"] or lanes["projectile"] or lanes["pedestal_item"]):
        dry_room.check_empty_player(lanes["player"], slot)
        if proof is not None:
            dry_room.check_empty_stack(proof.get("empty_stack"), proof["single_door"],
                                       proof.get("walls"), proof.get("empty_props"))
        return
    if proof is not None and {"empty_stack", "empty_props"} & proof.keys():
        raise ReplayError("AL-ROOM-02", "unexpected empty-room stack with visible actors")
    if lanes["bomb"]:
        address = bomb_templates.check_geometry(lanes)
        addresses = () if address is None else (address,)
    else:
        addresses = dry_room.actor_addresses(lanes)
    if not any(s == slot and (proof is None or proof["single_door"] == (d, s)) for d, s in addresses):
        raise ReplayError("AL-ROOM-02", "single door disagrees with measured world")


def _creep_value(component):
    mask = component["mask"]
    return {
        "kind": component["kind"],
        "box": asdict(frame_norm_box(component["box_px"], _CREEP_WIDTH, _CREEP_HEIGHT)),
        "mask": {
            "width": mask["width"],
            "height": mask["height"],
            "counts": list(mask["counts"]),
        },
    }


def _creep_leaves(prefix, values):
    leaves = {}
    for index, item in enumerate(values):
        path = f"{prefix}/{index}"
        leaves[f"{path}/kind"] = LeafConclusion("VALUE", _CREEP)
        for edge in item["box"]:
            leaves[f"{path}/box/{edge}"] = LeafConclusion("VALUE", _CREEP)
        leaves[f"{path}/mask/width"] = LeafConclusion("VALUE", _CREEP)
        leaves[f"{path}/mask/height"] = LeafConclusion("VALUE", _CREEP)
        for counts_index in range(len(item["mask"]["counts"])):
            leaves[f"{path}/mask/counts/{counts_index}"] = LeafConclusion("VALUE", _CREEP)
    return leaves


def _creep_task_labels(creeps):
    values = [_creep_value(component) for component in creeps]
    leaves = (_creep_leaves("/combat_effects/creeps", values) if values
              else {"/combat_effects/creeps": LeafConclusion("VALUE", _CREEP)})
    return TaskLabels({"combat_effects": {"creeps": values}}, leaves)


def _indicator_task_labels(boxes):
    if not boxes:
        return _empty_arrays(_INDICATOR)
    values, leaves = [], {}
    for index, box in enumerate(boxes):
        projected = asdict(frame_norm_box(box, 854, 480))
        base = f"/combat_effects/indicators/{index}"
        values.append({"kind": "target", "box": projected,
                       "start": None, "end": None})
        leaves[f"{base}/kind"] = LeafConclusion("VALUE", _INDICATOR_RULE)
        for edge in projected:
            leaves[f"{base}/box/{edge}"] = LeafConclusion("VALUE", _INDICATOR_RULE)
        for endpoint in ("start", "end"):
            leaves[f"{base}/{endpoint}"] = LeafConclusion(
                "NA", _INDICATOR_RULE, "non_line_indicator")
    return TaskLabels({"combat_effects": {"indicators": values}}, leaves)


def _shadow_task_labels(boxes):
    if not boxes:
        return _empty_arrays(_SHADOW)
    values, leaves = [], {}
    for index, box in enumerate(boxes):
        projected = asdict(frame_norm_box(box, 854, 480))
        base = f"/combat_effects/landing_shadows/{index}"
        values.append({"box": projected})
        for edge in projected:
            leaves[f"{base}/box/{edge}"] = LeafConclusion("VALUE", _SHADOW_RULE)
    return TaskLabels({"combat_effects": {"landing_shadows": values}}, leaves)


def _detector(lanes, creeps=()):
    targets, leaves = {}, {}
    for lane in WORLD_LANES:
        path = f"/world/{lane}"
        if lane == "creeps" and creeps:
            values = [_creep_value(component) for component in creeps]
            targets[lane] = values
            leaves.update(_creep_leaves(path, values))
            continue
        targets[lane] = []
        if not lanes[lane]:
            leaves[path] = LeafConclusion("VALUE", _EMPTY)
        for index, box in enumerate(lanes[lane]):
            projected = asdict(frame_norm_box(box, 854, 480))
            targets[lane].append({"box": projected})
            for edge in projected:
                leaves[f"{path}/{index}/box/{edge}"] = LeafConclusion("VALUE", _BOX)
    return TaskLabels({"world": targets}, leaves)


def world_labels(task, proof, evidence=None, replay=None):
    lanes, creeps = _validated(proof)
    if task == _WORLD:
        return _detector(lanes, creeps)
    if task == prop_inputs.EXPERT and lanes["prop"]:
        if evidence is None or replay is None:
            raise ReplayError(_ENUM, "missing same-frame furniture evidence")
        return prop_inputs.measure(evidence.row["frame_uid"], replay, lanes["prop"][0])
    if task == pedestals.TASK and lanes["pedestal_item"]:
        if evidence is None or replay is None:
            raise ReplayError(_ENUM, "missing same-frame display evidence")
        return pedestals.pedestal_labels(evidence.row["frame_uid"], replay, proof.get("displays"),
                                          tuple(lanes["pedestal_item"]))
    if task == "TG-8A-PROJECTILE" and lanes["projectile"]:
        # Coarse geometry cannot settle tear/projectile identity or variant.
        raise ReplayError("AL-FX-01", "projectile appearance alternatives not exhausted")
    if task == "TG-8C-BOMB-AREA-ENV" and lanes["bomb"]:
        raise ReplayError("AL-FX-03", "bomb kind and flashing alternatives not exhausted")
    if task == "TG-8D-CREEP":
        return _creep_task_labels(creeps)
    if task == _INDICATOR:
        return _indicator_task_labels(lanes["indicator"])
    if task == _SHADOW:
        return _shadow_task_labels(lanes["landing_shadows"])
    return _empty_arrays(task)


def _empty_arrays(task):
    root, arrays = _ARRAYS[task]
    values = {name: [] for name in arrays}
    prefix = f"/{root}" if root else ""
    leaves = {f"{prefix}/{name}": LeafConclusion("VALUE", rule) for name, rule in arrays.items()}
    return TaskLabels({root: values} if root else values, leaves)


def indicator_rule(prove):
    """Recheck the full indicator family, then compare each actual local input."""
    def measure(evidence, replay):
        lanes, _ = _validated(prove(evidence, replay))
        for box in lanes["indicator"]:
            target_inputs.compare(evidence, replay, box)
        return _indicator_task_labels(lanes["indicator"])

    def validate(evidence, replay, result):
        expected = measure(evidence, replay)
        if (type(result) is not TaskLabels or expected.leaves != result.leaves
                or canonical(result.labels) != canonical(expected.labels)):
            raise ReplayError(_INDICATOR_RULE, "reticle crop differs from independent measurement")
        return frozenset(expected.leaves)

    return TaskRule(lambda: lambda e, r: measure(e, r), validate)


def world_rules(prove):
    """Bind B and applicable empty schema arrays to a complete visual proof.

    All 21 lanes are required even when querying one empty protocol array.
    Each validator re-derives the proof without consulting the predicted labels.
    No internal instance IDs, phase or requested load enter detector supervision.
    """
    def rule(task):
        def label(evidence, replay):
            return world_labels(task, prove(evidence, replay), evidence, replay)

        def validate(evidence, replay, result):
            expected = label(evidence, replay)
            if (type(result) is not TaskLabels or result.leaves != expected.leaves
                    or canonical(result.labels) != canonical(expected.labels)):
                raise ReplayError(_ENUM, "world labels disagree with independently measured scene")
            return frozenset(expected.leaves)

        return TaskRule(lambda: lambda e, r: label(e, r), validate)

    return {task: rule(task) for task in (_WORLD, *_ARRAYS)}


def _recover_proof(labels: dict):
    world = labels.get("world") if type(labels) is dict else None
    if type(world) is not dict or world.keys() != set(WORLD_LANES):
        raise ValueError("expected all world lanes")
    axes = (("x_min", 854), ("y_min", 480), ("x_max", 854), ("y_max", 480))
    try:
        lanes, creeps = {}, []
        for lane, items in world.items():
            if type(items) is not list:
                raise ValueError("expected each world lane as a list")
            if lane != "creeps":
                lanes[lane] = [
                    tuple(round(item["box"][key] * size) for key, size in axes)
                    for item in items
                ]
                continue
            boxes = []
            for item in items:
                if type(item) is not dict or item.keys() != {"kind", "box", "mask"}:
                    raise ValueError("invalid checked creep item")
                box = item["box"]
                if type(box) is not dict or box.keys() != {key for key, _ in axes}:
                    raise ValueError("invalid checked creep box")
                box_px = tuple(round(box[key] * size) for key, size in axes)
                boxes.append(box_px)
                creeps.append({
                    "kind": item["kind"],
                    "box_px": box_px,
                    "box": asdict(frame_norm_box(box_px, _CREEP_WIDTH, _CREEP_HEIGHT)),
                    "mask": item["mask"],
                })
            lanes["creeps"] = boxes
        proof = {"world": lanes}
        if creeps:
            proof["creeps"] = creeps
        return _validated(proof)
    except (KeyError, TypeError, OverflowError, ValueError) as exc:
        raise ValueError("invalid checked world boxes") from exc


def expected_labels(task: str, labels: dict) -> TaskLabels:
    """Re-derive one checked basic-world task's exact labels and leaves.

    Notes:
        This checks internal consistency with the given ``TG-B-WORLD`` result.
        Only a separate replay can establish that the result fits the frame.

    Args:
        task: B, 8D, 8E, 8F, or an empty 7A/7B family.
        labels: Checked basic-world labels from ``TG-B-WORLD``.

    Returns:
        Expected task labels including every leaf state, rule and reason.

    Raises:
        ValueError: If ``task`` is unsupported or ``labels`` fail proof
            recovery or disagree with the recovered B result.
    """
    if task not in (_WORLD, _INDICATOR, _SHADOW, "TG-8D-CREEP", pedestals.TASK, prop_inputs.EXPERT):
        raise ValueError("unsupported basic-world task")
    lanes, creeps = _recover_proof(labels)
    world = _detector(lanes, creeps)
    try:
        matches = canonical(world.labels) == canonical(labels)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("basic-world labels do not match recovered geometry") from exc
    if not matches:
        raise ValueError("basic-world labels do not match recovered geometry")
    if task == _WORLD:
        return world
    if task == _INDICATOR:
        return _indicator_task_labels(lanes["indicator"])
    if task == _SHADOW:
        return _shadow_task_labels(lanes["landing_shadows"])
    if task == prop_inputs.EXPERT:
        if lanes["prop"]:
            raise ValueError("visible furniture requires independent comparisons")
        return _empty_arrays(task)
    if task == pedestals.TASK:
        if lanes["pedestal_item"]:
            raise ValueError("visible displays require independent comparisons")
        return _empty_arrays(task)
    return _creep_task_labels(creeps)


def detector_boxes(labels: dict) -> dict:
    """Recover the measured 854×480 boxes and checked creep masks from a basic B result."""
    lanes, creeps = _recover_proof(labels)
    expected = _detector(lanes, creeps)
    try:
        matches = canonical(expected.labels) == canonical(labels)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("detector output does not round-trip to the model grid") from exc
    if not matches:
        raise ValueError("detector output does not round-trip to the model grid")
    return lanes


def detector_load(labels: dict) -> dict:
    """Compute the load from complete, round-tripped 854×480 detector geometry."""
    return world_load(detector_boxes(labels))


def isolated_start_player(labels: dict) -> bool:
    """Check the complete detector inventory of the measured door windows."""
    lanes = detector_boxes(labels)
    return lanes["player"] == [_PLAYER_BOX] and not any(v for k, v in lanes.items() if k != "player")
