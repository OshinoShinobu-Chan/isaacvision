"""Enumerate field, task and single-variable obligations from the pinned protocol."""

import re
from collections import Counter
from pathlib import Path

from . import source

_BASE = Path(__file__).resolve().parents[2]
# AL-ROOM-04: verified only in forced loads. Keep in the diagnostic domain.
DEDICATED_ROOM_TYPES = frozenset((25, 26))
# The v1.7.9b room-name table (00a09160) maps 23 to greedexit.
# FUN_00711e60:404–430 selects FUN_00710a20:236 in Greed mode.
TRAINING_ROOM_TYPES = frozenset(range(1, 30)) - DEDICATED_ROOM_TYPES - {23}
_GROUPS = {
    "TG-1-SCREEN": ("screen",),
    "TG-2A-HEALTH": ("hud.health",),
    "TG-2B-ACTIVE": ("hud.active_items",),
    "TG-2C-POCKET": ("hud.pocket",),
    "TG-2D-TRINKET": ("hud.held_items",),
    "TG-2E-RESOURCES": ("hud.resources", "hud.passive_items"),
    "TG-2F-BOSS-BAR": ("hud.boss_health_bar",),
    "TG-3A-PLAYER": ("friendly_units.player_units",),
    "TG-3B-FAMILIAR": ("friendly_units.familiars",),
    "TG-4A-ENEMY": ("enemy_units.normal_enemies",),
    "TG-4B-BOSS": ("enemy_units.bosses",),
    "TG-5-NEUTRAL": ("neutral_units",),
    "TG-6A-ROOM": ("room.floor_box", "room.floor_outline", "room.shape", "room.room_type_id",
                    "room.functional_decorations", "room.water_current_direction"),
    "TG-6B-DOORS-ENTR": ("room.doors", "room.entrances"),
    "TG-7A-OBST-MECH-PROP": ("scene_objects.obstacles", "scene_objects.mechanisms", "scene_objects.props"),
    "TG-7B-PICKUP-CHEST-PEDESTAL": ("scene_objects.pickups", "scene_objects.chests",
                                   "scene_objects.pedestal_items"),
    "TG-7C-INTERACT": ("scene_objects.interactables",),
    "TG-8A-PROJECTILE": ("combat_effects.projectiles",),
    "TG-8B-BEAM": ("combat_effects.beams_and_melee",),
    "TG-8C-BOMB-AREA-ENV": ("combat_effects.bombs", "combat_effects.area_effects",
                            "combat_effects.environmental_effects"),
    "TG-8D-CREEP": ("combat_effects.creeps",),
    "TG-8E-SHADOW": ("combat_effects.landing_shadows",),
    "TG-8F-INDICATOR": ("combat_effects.indicators",),
}


def task_group(field: str) -> str:
    """Resolve exactly one protocol task; array positions do not change the task."""
    path = field.replace("[]", "")
    matches = [task for task, roots in _GROUPS.items()
               if any(path == root or path.startswith(root + ".") for root in roots)]
    if len(matches) != 1:
        raise ValueError(f"unroutable or ambiguous field: {field}")
    return matches[0]


def _expand(schema, node, depth=0):
    if depth > 32:
        raise ValueError("excessive protocol nesting")
    if "$ref" in node:
        key = node["$ref"].split("/")
        if len(key) != 3 or key[:2] != ["#", "definitions"]:
            raise ValueError("unsupported model schema reference")
        yield from _expand(schema, schema["definitions"][key[2]], depth+1)
    yield node
    for branch in ("oneOf", "anyOf", "allOf"):
        for child in node.get(branch, ()):
            yield from _expand(schema, child, depth+1)


def _tokens(schema, path):
    nodes = [schema]
    for key in re.findall(r"[^.\[\]]+|\[\]", path):
        children = []
        for node in nodes:
            for choice in _expand(schema, node):
                prop = choice.get("items") if key == "[]" else choice.get("properties", {}).get(key)
                if prop is not None:
                    children.extend(prop if isinstance(prop, list) else [prop])
        if not children:
            raise ValueError(f"field not found in schema: {path} at {key}")
        nodes = children
    values = {}
    for node in nodes:
        for choice in _expand(schema, node):
            entries = [choice]
            if isinstance(choice.get("items"), dict):
                entries.extend(_expand(schema, choice["items"]))
            for item in entries:
                legal = item.get("enum", ())
                if not legal and "boolean" in (item.get("type") or ()):
                    legal = (False, True)
                for value in legal:
                    if value is not None:
                        values[type(value), value] = value
    return list(values.values())


def field_matrix() -> dict:
    """List candidate domains, without inferring reachability from numeric bounds."""
    schema = source.parse_json_object((_BASE / "schema/model_output.schema.json").read_bytes(), "model schema")
    labels = source.parse_json_object((_BASE / "docs/architecture/label_sources.json").read_bytes(), "label sources")
    if labels["schema_version"] != "2.0" or len(labels["fields"]) != 277:
        raise ValueError("review model protocol before rebuilding the field matrix")
    matrix = {}
    for path, rule in sorted(labels["fields"].items()):
        if rule not in labels["rules"]:
            raise ValueError("missing rule evidence")
        matrix[path] = {"task": task_group(path), "rule": rule, "enum": _tokens(schema, path),
                        "qualification": "pending"}
    if {item["task"] for item in matrix.values()} != set(_GROUPS):
        raise ValueError("protocol task missing from field matrix")
    return matrix


def pending_report() -> dict:
    """Explicitly account for all blocked fields before any production certification."""
    matrix = field_matrix()
    return {"fields": matrix, "pending_by_task": dict(Counter(i["task"] for i in matrix.values())),
            "pending_by_rule": dict(Counter(i["rule"] for i in matrix.values())),
            "training_eligible": False, "gate": "AL-CER-01"}
