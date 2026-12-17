"""Snapshot format validation and file loading."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

TOP_LEVEL_REQUIRED = (
    "proto", "mod_version", "schema_target", "session", "export_seq",
    "export_reason", "frame", "isaac_frame", "room_frame", "time_ms",
    "config", "game", "screen", "room", "players", "entities",
)
TOP_LEVEL_NUMBERS = ("export_seq", "frame", "isaac_frame", "room_frame", "time_ms")
GEOMETRY_FIELDS = ("world_x", "world_y", "screen_x", "screen_y", "x", "y", "on_screen")
SCREEN_POSITIVE_FIELDS = (
    "logical_width", "logical_height", "point_scale", "pixel_width", "pixel_height",
)
GAME_NUMBER_FIELDS = ("stage", "stage_type", "room_index")
ROOM_REQUIRED_FIELDS = (
    "shape", "type", "grid_width", "grid_height", "grid_size",
    "top_left", "bottom_right", "center",
)
ROOM_GEOMETRY_FIELDS = ("top_left", "bottom_right", "center")
DOOR_REQUIRED_FIELDS = ("slot", "side", "position", "state", "variant", "locked", "busted")
DOOR_SIDES = ("up", "down", "left", "right")
GRID_ENTITY_REQUIRED_FIELDS = ("grid_index", "type", "variant", "position")
PLAYER_REQUIRED_FIELDS = (
    "health", "resources", "stats_raw", "active_items", "trinkets", "pocket_slots",
)
ACTIVE_SLOT_NAMES = ["primary", "secondary", "pocket", "pocket_single_use"]
PLAYER_NUMBER_SECTIONS = (
    ("health", ("hearts", "max_hearts", "soul_hearts", "black_hearts")),
    ("resources", ("coins", "bombs", "keys")),
    ("stats_raw", ("move_speed", "fire_delay", "damage", "shot_speed", "luck")),
)
ENTITY_REQUIRED_FIELDS = ("type", "variant", "subtype", "kind", "position")
ENTITY_SUBOBJECT_RULES = (
    (("pickup",), "pickup"),
    (("tear",), "tear"),
    (("projectile",), "projectile"),
    (("laser",), "laser"),
    (("knife",), "knife"),
    (("effect",), "effect"),
    (("enemy", "npc"), "npc"),
)


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _validate_geometry(obj: Any, where: str, errors: List[str]) -> None:
    if not isinstance(obj, dict):
        errors.append(f"{where}: expected geometry object")
        return
    for k in GEOMETRY_FIELDS:
        if k not in obj:
            errors.append(f"{where}: missing geometry field {k}")
    for k in ("world_x", "world_y"):
        if obj.get(k) is not None and not _is_number(obj.get(k)):
            errors.append(f"{where}.{k}: expected number or null")


def _validate_top_level(data: Dict[str, Any], errors: List[str]) -> None:
    for key in TOP_LEVEL_REQUIRED:
        if key not in data:
            errors.append(f"missing top-level field: {key}")
    if data.get("proto") != "isaacvision.observer/1":
        errors.append("proto must be isaacvision.observer/1")
    if data.get("schema_target") != "0.6":
        errors.append("schema_target must be 0.6")
    for key in TOP_LEVEL_NUMBERS:
        if not _is_number(data.get(key)):
            errors.append(f"{key} must be a number")
    if "warnings" in data and not isinstance(data.get("warnings"), list):
        errors.append("warnings must be an array")


def _validate_screen(data: Dict[str, Any], errors: List[str]) -> None:
    screen = data.get("screen")
    if not isinstance(screen, dict):
        errors.append("screen must be an object")
        return
    for k in SCREEN_POSITIVE_FIELDS:
        if not _is_number(screen.get(k)) or screen.get(k, 0) <= 0:
            errors.append(f"screen.{k} must be a positive number")
    if screen.get("found_hud") not in (True, False, None):
        errors.append("screen.found_hud must be bool/nil")


def _validate_game(data: Dict[str, Any], errors: List[str]) -> None:
    game = data.get("game")
    if not isinstance(game, dict):
        errors.append("game must be an object")
        return
    for k in GAME_NUMBER_FIELDS:
        if not _is_number(game.get(k)):
            errors.append(f"game.{k} must be a number")


def _validate_door(door: Any, where: str, errors: List[str]) -> None:
    if not isinstance(door, dict):
        errors.append(f"{where} must be an object")
        return
    for k in DOOR_REQUIRED_FIELDS:
        if k not in door:
            errors.append(f"{where} missing {k}")
    _validate_geometry(door.get("position"), f"{where}.position", errors)
    if door.get("side") not in DOOR_SIDES:
        errors.append(f"{where}.side invalid: {door.get('side')!r}")


def _validate_grid_entity(ge: Any, where: str, errors: List[str]) -> None:
    if not isinstance(ge, dict):
        errors.append(f"{where} must be object")
        return
    for k in GRID_ENTITY_REQUIRED_FIELDS:
        if k not in ge:
            errors.append(f"{where} missing {k}")
    _validate_geometry(ge.get("position"), f"{where}.position", errors)


def _validate_room(data: Dict[str, Any], errors: List[str]) -> None:
    room = data.get("room")
    if not isinstance(room, dict):
        errors.append("room must be an object")
        return
    for k in ROOM_REQUIRED_FIELDS:
        if k not in room:
            errors.append(f"room missing {k}")
    for k in ROOM_GEOMETRY_FIELDS:
        _validate_geometry(room.get(k), f"room.{k}", errors)
    doors = room.get("doors")
    if not isinstance(doors, list):
        errors.append("room.doors must be an array")
    else:
        for i, door in enumerate(doors):
            _validate_door(door, f"room.doors[{i}]", errors)
    grid_entities = room.get("grid_entities")
    if not isinstance(grid_entities, list):
        errors.append("room.grid_entities must be an array")
    else:
        for i, ge in enumerate(grid_entities):
            _validate_grid_entity(ge, f"room.grid_entities[{i}]", errors)
    if not isinstance(room.get("descriptor"), (dict, type(None))):
        errors.append("room.descriptor must be object or null")


def _validate_active_items(active_items: Any, where: str, errors: List[str]) -> None:
    if not isinstance(active_items, list) or len(active_items) != 4:
        errors.append(f"{where}.player.active_items must have 4 slots")
        return
    for j, item in enumerate(active_items):
        item_where = f"{where}.active_items[{j}]"
        if not isinstance(item, dict):
            errors.append(f"{item_where} must be object")
            continue
        if item.get("slot_name") != ACTIVE_SLOT_NAMES[j]:
            errors.append(f"{item_where}.slot_name invalid")


def _validate_player_number_sections(pd: Dict[str, Any], where: str, errors: List[str]) -> None:
    for section, fields in PLAYER_NUMBER_SECTIONS:
        values = pd.get(section)
        if not isinstance(values, dict):
            continue
        for k in fields:
            if not _is_number(values.get(k)):
                errors.append(f"{where}.player.{section}.{k} must be a number")


def _validate_player(p: Any, where: str, errors: List[str]) -> None:
    if not isinstance(p, dict):
        errors.append(f"{where} must be an object")
        return
    _validate_geometry(p.get("position"), f"{where}.position", errors)
    if p.get("kind") != "player":
        errors.append(f"{where}.kind must be player")
    pd = p.get("player")
    if not isinstance(pd, dict):
        errors.append(f"{where}.player must be an object")
        return
    for k in PLAYER_REQUIRED_FIELDS:
        if k not in pd:
            errors.append(f"{where}.player missing {k}")
    _validate_active_items(pd.get("active_items"), where, errors)
    _validate_player_number_sections(pd, where, errors)


def _validate_players(data: Dict[str, Any], errors: List[str]) -> None:
    players = data.get("players")
    if not isinstance(players, list) or len(players) < 1:
        errors.append("players must be a non-empty array")
        return
    for i, p in enumerate(players):
        _validate_player(p, f"players[{i}]", errors)


def _validate_entity(ent: Any, where: str, errors: List[str]) -> None:
    if not isinstance(ent, dict):
        errors.append(f"{where} must be an object")
        return
    for k in ENTITY_REQUIRED_FIELDS:
        if k not in ent:
            errors.append(f"{where} missing {k}")
    _validate_geometry(ent.get("position"), f"{where}.position", errors)
    kind = ent.get("kind")
    for kinds, field in ENTITY_SUBOBJECT_RULES:
        if kind in kinds and not isinstance(ent.get(field), dict):
            errors.append(f"{where}.{field} missing")


def _validate_entities(data: Dict[str, Any], errors: List[str]) -> None:
    entities = data.get("entities")
    if not isinstance(entities, list):
        errors.append("entities must be an array")
        return
    for i, ent in enumerate(entities):
        _validate_entity(ent, f"entities[{i}]", errors)


def validate_snapshot(data: Any) -> List[str]:
    """Return a list of validation error strings (empty means valid)."""
    if not isinstance(data, dict):
        return ["snapshot is not a JSON object"]
    errors: List[str] = []
    _validate_top_level(data, errors)
    _validate_screen(data, errors)
    _validate_game(data, errors)
    _validate_room(data, errors)
    _validate_players(data, errors)
    _validate_entities(data, errors)
    return errors


def load_snapshot_files(paths: Iterable[Path]) -> List[Dict[str, Any]]:
    """Load snapshot JSON files from directories/files, sorted by session and seq."""
    files: List[Path] = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            files.extend(sorted(p.glob("observer_*.json")))
        else:
            files.append(p)
    records: List[Dict[str, Any]] = []
    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        data["_path"] = str(f)
        records.append(data)
    records.sort(key=lambda r: (int(r.get("session") or 0), int(r.get("export_seq") or 0)))
    return records
