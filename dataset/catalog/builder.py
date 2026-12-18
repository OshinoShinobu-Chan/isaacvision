"""Build the authoritative case catalog (cases.json)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .constraints import CONSTRAINTS, HEART_COMBOS
from .paths import (
    CATALOG_CONFIG_PATH,
    CATALOG_CONSTRAINTS_PATH,
    DEFAULT_CACHE_DIR,
    DEFAULT_GAME_DIR,
    DOC_MODEL_OUTPUT_PATH,
    GAME_VERSION,
    SCHEMA_PATH,
    SCHEMA_VERSION,
    TIER_DESCRIPTIONS,
)
from .schema import (
    extract_enum_occurrences,
    get_path,
    load_schema,
    pickup_subtype_enums,
    schema_enum_values,
)
from .sources import GameSources, load_game_sources

def load_catalog_config(path: Path = CATALOG_CONFIG_PATH) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


CONFIG = load_catalog_config()
GROUP_BY_G = {int(k): v for k, v in CONFIG["group_by_g"].items()}
VARIATIONS = CONFIG["variations"]
IDENTITY_PRECONDITIONS = CONFIG["identity_preconditions"]
ROOM_SHAPE_META = CONFIG["room_shape_meta"]
ENEMY_PROTOTYPES = CONFIG["enemy_prototypes"]
BULLET_GEOMETRIES = CONFIG["bullet_geometries"]
INTERACTABLE_TYPES = CONFIG["interactable_types"]


def _source_ref(*names: str) -> str:
    return "local_game_data:" + ",".join(names)


def _make_case(
    case_id: str,
    category: str,
    G: int,
    target_value: Any,
    target: Dict[str, Any],
    display_context: str,
    variations_key: str,
    constraints: Iterable[str],
    preconditions: Iterable[str],
    source: str,
    notes: Optional[str] = None,
) -> Dict[str, Any]:
    case: Dict[str, Any] = {
        "case_id": case_id,
        "category": category,
        "group": GROUP_BY_G[G],
        "G": G,
        "target_value": target_value,
        "target": target,
        "display_context": display_context,
        "preconditions": list(preconditions),
        "variations": list(VARIATIONS[variations_key]),
        "constraints": list(constraints),
        "source": source,
    }
    if notes:
        case["notes"] = notes
    return case


def _identity_cases(sources: GameSources) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []

    for item in sources.collectibles_valid:
        item_id = item["id"]
        cases.append(_make_case(
            f"pedestal_item:{item_id}",
            "identity_pedestal",
            60,
            item_id,
            {
                "field": "pedestal_items[].item_id",
                "item_id": item_id,
                "collectible_enum": item["enum"],
                "item_kind": item["item_kind"],
                "name_key": item["name_key"],
                "gfx": item["gfx"],
            },
            "pedestal_item",
            "pedestal_item",
            ["identity_valid_collectible", "identity_null_placeholder"],
            IDENTITY_PRECONDITIONS["pedestal_item"],
            _source_ref("items.xml", "enums.lua"),
        ))

    for item in sources.active_items_valid:
        item_id = item["id"]
        charge_mode = {"normal": "rooms", "timed": "timed", "special": "special"}.get(
            item.get("charge_type", "normal"), "unknown"
        )
        cases.append(_make_case(
            f"active_item_hud:{item_id}",
            "identity_active_item",
            60,
            item_id,
            {
                "field": "active_items[].item_id",
                "item_id": item_id,
                "collectible_enum": item["enum"],
                "item_kind": "active",
                "name_key": item["name_key"],
                "max_charges": item.get("max_charges"),
                "charge_type_xml": item.get("charge_type"),
                "charge_mode_expected": charge_mode,
                "cooldown": item.get("cooldown"),
            },
            "active_item_hud",
            "active_item_hud",
            [
                "identity_valid_active_item",
                "active_charge_mode_consistency",
                "active_slot_selection_rules",
            ],
            IDENTITY_PRECONDITIONS["active_item_hud"],
            _source_ref("items.xml", "enums.lua"),
        ))

    def add_held_ground(category: str, entries: List[Dict[str, Any]], context: str) -> None:
        for entry in entries:
            detail_id = entry.get("color_id", entry.get("id"))
            target = {
                "field": f"{'held_items' if context == 'held_item' else 'pickups'}[].detail",
                "category": category,
                "detail_id": detail_id,
                "enum": entry["enum"],
                "name_key": entry.get("name_key"),
            }
            if entry.get("pocket_kind"):
                target["pocket_kind"] = entry["pocket_kind"]
            if entry.get("gfx"):
                target["gfx"] = entry["gfx"]
            prefix = "held_item" if context == "held_item" else "ground_pickup"
            constraints = [
                "identity_valid_held_ground",
                "pill_identity_uses_pill_color" if category == "pill" else "identity_null_placeholder",
            ]
            if context == "held_item":
                constraints.append("held_item_slot_rules")
            else:
                constraints.append("pickup_detail_change_scope")
            cases.append(_make_case(
                f"{prefix}:{category}:{detail_id}",
                f"identity_{'held_item' if context == 'held_item' else 'ground_pickup'}",
                60,
                detail_id,
                target,
                context,
                "held_item" if context == "held_item" else "ground_pickup",
                constraints,
                IDENTITY_PRECONDITIONS["held_item" if context == "held_item" else "ground_pickup"],
                _source_ref(
                    *(("enums.lua",) if category == "pill"
                      else ("pocketitems.xml", "enums.lua") if category != "trinket"
                      else ("items.xml", "enums.lua"))
                ),
            ))

    identity_sets = {
        "trinket": sources.trinkets,
        "card": sources.cards,
        "rune": sources.runes,
        "pill": sources.pill_colors,
    }
    for category, entries in identity_sets.items():
        add_held_ground(category, entries, "held_item")
        add_held_ground(category, entries, "ground_pickup")
    return cases


def _schema_state_cases(sources: GameSources, schema: Dict[str, Any]) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []

    for value in schema_enum_values(schema, "properties.game_state"):
        if value == "unknown":
            continue
        cases.append(_make_case(
            f"game_state:{value}",
            "game_state",
            24,
            value,
            {"field": "game_state", "value": value},
            "screen",
            "screen",
            ["game_state_unknown_excluded"],
            ["instance_in_relevant_screen_state"],
            _source_ref("model_output.schema.json", "docs/model_output.md"),
        ))

    subtype_enums = pickup_subtype_enums(schema)
    for category, subtypes in subtype_enums.items():
        for subtype in subtypes:
            cases.append(_make_case(
                f"pickup:{category}:{subtype}",
                "pickup_enum",
                40,
                {"category": category, "subtype": subtype},
                {"field": "pickups[].category/subtype", "category": category, "subtype": subtype},
                "ground_pickup_world",
                "ground_pickup",
                ["pickup_category_subtype_legal", "pickup_detail_change_scope"],
                ["full_unlock_template", "target_visible"],
                _source_ref("model_output.schema.json", "docs/model_output.md"),
            ))

    for chest_type in schema_enum_values(schema, "properties.chests.items.properties.type"):
        if chest_type in (None, "unknown"):
            continue
        cases.append(_make_case(
            f"chest:{chest_type}",
            "chest_type",
            40,
            chest_type,
            {"field": "chests[].type", "chest_type": chest_type},
            "world_entity",
            "world_entity",
            ["chests_closed_only", "identity_null_placeholder"],
            ["full_unlock_template", "spawn_unopened_chest"],
            _source_ref("model_output.schema.json", "docs/model_output.md"),
        ))

    for obstacle_type in schema_enum_values(schema, "properties.obstacles.items.properties.type"):
        if obstacle_type in (None, "unknown"):
            continue
        cases.append(_make_case(
            f"obstacle:{obstacle_type}",
            "obstacle_type",
            40,
            obstacle_type,
            {"field": "obstacles[].type", "obstacle_type": obstacle_type},
            "world_entity",
            "world_entity",
            ["obstacle_unknown_excluded", "identity_null_placeholder"],
            ["spawn_obstacle_context"],
            _source_ref("model_output.schema.json", "docs/model_output.md"),
        ))

    entrance_shapes = CONFIG["entrance_shapes"]
    schema_entrance_types = {
        v for v in schema_enum_values(
            schema, "properties.room.properties.entrances.items.properties.type"
        ) if v not in (None, "unknown")
    }
    schema_entrance_shape_values = {
        v for v in schema_enum_values(
            schema, "properties.room.properties.entrances.items.properties.shape"
        ) if v not in (None, "unknown")
    }
    config_entrance_types = {e["type"] for e in entrance_shapes}
    config_entrance_shapes = {e["shape"] for e in entrance_shapes}
    if config_entrance_types != schema_entrance_types:
        raise ValueError(
            f"入口 type 枚举与配置不一致: schema={sorted(schema_entrance_types)} "
            f"config={sorted(config_entrance_types)}"
        )
    if config_entrance_shapes != schema_entrance_shape_values:
        raise ValueError(
            f"入口 shape 枚举与配置不一致: schema={sorted(schema_entrance_shape_values)} "
            f"config={sorted(config_entrance_shapes)}"
        )
    for entry in entrance_shapes:
        case_id = entry["case_id"]
        entrance_type = entry["type"]
        shape = entry["shape"]
        cases.append(_make_case(
            case_id,
            "entrance_type",
            int(entry.get("G", 40)),
            {"type": entrance_type, "shape": shape},
            {
                "field": "room.entrances[].type/shape",
                "type": entrance_type,
                "shape": shape,
                "engine_mapping": entry["engine_mapping"],
                "gameplay_trigger": entry["gameplay_trigger"],
                "scene_context": entry["scene_context"],
                "next_floor_entrance": shape != "corpse_big",
            },
            "world_entity",
            "world_entity",
            entry["constraints"],
            entry["preconditions"],
            _source_ref(*entry["source_refs"]),
            notes=entry.get("notes"),
        ))

    interactable_types = INTERACTABLE_TYPES
    schema_interactable_types = {
        v for v in schema_enum_values(
            schema, "properties.interactables.items.properties.type"
        ) if v not in (None, "unknown")
    }
    config_interactable_types = {entry["type"] for entry in interactable_types}
    if config_interactable_types != schema_interactable_types:
        raise ValueError(
            f"可交互实体 type 枚举与配置不一致: schema={sorted(schema_interactable_types)} "
            f"config={sorted(config_interactable_types)}"
        )
    local_slot_variants = {
        variant for (entity_id, variant) in sources.entities if entity_id == 6
    }
    config_slot_variants = {int(entry["variant"]) for entry in interactable_types}
    if local_slot_variants != config_slot_variants:
        raise ValueError(
            f"entities2.xml EntityType=6 变体与配置不一致: local={sorted(local_slot_variants)} "
            f"config={sorted(config_slot_variants)}"
        )
    for entry in interactable_types:
        entity_attrs = sources.entities.get((6, int(entry["variant"])))
        if entity_attrs is None:
            raise ValueError(
                f"entities2.xml 缺少可交互实体 id=6 variant={entry['variant']}"
            )
        if entity_attrs.get("name") != entry.get("xml_name"):
            raise ValueError(
                f"entities2.xml 可交互实体名称不一致 id=6 variant={entry['variant']}: "
                f"xml={entity_attrs.get('name')!r} config={entry.get('xml_name')!r}"
            )
        if entity_attrs.get("anm2path") != entry.get("anm2path"):
            raise ValueError(
                f"entities2.xml 可交互实体动画不一致 id=6 variant={entry['variant']}: "
                f"xml={entity_attrs.get('anm2path')!r} config={entry.get('anm2path')!r}"
            )
        case_id = entry["case_id"]
        interactable_type = entry["type"]
        cases.append(_make_case(
            case_id,
            "interactable_type",
            int(entry.get("G", 40)),
            interactable_type,
            {
                "field": "interactables[].type",
                "type": interactable_type,
                "name_zh": entry.get("name_zh"),
                "entity_type": 6,
                "entity_type_enum": entry.get("entity_type_enum", "ENTITY_SLOT"),
                "variant": int(entry["variant"]),
                "xml_name": entry.get("xml_name"),
                "anm2path": entry.get("anm2path"),
                "mechanics": entry.get("mechanics"),
                "scene_context": entry.get("scene_context"),
                "output_fields": ["type", "x", "y"],
                "direct_output": True,
                "wiki_pages": entry.get("wiki_pages", []),
            },
            "world_entity",
            "world_entity",
            entry["constraints"],
            entry["preconditions"],
            _source_ref(*entry["source_refs"]),
            notes=entry.get("notes"),
        ))

    door_types = schema_enum_values(
        schema, "properties.room.properties.doors.items.properties.type"
    )
    for door_type in door_types:
        if door_type in (None, "unknown"):
            continue
        cases.append(_make_case(
            f"door_type:{door_type}",
            "door_type",
            40,
            door_type,
            {"field": "room.doors[].type", "door_type": door_type},
            "world_entity",
            "world_entity",
            ["door_hidden_visibility_rule", "identity_null_placeholder"],
            ["spawn_door_with_type"],
            _source_ref("model_output.schema.json", "docs/model_output.md"),
        ))

    for state in schema_enum_values(
        schema, "properties.room.properties.doors.items.properties.state"
    ):
        if state == "unknown":
            continue
        cases.append(_make_case(
            f"door_state:{state}",
            "door_state",
            40,
            state,
            {"field": "room.doors[].state", "state": state},
            "world_entity",
            "world_entity",
            ["door_hidden_visibility_rule"],
            ["spawn_door_with_state"],
            _source_ref("model_output.schema.json", "docs/model_output.md"),
        ))

    for side in schema_enum_values(
        schema, "properties.room.properties.doors.items.properties.side"
    ):
        cases.append(_make_case(
            f"door_side:{side}",
            "door_side",
            24,
            side,
            {"field": "room.doors[].side", "side": side},
            "world_entity",
            "world_entity",
            ["room_shape_door_config_rule"],
            ["room_has_door_on_side"],
            _source_ref("model_output.schema.json", "docs/model_output.md"),
        ))

    for heart_type, fill in HEART_COMBOS:
        cases.append(_make_case(
            f"health_heart:{heart_type}:{fill}",
            "health_heart",
            40,
            {"type": heart_type, "fill": fill},
            {"field": "health.hearts[]", "type": heart_type, "fill": fill},
            "hud",
            "screen",
            ["heart_type_fill_matrix", "health_visible_consistent"],
            ["full_unlock_template", "spawn_heart_hud_state"],
            _source_ref("model_output.schema.json", "docs/model_output.md"),
        ))

    for item in CONFIG["health_states"]:
        state_name = item["name"]
        cases.append(_make_case(
            f"health_state:{state_name}",
            "health_state",
            40,
            state_name,
            {"field": "health", **item["target"]},
            "hud",
            "screen",
            item["constraints"],
            ["full_unlock_template", "spawn_heart_hud_state"],
            _source_ref("model_output.schema.json", "docs/model_output.md"),
        ))

    for item in CONFIG["active_slot_cases"]:
        case_name = item["case_name"]
        slot = item["slot"]
        selected = item["selected"]
        desc = item["description"]
        cases.append(_make_case(
            f"active_item_slot:{case_name}",
            "active_item_slot",
            40,
            slot,
            {
                "field": "active_items[].slot/selected",
                "slot": slot,
                "selected": selected,
                "description": desc,
            },
            "hud",
            "screen",
            ["active_slot_selection_rules", "active_charge_mode_consistency"],
            ["full_unlock_template", "spawn_active_item_slot_state"],
            _source_ref("model_output.schema.json", "docs/model_output.md", "enums.lua"),
            notes=desc,
        ))

    for charge_mode in schema_enum_values(
        schema, "properties.active_items.items.properties.charge_mode"
    ):
        if charge_mode == "unknown":
            continue
        cases.append(_make_case(
            f"active_item_charge_mode:{charge_mode}",
            "active_item_charge_mode",
            40,
            charge_mode,
            {"field": "active_items[].charge_mode", "charge_mode": charge_mode},
            "hud",
            "screen",
            ["active_charge_mode_consistency"],
            ["spawn_active_item_charge_state"],
            _source_ref("model_output.schema.json", "docs/model_output.md"),
        ))

    for category in schema_enum_values(
        schema, "properties.held_items.items.properties.category"
    ):
        cases.append(_make_case(
            f"held_item_state:multi_slot:{category}",
            "held_item_state",
            40,
            {"category": category, "slot_rule": "contiguous_from_0"},
            {"field": "held_items[].slot", "category": category, "multi_slot": True},
            "held_item",
            "held_item",
            ["held_item_slot_rules", "identity_valid_held_ground"],
            ["full_unlock_template", "multi_slot_held_item_context"],
            _source_ref("model_output.schema.json", "docs/model_output.md"),
        ))

    for item in CONFIG["hud_states"]:
        state_name = item["name"]
        desc = item["description"]
        cases.append(_make_case(
            f"hud_state:{state_name}",
            "hud_state",
            40,
            state_name,
            {"field": item["field"], "expected": item["expected"], "description": desc},
            "hud",
            "screen",
            item["constraints"],
            ["full_unlock_template", "spawn_hud_state"],
            _source_ref("model_output.schema.json", "docs/model_output.md"),
            notes=desc,
        ))

    for pierce in schema_enum_values(
        schema, "properties.bullets.items.properties.pierce"
    ):
        if pierce == "unknown":
            continue
        cases.append(_make_case(
            f"bullet_pierce:{pierce}",
            "bullet_pierce",
            24,
            pierce,
            {"field": "bullets[].pierce", "pierce": pierce},
            "world_entity",
            "world_entity",
            ["bullet_pierce_semantics", "bullet_bbox_order"],
            ["spawn_player_tear_with_flags"],
            _source_ref("model_output.schema.json", "docs/model_output.md"),
        ))

    for item in BULLET_GEOMETRIES:
        geometry_name = item["name"]
        entity_enum = item["entity_enum"]
        desc = item["description"]
        entity_value = sources.enums.get("EntityType", {}).get(entity_enum)
        cases.append(_make_case(
            f"bullet_geometry:{geometry_name}",
            "bullet_geometry",
            40,
            geometry_name,
            {
                "field": "bullets[]",
                "geometry": geometry_name,
                "engine_entity_enum": entity_enum,
                "engine_entity_value": entity_value,
                "description": desc,
            },
            "world_entity",
            "world_entity",
            ["bullet_pierce_semantics", "bullet_bbox_order"],
            ["spawn_bullet_geometry_context"],
            _source_ref("model_output.schema.json", "docs/model_output.md", "enums.lua"),
            notes=desc,
        ))

    familiar_defaults = CONFIG["familiar_case_defaults"]
    familiar_enum = familiar_defaults["entity_type_enum"]
    familiar_entity_value = sources.enums.get("EntityType", {}).get(familiar_enum)
    if familiar_entity_value != 3:
        raise ValueError(f"EntityType 枚举不一致: {familiar_enum} {familiar_entity_value} != 3")
    for row in sources.familiar_entities:
        variant = row["variant"]
        subtype = row["subtype"]
        cases.append(_make_case(
            f"familiar_type:{variant}:{subtype}",
            familiar_defaults["category"],
            familiar_defaults["G"],
            {"variant": variant, "subtype": subtype},
            {
                "field": "familiars[]",
                "output_fields": ["x", "y"],
                "entity_type_enum": familiar_enum,
                "entity_type_value": familiar_entity_value,
                "variant": variant,
                "subtype": subtype,
                "familiar_enum": row["enum"],
                "xml_name": row["name"],
                "anm2path": row["anm2path"],
                "collision_radius": row["collision_radius"],
                "base_hp": row["base_hp"],
                "tags": row["tags"],
                "model_distinguishes_type": False,
                "description": familiar_defaults["description"],
            },
            familiar_defaults["display_context"],
            familiar_defaults["variations"],
            familiar_defaults["constraints"],
            familiar_defaults["preconditions"],
            _source_ref("entities2.xml", "enums.lua"),
            notes=familiar_defaults["description"],
        ))

    for item in CONFIG["enemy_states"]:
        state_name = item["name"]
        desc = item["description"]
        cases.append(_make_case(
            f"enemy_state:{state_name}",
            "enemy_state",
            40,
            state_name,
            {"field": "enemies[].charmed", "charmed": item["charmed"], "description": desc},
            "world_entity",
            "world_entity",
            item["constraints"],
            item["preconditions"],
            _source_ref("model_output.schema.json", "docs/model_output.md", "enums.lua"),
            notes=desc,
        ))

    for item in ENEMY_PROTOTYPES:
        prototype_name = item["name"]
        entity_id = item["entity_id"]
        variant = item["variant"]
        desc = item["description"]
        entity_attrs = sources.entities.get((entity_id, variant))
        if entity_attrs is None:
            raise ValueError(f"entities2.xml 缺少敌人原型示例 id={entity_id} variant={variant}")
        cases.append(_make_case(
            f"enemy_prototype:{prototype_name}",
            "enemy_prototype",
            40,
            prototype_name,
            {
                "field": "enemies[]",
                "prototype": prototype_name,
                "example_entity_id": entity_id,
                "example_variant": variant,
                "example_name_key": entity_attrs.get("name"),
                "example_collision_radius": int(entity_attrs.get("collisionRadius", "0")),
                "example_base_hp": int(entity_attrs.get("baseHP", "0")),
                "example_is_boss": entity_attrs.get("boss") == "1",
                "example_can_be_champion": entity_attrs.get("champion") == "1",
                "example_tags": entity_attrs.get("tags"),
                "description": desc,
            },
            "world_entity",
            "world_entity",
            ["enemy_hitbox_rect_rule", "enemy_charmed_flag_rule"],
            ["spawn_enemy_prototype"],
            _source_ref("entities2.xml"),
            notes=desc,
        ))

    for shape in schema_enum_values(schema, "properties.room.properties.shape"):
        meta = ROOM_SHAPE_META[shape]
        engine_shape = meta["engine_enum"]
        engine_value = meta["engine_value"]
        dims = meta["dimensions"]
        if engine_shape is not None:
            actual = sources.enums.get("RoomShape", {}).get(engine_shape)
            if actual != engine_value:
                raise ValueError(f"RoomShape 枚举不一致: {engine_shape} {actual} != {engine_value}")
        constraints = ["room_shape_door_config_rule"]
        preconds = ["enter_room_with_shape", "cover_valid_door_side_configurations"]
        if shape == "closet_tiny":
            constraints.append("closet_tiny_special_layout")
            preconds.append("special_home_or_death_certificate_layout")
        cases.append(_make_case(
            f"room_shape:{shape}",
            "room_shape",
            24,
            shape,
            {
                "field": "room.shape",
                "shape": shape,
                "engine_room_shape_enum": engine_shape,
                "engine_room_shape_value": engine_value,
                "grid_dimensions": dims,
            },
            "room",
            "room",
            constraints,
            preconds,
            _source_ref("model_output.schema.json", "docs/model_output.md", "enums.lua"),
        ))

    return cases


def _schema_exclusions(schema: Dict[str, Any]) -> List[Dict[str, Any]]:
    exclusions: List[Dict[str, Any]] = []
    change_states = set(schema_enum_values(schema, "definitions.changeState"))
    for path, values in extract_enum_occurrences(schema):
        value_set = set(values)
        if value_set <= (change_states | {None}):
            for value in values:
                if value is None:
                    reason = "条件性 null 占位，不是独立真值目标值 case。"
                else:
                    reason = "时序身份变化状态，由步骤6变化对配置覆盖，不枚举为单帧静态 case。"
                exclusions.append({
                    "scope": path,
                    "value": value,
                    "reason": reason,
                    "source": "schema/model_output.schema.json",
                })
            continue
        if "unknown" in value_set:
            exclusions.append({
                "scope": path,
                "value": "unknown",
                "reason": "unknown 为模型无法判断时的兜底枚举，不作为真值 case（过滤歧义样本或作为困难评估样本）。",
                "source": "schema/model_output.schema.json",
            })
        if None in value_set:
            exclusions.append({
                "scope": path,
                "value": None,
                "reason": "身份值字段主模型输出 null 的占位由专门识别/缓存回填，不是独立目标值 case。",
                "source": "schema/model_output.schema.json",
            })
    exclusions.append({
        "scope": "definitions.pickup.properties.category",
        "value": "other",
        "reason": "other 为拾取物兜底类别，无固定离散目标值，不作为真值 case。",
        "source": "schema/model_output.schema.json",
    })
    return exclusions


def _local_data_exclusions(sources: GameSources) -> List[Dict[str, Any]]:
    exclusions: List[Dict[str, Any]] = []
    for item in sources.collectibles_hidden:
        exclusions.append({
            "scope": "local_game_data:collectibles",
            "value": item["id"],
            "reason": (
                "items.xml 中 hidden=\"true\" 的隐藏/占位收藏品定义，且不在有效解锁收藏品位中；"
                "不作为收藏品/主动道具身份 case。"
            ),
            "source": "resources-dlc3/items.xml",
            "details": {"enum": item["enum"], "name_key": item["name_key"], "item_kind": item["item_kind"]},
        })
    trinket_enum = sources.enums.get("TrinketType", {})
    for name, value in trinket_enum.items():
        if name.startswith("NUM_"):
            continue
        if value == 47 and not any(t["id"] == 47 for t in sources.trinkets):
            exclusions.append({
                "scope": "local_game_data:trinkets",
                "value": 47,
                "reason": "TrinketType 枚举中的废弃占位（TRINKET_POLAROID_OBSOLETE），v1.7.9b items.xml 无对应饰品定义。",
                "source": "resources/scripts/enums.lua;resources-dlc3/items.xml",
                "details": {"enum": name},
            })
    exclusions.append({
        "scope": "local_game_data:pill_effects",
        "value": "*",
        "count": len(sources.pill_effects),
        "reason": (
            "PillEffect 是药丸效果 ID，不是单帧画面外观身份；地面/HUD 药丸身份 case 使用 PillColor 1~14。"
            "已鉴定效果映射在标签阶段处理。"
        ),
        "source": "resources-dlc3/pocketitems.xml;resources/scripts/enums.lua",
    })
    return exclusions


def _pending_items() -> List[Dict[str, Any]]:
    return [dict(item) for item in CONFIG["pending_items"]]


def _counts(cases: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_category: Dict[str, int] = {}
    by_group: Dict[str, int] = {}
    by_G: Dict[str, int] = {}
    for c in cases:
        by_category[c["category"]] = by_category.get(c["category"], 0) + 1
        by_group[c["group"]] = by_group.get(c["group"], 0) + 1
        key = str(c["G"])
        by_G[key] = by_G.get(key, 0) + 1
    return {
        "total": len(cases),
        "by_category": dict(sorted(by_category.items())),
        "by_group": dict(sorted(by_group.items())),
        "by_G": dict(sorted(by_G.items())),
    }


def build_catalog(
    game_dir: Path = DEFAULT_GAME_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    schema_path: Path = SCHEMA_PATH,
) -> Dict[str, Any]:
    """Build cases.json content deterministically from local game data."""
    schema_path = Path(schema_path)
    schema = load_schema(schema_path)
    sources = load_game_sources(game_dir, cache_dir)
    sources.assert_expected_counts()

    cases = _identity_cases(sources)
    cases.extend(_schema_state_cases(sources, schema))
    cases.sort(key=lambda c: c["case_id"])
    if len({c["case_id"] for c in cases}) != len(cases):
        raise ValueError("case_id 不唯一")

    exclusions = _schema_exclusions(schema) + _local_data_exclusions(sources)
    exclusions.sort(key=lambda e: (e["scope"], repr(e["value"])))
    for i, exc in enumerate(exclusions, 1):
        exc["exclusion_id"] = f"exclusion_{i:04d}"

    counts = _counts(cases)
    schema_file = Path(schema_path)
    doc_file = Path(DOC_MODEL_OUTPUT_PATH) if Path(DOC_MODEL_OUTPUT_PATH).exists() else None
    source_manifest = dict(sources.sources)
    source_manifest["schema/model_output.schema.json"] = {
        "path": str(schema_file.relative_to(Path.cwd())) if schema_file.is_relative_to(Path.cwd()) else str(schema_file),
        "sha256": hashlib.sha256(schema_file.read_bytes()).hexdigest(),
    }
    config_file = Path(CATALOG_CONFIG_PATH)
    source_manifest["dataset/catalog/catalog_config.json"] = {
        "path": str(config_file.relative_to(Path.cwd())) if config_file.is_relative_to(Path.cwd()) else str(config_file),
        "sha256": hashlib.sha256(config_file.read_bytes()).hexdigest(),
    }
    constraints_file = Path(CATALOG_CONSTRAINTS_PATH)
    source_manifest["dataset/catalog/constraints.json"] = {
        "path": str(constraints_file.relative_to(Path.cwd())) if constraints_file.is_relative_to(Path.cwd()) else str(constraints_file),
        "sha256": hashlib.sha256(constraints_file.read_bytes()).hexdigest(),
    }
    if doc_file and doc_file.exists():
        source_manifest["docs/model_output.md"] = {
            "path": str(doc_file.relative_to(Path.cwd())) if doc_file.is_relative_to(Path.cwd()) else str(doc_file),
            "sha256": hashlib.sha256(doc_file.read_bytes()).hexdigest(),
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "game_version": GAME_VERSION,
        "protocol_version": "isaacvision.catalog/1",
        "tier_descriptions": {str(k): v for k, v in TIER_DESCRIPTIONS.items()},
        "source_data_counts": sources.counts(),
        "source_manifest": source_manifest,
        "counts": counts,
        "constraints": CONSTRAINTS,
        "cases": cases,
        "exclusions": exclusions,
        "pending": _pending_items(),
    }
