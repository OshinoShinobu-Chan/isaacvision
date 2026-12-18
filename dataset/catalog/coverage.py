"""Coverage auditing and validation for the catalog."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from .builder import GROUP_BY_G
from .constraints import HEART_COMBOS
from .paths import DOC_MODEL_OUTPUT_PATH, EXPECTED_SOURCE_COUNTS, SCHEMA_PATH
from .schema import extract_enum_occurrences, load_schema, pickup_subtype_enums


def _key(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _case_value_map(cases: Iterable[Dict[str, Any]], value_fn) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = defaultdict(list)
    for case in cases:
        value = value_fn(case)
        if isinstance(value, list):
            for v in value:
                out[_key(v)].append(case["case_id"])
        else:
            out[_key(value)].append(case["case_id"])
    return out


def _cases_for_path(
    path: str, cases: List[Dict[str, Any]], schema: Dict[str, Any]
) -> Dict[str, List[str]]:
    by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for case in cases:
        by_cat[case["category"]].append(case)

    if path in (
        "definitions.changeState",
        "definitions.pickup.properties.detail_change",
        "definitions.pickup.allOf[6].then.properties.detail_change",
    ):
        return {}
    if path == "properties.game_state":
        return _case_value_map(by_cat["game_state"], lambda c: c["target_value"])
    if path == "definitions.heartSlot.properties.type":
        return _case_value_map(by_cat["health_heart"], lambda c: c["target_value"]["type"])
    if path == "definitions.heartSlot.properties.fill":
        return _case_value_map(by_cat["health_heart"], lambda c: c["target_value"]["fill"])
    if path == "definitions.heartSlot.allOf[1].then.properties.fill":
        return _case_value_map(
            [c for c in by_cat["health_heart"] if c["target_value"]["type"] == "soul"],
            lambda c: c["target_value"]["fill"],
        )
    if path == "definitions.heartSlot.allOf[2].then.properties.fill":
        return _case_value_map(
            [c for c in by_cat["health_heart"] if c["target_value"]["type"] == "black"],
            lambda c: c["target_value"]["fill"],
        )
    if path == "definitions.pickup.properties.category":
        m = _case_value_map(by_cat["pickup_enum"], lambda c: c["target_value"]["category"])
        g = _case_value_map(by_cat["identity_ground_pickup"], lambda c: c["target"]["category"])
        for k, v in g.items():
            m.setdefault(k, []).extend(v)
        return m
    if path == "definitions.pickup.allOf[6].if.properties.category":
        return _case_value_map(
            by_cat["identity_ground_pickup"], lambda c: c["target"]["category"]
        )
    subtype_enums = pickup_subtype_enums(schema)
    for cat in subtype_enums:
        # Find this category's subtype enum occurrence path by matching schema.
        for i, entry in enumerate(schema["definitions"]["pickup"]["allOf"]):
            entry_cat = entry.get("if", {}).get("properties", {}).get("category", {}).get("const")
            if entry_cat == cat and entry.get("then", {}).get("properties", {}).get("subtype", {}).get("enum"):
                candidate = f"definitions.pickup.allOf[{i}].then.properties.subtype"
                if path == candidate:
                    return _case_value_map(
                        [c for c in by_cat["pickup_enum"] if c["target_value"]["category"] == cat],
                        lambda c: c["target_value"]["subtype"],
                    )
    if path == "properties.active_items.items.properties.slot":
        return _case_value_map(by_cat["active_item_slot"], lambda c: c["target_value"])
    if path == "properties.active_items.items.properties.charge_mode":
        return _case_value_map(by_cat["active_item_charge_mode"], lambda c: c["target_value"])
    if path == "properties.bullets.items.properties.pierce":
        return _case_value_map(by_cat["bullet_pierce"], lambda c: c["target_value"])
    if path == "properties.obstacles.items.properties.type":
        return _case_value_map(by_cat["obstacle_type"], lambda c: c["target_value"])
    if path == "properties.interactables.items.properties.type":
        return _case_value_map(by_cat["interactable_type"], lambda c: c["target_value"])
    if path == "properties.held_items.items.properties.category":
        return _case_value_map(by_cat["identity_held_item"], lambda c: c["target"]["category"])
    if path == "properties.chests.items.properties.type":
        return _case_value_map(by_cat["chest_type"], lambda c: c["target_value"])
    if path == "properties.room.properties.shape":
        return _case_value_map(by_cat["room_shape"], lambda c: c["target_value"])
    if path == "properties.room.properties.doors.items.properties.side":
        return _case_value_map(by_cat["door_side"], lambda c: c["target_value"])
    if path == "properties.room.properties.doors.items.properties.type":
        return _case_value_map(by_cat["door_type"], lambda c: c["target_value"])
    if path == "properties.room.properties.doors.items.properties.state":
        return _case_value_map(by_cat["door_state"], lambda c: c["target_value"])
    if path == "properties.room.properties.entrances.items.properties.type":
        return _case_value_map(by_cat["entrance_type"], lambda c: c["target"]["type"])
    if path == "properties.room.properties.entrances.items.properties.shape":
        return _case_value_map(by_cat["entrance_type"], lambda c: c["target"]["shape"])
    raise KeyError(f"未处理的 schema enum 路径: {path}")


def audit_schema_coverage(
    catalog: Dict[str, Any], schema: Dict[str, Any]
) -> Dict[str, Any]:
    cases = catalog.get("cases", [])
    exclusions = catalog.get("exclusions", [])
    excl_map: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for exc in exclusions:
        excl_map[(exc["scope"], _key(exc.get("value")))].append(exc["exclusion_id"])
    coverage: Dict[str, List[Dict[str, Any]]] = {}
    errors: List[str] = []
    total = 0
    covered_count = 0
    for path, values in extract_enum_occurrences(schema):
        case_map = _cases_for_path(path, cases, schema)
        entries = []
        for value in values:
            total += 1
            case_ids = case_map.get(_key(value), [])
            exclusion_ids = excl_map.get((path, _key(value)), [])
            if case_ids and exclusion_ids:
                errors.append(f"schema enum 同时被 case 和 exclusion 覆盖: {path}={value!r}")
            status = "covered_by_case" if case_ids else "excluded" if exclusion_ids else "missing"
            if status != "missing":
                covered_count += 1
            else:
                errors.append(f"schema enum 未被覆盖: {path}={value!r}")
            entries.append({
                "value": value,
                "status": status,
                "case_ids": case_ids,
                "exclusion_ids": exclusion_ids,
            })
        coverage[path] = entries
    # Ensure exclusions scoped to schema paths are actually used (catches typos).
    known_paths = {path for path, _ in extract_enum_occurrences(schema)}
    known_pairs = {
        (path, _key(value))
        for path, values in extract_enum_occurrences(schema)
        for value in values
    }
    for exc in exclusions:
        scope = exc.get("scope", "")
        if scope in known_paths:
            if (scope, _key(exc.get("value"))) not in known_pairs:
                errors.append(
                    f"exclusion 指向不存在的 schema enum 值: {scope}={exc.get('value')!r}"
                )
        elif scope.startswith("schema:"):
            errors.append(f"未知 schema exclusion scope: {scope}")
    return {
        "total_enum_values": total,
        "covered_enum_values": covered_count,
        "missing_count": total - covered_count,
        "enum_coverage": coverage,
        "errors": errors,
    }


def audit_docs_cross_check(schema: Dict[str, Any], doc_path: Path = DOC_MODEL_OUTPUT_PATH) -> Dict[str, Any]:
    text = Path(doc_path).read_text(encoding="utf-8")
    missing = []
    total = 0
    for path, values in extract_enum_occurrences(schema):
        for value in values:
            if value is None:
                continue
            total += 1
            if str(value) not in text:
                missing.append({"path": path, "value": value})
    return {
        "doc_path": str(doc_path),
        "checked_values": total,
        "missing_values": missing,
        "passed": not missing,
    }


def validate_catalog_structure(catalog: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    required_top = [
        "schema_version", "game_version", "protocol_version", "tier_descriptions",
        "source_data_counts", "source_manifest", "counts", "constraints",
        "cases", "exclusions", "pending",
    ]
    for key in required_top:
        if key not in catalog:
            errors.append(f"missing top-level field: {key}")
    if catalog.get("schema_version") != "0.9":
        errors.append("schema_version must be 0.9")
    if catalog.get("game_version") != "1.7.9b":
        errors.append("game_version must be 1.7.9b")
    constraints = catalog.get("constraints")
    if not isinstance(constraints, dict):
        errors.append("constraints must be an object")
        constraints = {}
    required_case = [
        "case_id", "category", "group", "G", "target_value", "target",
        "display_context", "preconditions", "variations", "constraints", "source",
    ]
    cases = catalog.get("cases")
    if not isinstance(cases, list) or not cases:
        errors.append("cases must be a non-empty array")
        cases = []
    seen_ids = set()
    by_cat: Dict[str, int] = {}
    by_group: Dict[str, int] = {}
    by_G: Dict[str, int] = {}
    for i, case in enumerate(cases):
        where = f"cases[{i}]"
        if not isinstance(case, dict):
            errors.append(f"{where} must be object")
            continue
        for key in required_case:
            if key not in case:
                errors.append(f"{where} missing {key}")
        cid = case.get("case_id")
        if not isinstance(cid, str) or not cid:
            errors.append(f"{where}.case_id invalid")
        elif cid in seen_ids:
            errors.append(f"duplicate case_id: {cid}")
        else:
            seen_ids.add(cid)
        G = case.get("G")
        if G not in GROUP_BY_G:
            errors.append(f"{where}.G invalid: {G}")
        elif case.get("group") != GROUP_BY_G[G]:
            errors.append(f"{where}.group does not match G={G}")
        if not isinstance(case.get("category"), str) or not case.get("category"):
            errors.append(f"{where}.category invalid")
        for list_key in ("preconditions", "variations", "constraints"):
            if not isinstance(case.get(list_key), list) or not case.get(list_key):
                errors.append(f"{where}.{list_key} must be non-empty array")
        for constraint_id in case.get("constraints") or []:
            if constraint_id not in constraints:
                errors.append(f"{where} references unknown constraint: {constraint_id}")
        if not isinstance(case.get("target"), dict):
            errors.append(f"{where}.target must be object")
        by_cat[case.get("category", "?")] = by_cat.get(case.get("category", "?"), 0) + 1
        by_group[case.get("group", "?")] = by_group.get(case.get("group", "?"), 0) + 1
        by_G[str(G)] = by_G.get(str(G), 0) + 1
    counts = catalog.get("counts") or {}
    if counts.get("total") != len(cases):
        errors.append(f"counts.total {counts.get('total')} != {len(cases)}")
    for key, actual in (("by_category", by_cat), ("by_group", by_group), ("by_G", by_G)):
        if counts.get(key) != actual:
            errors.append(f"counts.{key} mismatch")

    exclusions = catalog.get("exclusions")
    if not isinstance(exclusions, list):
        errors.append("exclusions must be an array")
        exclusions = []
    excl_ids = set()
    for i, exc in enumerate(exclusions):
        where = f"exclusions[{i}]"
        if not isinstance(exc, dict):
            errors.append(f"{where} must be object")
            continue
        for key in ("exclusion_id", "scope", "value", "reason", "source"):
            if key not in exc:
                errors.append(f"{where} missing {key}")
        eid = exc.get("exclusion_id")
        if eid in excl_ids:
            errors.append(f"duplicate exclusion_id: {eid}")
        excl_ids.add(eid)

    pending = catalog.get("pending")
    if not isinstance(pending, list):
        errors.append("pending must be an array")
    else:
        for i, item in enumerate(pending):
            for key in ("pending_id", "scope", "reason", "reference"):
                if key not in item:
                    errors.append(f"pending[{i}] missing {key}")

    # Verify regulated pairing tables (illegal combinations must not appear).
    heart_values = {
        (c.get("target_value", {}).get("type"), c.get("target_value", {}).get("fill"))
        for c in cases
        if isinstance(c, dict) and c.get("category") == "health_heart"
        and isinstance(c.get("target_value"), dict)
    }
    if heart_values != set(HEART_COMBOS):
        errors.append("health_heart cases do not exactly match the legal type×fill matrix")
    pickup_combos = {
        (c.get("target_value", {}).get("category"), c.get("target_value", {}).get("subtype"))
        for c in cases
        if isinstance(c, dict) and c.get("category") == "pickup_enum"
        and isinstance(c.get("target_value"), dict)
    }
    allowed_pickup_combos = {
        (cat, subtype)
        for cat, subtypes in pickup_subtype_enums(load_schema(SCHEMA_PATH)).items()
        for subtype in subtypes
    }
    if pickup_combos != allowed_pickup_combos:
        errors.append("pickup_enum cases do not exactly match the schema category×subtype matrix")

    source_counts = catalog.get("source_data_counts") or {}
    for key, expected in EXPECTED_SOURCE_COUNTS.items():
        if source_counts.get(key) != expected:
            errors.append(
                f"source_data_counts.{key} {source_counts.get(key)} != expected {expected}"
            )
    # Cross-check identity cardinalities against source counts.
    if source_counts:
        expected_identity = {
            "identity_pedestal": source_counts.get("valid_collectibles"),
            "identity_active_item": source_counts.get("valid_active_items"),
            "identity_held_item": (
                source_counts.get("valid_trinkets", 0)
                + source_counts.get("cards", 0)
                + source_counts.get("runes", 0)
                + source_counts.get("pill_colors", 0)
            ),
            "identity_ground_pickup": (
                source_counts.get("valid_trinkets", 0)
                + source_counts.get("cards", 0)
                + source_counts.get("runes", 0)
                + source_counts.get("pill_colors", 0)
            ),
        }
        for cat, expected in expected_identity.items():
            if by_cat.get(cat) != expected:
                errors.append(f"identity cardinality mismatch {cat}: {by_cat.get(cat)} != {expected}")
    return errors


def validate_catalog(
    catalog: Dict[str, Any],
    schema_path: Path = SCHEMA_PATH,
    doc_path: Path = DOC_MODEL_OUTPUT_PATH,
) -> Dict[str, Any]:
    schema = load_schema(schema_path)
    errors = validate_catalog_structure(catalog)
    schema_coverage = audit_schema_coverage(catalog, schema)
    errors.extend(schema_coverage["errors"])
    docs_check = audit_docs_cross_check(schema, doc_path)
    if not docs_check["passed"]:
        errors.append(f"schema enum 值未在 wiki 对齐文档中找到: {docs_check['missing_values']}")
    return {
        "passed": not errors,
        "errors": errors,
        "counts": catalog.get("counts"),
        "source_data_counts": catalog.get("source_data_counts"),
        "schema_coverage_summary": {
            "total_enum_values": schema_coverage["total_enum_values"],
            "covered_enum_values": schema_coverage["covered_enum_values"],
            "missing_count": schema_coverage["missing_count"],
        },
        "schema_enum_coverage": schema_coverage["enum_coverage"],
        "docs_cross_check": docs_check,
        "exclusion_counts": {
            "total": len(catalog.get("exclusions") or []),
            "pending": len(catalog.get("pending") or []),
        },
    }
