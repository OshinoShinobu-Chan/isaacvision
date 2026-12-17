"""Helpers for reading enum values and paths from the model output JSON Schema."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


def load_schema(path: Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def get_path(obj: Any, path: str) -> Any:
    """Resolve a dotted path with optional [index] segments."""
    cur = obj
    for part in path.split("."):
        m = re.fullmatch(r"([A-Za-z0-9_]+)(?:\[(\d+)\])?", part)
        if not m:
            raise KeyError(path)
        key, idx = m.group(1), m.group(2)
        if not isinstance(cur, dict) or key not in cur:
            raise KeyError(path)
        cur = cur[key]
        if idx is not None:
            cur = cur[int(idx)]
    return cur


def schema_enum_values(schema: Dict[str, Any], path: str) -> List[Any]:
    """Return the enum list at a schema path (without trailing .enum)."""
    values = get_path(schema, path + ".enum")
    if not isinstance(values, list):
        raise TypeError(f"schema path is not an enum: {path}")
    return values


def extract_enum_occurrences(schema: Dict[str, Any]) -> List[Tuple[str, List[Any]]]:
    """Return every inline enum occurrence as (schema_path, values)."""
    out: List[Tuple[str, List[Any]]] = []

    def walk(obj: Any, path: str) -> None:
        if isinstance(obj, dict):
            if "enum" in obj:
                out.append((path, list(obj["enum"])))
            for k, v in obj.items():
                if k != "enum":
                    walk(v, f"{path}.{k}" if path else k)
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                walk(v, f"{path}[{i}]")

    walk(schema, "")
    return out


def pickup_subtype_enums(schema: Dict[str, Any]) -> Dict[str, List[str]]:
    """Extract category -> legal subtype enum mapping from pickup allOf rules."""
    result: Dict[str, List[str]] = {}
    for entry in schema["definitions"]["pickup"]["allOf"]:
        cat = entry.get("if", {}).get("properties", {}).get("category", {}).get("const")
        enum = entry.get("then", {}).get("properties", {}).get("subtype", {}).get("enum")
        if cat and enum:
            result[cat] = list(enum)
    return result


def all_enum_values(occurrences: Iterable[Tuple[str, List[Any]]]) -> List[Any]:
    values: List[Any] = []
    for _, vals in occurrences:
        for value in vals:
            if value not in values:
                values.append(value)
    return values
