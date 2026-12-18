"""Load and validate the controller capability manifest."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .errors import ControllerError
from .paths import CAPABILITIES_PATH


def load_capabilities(path: Path = CAPABILITIES_PATH) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def capability_manifest(path: Path = CAPABILITIES_PATH) -> Dict[str, Any]:
    """Return a copy of the manifest suitable for printing/export."""
    return copy.deepcopy(load_capabilities(path))


def operations(path: Path = CAPABILITIES_PATH) -> Dict[str, Dict[str, Any]]:
    return load_capabilities(path)["operations"]


def operation_names(path: Path = CAPABILITIES_PATH) -> List[str]:
    return sorted(operations(path).keys())


def error_code_info(code: str, path: Path = CAPABILITIES_PATH) -> Dict[str, Any]:
    return load_capabilities(path)["error_codes"].get(code, {})


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_value(value: Any, spec: Dict[str, Any], where: str) -> None:
    kind = spec.get("type")
    if kind == "integer":
        if not isinstance(value, int) or isinstance(value, bool):
            raise ControllerError("E_INVALID_ARGS", f"{where} must be an integer")
    elif kind == "number":
        if not _is_number(value):
            raise ControllerError("E_INVALID_ARGS", f"{where} must be a number")
        if value != value or value in (float("inf"), float("-inf")):
            raise ControllerError("E_INVALID_ARGS", f"{where} must be finite")
    elif kind == "boolean":
        if not isinstance(value, bool):
            raise ControllerError("E_INVALID_ARGS", f"{where} must be a boolean")
    elif kind == "string":
        if not isinstance(value, str):
            raise ControllerError("E_INVALID_ARGS", f"{where} must be a string")
        enum = spec.get("enum")
        if enum is not None and value not in enum:
            raise ControllerError(
                "E_INVALID_ARGS",
                f"{where} must be one of {', '.join(map(str, enum))}",
            )
    elif kind == "array":
        if not isinstance(value, list):
            raise ControllerError("E_INVALID_ARGS", f"{where} must be an array")
        max_items = spec.get("max_items")
        if max_items is not None and len(value) > max_items:
            raise ControllerError(
                "E_INVALID_ARGS", f"{where} must have at most {max_items} items"
            )
        item_spec = spec.get("items")
        if item_spec is not None:
            seen_items = set()
            for i, item in enumerate(value):
                _validate_value(item, item_spec, f"{where}[{i}]")
                if item_spec.get("type") == "string":
                    if item in seen_items:
                        raise ControllerError(
                            "E_INVALID_ARGS", f"{where} contains duplicate value: {item}"
                        )
                    seen_items.add(item)
    else:
        raise ControllerError("E_INTERNAL", f"unknown capability arg type at {where}")

    if kind in ("integer", "number"):
        minv = spec.get("min")
        maxv = spec.get("max")
        if minv is not None and value < minv:
            raise ControllerError("E_INVALID_ARGS", f"{where} must be >= {minv}")
        if maxv is not None and value > maxv:
            raise ControllerError("E_INVALID_ARGS", f"{where} must be <= {maxv}")


def validate_operation_args(
    op: str, args: Optional[Dict[str, Any]], path: Path = CAPABILITIES_PATH
) -> Dict[str, Any]:
    """Validate a whitelist operation name and its arguments against the manifest."""
    manifest = load_capabilities(path)
    ops = manifest["operations"]
    if op not in ops:
        raise ControllerError(
            "E_UNKNOWN_OP",
            f"operation is not in the controller whitelist: {op}",
            retryable=False,
        )
    if args is None:
        clean: Dict[str, Any] = {}
    elif isinstance(args, dict):
        clean = {k: v for k, v in args.items() if v is not None}
    else:
        raise ControllerError("E_INVALID_ARGS", "args must be an object")

    spec = ops[op]
    arg_specs: Dict[str, Dict[str, Any]] = spec.get("args", {})
    for key in clean:
        if key not in arg_specs:
            raise ControllerError(
                "E_INVALID_ARGS", f"unknown argument for {op}: {key}"
            )
    for key, field_spec in arg_specs.items():
        if key in clean:
            _validate_value(clean[key], field_spec, key)
        elif field_spec.get("required"):
            raise ControllerError("E_INVALID_ARGS", f"{key} is required")

    require_any = spec.get("require_any_of") or []
    if require_any and not any(k in clean for k in require_any):
        raise ControllerError(
            "E_INVALID_ARGS",
            f"{op} requires at least one of: {', '.join(require_any)}",
        )
    if op == "scene.clear" and "categories" in clean and not clean["categories"]:
        raise ControllerError("E_INVALID_ARGS", "categories must not be empty when provided")
    if op == "door.set_state" and clean.get("open") is True and clean.get("locked") is True:
        raise ControllerError(
            "E_INVALID_ARGS", "door cannot be open and locked at the same time"
        )
    return clean


def summarize_capabilities(manifest: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    manifest = manifest or load_capabilities()
    return {
        "protocol_version": manifest["protocol_version"],
        "mod_version": manifest["mod_version"],
        "schema_target": manifest["schema_target"],
        "operation_count": len(manifest["operations"]),
        "operations": [
            {
                "name": name,
                "summary": spec.get("summary", ""),
                "mutating": spec.get("mutating"),
                "args": sorted((spec.get("args") or {}).keys()),
            }
            for name, spec in sorted(manifest["operations"].items())
        ],
        "error_codes": sorted(manifest.get("error_codes", {}).keys()),
    }


def format_operation_names(names: Iterable[str]) -> List[str]:
    return sorted(set(names))
