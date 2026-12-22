"""Static coverage checks for the automatic labeling source design.

Verifies that ``label_sources.json`` covers exactly the schema leaf paths with
complete Chinese source/check rules, each referenced rule is documented as a
table-first-cell ID in ``automatic_labeling.md``, and no rule is unreferenced.
Static design coverage only; not runtime, training, or production readiness.

Notes:
    Missing files, duplicate JSON keys, missing/stale paths, undefined or
    unreferenced rules, missing rule documentation, and incomplete source/check
    text fail instead of skipping.
"""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "schema" / "model_output.schema.json"
LABEL_SOURCES_PATH = ROOT / "docs" / "architecture" / "label_sources.json"
LABELING_DOC_PATH = ROOT / "docs" / "architecture" / "automatic_labeling.md"
EXPECTED_SCHEMA_VERSION = "2.0"

SCHEMA = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_RULE_ROW_RE = re.compile(r"^\|\s*`(AL-[A-Z]+-\d+)`\s*\|", re.MULTILINE)


class _DuplicateKeyError(ValueError):
    """Raised when a JSON object contains duplicate keys."""


def _load_json_no_duplicates(path: Path) -> Any:
    """Load JSON while rejecting duplicate keys in any object."""

    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        duplicates: list[str] = []
        for key, value in pairs:
            if key in result:
                duplicates.append(key)
            result[key] = value
        if duplicates:
            joined = ", ".join(repr(key) for key in sorted(set(duplicates)))
            raise _DuplicateKeyError(f"duplicate JSON key(s): {joined}")
        return result

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=reject_duplicates)


def _resolve_local_ref(schema: dict[str, Any], ref: str) -> Any:
    if not isinstance(ref, str) or not ref.startswith("#/"):
        raise ValueError(f"unsupported non-local $ref: {ref!r}")
    node: Any = schema
    for token in ref[2:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, dict) or token not in node:
            raise ValueError(f"unresolvable local $ref: {ref!r}")
        node = node[token]
    return node


def _is_null_only(node: Any) -> bool:
    if not isinstance(node, dict):
        return False
    if any(k in node for k in ("properties", "items", "$ref", "oneOf", "anyOf", "allOf")):
        return False
    if "type" in node:
        types = node["type"] if isinstance(node["type"], list) else [node["type"]]
        return bool(types) and all(item == "null" for item in types)
    return "const" in node and node["const"] is None


def _is_constraint_only(
    node: Any, schema: dict[str, Any], seen_refs: tuple[str, ...] = ()
) -> bool:
    if not isinstance(node, dict):
        return False
    if "$ref" in node:
        ref = node["$ref"]
        if ref in seen_refs:
            return False
        return _is_constraint_only(_resolve_local_ref(schema, ref), schema, seen_refs + (ref,))
    if any(k in node for k in ("properties", "items", "const", "enum", "type")):
        return False
    for key in ("allOf", "oneOf", "anyOf"):
        branches = node.get(key)
        if isinstance(branches, list) and branches:
            return all(
                _is_null_only(branch) or _is_constraint_only(branch, schema, seen_refs)
                for branch in branches
            )
    return any(k in node for k in ("if", "then", "else", "not", "contains"))


def _has_data_fields(node: Any, schema: dict[str, Any], seen_refs: tuple[str, ...]) -> bool:
    if not isinstance(node, dict):
        return False
    if "$ref" in node:
        ref = node["$ref"]
        if ref in seen_refs:
            return False
        return _has_data_fields(_resolve_local_ref(schema, ref), schema, seen_refs + (ref,))
    if _is_null_only(node):
        return False
    if isinstance(node.get("properties"), dict) and node["properties"]:
        return True
    for key in ("oneOf", "anyOf", "allOf"):
        branches = node.get(key)
        if not isinstance(branches, list):
            continue
        for branch in branches:
            if not isinstance(branch, dict):
                continue
            if key == "allOf" and any(k in branch for k in ("if", "then", "else")):
                continue
            if _has_data_fields(branch, schema, seen_refs):
                return True
    return False


def _enumerate_schema_leaf_paths(schema: dict[str, Any]) -> set[str]:
    """Enumerate unique terminal data field paths from the schema root.

    Notes:
        Root ``schema_version`` is excluded as a fixed constant. Array-of-object
        fields append ``[]``; scalar arrays stay terminal. Local ``$ref``
        definitions expand per use site, structural ``oneOf``/``anyOf`` branches
        union, and ``if``/``then``/``else`` or pure-constraint ``allOf`` refs do
        not create data branches or leaf paths.
    """
    paths: set[str] = set()

    def visit(node: Any, path: str, ref_stack: tuple[str, ...]) -> bool:
        if not isinstance(node, dict):
            return False
        if "$ref" in node:
            ref = node["$ref"]
            if ref in ref_stack:
                raise ValueError(f"cyclic $ref: {ref}")
            return visit(_resolve_local_ref(schema, ref), path, ref_stack + (ref,))
        if _is_null_only(node) or _is_constraint_only(node, schema, ref_stack):
            return False

        emitted = False
        properties = node.get("properties")
        if isinstance(properties, dict) and properties:
            for name, sub_schema in properties.items():
                if path == "" and name == "schema_version":
                    continue
                visit(sub_schema, f"{path}.{name}" if path else name, ref_stack)
            emitted = True

        if "items" in node:
            items = node["items"]
            if isinstance(items, dict):
                items = [items]
            if isinstance(items, list):
                structural = [
                    item
                    for item in items
                    if isinstance(item, dict) and _has_data_fields(item, schema, ref_stack)
                ]
                for item in structural:
                    visit(item, f"{path}[]", ref_stack)
                if not structural and path:
                    paths.add(path)
                emitted = True

        for key in ("oneOf", "anyOf"):
            branches = node.get(key)
            if isinstance(branches, list):
                for branch in branches:
                    emitted = visit(branch, path, ref_stack) or emitted

        all_of = node.get("allOf")
        if isinstance(all_of, list):
            for branch in all_of:
                if isinstance(branch, dict) and any(k in branch for k in ("if", "then", "else")):
                    continue
                emitted = visit(branch, path, ref_stack) or emitted

        if not emitted and path and not _is_constraint_only(node, schema, ref_stack):
            paths.add(path)
            emitted = True
        return emitted

    visit(schema, "", ())
    return paths


def _documented_rule_ids() -> set[str]:
    if not LABELING_DOC_PATH.is_file():
        raise AssertionError(f"missing labeling rules doc: {LABELING_DOC_PATH}")
    return set(_RULE_ROW_RE.findall(LABELING_DOC_PATH.read_text(encoding="utf-8")))


def _format_paths(paths: set[str], limit: int = 20) -> str:
    ordered = sorted(paths)
    if not ordered:
        return "(none)"
    shown = ordered[:limit]
    suffix = f" ... (+{len(ordered) - limit} more)" if len(ordered) > limit else ""
    return ", ".join(shown) + suffix


class _SchemaPathEnumerationTests(unittest.TestCase):
    """Self-checks for the schema leaf-path enumerator.

    Notes:
        Uses small in-memory schemas plus a path-presence check against the real
        schema, independent of the label sources design file.

    Attributes:
        None.
    """

    def test_enumerator_conventions(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "schema_version": {"const": "2.0"},
                "screen": {"type": "object", "properties": {"playable": {}}},
                "items": {"type": ["array", "null"], "items": {"$ref": "#/definitions/item"}},
                "labels": {"type": ["array", "null"], "items": {"type": "string"}},
                "choice": {"oneOf": [{"type": "null"}, {"$ref": "#/definitions/box"}]},
                "variant": {"oneOf": [{"$ref": "#/definitions/a"}, {"$ref": "#/definitions/b"}]},
                "conditional": {
                    "type": "object",
                    "properties": {"kind": {}},
                    "allOf": [
                        {
                            "if": {"properties": {"kind": {"const": "a"}}},
                            "then": {"properties": {"hidden": {}}},
                        }
                    ],
                },
            },
            "definitions": {
                "item": {"type": "object", "properties": {"box": {"$ref": "#/definitions/box"}}},
                "box": {
                    "oneOf": [
                        {"type": "null"},
                        {"type": "object", "properties": {k: {} for k in ("x_min", "y_min", "x_max", "y_max")}},
                    ]
                },
                "a": {"type": "object", "properties": {"kind": {}, "a": {}}},
                "b": {"type": "object", "properties": {"kind": {}, "b": {}}},
            },
        }
        expected = {
            "screen.playable",
            "labels",
            "choice.x_min",
            "choice.y_min",
            "choice.x_max",
            "choice.y_max",
            "variant.kind",
            "variant.a",
            "variant.b",
            "conditional.kind",
        } | {f"items[].box.{k}" for k in ("x_min", "y_min", "x_max", "y_max")}
        self.assertEqual(_enumerate_schema_leaf_paths(schema), expected)

    def test_tuple_items_allof_constraints_and_conditional_objects(self) -> None:
        slot = {
            "type": "object",
            "properties": {
                "slot": {"type": "integer"},
                "charge": {"type": ["integer", "null"]},
                "pill": {"oneOf": [{"type": "null"}, {"type": "object", "properties": {"color_id": {}}}]},
                "extra_hud": {
                    "type": ["array", "null"],
                    "items": {"type": "object", "properties": {"icon_index": {}}},
                },
            },
            "allOf": [
                {
                    "if": {"properties": {"slot": {"const": 0}}},
                    "then": {"properties": {"charge": {"type": "null"}}},
                }
            ],
        }
        schema = {
            "type": "object",
            "properties": {
                "pocket": {
                    "type": "object",
                    "properties": {
                        "slots": {
                            "type": ["array", "null"],
                            "items": [
                                {
                                    "allOf": [
                                        {"$ref": "#/definitions/slot"},
                                        {"properties": {"slot": {"const": index}}},
                                    ]
                                }
                                for index in range(4)
                            ],
                        }
                    },
                },
                "conditional": {
                    "type": "object",
                    "properties": {"kind": {}},
                    "allOf": [
                        {
                            "if": {"properties": {"kind": {"const": "a"}}},
                            "then": {"properties": {"nested": {"type": "object", "properties": {"x": {}}}}},
                        }
                    ],
                },
            },
            "definitions": {"slot": slot},
        }
        self.assertEqual(
            _enumerate_schema_leaf_paths(schema),
            {
                "pocket.slots[].slot",
                "pocket.slots[].charge",
                "pocket.slots[].pill.color_id",
                "pocket.slots[].extra_hud[].icon_index",
                "conditional.kind",
            },
        )
        schema_paths = _enumerate_schema_leaf_paths(SCHEMA)
        for path in (
            "hud.pocket.slots[].slot",
            "hud.pocket.slots[].charge",
            "hud.pocket.slots[].pill.color_id",
            "hud.pocket.slots[].extra_hud[].icon_index",
        ):
            self.assertIn(path, schema_paths)
        self.assertNotIn("hud.pocket.slots", schema_paths)

    def test_allof_pure_constraint_does_not_make_object_leaf(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "item": {
                    "type": "object",
                    "properties": {"kind": {}, "card_id": {}},
                    "allOf": [{"$ref": "#/definitions/cardRule"}],
                }
            },
            "definitions": {
                "cardRule": {
                    "allOf": [
                        {
                            "if": {"properties": {"kind": {"const": "card"}}},
                            "then": {"properties": {"card_id": {"type": "integer"}}},
                        }
                    ]
                }
            },
        }
        self.assertEqual(_enumerate_schema_leaf_paths(schema), {"item.kind", "item.card_id"})


class LabelSourcesTests(unittest.TestCase):
    """Validate the static label source design against the model schema.

    Notes:
        Static path coverage does not imply collection/training acceptance or
        production readiness.

    Attributes:
        None.
    """

    def _load_label_sources(self) -> dict[str, Any]:
        self.assertTrue(
            LABEL_SOURCES_PATH.is_file(), f"missing label sources design: {LABEL_SOURCES_PATH}"
        )
        try:
            label_sources = _load_json_no_duplicates(LABEL_SOURCES_PATH)
        except _DuplicateKeyError as exc:
            self.fail(f"{LABEL_SOURCES_PATH}: {exc}")
        self.assertIsInstance(label_sources, dict)
        return label_sources

    def _parts(self) -> tuple[dict[str, Any], dict[str, Any]]:
        label_sources = self._load_label_sources()
        rules, fields = label_sources.get("rules"), label_sources.get("fields")
        self.assertIsInstance(rules, dict)
        self.assertIsInstance(fields, dict)
        return rules, fields

    def _assert_non_empty_chinese(self, value: Any, field: str) -> None:
        self.assertIsInstance(value, str, f"{field} must be a string")
        self.assertTrue(value.strip(), f"{field} must be non-empty")
        self.assertRegex(value, _CJK_RE, f"{field} must contain Chinese text")

    def test_top_level_format_and_version(self) -> None:
        label_sources = self._load_label_sources()
        self.assertEqual(set(label_sources), {"schema_version", "rules", "fields"})
        self.assertEqual(label_sources.get("schema_version"), EXPECTED_SCHEMA_VERSION)
        self.assertEqual(
            SCHEMA.get("properties", {}).get("schema_version", {}).get("const"),
            EXPECTED_SCHEMA_VERSION,
            "model_output schema must be upgraded to 2.0 for label_sources",
        )
        self._parts()

    def test_rules_have_chinese_source_and_acceptance_check(self) -> None:
        rules, _ = self._parts()
        self.assertTrue(rules, "rules must not be empty")
        for rule_id, rule in rules.items():
            with self.subTest(rule_id=rule_id):
                self.assertIsInstance(rule_id, str, "rule ID must be a string")
                self.assertTrue(rule_id.strip(), "rule ID must be non-empty")
                self.assertIsInstance(rule, dict, f"rules[{rule_id!r}] must be an object")
                self.assertEqual(
                    set(rule), {"source", "check"}, f"rules[{rule_id!r}] needs source/check"
                )
                self._assert_non_empty_chinese(rule.get("source"), f"rules[{rule_id!r}].source")
                self._assert_non_empty_chinese(rule.get("check"), f"rules[{rule_id!r}].check")

    def test_field_paths_match_schema_exactly(self) -> None:
        _, fields = self._parts()
        for field_path in fields:
            self.assertIsInstance(field_path, str, "field path must be a string")
            self.assertTrue(field_path.strip(), "field path must be non-empty")
        schema_paths = _enumerate_schema_leaf_paths(SCHEMA)
        self.assertTrue(schema_paths, "schema enumeration produced no leaf paths")
        self.assertNotIn("schema_version", schema_paths)
        actual_paths = set(fields)
        missing, stale = schema_paths - actual_paths, actual_paths - schema_paths
        self.assertEqual(
            missing, set(), f"missing label source rules: {_format_paths(missing)}"
        )
        self.assertEqual(stale, set(), f"stale/unknown field paths: {_format_paths(stale)}")
        self.assertEqual(actual_paths, schema_paths)

    def test_every_field_references_a_defined_rule(self) -> None:
        rules, fields = self._parts()
        self.assertTrue(fields, "fields must not be empty")
        for field_path, rule_id in fields.items():
            with self.subTest(field_path=field_path):
                self.assertIsInstance(rule_id, str, f"fields[{field_path!r}] needs rule ID")
                self.assertTrue(rule_id.strip(), f"fields[{field_path!r}] has empty rule ID")
                self.assertIn(rule_id, rules, f"fields[{field_path!r}] -> undefined {rule_id!r}")

    def test_rules_are_referenced_and_documented(self) -> None:
        rules, fields = self._parts()
        referenced = set(fields.values())
        unreferenced = set(rules) - referenced
        self.assertEqual(
            unreferenced,
            set(),
            f"unreferenced label source rule IDs: {_format_paths(unreferenced)}",
        )
        missing = referenced - _documented_rule_ids()
        self.assertEqual(
            missing,
            set(),
            f"rule IDs missing table-first-cell definition in {LABELING_DOC_PATH} "
            f"(待验/文档同步中?): {_format_paths(missing)}",
        )


if __name__ == "__main__":
    unittest.main()
