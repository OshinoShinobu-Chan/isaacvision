"""Per-field diagnostic counts of checked protocol task observations.

This module accumulates strictly diagnostic observations from already checked
task outcomes. It never promotes observations into labels, authorizations or
training eligibility, and it leaves the existing diagnostic report state alone.
"""

from __future__ import annotations

import re
from pathlib import Path

from .domains import field_matrix
from .replay import LeafConclusion, ReplayError, TaskLabels, validate_labels
from .source import SHA256_PATTERN, parse_json_object, require_match

_STATES = ("VALUE", "NA", "UNK")
_CHECKED_KEYS = frozenset(("status", "replay_sha256", "label_sha256", "labels", "leaves"))
_LEAF_KEYS = frozenset(("state", "rule_id", "reason"))
_IGNORED_TASKS = frozenset(("TG-B-WORLD",))
_IGNORED_PREFIX = "TG-D-"
_MAX_FRAMES = 100_000
MAX_FRAME_LEAVES = 65_536
_FIELDS = 277
_TASKS = 23
_TOKEN = re.compile(r"[^.\[\]]+|\[\]")
_SCHEMA_PATH = Path(__file__).resolve().parents[2] / "schema/model_output.schema.json"


def _unescape(segment: str) -> str:
    parts = []
    index = 0
    while index < len(segment):
        character = segment[index]
        if character != "~":
            parts.append(character)
            index += 1
            continue
        if index + 1 == len(segment) or segment[index + 1] not in ("0", "1"):
            raise ValueError("invalid escaped JSON pointer")
        parts.append("~" if segment[index + 1] == "0" else "/")
        index += 2
    return "".join(parts)


def _escape(segment: str) -> str:
    return segment.replace("~", "~0").replace("/", "~1")


def resolve_leaf(labels: dict, pointer: str) -> tuple[tuple[str | None, ...], object]:
    """Resolve a terminal RFC 6901 JSON pointer into its structural token path.

    Args:
        labels: Nonempty task label object addressed by ``pointer``.
        pointer: Exact escaped JSON pointer for one terminal label leaf.

    Returns:
        Pair ``(tokens, value)``. Each token is the literal object key string,
        or ``None`` for one list index. Keeping object keys distinct from
        array-marker tokens prevents keys containing ``.``, ``[]`` or ``/``
        from aliasing another schema path.

    Raises:
        ValueError: If the pointer syntax, escape sequence, array index or
            traversal through ``labels`` is invalid.
    """
    if type(pointer) is not str or not pointer.startswith("/"):
        raise ValueError("invalid leaf JSON pointer")
    value = labels
    tokens: list[str | None] = []
    for raw in pointer[1:].split("/"):
        segment = _unescape(raw)
        if type(value) is dict:
            if segment not in value:
                raise ValueError("leaf pointer does not resolve in labels")
            tokens.append(segment)
            value = value[segment]
        elif type(value) is list:
            if (not segment.isascii() or not segment.isdigit()
                    or (len(segment) > 1 and segment[0] == "0")):
                raise ValueError("invalid array index in leaf pointer")
            index = int(segment)
            if index >= len(value):
                raise ValueError("leaf array index out of range")
            tokens.append(None)
            value = value[index]
        else:
            raise ValueError("leaf pointer does not resolve in labels")
    if not tokens:
        raise ValueError("leaf pointer must address a field")
    return tuple(tokens), value


def structural_pointer(labels: dict, pointer: str) -> str:
    """Collapse concrete array indices while preserving escaped object keys.

    Args:
        labels: Nonempty task label object addressed by ``pointer``.
        pointer: Exact escaped JSON pointer for one terminal label leaf.

    Returns:
        Structural JSON pointer where every list index is rendered as ``[]``
        and object keys retain RFC 6901 escaping.

    Raises:
        ValueError: If the pointer cannot be resolved in ``labels``.
    """
    tokens, _ = resolve_leaf(labels, pointer)
    output = ["[]" if token is None else _escape(token) for token in tokens]
    return "/" + "/".join(output)


def checked_labels(outcome: dict,
                   *, max_leaves: int = MAX_FRAME_LEAVES
                   ) -> tuple[dict, dict[str, LeafConclusion]]:
    """Validate one checked task outcome and parse its serialized leaves.

    Args:
        outcome: Raw checked task outcome from ``audit._audit_frame``. It must
            contain ``labels`` and ``leaves`` and may contain only the checked
            outcome keys and digests.
        max_leaves: Inclusive upper bound on serialized leaf records.

    Returns:
        Pair ``(labels, leaves)`` with parsed ``LeafConclusion`` objects keyed
        by exact JSON pointer.

    Raises:
        ValueError: If the outcome shape, digests, labels, leaves or leaf
            record types are invalid.
        ReplayError: If the shared replay label validation rejects the label
            structure, leaves or label digest, including any ``FAIL`` leaf.
    """
    if type(outcome) is not dict or outcome.get("status") != "checked":
        raise ValueError("expected checked task outcome")
    keys = frozenset(outcome)
    if not {"status", "labels", "leaves"} <= keys or not keys <= _CHECKED_KEYS:
        raise ValueError("invalid checked task outcome fields")
    for key in ("replay_sha256", "label_sha256"):
        if key in outcome:
            require_match(SHA256_PATTERN, outcome[key], key)
    labels, records = outcome["labels"], outcome["leaves"]
    if type(labels) is not dict or type(records) is not dict or not records:
        raise ValueError("checked task requires nonempty labels and leaves")
    if len(records) > max_leaves:
        raise ValueError("excessive leaf records in one checked task")
    leaves: dict[str, LeafConclusion] = {}
    for pointer, record in records.items():
        if (type(pointer) is not str or type(record) is not dict
                or not {"state", "rule_id"} <= frozenset(record)
                or not frozenset(record) <= _LEAF_KEYS):
            raise ValueError("invalid leaf record")
        state, rule_id = record["state"], record["rule_id"]
        reason = record.get("reason")
        if (type(state) is not str or type(rule_id) is not str
                or (reason is not None and type(reason) is not str)):
            raise ValueError("invalid leaf record value type")
        leaves[pointer] = LeafConclusion(state, rule_id, reason)
    result = TaskLabels(labels, leaves)
    digest = validate_labels(result, frozenset(leaves))
    if "label_sha256" in outcome and outcome["label_sha256"] != digest:
        raise ReplayError("AL-LBL-01", "label digest disagrees with checked leaves")
    return labels, leaves


def _parse_matrix_tokens(path: str) -> tuple[str | None, ...]:
    return tuple(None if token == "[]" else token for token in _TOKEN.findall(path))


def _display_tokens(tokens: tuple[str | None, ...]) -> str:
    text = ""
    for token in tokens:
        if token is None:
            text += "[]"
        elif not text:
            text = token
        else:
            text += "." + token
    return text


def _enum_index(candidates: list, value: object) -> int | None:
    for index, candidate in enumerate(candidates):
        if type(value) is type(candidate) and value == candidate:
            return index
    return None


def _expand_schema(schema: dict, node: dict, depth: int = 0):
    if depth > 32:
        raise ValueError("excessive protocol nesting")
    if "$ref" in node:
        key = node["$ref"].split("/")
        if len(key) != 3 or key[:2] != ["#", "definitions"]:
            raise ValueError("unsupported model schema reference")
        yield from _expand_schema(schema, schema["definitions"][key[2]], depth + 1)
    yield node
    for branch in ("oneOf", "anyOf", "allOf"):
        for child in node.get(branch, ()):
            yield from _expand_schema(schema, child, depth + 1)


def _schema_nodes(schema: dict, tokens: tuple[str | None, ...]) -> list[dict]:
    nodes = [schema]
    for token in tokens:
        children = []
        for node in nodes:
            for choice in _expand_schema(schema, node):
                prop = (choice.get("items") if token is None
                        else choice.get("properties", {}).get(token))
                if prop is not None:
                    children.extend(prop if isinstance(prop, list) else [prop])
        nodes = children
        if not nodes:
            raise ValueError(f"field not found in schema: {_display_tokens(tokens)}")
    return nodes


def _const_type(value: object) -> str:
    if value is None:
        return "null"
    if type(value) is bool:
        return "boolean"
    if type(value) is int:
        return "integer"
    if type(value) is float:
        return "number"
    if type(value) is str:
        return "string"
    if type(value) is list:
        return "array"
    if type(value) is dict:
        return "object"
    raise ValueError("unsupported schema const value")


def _schema_types(schema: dict, nodes: list[dict]) -> set[str]:
    types = set()
    for node in nodes:
        for choice in _expand_schema(schema, node):
            kind = choice.get("type")
            if isinstance(kind, str):
                types.add(kind)
            elif isinstance(kind, list):
                types.update(item for item in kind if isinstance(item, str))
            elif "properties" in choice:
                types.add("object")
            if "const" in choice:
                types.add(_const_type(choice["const"]))
    return types


def _schema_item_types(schema: dict, nodes: list[dict]) -> set[str]:
    types = set()
    for node in nodes:
        for choice in _expand_schema(schema, node):
            if "items" not in choice:
                continue
            items = choice["items"]
            entries = items if isinstance(items, list) else [items]
            if isinstance(items, list) and isinstance(choice.get("additionalItems"), dict):
                entries = [*entries, choice["additionalItems"]]
            for entry in entries:
                for item in _expand_schema(schema, entry):
                    kind = item.get("type")
                    if isinstance(kind, str):
                        types.add(kind)
                    elif isinstance(kind, list):
                        types.update(value for value in kind if isinstance(value, str))
                    elif "properties" in item:
                        types.add("object")
    return types


def _matches_type(value: object, types: frozenset[str]) -> bool:
    if value is None:
        return "null" in types
    if type(value) is bool:
        return "boolean" in types
    if type(value) is int:
        return bool(types & {"integer", "number"})
    if type(value) is float:
        return "number" in types
    if type(value) is str:
        return "string" in types
    if type(value) is list:
        return "array" in types
    if type(value) is dict:
        return "object" in types
    return False


class FieldObservations:
    """Count real checked task observations per protocol field without certifying them.

    The accumulator is derived from ``dataset.domains.field_matrix()`` and the
    pinned model schema's array shapes. ``add`` accepts one frame mapping
    produced by ``task_batch.task_checks`` (the same mapping already validated by
    ``_TaskStats.add``), and records only checked outcomes of the 23 protocol
    task groups. ``TG-B-WORLD`` internal supervision, ``TG-D-*`` derived tasks
    and every non-checked outcome are ignored. Terminal leaf values update
    ``VALUE``/``NA``/``UNK`` counts and, where the matrix supplies enum
    candidates, per-candidate occurrence counts. Empty arrays and null parent
    nodes that stand above matrix fields are recorded as separate short-circuit
    events; no descendant field hits are fabricated for them. Matrix paths
    with no fixed enum candidates validate their schema JSON type without
    inferring numeric bounds from the schema; scalar null states are allowed
    only where the schema type includes ``null``.

    Notes:
        Observations are diagnostic only: every summary keeps
        ``training_eligible=False`` and every field keeps
        ``qualification='pending'``. ``add`` validates the complete frame and
        enforces bounded counters before committing, so rejected input leaves
        prior totals unchanged. Input mappings and their label trees are never
        mutated. Leaf pointers are matched by exact structural tokens (object
        keys distinct from array indices), must belong to their protocol task
        group, use the rule declared by the field matrix, and use strict JSON
        types. Scalar terminal fields must match their schema JSON type and may
        carry ``NA``/``UNK`` null states only when the schema allows null.
        Schema array terminal fields (enum arrays such as
        ``status_effects`` and ``mask.counts``) accept an empty array or
        indexed scalar elements; scalar terminal fields reject both ``[]`` and
        indexed array elements. Non-array short-circuit parents reject ``[]``
        while nullable object parents accept null. ``summary`` returns a fresh
        JSON-ready snapshot; mutating it does not affect accumulated state.

    Attributes:
        None.
    """

    def __init__(self):
        """Load the pinned matrix and schema array shapes and initialize counters."""
        matrix = field_matrix()
        if type(matrix) is not dict or len(matrix) != _FIELDS:
            raise ValueError("field matrix does not cover the pinned protocol")
        schema = parse_json_object(_SCHEMA_PATH.read_bytes(), "model schema")
        self._matrix: dict[str, dict] = {}
        self._tokens: dict[str, tuple[str | None, ...]] = {}
        self._token_paths: dict[tuple[str | None, ...], str] = {}
        self._prefixes: dict[tuple[str | None, ...], list[str]] = {}
        self._array_fields: dict[str, bool] = {}
        self._array_nullable: dict[str, bool] = {}
        self._array_item_types: dict[str, frozenset[str]] = {}
        self._field_types: dict[str, frozenset[str]] = {}
        self._tasks: set[str] = set()
        for path, entry in matrix.items():
            if type(path) is not str or type(entry) is not dict:
                raise ValueError("invalid field matrix entry")
            task, rule, enum = entry.get("task"), entry.get("rule"), entry.get("enum")
            if (type(task) is not str or type(rule) is not str
                    or type(enum) is not list or entry.get("qualification") != "pending"):
                raise ValueError("invalid field matrix entry")
            seen = []
            for candidate in enum:
                if _enum_index(seen, candidate) is not None:
                    raise ValueError("duplicate enum candidate in field matrix")
                seen.append(candidate)
            self._matrix[path] = {"task": task, "rule": rule, "enum": tuple(enum)}
            self._tasks.add(task)
            tokens = _parse_matrix_tokens(path)
            if not tokens or _display_tokens(tokens) != path:
                raise ValueError("invalid field matrix path")
            self._tokens[path] = tokens
            self._token_paths[tokens] = path
            nodes = _schema_nodes(schema, tokens)
            types = frozenset(_schema_types(schema, nodes))
            is_array = "array" in types
            self._array_fields[path] = is_array
            self._array_nullable[path] = "null" in types
            self._field_types[path] = types
            self._array_item_types[path] = (
                frozenset(_schema_item_types(schema, nodes)) if is_array else frozenset())
        if len(self._tasks) != _TASKS:
            raise ValueError("field matrix does not cover 23 protocol task groups")
        for path, tokens in self._tokens.items():
            for length in range(1, len(tokens)):
                self._prefixes.setdefault(tokens[:length], []).append(path)
        self._prefix_types = {
            prefix: frozenset(_schema_types(schema, _schema_nodes(schema, prefix)))
            for prefix in self._prefixes
        }
        self._states = {path: [0, 0, 0] for path in self._matrix}
        self._enum = {path: [0] * len(entry["enum"]) for path, entry in self._matrix.items()}
        self._short: dict[str, dict] = {}
        self._frames = 0

    def stage_checked_task(self, task: str, labels: dict, leaves: dict[str, LeafConclusion],
                           state_delta: dict[str, list[int]], enum_delta: dict[str, list[int]],
                           short_delta: dict[str, dict],
                           hits: list[tuple[str, int | None]] | None = None) -> None:
        """Validate one checked task and stage deltas, optionally emitting value hits.

        A hit is ``(matrix_path, candidate_index)`` for a non-null ``VALUE`` of
        an enumerated field, or ``(matrix_path, None)`` for a non-null ``VALUE``
        of a field without fixed enum candidates. Short-circuit leaves, empty
        arrays and non-``VALUE`` states emit no hits.
        """
        scalar_seen: set[str] = set()
        array_seen: dict[str, set[tuple[type, object]]] = {}
        for pointer, leaf in leaves.items():
            tokens, value = resolve_leaf(labels, pointer)
            display = _display_tokens(tokens)
            matrix_path = self._token_paths.get(tokens)
            indexed = False
            if matrix_path is None and tokens[-1] is None:
                stripped_path = self._token_paths.get(tokens[:-1])
                if stripped_path is not None:
                    if not self._array_fields[stripped_path]:
                        raise ValueError(
                            f"scalar field cannot use array value: {stripped_path}")
                    matrix_path = stripped_path
                    indexed = True

            if matrix_path is None:
                if tokens[-1] is None:
                    raise ValueError(f"unknown field path: {display}")
                descendants = self._prefixes.get(tokens)
                if not descendants:
                    raise ValueError(f"unknown field path: {display}")
                descendant_tasks = {self._matrix[path]["task"] for path in descendants}
                if descendant_tasks != {task}:
                    raise ValueError(f"cross-group field path: {display}")
                rules = {self._matrix[path]["rule"] for path in descendants}
                if leaf.rule_id not in rules:
                    raise ValueError(
                        f"wrong rule_id for short-circuit {display}: {leaf.rule_id}")
                is_empty_array = type(value) is list and not value
                if value is not None and not is_empty_array:
                    raise ValueError(
                        f"parent leaf is not null or an empty array: {display}")
                if leaf.state not in _STATES:
                    raise ValueError(f"invalid leaf state at {display}")
                node_types = self._prefix_types[tokens]
                if is_empty_array:
                    if "array" not in node_types:
                        raise ValueError(f"non-array path cannot use empty array: {display}")
                    if leaf.state != "VALUE":
                        raise ValueError(f"empty array must be VALUE at {display}")
                else:
                    if "null" not in node_types:
                        raise ValueError(f"path does not allow null: {display}")
                    if leaf.state == "VALUE":
                        raise ValueError(f"null value cannot be VALUE at {display}")
                existing = self._short.get(display)
                if existing is not None and existing["task"] != task:
                    raise ValueError(f"short-circuit task mismatch at {display}")
                staged = short_delta.setdefault(
                    display, {"task": task, "empty_array": 0, "null": 0,
                              "states": [0, 0, 0]})
                staged["empty_array" if is_empty_array else "null"] += 1
                staged["states"][_STATES.index(leaf.state)] += 1
                continue

            entry = self._matrix[matrix_path]
            if entry["task"] != task:
                raise ValueError(f"cross-group field path: {matrix_path} in {task}")
            if leaf.rule_id != entry["rule"]:
                raise ValueError(
                    f"wrong rule_id for {matrix_path}: {leaf.rule_id} != {entry['rule']}")
            if leaf.state not in _STATES:
                raise ValueError(f"invalid leaf state at {matrix_path}")
            is_array = self._array_fields[matrix_path]
            if not is_array and matrix_path in scalar_seen:
                raise ValueError(f"duplicate terminal field: {matrix_path}")
            if not is_array and None not in self._tokens[matrix_path]:
                scalar_seen.add(matrix_path)

            state_index = _STATES.index(leaf.state)
            candidates = entry["enum"]
            state_counts = state_delta.setdefault(matrix_path, [0, 0, 0])

            if indexed:
                if type(value) is list or value is None or leaf.state != "VALUE":
                    raise ValueError(f"invalid array element at {matrix_path}")
                item_types = self._array_item_types[matrix_path]
                if item_types and not _matches_type(value, item_types):
                    raise ValueError(
                        f"array element type mismatch at {matrix_path}: {value!r}")
                if candidates:
                    candidate_index = _enum_index(candidates, value)
                    if candidate_index is None:
                        raise ValueError(f"enum value out of range at {matrix_path}: {value!r}")
                    array_pointer = pointer.rsplit("/", 1)[0]
                    seen_values = array_seen.setdefault(array_pointer, set())
                    key = (type(value), value)
                    if key in seen_values:
                        raise ValueError(f"duplicate terminal enum value at {matrix_path}")
                    seen_values.add(key)
                    counts = enum_delta.setdefault(matrix_path, [0] * len(candidates))
                    counts[candidate_index] += 1
                    if hits is not None:
                        hits.append((matrix_path, candidate_index))
                elif hits is not None:
                    hits.append((matrix_path, None))
                state_counts[state_index] += 1
                continue

            if is_array:
                if type(value) is list:
                    if value:
                        raise ValueError(f"unexpected nonterminal list leaf at {matrix_path}")
                    if leaf.state != "VALUE":
                        raise ValueError(f"empty array must be VALUE at {matrix_path}")
                    state_counts[state_index] += 1
                    continue
                if value is None:
                    if leaf.state == "VALUE":
                        raise ValueError(f"null value cannot be VALUE at {matrix_path}")
                    if not self._array_nullable[matrix_path]:
                        raise ValueError(f"array field does not allow null: {matrix_path}")
                    state_counts[state_index] += 1
                    continue
                raise ValueError(f"array field requires array value: {matrix_path}")

            if type(value) is list:
                raise ValueError(f"scalar field cannot use array value: {matrix_path}")
            types = self._field_types[matrix_path]
            if value is None:
                if leaf.state == "VALUE":
                    raise ValueError(f"null value cannot be VALUE at {matrix_path}")
                if "null" not in types:
                    raise ValueError(f"scalar field does not allow null: {matrix_path}")
                state_counts[state_index] += 1
                continue
            if leaf.state != "VALUE":
                raise ValueError(f"non-null value must be VALUE at {matrix_path}")
            if candidates:
                candidate_index = _enum_index(candidates, value)
                if candidate_index is None:
                    raise ValueError(f"enum value out of range at {matrix_path}: {value!r}")
                if not _matches_type(value, types):
                    raise ValueError(
                        f"scalar field type mismatch at {matrix_path}: {value!r}")
                counts = enum_delta.setdefault(matrix_path, [0] * len(candidates))
                counts[candidate_index] += 1
                if hits is not None:
                    hits.append((matrix_path, candidate_index))
            else:
                if not _matches_type(value, types):
                    raise ValueError(
                        f"scalar field type mismatch at {matrix_path}: {value!r}")
                if hits is not None:
                    hits.append((matrix_path, None))
            state_counts[state_index] += 1

    def add(self, tasks: dict) -> None:
        """Validate and consume one frame of checked protocol task outcomes.

        Args:
            tasks: Mapping from task group identifier to raw outcome from
                ``audit._audit_frame`` that has already been accepted by
                ``_TaskStats.add``. ``TG-B-WORLD`` and ``TG-D-*`` entries are
                ignored, as are blocked or rejected outcomes of protocol tasks.

        Raises:
            ValueError: If the mapping shape, task identifier, outcome status,
                field path, task group ownership, rule identifier, enum value,
                JSON type, schema array/scalar shape, duplicate terminal or
                bounded accounting limit is invalid.
            ReplayError: If the leaf records fail the shared replay label
                validation, including a ``FAIL`` conclusion or digest mismatch.
        """
        if type(tasks) is not dict or not tasks:
            raise ValueError("frame tasks must be a nonempty mapping")
        if self._frames >= _MAX_FRAMES:
            raise ValueError("field observations frame limit exceeded")

        state_delta: dict[str, list[int]] = {}
        enum_delta: dict[str, list[int]] = {}
        short_delta: dict[str, dict] = {}
        total_leaves = 0
        for task, outcome in tasks.items():
            if type(task) is not str:
                raise ValueError("task group identifier must be a string")
            if task in _IGNORED_TASKS or task.startswith(_IGNORED_PREFIX):
                continue
            if task not in self._tasks:
                raise ValueError(f"unknown task group: {task}")
            if type(outcome) is not dict or type(outcome.get("status")) is not str:
                raise ValueError("invalid task outcome")
            status = outcome["status"]
            if status not in ("checked", "blocked", "rejected"):
                raise ValueError("unknown task outcome status")
            if status != "checked":
                continue
            labels, leaves = checked_labels(outcome)
            total_leaves += len(leaves)
            if total_leaves > MAX_FRAME_LEAVES:
                raise ValueError("excessive leaf records in one frame")
            self.stage_checked_task(task, labels, leaves, state_delta, enum_delta, short_delta)

        self._frames += 1
        for path, counts in state_delta.items():
            current = self._states[path]
            for index, count in enumerate(counts):
                current[index] += count
        for path, counts in enum_delta.items():
            current = self._enum[path]
            for index, count in enumerate(counts):
                current[index] += count
        for path, delta in short_delta.items():
            current = self._short.setdefault(
                path, {"task": delta["task"], "empty_array": 0, "null": 0,
                       "states": [0, 0, 0]})
            current["empty_array"] += delta["empty_array"]
            current["null"] += delta["null"]
            for index, count in enumerate(delta["states"]):
                current["states"][index] += count

    def summary(self) -> dict:
        """Return a fresh diagnostic snapshot covering all 277 matrix fields.

        Returns:
            Mapping with ``fields`` keyed by every matrix path. Each field has
            its ``task``, ``rule``, ``qualification='pending'``,
            ``observed_state_counts`` for ``VALUE``/``NA``/``UNK``, an ``enum``
            list of ``{\"value\": candidate, \"count\": int}`` entries (empty
            when the matrix declares no enum), and ``unseen_enum`` listing
            zero-count candidates. Top-level ``observed_paths`` counts fields
            with at least one observed state, ``short_circuits`` counts total
            ancestor short-circuit events, ``short_circuit_details`` gives
            their per-path breakdown, and ``training_eligible`` is always
            ``False``.
        """
        fields = {}
        observed_paths = 0
        for path in sorted(self._matrix):
            entry = self._matrix[path]
            counts = self._states[path]
            if any(counts):
                observed_paths += 1
            enum_entries = []
            unseen = []
            if entry["enum"]:
                for candidate, count in zip(entry["enum"], self._enum[path], strict=True):
                    enum_entries.append({"value": candidate, "count": int(count)})
                    if not count:
                        unseen.append(candidate)
            fields[path] = {
                "task": entry["task"],
                "rule": entry["rule"],
                "qualification": "pending",
                "observed_state_counts": {
                    state: int(count)
                    for state, count in zip(_STATES, counts, strict=True)
                },
                "enum": enum_entries,
                "unseen_enum": unseen,
            }
        short_details = {}
        short_total = 0
        for path in sorted(self._short):
            record = self._short[path]
            total = record["empty_array"] + record["null"]
            short_total += total
            short_details[path] = {
                "task": record["task"],
                "empty_array": int(record["empty_array"]),
                "null": int(record["null"]),
                "observed_state_counts": {
                    state: int(count)
                    for state, count in zip(_STATES, record["states"], strict=True)
                },
            }
        return {
            "fields": fields,
            "observed_paths": observed_paths,
            "short_circuits": short_total,
            "short_circuit_details": short_details,
            "training_eligible": False,
        }
