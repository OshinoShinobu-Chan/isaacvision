"""Per-split condition coverage gaps with same-frame value deduplication.

This module only reports diagnostic observations from already checked task
outcomes. It does not certify labels, training eligibility, legal reachability
or exclusion of any condition.
"""

from __future__ import annotations

from . import observations
from .domains import field_matrix

_SPLITS = ("train", "val", "test", "targeted")
_DEFAULT_SPLIT = "targeted"
_MAX_FRAMES = 100_000
_MAX_FRAME_LEAVES = observations.MAX_FRAME_LEAVES
_FIELDS = 277
_TASKS = 23
_IGNORED_TASKS = frozenset(("TG-B-WORLD",))
_IGNORED_PREFIX = "TG-D-"


class ConditionGaps:
    """Accumulate per-split condition hits and training gaps from checked tasks.

    The accumulator is derived from ``domains.field_matrix()`` and reuses the
    validation path of ``FieldObservations``. For every enumerated field it
    records how many frames in each split contained each enum candidate, with
    the same field and candidate counted at most once per frame. For fields
    without fixed enum candidates it records only the number of contributing
    frames; arbitrary high-cardinality values are never stored. It is intended
    to complement ``FieldObservations.summary()`` by deduplicating repeated
    values within one frame and separating train/val/test/targeted gaps.

    Notes:
        Observations are diagnostic only. Every summary keeps
        ``training_eligible=False`` and every field keeps
        ``qualification='pending'``. Ignored tasks (``TG-B-WORLD`` and
        ``TG-D-*``) and non-checked outcomes never contribute hits. Empty
        arrays, ``NA``/``UNK`` leaves and parent short-circuits never count as
        hits. ``add`` validates and stages the complete frame with the shared
        ``FieldObservations`` rules before committing, so a rejected frame
        leaves all prior totals unchanged and never mutates the input. Updated
        values in ``train`` are independent from ``targeted``; targeted hits
        never fill a train gap. ``summary()`` returns a fresh JSON-serializable
        snapshot that does not share mutable state with the accumulator.

    Attributes:
        None.
    """

    def __init__(self):
        """Load the pinned field matrix and initialize bounded per-split counters."""
        matrix = field_matrix()
        if type(matrix) is not dict or len(matrix) != _FIELDS:
            raise ValueError("field matrix does not cover the pinned protocol")
        self._validator = observations.FieldObservations()
        self._matrix: dict[str, dict] = {}
        for path, entry in matrix.items():
            if type(path) is not str or type(entry) is not dict:
                raise ValueError("invalid field matrix entry")
            task, rule, enum = entry.get("task"), entry.get("rule"), entry.get("enum")
            if (type(task) is not str or type(rule) is not str
                    or type(enum) is not list or entry.get("qualification") != "pending"):
                raise ValueError("invalid field matrix entry")
            self._matrix[path] = {"task": task, "rule": rule, "enum": tuple(enum)}
        self._tasks = {entry["task"] for entry in self._matrix.values()}
        if len(self._tasks) != _TASKS:
            raise ValueError("field matrix does not cover 23 protocol task groups")
        self._total_frames = 0
        self._split_frames = {split: 0 for split in _SPLITS}
        self._field_frames = {
            split: {path: 0 for path in self._matrix} for split in _SPLITS
        }
        self._enum_frames = {
            split: {
                path: [0] * len(entry["enum"])
                for path, entry in self._matrix.items()
            }
            for split in _SPLITS
        }

    def add(self, outcomes: dict, *, split: str = _DEFAULT_SPLIT) -> None:
        """Validate and consume one frame of checked task outcomes for a split.

        Args:
            outcomes: Mapping from task group identifier to raw task outcome
                from ``audit._audit_frame`` that has already passed task
                validation. ``TG-B-WORLD`` and ``TG-D-*`` entries are ignored,
                as are blocked or rejected outcomes of protocol task groups.
            split: One of ``train``, ``val``, ``test`` or ``targeted``.
                Defaults to ``targeted``.

        Raises:
            ValueError: If the split, mapping shape, task identifier, outcome
                status, field path, task group ownership, rule identifier,
                enum value, JSON type, schema array/scalar shape, duplicate
                terminal or bounded accounting limit is invalid.
            ReplayError: If the leaf records fail the shared replay label
                validation, including a ``FAIL`` conclusion or digest mismatch.
        """
        if type(split) is not str or split not in _SPLITS:
            raise ValueError(f"unknown condition gap split: {split!r}")
        if type(outcomes) is not dict or not outcomes:
            raise ValueError("frame tasks must be a nonempty mapping")
        if self._total_frames >= _MAX_FRAMES:
            raise ValueError("condition gaps frame limit exceeded")

        state_delta: dict[str, list[int]] = {}
        enum_delta: dict[str, list[int]] = {}
        short_delta: dict[str, dict] = {}
        field_hits: set[str] = set()
        enum_hits: dict[str, set[int]] = {}
        total_leaves = 0
        for task, outcome in outcomes.items():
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
            labels, leaves = observations.checked_labels(
                outcome, max_leaves=_MAX_FRAME_LEAVES)
            total_leaves += len(leaves)
            if total_leaves > _MAX_FRAME_LEAVES:
                raise ValueError("excessive leaf records in one frame")
            task_hits: list[tuple[str, int | None]] = []
            self._validator.stage_checked_task(
                task, labels, leaves, state_delta, enum_delta, short_delta,
                hits=task_hits)
            for path, candidate_index in task_hits:
                field_hits.add(path)
                if candidate_index is not None:
                    enum_hits.setdefault(path, set()).add(candidate_index)

        self._total_frames += 1
        self._split_frames[split] += 1
        split_field_frames = self._field_frames[split]
        for path in field_hits:
            split_field_frames[path] += 1
        split_enum_frames = self._enum_frames[split]
        for path, indices in enum_hits.items():
            counts = split_enum_frames[path]
            for index in indices:
                counts[index] += 1

    def summary(self) -> dict:
        """Return a fresh JSON-serializable diagnostic snapshot.

        Returns:
            Mapping with ``splits`` covering ``train``, ``val``, ``test`` and
            ``targeted``. Every split contains its validated ``frames`` count,
            an ``observed_fields``/``unobserved_fields``/``gap_fields`` summary
            and ``fields`` keyed by all 277 matrix paths. Each field records
            its task, rule, ``qualification='pending'``, ``kind`` (``enum`` or
            ``non_enum``), contributing ``observed_frames``, per-candidate
            ``enum`` entries with ``value``/``frames``/``observed`` (empty for
            non-enum fields), ``unseen_enum`` candidate gaps, and a ``gap``
            boolean (any unseen enum candidate, or no frame for non-enum).
            Top-level ``training_gaps`` lists enum values and non-enum fields
            with zero contributing train frames; ``targeted_hits_without_train``
            lists the subset that has targeted hits despite that train gap.
            ``training_eligible`` is always ``False``.
        """
        splits: dict[str, dict] = {}
        for split in _SPLITS:
            fields: dict[str, dict] = {}
            observed_fields = 0
            unobserved_fields = 0
            gap_fields = 0
            enum_value_gaps = 0
            for path in sorted(self._matrix):
                entry = self._matrix[path]
                candidates = entry["enum"]
                frames = int(self._field_frames[split][path])
                if frames:
                    observed_fields += 1
                else:
                    unobserved_fields += 1
                enum_entries = []
                unseen = []
                if candidates:
                    for candidate, count in zip(
                            candidates, self._enum_frames[split][path], strict=True):
                        observed = bool(count)
                        enum_entries.append({
                            "value": candidate,
                            "frames": int(count),
                            "observed": observed,
                        })
                        if not observed:
                            unseen.append(candidate)
                    enum_value_gaps += len(unseen)
                    gap = bool(unseen)
                else:
                    gap = frames == 0
                if gap:
                    gap_fields += 1
                fields[path] = {
                    "task": entry["task"],
                    "rule": entry["rule"],
                    "qualification": "pending",
                    "kind": "enum" if candidates else "non_enum",
                    "observed_frames": frames,
                    "enum": enum_entries,
                    "unseen_enum": unseen,
                    "gap": gap,
                }
            splits[split] = {
                "frames": int(self._split_frames[split]),
                "fields": fields,
                "observed_fields": observed_fields,
                "unobserved_fields": unobserved_fields,
                "gap_fields": gap_fields,
                "enum_value_gaps": enum_value_gaps,
            }

        training_gaps = {"enum": [], "non_enum": []}
        targeted_without_train = {"enum": [], "non_enum": []}
        for path in sorted(self._matrix):
            entry = self._matrix[path]
            if entry["enum"]:
                train_counts = self._enum_frames["train"][path]
                targeted_counts = self._enum_frames["targeted"][path]
                for index, candidate in enumerate(entry["enum"]):
                    if train_counts[index] != 0:
                        continue
                    training_gaps["enum"].append({
                        "field": path,
                        "task": entry["task"],
                        "rule": entry["rule"],
                        "value": candidate,
                    })
                    if targeted_counts[index] != 0:
                        targeted_without_train["enum"].append({
                            "field": path,
                            "task": entry["task"],
                            "rule": entry["rule"],
                            "value": candidate,
                        })
            elif self._field_frames["train"][path] == 0:
                training_gaps["non_enum"].append({
                    "field": path,
                    "task": entry["task"],
                    "rule": entry["rule"],
                })
                if self._field_frames["targeted"][path] != 0:
                    targeted_without_train["non_enum"].append({
                        "field": path,
                        "task": entry["task"],
                        "rule": entry["rule"],
                    })

        return {
            "splits": splits,
            "training_gaps": training_gaps,
            "targeted_hits_without_train": targeted_without_train,
            "frames": int(self._total_frames),
            "training_eligible": False,
        }
