"""Hard per-frame checks for locally registered ``iv-source/1`` replay.

API version 1: local code constructs ``ReplayRegistry`` entries keyed by
backend ID/version, environment digest, origin and native dimensions. Each
entry requires an evidence validator, a fresh restore context factory, and
explicit task rules. Empty registry, unknown scope and missing task all
reject. There is no plugin discovery, package code loading, environment
approval from the input, or dataset publishing API.

``iter_replay_checks`` first verifies the complete pending source. For each
frame and requested task it performs two fresh restores and independently
instantiates the task labeler. Each native BGRA8 replay must equal capture
byte-for-byte; the trusted renderer exposes the stable source/primitive
inventory and must restore initial state before *each* render. Transparent
ablation preserves layer order and all other state. We compute the native
and iv480 RGB masks ourselves, with a one-LSB threshold, including groups
specified jointly by the labeler for indistinguishable overlap. Source
inventory, all exercised variants, masks, label JSON, and reasoned leaf
conclusions must agree across restores. Geometry cannot establish semantic
identity or completeness, including the completeness of a candidate set.
The common bounds per restore are 65,536 primitives and 8,192 render calls
including unchanged and group checks. Backends may impose lower limits
for their own commands and resources and must reject paths they cannot prove.

Trusted code must audit atomic acquisition, dependencies, command isolation,
candidate completeness, applicable leaves and schema/visual provenance for
its exact scope. That audit cannot be implemented by echoing bits in the
package. A ``ReplayCheck`` is evidence of these per-frame checks only; it
does not approve a rule, an environment, or any set for training.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import BinaryIO, Protocol

import numpy as np
import zstandard as zstd

from isaacvision.dataset import source, views

__all__ = [
    "RULE_PATTERN",
    "TASK_PATTERN",
    "DrawGroup",
    "DrawPrimitive",
    "LeafConclusion",
    "ReplayBackend",
    "ReplayCheck",
    "ReplayError",
    "ReplayEvidence",
    "ReplayPass",
    "ReplayRegistration",
    "ReplayRegistry",
    "RestoredFrame",
    "TaskDeclined",
    "TaskLabels",
    "TaskRule",
    "audit_presentations",
    "canonical_json",
    "compare_restores",
    "evidence_content",
    "evidence_factory",
    "iter_replay_checks",
    "sha256_digest",
    "validate_labels",
]

_MAX_VARIANTS = 8192
_MAX_COMPARISON_CACHE = 32 << 20
_MAX_COMPARISONS = 4 * _MAX_VARIANTS
_MAX_PRIMITIVES = 65536
_MAX_LABEL_BYTES = 32 * 1024 * 1024
_MAX_INPUT_BYTES = 32 * 1024 * 1024
RULE_PATTERN = re.compile(r"AL-[A-Z]+-[0-9]{2}")
TASK_PATTERN = re.compile(r"TG-[A-Z0-9]+(?:-[A-Z0-9]+)*")


class ReplayError(ValueError):
    """Record a fail-closed per-frame replay or task rejection.

    Notes:
        Operational details are carried by the original exception when present.

    Attributes:
        rule_id (str): Stable ``AL-*`` rule identifying the failed check.
        frame_uid (str | None): Bound frame, if known.
        detail (str): Human-readable reason for rejection.
    """

    def __init__(self, rule_id: str, detail: str, *, frame_uid: str | None = None):
        self.rule_id = rule_id
        self.frame_uid = frame_uid
        self.detail = detail
        prefix = f"{frame_uid} " if frame_uid is not None else ""
        super().__init__(f"{prefix}{rule_id}: {detail}")

    def for_frame(self, frame_uid: str) -> ReplayError:
        """Attach the checked UID while retaining the underlying diagnostic."""
        if self.frame_uid == frame_uid:
            return self
        failure = ReplayError(self.rule_id, self.detail, frame_uid=frame_uid)
        failure.__cause__ = self
        return failure


class TaskDeclined(ReplayError):
    """Signal a specific lack of visual evidence from a trusted task labeler.

    Notes:
        Local rejection requires an exact policy match and two identical
        restores. A renderer, screen gate or validator may never opt out.
        Ordinary replay errors are fatal even with the same rule and detail.

    Attributes:
        rule_id (str): Reviewed visual rule such as ``AL-ROOM-04``.
        detail (str): Exact reason identifying the unresolved visual case.
        frame_uid (str | None): Optional frame binding; None uses the active frame.
    """


@dataclass(frozen=True, slots=True)
class ReplayEvidence:
    """Read-only access contract for one atomically bound frame's evidence.

    Notes:
        Documents are independent copies for each restore. Treat them as
        read-only and untrusted. Resource handles are binary and read-only;
        open them in a ``with`` block during this frame. The resolver refuses
        undeclared resources, captured pixels, sibling frames and the index.

    Attributes:
        row (dict): Verified pending frame index row.
        environment (dict): Fingerprints to audit against the locked environment.
        observation (dict): Same-frame facts and offline candidates.
        snapshot (dict): Backend-versioned same-frame replay evidence.
        open_resource (Callable): Open one exact ``{path, sha256}`` reference
            declared in these documents, as a context manager.
    """

    row: dict
    environment: dict
    observation: dict
    snapshot: dict
    open_resource: Callable[[dict], AbstractContextManager[BinaryIO]]


@dataclass(frozen=True, slots=True)
class DrawPrimitive:
    """Stable per-frame primitive and its registered substitution handles.

    Notes:
        IDs are ASCII tokens. Source IDs refer to evidence the backend
        has audited; they are not labels or model inputs.

    Attributes:
        id (str): Unique primitive ID across all groups in this frame.
        source_id (str): Stable ID of the actual source of this primitive.
        replacements (tuple[str, ...]): Unique available replacement IDs;
            empty means no replacement is exposed for this primitive.
    """

    id: str
    source_id: str
    replacements: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class DrawGroup:
    """A stable draw group in an audited inventory.

    Notes:
        A group is used for transparent, layer-preserving ablation, including
        all the primitives it owns. Joint ablation uses multiple group IDs.

    Attributes:
        id (str): Unique ASCII ID matching an entry in the snapshot.
        primitives (tuple[DrawPrimitive, ...]): Nonempty ordered primitives.
    """

    id: str
    primitives: tuple[DrawPrimitive, ...]


class RestoredFrame(Protocol):
    """A fresh isolated restore of exactly one present.

    Notes:
        Each call to ``render`` starts from the same initial state, without
        advancing the game. The caller leaves either both operation arguments
        empty for unchanged replay, or passes one ablation group tuple, or
        one ``(primitive_id, replacement_id)``. Unsupported or unprovable
        operations must raise ``ReplayError``. Render returns native
        bottom-up BGRA8 bytes with no external overlays or instrumentation.
        The context manager returned by the backend owns all resources.
        An adapter supporting finer isolation may additionally expose
        ``render_without_primitives(ids: tuple[str, ...]) -> bytes``. Its
        argument contains only IDs from the registered primitive inventory.

    Attributes:
        None.
    """

    def inventory(self) -> tuple[DrawGroup, ...]:
        """Return an ordered, audited, complete source inventory."""

    def render(self, *, ablate: tuple[str, ...] = (),
               replace: tuple[str, str] | None = None) -> bytes:
        """Execute an unchanged or single-deviation replay of this present."""


class ReplayBackend(Protocol):
    """Trusted local adapter for a precisely scoped capture environment.

    Notes:
        Validation must substantiate the environment and frame binding, the
        complete dependency closure, source mapping and isolation of the
        required operations from versioned native evidence. Claims in JSON
        and copied final pixels do not demonstrate replay. Support only
        reviewed resource formats, and never execute package-provided host
        code. Use bounded native resources and deterministic cleanup.

    Attributes:
        None.
    """

    def validate_evidence(self, evidence: ReplayEvidence) -> None:
        """Raise ``ReplayError`` unless the required backend-specific proof exists."""

    def restore(self, evidence: ReplayEvidence) -> AbstractContextManager[RestoredFrame]:
        """Open a new independent context restored from the sealed snapshot."""


@dataclass(frozen=True, slots=True)
class LeafConclusion:
    """Rule and interpretation of one output leaf.

    Notes:
        ``VALUE`` requires a non-null label; ``NA`` and ``UNK`` require an
        explicit reason and null label. ``FAIL`` rejects the whole task.

    Attributes:
        state (str): ``VALUE``, ``NA``, ``UNK`` or ``FAIL``.
        rule_id (str): Stable applicable ``AL-*`` rule.
        reason (str | None): Nonblank explanation. Optional on ``VALUE``;
            required on ``NA`` and ``UNK``.
    """

    state: str
    rule_id: str
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class TaskLabels:
    """One independent task labeler's tentative output.

    Notes:
        The local task rule must validate these against the protocol and
        evidence. A terminal scalar/null or empty list has a conclusion.

    Attributes:
        labels (dict): Nonempty JSON object with this task's protocol labels.
        leaves (dict[str, LeafConclusion]): Leaf conclusions keyed by exact
            RFC 6901 JSON pointers into ``labels``.
    """

    labels: dict
    leaves: dict[str, LeafConclusion]


@dataclass(frozen=True, slots=True)
class TaskRule:
    """Local policy and independent labeling entry point for one task.

    Notes:
        ``validator`` uses the actual evidence to check schema/conditions,
        semantics, required visual proofs and complete applicable inventory,
        and raises on any gap. Its returned paths must be derived from the
        declared task and independently verified inventory and conditions,
        never by listing the labeler's keys or trusting package indicators.

    Attributes:
        new_labeler (Callable): Factory for a fresh callable
            ``(ReplayEvidence, ReplayPass) -> TaskLabels``.
        validator (Callable): ``(ReplayEvidence, ReplayPass, TaskLabels) ->
            frozenset[str]`` of all required conclusion paths.
    """

    new_labeler: Callable[[], Callable[[ReplayEvidence, ReplayPass], TaskLabels]]
    validator: Callable[[ReplayEvidence, ReplayPass, TaskLabels], frozenset[str]]


@dataclass(frozen=True, slots=True)
class ReplayRegistration:
    """Scope a trusted backend and its task rules to one locked configuration.

    Notes:
        Constructed by trusted application code, from independent validation
        of the environment and native dimensions. Never generated from an
        unverified package manifest or from synthetic success flags.

    Attributes:
        backend_id (str): ASCII adapter identifier.
        backend_version (str): Exact adapter/evidence contract version.
        environment_sha256 (str): Locked SHA-256 of ``environment.json``.
        origin (str): ``human`` or ``controlled``.
        width (int): Calibrated native width, positive.
        height (int): Calibrated native height, positive.
        backend (ReplayBackend): Locally installed trusted adapter.
        tasks (Mapping[str, TaskRule]): Trusted policy for each supported task
            group. Unlisted tasks are blocked.
    """

    backend_id: str
    backend_version: str
    environment_sha256: str
    origin: str
    width: int
    height: int
    backend: ReplayBackend
    tasks: Mapping[str, TaskRule]


class ReplayRegistry:
    """Immutable lookup of explicitly registered local replay backends.

    Notes:
        Keys cannot be duplicated. No entry is built in; an application
        without independently validated adapters must keep this empty.

    Attributes:
        None.
    """

    def __init__(self, entries: Iterable[ReplayRegistration] = ()):
        registrations = {}
        for entry in entries:
            if type(entry) is not ReplayRegistration:
                raise TypeError("expected a local ReplayRegistration")
            source.require_match(source.IDENTIFIER_PATTERN, entry.backend_id, "backend id")
            source.require_match(source.IDENTIFIER_PATTERN, entry.backend_version, "backend version")
            source.require_match(source.SHA256_PATTERN, entry.environment_sha256, "environment digest")
            if (entry.origin not in ("human", "controlled")
                    or not source.matches_aspect(entry.width, entry.height)
                    or entry.width > source.archive.MAX_DIMENSION
                    or entry.height > source.archive.MAX_DIMENSION
                    or entry.width * entry.height > source.archive.MAX_PIXELS):
                raise ValueError("invalid local replay scope")
            key = (entry.backend_id, entry.backend_version, entry.environment_sha256,
                   entry.origin, entry.width, entry.height)
            if key in registrations:
                raise ValueError("duplicate local replay scope")
            tasks = dict(entry.tasks)
            for task, rule in tasks.items():
                source.require_match(TASK_PATTERN, task, "task group")
                if (type(rule) is not TaskRule or not callable(rule.new_labeler)
                        or not callable(rule.validator)):
                    raise TypeError("expected a complete local TaskRule")
            if not callable(getattr(entry.backend, "restore", None)) or not callable(
                getattr(entry.backend, "validate_evidence", None)
            ):
                raise TypeError("backend must validate native evidence and restore independently")
            registrations[key] = (entry.backend, MappingProxyType(tasks))
        self._entries = MappingProxyType(registrations)

    def lookup(self, manifest: dict, row: dict):
        key = tuple(manifest[name] for name in (
            "backend_id", "backend_version", "environment_sha256", "origin",
        )) + (row["width"], row["height"])
        entry = self._entries.get(key)
        if entry is None:
            raise ReplayError("AL-CER-01", "no trusted replay adapter for this scope")
        return entry

    def select(self, manifest: dict, row: dict, task_group: str) -> tuple[ReplayBackend, TaskRule]:
        backend, tasks = self.lookup(manifest, row)
        rule = tasks.get(task_group)
        if rule is None:
            raise ReplayError("AL-CER-01", f"no trusted task rule for {task_group}")
        return backend, rule


@dataclass(frozen=True, slots=True)
class ReplayCheck:
    """Reproducible check summary for one pending frame/task.

    Notes:
        This is not a published record, a training permission, or a
        substitute for cross-sample coverage and consistency gates.

    Attributes:
        frame_uid (str): Bound global frame ID.
        task_group (str): Checked task group.
        pixels_sha256 (str): SHA-256 of the equal native BGRA8 outputs.
        replay_sha256 (str): SHA-256 of the ordered inventory and exercised
            commands, rendered bytes and ablation mask digests.
        label_sha256 (str): SHA-256 of normalized labels and conclusions.
        result (TaskLabels): Checked label values and leaf conclusions.
    """

    frame_uid: str
    task_group: str
    pixels_sha256: str
    replay_sha256: str
    label_sha256: str
    result: TaskLabels


def canonical_json(value: object) -> bytes:
    """Encode a JSON value in canonical UTF-8 bytes."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def sha256_digest(value: bytes) -> str:
    """Return the lowercase SHA-256 hex digest of bytes."""
    return hashlib.sha256(value).hexdigest()


def _identifier(pattern: re.Pattern, value: object, where: str, rule: str) -> None:
    if type(value) is not str or pattern.fullmatch(value) is None:
        raise ReplayError(rule, f"invalid {where}")


def _inventory(context: RestoredFrame, snapshot: dict) -> tuple[DrawGroup, ...]:
    groups = context.inventory()
    if type(groups) is not tuple or not groups or len(groups) > _MAX_VARIANTS:
        raise ReplayError("AL-ENU-01", "missing or oversized draw group inventory")
    group_ids, primitive_ids = set(), set()
    for group in groups:
        if type(group) is not DrawGroup or type(group.primitives) is not tuple or not group.primitives:
            raise ReplayError("AL-RPL-02", "group does not expose actual primitives")
        _identifier(source.IDENTIFIER_PATTERN, group.id, "draw group id", "AL-ENU-01")
        if group.id in group_ids:
            raise ReplayError("AL-ENU-01", "duplicate draw group")
        group_ids.add(group.id)
        for item in group.primitives:
            if type(item) is not DrawPrimitive or type(item.replacements) is not tuple:
                raise ReplayError("AL-RPL-02", "invalid primitive inventory")
            _identifier(source.IDENTIFIER_PATTERN, item.id, "primitive id", "AL-RPL-02")
            _identifier(source.TOKEN_PATTERN, item.source_id, "primitive source id", "AL-RPL-02")
            if item.id in primitive_ids or len(primitive_ids) >= _MAX_PRIMITIVES:
                raise ReplayError("AL-ENU-01", "duplicate or excessive primitive inventory")
            primitive_ids.add(item.id)
            if len(item.replacements) > _MAX_VARIANTS:
                raise ReplayError("AL-RPL-04", "excessive replacement inventory")
            for replacement in item.replacements:
                _identifier(source.IDENTIFIER_PATTERN, replacement, "replacement id", "AL-RPL-04")
            if len(set(item.replacements)) != len(item.replacements):
                raise ReplayError("AL-RPL-04", "duplicate replacement id")
    if group_ids != {entry["id"] for entry in snapshot["draw_groups"]}:
        raise ReplayError("AL-ENU-01", "restored draw groups differ from snapshot inventory")
    return groups


class ReplayPass:
    """Checked single-restore rendering operations for a trusted task labeler.

    Notes:
        Masks have top-left origin and exactly the native and iv480 grids.
        A zero mask alone never proves absence. To test candidates, compare
        their complete ``iv480`` render via the exact model crop/context
        transform; the caller must independently prove candidate completeness.
        A resource budget caps render calls. Instances are owned by the
        verifier and are usable only while the restore context is active.

    Attributes:
        inventory (tuple[DrawGroup, ...]): Audited, stable source mapping.
        model_rgb (bytes): Top-down 854×480 RGB8 of the unchanged replay.
        width (int): Native frame width.
        height (int): Native frame height.
    """

    def __init__(self, context: RestoredFrame, frame: ReplayEvidence, captured: bytes):
        self.width, self.height = frame.row["width"], frame.row["height"]
        self.inventory = _inventory(context, frame.snapshot)
        self._groups = {group.id for group in self.inventory}
        self._primitives = {item.id: frozenset(item.replacements)
                            for group in self.inventory for item in group.primitives}
        self._context = context
        self._frame = frame
        self._role = None
        self._scenes = {}
        self._transcript: dict[tuple, tuple[str, ...]] = {}
        self._task_trace = None
        self._comparison_cache: dict[tuple[str, str], bytes] = {}
        self._cache_bytes = self._comparisons = 0
        self._render_count = 0
        self._base = self._render()
        if self._base != captured:
            raise ReplayError("AL-RPL-01", "unchanged native BGRA8 differs from capture")
        self.model_rgb = views.iv480(self._base, self.width, self.height)

    def _render(self, *, ablate=(), replace=None, primitives=()) -> bytes:
        self._render_count += 1
        if self._render_count > _MAX_VARIANTS:
            raise ReplayError("AL-RPL-02", "replay operation budget exceeded")
        try:
            if primitives:
                isolate = getattr(self._context, "render_without_primitives", None)
                if not callable(isolate):
                    raise ReplayError("AL-RPL-02", "primitive ablation unsupported by this adapter")
                rendered = isolate(primitives)
            else:
                rendered = self._context.render(ablate=ablate, replace=replace)
        except TaskDeclined as exc:
            raise ReplayError("AL-RPL-02", f"adapter attempted task rejection: {exc}") from exc
        if type(rendered) is not bytes or len(rendered) != self.width * self.height * 4:
            raise ReplayError("AL-RPL-01", "renderer did not return a complete native BGRA8 buffer")
        return rendered

    def _record(self, request: tuple, evidence: tuple[str, ...]) -> None:
        if self._transcript.setdefault(request, evidence) != evidence:
            raise ReplayError("AL-REP-01", "the same replay operation changed within one restore")
        if self._task_trace is not None:
            self._task_trace.update(canonical_json(request))

    def scene_proof(self, frame: ReplayEvidence, measure: Callable) -> dict:
        """Share one complete scene measurement within a restore and role.

        ``measure(frame, replay)`` must be the same local function throughout.
        The first validator remeasures the scene independently. Each subsequent
        use gets its own copy and is recorded in the requesting task's proof.
        Nothing is shared across restores or with diagnostic inspectors.
        """
        if frame is not self._frame or self._role not in ("label", "validate"):
            raise ReplayError("AL-FRM-01", "unbound scene measurement")
        if any(entry[0] is not measure for entry in self._scenes.values()):
            raise ReplayError("AL-REP-01", "changed scene measurement function")
        if self._role not in self._scenes:
            result = measure(frame, self)
            raw = canonical_json(result)
            if type(result) is not dict or not result or len(raw) > _MAX_LABEL_BYTES:
                raise ReplayError("AL-ENU-01", "invalid shared scene evidence")
            self._scenes[self._role] = measure, copy.deepcopy(result), sha256_digest(raw)
        _, proof, checksum = self._scenes[self._role]
        self._record(("scene",), (checksum,))
        return copy.deepcopy(proof)

    def ablate(self, *group_ids: str) -> tuple[np.ndarray, np.ndarray]:
        """Return raw/model RGB contribution masks for a nonempty group selection."""
        if (not group_ids or any(type(key) is not str or key not in self._groups for key in group_ids)
                or len(set(group_ids)) != len(group_ids)):
            raise ReplayError("AL-RPL-02", "unknown, empty or repeated ablation group")
        groups = tuple(sorted(group_ids))
        return self._masks(("ablate", *groups), self._render(ablate=groups))

    def ablate_primitives(self, *primitive_ids: str) -> tuple[np.ndarray, np.ndarray]:
        """Remove a checked subset of primitives, e.g. every layer of one batched door."""
        return self._without_primitives(primitive_ids)[1]

    def without_primitives_rgb(self, *primitive_ids: str) -> bytes:
        """Return the exact iv480 background of the same audited primitive ablation."""
        variant, _ = self._without_primitives(primitive_ids)
        return views.iv480(variant, self.width, self.height)

    def _without_primitives(self, primitive_ids):
        if (not primitive_ids or any(type(p) is not str or p not in self._primitives for p in primitive_ids)
                or len(set(primitive_ids)) != len(primitive_ids)):
            raise ReplayError("AL-RPL-02", "unknown, empty or repeated primitive IDs")
        ids = tuple(sorted(primitive_ids))
        variant = self._render(primitives=ids)
        return variant, self._masks(("primitives", *ids), variant)

    def _masks(self, request, variant):
        masks = views.ablation_masks(self._base, variant, self.width, self.height)
        self._record(request, (sha256_digest(variant), *(sha256_digest(mask.tobytes()) for mask in masks)))
        return masks

    def candidate_rgb(self, primitive_id: str, replacement_id: str) -> bytes:
        """Render a declared replacement and return its full-frame iv480 RGB8."""
        if (type(primitive_id) is not str or type(replacement_id) is not str
                or replacement_id not in self._primitives.get(primitive_id, ())):
            raise ReplayError("AL-RPL-04", "unknown frame-local candidate replacement")
        edit = (primitive_id, replacement_id)
        variant = self._render(replace=edit)
        rgb = views.iv480(variant, self.width, self.height)
        self._record(("replace", *edit), (sha256_digest(variant), sha256_digest(rgb)))
        return rgb

    def _comparison_rgb(self, primitive: str, replacement: str) -> bytes:
        # Within this restore only, keep lossless iv480 differences. A fresh
        # transform and exact comparison are still required by each caller;
        # input IDs and baseline crops alone cannot identify a transform.
        self._comparisons += 1
        if self._comparisons > _MAX_COMPARISONS:
            raise ReplayError("AL-RPL-02", "candidate comparison budget exceeded")
        key = primitive, replacement
        compressed = self._comparison_cache.get(key)
        base = np.frombuffer(self.model_rgb, dtype=np.uint8)
        if compressed is not None:
            delta = zstd.ZstdDecompressor().decompress(compressed, max_output_size=base.size)
            rgb = (base ^ np.frombuffer(delta, dtype=np.uint8)).tobytes()
            request = ("replace", *key)
            evidence = self._transcript[request]
            if sha256_digest(rgb) != evidence[1]:
                raise ReplayError("AL-REP-01", "cached comparison differs from rendered pixels")
            # A cache hit exercises the same replacement on this task's input.
            self._record(request, evidence)
            return rgb
        rgb = self.candidate_rgb(*key)
        if self._cache_bytes < _MAX_COMPARISON_CACHE:
            delta = base ^ np.frombuffer(rgb, dtype=np.uint8)
            compressed = zstd.ZstdCompressor(level=1).compress(delta)
            if self._cache_bytes + len(compressed) <= _MAX_COMPARISON_CACHE:
                self._comparison_cache[key] = compressed
                self._cache_bytes += len(compressed)
        return rgb

    def matching_candidates(self, primitive_id: str, input_id: str,
                            model_input: Callable[[bytes], bytes]) -> tuple[str, ...]:
        """Compare all declared variants on the complete serialized model input.

        ``input_id`` identifies the frame-local route/input in the transcript.
        ``model_input`` applies that locked route's transform/crop and includes
        only the context actually supplied to that model. Scope and
        completeness of the replacement inventory must be proven externally
        by the local rule. Up to 32 MiB of lossless rendered differences can
        be reused within one restore; at most 32,768 candidates are compared.
        Zero exact matches rejects; multiple matches keep all IDs for that
        rule to resolve under the protocol.
        """
        _identifier(source.TOKEN_PATTERN, input_id, "model input id", "AL-RPL-04")
        if type(primitive_id) is not str or not self._primitives.get(primitive_id):
            raise ReplayError("AL-RPL-04", "primitive has no replacement candidates")

        def encode(rgb: bytes) -> bytes:
            payload = model_input(rgb)
            if type(payload) is not bytes or not 0 < len(payload) <= _MAX_INPUT_BYTES:
                raise ReplayError("AL-RPL-04", "missing or excessive complete model input")
            return payload

        original = encode(self.model_rgb)
        original_hash = sha256_digest(original)
        matches = []
        for replacement in sorted(self._primitives[primitive_id]):
            candidate = encode(self._comparison_rgb(primitive_id, replacement))
            self._record(("input", input_id, primitive_id, replacement),
                         (original_hash, sha256_digest(candidate)))
            if original == candidate:
                matches.append(replacement)
        if not matches:
            raise ReplayError("AL-RPL-04", "no replacement exactly matches the complete model input")
        return tuple(matches)

    def _finish(self) -> str:
        if self._render() != self._base:
            raise ReplayError("AL-REP-01", "render edits changed the unchanged replay")
        packed = [[group.id, [[item.id, item.source_id, item.replacements]
                              for item in group.primitives]] for group in self.inventory]
        proof = [packed, sorted(self._transcript.items())]
        if self._task_trace is not None:
            proof.append(self._task_trace.hexdigest())
        return sha256_digest(canonical_json(proof))


def _json_leaves(value: object, pointer: str = "") -> Iterator[str]:
    if type(value) is dict and value:
        for key, child in value.items():
            if type(key) is not str:
                raise ReplayError("AL-LBL-01", "label JSON keys must be strings")
            escaped = key.replace("~", "~0").replace("/", "~1")
            yield from _json_leaves(child, pointer + "/" + escaped)
    elif type(value) is list and value:
        for index, child in enumerate(value):
            yield from _json_leaves(child, f"{pointer}/{index}")
    elif type(value) in (str, int, float, bool, list, type(None)):
        yield pointer
    else:
        raise ReplayError("AL-LBL-01", f"invalid or empty label structure at {pointer}")


def validate_labels(result: TaskLabels, expected: frozenset[str]) -> str:
    """Validate task labels and conclusions, returning their canonical digest."""
    if (type(result) is not TaskLabels or type(result.labels) is not dict or not result.labels
            or type(result.leaves) is not dict or type(expected) is not frozenset or not expected):
        raise ReplayError("AL-LBL-01", "missing task output or required leaf set")
    observed = set(_json_leaves(result.labels))
    if observed != expected or result.leaves.keys() != expected:
        raise ReplayError("AL-LBL-01", "missing or extra task label or conclusion")
    encoded = {}
    for pointer, leaf in result.leaves.items():
        if type(leaf) is not LeafConclusion or leaf.state not in ("VALUE", "NA", "UNK", "FAIL"):
            raise ReplayError("AL-LBL-02", f"invalid leaf conclusion at {pointer}")
        _identifier(RULE_PATTERN, leaf.rule_id, "leaf rule id", "AL-LBL-02")
        if leaf.state == "FAIL":
            raise ReplayError(leaf.rule_id, f"failed required leaf {pointer}")
        if leaf.reason is not None and (type(leaf.reason) is not str or not leaf.reason.strip()):
            raise ReplayError("AL-LBL-02", f"invalid conclusion reason at {pointer}")
        value = result.labels
        for segment in pointer[1:].split("/"):
            segment = segment.replace("~1", "/").replace("~0", "~")
            value = value[int(segment)] if type(value) is list else value[segment]
        if (leaf.state == "VALUE") != (value is not None) or (value is None and leaf.reason is None):
            raise ReplayError("AL-LBL-02", f"value, null, or missing reason conflicts at {pointer}")
        encoded[pointer] = [leaf.state, leaf.rule_id, leaf.reason]
    raw = canonical_json([result.labels, encoded])
    if len(raw) > _MAX_LABEL_BYTES:
        raise ReplayError("AL-LBL-01", "normalized task labels exceed size limit")
    return sha256_digest(raw)


@contextmanager
def evidence_factory(package, row, environment, observation, snapshot):
    """Yield a factory for sealed evidence bound to the frame's declared resources."""
    allowed = {}
    for doc in (environment, observation, snapshot):
        allowed.update(package.references(doc, "replay evidence"))
    active = True

    @contextmanager
    def open_resource(ref):
        if (not active or type(ref) is not dict or type(ref.get("path")) is not str
                or type(ref.get("sha256")) is not str
                or allowed.get(ref["path"]) != ref["sha256"]):
            raise ReplayError("AL-SYS-02", "resource not declared in this frame's evidence")
        with package.open_resource(ref["path"], ref["sha256"]) as stream:
            yield stream

    def create():
        return ReplayEvidence(*copy.deepcopy((row, environment, observation, snapshot)),
                              open_resource)

    try:
        yield create
    finally:
        active = False


def evidence_content(evidence: ReplayEvidence) -> bytes:
    """Return canonical sealed bytes of one replay evidence snapshot."""
    return canonical_json([evidence.row, evidence.environment, evidence.observation, evidence.snapshot])


@contextmanager
def _restores(backend, create_evidence):
    left, right = create_evidence(), create_evidence()
    sealed = evidence_content(left)
    for bound in (left, right):
        if backend.validate_evidence(bound) is not None:
            raise ReplayError("AL-CER-01", "adapter evidence validation must raise on rejection")
        if evidence_content(bound) != sealed:
            raise ReplayError("AL-FRM-01", "backend modified sealed frame evidence")
    with backend.restore(left) as first, backend.restore(right) as second:
        if first is second:
            raise ReplayError("AL-REP-01", "reused restore context")
        yield ((first, left), (second, right)), sealed


def _measure_tasks(rules, previous, bound, replay, sealed, rejections, screen):
    """Evaluate a frame in one restore, keeping declines separate from labels."""
    results, hashes, declined = {}, {}, {}
    # A frame-wide set of distinct operations loses attribution when two
    # tasks swap requests. Also bind order, repetition and validator calls.
    replay._task_trace = hashlib.sha256()
    for task, rule in rules.items():
        label = rule.new_labeler()
        if previous.get(task) is label:
            raise ReplayError("AL-REP-01", "reused task labeler")
        previous[task] = label
        replay._role = "label"
        replay._task_trace.update(canonical_json(["label", task]))
        try:
            result = label(bound, replay)
        except TaskDeclined as exc:
            # Only a specifically reviewed lack of visual evidence in the
            # labeler can be local. Adapter, validator and leaf failures abort.
            reason = exc.rule_id, exc.detail
            if (task == screen or (task, *reason) not in rejections
                    or exc.frame_uid not in (None, bound.row["frame_uid"])):
                raise
            declined[task] = reason
        else:
            replay._role = "validate"
            replay._task_trace.update(canonical_json(["validate", task]))
            expected = rule.validator(bound, replay, copy.deepcopy(result))
            hashes[task] = validate_labels(result, expected)
            if task == screen and result.labels.get("screen", {}).get("playable") is not True:
                raise ReplayError("AL-SCR-01", "screen gate did not establish playable")
            results[task] = copy.deepcopy(result)
        replay._role = None
        if evidence_content(bound) != sealed:
            raise ReplayError("AL-FRM-01", "replay or labeler modified sealed frame evidence")
    return hashes, declined, results


def compare_restores(backend, rules, create_evidence, captured, *, rejections=frozenset(), screen=None):
    """Measure rules in two independent restores and require identical proofs."""
    passes, previous = [], {}
    with _restores(backend, create_evidence) as (contexts, sealed):
        for context, bound in contexts:
            if evidence_content(bound) != sealed:
                raise ReplayError("AL-FRM-01", "restore modified sealed frame evidence")
            replay = ReplayPass(context, bound, captured)
            for group in replay.inventory:
                replay.ablate(group.id)
            measured = _measure_tasks(rules, previous, bound, replay, sealed, rejections, screen)
            passes.append((replay._finish(), *measured))
            if evidence_content(bound) != sealed:
                raise ReplayError("AL-FRM-01", "renderer modified sealed frame evidence")
    if len(passes) != 2 or passes[0][:3] != passes[1][:3]:
        raise ReplayError("AL-REP-01", "independent inventory, attribution or label conclusions differ")
    return passes[0]


def audit_presentations(root: Path, registry: ReplayRegistry, inspect: Callable) -> Iterator[dict]:
    """Compare two independent attribution passes, without accepting any labels.

    ``inspect(evidence, replay_pass)`` is local code returning a diagnostic JSON
    object. The inventory and each unchanged, ablated and substituted rendering
    are also compared independently of this report. This cannot issue ReplayChecks.
    """
    if type(registry) is not ReplayRegistry or not callable(inspect):
        raise TypeError("expected a local replay registry and evidence inspector")
    with source.verified_source(root) as (package, manifest, environment, blocks):
        for row, captured, observation, snapshot in source.iter_records(package, manifest, blocks):
            backend, _ = registry.lookup(manifest, row)
            passes = []
            with evidence_factory(package, row, environment, observation, snapshot) as create, _restores(backend, create) as (contexts, sealed):
                for context, bound in contexts:
                    checked = ReplayPass(context, bound, captured)
                    report = inspect(bound, checked)
                    if (type(report) is not dict or evidence_content(bound) != sealed
                            or len(canonical_json(report)) > _MAX_LABEL_BYTES):
                        raise ReplayError("AL-FRM-01", "invalid audit or mutated evidence")
                    passes.append((checked._finish(), canonical_json(report)))
            if passes[0] != passes[1]:
                raise ReplayError("AL-REP-01", "independent attribution passes differ",
                                  frame_uid=row["frame_uid"])
            yield {"frame_uid": row["frame_uid"], "replay_sha256": passes[0][0],
                   "diagnostics": json.loads(passes[0][1]), "training_eligible": False}
        package.inventory()


def _check(package, manifest, environment, row, captured, observation, snapshot, registry, task):
    backend, rule = registry.select(manifest, row, task)
    with evidence_factory(package, row, environment, observation, snapshot) as create:
        replay_hash, hashes, _, results = compare_restores(backend, {task: rule}, create, captured)
    return ReplayCheck(row["frame_uid"], task, sha256_digest(captured), replay_hash, hashes[task], results[task])


def iter_replay_checks(
    root: Path, registry: ReplayRegistry, task_group: str,
) -> Iterator[ReplayCheck | ReplayError]:
    """Stream per-frame hard-check results or explicit rejections for a local task.

    A structurally invalid source raises ``SourceError`` before yielding
    anything. A frame-specific backend/rule rejection is returned as a
    ``ReplayError`` with its UID. Only a local registry may supply code
    and scope. The operation does not write to the package or publish it.
    """
    if type(registry) is not ReplayRegistry:
        raise TypeError("expected a locally constructed ReplayRegistry")
    source.require_match(TASK_PATTERN, task_group, "task group")
    with source.verified_source(root) as (package, manifest, environment, blocks):
        for row, captured, observation, snapshot in source.iter_records(package, manifest, blocks):
            try:
                result = _check(package, manifest, environment, row, captured, observation, snapshot,
                                registry, task_group)
            except ReplayError as exc:
                result = exc.for_frame(row["frame_uid"])
            except source.SourceError:
                raise
            except (OSError, ValueError, TypeError, RecursionError) as exc:
                result = ReplayError("AL-CER-01", str(exc), frame_uid=row["frame_uid"])
                result.__cause__ = exc
            yield result
        package.inventory()
