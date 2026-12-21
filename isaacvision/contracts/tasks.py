"""Task data contracts for the IsaacVision frontend."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from .geometry import Box, CropSpec

__all__ = [
    "ModuleIssue",
    "RecognizedFragment",
    "TargetCandidate",
    "TargetRef",
    "TaskRequest",
    "TaskResult",
    "TaskRoute",
    "TaskStatus",
]


class TaskStatus(StrEnum):
    """Execution status of an intermediate recognition task.

    ``TaskStatus`` describes whether a task produced usable fragments and how
    the fusion stage should treat its contribution.

    Notes:
        * ``OK`` and ``PARTIAL`` results may carry fragments.
        * ``FAILED``, ``TIMEOUT``, and ``SKIPPED`` results carry no fragments;
          fusion treats missing scope as ``None``/missing, never as an empty
          array or a negative boolean by itself.

    Attributes:
        OK (str): Task completed and produced results for its declared scope.
        PARTIAL (str): Task produced valid fragments for part of its declared
            scope; uncovered fields are handled as missing.
        FAILED (str): Task could not produce usable fragments.
        TIMEOUT (str): Task did not finish within its deadline.
        SKIPPED (str): Task was not invoked or was skipped due to routing or a
            precondition.
    """

    OK = "ok"
    PARTIAL = "partial"
    FAILED = "failed"
    TIMEOUT = "timeout"
    SKIPPED = "skipped"


@dataclass(frozen=True, slots=True)
class TargetRef:
    """Frame-local reference to a detected target.

    ``TargetRef`` provides a temporary handle used to associate a detection
    candidate, route, crop, recognition fragment, and fusion result within one
    frame. Instances are immutable and can be shared read-only within the same
    frame.

    Notes:
        * ``target_id`` is unique only within the current frame. It is not a
          game-object identity and must not be carried across frames.
        * ``parent_target_id`` expresses an optional parent/child relation for
          nested or subordinate targets within the same frame.
        * Internal handles such as ``target_id`` and ``parent_target_id`` must
          not appear in the final output JSON.
        * This contract class does not perform runtime validation at
          construction; callers are responsible for enforcing these constraints
          before creating an instance.

    Attributes:
        target_id (str): Frame-local identifier of the target.
        parent_target_id (str | None): Optional frame-local identifier of the
            parent target for nested or subordinate targets; ``None`` means a
            top-level target with no parent relation.
    """

    target_id: str
    parent_target_id: str | None = None


@dataclass(frozen=True, slots=True)
class TargetCandidate:
    """Detected candidate target produced by the world detection stage.

    ``TargetCandidate`` associates a frame-local target reference with the
    visible bounding box and optional coarse detector label or mask produced
    by detection. Instances are immutable and can be shared read-only within
    the same frame.

    Notes:
        * ``box`` is a concrete ``frame_norm`` bounding box in the full input
          frame coordinate space; a candidate with no valid bounding box should
          not be emitted for cropping or routing.
        * ``detector_label`` is a coarse detection class and may be ``None``
          when the target is detected but its coarse class is unknown.
        * ``mask_ref`` is an optional internal handle for a visible mask and
          must not appear in the final output JSON.
        * Multiple tasks for the same target share the same ``target_ref``.
        * This contract class does not perform runtime validation at
          construction; callers are responsible for enforcing these constraints
          before creating an instance.

    Attributes:
        target_ref (TargetRef): Frame-local reference identifying this target.
        box (Box): Visible bounding box of the candidate in ``frame_norm``
            space relative to the complete input frame.
        detector_label (str | None): Optional coarse detector class label;
            ``None`` means the coarse class is unknown.
        mask_ref (str | None): Optional internal handle to a mask for the
            candidate; ``None`` means no mask is associated.
    """

    target_ref: TargetRef
    box: Box
    detector_label: str | None = None
    mask_ref: str | None = None


@dataclass(frozen=True, slots=True)
class TaskRoute:
    """Routing decision assigning a task to a target or non-target scope.

    ``TaskRoute`` describes a single task invocation produced by the routing
    stage, including its task type and optional crop/context specifications.
    Instances are immutable and can be shared read-only within the same frame.

    Notes:
        * One target may produce multiple ``TaskRoute`` entries; each route
          declares the input and output scope for its own task.
        * ``target_ref`` is ``None`` for non-target scopes such as HUD, room,
          or other global tasks.
        * ``route_id`` is an internal correlation handle for this frame and
          must not appear in the final output JSON.
        * ``crop_spec`` is ``None`` when the task does not need a crop-specific
          source region; otherwise it describes the crop, padding, and optional
          mask reference for the crop adapter.
        * ``context_refs`` lists optional allowed references to context or
          previously recognized information; a task must not depend on
          undeclared global state.
        * This contract class does not perform runtime validation at
          construction; callers are responsible for enforcing these constraints
          before creating an instance.

    Attributes:
        route_id (str): Frame-local identifier of this routing decision. It
            associates the route with its task execution and is not emitted in
            the final output.
        task_type (str): Identifier of the task contract to invoke.
        target_ref (TargetRef | None): Frame-local target reference associated
            with the route; ``None`` for non-target tasks.
        crop_spec (CropSpec | None): Optional crop description for the task's
            input preparation; ``None`` means no crop-specific specification.
        context_refs (tuple[str, ...]): Optional references to allowed context
            or previously recognized information. Defaults to an empty tuple.
    """

    route_id: str
    task_type: str
    target_ref: TargetRef | None = None
    crop_spec: CropSpec | None = None
    context_refs: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class TaskRequest:
    """Input envelope passed to one task module.

    ``TaskRequest`` binds a task invocation to its frame, request identity,
    task contract, and the inputs allowed for that invocation. Instances are
    immutable and can be shared read-only within the same frame.

    Notes:
        * ``frame_id`` must be the same capture-session frame identifier as the
          corresponding ``FrameInput`` and must be preserved unchanged through
          the task execution.
        * ``request_id`` is unique within the frame for one task invocation
          and is an internal correlation handle, not a final output field.
        * ``task_type`` identifies the task contract; ``contract_version``
          versions that task interface independently of the final output
          ``schema_version`` and is not emitted in final output.
        * ``inputs`` contains only declared input references for the task
          (such as image/crop/mask references, ``target_ref``, or external
          context references). A task must not depend on undeclared global
          state; callers should treat the mapping as read-only.
        * This contract class does not perform runtime validation at
          construction; callers are responsible for enforcing these constraints
          before creating an instance.

    Attributes:
        frame_id (int): Capture-session frame identifier of the frame being
            processed.
        request_id (str): Frame-local identifier for this task invocation.
        task_type (str): Identifier of the task contract being executed.
        inputs (Mapping[str, Any]): Declared input references allowed for this
            task invocation.
        contract_version (str): Version identifier of the task contract,
            independent of the final output schema version.
    """

    frame_id: int
    request_id: str
    task_type: str
    inputs: Mapping[str, Any]
    contract_version: str


@dataclass(frozen=True, slots=True)
class RecognizedFragment:
    """Recognized final-schema subtree or value for one target or scope.

    ``RecognizedFragment`` is the unit of recognition output submitted by a
    task module. It associates a complete payload subtree with its declared
    final-schema output path and, for object-level fields, the frame-local
    target reference. Instances are immutable and can be shared read-only
    within the same frame.

    Notes:
        * ``output_path`` is the final-schema field path or array-element path
          template owned by the task contract; paths not declared by the task
          contract must not be returned.
        * ``payload`` must use the same field names, types, and ``None``/JSON
          ``null`` semantics as the final schema at ``output_path``; it must be
          a complete subtree/value with required keys present, using ``None``
          for unknown values rather than missing keys.
        * ``target_ref`` is ``None`` for non-object fields (such as HUD or
          room scopes) and is an internal handle that must not appear in the
          final output JSON.
        * One target may produce multiple complementary fragments for
          different fields or subpaths; the fusion stage assembles them by
          ``target_ref`` and output path.
        * This contract class does not perform runtime validation at
          construction; callers and the fusion stage are responsible for
          enforcing these constraints.

    Attributes:
        output_path (str): Final-schema field path or array-element path
            template for this fragment.
        payload (Any): Complete JSON-compatible subtree or value conforming to
            the final schema at ``output_path``.
        target_ref (TargetRef | None): Frame-local target reference for an
            object-level fragment; ``None`` for non-object fields.
    """

    output_path: str
    payload: Any
    target_ref: TargetRef | None = None


@dataclass(frozen=True, slots=True)
class ModuleIssue:
    """Internal diagnostic issue emitted by a module.

    ``ModuleIssue`` records non-fatal or failure-related diagnostic details for
    internal observability. Instances are immutable and never represent final
    output fields.

    Notes:
        * Issues are internal diagnostics only and must not be emitted in the
          final output JSON or alter the final field ``None``/missing semantics.
        * ``details`` may hold additional structured diagnostic context and is
          optional; callers should treat it as read-only.
        * This contract class does not perform runtime validation at
          construction; callers are responsible for enforcing these constraints.

    Attributes:
        code (str): Short machine-readable issue code.
        message (str): Optional human-readable description; empty by default.
        details (Mapping[str, Any] | None): Optional structured diagnostic
            details; ``None`` means no additional details.
    """

    code: str
    message: str = ""
    details: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class TaskResult:
    """Result envelope returned by one task module.

    ``TaskResult`` reports the execution status of a task invocation, any
    recognized fragments produced for its declared scope, and optional internal
    diagnostics. Instances are immutable and can be shared read-only within the
    same frame.

    Notes:
        * ``request_id`` must match the corresponding ``TaskRequest`` and is an
          internal correlation handle that must not appear in final output.
        * ``OK`` and ``PARTIAL`` results may carry ``fragments``; ``FAILED``,
          ``TIMEOUT``, and ``SKIPPED`` results must carry an empty fragments
          tuple.
        * Missing or failed results are handled by fusion as missing scope and
          mapped to ``None``/JSON ``null``; they must not be converted to empty
          arrays, ``False``, or ``0`` automatically.
        * ``issues`` are internal diagnostics only and must not be emitted in
          final output.
        * This contract class does not perform runtime validation at
          construction; callers and the executor are responsible for enforcing
          these constraints.

    Attributes:
        request_id (str): Identifier of the task request that produced this
            result.
        status (TaskStatus): Execution status of the task.
        fragments (tuple[RecognizedFragment, ...]): Successful recognized field
            fragments; empty for non-success states and by default.
        issues (tuple[ModuleIssue, ...]): Optional internal diagnostic issues;
            empty by default.
    """

    request_id: str
    status: TaskStatus
    fragments: tuple[RecognizedFragment, ...] = ()
    issues: tuple[ModuleIssue, ...] = ()
