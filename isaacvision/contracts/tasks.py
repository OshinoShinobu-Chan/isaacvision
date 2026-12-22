"""Task data contracts.

All dataclasses are frozen and not runtime-validated; callers enforce
constraints before construction, and internal handles must not appear in final
output JSON. Missing/failed fusion scope maps to ``None``/missing, never to an
empty array or a negative boolean.
"""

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

    Notes:
        * ``OK``/``PARTIAL`` may carry fragments; other statuses never do.
          Missing scope is not inferred as an empty array or ``False``.

    Attributes:
        OK (str): Completed its declared scope.
        PARTIAL (str): Produced partial scope; uncovered fields are missing.
        FAILED (str): Produced no usable fragments.
        TIMEOUT (str): Exceeded its deadline.
        SKIPPED (str): Not invoked or skipped by routing/precondition.
    """

    OK = "ok"
    PARTIAL = "partial"
    FAILED = "failed"
    TIMEOUT = "timeout"
    SKIPPED = "skipped"


@dataclass(frozen=True, slots=True)
class TargetRef:
    """Frame-local reference to a detected target.

    Notes:
        * ``target_id`` is unique only within one frame and is not a game-object
          identity; ``parent_target_id`` links a nested child in the same frame.

    Attributes:
        target_id (str): Frame-local target identifier.
        parent_target_id (str | None): Optional parent target ID; ``None`` means
            top-level with no parent.
    """

    target_id: str
    parent_target_id: str | None = None


@dataclass(frozen=True, slots=True)
class TargetCandidate:
    """Detected candidate target produced by the world detection stage.

    Notes:
        * Multiple tasks for one target share ``target_ref``. World detection
          candidates must satisfy ``WorldDetectionResult`` candidate rules.

    Attributes:
        target_ref (TargetRef): Frame-local target reference.
        box (Box): Visible candidate box in ``frame_norm`` space.
        detector_label (str | None): Coarse class (``WorldLabel`` value or
            legacy string); ``None`` means unknown.
        mask_ref (str | None): Internal mask handle; ``None`` no mask; not emitted.
        score (float | None): Finite ordering confidence in ``[0, 1]``, not a
            calibrated probability; scores target existence when
            ``detector_label`` is ``None``. ``None`` is legacy-only; world
            detection must populate it.
    """

    target_ref: TargetRef
    box: Box
    detector_label: str | None = None
    mask_ref: str | None = None
    score: float | None = None


@dataclass(frozen=True, slots=True)
class TaskRoute:
    """Routing decision assigning a task to a target or non-target scope.

    Notes:
        * One target may produce multiple routes. ``target_ref`` is ``None`` for
          non-target scopes (e.g. HUD, room, global); tasks must not depend on
          undeclared global state.

    Attributes:
        route_id (str): Frame-local internal routing handle; not emitted.
        task_type (str): Task contract identifier to invoke.
        target_ref (TargetRef | None): Associated target; ``None`` non-target task.
        crop_spec (CropSpec | None): Optional crop setup; ``None`` no crop spec.
        context_refs (tuple[str, ...]): Allowed context/prior-recognition refs;
            defaults to empty.
    """

    route_id: str
    task_type: str
    target_ref: TargetRef | None = None
    crop_spec: CropSpec | None = None
    context_refs: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class TaskRequest:
    """Input envelope passed to one task module.

    Notes:
        * ``frame_id`` must match ``FrameInput.frame_id`` and stay unchanged
          through execution. ``inputs`` holds only declared references and is
          read-only to callers.

    Attributes:
        frame_id (int): Capture-session frame identifier.
        request_id (str): Frame-local invocation handle; not emitted.
        task_type (str): Task contract identifier.
        inputs (Mapping[str, Any]): Declared input references allowed for this task.
        contract_version (str): Task contract version; independent of output
            ``schema_version``, not emitted.
    """

    frame_id: int
    request_id: str
    task_type: str
    inputs: Mapping[str, Any]
    contract_version: str


@dataclass(frozen=True, slots=True)
class RecognizedFragment:
    """Recognized final-schema subtree or value for one target or scope.

    Notes:
        * ``payload`` must match the final schema at ``output_path`` (names,
          types, required keys, ``None``/JSON ``null`` for unknown); undeclared
          paths must not be returned. Fusion assembles multiple fragments by
          target and path.

    Attributes:
        output_path (str): Task-owned field or array-element path template.
        payload (Any): Complete JSON-compatible subtree/value for ``output_path``.
        target_ref (TargetRef | None): Target for object-level fragments;
            ``None`` for non-object fields (e.g. HUD or room scopes).
    """

    output_path: str
    payload: Any
    target_ref: TargetRef | None = None


@dataclass(frozen=True, slots=True)
class ModuleIssue:
    """Internal diagnostic issue emitted by a module.

    Notes:
        * Diagnostics only; never emitted in final output or allowed to alter
          ``None``/missing field semantics. ``details`` is read-only.

    Attributes:
        code (str): Short machine-readable issue code.
        message (str): Optional human-readable description; empty by default.
        details (Mapping[str, Any] | None): Optional structured context; ``None``
            no additional details.
    """

    code: str
    message: str = ""
    details: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class TaskResult:
    """Result envelope returned by one task module.

    Notes:
        * ``request_id`` must match the corresponding ``TaskRequest``.
          ``OK``/``PARTIAL`` may carry fragments; other statuses require an empty
          tuple. Fusion maps missing/failed scope to ``None``/JSON ``null``.

    Attributes:
        request_id (str): Originating ``TaskRequest`` identifier.
        status (TaskStatus): Execution status (see ``TaskStatus``).
        fragments (tuple[RecognizedFragment, ...]): Successful fragments; empty by
            default and for non-success statuses.
        issues (tuple[ModuleIssue, ...]): Internal diagnostics; empty by default.
    """

    request_id: str
    status: TaskStatus
    fragments: tuple[RecognizedFragment, ...] = ()
    issues: tuple[ModuleIssue, ...] = ()
