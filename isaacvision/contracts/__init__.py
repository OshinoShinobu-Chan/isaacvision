"""Shared data contracts for the IsaacVision frontend."""

from .external import ExternalContext, ExternalValues
from .geometry import Box, CoordinateSpace, CropSpec, Point
from .input import FrameInput
from .tasks import (
    ModuleIssue,
    RecognizedFragment,
    TargetCandidate,
    TargetRef,
    TaskRequest,
    TaskResult,
    TaskRoute,
    TaskStatus,
)
from .world import WorldDetectionResult, WorldLabel

__all__ = [
    "Box",
    "CoordinateSpace",
    "CropSpec",
    "ExternalContext",
    "ExternalValues",
    "FrameInput",
    "ModuleIssue",
    "Point",
    "RecognizedFragment",
    "TargetCandidate",
    "TargetRef",
    "TaskRequest",
    "TaskResult",
    "TaskRoute",
    "TaskStatus",
    "WorldDetectionResult",
    "WorldLabel",
]
