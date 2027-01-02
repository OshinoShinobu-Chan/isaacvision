"""Build a minimal public supervision view from an independently checked trace."""

from itertools import pairwise
from typing import TypedDict

from isaacvision.models.worldtoken.actions import CLASSES, advance


class ProjectionStep(TypedDict):
    """Public observation and target for one acknowledged decision.

    Notes:
        History ends before this decision. Only the label uses its receipt.

    Attributes:
        counts (list[int | None]): Visible coins, bombs and keys, or unknown readings.
        valid (list[bool]): Availability of each reading.
        previous (int): Last acknowledged raw key mask or zero at the opening.
        held (list[int]): Consecutive holds of the twelve keys through that mask.
        label (int): Model class of the current acknowledged action.
    """

    counts: list[int | None]
    valid: list[bool]
    previous: int
    held: list[int]
    label: int


class Projection(TypedDict):
    """Public inputs for an admitted or synthetic segment.

    Notes:
        Audit fields and teacher identities are excluded.

    Attributes:
        goal (dict): Fixed public condition for this segment.
        allowed (list[int]): Authorized masks in model order.
        steps (list[ProjectionStep]): Chronological labelled observations.
    """

    goal: dict[str, object]
    allowed: list[int]
    steps: list[ProjectionStep]


def project_reviewed(trace: dict, offset: int) -> Projection:
    """Encode checked draws, using each receipt only after emitting its input history."""
    previous, held = 0, [0] * 12
    steps = []
    for before, after in pairwise(trace["records"][offset:]):
        actual = after["info"]["received"]
        steps.append(
            ProjectionStep(
                counts=[before["public"][key] for key in ("coins", "bombs", "keys")],
                valid=list(before["valid"]),
                previous=previous,
                held=held,
                label=CLASSES[actual],
            )
        )
        held = advance(held, actual)
        previous = actual
    return Projection(goal=dict(trace["goal"]), allowed=list(trace["allowed"]), steps=steps)
