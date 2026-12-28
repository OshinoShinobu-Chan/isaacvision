"""Shared validation helpers for controlled manifest checks."""

from __future__ import annotations

from typing import TypeVar

import numpy as np

from isaacvision.dataset.replay import ReplayError
from isaacvision.dataset.views import FRAME_HEIGHT, FRAME_WIDTH

from .ownership import recorded_groups, spans

_T = TypeVar("_T")


def matches_json(value, template) -> bool:
    """Compare evidence with a known JSON template, including exact container and scalar types."""
    if type(value) is not type(template):
        return False
    if type(template) is dict:
        return (value.keys() == template.keys()
                and all(matches_json(value[k], v) for k, v in template.items()))
    if type(template) is list:
        return len(value) == len(template) and all(
            matches_json(a, b) for a, b in zip(value, template, strict=True))
    return value == template


def checked_spans(group, name):
    """Validate a source group before using its integer triangle addresses."""
    if (type(group) is not dict or "source" not in group or type(group.get("id")) is not str
            or (group["source"] is not None and type(group["source"]) is not int)
            or type(group.get("ranges")) is not list or not group["ranges"]
            or any(type(r) is not dict or any(type(r.get(key)) is not int for key in ("draw", "first", "count"))
                   or r["draw"] < 0 or r["first"] < 0 or r["count"] <= 0 for r in group["ranges"])):
        raise ReplayError("AL-ENU-01", f"invalid {name} group")
    return spans(group)


def isolated_effect(trace, snapshot, obs) -> dict:
    """Check the two actors and rebind all actual tags to their recorded vertices."""
    try:
        entities = obs["entities"]
        if (type(entities) is list and len(entities) == 2 and all(type(e) is dict for e in entities)
                and matches_json([e["source"] for e in entities], [1, 2])
                and matches_json(entities[0]["type"], 1)
                and matches_json(snapshot.get("source_channels"), 2) and "protected_sources" not in obs
                and matches_json(recorded_groups(trace, obs, snapshot), snapshot["draw_groups"])):
            return entities[1]
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ReplayError("AL-ENU-01", "invalid isolated effect sources") from exc
    raise ReplayError("AL-ENU-01", "unverified isolated effect sources")


def effect_mask(pair, name):
    """Require identical native and model masks for an isolated 854×480 effect."""
    if (type(pair) is not tuple or len(pair) != 2
            or any(type(m) is not np.ndarray or m.dtype != np.bool_ or m.shape != (FRAME_HEIGHT, FRAME_WIDTH)
                   for m in pair) or not np.array_equal(*pair)):
        raise ReplayError("AL-RPL-03", f"inconsistent {name} masks")
    return pair[1]


def require_type(value: object, expected: type[_T] | tuple[type[_T], ...],
                 message: str) -> _T:
    """Return ``value`` when it is an instance of the expected types.

    Args:
        value: Arbitrary object to validate.
        expected: A class or tuple of classes accepted by ``isinstance``.
        message: Exact ``ValueError`` message used when validation fails.

    Returns:
        The original value, typed as the accepted type.

    Raises:
        ValueError: ``value`` is not an instance of ``expected``.

    Notes:
        Preserves the caller's existing ``isinstance`` semantics and stable
        ``ValueError`` diagnostics.
    """
    if isinstance(value, expected):
        return value
    raise ValueError(message)
