"""Public prefix maintained from ordinary receipts, shared by deployment and replay."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from .actions import advance
from .features import decision_fields, goal_available, goal_vector, legal

if TYPE_CHECKING:
    from torch import Tensor


def counters(row: dict) -> tuple[list[int | None], list[bool]]:
    """Take exactly the public display readings and their same-frame validity."""
    return [row["public"][name] for name in ("coins", "bombs", "keys")], list(row["valid"])


class Prefix:
    """Keep prior actions and a bounded observation cache for a single public goal.

    Notes:
        The execution layer checks the dispatched action against the receipt.
        Offline replay supplies actual recorded receipts after each prediction.
        A decision is never reused, including on an exception or segment boundary.

    Attributes:
        goal (ndarray): Fixed encoding of the public condition for this segment.
        mask (ndarray): Permitted classes in fixed order, shape (720,).
        slots (int): Number of auxiliary records, 4..32.
        evidence_ns (int): Monotonic time of the supporting public observation.
        ready_ns (int): Monotonic time at which the condition was available.
        previous (int): Full acknowledged key combination, initially zero.
        held (list): Twelve consecutive durations through the last receipt.
        tokens (list): Zero to fifteen current-snapshot world tokens.
        closed (bool): True after a boundary or a mismatched receipt.
    """

    def __init__(
        self,
        goal: Mapping[str, object],
        allowed: Sequence[int],
        slots: int,
        *,
        evidence_ns: int,
        ready_ns: int,
    ) -> None:
        self.goal = goal_vector(goal)
        self.mask = legal(allowed)
        self.slots = slots
        self.evidence_ns = evidence_ns
        self.ready_ns = ready_ns
        self.previous = 0
        self.held = [0] * 12
        self.tokens: list[Tensor] = []
        self.closed = False
        self._last = 0
        self._waiting = False

    def fields(
        self, counts: Sequence[int | None], valid: Sequence[bool], now_ns: int
    ) -> NDArray[np.float32]:
        # The fixed goal stays available as decision clocks advance.
        if (
            self.closed
            or self._waiting
            or now_ns <= self._last
            or not self._last
            and not goal_available(self.evidence_ns, self.ready_ns, now_ns)
        ):
            self.close()
            raise ValueError("unavailable goal, stale prefix or missing receipt")
        self._last = now_ns
        self._waiting = True
        return decision_fields(counts, valid, self.previous, self.held, self.slots, self.goal)

    def confirm(self, received: int) -> None:
        if not self._waiting:
            self.close()
            raise ValueError("unexpected receipt")
        self.held = advance(self.held, received)
        self.previous = received
        self._waiting = False

    def close(self) -> None:
        self.closed = True
        self.previous = 0
        self.held = [0] * 12
        self.tokens.clear()
        self._waiting = False
