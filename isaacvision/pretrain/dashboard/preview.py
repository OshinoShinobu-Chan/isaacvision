"""Publish sampled, verified game draws using only public stream labels."""

from collections.abc import Mapping
from time import monotonic, monotonic_ns, sleep
from typing import TYPE_CHECKING, cast

import numpy as np

if TYPE_CHECKING:
    from ..scenario.live import Opening
    from ._transport import FrameBus

_NAMES = {"switch": "switch", "drop": "drop", "strafe_fire": "strafe", "retreat_fire": "retreat"}


def goal_name(goal: Mapping[str, object]) -> str:
    if goal == {"empty": True}:
        return "empty"
    # Recipe loading and trace review establish the public goal's string fields.
    verb = cast(str, goal["verb"])
    if verb in ("pickup", "try_open"):
        return cast(str, goal["object"])
    return _NAMES[verb]


class Preview:
    """Send frames for one admitted actor without lending any training slot to clients.

    Notes:
        Call on the owner process only, after receipt and HUD checks. No
        preparation or transition frame can be offered. A new actor gets a new
        generation even if a stream was interrupted before its first image.

    Attributes:
        index (int): Zero-based dashboard lane; the last is the policy.
        generation (int): Positive run-local attempt number in this lane.
        draws (list): Sent frame identities and their checked RGB digests.
        skipped (int): Draws omitted by the preview sampling interval.
        rejected (int): Failed nonblocking publications.
    """

    def __init__(
        self,
        bus: "FrameBus",
        index: int,
        generation: int,
        opening: "Opening",
        goal: Mapping[str, object],
        snapshot: int | None,
        fps: int,
    ) -> None:
        self._bus = bus
        self.index, self.generation = index, generation
        self._scene = opening.trial.scenario
        self._goal = goal_name(goal)
        self._snapshot = snapshot
        self._origin = opening.records[-1]["public"]
        self._interval = 1e9 / fps
        self._next = 0
        self.draws = []
        self.skipped = self.rejected = 0

    def __call__(self, step: int, rgb: np.ndarray, row: dict, decision: dict | None) -> None:
        if monotonic_ns() < self._next:
            self.skipped += 1
            return
        current = row["public"]
        # Bind the full private identity before reducing it to the public lane label.
        if (
            current["instance"] != self._origin["instance"]
            or current["run"] != self._origin["run"]
            or current["segment"] != self._origin["segment"]
            or current["step"] != self._origin["step"] + step
        ):
            raise ValueError("foreign or out-of-order preview draw")
        meta = dict(
            instance=current["instance"][:8],
            generation=self.generation,
            segment=current["run"],
            present=current["present"],
            step=step,
            ready_ns=current["ready_ns"],
            scene=self._scene,
            goal=self._goal,
            action=decision["suggested"] if decision is not None else None,
            received=row["info"]["received"] if step else None,
            snapshot=self._snapshot,
            status="opening" if not step else "acting" if self._snapshot is not None else "pending",
        )
        if self._bus.frame(self.index, meta, rgb):
            self.draws.append(dict(meta=meta, rgb=row["rgb"]))
            self._next = monotonic_ns() + self._interval
        else:
            self.rejected += 1

    def finish(self, status: str, timeout: float) -> dict:
        until = monotonic() + min(timeout, self._interval / 1e9)
        while not self._bus.finish(self.index, self.generation, status):
            if monotonic() >= until:
                raise TimeoutError("could not retire a live preview generation")
            sleep(0)
        return dict(
            index=self.index,
            generation=self.generation,
            draws=self.draws,
            skipped=self.skipped,
            rejected=self.rejected,
            status=status,
        )
