"""Bind optional HUD counts to one confirmed game observation."""

import re
from collections.abc import Mapping
from dataclasses import dataclass

_Identity = tuple[str, str, int, int, int, int]
_Counts = tuple[int | None, int | None, int | None]
COUNT_LIMITS = (999, 99, 99)
_UNKNOWN: _Counts = (None, None, None)
_HUD_COUNT = re.compile(r"0|[1-9][0-9]{0,2}")


@dataclass(frozen=True, slots=True)
class PublicView:
    """A single native HUD reading with its provenance and availability.

    Notes:
        Only the three numeric readings and their validity belong in model
        features. A missing reading is unknown, never carried forward as zero.
        The game image stays in the ordinary Gym RGB buffer.

    Attributes:
        instance (str): Private window's session identifier.
        segment (str): Segment after any reset or room transition.
        run (int): Positive native run counter.
        step (int): Nonnegative command index in this run.
        tick (int): Positive game tick.
        present (int): Confirmed native draw number.
        observed_ns (int): Monotonic time of receipt of the HUD data.
        ready_ns (int): Monotonic time both RGB and the reading were available.
        coins (int | None): Displayed coin count, 0..999, or unknown.
        bombs (int | None): Displayed bomb count, 0..99, or unknown.
        keys (int | None): Displayed key count, 0..99, or unknown.
    """

    instance: str
    segment: str
    run: int
    step: int
    tick: int
    present: int
    observed_ns: int
    ready_ns: int
    coins: int | None
    bombs: int | None
    keys: int | None

    @classmethod
    def from_record(cls, record: dict) -> "PublicView":
        """Decode a stored HUD reading independently of the live VIEW1 parser."""
        try:
            view = cls(**record)
        except TypeError as exc:
            raise ValueError("invalid public observation fields") from exc
        if (
            type(view.instance) is not str
            or not view.instance
            or type(view.segment) is not str
            or not view.segment
            or any(type(n) is not int or n < 1 for n in (view.run, view.tick, view.present))
            or type(view.step) is not int
            or view.step < 0
            or type(view.observed_ns) is not int
            or type(view.ready_ns) is not int
            or not 0 < view.observed_ns <= view.ready_ns
        ):
            raise ValueError("invalid public observation stamp")
        for n, cap in zip(view.counts, COUNT_LIMITS, strict=True):
            if n is not None and (type(n) is not int or not 0 <= n <= cap):
                raise ValueError("invalid public HUD reading")
        return view

    @property
    def identity(self) -> _Identity:
        return self.instance, self.segment, self.run, self.step, self.tick, self.present

    @property
    def counts(self) -> _Counts:
        return self.coins, self.bombs, self.keys

    @property
    def valid(self) -> tuple[bool, bool, bool]:
        coins, bombs, keys = self.counts
        return coins is not None, bombs is not None, keys is not None


def counts_at(view: PublicView | None, identity: tuple[object, ...], deadline_ns: int) -> _Counts:
    """Return same-draw values at decision time; a missing or late reading stays unknown."""
    if view is None or view.identity != identity or view.ready_ns > deadline_ns:
        return _UNKNOWN
    return view.counts


def decode_hud(fields: list[str], state: Mapping[str, object]) -> _Counts:
    """Check the redundant render clock before interpreting any auxiliary data."""
    if fields[:4] != [str(state[key]) for key in ("run", "step", "tick", "present")]:
        raise ValueError("foreign or stale VIEW1 stamp")
    if state["paused"] or not state["controls"]:
        raise ValueError("inactive VIEW1 source")
    if fields[4] == "?":
        return _UNKNOWN
    values = fields[4].split(",", len(COUNT_LIMITS))
    if len(values) != len(COUNT_LIMITS) or any(not _HUD_COUNT.fullmatch(v) for v in values):
        raise ValueError("invalid VIEW1 HUD record")
    coins, bombs, keys = map(int, values)
    counts = (coins, bombs, keys)
    if any(value > cap for value, cap in zip(counts, COUNT_LIMITS, strict=True)):
        raise ValueError("invalid VIEW1 HUD record")
    return counts
