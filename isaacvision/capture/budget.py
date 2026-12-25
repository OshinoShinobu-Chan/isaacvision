"""Per-run storage budget and adaptive sampling-rate controller.

The controller is a pure in-memory decision helper: callers pass absolute
measurements (elapsed sampled seconds, current run bytes, free disk bytes) and
receive a suggested sampling rate. It never touches the filesystem.
"""

from __future__ import annotations

from collections import deque


class RunBudget:
    """Track one run's byte quota and suggest a sampling rate.

    The budget predicts the 60-minute total from the current run usage and the
    average write rate over the most recent 60 seconds. When the prediction
    exceeds the soft budget (``min(limit - closing_reserve, target_bps * 3600)``)
    the rate is lowered along the 60/30/20/15 Hz ladder. Recovery to a higher
    rate requires headroom below 90% of the budget, which provides hysteresis.
    A short startup warm-up avoids lowering the rate on noisy first samples.
    Full quota or insufficient disk headroom stops sampling immediately with
    ``hz == 0``; these stop conditions are re-evaluated on every observation and
    therefore recover automatically if the caller later reports usable space.

    Notes:
        All measurements passed to :meth:`observe` are absolute values owned by
        the caller. ``used_bytes`` may include bytes from a continued run, and
        the constructor seeds the rate history with ``(0, used_bytes)`` so the
        first interval already reflects the continuation baseline. Samples must
        be non-decreasing in time; an out-of-order timestamp is clamped to the
        last observed time. A run beyond 60 minutes keeps the same hard quota,
        while its projected 60-minute total equals the current usage.
        ``closing_reserve`` is 1 GB at the default 20 GB limit and scales
        proportionally (5% of the limit) for smaller quotas.

    Attributes:
        limit_bytes (int): Hard per-run byte cap, in bytes. Must be non-negative.
        reserve_bytes (int): Free disk space that must remain on the target drive,
            in bytes. Must be non-negative.
        target_hz (int): Highest requested sampling rate. Only ladder values
            ``15, 20, 30, 60`` not exceeding this value are suggested.
        target_bps (int): Target sustained write rate in bytes per second used to
            derive the soft 60-minute budget; zero disables the rate target and
            leaves only the quota-derived budget.
        used_bytes (int): Most recently observed total bytes for this run, including
            continued-run bytes.
        hz (int): Current suggested sampling rate in Hz (0, 15, 20, 30, or 60).
        reason (str): ``""`` when operating normally, ``"low_disk"`` when free disk
            space is at or below the reserve plus closing reserve, ``"quota"``
            when the run cannot accept more bytes while preserving the closing
            reserve, and ``"budget"`` when the rate is below the target maximum
            because of projected over-budget usage.
        projected_bytes (int): Predicted total bytes at the 60-minute mark based on
            the latest observation, as a non-negative integer.
        closing_reserve_bytes (int): Bytes reserved inside the quota and disk headroom
            for finalizing and sealing the run.
        budget_bytes (int): Soft 60-minute byte budget used for throttling decisions.
    """

    HZ_LADDER = (15, 20, 30, 60)
    WINDOW_S = 60.0
    HORIZON_S = 3600.0
    WARMUP_S = 15.0
    UPGRADE_MARGIN = 0.9
    FULL_CLOSING_RESERVE_BYTES = 1_000_000_000
    CLOSING_RESERVE_FRACTION = 0.05

    def __init__(
        self,
        *,
        limit_bytes: int = 20_000_000_000,
        reserve_bytes: int = 30 * 1024**3,
        target_hz: int = 30,
        target_bps: int = 5_000_000,
        used_bytes: int = 0,
    ) -> None:
        if limit_bytes < 0:
            raise ValueError("limit_bytes must be non-negative")
        if reserve_bytes < 0:
            raise ValueError("reserve_bytes must be non-negative")
        if target_hz < 0:
            raise ValueError("target_hz must be non-negative")
        if target_bps < 0:
            raise ValueError("target_bps must be non-negative")
        if used_bytes < 0:
            raise ValueError("used_bytes must be non-negative")

        self.limit_bytes = int(limit_bytes)
        self.reserve_bytes = int(reserve_bytes)
        self.target_hz = int(target_hz)
        self.target_bps = int(target_bps)
        self.used_bytes = int(used_bytes)

        self._closing_reserve = min(
            self.FULL_CLOSING_RESERVE_BYTES,
            int(self.limit_bytes * self.CLOSING_RESERVE_FRACTION),
        )
        usable_quota = max(0, self.limit_bytes - self._closing_reserve)
        if self.target_bps > 0:
            target_total = int(self.target_bps * self.HORIZON_S)
            self._budget_bytes = min(usable_quota, target_total)
        else:
            self._budget_bytes = usable_quota

        self._levels = tuple(hz for hz in self.HZ_LADDER if hz <= self.target_hz)
        self._max_level = self._levels[-1] if self._levels else 0
        self._level_hz = self._max_level
        self._hz = self._max_level
        self._reason = ""
        self._projected_bytes = float(self.used_bytes)
        self._rate_bps = 0.0

        self._samples: deque[tuple[float, float]] = deque(
            [(0.0, float(self.used_bytes))]
        )
        self._last_elapsed = 0.0

        if self.used_bytes + self._closing_reserve >= self.limit_bytes:
            self._hz = 0
            self._reason = "quota"

    @property
    def hz(self) -> int:
        """Return the currently suggested sampling rate in Hz."""

        return self._hz

    @property
    def reason(self) -> str:
        """Return the current status reason (empty when normal)."""

        return self._reason

    @property
    def projected_bytes(self) -> int:
        """Return the predicted 60-minute total usage in bytes."""

        return int(self._projected_bytes)

    @property
    def closing_reserve_bytes(self) -> int:
        """Return the reserved closing space in bytes."""

        return self._closing_reserve

    @property
    def budget_bytes(self) -> int:
        """Return the soft 60-minute budget in bytes."""

        return self._budget_bytes

    def observe(self, elapsed_s: float, used_bytes: int, free_bytes: int) -> int:
        """Update the budget from absolute measurements and suggest a rate.

        Args:
            elapsed_s: Seconds sampled so far in this run (absolute).
            used_bytes: Current total bytes occupied by this run, including any
                bytes carried over from a continued run.
            free_bytes: Current free bytes on the target disk.

        Returns:
            Suggested sampling rate in Hz: one of 0, 15, 20, 30, or 60, never
            above ``target_hz``.
        """

        elapsed = max(0.0, float(elapsed_s))
        if elapsed < self._last_elapsed:
            elapsed = self._last_elapsed
        self._last_elapsed = elapsed

        used = max(0, int(used_bytes))
        free = max(0, int(free_bytes))
        self.used_bytes = used

        if self._samples and elapsed == self._samples[-1][0]:
            self._samples[-1] = (elapsed, float(used))
        elif not self._samples or elapsed > self._samples[-1][0]:
            self._samples.append((elapsed, float(used)))

        cutoff = elapsed - self.WINDOW_S
        while len(self._samples) > 1 and self._samples[0][0] < cutoff:
            self._samples.popleft()

        rate = 0.0
        if len(self._samples) >= 2:
            first_t, first_used = self._samples[0]
            span = elapsed - first_t
            if span > 0.0:
                rate = max(0.0, used - first_used) / span
        self._rate_bps = rate

        horizon = max(0.0, self.HORIZON_S - elapsed)
        projected = used + rate * horizon
        self._projected_bytes = projected

        # Hard stops take effect immediately, even during startup warm-up.
        if used + self._closing_reserve >= self.limit_bytes:
            self._hz = 0
            self._reason = "quota"
            return self._hz
        if free <= self.reserve_bytes + self._closing_reserve:
            self._hz = 0
            self._reason = "low_disk"
            return self._hz

        if self._max_level == 0:
            self._hz = 0
            self._reason = ""
            return self._hz

        current = self._level_hz if self._level_hz in self._levels else self._max_level

        if elapsed < self.WARMUP_S:
            self._level_hz = current
            self._hz = current
            self._reason = "budget" if current < self._max_level else ""
            return self._hz

        budget = self._budget_bytes
        if projected > budget:
            chosen = None
            for level in self._levels:
                if level > current:
                    break
                scaled = used + rate * (level / current) * horizon
                if scaled <= budget:
                    chosen = level
            if chosen is None:
                chosen = self._levels[0]
            current = chosen
        else:
            index = self._levels.index(current)
            if index + 1 < len(self._levels):
                higher = self._levels[index + 1]
                scaled_higher = used + rate * (higher / current) * horizon
                if scaled_higher <= budget * self.UPGRADE_MARGIN:
                    current = higher

        self._level_hz = current
        self._hz = current
        self._reason = "budget" if current < self._max_level else ""
        return self._hz

    def can_write(
        self, extra_bytes: int, free_bytes: int, *, closing: bool = False
    ) -> bool:
        """Check whether a write fits the quota and disk reserve.

        Args:
            extra_bytes: Additional bytes the caller intends to write. Negative
                values are treated as zero.
            free_bytes: Current free bytes on the target disk.
            closing: When ``True``, the closing reserve may be consumed for
                finalization; otherwise it must remain untouched.

        Returns:
            ``True`` if the write stays within both ``limit_bytes`` and the
            required free-space reserve, otherwise ``False``.
        """

        extra = max(0, int(extra_bytes))
        free = int(free_bytes)
        reserve_needed = 0 if closing else self._closing_reserve

        quota_ok = self.used_bytes + extra + reserve_needed <= self.limit_bytes
        disk_ok = free - extra - reserve_needed >= self.reserve_bytes
        return bool(quota_ok and disk_ok)
