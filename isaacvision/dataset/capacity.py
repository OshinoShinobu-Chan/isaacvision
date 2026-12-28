"""Pure capacity estimation from controlled-capture trial results.

The estimator applies the fixed world-B seven-bin quotas and room-E quota,
reports gaps, and never certifies training data or claims the unmeasured 420
special trial positions were completed. Special-position results are reported
only as observed counts and pass ratios when supplied. The estimator performs
no I/O and does not publish anything.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from .coverage import (
    MIN_REUSED_FRAMES,
    ROOM_SPLIT_QUOTAS,
    WORLD_BIN_QUOTAS,
    room_fraction_minimum,
)

MAX_PARENT_FRAMES = 100_000
MAX_SEALED_BYTES = 180_000_000_000
MAX_TEMPORARY_BYTES = 20_000_000_000
TRIAL_PER_BIN = 200
SPECIAL_ITEMS = ("big_room", "icon", "impact")
SPECIAL_TRIAL_COUNTS = (200, 200, 20)
SPECIAL_TRIAL_POSITIONS = sum(SPECIAL_TRIAL_COUNTS)
ROOM_QUOTA_FRAMES = sum(ROOM_SPLIT_QUOTAS)
MIN_ROOM_B_OVERLAP = MIN_REUSED_FRAMES


def _sequence_counts(name: str, values: object, length: int) -> tuple[int, ...]:
    if (
        not isinstance(values, Sequence)
        or isinstance(values, (str, bytes, bytearray))
        or len(values) != length
    ):
        raise ValueError(f"{name} must be a length-{length} sequence")
    if any(type(value) is not int or value < 0 for value in values):
        raise ValueError(f"{name} must contain non-negative integers")
    return tuple(values)


def _counts(name: str, values: object) -> tuple[int, ...]:
    return _sequence_counts(name, values, 7)


def _nonnegative_int(name: str, value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _positive_seconds(value: object) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("elapsed_seconds must be positive and finite")
    return float(value)


def estimate_capacity(
    attempted, accepted, stored_bytes, *, extra_frames, extra_bytes_per_frame,
    shared_bytes, temporary_peak, elapsed_seconds,
    special_attempted=None, special_accepted=None,
    room_frames=None, room_b_overlap=MIN_REUSED_FRAMES, rejected_bytes=None,
    retained_frames=None, retained_bytes=None,
) -> dict:
    """Estimate capacity, attempts, throughput and hours from seven-bin trial data.

    Inputs:
        attempted: Length-7 sequence of non-negative integers; trial positions
            attempted per world-B load bin.
        accepted: Length-7 non-negative integer sequence of deduplicated,
            independently certified B selections; each <= attempted.
        stored_bytes: Length-7 non-negative integer sequence of complete
            incremental sealed bytes for those accepted frames; zero exactly
            when accepted is zero and positive otherwise.
        extra_frames: Non-negative integer count of all distinct non-B parent
            frames retained for E, local and dedicated views, including
            E-exclusive and other non-B parent frames.
        extra_bytes_per_frame: Explicit non-negative integer byte rate for
            ``extra_frames``; must be positive when ``extra_frames`` is
            nonzero, otherwise the capacity conclusion is blocked.
        shared_bytes: Non-negative integer for recipes, indexes, fixed trial
            overhead and other shared sealed data; must not duplicate rejected
            attempt bytes or per-frame bytes.
        temporary_peak: Positive integer measured staging peak bytes,
            checked separately against 20 GB.
        elapsed_seconds: Positive finite duration of the complete seven-bin
            trial only.
        special_attempted: Optional length-3 sequence of non-negative integers
            for the big-room, icon and impact special trial positions, whose
            required minima are 200, 200 and 20 attempts respectively. Must be
            supplied together with ``special_accepted``.
        special_accepted: Optional length-3 sequence of non-negative integers
            of passed special positions, each <= ``special_attempted``. Must
            be supplied together with ``special_attempted``.
        room_frames: Expected total selected controlled E parents (full and
            approved geometry-only combined), including those whose B was
            withheld. Must be at least the room quota. By default only the
            quota is modeled, preserving the original report shape.
        room_b_overlap: Distinct parents expected to have both B and E selected.
            Must fit both counts and allow the absolute and fractional
            three-way minima. Defaults to the absolute minimum. This does
            not establish whether the same parents have selected local views.
            ``extra_frames`` must cover at least ``room_frames - room_b_overlap``.
        rejected_bytes: Optional length-7 non-negative integer sequence of all
            incremental sealed bytes for unaccepted attempts in each bin,
            including rejection logs and failure evidence. Each entry must be
            zero exactly when ``attempted - accepted`` is zero and positive
            otherwise. When omitted despite rejected attempts, the estimate is
            incomplete and its predicted totals remain ``None``.
        retained_frames: Optional non-negative integer count of existing
            historical parent frames retained separately from this estimate.
            Must be supplied together with ``retained_bytes``. When both are
            omitted, no retained-history fields are added and all legacy
            totals, gaps and checks are preserved field by field.
        retained_bytes: Optional non-negative integer sealed bytes already
            occupied by the retained history, supplied together with
            ``retained_frames``. Historical bytes are not given another 15%
            margin and retained frames do not offset ``extra_frames``, trial
            counts or quotas.

    Returns:
        ``bins`` with counts, trial rejected attempts/bytes, success rate,
        ceiling required attempts/bytes and rejected bytes (``None`` for zero
        acceptance or incomplete rejected-byte data); ``totals`` with B quota
        80,000 frames, room quota, B/room overlap, required extra frames,
        B-union-E frames, required B attempts, estimated B/rejected/extra
        bytes, shared bytes, 15%-margin predicted sealed bytes, parent frames
        ``80,000 + extra_frames``, trial counts, accepted-frame
        ``throughput_fps`` and B-quota-only ``estimated_hours``; plus
        ``temporary_peak``, ``elapsed_seconds``, ``capacity_within_limits``,
        ``training_certified`` (always ``False``), ``gaps`` and optionally
        ``special`` with observed attempted/accepted counts and success rates.
        With an explicit room projection, ``totals`` additionally lists
        ``room_frames`` and ``required_reused_frames``. The room quota
        remains the fixed minimum. When retained history is supplied,
        ``totals`` additionally lists
        ``retained_frames``, ``retained_bytes``,
        ``combined_parent_frames = parent_frames + retained_frames`` and
        ``combined_sealed_bytes_with_margin =
        predicted_sealed_bytes_with_margin + retained_bytes`` (``None`` when
        the predicted margin total is unknown).

    Notes:
        ``gaps`` reports under-trial/zero-success bins, insufficient
        ``extra_frames`` to cover E-exclusive frames, missing rejected-byte
        data when rejected attempts exist, and limits on margin sealed bytes
        (180 GB), temporary peak (20 GB) or parent frames (100,000). When
        special sequences are omitted, ``gaps`` always includes the unmeasured
        ``trial.special_420`` non-bin positions. When supplied, each special
        item is checked against its minimum attempts (200 for big_room, 200 for
        icon, 20 for impact) and at least one success, and reported only as
        observed counts and pass ratio; it is never added to seven-bin
        counts, throughput or quota extrapolation. ``elapsed_seconds`` covers
        the seven-bin trial only, and ``estimated_hours`` covers only the
        world-B quota attempts; additional total hours cannot be inferred from
        special pass rates. A nonzero ``extra_frames`` with zero
        ``extra_bytes_per_frame`` blocks ``capacity_within_limits``. Rejected
        bytes are extrapolated per bin by ceiling
        ``ceil(required_rejections * rejected_bytes / trial_rejections)`` and
        added to predicted sealed bytes before the 15% margin. When required
        byte data (extra-frame rate or rejected bytes) is missing, predicted
        totals and margin-limited checks are omitted as ``None`` to avoid
        misleading totals. Retained history is an independent baseline: it is
        added only to the combined totals, while the margin sealed-byte and
        parent-frame gap entries and ``capacity_within_limits`` check those
        combined totals. ``capacity_within_limits`` checks only numeric
        storage/retention limits and requires a complete estimate; it is not
        training certification or a publication verdict. This pure function
        performs no I/O, does not read the game, and neither publishes nor
        trains.
    """
    attempted = _counts("attempted", attempted)
    accepted = _counts("accepted", accepted)
    stored_bytes = _counts("stored_bytes", stored_bytes)
    for index, (tried, passed, size) in enumerate(zip(attempted, accepted, stored_bytes)):
        if passed > tried:
            raise ValueError(f"accepted[{index}] exceeds attempted[{index}]")
        if (passed == 0) != (size == 0):
            raise ValueError(
                f"stored_bytes[{index}] must be positive exactly when accepted[{index}] is"
            )
    rooms = ROOM_QUOTA_FRAMES if room_frames is None else room_frames
    if type(rooms) is not int or not ROOM_QUOTA_FRAMES <= rooms <= MAX_PARENT_FRAMES:
        raise ValueError(f"room_frames must be an integer between {ROOM_QUOTA_FRAMES} and {MAX_PARENT_FRAMES}")
    quotas = sum(map(sum, WORLD_BIN_QUOTAS))
    required_reuse = max(MIN_ROOM_B_OVERLAP, room_fraction_minimum(rooms))
    maximum_overlap = min(rooms, quotas)
    if required_reuse > maximum_overlap:
        raise ValueError("room_frames requires more shared parents than the B quota permits")
    if type(room_b_overlap) is not int or not required_reuse <= room_b_overlap <= maximum_overlap:
        raise ValueError(f"room_b_overlap must be an integer between {required_reuse} and {maximum_overlap}")
    if rejected_bytes is not None:
        rejected_bytes = _counts("rejected_bytes", rejected_bytes)
        for index, (tried, passed, rejected_size) in enumerate(
            zip(attempted, accepted, rejected_bytes)
        ):
            failures = tried - passed
            if failures == 0 and rejected_size != 0:
                raise ValueError(
                    f"rejected_bytes[{index}] must be zero when there are no rejected attempts"
                )
            if failures and rejected_size == 0:
                raise ValueError(
                    f"rejected_bytes[{index}] must be positive when attempts are rejected"
                )
    if (special_attempted is None) != (special_accepted is None):
        raise ValueError("special_attempted and special_accepted must be provided together")
    if special_attempted is not None:
        special_attempted = _sequence_counts(
            "special_attempted", special_attempted, len(SPECIAL_ITEMS)
        )
        special_accepted = _sequence_counts(
            "special_accepted", special_accepted, len(SPECIAL_ITEMS)
        )
        for item, tried, passed in zip(
            SPECIAL_ITEMS, special_attempted, special_accepted
        ):
            if passed > tried:
                raise ValueError(
                    f"special_accepted[{item}] exceeds special_attempted[{item}]"
                )
    if (retained_frames is None) != (retained_bytes is None):
        raise ValueError("retained_frames and retained_bytes must be provided together")
    retained_given = retained_frames is not None
    if retained_given:
        retained_frames = _nonnegative_int("retained_frames", retained_frames)
        retained_bytes = _nonnegative_int("retained_bytes", retained_bytes)
    extra_frames = _nonnegative_int("extra_frames", extra_frames)
    extra_bytes_per_frame = _nonnegative_int("extra_bytes_per_frame", extra_bytes_per_frame)
    shared_bytes = _nonnegative_int("shared_bytes", shared_bytes)
    temporary_peak = _nonnegative_int("temporary_peak", temporary_peak)
    if not temporary_peak:
        raise ValueError("temporary_peak requires a positive measurement")
    elapsed_seconds = _positive_seconds(elapsed_seconds)

    required_extra_frames = rooms - room_b_overlap
    bins, total_attempts, total_b_bytes, total_rejected_bytes = [], 0, 0, 0
    estimable = True
    any_rejected = False
    for index, row in enumerate(WORLD_BIN_QUOTAS):
        quota = sum(row)
        tried, passed, size = attempted[index], accepted[index], stored_bytes[index]
        failures = tried - passed
        any_rejected = any_rejected or failures > 0
        if rejected_bytes is None:
            trial_rejected = None if failures else 0
        else:
            trial_rejected = rejected_bytes[index]
        if passed:
            required = (quota * tried + passed - 1) // passed
            needed_bytes = (quota * size + passed - 1) // passed
            total_attempts += required
            total_b_bytes += needed_bytes
            if failures:
                if trial_rejected is None:
                    estimated_rejected = None
                else:
                    needed_failures = required - quota
                    estimated_rejected = (
                        needed_failures * trial_rejected + failures - 1
                    ) // failures
                    total_rejected_bytes += estimated_rejected
            else:
                estimated_rejected = 0
        else:
            required = needed_bytes = estimated_rejected = None
            estimable = False
        bins.append({
            "bin": index, "quota": quota, "attempted": tried, "accepted": passed,
            "stored_bytes": size, "rejected_attempts": failures,
            "rejected_bytes": trial_rejected,
            "success_rate": None if not tried else passed / tried,
            "required_attempts": required, "estimated_bytes": needed_bytes,
            "estimated_rejected_bytes": estimated_rejected,
        })

    trial_attempts, trial_accepted = sum(attempted), sum(accepted)
    extra_bytes = extra_frames * extra_bytes_per_frame
    parent_frames = quotas + extra_frames
    b_union_e_frames = quotas + required_extra_frames
    extra_rate_valid = not (extra_frames and extra_bytes_per_frame == 0)
    rejected_data_complete = rejected_bytes is not None or not any_rejected
    if estimable:
        hours = total_attempts * elapsed_seconds / trial_attempts / 3600 if trial_attempts else None
        total_rejected = total_rejected_bytes if rejected_data_complete else None
        if total_rejected is not None and extra_rate_valid:
            predicted = total_b_bytes + total_rejected + extra_bytes + shared_bytes
            with_margin = (predicted * 115 + 99) // 100
        else:
            predicted = with_margin = None
    else:
        total_attempts = total_b_bytes = total_rejected = None
        predicted = with_margin = hours = None

    gaps = {}
    for index, (tried, passed) in enumerate(zip(attempted, accepted)):
        if tried < TRIAL_PER_BIN:
            gaps[f"trial.bin{index}"] = {"actual": tried, "minimum": TRIAL_PER_BIN}
        if passed == 0:
            gaps[f"success.bin{index}"] = {"actual": passed, "minimum": 1}
    special = None
    if special_attempted is None:
        gaps["trial.special_420"] = {"actual": 0, "minimum": SPECIAL_TRIAL_POSITIONS}
    else:
        special = {}
        for item, minimum, tried, passed in zip(
            SPECIAL_ITEMS, SPECIAL_TRIAL_COUNTS, special_attempted, special_accepted
        ):
            if tried < minimum:
                gaps[f"trial.special.{item}"] = {
                    "actual": tried, "minimum": minimum,
                }
            if passed == 0:
                gaps[f"success.special.{item}"] = {"actual": passed, "minimum": 1}
            special[item] = {
                "attempted": tried,
                "accepted": passed,
                "success_rate": None if not tried else passed / tried,
            }
    if extra_frames < required_extra_frames:
        gaps["retention.extra_frames"] = {
            "actual": extra_frames, "minimum": required_extra_frames,
        }
    if not extra_rate_valid:
        gaps["estimate.extra_bytes_per_frame"] = {"actual": 0, "minimum": 1}
    if not rejected_data_complete:
        gaps["estimate.rejected_bytes"] = {"actual": 0, "minimum": 1}
    combined_parent_frames = parent_frames
    combined_sealed = with_margin
    if retained_given:
        combined_parent_frames = parent_frames + retained_frames
        combined_sealed = None if with_margin is None else with_margin + retained_bytes
    if combined_sealed is not None and combined_sealed > MAX_SEALED_BYTES:
        gaps["storage.sealed_bytes_with_margin"] = {
            "actual": combined_sealed, "maximum": MAX_SEALED_BYTES,
        }
    if temporary_peak > MAX_TEMPORARY_BYTES:
        gaps["storage.temporary_peak"] = {"actual": temporary_peak, "maximum": MAX_TEMPORARY_BYTES}
    if combined_parent_frames > MAX_PARENT_FRAMES:
        gaps["retention.parent_frames"] = {
            "actual": combined_parent_frames, "maximum": MAX_PARENT_FRAMES,
        }
    totals = {
        "quota_frames": quotas,
        "room_quota_frames": ROOM_QUOTA_FRAMES,
        "room_b_overlap": room_b_overlap,
        "required_extra_frames": required_extra_frames,
        "b_union_e_frames": b_union_e_frames,
        "required_b_attempts": total_attempts,
        "estimated_b_bytes": total_b_bytes,
        "estimated_rejected_bytes": total_rejected,
        "extra_frames": extra_frames,
        "extra_bytes": extra_bytes, "shared_bytes": shared_bytes,
        "predicted_sealed_bytes": predicted,
        "predicted_sealed_bytes_with_margin": with_margin,
        "parent_frames": parent_frames, "trial_attempts": trial_attempts,
        "trial_accepted": trial_accepted,
        "throughput_fps": trial_accepted / elapsed_seconds,
        "estimated_hours": hours,
    }
    if room_frames is not None:
        totals.update(room_frames=rooms, required_reused_frames=required_reuse)
    if retained_given:
        totals.update({
            "retained_frames": retained_frames,
            "retained_bytes": retained_bytes,
            "combined_parent_frames": combined_parent_frames,
            "combined_sealed_bytes_with_margin": combined_sealed,
        })
    report = {
        "bins": bins,
        "totals": totals,
        "temporary_peak": temporary_peak, "elapsed_seconds": elapsed_seconds,
        "capacity_within_limits": (
            combined_sealed is not None and combined_sealed <= MAX_SEALED_BYTES
            and temporary_peak <= MAX_TEMPORARY_BYTES
            and combined_parent_frames <= MAX_PARENT_FRAMES
            and extra_frames >= required_extra_frames and extra_rate_valid
        ),
        "training_certified": False,
        "gaps": gaps,
    }
    if special is not None:
        report["special"] = special
    return report
