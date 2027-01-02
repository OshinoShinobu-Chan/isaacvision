"""Local regression checks for the timing and throughput diagnostics."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

from ..bridge.protocol import encode_seed
from ..config import Config
from . import replay, throughput, timing
from .verify import (
    GAME_VERSION,
    MAX_REPORT_BYTES,
    _decode_report,
    _fields,
    _object,
    _ordered,
    _reset_frame,
    _step,
    render_settings,
)

_ESC_STEPS = 4
_REPLAY_FRAMES = 6
_INSTANCES = 2
_STEPS_PER_INSTANCE = 20


def _read_report(path: Path, limit: int) -> dict:
    path = replay._absolute_path(path)
    with replay._directory(path.parent) as parent:
        data = replay._read_regular(parent, path.name, limit)
    try:
        report = _decode_report(data)
    except ValueError as exc:
        raise ValueError(f"{path.name} contains invalid JSON") from exc
    if not isinstance(report, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return report


def _check_counts(record: object, label: str, **expected: int) -> None:
    if not isinstance(record, dict):
        raise ValueError(f"{label}: missing counts")
    for key, count in expected.items():
        actual = record.get(key)
        if type(actual) is not int or actual != count:
            raise ValueError(f"{label}: expected {key} to be {count}")


def _timing_receipts(report: dict, config: Config, steps: int) -> None:
    """Rebuild the plan and validate the published receipts, including pause transitions."""
    _fields(
        report,
        dict(
            task="timing",
            version=2,
            training_eligible=False,
            game=GAME_VERSION,
            controller=config.runtime.control,
            render=render_settings(config),
            evidence=timing._evidence(config),
            baseline_sha256=config.admission.baseline_sha256,
            failures=[],
        ),
        "timing report",
    )
    plan = timing._plan(config.runtime.comparison_seed, steps)
    previous_close = _ordered(
        report,
        ("open_called_ns", "action_report_verified_ns", "open_returned_ns"),
        1,
        sys.maxsize,
        "timing launch",
    )
    for index, (episode, (group, seed, masks)) in enumerate(
        zip(report["episodes"], plan, strict=True), 2
    ):
        instance = report["instance"]
        segment = f"{instance}:{index}"
        episode = _object(episode, "timing episode")
        _fields(
            episode,
            dict(
                group=group,
                seed=seed,
                instance=instance,
                segment=segment,
                planned_actions=list(masks),
            ),
            "timing episode",
        )
        rows = episode["attempts"]
        if len(rows) != len(masks):
            raise ValueError(f"timing {group}: incomplete attempts")
        state = _reset_frame(episode["start"], encode_seed(seed), index, "timing reset")
        previous_return = _ordered(
            episode,
            ("reset_called_ns", "ready_ns", "reset_returned_ns"),
            previous_close,
            sys.maxsize,
            "timing reset",
        )
        ready = episode["ready_ns"]
        for number, (row, mask) in enumerate(zip(rows, masks, strict=False), 1):
            label = f"timing {group} step {number}"
            row = _object(row, label)
            _fields(row, dict(requested=mask, outcome="validated"), label)
            previous_return = _ordered(
                row,
                ("decision_ns", "called_ns", "returned_ns"),
                previous_return,
                sys.maxsize,
                label,
            )
            state, ready = _step(
                {"instance": instance, "segment": segment, **row["receipt"]},
                mask,
                instance,
                segment,
                state,
                ready,
                (row["called_ns"], previous_return),
                config.display.pause_renders,
                label,
            )
        boundary = _object(episode["boundary"], "timing boundary")
        previous_close = _ordered(
            boundary, ("at_ns",), previous_return, sys.maxsize, "timing boundary"
        )
    _ordered(
        report,
        ("close_called_ns", "close_returned_ns", "game_finished_ns"),
        previous_close,
        sys.maxsize,
        "timing shutdown",
    )


def _expected_replay(report: dict) -> Iterator[dict]:
    """Derive the sampled records from validated episodes independently of the recorder."""
    for group in ("scripted", "random"):
        episode = next(ep for ep in report["episodes"] if ep["group"] == group)
        identity = dict(instance=report["instance"], segment=episode["segment"])
        yield dict(
            **identity,
            kind="reset",
            state=episode["start"],
            ready_ns=episode["ready_ns"],
            admission=episode["admission"],
            seed=episode["start"]["seed"],
            paused=False,
        )
        first, second = episode["attempts"][:2]
        yield identity | first["receipt"]
        last = second["receipt"]
        yield identity | last
        yield dict(
            **identity,
            kind="close",
            reason="diagnostic_sample_limit",
            source_ready_ns=last["ready_ns"],
            at_ns=last["ready_ns"],
            source_tick=last["state"]["tick"],
            source_present=last["state"]["present"],
            terminated=False,
            truncated=True,
        )


def check_timing(config: Config, directory: Path) -> dict:
    """Run one local timing session and reread its report and sampled replay."""
    output = directory / "timing.json"
    trace = directory / "timing-replay"
    steps = timing.MIN_STEPS
    try:
        timing.run_timing(config, steps=steps, output=output, replay=trace)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"timing run failed: {exc}") from exc

    report = _read_report(output, timing._MAX_REPORT_BYTES)
    if report.get("passed") is not True:
        raise ValueError("timing run failed; timing.json does not report success")
    _check_counts(report, "timing.json", requested_steps=steps)
    try:
        _timing_receipts(report, config, steps)
    except (TypeError, KeyError) as exc:
        raise ValueError("timing report: missing or malformed step evidence") from exc
    ordinary = steps - _ESC_STEPS
    _check_counts(
        report.get("gameplay"),
        "timing gameplay",
        requested=ordinary,
        attempted=ordinary,
        validated=ordinary,
        unique_pairs=ordinary,
        missing_logical_updates=0,
        unavailable_frame_evidence=0,
        valid_action_receipts=ordinary,
    )
    groups = report.get("by_group")
    _check_counts(
        groups.get("escape") if isinstance(groups, dict) else None,
        "timing Esc group",
        requested=_ESC_STEPS,
        attempted=_ESC_STEPS,
        validated=_ESC_STEPS,
        unique_pairs=_ESC_STEPS,
    )
    recorded_replay = report.get("replay")
    if not isinstance(recorded_replay, dict) or recorded_replay.get("verified") is not True:
        raise ValueError("timing.json does not report a verified replay")

    try:
        with replay.open_trace(trace) as (metadata, frames):
            _fields(
                metadata,
                dict(
                    task="timing",
                    game=GAME_VERSION,
                    training_eligible=False,
                    size=list(config.display.size),
                    hide_minimap=config.display.hide_minimap,
                    groups=recorded_replay.get("groups"),
                ),
                "timing replay",
            )
            rgb_frames = 0
            for (record, rgb), expected in zip(frames, _expected_replay(report), strict=True):
                _fields(record, expected, "timing replay")
                rgb_frames += rgb is not None
    except ValueError as exc:
        raise ValueError(f"timing replay reread failed: {exc}") from exc
    if rgb_frames != _REPLAY_FRAMES:
        raise ValueError(f"timing replay: expected {_REPLAY_FRAMES} RGB frames, found {rgb_frames}")
    return dict(
        requested_steps=steps,
        gameplay_unique_pairs=ordinary,
        escape_steps=_ESC_STEPS,
        replay_rgb_frames=rgb_frames,
    )


def check_throughput(config: Config, directory: Path) -> dict:
    """Run two local instances and verify the complete published evidence from disk."""
    output = directory / "throughput.json"
    try:
        throughput.run_throughput(
            config, instances=_INSTANCES, steps=_STEPS_PER_INSTANCE, output=output
        )
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"throughput run failed: {exc}") from exc

    try:
        report = _read_report(output, MAX_REPORT_BYTES)
        throughput.verify_published(report, config)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"throughput report verification failed: {exc}") from exc
    _check_counts(
        report, "throughput.json", instances=_INSTANCES, steps_per_instance=_STEPS_PER_INSTANCE
    )
    steps = _INSTANCES * _STEPS_PER_INSTANCE
    return dict(
        instances=_INSTANCES, requested_steps=steps, validated_steps=steps, strict_overlap=True
    )
