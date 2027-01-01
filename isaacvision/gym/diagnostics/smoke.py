"""Local regression checks for the timing and throughput diagnostics."""

from __future__ import annotations

from pathlib import Path

from ..bridge.protocol import game_seed
from ..config import Config
from . import replay, throughput, timing
from .verify import GAME_VERSION, _fields, _frame, _step, render_settings

_ESC_STEPS = 4
_REPLAY_FRAMES = 6
_INSTANCES = 2
_STEPS_PER_INSTANCE = 20


def _read_report(path: Path) -> dict:
    with replay._directory(path.parent) as parent:
        data = replay._read_regular(parent, path.name, timing._MAX_REPORT_BYTES)
    try:
        report = throughput._decode(data)
    except (ValueError, RecursionError) as exc:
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
    for index, (episode, (group, seed, masks)) in enumerate(
        zip(report["episodes"], plan, strict=True), 2
    ):
        instance = report["instance"]
        segment = f"{instance}:{index}"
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
        state = _frame(episode["start"], game_seed(seed), "timing reset")
        ready = episode["ready_ns"]
        for number, (row, mask) in enumerate(zip(rows, masks, strict=True), 1):
            label = f"timing {group} step {number}"
            _fields(row, dict(requested=mask, outcome="validated"), label)
            state, ready = _step(
                dict(row["receipt"], instance=instance, segment=segment),
                mask,
                instance,
                segment,
                state,
                ready,
                row["returned_ns"],
                config.display.pause_renders,
                label,
            )


def _expected_replay(report: dict):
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
        passed = timing.run_timing(config, steps=steps, output=output, replay=trace)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"timing run failed: {exc}") from exc
    if passed is not True:
        raise ValueError("timing run failed; see timing.json for failure details")

    report = _read_report(output)
    if report.get("passed") is not True:
        raise ValueError("timing.json does not report success")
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
        _fields(
            replay.metadata(trace),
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
        for (record, rgb), expected in zip(
            replay.frames(trace), _expected_replay(report), strict=True
        ):
            _fields(record, expected, "timing replay")
            if expected["kind"] != "close":
                timing._check_rgb(rgb, (config.display.height, config.display.width, 3))
                rgb_frames += 1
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
        metrics = throughput.verify_report(output, config=config)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"throughput report verification failed: {exc}") from exc
    # The verifier recomputes strict overlap for multi-instance reports, but
    # returns only metrics. Confirm the exact smoke workload as well.
    report = _read_report(output)
    _check_counts(
        report, "throughput.json", instances=_INSTANCES, steps_per_instance=_STEPS_PER_INSTANCE
    )
    steps = _INSTANCES * _STEPS_PER_INSTANCE
    _check_counts(
        metrics, "throughput metrics", requested_steps=steps, validated_steps=steps, failed_steps=0
    )
    return dict(
        instances=_INSTANCES, requested_steps=steps, validated_steps=steps, strict_overlap=True
    )
