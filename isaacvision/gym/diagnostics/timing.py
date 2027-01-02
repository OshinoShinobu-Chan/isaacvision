"""Check J835 lockstep timing in one local game."""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict
from itertools import zip_longest
from pathlib import Path
from random import Random
from time import monotonic_ns
from types import FrameType
from typing import NoReturn, cast

import numpy as np
from numpy.typing import NDArray

from ..bridge.actions import ESC, KEYS, MOVE, SHOOT
from ..bridge.protocol import Frame, held_mask
from ..config import Config, load_config
from ..env import IsaacEnv, open_game
from .replay import Recorder, _check_parent, _rename_noreplace, _staging, frames
from .throughput import _evidence, _output_path, _seed, _usage
from .verify import (
    _START,
    GAME_VERSION,
    PLATFORM,
    _check_gameplay_queries,
    _ordered,
    _require,
    _step_ready,
    render_settings,
)

# Gameplay-only movement and shooting. Keep reversals near spawn; the last
# two holds are deliberately longer than a one-update tap.
_SCRIPT = (
    (0, 8 | 16, 2 | 64, 8 | 32, 2 | 128, 0, 9 | 16, 6 | 64, 0)
    + (8 | 16,) * 8
    + (2 | 16,) * 8
    + (0,) * 3
)
_ESCAPE = (0, ESC, ESC, 0)
_MODES = ("scripted", "random", "escape")
_OPPOSITE = {1: 4, 4: 1, 2: 8, 8: 2, 3: 12, 12: 3, 9: 6, 6: 9}
_PRNG_SEED = 835
_MAX_DISPLACEMENT = 64
MIN_STEPS = 4 * len(_SCRIPT) + len(_ESCAPE)
MAX_STEPS = 12_000
_MAX_REPORT_BYTES = 32 << 20
_REPLAY_STEPS = 2
_MAX_REPLAY_RGB_BYTES = 64 << 20
_MAX_REPLAY_DISK_BYTES = 72 << 20
_STEP_FIELDS = (
    "source_ready_ns source_tick source_present proposed selected dispatched received "
    "selected_ns dispatched_ns response_ns ready_ns at_ns dropped intervening_renders escape_present "
    "paired valid identical_pixels terminated truncated paused kind state"
).split()
_STEP_TEXT = {
    "reason": {
        "unpaired",
        "input_mismatch",
        "death",
        "ending",
        "game disconnected",
        "game socket disconnected",
        "game response deadline",
        "foreground game lost",
        "disconnected or unsolicited game response before step",
        "out-of-order update or render",
        "missing or stale Esc acknowledgement",
        "invalid Esc transition timing",
        "game stopped: missed_update",
        "game stopped: mixed_tick",
        "game stopped: mixed_input",
        "game stopped: mixed_pressed",
        "game stopped: mixed_trigger",
        "game stopped: exit",
    },
    "transition": {"pause", "resume"},
    "error_type": {
        "OSError",
        "ValueError",
        "RuntimeError",
        "ConnectionError",
        "ConnectionAbortedError",
        "ConnectionResetError",
        "BrokenPipeError",
        "TimeoutError",
        "PermissionError",
    },
}
_PlanEntry = tuple[str, int, Sequence[int]]
_Clips = dict[str, list[tuple[dict[str, object], NDArray[np.uint8]]]]


def _random_clip(rng: Random) -> list[int]:
    # Use the seeded Random.random() stream (whose sequence Python guarantees).
    # Randomize the hold, shot and move; mirror the move before the next pulse.
    result = [0]
    while len(result) < len(_SCRIPT):
        move = MOVE[1 + int(rng.random() * (len(MOVE) - 1))]
        shot = SHOOT[int(rng.random() * len(SHOOT))]
        hold = 1 + int(rng.random() * 3)
        pulse = (move | shot,) * hold + (_OPPOSITE[move] | shot,) * hold + (0,)
        remaining = len(_SCRIPT) - len(result)
        result.extend(pulse if len(pulse) <= remaining else (0,) * remaining)
    return result


def _plan(base_seed: int, steps: int) -> Iterator[_PlanEntry]:
    ordinary = steps - len(_ESCAPE)
    scripted, random = (ordinary + 1) // 2, ordinary // 2
    rng = Random(_PRNG_SEED)
    groups = (
        [
            ("scripted", base_seed, _SCRIPT[: min(len(_SCRIPT), left)])
            for left in range(scripted, 0, -len(_SCRIPT))
        ],
        [
            ("random", _seed(base_seed, 1), _random_clip(rng)[: min(len(_SCRIPT), left)])
            for left in range(random, 0, -len(_SCRIPT))
        ],
    )
    for pair in zip_longest(*groups):
        yield from (entry for entry in pair if entry is not None)
    yield "escape", _seed(base_seed, 2), _ESCAPE


def _step_evidence(info: Mapping[str, object]) -> dict[str, object]:
    """Copy known protocol fields only; errors and extra info can contain local paths."""
    evidence: dict[str, object] = {key: info[key] for key in _STEP_FIELDS if key in info}
    for key, choices in _STEP_TEXT.items():
        if info.get(key) in choices:
            evidence[key] = info[key]
    if "close_error" in info:
        evidence["cleanup_error"] = True
    return evidence


def _reset(
    start: dict, episode: dict, previous: Frame | None, signatures: dict[str, tuple]
) -> tuple[Frame, int]:
    ready = _ordered(
        start, ("ready_ns",), episode["reset_called_ns"], episode["reset_returned_ns"], "reset"
    )
    state: Frame = start["state"]
    _require(
        state["stage"] == 1 and state["clear"] == 1 and state["extra_animation"] == 0,
        "reset did not start in a clear first-stage room without animation",
    )
    if previous is None:
        episode["cold_start"] = start["cold_start"]
    else:
        _require(previous["present"] < state["present"], "reset: stale presentation")
    episode.update(admission=start["admission"], start=state, ready_ns=ready)
    signature = tuple(state[key] for key in _START)
    _require(
        signature == signatures.setdefault(state["seed"], signature), "same-seed start changed"
    )
    return state, ready


def _safe_scene(start: Frame, state: Frame, mask: int) -> None:
    # IV2 already preserves resources on pause. Without extra animations it
    # also requires both direction queries and precludes frozen renders.
    if not state["paused"]:
        _check_gameplay_queries(state, mask, "action receipt")
        for key in ("red_hearts", "soul_hearts", "bombs", "active", "charge", "card", "pill"):
            _require(state[key] == start[key], f"controlled starting room: inconsistent {key}")
    for key in ("clear", "extra_animation"):
        _require(state[key] == start[key], f"controlled starting room: inconsistent {key}")
    _require(
        (state["x"] - start["x"]) ** 2 + (state["y"] - start["y"]) ** 2 <= _MAX_DISPLACEMENT**2,
        "movement exceeded the starting-room displacement limit",
    )


def _check_sample(
    row: dict,
    info: dict,
    terminated: bool,
    truncated: bool,
    start: Frame,
    old: Frame,
    ready: int,
) -> tuple[Frame, int]:
    mask = row["requested"]
    called, limit = row["called_ns"], row["returned_ns"]
    if info["kind"] == "fault":
        phase_times = (key for key in ("dispatched_ns", "response_ns") if key in info)
        _ordered(info, ("selected_ns", *phase_times, "at_ns"), called, limit, "fault")
        row["outcome"] = "environment_fault"
        raise ValueError("environment returned a fault without a next frame")

    if terminated:
        _ordered(
            info, ("selected_ns", "dispatched_ns", "response_ns"), called, limit, "action reply"
        )
        row["outcome"] = "natural_termination"
        raise ValueError("unexpected natural termination in the controlled room")

    next_ready = _step_ready(info, ready, (called, limit), "next frame")
    state: Frame = info["state"]
    entering_pause = mask == ESC and not old["paused"]
    renders = state["present"] - old["present"]
    updates = state["tick"] - old["tick"]
    dropped = updates - int(not entering_pause)
    # The environment already pairs the native frame and input. Count only
    # exact two-presentation gameplay pairs for this workload.
    paired = info["paired"] and (mask == ESC or renders == 2)
    row["recomputed"] = dict(
        unique_pair=paired,
        action_receipt_valid=paired and info["valid"],
        actual_held_mask=held_mask(state),
        input_tick=state["input_tick"],
        logical_update_delta=updates,
        missing_updates=max(0, dropped),
        presentation_delta=renders,
        unexpected_presentation_delta=renders - 2 if mask != ESC else None,
        repeated_present=renders == 0,
        identical_pixels=info["identical_pixels"],
    )
    _require("next_segment" not in info, "action left the controlled starting room")
    _require(not dropped, "logical update was lost or out of order")
    if mask != ESC:
        _require(renders == 2, "unexpected gameplay presentation delta")
    _require(not truncated, "invalid frame pairing or input receipts")
    _safe_scene(start, state, mask)
    return state, next_ready


def _collect(
    env: IsaacEnv,
    plan: Sequence[_PlanEntry],
    report: dict,
    progress: dict[str, str],
    clips: _Clips | None,
) -> None:
    report.update(instance=env.instance, isolation=env.isolation)
    state = None
    signatures: dict[str, tuple] = {}
    for index, (mode, seed, masks) in enumerate(plan):
        progress["phase"] = "reset"
        attempts: list[dict[str, object]] = []
        episode: dict = dict(
            group=mode,
            seed=seed,
            instance=env.instance,
            segment=f"{env.instance}:{index + 2}",
            planned_actions=list(masks),
            attempts=attempts,
            reset_called_ns=monotonic_ns(),
        )
        report["episodes"].append(episode)
        try:
            rgb, start = env.reset(seed=seed)
        finally:
            episode["reset_returned_ns"] = monotonic_ns()
        progress["phase"] = "reset_validation"
        origin, ready = _reset(start, episode, state, signatures)
        state = origin
        clip = None
        if clips is not None and mode != "escape" and mode not in clips:
            # env.reset/step return privately owned arrays. Keep only this bounded
            # prefix, and encode/write it after the game and timers have stopped.
            clip = clips[mode] = [
                (
                    dict(
                        kind="reset",
                        instance=env.instance,
                        segment=episode["segment"],
                        seed=state["seed"],
                        ready_ns=ready,
                        paused=False,
                        state=state,
                        admission=start["admission"],
                    ),
                    rgb,
                )
            ]
        for number, mask in enumerate(masks, 1):
            progress["phase"] = "step"
            decision_ns = monotonic_ns()
            row: dict[str, object] = dict(
                requested=mask, decision_ns=decision_ns, outcome="unvalidated"
            )
            row["called_ns"] = monotonic_ns()
            attempts.append(row)
            try:
                next_rgb, _, terminated, truncated, info = env.step(mask)
            finally:
                row["returned_ns"] = monotonic_ns()
            receipt = _step_evidence(info)
            row["receipt"] = receipt
            progress["phase"] = "step_validation"
            state, ready = _check_sample(
                row,
                info,
                terminated,
                truncated,
                origin,
                state,
                ready,
            )
            row["outcome"] = "validated"
            if clip is not None and number <= _REPLAY_STEPS:
                clip.append(
                    (
                        {**receipt, "instance": env.instance, "segment": episode["segment"]},
                        next_rgb,
                    )
                )
        episode["boundary"] = dict(
            kind="close",
            at_ns=monotonic_ns(),
            source_ready_ns=ready,
            source_tick=state["tick"],
            source_present=state["present"],
            terminated=False,
            truncated=True,
            reason="scheduled_reset" if index + 1 < len(plan) else "step_budget",
        )


def _failure(exc: BaseException, phase: str, report: dict) -> None:
    failure: dict[str, str | int | None] = dict(
        phase=phase, error_type=type(exc).__name__, at_ns=monotonic_ns()
    )
    if phase.endswith("_validation") and isinstance(exc, ValueError):
        # Validators refer to named fields only. Never persist exceptions from
        # game/launcher calls (including Wine log notes), or from file I/O.
        failure["detail"] = str(exc)
    if phase in ("reset", "reset_validation", "step", "step_validation") and report["episodes"]:
        episode = report["episodes"][-1]
        if "boundary" not in episode:
            attempts = episode["attempts"]
            terminal = bool(attempts and attempts[-1]["outcome"] == "natural_termination")
            episode["boundary"] = dict(
                kind="close" if terminal else "fault",
                at_ns=failure["at_ns"],
                terminated=terminal,
                truncated=not terminal,
                reason="natural_termination" if terminal else "diagnostic_stopped",
            )
            failure.update(segment=episode["segment"], attempted_step=len(attempts) or None)
    report["failures"].append(failure)


def _run_game(
    config: Config, plan: Sequence[_PlanEntry], report: dict, clips: _Clips | None
) -> dict[str, int]:
    progress = dict(phase="action_report")
    clocks = dict(open_called_ns=monotonic_ns())
    try:
        report["evidence"] = _evidence(config)
        session = open_game(config=config)
        _require(
            _evidence(config) == report["evidence"], "action evidence changed during validation"
        )
        clocks["action_report_verified_ns"] = monotonic_ns()
        progress["phase"] = "launch"
        with session as env:
            clocks["open_returned_ns"] = monotonic_ns()
            try:
                _collect(env, plan, report, progress, clips)
            except (Exception, KeyboardInterrupt) as exc:
                _failure(exc, progress["phase"], report)
            finally:
                progress["phase"] = "close"
                clocks["close_called_ns"] = monotonic_ns()
        clocks["close_returned_ns"] = monotonic_ns()
        if not report["failures"]:
            progress["phase"] = "evidence_recheck"
            _require(_evidence(config) == report["evidence"], "action or runtime evidence changed")
    except (Exception, KeyboardInterrupt) as exc:
        _failure(exc, progress["phase"], report)
    return clocks


def _latencies(values: Iterable[int]) -> dict[str, int] | None:
    values = sorted(values)
    if not values:
        return None
    count = len(values)
    return dict(
        count=count,
        total_ns=sum(values),
        min_ns=values[0],
        max_ns=values[-1],
        p50_ns=values[(count + 1) // 2 - 1],
        p95_ns=values[(95 * count + 99) // 100 - 1],
    )


def _metrics(episodes: Sequence[dict], requested: int, *, continuous: bool = False) -> dict:
    rows = [row for episode in episodes for row in episode["attempts"]]
    good = [row for row in rows if row["outcome"] == "validated"]
    checks = [row["recomputed"] for row in rows if "recomputed" in row]
    attempts, pairs = len(rows), sum(check["unique_pair"] for check in checks)
    walls = [e["boundary"]["at_ns"] - e["reset_called_ns"] for e in episodes]
    if walls and continuous:
        walls = [episodes[-1]["boundary"]["at_ns"] - episodes[0]["reset_called_ns"]]
    wall = sum(walls) / 10**9 if walls else None
    return dict(
        requested=requested,
        attempted=attempts,
        unattempted=requested - attempts,
        validated=len(good),
        unvalidated_attempts=attempts - len(good),
        unique_pairs=pairs,
        unique_pair_rate=pairs / attempts if attempts else None,
        valid_action_receipts=sum(check["action_receipt_valid"] for check in checks),
        validated_logical_updates=sum(row["recomputed"]["logical_update_delta"] for row in good),
        unavailable_frame_evidence=attempts - len(checks),
        missing_logical_updates=sum(check["missing_updates"] for check in checks),
        unexpected_gameplay_presentations=sum(
            check["unexpected_presentation_delta"] not in (0, None) for check in checks
        ),
        repeated_presentations=sum(check["repeated_present"] for check in checks),
        pixel_comparisons=sum("identical_pixels" in check for check in checks),
        repeated_rgb=sum(check.get("identical_pixels", False) for check in checks),
        natural_terminations=sum(e["boundary"]["terminated"] for e in episodes),
        planned_truncations=sum(
            e["boundary"]["reason"] in ("scheduled_reset", "step_budget") for e in episodes
        ),
        unplanned_truncations=sum(e["boundary"]["kind"] == "fault" for e in episodes),
        reset_and_wait_wall_s=wall,
        validated_calls_per_s=len(good) / wall if wall else None,
        reset_call=_latencies(
            e["reset_returned_ns"] - e["reset_called_ns"]
            for e in episodes
            if "reset_returned_ns" in e
        ),
        step_call=_latencies(
            row["returned_ns"] - row["called_ns"] for row in rows if "returned_ns" in row
        ),
        dispatch_to_response=_latencies(
            row["receipt"]["response_ns"] - row["receipt"]["dispatched_ns"] for row in good
        ),
        response_to_rgb_ready=_latencies(
            row["receipt"]["ready_ns"] - row["receipt"]["response_ns"] for row in good
        ),
        source_ready_to_dispatch=_latencies(
            row["receipt"]["dispatched_ns"] - row["receipt"]["source_ready_ns"] for row in good
        ),
    )


def _manifest(plan: Sequence[_PlanEntry], episodes: Sequence[dict]) -> dict:
    return dict(
        purpose="local timing diagnostics only",
        grouping="all episodes sharing an exact J835 game seed stay in one diagnostic group",
        training_eligible=False,
        seed_groups=[
            dict(
                group=mode,
                seed=next(seed for group, seed, _ in plan if group == mode),
                segments=[e["segment"] for e in episodes if e["group"] == mode],
            )
            for mode in _MODES
        ],
    )


def _write_replay(path: Path, config: Config, clips: _Clips, manifest: dict) -> list[dict]:
    records, groups = [], []
    for mode, clip in clips.items():
        start, last = clip[0][0], clip[-1][0]
        last_state = cast(Frame, last["state"])
        original = next(group for group in manifest["seed_groups"] if group["group"] == mode)
        groups.append(
            dict(
                group=mode,
                seed=original["seed"],
                segment=start["segment"],
                first_record=len(records),
                rgb_frames=len(clip),
            )
        )
        records.extend(clip)
        records.append(
            (
                dict(
                    kind="close",
                    reason="diagnostic_sample_limit",
                    instance=start["instance"],
                    segment=start["segment"],
                    at_ns=last["ready_ns"],
                    source_ready_ns=last["ready_ns"],
                    source_tick=last_state["tick"],
                    source_present=last_state["present"],
                    terminated=False,
                    truncated=True,
                ),
                None,
            )
        )
    metadata = dict(
        task="timing",
        training_eligible=False,
        purpose=manifest["purpose"],
        groups=groups,
        size=list(config.display.size),
        hide_minimap=config.display.hide_minimap,
        clock="monotonic_ns",
        game=GAME_VERSION,
    )
    with Recorder(path, metadata, max_bytes=_MAX_REPLAY_DISK_BYTES) as recorder:
        for row, rgb in records:
            recorder.append(row, rgb)
    for (expected, expected_rgb), (actual, actual_rgb) in zip(records, frames(path), strict=True):
        _require(expected == actual, "published replay record differs")
        _require(
            (expected_rgb is None and actual_rgb is None)
            or (expected_rgb is not None and np.array_equal(expected_rgb, actual_rgb)),
            "published replay RGB differs",
        )
    return groups


def _publish(path: Path, report: dict) -> None:
    with _staging(path, create_parent=False) as (parent, name, stage):
        fd = os.open("report.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=stage)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(report, stream, allow_nan=False, separators=(",", ":"))
            stream.write("\n")
            stream.flush()
            _require(os.fstat(stream.fileno()).st_size <= _MAX_REPORT_BYTES, "report size exceeded")
        _check_parent(path, parent)
        _rename_noreplace(stage, "report.json", parent, path)


def run_timing(
    config: Config,
    *,
    steps: int,
    output: Path | str,
    replay: Path | str | None = None,
) -> bool:
    """Run one bounded local session, publishing a new report even on a live failure.

    The caller supplies a step budget between MIN_STEPS and MAX_STEPS.
    A True return means the complete plan and any explicitly requested replay
    passed the evidence checks. Planned close/reset boundaries are truncations,
    separate from natural ends or failures. The output is diagnostic only.
    """
    _require(sys.platform == "linux", "the local timing diagnostic requires Linux")
    output = _output_path(output, config)
    _require(output.suffix == ".json", "output must be a new JSON file")
    if replay is not None:
        replay = _output_path(replay, config)
        _require(output != replay, "report and replay must use separate destinations")
        width, height = config.display.size
        _require(
            2 * (1 + _REPLAY_STEPS) * width * height * 3 <= _MAX_REPLAY_RGB_BYTES,
            "RGB size exceeds the replay buffer budget; use timing without replay",
        )
    plan = list(_plan(config.runtime.comparison_seed, steps))
    clips: _Clips = {}
    episodes: list[dict] = []
    failures: list[dict[str, object]] = []
    replay_evidence: dict[str, object] = dict(requested=replay is not None, verified=False)
    report = dict(
        task="timing",
        version=2,
        passed=False,
        training_eligible=False,
        instances=1,
        clock="monotonic_ns",
        game=GAME_VERSION,
        platform=PLATFORM,
        controller=config.runtime.control,
        render=render_settings(config),
        timeouts=asdict(config.timeouts),
        bindings=list(KEYS),
        frame_repeat=1,
        baseline_sha256=config.admission.baseline_sha256,
        requested_steps=steps,
        random_seed=_PRNG_SEED,
        prng="Python Random.random",
        max_clip_steps=len(_SCRIPT),
        max_start_displacement=_MAX_DISPLACEMENT,
        repeated_rgb_scope="consecutive RGB within the same segment; equality is not a lost update",
        receipt_clock_scope=(
            "input_tick is the game's logical update; response_ns is the host receipt time. "
            "Esc uses an observed native menu edge, not a host-clock game input timestamp."
        ),
        episodes=episodes,
        failures=failures,
        replay=replay_evidence,
    )
    clocks = _run_game(config, plan, report, clips if replay is not None else None)
    report["game_finished_ns"] = monotonic_ns()
    report.update(clocks)
    report["lifecycle_ns"] = {
        name: clocks[end] - clocks[start] if start in clocks and end in clocks else None
        for name, start, end in (
            ("action_report_verification", "open_called_ns", "action_report_verified_ns"),
            ("launch", "action_report_verified_ns", "open_returned_ns"),
            ("teardown", "close_called_ns", "close_returned_ns"),
        )
    }
    report["resources"] = _usage()
    report["resource_scope"] = (
        "Linux getrusage through game teardown: process and waited-child lifetime watermarks. "
        "Child RSS is a largest-child watermark; concurrent, detached and GPU usage are not measured."
    )
    manifest = report["diagnostic_manifest"] = _manifest(plan, episodes)
    playable = [ep for ep in episodes if ep["group"] != "escape"]
    report["gameplay"] = _metrics(playable, steps - len(_ESCAPE), continuous=True)
    report["by_group"] = {
        mode: _metrics(
            [e for e in episodes if e["group"] == mode],
            sum(len(masks) for group, _, masks in plan if group == mode),
        )
        for mode in _MODES
    }
    if not failures and replay is not None:
        started = monotonic_ns()
        try:
            _output_path(output, config)
            _output_path(replay, config)
            groups = _write_replay(replay, config, clips, manifest)
            replay_evidence.update(verified=True, groups=groups)
        except (Exception, KeyboardInterrupt) as exc:
            _failure(exc, "replay", report)
        finally:
            replay_evidence["write_and_verify_ns"] = monotonic_ns() - started
    passed = report["passed"] = not failures
    _output_path(output, config)
    _publish(output, report)
    return passed


def _interrupt(_signum: int, _frame: FrameType | None) -> NoReturn:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise KeyboardInterrupt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, required=True, help="Local TOML overrides")
    parser.add_argument("--output", required=True, help="New JSON file in an existing directory")
    parser.add_argument(
        "--steps",
        type=int,
        required=True,
        help=f"Total game calls across scripted, random and Esc groups ({MIN_STEPS}–{MAX_STEPS})",
    )
    parser.add_argument("--replay", help="New directory for six gameplay RGB frames; local only")
    args = parser.parse_args(argv)
    if not MIN_STEPS <= args.steps <= MAX_STEPS:
        parser.error(f"--steps must be in [{MIN_STEPS}, {MAX_STEPS}]")
    previous = signal.signal(signal.SIGTERM, _interrupt)
    try:
        passed = run_timing(
            load_config(args.config),
            steps=args.steps,
            output=args.output,
            replay=args.replay,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"timing could not publish a report: {type(exc).__name__}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("timing interrupted before report publication", file=sys.stderr)
        return 1
    finally:
        signal.signal(signal.SIGTERM, previous)
    if not passed:
        print(f"Timing stopped; see diagnostic report: {args.output}", file=sys.stderr)
        return 1
    print(f"Verified timing diagnostic: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
