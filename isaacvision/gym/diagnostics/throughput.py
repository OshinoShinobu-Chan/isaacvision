"""Measure one local run with 1, 2, or 4 isolated games."""

from __future__ import annotations

import argparse
import hashlib
import math
import multiprocessing as mp
import os
import re
import resource
import signal
import sys
from collections.abc import Collection, Iterable
from dataclasses import asdict
from itertools import pairwise
from multiprocessing.connection import Connection, wait
from pathlib import Path
from statistics import mean
from time import monotonic, monotonic_ns
from types import FrameType
from typing import Any, NoReturn, cast

from isaacvision.config.paths import checked_path

from ..bridge.actions import KEYS
from ..bridge.protocol import Frame, encode_seed
from ..config import Config, load_config
from ..env import IsaacEnv, open_game
from .compare import _publish
from .runtime_identity import runtime_identity
from .verify import (
    GAME_VERSION,
    _cold_start,
    _decode_report,
    _fields,
    _isolation,
    _ordered,
    _read_report,
    _require,
    _reset_admission,
    _reset_frame,
    _step,
    render_settings,
    source_hashes,
    verified_evidence,
)

MAX_STEPS = 240
_MAX_DISPLACEMENT = 32
_NS = 10**9
_COUNTS = (1, 2, 4)
# One-tick opposite pulses with neutral intervals limit drift. Each worker's
# first action is distinct even if the request is for only one step.
_SCRIPTS = (
    (8 | 16, 0, 2 | 16, 0, 0, 0),
    (2 | 32, 0, 8 | 32, 0, 0, 0),
    (1 | 64, 0, 4 | 64, 0, 0, 0),
    (4 | 128, 0, 1 | 128, 0, 0, 0),
)
_RECEIPT_KEYS = (
    "kind instance segment source_ready_ns source_tick source_present proposed selected "
    "dispatched received selected_ns dispatched_ns response_ns ready_ns terminated truncated "
    "valid paired dropped intervening_renders paused identical_pixels"
).split()
_STEP_KEYS = {*_RECEIPT_KEYS, "called_ns", "returned_ns", "state"}
_RESET_TIMES = ("opened_ns", "opened_ready_ns", "reset_started_ns", "ready_ns", "reset_finished_ns")
_READY_KEYS = {
    *_RESET_TIMES,
    "instance",
    "isolation",
    "seed",
    "segment",
    "start",
    "cold_start",
    "admission",
    "evidence",
}
_SESSION_KEYS = _READY_KEYS | {"gate_seen_ns", "closed_ns", "resources", "steps"}
_RESOURCE_SCOPE = (
    "Linux getrusage: each process lifetime to readout; waited_children.max_rss_kib "
    "is a largest-child watermark, not a sum or concurrent peak. Unreaped/detached "
    "processes, host/GPU memory and cgroup totals are not measured."
)


class _Cancelled(BaseException):
    pass


def _interrupt(_signum: int, _frame: FrameType | None) -> NoReturn:
    # Preserve the launcher's context unwinding if a second signal arrives.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise _Cancelled


def _interrupt_coordinator(_signum: int, _frame: FrameType | None) -> NoReturn:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise KeyboardInterrupt


def _seed(base: int, index: int) -> int:
    return (base - 1 + index) % 0xFFFFFFFF + 1


def _output_path(path: Path | str, config: Config) -> Path:
    raw = os.fspath(path)
    path = checked_path(Path(raw).expanduser())
    _require(
        bool(path.name) and not raw.endswith("/") and not re.search(r"[\x00-\x1f\x7f]", raw),
        "output must specify an unambiguous new file",
    )
    if path.exists() or path.is_symlink():
        raise FileExistsError("refusing to overwrite the throughput report")
    _require(path.parent.is_dir(), "output directory must already exist")
    _require(
        not path.is_relative_to(config.paths.game_dir.resolve())
        and path != config.paths.action_report.resolve()
        and path != config.admission.baseline_file.resolve(),
        "output must be outside the game and separate from action and save evidence",
    )
    return path


def _evidence(config: Config) -> dict[str, object]:
    comparison = _read_report(config.paths.action_report, "comparison", config)
    return dict(
        runtime_identity=runtime_identity(config),
        sources=source_hashes(config),
        comparison_sha256=hashlib.sha256(comparison).hexdigest(),
    )


def _keys(record: object, expected: set[str], where: str) -> dict[str, Any]:
    if not isinstance(record, dict) or record.keys() != expected:
        raise ValueError(f"{where}: unexpected fields")
    return record


def _reset(env: IsaacEnv, seed: int, opened_ns: int, opened_ready_ns: int) -> dict:
    reset_started_ns = monotonic_ns()
    _, start = env.reset(seed=seed)
    reset_finished_ns = monotonic_ns()
    return dict(
        instance=env.instance,
        isolation=env.isolation,
        seed=seed,
        segment=start["segment"],
        opened_ns=opened_ns,
        opened_ready_ns=opened_ready_ns,
        reset_started_ns=reset_started_ns,
        reset_finished_ns=reset_finished_ns,
        ready_ns=start["ready_ns"],
        start=start["state"],
        cold_start=start["cold_start"],
        admission=start["admission"],
    )


def _check_start(
    session: dict, config: Config, index: int, lower: int, upper: int, where: str
) -> tuple[Frame, tuple[str, str, int, str, str]]:
    _ordered(session, _RESET_TIMES, lower, upper, where)
    identity = _isolation(session, where)
    instance, _, _, _, save_id = identity
    seed = _seed(config.runtime.comparison_seed, index)
    _fields(session, dict(seed=seed, segment=f"{instance}:2"), where)
    state = _reset_frame(session["start"], encode_seed(seed), 2, where)
    baseline = config.admission.baseline_sha256
    cold = _cold_start(session, baseline, instance, save_id, f"{where} cold_start")
    _reset_admission(session, state, cold, {cold["log_sha256"]}, where)
    return state, identity


def _checked_step(env: IsaacEnv, origin: Frame, mask: int) -> dict[str, object]:
    called_ns = monotonic_ns()
    _, _, _, _, info = env.step(mask)
    returned_ns = monotonic_ns()
    _require(info["valid"], "step ended, truncated or left the controlled room")
    state: Frame = info["state"]
    # Stop an unsafe trajectory locally before another action. The coordinator
    # audits gameplay queries and effects on the actual message it receives.
    _check_scene(origin, state, "step")
    record: dict[str, object] = {key: info[key] for key in _RECEIPT_KEYS}
    record.update(called_ns=called_ns, returned_ns=returned_ns, state=state)
    return record


def _check_receipt(
    raw: object,
    config: Config,
    start: dict,
    old: Frame,
    ready: int,
    mask: int,
    where: str,
    lower: int,
    upper: int,
) -> Frame:
    info = _keys(raw, _STEP_KEYS, where)
    _ordered(info, ("called_ns", "returned_ns"), lower, upper, where)
    state, _ = _step(
        info,
        mask,
        start["instance"],
        start["segment"],
        old,
        ready,
        (info["called_ns"], info["returned_ns"]),
        config.display.pause_renders,
        where,
    )
    _check_scene(start["start"], state, where)
    return state


def _check_scene(origin: Frame, state: Frame, where: str) -> None:
    # This gate admits only animation-free frames. IV2 therefore requires
    # full direction queries and the ordinary two-render interval on every step.
    for key in ("clear", "red_hearts", "soul_hearts", "extra_animation"):
        _require(state[key] == origin[key], f"{where} safety: inconsistent {key}")
    _require(
        math.hypot(state["x"] - origin["x"], state["y"] - origin["y"]) <= _MAX_DISPLACEMENT,
        f"{where}: moved too far from its starting position",
    )


def _usage() -> dict[str, dict[str, int | float]]:
    def counters(kind: int) -> dict[str, int | float]:
        usage = resource.getrusage(kind)
        return dict(max_rss_kib=usage.ru_maxrss, user_s=usage.ru_utime, system_s=usage.ru_stime)

    return dict(
        process=counters(resource.RUSAGE_SELF), waited_children=counters(resource.RUSAGE_CHILDREN)
    )


def _worker(config: Config, index: int, seed: int, steps: int, channel: Connection) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, _interrupt)
    with channel:
        phase = "open"
        number = None
        try:
            if channel.poll():
                return
            evidence = _evidence(config)
            opened_ns = monotonic_ns()
            with open_game(config=config) as env:
                try:
                    opened_ready_ns = monotonic_ns()
                    if channel.poll():
                        return
                    phase = "reset"
                    start = _reset(env, seed, opened_ns, opened_ready_ns)
                    start["evidence"] = evidence
                    channel.send(("ready", start))
                    phase = "gate"
                    if not channel.poll(config.timeouts.idle):
                        raise TimeoutError("start gate timed out")
                    if channel.recv() != "start":
                        return
                    gate_seen_ns = monotonic_ns()
                    channel.send(("started", gate_seen_ns))
                    phase = "step"
                    origin = start["start"]
                    script = _SCRIPTS[index]
                    for number in range(1, steps + 1):
                        if channel.poll():
                            return  # Parent cancelled or disconnected.
                        mask = script[(number - 1) % len(script)]
                        record = _checked_step(env, origin, mask)
                        channel.send(("step", record))
                    phase = "close"
                except Exception as exc:
                    # Notify peers before unwinding. Exceptions from the game can
                    # include local paths or log content; only report their type.
                    previous_phase, phase = phase, "close"
                    channel.send(("failed", (previous_phase, number, type(exc).__name__)))
                    return
            channel.send(("closed", (monotonic_ns(), _usage())))
        except (EOFError, BrokenPipeError, _Cancelled):
            return
        except Exception as exc:
            try:
                channel.send(("failed", (phase, number, type(exc).__name__)))
            except OSError:
                # Closing can fail even after the parent cancelled the pipe.
                raise SystemExit(1) from None


def _receive(
    deadlines: dict[Connection, float], indices: dict[Connection, int]
) -> tuple[Connection, int, str, Any]:
    while True:
        ready = wait(deadlines, timeout=max(0, min(deadlines.values()) - monotonic()))
        now = monotonic()
        for channel in deadlines.keys() - set(ready):
            if now >= deadlines[channel]:
                raise TimeoutError(
                    f"instance {indices[channel] + 1} made no progress before deadline"
                )
        if ready:
            break
    # wait() returns the original objects, with a broader type than this pool uses.
    channel = cast(Connection, ready[0])
    index = indices[channel]
    try:
        message = channel.recv()
    except (EOFError, OSError) as exc:
        raise RuntimeError(f"instance {index + 1} exited without a completion record") from exc
    _require(
        type(message) is tuple and len(message) == 2 and isinstance(message[0], str),
        f"instance {index + 1}: malformed worker message",
    )
    kind, value = message
    if kind == "failed":
        _require(type(value) is tuple and len(value) == 3, "malformed worker failure")
        phase, number, error = value
        position = f" step {number}" if phase == "step" else f" {phase}"
        raise RuntimeError(f"instance {index + 1}{position}: {error}")
    return channel, index, kind, value


def _finish_workers(processes, channels, budget, stop):
    # Closing the private pipes tells running workers to stop before another
    # dispatch. Let the launcher close its own game, Wine server and Xvfb.
    for channel in channels:
        channel.close()
    deadline = monotonic() + budget
    for proc in processes:
        proc.join(max(0, deadline - monotonic()))
    stragglers = [proc for proc in processes if proc.is_alive()]
    for proc in stragglers:
        proc.terminate()
    deadline = monotonic() + budget
    for proc in stragglers:
        proc.join(max(0, deadline - monotonic()))
    forced = [proc for proc in stragglers if proc.is_alive()]
    for proc in forced:
        proc.kill()
    deadline = monotonic() + stop
    for proc in forced:
        proc.join(max(0, deadline - monotonic()))
    clean_exits = all(proc.exitcode == 0 for proc in processes)
    for proc in processes:
        if not proc.is_alive():
            proc.close()
    return not stragglers and clean_exits


def _check_independence(
    sessions: Collection[dict],
    identities: Iterable[tuple[str, str, int, str, str]],
    evidence: dict[str, object],
) -> None:
    for session in sessions:
        _fields(session, {"evidence": evidence}, "worker")
    _require(
        all(len(set(values)) == len(sessions) for values in zip(*identities, strict=True)),
        "workers share an instance, display, port, prefix, or save ID",
    )
    logs = {
        session[key]["log_sha256"] for session in sessions for key in ("cold_start", "admission")
    }
    _require(
        len(logs) == 2 * len(sessions), "workers share native cold-start or reset log evidence"
    )


def _collect(
    config: Config, instances: int, steps: int, started_ns: int, evidence: dict[str, object]
) -> tuple[list[dict], int]:
    times = config.timeouts
    step_budget = 2 * times.step + 3 * times.x11
    close_budget = 5 * times.stop + 2 * times.wineserver + 2 * times.x11
    startup_budget = (
        times.display_start
        + times.wine_setup
        + times.startup
        + times.connect
        + step_budget
        + 2 * times.step
        + 2 * times.x11
    )
    ctx = mp.get_context("spawn")
    processes, channels = [], {}
    sessions = [{} for _ in range(instances)]
    rows = [[] for _ in sessions]
    states: dict[int, Frame] = {}
    identities = []
    failure = None
    try:
        deadlines = {}
        for index in range(instances):
            seed = _seed(config.runtime.comparison_seed, index)
            parent, child = ctx.Pipe()
            channels[parent] = index
            with child:
                process = ctx.Process(target=_worker, args=(config, index, seed, steps, child))
                process.start()
                processes.append(process)
            deadlines[parent] = started_ns / _NS + startup_budget

        # Validate worker messages before using them to open the gate or compute
        # a result. The file verifier applies the same checks to stored records.
        while deadlines:
            channel, index, kind, value = _receive(deadlines, channels)
            _require(kind == "ready", "expected a verified reset before starting")
            where = f"instance {index + 1} reset"
            start = _keys(value, _READY_KEYS, where)
            states[index], identity = _check_start(
                start, config, index, started_ns, monotonic_ns(), where
            )
            identities.append(identity)
            sessions[index] = start
            del deadlines[channel]
            idle_deadline = start["ready_ns"] / _NS + times.idle
            deadlines = {key: min(limit, idle_deadline) for key, limit in deadlines.items()}

        _check_independence(sessions, identities, evidence)
        released_ns = monotonic_ns()
        _require(
            released_ns - min(s["ready_ns"] for s in sessions) < times.idle * _NS,
            "first ready game reached its idle limit before the start gate",
        )
        for channel in channels:
            channel.send("start")
            deadlines[channel] = released_ns / _NS + step_budget

        while deadlines:
            channel, index, kind, value = _receive(deadlines, channels)
            session, records = sessions[index], rows[index]
            if kind == "started":
                _require(
                    "gate_seen_ns" not in session
                    and type(value) is int
                    and released_ns <= value <= monotonic_ns(),
                    "invalid common start gate evidence",
                )
                session["gate_seen_ns"] = value
            elif kind == "step":
                _require(
                    "gate_seen_ns" in session and len(records) < steps,
                    "unexpected or early step",
                )
                previous = records[-1] if records else session
                lower = previous["returned_ns"] if records else session["gate_seen_ns"]
                script = _SCRIPTS[index]
                states[index] = _check_receipt(
                    value,
                    config,
                    session,
                    states[index],
                    previous["ready_ns"],
                    script[len(records) % len(script)],
                    f"instance {index + 1} step {len(records) + 1}",
                    lower,
                    monotonic_ns(),
                )
                records.append(value)
            else:
                _require(kind == "closed" and len(records) == steps, "incomplete step script")
                _require(type(value) is tuple and len(value) == 2, "malformed worker completion")
                session["closed_ns"], session["resources"] = value
                _check_close(
                    session, records[-1]["returned_ns"], monotonic_ns(), f"instance {index + 1}"
                )
                del deadlines[channel]
                continue
            deadlines[channel] = monotonic() + (
                close_budget if len(records) == steps else step_budget
            )
    except (OSError, RuntimeError, ValueError, KeyboardInterrupt) as exc:
        failure = exc
    finally:
        clean_exits = _finish_workers(processes, channels, close_budget, times.stop)
    if failure is not None or not clean_exits:
        requested, validated = instances * steps, sum(map(len, rows))
        rate = (requested - validated) / requested
        error = "interrupted" if isinstance(failure, KeyboardInterrupt) else str(failure or "")
        if not clean_exits:
            cleanup_error = "worker did not exit normally; isolated game cleanup is unconfirmed"
            error = f"{error}; {cleanup_error}" if error else cleanup_error
        raise RuntimeError(
            f"{error}; {validated}/{requested} requested steps validated "
            f"({rate:.2%} unvalidated, including cancelled or unattempted steps)"
        ) from failure
    for session, records in zip(sessions, rows, strict=True):
        session["steps"] = records
    return sessions, released_ns


def _overlap(sessions: Iterable[dict]) -> dict[str, int]:
    """Find a positive common intersection of actual dispatch-to-response intervals."""
    streams = [iter(session["steps"]) for session in sessions]
    heads = [next(stream) for stream in streams]
    while True:
        start = max(row["dispatched_ns"] for row in heads)
        first_end = min(range(len(heads)), key=lambda i: heads[i]["response_ns"])
        end = heads[first_end]["response_ns"]
        if start < end:
            return dict(started_ns=start, finished_ns=end)
        heads[first_end] = next(streams[first_end], None)
        if heads[first_end] is None:
            raise ValueError("step dispatch-to-response intervals do not strictly overlap")


def _metrics(sessions: list[dict], started_ns: int, finished_ns: int, steps: int) -> dict:
    def summary(values: list[int]) -> dict[str, float]:
        return dict(min_s=min(values) / _NS, mean_s=mean(values) / _NS, max_s=max(values) / _NS)

    count = len(sessions) * steps
    last = max(session["steps"][-1]["ready_ns"] for session in sessions)
    effective_window = (last - min(session["reset_started_ns"] for session in sessions)) / _NS
    cold_window = (last - started_ns) / _NS
    full_window = (finished_ns - started_ns) / _NS
    gaps = [
        following["called_ns"] - previous["returned_ns"]
        for session in sessions
        for previous, following in pairwise(session["steps"])
    ]
    return dict(
        requested_steps=count,
        validated_steps=count,
        failed_steps=0,
        failed_step_rate=0.0,
        cold_wall_s=cold_window,
        cold_steps_per_s=count / cold_window,
        full_lifecycle_wall_s=full_window,
        full_lifecycle_steps_per_s=count / full_window,
        reset_and_wait_wall_s=effective_window,
        effective_steps_per_s=count / effective_window,
        launch=summary([s["opened_ready_ns"] - s["opened_ns"] for s in sessions]),
        reset=summary([s["reset_finished_ns"] - s["reset_started_ns"] for s in sessions]),
        first_step_wait=summary(
            [s["steps"][0]["called_ns"] - s["reset_finished_ns"] for s in sessions]
        ),
        between_steps_wait=summary(gaps) if gaps else None,
        step=summary([r["returned_ns"] - r["called_ns"] for s in sessions for r in s["steps"]]),
    )


def _settings(config: Config) -> dict[str, object]:
    return dict(
        task="throughput",
        version=3,
        passed=True,
        training_eligible=False,
        game=GAME_VERSION,
        controller=config.runtime.control,
        clock="monotonic_ns",
        render={**render_settings(config), "screen": config.display.screen},
        timeouts=asdict(config.timeouts),
        bindings=list(KEYS),
        comparison_seed=config.runtime.comparison_seed,
        max_position_displacement=_MAX_DISPLACEMENT,
        resource_scope=_RESOURCE_SCOPE,
    )


def _check_usage(raw: object, where: str) -> None:
    usage = _keys(raw, {"max_rss_kib", "user_s", "system_s"}, where)
    _ordered(usage, ("max_rss_kib",), 0, sys.maxsize, where)
    for key in ("user_s", "system_s"):
        value = usage[key]
        _require(
            type(value) is float and math.isfinite(value) and value >= 0, f"{where}: invalid {key}"
        )


def _check_close(session: dict, lower: int, upper: int, where: str) -> None:
    _ordered(session, ("closed_ns",), lower, upper, where)
    usage = _keys(session["resources"], {"process", "waited_children"}, where)
    for key, counters in usage.items():
        _check_usage(counters, f"{where} {key}")


def _check_session(
    session: object,
    config: Config,
    index: int,
    steps: int,
    started: int,
    released: int,
    finished: int,
) -> tuple[str, str, int, str, str]:
    where = f"instance {index + 1}"
    session = _keys(session, _SESSION_KEYS, where)
    old, identity = _check_start(session, config, index, started, released, where)
    gate = _ordered(session, ("gate_seen_ns",), released, finished, where)
    rows = session["steps"]
    _require(type(rows) is list and len(rows) == steps, f"{where}: wrong number of steps")
    script = _SCRIPTS[index]
    ready, lower = session["ready_ns"], gate
    for number, row in enumerate(rows, 1):
        label = f"{where} step {number}"
        mask = script[(number - 1) % len(script)]
        old = _check_receipt(row, config, session, old, ready, mask, label, lower, finished)
        ready = row["ready_ns"]
        lower = row["returned_ns"]
    _check_close(session, lower, finished, where)
    return identity


def check_throughput(report: object, config: Config) -> dict:
    """Recompute all receipts, overlap and metrics against the current configuration and inputs.

    This reads the configured artifacts for content hashes and does not launch
    a game. Use ``verify_report`` to also check a stored report and its action
    comparison from disk.
    """
    return _check_throughput(report, config, _evidence(config))


def _check_throughput(report: object, config: Config, evidence: dict[str, object]) -> dict:
    settings = _settings(config)
    report = _keys(
        report,
        {
            *settings,
            "instances",
            "steps_per_instance",
            "script_cycle",
            "evidence",
            "started_ns",
            "released_ns",
            "finished_ns",
            "strict_dispatch_overlap",
            "metrics",
            "coordinator_resources",
            "sessions",
        },
        "report",
    )
    instances, steps = report["instances"], report["steps_per_instance"]
    _require(type(instances) is int and instances in _COUNTS, "instances must be 1, 2, or 4")
    _require(type(steps) is int and 1 <= steps <= MAX_STEPS, f"steps must be in [1, {MAX_STEPS}]")
    _fields(report, settings, "report")
    _fields(report, {"script_cycle": [list(script) for script in _SCRIPTS[:instances]]}, "report")
    started = _ordered(report, ("started_ns",), 1, sys.maxsize, "report")
    released = _ordered(report, ("released_ns",), started + 1, sys.maxsize, "report")
    finished = _ordered(report, ("finished_ns",), released + 1, sys.maxsize, "report")
    sessions = report["sessions"]
    _require(type(sessions) is list and len(sessions) == instances, "wrong number of sessions")
    identities = [
        _check_session(session, config, index, steps, started, released, finished)
        for index, session in enumerate(sessions)
    ]
    _require(
        released - min(session["ready_ns"] for session in sessions) < config.timeouts.idle * _NS,
        "first ready game reached its idle limit before the start gate",
    )
    _fields(report, {"evidence": evidence}, "report")
    _check_independence(sessions, identities, evidence)
    _check_usage(report["coordinator_resources"], "coordinator resources")
    overlap = _overlap(sessions) if instances > 1 else None
    metrics = _metrics(sessions, started, finished, steps)
    _fields(report, {"strict_dispatch_overlap": overlap, "metrics": metrics}, "report")
    return metrics


def verify_report(path: Path | str, *, config: Config | Path | str | None = None) -> dict:
    """Validate a bounded local throughput JSON and its action comparison offline; return metrics."""
    cfg = load_config(config)
    report = _decode_report(_read_report(Path(path).expanduser(), "throughput", cfg))
    return verify_published(report, cfg)


def verify_published(report: object, config: Config) -> dict:
    """Check a published throughput report against the same inputs as its action comparison."""
    return _check_throughput(report, config, verified_evidence(config))


def run_throughput(config: Config, *, instances: int, steps: int, output: Path | str) -> Path:
    """Run a bounded diagnostic and atomically publish only verified evidence.

    The caller supplies 1, 2, or 4 instances and 1 to MAX_STEPS calls per instance.
    """
    _require(sys.platform == "linux", "the local throughput diagnostic requires Linux")
    output = _output_path(output, config)
    evidence = _evidence(config)
    started_ns = monotonic_ns()
    sessions, released_ns = _collect(config, instances, steps, started_ns, evidence)
    finished_ns = monotonic_ns()
    _require(0 < started_ns < released_ns < finished_ns, "invalid coordinator clock")
    overlap = _overlap(sessions) if instances > 1 else None
    report = dict(
        **_settings(config),
        instances=instances,
        steps_per_instance=steps,
        script_cycle=[list(script) for script in _SCRIPTS[:instances]],
        evidence=evidence,
        started_ns=started_ns,
        released_ns=released_ns,
        finished_ns=finished_ns,
        strict_dispatch_overlap=overlap,
        metrics=_metrics(sessions, started_ns, finished_ns, steps),
        coordinator_resources=_usage()["process"],
        sessions=sessions,
    )
    # Workers have exited; reread the mutable artifacts before publishing.
    _require(evidence == _evidence(config), "report: inconsistent evidence")
    _publish(_output_path(output, config), report)
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--instances", type=int, choices=_COUNTS, required=True)
    parser.add_argument(
        "--steps", type=int, required=True, help=f"Steps per instance (1–{MAX_STEPS})"
    )
    parser.add_argument(
        "--output", required=True, help="New local JSON file in an existing directory"
    )
    parser.add_argument(
        "--config", type=Path, help="TOML overrides instead of isaacvision.local.toml"
    )
    args = parser.parse_args(argv)
    if not 1 <= args.steps <= MAX_STEPS:
        parser.error(f"--steps must be in [1, {MAX_STEPS}]")
    previous = signal.signal(signal.SIGTERM, _interrupt_coordinator)
    try:
        output = run_throughput(
            load_config(args.config),
            instances=args.instances,
            steps=args.steps,
            output=args.output,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"throughput failed: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("throughput interrupted", file=sys.stderr)
        return 1
    finally:
        signal.signal(signal.SIGTERM, previous)
    print(f"Verified diagnostic report: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
