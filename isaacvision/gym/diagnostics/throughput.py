"""Measure one local run with 1, 2, or 4 isolated games."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import resource
import signal
import sys
from dataclasses import asdict
from itertools import pairwise
from multiprocessing.connection import wait
from pathlib import Path
from statistics import mean
from time import monotonic, monotonic_ns

from ..bridge.actions import CANDIDATES, DIRECTION_MASK, KEYS
from ..bridge.protocol import FRAME_FIELDS, game_seed
from ..config import Config, load_config
from ..config.settings import check_private_path
from ..env import open_game
from .compare import _publish
from .runtime_identity import runtime_identity
from .verify import (
    GAME_VERSION,
    MAX_REPORT_BYTES,
    _admission,
    _fields,
    _finite_number,
    _frame,
    _isolation,
    _ordered,
    _require,
    _reset_admission,
    _step,
    _unique_object,
    check_comparison,
    render_settings,
    source_hashes,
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
_FRAME_KEYS = frozenset(FRAME_FIELDS)
_STEP_KEYS = {*_RECEIPT_KEYS, "called_ns", "returned_ns", "state"}
_RESET_TIMES = ("opened_ns", "opened_ready_ns", "reset_started_ns", "ready_ns", "reset_finished_ns")
_SESSION_KEYS = {
    *_RESET_TIMES,
    "instance",
    "isolation",
    "seed",
    "segment",
    "start",
    "cold_start",
    "admission",
    "evidence",
    "gate_seen_ns",
    "closed_ns",
    "resources",
    "steps",
}
_RESOURCE_SCOPE = (
    "Linux getrusage: each process lifetime to readout; waited_children.max_rss_kib "
    "is a largest-child watermark, not a sum or concurrent peak. Unreaped/detached "
    "processes, host/GPU memory and cgroup totals are not measured."
)


class _Cancelled(BaseException):
    pass


def _interrupt(_signum, _frame):
    # Preserve the launcher's context unwinding if a second signal arrives.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise _Cancelled


def _interrupt_coordinator(_signum, _frame):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise KeyboardInterrupt


def _seed(base, index):
    return (base - 1 + index) % 0xFFFFFFFF + 1


def _output_path(path, config):
    raw = os.fspath(path)
    path = Path(raw).expanduser()
    check_private_path(path)
    _require(
        bool(path.name)
        and not raw.endswith("/")
        and ".." not in path.parts
        and not re.search(r"[\x00-\x1f\x7f]", raw),
        "output must specify an unambiguous new file",
    )
    path = path.absolute()
    if path.exists() or path.is_symlink():
        raise FileExistsError("refusing to overwrite the throughput report")
    _require(
        not any(parent.is_symlink() for parent in path.parents),
        "output directory cannot contain symlinks",
    )
    _require(path.parent.is_dir(), "output directory must already exist")
    _require(
        not path.is_relative_to(config.paths.game_dir.resolve())
        and path != config.paths.action_report.resolve()
        and path != config.admission.baseline_file.resolve(),
        "output must be outside the game and separate from action and save evidence",
    )
    return path


def _read_report(path, label):
    check_private_path(path)
    _require(path.is_file() and not path.is_symlink(), f"expected a regular local {label} report")
    with path.open("rb") as stream:
        data = stream.read(MAX_REPORT_BYTES + 1)
    _require(len(data) <= MAX_REPORT_BYTES, f"{label} report exceeds 4 MiB")
    return data


def _evidence(config, comparison=None):
    if comparison is None:
        comparison = _read_report(config.paths.action_report, "comparison")
    return dict(
        runtime_identity=runtime_identity(config),
        sources=source_hashes(config),
        comparison_sha256=hashlib.sha256(comparison).hexdigest(),
    )


def _keys(record, expected, where):
    _require(isinstance(record, dict) and record.keys() == expected, f"{where}: unexpected fields")


def _reset(env, config, seed, opened_ns, opened_ready_ns):
    _require(env.control == config.runtime.control, "launcher returned an unexpected controller")
    _require(env.allowed == frozenset(CANDIDATES), "launcher did not admit all 721 actions")
    identity = {"instance": env.instance, "isolation": env.isolation}
    _isolation(identity, "launcher")
    reset_started_ns = monotonic_ns()
    _, start = env.reset(seed=seed)
    reset_finished_ns = monotonic_ns()
    encoded = game_seed(seed)
    _ordered(start, ("ready_ns",), reset_started_ns, reset_finished_ns, "reset")
    segment = f"{env.instance}:2"
    _fields(
        start,
        dict(kind="reset", instance=env.instance, segment=segment, seed=encoded, paused=False),
        "reset",
    )
    session = dict(
        **identity,
        seed=seed,
        segment=segment,
        opened_ns=opened_ns,
        opened_ready_ns=opened_ready_ns,
        reset_started_ns=reset_started_ns,
        reset_finished_ns=reset_finished_ns,
        ready_ns=start["ready_ns"],
        start=start.get("state"),
        cold_start=start.get("cold_start"),
        admission=start.get("admission"),
    )
    state = _check_reset(session, config, seed, "reset")
    session["start"] = state
    return session, state


def _check_reset(session, config, seed, where):
    instance, _, _, _, save_id = _isolation(session, where)
    _fields(session, dict(seed=seed, segment=f"{instance}:2"), where)
    _keys(session["start"], _FRAME_KEYS, where)
    state = _frame(session["start"], game_seed(seed), where)
    _fields(
        state,
        dict(
            run=2,
            step=0,
            stage=1,
            character=0,
            controls=1,
            clear=1,
            paused=0,
            queried=0,
            received=0,
            interim_queried=0,
            interim_received=0,
            input_tick=0,
            pressed_queried=0,
            pressed_received=0,
            triggered_queried=0,
            triggered_received=0,
            buttons=0,
            held_shoot=0,
            extra_animation=0,
            frozen_renders=0,
        ),
        where,
    )
    baseline = config.admission.baseline_sha256
    cold = session.get("cold_start")
    cold_where = f"{where} cold_start"
    _admission(cold, baseline, cold_where)
    binding = dict(instance=instance, save_id=save_id)
    _fields(cold, dict(run=1, **binding), cold_where)
    _require(
        isinstance(cold["seed"], str) and re.fullmatch(r"[A-Z0-9]{4} [A-Z0-9]{4}", cold["seed"]),
        f"{cold_where}: invalid native seed",
    )
    proof = _reset_admission(session, state, baseline, cold, {cold["log_sha256"]}, where)
    _fields(proof, binding, f"{where} admission")
    return state


def _checked_step(env, config, start, old, ready, mask, number, gate_seen_ns):
    called_ns = monotonic_ns()
    _, _, terminated, truncated, info = env.step(mask)
    returned_ns = monotonic_ns()
    _require(terminated is False and truncated is False, "step ended or truncated")
    info.update(called_ns=called_ns, returned_ns=returned_ns)
    state, ready = _check_receipt(
        info, config, start, old, ready, mask, f"step {number}", gate_seen_ns, returned_ns
    )
    record = {key: info[key] for key in _RECEIPT_KEYS}
    record.update(called_ns=called_ns, returned_ns=returned_ns, state=state)
    return record, state, ready


def _check_receipt(info, config, start, old, ready, mask, where, lower, upper):
    _require(isinstance(info, dict), f"{where}: expected a receipt")
    _ordered(info, ("called_ns", "selected_ns", "returned_ns"), max(lower, ready), upper, where)
    _keys(info.get("state"), _FRAME_KEYS, f"{where} frame")
    state, ready = _step(
        info,
        mask,
        start["instance"],
        start["segment"],
        old,
        ready,
        info["returned_ns"],
        config.display.pause_renders,
        where,
    )
    origin = start["start"]
    _fields(
        state,
        dict(
            stage=origin["stage"],
            room=origin["room"],
            clear=1,
            red_hearts=origin["red_hearts"],
            soul_hearts=origin["soul_hearts"],
            extra_animation=0,
            frozen_renders=0,
            queried=DIRECTION_MASK,
            interim_queried=DIRECTION_MASK,
        ),
        f"{where} safety",
    )
    _require(
        math.hypot(state["x"] - origin["x"], state["y"] - origin["y"]) <= _MAX_DISPLACEMENT,
        f"{where}: moved too far from its starting position",
    )
    return state, ready


def _usage():
    def counters(kind):
        usage = resource.getrusage(kind)
        return dict(max_rss_kib=usage.ru_maxrss, user_s=usage.ru_utime, system_s=usage.ru_stime)

    return dict(
        process=counters(resource.RUSAGE_SELF), waited_children=counters(resource.RUSAGE_CHILDREN)
    )


def _worker(config, index, seed, steps, channel):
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
                    start, state = _reset(env, config, seed, opened_ns, opened_ready_ns)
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
                    ready = start["ready_ns"]
                    script = _SCRIPTS[index]
                    for number in range(1, steps + 1):
                        if channel.poll():
                            return  # Parent cancelled or disconnected.
                        mask = script[(number - 1) % len(script)]
                        record, state, ready = _checked_step(
                            env, config, start, state, ready, mask, number, gate_seen_ns
                        )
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


def _receive(deadlines, indices):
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
    channel = ready[0]
    index = indices[channel]
    try:
        kind, value = channel.recv()
    except (EOFError, OSError) as exc:
        raise RuntimeError(f"instance {index + 1} exited without a completion record") from exc
    if kind == "failed":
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


def _check_independence(sessions, evidence):
    identities = []
    for session in sessions:
        identities.append(_isolation(session, "worker"))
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


def _collect(config, instances, steps, started_ns, evidence):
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
    failure = None
    try:
        deadlines = {}
        for index in range(instances):
            seed = _seed(config.runtime.comparison_seed, index)
            game_seed(seed)
            parent, child = ctx.Pipe()
            channels[parent] = index
            with child:
                process = ctx.Process(target=_worker, args=(config, index, seed, steps, child))
                process.start()
                processes.append(process)
            deadlines[parent] = started_ns / _NS + startup_budget

        while deadlines:
            channel, index, kind, start = _receive(deadlines, channels)
            _require(kind == "ready", "expected a verified reset before starting")
            _fields(start, {"seed": _seed(config.runtime.comparison_seed, index)}, "reset")
            _ordered(start, _RESET_TIMES, started_ns, monotonic_ns(), "cold launch and reset")
            sessions[index] = start
            del deadlines[channel]
            idle_deadline = start["ready_ns"] / _NS + times.idle
            deadlines = {key: min(limit, idle_deadline) for key, limit in deadlines.items()}

        _check_independence(sessions, evidence)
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
                    session["gate_seen_ns"] <= value["called_ns"] and len(records) < steps,
                    "unexpected or early step",
                )
                records.append(value)
            else:
                _require(kind == "closed" and len(records) == steps, "incomplete step script")
                session["closed_ns"], session["resources"] = value
                _ordered(
                    session, ("closed_ns",), records[-1]["returned_ns"], monotonic_ns(), "close"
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


def _overlap(sessions):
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


def _metrics(sessions, started_ns, finished_ns, steps):
    def summary(values):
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


def _settings(config):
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


def _check_counts(instances, steps):
    _require(type(instances) is int and instances in _COUNTS, "instances must be 1, 2, or 4")
    _require(type(steps) is int and 1 <= steps <= MAX_STEPS, f"steps must be in [1, {MAX_STEPS}]")


def _check_usage(usage, where):
    _keys(usage, {"max_rss_kib", "user_s", "system_s"}, where)
    _ordered(usage, ("max_rss_kib",), 0, sys.maxsize, where)
    for key in ("user_s", "system_s"):
        value = usage[key]
        _require(
            type(value) is float and math.isfinite(value) and value >= 0, f"{where}: invalid {key}"
        )


def _check_session(session, config, index, steps, started, released, finished):
    where = f"instance {index + 1}"
    _keys(session, _SESSION_KEYS, where)
    _ordered(session, _RESET_TIMES, started, released, where)
    gate = _ordered(session, ("gate_seen_ns",), released, finished, where)
    old = _check_reset(session, config, _seed(config.runtime.comparison_seed, index), where)
    rows = session["steps"]
    _require(type(rows) is list and len(rows) == steps, f"{where}: wrong number of steps")
    script = _SCRIPTS[index]
    ready, lower = session["ready_ns"], gate
    for number, row in enumerate(rows, 1):
        label = f"{where} step {number}"
        _keys(row, _STEP_KEYS, label)
        mask = script[(number - 1) % len(script)]
        old, ready = _check_receipt(row, config, session, old, ready, mask, label, lower, finished)
        lower = row["returned_ns"]
    _ordered(session, ("closed_ns",), lower, finished, where)
    usage = session["resources"]
    _keys(usage, {"process", "waited_children"}, where)
    for key in usage:
        _check_usage(usage[key], f"{where} {key}")


def check_throughput(report: dict, config: Config) -> dict:
    """Recompute all receipts, overlap and metrics against the current configuration and inputs.

    This reads the configured artifacts for content hashes and does not launch
    a game. Use ``verify_report`` to also check a stored report and its action
    comparison from disk.
    """
    return _check_throughput(report, config, _evidence(config))


def _check_throughput(report, config, evidence):
    settings = _settings(config)
    _keys(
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
    _check_counts(instances, steps)
    _fields(report, settings, "report")
    _fields(report, {"script_cycle": [list(script) for script in _SCRIPTS[:instances]]}, "report")
    started = _ordered(report, ("started_ns",), 1, sys.maxsize, "report")
    released = _ordered(report, ("released_ns",), started + 1, sys.maxsize, "report")
    finished = _ordered(report, ("finished_ns",), released + 1, sys.maxsize, "report")
    sessions = report["sessions"]
    _require(type(sessions) is list and len(sessions) == instances, "wrong number of sessions")
    for index, session in enumerate(sessions):
        _check_session(session, config, index, steps, started, released, finished)
    _require(
        released - min(session["ready_ns"] for session in sessions) < config.timeouts.idle * _NS,
        "first ready game reached its idle limit before the start gate",
    )
    _fields(report, {"evidence": evidence}, "report")
    _check_independence(sessions, evidence)
    _check_usage(report["coordinator_resources"], "coordinator resources")
    overlap = _overlap(sessions) if instances > 1 else None
    metrics = _metrics(sessions, started, finished, steps)
    _fields(report, {"strict_dispatch_overlap": overlap, "metrics": metrics}, "report")
    return metrics


def _decode(data):
    try:
        return json.loads(
            data,
            object_pairs_hook=_unique_object,
            parse_float=_finite_number,
            parse_constant=_finite_number,
        )
    except RecursionError as exc:
        raise ValueError("excessive JSON nesting") from exc


def verify_report(path: Path | str, *, config: Config | Path | str | None = None) -> dict:
    """Validate a bounded local throughput JSON and its action comparison offline; return metrics."""
    cfg = load_config(config)
    report = _decode(_read_report(Path(path).expanduser(), "throughput"))
    comparison_bytes = _read_report(cfg.paths.action_report, "comparison")
    comparison = _decode(comparison_bytes)
    _fields(comparison, {"passed": True}, "comparison")
    actions = check_comparison(comparison, cfg)
    _fields(comparison, {"actions": actions}, "comparison")
    _require(
        tuple(action["mask"] for action in actions) == CANDIDATES,
        "comparison did not admit all 721 actions",
    )
    return _check_throughput(report, cfg, _evidence(cfg, comparison_bytes))


def run_throughput(config: Config, *, instances: int, steps: int, output: Path | str) -> Path:
    """Run one bounded diagnostic and atomically publish only verified evidence."""
    _require(sys.platform == "linux", "the local throughput diagnostic requires Linux")
    _check_counts(instances, steps)
    output = _output_path(output, config)
    evidence = _evidence(config)
    started_ns = monotonic_ns()
    sessions, released_ns = _collect(config, instances, steps, started_ns, evidence)
    finished_ns = monotonic_ns()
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
    check_throughput(report, config)
    _publish(_output_path(output, config), report)
    return output


def main(argv=None):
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
