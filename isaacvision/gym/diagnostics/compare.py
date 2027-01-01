"""Compare Mod input with foreground keyboard input in two isolated games."""

import argparse
import json
import multiprocessing as mp
import os
import signal
import sys
from concurrent.futures import CancelledError, ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from subprocess import SubprocessError
from tempfile import NamedTemporaryFile
from threading import current_thread, main_thread
from time import monotonic_ns
from traceback import format_exception

from Xlib.error import XError

from ..bridge.actions import CANDIDATES, KEYS
from ..bridge.protocol import game_seed
from ..config import Config, load_config
from ..config.settings import check_private_path
from ..env.launch import open_comparison
from .runtime_identity import runtime_identity
from .verify import (
    GAME_VERSION,
    ITEM_SCRIPTS,
    MAX_REPORT_BYTES,
    PLATFORM,
    SCRIPTS,
    check_comparison,
    render_settings,
    source_hashes,
)

_STOP_REQUESTED = None


def _interrupt(_signum, _frame):
    # Unwind the private game contexts before the coordinator exits.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise KeyboardInterrupt


def _init_worker(stop_requested):
    global _STOP_REQUESTED
    _STOP_REQUESTED = stop_requested
    if current_thread() is main_thread():
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, _interrupt)


def _check_cancelled():
    if _STOP_REQUESTED is not None and _STOP_REQUESTED.is_set():
        raise CancelledError("other comparison worker failed")


@contextmanager
def _call_context(control, episode, *, step=None, mask=None):
    """Keep worker location and timing on errors propagated through the process pool."""
    started_ns = monotonic_ns()
    try:
        yield
    except (OSError, RuntimeError, ValueError, SubprocessError, XError) as exc:
        elapsed_ns = monotonic_ns() - started_ns
        location = "reset" if step is None else f"step={step} mask={mask}"
        exc.add_note(
            f"control={control} episode={episode} run={episode + 1} {location} elapsed_ns={elapsed_ns}"
        )
        raise


def _run(config: Config, control, seed):
    _check_cancelled()
    metadata = dict(
        training_eligible=False,
        control=control,
        seed=seed,
        game=GAME_VERSION,
        platform=PLATFORM,
        bindings=list(KEYS),
        frame_repeat=1,
        clock="monotonic_ns",
        runtime_identity=runtime_identity(config),
        sources=source_hashes(config),
        **render_settings(config),
    )
    episodes = []
    _check_cancelled()
    with open_comparison(config=config, control=control) as env:
        for index, script in enumerate(SCRIPTS, 1):
            _check_cancelled()
            options = {"comparison_items": True} if script in ITEM_SCRIPTS else None
            with _call_context(control, index):
                _, start = env.reset(seed=seed, options=options)
            if "admission" not in start or ("cold_start" in start) != (index == 1):
                raise ValueError(f"{control} episode {index}: missing or unexpected save admission")
            rows = []
            for step, mask in enumerate(script, 1):
                _check_cancelled()
                with _call_context(control, index, step=step, mask=mask):
                    _, _, terminated, truncated, info = env.step(mask)
                    if terminated or truncated or not info["valid"]:
                        raise ValueError(info.get("reason", "invalid step"))
                rows.append(info)
            episode = dict(
                start=start["state"],
                ready_ns=start["ready_ns"],
                segment=start["segment"],
                admission=start["admission"],
                rows=rows,
            )
            if "cold_start" in start:
                episode["cold_start"] = start["cold_start"]
            episodes.append(episode)
        return dict(
            instance=env.instance, isolation=env.isolation, metadata=metadata, episodes=episodes
        )


def _publish(path, report):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8") as stream:
        json.dump(report, stream, allow_nan=False, separators=(",", ":"))
        stream.flush()
        if os.fstat(stream.fileno()).st_size > MAX_REPORT_BYTES:
            raise ValueError("comparison exceeds 4 MiB")
        os.link(stream.name, path)  # Never replace an existing report or symlink.


def _output_destination(output: Path, config: Config) -> Path:
    check_private_path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"refusing to overwrite {output}")
    destination = output.resolve()
    if destination.is_relative_to(config.paths.game_dir.resolve()):
        raise ValueError("action report must be outside the game installation")
    if destination.is_relative_to(config.admission.baseline_file.resolve()):
        raise ValueError("action report must be outside the save baseline path")
    return destination


def run_comparison(config: Config, *, output: Path | None = None, seed: int | None = None) -> Path:
    """Run both diagnostic controls and atomically publish a verified new report."""
    seed = config.runtime.comparison_seed if seed is None else seed
    output = config.paths.action_report if output is None else output
    game_seed(seed)
    destination = _output_destination(output, config)
    report = dict(
        task="compare",
        seed=seed,
        training_eligible=False,
        started_ns=monotonic_ns(),
    )
    context = mp.get_context("spawn")
    stop_requested = context.Event()
    with ProcessPoolExecutor(
        2, mp_context=context, initializer=_init_worker, initargs=(stop_requested,)
    ) as pool:
        jobs = {}
        try:
            for key in ("mod", "keyboard"):
                jobs[pool.submit(_run, config, key, seed)] = key
            for job in as_completed(jobs):
                report[jobs[job]] = job.result()
        except BaseException:
            stop_requested.set()
            for job in jobs:
                job.cancel()
            raise
    report["finished_ns"] = monotonic_ns()
    report["actions"] = check_comparison(report, config)
    report["passed"] = True
    if _output_destination(output, config) != destination:
        raise ValueError("action report output location changed during the comparison")
    _publish(destination, report)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, help="TOML overrides instead of isaacvision.local.toml"
    )
    parser.add_argument("--wine", help="Override paths.wine")
    parser.add_argument(
        "--hide-minimap",
        action=argparse.BooleanOptionalAction,
        help="Override display.hide_minimap for both controllers",
    )
    parser.add_argument("--seed", type=int, help="Override runtime.comparison_seed")
    parser.add_argument(
        "--output", type=Path, help="New local JSON report (overrides paths.action_report)"
    )
    args = parser.parse_args(argv)
    previous = signal.signal(signal.SIGTERM, _interrupt)
    try:
        config = load_config(args.config, hide_minimap=args.hide_minimap, action_report=args.output)
        if args.wine is not None:
            config = replace(config, paths=replace(config.paths, wine=args.wine))
        output = run_comparison(config, output=args.output, seed=args.seed)
    except (OSError, RuntimeError, ValueError, SubprocessError, XError) as exc:
        print(
            f"comparison failed: {''.join(format_exception(exc, limit=0)).rstrip()}",
            file=sys.stderr,
        )
        return 1
    except KeyboardInterrupt:
        print("comparison interrupted", file=sys.stderr)
        return 1
    finally:
        signal.signal(signal.SIGTERM, previous)
    print(f"{len(CANDIDATES)} verified actions: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
