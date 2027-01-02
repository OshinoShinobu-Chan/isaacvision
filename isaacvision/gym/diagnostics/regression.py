"""Run the local game regression once, with fresh evidence for every case."""

import argparse
import fcntl
import os
import secrets
import shutil
import signal
import subprocess
import sys
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from time import monotonic
from types import FrameType
from typing import NoReturn

from isaacvision.config.paths import resolve_nonprivate_path

from ..bridge.actions import CANDIDATES
from ..config import Config, load_config
from ..env.launch import _pinned_save
from ..env.sandbox import require_support
from .compare import _publish, run_comparison
from .replay import _check_parent, _directory, _read_regular
from .smoke import check_throughput, check_timing
from .verify import MAX_REPORT_BYTES, SCRIPTS, _verified_comparison

# Fixed test cases and upper bounds, independent of the user's regular play settings.
_SIZES = ((640, 360), (854, 480), (1280, 720))
_SMOKE_SIZE = (854, 480)
_COMPARISON_SECONDS = 900
_TIMING_SECONDS = 300
_THROUGHPUT_SECONDS = 480


def _host_ready(instances: Path) -> None:
    """Do not start a real game on a busy or resource-constrained host."""
    available = next(
        int(line.split()[1])
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemAvailable:")
    )
    if available < 32 * 1024**2 or shutil.disk_usage(instances).free < 24 * 1024**3:
        raise RuntimeError("local regression requires 32 GiB available memory and 24 GiB free disk")
    if shutil.which("nvidia-smi"):
        result = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            timeout=10,
        )
        if result.stdout.strip():
            raise RuntimeError("another GPU compute process is active")


def _check_cleanup(instances: Path) -> None:
    if any(p.name.startswith("isaacvision-") for p in instances.iterdir()):
        raise RuntimeError("game instance directory is in use or was not cleaned up")


@contextmanager
def _workspace(config: Config) -> Generator[Path]:
    """Serialize local tests sharing an instance root and retain every run's evidence."""
    instances = config.paths.temp_dir
    parent = config.paths.action_report.parent
    game_dir = config.paths.game_dir.resolve()
    for path in (instances, parent):
        if resolve_nonprivate_path(path) != path or path.is_relative_to(game_dir):
            raise ValueError("regression directories must be real directories outside the game")
    with _directory(instances, create=True) as root:
        lock = os.open(".", os.O_RDONLY | os.O_DIRECTORY, dir_fd=root)
        try:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("a local regression is already running") from exc
            _check_cleanup(instances)
            with _directory(parent, create=True) as output:
                name = f"regression-{secrets.token_hex(8)}"
                os.mkdir(name, mode=0o700, dir_fd=output)
                _check_parent(parent / name, output)
                yield parent / name
        finally:
            os.close(lock)


@contextmanager
def _deadline(seconds: int) -> Generator[None]:
    """Interrupt the coordinator through normal context unwinding on a deadline."""

    def expired(_signum: int, _frame: FrameType | None) -> NoReturn:
        raise TimeoutError(f"case exceeded the {seconds}s time limit")

    previous = signal.signal(signal.SIGALRM, expired)
    try:
        signal.alarm(seconds)
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def _profile(config: Config, size: tuple[int, int], directory: Path) -> Config:
    width, height = size
    return replace(
        config,
        display=replace(config.display, width=width, height=height),
        paths=replace(config.paths, action_report=directory / f"actions-{width}x{height}.json"),
    )


def _check_actions(config: Config) -> dict[str, dict[str, int]]:
    """Reopen the published comparison and require the fixed regression coverage."""
    path = config.paths.action_report
    run_comparison(config)
    with _directory(path.parent) as parent:
        data = _read_regular(parent, path.name, MAX_REPORT_BYTES)
    report = _verified_comparison(data, config)
    if report["seed"] != config.runtime.comparison_seed:
        raise ValueError("comparison used a different seed")
    # The archive gate has matched every receipt on both sides to these scripts.
    masks = {mask for script in SCRIPTS for mask in script}
    counts = len(SCRIPTS), sum(map(len, SCRIPTS)), len(CANDIDATES)
    if counts != (78, 1465, 721) or masks != set(CANDIDATES):
        raise ValueError("incomplete comparison coverage")
    episodes, steps, actions = counts
    return {
        side: dict(episodes=episodes, steps=steps, actions=actions) for side in ("mod", "keyboard")
    }


def _run(config: Config, directory: Path) -> None:
    cases: dict[str, dict[str, int | float | bool]] = {}
    summary = dict(
        task="regression",
        training_eligible=False,
        hide_minimap=config.display.hide_minimap,
        passed=False,
        cases=cases,
    )
    instances = config.paths.temp_dir

    def case(name, limit, check, *args):
        summary["stage"] = name
        print(f"Running {name} ...", flush=True)
        started = monotonic()
        _host_ready(instances)
        _check_cleanup(instances)
        try:
            with _deadline(limit):
                counts = check(*args)
        finally:
            _check_cleanup(instances)
        cases[name] = dict(seconds=round(monotonic() - started, 3), **counts)
        print(f"PASS {name}: {counts}", flush=True)

    summary["stage"] = "preflight"
    try:
        require_support()
        with _pinned_save(config):
            for width, height in _SIZES:
                profile = _profile(config, (width, height), directory)
                case(f"actions-{width}x{height}", _COMPARISON_SECONDS, _check_actions, profile)
            smoke = _profile(config, _SMOKE_SIZE, directory)
            case("timing", _TIMING_SECONDS, check_timing, smoke, directory)
            case("throughput", _THROUGHPUT_SECONDS, check_throughput, smoke, directory)
            summary["stage"] = "cleanup"
        summary.update(stage="complete", passed=True)
    except BaseException as exc:
        # Keep private paths, native logs and arbitrary exception text out of the summary.
        summary["error_type"] = type(exc).__name__
        raise
    finally:
        _publish(directory / "summary.json", summary)


def _interrupt(_signum: int, _frame: FrameType | None) -> NoReturn:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise KeyboardInterrupt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, help="Local TOML overrides")
    args = parser.parse_args(argv)
    if "GITHUB_ACTIONS" in os.environ or "CI" in os.environ:
        parser.error("live game regression is local only")
    previous = signal.signal(signal.SIGTERM, _interrupt)
    try:
        config = load_config(args.config)
        with _workspace(config) as directory:
            print(f"Local regression evidence: {directory}", flush=True)
            _run(config, directory)
    except KeyboardInterrupt:
        print("Local regression interrupted", file=sys.stderr)
        return 130
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        print(f"Local regression failed: {exc}", file=sys.stderr)
        # Show bounded launcher diagnostics locally, escaping native control characters.
        for note in getattr(exc, "__notes__", ()):
            print(f"  {note!r}", file=sys.stderr)
        return 1
    finally:
        signal.signal(signal.SIGTERM, previous)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
