"""Run the project checks once and verify that their inputs stayed current."""

from __future__ import annotations

import argparse
import os
import shlex
import signal
import stat
import subprocess
import sys
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from time import monotonic

from ._children import reap_exited_helpers, supervise_helpers

_ROOT = Path(__file__).resolve().parents[1]
_INPUT_DIRS = ("isaacvision", "tests", "tools", "docs", "recipes", ".github")
_INPUT_FILES = (
    ".gitignore",
    ".pre-commit-config.yaml",
    ".python-version",
    "AGENTS.md",
    "README.md",
    "THIRD_PARTY.md",
    "isaacvision.toml",
    "pyproject.toml",
    "uv.lock",
)
_LOCAL_CONFIG = "isaacvision.local.toml"
_IGNORED_NAMES = {
    ".cache",
    ".git",
    ".opencode",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    _LOCAL_CONFIG,
    "runs",
    "scratch",
    "venv",
}
_DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_CLEANUP_GRACE_SECONDS = 55
_STAGE_LIMIT_SECONDS = 3600

_Stamp = tuple[int, int, int, int, int]


def _stamp(info: os.stat_result) -> _Stamp:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _scan_input(
    directory_fd: int, path: Path, snapshot: dict[Path, _Stamp], *, descend: bool
) -> None:
    try:
        info = os.stat(path.name, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    if stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode):
        snapshot[path] = _stamp(info)
    elif descend and stat.S_ISDIR(info.st_mode):
        child_fd = os.open(path.name, _DIRECTORY_FLAGS, dir_fd=directory_fd)
        try:
            with os.scandir(child_fd) as entries:
                for entry in entries:
                    if entry.name in _IGNORED_NAMES or entry.name.endswith((".pyc", ".pyo")):
                        continue
                    _scan_input(child_fd, path / entry.name, snapshot, descend=True)
        finally:
            os.close(child_fd)


def _snapshot(root: Path, override: Path | None) -> dict[Path, _Stamp]:
    snapshot: dict[Path, _Stamp] = {}
    root_fd = os.open(root, _DIRECTORY_FLAGS)
    try:
        for name in _INPUT_FILES:
            _scan_input(root_fd, Path(name), snapshot, descend=False)
        for name in _INPUT_DIRS:
            _scan_input(root_fd, Path(name), snapshot, descend=True)
    finally:
        os.close(root_fd)
    if override is not None:
        try:
            snapshot[override] = _stamp(override.stat())
        except FileNotFoundError:
            pass
    return snapshot


def _signal_group(process: subprocess.Popen, signum: signal.Signals) -> None:
    try:
        os.killpg(process.pid, signum)
    except ProcessLookupError:
        pass


def _run_stage(
    command: list[str], pending_signal: Callable[[], int | None], *, live: bool = False
) -> int:
    with (
        supervise_helpers() if live else nullcontext(),
        subprocess.Popen(
            command, cwd=_ROOT, stdin=subprocess.DEVNULL, start_new_session=True
        ) as process,
    ):
        deadline = monotonic() + _STAGE_LIMIT_SECONDS
        while (signum := pending_signal()) is None:
            try:
                return process.wait(timeout=0.2)
            except subprocess.TimeoutExpired:
                if live:
                    reap_exited_helpers(process.pid)
                if monotonic() >= deadline:
                    break

        reason = "Timed out" if signum is None else "Interrupted"
        print(f"{reason}; waiting for the active stage to clean up.", file=sys.stderr, flush=True)
        # Game workers explicitly ignore SIGINT. Their SIGTERM handlers unwind
        # the Wine, Xvfb, save and temporary-directory contexts.
        _signal_group(process, signal.SIGTERM if live else signal.SIGINT)
        try:
            process.wait(timeout=_CLEANUP_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            print("Cleanup timed out; stopping the active process group.", file=sys.stderr)
            _signal_group(process, signal.SIGKILL)
            process.wait()
        return 124 if signum is None else 128 + signum


class _RequirePassingTests:
    def __init__(self) -> None:
        self.ran_test = False
        self.had_nonpassing_outcome = False

    def pytest_collectreport(self, report) -> None:
        if report.skipped:
            self.had_nonpassing_outcome = True

    def pytest_deselected(self, items) -> None:
        if any(
            item.config.getoption("markexpr") != "not local_kernel"
            or item.get_closest_marker("local_kernel") is None
            for item in items
        ):
            self.had_nonpassing_outcome = True

    def pytest_runtest_logreport(self, report) -> None:
        if report.when == "call":
            self.ran_test = True
        if report.skipped or hasattr(report, "wasxfail"):
            self.had_nonpassing_outcome = True

    def pytest_sessionfinish(self, session, exitstatus) -> None:
        if exitstatus == 0 and (not self.ran_test or self.had_nonpassing_outcome):
            session.exitstatus = 1

    def pytest_terminal_summary(self, terminalreporter) -> None:
        if self.had_nonpassing_outcome:
            terminalreporter.write_line("Project checks require every selected test to pass.")
        if not self.ran_test:
            terminalreporter.write_line("Project checks require at least one test to run.")


def pytest_configure(config) -> None:
    """Register the pass policy when pytest loads this module as a plugin."""
    if any(config.getoption(name) for name in ("runxfail", "ignore", "ignore_glob")):
        import pytest

        raise pytest.UsageError("Project checks do not allow --runxfail or ignored test paths.")
    config.pluginmanager.register(_RequirePassingTests())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--offline", action="store_true", help="Run checks without local game assets."
    )
    mode.add_argument("--config", type=Path, help="TOML override for the local regression.")
    args = parser.parse_args(argv)
    if not args.offline and any(name in os.environ for name in ("CI", "GITHUB_ACTIONS")):
        parser.error("CI requires --offline; the local regression is unavailable in CI")

    # CI directs pytest's XML output to a temporary file. Never inherit selectors,
    # an early exit such as --help, or a request to disable the pass policy.
    try:
        options = shlex.split(os.environ.get("PYTEST_ADDOPTS", ""))
    except ValueError as exc:
        parser.error(f"invalid PYTEST_ADDOPTS: {exc}")
    if any(not opt.startswith(("--junitxml=", "--junit-xml=")) for opt in options):
        print("FAIL: PYTEST_ADDOPTS may only set --junitxml=PATH.", file=sys.stderr)
        return 2

    python = sys.executable
    pytest_command = [python, "-m", "pytest", "-c", "pyproject.toml", "-p", "tools.check", "tests"]
    stages = [
        ("Ruff lint", [python, "-m", "ruff", "check"]),
        ("Ruff format", [python, "-m", "ruff", "format", "--check"]),
        ("Static types", [python, "-m", "ty", "check"]),
        ("Wine wrapper syntax", ["sh", "-n", "tools/wine-arm64"]),
        ("Pytest", pytest_command),
    ]
    override = None
    live_command = None
    if args.offline:
        pytest_command.extend(["-m", "not local_kernel"])
        label = "Offline"
    else:
        live_command = [python, "-m", "isaacvision.gym.diagnostics.regression"]
        override = _ROOT / _LOCAL_CONFIG
        if args.config is not None:
            override = args.config.expanduser().absolute()
            live_command.extend(["--config", str(override)])
        stages.append(("Local game regression", live_command))
        label = "Full local"

    interrupted = None

    def request_stop(signum, _frame) -> None:
        nonlocal interrupted
        if interrupted is None:
            interrupted = signum

    previous_handlers = {
        signum: signal.signal(signum, request_stop) for signum in (signal.SIGINT, signal.SIGTERM)
    }
    phase = "starting input snapshot"
    try:
        before = _snapshot(_ROOT, override)
        for phase, command in stages:
            if interrupted is not None:
                break
            print(f"==> {phase}", flush=True)
            status = _run_stage(command, lambda: interrupted, live=command is live_command)
            if status != 0 and interrupted is None:
                exit_code = status if status > 0 else 128 - status
                print(
                    f"FAIL: {label} checks stopped at {phase} (exit {exit_code}).", file=sys.stderr
                )
                return exit_code
            if interrupted is None and before != _snapshot(_ROOT, override):
                print(
                    f"STALE: project inputs changed during {phase}; "
                    "the current inputs have not been verified.",
                    file=sys.stderr,
                )
                return 1
        if interrupted is None:
            print(f"PASS: {label} checks passed.", flush=True)
            return 0
        print(f"STOPPED: {label} checks interrupted during {phase}.", file=sys.stderr)
        return 128 + interrupted
    except OSError as exc:
        print(f"FAIL: {label} checks stopped at {phase}: {exc}", file=sys.stderr)
        return 1
    finally:
        for signum, previous in previous_handlers.items():
            signal.signal(signum, previous)


if __name__ == "__main__":
    raise SystemExit(main())
