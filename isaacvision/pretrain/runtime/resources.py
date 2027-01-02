"""Bounded, read-only system and private-artifact resource sampling."""

from __future__ import annotations

import math
import os
import re
import stat
import subprocess
from pathlib import Path
from time import monotonic_ns
from typing import Protocol, TypedDict

_GIB = 1024**3
_MIB = 1024**2
_FRAME_BYTES = 854 * 480 * 3
_MAX_ENTRIES = 100_000
_MAX_DEPTH = 16
_GPU_QUERY = "utilization.gpu,clocks.current.sm,power.draw,temperature.gpu,utilization.memory"
_GpuSample = tuple[float | None, float | None, float | None, float | None, float | None]
_NO_GPU_SAMPLE: _GpuSample = (None, None, None, None, None)


class _PressureRow(TypedDict):
    avg10: float
    avg60: float
    avg300: float
    total: int


class _Snapshot(TypedDict):
    at_ns: int
    available: int
    swap_used: int
    shm_free: int
    shm_used: int
    disk_bytes: int
    disk_free: int
    cpu_idle: int
    cpu_total: int
    gpu_percent: float | None
    sm_mhz: float | None
    power_w: float | None
    temperature_c: float | None
    bandwidth_percent: float | None
    memory_psi: dict[str, _PressureRow]


class _Metrics(TypedDict):
    cpu_percent: float | None
    gpu_percent: float | None
    memory_gib: float
    disk_gib: float
    memory_free_gib: float


class _Limits(Protocol):
    """Only the read-only budgets used by the resource monitor."""

    @property
    def memory_gib(self) -> int: ...
    @property
    def disk_gib(self) -> int: ...
    @property
    def pool_frames(self) -> int: ...
    @property
    def producers(self) -> int: ...
    @property
    def preview_width(self) -> int: ...


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="ascii")
    except (OSError, UnicodeError) as exc:
        raise RuntimeError(f"cannot read system resource source {path}: {exc}") from exc


def _meminfo() -> dict[str, int]:
    required = ("MemAvailable", "SwapTotal", "SwapFree")
    values: dict[str, int] = {}
    for line in _read_text(Path("/proc/meminfo")).splitlines():
        match = re.fullmatch(r"([A-Za-z_()]+):\s+(\d+)\s+kB", line)
        if match:
            key, value = match.groups()
            if key in required and key in values:
                raise RuntimeError(f"/proc/meminfo has duplicate {key}")
            values[key] = int(value) * 1024
    if any(key not in values for key in required):
        raise RuntimeError("/proc/meminfo is missing required memory fields")
    if values["SwapFree"] > values["SwapTotal"]:
        raise RuntimeError("/proc/meminfo free swap exceeds total swap")
    return values


def _pressure() -> dict[str, _PressureRow]:
    result: dict[str, _PressureRow] = {}
    text = _read_text(Path("/proc/pressure/memory"))
    required = {"avg10", "avg60", "avg300", "total"}
    for line in text.splitlines():
        fields = line.split()
        if not fields or fields[0] not in ("some", "full"):
            continue
        category = fields[0]
        values: dict[str, str] = {}
        for field in fields[1:]:
            key, sep, value = field.partition("=")
            if not sep or key not in required:
                continue
            if key in values:
                raise RuntimeError("/proc/pressure/memory has malformed PSI data")
            values[key] = value
        if values.keys() != required or category in result:
            raise RuntimeError("/proc/pressure/memory has malformed PSI data")
        try:
            row: _PressureRow = {
                "avg10": float(values["avg10"]),
                "avg60": float(values["avg60"]),
                "avg300": float(values["avg300"]),
                "total": int(values["total"]),
            }
        except ValueError as exc:
            raise RuntimeError("/proc/pressure/memory has malformed PSI data") from exc
        if row["total"] < 0 or not all(
            0 <= value <= 100 for value in (row["avg10"], row["avg60"], row["avg300"])
        ):
            raise RuntimeError("/proc/pressure/memory has malformed PSI data")
        result[category] = row
    if "some" not in result:
        raise RuntimeError("/proc/pressure/memory is missing some pressure data")
    return result


def _cpu() -> tuple[int, int]:
    line, _, _ = _read_text(Path("/proc/stat")).partition("\n")
    fields = line.split()
    if len(fields) < 5 or fields[0] != "cpu":
        raise RuntimeError("/proc/stat has malformed aggregate CPU counters")
    try:
        ticks = [int(value) for value in fields[1:]]
    except ValueError as exc:
        raise RuntimeError("/proc/stat has invalid CPU counters") from exc
    if any(value < 0 for value in ticks):
        raise RuntimeError("/proc/stat has negative CPU counters")
    return ticks[3] + (ticks[4] if len(ticks) > 4 else 0), sum(ticks)


def _gpu() -> _GpuSample:
    try:
        completed = subprocess.run(
            ["nvidia-smi", f"--query-gpu={_GPU_QUERY}", "--format=csv,noheader,nounits"],
            check=True,
            capture_output=True,
            text=True,
            encoding="ascii",
            timeout=2,
        )
        output = completed.stdout
        if len(output) > 4096:
            return _NO_GPU_SAMPLE
        rows = output.strip().splitlines()
        if len(rows) != 1:
            return _NO_GPU_SAMPLE
        fields = [part.strip() for part in rows[0].split(",")]
        if len(fields) != 5:
            return _NO_GPU_SAMPLE
        result: list[float | None] = []
        for field in fields:
            try:
                number = float(field)
            except ValueError:
                result.append(None)
                continue
            result.append(number if math.isfinite(number) and number >= 0 else None)
        gpu, clock, power, temperature, bandwidth = result
        return (
            None if gpu is not None and gpu > 100 else gpu,
            clock,
            power,
            temperature,
            None if bandwidth is not None and bandwidth > 100 else bandwidth,
        )
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return _NO_GPU_SAMPLE


def _artifact_bytes(paths: tuple[Path, ...]) -> int:
    seen: set[tuple[int, int]] = set()
    total = 0
    entries = 0

    def visit(path: Path, depth: int) -> None:
        nonlocal total, entries
        if depth > _MAX_DEPTH:
            raise RuntimeError("artifact directory nesting exceeds the safe limit")
        try:
            with os.scandir(path) as iterator:
                for entry in iterator:
                    entries += 1
                    if entries > _MAX_ENTRIES:
                        raise RuntimeError("artifact tree exceeds the safe entry limit")
                    try:
                        info = entry.stat(follow_symlinks=False)
                    except FileNotFoundError:
                        continue
                    except OSError as exc:
                        raise RuntimeError(f"cannot inspect artifact entry: {exc}") from exc
                    mode = info.st_mode
                    if stat.S_ISLNK(mode):
                        raise RuntimeError("artifact tree contains a symbolic link")
                    if stat.S_ISDIR(mode):
                        visit(Path(entry.path), depth + 1)
                    elif stat.S_ISREG(mode):
                        identity = (info.st_dev, info.st_ino)
                        if identity not in seen:
                            seen.add(identity)
                            total += info.st_size
                    else:
                        raise RuntimeError("artifact tree contains a non-regular entry")
        except FileNotFoundError:
            # Atomic publication and concurrent cleanup may remove a child directory.
            return
        except OSError as exc:
            raise RuntimeError(f"cannot enumerate artifact directory {path}: {exc}") from exc

    for root in paths:
        try:
            info = root.lstat()
        except FileNotFoundError as exc:
            raise RuntimeError(f"artifact directory does not exist: {root}") from exc
        except OSError as exc:
            raise RuntimeError(f"cannot inspect artifact directory {root}: {exc}") from exc
        if not stat.S_ISDIR(info.st_mode):
            raise RuntimeError(f"artifact root is not a real directory: {root}")
        visit(root, 0)
    return total


def _directory_free(path: Path) -> int:
    try:
        stats = os.statvfs(path)
        return stats.f_bavail * stats.f_frsize
    except OSError as exc:
        raise RuntimeError(f"cannot measure free space for {path}: {exc}") from exc


def snapshot(root: Path, models: Path, *, gpu: bool = False) -> _Snapshot:
    """Take one JSON-compatible snapshot of system resources and artifact bytes."""
    memory = _meminfo()
    pressure = _pressure()
    cpu_idle, cpu_total = _cpu()
    disk_bytes = _artifact_bytes((root, models))
    disk_free = min(_directory_free(root), _directory_free(models))
    try:
        shm = os.statvfs("/dev/shm")
    except OSError as exc:
        raise RuntimeError(f"cannot measure /dev/shm: {exc}") from exc
    shm_total = shm.f_blocks * shm.f_frsize
    shm_free = shm.f_bavail * shm.f_frsize
    values = _gpu() if gpu else _NO_GPU_SAMPLE
    return {
        "at_ns": monotonic_ns(),
        "available": memory["MemAvailable"],
        "swap_used": memory["SwapTotal"] - memory["SwapFree"],
        "shm_free": shm_free,
        "shm_used": max(0, shm_total - shm_free),
        "disk_bytes": disk_bytes,
        "disk_free": disk_free,
        "cpu_idle": cpu_idle,
        "cpu_total": cpu_total,
        "gpu_percent": values[0],
        "sm_mhz": values[1],
        "power_w": values[2],
        "temperature_c": values[3],
        "bandwidth_percent": values[4],
        "memory_psi": pressure,
    }


def metrics(initial: _Snapshot, previous: _Snapshot, current: _Snapshot) -> _Metrics:
    """Return dashboard resource metrics from cumulative snapshots."""
    elapsed_total = current["cpu_total"] - previous["cpu_total"]
    elapsed_idle = current["cpu_idle"] - previous["cpu_idle"]
    cpu_percent = None
    if elapsed_total > 0 and elapsed_idle >= 0:
        cpu_percent = min(100.0, max(0.0, 100 * (1 - elapsed_idle / elapsed_total)))
    return {
        "cpu_percent": cpu_percent,
        "gpu_percent": current["gpu_percent"],
        "memory_gib": max(0, initial["available"] - current["available"]) / _GIB,
        "disk_gib": current["disk_bytes"] / _GIB,
        "memory_free_gib": current["available"] / _GIB,
    }


def enforce(
    settings: _Limits, initial: _Snapshot, current: _Snapshot, *, preflight: bool = False
) -> None:
    """Raise RuntimeError when a resource budget or safety reserve is violated."""
    memory_limit = settings.memory_gib * _GIB
    disk_limit = settings.disk_gib * _GIB
    if preflight:
        if current["available"] < (settings.memory_gib + 8) * _GIB:
            raise RuntimeError(
                "preflight system available memory is below memory budget plus 8 GiB"
            )
        pool_bytes = settings.pool_frames * _FRAME_BYTES
        preview_height = max(1, settings.preview_width * 480 // 854)
        preview_bytes = (settings.producers + 1) * settings.preview_width * preview_height * 3
        shm_required = pool_bytes + preview_bytes + 256 * _MIB
        if current["shm_free"] < shm_required:
            raise RuntimeError(
                "preflight /dev/shm free space is below frame pool, preview and 256 MiB reserve"
            )
        if current["disk_free"] < disk_limit + _GIB:
            raise RuntimeError("preflight work-disk free space is below disk budget plus 1 GiB")
    else:
        if current["available"] < 8 * _GIB:
            raise RuntimeError("system available memory is below the 8 GiB safety floor")
        if current["shm_free"] < 64 * _MIB:
            raise RuntimeError("/dev/shm free space is below the 64 MiB safety reserve")
        if current["disk_free"] < 256 * _MIB:
            raise RuntimeError("work-disk free space is below the 256 MiB safety reserve")
    if initial["available"] - current["available"] >= memory_limit:
        raise RuntimeError("system available memory reduction reached the configured memory budget")
    if current["swap_used"] > initial["swap_used"]:
        raise RuntimeError("swap usage increased during the run")
    if current["disk_bytes"] >= disk_limit:
        raise RuntimeError("private artifact bytes reached the configured disk budget")
