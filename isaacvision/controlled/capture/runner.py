"""One coordinator, bounded isolated game workers and resumable atomic segments."""

from __future__ import annotations

import errno
import hashlib
import os
import re
import shutil
import signal
import stat
import subprocess
import tempfile
import threading
import time
import uuid
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from pathlib import Path

import zstandard

from isaacvision.dataset.publication import publish_directory
from isaacvision.dataset.views import iv480

from ..io import atomic, canonical, decode, digest, private, read, sync_dir
from ..planning.recipe import LOCKS, MAX_BYTES, environment, load_catalog, load_plan
from ..planning.room_binding import diagnostic_configs
from ..planning.room_exposure import room_exposure
from . import retention
from .dashboard import create_server, validate_temporary
from .game import Game
from .graphics import MAX_TRACE, build_layer
from .retention import exclusive as _exclusive
from .segment import grab, load_segment, preview, write_segment
from .window import MAX_WINDOW_BYTES
from .workspace import (
    ATTEMPT,
    RECORD_LIMIT,
    RECORD_NAME,
    RUN_FORMAT,
    RUN_FORMATS,
    discard_attempt,
    workspace,
)

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
_MAX_SEGMENT = 64_000_000
_PREVIEWS = 8
_MAX_PREVIEW = 4 << 20
_MAX_STATUS = 512 << 10
_MAX_ERROR = 4 << 10
_MAX_SEAL = 4 << 10
_MAX_SELECTION = 128 << 20
_SELECTION_ROW = 1024
_MAX_ATTEMPTS = 3
_MAX_TEMPORARY = 20_000_000_000
_GAME_TEMPORARY = 2_000_000_000
# The scan is consumed before the clean and marked swaps are requested.
_WORKER_TEMPORARY = _GAME_TEMPORARY + max(MAX_TRACE, MAX_WINDOW_BYTES)
_SHARED_TEMPORARY = 8 << 20  # Capture layer and small replay/launcher temporaries.
_TASK_BYTES = _MAX_SEGMENT + _MAX_PREVIEW + _MAX_ATTEMPTS * _MAX_ERROR
_STORAGE_ERRORS = {errno.ENOSPC, errno.EDQUOT, errno.EROFS, errno.EFBIG}
_FAILED = (OSError, ValueError, subprocess.SubprocessError, RuntimeError, zstandard.ZstdError)


def _message(exc: Exception) -> str:
    return "".join(c if c.isprintable() else " " for c in str(exc))[:440] or type(exc).__name__


def _storage_error(exc: Exception) -> bool:
    return isinstance(exc, OSError) and exc.errno in _STORAGE_ERRORS


def _present(path: Path) -> bool:
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    return True


def _same_directory(path: Path, device: int) -> Path:
    if private(path).stat().st_dev != device or path.is_mount():
        raise ValueError(f"run directory is on a separate filesystem: {path}")
    return path


def _failures(run: Path, known: set[str], captured: set[str] | None = None):
    """Validate the confirmed attempts and retain one digest per published record."""
    errors = _same_directory(run / "errors", run.stat().st_dev)
    seen = {}
    pins = {}
    for file in errors.iterdir():
        # A hard crash during an atomic write can leave its unlinked temporary name.
        if file.name.startswith(".writing-"):
            continue
        data = read(file, _MAX_ERROR)
        error = decode(data)
        if (not isinstance(error, dict)
                or error.keys() != {"episode_id", "attempt", "worker", "type", "message"}
                or not isinstance(error["episode_id"], str)
                or type(error["worker"]) is not int or not 1 <= error["worker"] <= 8
                or any(type(error[k]) is not str or not error[k].isprintable() or not error[k]
                       for k in ("type", "message"))
                or error["episode_id"] not in known or type(error.get("attempt")) is not int
                or not 1 <= error["attempt"] <= _MAX_ATTEMPTS
                or file.name != f"{error['episode_id']}-{error['attempt']}.json"):
            raise ValueError("invalid failure record")
        seen.setdefault(error["episode_id"], set()).add(error["attempt"])
        pins[file.name] = digest(data)
    attempts = {}
    for key, values in seen.items():
        highest = max(values)
        if values != set(range(1, highest + 1)):
            raise ValueError("out of order or incomplete failure records")
        attempts[key] = highest
    if captured:
        exhausted = {key for key, attempt in attempts.items() if attempt >= _MAX_ATTEMPTS}
        if captured & exhausted:
            raise ValueError("episode cannot be both captured and exhausted")
    return attempts, pins


def _failure_digest(pins: dict[str, str]) -> str:
    """Commit to names and exact contents, independent of worker completion order."""
    checksum = hashlib.sha256()
    for name in sorted(pins):
        checksum.update(canonical([name, pins[name]]))
    return checksum.hexdigest()


def _usage(root: Path, *, exclude: Path | None = None, live_workspace: bool = False,
           sampling: bool = False) -> tuple[int, list[tuple[str, os.stat_result]]]:
    """Return logical size and, when sampling, one snapshot per regular inode.

    A new atomic file can momentarily have two links to the same data. Do
    not count that inode twice during sampling. Only count allocated blocks
    towards a free-space credit; a large sparse file buys no extra space.
    """
    device = private(root).stat().st_dev
    folders = [root]
    total, files = 0, []
    seen = set()
    while folders:
        folder = folders.pop()
        try:
            with os.scandir(folder) as entries:
                paths = list(entries)
        except FileNotFoundError:
            if live_workspace or sampling:
                continue
            raise
        for entry in paths:
            if exclude is not None and entry.path == str(exclude):
                continue
            try:
                info = entry.stat(follow_symlinks=False)
            except FileNotFoundError:
                if live_workspace or sampling:
                    continue
                raise
            if info.st_dev != device:
                raise ValueError(f"unexpected filesystem in run: {entry.path}")
            if stat.S_ISDIR(info.st_mode):
                folders.append(entry.path)
            elif stat.S_ISREG(info.st_mode):
                if sampling:
                    if info.st_ino in seen:
                        continue
                    seen.add(info.st_ino)
                    files.append((entry.path, info))
                total += info.st_size
            elif not (live_workspace and (stat.S_ISLNK(info.st_mode) or stat.S_ISSOCK(info.st_mode))):
                raise ValueError(f"unexpected file type in run: {entry.path}")
    return total, files


def _still_allocated(files):
    """Credit only unchanged allocations spanning the free-space read.

    Game shutdown and failed attempts can delete files outside the scheduler
    lock. A released block may already be in disk_usage().free. Conversely,
    a file created after that read must not buy extra credit either.
    """
    allocated = 0
    for path, before in files:
        try:
            now = os.lstat(path)
        except (FileNotFoundError, NotADirectoryError):
            continue
        if os.path.samestat(before, now) and now.st_ctime_ns == before.st_ctime_ns:
            allocated += min(before.st_size, now.st_size, min(before.st_blocks, now.st_blocks) * 512)
    return allocated


def _bytes(root: Path, **kwargs) -> int:
    return _usage(root, **kwargs)[0]


def _temporary_history(run, config, temporary_limit, resume):
    result = {"limit_bytes": temporary_limit, "sampled_bytes": 0, "sampled_peak_bytes": 0,
              "reserved_peak_bytes": 0, "history_complete": not resume}
    if not resume or not _present(run / "status.json"):
        return result
    status = decode(read(run / "status.json", _MAX_STATUS))
    if (type(status) is not dict or status.get("format") != "iv-monitor/1"
            or status.get("run_id") != run.name or status.get("started_at") != config["started_at"]):
        raise ValueError("unbound temporary history on resume")
    if "temporary" not in status:
        return result
    previous = status["temporary"]
    try:
        validate_temporary(previous)
    except ValueError as exc:
        raise ValueError("invalid temporary history") from exc
    if previous["limit_bytes"] != temporary_limit:
        raise ValueError("changed temporary limit on resume")
    return {**previous, "history_complete": previous["history_complete"]
            and status.get("state") in ("interrupted", "failed", "blocked")}


@contextmanager
def _interruptible(stop: threading.Event):
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    old = {s: signal.signal(s, lambda *_: stop.set()) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)


def _check_result(row, last, tokens) -> None:
    session = row["session_id"]
    if row["bind_token"] in tokens:
        raise ValueError("reused bind token")
    if session in last:
        prev = last[session]
        if (prev["split"] != row["split"] or prev["number"] >= row["number"]
                or prev["present_seq"] >= row["present_seq"]
                or prev["timestamp_ns"] >= row["timestamp_ns"]):
            raise ValueError("session order or partition violation")


def _remember_result(row, last, tokens) -> None:
    last[row["session_id"]] = row
    tokens.add(row["bind_token"])


def _diagnostics(recipe, plan_id, env, rows):
    if ("template_readback" not in env
            or not any(r["template"] is None and r["scene"]["room"] is not None for r in rows)):
        return {}
    return diagnostic_configs(load_catalog(recipe, plan_id), rows)


def _existing(run: Path, plan_id: str, env: dict, rows: list, diagnostics, game: Path | None = None,
              *, window_differences=None):
    todo = {r["episode_id"]: r for r in rows}
    results = []
    device = run.stat().st_dev
    for path in _same_directory(run / "segments", device).iterdir():
        episode = todo.pop(path.name, None)
        if episode is None:
            raise ValueError(f"unexpected segment: {path.name}")
        row, pixels, _ = load_segment(_same_directory(path, device), plan_id, episode, env,
                                      diagnostic=diagnostics.get(path.name), replay_game=game)
        if "reference" in episode:
            reference = episode["reference"]
            if row["scene_sha256"] != reference["scene_sha256"]:
                raise ValueError("recapture differs from the selected window scene")
            # Pixel differences across hosts are reported separately from
            # incorrect phases. The scanner compared upright 480p RGB.
            if window_differences is not None and digest(iv480(pixels, 854, 480)) != reference["rgb_sha256"]:
                window_differences.append(episode["number"])
        results.append(row)
    last, tokens = {}, set()
    results.sort(key=lambda r: r["number"])
    for result in results:
        _check_result(result, last, tokens)
        _remember_result(result, last, tokens)
    return results, list(todo.values()), last, tokens


def _verify_locked(run: Path, plan_id: str, env: dict, rows: list, diagnostics,
                   replay_game: Path | None = None):
    config = decode(read(run / "run.json"))
    if not isinstance(config, dict) or config.get("format") not in RUN_FORMATS or config.get("plan_id") != plan_id:
        raise ValueError("wrong recipe")
    differences = []
    results, missing, _, _ = _existing(run, plan_id, env, rows, diagnostics, replay_game,
                                       window_differences=differences)
    if missing and any(_present(run / name) for name in ("seal.json", "selection.lock.jsonl")):
        raise ValueError("run with a seal or selection is missing segments")
    attempts, pins = _failures(run, {r["episode_id"] for r in rows}, {r["episode_id"] for r in results})
    if not missing:
        selection = read(run / "selection.lock.jsonl", _MAX_SELECTION)
        seal = decode(read(run / "seal.json", _MAX_SEAL))
        expected = _seal(plan_id, selection, len(results), pins if config["format"] == RUN_FORMAT else None)
        if selection_bytes(results) != selection or canonical(seal) != canonical(expected):
            raise ValueError("unsealed or changed selection or failure records")
    status = {"plan_id": plan_id, "verified": len(results), "missing": len(missing),
              "double_replayed_now": len(results) if replay_game else 0,
              "training_eligible": False}
    if rows and "reference" in rows[0]:
        status["window_rgb_differences"] = sorted(differences)
    return status, results, attempts


def verified_selection(run: Path, recipe: Path, replay_game: Path | None = None):
    plan_id, env, _, rows = load_plan(recipe)
    diagnostics = _diagnostics(recipe, plan_id, env, rows)
    with _exclusive(private(run)):
        status, results, _ = _verify_locked(run, plan_id, env, rows, diagnostics, replay_game)
        return status, results


def verify_run(run: Path, recipe: Path, *, replay_game: Path | None = None) -> dict:
    status, _ = verified_selection(run, recipe, replay_game)
    return status


def _new_report_path(report: Path, recipe: Path, run: Path) -> None:
    if _present(report):
        raise ValueError("choose a new report path outside the recipe and run")
    candidates = (report.absolute(), report.resolve())
    for root in (recipe, run):
        for base in (root.absolute(), root.resolve()):
            if any(path == base or path.is_relative_to(base) for path in candidates):
                raise ValueError("choose a new report path outside the recipe and run")


def room_report(recipe: Path, run: Path, report: Path) -> dict:
    """Publish a verified static room-exposure report without changing the run.

    The run directory is exclusively locked while committed segments are
    re-verified and failure records are read with the same validation used by
    resume capture. Only episodes with three confirmed failure records are
    exhausted; ``status.json`` is never consulted. The destination must be new
    and outside both the recipe and the run.

    Notes:
        Neither the recipe nor the run is modified. The report is atomically
        linked into place without replacing an existing file, and it contains
        ``plan_id``, ``summary`` and per-template ``rows`` while only the
        summary is returned for CLI printing.

    Args:
        recipe: Locked plan directory containing the catalog lock.
        run: Local capture task directory to inspect read-only.
        report: Nonexistent output path outside the recipe and run.

    Returns:
        The room-exposure summary mapping; the published report additionally
        holds ``plan_id`` and the ordered per-template ``rows``.

    Raises:
        ValueError: If paths, locks, segments, records or plan bindings are
            invalid or contradictory.
        OSError: If the exclusive run lock cannot be acquired or the atomic
            report publication fails.
    """
    _new_report_path(report, recipe, run)
    plan_id, env, _, rows = load_plan(recipe)
    inventory = load_catalog(recipe, plan_id)
    diagnostics = diagnostic_configs(inventory, rows) if "template_readback" in env else {}
    with _exclusive(private(run)):
        _, results, attempts = _verify_locked(run, plan_id, env, rows, diagnostics)
        captured = {result["episode_id"] for result in results}
    del results
    exhausted = {key for key, attempt in attempts.items() if attempt >= _MAX_ATTEMPTS}
    del attempts
    exposure = room_exposure(inventory, rows, captured, exhausted)
    del inventory, rows, captured, exhausted
    summary, output_rows = exposure["summary"], exposure["rows"]
    del exposure
    payload = {"plan_id": plan_id, "summary": summary, "rows": output_rows}
    retention.write_report(run, report, canonical(payload))
    return summary


def compare(first: Path, second: Path, recipe: Path) -> dict:
    """Compare an independently regenerated run without comparing volatile tokens."""
    records = []
    for path in (first, second):
        status, rows = verified_selection(path, recipe)
        if status["missing"]:
            raise ValueError("cannot compare incomplete runs")
        records.append(rows)
    mismatches, pixels = [], 0
    for a, b in zip(*records, strict=True):
        if a["session_id"] == b["session_id"] or a["bind_token"] == b["bind_token"]:
            raise ValueError("cannot use the same capture as independent reproduction")
        if any(a[key] != b[key] for key in ("frame_uid", "split", "scene_sha256", "step_id")):
            mismatches.append(a["episode_id"])
        pixels += a["pixels_sha256"] != b["pixels_sha256"]
    return {"compared": len(records[0]), "scene_mismatches": mismatches,
            "pixel_differences": pixels, "training_eligible": False}


def selection_bytes(results: list) -> bytes:
    return b"".join(canonical(x) for x in sorted(results, key=lambda r: r["number"]))


def _seal(plan_id: str, selection: bytes, count: int, pins: dict[str, str] | None = None) -> dict:
    seal = {"state": "pending", "plan_id": plan_id, "selection_sha256": digest(selection), "count": count}
    if pins is not None:  # Historical iv-run/1 seals never committed to errors/.
        seal.update(failure_count=len(pins), failures_sha256=_failure_digest(pins))
    return seal


class _Coordinator:
    def __init__(self, run, plan_id, env, config, rows, workers, work, game, wine, threads, max_new,
                 recipe_bytes, temporary_limit, *, resume, diagnostics, archive_limit=MAX_BYTES):
        self.run, self.config, self.rows, self.work = run, config, rows, work
        self.plan_id, self.env, self.game, self.wine, self.threads = plan_id, env, game, wine, threads
        self.lock = threading.Condition()
        self.stop = threading.Event()
        self.diagnostics = diagnostics
        self.results, missing, self.sessions, self.tokens = _existing(run, plan_id, env, rows, diagnostics)
        if missing and _present(run / "selection.lock.jsonl"):
            raise ValueError("run with a selection is missing segments")
        self.workers = [{"id": i+1, "state": "idle", "episode_id": "", "tags": [], "captured": 0,
                          "failed": 0, "updated_at": time.time(), "message": "等待分配"} for i in range(workers)]
        self.started = time.monotonic()
        self.new = 0
        self.staging = run / "staging"
        self.recipe_bytes = recipe_bytes
        self.archive_limit = min(config["budget_bytes"], archive_limit)
        self.temporary_limit = temporary_limit
        self.temporary = _temporary_history(run, config, temporary_limit, resume)
        self.used = _bytes(run, exclude=self.staging)
        self.status_size = self._status_bytes()
        self.same_disk = run.stat().st_dev == work.stat().st_dev
        # Reject links or foreign filesystems before recovery can delete anything.
        self._observe(_bytes(self.staging))
        self.reserved = 0
        self.selection_bytes = sum(len(canonical(row)) for row in self.results)
        self.missing = {row["episode_id"] for row in missing}
        self.state = "running"
        self.message = "逐帧校验原图和两次独立重放。当前为待认证原始数据。"
        known = {row["episode_id"] for row in rows}
        self.attempts, self.failure_pins = _failures(run, known, known - self.missing)
        try:
            self._recover_attempts(known)
        except OSError as exc:
            if not _storage_error(exc):
                raise
            self._block("空间不足，无法记录中断的尝试。")
        self.stale_bytes = _bytes(self.staging)
        self.queue = deque([row for row in missing
                            if self.attempts.get(row["episode_id"], 0) < _MAX_ATTEMPTS][:max_new])
        active = min(workers, len(self.queue))
        self.workspace_bytes = active * _WORKER_TEMPORARY + (_SHARED_TEMPORARY if active else 0)
        # Wine creates most files at boot. Limit unmeasured concurrent boots
        # separately from the number of games allowed to render together.
        self.boots = threading.BoundedSemaphore(3)
        self.recent = []
        self.new_previews = set()

    def _restore_previews(self):
        for item in sorted(self.results, key=lambda r: r["captured_at"])[-_PREVIEWS:]:
            row = self.rows[item["number"]]
            _, pixels, _ = load_segment(self.run / "segments" / row["episode_id"], self.plan_id, row, self.env,
                                        diagnostic=self.diagnostics.get(row["episode_id"]))
            png = preview(pixels)
            path = self.run / "previews" / f"{digest(png)}.png"
            if _present(path) or (not self.stop.is_set() and self._fits(0, preview_bytes=len(png))):
                self._add_preview(item, row, png)

    def _recover_attempts(self, known):
        recovering = set()
        for path in sorted(self.staging.iterdir()):
            match = ATTEMPT.fullmatch(path.name)
            if not match or match[1] not in known:
                continue
            key, attempt, worker = match[1], int(match[2]), int(match[3])
            _same_directory(path, self.run.stat().st_dev)
            if key in recovering:
                raise ValueError(f"unexpected entry in attempt checkpoint: {path}")
            recovering.add(key)
            if key in self.missing and attempt > self.attempts.get(key, 0):
                if attempt != self.attempts.get(key, 0) + 1:
                    raise ValueError(f"out of order attempt checkpoint: {path}")
                discard_attempt(self.run, path.name, finish=False)
                self._record_error(key, attempt, worker, InterruptedError("attempt interrupted before publication"))
            elif key not in self.missing:
                sync_dir(self.run / "segments")
            self._clear_attempt(path)

    def _clear_attempt(self, path):
        discard_attempt(self.run, path.name, finish=True)

    def _status_bytes(self):
        path = self.run / "status.json"
        return path.stat().st_size if _present(path) else 0

    def _observe(self, current):
        self.temporary["sampled_bytes"] = current
        self.temporary["sampled_peak_bytes"] = max(self.temporary["sampled_peak_bytes"], current)

    def _sample(self):
        """Sample live directories while publication and admission are serialized."""
        with self.lock:
            work, live = _usage(self.work, live_workspace=True, sampling=True)
            staged, pending = _usage(self.staging, sampling=True)
            self._observe(work + staged)
            if work + staged > self.temporary_limit:
                self._block("暂存采样已超过限额，已停止分配新场景。")
            return live, pending

    def _reserve(self, amount):
        self.temporary["reserved_peak_bytes"] = max(self.temporary["reserved_peak_bytes"], amount)

    def _add_preview(self, result, row, png):
        if len(png) > _MAX_PREVIEW:
            raise ValueError("preview exceeds storage reservation")
        path = f"previews/{digest(png)}.png"
        if not _present(self.run / path):
            atomic(self.run / path, png)
            self.new_previews.add(path)
            self.used += len(png)
        elif read(self.run / path) != png:
            raise ValueError("preview digest mismatch")
        self.recent.insert(0, {"episode_id": row["episode_id"], "tags": row["tags"], "path": path,
                               "worker": result["worker"], "captured_at": result["captured_at"]})
        if len(self.recent) > _PREVIEWS:
            old = self.recent.pop()
            if old["path"] in self.new_previews and all(r["path"] != old["path"] for r in self.recent):
                stale = self.run / old["path"]
                size = stale.stat().st_size
                stale.unlink()
                self.used -= size
                self.new_previews.remove(old["path"])

    def _update(self, worker=None, **changes):
        with self.lock:
            if worker is not None:
                worker.update(changes, updated_at=time.time())
            status = {"format": "iv-monitor/1", "run_id": self.run.name, "state": self.state,
                      "started_at": self.config["started_at"], "updated_at": time.time(),
                      "total": len(self.rows), "captured": len(self.results), "failed": len(self.failure_pins),
                      "certified": 0, "replayed": len(self.results),
                      "rate_per_min": round(self.new * 60 / max(0.01, time.monotonic()-self.started), 3),
                      "bytes": self.used, "budget_bytes": self.config["budget_bytes"],
                      "temporary": dict(self.temporary),
                      "message": self.message, "workers": self.workers, "recent": self.recent}
            data = canonical(status)
            used = self.used - self.status_size + len(data)
            if len(data) > _MAX_STATUS:
                raise ValueError("monitor status exceeds storage reservation")
            if used + self.recipe_bytes <= self.archive_limit:
                try:
                    atomic(self.run / "status.json", data, replace=True)
                except OSError as exc:
                    if not _storage_error(exc) or self.state == "running":
                        raise
                else:
                    self.used, self.status_size = used, len(data)
            return status

    def _fits(self, tasks, *, preview_bytes=0):
        # Hold enough for all remaining selection rows, including beyond max_new.
        # Status replacement also needs room for its temporary file.
        selection = self.selection_bytes + len(self.missing) * _SELECTION_ROW
        finish = selection + _MAX_SEAL + _MAX_STATUS
        destination = finish + tasks * _TASK_BYTES + preview_bytes
        temporary = self.stale_bytes + max(
            self.workspace_bytes + tasks * _TASK_BYTES + preview_bytes + _MAX_STATUS, finish)
        if (self.used + self.recipe_bytes + destination > self.archive_limit
                or temporary > self.temporary_limit):
            return False
        live, pending = self._sample()
        if self.stop.is_set():
            return False
        free = shutil.disk_usage(self.run).free
        shared = self.workspace_bytes if self.same_disk else 0
        if free < destination + shared:
            written = max(0, _still_allocated(pending) - self.stale_bytes)
            destination -= min(written, tasks * _MAX_SEGMENT)
            if self.same_disk:
                shared = max(0, shared - _still_allocated(live))
            if free < destination + shared:
                return False
        if not self.same_disk:
            work_free = shutil.disk_usage(self.work).free
            if work_free < self.workspace_bytes and work_free + _still_allocated(live) < self.workspace_bytes:
                return False
        self._reserve(temporary)
        return True

    def _block(self, message):
        with self.lock:
            self.state, self.message = "blocked", message
            self.stop.set()
            self.lock.notify_all()

    def _next(self):
        with self.lock:
            while self.queue and not self.stop.is_set():
                if self._fits(self.reserved + 1):
                    self.reserved += 1
                    return self.queue.popleft()
                if not self.reserved:
                    self._block("封存或暂存空间不足，已停止分配新场景。")
                    return None
                self.lock.wait()

    def _commit(self, staged, row, result, worker, png):
        size = len(canonical(result))
        if (size > _SELECTION_ROW or len(png) > _MAX_PREVIEW
                or _bytes(staged) != result["bytes"] or result["bytes"] > _MAX_SEGMENT
                or any(result[name] != row[name] for name in ("episode_id", "number", "step_id", "split"))):
            raise ValueError("staged segment differs from its reservation or episode")
        with self.lock:
            self._sample()
            if self.state == "blocked":
                # A global stop cancels this attempt; no local evidence failed.
                return
            key = row["episode_id"]
            path = self.run / "segments" / key
            if key not in self.missing or _present(path):
                raise FileExistsError(path)
            _check_result(result, self.sessions, self.tokens)
            publish_directory(staged, path)
            sync_dir(path.parent)
            sync_dir(staged.parent)
            self.results.append(result)
            _remember_result(result, self.sessions, self.tokens)
            self.missing.remove(key)
            self.selection_bytes += size
            self.used += result["bytes"]
            self.new += 1
            self._add_preview(result, row, png)
            self._update(worker, state="idle", captured=worker["captured"]+1, message="双重放通过，已封存")

    def _record_error(self, key, attempt, worker_id, exc):
        error = {"episode_id": key, "attempt": attempt, "worker": worker_id,
                 "type": type(exc).__name__, "message": _message(exc)}
        data = canonical(error)
        if len(data) > _MAX_ERROR:
            raise ValueError("failure record exceeds storage reservation")
        if self.used + self.recipe_bytes + len(data) > self.archive_limit:
            raise OSError(errno.ENOSPC, "insufficient budget for the failure record")
        path = self.run / "errors" / f"{key}-{attempt}.json"
        if _present(path):
            raise FileExistsError(path)
        atomic(path, data, replace=True)
        self.used += len(data)
        self.attempts[key] = attempt
        self.failure_pins[path.name] = digest(data)
        return error

    def _reject(self, row, attempt, worker, exc):
        with self.lock:
            error = self._record_error(row["episode_id"], attempt, worker["id"], exc)
            self._update(worker, failed=worker["failed"]+1,
                         state="retrying" if attempt < _MAX_ATTEMPTS else "failed", message=error["message"])

    def _worker(self, worker):
        try:
            self._run_worker(worker)
        except BaseException:
            with self.lock:
                self.stop.set()
                self.lock.notify_all()
            raise

    def _run_worker(self, worker):
        base = self.work / str(worker["id"])
        split = instance = None
        with ExitStack() as lifetime:
            while (row := self._next()) is not None:
                try:
                    key = row["episode_id"]
                    for attempt in range(self.attempts.get(key, 0)+1, _MAX_ATTEMPTS+1):
                        if self.stop.is_set():
                            break
                        self._update(worker, episode_id=key, tags=row["tags"], state="starting",
                                     message=f"准备场景 {row['number']+1} · 尝试 {attempt}/3")
                        checkpoint = self.staging / f"attempt-{key}-{attempt}-{worker['id']}"
                        checkpoint.mkdir(mode=0o700)
                        sync_dir(self.staging)
                        staged = checkpoint / "segment"
                        reporting = False
                        try:
                            if instance is None or split != row["split"]:
                                lifetime.close()
                                base.mkdir(mode=0o700, exist_ok=True)
                                scratch = Path(lifetime.enter_context(tempfile.TemporaryDirectory(dir=base)))
                                gl, engine = scratch / "gl", scratch / "engine"
                                gl.mkdir()
                                engine.mkdir()
                                session, split = uuid.uuid4().hex, row["split"]
                                with self.boots:
                                    if self.stop.is_set():
                                        self._clear_attempt(checkpoint)
                                        break
                                    instance = lifetime.enter_context(Game(
                                        self.game, self.wine, engine, render_threads=self.threads,
                                        mapped_sha256=self.env.get("mods", {}).get("room_content_sha256"),
                                        extra_env={"IV_GL_DIR": str(gl), "LD_LIBRARY_PATH": str(self.work)}))
                                    self._check_workspace(scratch)
                                    self._sample()
                            self._check_workspace(scratch)
                            if self.stop.is_set():
                                self._clear_attempt(checkpoint)
                                break
                            reporting = True
                            self._update(worker, state="running", message="布景并等待目标呈现")
                            reporting = False
                            capture = grab(instance, gl, row)
                            self._check_workspace(scratch)
                            if self.state == "blocked":
                                del capture
                                self._clear_attempt(checkpoint)
                                break
                            reporting = True
                            self._update(worker, message="校验交换缓冲，执行两次独立重放")
                            reporting = False
                            result = write_segment(staged, self.plan_id, self.env, row, session,
                                                   worker["id"], capture, self.game, max_bytes=_MAX_SEGMENT,
                                                   diagnostic=self.diagnostics.get(key))
                            png = preview(capture[0])
                            del capture
                            self._commit(staged, row, result, worker, png)
                        except _FAILED as exc:
                            if reporting:
                                # A broken monitor write is a coordinator failure.
                                # No segment write has begun at either update.
                                self._clear_attempt(checkpoint)
                                raise
                            if _present(self.run / "segments" / key):
                                raise
                            self._sample()
                            if _storage_error(exc):
                                self._block(f"存储失败，已停止分配新场景：{_message(exc)}")
                            lifetime.close()
                            instance = None
                            # Free this attempt's shard before writing the durable
                            # error, but leave its checkpoint if the error write fails.
                            discard_attempt(self.run, checkpoint.name, finish=False)
                            self._reject(row, attempt, worker, exc)
                            self._clear_attempt(checkpoint)
                        else:
                            self._clear_attempt(checkpoint)
                            break
                except OSError as exc:
                    if not _storage_error(exc):
                        self.stop.set()
                        raise
                    self._block(f"存储失败，已停止分配新场景：{_message(exc)}")
                except BaseException:
                    self.stop.set()
                    raise
                finally:
                    with self.lock:
                        self.reserved -= 1
                        self.lock.notify_all()
        if worker["state"] != "failed":
            self._update(worker, state="stopped", message="副本已关闭")

    def _check_workspace(self, scratch):
        if _bytes(scratch, live_workspace=True) > _GAME_TEMPORARY:
            self._block("游戏工作区超过暂存预留，已停止分配新场景。")
            raise OSError(errno.ENOSPC, "isolated game workspace exceeded its reservation")

    def _finish(self):
        if self.selection_bytes > _MAX_SELECTION:
            raise ValueError("selection exceeds reader limit")
        selection = selection_bytes(self.results)
        path = self.run / "selection.lock.jsonl"
        known = {row["episode_id"] for row in self.rows}
        attempts, pins = _failures(self.run, known, known)
        if pins != self.failure_pins or attempts != self.attempts:
            raise ValueError("failure records changed before sealing")
        seal = canonical(_seal(self.plan_id, selection, len(self.results), pins))
        new_selection = not _present(path)
        needed = len(seal) + (len(selection) if new_selection else 0)
        if (self.used + self.recipe_bytes + needed + _MAX_STATUS > self.archive_limit
                or self.stale_bytes + needed + _MAX_STATUS > self.temporary_limit
                or shutil.disk_usage(self.run).free < needed + _MAX_STATUS):
            self._block("剩余空间不足，无法封存选择清单。")
            return
        self._reserve(self.stale_bytes + needed + _MAX_STATUS)
        if new_selection:
            atomic(path, selection, replace=True)
            self.used += len(selection)
        if read(path, _MAX_SELECTION) != selection:
            raise ValueError("unsealed or changed selection")
        atomic(self.run / "seal.json", seal, replace=True)
        self.used += len(seal)
        self.state, self.message = "completed", "本批原始采集完成。对象归属及标签尚未通过训练认证。"

    def collect(self, include, release_workspace):
        try:
            with _interruptible(self.stop):
                self._restore_previews()
                if self.queue and not self.stop.is_set():
                    if not self._fits(1):
                        self._block("封存或暂存空间不足，已停止分配新场景。")
                    else:
                        self._update()
                        if build_layer(self.work, include) != self.env["config"]["egl_layer_sha256"]:
                            raise ValueError("compiled capture layer differs from the recipe")
                        if _bytes(self.work) > _SHARED_TEMPORARY:
                            raise OSError(errno.ENOSPC, "capture layer exceeded its workspace reservation")
                        self._run_pool()
                        (self.work / "libEGL.so.1").unlink(missing_ok=True)
                self._sample()
                # A live Wine child or an ownership mismatch must be recoverable
                # on resume. Do not publish the irreversible seal before cleanup.
                release_workspace()
                self.used = _bytes(self.run, exclude=self.staging)
                self._observe(_bytes(self.staging))
                if not self.missing and self.state != "blocked":
                    self._finish()
                elif self.state != "blocked":
                    exhausted = any(self.attempts.get(key, 0) >= _MAX_ATTEMPTS for key in self.missing)
                    self.state = "failed" if exhausted else "interrupted"
                    self.message = "部分场景重试耗尽，详见 errors/。" if exhausted else "已保存进度，可以续采。"
        except OSError as exc:
            if not _storage_error(exc):
                self._fail(exc)
                raise
            self._block(f"存储失败，已停止分配新场景：{_message(exc)}")
        except BaseException as exc:
            self._fail(exc)
            raise
        self.used = _bytes(self.run, exclude=self.staging)
        self.stale_bytes = _bytes(self.staging)
        self.status_size = self._status_bytes()
        self._observe(self.stale_bytes)
        return self._update()

    def _run_pool(self):
        with ThreadPoolExecutor(max_workers=len(self.workers)) as pool:
            try:
                pending = {pool.submit(self._worker, worker) for worker in self.workers}
                while pending:
                    done, pending = wait(pending, timeout=5, return_when=FIRST_COMPLETED)
                    for future in done:
                        future.result()
                    self._sample()
                    self._update()
            finally:
                with self.lock:
                    self.stop.set()
                    self.lock.notify_all()

    def _fail(self, exc):
        try:
            self.state, self.message = "failed", "任务异常退出。已封存的片段在续采前将重新校验。"
            self._update()
        except (OSError, ValueError) as status_error:
            exc.add_note(f"could not update failed status: {_message(status_error)}")


def collect(recipe: Path, output: Path, name: str, game: Path, wine: Path, *,
            workers: int = 1, threads: int = 2, budget_bytes: int = MAX_BYTES,
            scratch: Path | None = None, include: Path | None = None, resume: bool = False,
            port: int | None = 8765, refresh: int = 60, max_new: int | None = None) -> dict:
    """Run a locked plan. The destination must be a dedicated private directory."""
    if (not _NAME.fullmatch(name) or type(workers) is not int or not 1 <= workers <= 8
            or type(threads) is not int or not 1 <= threads <= 16 or type(budget_bytes) is not int
            or not 1_000_000 <= budget_bytes <= MAX_BYTES
            or (max_new is not None and (type(max_new) is not int or max_new <= 0))):
        raise ValueError("invalid name, limit, concurrency or storage budget")
    destination = output.resolve()
    if (any(path.is_relative_to("/mnt/nas") for path in (output.absolute(), destination))
            and not os.path.ismount("/mnt/nas")):
        raise OSError("NAS is not mounted")
    if scratch is None:
        scratch = Path("/tmp/opencode")
        if not scratch.is_dir():
            scratch = Path(tempfile.gettempdir()) / f"isaacvision-{os.getuid()}"
            scratch.mkdir(mode=0o700, exist_ok=True)
    scratch = private(scratch).resolve(strict=True)
    run_path = (destination / name).resolve()
    game_path, recipe_path = game.resolve(), recipe.resolve()
    if destination.is_relative_to(game_path) or game_path.is_relative_to(run_path):
        raise ValueError("output must be separate from the game installation")
    if destination.is_relative_to(recipe_path) or recipe_path.is_relative_to(run_path):
        raise ValueError("output must be separate from the recipe")
    if any(scratch.is_relative_to(path) for path in (game_path, destination, recipe_path)):
        raise ValueError("scratch must be outside the output, recipe and game installation")
    plan_id, env, policy, rows = load_plan(recipe)
    diagnostics = _diagnostics(recipe, plan_id, env, rows)
    recipe_bytes = sum((recipe / filename).stat().st_size
                       for filename in (*LOCKS, "episodes.jsonl", "checksums.json"))
    temporary_limit = policy.get("staging_bytes", _MAX_TEMPORARY)
    if type(temporary_limit) is not int or not 0 < temporary_limit <= _MAX_TEMPORARY:
        raise ValueError("invalid staging budget")
    if environment(game, wine, mapped=policy.get("profile") == "mapped", include=include) != env:
        raise ValueError("game, runtime or capture fingerprints differ from the recipe")
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    output = private(output).resolve()
    run = output / name
    with ExitStack() as stack:
        root_fd = stack.enter_context(_exclusive(output))
        if not resume and _present(run):
            raise FileExistsError(run)
        available = retention.capture_limit(root_fd, name, len(rows))
        # The per-run budget always includes this recipe. An in-root recipe
        # was already counted in the root census; charge it only once there.
        if recipe_path.is_relative_to(output):
            available += recipe_bytes
        if available < recipe_bytes + RECORD_LIMIT + _MAX_STATUS:
            raise OSError(errno.ENOSPC, "insufficient retention space for run metadata")
        if not resume:
            config = {"format": RUN_FORMAT, "plan_id": plan_id, "started_at": time.time(),
                      "budget_bytes": budget_bytes}
            with tempfile.TemporaryDirectory(dir=output) as tmp:
                staged = Path(tmp) / "run"
                staged.mkdir(mode=0o700)
                for folder in ("segments", "errors", "staging", "previews"):
                    (staged / folder).mkdir(mode=0o700)
                atomic(staged / "run.json", canonical(config))
                publish_directory(staged, run)
                sync_dir(output)
        device = output.stat().st_dev
        stack.enter_context(_exclusive(_same_directory(run, device)))
        config = decode(read(run / "run.json"))
        if (not isinstance(config, dict) or config.get("format") not in RUN_FORMATS
                or config.get("plan_id") != plan_id or config.get("budget_bytes") != budget_bytes
                or type(config.get("started_at")) not in (int, float)
                or not 0 <= config["started_at"] <= 253402300799):
            raise ValueError("resume requires the same recipe and budget")
        for folder in ("segments", "errors", "staging", "previews"):
            _same_directory(run / folder, device)
        if _present(run / "seal.json"):
            raise ValueError("already sealed; use verify")
        if resume and _bytes(run, exclude=run / "staging") + recipe_bytes + RECORD_LIMIT > available:
            raise OSError(errno.ENOSPC, "insufficient retention space to resume")
        recovering = _present(run / RECORD_NAME)
        work_stack = stack.enter_context(ExitStack())
        work = work_stack.enter_context(workspace(scratch, run, plan_id))
        coordinator = _Coordinator(run, plan_id, env, config, rows, workers, work,
                                    game, wine, threads, max_new, recipe_bytes, temporary_limit,
                                    resume=resume, diagnostics=diagnostics, archive_limit=available)
        if config["format"] != RUN_FORMAT:
            # Only upgrade unsealed runs, after validating the old segments and
            # retry history. Both format tags occupy the same number of bytes.
            config["format"] = RUN_FORMAT
            atomic(run / "run.json", canonical(config), replace=True)
        if recovering:
            coordinator.temporary["history_complete"] = False
        if port is not None:
            server = stack.enter_context(create_server(run, port=port, refresh=refresh))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            stack.callback(thread.join, 5)
            stack.callback(server.shutdown)
            print(f"监控面板 http://127.0.0.1:{server.server_port}/", flush=True)
        return coordinator.collect(include, work_stack.close)
