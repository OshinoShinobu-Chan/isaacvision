"""Synchronized live RGB sampling in isolated Linux worker processes."""

from __future__ import annotations

import ctypes
import errno
import math
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
from random import Random
import shutil
import signal
from tempfile import TemporaryDirectory
from time import monotonic, monotonic_ns
from uuid import uuid4
from zlib import crc32

from .protocol import game_seed


_SEED_RANGE = 2**32 - 1
_OWNER = "ISAACVISION_ROUND_OWNER"
_PROGRESS_SECONDS = 5
_STALLED_SECONDS = 60


class _Stopped(BaseException):
    pass


class _Failed(RuntimeError):
    def __init__(self, reason, memory_failure=False):
        super().__init__(reason)
        self.memory_failure = memory_failure


def _stop_worker(*_):
    # A second termination signal must not interrupt context-manager cleanup.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise _Stopped


def _owned_processes(owners):
    markers = {f"{_OWNER}={owner}".encode() for owner in owners}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():
            continue
        pid = int(entry.name)
        try:
            handle = os.pidfd_open(pid)
        except (ProcessLookupError, PermissionError):
            continue
        try:
            # Match via a pidfd so PID reuse cannot redirect a cleanup signal.
            if not markers.isdisjoint((entry / "environ").read_bytes().split(b"\0")):
                yield pid, handle
        except (ProcessLookupError, FileNotFoundError, PermissionError):
            pass
        finally:
            os.close(handle)


def _children():
    own_pid = os.getpid()
    for number in Path(f"/proc/self/task/{own_pid}/children").read_text().split():
        pid = int(number)
        try:
            handle = os.pidfd_open(pid)
        except ProcessLookupError:
            continue
        try:
            yield pid, handle
        finally:
            os.close(handle)


def _kill_descendants(find, timeout=4):
    # Wine and Xvfb can start new sessions. A killpg on the worker misses them.
    deadline = monotonic() + timeout
    while True:
        found = False
        for pid, handle in find():
            found = True
            try:
                signal.pidfd_send_signal(handle, signal.SIGKILL)
            except ProcessLookupError:
                pass
            wait([handle], max(0, deadline - monotonic()))
            try:
                os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                pass
        if not found:
            return
        if monotonic() >= deadline:
            raise RuntimeError("owned Wine/display processes did not exit")


def _sample(env, allowed, seed, steps, stats, rng, measured, conn):
    needs_reset = True
    expected_seed = game_seed(seed)
    next_progress = monotonic() + _PROGRESS_SECONDS
    for _ in range(steps):
        if needs_reset:
            started = monotonic_ns()
            try:
                rgb, reset = env.reset(seed=seed)
                if reset["instance"] != env.instance:
                    raise ValueError("foreign reset")
                actual_seed = reset.get("seed", expected_seed)
                if actual_seed != expected_seed:
                    raise ValueError("reset returned a different seed")
                if measured and "seed_text" not in stats:
                    stats["seed_text"] = actual_seed
                    stats["first_rgb_crc32"] = f"{crc32(rgb):08x}"
            finally:
                stats["reset_ns"] += monotonic_ns() - started
        stats["attempts"] += 1
        started = monotonic_ns()
        try:
            action = rng.choice(allowed)
            # IsaacEnv.step synchronously reads and verifies the rendered RGB.
            _, _, ended, truncated, info = env.step(action)
            if info["instance"] != env.instance:
                raise ValueError("foreign step")
            paired, valid = info["paired"], info["valid"]
            if type(paired) is not bool or type(valid) is not bool or (valid and not paired):
                raise ValueError("inconsistent paired/valid status")
            if truncated and valid:
                raise ValueError("truncated step reported as valid")
        except Exception:
            stats["failures"] += 1
            raise
        finally:
            stats["step_ns"] += monotonic_ns() - started
        stats["paired"] += int(paired)
        stats["valid"] += int(valid)
        if not valid:
            reason = str(info.get("reason") or "invalid sample")[:512]
            stats["failures"] += 1
            counts = stats["failure_reasons"]
            counts[reason] = counts.get(reason, 0) + 1
            if truncated or paired:
                raise ValueError(reason)
            if measured and stats["attempts"] - stats["paired"] > steps // 100:
                raise ValueError(f"cannot meet 99% pairing rate: {reason}")
        needs_reset = ended
        now = monotonic()
        if now >= next_progress:
            conn.send(("progress", stats))
            next_progress = now + _PROGRESS_SECONDS


def _counters(instance, seed):
    return dict(instance=instance, pid=os.getpid(), seed=seed, attempts=0, paired=0, valid=0,
                failures=0, reset_ns=0, step_ns=0, wait_ns=0, failure_reasons={})


def _worker(conn, parent_pid, owner, scratch, opener, wine, allowed, seed, startup_timeout):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, _stop_worker)
    # Adopt daemonized Wine descendants; unwind if the coordinator disappears.
    prctl = ctypes.CDLL(None, use_errno=True).prctl
    os.environ[_OWNER] = owner
    # RGB capture does not use BLAS; importing NumPy must not start dozens of
    # unused threads per game in large cohorts.
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    phase, stats = "startup", None
    try:
        for option, value in ((36, 1), (1, signal.SIGTERM)):  # SUBREAPER, PDEATHSIG
            if prctl(option, value, 0, 0, 0) != 0:
                code = ctypes.get_errno()
                raise OSError(code, os.strerror(code))
        if os.getppid() != parent_pid:
            return
        if opener is None:
            from .launch import open_game

            opener = open_game
        with opener(wine=wine, control="mod", verified=allowed, probe=False, recorder=None,
                    startup_timeout=startup_timeout, timeout=30, scratch=scratch) as env:
            isolation = getattr(env, "isolation", None)
            conn.send(("startup", (env.instance, isolation)))
            while True:
                try:
                    phase, steps, release = conn.recv()
                except EOFError:
                    break
                if phase == "stop":
                    break
                stats = _counters(env.instance, seed)
                stats["wait_ns"] = monotonic_ns() - release if release else 0
                measured = phase == "sample"
                if isolation is not None:
                    stats["isolation"] = isolation
                rng = Random(seed if measured else seed + _SEED_RANGE)
                _sample(env, allowed, seed, steps, stats, rng, measured, conn)
                conn.send((phase, (monotonic_ns(), stats)))
                stats = None
    except _Stopped:
        pass
    except Exception as exc:
        memory_failure = isinstance(exc, MemoryError) or (
            isinstance(exc, OSError) and exc.errno == errno.ENOMEM
        )
        detail = " ".join((f"{type(exc).__name__}: {exc}", *getattr(exc, "__notes__", ())))[:2048]
        if stats is not None and not stats["failure_reasons"]:
            stats["failure_reasons"][detail] = 1
        try:
            conn.send(("error", (phase, detail, memory_failure, stats)))
        except (BrokenPipeError, EOFError):
            pass
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        conn.close()
        _kill_descendants(_children)


def _controller_paths():
    """Resolve cgroup v1 paths even when only this container's subtree is mounted."""
    paths = {}
    try:
        groups = {}
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            _, controllers, group = line.split(":", 2)
            groups.update((name, Path(group)) for name in controllers.split(","))
        for line in Path("/proc/self/mountinfo").read_text().splitlines():
            fields, fs = line.split(" - ", 1)
            if not fs.startswith("cgroup "):
                continue
            root, mount = map(Path, fields.split()[3:5])
            for name in fs.split()[2].split(","):
                group = groups.get(name)
                if group is not None and group.is_relative_to(root):
                    paths[name] = mount / group.relative_to(root)
    except (OSError, ValueError):
        pass
    return paths


def _number(path, name):
    try:
        return int((path / name).read_text()) if path is not None else None
    except (OSError, ValueError):
        return None


def _fields(path, name):
    try:
        return {key: int(value) for key, value in
                (line.split() for line in (path / name).read_text().splitlines())} if path else {}
    except (OSError, ValueError):
        return {}


def _delta(current, initial):
    return max(0, current - initial) if current is not None and initial is not None else None


class _Resources:
    def __init__(self, paths):
        self.memory = paths.get("memory")
        self.cpu = paths.get("cpu")
        self.cpuacct = paths.get("cpuacct")
        self.memory_limit = _number(self.memory, "memory.limit_in_bytes")
        if self.memory_limit is not None and self.memory_limit >= 2**60:
            self.memory_limit = None
        quota = _number(self.cpu, "cpu.cfs_quota_us")
        period = _number(self.cpu, "cpu.cfs_period_us")
        self.cpu_quota = quota / period if quota and quota > 0 and period and period > 0 else None
        self.failcnt = _number(self.memory, "memory.failcnt")
        self.cpu_stat = _fields(self.cpu, "cpu.stat")
        self.peak_memory = _number(self.memory, "memory.usage_in_bytes")
        self.peak_cores = None
        self.start = self.last = monotonic_ns(), _number(self.cpuacct, "cpuacct.usage")

    def poll(self):
        now = monotonic_ns()
        memory = _number(self.memory, "memory.usage_in_bytes")
        if memory is not None:
            self.peak_memory = max(memory, self.peak_memory or 0)
        if now - self.last[0] >= 100_000_000:
            usage = _number(self.cpuacct, "cpuacct.usage")
            delta = _delta(usage, self.last[1])
            if delta is not None:
                self.peak_cores = max(self.peak_cores or 0, delta / (now - self.last[0]))
            self.last = now, usage

    def report(self):
        self.poll()
        stat = _fields(self.cpu, "cpu.stat")
        return dict(
            scope="shared cgroup v1",
            memory_peak_bytes=self.peak_memory, memory_limit_bytes=self.memory_limit,
            memory_charge_failures=_delta(_number(self.memory, "memory.failcnt"), self.failcnt),
            cpu_peak_cores=self.peak_cores, cpu_quota_cores=self.cpu_quota,
            cpu_usage_ns=_delta(_number(self.cpuacct, "cpuacct.usage"), self.start[1]),
            cpu_periods=_delta(stat.get("nr_periods"), self.cpu_stat.get("nr_periods")),
            cpu_throttled_periods=_delta(stat.get("nr_throttled"), self.cpu_stat.get("nr_throttled")),
            cpu_throttled_ns=_delta(stat.get("throttled_time"), self.cpu_stat.get("throttled_time")),
        )


class RoundRunner:
    """Run identical scripted workloads against synchronized, isolated game instances.

    Notes:
        Linux only; use from one thread inside a context manager. Changes in
        tier size retain the common prefix of live spawned workers.
        Startup and per-round warmup are excluded from wall time. The optional
        opener must be a spawn-picklable context manager factory matching open_game.
        ``wait_ns`` covers dispatch/finish waiting at the shared round boundaries;
        ``step_ns`` includes synchronous RGB and game replies. Sample resources
        are measured after warmup; growth resources are reported separately.

    Attributes:
        wine (str): Wine executable name or path.
        allowed (tuple[int, ...]): Nonempty set of distinct verified action masks.
        seed (int): First worker's J835 seed, in [1, 2**32 - 1].
        steps (int): Positive scripted attempts per worker and round.
        warmup (int): Nonnegative scripted attempts before each round.
        startup_timeout (float): Wine startup timeout in seconds, in (0, 600].
        round_timeout (float | None): Positive override in seconds for each warmup
        and measurement; None scales the deadline with the number of attempts.
        shutdown_timeout (float): Positive unwinding grace after terminating a worker.
    """

    def __init__(self, wine: str, allowed: tuple[int, ...], seed: int, steps: int, warmup: int = 4,
                 *, startup_timeout: float = 450, round_timeout: float | None = None,
                 shutdown_timeout: float = 28, opener=None):
        from .actions import validate_mask

        if not isinstance(wine, str) or not wine:
            raise ValueError("wine must name an executable")
        if not isinstance(allowed, tuple) or not allowed:
            raise ValueError("allowed must be a nonempty tuple of verified masks")
        masks = tuple(map(validate_mask, allowed))
        if len(set(masks)) != len(masks):
            raise ValueError("allowed contains duplicate masks")
        for name, value, low, high in (("seed", seed, 1, _SEED_RANGE), ("steps", steps, 1, None),
                                       ("warmup", warmup, 0, None)):
            if type(value) is not int or value < low or (high is not None and value > high):
                raise ValueError(f"invalid {name}")
        for value in (startup_timeout, shutdown_timeout, 1 if round_timeout is None else round_timeout):
            if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
                raise ValueError("deadlines must be finite and positive")
        if startup_timeout > 600:
            raise ValueError("startup_timeout cannot exceed the launcher limit of 600 seconds")
        if opener is not None and not callable(opener):
            raise ValueError("opener must be callable")
        self.wine, self.allowed, self.seed = wine, masks, seed
        self.steps, self.warmup = steps, warmup
        self.startup_timeout, self.round_timeout = startup_timeout, round_timeout
        self.shutdown_timeout, self._opener = shutdown_timeout, opener
        self._ctx = mp.get_context("spawn")
        self._active = False
        self._workers = []
        self._identities = {}
        self._root = None
        self._paths = {}

    def __enter__(self):
        if self._active or self._workers:
            raise RuntimeError("runner is already active or could not close")
        self._paths = _controller_paths()
        self._active = True
        return self

    def __exit__(self, *_):
        self._active = False
        self._close_workers()

    def _start(self, n, resources):
        if self._root is None:
            self._root = TemporaryDirectory(prefix="iv-round-", dir="/tmp/opencode")
        for index in range(len(self._workers), n):
            owner = uuid4().hex
            scratch = Path(self._root.name) / str(index)
            scratch.mkdir()
            parent, child = self._ctx.Pipe()
            seed = (self.seed - 1 + index) % _SEED_RANGE + 1
            proc = self._ctx.Process(
                target=_worker, args=(child, os.getpid(), owner, scratch, self._opener,
                                      self.wine, self.allowed, seed, self.startup_timeout),
                name=f"iv-sampler-{index}",
            )
            try:
                proc.start()
            except BaseException:
                parent.close()
                proc.close()
                raise
            finally:
                child.close()
            self._workers.append((proc, parent, owner))
            resources.poll()

    def _join_until(self, workers, timeout):
        alive = [proc.sentinel for proc, _, _ in workers if proc.exitcode is None]
        deadline = monotonic() + timeout
        while alive and (remaining := deadline - monotonic()) > 0:
            done = wait(alive, remaining)
            alive = [sentinel for sentinel in alive if sentinel not in done]

    def _close_workers(self, keep=0):
        closing = self._workers[keep:]
        for _, conn, _ in closing:
            try:
                conn.send(("stop", 0, 0))
            except (BrokenPipeError, EOFError, OSError):
                pass
            finally:
                conn.close()
        self._join_until(closing, 0.5)
        for proc, _, _ in closing:
            if proc.exitcode is None:
                proc.terminate()
        self._join_until(closing, self.shutdown_timeout)
        for proc, _, _ in closing:
            if proc.exitcode is None:
                proc.kill()
        self._join_until(closing, 2)
        if any(proc.exitcode is None for proc, _, _ in closing):
            raise RuntimeError("sampling workers could not be killed")
        # A crash or SIGKILL can prevent the worker's own descendant cleanup.
        escaped = {owner for proc, _, owner in closing if proc.exitcode != 0}
        if escaped:
            _kill_descendants(lambda: _owned_processes(escaped))
        for proc, _, _ in closing:
            proc.close()
        del self._workers[keep:]
        for index in range(keep, keep + len(closing)):
            self._identities.pop(index, None)
            if keep:
                shutil.rmtree(Path(self._root.name) / str(index))
        if not keep and self._root is not None:
            self._root.cleanup()
            self._root = None

    def _collect(self, phase, deadline, resources, replies, partials, start=0):
        pending = {conn: (index, proc) for index, (proc, conn, _) in enumerate(self._workers)
                   if index >= start}
        activity = {index: monotonic() for index, _ in pending.values()}
        while pending:
            now = monotonic()
            remaining = deadline - now
            if remaining <= 0:
                indices = ", ".join(str(index) for index, _ in pending.values())
                raise _Failed(f"{phase}: timed out waiting for workers {indices}")
            sentinels = [proc.sentinel for _, proc in pending.values()]
            readable = wait([*pending, *sentinels], min(remaining, 0.25))
            for conn, (index, proc) in tuple(pending.items()):
                if conn not in readable and proc.sentinel not in readable:
                    if phase != "startup" and now - activity[index] >= _STALLED_SECONDS:
                        raise _Failed(f"worker {index} {phase}: no progress for {_STALLED_SECONDS} seconds")
                    continue
                try:
                    reply, payload = conn.recv() if conn in readable or conn.poll() else (None, None)
                except EOFError:
                    reply = payload = None
                if reply == "error":
                    failed_phase, detail, memory_failure, stats = payload
                    if stats is not None:
                        partials[index] = stats
                    raise _Failed(f"worker {index} {failed_phase}: {detail}", memory_failure)
                if reply == "progress" and phase != "startup":
                    activity[index] = monotonic()
                    partials[index] = payload
                    continue
                if reply != phase:
                    raise _Failed(f"worker {index} {phase}: exited or lost IPC (exitcode {proc.exitcode})")
                replies[index] = payload
                del pending[conn]
            if resources is not None:
                resources.poll()

    def _phase(self, name, steps, release, resources, replies, partials):
        for index, (_, conn, _) in enumerate(self._workers):
            try:
                conn.send((name, steps, release))
            except (BrokenPipeError, EOFError, OSError) as exc:
                raise _Failed(f"worker {index} {name}: dispatch failed: {exc}") from exc
        allowance = self.round_timeout or (30 + 35 * (steps + 1))
        self._collect(name, monotonic() + allowance, resources, replies, partials)

    def _check_isolation(self):
        seen = {field: set() for field in ("instance", "display", "port", "prefix")}
        for index, (instance, isolation) in self._identities.items():
            fields = {"instance": instance}
            if isolation is not None:
                if not isinstance(isolation, dict):
                    raise _Failed(f"worker {index}: invalid isolation metadata")
                fields.update((name, isolation.get(name)) for name in ("display", "port", "prefix"))
            for name, value in fields.items():
                valid = (type(value) is int and 0 < value <= 65535 if name == "port"
                         else isinstance(value, str) and bool(value))
                if not valid or value in seen[name]:
                    raise _Failed(f"worker {index}: invalid or duplicate {name}")
                seen[name].add(value)

    def __call__(self, n: int) -> dict:
        """Return one JSON-serializable measurement envelope for ``benchmark.sweep``."""
        if not self._active:
            raise RuntimeError("use RoundRunner within its context manager")
        if type(n) is not int or not 1 <= n <= _SEED_RANGE:
            raise ValueError("n must be a positive integer with a distinct seed per worker")
        if len(self._workers) > n:
            self._close_workers(keep=n)
        resources = startup = startup_metrics = None
        release = end = None
        issue = None
        memory_failure = False
        replies, partials, warmup_partials = {}, {}, {}
        try:
            previous = len(self._workers)
            if previous < n:
                startup = _Resources(self._paths)
                deadline = monotonic() + self.startup_timeout + 120
                self._start(n, startup)
                self._collect("startup", deadline, startup, self._identities, partials, start=previous)
                startup_metrics = startup.report()
                startup = None
                self._check_isolation()
            self._phase("warmup", self.warmup, None, None, {}, warmup_partials)
            resources = _Resources(self._paths)
            release = monotonic_ns()
            self._phase("sample", self.steps, release, resources, replies, partials)
            end = monotonic_ns()
        except (OSError, _Failed) as exc:
            end = monotonic_ns()
            issue = str(exc) or type(exc).__name__
            memory_failure = isinstance(exc, _Failed) and exc.memory_failure
        except BaseException:
            self._close_workers()
            raise
        metrics = resources.report() if resources is not None else {}
        failure_metrics = metrics
        if startup is not None:
            startup_metrics = startup.report()
            failure_metrics = startup_metrics
        for index, (finished, stats) in replies.items():
            stats["wait_ns"] += max(0, end - finished)
            partials[index] = stats
        workers = [partials[index] for index in sorted(partials)]
        if issue is None:
            for worker in workers:
                if worker["paired"] * 100 < self.steps * 99 or not worker["valid"]:
                    issue = f"worker {worker['instance']}: insufficient valid or uniquely paired samples"
                    break
        # Shared cgroup counters alone do not attribute pressure to this run;
        # require an explicit allocation failure from a benchmark worker too.
        resource_limit = bool(memory_failure and failure_metrics.get("memory_limit_bytes") and
                              failure_metrics.get("memory_charge_failures"))
        if issue:
            self._close_workers()
        return dict(wall_ns=end - release if release is not None else 0, workers=workers,
                    issue=None if resource_limit else issue, resource_limit=resource_limit,
                    limit_reason=issue if resource_limit else None, resources=metrics,
                    startup_resources=startup_metrics,
                    warmup_partials=list(warmup_partials.values()) if release is None else [])
