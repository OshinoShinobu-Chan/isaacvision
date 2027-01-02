"""Run exactly one audited stage, with a local preview and independent resource guard."""

import multiprocessing
import signal
import threading
from contextlib import contextmanager
from time import monotonic_ns
from types import SimpleNamespace

from ..dashboard.progress import Progress
from ..dashboard.server import Dashboard
from ..runtime import resources
from ..runtime.artifacts import digest, new_directory, publish
from ..runtime.budget import Budget, timestamp
from ..runtime.registration import locked, seal
from .interruption import failure_interactions


def _execute(run):
    if run.stage == "check":
        from ..training.proof import check

        return check(run)
    if run.stage == "screen":
        from .screen import screen

        return screen(run)
    if run.stage == "evaluate":
        from .evaluate import evaluate

        return evaluate(run)
    if run.stage in ("train", "pause", "resume"):
        from .stream import train

        return train(run)
    raise ValueError("unregistered stage")


def _interrupt(signum, frame):
    raise InterruptedError(f"training command interrupted by signal {signum}")


@contextmanager
def _termination():
    original = signal.signal(signal.SIGTERM, _interrupt)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, original)


def _classify(error: BaseException) -> str:
    if isinstance(error, (KeyboardInterrupt, InterruptedError)):
        return "interrupted"
    if isinstance(error, TimeoutError):
        return "timeout"
    if isinstance(error, ArithmeticError):
        return "nonfinite"
    message = str(error).lower()
    for key in ("empty", "label", "memory", "disk", "nonfinite", "preview"):
        if key in message:
            return {"label": "bad_label", "memory": "resource", "disk": "resource"}.get(key, key)
    return "invalid"


class _Run(SimpleNamespace):
    def __init__(self, **inputs):
        super().__init__(**inputs)
        self.start = timestamp()
        self.settings = self.config.pretrain
        self.id = self.root.name
        self.directory = self.root / self.stage
        # The matched-pair collector owns creation of its own stage directory.
        if self.stage != "screen":
            new_directory(self.root, self.stage)
        self.budget = Budget(
            self.identity["epoch"], self.recipe, self.plan, self.stage, self.prior, self.directory
        )
        self.stopped = multiprocessing.get_context("spawn").Event()
        self.progress = Progress(self)
        self.event = self.progress.event
        self.board = Dashboard(self.settings, self.id)
        self.samples = []
        self._error: BaseException | None = None
        self._last_ok = None
        self._misses = 0

    def guard(self):
        if self._error is not None:
            raise self._error
        if self.stopped.is_set():
            raise InterruptedError("rollout or supervisor cancelled this stage")
        self.budget.check()

    def debit(self, step):
        self.guard()
        self.budget.debit(step)

    def _observe(self, *, initial=False, gpu=False):
        row = resources.snapshot(self.root, self.models, gpu=gpu)
        prior = self.samples[-1] if self.samples else row
        if not gpu:
            row["gpu_percent"] = prior["gpu_percent"]
        self.samples.append(row)
        resources.enforce(self.settings, self.samples[0], row, preflight=initial)
        values = resources.metrics(self.samples[0], prior, row)
        state = self.progress.snapshot(values)
        if self.board.update(state):
            self._last_ok = state["heartbeat_ns"]
        else:
            self._misses += 1
            if initial or state["heartbeat_ns"] - self._last_ok > self.settings.stale_seconds * 1e9:
                raise RuntimeError("dashboard preview service stopped accepting updates")
        return state

    def _watch(self, done):
        interval = min(0.5, self.settings.stale_seconds / 3)
        gpu_time = self.samples[0]["at_ns"]
        try:
            while not done.wait(interval):
                self.budget.check()
                gpu = monotonic_ns() - gpu_time >= 1_000_000_000
                self._observe(gpu=gpu)
                if gpu:
                    gpu_time = self.samples[-1]["at_ns"]
        except BaseException as exc:
            self._error = exc
            self.stopped.set()

    def _save_samples(self):
        paths = {}
        for offset in range(0, len(self.samples), 2000):
            path = self.directory / f"resources-{offset // 2000:02d}.json"
            paths[path.name] = publish(path, dict(samples=self.samples[offset : offset + 2000]))
        return paths

    def _failure(self, error):
        self.stopped.set()
        totals, account = self.budget.snapshot()
        failure = dict(
            run=self.id,
            stage=self.stage,
            type=type(error).__name__,
            reason=str(error)[:4096],
            totals=totals,
            account=account,
            interactions=failure_interactions(self, totals, account),
            passed=False,
            training_eligible=False,
        )
        self.progress.stage = "repair"
        failure_id = digest(failure)
        self.progress.alert(_classify(error), "scheduler", failure_id, severity="fatal")
        self.event("stop", failure_id)
        if not self.directory.exists():
            new_directory(self.root, self.stage)
        publish(self.directory / "failure.json", failure)
        if self.samples:
            self._save_samples()
            self.board.update(
                self.progress.snapshot(
                    resources.metrics(self.samples[0], self.samples[-1], self.samples[-1])
                )
            )

    def execute(self):
        with self.board:
            try:
                self._observe(initial=True, gpu=True)
                print(f"Dashboard: {self.board.url}", flush=True)
                done = threading.Event()
                watcher = threading.Thread(target=self._watch, args=(done,), daemon=True)
                watcher.start()
                try:
                    result = _execute(self)
                finally:
                    done.set()
                    watcher.join(self.settings.queue_timeout)
                    if watcher.is_alive():
                        raise TimeoutError("resource sampler failed to exit")
                self.guard()
                # Run the final resource check while a failure can still be
                # reported to the clients, before publishing a finished state.
                self._observe()
                self.progress.stage = "finished"
                state = self._observe(gpu=True)
                publish(self.directory / "progress.json", state)
            except BaseException as exc:
                try:
                    self._failure(self._error or exc)
                except Exception as secondary:
                    exc.add_note(f"could not complete the failure record: {secondary}")
                if self._error is not None and exc is not self._error:
                    raise self._error from exc
                raise
        costs = dict(
            samples=self._save_samples(),
            dashboard=self.board.stats(),
            missed_heartbeats=self._misses,
            memory_delta_bytes=self.samples[0]["available"]
            - min(r["available"] for r in self.samples),
            disk_bytes=max(r["disk_bytes"] for r in self.samples),
            shm_delta_bytes=max(r["shm_used"] for r in self.samples) - self.samples[0]["shm_used"],
        )
        return seal(self, result, costs)


def launch(config, recipe, root, stage):
    """Recheck the approved chain before acquiring a dashboard, GPU or worker."""
    with locked(config, recipe, root, stage) as inputs, _termination():
        run = _Run(**inputs)
        return run.execute()
