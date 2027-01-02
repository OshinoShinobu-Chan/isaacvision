"""Project live accounting into the dashboard's public fields only."""

from collections import Counter
from collections.abc import Mapping
from threading import RLock
from time import monotonic_ns
from typing import Literal, get_args

from ..data.windows import Accounting, accounting
from ..runtime.budget import elapsed
from ..scenario.schedule import Trial
from . import quality

_PHASE = {
    "check": "warmup",
    "screen": "screen",
    "pause": "warmup",
    "resume": "restore",
    "train": "warmup",
    "evaluate": "policy",
}
_Lane = Literal["scheduler", "teacher", "review", "pool", "training", "policy"]
_POINTS = ("step", "loss", "lr", "grad", "change", "targets", "accuracy", "press_f1", "release_f1")


class Progress:
    """Maintain one bounded, thread-safe projection of a finite run.

    Notes:
        Worker and training updates may interleave. Only committed real batches
        contribute to curves and throughput. The new stage's rate excludes
        carried work; the curves and quality totals retain earlier commits.

    Attributes:
        stage (str): Current public phase, initially derived from the command.
        pool (FramePool | None): Optional live source of aggregate slot counts.
    """

    def __init__(self, run) -> None:
        self._run = run
        self._lock = RLock()
        self.stage = _PHASE[run.stage]
        self.pool = None
        self._active = dict.fromkeys(get_args(_Lane), 0)
        self._counts = Counter()
        self._resources = {}
        self._events, self._alerts = [], []
        earlier = next(
            (run.history[k] for k in ("resume", "train", "pause") if k in run.history), {}
        )
        self._curves = list(earlier.get("curves", ()))
        self._cursor = accounting(run.plan, earlier.get("commits", []))
        self._targets = quality.targets(run.plan, run.recipe)
        self._summaries = (
            quality.restore(self._targets, earlier["reviewed"], self._cursor) if earlier else []
        )
        self._quality = quality.rows(self._targets, self._summaries, self._cursor)
        self._prior = self._cursor["unique"]
        self._preview = []
        self._stats = dict(wait_seconds=0.0, backpressure_seconds=0.0)
        self._cost = Counter()

    def activity(self, lane: _Lane, delta: int, *, count: int = 0) -> None:
        with self._lock:
            active = self._active[lane] + delta
            if active < 0:
                raise ValueError("invalid activity transition")
            self._active[lane] = active
            self._counts[lane] += count

    def wait(self, seconds: float) -> None:
        with self._lock:
            self._stats["wait_seconds"] += seconds

    def backpressure(self, seconds: float) -> None:
        with self._lock:
            self._stats["backpressure_seconds"] += seconds

    def diagnostic(self, **metrics: float) -> None:
        with self._lock:
            self._stats.update(metrics)

    def event(self, kind: str, evidence: str) -> None:
        with self._lock:
            seconds = self._run.budget.totals()["seconds"]
            self._events.append(
                dict(seconds=seconds, kind=kind, step=self._cursor["step"], evidence=evidence)
            )
            self._events = self._events[-32:]
            if kind == "screen":
                self._counts.update(dict(scheduler=2, teacher=2, review=2))

    def alert(
        self,
        code: str,
        source: str,
        evidence: str,
        *,
        severity: str = "warning",
        index: int | None = None,
    ) -> None:
        with self._lock:
            seconds = self._run.budget.totals()["seconds"]
            labels = dict(
                code=code, source=source, index=index, evidence=evidence, severity=severity
            )
            for item in self._alerts:
                if all(item[key] == value for key, value in labels.items()):
                    item.update(last=seconds, count=item["count"] + 1)
                    return
            self._alerts.append(dict(labels, first=seconds, last=seconds, count=1))
            self._alerts.sort(key=lambda item: (item["severity"] == "fatal", item["last"]))
            self._alerts = self._alerts[-24:]

    def approved(self, trial: Trial, trace: dict, scope: str, ledger: dict) -> None:
        teaching = scope in ("train", "debug")
        released = None if teaching else ledger["counts"]["released"]
        data = quality.summary(trial, trace, scope, released)
        with self._lock:
            self._summaries.append(data)
            self._quality = quality.rows(self._targets, self._summaries, self._cursor)
            if scope == "preview":
                self._preview.extend(ledger["counts"]["latency_ns"])
                self._stats["preview_ms"] = sum(self._preview) / len(self._preview) * 1e-6
            self._counts["review"] += 1
            if teaching:
                self._counts["pool"] += 1
            self.event(
                {"train": "approved", "debug": "approved", "preview": "preview"}.get(
                    scope, "policy"
                ),
                ledger["trace"],
            )

    def commit(self, report: dict, cursor: Accounting, evidence: str) -> None:
        """Reflect the update just published by the ledger."""
        with self._lock:
            self._cursor = cursor
            self._quality = quality.rows(self._targets, self._summaries, self._cursor)
            self._cost.update(report["costs"]["seconds"])
            self._counts["training"] += 1
            self._curves.append(
                dict(
                    {key: report[key] for key in _POINTS},
                    seconds=self._run.budget.totals()["seconds"],
                    **{
                        k: self._resources.get(k)
                        for k in ("cpu_percent", "gpu_percent", "memory_gib", "disk_gib")
                    },
                )
            )
            self.event("update", evidence)

    def history(self) -> dict:
        with self._lock:
            return dict(curves=self._curves.copy(), reviewed=self._summaries.copy())

    def _pipeline(self, totals, span, pending):
        screen = self.stage == "screen"
        result = []
        for lane, active in self._active.items():
            count = self._counts[lane]
            if lane == "scheduler":
                active = pending
                count = totals["segments"] - self._run.prior["segments"] - pending
            if lane == "teacher" and screen:
                active = pending
            status = "idle"
            if self.stage == "finished":
                status = "finished"
            elif self.stage in ("repair", "recheck", "decision"):
                status = "stopped"
            elif active:
                status = "running"
            elif self.stage in ("warmup", "restore"):
                status = "warmup"
            elif count:
                status = "waiting"
            result.append(
                dict(name=lane, status=status, count=count, rate=count / span, queue=active)
            )
        return result

    def snapshot(self, resources: Mapping[str, object]) -> dict:
        run = self._run
        limits = run.recipe.smoke
        with self._lock:
            self._resources = dict(resources)
            pending, charge = run.budget.activity()
            charge.pop("setup")
            span = max(elapsed(run.start), 1e-9)
            pipeline = self._pipeline(charge, span, pending)
            state = dict(
                recipe=run.recipe.digest[:12],
                stage=self.stage,
                heartbeat_ns=monotonic_ns(),
                max_segments=limits.max_segments,
                max_steps=limits.max_interaction_steps,
                max_updates=limits.max_optimizer_updates,
                max_seconds=limits.max_wall_seconds,
                model_step=self._cursor["step"],
                alerts=[a.copy() for a in self._alerts],
                events=self._events.copy(),
                curves=self._curves.copy(),
                pipeline=pipeline,
                queue=pipeline[0]["queue"],
                quality=[row.copy() for row in self._quality],
                **resources,
                **self._stats,
                **charge,
            )
            if self.pool is not None:
                stats = self.pool.stats()
                state.update(
                    pool_capacity=stats["capacity"],
                    pool_used=stats["capacity"] - stats["free"],
                    leases=stats["readers"],
                )
            if self._counts["training"]:
                state.update(
                    throughput=(self._cursor["unique"] - self._prior) / span,
                    update_rate=self._counts["training"] / span,
                    copy_ms=(self._cost["gather"] + self._cost["combine"]) * 1000,
                    transfer_ms=self._cost["h2d"] * 1000,
                    sync_ms=self._cost["sync"] * 1000,
                )
            return state
