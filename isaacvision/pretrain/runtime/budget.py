"""One monotonic clock and single-use task identities shared by the finite commands."""

import os
import re
import threading
from dataclasses import asdict
from pathlib import Path
from time import monotonic_ns, time_ns
from typing import TypedDict

from ..data.windows import SCENES, UPDATES, roster
from ..scenario.recipe import Recipe
from ..scenario.schedule import Trial
from .artifacts import digest, publish

_STEPS = {
    "check": (1, 1, 2, 2),
    "screen": (),
    "pause": (1, 1, 2),
    "resume": tuple(range(3, UPDATES + 1)),
    "train": (1, *range(1, UPDATES + 1)),
    "evaluate": (),
}


class _StageAllocation(TypedDict):
    segments: int
    setup: int
    max_steps: int
    updates: list[int]
    trials: str


def allocation(recipe: Recipe, plan: dict[str, tuple[Trial, ...]]) -> dict:
    """Check the entire task and optimizer envelope before the first model is created."""
    # The two causality probes use positions 0 and 2 in both cohorts.
    if tuple(t.scenario for t in plan["debug"]) != SCENES:
        raise ValueError("unexpected debug group order")
    splits: dict[str, _StageAllocation] = {}
    stage_keys = {}
    for stage, steps in _STEPS.items():
        tasks = roster(plan, stage)
        if stage == "pause":
            first = tuple(tasks.values())
            anchors = ((first[0].case, first[0].layout), (first[2].case, first[2].layout))
            if anchors != (("key", "detour"), ("drop_card", "moving_start")):
                raise ValueError("registered real-window checks unavailable")
        stage_keys[stage] = tuple(tasks)
        splits[stage] = _StageAllocation(
            segments=len(tasks),
            setup=sum(len(t.setup) for t in tasks.values()),
            max_steps=len(tasks) * recipe.smoke.max_steps_per_segment,
            updates=list(steps),
            trials=digest({key: t.manifest() for key, t in tasks.items()}),
        )
    for branch in (("pause", "resume"), ("train",)):
        phases = ("check", "screen", *branch, "evaluate")
        names = [key for stage in phases for key in stage_keys[stage]]
        if (
            len(names) != len(set(names))
            or len(names) != recipe.smoke.max_segments
            or sum(splits[s]["max_steps"] for s in phases) > recipe.smoke.max_interaction_steps
            or sum(len(splits[s]["updates"]) for s in phases) > recipe.smoke.max_optimizer_updates
        ):
            raise ValueError("invalid smoke allocation")
    return dict(
        stages=splits,
        limits={k: v for k, v in asdict(recipe.smoke).items() if k.startswith("max_")},
        retries=0,
    )


def timestamp() -> dict[str, int]:
    """Use the boot's monotonic epoch and include time spent outside the stage processes."""
    return dict(monotonic_ns=monotonic_ns(), wall_ns=time_ns())


def elapsed(epoch: dict[str, int]) -> float:
    now = timestamp()
    intervals = tuple((now[k] - epoch[k]) / 1e9 for k in now)
    if min(intervals) < 0:
        raise ValueError("run clock moved backwards")
    return max(intervals)


def recount(plan, stage, record):
    """Rebuild all debits from individual tasks and actual optimizer calls."""
    expected = roster(plan, stage)
    rows = record["attempts"]
    if (
        rows.keys() != expected.keys()
        or digest(record["updates"]) != digest(_STEPS[stage])
        or record["pending"]
        or record.get("pending_results")
    ):
        raise ValueError("missing or repeated registered attempt or update")
    traces = set()
    steps = setup = 0
    for key, row in rows.items():
        if (
            row.keys() != {"steps", "setup", "trace"}
            or type(row["setup"]) is not int
            or row["setup"] != len(expected[key].setup)
            or type(row["steps"]) is not int
            or not 1 <= row["steps"] <= 96
            or type(row["trace"]) is not str
            or not re.fullmatch("[0-9a-f]{64}", row["trace"])
        ):
            raise ValueError("invalid attempt accounting")
        traces.add(row["trace"])
        steps += row["steps"]
        setup += row["setup"]
    if len(traces) != len(rows):
        raise ValueError("repeated registered attempt")
    return dict(segments=len(rows), steps=steps, setup=setup, updates=len(record["updates"]))


class Budget:
    """Account once for each task start and optimizer invocation in a command.

    Notes:
        A dispatch is charged before the first task input, with capacity for
        all 96 steps until settlement. A failed command retains every pending
        charge and cannot serve as a prerequisite for another command.

    Attributes:
        deadline (float): Absolute monotonic cutoff in seconds for process workers.
        stage (str): One of check, screen, pause, resume, train or evaluate.
        pending (dict): Unfinished starts and their dispatch times in nanoseconds.
        attempts (dict): Completed debits by registered actor and task.
        updates (list): Optimizer step numbers, including references and replays.
    """

    def __init__(
        self,
        epoch: dict[str, int],
        recipe: Recipe,
        plan: dict[str, tuple[Trial, ...]],
        stage: str,
        previous: dict[str, int],
        directory: Path,
    ) -> None:
        self.stage = stage
        self._epoch = epoch
        self._tasks = roster(plan, stage)
        self._prior = previous
        self._limits = recipe.smoke
        self._directory = directory
        self._screen = plan["screen"] if stage == "screen" else ()
        self._pending_results: dict[str, str | None] = {}
        self._lock = threading.RLock()
        self.pending, self.attempts, self.updates = {}, {}, []
        self.deadline = monotonic_ns() / 1e9 + self.check()
        if (
            previous["segments"] + len(self._tasks) > self._limits.max_segments
            or previous["steps"] + len(self._tasks) * self._limits.max_steps_per_segment
            > self._limits.max_interaction_steps
            or previous["updates"] + len(_STEPS[stage]) > self._limits.max_optimizer_updates
        ):
            raise ValueError("insufficient remaining budget for the registered stage")

    def check(self) -> float:
        """Return the remaining wall time, or stop at the command deadline."""
        remaining = self._limits.max_wall_seconds - elapsed(self._epoch)
        if remaining <= 0:
            raise TimeoutError("whole-run wall clock exhausted")
        return remaining

    def begin(self, key: str) -> int:
        with self._lock:
            self.check()
            if key not in self._tasks or key in self.attempts or key in self.pending:
                raise ValueError("unregistered or duplicate task dispatch")
            self.pending[key] = monotonic_ns()
            return self.pending[key]

    def reported(self, key: str) -> None:
        """An IPC reply has arrived. Recovery must not accept its file without the binding."""
        with self._lock:
            self._pending_results[key] = None

    def finish(self, key: str, steps: int, trace: str) -> None:
        """Settle the confirmed interactions once, independently of the later score."""
        with self._lock:
            if key not in self.pending:
                raise ValueError("unstarted task or repeated settlement")
            stem = key
            if self.stage == "screen":
                stem = f"{self._screen.index(self._tasks[key]):02d}-{key[-1]}"
            # A worker normally sends a result or writes a fault journal. If both
            # exist, keep the verified digest for reconciliation after shutdown.
            if os.path.lexists(self._directory / f"{stem}.fault.json"):
                self._pending_results[key] = trace
                raise ValueError("worker returned a result alongside a fault journal")
            self.attempts[key] = dict(steps=steps, setup=len(self._tasks[key].setup), trace=trace)
            self._pending_results.pop(key, None)
            del self.pending[key]

    def debit(self, step: int) -> None:
        with self._lock:
            self.check()
            i = len(self.updates)
            if _STEPS[self.stage][i : i + 1] != (step,):
                raise ValueError("unregistered or duplicate optimizer call")
            publish(
                self._directory / f"debit-{i + 1:02d}.json",
                dict(stage=self.stage, index=i, step=step, at_ns=monotonic_ns()),
            )
            self.updates.append(step)

    def record(self):
        with self._lock:
            record = dict(
                pending=self.pending.copy(), attempts=self.attempts.copy(), updates=self.updates[:]
            )
            if self._pending_results:
                record["pending_results"] = self._pending_results.copy()
            return record

    def totals(self):
        with self._lock:
            return dict(
                seconds=elapsed(self._epoch),
                segments=self._prior["segments"] + len(self.pending) + len(self.attempts),
                steps=self._prior["steps"] + sum(row["steps"] for row in self.attempts.values()),
                setup=self._prior["setup"] + sum(row["setup"] for row in self.attempts.values()),
                updates=self._prior["updates"] + len(self.updates),
            )

    def activity(self):
        """Read pending starts and totals at one consistent dispatch boundary."""
        with self._lock:
            return len(self.pending), self.totals()

    def snapshot(self):
        """Read cumulative settlements and the stage account at one boundary."""
        with self._lock:
            return self.totals(), self.record()
