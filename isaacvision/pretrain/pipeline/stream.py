"""Train once from six fixed cohorts, with a restart after the first two updates."""

from functools import partial

from ..data.pool import FramePool
from ..data.windows import WindowCache, cohort_windows, rounds
from ..runtime.artifacts import canonical, digest, publish, verify_file
from . import ledger
from .production import Cohort, produce
from .screen import authorized
from .workers import team


def _learner(run):
    from ..training.live import Learner

    return Learner(run)


def _measurements(run, commits, previews, timeline):
    from ..runtime.measurements import summarize

    return summarize(run, commits, previews, timeline)


def _resume(run, saved, table, registration):
    """Recompute the pause cursor from sealed files before opening devices and processes."""
    commits = saved["commits"]
    if (
        len(commits) != 2
        or type(saved["actor"]["step"]) is not int
        or saved["actor"]["step"] != 2
        or saved["actor"]["parameters"] != saved["checkpoint"]["weights"]
        or saved["registration"] != digest(registration)
        or not saved["checks"]
    ):
        raise ValueError("missing complete two-update pause boundary")
    snapshot = ledger.boundary(run, commits, table)
    if digest(snapshot) != saved["boundary"] or canonical(snapshot["cursor"]) != canonical(
        saved["cursor"]
    ):
        raise ValueError("changed quotas, sampler or previously checked openings on resume")
    verify_file(
        run.root / "pause" / "restart-02.json",
        expected=digest(
            dict(
                registration=saved["registration"],
                checkpoint=saved["checkpoint"],
                snapshot=snapshot,
            )
        ),
    )
    return snapshot


class _Stream:
    def __init__(self, run):
        self.run = run
        self.table = authorized(run)
        self.registration = ledger.binding(run, self.table)
        self.groups = rounds(run.plan)
        self._windows: WindowCache = {}
        self.timeline, self.previews, self.exports = [], [], []
        self.commits, self.references = [], {}
        self.restored, self.debug = None, None
        prior = run.history["pause"] if run.stage == "resume" else None
        if prior is not None:
            self.snapshot = _resume(run, prior, self.table, self.registration)
            self.commits = list(prior["commits"])
            # Later members must match even the parents first seen in the
            # previous process. Keep the saved dictionary immutable.
            self.references = dict(self.snapshot["references"])
            self.actor = prior["actor"]
        run.guard()
        self.learner = _learner(run)
        if prior is not None:
            self.restored = self.learner.restore(
                self.registration, self.snapshot, prior["checkpoint"]
            )
            checksum = publish(run.directory / "restored.json", self.restored)
            run.event("restore", checksum)
            run.progress.alert("recovered", "training", checksum, severity="info")
        self.run.progress.stage = "stream"

    def _collect(self, pool, teachers, trials, *, preview=None, train=None) -> Cohort:
        result, proof, times = produce(
            self.run,
            pool,
            self.table,
            teachers,
            self.references,
            trials,
            preview=preview,
            train=train,
        )
        if proof is not None:
            self.previews.append(proof)
        self.timeline.append(times)
        publish(self.run.directory / f"supply-{len(self.timeline):02d}.json", times)
        return result

    def _learn(self, pool: FramePool, number: int, cohort: Cohort) -> None:
        run = self.run
        cohort.verify(run.directory)
        lengths = {key: len(ep) for key, ep in cohort.episodes.items()}
        for windows in cohort_windows(self.groups, number, lengths, self._windows):
            planned = ledger.plan_update(
                run, self.commits, cohort.details, windows, cache=self._windows
            )
            run.progress.activity("training", 1)
            try:
                report = self.learner.advance(
                    pool, cohort.episodes, cohort.samples, windows, planned.step
                )
                ledger.commit(run, self.commits, planned, report)
            finally:
                run.progress.activity("training", -1)
        cohort.retire(pool)

    def _export(self):
        step = len(self.commits)
        actor = self.learner.export(step)
        publish(self.run.directory / f"actor-{step:02d}.json", actor)
        self.exports.append(actor)
        self.actor = actor
        return actor

    def _save(self) -> None:
        run = self.run
        snapshot = ledger.boundary(run, self.commits, self.table)
        if any(
            digest(self.references.get(k)) != digest(v) for k, v in snapshot["references"].items()
        ):
            raise ValueError("training source opening changed before checkpoint")
        actor = self._export()
        checkpoint = self.learner.save(self.registration, snapshot)
        if (
            checkpoint["weights"] != actor["parameters"]
            or checkpoint["weights"] == run.history["check"]["initial"]["parameters"]
            or checkpoint["frozen"] != run.history["check"]["frozen"]
        ):
            raise ValueError("inference export does not match the trained checkpoint")
        run.guard()
        step = len(self.commits)
        receipt = dict(
            registration=digest(self.registration), checkpoint=checkpoint, snapshot=snapshot
        )
        checksum = publish(run.directory / f"restart-{step:02d}.json", receipt)
        run.event("checkpoint", checksum)
        self.checkpoint, self.snapshot = checkpoint, snapshot

    def _mixed(self, pool, teachers, actors):
        run = self.run
        (client,) = actors
        # Prefill only one cohort. While cohort N is consumed, the first
        # wave of N+1 and the independent preview already have their grants.
        current = self._collect(pool, teachers, self.groups[1])
        for number, trial in enumerate(run.plan["preview"], 1):
            if number > 1:
                self._export()
            current = self._collect(
                pool,
                teachers,
                self.groups[number + 1],
                preview=(client, trial, self.actor, number),
                train=partial(self._learn, pool, number, current),
            )
        self._learn(pool, len(self.groups) - 1, current)
        return self._collect(pool, teachers, run.plan["debug"])

    def _run_pool(self, pool):
        run = self.run
        with team(run, pool) as (teachers, actors):
            if run.stage != "resume":
                first = self._collect(pool, teachers, self.groups[0])
            if run.stage == "train":
                self._learn(pool, 0, first)
                self._save()
            if run.stage != "pause":
                debug = self._mixed(pool, teachers, actors)

        # No worker needs to sit idle with an open game while we perform
        # the standalone first-cohort checks or the final held-out comparison.
        if run.stage == "pause":
            self._learn(pool, 0, first)
        self._save()
        if run.stage != "pause":
            trials = run.plan["debug"]
            debug.verify(run.directory)
            data = self.learner.debug(
                pool,
                trials,
                debug.episodes,
                debug.samples,
                self.registration,
                self.snapshot,
                self.checkpoint,
            )
            self.debug = dict(data, episodes=debug.details)
            publish(run.directory / "debug.json", self.debug)
            debug.retire(pool)
        stats = pool.stats()
        if stats["readers"] or stats["free"] != stats["capacity"]:
            raise RuntimeError("real frame pool has live reservations after the final copy")
        return stats

    def execute(self):
        run = self.run
        with FramePool(run.settings.pool_frames, timeout=run.settings.queue_timeout) as pool:
            run.progress.pool = pool
            try:
                stats = self._run_pool(pool)
            finally:
                run.progress.pool = None
        run.guard()
        metrics = _measurements(run, self.commits, self.previews, self.timeline)
        pause = run.history.get("pause", {})
        cursor = self.snapshot["cursor"]
        if (
            metrics["unique"] + pause.get("cursor", {}).get("unique", 0) != cursor["unique"]
            or metrics["targets"] + pause.get("cursor", {}).get("targets", 0) != cursor["targets"]
            or metrics["updates"] + len(pause.get("commits", ())) != cursor["step"]
        ):
            raise ValueError("duplicate or missing supervision across the training boundary")
        return dict(
            registration=digest(self.registration),
            startup=self.learner.startup,
            checks=pause.get("checks", self.learner.checks),
            restored=self.restored,
            checkpoint=self.checkpoint,
            actor=self.actor,
            exports=self.exports,
            commits=self.commits,
            boundary=digest(self.snapshot),
            cursor=cursor,
            goals=self.snapshot["goals"],
            debug=self.debug,
            previews=self.previews,
            timeline=self.timeline,
            measurements=metrics,
            pool=stats,
            **run.progress.history(),
        )


def train(run):
    """Run only the registered training portion. Never start screening or evaluation."""
    return _Stream(run).execute()
