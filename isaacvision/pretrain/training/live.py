"""Numerical work for real teacher batches, with no access to game control ports."""

from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from time import monotonic
from typing import Any, Literal, Protocol

from isaacvision.models.worldtoken.spec import HISTORY
from isaacvision.models.worldtoken.weights import export_actor, fingerprint, load_actor

from ..data.packing import Episode, Staging
from ..data.pool import FramePool
from ..data.windows import UPDATES, Window, slices
from ..runtime.artifacts import digest, publish
from .causality import check_prefixes
from .learner import measure, update
from .proof import paired_update
from .weights import (
    configure,
    load_restart,
    optimizer_for,
    save_restart,
    state_digests,
    training_state,
)


class _DebugTrial(Protocol):
    @property
    def key(self) -> str: ...
    @property
    def case(self) -> str: ...


class Learner:
    """Own the single N1 optimizer and its reusable, synchronous gather buffers.

    Notes:
        Use on the training thread only. Initialization must exactly reproduce
        the pre-synthetic training state, including all four random generators.
        The first real update also executes a separately charged reference.
        Debug data can be measured only after the final checkpoint is complete.

    Attributes:
        startup (dict): Initialization and untrained actor load times in seconds
            plus the digest of the verified, untrained state.
        checks (dict): First real comparison and prefix diagnostics. Empty on
            resume, where the original checks are bound by the pause receipt.
    """

    def __init__(self, run) -> None:
        start = monotonic()
        self._run = run
        self._model = configure(run.settings, training=True)
        self._optimizer = optimizer_for(self._model, run.settings)
        self._staging = Staging(run.settings.microbatch, run.settings.auxiliary_slots)
        initial = run.history["check"]
        self._actor = initial["initial"]
        if self._actor["step"] != 0:
            raise ValueError("missing untrained inference snapshot")
        load = self._initial()
        state = training_state(self._model, self._optimizer)
        verified = fingerprint(state)
        if (
            verified != initial["initial_training"]
            or state["frozen"] != initial["frozen"]
            or self._model.inventory() != initial["inventory"]
        ):
            raise ValueError("real training did not start at the exact untrained boundary")
        self.startup = dict(seconds=monotonic() - start, load_seconds=load, initial=verified)
        self.checks = {}
        self._step = 0

    def _initial(self) -> float:
        run = self._run
        return load_actor(run.models / "actors", self._actor, self._model, run.id)

    def _measure(
        self,
        pool: FramePool,
        episodes: Mapping[str, Episode],
        windows: Sequence[Window],
        *,
        scope: Literal["train", "debug"],
    ):
        return measure(
            self._model,
            self._run.settings,
            pool,
            self._staging,
            episodes,
            windows,
            scope=scope,
            guard=self._run.guard,
        )

    def _causal(
        self,
        pool: FramePool,
        episodes: Mapping[str, Episode],
        samples: Mapping[str, Mapping[str, Any]],
        windows: Sequence[Window],
        *,
        scope: Literal["train", "debug"],
    ):
        result = check_prefixes(
            self._model,
            self._run.settings,
            pool,
            self._staging,
            episodes,
            windows,
            samples=samples,
            scope=scope,
            guard=self._run.guard,
        )
        if result["windows"][1]["longest_hold"] <= HISTORY:
            raise ValueError("missing real long-hold evidence")
        return result

    def _first(
        self,
        pool: FramePool,
        episodes: Mapping[str, Episode],
        samples: Mapping[str, Mapping[str, Any]],
        windows: Sequence[Window],
    ):
        run = self._run
        checks = windows[:2]
        a, b = checks
        if (
            a.start
            or b.stop != len(episodes[b.key])
            or samples[a.key]["goal"] != {"verb": "pickup", "object": "key"}
            or samples[b.key]["goal"] != {"verb": "drop", "object": "card"}
        ):
            raise ValueError("different real comparison windows")
        causal = self._causal(pool, episodes, samples, checks, scope="train")
        before = self._measure(pool, episodes, checks, scope="train")
        if not before["release"]["truth"] or not before["press"]["truth"] or before["changes"] < 2:
            raise ValueError("comparison windows lack action changes or releases")
        self.checks = dict(
            windows=[asdict(w) for w in checks],
            labels=[episodes[w.key].labels[w.start : w.stop].tolist() for w in checks],
            previous=[episodes[w.key].previous[w.start : w.stop].tolist() for w in checks],
            causal=causal,
            before=before,
        )
        publish(run.directory / "two-before.json", self.checks)
        report, comparison = paired_update(
            run, self._model, self._optimizer, pool, self._staging, episodes, windows, "train"
        )
        if comparison["initial"] != self.startup["initial"]:
            raise ValueError("untrained state changed before the first real batch")
        after = self._measure(pool, episodes, checks, scope="train")
        self.checks.update(comparison=comparison, after=after)
        publish(run.directory / "two-after.json", self.checks)
        return report

    def advance(
        self,
        pool: FramePool,
        episodes: Mapping[str, Episode],
        samples: Mapping[str, Mapping[str, Any]],
        windows: Sequence[Window],
        step: int,
    ):
        run = self._run
        if step == 1:
            report = self._first(pool, episodes, samples, windows)
        else:
            report = update(
                self._model,
                self._optimizer,
                run.settings,
                pool,
                self._staging,
                episodes,
                windows,
                scope="train",
                step=step,
                guard=run.guard,
                debit=run.debit,
            )["report"]
        self._step = step
        return report

    def export(self, step: int):
        run = self._run
        run.guard()
        if step != self._step or step not in (2, 4, 6, 8, UPDATES):
            raise ValueError("snapshot outside a registered real update boundary")
        return export_actor(run.models / "actors", self._model, run.id, step)

    def _path(self, cursor: Mapping[str, Any]) -> Path:
        step = cursor["cursor"]["step"]
        return self._run.models / f"train-{step:02d}.pt"

    def save(self, registration: Mapping[str, object], cursor: Mapping[str, Any]):
        self._run.guard()
        if cursor["cursor"]["step"] != self._step:
            raise ValueError("checkpoint cursor is not at the most recent update")
        return save_restart(self._path(cursor), self._model, self._optimizer, registration, cursor)

    def restore(
        self,
        registration: Mapping[str, object],
        cursor: Mapping[str, Any],
        checkpoint: Mapping[str, object],
    ):
        self._run.guard()
        seconds = load_restart(
            self._path(cursor), checkpoint, self._model, self._optimizer, registration, cursor
        )
        self._step = cursor["cursor"]["step"]
        return dict(
            seconds=seconds,
            step=self._step,
            checkpoint=digest(checkpoint),
            cursor=digest(cursor),
            exact=True,
        )

    def debug(
        self,
        pool: FramePool,
        trials: Sequence[_DebugTrial],
        episodes: Mapping[str, Episode],
        samples: Mapping[str, Mapping[str, Any]],
        registration: Mapping[str, object],
        cursor: Mapping[str, Any],
        checkpoint: Mapping[str, object],
    ):
        """Evaluate the same held-out prefixes twice and leave the optimizer untouched."""
        if self._step != UPDATES or samples[trials[0].key]["goal"] != {"empty": True}:
            raise ValueError("debug must use the registered explicit empty pickup after training")
        groups = [
            tuple(slices(t.key, len(episodes[t.key]), reverse=t.case == "drop_card"))
            for t in trials
        ]
        windows = tuple(w for group in groups for w in group)
        load = self._initial()
        initial = self._measure(pool, episodes, windows, scope="debug")
        self._run.progress.diagnostic(initial_loss=initial["loss"])
        restored = self.restore(registration, cursor, checkpoint)
        causal = self._causal(pool, episodes, samples, (groups[0][0], groups[2][0]), scope="debug")
        final = self._measure(pool, episodes, windows, scope="debug")
        self._run.progress.diagnostic(debug_loss=final["loss"])
        state = state_digests(training_state(self._model, self._optimizer))
        if (
            any(value != checkpoint[k] for k, value in state.items())
            or initial["targets"] != final["targets"]
            or final["targets"] != sum(map(len, episodes.values()))
        ):
            raise ValueError("debug coverage or checkpoint state changed")
        return dict(
            training_eligible=False,
            initial_load_seconds=load,
            restored=restored,
            initial=initial,
            final=final,
            causal=causal,
            empty_goal=True,
            unchanged=True,
        )
