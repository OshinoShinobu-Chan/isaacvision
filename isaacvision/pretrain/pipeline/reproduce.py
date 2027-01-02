"""Reconstruct controlled development trials on two independent game clients."""

import json
from pathlib import Path
from time import monotonic
from typing import NotRequired, TypedDict

from isaacvision.config import Config
from isaacvision.config.paths import checked_path
from isaacvision.gym.admission.save import baseline_digest

from ..runtime.processes import collect, game_workers
from ..scenario.evidence import frame_writer, verify_frame
from ..scenario.live import capture_start, match
from ..scenario.schedule import Trial
from .session import verify_opening


class _Pair(TypedDict):
    trial: dict[str, object]
    sides: list[dict[str, object]]
    matched: bool


class _Reconstruction(TypedDict):
    recipe: str
    training_eligible: bool
    pairs: list[_Pair]
    passed: bool
    workers: NotRequired[list[dict[str, object]]]
    baseline: NotRequired[str]
    failure: NotRequired[str]
    elapsed: NotRequired[float]


def _worker(config, recipe, index, env, port, root, trials, retain):
    if retain:
        write = frame_writer(root, budget_bytes=(config.pretrain.disk_gib << 30) // 2)
    while port.poll(config.pretrain.queue_timeout):
        command = port.recv()
        if command is None:
            return
        if type(command) is not int or not 0 <= command < len(trials):
            raise ValueError("unregistered starting trial")
        trial = trials[command]
        name = f"{command:02d}-{index}"

        def store(rgb, record, name=name):
            write(f"{name}-{record['j']:02d}", rgb)
            with (root / f"{name}.jsonl").open("a") as stream:
                print(json.dumps(record, allow_nan=False), file=stream)

        _, records = capture_start(env, trial, store=store if retain else None)
        port.send(("start", dict(key=trial.key, records=records)))
    raise TimeoutError("idle development instance")


def rebuild(
    config: Config,
    trials: tuple[Trial, ...],
    directory: Path,
    *,
    deadline: float,
    retain: bool = False,
) -> _Reconstruction:
    """Compare a bounded development list and save both sides, including mismatches.

    The directory must be new. Only explicitly retained diagnostic captures
    write PNGs. None of these observations has training provenance.
    """
    if not 1 <= len(trials) <= 8 or any(
        t.partition not in ("selection", "rules", "confirmation") for t in trials
    ):
        raise ValueError("development trials only")
    if monotonic() >= deadline:
        raise ValueError("invalid reconstruction budget")
    directory = checked_path(directory)
    if any(
        directory.is_relative_to(path.resolve())
        for path in (config.paths.game_dir, config.paths.temp_dir, config.admission.baseline_file)
    ):
        raise ValueError("unsafe reconstruction path")
    start = monotonic()
    directory.mkdir(mode=0o700)
    # All selections come from one frozen plan. Bind each worker's file read
    # and the archive to that plan, without a second recipe argument.
    recipe_digest = trials[0].recipe
    results: _Reconstruction = dict(
        recipe=recipe_digest, training_eligible=False, pairs=[], passed=False
    )
    try:
        with game_workers(
            config,
            2,
            _worker,
            directory,
            trials,
            retain,
            recipe_digest=recipe_digest,
            deadline=deadline,
        ) as (
            ports,
            workers,
        ):
            results["workers"] = workers
            for i, trial in enumerate(trials):
                if monotonic() >= deadline:
                    raise TimeoutError("development deadline")
                for port in ports:
                    port.send(i)
                sides = collect(
                    ports, "start", min(deadline, monotonic() + config.pretrain.queue_timeout)
                )
                pair: _Pair = dict(trial=trial.manifest(), sides=sides, matched=False)
                results["pairs"].append(pair)
                for side, worker in zip(sides, workers, strict=True):
                    if side["key"] != trial.key:
                        raise ValueError("foreign starting trial")
                    side["summary"] = verify_opening(config, trial, side["records"], worker, i)
                    if retain:
                        for j, row in enumerate(side["records"]):
                            verify_frame(
                                directory / f"{i:02d}-{worker['index']}-{j:02d}.png",
                                row,
                                geometry=True,
                            )
                match(*(s["summary"] for s in sides))
                pair["matched"] = True
        results["baseline"] = baseline_digest(config.isolated_baseline())
        if results["baseline"] != config.admission.baseline_sha256:
            raise ValueError("baseline changed during reconstruction")
        results["passed"] = True
    except Exception as exc:
        results["failure"] = str(exc)
        raise
    finally:
        results["elapsed"] = monotonic() - start
        with (directory / "reconstruction.json").open("x") as stream:
            json.dump(results, stream, allow_nan=False, sort_keys=True)
    return results
