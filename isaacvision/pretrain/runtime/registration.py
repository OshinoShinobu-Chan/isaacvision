"""Pin one finite experiment to an audited handoff and an append-only stage chain."""

import fcntl
import json
import os
import re
import stat
import sys
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import file_digest, sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from isaacvision.config import Config
from isaacvision.config.paths import checked_path, open_regular, resolve_nonprivate_path
from isaacvision.gym.admission.save import read_baseline
from isaacvision.models.worldtoken.features import VERSION
from isaacvision.models.worldtoken.spec import parameter_counts, trainable_shapes

from ..data.windows import UPDATES
from ..scenario.recipe import Recipe
from ..scenario.schedule import MAX_SOURCE_BYTES, Trial, load_sources, resolve_sources
from ..teacher.qualification import audit, bindings
from ..training.metrics import learning_rate
from .artifacts import (
    MAX_JSON_BYTES,
    digest,
    new_directory,
    open_evidence,
    publish,
    read_json,
    read_json_stream,
)
from .budget import allocation, elapsed, recount, timestamp
from .sources import execution_sources

_ROUTES = (
    ("check", "screen", "pause", "resume", "evaluate"),
    ("check", "screen", "train", "evaluate"),
)
_ALL = frozenset(stage for route in _ROUTES for stage in route)
_ZERO = dict(segments=0, steps=0, setup=0, updates=0)


def _owned_directory(path: Path) -> Path:
    path = checked_path(path)
    info = path.stat()
    if info.st_uid != os.geteuid() or info.st_mode & 0o077 or not stat.S_ISDIR(info.st_mode):
        raise ValueError("expected an owned private run directory")
    return path


def _roots(config: Config) -> tuple[Path, Path]:
    outputs, models = (
        checked_path(p) for p in (config.pretrain.output_dir, config.pretrain.model_dir)
    )
    transient = config.paths.temp_dir.resolve()
    config.check_outputs(outputs, models)
    for first, second in ((outputs, models), (models, outputs)):
        if first.is_relative_to(second) or first.is_relative_to(transient):
            raise ValueError("training runs, transient instances and weights must be separate")
    if config.pretrain.disk_gib < 4:
        raise ValueError("the finite run requires at least 4 GiB for weights and receipts")
    if learning_rate(config.pretrain, UPDATES) <= 0:
        raise ValueError("pretrain.end_fraction must give a positive final learning rate")
    return outputs, models


def execution(config: Config, recipe: Recipe, plan: dict[str, tuple[Trial, ...]]) -> dict:
    """Bind portable values and code; disclose host locations only through a digest."""
    target = resolve_nonprivate_path(config.pretrain.recipe, game_dir=config.paths.game_dir)
    with open_regular(target) as (stream, _):
        if file_digest(stream, "sha256").hexdigest() != recipe.digest:
            raise ValueError("expected the unchanged smoke recipe")
    frozen = bindings(config, recipe, plan)
    read_baseline(config.isolated_baseline(), frozen["baseline"])
    required = "2.14.0+cu130"
    hint = (
        f"training requires torch=={required} on Linux ARM64; "
        "run uv sync --locked --python 3.12 --extra training"
    )
    try:
        package = version("torch")
    except PackageNotFoundError as exc:
        raise ValueError(hint) from exc
    if package != required:
        raise ValueError(f"{hint} (found torch=={package})")
    shapes = trainable_shapes()
    return dict(
        mode="smoke",
        versions=dict(
            python=list(sys.version_info[:3]),
            torch=package,
            numpy=version("numpy"),
            pillow=version("pillow"),
            features=VERSION,
            boot=sha256(Path("/proc/sys/kernel/random/boot_id").read_bytes()).hexdigest(),
        ),
        configuration=digest(json.loads(json.dumps(asdict(config), default=os.fspath))),
        handoff=frozen,
        code=execution_sources(frozen["code"]),
        inventory=parameter_counts(shapes),
        parameters=shapes,
        budgets=allocation(recipe, plan),
    )


def _teachers(table: dict) -> dict:
    """Extract the selection from the handoff just replayed against this run."""
    report = table["report"]
    return dict(
        evidence=digest(table),
        selected=report["selected"],
        qualified=report["qualified"],
        development=sorted(set(report["sources"] + report["confirmation"]["sources"])),
    )


def register(config: Config, recipe: Recipe, sources: Path | None, teachers: Path) -> Path:
    """Recompute the entire development comparison once, before any model or live worker."""
    outputs, models = _roots(config)
    plan, manifest = load_sources(recipe, config.pretrain, sources)
    current = execution(config, recipe, plan)
    table = audit(config, recipe, plan, teachers.absolute(), current["handoff"])
    verified = _teachers(table)
    root = new_directory(outputs)
    weights = new_directory(models, root.name)
    new_directory(weights, "actors")
    identity = dict(
        run=root.name,
        execution=current,
        teachers=verified,
        sources=publish(root / "sources.json", manifest),
        epoch=timestamp(),
    )
    binding = publish(root / "registration.json", identity)
    publish(weights / "owner.json", dict(run=root.name, binding=binding))
    return root


def _preceding(stage, names):
    paths = [route[: route.index(stage)] for route in _ROUTES if stage in route]
    for past in paths:
        if set(past) == names:
            return past
    raise ValueError("unregistered stage order, previously attempted command or incomplete run")


def _files(directory):
    """Recheck private intermediate JSON, including per-attempt and optimizer receipts."""
    result = {}
    for path in sorted(directory.rglob("*")):
        if path.is_dir():
            _owned_directory(path)
            continue
        if path == directory / "result.json":
            continue
        with open_evidence(path, private=True) as stream:
            if path.suffix != ".json" or os.fstat(stream.fileno()).st_size > MAX_JSON_BYTES:
                raise ValueError("unexpected stage artifact")
            result[str(path.relative_to(directory))] = file_digest(stream, "sha256").hexdigest()
    return result


def _chain(root, weights, binding, plan, stage):
    past = _preceding(stage, {key for key in _ALL if (root / key).exists()})
    prior, previous, history = _ZERO.copy(), binding, {}
    for key in past:
        directory = _owned_directory(root / key)
        owner = read_json(weights / f"{key}.json", private=True)
        checksum = owner["sha256"]
        saved = read_json(directory / "result.json", expected=checksum, private=True)
        if (
            saved["stage"] != key
            or saved["run"] != root.name
            or saved["binding"] != binding
            or saved["previous"] != previous
            or saved["files"] != _files(directory)
            or saved["passed"] is not True
        ):
            raise ValueError(f"unverified or altered stage: {key}")
        charged = recount(plan, key, saved["account"])
        for name, count in charged.items():
            prior[name] += count
            if prior[name] != saved["totals"][name]:
                raise ValueError("inconsistent run totals")
        previous = checksum
        history[key] = saved["data"]
    return previous, prior, history


@contextmanager
def locked(config, recipe, root, stage):
    """Hold a nonblocking run lock over validation, work, cleanup and publication."""
    outputs, models = _roots(config)
    root = _owned_directory(root)
    if root.parent != outputs or not re.fullmatch("[0-9a-f]{20}", root.name):
        raise ValueError("expected one run under the configured pretraining output directory")
    weights = _owned_directory(models / root.name)
    _owned_directory(weights / "actors")
    with open_evidence(root / "registration.json", private=True) as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        owner = read_json(weights / "owner.json", private=True)
        binding = owner["binding"]
        identity = read_json_stream(stream, expected=binding)
        if identity["run"] != root.name or owner["run"] != root.name:
            raise ValueError("wrong model or run owner")
        if elapsed(identity["epoch"]) >= recipe.smoke.max_wall_seconds:
            raise TimeoutError("whole-run wall clock exhausted")
        sources = read_json(
            root / "sources.json",
            expected=identity["sources"],
            limit=MAX_SOURCE_BYTES,
            private=True,
        )
        plan, _ = resolve_sources(recipe, config.pretrain, sources)
        if digest(identity["execution"]) != digest(execution(config, recipe, plan)):
            raise ValueError("run code, environment, source plan or authorization changed")
        previous, prior, history = _chain(root, weights, binding, plan, stage)
        yield dict(
            config=config,
            recipe=recipe,
            plan=plan,
            root=root,
            models=weights,
            binding=binding,
            identity=identity,
            stage=stage,
            previous=previous,
            prior=prior,
            history=history,
        )


def seal(run, data, costs):
    """Publish an approved stage only after its work has been reconciled and shut down."""
    run.guard()
    current = execution(run.config, run.recipe, run.plan)
    if digest(current) != digest(run.identity["execution"]):
        raise ValueError("run inputs changed during the stage")
    account = run.budget.record()
    counts = recount(run.plan, run.stage, account)
    for i, step in enumerate(account["updates"]):
        row = read_json(run.directory / f"debit-{i + 1:02d}.json")
        if (row["stage"], row["index"], row["step"]) != (run.stage, i, step):
            raise ValueError("wrong optimizer debit")
    files = _files(run.directory)
    run.guard()
    receipt = dict(
        stage=run.stage,
        run=run.id,
        binding=run.binding,
        previous=run.previous,
        files=files,
        counts=counts,
        account=account,
        totals=run.budget.totals(),
        started=run.start,
        seconds=elapsed(run.start),
        costs=costs,
        passed=True,
        data=data,
    )
    key = publish(run.directory / "result.json", receipt)
    run.guard()
    publish(run.models / f"{run.stage}.json", dict(sha256=key))
    return dict(sha256=key, seconds=receipt["seconds"], counts=counts, totals=receipt["totals"])
