"""Bind only the shipped code used by a pretraining run or a teacher comparison."""

from collections.abc import Iterable, Mapping
from hashlib import sha256

from isaacvision.config.loader import PROJECT_ROOT

_PACKAGE = PROJECT_ROOT / "isaacvision"
_EXTENSIONS = {".py", ".lua", ".html", ".css", ".js", ".xml"}
_SHARED = ("__init__.py", "models/__init__.py")


def _hashes(directories: Iterable[str], files: Iterable[str]) -> dict[str, str]:
    paths = {_PACKAGE / name for name in files}
    for name in directories:
        root = _PACKAGE / name
        if not (root / "__init__.py").is_file():
            raise FileNotFoundError(f"missing source package: {name}")
        paths.update(p for p in root.rglob("*") if p.suffix in _EXTENSIONS)
    return {
        path.relative_to(_PACKAGE).as_posix(): sha256(path.read_bytes()).hexdigest()
        for path in sorted(paths)
    }


def execution_sources(handoff_code: Mapping[str, str]) -> dict[str, str]:
    """Extend the freshly verified environment and teacher with the model and stage."""
    # The action checks already identify the exact Gym and loader files in use.
    # Extra diagnostic commands do not affect an existing run.
    current = _hashes(("models/worldtoken", "pretrain"), _SHARED)
    for key, checksum in handoff_code.items():
        if not key.startswith("isaacvision/"):
            continue
        name = key.removeprefix("isaacvision/")
        if name.startswith(("config/", "gym/")):
            current[name] = checksum
        elif current.get(name) != checksum:
            raise ValueError(f"source changed during registration: {name}")
    return current


def teacher_sources() -> dict[str, str]:
    """Supplement the action report with the task, teacher and adjudication code."""
    directories = ("config", "observation", "scenario", "teacher")
    files = (
        *_SHARED,
        "config/project.py",
        "models/worldtoken/__init__.py",
        "models/worldtoken/actions.py",
        "models/worldtoken/goals.py",
        "pretrain/__init__.py",
        "pretrain/__main__.py",
        "pretrain/data/__init__.py",
        "pretrain/data/quota.py",
        # The teacher is evaluated without a policy actor or a policy review.
        "pretrain/evaluation/__init__.py",
        "pretrain/evaluation/catalog.py",
        "pretrain/evaluation/combat.py",
        "pretrain/evaluation/ctrl.py",
        "pretrain/evaluation/interaction.py",
        "pretrain/evaluation/live.py",
        "pretrain/evaluation/replay.py",
        "pretrain/evaluation/summary.py",
        "pretrain/pipeline/__init__.py",
        "pretrain/pipeline/preflight.py",
        "pretrain/runtime/__init__.py",
        "pretrain/runtime/artifacts.py",
        "pretrain/runtime/processes.py",
        "pretrain/runtime/sources.py",
    )
    hashes = _hashes((f"pretrain/{name}" for name in directories), files)
    return {f"isaacvision/{name}": checksum for name, checksum in hashes.items()}
