"""Portable N1 inference snapshots and verified tensor storage."""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Mapping
from hashlib import file_digest, sha256
from io import BufferedReader
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any, TypeVar, cast

import torch

from isaacvision.config.paths import checked_path, open_regular

from .actions import ACTION_VERSION
from .features import VERSION
from .spec import MODEL_VERSION, inventory

if TYPE_CHECKING:
    from .n1 import N1

_ACTOR_LIMIT = 96 << 20
_Tree = TypeVar("_Tree")


def _canonical(data: object) -> bytes:
    return (
        json.dumps(data, allow_nan=False, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        + "\n"
    ).encode()


def cpu_copy(data: _Tree) -> _Tree:
    """Copy a snapshot tree, normalizing tensors to detached CPU values and dicts to plain dicts."""
    if isinstance(data, torch.Tensor):
        return cast(_Tree, data.detach().to(device="cpu", copy=True))
    if isinstance(data, dict):
        return cast(_Tree, {key: cpu_copy(value) for key, value in data.items()})
    if isinstance(data, (tuple, list)):
        return cast(_Tree, type(data)(cpu_copy(value) for value in data))
    return data


def fingerprint(tree: object) -> str:
    """Hash a host snapshot's exact tensor bytes, dtypes, dimensions and metadata."""
    h = sha256()

    def visit(obj: object) -> None:
        if isinstance(obj, torch.Tensor):
            h.update(_canonical(["tensor", str(obj.dtype), list(obj.shape)]))
            h.update(obj.detach().contiguous().reshape(-1).view(torch.uint8).numpy())
        elif isinstance(obj, dict):
            h.update(_canonical(["dict", len(obj)]))
            for key in sorted(obj):
                h.update(_canonical(key))
                visit(obj[key])
        elif isinstance(obj, (tuple, list)):
            h.update(_canonical([type(obj).__name__, len(obj)]))
            for item in obj:
                visit(item)
        else:
            h.update(_canonical(["value", obj]))

    visit(tree)
    return h.hexdigest()


def buffer_digest(model: torch.nn.Module) -> str:
    return fingerprint(cpu_copy(dict(model.named_buffers())))


def _inspect(stream: BufferedReader, stat: os.stat_result, limit: int) -> str:
    if stat.st_uid != os.getuid() or stat.st_mode & 0o077 or not 0 < stat.st_size <= limit:
        raise ValueError("unauthorized or oversized weights")
    return file_digest(stream, "sha256").hexdigest()


def _decode(stream: BufferedReader, expected: object) -> dict[str, Any]:
    stream.seek(0)
    value = torch.load(stream, map_location="cpu", weights_only=True)
    if not isinstance(value, dict) or fingerprint(value) != expected:
        raise ValueError("weight values or metadata changed")
    return value


def read_snapshot(path: Path, expected: Mapping[str, object], limit: int) -> dict[str, Any]:
    with open_regular(checked_path(path)) as (stream, stat):
        if type(expected.get("bytes")) is not int or expected["bytes"] != stat.st_size:
            raise ValueError("unauthorized or oversized weights")
        if _inspect(stream, stat, limit) != expected["sha256"]:
            raise ValueError("weight file checksum mismatch")
        return _decode(stream, expected["values"])


def save_snapshot(path: Path, state: Mapping[str, object], limit: int) -> dict[str, int | str]:
    path = checked_path(path)
    if path.exists():
        raise FileExistsError(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".writing-", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
            with open_regular(tmp) as (saved, stat):
                checksum = _inspect(saved, stat, limit)
                values = fingerprint(state)
                _decode(saved, values)
            receipt = dict(sha256=checksum, bytes=stat.st_size, values=values)
            os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    parent = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(parent)
    finally:
        os.close(parent)
    return receipt


def _identity(run: str, step: int, slots: int) -> dict[str, int | str]:
    return dict(
        run=run,
        step=step,
        model=MODEL_VERSION,
        features=VERSION,
        actions=ACTION_VERSION,
        slots=slots,
    )


def export_actor(directory: Path, model: N1, run: str, step: int) -> dict[str, object]:
    """Publish only completed real parameters, with no optimizer, cursor or samples."""
    started = monotonic()
    identity = _identity(run, step, model.slots)
    state = cpu_copy(model.state_dict())
    receipt = save_snapshot(
        directory / f"{step:02d}.pt", dict(identity=identity, weights=state), _ACTOR_LIMIT
    )
    return dict(receipt, step=step, parameters=fingerprint(state), seconds=monotonic() - started)


def load_actor(directory: Path, receipt: Mapping[str, object], model: N1, run: str) -> float:
    started = monotonic()
    step = receipt.get("step")
    if type(step) is not int or not 0 <= step <= 64 or not re.fullmatch("[a-f0-9]{20}", run):
        raise ValueError("invalid snapshot identity")
    identity = _identity(run, step, model.slots)
    state = read_snapshot(directory / f"{step:02d}.pt", receipt, _ACTOR_LIMIT)
    if (
        state.keys() != {"identity", "weights"}
        or _canonical(state["identity"]) != _canonical(identity)
        or (parameters := fingerprint(state["weights"])) != receipt["parameters"]
    ):
        raise ValueError("wrong actor version, training state or unexpected payload")
    check_parameters(state["weights"])
    load_parameters(model, state["weights"], parameters)
    return monotonic() - started


def check_parameters(weights: Mapping[str, torch.Tensor]) -> None:
    """Check a decoded actor or training checkpoint before changing the device model."""
    inventory({name: tuple(p.shape) for name, p in weights.items()})
    if any(p.dtype != torch.float32 or not torch.isfinite(p).all() for p in weights.values()):
        raise ValueError("invalid checkpoint dtype or nonfinite weights")


def load_parameters(
    model: torch.nn.Module, weights: Mapping[str, torch.Tensor], expected: str
) -> None:
    """Compare the device readback with the known digest of the host snapshot."""
    model.load_state_dict(weights, strict=True)
    if fingerprint(cpu_copy(model.state_dict())) != expected:
        raise ValueError("device parameter reload mismatch")
