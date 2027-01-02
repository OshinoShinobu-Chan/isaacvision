"""Manage the behavior cloning optimizer, RNGs and exact restart state."""

import os
import random
from collections.abc import Mapping
from math import isfinite
from pathlib import Path
from time import monotonic
from typing import Any, Protocol, TypedDict, cast

import numpy as np
import torch

from isaacvision.models.worldtoken.n1 import N1
from isaacvision.models.worldtoken.weights import (
    buffer_digest,
    check_parameters,
    cpu_copy,
    fingerprint,
    load_parameters,
    read_snapshot,
    save_snapshot,
)

from ..runtime.artifacts import canonical
from .metrics import ScheduleSettings, learning_rate

_RESTART_LIMIT = 288 << 20


class _RandomState(TypedDict):
    python: tuple[Any, ...]
    numpy: tuple[str, list[int], int, int, float]
    torch: torch.Tensor
    cuda: torch.Tensor


class _TrainingState(TypedDict):
    weights: dict[str, torch.Tensor]
    optimizer: dict[str, Any]
    random: _RandomState
    frozen: str


class TrainingSettings(ScheduleSettings, Protocol):
    """Read-only configuration used to initialize and update N1.

    Notes:
        The caller supplies a validated snapshot. The learner only needs its
        numerical settings and has no access to paths through this interface.

    Attributes:
        cpu_threads, seed (int): Process thread limit and initialization seed.
        device (str): Configured CUDA device.
        microbatch, auxiliary_slots (int): Windows per forward pass and record capacity.
        learning_rate, warmup, end_fraction (float): Peak rate and schedule fractions.
        beta1, beta2, epsilon, weight_decay (float): AdamW parameters.
        clip_norm (float): Maximum global gradient norm.
    """

    @property
    def cpu_threads(self) -> int: ...
    @property
    def seed(self) -> int: ...
    @property
    def device(self) -> str: ...
    @property
    def microbatch(self) -> int: ...
    @property
    def auxiliary_slots(self) -> int: ...
    @property
    def beta1(self) -> float: ...
    @property
    def beta2(self) -> float: ...
    @property
    def epsilon(self) -> float: ...
    @property
    def weight_decay(self) -> float: ...
    @property
    def clip_norm(self) -> float: ...


def configure(settings: TrainingSettings, *, training: bool) -> N1:
    """Initialize just this process's device policy. No downloaded weights or random layers."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("the registered N1 run requires CUDA and native BF16")
    torch.set_num_threads(settings.cpu_threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("highest")
    seed = settings.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    model = N1(settings.auxiliary_slots).to(settings.device)
    if not training:
        model.eval().requires_grad_(False)
    return model


def optimizer_for(model: N1, settings: TrainingSettings) -> torch.optim.AdamW:
    """Bind AdamW to the N1 parameters whose inventory is audited by the caller."""
    return torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate(settings, 1),
        betas=(settings.beta1, settings.beta2),
        eps=settings.epsilon,
        weight_decay=settings.weight_decay,
        foreach=False,
        fused=False,
    )


def _norms(tensors: Mapping[str, torch.Tensor]) -> dict[str, float]:
    values = torch.stack([torch.linalg.vector_norm(t.detach()) for t in tensors.values()])
    magnitudes = values.cpu().tolist()
    if not all(map(isfinite, magnitudes)):
        raise FloatingPointError("nonfinite gradient, parameter delta or AdamW statistic")
    return dict(zip(tensors, magnitudes, strict=True))


def _moments(model: torch.nn.Module, optimizer: torch.optim.AdamW, step: int) -> dict[str, float]:
    tensors = {}
    parameters = dict(model.named_parameters())
    if len(optimizer.state) != len(parameters):
        raise ValueError("incomplete or extra AdamW parameter state")
    for key, parameter in parameters.items():
        state = optimizer.state.get(parameter)
        if (
            state is None
            or set(state) != {"step", "exp_avg", "exp_avg_sq"}
            or state["step"].item() != step
            or parameter.dtype != torch.float32
        ):
            raise ValueError("inconsistent master parameter or AdamW step")
        for name in ("exp_avg", "exp_avg_sq"):
            value = state[name]
            if value.shape != parameter.shape or value.dtype != torch.float32:
                raise ValueError("wrong AdamW statistic dtype or shape")
            tensors[f"{key}.{name}"] = value
    return _norms(tensors)


def random_state() -> _RandomState:
    algorithm, keys, pos, gaussian, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (algorithm, keys.tolist(), pos, gaussian, cached),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(),
    }


def restore_random(state: _RandomState) -> None:
    random.setstate(state["python"])
    algorithm, keys, pos, flag, cached = state["numpy"]
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), pos, flag, cached))
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"])


def training_state(model: torch.nn.Module, optimizer: torch.optim.AdamW) -> _TrainingState:
    return _TrainingState(
        weights=cpu_copy(model.state_dict()),
        optimizer=cpu_copy(optimizer.state_dict()),
        random=random_state(),
        frozen=buffer_digest(model),
    )


def state_digests(state: _TrainingState) -> dict[str, str]:
    """Compute the component identities shared by restart and held-out evaluation."""
    return dict(
        weights=fingerprint(state["weights"]),
        optimizer=fingerprint(state["optimizer"]),
        random=fingerprint(state["random"]),
        frozen=state["frozen"],
    )


def restore_training(
    model: torch.nn.Module,
    optimizer: torch.optim.AdamW,
    state: _TrainingState,
    *,
    expected: Mapping[str, str] | None = None,
) -> None:
    """Invalidate gradients, reconstruct optimizer tensors and verify the RNG boundary."""
    if expected is None:
        expected = state_digests(state)
    model.zero_grad(set_to_none=True)
    load_parameters(model, state["weights"], expected["weights"])
    optimizer.load_state_dict(cpu_copy(state["optimizer"]))
    restore_random(state["random"])
    if (
        fingerprint(cpu_copy(optimizer.state_dict())) != expected["optimizer"]
        or buffer_digest(model) != expected["frozen"]
        or fingerprint(random_state()) != expected["random"]
    ):
        raise ValueError("inexact optimizer, frozen buffers or random state after restore")


def save_restart(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.AdamW,
    registration: Mapping[str, object],
    cursor: Mapping[str, object],
) -> dict[str, object]:
    start = monotonic()
    state = training_state(model, optimizer)
    package = dict(registration=registration, cursor=cursor, state=state)
    receipt = save_snapshot(path, package, _RESTART_LIMIT)
    return dict(receipt, **state_digests(state), seconds=monotonic() - start)


def load_restart(
    path: Path,
    receipt: Mapping[str, object],
    model: torch.nn.Module,
    optimizer: torch.optim.AdamW,
    registration: Mapping[str, object],
    cursor: Mapping[str, object],
) -> float:
    started = monotonic()
    saved = read_snapshot(path, receipt, _RESTART_LIMIT)
    if (
        set(saved) != {"registration", "cursor", "state"}
        or canonical(saved["registration"]) != canonical(registration)
        or canonical(saved["cursor"]) != canonical(cursor)
    ):
        raise ValueError("wrong restart owner, schedule, quotas or committed cursor")
    contents = saved["state"]
    if not isinstance(contents, dict) or contents.keys() != _TrainingState.__required_keys__:
        raise ValueError("checkpoint component changed")
    state = cast(_TrainingState, contents)
    expected = state_digests(state)
    if any(value != receipt[key] for key, value in expected.items()):
        raise ValueError("checkpoint component changed")
    check_parameters(state["weights"])
    restore_training(model, optimizer, state, expected=expected)
    # The production cursor wraps its accounting snapshot; the synthetic cursor is flat.
    step = cast(Mapping[str, int], cursor.get("cursor", cursor))["step"]
    if step:
        _moments(model, optimizer, step)
    elif optimizer.state:
        raise ValueError("initial optimizer state is not empty")
    return monotonic() - started
