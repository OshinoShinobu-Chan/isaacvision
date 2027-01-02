"""One bounded, auditable N1 behavior-cloning update and its inference counterpart."""

from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from math import isclose, isfinite, sqrt
from time import monotonic_ns
from typing import Any, Literal, TypedDict

import numpy as np
import torch

from isaacvision.models.worldtoken.n1 import N1
from isaacvision.models.worldtoken.spec import HISTORY
from isaacvision.models.worldtoken.weights import buffer_digest, cpu_copy, fingerprint

from ..data.packing import Episode, Staging, reference
from ..data.pool import FramePool
from ..data.windows import Window
from ..runtime.artifacts import digest
from .device import Meter, forward, loss_sum, transfer, verify_outputs
from .metrics import _ActionScores, action_scores, check_derivative, learning_rate
from .weights import TrainingSettings, _moments, _norms, _TrainingState, training_state


def _gradients(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    gradients = {}
    for name, parameter in model.named_parameters():
        gradient = parameter.grad
        if gradient is None or gradient.dtype != torch.float32:
            raise ValueError("missing or non-FP32 parameter gradient")
        gradients[name] = gradient.detach()
    return gradients


class _ModuleMagnitude(TypedDict):
    norm: float
    nonzero: int


class _Microbatch(TypedDict):
    targets: int
    loss_sum: float
    reference_sum: float
    hashes: dict[str, str] | None
    windows: list[dict[str, Any]]
    derivative_error: float | None
    context: int
    predictions: list[list[int]]


class _BatchMetrics(_ActionScores):
    loss: float
    microbatches: list[_Microbatch]


class _Measurement(_BatchMetrics):
    costs: dict[str, dict[str, float] | dict[str, int]]


class _UpdateReport(_Measurement):
    step: int
    lr: float
    grad: float
    clipped: float
    change: float
    gradient_by_module: dict[str, _ModuleMagnitude]
    delta_by_module: dict[str, _ModuleMagnitude]
    gradients: dict[str, float]
    deltas: dict[str, float]
    moment_norms: dict[str, float]
    optimizer_step: int
    frozen: str
    initial: str | None
    predictions: str
    allocated_before: int
    forward_backward_peak: int
    peak_bytes: int
    peak_reserved: int
    begin_ns: int
    compute_begin_ns: int
    compute_end_ns: int
    end_ns: int


class _UpdateEvidence(TypedDict, total=False):
    pre: dict[str, torch.Tensor]
    post: dict[str, torch.Tensor]
    state: _TrainingState


class _UpdateResult(_UpdateEvidence):
    report: _UpdateReport


class _TensorComparison(TypedDict):
    max_abs: float
    worst: str
    tensors: int
    atol: float
    rtol: float


class _UpdateComparison(TypedDict):
    gradients: _TensorComparison
    clipped: _TensorComparison
    weights: _TensorComparison
    adam: _TensorComparison
    loss_abs: float
    random: str
    raw_and_mask_equal: bool
    preprocessing_equal: bool
    denominator: int


def _by_module(norms: Mapping[str, float]) -> dict[str, _ModuleMagnitude]:
    sums: defaultdict[str, float] = defaultdict(float)
    changed: Counter[str] = Counter()
    for name, value in norms.items():
        key = name.split(".", 1)[0]
        sums[key] += value**2
        changed[key] += int(value > 0)
    return {k: _ModuleMagnitude(norm=sqrt(v), nonzero=changed[k]) for k, v in sums.items()}


def _microbatches(
    model: N1,
    settings: TrainingSettings,
    pool: FramePool,
    staging: Staging,
    episodes: Mapping[str, Episode],
    selections: tuple[Window, ...],
    meter: Meter,
    scope: Literal["train", "synthetic", "debug"],
    *,
    train: bool,
    simple: bool,
    verify: bool,
    guard: Callable[[], None],
) -> _BatchMetrics:
    total = sum(map(len, selections))
    accum, rows = 0.0, []
    summaries: list[_Microbatch] = []
    for j in range(0, len(selections), settings.microbatch):
        guard()
        subset = selections[j : j + settings.microbatch]
        with meter.host("gather"):
            if simple:
                batch = reference(pool, episodes, subset, scope=scope)
            else:
                batch = staging.gather(pool, episodes, subset, scope=scope)
        with meter.host("hash"):
            hashes = batch.hashes() if verify else None
        rgb, features, ids, targets, permitted = transfer(batch, staging, meter, simple=simple)
        raw, _ = forward(
            model,
            rgb,
            features,
            ids,
            meter,
            chunk=settings.microbatch * HISTORY,
            simple=simple,
            compare=verify,
        )
        with meter.device("loss"):
            numerator = loss_sum(raw, targets, permitted)
        if train:
            if verify:
                raw.retain_grad()
            with meter.device("backward"):
                (numerator / total).backward()
        with meter.host("metrics_d2h"):
            values = raw.detach().cpu().numpy()
            loss = float(numerator.detach().item())
            gradient = None
            if train and verify:
                retained = raw.grad
                if retained is None:
                    raise ValueError("missing retained logit gradient for derivative audit")
                gradient = retained.cpu().numpy()
        meter.bytes["metrics_d2h"] += values.nbytes + 4
        with meter.host("metrics"):
            pred, truth = verify_outputs(values, batch.labels, batch.allowed, loss)
            labels = batch.labels.astype(np.int64)
            derivative = None
            if gradient is not None:
                meter.bytes["gradient_d2h"] += gradient.nbytes
                derivative = check_derivative(values, labels, batch.allowed, gradient, total)
            n = int((labels >= 0).sum())
            if n != sum(map(len, subset)):
                raise ValueError("incorrect valid target denominator")
            rows.append((batch.previous, labels, pred))
            summaries.append(
                _Microbatch(
                    targets=n,
                    loss_sum=loss,
                    reference_sum=truth,
                    hashes=hashes,
                    windows=[asdict(w) for w in subset],
                    derivative_error=derivative,
                    context=len(batch.frames) - n,
                    predictions=[p[-len(w) :].tolist() for p, w in zip(pred, subset, strict=True)],
                )
            )
            accum += loss
        del raw, numerator, rgb, features, ids, targets, permitted
    metrics = action_scores(*(np.concatenate(col) for col in zip(*rows, strict=True)))
    return _BatchMetrics(**metrics, loss=accum / total, microbatches=summaries)


@torch.inference_mode()
def measure(
    model: N1,
    settings: TrainingSettings,
    pool: FramePool,
    staging: Staging,
    episodes: Mapping[str, Episode],
    windows: Sequence[Window],
    *,
    scope: Literal["train", "synthetic", "debug"],
    guard: Callable[[], None],
) -> _Measurement:
    """Evaluate exactly the supplied existing prefixes without gradients or optimizer state."""
    selections = tuple(windows)
    meter = Meter()
    with meter.host("measure"):
        data = _microbatches(
            model,
            settings,
            pool,
            staging,
            episodes,
            selections,
            meter,
            scope,
            train=False,
            simple=False,
            verify=False,
            guard=guard,
        )
    return _Measurement(**data, costs=meter.finish())


def _compare_tensors(
    left: Mapping[str, torch.Tensor],
    right: Mapping[str, torch.Tensor],
    *,
    name: str,
    atol: float,
    rtol: float,
) -> _TensorComparison:
    if left.keys() != right.keys():
        raise ValueError(f"equivalence: {name} membership differs")
    worst, largest = "", -1.0
    for key, value in left.items():
        other = right[key]
        if other.shape != value.shape or other.dtype != value.dtype:
            raise ValueError(f"equivalence: {name}.{key} type or shape differs")
        delta = float((value - other).abs().max().item())
        if (
            not isfinite(delta)
            or delta > atol
            and not torch.allclose(value, other, atol=atol, rtol=rtol)
        ):
            raise ValueError(f"equivalence: {name}.{key} maximum difference {delta}")
        if delta > largest:
            largest, worst = delta, key
    if not worst:
        raise ValueError("empty comparison")
    return _TensorComparison(max_abs=largest, worst=worst, tensors=len(left), atol=atol, rtol=rtol)


def _adam(state: _TrainingState) -> dict[str, torch.Tensor]:
    moments: dict[int, dict[str, torch.Tensor]] = state["optimizer"]["state"]
    return {f"{i}.{key}": tensor for i, data in moments.items() for key, tensor in data.items()}


def compare_updates(left: _UpdateResult, right: _UpdateResult) -> _UpdateComparison:
    """Compare unrounded inputs, full gradients, master weights and optimizer state."""
    a, b = left["report"], right["report"]
    for attr in ("step", "targets", "lr", "frozen", "initial", "predictions"):
        if a[attr] != b[attr]:
            raise ValueError(f"equivalence: {attr} mismatch")
    if not a["microbatches"]:
        raise ValueError("equivalence: missing microbatch evidence")
    for m, n in zip(a["microbatches"], b["microbatches"], strict=True):
        hashes = m["hashes"]
        if (
            hashes is None
            or hashes.keys() != {"frames", "fields", "ids", "labels", "allowed", "previous"}
            or hashes != n["hashes"]
            or m["windows"] != n["windows"]
            or m["targets"] != n["targets"]
        ):
            raise ValueError("equivalence: input, label or legal mask mismatch")
    if not all(
        isfinite(a[k]) and isfinite(b[k]) and isclose(a[k], b[k], abs_tol=1e-6, rel_tol=1e-5)
        for k in ("loss", "grad", "change")
    ):
        raise ValueError("equivalence: loss, gradient norm or update norm mismatch")
    x, y = left["state"], right["state"]
    rng_digest = fingerprint(x["random"])
    if (
        rng_digest != fingerprint(y["random"])
        or fingerprint(x["optimizer"]["param_groups"])
        != fingerprint(y["optimizer"]["param_groups"])
        or x["frozen"] != y["frozen"]
    ):
        raise ValueError("equivalence: optimizer grouping, frozen or random state mismatch")
    return _UpdateComparison(
        gradients=_compare_tensors(
            left["pre"], right["pre"], name="gradient", atol=1e-6, rtol=1e-5
        ),
        clipped=_compare_tensors(left["post"], right["post"], name="clipped", atol=1e-6, rtol=1e-5),
        weights=_compare_tensors(x["weights"], y["weights"], name="master", atol=1e-7, rtol=1e-6),
        adam=_compare_tensors(_adam(x), _adam(y), name="AdamW", atol=1e-7, rtol=1e-6),
        loss_abs=abs(a["loss"] - b["loss"]),
        random=rng_digest,
        raw_and_mask_equal=True,
        preprocessing_equal=True,
        denominator=a["targets"],
    )


def update(
    model: N1,
    optimizer: torch.optim.AdamW,
    settings: TrainingSettings,
    pool: FramePool,
    staging: Staging,
    episodes: Mapping[str, Episode],
    windows: Sequence[Window],
    *,
    scope: Literal["train", "synthetic"],
    step: int,
    guard: Callable[[], None],
    debit: Callable[[int], None],
    simple: bool = False,
    verify: bool = False,
) -> _UpdateResult:
    """Compute one registered update. Never debit a batch with no loss targets."""
    start = monotonic_ns()
    selections = tuple(windows)
    guard()
    if not selections:
        raise ValueError("empty training batch")
    group = optimizer.param_groups[0]
    if step == 1:
        if optimizer.state:
            raise ValueError("initial optimizer state is not empty")
    else:
        # Every parameter's moments were audited at the preceding update or restart.
        previous_step = optimizer.state.get(group["params"][0], {}).get("step")
        if previous_step is None or previous_step.item() != step - 1:
            raise ValueError("inconsistent master parameter or AdamW step")
    optimizer.zero_grad(set_to_none=True)
    meter = Meter()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    evidence: _UpdateEvidence = {}
    if verify:
        with meter.host("initial_audit"):
            start_state = training_state(model, optimizer)
            frozen = start_state["frozen"]
            initial = fingerprint(start_state)
            del start_state
    else:
        frozen = buffer_digest(model)
        initial = None
    compute_begin = monotonic_ns()
    data = _microbatches(
        model,
        settings,
        pool,
        staging,
        episodes,
        selections,
        meter,
        scope,
        train=True,
        simple=simple,
        verify=verify,
        guard=guard,
    )
    compute_end = monotonic_ns()
    training_peak = torch.cuda.max_memory_allocated()
    with meter.host("gradient_audit"):
        grads = _gradients(model)
        norms = _norms(grads)
        by_module = _by_module(norms)
        if step == 1 and not all(row["nonzero"] for row in by_module.values()):
            raise ValueError("no real gradient in a required module")
        if verify:
            evidence["pre"] = cpu_copy(grads)
        norm = float(
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), settings.clip_norm, error_if_nonfinite=True, foreach=False
            ).item()
        )
        if not isclose(norm, sqrt(sum(n * n for n in norms.values())), abs_tol=1e-6, rel_tol=1e-5):
            raise ValueError("gradient accumulation norm mismatch")
        if verify:
            evidence["post"] = cpu_copy(grads)
        clipped = sqrt(sum(n * n for n in _norms(grads).values()))
        if clipped > settings.clip_norm * (1 + 1e-5):
            raise ValueError("invalid global gradient clipping")
    with meter.device("copy_before"):
        before = {k: p.detach().clone() for k, p in model.named_parameters()}
        meter.bytes["device_before"] = sum(p.numel() * p.element_size() for p in before.values())
    guard()
    group["lr"] = learning_rate(settings, step)
    debit(step)
    with meter.device("adam"):
        optimizer.step()
    with meter.host("parameter_audit"):
        changed = _norms({name: p.detach() - before[name] for name, p in model.named_parameters()})
        del before
        delta = _by_module(changed)
        if step == 1 and not all(row["nonzero"] for row in delta.values()):
            raise ValueError("no real parameter change in a required module")
        moments = _moments(model, optimizer, step)
    if verify:
        with meter.host("state_audit"):
            evidence["state"] = training_state(model, optimizer)
            final_frozen = evidence["state"]["frozen"]
    else:
        final_frozen = buffer_digest(model)
    if final_frozen != frozen:
        raise ValueError("unexpected frozen buffer change")
    costs = meter.finish()
    report = _UpdateReport(
        **data,
        step=step,
        lr=group["lr"],
        grad=norm,
        clipped=clipped,
        change=sqrt(sum(x * x for x in changed.values())),
        gradient_by_module=by_module,
        delta_by_module=delta,
        gradients=norms,
        deltas=changed,
        moment_norms=moments,
        optimizer_step=step,
        frozen=frozen,
        initial=initial,
        predictions=digest([x["predictions"] for x in data["microbatches"]]),
        allocated_before=base,
        forward_backward_peak=training_peak,
        peak_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
        costs=costs,
        begin_ns=start,
        compute_begin_ns=compute_begin,
        compute_end_ns=compute_end,
        end_ns=monotonic_ns(),
    )
    guard()
    return _UpdateResult(report=report, **evidence)
