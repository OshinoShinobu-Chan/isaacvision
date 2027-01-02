"""Blocking compact transfers, causal window reconstruction and supervised losses."""

from collections import Counter, defaultdict
from collections.abc import Generator
from contextlib import contextmanager
from time import monotonic

import numpy as np
import torch
from numpy.typing import NDArray
from torch.nn import functional as F

from isaacvision.models.worldtoken.n1 import N1, encode, preprocess
from isaacvision.models.worldtoken.spec import PADDED

from ..data.packing import IGNORE, Packed, Staging


class Meter:
    """Collect CPU costs, CUDA event intervals and explicit byte counts.

    Notes:
        Device timings share the current stream. Synchronize at measurement
        boundaries, never by retaining a device pointer into the host pool.
        Byte counts describe explicit API operands, not physical DRAM traffic.

    Attributes:
        seconds (dict): Elapsed seconds per named host or device section.
        calls (Counter): Count of measurements in each section.
        bytes (Counter): Explicit logical payload sizes or copy sizes.
        events (dict): Pairs of pending device events, cleared on flush.
    """

    def __init__(self) -> None:
        self.seconds: defaultdict[str, float] = defaultdict(float)
        self.calls: Counter[str] = Counter()
        self.bytes: Counter[str] = Counter()
        self.events: defaultdict[str, list[tuple[torch.cuda.Event, torch.cuda.Event]]] = (
            defaultdict(list)
        )

    @contextmanager
    def host(self, name: str) -> Generator[None, None, None]:
        start = monotonic()
        try:
            yield
        finally:
            self.seconds[name] += monotonic() - start
            self.calls[name] += 1

    @contextmanager
    def device(self, name: str) -> Generator[None, None, None]:
        first, last = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        first.record()
        try:
            yield
        finally:
            last.record()
            self.events[name].append((first, last))
            self.calls[name] += 1

    def finish(self) -> dict[str, dict[str, float] | dict[str, int]]:
        with self.host("sync"):
            torch.cuda.synchronize()
        for name, spans in self.events.items():
            self.seconds[name] += sum(a.elapsed_time(b) for a, b in spans) / 1000
        self.events.clear()
        return dict(seconds=dict(self.seconds), calls=dict(self.calls), bytes=dict(self.bytes))


def transfer(
    batch: Packed, staging: Staging, meter: Meter, *, simple: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Copy the gathered batch before staging is reused, returning independent CUDA tensors."""
    arrays = (batch.fields, batch.ids, batch.labels, batch.allowed)
    with meter.host("combine"):
        if not simple:
            small = staging.combine(batch)
    with meter.host("h2d"):
        rgb = torch.from_numpy(batch.frames).to("cuda")
        if simple:
            parts = [torch.from_numpy(a).to("cuda") for a in arrays]
        else:
            data = torch.from_numpy(small).to("cuda")
            views = data.split([a.size for a in arrays])
            parts = [v.view(a.shape) for v, a in zip(views, arrays, strict=True)]
    meter.calls["transfers"] += 5 if simple else 2
    meter.bytes["h2d_rgb"] += batch.frames.nbytes
    meter.bytes["h2d_small"] += sum(a.nbytes for a in arrays)
    meter.bytes["host_gather"] += batch.frames.nbytes + batch.fields.nbytes
    meter.bytes["target_rgb"] += sum(map(len, batch.windows)) * int(np.prod(batch.frames.shape[1:]))
    fields, ids, labels, allowed = parts
    return rgb, fields, ids.long(), labels.long(), allowed.bool()


def forward(
    model: N1,
    rgb: torch.Tensor,
    fields: torch.Tensor,
    ids: torch.Tensor,
    meter: Meter,
    *,
    chunk: int,
    simple: bool = False,
    compare: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode each compact draw once per window, then reconstruct its exact causal past."""
    tokens = []
    for i in range(0, len(rgb), chunk):
        frame, observations = rgb[i : i + chunk], fields[i : i + chunk]
        with meter.device("preprocess"):
            pixels = preprocess(frame, reference=simple)
        meter.bytes["normalized_rearranged"] += len(frame) * 3 * PADDED[0] * PADDED[1] * 4
        if compare:
            with meter.device("preprocess_check"):
                other = preprocess(frame, reference=not simple)
                if not torch.equal(pixels, other):
                    raise ValueError("independent normalization or 2x2 tile order differs")
                del other
        with meter.device("encoder"), torch.autocast("cuda", dtype=torch.bfloat16):
            tokens.append(encode(model, pixels, observations))
    with meter.device("temporal"), torch.autocast("cuda", dtype=torch.bfloat16):
        compact = torch.cat(tokens, dim=0)
        padded = F.pad(compact, (0, 0, 1, 0))
        z = padded.index_select(0, ids.flatten()).reshape(*ids.shape, -1)
        logits = model(z, ids > 0)
    return logits, compact


def loss_sum(logits: torch.Tensor, labels: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
    """Mask the classifier outside the policy, with no padded positions in the sum."""
    # CUDA's reduced NLLLoss may reject deterministic execution. Gather the
    # observed log probabilities explicitly. Class 0 is always authorized.
    legal = logits.float().masked_fill(~allowed[:, None, :], -torch.inf)
    selected = F.log_softmax(legal, dim=-1).gather(-1, labels.clamp_min(0).unsqueeze(-1))
    return -selected.squeeze(-1).masked_fill(labels == IGNORE, 0).sum()


def verify_outputs(
    raw: NDArray[np.float32], labels: NDArray[np.float32], allowed: NDArray[np.float32], loss: float
) -> tuple[np.ndarray[tuple[int, int], np.dtype[np.intp]], float]:
    """Independently check normalized cross entropy and class decisions in float64."""
    if not np.isfinite(raw).all():
        raise FloatingPointError("nonfinite classifier output")
    mask = labels != IGNORE
    if not mask.any():
        raise ValueError("empty loss batch")
    scores = np.where(allowed[:, None, :], raw, -np.inf).astype(np.float64)
    answers = scores[mask]
    truth = labels[mask].astype(np.int64)
    correct = answers[np.arange(len(answers)), truth]
    if not np.isfinite(correct).all():
        raise ValueError("target not in the public action set")
    if not np.isfinite(loss):
        raise FloatingPointError("nonfinite loss")
    expected = float((np.logaddexp.reduce(answers, axis=1) - correct).sum())
    if not np.isclose(loss, expected, atol=1e-5, rtol=2e-6):
        raise ValueError("inconsistent masked cross-entropy sum")
    return scores.argmax(-1), expected
