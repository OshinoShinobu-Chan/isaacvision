"""Online N1 inference from the current RGB, public counts and acknowledged key history."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from hashlib import sha256

import numpy as np
import torch
from numpy.typing import NDArray
from torch.nn import functional as F

from .actions import MASKS
from .history import Prefix
from .n1 import N1, encode, preprocess
from .spec import HISTORY


@torch.inference_mode()
def step_logits(
    model: N1, rgb: NDArray[np.uint8], fields: NDArray[np.float32], history: Sequence[torch.Tensor]
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Encode one new observation. The caller controls the precise lifetime of its history."""
    # Neither the model nor a CUDA stream borrows the host image after this call.
    image = torch.from_numpy(rgb).to("cuda")
    features = torch.from_numpy(fields).to("cuda")
    pixels = preprocess(image[None])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        current = encode(model, pixels, features[None])
        selected = [*history, current]
        offset = HISTORY - len(selected)
        tokens = F.pad(torch.cat(selected, dim=0), (0, 0, offset, 0))[None]
        valid = torch.arange(HISTORY, device="cuda")[None] >= offset
        logits = model.next_logits(tokens, valid)[0]
    return logits, selected[-(HISTORY - 1) :]


def choose(scores: NDArray[np.float32], mask: NDArray[np.bool_]) -> dict:
    """Choose the first highest-scoring authorized class, preserving evidence of ties."""
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite policy scores")
    indices = np.flatnonzero(mask)
    values = scores[indices]
    index = int(indices[np.argmax(values)])
    return dict(
        suggested=MASKS[index],
        category=index,
        legal_logits=values.tolist(),
        logits=sha256(scores.tobytes()).hexdigest(),
    )


class Actor:
    """Run one fixed snapshot on exactly one admitted task segment.

    Notes:
        Instantiate from public data after the opening check. A second
        decision requires a matching actual receipt. Termination, transition,
        time expiry, reset or a snapshot change discards the entire actor.

    Attributes:
        model (N1): Evaluation-only, read-only deployment replica.
        prefix (Prefix): This task's public goal, authorized keys and actual history.
        pending (int | None): Proposed raw key, awaiting its actual receipt.
    """

    def __init__(
        self,
        model: N1,
        goal: Mapping[str, object],
        allowed: Sequence[int],
        *,
        evidence_ns: int,
        ready_ns: int,
    ) -> None:
        self.model = model
        self.prefix = Prefix(goal, allowed, model.slots, evidence_ns=evidence_ns, ready_ns=ready_ns)
        self.pending: int | None = None

    def decide(
        self,
        rgb: NDArray[np.uint8],
        counts: Sequence[int | None],
        valid: Sequence[bool],
        now_ns: int,
    ) -> dict:
        prefix = self.prefix
        fields = prefix.fields(counts, valid, now_ns)
        depth = len(prefix.tokens) + 1
        scores, prefix.tokens = step_logits(self.model, rgb, fields, prefix.tokens)
        output = choose(scores.cpu().numpy(), prefix.mask)
        self.pending = output["suggested"]
        return dict(
            output,
            depth=depth,
            previous=prefix.previous,
            held=prefix.held.copy(),
            features=sha256(fields.tobytes()).hexdigest(),
        )

    def accept(self, received: int) -> None:
        if received != self.pending:
            self.close()
            raise ValueError("policy action was not acknowledged")
        self.prefix.confirm(received)
        self.pending = None

    def close(self) -> None:
        self.prefix.close()
        self.pending = None
