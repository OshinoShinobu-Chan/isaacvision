"""Exercise the shared inference API without a game, teacher or training run."""

from hashlib import sha256
from importlib.util import find_spec
from types import SimpleNamespace

import numpy as np
import pytest

from isaacvision.models.worldtoken.actions import CLASSES, MASKS

__test__ = find_spec("torch") is not None


def test_choose_breaks_ties_in_model_order_and_hashes_all_scores():
    from isaacvision.models.worldtoken.actor import choose

    scores = np.zeros(len(MASKS), dtype=np.float32)
    scores[CLASSES[8]] = 10
    scores[CLASSES[1]] = scores[CLASSES[2]] = 1
    mask = np.isin(MASKS, (0, 1, 2))
    decision = choose(scores, mask)
    assert decision == {
        "category": CLASSES[1],
        "suggested": 1,
        "legal_logits": [0, 1, 1],
        "logits": sha256(scores.tobytes()).hexdigest(),
    }
    scores[CLASSES[8]] = np.inf
    with pytest.raises(ValueError, match="scores"):
        choose(scores, mask)


def test_actor_closes_on_a_wrong_receipt(monkeypatch):
    import torch

    from isaacvision.models.worldtoken import actor

    model = SimpleNamespace(slots=4)
    scores = torch.zeros(len(MASKS))
    scores[CLASSES[8]] = 1
    monkeypatch.setattr(actor, "step_logits", lambda *_: (scores, [object()]))
    policy = actor.Actor(
        model, {"verb": "pickup", "object": "coin"}, (0, 8), evidence_ns=1, ready_ns=2
    )
    assert policy.decide(None, [0, 1, 0], [True] * 3, 3)["suggested"] == 8
    with pytest.raises(ValueError, match="acknowledged"):
        policy.accept(0)
    assert policy.prefix.closed and not policy.prefix.tokens and policy.pending is None
