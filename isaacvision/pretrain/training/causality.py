"""Direct comparisons of online, batched, delayed and counterfactual public prefixes."""

from collections.abc import Callable, Mapping, Sequence
from hashlib import sha256
from typing import Any, Literal

import numpy as np
import torch
from numpy.typing import NDArray

from isaacvision.models.worldtoken.actions import MASKS
from isaacvision.models.worldtoken.actor import step_logits
from isaacvision.models.worldtoken.features import goal_vector, timed_goal
from isaacvision.models.worldtoken.history import Prefix, counters
from isaacvision.models.worldtoken.n1 import N1
from isaacvision.models.worldtoken.spec import FEATURES, HISTORY

from ..data.packing import SPAN, Episode, Staging
from ..data.pool import FramePool
from ..data.windows import Window
from .device import Meter, forward, transfer
from .weights import TrainingSettings

_COIN = {"verb": "pickup", "object": "coin"}
_KEY = {"verb": "pickup", "object": "key"}
_ATOL = 0.0625
_RTOL = 0.02
_RELATIVE_RMS = 0.025


def _close(left: torch.Tensor, right: torch.Tensor, position: str) -> tuple[float, float]:
    delta = (left - right).abs()
    maximum = float(delta.max().item())
    error = float((delta.norm() / left.norm().clamp_min(1e-6)).item())
    if not torch.allclose(left, right, atol=_ATOL, rtol=_RTOL) or error > _RELATIVE_RMS:
        raise ValueError(
            f"first inconsistent prefix {position}: max={maximum} relative_rms={error}"
        )
    return maximum, error


def _equal(left: torch.Tensor, right: torch.Tensor, name: str) -> None:
    if not torch.equal(left, right) or not torch.isfinite(left).all():
        raise ValueError(f"current output changed under {name}")


def _late_goal(task: dict[str, str], slots: int) -> NDArray[np.float32]:
    """Exercise the deployment gate as well as the withheld feature encoding."""
    prefix = Prefix(task, (0, 8), slots, evidence_ns=1, ready_ns=3)
    try:
        prefix.fields((0, 1, 0), (True,) * 3, 2)
    except ValueError:
        if not prefix.closed:
            raise
    else:
        raise ValueError("late goal admitted by the deployed policy")
    return timed_goal(task, evidence_ns=1, ready_ns=3, decision_ns=2)[0]


def _test_goal(model: N1, fields: NDArray[np.float32]) -> tuple[list[NDArray[np.float32]], float]:
    coin, key, empty = [goal_vector(goal) for goal in (_COIN, _KEY, {"empty": True})]
    late = [_late_goal(task, model.slots) for task in (_COIN, _KEY)]
    absent = goal_vector(_COIN, ready=False)
    expired = goal_vector(_COIN, expired=True)
    if (
        not np.array_equal(late[0], late[1])
        or not np.array_equal(late[0], absent)
        or len({a.tobytes() for a in (coin, key, empty, expired, absent)}) != 5
    ):
        raise ValueError("late, empty or expired goals collide or reveal content")
    history = []
    # Encode the same frame with two available conditions and without an instruction.
    vectors = np.stack([coin, key, empty, absent, *late])
    for vector in vectors:
        row = fields.copy()
        row[-FEATURES:] = vector
        history.append(row)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        projected = model.goal(torch.from_numpy(vectors).to("cuda")).float()
    distance = float((projected[0] - projected[1]).norm().item())
    if not np.isfinite(distance) or distance <= 0:
        raise ValueError("disconnected or collapsed goal projection")
    return history, distance


def _replay(
    model: N1,
    pool: FramePool,
    episode: Episode,
    sample: Mapping[str, Any],
    window: Window,
    tokens: torch.Tensor,
    logits: torch.Tensor,
    guard: Callable[[], None],
) -> tuple[list[tuple[float, float]], list[tuple[float, float]], int, torch.Tensor]:
    """Regenerate deployment features from the actual beginning, including pre-window holds."""
    errors, tokens_error = [], []
    if episode.scope == "synthetic":
        evidence, ready, deadlines = 1, 2, range(3, len(episode) + 3)
    else:
        evidence, ready, deadlines = sample["evidence_ns"], sample["ready_ns"], sample["deadlines"]
    replay = Prefix(
        sample["goal"], sample["allowed"], model.slots, evidence_ns=evidence, ready_ns=ready
    )
    if not np.array_equal(replay.mask, episode.allowed) or len(sample["steps"]) != len(episode):
        raise ValueError("different online permissions or segment length")
    first: torch.Tensor
    longest = 0
    for i in range(window.stop):
        guard()
        item = sample["steps"][i]
        fields = replay.fields(item["counts"], item["valid"], deadlines[i])
        longest = max(longest, *replay.held)
        spot = f"{window.key}@{i}"
        if (
            replay.held != item["held"]
            or replay.previous != item["previous"]
            or item["label"] != episode.labels[i]
            or not np.array_equal(fields, episode.fields[i])
        ):
            raise ValueError(f"online inputs differ at {spot}")
        with pool.read(episode.ticket, i, i + 1, decisions=len(episode)) as frames:
            rgb = frames[0].copy()
        current, replay.tokens = step_logits(model, rgb, fields, replay.tokens)
        if i == 0:
            first = current
        if i >= window.context:
            tokens_error.append(_close(tokens[i - window.context], replay.tokens[-1][0], spot))
        if i >= window.start:
            errors.append(_close(logits[0, HISTORY - window.stop + i], current, spot))
        replay.confirm(MASKS[item["label"]])
        if len(replay.tokens) != min(i + 1, HISTORY - 1):
            raise ValueError(f"wrong token history at {spot}")
    replay.close()
    if replay.tokens or replay.previous or any(replay.held) or not replay.closed:
        raise ValueError("segment did not clear prior history")

    # Pass alternate annotations through the same whitelist as online control.
    initial = sample["steps"][0]
    row = dict(
        public=dict(zip(("coins", "bombs", "keys"), initial["counts"], strict=True)),
        valid=initial["valid"],
        text="changed",
        scene="other",
        audit={"hidden": True},
    )
    new = Prefix(
        sample["goal"], sample["allowed"], model.slots, evidence_ns=evidence, ready_ns=ready
    )
    fields = new.fields(*counters(row), deadlines[0])
    with pool.read(episode.ticket, 0, 1, decisions=len(episode)) as frames:
        image = frames[0].copy()
    repeated, new.tokens = step_logits(model, image, fields, new.tokens)
    _equal(first, repeated, "private metadata substitution after segment reset")
    new.close()
    return errors, tokens_error, longest, first


@torch.inference_mode()
def check_prefixes(
    model: N1,
    settings: TrainingSettings,
    pool: FramePool,
    staging: Staging,
    episodes: Mapping[str, Episode],
    windows: Sequence[Window],
    *,
    samples: Mapping[str, Mapping[str, Any]],
    scope: Literal["train", "synthetic", "debug"],
    guard: Callable[[], None],
):
    """Use actual carried history and compare all 720 logits, including illegal ones."""
    meter = Meter()
    rows, maximum, relative = [], 0.0, 0.0
    for window in windows:
        guard()
        batch = staging.gather(pool, episodes, (window,), scope=scope)
        rgb, fields, ids, labels, allowed = transfer(batch, staging, meter, simple=False)
        n, length = len(batch.frames), len(window)
        if length < 2:
            raise ValueError("prefix check requires multiple real observations")
        chunk = settings.microbatch * HISTORY
        logits, tokens = forward(model, rgb, fields, ids, meter, chunk=chunk)
        errors, tokens_error, longest, original = _replay(
            model, pool, episodes[window.key], samples[window.key], window, tokens, logits, guard
        )
        maximum = max(maximum, max(e[0] for e in errors))
        relative = max(relative, max(e[1] for e in errors))

        # Hold all history through the middle decision fixed, then replace
        # every subsequent observation, including held history and condition.
        split = n - length + (length - 1) // 2
        index = HISTORY - n + split
        changed_rgb = rgb.clone()
        changed_rgb[split + 1 :] = 255 - changed_rgb[split + 1 :]
        changed_fields = fields.clone()
        changed_fields[split + 1 :] = 0
        later, changed_tokens = forward(model, changed_rgb, changed_fields, ids, meter, chunk=chunk)
        _equal(logits[:, : index + 1], later[:, : index + 1], "future replacement")
        if torch.equal(tokens[split + 1 :], changed_tokens[split + 1 :]):
            raise ValueError("future intervention had no effect on any changed token")
        # Repack an alternative legal label while keeping its source and all
        # earlier decisions fixed. Neither the label nor approval metadata
        # is accepted by the model interface.
        alternatives = np.flatnonzero(batch.allowed[0])
        current_label = int(batch.labels[0, index])
        batch.labels[0, index] = next(i for i in alternatives if i != current_label)
        test_rgb, test_fields, test_ids, other_labels, permitted = transfer(
            batch, staging, meter, simple=False
        )
        if torch.equal(labels, other_labels) or not torch.equal(allowed, permitted):
            raise ValueError("invalid current-label intervention")
        alternate, _ = forward(model, test_rgb, test_fields, test_ids, meter, chunk=chunk)
        _equal(logits, alternate, "current label substitution")

        cases, distance = _test_goal(model, batch.fields[0])
        outputs = [step_logits(model, batch.frames[0], values, [])[0] for values in cases]
        _equal(outputs[3], outputs[4], "late coin command")
        _equal(outputs[3], outputs[5], "late key command")
        # The absent and late cases were checked by the exact comparisons.
        if not torch.isfinite(torch.stack(outputs[:3])).all():
            raise FloatingPointError("nonfinite goal intervention")
        if samples[window.key]["goal"] in (_COIN, _KEY, {"empty": True}):
            selected = (_COIN, _KEY, {"empty": True}).index(samples[window.key]["goal"])
            if window.context == 0:
                _equal(original, outputs[selected], "repacking the original goal")
        rows.append(
            dict(
                key=window.key,
                start=window.start,
                stop=window.stop,
                context=window.context,
                decisions=len(errors),
                full_span=SPAN,
                frames=n,
                replayed_from_start=window.stop,
                receipt_clocks=scope != "synthetic",
                longest_hold=longest,
                test_position=window.context + split,
                max_token_error=max(e[0] for e in tokens_error),
                max_logit_error=max(e[0] for e in errors),
                max_relative_error=max(e[1] for e in errors),
                projected_goal_distance=distance,
                goal_logit_distance=float((outputs[0] - outputs[1]).norm().item()),
                initial_output=sha256(original.cpu().numpy().tobytes()).hexdigest(),
                empty_finite=True,
                future_unchanged=True,
                label_unchanged=True,
                late_unchanged=True,
                hidden_unchanged=True,
                reset_equal=True,
            )
        )
    return dict(
        windows=rows,
        max_abs=maximum,
        max_relative_rms=relative,
        atol=_ATOL,
        rtol=_RTOL,
        relative_rms_limit=_RELATIVE_RMS,
        costs=meter.finish(),
    )
