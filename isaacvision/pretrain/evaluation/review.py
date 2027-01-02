"""Verify a policy-only chronology, including unpaired room and natural end boundaries."""

import re
from hashlib import sha256
from math import isfinite
from typing import TypeGuard

from isaacvision.gym.bridge.protocol import (
    check_arrival,
    check_departure,
    held_mask,
    recorded_frame,
)
from isaacvision.models.worldtoken.actions import CLASSES, advance
from isaacvision.models.worldtoken.features import decision_fields, goal_vector
from isaacvision.models.worldtoken.history import counters
from isaacvision.models.worldtoken.spec import HISTORY

from ..runtime.artifacts import canonical, digest
from . import replay
from .live import Scorer


def _next_segment(origin):
    prefix = f"{origin['instance']}:{origin['state']['run']}"
    if origin["segment"] == prefix:
        return f"{prefix}:1"
    part = origin["segment"].removeprefix(prefix + ":")
    if not re.fullmatch(r"[1-9][0-9]*", part) or origin["segment"] != f"{prefix}:{part}":
        raise ValueError("malformed native source segment")
    return f"{prefix}:{int(part) + 1}"


def boundary_reason(before: dict, info: dict, key: int, decision_end: int) -> str:
    """Require an actual native boundary. A stale image or a truncation is never a receipt."""
    origin = before["info"]
    old = origin["state"]
    if (
        info["truncated"] is not False
        or info["paired"] is not False
        or info["valid"] is not False
        or any(type(v) is not int for k, v in info.items() if k.endswith("_ns"))
        or any(type(info[k]) is not int for k in ("source_tick", "source_present"))
        or any(info[k] != origin[k] for k in ("instance", "segment"))
        or any(
            type(info[k]) is not int or info[k] != key
            for k in ("proposed", "selected", "dispatched")
        )
        or info["source_ready_ns"] != origin["ready_ns"]
        or info["source_tick"] != old["tick"]
        or info["source_present"] != old["present"]
        or not decision_end <= info["selected_ns"] <= info["dispatched_ns"] <= info["response_ns"]
    ):
        raise ValueError("unverified or interrupted policy boundary")
    edge = None
    if "departure" in info:
        edge = recorded_frame(info["departure"], old["seed"], "departure")
        check_departure(old, edge, key)
    if info["terminated"] is True:
        if (
            info["kind"] != "close"
            or info.get("reason") not in ("death", "ending")
            or info["at_ns"] < info["response_ns"]
            or any(k in info for k in ("state", "ready_ns", "received", "transition"))
            or ("released_ns" in info) != (edge is not None or "dying_tick" in info)
            # A neutral command and its acknowledgement separate these timestamps.
            or "released_ns" in info
            and not info["response_ns"] <= info["released_ns"] < info["at_ns"]
            or "dying_tick" in info
            and (
                edge is not None
                or info["reason"] != "death"
                or type(info["dying_tick"]) is not int
                or info["dying_tick"] != old["tick"] + 1
            )
        ):
            raise ValueError("invalid natural policy terminal")
        return info["reason"]
    after = recorded_frame(info["state"], old["seed"])
    if (
        info["kind"] != "step"
        or info["terminated"] is not False
        or edge is None
        or (after["run"], after["step"], after["tick"])
        != (edge["run"], edge["step"], edge["tick"] + 1)
        or not info["response_ns"] <= info["released_ns"] <= info["arrival_ns"] <= info["ready_ns"]
        or info["next_segment"] != _next_segment(origin)
        or info["paused"] is not False
        or info["training_eligible"] is not False
        or any(
            type(info[k]) is not int or not -1 <= info[k] < 8 for k in ("leave_slot", "enter_slot")
        )
        or type(info["room_present"]) is not int
        or info["level_present"] is not None
        and type(info["level_present"]) is not int
        or info["received"] is not None
        and type(info["received"]) is not int
        or info["received"] != (held_mask(edge) if edge["queried"] else None)
        or type(info["intervening_renders"]) is not int
        or info["intervening_renders"] != after["present"] - old["present"] - 1
    ):
        raise ValueError("unconfirmed room or level boundary")
    kind = check_arrival(
        edge,
        after,
        info["room_present"],
        info["level_present"],
        info["leave_slot"],
        info["enter_slot"],
    )
    if info["transition"] != kind:
        raise ValueError("wrong native transition")
    return kind


def _finite_logits(values: object, count: int) -> TypeGuard[list[float]]:
    return (
        type(values) is list
        and len(values) == count
        and all(type(value) is float and isfinite(value) for value in values)
    )


def _verify_decision(
    decision,
    before,
    condition,
    allowed: tuple[int, ...],
    slots: int,
    previous: int,
    held: list[int],
    depth: int,
) -> None:
    """Rebuild actual input bytes, permissions and first-maximum selection independently."""
    fields = decision_fields(*counters(before), previous, held, slots, condition)
    scores = decision["legal_logits"]
    if (
        decision["features"] != sha256(fields.tobytes()).hexdigest()
        or canonical((decision["depth"], decision["previous"], decision["held"]))
        != canonical((min(depth, HISTORY), previous, held))
        or not _finite_logits(scores, len(allowed))
        or type(decision["logits"]) is not str
        or not re.fullmatch("[0-9a-f]{64}", decision["logits"])
    ):
        raise ValueError("mismatched policy history, features, logits or clock")
    raw = allowed[scores.index(max(scores))]
    if (
        decision["suggested"] != raw
        or type(decision["category"]) is not int
        or decision["category"] != CLASSES[raw]
    ):
        raise ValueError("policy action is not the first legal maximum")


def check_policy(config, trace: dict, actor: dict, scorer: Scorer, rows: list[dict]) -> None:
    """Confirm the actor, its decisions and any final native boundary before settlement."""
    trial = scorer.trial
    turns = trace["decisions"]
    boundary = trace["boundary"]
    count = len(turns)
    charged = count + int(boundary is not None)
    if (
        trial.partition not in ("preview", "policy")
        or trace["kind"] != "policy"
        or trace["training_eligible"] is not False
        or any(k in trace for k in ("teacher", "snapshots", "approval", "projection"))
        or trace["actor"] != digest(actor)
    ):
        raise ValueError("unauthorized or mixed policy trace")
    reason = "limit"
    if boundary is not None:
        info = boundary["info"]
        key, end = replay.check_proposal(boundary["decision"], rows[-1], trace["goal_ready_ns"])
        reason = boundary_reason(rows[-1], info, key, end)
    if trace["stop"] != reason:
        raise ValueError("wrong policy stopping reason")
    # The goal is fixed for this trace; each proposal has its own checked deadline.
    condition = goal_vector(scorer.case.public_goal)
    previous, held = 0, [0] * 12
    for i, row in enumerate(rows[:charged]):
        action = turns[i] if i < count else boundary["decision"]
        _verify_decision(
            action,
            row,
            condition,
            scorer.allowed,
            config.pretrain.auxiliary_slots,
            previous,
            held,
            i + 1,
        )
        if i < count:
            previous = rows[i + 1]["info"]["received"]
            held = advance(held, previous)


def policy_score(scorer: Scorer, rows: list[dict]) -> dict:
    """Score confirmed task draws; an immediate boundary provides no ordinary receipt."""
    if len(rows) > 1:
        return scorer.score(rows)
    return dict(
        success=False,
        completed=None,
        steps=0,
        timeout=False,
        events=[],
        mistakes=0,
        recovery=None,
        metrics={},
        reason="boundary_without_receipt",
    )


def diagnostics(trial, trace):
    """Keep task completion separate from release, later pickup and unsettled notices."""
    rows = trace["records"][len(trial.setup) :]
    presses = [row["info"]["received"] for row in rows[1:]]
    cards = [row["info"]["state"]["card"] for row in rows]
    actions = trace["decisions"][:]
    if trace["boundary"] is not None:
        actions.append(trace["boundary"]["decision"])
    return dict(
        attempts=len(actions),
        paired=len(presses),
        stop=trace["stop"],
        final_neutral=bool(presses and presses[-1] == 0),
        released=sum(bool(a and not b) for a, b in zip(presses[:-1], presses[1:], strict=True)),
        card_recollected=any(not a and b for a, b in zip(cards[:-1], cards[1:], strict=True)),
        unsettled_enemy_notices=sum(
            n["amount"] > 0 and n["target_type"] == 12 for n in rows[-1]["audit"]["notices"]
        ),
        latency_ns=[entry["end_ns"] - entry["begin_ns"] for entry in actions],
        nonzero_actions=sum(entry["suggested"] != 0 for entry in actions),
        first_ns=actions[0]["begin_ns"],
        last_ns=(
            rows[-1]["checked_ns"]
            if trace["boundary"] is None
            else trace["boundary"]["info"]["response_ns"]
        ),
    )
