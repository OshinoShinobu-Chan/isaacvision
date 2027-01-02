"""Score the two public Ctrl tasks from checked J835 receipts."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from isaacvision.gym.bridge.actions import CTRL, MOVE_MASK

_CARD_ENTITY = (5, 300)
_PRIMARY_ICON_BY_ID = {34: "book", 105: "dice"}
_Slots = tuple[int, int, int, int]


def _slot_pair(state: Mapping[str, Any], player: Mapping[str, Any]) -> _Slots:
    return state["active"], player["reserve"], state["charge"], player["reserve_charge"]


def _ctrl_press_seen(state: Mapping[str, Any], edge: bool) -> bool:
    required = ("buttons", "pressed_queried", "pressed_received")
    if edge:
        required += ("triggered_queried", "triggered_received")
    return all(state[key] & CTRL for key in required)


def _count_duplicate_notices(records: list[dict]) -> int:
    duplicates = 0
    for record in records[1:]:
        seen: set[tuple[Any, ...]] = set()
        for notice in record["audit"]["notices"]:
            key = tuple(
                notice.get(k)
                for k in (
                    "tick",
                    "kind",
                    "target_type",
                    "target_variant",
                    "target_seed",
                    "source_type",
                    "source_seed",
                    "amount",
                )
            )
            if key in seen:
                duplicates += 1
            seen.add(key)
    return duplicates


def _new_card_entities(records: list[dict]) -> list[tuple[int, int, int]]:
    seen = {
        entity["init_seed"]
        for entity in records[0]["audit"]["entities"]
        if (entity["type"], entity["variant"]) == _CARD_ENTITY
    }
    new: list[tuple[int, int, int]] = []
    for step, record in enumerate(records[1:], 1):
        for entity in record["audit"]["entities"]:
            if (entity["type"], entity["variant"]) != _CARD_ENTITY or not entity["visible"]:
                continue
            seed = entity["init_seed"]
            if seed not in seen:
                new.append((step, seed, entity["subtype"]))
                seen.add(seed)
    return new


def _valid_visual_slot(active: int, icon: object) -> bool:
    expected = _PRIMARY_ICON_BY_ID.get(active)
    return expected is not None and icon == expected


def _valid_slot_swap(
    before: _Slots, after: _Slots, before_icon: object, after_icon: object
) -> bool:
    before_active, before_reserve, before_charge, before_reserve_charge = before
    after_active, after_reserve, after_charge, after_reserve_charge = after
    return (
        after_active == before_reserve
        and after_reserve == before_active
        and after_charge == before_reserve_charge
        and after_reserve_charge == before_charge
        and _valid_visual_slot(before_active, before_icon)
        and _valid_visual_slot(after_active, after_icon)
    )


def _directional_motion(previous: Mapping[str, Any], state: Mapping[str, Any], action: int) -> bool:
    requested = action & MOVE_MASK
    if (
        not requested
        or state["queried"] & requested != requested
        or state["received"] & requested != requested
    ):
        return False
    # JSON also permits integer spellings. Use IV2 precision before subtracting.
    dx = float(state["x"]) - float(previous["x"])
    dy = float(state["y"]) - float(previous["y"])
    vx, vy = state["vx"], state["vy"]
    checks = []
    if requested & 1:  # W
        checks.append(vy < -1e-6 or dy < -1e-6)
    if requested & 2:  # A
        checks.append(vx < -1e-6 or dx < -1e-6)
    if requested & 4:  # S
        checks.append(vy > 1e-6 or dy > 1e-6)
    if requested & 8:  # D
        checks.append(vx > 1e-6 or dx > 1e-6)
    return all(checks)


def _first_confirmed_motion(
    states: list[Mapping[str, Any]], actions: list[int], after_step: int
) -> int | None:
    for step in range(after_step + 1, len(states)):
        if _directional_motion(states[step - 1], states[step], actions[step - 1]):
            return step
    return None


def evaluate(case: str, records: list[dict]) -> dict:
    """Score switch_active or drop_card using checked J835 receipts."""
    states = [record["info"]["state"] for record in records]
    pixels = [record["pixels"] for record in records]
    acts = [record["info"]["received"] for record in records[1:]]
    slots = [
        _slot_pair(state, record["audit"]["player"])
        for state, record in zip(states, records, strict=False)
    ]
    if any(pixel["primary"] is None or type(pixel["card"]) is not bool for pixel in pixels):
        raise ValueError("missing_slot_pixels")
    if case == "drop_card" and (
        states[0]["card"] == 0
        or pixels[0].get("card") is not True
        or pixels[0].get("backpack") is not True
    ):
        raise ValueError("drop_card_not_present_at_start")

    edges: list[int] = []
    held_receipts: set[int] = set()
    release_receipts: set[int] = set()
    prior_down = False
    for step, action in enumerate(acts, 1):
        state = states[step]
        down = bool(action & CTRL)
        if down:
            edge = not prior_down
            if edge:
                edges.append(step)
            if _ctrl_press_seen(state, edge):
                held_receipts.add(step)
        elif not state["buttons"] & CTRL:
            release_receipts.add(step)
        prior_down = down
    edge_receipts = held_receipts.intersection(edges)

    events: list[dict] = []
    active_changes: list[int] = []
    valid_swaps: list[int] = []
    for step in range(1, len(slots)):
        before, after = slots[step - 1], slots[step]
        if before[0] != after[0]:
            active_changes.append(step)
            swapped = _valid_slot_swap(
                before, after, pixels[step - 1]["primary"], pixels[step]["primary"]
            )
            if swapped:
                valid_swaps.append(step)
            events.append(
                {
                    "kind": "active_switch",
                    "step": step,
                    "before": before[0],
                    "after": after[0],
                    "reserve_before": before[1],
                    "reserve_after": after[1],
                    "charge_before": before[2],
                    "charge_after": after[2],
                    "reserve_charge_before": before[3],
                    "reserve_charge_after": after[3],
                    "visual": swapped,
                }
            )

    card_losses = [
        step
        for step in range(1, len(states))
        if states[step]["card"] == 0 and states[step - 1]["card"] != 0
    ]
    ground_cards = _new_card_entities(records)
    for step, seed, subtype in ground_cards:
        events.append(
            {"kind": "card_drop", "step": step, "target": "card", "subtype": subtype, "seed": seed}
        )

    duplicate_notices = _count_duplicate_notices(records)
    first_edge = edges[0] if edges else None
    release_step = min(
        (step for step in release_receipts if first_edge is not None and step > first_edge),
        default=None,
    )
    hold_length = (release_step or len(acts) + 1) - first_edge if first_edge is not None else 0
    # The edge and the corresponding swap are one operation. A card loss and
    # the matching new ground entity are likewise a single independent event.
    extra_swaps = set(edges[1:]) | {step for step in active_changes if step != first_edge}
    drops = set(card_losses) | {n for n, _, _ in ground_cards}
    mistakes = len(extra_swaps) + max(0, len(drops) - int(case == "drop_card"))
    movement_step = (
        _first_confirmed_motion(states, acts, release_step) if release_step is not None else None
    )

    completed = recovery = None
    if case == "switch_active":
        card_kept = not ground_cards and all(
            state["card"] == states[0]["card"]
            and pixel.get("card") is True
            and pixel.get("backpack") is True
            for state, pixel in zip(states, pixels, strict=False)
        )
        if (
            first_edge is not None
            and len(edges) == len(active_changes) == 1
            and first_edge in edge_receipts
            and first_edge + 1 in release_receipts
            and valid_swaps == [first_edge]
            and card_kept
        ):
            completed = first_edge + 1
            if movement_step is not None:
                recovery = movement_step - first_edge
        release_delay = hold_length if release_step is not None else None
        failure_reason = "switch_not_single_clean_tap"
    else:
        drop_step = card_losses[0] if card_losses else None
        target_subtype = states[drop_step - 1]["card"] if drop_step is not None else None
        matching_ground = [item for item in ground_cards if item[2] == target_subtype]
        drop_entity = next((item for item in matching_ground if item[0] == drop_step), None)
        held_through = (
            first_edge is not None
            and drop_step is not None
            and drop_step > first_edge
            and set(range(first_edge, drop_step + 1)) <= held_receipts
        )
        visual_drop = (
            drop_step is not None
            and pixels[drop_step].get("card") is False
            and pixels[drop_step].get("backpack") is False
            and pixels[drop_step].get("primary") == pixels[drop_step - 1].get("primary")
            and _valid_visual_slot(slots[drop_step][0], pixels[drop_step]["primary"])
        )
        allowed_switch = not active_changes or (
            len(active_changes) == 1 and valid_swaps == [first_edge]
        )
        single_drop = (
            len(card_losses) == 1 and len(matching_ground) == 1 and drop_entity is not None
        )
        release_delay = None
        if drop_step is not None and release_step is not None and release_step > drop_step:
            release_delay = release_step - drop_step
            if movement_step is not None:
                recovery = movement_step - drop_step
                if (
                    len(edges) == 1
                    and held_through
                    and visual_drop
                    and single_drop
                    and allowed_switch
                ):
                    completed = movement_step
        failure_reason = "drop_card_evidence_incomplete"

    return {
        "success": completed is not None,
        "reason": "completed" if completed is not None else failure_reason,
        "completed": completed,
        "mistakes": mistakes,
        "recovery": recovery,
        "events": sorted(events, key=lambda event: event["step"]),
        "metrics": {
            "ctrl_press_edges": len(edges),
            "confirmed_ctrl_press_edges": len(edge_receipts),
            "active_changes": len(active_changes),
            "valid_slot_swaps": len(valid_swaps),
            "card_slot_losses": len(card_losses),
            "new_ground_cards": len(ground_cards),
            "duplicate_notices": duplicate_notices,
            "hold_length": hold_length,
            "release_delay": release_delay,
            "movement_step": movement_step,
            "release_step": release_step,
            "press_steps": edges,
        },
    }
