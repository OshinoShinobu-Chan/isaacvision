"""Observer snapshot summaries and post-command cross-validation."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Dict, List, Optional, Tuple

from .capabilities import operations
from .errors import ControllerError

_TRANSIENT_SPAWN_TYPES = {2, 4, 7, 8, 9, 1000}
_ALL_SCENE_CATEGORIES = [
    "enemies", "pickups", "bullets", "effects", "familiars", "bombs", "grid", "other",
]


def _canonical_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def snapshot_digest(snapshot: Dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(snapshot).encode("utf-8")).hexdigest()


def _player0(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    players = snapshot.get("players") or []
    if not players:
        return {}
    return players[0].get("player") or {}


def summarize_snapshot(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    entities = snapshot.get("entities") or []
    counts: Dict[str, int] = {}
    for ent in entities:
        kind = str(ent.get("kind") or "other")
        counts[kind] = counts.get(kind, 0) + 1
    p = _player0(snapshot)
    room = snapshot.get("room") or {}
    game = snapshot.get("game") or {}
    health = p.get("health") or {}
    resources = p.get("resources") or {}
    health_keys = (
        "hearts", "max_hearts", "soul_hearts", "black_hearts", "bone_hearts",
        "rotten_hearts", "broken_hearts", "golden_hearts", "eternal_hearts", "jar_hearts",
    )
    resource_keys = (
        "coins", "bombs", "keys", "golden_key", "golden_bomb",
        "giga_bombs", "soul_charges", "blood_charges", "poop_mana",
    )
    return {
        "stage": game.get("stage"),
        "room_index": game.get("room_index"),
        "room_shape": room.get("shape"),
        "room_type": room.get("type"),
        "entity_counts": dict(sorted(counts.items())),
        "grid_count": len(room.get("grid_entities") or []),
        "door_count": len(room.get("doors") or []),
        "player0": {
            "health": {k: health.get(k) for k in health_keys},
            "resources": {k: resources.get(k) for k in resource_keys},
            "collectible_count": p.get("collectible_count"),
            "active_items": [
                {
                    "slot": item.get("slot"),
                    "item_id": item.get("item_id"),
                    "charge": item.get("charge"),
                }
                for item in (p.get("active_items") or [])
            ],
            "trinkets": [
                {"slot": item.get("slot"), "trinket_type": item.get("trinket_type")}
                for item in (p.get("trinkets") or [])
            ],
            "pocket_slots": [
                {
                    "slot": item.get("slot"),
                    "card": item.get("card"),
                    "pill_color": item.get("pill_color"),
                }
                for item in (p.get("pocket_slots") or [])
            ],
        },
        "room_state": {
            "is_clear": room.get("is_clear"),
            "is_ambush_done": room.get("is_ambush_done"),
            "is_sacrifice_done": room.get("is_sacrifice_done"),
        },
    }


def snapshot_ref(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "session": snapshot.get("session"),
        "export_seq": snapshot.get("export_seq"),
        "frame": snapshot.get("frame"),
        "time_ms": snapshot.get("time_ms"),
        "export_reason": snapshot.get("export_reason"),
        "sha256": snapshot_digest(snapshot),
        "summary": summarize_snapshot(snapshot),
    }


def _check(
    checks: List[Dict[str, Any]],
    name: str,
    passed: bool,
    *,
    expected: Any = None,
    actual: Any = None,
    note: Optional[str] = None,
) -> None:
    item: Dict[str, Any] = {"name": name, "passed": bool(passed)}
    if expected is not None:
        item["expected"] = expected
    if actual is not None:
        item["actual"] = actual
    if note:
        item["note"] = note
    checks.append(item)


def _find_entity(snapshot: Dict[str, Any], ptr_hash: int) -> Optional[Dict[str, Any]]:
    for ent in snapshot.get("entities") or []:
        if ent.get("ptr_hash") == ptr_hash:
            return ent
    for player in snapshot.get("players") or []:
        if player.get("ptr_hash") == ptr_hash:
            return player
    return None


def _entity_pos(ent: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    pos = ent.get("position") or {}
    wx = pos.get("world_x")
    wy = pos.get("world_y")
    if isinstance(wx, (int, float)) and isinstance(wy, (int, float)):
        return float(wx), float(wy)
    return None


def _position_close(
    ent: Dict[str, Any], x: float, y: float, tolerance: float
) -> Tuple[bool, Any]:
    pos = _entity_pos(ent)
    if pos is None:
        return False, None
    actual = {"world_x": pos[0], "world_y": pos[1]}
    return math.hypot(pos[0] - x, pos[1] - y) <= tolerance, actual


def _door_by_slot(snapshot: Dict[str, Any], slot: int) -> Optional[Dict[str, Any]]:
    for door in (snapshot.get("room") or {}).get("doors") or []:
        if door.get("slot") == slot:
            return door
    return None


def _add_common_checks(
    checks: List[Dict[str, Any]],
    pre: Dict[str, Any],
    post: Dict[str, Any],
    response: Dict[str, Any],
) -> None:
    _check(
        checks,
        "response_ok",
        response.get("ok") is True and isinstance(response.get("data"), dict),
        expected=True,
        actual={"ok": response.get("ok"), "error_code": response.get("error_code")},
    )
    same_session = pre.get("session") == post.get("session")
    _check(
        checks,
        "observer_session_consistent",
        same_session,
        expected=pre.get("session"),
        actual=post.get("session"),
    )
    pre_seq = pre.get("export_seq")
    post_seq = post.get("export_seq")
    timeline_ok = (
        isinstance(pre_seq, (int, float))
        and isinstance(post_seq, (int, float))
        and post_seq > pre_seq
    )
    _check(
        checks,
        "observer_snapshot_advanced",
        timeline_ok,
        expected=f"> {pre_seq}",
        actual=post_seq,
    )


def _validate_ping(args, data, response, pre, post, checks) -> None:
    _check(checks, "pong", data.get("pong") is True, expected=True, actual=data.get("pong"))


def _validate_capabilities(args, data, response, pre, post, checks) -> None:
    expected = sorted(operations().keys())
    actual = data.get("operations")
    _check(
        checks,
        "runtime_capabilities_match_manifest",
        isinstance(actual, list) and sorted(actual) == expected,
        expected=expected,
        actual=sorted(actual) if isinstance(actual, list) else actual,
    )


def _validate_scene_clear(args, data, response, pre, post, checks) -> None:
    categories = args.get("categories") or list(_ALL_SCENE_CATEGORIES)
    expected_cats = sorted(categories)
    actual_cats = data.get("categories")
    _check(
        checks,
        "cleared_categories",
        isinstance(actual_cats, list) and sorted(actual_cats) == expected_cats,
        expected=expected_cats,
        actual=sorted(actual_cats) if isinstance(actual_cats, list) else actual_cats,
    )
    entities = post.get("entities") or []
    room = post.get("room") or {}
    grids = room.get("grid_entities") or []
    checks_by_cat = {
        "enemies": lambda: [
            e for e in entities if isinstance(e.get("type"), (int, float)) and 10 <= e["type"] < 1000
        ],
        "pickups": lambda: [e for e in entities if e.get("type") == 5],
        "bullets": lambda: [e for e in entities if e.get("type") in (2, 7, 8, 9)],
        "effects": lambda: [e for e in entities if e.get("type") == 1000],
        "familiars": lambda: [e for e in entities if e.get("type") == 3],
        "bombs": lambda: [e for e in entities if e.get("type") == 4],
        "other": lambda: [
            e
            for e in entities
            if not (
                e.get("type") == 3
                or e.get("type") == 4
                or e.get("type") == 5
                or e.get("type") in (2, 7, 8, 9)
                or e.get("type") == 1000
                or (isinstance(e.get("type"), (int, float)) and 10 <= e["type"] < 1000)
            )
        ],
        "grid": lambda: [g for g in grids if g.get("type") not in (15, 16)],
    }
    pre_effect_ptrs = {
        ent.get("ptr_hash") for ent in (pre.get("entities") or [])
        if ent.get("kind") == "effect" and ent.get("ptr_hash") is not None
    }
    for cat in expected_cats:
        if cat not in checks_by_cat:
            continue
        remaining = checks_by_cat[cat]()
        if cat == "effects":
            # Ambient/non-creep room effects may survive Remove() or respawn
            # during the snapshot interval.  Validate that player creeps are
            # gone and report any other remaining effects as notes.
            remaining_creeps = [
                ent for ent in remaining
                if isinstance(ent.get("effect"), dict)
                and ent["effect"].get("is_player_creep") is True
            ]
            pre_creep_ptrs = {
                ent.get("ptr_hash") for ent in (pre.get("entities") or [])
                if isinstance(ent.get("effect"), dict)
                and ent["effect"].get("is_player_creep") is True
                and ent.get("ptr_hash") is not None
            }
            lingering_creeps = [
                ent for ent in remaining_creeps
                if ent.get("ptr_hash") in pre_creep_ptrs
            ]
            _check(
                checks,
                "post_clear_effects",
                not remaining_creeps and not lingering_creeps,
                expected={"remaining_player_creeps": 0},
                actual={
                    "remaining_player_creeps": len(remaining_creeps),
                    "lingering_pre_creeps": len(lingering_creeps),
                    "other_effects": len(remaining) - len(remaining_creeps),
                },
            )
        else:
            _check(
                checks,
                f"post_clear_{cat}",
                not remaining,
                expected=0,
                actual=len(remaining),
            )


def _validate_spawn_entity(args, data, response, pre, post, checks) -> None:
    ptr = data.get("ptr_hash")
    _check(
        checks,
        "response_ptr_hash",
        isinstance(ptr, (int, float)),
        expected="integer ptr_hash",
        actual=ptr,
    )
    if not isinstance(ptr, (int, float)):
        return
    ent = _find_entity(post, int(ptr))
    etype = args.get("type")
    if ent is None:
        if etype in _TRANSIENT_SPAWN_TYPES:
            _check(
                checks,
                "spawned_entity_observed",
                True,
                note="transient entity expired before the next observer snapshot",
                expected={"ptr_hash": int(ptr)},
                actual=None,
            )
        else:
            _check(
                checks,
                "spawned_entity_observed",
                False,
                expected={"ptr_hash": int(ptr)},
                actual=None,
            )
        return
    _check(checks, "spawned_entity_observed", True, expected={"ptr_hash": int(ptr)},
           actual={"ptr_hash": ent.get("ptr_hash")})
    expected_ids = {
        "type": etype,
        "variant": args.get("variant", 0),
        "subtype": args.get("subtype", 0),
    }
    actual_ids = {
        "type": ent.get("type"),
        "variant": ent.get("variant"),
        "subtype": ent.get("subtype"),
    }
    _check(
        checks,
        "spawned_entity_identity",
        actual_ids == expected_ids,
        expected=expected_ids,
        actual=actual_ids,
    )
    if etype == 3 or (isinstance(etype, (int, float)) and 10 <= etype < 1000):
        tol = 120.0
    elif etype in (4, 7, 8):
        tol = 20.0
    elif etype in (2, 9):
        tol = 200.0
    elif etype == 5:
        tol = 5.0
    elif etype == 1000:
        tol = 30.0
    else:
        tol = 60.0
    ok_pos, actual_pos = _position_close(ent, float(args["x"]), float(args["y"]), tol)
    _check(
        checks,
        "spawned_entity_position",
        ok_pos,
        expected={"world_x": float(args["x"]), "world_y": float(args["y"]), "tolerance": tol},
        actual=actual_pos,
    )


def _validate_remove_entity(args, data, response, pre, post, checks) -> None:
    ptr = args["ptr_hash"]
    ent = _find_entity(post, int(ptr))
    gone = ent is None or ent.get("exists") is False
    _check(
        checks,
        "entity_removed_in_observer",
        gone,
        expected={"ptr_hash": int(ptr), "present": False},
        actual=None if ent is None else {
            "ptr_hash": ent.get("ptr_hash"),
            "exists": ent.get("exists"),
            "dead": ent.get("dead"),
        },
    )


def _validate_spawn_grid_entity(args, data, response, pre, post, checks) -> None:
    idx = args["grid_index"]
    found = None
    for grid in (post.get("room") or {}).get("grid_entities") or []:
        if grid.get("grid_index") == idx:
            found = grid
            break
    _check(
        checks,
        "grid_entity_present",
        found is not None,
        expected={"grid_index": idx},
        actual=None if found is None else {"grid_index": found.get("grid_index")},
    )
    if found is None:
        return
    expected = {
        "type": data.get("type"),
        "variant": data.get("variant"),
    }
    actual = {"type": found.get("type"), "variant": found.get("variant")}
    _check(
        checks,
        "grid_entity_identity",
        actual == expected and expected.get("type") == args["type"],
        expected={"requested_type": args["type"], "response": expected},
        actual=actual,
    )


def _validate_remove_grid_entity(args, data, response, pre, post, checks) -> None:
    idx = args["grid_index"]
    found = None
    for grid in (post.get("room") or {}).get("grid_entities") or []:
        if grid.get("grid_index") == idx:
            found = grid
            break
    _check(
        checks,
        "grid_entity_absent",
        found is None,
        expected={"grid_index": idx, "present": False},
        actual=None if found is None else {"grid_index": found.get("grid_index")},
    )


def _validate_move_entity(args, data, response, pre, post, checks) -> None:
    ptr = int(args["ptr_hash"])
    ent = _find_entity(post, ptr)
    if ent is None:
        _check(checks, "moved_entity_observed", False, expected={"ptr_hash": ptr}, actual=None)
        return
    _check(checks, "moved_entity_observed", True, expected={"ptr_hash": ptr},
           actual={"ptr_hash": ent.get("ptr_hash")})
    etype = ent.get("type")
    tol = 20.0 if etype in (5, 1000) else 120.0
    ok_pos, actual = _position_close(ent, float(args["x"]), float(args["y"]), tol)
    _check(
        checks,
        "moved_entity_position",
        ok_pos,
        expected={"world_x": float(args["x"]), "world_y": float(args["y"]), "tolerance": tol},
        actual=actual,
    )


def _validate_entity_charmed(args, data, response, pre, post, checks) -> None:
    ptr = int(args["ptr_hash"])
    ent = _find_entity(post, ptr)
    if ent is None:
        _check(checks, "charmed_entity_observed", False, expected={"ptr_hash": ptr}, actual=None)
        return
    expected = bool(args["charmed"])
    actual = ent.get("is_charmed")
    _check(
        checks,
        "entity_charmed_state",
        actual is expected,
        expected=expected,
        actual=actual,
    )
    flags = ent.get("entity_flags")
    if isinstance(flags, (int, float)):
        _check(
            checks,
            "entity_flag_charm_bit",
            bool(int(flags) & 256) is expected,
            expected=expected,
            actual=bool(int(flags) & 256),
        )


def _validate_active_items(args, data, response, pre, post, checks) -> None:
    slot_names = ["primary", "secondary", "pocket", "pocket_single_use"]
    expected_items = [int(args.get(name, 0)) for name in slot_names]
    p = _player0(post)
    observed = {item.get("slot"): item for item in (p.get("active_items") or [])}
    actual_items = [observed.get(slot, {}).get("item_id") for slot in range(4)]
    _check(
        checks,
        "active_item_ids",
        actual_items == expected_items,
        expected=expected_items,
        actual=actual_items,
    )
    response_items = {
        item.get("slot"): item
        for item in (data.get("active_items") or [])
        if isinstance(item, dict)
    }
    charge_expected: Dict[int, Any] = {}
    charge_actual: Dict[int, Any] = {}
    mismatches: List[str] = []
    for slot in range(4):
        item_id = expected_items[slot]
        if item_id == 0:
            continue
        obs = observed.get(slot, {})
        config = obs.get("config") or {}
        charge_type = config.get("charge_type")
        # Timed items recharge continuously; skip raw-charge equality for them.
        if charge_type == 1:
            continue
        arg_charge_key = f"{slot_names[slot]}_charge"
        if arg_charge_key in args:
            expected_charge = args[arg_charge_key]
        else:
            expected_charge = response_items.get(slot, {}).get("charge")
        actual_charge = obs.get("charge")
        if expected_charge is not None:
            charge_expected[slot] = expected_charge
            charge_actual[slot] = actual_charge
            if actual_charge != expected_charge:
                mismatches.append(f"slot{slot}:{actual_charge}!={expected_charge}")
    if charge_expected:
        _check(
            checks,
            "active_item_charges",
            not mismatches,
            expected=charge_expected,
            actual=charge_actual,
        )


def _validate_health(args, data, response, pre, post, checks) -> None:
    fields = [
        "hearts", "max_hearts", "soul_hearts", "black_hearts", "bone_hearts",
        "rotten_hearts", "broken_hearts", "golden_hearts", "eternal_hearts", "jar_hearts",
    ]
    observed = _player0(post).get("health") or {}
    expected = {k: args[k] for k in fields if k in args}
    actual = {k: observed.get(k) for k in expected}
    _check(
        checks,
        "requested_health_values",
        actual == expected,
        expected=expected,
        actual=actual,
    )
    response_values = {k: data.get(k) for k in fields}
    observed_values = {k: observed.get(k) for k in fields}
    _check(
        checks,
        "response_matches_observer_health",
        observed_values == response_values,
        expected=response_values,
        actual=observed_values,
    )


def _validate_resources(args, data, response, pre, post, checks) -> None:
    fields = [
        "coins", "bombs", "keys", "golden_key", "golden_bomb",
        "giga_bombs", "soul_charges", "blood_charges", "poop_mana",
    ]
    observed = _player0(post).get("resources") or {}
    expected = {k: args[k] for k in fields if k in args}
    actual = {k: observed.get(k) for k in expected}
    _check(
        checks,
        "requested_resource_values",
        actual == expected,
        expected=expected,
        actual=actual,
    )
    response_values = {k: data.get(k) for k in fields}
    observed_values = {k: observed.get(k) for k in fields}
    _check(
        checks,
        "response_matches_observer_resources",
        observed_values == response_values,
        expected=response_values,
        actual=observed_values,
    )


def _validate_stats(args, data, response, pre, post, checks) -> None:
    observed = _player0(post).get("stats_raw") or {}
    expected = {k: float(v) for k, v in args.items()}
    actual = {k: observed.get(k) for k in expected}
    mismatches = {
        k: {"expected": v, "actual": actual.get(k)}
        for k, v in expected.items()
        if not (isinstance(actual.get(k), (int, float)) and abs(float(actual[k]) - v) <= 1e-4)
    }
    _check(
        checks,
        "requested_stat_values",
        not mismatches,
        expected=expected,
        actual=actual if mismatches else "matched",
    )


def _validate_card(args, data, response, pre, post, checks) -> None:
    slot = args.get("slot", 0)
    slots = _player0(post).get("pocket_slots") or []
    found = next((s for s in slots if s.get("slot") == slot), None)
    expected = args["card_id"]
    actual = None if found is None else found.get("card")
    _check(
        checks,
        "card_slot_value",
        found is not None and actual == expected,
        expected=expected,
        actual=actual,
    )


def _validate_pill(args, data, response, pre, post, checks) -> None:
    slot = args.get("slot", 0)
    slots = _player0(post).get("pocket_slots") or []
    found = next((s for s in slots if s.get("slot") == slot), None)
    expected = args["pill_color"]
    actual = None if found is None else found.get("pill_color")
    _check(
        checks,
        "pill_slot_value",
        found is not None and actual == expected,
        expected=expected,
        actual=actual,
    )


def _validate_trinkets(args, data, response, pre, post, checks) -> None:
    target = list(args.get("trinket_ids") or [])
    observed = _player0(post).get("trinkets") or []
    expected = [target[i] if i < len(target) else 0 for i in range(len(observed))]
    actual = [item.get("trinket_type") for item in observed]
    _check(
        checks,
        "trinket_slots",
        actual == expected,
        expected=expected,
        actual=actual,
    )


def _validate_add_collectible(args, data, response, pre, post, checks) -> None:
    observed = _player0(post).get("collectible_count")
    expected = data.get("after_count")
    has = data.get("has_collectible")
    _check(
        checks,
        "collectible_was_added",
        has is True,
        expected=True,
        actual=has,
    )
    _check(
        checks,
        "collectible_count_matches",
        observed == expected,
        expected=expected,
        actual=observed,
    )


def _validate_remove_collectible(args, data, response, pre, post, checks) -> None:
    observed = _player0(post).get("collectible_count")
    expected = data.get("after_count")
    _check(
        checks,
        "collectible_count_matches",
        observed == expected,
        expected=expected,
        actual=observed,
    )


def _validate_use_active_item(args, data, response, pre, post, checks) -> None:
    slot = args.get("slot", 0)
    active = _player0(post).get("active_items") or []
    found = next((item for item in active if item.get("slot") == slot), None)
    expected = data.get("item_after")
    actual = None if found is None else found.get("item_id")
    _check(
        checks,
        "active_slot_after_use",
        found is not None and actual == expected,
        expected=expected,
        actual=actual,
    )


def _validate_room_state(args, data, response, pre, post, checks) -> None:
    room = post.get("room") or {}
    mapping = {
        "clear": "is_clear",
        "ambush_done": "is_ambush_done",
        "sacrifice_done": "is_sacrifice_done",
    }
    expected = {args_key: bool(args[args_key]) for args_key in mapping if args_key in args}
    actual = {args_key: room.get(obs_key) for args_key, obs_key in mapping.items() if args_key in args}
    _check(
        checks,
        "room_state_values",
        actual == expected,
        expected=expected,
        actual=actual,
    )


def _validate_door_state(args, data, response, pre, post, checks) -> None:
    slot = args["slot"]
    door = _door_by_slot(post, slot)
    if door is None:
        _check(checks, "door_present", False, expected={"slot": slot}, actual=None)
        return
    _check(checks, "door_present", True, expected={"slot": slot},
           actual={"slot": door.get("slot")})
    expected: Dict[str, Any] = {}
    actual: Dict[str, Any] = {}
    if "open" in args:
        expected["is_open"] = args["open"]
        actual["is_open"] = door.get("is_open")
    if "locked" in args:
        expected["locked"] = args["locked"]
        actual["locked"] = door.get("locked")
    if "current_room_type" in args:
        expected["current_room_type"] = args["current_room_type"]
        actual["current_room_type"] = door.get("current_room_type")
    if "target_room_type" in args:
        expected["target_room_type"] = args["target_room_type"]
        actual["target_room_type"] = door.get("target_room_type")
    _check(
        checks,
        "door_requested_values",
        actual == expected,
        expected=expected,
        actual=actual,
    )
    response_fields = {
        k: data.get(k)
        for k in ("is_open", "locked", "current_room_type", "target_room_type")
    }
    observed_fields = {
        k: door.get(k)
        for k in ("is_open", "locked", "current_room_type", "target_room_type")
    }
    _check(
        checks,
        "response_matches_observer_door",
        observed_fields == response_fields,
        expected=response_fields,
        actual=observed_fields,
    )


_VALIDATORS = {
    "ping": _validate_ping,
    "capabilities": _validate_capabilities,
    "scene_clear": _validate_scene_clear,
    "spawn_entity": _validate_spawn_entity,
    "remove_entity": _validate_remove_entity,
    "spawn_grid_entity": _validate_spawn_grid_entity,
    "remove_grid_entity": _validate_remove_grid_entity,
    "move_entity": _validate_move_entity,
    "entity_charmed": _validate_entity_charmed,
    "active_items": _validate_active_items,
    "health": _validate_health,
    "resources": _validate_resources,
    "stats": _validate_stats,
    "card": _validate_card,
    "pill": _validate_pill,
    "trinkets": _validate_trinkets,
    "add_collectible": _validate_add_collectible,
    "remove_collectible": _validate_remove_collectible,
    "use_active_item": _validate_use_active_item,
    "room_state": _validate_room_state,
    "door_state": _validate_door_state,
}


def validate_operation(
    op: str,
    args: Dict[str, Any],
    response: Dict[str, Any],
    pre_snapshot: Dict[str, Any],
    post_snapshot: Dict[str, Any],
) -> Tuple[bool, List[Dict[str, Any]]]:
    spec = operations().get(op)
    if spec is None:
        raise ControllerError("E_UNKNOWN_OP", f"unknown operation in validation: {op}")
    rule = spec.get("validation_rule")
    validator = _VALIDATORS.get(rule)
    if validator is None:
        raise ControllerError("E_INTERNAL", f"missing observer validator for rule: {rule}")
    checks: List[Dict[str, Any]] = []
    _add_common_checks(checks, pre_snapshot, post_snapshot, response)
    data = response.get("data")
    if response.get("ok") is not True or not isinstance(data, dict):
        return False, checks
    try:
        validator(args, data, response, pre_snapshot, post_snapshot, checks)
    except Exception as exc:  # keep validation failures in the command log
        _check(
            checks,
            "validator_exception",
            False,
            expected="no exception",
            actual=f"{type(exc).__name__}: {exc}",
        )
    return all(item["passed"] for item in checks), checks
