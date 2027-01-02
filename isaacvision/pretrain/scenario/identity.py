"""Validate and compare private J835 starting evidence, outside teacher and policy APIs."""

import re
from decimal import Decimal
from math import isfinite

from isaacvision.gym.admission.evidence import ADMISSION_FIELDS, check_log_advance, recorded_proof
from isaacvision.gym.bridge.protocol import (
    Frame,
    check_update,
    clean_reset,
    encode_seed,
    recorded_frame,
)
from isaacvision.gym.bridge.scene import Placement, check_recorded_events, check_recorded_layout
from isaacvision.gym.observation import PublicView

from ..observation.verify import check_anchors
from .schedule import MOVING_SETUP

_CLOCK = ("run", "step", "tick", "present")
_PROVENANCE_CLOCK = {"run", "present"}
_COUNTS = ("coins", "bombs", "keys")
_ANCHORS = ("player", "enemy", "coin", "key", "golden_chest", "projectile")
_POCKET_HUD = ("backpack", "primary", "card")
_PHYSICAL = frozenset("x y vx vy height_z fall_speed fall_accel".split())
_WORLD_TOLERANCE = 1e-4
_MISSING = object()

_RECORD = "i j info public valid hud pixels audit rgb checked_ns".split()
_INFO = "kind instance segment paused state ready_ns identical_pixels".split()
_STEP_INFO = (
    "source_ready_ns source_tick source_present proposed selected selected_ns terminated truncated "
    "dispatched dispatched_ns response_ns received paired valid dropped intervening_renders"
).split()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _keys(row, keys, where):
    _require(
        type(row) is dict and row.keys() == set(keys),
        f"{where}: missing or unsupported fields",
    )


def _number(value: object) -> bool:
    return (type(value) is int or type(value) is float) and isfinite(value)


def _equal(actual, expected, tolerance=0):
    if tolerance:
        # JSON's decimal values define the boundary, independent of subtraction roundoff.
        return (
            _number(actual)
            and _number(expected)
            and abs(Decimal(str(actual)) - Decimal(str(expected))) <= Decimal(str(tolerance))
        )
    return type(actual) is type(expected) and actual == expected


def _expect(row, expected, where, *, physical=()):
    for key, value in expected.items():
        tolerance = _WORLD_TOLERANCE if key in physical else 0
        _require(_equal(row.get(key), value, tolerance), f"{where}.{key}: unexpected value")


def _hex(value: object, size: int) -> bool:
    return type(value) is str and re.fullmatch(f"[0-9a-f]{{{size}}}", value) is not None


def _admit(info: dict, state: Frame, baseline: str) -> dict:
    instance = info["instance"]
    reset = recorded_proof(info["admission"], baseline, instance, "admission", state=state)
    if "cold_start" in info:
        _require(state["run"] == 2, "cold_start: invalid scope")
        cold = recorded_proof(
            info["cold_start"], baseline, instance, "cold_start", save_id=reset["save_id"]
        )
        check_log_advance(cold, reset, {cold["log_sha256"]}, "cold_start")
    return {key: reset[key] for key in ADMISSION_FIELDS}


def check_receipt(before: dict, after: dict, mask: int, *, window: tuple[int, int]) -> None:
    """Bind dispatch and response to the interval between decision and observation.

    A preparation step has no decision, so its window starts at the prior draw.
    Recovery without a confirmed HUD ends the window at the native RGB-ready time.
    """
    origin, state = before["state"], after["state"]
    _expect(
        after,
        {
            "kind": "step",
            "instance": before["instance"],
            "segment": before["segment"],
            "source_ready_ns": before["ready_ns"],
            "source_tick": origin["tick"],
            "source_present": origin["present"],
            "paired": True,
            "valid": True,
            "terminated": False,
            "truncated": False,
            "paused": False,
            "dropped": 0,
            "intervening_renders": state["present"] - origin["present"] - 1,
            **dict.fromkeys(("proposed", "selected", "dispatched", "received"), mask),
        },
        "info",
    )
    _expect(state, {k: origin[k] for k in ("run", "seed", "stage", "room", "character")}, "state")
    selected, dispatched, response = (
        after["selected_ns"],
        after["dispatched_ns"],
        after["response_ns"],
    )
    _require(
        all(type(t) is int for t in (selected, dispatched, response))
        and window[0] <= selected <= dispatched <= response <= window[1],
        "discontinuous draw or decision clock",
    )
    _require(
        "next_segment" not in after
        and "transition" not in after
        and state["step"] == origin["step"] + 1
        and check_update(origin, state, mask)[1],
        "unpaired, stale or unconfirmed task action",
    )


def recorded_draw(record: dict, seed: str | None = None) -> Frame:
    """Bind one saved public observation and its SCENE2 evidence to an IV2 frame."""
    info = record["info"]
    state = recorded_frame(info["state"], seed)
    audit = record["audit"]
    check_recorded_events(audit)
    stamp = audit["stamp"]
    _require(_hex(record["rgb"], 32), "record: invalid RGB digest")
    _expect(record, {"i": state["run"], "j": state["step"]}, "record")
    _require(
        all(stamp[key] == state[key] for key in _CLOCK) and stamp["begin"] >= 10,
        "audit.stamp: invalid preparation clock",
    )
    view = PublicView.from_record(record["public"])
    _require(
        view.identity == (info["instance"], info["segment"], *(state[k] for k in _CLOCK))
        and _equal(info["ready_ns"], view.ready_ns)
        and type(record["checked_ns"]) is int
        and view.ready_ns <= record["checked_ns"],
        "public: inconsistent draw identity or timestamps",
    )
    hud, player = record["hud"], audit["player"]
    counts = tuple(hud[key] for key in _COUNTS)
    _require(
        isinstance(record["valid"], (list, tuple))
        and len(record["valid"]) == 3
        and all(value is True for value in record["valid"])
        and all(type(n) is int for n in counts)
        and view.counts == counts == (player["coins"], state["bombs"], player["keys"])
        and hud["golden_key"] is bool(player["golden_key"]),
        "public: missing or inconsistent same-draw resource counts",
    )
    return state


def _inventory(placement, state, player, pixels, *, index):
    ctrl = placement.family == "ctrl"
    ordinary = placement.condition in ("ordinary_key", "ordinary_key_detour")
    golden = placement.condition in ("golden_key_only", "golden_key_only_detour")
    _expect(
        state,
        {
            "clear": 1,
            "red_hearts": 6,
            "soul_hearts": 0,
            "bombs": 1,
            "active": 34 if ctrl else 105,
            "charge": 3 if ctrl else 6,
            "card": 2 if ctrl else 0,
            "pill": 0,
            "fire_direction": -1,
            "extra_animation": 0,
        },
        "state",
    )
    expected = {
        "coins": 0,
        "keys": int(ordinary),
        "golden_key": int(golden),
        "golden_bomb": 0,
        "reserve": 105 if ctrl else 0,
        "reserve_charge": 6 if ctrl else 0,
        "reserve_card": 0,
        "reserve_pill": 0,
        "trinket": 0,
        "second_trinket": 0,
        "paper_clip": 0,
        "backpack": int(ctrl),
        "collectibles": 3 if ctrl else 1,
        "speed": 1.0,
        "max_delay": 10.0,
        "delay": -1.0,
        "damage_cooldown": 0,
        "explosive_unlock": 0,
        "coin_unlock": 0,
    }
    _expect(player, expected, "audit.player")
    _expect(
        pixels,
        dict(backpack=ctrl, primary="book" if ctrl else "dice", card=ctrl, golden_key=golden),
        "pixels",
    )
    if not index:
        _expect(
            state,
            dict(stage=1, room=84, x=placement.x, y=placement.y, vx=0, vy=0),
            "state",
            physical=_PHYSICAL,
        )


def _terrain(placement: Placement, grid, doors) -> None:
    rock_offsets = ()
    if placement.condition == "detour":
        rock_offsets = (-80, 80)
    elif placement.condition.endswith("_detour"):
        rock_offsets = (placement.side * 80,)
    rocks = {(placement.y - 120) // 40 * 15 + (placement.x + dx - 40) // 40 for dx in rock_offsets}
    walls = {y * 15 + x for y in range(9) for x in range(15) if x in (0, 14) or y in (0, 8)}
    _require(
        {cell["index"] for cell in grid} == walls | rocks,
        "audit.grid: unexpected wall or obstacle footprint",
    )
    door_cells = (60, 7, 74, 127)
    _require(
        doors and all(gate["slot"] < 4 for gate in doors), "audit.doors: unexpected door slots"
    )
    for gate in doors:
        _expect(gate, {"direction": gate["slot"]}, "audit.doors")
        _require(gate["variant"] >= 0, "audit.doors.variant: invalid")
        _require(not (gate["open"] and gate["locked_door"]), "audit.doors: open locked door")

    gate_at = {door_cells[gate["slot"]]: gate for gate in doors}
    for cell in grid:
        index = cell["index"]
        x, y = 40 + index % 15 * 40, 120 + index // 15 * 40
        _expect(cell, dict(x=x, y=y), "audit.grid", physical=_PHYSICAL)
        if index in rocks:
            _expect(cell, dict(type=2, collision=3), "audit.grid")
            _require(cell["variant"] >= 0, "audit.grid.variant: invalid rock variant")
        elif index in gate_at:
            gate = gate_at[index]
            _expect(
                cell,
                dict(type=16, variant=gate["variant"], collision=5 if gate["open"] else 4),
                "audit.grid",
            )
        else:
            _expect(cell, dict(type=15, variant=0, collision=4), "audit.grid")


def _expected_entities(placement, spawn_seed):
    x, y = placement.x, placement.y
    offset = placement.side * placement.distance * 40
    settled = placement.settle_ticks
    layout = []
    if placement.family == "pickup":
        layout.append((5, 20, 1, x + offset))
        if placement.condition != "solo_coin":
            layout.append((5, 30, 1, x - offset))
    elif placement.family == "chest":
        layout.append((5, 60, 1, x + offset))
    elif placement.family == "combat":
        layout.append((12, 0, 0, x + offset))
        if placement.condition == "threat":
            layout.append((9, 0, 0, x))

    expected = {}
    for kind, variant, subtype, position in layout:
        seed = (spawn_seed + kind * 256 + variant) % 2147483646 + 1
        state = dict(
            type=kind,
            variant=variant,
            subtype=subtype,
            age=settled,
            x=position,
            y=y,
            vx=0,
            vy=0,
            hp=0.0,
            max_hp=0.0,
            dead=0,
            visible=1,
            spawner=0,
            pickup_state=0,
            price=0,
            collision=4,
            damage=0.0,
            champion=0,
            active=0,
            vulnerable=0,
            npc_state=-1,
            state_age=-1,
            height_z=0,
            fall_speed=0,
            fall_accel=0,
            animation=1,
        )
        if kind == 12:
            state.update(
                hp=10.0,
                max_hp=10.0,
                pickup_state=-1,
                damage=1.0,
                active=1,
                vulnerable=1,
                npc_state=0,
                state_age=0,
                animation=0,
            )
        else:
            state["cooldown"] = -1
        if kind == 9:
            direction = -1 if y < 280 else 1
            state.update(
                age=2,
                y=y - direction * 110,
                vy=direction * 5,
                hp=10.0,
                spawner=12,
                pickup_state=-1,
                damage=1.0,
                height_z=-23,
                fall_accel=-0.1,
                animation=0,
            )
        expected[seed] = state
    return expected


def _entities(placement: Placement, room, rows) -> None:
    expected = _expected_entities(placement, room["spawn_seed"])
    _require(
        {e["init_seed"] for e in rows} == expected.keys(),
        "audit.entities: unexpected entity identity",
    )
    for entity in rows:
        contract = expected[entity["init_seed"]]
        if contract["type"] == 12:
            _require(1 <= entity["cooldown"] <= placement.settle_ticks + 50, "enemy cooldown")
        _expect(entity, contract, "audit.entities", physical=_PHYSICAL)


def _pixels(raw, *, index):
    pixels = {key: raw[key] for key in (*_POCKET_HUD, "golden_key")}
    for key in _ANCHORS:
        if index == 0 or key != "player":
            point = raw[key]
            pixels[key] = list(point) if point is not None else None
    pixels["rocks"] = sorted(map(list, raw["rocks"]))
    return pixels


def _recorded_pixels(raw: dict, index: int) -> None:
    _keys(raw, (*_ANCHORS, *_POCKET_HUD, "rocks", "golden_key"), "pixels")
    _require(isinstance(raw["rocks"], (list, tuple)), "pixels.rocks: malformed anchors")
    points = [raw[k] for k in _ANCHORS if (not index or k != "player") and raw[k] is not None]
    for point in (*points, *raw["rocks"]):
        _require(
            isinstance(point, (list, tuple))
            and len(point) == 2
            and all(type(v) is int for v in point),
            "pixels: malformed recognized anchor",
        )


def _recorded_start(
    record: dict, index: int, previous: dict | None, seed: str, settle_ticks: int
) -> Frame:
    _keys(
        record,
        (*_RECORD, *(("training_eligible",) if "training_eligible" in record else ())),
        "record",
    )
    _require(record.get("training_eligible", False) is False, "record: marked training eligible")
    info = record["info"]
    extra = (
        _STEP_INFO
        if index
        else ["seed", "admission"] + (["cold_start"] if "cold_start" in info else [])
    )
    _keys(info, (*_INFO, *extra), "info")
    state = recorded_draw(record, seed if previous is None else None)
    _keys(record["hud"], (*_COUNTS, "golden_key"), "hud")
    _recorded_pixels(record["pixels"], index)
    audit = record["audit"]
    check_recorded_layout(audit)
    stamp = audit["stamp"]
    if previous is None:
        _expect(info, dict(kind="reset", seed=seed, paused=False), "info")
        _expect(state, {"step": 0, "tick": stamp["locked"]}, "state")
        _require(stamp["locked"] - stamp["begin"] == settle_ticks, "wrong settling period")
        _require(
            _hex(info["instance"], 32) and info["segment"] == f"{info['instance']}:{state['run']}",
            "info: invalid instance or segment",
        )
        _require(state["run"] >= 2 and clean_reset(state), "state: expected a clean reset")
    else:
        check_receipt(
            previous["info"],
            info,
            MOVING_SETUP[index - 1],
            window=(previous["checked_ns"], record["public"]["observed_ns"]),
        )
    return state


def _frame(placement: Placement, record: dict, state: Frame, index: int) -> dict:
    """Compare actual game inventory, geometry and visible effects to the assigned setup."""
    audit = record["audit"]
    _require(not audit["notices"], "unexpected notices")
    _expect(
        audit["room"],
        dict(
            shape=1,
            type=1,
            width=15,
            height=9,
            age=state["tick"],
            enemies=int(placement.family == "combat"),
        ),
        "audit.room",
    )
    pixels = _pixels(record["pixels"], index=index)
    _inventory(placement, state, audit["player"], pixels, index=index)
    _entities(placement, audit["room"], audit["entities"])
    if index == 0:
        _terrain(placement, audit["grid"], audit["doors"])
        check_anchors(pixels, audit)
    else:
        _require(
            not pixels["rocks"] and all(pixels[k] is None for k in _ANCHORS if k != "player"),
            "moving preparation: unexpected room evidence",
        )
    return {
        "action": record["info"]["received"] if index else None,
        "state": {k: v for k, v in state.items() if k not in _PROVENANCE_CLOCK},
        "audit": {
            "stamp": {k: v for k, v in audit["stamp"].items() if k not in _PROVENANCE_CLOCK},
            "room": audit["room"].copy(),
            "player": audit["player"].copy(),
            "grid": {str(cell["index"]): cell.copy() for cell in audit["grid"]},
            "doors": {str(door["slot"]): door.copy() for door in audit["doors"]},
            "entities": {
                f"{entity['type']}:{entity['variant']}:{entity['subtype']}": entity.copy()
                for entity in audit["entities"]
            },
            "notices": [],
        },
        "public": {key: record["public"][key] for key in _COUNTS},
        "valid": list(record["valid"]),
        "hud": record["hud"].copy(),
        "pixels": pixels,
    }


def _motion(frames, placement):
    initial = frames[0]
    stamp = {k: initial["audit"]["stamp"][k] for k in ("begin", "locked")}
    room = {
        k: initial["audit"]["room"][k]
        for k in ("spawn_seed", "decoration_seed", "backdrop", "stage_type")
    }
    previous_y = initial["state"]["y"]
    for frame in frames[1:]:
        _expect(frame["audit"]["stamp"], stamp, "moving preparation stamp")
        _expect(frame["audit"]["room"], room, "moving preparation room")
        state = frame["state"]
        _expect(state, {"x": placement.x, "vx": 0}, "moving preparation", physical=_PHYSICAL)
        _require(
            state["vy"] > _WORLD_TOLERANCE and previous_y - _WORLD_TOLERANCE <= state["y"] <= 400,
            "moving preparation did not produce downward movement",
        )
        previous_y = state["y"]
    _require(previous_y - initial["state"]["y"] > _WORLD_TOLERANCE, "player did not move")


def live_start(placement: Placement, records: list[dict]) -> dict:
    """Match the assigned scene using the native draws and admission already checked by Gym."""
    proof = records[0]["info"]["admission"]
    admission = {key: proof[key] for key in ADMISSION_FIELDS}
    frames = [_frame(placement, row, row["info"]["state"], i) for i, row in enumerate(records)]
    if len(frames) > 1:
        _motion(frames, placement)
    return {"admission": admission, "frames": frames}


def summarize(
    placement: Placement, seed: int, records: list[dict], *, moving: bool, baseline: str | None
) -> dict:
    """Reconstruct an opening from stored admission, same-draw evidence and IV2 receipts."""
    count = 1 + len(MOVING_SETUP) if moving else 1
    _require(
        isinstance(records, (list, tuple)) and len(records) == count, "wrong preparation length"
    )
    if baseline is None:
        raise ValueError("invalid baseline SHA-256")
    encoded_seed = encode_seed(seed)
    frames = []
    for index, record in enumerate(records):
        try:
            state = _recorded_start(
                record,
                index,
                records[index - 1] if index else None,
                encoded_seed,
                placement.settle_ticks,
            )
            if index == 0:
                admission = _admit(record["info"], state, baseline)
            frames.append(_frame(placement, record, state, index))
        except (KeyError, TypeError, OverflowError, ValueError) as exc:
            raise ValueError(f"preparation frame {index}: {exc}") from exc
    if moving:
        _motion(frames, placement)
    return {"admission": admission, "frames": frames}


def _tolerance(path):
    if path[:1] != ("frames",):
        return 0
    if len(path) == 6 and path[2:4] == ("pixels", "rocks"):
        return 1
    if path[2:3] == ("state",) or path[2:4] in (("audit", "entities"), ("audit", "grid")):
        return _WORLD_TOLERANCE if path[-1] in _PHYSICAL else 0
    return 0


def differences(first: dict, second: dict) -> dict:
    """Report significant differences by dotted/indexed path; empty means a match."""
    result = {}

    def walk(left, right, path=(), label=""):
        if isinstance(left, dict) and isinstance(right, dict):
            for key in sorted(left.keys() | right.keys()):
                walk(
                    left.get(key, _MISSING),
                    right.get(key, _MISSING),
                    (*path, key),
                    f"{label}.{key}" if label else key,
                )
        elif isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
            for index in range(max(len(left), len(right))):
                a = left[index] if index < len(left) else _MISSING
                b = right[index] if index < len(right) else _MISSING
                walk(a, b, (*path, index), f"{label}[{index}]")
        elif not _equal(left, right, _tolerance(path)):
            result[label] = (
                "<missing>" if left is _MISSING else left,
                "<missing>" if right is _MISSING else right,
            )

    walk(first, second)
    return result
