"""Recompute the action allowlist from the two controllers' original receipts."""

import hashlib
import json
import math
import re
import sys
from pathlib import Path

from .._paths import GYM_ROOT, MOD_DIR, PROJECT_ROOT, WINE_WRAPPER
from ..bridge.actions import (
    BASE_ACTIONS,
    CANDIDATES,
    CTRL,
    DIRECTION_MASK,
    ESC,
    FUNCTION_MASK,
    KEYS,
    MOVE_MASK,
    SHOOT,
    SHOOT_MASK,
    SPACE,
    E,
    Q,
    describe,
)
from ..bridge.protocol import FRAME_FIELDS, check_step, decode_frame, game_seed
from ..config import Config, load_config
from ..config.settings import check_private_path
from .runtime_identity import runtime_identity

_SWITCH = (8, 2, 0, 16, 64, 0) + (24,) * 14 + (34,) * 14 + (0,) * 4
# The old back-and-forth sweep crossed the planted bomb while firing. Even
# identical input queries can then produce different player motion. Sweep out
# in two arcs (N, NE, E, S and NW, W, SW, SE), before the 45-tick fuse expires.
# Keep every mask, both initial press edges and all five shots per movement.
_BOMB_BATCHES = tuple(
    tuple(move | shot for move in moves for shot in SHOOT)
    for moves in ((0, 1, 9, 8, 4), (3, 2, 6, 12))
)
# Fully unlocked Isaac starts with a charged D6 (J835 initialization at
# 00780abf). Use it through real input, then recover both shooting passes
# before comparing a batch that holds Space. Never alter the native slot.
_D6_PREP = (0, SPACE | 16, SPACE | 16) + (16,) * 18
_COMBINATIONS = tuple(
    (_D6_PREP if functions & SPACE else ()) + (0, *(base | functions for base in batch), 0)
    for functions in range(CTRL, FUNCTION_MASK + 1, CTRL)
    for batch in (_BOMB_BATCHES if functions & E else (BASE_ACTIONS,))
)
_ESCAPE = (24, ESC, ESC, 0, ESC, ESC, 8, 0)
_HELD_RESET = (0, 24 | E | CTRL | Q, 24 | E | CTRL | Q)
_BUTTON_SCRIPTS = tuple(
    (0, key, key, 0, key, 0) + ((16,) * 15 + (0,) if key == SPACE else ())
    for key in (CTRL, SPACE, Q, E)
)
# These three reset into the fixed J835 inventory in the comparison-only Lua path.
# Keep shooting through the animation to check both suppression and recovery.
_CARDS = (0, CTRL, CTRL, 0, CTRL, 0, Q | 24, Q | 24) + (16,) * 25 + (0, Q, 0)
_ACTIVE = (0, SPACE | 24, SPACE | 24, 0, Q, 0) + (16,) * 25 + (0, SPACE, 0)
_DROP = (CTRL,) * 62 + (0,)
ITEM_SCRIPTS = (_CARDS, _ACTIVE, _DROP)
SCRIPTS = (
    tuple((0, mask, mask, mask, 0, 0) for mask in BASE_ACTIONS)
    + (_SWITCH,)
    + _COMBINATIONS
    + (_ESCAPE, _HELD_RESET)
    + _BUTTON_SCRIPTS
    + ITEM_SCRIPTS
)
MAX_REPORT_BYTES = 4 << 20
GAME_VERSION = "v1.7.9b.J835"
PLATFORM = "Linux/Wine"
_FRAME_KEYS = frozenset(FRAME_FIELDS)
_STEP_KEYS = frozenset(
    (
        "kind instance segment source_ready_ns source_tick source_present proposed selected "
        "dispatched received selected_ns dispatched_ns response_ns ready_ns terminated truncated "
        "valid paired dropped intervening_renders paused identical_pixels state"
    ).split()
)
_ESC_STEP_KEYS = _STEP_KEYS | {"transition", "escape_present"}
_INSTANCE = re.compile(r"[0-9a-f]{32}")
_RESOURCES = ("bombs", "active", "charge", "card", "pill")
_START = (
    "seed",
    "stage",
    "room",
    "clear",
    "character",
    "x",
    "y",
    "vx",
    "vy",
    "red_hearts",
    "soul_hearts",
    "tick",
    "fire_direction",
    *_RESOURCES,
)
_EFFECTS = (
    "stage",
    "room",
    "clear",
    "red_hearts",
    "soul_hearts",
    "x",
    "y",
    "vx",
    "vy",
    *_RESOURCES,
    "paused",
    "queried",
    "received",
    "interim_queried",
    "interim_received",
    "pressed_queried",
    "pressed_received",
    "triggered_queried",
    "triggered_received",
    "buttons",
    "held_shoot",
    "extra_animation",
    "frozen_renders",
)
# J835 FUN_0073ae90 writes the direction read by FUN_00422d80.
_FIRE_DIRECTION = {0: -1, 32: 0, 16: 1, 128: 2, 64: 3}


def source_hashes(config: Config):
    """Bind a comparison to the installed bridge, environment and validation code."""
    files = (
        MOD_DIR / "main.lua",
        MOD_DIR / "metadata.xml",
        PROJECT_ROOT / "uv.lock",
        WINE_WRAPPER,
        GYM_ROOT / "_paths.py",
        GYM_ROOT / "config/settings.py",
        GYM_ROOT / "bridge/actions.py",
        GYM_ROOT / "bridge/protocol.py",
        GYM_ROOT / "bridge/x11.py",
        GYM_ROOT / "admission/save.py",
        GYM_ROOT / "admission/evidence.py",
        GYM_ROOT / "admission/import_save.py",
        GYM_ROOT / "admission/session.py",
        GYM_ROOT / "env/core.py",
        GYM_ROOT / "env/install.py",
        GYM_ROOT / "env/launch.py",
        GYM_ROOT / "env/sandbox.py",
        GYM_ROOT / "diagnostics/compare.py",
        GYM_ROOT / "diagnostics/runtime_identity.py",
        GYM_ROOT / "diagnostics/verify.py",
    )
    if config.display.hide_minimap:
        files += (GYM_ROOT / "minimap/build.py", GYM_ROOT / "minimap/metadata.xml")
    sources = {path.relative_to(PROJECT_ROOT).as_posix(): path for path in files}
    # A third-party DLL can live anywhere; only its content belongs in the report.
    sources["socket/core.dll"] = config.paths.luasocket
    hashes = {}
    for name, path in sources.items():
        with path.open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes


def render_settings(config: Config) -> dict:
    """Record the rendering choices that must match when reusing action receipts."""
    return dict(
        size=list(config.display.size),
        hide_minimap=config.display.hide_minimap,
        max_render_scale=config.display.max_render_scale,
        vsync=config.display.vsync,
        pause_renders=config.display.pause_renders,
        software_rendering=config.runtime.software_rendering,
        lp_num_threads=config.runtime.lp_num_threads,
    )


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, f"duplicate JSON field: {key}")
        result[key] = value
    return result


def _finite_number(text):
    value = float(text)
    _require(math.isfinite(value), "non-finite JSON number")
    return value


def _equal(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _equal(a, b) for a, b in zip(actual, expected, strict=True)
        )
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _equal(actual[k], v) for k, v in expected.items()
        )
    return actual == expected


def _fields(record, expected, where):
    _require(isinstance(record, dict), f"{where}: expected an object")
    for key, value in expected.items():
        _require(_equal(record.get(key), value), f"{where}: inconsistent {key}")


def _ordered(record, keys, lower, upper, where):
    for key in keys:
        value = record.get(key)
        _require(type(value) is int and lower <= value <= upper, f"{where}: invalid {key}")
        lower = value
    return lower


def _frame(state, encoded_seed, where):
    _require(isinstance(state, dict), f"{where}: missing frame")
    _require(state.keys() <= _FRAME_KEYS, f"{where}: unexpected frame fields")
    packet = ["FRAME"]
    for field in FRAME_FIELDS:
        value = state.get(field)
        if field == "seed":
            allowed = (str,)
        elif field in ("x", "y", "vx", "vy"):
            allowed = (int, float)
        else:
            allowed = (int,)
        _require(type(value) in allowed, f"{where}: invalid frame field {field}")
        packet.append(str(value))
    try:
        return decode_frame(packet, encoded_seed)
    except ValueError as exc:
        raise ValueError(f"{where}: {exc}") from exc


def _step(row, mask, instance, segment, old, old_ready, finished, pause_renders, where):
    _fields(
        row,
        {
            "kind": "step",
            "instance": instance,
            "segment": segment,
            "source_ready_ns": old_ready,
            "source_tick": old["tick"],
            "source_present": old["present"],
            "proposed": mask,
            "selected": mask,
            "dispatched": mask,
            "received": mask,
            "terminated": False,
            "truncated": False,
            "valid": True,
            "paired": True,
            "dropped": 0,
        },
        where,
    )
    _require(
        "reason" not in row and type(row.get("identical_pixels")) is bool,
        f"{where}: invalid step evidence",
    )
    ready = _ordered(
        row, ("selected_ns", "dispatched_ns", "response_ns", "ready_ns"), old_ready, finished, where
    )
    _require(ready > old_ready, f"{where}: sample time did not advance")
    state = _frame(row.get("state"), old["seed"], where)
    _fields(
        state,
        {
            "run": old["run"],
            "step": old["step"] + 1,
            "character": old["character"],
            "stage": old["stage"],
            "room": old["room"],
        },
        where,
    )
    if state["paused"]:
        _fields(state, {"red_hearts": old["red_hearts"], "soul_hearts": old["soul_hearts"]}, where)
    if mask == ESC:
        transition = "resume" if old["paused"] else "pause"
        _fields(row, {"transition": transition}, where)
        edge = row.get("escape_present")
        _require(
            type(edge) is int and old["present"] < edge < state["present"],
            f"{where}: invalid escape_present",
        )
        if transition == "pause":
            _require(
                state["present"] - edge >= pause_renders,
                f"{where}: insufficient paused renders after Esc",
            )
    else:
        _require(
            "transition" not in row and "escape_present" not in row,
            f"{where}: unexpected Esc transition evidence",
        )
    if not state["paused"]:
        shot = mask & SHOOT_MASK if state["queried"] == DIRECTION_MASK else 0
        required = CTRL | SPACE
        if state["queried"] == DIRECTION_MASK:
            required |= SHOOT_MASK
        _require(
            state["pressed_queried"] & required == required,
            f"{where}: missing pressed queries",
        )
        _require(
            state["triggered_queried"] & (CTRL | SPACE | Q) == CTRL | SPACE | Q,
            f"{where}: missing trigger queries",
        )
        _require(
            mask == ESC or state["fire_direction"] == _FIRE_DIRECTION[shot],
            f"{where}: unexpected shooting or release",
        )
    _fields(
        row,
        {
            "intervening_renders": state["present"] - old["present"] - 1,
            "paused": bool(state["paused"]),
        },
        where,
    )
    paired, valid = check_step(old, state, mask, pause_renders)
    _require(paired and valid, f"{where}: invalid frame pairing or input receipts")
    return state, ready


def _is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _isolation(result, control):
    instance = result.get("instance")
    _require(
        isinstance(instance, str) and _INSTANCE.fullmatch(instance),
        f"{control}: invalid instance",
    )
    isolation = result.get("isolation")
    _require(isinstance(isolation, dict), f"{control}: missing isolation")
    keys = ("display", "port", "prefix", "save_id")
    display, port, prefix, save_id = (isolation.get(key) for key in keys)
    _require(
        isinstance(display, str) and re.fullmatch(r":(?:0|[1-9][0-9]*)", display),
        f"{control}: invalid display",
    )
    _require(type(port) is int and 0 < port <= 65535, f"{control}: invalid port")
    _require(
        isinstance(prefix, str)
        and prefix not in (".", "..")
        and re.fullmatch(r"[a-zA-Z0-9_.-]+", prefix),
        f"{control}: invalid prefix",
    )
    _require(_is_sha256(save_id), f"{control}: invalid save_id")
    _require(isolation.keys() == set(keys), f"{control}: unexpected isolation fields")
    return instance, display, port, prefix, save_id


def _admission(proof, baseline_sha256, where):
    """Check the path-free fields produced by the live RunVerifier."""
    _require(_is_sha256(baseline_sha256), f"{where}: missing admission.baseline_sha256")
    expected = {
        "version": f"Binding of Isaac: Repentance {GAME_VERSION}",
        "slot": 1,
        "storage": "local",
        "file": "persistentgamedata1.dat",
        "native_loads": 2,
        "chunks": 11,
        "players": 1,
        "character": 0,
        "difficulty": 1,
        "challenge": 0,
        "greed": 0,
        "controls": 1,
        "paused": 0,
        "unlocked": 637,
        "baseline_sha256": baseline_sha256,
    }
    _fields(proof, expected, where)
    other_fields = {
        "instance",
        "save_id",
        "run",
        "seed",
        "tick",
        "controller",
        "replica_sha256",
        "saved_difficulty",
        "selection_line",
        "new_run_line",
        "log_bytes",
        "log_sha256",
    }
    _require(proof.keys() == expected.keys() | other_fields, f"{where}: unexpected proof fields")
    _ordered(proof, ("tick",), 10, 2**31 - 1, where)
    _ordered(proof, ("controller",), 0, 2**31 - 1, where)
    # The persisted menu selection and the current run difficulty are separate.
    _ordered(proof, ("saved_difficulty",), 0, 1, where)
    _ordered(proof, ("selection_line", "new_run_line", "log_bytes"), 1, sys.maxsize, where)
    _require(proof["selection_line"] < proof["new_run_line"], f"{where}: start before slot load")
    _require(proof["new_run_line"] < proof["log_bytes"], f"{where}: insufficient log_bytes")
    instance = proof["instance"]
    _require(
        isinstance(instance, str) and _INSTANCE.fullmatch(instance), f"{where}: invalid instance"
    )
    for key in ("log_sha256", "replica_sha256", "save_id"):
        _require(_is_sha256(proof[key]), f"{where}: invalid {key}")


def _reset_admission(episode, state, baseline_sha256, last, seen_logs, where):
    """Check each reset against its frame and the preceding native log summary."""
    where = f"{where} admission"
    proof = episode.get("admission")
    _admission(proof, baseline_sha256, where)
    _fields(
        proof,
        {
            "instance": last["instance"],
            "save_id": last["save_id"],
            "run": state["run"],
            "seed": state["seed"],
            "tick": state["tick"],
            "controller": last["controller"],
            "selection_line": last["selection_line"],
        },
        where,
    )
    _require(
        proof["new_run_line"] > last["new_run_line"]
        and proof["log_bytes"] > last["log_bytes"]
        and proof["log_sha256"] not in seen_logs,
        f"{where}: native log did not advance",
    )
    seen_logs.add(proof["log_sha256"])
    return proof


def _control(report, control, sources, runtime, config):
    result = report.get(control)
    _require(isinstance(result, dict), f"missing {control} evidence")
    _fields(
        result.get("metadata"),
        {
            "training_eligible": False,
            "control": control,
            "game": GAME_VERSION,
            "platform": PLATFORM,
            "seed": report["seed"],
            "bindings": list(KEYS),
            **render_settings(config),
            "frame_repeat": 1,
            "sources": sources,
            "runtime_identity": runtime,
            "clock": "monotonic_ns",
        },
        f"{control} metadata",
    )
    isolation = _isolation(result, control)
    instance, _, _, _, save_id = isolation
    episodes = result.get("episodes")
    _require(
        isinstance(episodes, list) and len(episodes) == len(SCRIPTS),
        f"{control}: wrong number of episodes",
    )
    seed = game_seed(report["seed"])
    baseline_sha256 = config.admission.baseline_sha256
    pause_renders = config.display.pause_renders
    ready, finished = report["started_ns"], report["finished_ns"]
    previous, starts, effects = None, {}, {}
    last_admission, seen_logs = None, set()
    step_intervals = []
    for index, (episode, script) in enumerate(zip(episodes, SCRIPTS, strict=True)):
        where = f"{control} episode {index + 1}"
        _require(isinstance(episode, dict), f"{where}: expected an object")
        rows = episode.get("rows")
        _require(isinstance(rows, list) and len(rows) == len(script), f"{where}: incomplete script")
        ready = _ordered(episode, ("ready_ns",), ready + 1, finished, where)
        state = _frame(episode.get("start"), seed, where)
        _require(state["run"] >= 2 and state["tick"] >= 10, f"{where}: invalid reset")
        if previous is None:
            _require(state["run"] == 2, f"{where}: invalid first reset run")
            cold_where = f"{where} cold_start"
            last_admission = episode.get("cold_start")
            _admission(last_admission, baseline_sha256, cold_where)
            _fields(
                last_admission, {"run": 1, "instance": instance, "save_id": save_id}, cold_where
            )
            cold_seed = last_admission["seed"]
            _require(
                isinstance(cold_seed, str) and re.fullmatch(r"[A-Z0-9]{4} [A-Z0-9]{4}", cold_seed),
                f"{cold_where}: invalid seed",
            )
            seen_logs.add(last_admission["log_sha256"])
        else:
            _require("cold_start" not in episode, f"{where}: repeated cold_start")
            _require(
                state["run"] == previous["run"] + 1 and state["present"] > previous["present"],
                f"{where}: invalid run or present boundary",
            )
        last_admission = _reset_admission(
            episode, state, baseline_sha256, last_admission, seen_logs, where
        )
        segment = f"{instance}:{state['run']}"
        _fields(episode, {"segment": segment}, where)
        _fields(
            state,
            {
                "step": 0,
                "stage": 1,
                "clear": 1,
                "fire_direction": -1,
                "character": 0,
                "controls": 1,
                "queried": 0,
                "received": 0,
                "interim_queried": 0,
                "interim_received": 0,
                "input_tick": 0,
                "pressed_queried": 0,
                "pressed_received": 0,
                "triggered_queried": 0,
                "triggered_received": 0,
                "buttons": 0,
                "held_shoot": 0,
                "extra_animation": 0,
                "frozen_renders": 0,
                "paused": 0,
            },
            where,
        )
        _require(state["bombs"] > 0, f"{where}: starting scene has no bombs")
        items = script in ITEM_SCRIPTS
        if items:
            _fields(state, {"active": 34, "charge": 3, "card": 2, "pill": 0, "bombs": 1}, where)
        else:
            _fields(
                state,
                {"active": 105, "charge": 6, "card": 0, "pill": 0, "bombs": 1},
                f"{where} native inventory",
            )
        uses_d6 = not items and bool(script[1] & SPACE)
        has_bomb = any(mask & E for mask in script)
        signature = tuple(state[k] for k in _START)
        _require(
            signature == starts.setdefault(items, signature),
            f"{where}: inconsistent starting state",
        )
        for number, (row, mask) in enumerate(zip(rows, script, strict=True), 1):
            step_where = f"{where} step {number}"
            step_keys = _ESC_STEP_KEYS if mask == ESC else _STEP_KEYS
            _require(
                isinstance(row, dict) and row.keys() <= step_keys,
                f"{step_where}: unexpected step fields",
            )
            state, ready = _step(
                row,
                mask,
                instance,
                segment,
                state,
                ready,
                finished,
                pause_renders,
                step_where,
            )
            step_intervals.append((row["dispatched_ns"], row["response_ns"]))
            if not has_bomb:
                _fields(
                    state, {"bombs": episode["start"]["bombs"]}, f"{step_where} native inventory"
                )
            if not items:
                if mask == ESC:
                    _fields(
                        state,
                        {key: episode["start"][key] for key in _RESOURCES},
                        f"{step_where} native inventory",
                    )
                else:
                    _check_native(state, number, uses_d6, step_where)
            fire = None if mask == ESC else state["fire_direction"]
            effects[index + 1, number] = (fire, *(state[k] for k in _EFFECTS))
        if index < len(BASE_ACTIONS):
            _check_movement(BASE_ACTIONS[index], rows[3]["state"], where)
        elif script == _SWITCH:
            for last in (19, 33):
                _check_movement(script[last], rows[last]["state"], f"{where} step {last + 1}")
        elif script in _BUTTON_SCRIPTS:
            _check_function_button(script[1], episode, where)
        elif items:
            _check_items(script, rows, where)
        elif script in _COMBINATIONS or script == _HELD_RESET:
            offset = len(_D6_PREP) if uses_d6 else 0
            first = rows[offset + 1]["state"]
            if script[offset + 1] & E:
                _require(
                    first["triggered_received"] & E
                    and all(r["state"]["bombs"] == 1 for r in rows[: offset + 1])
                    and all(r["state"]["bombs"] == 0 for r in rows[offset + 1 :]),
                    f"{where}: combined E press did not place one bomb",
                )
        previous = state
    return isolation, starts, effects, step_intervals


def _steps_overlap(first, second):
    """Scan both ordered receipt streams; touching endpoints are not concurrent."""
    first, second = iter(first), iter(second)
    left, right = next(first, None), next(second, None)
    while left is not None and right is not None:
        if max(left[0], right[0]) < min(left[1], right[1]):
            return True
        if left[1] <= right[1]:
            left = next(first, None)
        else:
            right = next(second, None)
    return False


def _check_movement(mask, hold, where):
    # A matching pair of controllers that ignore all inputs is not a pass.
    dx = bool(mask & 8) - bool(mask & 2)
    dy = bool(mask & 4) - bool(mask & 1)
    for value, sign in ((hold["vx"], dx), (hold["vy"], dy)):
        _require((value > 0) - (value < 0) == sign, f"{where}: unexpected movement")


def _check_native(state, number, uses_d6, where):
    """Keep suppressed shooting confined to the native D6 animation."""
    using = uses_d6 and number >= 2
    animation = using and number < 20
    interpolated = uses_d6 and 3 <= number <= 20
    _fields(
        state,
        {
            "active": 105,
            "charge": 0 if using else 6,
            "card": 0,
            "pill": 0,
            "frozen_renders": 0,
            "extra_animation": int(animation),
            "queried": MOVE_MASK if animation else DIRECTION_MASK,
            "interim_queried": MOVE_MASK if interpolated else DIRECTION_MASK,
        },
        f"{where} native inventory",
    )
    if uses_d6 and number == 2:
        _require(state["triggered_received"] == SPACE, f"{where}: missing D6 use")


def _check_function_button(key, episode, where):
    states = [row["state"] for row in episode["rows"]]
    idle, first_press, held, released, second_press, final = states[:6]
    if key == E:
        starting_bombs = episode["start"]["bombs"]
        _require(
            idle["bombs"] == starting_bombs
            and first_press["triggered_received"] & E
            and first_press["bombs"] == starting_bombs - 1,
            f"{where}: first E press did not place one bomb",
        )
        _require(
            not second_press["triggered_queried"] & E
            and all(
                state["bombs"] == first_press["bombs"]
                for state in (held, released, second_press, final)
            ),
            f"{where}: missing E cooldown evidence on re-press",
        )
    else:
        _require(
            first_press["triggered_received"] == second_press["triggered_received"] == key,
            f"{where}: missing {describe(key)['keys'][0]} press or re-press",
        )


def _check_items(script, rows, where):
    """Require game effects in addition to matching input in both controllers."""
    states = [row["state"] for row in rows]
    cards = [state["card"] for state in states]
    for index, state in enumerate(states):
        charge = 0 if script == _ACTIVE and index >= 1 else 3
        _fields(state, {"active": 34, "charge": charge, "pill": 0}, f"{where} step {index + 1}")
    if script == _DROP:
        # FUN_00769480 counts 121 player passes, including interpolated passes.
        _require(cards == [8] * 60 + [0] * 3, f"{where}: unexpected Ctrl hold or drop")
        return
    if script == _CARDS:
        _require(cards[:6] == [2, 8, 8, 8, 2, 2], f"{where}: Ctrl did not switch cards")
        _require(
            cards[6:-2] == [8] * (len(cards) - 8) and cards[-2:] == [0, 0],
            f"{where}: Q did not consume one card per press",
        )
        used = states[6]
    else:
        _require(cards == [2] * len(states), f"{where}: unexpected pocket consumption")
        _require(
            states[4]["frozen_renders"] > 0 and not states[4]["triggered_received"] & Q,
            f"{where}: expected an item cut-in without a Q trigger on recovery",
        )
        used = states[1]
    _require(
        used["extra_animation"]
        and used["queried"] != DIRECTION_MASK
        and states[-4]["fire_direction"] == _FIRE_DIRECTION[16],
        f"{where}: missing item animation or shooting recovery",
    )


def check_comparison(report, config: Config):
    """Require matching starts, input receipts and effects for every candidate and switch."""
    _fields(report, {"task": "compare", "training_eligible": False}, "report")
    game_seed(report.get("seed"))
    started = _ordered(report, ("started_ns",), 1, sys.maxsize, "report")
    _ordered(report, ("finished_ns",), started + 1, sys.maxsize, "report")
    _require("error" not in report, "comparison reported an execution error")
    runtime = runtime_identity(config)
    sources = source_hashes(config)
    mod, start, effects, mod_steps = _control(report, "mod", sources, runtime, config)
    keyboard, other_start, other_effects, keyboard_steps = _control(
        report, "keyboard", sources, runtime, config
    )
    _require(
        all(a != b for a, b in zip(mod, keyboard, strict=True)),
        "mod and keyboard share a game instance or isolation resource",
    )
    _require(
        _steps_overlap(mod_steps, keyboard_steps),
        "mod and keyboard step timing does not strictly overlap",
    )
    _require(start == other_start, "controller outcomes differ at reset")
    for (episode, step), values in effects.items():
        other = other_effects[episode, step]
        if values != other:
            fields = ("fire_direction", *_EFFECTS)
            diff = {key: (a, b) for key, a, b in zip(fields, values, other, strict=True) if a != b}
            error = ValueError(
                f"controller outcomes differ in episode {episode} step {step}: {', '.join(diff)}"
            )
            # Failed comparisons publish no report. Retain the differing validated
            # numbers without logging a replay, local paths or native log contents.
            details = "; ".join(f"{k}: mod={a} keyboard={b}" for k, (a, b) in diff.items())
            error.add_note(f"mask={SCRIPTS[episode - 1][step - 1]}; {details}")
            raise error
    return [{**describe(mask), "enabled": True} for mask in CANDIDATES]


def verified_actions(
    path: Path | str | None = None, *, config: Config | str | Path | None = None
) -> tuple[int, ...]:
    """Validate a local comparison before returning the approved masks in binding order."""
    cfg = load_config(config)
    path = cfg.paths.action_report if path is None else Path(path)
    check_private_path(path)
    _require(path.is_file() and not path.is_symlink(), f"expected a local action report: {path}")
    with path.open("rb") as stream:
        data = stream.read(MAX_REPORT_BYTES + 1)
    _require(len(data) <= MAX_REPORT_BYTES, "comparison exceeds 4 MiB")
    try:
        report = json.loads(
            data,
            object_pairs_hook=_unique_object,
            parse_float=_finite_number,
            parse_constant=_finite_number,
        )
    except RecursionError as exc:
        raise ValueError("excessive JSON nesting") from exc
    _fields(report, {"passed": True}, "report")
    table = check_comparison(report, cfg)
    _require(_equal(report.get("actions"), table), "reported actions differ from raw comparison")
    return tuple(row["mask"] for row in table)
