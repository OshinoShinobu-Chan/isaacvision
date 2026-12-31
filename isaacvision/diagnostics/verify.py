"""Recompute the action allowlist from the two controllers' original receipts."""

import hashlib
import json
import math
import re
import sys
from pathlib import Path

from ..bridge.actions import (
    BASE_ACTIONS,
    CANDIDATES,
    CTRL,
    DIRECTION_MASK,
    ESC,
    FUNCTION_MASK,
    KEYS,
    MOVE_MASK,
    SHOOT_MASK,
    SPACE,
    E,
    Q,
    describe,
)
from ..bridge.protocol import FRAME_FIELDS, check_step, decode_frame, game_seed
from ..config import Config, load_config
from ..env.launch import GAME_SHA, ROOT

_SWITCH = (8, 2, 0, 16, 64, 0) + (24,) * 14 + (34,) * 14 + (0,) * 4
# Separate straight and diagonal movement for E. The ordinary J835 bomb has
# a 45-tick fuse (FUN_0067aba0 / FUN_0067ae90); knockback velocity can vary
# even on repetitions with the same controller. Compare every pre-blast step.
_BOMB_BATCHES = tuple(
    tuple(code for code in BASE_ACTIONS if ((code & MOVE_MASK).bit_count() == 2) == diagonal)
    for diagonal in (False, True)
)
_COMBINATIONS = tuple(
    (0, *(base | functions for base in batch), 0)
    for functions in range(CTRL, FUNCTION_MASK + 1, CTRL)
    for batch in (_BOMB_BATCHES if functions & E else (BASE_ACTIONS,))
)
_ESCAPE = (24, ESC, ESC, 0, ESC, ESC, 8, 0)
_BUTTON_SCRIPTS = tuple((0, key, key, 0, key, 0) for key in (CTRL, SPACE, Q, E))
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
    + (_ESCAPE,)
    + _BUTTON_SCRIPTS
    + ITEM_SCRIPTS
)
MAX_REPORT_BYTES = 4 << 20
_RESOURCES = ("bombs", "active", "charge", "card", "pill")
_START = (
    "seed",
    "stage",
    "room",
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
        "mod/main.lua",
        "uv.lock",
        "tools/wine-arm64",
        "isaacvision/config/settings.py",
        "isaacvision/bridge/actions.py",
        "isaacvision/bridge/protocol.py",
        "isaacvision/bridge/x11.py",
        "isaacvision/env/core.py",
        "isaacvision/env/launch.py",
        "isaacvision/diagnostics/compare.py",
        "isaacvision/diagnostics/verify.py",
    )
    sources = {name: ROOT / name for name in files}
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
        {"run": old["run"], "step": old["step"] + 1, "character": old["character"]},
        where,
    )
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


def _isolation(result, control):
    instance = result.get("instance")
    _require(
        isinstance(instance, str) and re.fullmatch(r"[0-9a-f]{32}", instance),
        f"{control}: invalid instance",
    )
    isolation = result.get("isolation")
    _require(isinstance(isolation, dict), f"{control}: missing isolation")
    display, port, prefix = (isolation.get(k) for k in ("display", "port", "prefix"))
    _require(
        isinstance(display, str) and re.fullmatch(r":(?:0|[1-9][0-9]*)", display),
        f"{control}: invalid display",
    )
    _require(type(port) is int and 0 < port <= 65535, f"{control}: invalid port")
    _require(isinstance(prefix, str) and prefix.strip(), f"{control}: invalid prefix")
    return instance, display, port, prefix


def _control(report, control, sources, config):
    result = report.get(control)
    _require(isinstance(result, dict), f"missing {control} evidence")
    _fields(
        result.get("metadata"),
        {
            "authorized": True,
            "training_eligible": False,
            "control": control,
            "game_sha256": GAME_SHA,
            "game": "v1.7.9b.J835",
            "platform": "Linux/Wine",
            "seed": report["seed"],
            "bindings": list(KEYS),
            **render_settings(config),
            "frame_repeat": 1,
            "sources": sources,
            "clock": "monotonic_ns",
        },
        f"{control} metadata",
    )
    isolation = _isolation(result, control)
    instance = isolation[0]
    episodes = result.get("episodes")
    _require(
        isinstance(episodes, list) and len(episodes) == len(SCRIPTS),
        f"{control}: wrong number of episodes",
    )
    seed = game_seed(report["seed"])
    pause_renders = config.display.pause_renders
    ready, finished = report["started_ns"], report["finished_ns"]
    previous, starts, effects = None, {}, {}
    for index, (episode, script) in enumerate(zip(episodes, SCRIPTS, strict=True)):
        where = f"{control} episode {index + 1}"
        _require(isinstance(episode, dict), f"{where}: expected an object")
        rows = episode.get("rows")
        _require(isinstance(rows, list) and len(rows) == len(script), f"{where}: incomplete script")
        ready = _ordered(episode, ("ready_ns",), ready + 1, finished, where)
        state = _frame(episode.get("start"), seed, where)
        _require(state["run"] >= 2 and state["tick"] >= 10, f"{where}: invalid reset")
        if previous is not None:
            _require(
                state["run"] == previous["run"] + 1 and state["present"] > previous["present"],
                f"{where}: invalid run or present boundary",
            )
        segment = f"{instance}:{state['run']}"
        _fields(episode, {"segment": segment}, where)
        _fields(
            state,
            {
                "step": 0,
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
            _fields(state, {"active": 34, "charge": 3, "card": 2, "pill": 0}, where)
        signature = tuple(state[k] for k in _START)
        _require(
            signature == starts.setdefault(items, signature),
            f"{where}: inconsistent starting state",
        )
        for number, (row, mask) in enumerate(zip(rows, script, strict=True), 1):
            state, ready = _step(
                row,
                mask,
                instance,
                segment,
                state,
                ready,
                finished,
                pause_renders,
                f"{where} step {number}",
            )
            if not items and mask != ESC:
                _require(
                    state["queried"] == state["interim_queried"] == DIRECTION_MASK
                    and not state["frozen_renders"],
                    f"{where}: incomplete direction queries in standard comparison",
                )
            fire = None if mask == ESC else state["fire_direction"]
            effects[index + 1, number] = (fire, *(state[k] for k in _EFFECTS))
        if index < len(BASE_ACTIONS):
            _check_movement(BASE_ACTIONS[index], episode, where)
        elif script in _BUTTON_SCRIPTS:
            _check_function_button(script[1], episode, where)
        elif items:
            _check_items(script, rows, where)
        elif script in _COMBINATIONS and script[1] & E:
            first = rows[1]["state"]
            _require(
                first["triggered_received"] & E and first["bombs"] == episode["start"]["bombs"] - 1,
                f"{where}: combined E press did not place one bomb",
            )
        previous = state
    return isolation, starts, effects


def _check_movement(mask, episode, where):
    # A matching pair of controllers that ignore all inputs is not a pass.
    hold = episode["rows"][3]["state"]
    dx = bool(mask & 8) - bool(mask & 2)
    dy = bool(mask & 4) - bool(mask & 1)
    for value, sign in ((hold["vx"], dx), (hold["vy"], dy)):
        _require((value > 0) - (value < 0) == sign, f"{where}: unexpected movement")


def _check_function_button(key, episode, where):
    states = [row["state"] for row in episode["rows"]]
    idle, first_press, held, released, second_press, final = states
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
        _require(
            states[0]["charge"] == 3
            and all(s["active"] == 34 and s["charge"] == 0 and s["card"] == 2 for s in states[1:]),
            f"{where}: unexpected active charge or pocket consumption",
        )
        _require(states[4]["frozen_renders"] > 0, f"{where}: missing item cut-in")
        used = states[1]
    _require(
        used["extra_animation"]
        and used["queried"] != DIRECTION_MASK
        and states[-4]["fire_direction"] == _FIRE_DIRECTION[16],
        f"{where}: missing item animation or shooting recovery",
    )


def check_comparison(report, config: Config):
    """Require matching starts, input receipts and effects for every candidate and switch."""
    _fields(
        report, {"task": "compare", "training_eligible": False, "game_sha256": GAME_SHA}, "report"
    )
    game_seed(report.get("seed"))
    started = _ordered(report, ("started_ns",), 1, sys.maxsize, "report")
    _ordered(report, ("finished_ns",), started + 1, sys.maxsize, "report")
    _require("error" not in report, "comparison reported an execution error")
    sources = source_hashes(config)
    mod, start, effects = _control(report, "mod", sources, config)
    keyboard, other_start, other_effects = _control(report, "keyboard", sources, config)
    _require(
        all(a != b for a, b in zip(mod, keyboard, strict=True)),
        "mod and keyboard share a game instance or isolation resource",
    )
    _require(start == other_start, "controller outcomes differ at reset")
    for (episode, step), values in effects.items():
        other = other_effects[episode, step]
        if values != other:
            fields = ("fire_direction", *_EFFECTS)
            diff = [key for key, a, b in zip(fields, values, other, strict=True) if a != b]
            raise ValueError(
                f"controller outcomes differ in episode {episode} step {step}: {', '.join(diff)}"
            )
    return [{**describe(mask), "enabled": True} for mask in CANDIDATES]


def verified_actions(
    path: Path | str | None = None, *, config: Config | str | Path | None = None
) -> tuple[int, ...]:
    """Validate a local comparison before returning the approved masks in binding order."""
    cfg = load_config(config)
    path = cfg.paths.action_report if path is None else Path(path)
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
