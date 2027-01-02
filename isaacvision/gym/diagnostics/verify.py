"""Recompute the action allowlist from the two controllers' original receipts."""

import hashlib
import json
import math
import re
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import cast

from isaacvision.config.loader import PROJECT_ROOT
from isaacvision.config.paths import open_regular, resolve_nonprivate_path

from .._paths import GYM_ROOT, MOD_DIR, WINE_WRAPPER
from ..admission.evidence import check_log_advance, is_digest, recorded_proof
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
from ..bridge.protocol import Frame, check_step, clean_reset, game_seed, recorded_frame
from ..config import Config, load_config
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
SCRIPTS: tuple[tuple[int, ...], ...] = (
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
        MOD_DIR / "iv_scene.lua",
        MOD_DIR / "metadata.xml",
        PROJECT_ROOT / "isaacvision/__init__.py",
        PROJECT_ROOT / "isaacvision/config/__init__.py",
        PROJECT_ROOT / "isaacvision/config/loader.py",
        PROJECT_ROOT / "isaacvision/config/paths.py",
        PROJECT_ROOT / "uv.lock",
        WINE_WRAPPER,
        GYM_ROOT / "__init__.py",
        GYM_ROOT / "_paths.py",
        GYM_ROOT / "config/__init__.py",
        GYM_ROOT / "config/commands.py",
        GYM_ROOT / "config/settings.py",
        GYM_ROOT / "observation/__init__.py",
        GYM_ROOT / "observation/public.py",
        GYM_ROOT / "bridge/__init__.py",
        GYM_ROOT / "bridge/actions.py",
        GYM_ROOT / "bridge/protocol.py",
        GYM_ROOT / "bridge/scene.py",
        GYM_ROOT / "bridge/x11.py",
        GYM_ROOT / "admission/__init__.py",
        GYM_ROOT / "admission/save.py",
        GYM_ROOT / "admission/evidence.py",
        GYM_ROOT / "admission/import_save.py",
        GYM_ROOT / "admission/session.py",
        GYM_ROOT / "env/__init__.py",
        GYM_ROOT / "env/core.py",
        GYM_ROOT / "env/install.py",
        GYM_ROOT / "env/launch.py",
        GYM_ROOT / "env/sandbox.py",
        GYM_ROOT / "diagnostics/__init__.py",
        GYM_ROOT / "diagnostics/compare.py",
        GYM_ROOT / "diagnostics/runtime_identity.py",
        GYM_ROOT / "diagnostics/verify.py",
    )
    if config.display.hide_minimap:
        files += (
            GYM_ROOT / "minimap/__init__.py",
            GYM_ROOT / "minimap/build.py",
            GYM_ROOT / "minimap/metadata.xml",
        )
    sources = {path.relative_to(PROJECT_ROOT).as_posix(): path for path in files}
    # A third-party DLL can live anywhere; only its content belongs in the report.
    sources["socket/core.dll"] = resolve_nonprivate_path(
        config.paths.luasocket, game_dir=config.paths.game_dir
    )
    hashes = {}
    for name, path in sources.items():
        with open_regular(path) as (stream, _):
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


def _require(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        _require(key not in result, f"duplicate JSON field: {key}")
        result[key] = value
    return result


def _finite_number(text: str) -> float:
    value = float(text)
    _require(math.isfinite(value), "non-finite JSON number")
    return value


def _decode_report(data: bytes) -> object:
    try:
        return json.loads(
            data,
            object_pairs_hook=_unique_object,
            parse_float=_finite_number,
            parse_constant=_finite_number,
        )
    except RecursionError as exc:
        raise ValueError("excessive JSON nesting") from exc


def _equal(actual: object, expected: object) -> bool:
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, list):
        items = cast(list[object], actual)
        return len(items) == len(expected) and all(
            _equal(a, b) for a, b in zip(items, expected, strict=False)
        )
    if isinstance(expected, dict):
        fields = cast(dict[str, object], actual)
        return fields.keys() == expected.keys() and all(
            _equal(fields[k], v) for k, v in expected.items()
        )
    return actual == expected


def _object(record: object, where: str) -> dict:
    if not isinstance(record, dict):
        raise ValueError(f"{where}: expected an object")
    return record


def _fields(record: Mapping[str, object], expected: Mapping[str, object], where: str) -> None:
    for key, value in expected.items():
        _require(_equal(record.get(key), value), f"{where}: inconsistent {key}")


def _ordered(
    record: Mapping[str, object], keys: Iterable[str], lower: int, upper: int, where: str
) -> int:
    for key in keys:
        value = record.get(key)
        if type(value) is not int or not lower <= value <= upper:
            raise ValueError(f"{where}: invalid {key}")
        lower = value
    return lower


def _reset_frame(raw: object, seed: str, run: int, where: str) -> Frame:
    state = recorded_frame(raw, seed, where)
    _fields(state, dict(run=run, step=0, stage=1, clear=1, extra_animation=0), where)
    _require(state["tick"] >= 10, f"{where}: invalid reset tick")
    _require(clean_reset(state), f"{where}: invalid initial player or residual input")
    return state


def _step_ready(row: dict[str, object], old_ready: int, window: tuple[int, int], where: str) -> int:
    ready = _ordered(
        row, ("selected_ns", "dispatched_ns", "response_ns", "ready_ns"), *window, where
    )
    _require(ready > old_ready, f"{where}: sample time did not advance")
    return ready


def _check_escape(
    row: dict[str, object], old: Frame, state: Frame, pause_renders: int, where: str
) -> None:
    transition = "resume" if old["paused"] else "pause"
    _require(row.get("transition") == transition, f"{where}: inconsistent transition")
    edge = row.get("escape_present")
    if type(edge) is not int or not old["present"] < edge < state["present"]:
        raise ValueError(f"{where}: invalid escape_present")
    if transition == "pause" and state["present"] - edge < pause_renders:
        raise ValueError(f"{where}: insufficient paused renders after Esc")


def _check_gameplay_queries(state: Frame, mask: int, where: str) -> None:
    # Beyond input pairing, controlled-room diagnostics require the native
    # queries and a matching firing outcome.
    shoot_queries = SHOOT_MASK if state["queried"] == DIRECTION_MASK else 0
    pressed = CTRL | SPACE | shoot_queries
    triggered = CTRL | SPACE | Q
    _require(state["pressed_queried"] & pressed == pressed, f"{where}: missing pressed queries")
    _require(
        state["triggered_queried"] & triggered == triggered, f"{where}: missing trigger queries"
    )
    _require(
        mask == ESC or state["fire_direction"] == _FIRE_DIRECTION[mask & shoot_queries],
        f"{where}: unexpected shooting or release",
    )


def _step(
    row: dict[str, object],
    mask: int,
    instance: str,
    segment: str,
    old: Frame,
    old_ready: int,
    window: tuple[int, int],
    pause_renders: int,
    where: str,
) -> tuple[Frame, int]:
    """Audit one recorded receipt against its source draw and the actual IV2 input."""
    ready = _step_ready(row, old_ready, window, where)
    state = recorded_frame(row.get("state"), old["seed"], where)
    _fields(
        state,
        {"step": old["step"] + 1, **{k: old[k] for k in ("run", "character", "stage", "room")}},
        where,
    )
    _fields(
        row,
        {
            "kind": "step",
            "instance": instance,
            "segment": segment,
            "source_ready_ns": old_ready,
            "source_tick": old["tick"],
            "source_present": old["present"],
            **dict.fromkeys(("proposed", "selected", "dispatched", "received"), mask),
            "terminated": False,
            "truncated": False,
            "valid": True,
            "paired": True,
            "dropped": 0,
            "intervening_renders": state["present"] - old["present"] - 1,
            "paused": bool(state["paused"]),
        },
        where,
    )
    _require(
        "reason" not in row and type(row.get("identical_pixels")) is bool,
        f"{where}: invalid step evidence",
    )
    if mask == ESC:
        _check_escape(row, old, state, pause_renders, where)
    elif "transition" in row or "escape_present" in row:
        raise ValueError(f"{where}: unexpected Esc transition evidence")
    if not check_step(old, state, mask)[1]:
        if state["paused"]:
            # Identify the changed resource in the diagnostic on failure only.
            keys = ("red_hearts", "soul_hearts", *_RESOURCES)
            _fields(state, {key: old[key] for key in keys}, where)
        raise ValueError(f"{where}: invalid frame pairing or input receipts")
    if not state["paused"]:
        _check_gameplay_queries(state, mask, where)
    return state, ready


def _isolation(result: Mapping[str, object], control: str) -> tuple[str, str, int, str, str]:
    instance = result.get("instance")
    if not isinstance(instance, str) or not _INSTANCE.fullmatch(instance):
        raise ValueError(f"{control}: invalid instance")
    isolation = result.get("isolation")
    if not isinstance(isolation, dict):
        raise ValueError(f"{control}: missing isolation")
    keys = ("display", "port", "prefix", "save_id")
    display = isolation.get("display")
    if not isinstance(display, str) or not re.fullmatch(r":(?:0|[1-9][0-9]*)", display):
        raise ValueError(f"{control}: invalid display")
    port = isolation.get("port")
    if type(port) is not int or not 0 < port <= 65535:
        raise ValueError(f"{control}: invalid port")
    prefix = isolation.get("prefix")
    if (
        not isinstance(prefix, str)
        or prefix in (".", "..")
        or not re.fullmatch(r"[a-zA-Z0-9_.-]+", prefix)
    ):
        raise ValueError(f"{control}: invalid prefix")
    save_id = isolation.get("save_id")
    if not is_digest(save_id):
        raise ValueError(f"{control}: invalid save_id")
    _require(isolation.keys() == set(keys), f"{control}: unexpected isolation fields")
    return instance, display, port, prefix, save_id


def _cold_start(
    episode: dict, baseline_sha256: str | None, instance: str, save_id: str, where: str
) -> dict:
    if baseline_sha256 is None:
        raise ValueError(f"{where}: missing admission.baseline_sha256")
    return recorded_proof(
        episode.get("cold_start"), baseline_sha256, instance, where, save_id=save_id
    )


def _reset_admission(
    episode: dict, state: Frame, last: dict, seen_logs: set[str], where: str
) -> dict:
    """Check each reset against its frame and the preceding native log summary."""
    where = f"{where} admission"
    proof = recorded_proof(
        episode.get("admission"),
        last["baseline_sha256"],
        last["instance"],
        where,
        state=state,
        save_id=last["save_id"],
    )
    check_log_advance(last, proof, seen_logs, where)
    return proof


def _control(report, control, seed: str, sources, runtime, config: Config):
    result = report.get(control)
    _require(isinstance(result, dict), f"missing {control} evidence")
    _fields(
        _object(result.get("metadata"), f"{control} metadata"),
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
    baseline_sha256 = config.admission.baseline_sha256
    pause_renders = config.display.pause_renders
    ready, finished = report["started_ns"], report["finished_ns"]
    previous_present, starts, effects = 0, {}, {}
    last_admission, seen_logs = None, set()
    step_intervals = []
    for index, (episode, script) in enumerate(zip(episodes, SCRIPTS, strict=True)):
        where = f"{control} episode {index + 1}"
        episode = _object(episode, where)
        rows = episode.get("rows")
        if not isinstance(rows, list) or len(rows) != len(script):
            raise ValueError(f"{where}: incomplete script")
        ready = _ordered(episode, ("ready_ns",), ready + 1, finished, where)
        run = index + 2
        state = _reset_frame(episode.get("start"), seed, run, where)
        if last_admission is None:
            last_admission = _cold_start(
                episode, baseline_sha256, instance, save_id, f"{where} cold_start"
            )
            seen_logs.add(last_admission["log_sha256"])
        else:
            _require("cold_start" not in episode, f"{where}: repeated cold_start")
            _require(
                state["present"] > previous_present,
                f"{where}: invalid run or present boundary",
            )
        last_admission = _reset_admission(episode, state, last_admission, seen_logs, where)
        segment = f"{instance}:{run}"
        _fields(episode, {"segment": segment}, where)
        _fields(state, {"fire_direction": -1}, where)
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
                (ready, finished),
                pause_renders,
                step_where,
            )
            step_intervals.append((row["dispatched_ns"], row["response_ns"]))
            if mask == ESC:
                # check_step already binds paused resources to the preceding draw.
                if not state["paused"]:
                    _fields(
                        state,
                        {key: episode["start"][key] for key in _RESOURCES},
                        f"{step_where} native inventory",
                    )
            else:
                if not has_bomb:
                    _fields(
                        state,
                        {"bombs": episode["start"]["bombs"]},
                        f"{step_where} native inventory",
                    )
                if not items:
                    _check_native(state, number, uses_d6, step_where)
            fire = None if mask == ESC else state["fire_direction"]
            effects[index + 1, number] = (fire, *(state[k] for k in _EFFECTS))
        if index < len(BASE_ACTIONS):
            _check_movement(BASE_ACTIONS[index], rows[3]["state"], where)
        elif script == _SWITCH:
            for last in (19, 33):
                _check_movement(_SWITCH[last], rows[last]["state"], f"{where} step {last + 1}")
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
        previous_present = state["present"]
    return isolation, starts, effects, step_intervals


def _steps_overlap(first: Iterable[tuple[int, int]], second: Iterable[tuple[int, int]]) -> bool:
    """Scan both ordered receipt streams; touching endpoints are not concurrent."""
    left_steps, right_steps = iter(first), iter(second)
    left, right = next(left_steps, None), next(right_steps, None)
    while left is not None and right is not None:
        if max(left[0], right[0]) < min(left[1], right[1]):
            return True
        if left[1] <= right[1]:
            left = next(left_steps, None)
        else:
            right = next(right_steps, None)
    return False


def _check_movement(mask: int, hold: Frame, where: str) -> None:
    # A matching pair of controllers that ignore all inputs is not a pass.
    dx = bool(mask & 8) - bool(mask & 2)
    dy = bool(mask & 4) - bool(mask & 1)
    for value, sign in ((hold["vx"], dx), (hold["vy"], dy)):
        _require((value > 0) - (value < 0) == sign, f"{where}: unexpected movement")


def _check_native(state: Frame, number: int, uses_d6: bool, where: str) -> None:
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


def check_comparison(report: dict, config: Config) -> list[dict]:
    """Require matching starts, input receipts and effects for every candidate and switch."""
    _fields(report, {"task": "compare", "training_eligible": False}, "report")
    seed = game_seed(report.get("seed"))
    started = _ordered(report, ("started_ns",), 1, sys.maxsize, "report")
    _ordered(report, ("finished_ns",), started + 1, sys.maxsize, "report")
    _require("error" not in report, "comparison reported an execution error")
    runtime = runtime_identity(config)
    sources = source_hashes(config)
    mod, start, effects, mod_steps = _control(report, "mod", seed, sources, runtime, config)
    keyboard, other_start, other_effects, keyboard_steps = _control(
        report, "keyboard", seed, sources, runtime, config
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


def _read_report(path: Path, label: str, config: Config) -> bytes:
    target = resolve_nonprivate_path(path, game_dir=config.paths.game_dir)
    error = f"expected a regular local {label} report"
    _require(not path.is_symlink(), error)
    try:
        with open_regular(target) as (stream, _):
            data = stream.read(MAX_REPORT_BYTES + 1)
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise ValueError(error) from exc
    _require(len(data) <= MAX_REPORT_BYTES, f"{label} report exceeds 4 MiB")
    return data


def _verified_comparison(data: bytes, config: Config) -> dict:
    """Return the exact report whose controllers, dependencies and action table passed review."""
    report = _object(_decode_report(data), "report")
    _require(report.get("passed") is True, "report: inconsistent passed")
    table = check_comparison(report, config)
    _require(_equal(report.get("actions"), table), "reported actions differ from raw comparison")
    return report


def verified_evidence(config: Config) -> dict:
    """Bind the runtime, sources and digest to a single verified action report."""
    data = _read_report(config.paths.action_report, "comparison", config)
    report = _verified_comparison(data, config)
    # Both controllers matched the same runtime and sources in check_comparison.
    metadata = report["mod"]["metadata"]
    return dict(
        runtime_identity=metadata["runtime_identity"],
        sources=metadata["sources"],
        comparison_sha256=hashlib.sha256(data).hexdigest(),
    )


def verified_actions(
    path: Path | str | None = None, *, config: Config | str | Path | None = None
) -> tuple[int, ...]:
    """Validate a local comparison before returning the approved masks in binding order."""
    cfg = load_config(config)
    path = cfg.paths.action_report if path is None else Path(path)
    _verified_comparison(_read_report(path, "comparison", cfg), cfg)
    return CANDIDATES
