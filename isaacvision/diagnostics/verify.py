"""Recompute the action allowlist from the two controllers' original receipts."""

import hashlib
import json
import math
import re
import sys
from pathlib import Path

from ..bridge.actions import CANDIDATES, KEYS, describe
from ..bridge.protocol import FRAME_FIELDS, decode_frame, game_seed
from ..config import Config, load_config
from ..env.launch import GAME_SHA, ROOT

_SWITCH = (8, 2, 0, 16, 64, 0) + (24,) * 14 + (34,) * 14 + (0,) * 4
SCRIPTS = tuple((0, mask, mask, mask, 0, 0) for mask in CANDIDATES) + (_SWITCH,)
_MAX_BYTES = 4 << 20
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
)
_EFFECTS = ("x", "y", "vx", "vy", "fire_direction")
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


def _step(row, mask, instance, segment, old, old_ready, finished, where):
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
            "intervening_renders": 1,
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
    _require(state["pressed_queried"] & 240 == 240, f"{where}: missing pressed queries")
    _require(
        state["fire_direction"] == _FIRE_DIRECTION[mask & 240],
        f"{where}: unexpected shooting or release",
    )
    _fields(
        state,
        {
            "run": old["run"],
            "step": old["step"] + 1,
            "character": old["character"],
            "input_tick": state["tick"],
            "tick": old["tick"] + 1,
            "present": old["present"] + 2,
            "controls": 1,
            "queried": 255,
            "interim_queried": 255,
            "received": mask,
            "interim_received": old["received"],
            "pressed_received": mask & state["pressed_queried"],
        },
        where,
    )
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
    ready, finished = report["started_ns"], report["finished_ns"]
    previous, start, effects = None, None, []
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
            },
            where,
        )
        signature = tuple(state[k] for k in _START)
        if start is None:
            start = signature
        _require(signature == start, f"{where}: inconsistent starting state")
        for number, (row, mask) in enumerate(zip(rows, script, strict=True), 1):
            state, ready = _step(
                row, mask, instance, segment, state, ready, finished, f"{where} step {number}"
            )
            effects.append(tuple(state[k] for k in _EFFECTS))
        if index < len(CANDIDATES):
            _check_movement(CANDIDATES[index], episode, where)
        previous = state
    return isolation, start, effects


def _check_movement(mask, episode, where):
    # A matching pair of controllers that ignore all inputs is not a pass.
    hold = episode["rows"][3]["state"]
    dx = bool(mask & 8) - bool(mask & 2)
    dy = bool(mask & 4) - bool(mask & 1)
    for value, sign in ((hold["vx"], dx), (hold["vy"], dy)):
        _require((value > 0) - (value < 0) == sign, f"{where}: unexpected movement")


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
    _require(start == other_start and effects == other_effects, "controller outcomes differ")
    return [{**describe(mask), "enabled": True} for mask in CANDIDATES]


def verified_actions(
    path: Path | str | None = None, *, config: Config | str | Path | None = None
) -> tuple[int, ...]:
    """Validate a local comparison before returning the approved masks in binding order."""
    cfg = load_config(config)
    path = cfg.paths.action_report if path is None else Path(path)
    _require(path.is_file() and not path.is_symlink(), f"expected a local action report: {path}")
    with path.open("rb") as stream:
        data = stream.read(_MAX_BYTES + 1)
    _require(len(data) <= _MAX_BYTES, "comparison exceeds 4 MiB")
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
