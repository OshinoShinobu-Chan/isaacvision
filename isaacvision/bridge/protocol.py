"""Bounded local protocol shared with the J835 Lua bridge."""

import math
import socket
from time import monotonic

from .actions import DIRECTION_MASK, ESC, FUNCTION_MASK, MOVE_MASK, SHOOT, E

_ALPHABET = "ABCDEFGHJKLMNPQRSTWXYZ01234V6789"


def game_seed(seed: int) -> str:
    """Encode an ordinary J835 seed (FUN_0093df80; zero is reserved)."""
    if type(seed) is not int or not 1 <= seed <= 0xFFFFFFFF:
        raise ValueError("seed must be an integer in [1, 4294967295]")
    check, n = 0, seed
    while n:
        check = (check + n) & 255
        check = ((check << 1) & 255) | (check >> 7)
        n >>= 5
    value = ((seed ^ 0x0FEF7FFD) << 8) | check
    text = "".join(_ALPHABET[(value >> shift) & 31] for shift in range(35, -1, -5))
    return text[:4] + " " + text[4:]


def read_packet(conn: socket.socket, instance: str, timeout: float) -> list[str]:
    """Read one bounded response. A lockstep peer must not pipeline packets."""
    buf = bytearray()
    deadline = monotonic() + timeout
    while b"\n" not in buf:
        left = deadline - monotonic()
        if left <= 0:
            raise TimeoutError("game response deadline")
        conn.settimeout(left)
        chunk = conn.recv(2048 - len(buf))
        if not chunk:
            raise ConnectionError("game disconnected")
        buf.extend(chunk)
        if len(buf) >= 2048:
            raise ValueError("oversized bridge packet")
    if buf.count(b"\n") != 1 or not buf.endswith(b"\n"):
        raise ValueError("unsolicited or trailing bytes from bridge")
    parts = buf[:-1].decode("ascii").split("|")
    if len(parts) < 4 or parts[:2] != ["IV2", instance]:
        raise ValueError("wrong protocol or game instance")
    if parts[2] == "STOP":
        raise ConnectionAbortedError("game stopped: " + parts[3])
    return parts[2:]


FRAME_FIELDS = (
    "run",
    "step",
    "tick",
    "seed",
    "character",
    "stage",
    "room",
    "x",
    "y",
    "vx",
    "vy",
    "red_hearts",
    "soul_hearts",
    "fire_direction",
    "clear",
    "controls",
    "queried",
    "received",
    "interim_queried",
    "interim_received",
    "input_tick",
    "pressed_queried",
    "pressed_received",
    "triggered_queried",
    "triggered_received",
    "buttons",
    "bombs",
    "active",
    "charge",
    "card",
    "pill",
    "paused",
    "held_shoot",
    "extra_animation",
    "frozen_renders",
    "present",
)


def decode_frame(parts: list[str], expected_seed: str) -> dict:
    """Validate IV2 frame fields, including counters and button evidence."""
    if len(parts) != len(FRAME_FIELDS) + 1 or parts[0] != "FRAME":
        raise ValueError("expected a single IV2 frame")
    out = {}
    for key, raw in zip(FRAME_FIELDS, parts[1:], strict=True):
        if key == "seed":
            if raw != expected_seed:
                raise ValueError(f"requested {expected_seed}, game started {raw!r}")
            out[key] = raw
        elif key in ("x", "y", "vx", "vy"):
            value = float(raw)
            if not math.isfinite(value):
                raise ValueError(f"invalid {key}")
            out[key] = value
        else:
            number = int(raw)
            if str(number) != raw or not -(2**31) <= number < 2**31:
                raise ValueError(f"invalid {key}")
            if number < 0 and key not in ("room", "fire_direction"):
                raise ValueError(f"negative {key}")
            out[key] = number
    if (
        min(out["run"], out["tick"], out["present"]) <= 0
        or out["controls"] not in (0, 1)
        or out["clear"] not in (0, 1)
        or out["paused"] not in (0, 1)
        or out["buttons"] & ~FUNCTION_MASK
        or out["held_shoot"] not in SHOOT
        or out["extra_animation"] not in (0, 1)
    ):
        raise ValueError("invalid frame counters or button evidence")
    for queried, received, mask in (
        ("queried", "received", DIRECTION_MASK),
        ("interim_queried", "interim_received", DIRECTION_MASK),
        ("pressed_queried", "pressed_received", DIRECTION_MASK | FUNCTION_MASK),
        ("triggered_queried", "triggered_received", FUNCTION_MASK),
    ):
        if out[queried] & ~mask or out[received] & ~out[queried]:
            raise ValueError(f"invalid {queried} or {received} button evidence")
    return out


def _direction_queries(queried: int, animation: int) -> bool:
    # FUN_007435f0 skips the four shooting queries together during an extra
    # animation (e.g. using a card). All movement queries remain mandatory.
    return queried == DIRECTION_MASK or (animation == 1 and queried == MOVE_MASK)


def check_step(old: dict, state: dict, mask: int, pause_renders: int) -> tuple[bool, bool]:
    """Check update timing and actual input queries in live and recorded IV2 frames.

    The pause menu renders without advancing the world. Resuming completes one
    neutral update. A held button and an engine request for its rising edge are
    different facts: for example J835 omits the bomb query during cooldown.
    """
    tick_delta = state["tick"] - old["tick"]
    renders = state["present"] - old["present"]
    if mask == ESC and not old["paused"]:
        paired = state["paused"] == 1 and tick_delta == 0 and renders > pause_renders
        valid = (
            paired
            and not any(
                state[key]
                for key in (
                    "queried",
                    "interim_queried",
                    "input_tick",
                    "pressed_queried",
                    "triggered_queried",
                    "buttons",
                    "held_shoot",
                    "frozen_renders",
                )
            )
            and all(
                state[key] == old[key]
                for key in ("stage", "room", "bombs", "active", "charge", "card", "pill")
            )
        )
        return paired, valid

    resuming = mask == ESC and old["paused"] == 1
    frozen = state["frozen_renders"]
    if resuming:
        timing = renders > 1 and frozen == 0
    else:
        timing = (
            not old["paused"]
            and renders == 2 + frozen
            and (frozen == 0 or old["extra_animation"] == 1)
        )
    paired = (
        not state["paused"]
        and tick_delta == 1
        and state["input_tick"] == state["tick"]
        and _direction_queries(state["queried"], state["extra_animation"])
        and _direction_queries(state["interim_queried"], old["extra_animation"])
        and bool(state["controls"])
        and timing
    )
    edges = 0 if frozen else (mask & FUNCTION_MASK) & ~old["buttons"]
    valid = (
        paired
        and state["received"] == mask & state["queried"]
        and state["interim_received"] == held_mask(old) & state["interim_queried"]
        and held_mask(state) == (0 if resuming else mask)
        and state["pressed_received"] == mask & state["pressed_queried"]
        and state["triggered_received"] == edges & state["triggered_queried"]
        and not (edges & ~E & ~state["triggered_queried"])
    )
    return paired, valid


def held_mask(state: dict) -> int:
    """Combine observed movement with held shooting and function buttons."""
    return (state["received"] & MOVE_MASK) | state["held_shoot"] | state["buttons"]
