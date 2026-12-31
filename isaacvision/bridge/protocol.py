"""Bounded local protocol shared with the J835 Lua bridge."""

import math
import socket
from time import monotonic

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
    if len(parts) < 4 or parts[:2] != ["IV1", instance]:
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
    "present",
)


def decode_frame(parts: list[str], expected_seed: str) -> dict:
    """Reject ambiguous field counts, non-finite positions and foreign starts."""
    if len(parts) != len(FRAME_FIELDS) + 1 or parts[0] != "FRAME":
        raise ValueError("expected a single IV1 frame")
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
        or out["queried"] > 255
        or out["received"] & ~out["queried"]
        or out["interim_queried"] > 255
        or out["interim_received"] & ~out["interim_queried"]
        or out["pressed_queried"] > 255
        or out["pressed_received"] & ~out["pressed_queried"]
    ):
        raise ValueError("invalid frame counters or button evidence")
    return out
