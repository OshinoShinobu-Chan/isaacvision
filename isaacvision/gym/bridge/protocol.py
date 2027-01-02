"""Bounded local protocol shared with the J835 Lua bridge."""

import math
import socket
from time import monotonic
from typing import Literal, TypedDict, cast

from .actions import DIRECTION_MASK, ESC, FUNCTION_MASK, MOVE_MASK, SHOOT, SHOOT_MASK, E

_ALPHABET = "ABCDEFGHJKLMNPQRSTWXYZ01234V6789"


def game_seed(seed: object) -> str:
    """Decode a numeric seed from a reset request, report or native log."""
    if type(seed) is not int or not 1 <= seed <= 0xFFFFFFFF:
        raise ValueError("seed must be an integer in [1, 4294967295]")
    return encode_seed(seed)


def encode_seed(seed: int) -> str:
    """Encode a nonzero unsigned 32-bit J835 seed (FUN_0093df80)."""
    check, n = 0, seed
    while n > 0:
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
    limit = 2048
    extended = f"IV2|{instance}|VIEW1|".encode("ascii")
    while b"\n" not in buf:
        left = deadline - monotonic()
        if left <= 0:
            raise TimeoutError("game response deadline")
        conn.settimeout(left)
        chunk = conn.recv(limit - len(buf))
        if not chunk:
            raise ConnectionError("game disconnected")
        buf.extend(chunk)
        if limit == 2048 and buf.startswith(extended):
            limit = 65536
        if len(buf) >= limit:
            raise ValueError("oversized bridge packet")
    if buf.count(b"\n") != 1 or not buf.endswith(b"\n"):
        raise ValueError("unsolicited or trailing bytes from bridge")
    if buf.count(b"|") > 68:
        raise ValueError("too many bridge fields")
    parts = buf[:-1].decode("ascii").split("|")
    view = buf.startswith(extended)
    for i, value in enumerate(parts):
        cap = 24576 if view and i == 8 else 64
        if len(value) > cap:
            raise ValueError("oversized bridge field")
    if len(parts) < 4 or parts[:2] != ["IV2", instance]:
        raise ValueError("wrong protocol or game instance")
    if parts[2] == "STOP":
        raise ConnectionAbortedError("game stopped: " + parts[3])
    return parts[2:]


class Frame(TypedDict):
    """Decoded IV2 game state for a single draw.

    Notes:
        Field order is the Lua wire format. The decoder checks the seed,
        numeric ranges and the relationship between each query and its reply.

    Attributes:
        run, step, tick, present (int): Run, command, world update and render counters.
        seed (str): Encoded start seed for this run.
        character, stage, room (int): Player type and location identifiers.
        x, y, vx, vy (float): Finite position and velocity components.
        red_hearts, soul_hearts, bombs, charge (int): Current resource counts.
        active, card, pill (int): Equipped item identifiers.
        fire_direction (int): Native shooting direction, or -1 for none.
        clear, controls, paused, extra_animation (int): Binary game flags.
        queried, received (int): Requested and held directions for this update.
        interim_queried, interim_received (int): Direction masks between updates.
        input_tick (int): Input sampling tick, zero for an idle frame.
        pressed_queried, pressed_received (int): Button state query and reply masks.
        triggered_queried, triggered_received (int): Rising-edge query and reply masks.
        buttons, held_shoot (int): Held function keys and shooting direction.
        frozen_renders (int): Extra render callbacks without a world update.
    """

    run: int
    step: int
    tick: int
    seed: str
    character: int
    stage: int
    room: int
    x: float
    y: float
    vx: float
    vy: float
    red_hearts: int
    soul_hearts: int
    fire_direction: int
    clear: int
    controls: int
    queried: int
    received: int
    interim_queried: int
    interim_received: int
    input_tick: int
    pressed_queried: int
    pressed_received: int
    triggered_queried: int
    triggered_received: int
    buttons: int
    bombs: int
    active: int
    charge: int
    card: int
    pill: int
    paused: int
    held_shoot: int
    extra_animation: int
    frozen_renders: int
    present: int


FRAME_FIELDS = tuple(Frame.__annotations__)
_FRAME_KEYS = frozenset(FRAME_FIELDS)
_CONTINUOUS = ("x", "y", "vx", "vy")


def _counter(key: str, value: int) -> int:
    if not -(2**31) <= value < 2**31:
        raise ValueError(f"invalid {key}")
    if value < 0 and key not in ("room", "fire_direction"):
        raise ValueError(f"negative {key}")
    return value


def decode_frame(parts: list[str], expected_seed: str) -> Frame:
    """Read canonical integer spellings and coordinates from the IV2 wire format."""
    if len(parts) != len(FRAME_FIELDS) + 1 or parts[0] != "FRAME":
        raise ValueError("expected a single IV2 frame")
    values: dict[str, int | float | str] = {}
    for key, raw in zip(FRAME_FIELDS, parts[1:], strict=True):
        if key == "seed":
            values[key] = raw
        elif key in _CONTINUOUS:
            values[key] = float(raw)
        else:
            number = int(raw)
            if str(number) != raw:
                raise ValueError(f"invalid {key}")
            values[key] = _counter(key, number)
    return _checked_frame(values, expected_seed)


def recorded_frame(raw: object, expected_seed: str | None = None, where: str = "state") -> Frame:
    """Read JSON numbers directly, keeping counters distinct from booleans and strings."""
    if type(raw) is not dict or raw.keys() != _FRAME_KEYS:
        raise ValueError(f"{where}: missing or unexpected frame fields")
    values: dict[str, int | float | str] = {}
    try:
        for key in FRAME_FIELDS:
            value = raw.get(key)
            if key == "seed":
                if type(value) is not str:
                    raise ValueError("invalid state.seed")
                values[key] = value
            elif key in _CONTINUOUS:
                if type(value) is not int and type(value) is not float:
                    raise ValueError(f"invalid state.{key}")
                values[key] = float(value)
            else:
                if type(value) is not int:
                    raise ValueError(f"invalid state.{key}")
                values[key] = _counter(key, value)
        return _checked_frame(values, expected_seed)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{where}: {exc}") from exc


def _checked_frame(values: dict[str, int | float | str], expected_seed: str | None) -> Frame:
    # Both readers populate every declared field with its IV2 type in wire order.
    out = cast(Frame, values)
    if expected_seed is not None and out["seed"] != expected_seed:
        raise ValueError(f"requested {expected_seed}, game started {out['seed']!r}")
    for key in _CONTINUOUS:
        if not math.isfinite(out[key]):
            raise ValueError(f"invalid state.{key}")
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


def _idle_input(state: Frame) -> bool:
    """No input was polled or held during a reset or while entering the pause menu."""
    # Every received mask is a subset of its queried mask in a decoded frame.
    return not (
        state["queried"]
        or state["interim_queried"]
        or state["input_tick"]
        or state["pressed_queried"]
        or state["triggered_queried"]
        or state["buttons"]
        or state["held_shoot"]
        or state["frozen_renders"]
    )


def clean_reset(state: Frame) -> bool:
    """Check the initial player and input state after validating the frame's identity."""
    return (
        state["controls"] == 1
        and not state["paused"]
        and state["character"] == 0
        and _idle_input(state)
    )


def _direction_queries(queried: int, animation: int) -> bool:
    # FUN_007435f0 skips the four shooting queries together during an extra
    # animation (e.g. using a card). All movement queries remain mandatory.
    return queried == DIRECTION_MASK or (animation == 1 and queried == MOVE_MASK)


def check_step(old: Frame, state: Frame, mask: int) -> tuple[bool, bool]:
    """Pair same-room frames after the transport has verified any Esc render edge.

    The pause menu renders without advancing the world. Resuming completes one
    neutral update. A held button and an engine request for its rising edge are
    different facts: for example J835 omits the bomb query during cooldown.
    """
    if mask == ESC and not old["paused"]:
        paired = state["paused"] == 1 and state["tick"] == old["tick"]
        valid = (
            paired
            and _idle_input(state)
            and all(
                state[key] == old[key]
                for key in (
                    "red_hearts",
                    "soul_hearts",
                    "bombs",
                    "active",
                    "charge",
                    "card",
                    "pill",
                )
            )
        )
        return paired, valid

    return check_update(old, state, mask)


def check_update(old: Frame, state: Frame, mask: int) -> tuple[bool, bool]:
    """Return timing and input validity for a step that advances the world."""
    frozen = state["frozen_renders"]
    if mask == ESC:
        timing = frozen == 0
    else:
        timing = (
            not old["paused"]
            and state["present"] - old["present"] == 2 + frozen
            and (frozen == 0 or old["extra_animation"] == 1)
        )
    paired = (
        not state["paused"]
        and state["tick"] == old["tick"] + 1
        and state["input_tick"] == state["tick"]
        and _direction_queries(state["queried"], state["extra_animation"])
        and _direction_queries(state["interim_queried"], old["extra_animation"])
        and bool(state["controls"])
        and timing
    )
    return paired, paired and _matches_input(old, state, mask)


def _matches_input(old: Frame, state: Frame, mask: int) -> bool:
    edges = 0 if state["frozen_renders"] else (mask & FUNCTION_MASK) & ~old["buttons"]
    return (
        state["received"] == mask & state["queried"]
        and state["interim_received"] == held_mask(old) & state["interim_queried"]
        and state["held_shoot"] == mask & SHOOT_MASK
        and state["buttons"] == mask & FUNCTION_MASK
        and state["pressed_received"] == mask & state["pressed_queried"]
        and state["triggered_received"] == edges & state["triggered_queried"]
        and not (edges & ~E & ~state["triggered_queried"])
    )


def check_departure(old: Frame, edge: Frame, mask: int) -> None:
    """Require one source-room update after decoding the frame against the current seed."""
    # A transition with no direction query is never a labelled action. It
    # requires neutral function buttons and independent NEW_LEVEL evidence.
    suppressed = (
        not edge["queried"]
        and not mask & ~MOVE_MASK
        and not edge["buttons"]
        and not edge["held_shoot"]
        and edge["interim_received"] == held_mask(old) & edge["interim_queried"]
        and edge["pressed_received"] == mask & edge["pressed_queried"]
        and not edge["triggered_received"]
    )
    if not (
        mask != ESC
        and not old["paused"]
        and old["controls"]
        and edge["paused"]
        and not edge["controls"]
        and not edge["frozen_renders"]
        and all(edge[key] == old[key] for key in ("run", "character", "stage", "room"))
        and edge["step"] == old["step"] + 1
        and edge["tick"] == old["tick"] + 1 == edge["input_tick"]
        and edge["present"] == old["present"] + 1
        and _direction_queries(edge["interim_queried"], old["extra_animation"])
        and (
            suppressed
            or (
                _direction_queries(edge["queried"], edge["extra_animation"])
                and _matches_input(old, edge, mask)
            )
        )
    ):
        raise ValueError("unpaired transition trigger")


def check_arrival(
    edge: Frame,
    state: Frame,
    room_present: int,
    level_present: int | None,
    leave_slot: int,
    enter_slot: int,
) -> Literal["room", "level"]:
    """Check the event order and neutral input after binding the destination draw."""
    if not edge["present"] < room_present < state["present"]:
        raise ValueError("inconsistent room event timing")
    if level_present is None:
        if (
            min(leave_slot, enter_slot) < 0
            or edge["stage"] != state["stage"]
            or edge["room"] == state["room"]
            or not edge["queried"]
        ):
            raise ValueError("unconfirmed room change")
    elif not room_present <= level_present < state["present"] or edge["stage"] == state["stage"]:
        raise ValueError("unconfirmed level change")
    if not (
        edge["character"] == state["character"]
        and state["tick"] == state["input_tick"]
        and state["controls"]
        and not state["paused"]
        and _direction_queries(state["queried"], state["extra_animation"])
        and _direction_queries(state["interim_queried"], state["extra_animation"])
        and not any(
            state[key]
            for key in (
                "received",
                "interim_received",
                "pressed_received",
                "triggered_received",
                "held_shoot",
                "buttons",
                "frozen_renders",
            )
        )
    ):
        raise ValueError("unconfirmed or non-neutral room arrival")
    return "room" if level_present is None else "level"


def held_mask(state: Frame) -> int:
    """Combine observed movement with held shooting and function buttons."""
    return (state["received"] & MOVE_MASK) | state["held_shoot"] | state["buttons"]
