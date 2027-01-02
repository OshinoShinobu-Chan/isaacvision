"""The bounded preparation command and its private, same-draw J835 audit record."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .protocol import game_seed

# These are wire identifiers, never policy labels. No item ID, inventory count,
# player action, arbitrary coordinate or console fragment is accepted.
_KINDS = (
    ("pickup", "clear_path"),
    ("pickup", "detour"),
    ("chest", "ordinary_key"),
    ("chest", "no_access"),
    ("chest", "golden_key_only"),
    ("ctrl", "backpack"),
    ("combat", "clear_path"),
    ("combat", "threat"),
    ("pickup", "solo_coin"),
    ("chest", "ordinary_key_detour"),
    ("chest", "no_access_detour"),
    ("chest", "golden_key_only_detour"),
)


@dataclass(frozen=True, slots=True)
class Placement:
    """Specify a one-shot, controlled starting-room arrangement.

    Notes:
        Only a dedicated, admitted Mod session may use this reset. There is
        no field for a goal, action, arbitrary command, or post-start write.

    Attributes:
        family (str): One of pickup, chest, ctrl, combat.
        condition (str): Private allowlisted setup, never a teacher or policy input.
        side (int): Coin, chest or enemy side, -1 left, 1 right; 0 for ctrl.
        distance (int): Horizontal separation of 3 to 5 tiles; 0 for ctrl.
        x (int): Player x, 240 to 400 in 40-unit steps, leaving space on both sides.
        y (int): Player y, 200 to 360 in 40-unit steps.
        settle_ticks (int): Preparation updates, 70 to 150, never supervised.
    """

    family: str
    condition: str
    side: int
    distance: int
    x: int
    y: int
    settle_ticks: int

    def prepared_reset(self, seed: int) -> tuple[str, str]:
        """Validate a Gym reset request before encoding it for the IV2 socket."""
        if (
            type(self.family) is not str
            or type(self.condition) is not str
            or (self.family, self.condition) not in _KINDS
        ):
            raise ValueError("unsupported scene or condition")
        if any(
            type(v) is not int
            for v in (self.x, self.y, self.side, self.distance, self.settle_ticks)
        ):
            raise ValueError("scene geometry and timing must be integers")
        if self.family == "ctrl":
            if self.side or self.distance:
                raise ValueError("ctrl requires a neutral layout")
        elif self.side not in (-1, 1) or not 3 <= self.distance <= 5:
            raise ValueError("invalid scene side or distance")
        if (
            self.x not in range(240, 401, 40)
            or self.y not in range(200, 361, 40)
            or abs(self.x - 320) + self.distance * 40 > 200
            or not 70 <= self.settle_ticks <= 150
        ):
            raise ValueError("scene geometry or timing outside the preparation envelope")
        seed_text = game_seed(seed)
        return seed_text, f"PREP {seed_text} {self._code()}"

    def _code(self) -> str:
        index = _KINDS.index((self.family, self.condition)) + 1
        return f"{index} {self.side} {self.distance} {self.x} {self.y} {self.settle_ticks}"

    def command(self, seed: int) -> str:
        """Encode a canonical IV2 reset without an action or goal."""
        return self.prepared_reset(seed)[1]


_STAMP = ("run", "step", "tick", "present", "begin", "locked")
_ROOM = (
    "shape",
    "type",
    "width",
    "height",
    "spawn_seed",
    "decoration_seed",
    "backdrop",
    "stage_type",
    "age",
    "enemies",
)
_PLAYER = (
    "screen_x",
    "screen_y",
    "coins",
    "keys",
    "golden_key",
    "golden_bomb",
    "reserve",
    "reserve_charge",
    "reserve_card",
    "reserve_pill",
    "trinket",
    "second_trinket",
    "paper_clip",
    "backpack",
    "collectibles",
    "speed",
    "max_delay",
    "delay",
    "damage_cooldown",
    "explosive_unlock",
    "coin_unlock",
)
_GRID = ("index", "x", "y", "type", "variant", "collision")
_DOOR = ("slot", "direction", "open", "locked_door", "variant")
_ENTITY = (
    "type",
    "variant",
    "subtype",
    "init_seed",
    "age",
    "x",
    "y",
    "vx",
    "vy",
    "screen_x",
    "screen_y",
    "hp",
    "max_hp",
    "dead",
    "visible",
    "spawner",
    "pickup_state",
    "price",
    "collision",
    "damage",
    "champion",
    "active",
    "vulnerable",
    "npc_state",
    "state_age",
    "cooldown",
    "height_z",
    "fall_speed",
    "fall_accel",
    "animation",
)
_NOTICE = (
    "ordinal",
    "tick",
    "step",
    "kind",
    "target_type",
    "target_variant",
    "target_seed",
    "source_type",
    "source_seed",
    "source_spawner",
    "amount",
)
_FIELDS = {
    "stamp": frozenset(_STAMP),
    "room": frozenset(_ROOM),
    "player": frozenset(_PLAYER),
    "grid": frozenset(_GRID),
    "doors": frozenset(_DOOR),
    "entities": frozenset(_ENTITY),
    "notices": frozenset(_NOTICE),
}
_FLOATS = frozenset(
    "x y vx vy screen_x screen_y hp max_hp speed max_delay delay damage height_z fall_speed "
    "fall_accel amount".split()
)
_FLAGS = frozenset(
    "dead visible champion active vulnerable paper_clip backpack golden_key golden_bomb "
    "open locked_door explosive_unlock coin_unlock".split()
)
_SIGNED = {"type", "variant", "price", "pickup_state", "npc_state", "state_age", "cooldown"}
_SEEDS = {"spawn_seed", "decoration_seed", "init_seed", "source_seed", "target_seed"}


def _in_range(field: str, value: int | float) -> bool:
    if field in _FLOATS:
        return abs(value) <= 1e7
    if field in _FLAGS:
        return 0 <= value <= 1
    if field == "animation":
        return 0 <= value <= 5
    lower = -(2**31) if field in _SIGNED else 0
    return lower <= value < (1 << (32 if field in _SEEDS else 31))


def _number(field: str, text: str) -> int | float:
    if not 1 <= len(text) <= 24:
        raise ValueError(f"invalid length for SCENE2 {field}")
    if field in _FLOATS:
        if not re.fullmatch(r"-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?", text):
            raise ValueError(f"invalid SCENE2 {field}")
        value = float(text)
    else:
        value = int(text)
        if str(value) != text:
            raise ValueError(f"invalid SCENE2 {field}")
    if not _in_range(field, value):
        raise ValueError(f"out of range SCENE2 {field}")
    return value


def _row(text: str, schema: tuple[str, ...]) -> dict:
    values = text.split(",", len(schema))
    if len(values) != len(schema):
        raise ValueError("invalid SCENE2 record length")
    return {k: _number(k, v) for k, v in zip(schema, values, strict=True)}


def _rows(
    text: str, schema: tuple[str, ...], limit: int, key: str | None = None
) -> tuple[dict[str, int | float], ...]:
    if text == "-":
        return ()
    if text.count(";") >= limit:
        raise ValueError("too many SCENE2 records")
    rows = tuple(_row(r, schema) for r in text.split(";"))
    if key is None:
        return rows
    if len({r[key] for r in rows}) != len(rows):
        raise ValueError(f"duplicate SCENE2 {key}")
    return tuple(sorted(rows, key=lambda r: r[key]))


def _check_notices(events: Sequence[dict], stamp: dict) -> None:
    # The ordinal must match the wire order, so do not sort these rows.
    if any(
        n["kind"] not in (11, 38)
        or n["ordinal"] != index
        or not stamp["step"]
        or n["step"] != stamp["step"]
        or stamp["tick"] - n["tick"] not in (0, 1)
        or n["amount"] < 0
        for index, n in enumerate(events, 1)
    ):
        raise ValueError("invalid SCENE2 callback clock or sequence")


def _recorded_row(row: dict, name: str) -> None:
    if type(row) is not dict or row.keys() != _FIELDS[name]:
        raise ValueError(f"audit.{name}: missing or unsupported SCENE2 fields")
    for key, value in row.items():
        if not (type(value) is int or (key in _FLOATS and type(value) is float)) or not _in_range(
            key, value
        ):
            raise ValueError(f"audit.{name}.{key}: invalid SCENE2 value")


def _recorded_rows(audit: dict, name: str, limit: int, key: str | None = None) -> None:
    rows = audit[name]
    if not isinstance(rows, (list, tuple)) or len(rows) > limit:
        raise ValueError(f"invalid recorded SCENE2 {name}")
    for row in rows:
        _recorded_row(row, name)
    if key is not None and len({row[key] for row in rows}) != len(rows):
        raise ValueError(f"audit.{name}: duplicate {key}")


def check_recorded_events(audit: dict) -> None:
    """Read the SCENE2 evidence used for scoring according to the wire schemas."""
    _recorded_row(audit["stamp"], "stamp")
    _recorded_row(audit["player"], "player")
    _recorded_rows(audit, "entities", 64, "init_seed")
    _recorded_rows(audit, "notices", 64)
    _check_notices(audit["notices"], audit["stamp"])


def check_recorded_layout(audit: dict) -> None:
    """Read the additional room and terrain records required for a saved opening."""
    if type(audit) is not dict or audit.keys() != _FIELDS.keys():
        raise ValueError("missing or unsupported SCENE2 opening fields")
    _recorded_row(audit["room"], "room")
    initial = audit["stamp"]["step"] == 0
    _recorded_rows(audit, "grid", 1024 if initial else 0, "index")
    _recorded_rows(audit, "doors", 8 if initial else 0, "slot")


def decode_scene(raw: str, placement: Placement, state: Mapping[str, object]) -> dict:
    """Bind private evidence to the active IV2 draw admitted by the VIEW1 reader."""
    if raw.count(":") != 8:
        raise ValueError("missing or malformed SCENE2 evidence")
    tag, timing, code, room_text, player, grid, doors, entities, notices = raw.split(":")
    if tag != "SCENE2" or code != placement._code():
        raise ValueError("unexpected SCENE2 preparation")
    stamp = _row(timing, _STAMP)
    if (
        any(stamp[k] != state[k] for k in ("run", "step", "tick", "present"))
        or stamp["begin"] < 10
        or stamp["locked"] != stamp["begin"] + placement.settle_ticks
        or stamp["tick"] < stamp["locked"]
        or (not stamp["step"] and stamp["locked"] != stamp["tick"])
    ):
        raise ValueError("stale SCENE2 evidence or wrong preparation period")
    room = _row(room_text, _ROOM)
    if not 1 <= room["width"] * room["height"] <= 1024:
        raise ValueError("invalid SCENE2 room dimensions")
    cells = _rows(grid, _GRID, room["width"] * room["height"], "index")
    gates = _rows(doors, _DOOR, 8, "slot")
    if (
        any(c["index"] >= room["width"] * room["height"] for c in cells)
        or any(d["slot"] >= 8 or d["direction"] >= 4 for d in gates)
        or (stamp["step"] == 0 and not cells)
        or (stamp["step"] != 0 and (cells or gates))
    ):
        raise ValueError("invalid SCENE2 layout")
    events = _rows(notices, _NOTICE, 64)
    _check_notices(events, stamp)
    actors = _rows(entities, _ENTITY, 64, "init_seed")
    return dict(
        stamp=stamp,
        room=room,
        player=_row(player, _PLAYER),
        grid=cells,
        doors=gates,
        entities=actors,
        notices=events,
    )
