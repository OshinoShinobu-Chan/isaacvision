"""Build synthetic offline starts; this module has no live game bindings."""

from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from math import dist
from typing import TypedDict, TypeVar, cast

_Point = tuple[int, int]
_Signal = int | bool | str
_EDGE = 14
_CENTER = (7, 7)
_LEFT, _RIGHT, _UP, _DOWN = (-1, 0), (1, 0), (0, -1), (0, 1)
_CARDINAL = (_LEFT, _RIGHT, _UP, _DOWN)
_PATH_DIRECTIONS = (_LEFT, _RIGHT, _LEFT)
_DISTANCES = (2, 4, 5)


class VisibleStart(TypedDict):
    """Public observation of a synthetic grid, detached from private setup.

    Notes:
        Coordinates use x right and y down. Objects and blocks are in scan order.

    Attributes:
        player: Player tile.
        objects: Visible categories with x and y tile coordinates.
        blocks: Interior obstacle tiles.
        signals: Visible counters, flags, categories, and optional paired motion cues.
    """

    player: _Point
    objects: tuple[tuple[str, int, int], ...]
    blocks: tuple[_Point, ...]
    signals: dict[str, _Signal]


@dataclass(frozen=True)
class _Object:
    kind: str
    tile: _Point
    representative: str | None = None
    previous: _Point | None = None


@dataclass(frozen=True)
class _Preparation:
    previous_player: _Point | None = None
    warmup_ticks: int = 0
    prepared: bool = False
    firing: bool = False
    recovering: bool = False


@dataclass(frozen=True)
class _Escape:
    origin: _Point
    destination: _Point
    clearance: int = 0
    max_steps: int = 10


@dataclass(frozen=True)
class Blueprint:
    """A frozen starting state on the synthetic 15 × 15 offline grid.

    Notes:
        Coordinates use x right and y down. All nested state is immutable. Only
        ``visible()`` is suitable for offline candidate observations. There is no
        binding to a game entity, input mask, task, or future outcome.

    Attributes:
        player: Initial player tile in the room interior.
        objects: Entities with public categories, anchors, and optional private
            representative names or previous observed positions.
        blocks: Interior, impassable tiles in addition to the implicit walls.
        coins: Ordinary coin count.
        key_access: Ordinary key count and golden-key indicator.
        bomb_supply: Ordinary bomb count and golden-bomb indicator.
        heart_capacity: Current and maximum red health, and optional stored Jar
            health; all numbers are in half-heart units. None means no Jar.
        active_item: Active-slot icon other than the Jar; the Jar is derived
            from heart_capacity.
        active_charge: Current synthetic charge, or None for no displayed meter.
        secondary_active: Secondary icon and charge, or None without a second slot.
        pocket_item: Public pocket category and private representative, or None.
        trinket: Private representative of a visible trinket, or None.
        passive_item: Private representative of a required passive item, or None.
        attack_item: Abstract equipped attack modifier, or None.
        preparation: Warmup evidence and visible start poses.
        displayed_coin_price: Coin offer price, or None when absent.
        displayed_other_coin_price: Secondary coin offer price, or None when absent.
        displayed_health_price: Health offer price in half-heart units, or None.
        door_state: Door presentation, or None without any doors.
        door_lock: Additional visible lock on a closed door.
        button_state: Button presentation, or None without a button.
        route: Geometry constraint: free, direct, or detour.
        escape: Optional private egress constraint, using straight-line clearance
            in tiles and a separate cardinal path-step limit.
        bypass: Require a route past the contact objects without touching them.
    """

    player: _Point
    objects: tuple[_Object, ...] = ()
    blocks: tuple[_Point, ...] = ()
    coins: int = 0
    key_access: tuple[int, bool] = (0, False)
    bomb_supply: tuple[int, bool] = (0, False)
    heart_capacity: tuple[int, int, int | None] = (6, 6, None)
    active_item: str | None = None
    active_charge: int | None = None
    secondary_active: tuple[str, int] | None = None
    pocket_item: tuple[str, str] | None = None
    trinket: str | None = None
    passive_item: str | None = None
    attack_item: str | None = None
    preparation: _Preparation = _Preparation()
    displayed_coin_price: int | None = None
    displayed_other_coin_price: int | None = None
    displayed_health_price: int | None = None
    door_state: str | None = None
    door_lock: bool = False
    button_state: str | None = None
    route: str = "free"
    escape: _Escape | None = None
    bypass: bool = False

    def visible(self) -> VisibleStart:
        """Project the start onto the documented synthetic observation contract."""
        hearts, max_hearts, jar_hearts = self.heart_capacity
        signals: dict[str, _Signal] = {
            "coins": self.coins,
            "keys": self.key_access[0],
            "golden_key": self.key_access[1],
            "bombs": self.bomb_supply[0],
            "golden_bomb": self.bomb_supply[1],
            "red_hearts": hearts,
            "max_red_hearts": max_hearts,
        }
        active_item = "the_jar" if jar_hearts is not None else self.active_item
        if active_item is not None:
            signals["active_item"] = active_item
        if self.active_charge is not None and active_item is not None:
            signals["active_charge"] = self.active_charge
            signals["active_charge_max"] = _CHARGE_MAX[active_item]
        if active_item == "blue_candle":
            signals["active_prepared"] = self.preparation.prepared
        if self.secondary_active is not None:
            item, charge = self.secondary_active
            signals.update(
                secondary_active_item=item,
                secondary_active_charge=charge,
                secondary_active_charge_max=_CHARGE_MAX[item],
            )
        if self.pocket_item is not None:
            signals["pocket_item"] = self.pocket_item[0]
        if self.trinket is not None:
            signals["trinket"] = "trinket"
        if self.preparation.firing:
            signals["firing"] = True
        if self.preparation.recovering:
            signals["recovering"] = True
        _motion_signal(signals, "player", self.player, self.preparation.previous_player)
        for obj in self.objects:
            if obj.kind in {"projectile", "enemy"}:
                _motion_signal(signals, obj.kind, obj.tile, obj.previous)
        optional = {
            "jar_hearts": jar_hearts,
            "displayed_coin_price": self.displayed_coin_price,
            "displayed_other_coin_price": self.displayed_other_coin_price,
            "displayed_health_price": self.displayed_health_price,
            "door_state": "locked" if self.door_lock else self.door_state,
            "button_state": self.button_state,
        }
        signals.update({key: value for key, value in optional.items() if value is not None})
        return {
            "player": self.player,
            "objects": tuple(
                (obj.kind, *obj.tile)
                for obj in sorted(self.objects, key=lambda obj: _scan(obj.tile))
            ),
            "blocks": tuple(sorted(self.blocks, key=_scan)),
            "signals": signals,
        }


# These are synthetic visible meter scales, not real cooldown or input timing claims.
_CHARGE_MAX = {"d6": 6, "blue_candle": 1, "doctors_remote": 2, "yum_heart": 4}


def _scan(point: _Point) -> tuple[int, int]:
    return point[1], point[0]


def _motion_signal(
    signals: dict[str, _Signal], kind: str, current: _Point, previous: _Point | None
) -> None:
    if previous is not None:
        signals[f"{kind}_dx"] = current[0] - previous[0]
        signals[f"{kind}_dy"] = current[1] - previous[1]


def _at(anchor: _Point, direction: _Point, forward: int, side: int = 0) -> _Point:
    x, y = anchor
    dx, dy = direction
    return x + dx * forward - dy * side, y + dy * forward + dx * side


def _manhattan(a: _Point, b: _Point) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _delta(a: _Point, b: _Point) -> _Point:
    return b[0] - a[0], b[1] - a[1]


def _dot(a: _Point, b: _Point) -> int:
    return a[0] * b[0] + a[1] * b[1]


def _contact_zone(tile: _Point) -> set[_Point]:
    return {tile, *(_at(tile, direction, 1) for direction in _CARDINAL)}


def _inside(point: _Point) -> bool:
    x, y = point
    return 0 < x < _EDGE and 0 < y < _EDGE


def _threshold(point: _Point) -> bool:
    x, y = point
    return (x in (0, _EDGE) and 0 < y < _EDGE) or (y in (0, _EDGE) and 0 < x < _EDGE)


def _axis_cells(a: _Point, b: _Point) -> tuple[_Point, ...]:
    if a[0] == b[0]:
        return tuple((a[0], y) for y in range(min(a[1], b[1]) + 1, max(a[1], b[1])))
    if a[1] == b[1]:
        return tuple((x, a[1]) for x in range(min(a[0], b[0]) + 1, max(a[0], b[0])))
    raise ValueError("route requires aligned anchors")


def _distances(start: _Point, blocks: set[_Point], doors: set[_Point]) -> dict[_Point, int]:
    if start in blocks:
        return {}
    distances = {start: 0}
    pending = deque([start])
    while pending:
        tile = pending.popleft()
        if tile in doors:
            continue
        for vector in _CARDINAL:
            neighbor = _at(tile, vector, 1)
            if neighbor not in distances and neighbor not in blocks:
                if _inside(neighbor) or neighbor in doors:
                    distances[neighbor] = distances[tile] + 1
                    pending.append(neighbor)
    return distances


def _validate(blueprint: Blueprint) -> None:
    """Reject geometrically infeasible synthetic starts."""
    player, objects = blueprint.player, blueprint.objects
    blocks = set(blueprint.blocks)
    occupied = {obj.tile for obj in objects}
    doors = {obj.tile for obj in objects if obj.kind == "door"}
    if len(blocks) != len(blueprint.blocks) or not all(map(_inside, blocks)):
        raise ValueError("blocks must be distinct interior tiles")
    if not _inside(player) or player in blocks | occupied:
        raise ValueError("player must start on a free interior tile")
    if len(occupied) != len(objects) or occupied & blocks:
        raise ValueError("objects must have distinct unobstructed tiles")
    if not all(map(_threshold, doors)) or not all(map(_inside, occupied - doors)):
        raise ValueError("door tiles must lie on a wall and other objects in the interior")
    if bool(doors) != (blueprint.door_state is not None) or blueprint.door_state not in {
        None,
        "open",
        "closed",
        "locked",
    }:
        raise ValueError("door tiles require a visible presentation")
    if blueprint.door_lock and blueprint.door_state != "closed":
        raise ValueError("a separate door lock requires a closed door")
    if len(doors) > 1 and blueprint.door_state != "open":
        raise ValueError("multiple doors must be visibly open")

    # A threshold must be approachable even when the door cannot be crossed.
    distances = _distances(player, blocks, doors)
    for obj in objects:
        tile = obj.tile
        if tile not in distances:
            raise ValueError(f"{obj.kind} has no approach path")
        if blueprint.route != "free" and (
            bool(set(_axis_cells(player, tile)) & blocks) != (blueprint.route == "detour")
        ):
            raise ValueError(f"{obj.kind} does not satisfy the {blueprint.route} route")
        if obj.previous is not None:
            _validate_motion(obj.previous, tile, blocks | (occupied - {tile}) | {player})

    prep = blueprint.preparation
    if prep.previous_player is not None:
        _validate_motion(prep.previous_player, player, blocks | occupied)
    if prep.prepared and blueprint.active_item != "blue_candle":
        raise ValueError("a visible raised state requires the matching active item")

    escape = blueprint.escape
    if escape is not None:
        if not _inside(escape.origin) or escape.origin not in distances:
            raise ValueError("safe egress requires a reachable interior origin")
        if not _inside(escape.destination) or escape.destination in occupied:
            raise ValueError("safe egress must end on a free interior tile")
        if escape.clearance < 0:
            raise ValueError("invalid safe egress bounds")
        exits = (
            distances
            if escape.origin == player and not doors
            else _distances(escape.origin, blocks, set())
        )
        if dist(escape.origin, escape.destination) <= escape.clearance:
            raise ValueError("safe egress ends within the clearance margin")
        if exits.get(escape.destination, escape.max_steps + 1) > escape.max_steps:
            raise ValueError("safe egress is unreachable within its route bound")
        if blueprint.bypass:
            _validate_bypass(player, escape, blocks, occupied)
    _validate_threats(blueprint, blocks)


def _validate_bypass(
    player: _Point, escape: _Escape, blocks: set[_Point], occupied: set[_Point]
) -> None:
    origin, destination = escape.origin, escape.destination
    if (
        origin not in occupied
        or min(dist(origin, player), dist(origin, destination)) <= 2
        or _dot(_delta(origin, player), _delta(origin, destination)) >= 0
    ):
        raise ValueError("passing must begin and end beyond two tiles on opposite sides")
    blocked = blocks.union(*map(_contact_zone, occupied))
    reachable = _distances(player, blocked, set())
    if destination not in reachable or not any(dist(origin, point) <= 3 for point in reachable):
        raise ValueError("passing an interaction requires a nearby contact-free route")


def _validate_motion(previous: _Point, current: _Point, occupied: set[_Point]) -> None:
    if not _inside(previous) or previous in occupied or _manhattan(previous, current) != 1:
        raise ValueError("motion warmup requires two adjacent unobstructed samples")


def _forward_ray(tile: _Point, previous: _Point, blocks: set[_Point]) -> set[_Point]:
    direction = tile[0] - previous[0], tile[1] - previous[1]
    ray = {tile}
    tile = _at(tile, direction, 1)
    while _inside(tile) and tile not in blocks:
        ray.add(tile)
        tile = _at(tile, direction, 1)
    return ray


def _validate_threats(blueprint: Blueprint, blocks: set[_Point]) -> None:
    # The rays are an offline feasibility check, not dynamics or candidate inputs.
    escape = blueprint.escape
    player = blueprint.player
    player_previous = blueprint.preparation.previous_player
    player_ray = {player}
    if player_previous is not None:
        player_ray = _forward_ray(player, player_previous, blocks)
    for obj in blueprint.objects:
        if obj.previous is None or obj.kind not in {"enemy", "projectile"}:
            continue
        ray = _forward_ray(obj.tile, obj.previous, blocks)
        if not (ray & player_ray):
            raise ValueError("visible threat does not intersect the player's approach")
        if escape is None or escape.destination in ray:
            raise ValueError("visible threat requires egress off its approach line")


_PLAYER = ("player_left", "player_right", "player_above", "player_below")
_TARGET = ("target_left", "target_right", "target_above", "target_below")
_GAP = ("gap_left", "gap_right", "gap_above", "gap_below")
_APPROACH = ("approach_left", "approach_right", "approach_above", "approach_below")
_EXIT = ("exit_left", "exit_right", "exit_above", "exit_below")
_DOOR = ("door_left", "door_right", "door_above", "door_below")
_SHOP = ("offer_left", "offer_right")
_PASS = ("path_left", "path_right")
_PATH = ("clear_path", "detour")
_MOVEMENT = ("stationary_start", "moving_start")
_AIM = ("aligned", "offset")
_COMPASS = (
    "north",
    "south",
    "east",
    "west",
    "north_east",
    "north_west",
    "south_east",
    "south_west",
)
_SHOOT = ("left_clear", "right_clear", "left_visible_threat", "right_visible_threat")

_DIRECTIONS = {
    **{
        layout: direction
        for names in (_PLAYER, _TARGET, _GAP, _APPROACH, _EXIT, _DOOR)
        for layout, direction in zip(names, _CARDINAL, strict=True)
    },
    **dict(
        zip(_COMPASS, (_UP, _DOWN, _RIGHT, _LEFT, (1, -1), (-1, -1), (1, 1), (-1, 1)), strict=True)
    ),
    **dict(zip(_SHOP, (_LEFT, _RIGHT), strict=True)),
    **dict(zip(_PASS, (_LEFT, _RIGHT), strict=True)),
    **dict(zip(_SHOOT, (_LEFT, _RIGHT, _LEFT, _RIGHT), strict=True)),
}


def _warmup(player: _Point, replica: int, directions: tuple[_Point, ...]) -> _Preparation:
    return _Preparation(_at(player, directions[replica], -1), warmup_ticks=replica + 1)


def _locate(moving: bool, layout: str, replica: int) -> Blueprint:
    direction = _DIRECTIONS[layout]
    player = _at(_CENTER, direction, 4 + replica)
    perpendicular = _at((0, 0), direction, 0, 1)
    inward = _at((0, 0), direction, -1)
    warmup = _warmup(player, replica, (direction, inward, perpendicular))
    return Blueprint(
        player, (_Object("coin", _CENTER),), preparation=warmup if moving else _Preparation()
    )


def _move_stop(long: bool, layout: str, replica: int) -> Blueprint:
    dx, dy = _DIRECTIONS[layout]
    if dx and dy:
        offsets = ((6, 4), (4, 6), (6, 5)) if long else ((3, 2), (2, 3), (3, 3))
        horizontal, vertical = offsets[replica]
        player = _CENTER
        tile = player[0] + dx * horizontal, player[1] + dy * vertical
    else:
        direction = dx, dy
        player = _at(_CENTER, direction, -3 if long else 0, replica - 1)
        tile = _at(player, direction, (7 if long else 4) + replica)
    return Blueprint(player, (_Object("key", tile),))


def _enemy_start(
    layout: str, replica: int, *, distance: int | None = None, side: int = 0, backoff: int = 0
) -> Blueprint:
    direction = _DIRECTIONS[layout]
    player = _at(_CENTER, direction, -backoff)
    target = _at(player, direction, 3 + replica if distance is None else distance, side)
    return Blueprint(player, (_Object("enemy", target, "single_basic_enemy"),))


def _instant(blueprint: Blueprint, charge: int = 6) -> Blueprint:
    return replace(blueprint, active_item="d6", active_charge=charge)


def _combine(mode: str, layout: str, replica: int) -> Blueprint:
    base = _enemy_start(layout, replica)
    if mode == "fire":
        return base
    pedestal = _Object("pedestal_item", (10, 10), "rerollable_pedestal")
    base = replace(base, objects=(*base.objects, pedestal))
    if mode == "moving":
        return _instant(base)
    return _instant(replace(base, preparation=_Preparation(warmup_ticks=replica + 1, firing=True)))


def _timing(mode: str, layout: str, replica: int) -> Blueprint:
    if mode == "fire":
        return _enemy_start(layout, replica)
    tile = _at(_CENTER, _DIRECTIONS[layout], 2 + replica if mode == "tap" else 4 + replica)
    return Blueprint(_CENTER, (_Object("coin", tile),), route="direct")


def _detour(corner: bool, layout: str, replica: int) -> Blueprint:
    gap = _DIRECTIONS[layout]
    obstacle = _at(_CENTER, gap, -6, replica - 1)
    player = _at(obstacle, gap, 0, -3)
    target = _at(obstacle, gap, 0, 3)
    blocks = (obstacle,)
    if corner:
        elbow = 1 + replica
        blocks += tuple(_at(obstacle, gap, step) for step in range(1, elbow + 1))
        blocks += tuple(_at(obstacle, gap, elbow, side) for side in (1, 2))
    return Blueprint(player, (_Object("coin", target),), blocks, route="detour")


def _observe(charge: int, layout: str, replica: int) -> Blueprint:
    player = _at(_CENTER, _DIRECTIONS[layout], 1 + replica)
    pedestal = _Object("pedestal_item", (7, 3), "rerollable_pedestal")
    return _instant(
        Blueprint(player, (pedestal,), escape=_Escape(player, _at(player, _DOWN, 3))), charge
    )


def _resume(blocked: bool, layout: str, replica: int) -> Blueprint:
    direction = _DIRECTIONS[layout]
    target = _at(_CENTER, direction, 3 + replica)
    blocks = (_at(_CENTER, direction, 1),) if blocked else ()
    prep = _Preparation() if blocked else _Preparation(warmup_ticks=replica + 1, recovering=True)
    return Blueprint(
        _CENTER,
        (_Object("key", target),),
        blocks,
        preparation=prep,
        route="detour" if blocked else "direct",
    )


def _aim(offset: bool, layout: str, replica: int) -> Blueprint:
    return _enemy_start(layout, replica, side=(-2, 2, -3)[replica] if offset else 0)


def _move_shoot(strafe: bool, layout: str, replica: int) -> Blueprint:
    direction = _DIRECTIONS[layout]
    base = _enemy_start(layout, replica, distance=4 + replica)
    retreat = _at(_CENTER, direction, -3, (-1, 1, -1)[replica] if not strafe else 0)
    if strafe:
        retreat = _at(_CENTER, direction, 0, (-2, 2, -3)[replica])
    objects = base.objects
    if layout in _SHOOT[2:]:
        objects += (
            _Object(
                "projectile",
                _at(_CENTER, direction, 2 + replica),
                "simple_visible_threat",
                _at(_CENTER, direction, 3 + replica),
            ),
        )
        if not strafe:
            retreat = _at(_CENTER, direction, -2, (-2, 2, -3)[replica])
    return replace(base, objects=objects, escape=_Escape(_CENTER, retreat))


def _evade(mode: str, layout: str, replica: int) -> Blueprint:
    direction = _DIRECTIONS[layout]
    distance = 2 + replica
    if mode == "crossing":
        enemy = _Object(
            "enemy",
            _at(_CENTER, direction, 1, distance),
            "crossing_enemy",
            _at(_CENTER, direction, 1, distance + 1),
        )
        return Blueprint(
            _CENTER,
            (enemy,),
            preparation=_Preparation(_at(_CENTER, direction, -1), replica + 1),
            escape=_Escape(_CENTER, _at(_CENTER, direction, -2, -1)),
        )
    kind, representative = (
        ("projectile", "straight_threat") if mode == "straight" else ("enemy", "pursuing_enemy")
    )
    threat = _Object(
        kind,
        _at(_CENTER, direction, distance),
        representative,
        _at(_CENTER, direction, distance + 1),
    )
    safe = _at(_CENTER, direction, -3 if mode == "pursuit" else 0, (-2, 2, -3)[replica])
    return Blueprint(_CENTER, (threat,), escape=_Escape(_CENTER, safe))


def _path(layout: str, replica: int, *kinds: str) -> Blueprint:
    direction = _PATH_DIRECTIONS[replica]
    player = _at(_CENTER, _DOWN, int(replica == 2))
    directions = (direction, (-direction[0], -direction[1]))[: len(kinds)]
    distance = _DISTANCES[replica]
    objects = tuple(
        _Object(kind, _at(player, facing, distance))
        for kind, facing in zip(kinds, directions, strict=True)
    )
    blocks = ()
    if layout == "detour":
        blocks = tuple(_at(player, facing, distance // 2) for facing in directions)
    return Blueprint(player, objects, blocks, route="detour" if blocks else "direct")


def _take_swap(swap: bool, layout: str, replica: int) -> Blueprint:
    base = _path(layout, replica, "ground_item" if swap else "pedestal_item")
    (obj,) = base.objects
    base = replace(
        base,
        objects=(replace(obj, representative="yum_heart" if swap else "passive_pedestal"),),
        escape=_Escape(obj.tile, _at(obj.tile, _DOWN, 3), clearance=2),
    )
    return _instant(base) if swap else base


def _use_active(moving: bool, layout: str, replica: int) -> Blueprint:
    player = _at(_CENTER, _DIRECTIONS[layout], 1 + replica)
    pedestal = _Object("pedestal_item", _at(_CENTER, _UP, 4), "rerollable_pedestal")
    prep = _warmup(player, replica, (_RIGHT, _UP, _LEFT)) if moving else _Preparation()
    return _instant(Blueprint(player, (pedestal,), preparation=prep))


def _blue_candle(prepared: bool, layout: str, replica: int) -> Blueprint:
    base = _enemy_start(layout, replica)
    prep = _Preparation(prepared=prepared, warmup_ticks=replica + 1 if prepared else 0)
    return replace(base, active_item="blue_candle", active_charge=1, preparation=prep)


def _steer(independent: bool, layout: str, replica: int) -> Blueprint:
    base = _enemy_start(layout, replica)
    if independent:
        tear = _Object("steerable_tear", _at(_CENTER, _DIRECTIONS[layout], 1, 1), "ludovico_tear")
        return replace(base, objects=(*base.objects, tear), attack_item="ludovico_technique")
    return replace(base, active_item="doctors_remote", active_charge=2)


def _charge(far: bool, layout: str, replica: int) -> Blueprint:
    base = _enemy_start(
        layout, replica, distance=(7 if far else 2) + replica, backoff=3 if far else 0
    )
    return replace(base, attack_item="moms_knife")


def _slot_start(layout: str, replica: int) -> Blueprint:
    player = _at(_CENTER, _DOWN, replica - 1)
    prep = (
        _warmup(player, replica, (_LEFT, _RIGHT, _UP))
        if layout == "moving_start"
        else _Preparation()
    )
    return Blueprint(player, preparation=prep)


def _use_pocket(kind: tuple[str, str], layout: str, replica: int) -> Blueprint:
    return replace(_slot_start(layout, replica), pocket_item=kind)


def _switch_drop(mode: str, layout: str, replica: int) -> Blueprint:
    base = _slot_start(layout, replica)
    if mode == "active":
        return _instant(replace(base, passive_item="schoolbag", secondary_active=("yum_heart", 3)))
    if mode == "card":
        return replace(base, pocket_item=("card", "visible_card"))
    return replace(base, trinket="droppable_trinket")


def _pickup(mode: str, layout: str, replica: int) -> Blueprint:
    if mode == "pair":
        return _path(layout, replica, "coin", "key")
    if mode == "battery":
        return _instant(_path(layout, replica, "battery"), 2)
    hearts = {
        "heart_missing": (4, 6, None),
        "heart_full": (6, 6, None),
        "heart_jar": (6, 6, 2),
    }
    if mode in hearts:
        base = _path(layout, replica, "red_heart")
        origin = base.objects[0].tile
        return replace(
            base,
            heart_capacity=hearts[mode],
            escape=_Escape(origin, _at(origin, _UP, 3), clearance=2),
        )
    return _path(layout, replica, mode)


def _chest(mode: tuple[str, tuple[int, bool]], layout: str, replica: int) -> Blueprint:
    chest, access = mode
    base = _path(layout, replica, chest)
    origin = base.objects[0].tile
    if chest == "blast_chest":
        placement = _at(origin, _DOWN, 1)
        safe = _at(base.player, _UP, 2)
        escape = _Escape(placement, safe, clearance=3)
        return replace(base, bomb_supply=(1, False), escape=escape)
    return replace(
        base, key_access=access, escape=_Escape(origin, _at(origin, _DOWN, 3), clearance=2)
    )


def _prop(kind: str, layout: str, replica: int) -> Blueprint:
    side = (-2, 2, -3)[replica] if layout == "offset" else 0
    player = _at(_CENTER, _DOWN, replica - 1)
    tile = _at(player, _PATH_DIRECTIONS[replica], 3 + replica, side)
    return Blueprint(player, (_Object(kind, tile),))


def _bomb(supply: tuple[int, bool], layout: str, replica: int) -> Blueprint:
    direction = _DIRECTIONS[layout]
    safe = _at(_CENTER, direction, 4 + replica % 2)
    walls = tuple(
        _at(_CENTER, direction, forward, side)
        for side in (-1, 1)
        for forward in range(-1, 3 + replica)
    )
    walls += (_at(_CENTER, direction, -1),)
    return Blueprint(
        _CENTER,
        blocks=walls,
        bomb_supply=supply,
        escape=_Escape(_CENTER, safe, clearance=3, max_steps=6),
    )


def _no_effect(kind: str, layout: str, replica: int) -> Blueprint:
    if kind == "bomb":
        return _bomb((0, False), layout, replica)
    direction = _DIRECTIONS[layout]
    player = _at(_CENTER, _DOWN, replica - 1)
    contact = _at(player, direction, -_DISTANCES[replica])
    safe = _at(player, direction, 3)
    return Blueprint(
        player,
        (_Object(kind, contact),),
        route="direct",
        escape=_Escape(contact, safe, clearance=2),
    )


def _contact(kind: str, layout: str, replica: int) -> Blueprint:
    direction = _DIRECTIONS[layout]
    player = _at(_CENTER, _DOWN, replica - 1)
    tile = _at(player, direction, 3 + replica)
    safe = _at(tile, direction, 1, (-2, 2, -2)[replica])
    return Blueprint(
        player, (_Object(kind, tile),), escape=_Escape(tile, safe, clearance=2), bypass=True
    )


def _shop(mode: str, layout: str, replica: int) -> Blueprint:
    if mode == "health_offer":
        base = _contact("health_offer", layout, replica)
        return replace(base, displayed_health_price=(2, 4, 2)[replica])
    base = _contact("coin_offer", layout, replica)
    (merchandise,) = base.objects
    base = replace(base, objects=(replace(merchandise, representative="priced_collectible"),))
    price = (3, 5, 7)[replica]
    if mode == "over_budget":
        price += 6
    if mode == "multiple_prices" and replica != 0:
        direction = _DIRECTIONS[layout]
        second_tile = _at(base.player, direction, 2, -2)
        offer = _Object("other_coin_offer", second_tile, "priced_consumable")
        return replace(
            base,
            objects=(*base.objects, offer),
            coins=8,
            displayed_coin_price=price,
            displayed_other_coin_price=2 + replica,
        )
    return replace(base, coins=8, displayed_coin_price=price)


def _contribute(kind: str, layout: str, replica: int) -> Blueprint:
    return replace(_contact(kind, layout, replica), coins=6 + replica)


def _repeat(kind: str, layout: str, replica: int) -> Blueprint:
    return replace(_contact(kind, layout, replica), coins=2 + replica)


def _door_tile(direction: _Point) -> _Point:
    return _at(_CENTER, direction, _EDGE // 2)


def _door_state(config: tuple[str, bool], layout: str, replica: int) -> Blueprint:
    state, lock = config
    direction = _DIRECTIONS[layout]
    door = _door_tile(direction)
    player = _at(door, direction, -(4 + replica))
    safe = _at(player, direction, -2, (-1, 1, -1)[replica])
    return Blueprint(
        player,
        (_Object("door", door),),
        key_access=(1, False),
        door_state=state,
        door_lock=lock,
        route="direct",
        escape=_Escape(player, safe),
    )


def _door_room(state: str, layout: str, replica: int, directions: tuple[_Point, ...]) -> Blueprint:
    direction = directions[0]
    player = _at(_CENTER, direction, replica - 1)
    doors = tuple(_Object("door", _door_tile(facing)) for facing in directions)
    blocks = (
        tuple(_at(player, facing, 2 + replica % 2) for facing in directions)
        if layout == "detour"
        else ()
    )
    return Blueprint(
        player, doors, blocks, door_state=state, route="detour" if blocks else "direct"
    )


def _cross_door(locked: bool, layout: str, replica: int) -> Blueprint:
    directions = (_CARDINAL[replica],)
    base = _door_room("locked" if locked else "open", layout, replica, directions)
    return replace(base, key_access=(int(locked), False))


def _button(pressed: bool, layout: str, replica: int) -> Blueprint:
    base = _path(layout, replica, "button")
    tile = base.objects[0].tile
    return replace(
        base,
        button_state="pressed" if pressed else "unpressed",
        escape=_Escape(tile, _at(tile, _DOWN, 3), clearance=2),
    )


def _choose_door(horizontal: bool, layout: str, replica: int) -> Blueprint:
    directions = (_LEFT, _RIGHT) if horizontal else (_UP, _DOWN)
    return _door_room("open", layout, replica, directions)


def _descend(kind: str, layout: str, replica: int) -> Blueprint:
    return _path(layout, replica, kind)


_Variant = TypeVar("_Variant")
_Builder = Callable[[str, int], Blueprint]


def _cases(
    layouts: tuple[str, ...],
    builder: Callable[[_Variant, str, int], Blueprint],
    **branches: _Variant,
) -> tuple[tuple[str, ...], dict[str, _Builder]]:
    return layouts, {branch: partial(builder, variant) for branch, variant in branches.items()}


# Explicit branches choose concrete setup parameters. Neither the design file nor
# a public goal is an input to the construction implementation.
_SCENARIOS = {
    "locate_player": _cases(_PLAYER, _locate, stationary_start=False, moving_start=True),
    "move_stop": _cases(_COMPASS, _move_stop, short=False, long=True),
    "combine_inputs": _cases(
        _TARGET, _combine, move_fire="fire", move_use="moving", fire_use="firing"
    ),
    "input_timing": _cases(_TARGET[:2], _timing, tap="tap", hold_release="hold", repress="fire"),
    "detour": _cases(_GAP, _detour, single_block=False, corner=True),
    "observe_state": _cases(_PLAYER[:2], _observe, ready=6, not_ready=2),
    "resume_control": _cases(_TARGET[:2], _resume, blocked=True, after_action=False),
    "aim_fire": _cases(_TARGET, _aim, aligned=False, offset=True),
    "move_shoot": _cases(_SHOOT, _move_shoot, strafe=True, retreat=False),
    "evade": _cases(_APPROACH, _evade, straight="straight", pursuit="pursuit", crossing="crossing"),
    "take_or_swap": _cases(_PATH, _take_swap, pedestal=False, replace=True),
    "use_active": _cases(_PLAYER[:2], _use_active, ready_stationary=False, ready_moving=True),
    "prepare_fire": _cases(_TARGET, _blue_candle, blue_candle=False, prepared=True),
    "steer_attack": _cases(_TARGET, _steer, crosshair=False, independent=True),
    "charge_release": _cases(_TARGET, _charge, near=False, far=True),
    "cancel_active": _cases(_TARGET, _blue_candle, start_ready=False, start_prepared=True),
    "use_pocket": _cases(
        _MOVEMENT,
        _use_pocket,
        card=("card", "visible_card"),
        pill=("pill", "unidentified_pill"),
        rune=("rune", "visible_rune"),
    ),
    "switch_drop": _cases(
        _MOVEMENT, _switch_drop, switch_active="active", drop_card="card", drop_trinket="trinket"
    ),
    "pickup": _cases(
        _PATH,
        _pickup,
        coin="pair",
        key="pair",
        solo_coin="coin",
        bomb_pickup="bomb",
        battery="battery",
        heart_missing="heart_missing",
        heart_full="heart_full",
        heart_jar="heart_jar",
    ),
    "chest": _cases(
        _PATH,
        _chest,
        ordinary_key=("golden_chest", (1, False)),
        no_access=("golden_chest", (0, False)),
        golden_key_only=("golden_chest", (0, True)),
        contact=("ordinary_chest", (0, False)),
        blast=("blast_chest", (0, False)),
    ),
    "destroy_prop": _cases(_AIM, _prop, fire="fire", poop="poop"),
    "place_bomb": _cases(
        _EXIT, _bomb, ordinary_bomb=(1, False), no_bomb=(0, False), golden_bomb=(0, True)
    ),
    "stop_after_no_effect": _cases(
        _EXIT[:2], _no_effect, pickup="red_heart", chest="golden_chest", bomb="bomb"
    ),
    "buy_or_pass": _cases(
        _SHOP,
        _shop,
        buy_coin="multiple_prices",
        pass_coin="multiple_prices",
        affordable="affordable",
        over_budget="over_budget",
        buy_health="health_offer",
        pass_health="health_offer",
    ),
    "contribute_or_pass": _cases(
        _APPROACH[:2],
        _contribute,
        give="beggar",
        pass_beggar="beggar",
        donate="donation_machine",
        pass_donation="donation_machine",
        play="slot_machine",
        pass_slot="slot_machine",
        restock="restock_machine",
        pass_restock="restock_machine",
    ),
    "touch_or_pass": _cases(
        _PASS,
        _contact,
        blood_once="blood_machine",
        pass_blood="blood_machine",
        sacrifice_once="sacrifice_spikes",
        pass_spikes="sacrifice_spikes",
    ),
    "repeat_or_leave": _cases(_APPROACH[:2], _repeat, again="slot_machine", leave="slot_machine"),
    "door_state": _cases(
        _DOOR,
        _door_state,
        open=("open", False),
        closed=("closed", False),
        locked=("locked", False),
        approach_locked=("closed", True),
        skip_closed=("closed", False),
    ),
    "door_interaction": _cases(_PATH, _cross_door, open=False, unlock=True),
    "press_button": _cases(_PATH, _button, single=False, already_pressed=True),
    "choose_door": _cases(_PATH, _choose_door, left=True, right=True, up=False, down=False),
    "descend": _cases(_PATH, _descend, directed="next_floor_exit", undirected="next_floor_exit"),
}


def _builder(scenario: str, branch: str, layout: str) -> _Builder:
    try:
        layouts, branches = _SCENARIOS[scenario]
    except KeyError:
        raise ValueError(f"unknown scenario: {scenario!r}") from None
    try:
        build = branches[branch]
    except KeyError:
        raise ValueError(f"unknown branch for {scenario}: {branch!r}") from None
    if layout not in layouts:
        raise ValueError(f"unknown layout for {scenario}: {layout!r}")
    return build


def resolve_constructor(
    scenario: str, branch: str, layout: str
) -> Callable[[int], Blueprint] | None:
    """Resolve a raw replica builder for independent inspection with validate_start()."""
    try:
        return partial(_builder(scenario, branch, layout), layout)
    except ValueError:
        return None


def supports(scenario: str, branch: str, layout: str) -> bool:
    """Check the exact construction address without building an example."""
    return resolve_constructor(scenario, branch, layout) is not None


def _door_direction(tile: _Point) -> _Point:
    x, y = tile
    if x in (0, _EDGE):
        return _LEFT if x == 0 else _RIGHT
    return _UP if y == 0 else _DOWN


def _validate_layout(
    start: Blueprint,
    scenario: str,
    branch: str,
    layout: str,
    primary: _Object | None,
) -> None:
    if layout in _DOOR or scenario == "choose_door":
        doors = {_door_direction(obj.tile) for obj in start.objects}
        if scenario == "choose_door":
            direction = dict(left=_LEFT, right=_RIGHT, up=_UP, down=_DOWN)[branch]
            expected = {direction, (-direction[0], -direction[1])}
        else:
            expected = {_DIRECTIONS[layout]}
        if doors != expected:
            raise ValueError("door direction does not match the requested layout")
        return

    if layout not in _DIRECTIONS:
        return
    direction = _DIRECTIONS[layout]
    player = start.player
    # _validate_spec matches the reference builder's object kinds, egress and
    # player warmup. Exit layouts have egress; crossing has warmup; the other
    # directed layouts below have a primary object.
    if layout in _PLAYER and scenario != "locate_player":
        vector = _delta(_CENTER, player)
    elif layout in _EXIT:
        vector = _delta(player, cast(_Escape, start.escape).destination)
    else:
        tile = cast(_Object, primary).tile
        if layout in _PLAYER:
            vector = _delta(tile, player)
        elif layout in _GAP:
            blocks = set(start.blocks)
            blocks.update(_at(player, direction, -1, side) for side in range(-_EDGE, _EDGE + 1))
            if tile not in _distances(player, blocks, set()):
                raise ValueError("detour cannot pass on the requested gap side")
            return
        elif scenario == "evade" and branch == "crossing":
            vector = _delta(cast(_Point, start.preparation.previous_player), player)
            if _dot(_delta(player, tile), direction) <= 0:
                raise ValueError("crossing threat must approach ahead of the original movement")
        else:
            vector = _delta(player, tile)
    if layout in _COMPASS:
        aligned = all(
            (axis * facing > 0 if facing else axis == 0)
            for axis, facing in zip(vector, direction, strict=True)
        )
    else:
        aligned = _dot(vector, direction) > 0
    if not aligned:
        raise ValueError("start orientation does not match the requested layout")


def _validate_evaluation_geometry(
    start: Blueprint, scenario: str, branch: str, layout: str, primary: _Object | None
) -> None:
    if primary is None:
        return
    player, tile = start.player, primary.tile
    separation = dist(player, tile)
    approach = scenario in {"locate_player", "move_stop"} or (
        scenario == "door_state" and branch == "approach_locked"
    )
    if approach and separation <= 3:
        raise ValueError("starting distance must be outside the three-tile approach band")
    if scenario in {"move_stop", "charge_release"} and (
        (separation >= 7) != (branch in {"long", "far"})
    ):
        raise ValueError("starting distance disagrees with the seven-tile range split")
    if (
        scenario
        in {
            "take_or_swap",
            "pickup",
            "chest",
            "stop_after_no_effect",
            "buy_or_pass",
            "contribute_or_pass",
            "touch_or_pass",
            "repeat_or_leave",
            "door_state",
            "door_interaction",
            "press_button",
            "choose_door",
            "descend",
        }
        and separation <= 1
    ):
        raise ValueError("starting distance does not leave room to approach the interaction")
    if scenario in {"aim_fire", "destroy_prop"}:
        offset = min(map(abs, _delta(player, tile))) > 1
        if offset != (branch == "offset" or layout == "offset"):
            raise ValueError("starting axis offset disagrees with the one-tile aim tolerance")
    if scenario == "detour":
        blocks = set(start.blocks)
        gap = _DIRECTIONS[layout]
        if branch == "single_block" and len(blocks) != 1:
            raise ValueError("single-block layout requires one obstacle")
        if branch == "corner" and not any(
            _at(point, gap, -1) in blocks
            and any(_at(point, gap, 0, side) in blocks for side in (-1, 1))
            for point in blocks
        ):
            raise ValueError("corner layout requires a turning obstruction")
        for obstacle in blocks.intersection(_axis_cells(player, tile)):
            if tile not in _distances(player, blocks | _contact_zone(obstacle), set()):
                raise ValueError("detour is unreachable with the evaluator's obstacle margin")
    if scenario == "resume_control" and branch == "blocked":
        forward = _at(player, _DIRECTIONS[layout], 1)
        if forward not in start.blocks:
            raise ValueError("recovery start does not block the initial movement direction")
    # _validate_spec requires egress for these scenarios and matches the
    # reference's motion by object kind. Evade has just one object, its threat.
    if scenario == "move_shoot":
        aim = _DIRECTIONS[layout]
        movement = _delta(player, cast(_Escape, start.escape).destination)
        # Retreat may first leave the threat axis before moving back.
        alignment = _dot(aim, movement)
        space_matches = alignment == 0 if branch == "strafe" else alignment < 0
        if not space_matches:
            raise ValueError("available movement does not match the shooting layout")
    if scenario == "evade":
        safe = cast(_Escape, start.escape).destination
        if branch == "pursuit":
            if dist(safe, tile) <= separation + 2:
                raise ValueError("egress does not create two tiles of distancing from the pursuer")
        else:
            ray = _forward_ray(tile, cast(_Point, primary.previous), set(start.blocks))
            if (
                min(dist(player, point) for point in ray) > 1
                or min(dist(safe, point) for point in ray) <= 1
            ):
                raise ValueError("evade start or egress is inconsistent with the threat corridor")
    if scenario == "chest" and branch == "blast":
        escape = cast(_Escape, start.escape)
        if not 0 < dist(escape.origin, tile) <= escape.clearance:
            raise ValueError("chest is outside the synthetic blast clearance radius")


def _validate_spec(
    start: Blueprint,
    expected: Blueprint,
    scenario: str,
    branch: str,
    layout: str,
    distance: tuple[int, int] | None,
) -> None:
    _validate(start)
    kinds = Counter(obj.kind for obj in start.objects)
    required = Counter(obj.kind for obj in expected.objects)
    bonus = (
        Counter({"other_coin_offer": 1})
        if scenario == "buy_or_pass" and branch in {"buy_coin", "pass_coin"}
        else Counter()
    )
    if not required <= kinds <= required + bonus:
        raise ValueError("starting objects do not match the requested branch")
    if (start.route, start.bypass) != (expected.route, expected.bypass):
        raise ValueError("start does not preserve the layout's route and bypass requirements")
    if (start.door_state, start.door_lock, start.button_state) != (
        expected.door_state,
        expected.door_lock,
        expected.button_state,
    ):
        raise ValueError("door or button presentation disagrees with the requested branch")
    moving = start.preparation.previous_player is not None
    if moving != (expected.preparation.previous_player is not None) or any(
        getattr(start.preparation, field) != getattr(expected.preparation, field)
        for field in ("prepared", "firing", "recovering")
    ):
        raise ValueError("visible preparation does not match the requested branch or layout")
    if Counter(obj.kind for obj in start.objects if obj.previous is not None) != Counter(
        obj.kind for obj in expected.objects if obj.previous is not None
    ):
        raise ValueError("start must preserve the visible threat warmup")

    primary = None
    if expected.objects:
        primary_kind = expected.objects[0].kind
        primary = next(obj for obj in start.objects if obj.kind == primary_kind)
    exit_spec, escape = expected.escape, start.escape
    if exit_spec is not None:
        if (
            escape is None
            or escape.clearance < exit_spec.clearance
            or escape.max_steps > exit_spec.max_steps
        ):
            raise ValueError("start is missing its required safe egress constraint")
        if exit_spec.origin == expected.player and escape.origin != start.player:
            raise ValueError("egress must begin at the player")
        if (
            primary is not None
            and exit_spec.origin == expected.objects[0].tile
            and escape.origin != primary.tile
        ):
            raise ValueError("egress must begin at the contact object")
    if distance is not None:
        lower, upper = distance
        anchors = [obj for obj in start.objects if obj.kind in required]
        if not anchors or any(
            not lower <= dist(start.player, obj.tile) <= upper for obj in anchors
        ):
            raise ValueError(
                f"actual player distance is outside the recipe's tile interval {distance}"
            )

    _validate_layout(start, scenario, branch, layout, primary)
    _validate_evaluation_geometry(start, scenario, branch, layout, primary)


def validate_start(
    start: Blueprint, scenario: str, branch: str, layout: str, distance: tuple[int, int] | None
) -> None:
    """Check an actual synthetic start against the layout and evaluator geometry.

    ``distance`` is the recipe's inclusive straight-line tile interval, never
    the length of the cardinal approach path. This checks start constraints,
    not scoring events or real-time game behaviour.
    """
    expected = _builder(scenario, branch, layout)(layout, 0)
    _validate_spec(start, expected, scenario, branch, layout, distance)


def construct(scenario: str, branch: str, layout: str, replica: int = 0) -> Blueprint:
    """Build a whitelisted offline start for replica 0, 1 or 2."""
    return _builder(scenario, branch, layout)(layout, replica)
