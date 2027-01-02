"""Deterministic candidates for the synthetic, visible pretraining grid.

The caller supplies only the current public snapshot, an already valid public
goal, and this episode's action permissions and issued-key history. History
records requests, not movement, contact, or successful input queries. Timings
and distances are synthetic policy parameters; they are not J835 measurements.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from isaacvision.gym.bridge.actions import CTRL, MOVE_MASK, SHOOT_MASK, SPACE, E, Q

if TYPE_CHECKING:
    from ..scenario.blueprint import VisibleStart

VERSION = "offline_teacher_v2"

_EDGE = 14
_MAX_HISTORY = 192
_DIRECTIONS = {1: (0, -1), 2: (-1, 0), 4: (0, 1), 8: (1, 0)}
_DOOR_AXES = {"up": (1, 0), "left": (0, 0), "down": (1, _EDGE), "right": (0, _EDGE)}
_PICKUPS = frozenset("coin key bomb battery red_heart".split())
_OFFER_PRICE = {
    "coin_offer": ("displayed_coin_price", "coins"),
    "health_offer": ("displayed_health_price", "red_hearts"),
}
_CONTACT = frozenset(
    """
    pedestal_item ground_item golden_chest ordinary_chest blast_chest coin_offer
    other_coin_offer health_offer beggar donation_machine slot_machine restock_machine
    blood_machine sacrifice_spikes button next_floor_exit
    """.split()
)
_KINDS = (
    _PICKUPS
    | _CONTACT
    | {
        "enemy",
        "projectile",
        "steerable_tear",
        "fire",
        "poop",
        "door",
    }
)
_INTERACT = frozenset("take_leave swap_once give_once touch_once use_twice use_once_leave".split())
_ENUM_SIGNALS = {
    "active_item": {"d6", "blue_candle", "doctors_remote", "the_jar"},
    "secondary_active_item": {"yum_heart"},
    "pocket_item": {"card", "pill", "rune"},
    "trinket": {"trinket"},
    "door_state": {"open", "closed", "locked"},
    "button_state": {"unpressed", "pressed"},
}
_PUBLIC_READINGS = frozenset(
    """
    coins keys bombs golden_key golden_bomb red_hearts max_red_hearts jar_hearts
    displayed_coin_price displayed_other_coin_price displayed_health_price
    active_prepared recovering firing player_dx player_dy enemy_dx enemy_dy
    projectile_dx projectile_dy active_charge active_charge_max
    secondary_active_charge secondary_active_charge_max
    """.split()
)

_Point = tuple[int, int]
_Signal = int | bool | str


def _inside(point: Sequence[int]) -> bool:
    return all(0 < axis < _EDGE for axis in point)


def _scan_order(point: _Point) -> _Point:
    return point[1], point[0]


def check_public_fields(visible: VisibleStart) -> None:
    """Check the disclosure allowlist once before either candidate sees the start."""
    # Only plain values may cross this boundary. Subclasses can carry private
    # references even when they compare equal to a public coordinate or label.
    if visible.keys() != {"player", "objects", "blocks", "signals"} or any(
        type(key) is not str for key in visible
    ):
        raise ValueError("private field in public start")
    objects, blocks, signals = visible["objects"], visible["blocks"], visible["signals"]
    if type(objects) is not tuple or type(blocks) is not tuple or type(signals) is not dict:
        raise ValueError("private container in public start")
    for point in (visible["player"], *blocks):
        if type(point) is not tuple or any(type(axis) is not int for axis in point):
            raise ValueError("private coordinate in public start")
    for entry in objects:
        kind, x, y = entry
        if type(entry) is not tuple or type(kind) is not str or kind not in _KINDS:
            raise ValueError("private object category in public start")
        if type(x) is not int or type(y) is not int:
            raise ValueError("private object coordinate in public start")
    for key, value in signals.items():
        if type(key) is not str:
            raise ValueError("private field in public signals")
        if key in _PUBLIC_READINGS:
            if type(value) not in (int, bool):
                raise ValueError(f"private value in public reading: {key}")
        elif type(value) is not str or value not in _ENUM_SIGNALS.get(key, ()):
            raise ValueError(f"private signal in public start: {key}")


def _offset(origin: _Point, target: _Point) -> _Point:
    return target[0] - origin[0], target[1] - origin[1]


def _add(point: _Point, step: _Point) -> _Point:
    return point[0] + step[0], point[1] + step[1]


def _distance(first: _Point, second: _Point) -> int:
    dx, dy = _offset(first, second)
    return abs(dx) + abs(dy)


def _dot(first: _Point, second: _Point) -> int:
    return first[0] * second[0] + first[1] * second[1]


def _toward(origin: _Point, target: _Point) -> int:
    delta = _offset(origin, target)
    if delta == (0, 0):
        return 0
    return max(_DIRECTIONS, key=lambda key: _dot(_DIRECTIONS[key], delta))


def _rises(history: Iterable[int], mask: int) -> int:
    down = False
    count = 0
    for action in history:
        pressed = bool(action & mask)
        count += pressed and not down
        down = pressed
    return count


def _held(history: Sequence[int], mask: int, *, pressed: bool = True) -> int:
    count = 0
    for action in reversed(history):
        if bool(action & mask) != pressed:
            break
        count += 1
    return count


@dataclass(frozen=True)
class _Frame:
    player: _Point
    objects: tuple[tuple[str, int, int], ...]
    signals: dict[str, _Signal]
    blocks: frozenset[_Point]
    allowed: frozenset[int]
    history: tuple[int, ...]

    @classmethod
    def from_visible(
        cls, visible: VisibleStart, allowed: tuple[int, ...], history: tuple[int, ...]
    ) -> _Frame:
        return cls(
            visible["player"],
            visible["objects"],
            visible["signals"],
            frozenset(visible["blocks"]),
            frozenset(allowed),
            history,
        )

    @property
    def last(self) -> int:
        return self.history[-1] if self.history else 0

    def last_move(self) -> int:
        return next(
            (
                action & MOVE_MASK
                for action in reversed(self.history)
                if action & MOVE_MASK in _DIRECTIONS
            ),
            0,
        )

    def motion(self, kind: str) -> _Point | None:
        dx = self.signals.get(f"{kind}_dx")
        if dx is None:
            return None
        # Blueprint.visible() and the exercise grid emit displacements as integer pairs.
        return cast(_Point, (dx, self.signals[f"{kind}_dy"]))

    def target(self, kind: str, direction: str | None = None) -> _Point | None:
        categories = {"pickup": _PICKUPS, "machine": {"slot_machine"}}.get(kind, {kind})
        axis, edge = _DOOR_AXES.get(direction or "", (0, None))
        matches = [
            (x, y)
            for category, x, y in self.objects
            if category in categories and (edge is None or (x, y)[axis] == edge)
        ]
        return matches[0] if len(matches) == 1 else None

    def movable(
        self, point: _Point, *, obstacles: Iterable[_Point] = (), gate: _Point | None = None
    ) -> bool:
        return (
            (point == gate or _inside(point))
            and point not in self.blocks
            and point not in obstacles
        )

    def steps(
        self,
        point: _Point,
        *,
        extra: int = 0,
        obstacles: Iterable[_Point] = (),
        gate: _Point | None = None,
    ) -> Iterator[tuple[int, _Point]]:
        for key, delta in _DIRECTIONS.items():
            step = _add(point, delta)
            if key | extra in self.allowed and self.movable(step, obstacles=obstacles, gate=gate):
                yield key, step

    def avoid_contacts(self, target: _Point | None = None) -> frozenset[_Point]:
        return frozenset(
            (x, y)
            for kind, x, y in self.objects
            if kind in _CONTACT | _PICKUPS and (x, y) != target
        )

    def ready(self, item: str) -> bool:
        return (
            self.signals.get("active_item") == item
            and "active_charge" in self.signals
            and self.signals["active_charge"] == self.signals["active_charge_max"]
        )


@dataclass(frozen=True)
class _Candidate:
    name: str
    route: str = "local"
    timing: str = "tap"
    prediction: bool = False
    version: str = VERSION

    def __call__(
        self, visible: VisibleStart, goal: dict, allowed: tuple[int, ...], history: tuple[int, ...]
    ) -> int:
        if visible["signals"].get("recovering") is True or len(history) >= _MAX_HISTORY:
            return 0
        frame = _Frame.from_visible(visible, allowed, history)
        if goal.get("empty") is True:
            options = [
                (kind, (x, y))
                for kind, x, y in frame.objects
                if kind in _PICKUPS or kind == "next_floor_exit"
            ]
            if len(options) != 1:
                return 0
            _, target = options[0]
            return self.navigate(frame, target, lambda point: point == target)
        return self.decide(frame, goal)

    def navigate(self, frame, target, arrived, *, obstacles=None, gate=None):
        if arrived(frame.player):
            return 0
        if obstacles is None:
            obstacles = frame.avoid_contacts(target)

        def steps(point):
            return frame.steps(point, obstacles=obstacles, gate=gate)

        options = list(steps(frame.player))
        preferred = _toward(frame.player, target)
        if self.route == "grid":
            options.sort(
                key=lambda option: (
                    _distance(option[1], target),
                    option[0] != preferred,
                )
            )
            visited = {frame.player}
            queue = deque()
            for key, step in options:
                visited.add(step)
                queue.append((key, step))
            while queue:
                key, point = queue.popleft()
                if arrived(point):
                    return key
                for _, step in steps(point):
                    if step not in visited:
                        visited.add(step)
                        queue.append((key, step))
            return 0

        last = frame.last_move()
        stalled = frame.motion("player") == (0, 0) and (
            frame.last & MOVE_MASK in _DIRECTIONS
            and (self.route == "wall" or _held(frame.history[-2:], MOVE_MASK) == 2)
        )
        if stalled:
            options = [option for option in options if option[0] != last]
        if not options:
            return 0

        def rank(option):
            key, step = option
            delta = _DIRECTIONS[key]
            reverse = last and _dot(delta, _DIRECTIONS[last]) < 0
            if self.route == "wall":
                for _ in range(2):
                    forward = _add(step, delta)
                    if not frame.movable(forward, obstacles=obstacles, gate=gate):
                        break
                    step = forward
            return _distance(step, target), bool(reverse), key != preferred, key != last

        return min(options, key=rank)[0]

    def move_away(self, frame, origin=None, *, extra=0):
        obstacles = frame.avoid_contacts()
        options = list(frame.steps(frame.player, extra=extra, obstacles=obstacles))
        if not options:
            return 0
        last = frame.last_move()
        motion = frame.motion("player")
        if motion in (None, (0, 0)):
            motion = _DIRECTIONS.get(last, (0, 0))

        def rank(option):
            key, step = option
            clearance = sum(1 for _ in frame.steps(step, obstacles=obstacles))
            distance = _distance(step, origin) if origin is not None else 0
            if self.route == "grid":
                return distance, clearance, _dot(_DIRECTIONS[key], motion)
            return distance, _dot(_DIRECTIONS[key], motion), clearance

        return max(options, key=rank)[0] | extra

    def decide(self, frame, goal):
        verb, kind = goal["verb"], goal["object"]
        target = frame.target(kind, goal.get("direction"))
        if kind == "door":
            return self.door(frame, target, verb)
        if verb == "try_place":
            return self.bomb(frame, None)
        if verb == "blast_open":
            if target is None and not _rises(frame.history, E):
                return 0
            return self.bomb(frame, target, blast=True)
        if verb in {"prepare_fire", "finish_fire", "prepare_cancel", "cancel"}:
            return self.candle(frame, target, verb)
        if kind in {"active_slot", "pocket_slot", "card", "trinket"}:
            return self.slot(frame, verb, kind)
        if verb == "avoid":
            return self.evade(frame, target, kind)
        if target is None:
            if verb == "take_leave" and frame.last_move():
                # Keep moving clear of visible contacts; absence alone is not proof of pickup.
                return self.move_away(frame)
            return 0
        if verb in {
            "hit",
            "destroy",
            "strafe_fire",
            "retreat_fire",
            "fire_twice",
            "steer_crosshair",
            "steer_while_moving",
            "charge_release",
        }:
            return self.attack(frame, target, kind, verb)
        return self.contact(frame, target, verb, kind)

    def door(self, frame, target, verb):
        state = frame.signals.get("door_state")
        if target is None or state is None:
            return 0
        if verb == "approach_if_locked" and state == "locked":
            return self.stop_near(frame, target)
        if state == "open" and verb != "approach_if_locked":
            return self.navigate(frame, target, lambda point: point == target, gate=target)
        if verb == "unlock_cross" and state == "locked":
            if frame.signals["keys"] or frame.signals["golden_key"]:
                return self.navigate(frame, target, lambda point: point == target, gate=target)
        return self.move_away(frame, target)

    def stop_near(self, frame, target):
        distance = _distance(frame.player, target)
        motion = frame.motion("player")
        if distance <= 1 or (
            distance == 2 and motion and _distance(_add(frame.player, motion), target) <= 1
        ):
            return 0
        return self.navigate(frame, target, lambda point: _distance(point, target) <= 1)

    def contact(self, frame, target, verb, kind):
        if verb == "nudge":
            attempts = sum(bool(action & MOVE_MASK) for action in frame.history)
            blocked_initial_press = (
                attempts == 1
                and self.timing == "feedback"
                and frame.last & MOVE_MASK
                and frame.motion("player") == (0, 0)
            )
            if attempts and not blocked_initial_press:
                return 0
            return self.navigate(frame, target, lambda point: point == target)
        if verb in {"approach", "align_stop", "approach_stop"}:
            return self.stop_near(frame, target)
        if verb in {"buy_once", "buy_if_affordable"}:
            price_key, balance_key = _OFFER_PRICE[kind]
            price = frame.signals.get(price_key)
            if price is None:
                return 0
            balance = frame.signals[balance_key]
            payable = balance > price if balance_key == "red_hearts" else balance >= price
            if not payable:
                return self.pass_target(frame, target) if verb == "buy_if_affordable" else 0
        if verb == "pass":
            return self.pass_target(frame, target)
        if verb == "press_if_needed":
            if frame.signals.get("button_state") == "pressed":
                return self.move_away(frame, target)
            if frame.signals.get("button_state") != "unpressed":
                return 0
        if verb in _INTERACT | {"try_pickup", "try_open", "buy_once", "buy_if_affordable"}:
            return self.touch(frame, target, verb)
        return self.navigate(frame, target, lambda point: point == target)

    def pass_target(self, frame, target):
        if frame.player == target:
            return self.move_away(frame, target)
        direct = _toward(frame.player, target)
        first_move = next(
            (action & MOVE_MASK for action in frame.history if action & MOVE_MASK in _DIRECTIONS),
            direct,
        )
        approach = _DIRECTIONS[first_move]
        ahead = _dot(_offset(target, frame.player), approach)
        if ahead >= 2:
            return 0
        waypoint = _add(_add(target, approach), approach)
        if not _inside(waypoint):
            waypoint = _add(target, approach)
        return self.navigate(
            frame,
            waypoint,
            lambda point: _dot(_offset(target, point), approach) >= 2 or point == waypoint,
            obstacles=frame.avoid_contacts(),
        )

    def touch(self, frame, target, verb):
        distance = _distance(frame.player, target)
        last_move = frame.last_move()
        toward = _toward(frame.player, target)
        motion = frame.motion("player")
        # Bound unconfirmed requests more tightly for interactions that can spend resources.
        patience = _EDGE if verb in {"try_open", "try_pickup"} else 3
        attempted = (
            distance == 0
            or (distance == 1 and toward == last_move and motion == (0, 0))
            or (
                distance == 1
                and toward == last_move
                and motion is None
                # Without a displacement sample, limit sustained requests but
                # don't infer a failed contact from the first few approach keys.
                and len(frame.history) >= patience
                and all(action & MOVE_MASK == toward for action in frame.history[-patience:])
            )
        )
        pauses = 0
        moving = False
        for action in frame.history:
            pressed = bool(action & MOVE_MASK)
            pauses += moving and not pressed
            moving = pressed
        # A release marks the end of the approach, not a successful contact. The
        # explicit repeat schedules a withdrawal and a second approach after a gap.
        if verb == "use_twice" and pauses == 1:
            if frame.last:
                return 0
            return self.move_away(frame, target) if distance <= 1 else 0
        if pauses == 0 or (verb == "use_twice" and pauses == 2):
            if attempted:
                return 0
            if (
                pauses
                and _held(frame.history, MOVE_MASK, pressed=False) == 1
                and self.timing == "feedback"
            ):
                return 0
            return self.navigate(frame, target, lambda point: point == target)
        return self.move_away(frame, target) if distance < 3 else 0

    def bomb(self, frame, target, *, blast=False):
        if _rises(frame.history, E):
            since = next(i for i, action in enumerate(reversed(frame.history)) if action & E)
            if since >= 7:
                return 0
            if self.route == "grid" and target is not None:
                return self.navigate(
                    frame,
                    frame.player,
                    lambda point: _distance(point, target) >= 5,
                )
            return self.move_away(frame, target)
        if blast:
            if not (frame.signals["bombs"] or frame.signals["golden_bomb"]):
                return 0
            if _distance(frame.player, target) > 1:
                return self.navigate(frame, target, lambda point: _distance(point, target) <= 1)
        return E if E in frame.allowed else 0

    def candle(self, frame, target, verb):
        prepared = frame.signals.get("active_prepared")
        if prepared is None:
            return 0
        fire = verb in {"prepare_fire", "finish_fire"}
        if fire and target is None:
            return 0
        edges = _rises(frame.history, SPACE)
        if prepared:
            if frame.last & SPACE or (
                self.timing == "feedback"
                and edges
                and _held(frame.history, SPACE, pressed=False) < 2
            ):
                return 0
            if fire:
                shot = _toward(frame.player, target) << 4
                return (
                    shot if not _rises(frame.history, SHOOT_MASK) and shot in frame.allowed else 0
                )
            limit = 2 if verb == "prepare_cancel" else 1
            return SPACE if edges < limit and SPACE in frame.allowed else 0
        if verb in {"prepare_cancel", "prepare_fire"} and not edges and frame.ready("blue_candle"):
            return SPACE if SPACE in frame.allowed else 0
        if (fire and _rises(frame.history, SHOOT_MASK)) or (
            not fire and edges >= (2 if verb == "prepare_cancel" else 1)
        ):
            return self.resume(frame, SHOOT_MASK if fire else SPACE)
        return 0

    def slot(self, frame, verb, kind):
        if verb == "drop":
            visible = (
                frame.signals.get("pocket_item") == "card"
                if kind == "card"
                else frame.signals.get("trinket") == "trinket"
            )
            maximum = 64 if self.timing == "slot" else 48
            was_released = _rises(frame.history, CTRL) and not frame.last & CTRL
            if (
                visible
                and CTRL in frame.allowed
                and not was_released
                and _held(frame.history, CTRL) < maximum
            ):
                return CTRL
            return self.resume(frame, CTRL)
        if verb == "switch":
            has_slots = "active_item" in frame.signals and "secondary_active_item" in frame.signals
            if has_slots and not _rises(frame.history, CTRL) and CTRL in frame.allowed:
                return CTRL
            return self.resume(frame, CTRL)
        if kind == "pocket_slot":
            if (
                "pocket_item" in frame.signals
                and not _rises(frame.history, Q)
                and Q in frame.allowed
            ):
                return Q
            return self.resume(frame, Q, feedback_pending="pocket_item" in frame.signals)
        if _rises(frame.history, SPACE):
            if verb == "use_while_firing":
                return self.combo_shot(frame)
            if verb == "use_while_moving":
                return self.move_away(frame)
            return self.resume(frame, SPACE, feedback_pending=frame.ready("d6"))
        if not frame.ready("d6"):
            if verb == "use_if_ready" and "active_charge" in frame.signals:
                return self.move_away(frame)
            return 0
        if verb == "use_while_moving":
            if self.timing == "timed" and not frame.last & MOVE_MASK:
                return self.move_away(frame)
            return self.move_away(frame, extra=SPACE)
        if verb == "use_while_firing":
            return self.combo_shot(frame, activate=True)
        return SPACE if SPACE in frame.allowed else 0

    def resume(self, frame, mask, *, feedback_pending=False):
        if not _rises(frame.history, mask):
            return 0
        release_delay = 2 if self.timing in {"feedback", "slot"} else 1
        if self.timing == "feedback" and feedback_pending:
            release_delay = 4
        if _held(frame.history, mask, pressed=False) < release_delay:
            return 0
        return self.move_away(frame)

    def combo_shot(self, frame, *, activate=False):
        enemy = frame.target("enemy")
        if enemy is None:
            return 0
        shot = self.aim(frame, frame.player, enemy)
        if not shot:
            return self.reposition(frame, enemy)
        if activate and self.timing == "timed" and not frame.last & SHOOT_MASK:
            if shot in frame.allowed:
                return shot
        action = shot | (SPACE if activate else 0)
        return action if action in frame.allowed else 0

    def project(self, frame, kind, point):
        if self.prediction and (motion := frame.motion(kind)) is not None:
            return tuple(min(_EDGE - 1, max(1, a + b)) for a, b in zip(point, motion, strict=True))
        return point

    def aim(self, frame, origin, target):
        dx, dy = _offset(origin, target)
        if (dx and dy) or not (dx or dy):
            return 0
        key = _toward(origin, target)
        point = _add(origin, _DIRECTIONS[key])
        while point != target:
            if point in frame.blocks:
                return 0
            point = _add(point, _DIRECTIONS[key])
        return key << 4

    def reposition(self, frame, target):
        def lined_up(point):
            return self.aim(frame, point, target) in frame.allowed - {0}

        if self.route == "grid":
            return self.navigate(
                frame, target, lined_up, obstacles=frame.avoid_contacts() | {target}
            )
        options = list(frame.steps(frame.player, obstacles=frame.avoid_contacts() | {target}))
        if not options:
            return 0
        return min(
            options,
            key=lambda option: (
                not lined_up(option[1]),
                min(map(abs, _offset(option[1], target))),
                _distance(option[1], target),
            ),
        )[0]

    def attack(self, frame, target, kind, verb):
        target = self.project(frame, kind, target)
        if verb in {"steer_crosshair", "steer_while_moving"}:
            return self.steer(frame, target, verb)
        if verb in {"strafe_fire", "retreat_fire"}:
            shot = _toward(frame.player, target) << 4
            action = self.moving_shot(frame, target, shot, retreat=verb == "retreat_fire")
            prelude = action & MOVE_MASK
            if self.timing == "timed" and not frame.history and prelude in frame.allowed:
                return prelude
            return action
        shot = self.aim(frame, frame.player, target)
        if verb == "fire_twice":
            edges = _rises(frame.history, SHOOT_MASK)
            gap = 2 if self.timing == "feedback" and not frame.signals.get("firing") else 1
            if edges >= 2 or (edges and _held(frame.history, SHOOT_MASK, pressed=False) < gap):
                return 0
        if verb == "charge_release":
            if _rises(frame.history, SHOOT_MASK) and not frame.last & SHOOT_MASK:
                return 0
            duration = 8
            if self.timing == "feedback":
                duration = min(18, 5 + 2 * _distance(frame.player, target))
            if _held(frame.history, SHOOT_MASK) >= duration:
                return 0
        if shot:
            return shot if shot in frame.allowed else 0
        return self.reposition(frame, target)

    def steer(self, frame, target, verb):
        cursor = frame.target("steerable_tear")
        if cursor is None:
            if (
                verb == "steer_crosshair"
                and frame.ready("doctors_remote")
                and not _rises(frame.history, SPACE)
                and SPACE in frame.allowed
            ):
                return SPACE
            return 0
        shot = _toward(cursor, target) << 4
        if not shot:
            return 0
        if verb == "steer_while_moving":
            return self.moving_shot(frame, target, shot, retreat=False)
        return shot if shot in frame.allowed else 0

    def moving_shot(self, frame, target, shot, *, retreat):
        if not shot:
            return 0
        aim_vector = _DIRECTIONS[shot >> 4]
        options = [
            (key, step)
            for key, step in frame.steps(
                frame.player,
                extra=shot,
                obstacles=frame.avoid_contacts() | {target},
            )
            if _dot(_DIRECTIONS[key], aim_vector) == (-1 if retreat else 0)
        ]
        if not options:
            return self.reposition(frame, target)
        threat = frame.target("projectile")
        if threat is not None:
            threat = self.project(frame, "projectile", threat)
        last = frame.last_move()
        key, _ = max(
            options,
            key=lambda option: (
                0 if threat is None else _distance(option[1], threat),
                option[0] == last,
            ),
        )
        return key | shot

    def evade(self, frame, target, kind):
        if target is None:
            return self.move_away(frame) if frame.last_move() else 0
        projected = self.project(frame, kind, target)
        motion = frame.motion(kind)
        options = list(frame.steps(frame.player, obstacles=frame.avoid_contacts() | {target}))
        if not options:
            return 0
        last = frame.last_move()

        def risk(option):
            key, step = option
            if kind == "projectile" and motion and motion != (0, 0):
                dx, dy = _offset(projected, step)
                lane = abs(dx * motion[1] - dy * motion[0])
            else:
                lane = 0
            return lane, _distance(step, projected), key == last

        return max(options, key=risk)[0]


_CANDIDATES = {
    item.name: item
    for item in (
        _Candidate("direct_fsm"),
        _Candidate("grid_fsm", route="grid"),
        _Candidate("combo_fsm"),
        _Candidate("timed_combo_fsm", timing="timed"),
        _Candidate("timing_fsm"),
        _Candidate("feedback_fsm", timing="feedback"),
        _Candidate("wall_follow_fsm", route="wall"),
        _Candidate("slot_fsm", timing="slot"),
        _Candidate("recovery_fsm", route="wall"),
        _Candidate("aim_fsm"),
        _Candidate("predictive_aim_fsm", route="grid", prediction=True),
        _Candidate("strafe_fsm"),
        _Candidate("evade_fsm"),
        _Candidate("predictive_evade_fsm", prediction=True),
        _Candidate("two_stage_fsm"),
        _Candidate("steer_fsm"),
        _Candidate("charge_fsm"),
        _Candidate("bomb_retreat_fsm"),
        _Candidate("grid_retreat_fsm", route="grid"),
        _Candidate("grid_aim_fsm", route="grid"),
        _Candidate("grid_recovery_fsm", route="grid"),
        _Candidate("contact_fsm"),
        _Candidate("grid_contact_fsm", route="grid"),
        _Candidate("door_fsm"),
        _Candidate("grid_door_fsm", route="grid"),
        _Candidate("exit_fsm"),
        _Candidate("grid_exit_fsm", route="grid"),
    )
}


def resolve(name: str) -> _Candidate:
    """Return the stable, stateless offline policy under a registered name.

    A candidate returns a raw Gym mask from ``allowed``. Zero releases every
    key. ``history`` is the at-most-192 preceding issued masks for this goal
    and control segment; an older mask may have since lost authorization.
    Missing optional cues cannot establish eligibility or success. An explicit
    empty goal can approach a single visible collectible or floor entrance.
    An unknown registered name raises ``ValueError``.
    """
    try:
        return _CANDIDATES[name]
    except KeyError:
        raise ValueError(f"unknown offline teacher: {name!r}") from None


_EXERCISE_STEPS = 40
_AFTER_FEEDBACK = 5
_AIM_EXERCISES = {"hit", "destroy", "fire_twice", "charge_release"}
_FINITE_OPERATIONS = {
    "nudge",
    "fire_twice",
    "charge_release",
    "prepare_fire",
    "finish_fire",
    "prepare_cancel",
    "cancel",
    "switch",
    "drop",
    "try_place",
    "blast_open",
}
_COMBO_EXERCISES = {
    "strafe_fire": (MOVE_MASK, SHOOT_MASK),
    "retreat_fire": (MOVE_MASK, SHOOT_MASK),
    "steer_while_moving": (MOVE_MASK, SHOOT_MASK),
    "use_while_moving": (MOVE_MASK, SPACE),
    "use_while_firing": (SHOOT_MASK, SPACE),
}
_APPROACH_EXERCISES = {"approach", "approach_stop", "align_stop", "approach_if_locked"}
_TOUCH_EXERCISES = _INTERACT | {"try_pickup", "try_open", "buy_once", "buy_if_affordable"}


def _copy_visible(visible):
    return {**visible, "signals": visible["signals"].copy()}


def _exercise_task(frame, goal):
    if goal.get("empty"):
        options = [
            (kind, (x, y))
            for kind, x, y in frame.objects
            if kind in _PICKUPS or kind == "next_floor_exit"
        ]
        if len(options) != 1:
            return "empty", None, None
        kind, target = options[0]
        return ("enter" if kind == "next_floor_exit" else "pickup"), kind, target
    verb, kind = goal["verb"], goal["object"]
    return verb, kind, frame.target(kind, goal.get("direction"))


def _exercise_opportunity(frame, verb, kind, target):
    signals = frame.signals
    if verb in _COMBO_EXERCISES:
        if kind == "active_slot" and not frame.ready("d6"):
            return ()
        if verb == "use_while_firing" and frame.target("enemy") is None:
            return ()
        if verb == "steer_while_moving" and frame.target("steerable_tear") in {None, target}:
            return ()
        return _COMBO_EXERCISES[verb] if kind == "active_slot" or target is not None else ()
    if verb == "try_place":
        return (E,)
    if verb == "blast_open":
        return (E,) if target is not None and (signals["bombs"] or signals["golden_bomb"]) else ()
    if verb == "switch":
        return (CTRL,) if {"active_item", "secondary_active_item"} <= signals.keys() else ()
    if verb == "drop":
        return (CTRL,) if kind in (signals.get("pocket_item"), signals.get("trinket")) else ()
    if kind == "pocket_slot":
        return (Q,) if "pocket_item" in signals else ()
    if verb in {"cancel", "prepare_cancel", "prepare_fire", "finish_fire"}:
        if kind == "enemy" and target is None:
            return ()
        if signals.get("active_prepared"):
            return (SPACE,) if kind == "active_slot" else (SHOOT_MASK,)
        armed_goal = verb in {"prepare_cancel", "prepare_fire"}
        return (SPACE,) if armed_goal and frame.ready("blue_candle") else ()
    if kind == "active_slot":
        if frame.ready("d6"):
            return (SPACE,)
        return (MOVE_MASK,) if verb == "use_if_ready" and "active_charge" in signals else ()
    if target is None:
        return ()
    if verb == "steer_crosshair":
        cursor = frame.target("steerable_tear")
        if cursor is not None:
            return (SHOOT_MASK,) if cursor != target else ()
        return (SPACE,) if frame.ready("doctors_remote") else ()
    if verb in _AIM_EXERCISES:
        return (SHOOT_MASK,)
    if verb in {"buy_once", "buy_if_affordable"} and _OFFER_PRICE[kind][0] not in signals:
        return ()
    if verb == "press_if_needed" and "button_state" not in signals:
        return ()
    if kind == "door" and "door_state" not in signals:
        return ()
    if verb in _APPROACH_EXERCISES and _distance(frame.player, target) <= 1:
        if verb != "approach_if_locked" or signals["door_state"] == "locked":
            return ()
    return (MOVE_MASK,) if frame.player != target else ()


class _ExerciseGrid:
    """Small, public-response fixture; not a simulator or an evaluator."""

    def __init__(self, visible, verb, kind, target):
        self.visible = _copy_visible(visible)
        self.verb = verb
        self.kind = kind
        self.target = target
        self.actions = []
        self.moved = False
        self.feedback_at = None
        self.release_mask = 0
        self.active_at = None
        self.contacts = 0

    def feedback(self, mask):
        if self.feedback_at is None:
            self.feedback_at = len(self.actions)
            self.release_mask = mask

    def remove_target(self):
        self.visible["objects"] = tuple(
            entry
            for entry in self.visible["objects"]
            if (entry[0], entry[1:]) != (self.kind, self.target)
        )

    def move(self, action):
        visible, target = self.visible, self.target
        player = visible["player"]
        signals = visible["signals"]
        step = _add(player, _DIRECTIONS.get(action & MOVE_MASK, (0, 0)))
        if (
            step == target
            and self.verb == "unlock_cross"
            and signals.get("door_state") == "locked"
            and (signals["keys"] or signals["golden_key"])
        ):
            signals["door_state"] = "open"
            if not signals["golden_key"]:
                signals["keys"] -= 1
        unblocked = _inside(step) or (
            step == target and self.kind == "door" and signals.get("door_state") == "open"
        )
        if not unblocked or step in visible["blocks"]:
            step = player
        at_target = step != player and step == target
        if at_target and self.verb in _TOUCH_EXERCISES and self.feedback_at is None:
            self.contacts += 1
            if self.verb == "use_twice":
                step = player
            if self.verb != "use_twice" or self.contacts >= 2:
                self.feedback(0)
        elif at_target and self.verb in _TOUCH_EXERCISES:
            self.contacts += 1
        signals["player_dx"], signals["player_dy"] = _offset(player, step)
        self.moved |= step != player
        visible["player"] = step
        if at_target and self.verb in {
            "reach",
            "pickup",
            "enter",
            "cross",
            "cross_if_open",
            "unlock_cross",
            "open",
        }:
            self.remove_target()
            self.feedback(MOVE_MASK)
        if target is not None and self.verb in _APPROACH_EXERCISES:
            if (self.kind != "door" or signals.get("door_state") == "locked") and _distance(
                step, target
            ) == 1:
                self.feedback(MOVE_MASK)
        if self.verb == "nudge" and self.moved:
            self.feedback(MOVE_MASK)

    def operate(self, action, last):
        self.move(action)
        signals = self.visible["signals"]
        presses = action & ~last
        signals.pop("firing", None)
        if action & SHOOT_MASK:
            signals["firing"] = True
        if presses & SPACE:
            if "active_prepared" in signals:
                signals["active_prepared"] = not signals["active_prepared"]
                if not signals["active_prepared"]:
                    self.feedback(SPACE | SHOOT_MASK)
            elif self.verb == "steer_crosshair" and self.target is not None:
                cursor = self.visible["player"]
                self.visible["objects"] = tuple(
                    sorted(
                        (*self.visible["objects"], ("steerable_tear", *cursor)),
                        key=lambda item: _scan_order(item[1:]),
                    )
                )
            elif "active_charge" in signals and self.active_at is None:
                self.active_at = len(self.actions) + 3
        if self.active_at == len(self.actions):
            signals["active_charge"] = 0
            self.feedback(SPACE)
        if presses & Q and "pocket_item" in signals:
            del signals["pocket_item"]
            self.feedback(Q)
        if presses & CTRL and self.verb == "switch":
            self.feedback(CTRL)
        if self.verb == "drop" and _held(self.actions, CTRL) == 5:
            signals.pop("pocket_item" if self.kind == "card" else "trinket", None)
            self.feedback(CTRL)
        if presses & E:
            if signals["bombs"] and not signals["golden_bomb"]:
                signals["bombs"] -= 1
            self.feedback(E)
        if (
            action & SHOOT_MASK
            and signals.get("active_prepared")
            and self.verb
            in {
                "prepare_fire",
                "finish_fire",
            }
        ):
            signals["active_prepared"] = False
            self.feedback(SPACE | SHOOT_MASK)

    def attack(self, action):
        shot = action & SHOOT_MASK
        if shot and action & MOVE_MASK and self.verb in {"strafe_fire", "retreat_fire"}:
            if self.feedback_at is None and self.target is not None:
                self.remove_target()
                self.feedback(SHOOT_MASK)
        if self.verb in {"steer_crosshair", "steer_while_moving"} and shot:
            visible = self.visible
            cursor = next(
                (entry[1:] for entry in visible["objects"] if entry[0] == "steerable_tear"), None
            )
            if cursor is not None:
                step = _add(cursor, _DIRECTIONS[shot >> 4])
                if _inside(step):
                    others = (item for item in visible["objects"] if item[0] != "steerable_tear")
                    visible["objects"] = tuple(
                        sorted(
                            (*others, ("steerable_tear", *step)),
                            key=lambda item: _scan_order(item[1:]),
                        )
                    )
                if step == self.target:
                    self.feedback(SHOOT_MASK)
        if self.verb == "fire_twice" and _rises(self.actions, SHOOT_MASK) >= 2:
            self.feedback(SHOOT_MASK)
        if self.verb == "charge_release" and not shot:
            if _held(self.actions[:-1], SHOOT_MASK) >= 3:
                self.feedback(SHOOT_MASK)
        if shot and self.verb in {"hit", "destroy"} and self.target is not None:
            player = self.visible["player"]
            direction = _DIRECTIONS[shot >> 4]
            length = _distance(player, self.target)
            ray = set(self.visible["blocks"])
            if (
                length
                and _add(player, (direction[0] * length, direction[1] * length)) == self.target
                and all(
                    _add(player, (direction[0] * i, direction[1] * i)) not in ray
                    for i in range(1, length)
                )
            ):
                self.remove_target()
                self.feedback(SHOOT_MASK)

    def step(self, action):
        last = self.actions[-1] if self.actions else 0
        self.actions.append(action)
        if self.visible["signals"].get("recovering"):
            if len(self.actions) == 2:
                del self.visible["signals"]["recovering"]
            return
        self.operate(action, last)
        self.attack(action)


def _exercise_suggest(candidate, visible, goal, allowed, history):
    suggestions = []
    for _ in range(2):
        snapshot, instruction = _copy_visible(visible), goal.copy()
        action = candidate(snapshot, instruction, allowed, history)
        if snapshot != visible or instruction != goal:
            raise ValueError("candidate modified its public input")
        if type(action) is not int or action not in allowed:
            raise ValueError("candidate returned an unauthorized action")
        suggestions.append(action)
    if suggestions[0] != suggestions[1]:
        raise ValueError("candidate returned different actions for identical inputs")
    return suggestions[0]


def exercise(candidate, visible: VisibleStart, goal: dict, allowed: tuple[int, ...]) -> dict:
    """Run the supplied binding on a detached, bounded synthetic public response.

    The JSON-compatible report includes raw ``actions`` from the given start,
    ``recovery_actions`` from a separate inhibited probe, and
    ``feedback_actions`` after a synthetic stop cue when one is reached.
    ``checks`` uses None for unavailable opportunities or cues. ``passed``
    reports fixture checks, never successful gameplay or teacher qualification.
    """
    frame = _Frame.from_visible(visible, allowed, ())
    verb, kind, target = _exercise_task(frame, goal)
    grid = _ExerciseGrid(visible, verb, kind, target)
    required = _exercise_opportunity(frame, verb, kind, target)
    opportunity = bool(required) and any(
        all(action & mask for mask in required) for action in allowed
    )
    recovery_actions, issues = [], []
    try:
        # The registered start must be the candidate's first observation.
        for _ in range(_EXERCISE_STEPS):
            action = _exercise_suggest(candidate, grid.visible, goal, allowed, tuple(grid.actions))
            grid.step(action)
            if (
                grid.feedback_at is not None
                and len(grid.actions) >= grid.feedback_at + _AFTER_FEEDBACK
            ):
                break
        inhibited = _copy_visible(visible)
        inhibited["signals"]["recovering"] = True
        for _ in range(2):
            action = _exercise_suggest(candidate, inhibited, goal, allowed, tuple(recovery_actions))
            recovery_actions.append(action)
    except Exception as error:
        issues.append(f"{type(error).__name__}: {error}")

    acted = None
    if opportunity:
        acted = any(all(action & mask for mask in required) for action in grid.actions)
        if MOVE_MASK in required:
            acted = acted and grid.moved
        if not acted:
            issues.append("no task-appropriate action at a visible opportunity")
    quiet = len(recovery_actions) == 2 and not any(recovery_actions)
    if not quiet:
        issues.append("candidate did not stay released during visible recovery")
    idle_active = (
        kind == "active_slot"
        and verb in {"use_if_ready", "use_once", "use_while_moving", "use_while_firing"}
        and not frame.ready("d6")
    )
    if idle_active and any(action & SPACE for action in grid.actions):
        issues.append("candidate requested an active operation without visible readiness")
    feedback_actions = [] if grid.feedback_at is None else grid.actions[grid.feedback_at :]
    released = None
    if grid.feedback_at is not None and grid.release_mask:
        released = len(feedback_actions) >= _AFTER_FEEDBACK and not any(
            action & grid.release_mask for action in feedback_actions
        )
    if verb in _TOUCH_EXERCISES and grid.contacts:
        released = grid.contacts <= (2 if verb == "use_twice" else 1)
    if verb == "fire_twice" and opportunity and _rises(grid.actions, SHOOT_MASK) != 2:
        released = False
    if verb in _FINITE_OPERATIONS and opportunity and grid.feedback_at is None:
        released = False
    if released is False:
        issues.append("candidate did not complete a bounded release or repeated after a stop cue")
    return {
        "validation": "offline_synthetic",
        "version": VERSION,
        "qualified": False,
        "task": goal.copy(),
        "passed": not issues,
        "checks": {
            "acted_on_opportunity": acted,
            "quiet_while_recovering": quiet,
            "released_after_feedback": released,
        },
        "issues": issues,
        "actions": grid.actions,
        "recovery_actions": recovery_actions,
        "feedback_at": grid.feedback_at,
        "feedback_actions": feedback_actions,
    }
