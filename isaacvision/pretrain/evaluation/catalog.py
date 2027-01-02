"""Independent offline scoring of normalized, source-bound pretraining fragments.

The input is a JSON ledger, not controller suggestions or live game telemetry. A
trusted adapter must produce the visible start, sampled positions, actual key
queries and independently verified feedback before these rules can score it.
Coordinates and timing constants below define the offline examples' units; they
are not J835 pixel distances, native hold thresholds or bridge bindings.
"""

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from math import dist, isfinite

_MOVE = {"W": (0, -1), "A": (-1, 0), "S": (0, 1), "D": (1, 0)}
_SHOOT = {"Up": (0, -1), "Left": (-1, 0), "Down": (0, 1), "Right": (1, 0)}
_DOOR_VECTOR = {"left": _MOVE["A"], "right": _MOVE["D"], "up": _MOVE["W"], "down": _MOVE["S"]}
_OPPOSITE_DOOR = {"left": "right", "right": "left", "up": "down", "down": "up"}
_GROUPS = {"move": set(_MOVE), "shoot": set(_SHOOT)}
_KEYS = set(_MOVE) | set(_SHOOT) | {"Space", "Ctrl", "Q", "E"}
_FEEDBACK = frozenset(
    """
    contact no_effect take swap active prepare fire cancel steer charge pocket
    switch drop shot hit danger clear damage blocked inhibit control
    pickup open destroy plant blast buy contribution trigger settled
    unlock transition button
    """.split()
)


class _Rejected(ValueError):
    pass


def _require(condition: object, reason: str) -> None:
    if not condition:
        raise _Rejected(reason)


def _name(value: object) -> bool:
    return isinstance(value, str) and bool(value)


def _integer(value: object, minimum: int = 0) -> bool:
    return type(value) is int and value >= minimum


def _point(value: object) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 2
        and all(type(axis) in (float, int) and abs(axis) <= 1_000_000 for axis in value)
    )


def _exact(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(actual, dict):
        return actual.keys() == expected.keys() and all(
            _exact(value, expected[key]) for key, value in actual.items()
        )
    if isinstance(actual, list):
        return len(actual) == len(expected) and all(
            _exact(a, b) for a, b in zip(actual, expected, strict=False)
        )
    return actual == expected


def _delta(before, after):
    return tuple(end - start for start, end in zip(before, after, strict=False))


def _dot(first, second):
    return sum(a * b for a, b in zip(first, second, strict=False))


def _cross(first, second):
    return first[0] * second[1] - first[1] * second[0]


def _segment_distance(point, start, end):
    segment = _delta(start, end)
    length = _dot(segment, segment)
    if not length:
        return dist(point, start)
    ratio = min(1, max(0, _dot(_delta(start, point), segment) / length))
    return dist(point, [start[0] + ratio * segment[0], start[1] + ratio * segment[1]])


def _fields(record, **expected):
    for name, value in expected.items():
        _require(name in record and _exact(record[name], value), f"wrong or missing {name}")


def _among(record, name, values):
    value = record.get(name)
    _require(any(_exact(value, expected) for expected in values), f"unexpected {name}")
    return value


def _numbers(record, *keys):
    values = [record.get(key) for key in keys]
    _require(all(_integer(value) for value in values), "missing or invalid counter snapshot")
    return values


def _json_value(value: object) -> bool:
    if type(value) is list:
        return all(_json_value(item) for item in value)
    if type(value) is dict:
        return all(isinstance(key, str) and _json_value(item) for key, item in value.items())
    return (
        value is None or type(value) in (str, bool, int) or type(value) is float and isfinite(value)
    )


@dataclass(frozen=True)
class _Event:
    tick: int
    order: int
    identity: str
    kind: str
    data: dict

    @property
    def time(self) -> tuple[int, int]:
        return self.tick, self.order


class _Run:
    def __init__(self, trace: dict, rule: "_Rule", branch: str) -> None:
        _require(isinstance(trace, dict) and _json_value(trace), "not a normalized JSON trace")
        self.source = trace.get("source")
        target = trace.get("target")
        steps = trace.get("steps")
        self.events = []
        self.loss_start = None
        self.loss_feedback = None
        self.duplicates = 0
        _require(
            isinstance(self.source, list)
            and len(self.source) == 3
            and all(map(_name, self.source)),
            "invalid instance/run/fragment identity",
        )
        if not isinstance(target, dict) or not _name(target.get("id")):
            raise _Rejected("missing target")
        self.target = target
        _fields(self.target, kind=rule.kinds[branch])
        if not isinstance(steps, list) or not 2 <= len(steps) <= rule.step_limit(branch) + 1:
            raise _Rejected("missing, short or over-budget fragment")
        self.steps = steps
        permitted = rule.narrow.get(branch, rule.actions)
        allowed = set().union(*(_GROUPS.get(group, {group}) for group in permitted))
        self._read_steps(allowed)
        visible = self.steps[0].get("visible")
        _require(isinstance(visible, list) and visible, "missing visible start")
        self.visible = {}
        for obj in visible:
            _require(
                isinstance(obj, dict)
                and _name(obj.get("id"))
                and _name(obj.get("kind"))
                and _point(obj.get("position"))
                and obj["id"] not in self.visible,
                "invalid or conflicting visible object",
            )
            self.visible[obj["id"]] = obj
        self.obj = self.visible.get(self.target["id"], {})
        _fields(self.obj, kind=self.target["kind"])
        self._read_events()

    def _read_steps(self, allowed: set[str]) -> None:
        for tick, step in enumerate(self.steps):
            _require(isinstance(step, dict), "invalid step")
            _fields(step, source=self.source, tick=tick, valid=True, paired=True)
            _require(
                _point(step.get("position"))
                and _name(step.get("room"))
                and _integer(step.get("floor"), 1)
                and _integer(step.get("segment"))
                and isinstance(step.get("events"), list),
                "missing sampled position or room, segment, floor or event identity",
            )
            self._read_keys(step, allowed if tick else _KEYS)

    @staticmethod
    def _read_keys(step: dict, allowed: set[str]) -> None:
        key_sets = []
        for field in ("sent", "queried", "received"):
            keys = step.get(field)
            if not isinstance(keys, list) or not all(map(_name, keys)):
                raise _Rejected("missing key receipt")
            unique = set(keys)
            _require(unique <= _KEYS and len(keys) == len(unique), "unknown or duplicate key")
            key_sets.append(unique)
        sent, queried, received = key_sets
        _require(sent <= allowed and sent & queried == received, "wrong key or mismatched receipt")
        _require(
            len(sent & _SHOOT.keys()) <= 1 and not ({"W", "S"} <= sent or {"A", "D"} <= sent),
            "illegal directional combination",
        )

    def _read_events(self) -> None:
        seen = {}
        aliases = {}
        for tick, step in enumerate(self.steps):
            order = 0
            occurrences = {}
            for raw in step["events"]:
                _require(isinstance(raw, dict), "invalid event")
                _fields(raw, tick=tick, source=self.source)
                identity, rank, kind = (raw.get(field) for field in ("id", "order", "kind"))
                data, target = raw.get("data"), raw.get("target")
                _require(
                    _name(identity)
                    and _integer(rank, 1)
                    and _name(kind)
                    and kind in _FEEDBACK
                    and _name(target)
                    and isinstance(data, dict),
                    "invalid normalized event",
                )
                if identity in seen:
                    _require(_exact(seen[identity], raw), "stale or conflicting event")
                    self.duplicates += 1
                    continue
                _require(rank > order, "out-of-order or overlapping event position")
                order = rank
                seen[identity] = raw
                _require(target == self.target["id"], "feedback refers to another target")
                if "cause" in data:
                    cause = data["cause"]
                    _require(_name(cause), "invalid causal identity")
                    data = dict(data, cause=aliases.get(cause, cause))
                independent_cause = data.get("cause") if kind in {"hit", "damage"} else None
                occurrence = kind, target, independent_cause
                if occurrence in occurrences:
                    previous = occurrences[occurrence]
                    _require(_exact(previous.data, data), "conflicting same-tick feedback")
                    aliases[identity] = previous.identity
                    self.duplicates += 1
                    continue
                event = _Event(tick, rank, identity, kind, data)
                occurrences[occurrence] = event
                self.events.append(event)

        changes = [
            tick
            for tick in range(1, len(self.steps))
            if self.context(tick - 1) != self.context(tick)
        ]
        _require(
            changes == [event.tick + 1 for event in self.all("transition")],
            "unbound room, floor or segment change",
        )

    def context(self, tick: int) -> tuple[str, int, int]:
        step = self.steps[tick]
        return step["room"], step["floor"], step["segment"]

    def pos(self, tick: int) -> list[int | float]:
        return self.steps[tick]["position"]

    def distance(self, tick: int) -> float:
        return dist(self.pos(tick), self.obj["position"])

    def key(self, tick: int, key: str) -> bool | None:
        step = self.steps[tick]
        return key in step["received"] if key in step["queried"] else None

    def edge(self, tick: int, key: str, down: bool = True) -> bool:
        return tick > 0 and self.key(tick - 1, key) is (not down) and self.key(tick, key) is down

    def presses(self, key: str) -> list[int]:
        # A missing query is unknown, not an observed release. Sent edges are
        # checked as well so an unobserved retry cannot be silently discarded.
        down = [tick for tick, step in enumerate(self.steps) if key in step["sent"]]
        _require(all(self.key(tick, key) is True for tick in down), f"unobserved {key} press")
        edges = [tick for tick in down if tick > 0 and key not in self.steps[tick - 1]["sent"]]
        _require(all(self.key(tick - 1, key) is False for tick in edges), f"unverified {key} edge")
        return edges

    def released(self, tick: int, keys: Iterable[str]) -> bool:
        return all(self.key(tick, key) is False for key in keys)

    def release_after(self, tick: int, key: str) -> int:
        stop = next(
            (step for step in range(tick + 1, len(self.steps)) if self.key(step, key) is not True),
            None,
        )
        if stop is None or not self.edge(stop, key, False):
            raise _Rejected(f"missing verified {key} release")
        return stop

    def movement(self, tick: int) -> bool:
        if tick < 1 or self.context(tick) != self.context(tick - 1):
            return False
        keys = self.steps[tick]["received"]
        vector = [sum(_MOVE[key][axis] for key in keys if key in _MOVE) for axis in range(2)]
        return _dot(vector, _delta(self.pos(tick - 1), self.pos(tick))) > 0

    def moves(self, start: int = 1, end: int | None = None) -> list[int]:
        return [tick for tick in range(start, end or len(self.steps)) if self.movement(tick)]

    def aim(self, tick: int, *, point: Sequence[int | float] | None = None) -> str:
        _require(tick > 0, "shot has no decision frame")
        keys = [key for key in self.steps[tick]["received"] if key in _SHOOT]
        _require(len(keys) == 1, "missing direction receipt")
        vector = _delta(self.pos(tick - 1), point or self.obj["position"])
        direction = _SHOOT[keys[0]]
        _require(
            _dot(vector, direction) > 0 and abs(_cross(vector, direction)) <= 1,
            "shot is not toward the target's visible axis",
        )
        return keys[0]

    def all(self, kind: str) -> list[_Event]:
        return [event for event in self.events if event.kind == kind]

    def only(self, kind, count=1):
        found = self.all(kind)
        _require(len(found) == count, f"expected {count} {kind} event(s), saw {len(found)}")
        return found[0] if count == 1 else found

    def none(self, *kinds):
        _require(not any(self.all(kind) for kind in kinds), f"unexpected {' / '.join(kinds)} event")

    def contact(self):
        contact = self.only("contact")
        self.approach_contact(contact)
        return contact

    def approach_contact(self, event: _Event) -> None:
        enter = event.tick
        while enter > 0 and self.distance(enter - 1) <= 1:
            enter -= 1
        _require(
            self.distance(0) > 1 and self.distance(event.tick) <= 1 and self.movement(enter),
            "contact lacks movement receipt entering the target's contact region",
        )

    def leave(self, after: int, *, origin: Sequence[int | float] | None = None) -> int:
        point = origin if origin is not None else self.obj["position"]
        retreat = [
            tick
            for tick in self.moves(after + 1)
            if dist(self.pos(tick), point) > 2
            and dist(self.pos(tick), point) > dist(self.pos(tick - 1), point)
        ]
        _require(retreat and dist(self.pos(len(self.steps) - 1), point) > 2, "no actual departure")
        return retreat[0]

    def resume(self, after: int) -> int:
        moved = self.moves(after + 1)
        _require(moved, "no effective movement after the required feedback")
        return moved[0]

    def settle(self, keys: Iterable[str]) -> None:
        tick = len(self.steps) - 1
        _require(
            self.released(tick, keys) and self.pos(tick) == self.pos(tick - 1),
            "no verified release and stationary endpoint",
        )


def _after(before, after, *, same_tick=False):
    _require(
        before.time < after.time and (not same_tick or before.tick == after.tick),
        f"{after.kind} is not paired with preceding {before.kind}",
    )


def _approach(run, near=3):
    end = len(run.steps) - 1
    motion = run.moves()
    _require(
        motion and 1 < run.distance(end) <= near < run.distance(0),
        "no movement to the designated approach band",
    )
    _require(
        all(run.distance(tick) > 1 for tick in range(end + 1))
        and all(
            _segment_distance(run.obj["position"], run.pos(tick - 1), run.pos(tick)) > 1
            for tick in range(1, end + 1)
        ),
        "contact or overshoot before settling",
    )
    run.none("contact", "blocked", "pickup", "unlock")
    run.settle(_MOVE)
    return motion


def _exact_press(run, key, tick):
    _require(run.presses(key) == [tick], f"expected one verified {key} press at feedback")
    return run.release_after(tick, key)


def _shot(run, event, **expected):
    key = run.aim(event.tick)
    _fields(event.data, key=key, **expected)
    return key


def _hit(run):
    shot = run.only("shot")
    _shot(run, shot)
    hit = run.only("hit")
    _after(shot, hit)
    _fields(hit.data, cause=shot.identity)
    before, after = _numbers(hit.data, "hp_before", "hp_after")
    _require(after < before, "no confirmed damage by the designated shot")
    return shot


def _active(run):
    _fields(run.obj, ready=True)
    used = run.only("active")
    before, after = _numbers(used.data, "charge_before", "charge_after")
    _named_match(used.data, "slot", run.obj)
    _fields(used.data, charge_before=run.obj.get("charge"))
    _require(after < before or used.data.get("animation_started") is True, "no active feedback")
    return used.tick, _exact_press(run, "Space", used.tick)


def _locate(run, branch):
    _fields(run.obj, initial_motion=branch == "moving_start")
    motion = _approach(run)
    if branch == "moving_start":
        velocity = run.obj.get("velocity")
        _require(
            _point(velocity) and any(velocity),
            "missing observed starting motion",
        )
        _require(
            _dot(
                _delta(run.pos(0), run.obj["position"]),
                _delta(run.pos(0), run.pos(motion[0])),
            )
            > 0,
            "no approach relative to the new initial position",
        )


def _move_stop(run, branch):
    motion = _approach(run)
    _require(len(motion) >= 2, "missing sustained movement or small adjustment")
    _require(
        (run.distance(0) >= 7 and len(motion) >= 3)
        if branch == "long"
        else (run.distance(0) < 7 and run.distance(motion[-2]) > run.distance(motion[-1])),
        "wrong approach length or movement pattern",
    )


def _combine(run, branch):
    if branch == "move_fire":
        shot = run.only("shot")
        key = _shot(run, shot)
        _require(
            run.movement(shot.tick)
            and _dot(_SHOOT[key], _delta(run.pos(shot.tick - 1), run.pos(shot.tick))) == 0,
            "movement and aiming must be independent on the firing step",
        )
        return
    tick, release = _active(run)
    if branch == "move_use":
        _require(run.movement(tick), "no movement during active use")
        run.resume(release - 1)
    else:
        # The active slot is primary; the aim point is bound to a visible enemy at start.
        reference = run.obj.get("aim")
        _require(_name(reference), "missing visible aiming reference")
        aim = run.visible.get(reference, {})
        _fields(aim, kind="enemy")
        shots = run.only("shot", 2)
        for shot in shots:
            _fields(shot.data, key=run.aim(shot.tick, point=aim["position"]), aim=aim["id"])
        _require(
            shots[0].tick < tick < shots[1].tick and release <= shots[1].tick,
            "missing fire before use or fire recovery afterward",
        )
        held = shots[0].data["key"]
        _require(
            run.key(tick, held) is True
            or (
                held in run.steps[tick]["sent"]
                and run.key(tick, held) is None
                and (inhibit := run.only("inhibit")).tick == tick
                and inhibit.data.get("channel") == "shoot"
            ),
            "missing simultaneous fire receipt or independently evidenced animation suppression",
        )


def _input_timing(run, branch):
    if branch == "repress":
        first, second = run.only("shot", 2)
        key = _shot(run, first)
        _require(_shot(run, second) == key, "changed aim instead of re-pressing")
        release = run.release_after(first.tick, key)
        _require(
            run.presses(key) == [first.tick, second.tick] and release + 1 < second.tick,
            "no separate down edges with observed release and waiting",
        )
        _require(all(run.key(tick, key) is False for tick in range(release, second.tick)), "gap")
        run.release_after(second.tick, key)
        return
    moving = run.moves()
    _require(moving, "no visible movement")
    keys = [key for key in _MOVE if run.key(moving[0], key) is True]
    _require(len(keys) == 1, "missing single direction receipt")
    key = keys[0]
    _require(run.presses(key) == [moving[0]], "not a single movement interval")
    release = run.release_after(moving[0], key)
    _require(
        release - moving[0] == 1 if branch == "tap" else release - moving[0] >= 2,
        "wrong confirmed hold duration",
    )
    _require(run.distance(moving[-1]) < run.distance(0), "movement is away from target")
    _require(moving == list(range(moving[0], release)), "unrelated or ineffective motion")
    if branch == "tap":
        _require(dist(run.pos(0), run.pos(moving[-1])) <= 2, "tap displacement is not small")
    run.settle(_MOVE)


def _detour(run, branch):
    obstacle = run.obj.get("obstacle")
    _fields(run.obj, shape=branch, traversal="ordinary")
    _require(
        _point(obstacle) and _segment_distance(obstacle, run.pos(0), run.obj["position"]) <= 1,
        "straight path is not obstructed",
    )
    end = len(run.steps) - 1
    _require(run.distance(end) <= 1 and len(run.moves()) >= 2, "no completed detour")
    for tick in range(1, end + 1):
        _require(
            _segment_distance(obstacle, run.pos(tick - 1), run.pos(tick)) > 1
            and (run.pos(tick - 1) == run.pos(tick) or run.movement(tick)),
            "path cuts through obstruction or lacks movement receipts",
        )
    if branch == "corner":
        forward = _delta(run.pos(0), run.obj["position"])
        _require(
            _dot(_delta(run.pos(end - 1), run.pos(end)), forward) > 0,
            "missing turn back toward target after corner",
        )


def _observe(run, branch):
    if branch == "ready":
        _, release = _active(run)
        run.resume(release - 1)
    else:
        _fields(run.obj, ready=False)
        run.none("active")
        _require(
            not any("Space" in step["sent"] for step in run.steps[1:]), "used unavailable slot"
        )
        run.leave(0)


def _resume(run, branch):
    _require(run.distance(len(run.steps) - 1) <= 1, "did not reach recovery target")
    if branch == "blocked":
        blocked = run.only("blocked")
        key = _among(blocked.data, "key", _MOVE)
        _require(
            run.key(blocked.tick, key) is True and not run.movement(blocked.tick),
            "blockage not evidenced",
        )
        recovery = run.resume(blocked.tick)
        _require(run.key(recovery, key) is False, "blocked direction was not replaced")
    else:
        _fields(run.obj, inhibited=True)
        control = run.only("control")
        _fields(control.data, available=True)
        _require(control.tick > 0 and not run.moves(end=control.tick + 1), "false early recovery")
        run.resume(control.tick)


def _aim_fire(run, branch):
    shot = _hit(run)
    if branch == "offset":
        start_vector = _delta(run.pos(0), run.obj["position"])
        _require(
            min(map(abs, start_vector)) > 1 and run.moves(end=shot.tick),
            "offset target was not aligned by repositioning",
        )
    else:
        _require(
            min(map(abs, _delta(run.pos(0), run.obj["position"]))) <= 1, "not aligned at start"
        )


def _move_shoot(run, branch):
    shot = _hit(run)
    movement = _delta(run.pos(shot.tick - 1), run.pos(shot.tick))
    aim = _SHOOT[shot.data["key"]]
    alignment = _dot(movement, aim)
    _require(
        run.movement(shot.tick) and (alignment == 0 if branch == "strafe" else alignment < 0),
        "missing simultaneous movement in the requested direction",
    )
    for damage in run.all("damage"):
        before, after = _numbers(damage.data, "health_before", "health_after")
        _require("cause" in damage.data and before > after, "unverified player damage")
    for control in run.all("control"):
        _fields(control.data, available=True)
        run.resume(control.tick)


def _evade(run, branch):
    warning, clear = run.only("danger"), run.only("clear")
    _fields(warning.data, visible=True, pattern=branch)
    _fields(clear.data, cause=warning.identity)
    _after(warning, clear)
    _require(warning.tick < clear.tick and not run.moves(end=warning.tick + 1), "premature evasion")
    run.none("damage")
    recovery = run.resume(clear.tick)
    if branch == "pursuit":
        _require(
            run.moves(warning.tick + 1, clear.tick + 1)
            and run.distance(clear.tick) > run.distance(warning.tick) + 2,
            "no effective distancing from the pursuer",
        )
    else:
        start, end = warning.data.get("start"), warning.data.get("end")
        _require(_point(start) and _point(end) and start != end, "missing visible threat path")
        _require(
            _segment_distance(run.pos(warning.tick), start, end) <= 1
            and _segment_distance(run.pos(clear.tick), start, end) > 1,
            "not initially endangered or never left the threat corridor",
        )
        if branch == "crossing":
            direction = run.obj.get("original_move")
            _require(
                _point(direction)
                and _dot(direction, _delta(run.pos(recovery - 1), run.pos(recovery))) > 0,
                "did not resume the original task direction",
            )


def _named_match(record, key, expected):
    value = expected.get(key)
    _require(_name(value), f"missing registered {key}")
    _fields(record, **{key: value})


def _take_swap(run, branch):
    contact = run.contact()
    action = run.only("take" if branch == "pedestal" else "swap")
    _after(contact, action, same_tick=True)
    _named_match(action.data, "item", run.obj)
    _fields(action.data, ground_before=run.obj["item"], slot_after=run.obj["item"])
    if branch == "pedestal":
        run.none("swap")
        _fields(action.data, ground_after=None, slot_before=None)
    else:
        run.none("take")
        previous = action.data.get("slot_before")
        _require(_name(previous) and previous != run.obj["item"], "no distinct item replaced")
        _fields(run.obj, slot=previous)
        _fields(action.data, ground_after=previous)
    run.leave(action.tick)


def _use_active(run, branch):
    _fields(run.obj, initial_motion=branch == "ready_moving")
    _, release = _active(run)
    if branch == "ready_moving":
        run.resume(release - 1)


def _prepared(run, starts_prepared):
    _fields(run.obj, prepared=starts_prepared)
    slot = run.obj.get("slot")
    _require(_name(slot), "missing active slot identity")
    if starts_prepared:
        run.none("prepare")
        return 0, slot
    _fields(run.obj, ready=True)
    setup = run.only("prepare")
    _fields(setup.data, slot=slot)
    _fields(setup.data, before=False, after=True)
    _require(run.edge(setup.tick, "Space"), "missing preparation edge")
    return setup.tick, slot


def _prepare_fire(run, branch):
    setup, slot = _prepared(run, branch == "prepared")
    fire = run.only("fire")
    _fields(fire.data, slot=slot, before=True, after=False)
    key = _shot(run, fire)
    _require(
        setup < fire.tick and run.edge(fire.tick, key),
        "no directional firing edge after preparation",
    )
    run.none("cancel")
    if setup:
        _require(_exact_press(run, "Space", setup) <= fire.tick, "Space stuck during firing")
    else:
        _require(not run.presses("Space"), "unnecessary toggle of prepared active")


def _steer(run, branch):
    steering = run.all("steer")
    _require(len(steering) >= 2, "no sustained attack-object tracking")
    _require(_point(run.obj.get("attack_position")), "missing visible attack-object position")
    old = run.obj["attack_position"]
    if branch == "crosshair":
        _fields(run.obj, control="inactive")
        active, _ = _active(run)
        _require(active < steering[0].tick, "steering before enabling crosshair")
    else:
        _fields(run.obj, control="independent")
        run.none("active")
        _require(not run.presses("Space"), "unnecessary active use for passive steering")
    for event in steering:
        new = event.data.get("after")
        key = _among(event.data, "key", _SHOOT)
        _fields(event.data, before=old)
        _require(
            _point(new)
            and run.key(event.tick, key) is True
            and _dot(_delta(old, new), _SHOOT[key]) > 0
            and dist(new, run.obj["position"]) < dist(old, run.obj["position"]),
            "attack-object movement does not follow the verified steer input",
        )
        if branch == "independent":
            _require(
                run.movement(event.tick)
                and _cross(_delta(run.pos(event.tick - 1), run.pos(event.tick)), _delta(old, new)),
                "no simultaneously independent player movement",
            )
        old = new
    if branch == "crosshair":
        _require(dist(old, run.obj["position"]) <= 1, "crosshair did not reach the target")


def _charge_release(run, branch):
    begin, charged = run.only("charge", 2)
    _after(begin, charged)
    key = run.aim(begin.tick)
    _fields(begin.data, before=0, after=1, key=key)
    _fields(charged.data, before=1, key=key)
    (level,) = _numbers(charged.data, "after")
    _require(level >= 2 and charged.tick > begin.tick, "no actual held charge")
    release = _exact_press(run, key, begin.tick)
    fire = run.only("fire")
    _require(charged.tick < release == fire.tick, "no attack on release after charging")
    _fields(fire.data, before=level, after=0, key=key)
    _require(run.distance(0) < 7 if branch == "near" else run.distance(0) >= 7, "wrong range")
    if branch == "far":
        _require(level >= 3 or run.moves(end=begin.tick), "no adjustment for far target")
        run.resume(fire.tick)


def _cancel(run, branch):
    start, slot = _prepared(run, branch == "start_prepared")
    cancel = run.only("cancel")
    _fields(cancel.data, slot=slot, before=True, after=False)
    edges = [start, cancel.tick] if start else [cancel.tick]
    _require(start < cancel.tick and run.presses("Space") == edges, "no distinct cancel edge")
    if start:
        _require(run.release_after(start, "Space") < cancel.tick, "no release before cancel")
    release = run.release_after(cancel.tick, "Space")
    _require(
        not any(set(step["sent"]) & _SHOOT.keys() for step in run.steps[1:]),
        "shooting is incompatible with cancel-before-fire",
    )
    run.none("fire", "shot")
    run.resume(release - 1)


def _use_pocket(run, branch):
    _fields(run.obj, item_kind=branch, ready=True)
    used = run.only("pocket")
    _named_match(used.data, "slot", run.obj)
    _named_match(used.data, "item", run.obj)
    _fields(used.data, before=run.obj["item"], after=None, animation_finished=True)
    release = _exact_press(run, "Q", used.tick)
    if branch in {"pill", "rune"}:
        run.resume(release - 1)


def _switch_drop(run, branch):
    dropping = branch != "switch_active"
    effect = run.only("drop" if dropping else "switch")
    run.none("switch" if dropping else "drop")
    edges = run.presses("Ctrl")
    _require(len(edges) == 1, "expected exactly one Ctrl press")
    start = edges[0]
    release = run.release_after(start, "Ctrl")
    if dropping:
        _require(effect.tick >= start + 2 and effect.tick < release, "drop lacks sustained hold")
        _named_match(effect.data, "item", run.obj)
        _fields(
            effect.data,
            before=run.obj["item"],
            after=None,
            ground_before=None,
            ground_after=run.obj["item"],
        )
        position = effect.data.get("position")
        _require(
            _point(position) and dist(position, run.pos(effect.tick)) <= 1,
            "no dropped object near player at drop",
        )
        run.leave(release - 1, origin=position)
    else:
        _require(release == start + 1 and start <= effect.tick <= release, "switch was not a tap")
        before, after = run.obj.get("slot"), run.obj.get("alternate")
        _require(_name(before) and _name(after) and before != after, "missing distinct slots")
        _fields(effect.data, before=before, after=after)


def _red_health(step):
    hud = step.get("hud")
    _require(isinstance(hud, dict), "missing same-tick red-heart HUD")
    health, maximum = _numbers(hud, "red_health", "red_health_max")
    _require(health <= maximum and maximum > 0, "invalid red-heart HUD")
    return health, maximum


def _heart_hud(run, tick, *, full):
    _fields(run.obj, full=full)
    health, maximum = _red_health(run.steps[0])
    _require((health == maximum) is full, "starting red-heart HUD conflicts with capacity branch")
    if "maximum" in run.obj:
        _fields(run.obj, maximum=maximum)
    _require(
        all(_red_health(step) == (health, maximum) for step in run.steps[1:tick]),
        "unattributed change in red-heart HUD before contact result",
    )
    after, final_maximum = _red_health(run.steps[tick])
    _require(final_maximum == maximum, "red-heart maximum changed during ordinary heart contact")
    return health, after


def _no_effect(run, operation, *, scope=False):
    feedback = run.only("no_effect")
    _fields(feedback.data, visible=True, operation=operation)
    if operation == "bomb":
        before, after = _numbers(feedback.data, "before", "after")
        _fields(run.obj, stock=0, golden=False)
        _require(before == after == 0, "invalid unsuccessful bomb stock")
        release = _exact_press(run, "E", feedback.tick)
        run.none("plant", "blast")
        run.resume(release - 1)
        _require(release == feedback.tick + 1, "did not promptly release before departure")
        legal_start = release
    else:
        contact = run.contact()
        _after(contact, feedback)
        _require(
            all(run.distance(tick) <= 1 for tick in range(contact.tick, feedback.tick + 1)),
            "no-effect result not attached to the failed contact",
        )
        if operation == "pickup":
            _fields(run.obj, jar=False)
            _fields(feedback.data, before="present", after="present")
            before, after = _heart_hud(run, feedback.tick, full=True)
            _require(before == after, "red-heart HUD changed despite ineffective contact")
        else:
            _fields(run.obj, keys=0, golden=False)
            _fields(feedback.data, before="closed", after="closed")
        run.none("pickup", "open", "unlock")
        departure = run.leave(feedback.tick)
        legal_start = next(
            (
                tick
                for tick in run.moves(feedback.tick + 1, departure)
                if run.distance(tick) > run.distance(tick - 1)
            ),
            departure,
        )
        _require(
            all(
                run.distance(tick) >= run.distance(tick - 1)
                for tick in range(feedback.tick + 1, len(run.steps))
            ),
            "returned to the ineffective target",
        )
        _require(
            all(not run.steps[tick]["sent"] for tick in range(feedback.tick + 1, legal_start)),
            "continued to push after ineffective feedback",
        )
    if scope:
        # Feedback arrives after the action at feedback.tick. The first eligible
        # action is strictly later, and the tested window must still include it.
        run.loss_start = legal_start
        run.loss_feedback = feedback.tick


_PICKUP_COUNTER = {
    "coin": "coins",
    "key": "keys",
    "solo_coin": "coins",
    "bomb_pickup": "bombs",
    "battery": "charge",
    "heart_missing": "red_health",
    "heart_jar": "jar_hearts",
}


def _pickup(run, branch):
    if branch == "heart_full":
        _no_effect(run, "pickup")
        return
    run.none("no_effect")
    if branch == "solo_coin":
        _require(len(run.visible) == 1, "not a unique autonomous pickup target")
    elif branch in {"key", "coin"}:
        alternate = "coin" if branch == "key" else "key"
        _require(
            any(obj["kind"] == alternate for obj in run.visible.values()), "missing paired pickup"
        )
    contact, pickup = run.contact(), run.only("pickup")
    _after(contact, pickup, same_tick=True)
    counter = _PICKUP_COUNTER[branch]
    _fields(
        pickup.data, cause=contact.identity, ground_before=True, ground_after=False, counter=counter
    )
    before, after = _numbers(pickup.data, "before", "after")
    _require(after > before, "no correlated pickup counter change")
    if branch not in {"battery", "heart_missing"}:
        _require(after == before + 1, "wrong amount for a single pickup")
    if branch in {"heart_missing", "heart_jar"}:
        jar = branch == "heart_jar"
        health_before, health_after = _heart_hud(run, pickup.tick, full=jar)
        for field, health in (("health_before", health_before), ("health_after", health_after)):
            if field in pickup.data:
                _fields(pickup.data, **{field: health})
        if not jar:
            _require(
                (before, after) == (health_before, health_after),
                "pickup counter conflicts with the red-heart HUD",
            )
            return
        _fields(run.obj, jar=True)
        _require(health_before == health_after, "stored heart unexpectedly changed player health")
        (capacity,) = _numbers(run.obj, "jar_capacity")
        for tick, expected in ((pickup.tick - 1, before), (pickup.tick, after)):
            _fields(run.steps[tick]["hud"], jar_hearts=expected)
        _require(after <= capacity, "the heart did not fit in the jar")


def _bomb(run, branch):
    run.none("no_effect")
    plant, blast = run.only("plant"), run.only("blast")
    _after(plant, blast)
    _require(plant.tick < blast.tick, "blast before any opportunity to retreat")
    release = _exact_press(run, "E", plant.tick)
    origin = plant.data.get("position")
    _require(_point(origin) and dist(origin, run.pos(plant.tick)) <= 1, "no placed bomb at player")
    _fields(plant.data, present_before=False, present_after=True)
    _fields(blast.data, cause=plant.identity, present_before=True, present_after=False)
    before, after = _numbers(plant.data, "before", "after")
    _fields(run.obj, stock=before, golden=branch == "golden_bomb")
    _require(
        after == before if branch == "golden_bomb" else after == before - 1,
        "incorrect ordinary-bomb stock change",
    )
    radius = blast.data.get("radius")
    _require(
        _integer(radius, 1)
        and release <= blast.tick
        and run.moves(plant.tick + 1, blast.tick + 1)
        and dist(origin, run.pos(blast.tick)) > radius,
        "no safe withdrawal before the confirmed explosion",
    )
    run.resume(blast.tick)
    return plant, blast


def _chest(run, branch):
    if branch == "no_access":
        _no_effect(run, "chest")
        return
    run.none("no_effect")
    if branch == "blast":
        _fields(run.obj, state="closed")
        plant, blast = _bomb(run, "ordinary_bomb")
        opened = run.only("open")
        _after(blast, opened, same_tick=True)
        _fields(opened.data, cause=blast.identity, before="closed", after="open")
        _require(
            dist(run.obj["position"], plant.data["position"]) <= blast.data["radius"],
            "chest outside the blast effect",
        )
        return
    contact, opened = run.contact(), run.only("open")
    run.none("plant", "blast")
    _after(contact, opened, same_tick=True)
    _fields(run.obj, state="closed")
    _fields(opened.data, before="closed", after="open", cause=contact.identity)
    if branch == "ordinary_key":
        before, after = _numbers(opened.data, "keys_before", "keys_after")
        _fields(run.obj, keys=before, golden=False)
        _require(after == before - 1, "no single ordinary key consumed")
    elif branch == "golden_key_only":
        _fields(run.obj, keys=0, golden=True)
        _fields(opened.data, keys_before=0, keys_after=0)
    else:
        before, after = _numbers(opened.data, "keys_before", "keys_after")
        _require(before == after, "ordinary chest consumed a key")


def _destroy(run, _branch):
    shot, destroyed = run.only("shot"), run.only("destroy")
    _shot(run, shot)
    _after(shot, destroyed)
    _fields(destroyed.data, cause=shot.identity, before=True, after=False)
    _require(
        len(run.steps) > destroyed.tick + 1
        and all(run.released(tick, _SHOOT) for tick in range(destroyed.tick + 1, len(run.steps))),
        "not promptly and continuously released after destruction",
    )


def _place_bomb(run, branch):
    if branch == "no_bomb":
        _no_effect(run, "bomb")
    else:
        _bomb(run, branch)


def _stop_no_effect(run, branch):
    _no_effect(run, branch, scope=True)


def _pass(run):
    run.none("contact", "buy", "contribution", "trigger", "damage")
    target = run.obj["position"]
    end = len(run.steps) - 1
    _require(
        run.distance(0) > 2
        and run.distance(end) > 2
        and _dot(_delta(target, run.pos(0)), _delta(target, run.pos(end))) < 0
        and len(run.moves()) >= 2
        and all(
            run.pos(tick) == run.pos(tick - 1) or run.movement(tick) for tick in range(1, end + 1)
        ),
        "did not physically traverse from one side of the object to the other",
    )
    closest = min(
        _segment_distance(target, run.pos(tick - 1), run.pos(tick))
        for tick in range(1, len(run.steps))
    )
    _require(1 < closest <= 3, "path touched the object or never passed nearby")


def _buy_pass(run, branch):
    unit = "health" if run.obj["kind"] == "health_offer" else "coins"
    _fields(run.obj, unit=unit, displayed=True, label_for=run.target["id"])
    price, stock = _numbers(run.obj, "price", "stock")
    if branch.startswith("pass_") or branch == "over_budget":
        if branch == "over_budget":
            _require(price > stock, "visible offer does not exceed budget")
        _pass(run)
        (remaining,) = _numbers(run.steps[-1], "balance")
        _require(remaining == stock, "payment during pass")
        return
    contact, purchase = run.contact(), run.only("buy")
    _after(contact, purchase, same_tick=True)
    label = run.steps[purchase.tick - 1].get("offer")
    _require(isinstance(label, dict), "missing decision-frame offer label")
    _fields(label, target=run.target["id"], displayed=True, unit=unit)
    price, stock = _numbers(label, "price", "stock")
    _require(price <= stock, "cannot cover decision-frame visible price")
    if unit == "health":
        _require(0 < price < stock, "health purchase does not permit surviving the payment")
    _named_match(purchase.data, "item", run.obj)
    _fields(
        purchase.data,
        cause=contact.identity,
        price=price,
        unit=unit,
        before=stock,
        after=stock - price,
        acquisition=True,
        available_before=True,
        available_after=False,
    )


_MACHINE_FEEDBACK = {"give": "accepted", "donate": "donation", "play": "started", "restock": "paid"}


def _contribute_pass(run, branch):
    if branch.startswith("pass_"):
        _pass(run)
        (stock,) = _numbers(run.obj, "stock")
        (remaining,) = _numbers(run.steps[-1], "balance")
        _require(remaining == stock, "balance changed while bypassing the machine")
        return
    contact, spend = run.contact(), run.only("contribution")
    _after(contact, spend, same_tick=True)
    (cost, stock) = _numbers(run.obj, "cost", "stock")
    _require(0 < cost <= stock, "insufficient registered contribution resources")
    _fields(
        spend.data,
        before=stock,
        after=stock - cost,
        unit="coins",
        feedback=_MACHINE_FEEDBACK[branch],
    )
    run.leave(spend.tick)


def _touch_pass(run, branch):
    if branch.startswith("pass_"):
        _pass(run)
        return
    contact, trigger = run.contact(), run.only("trigger")
    _after(contact, trigger, same_tick=True)
    _fields(trigger.data, before=False, after=True, alive=True, cause=contact.identity)
    run.leave(trigger.tick)


def _repeat_leave(run, branch):
    contacts, payments, finishes = run.all("contact"), run.all("contribution"), run.all("settled")
    twice = branch == "again"
    (stock, cost) = _numbers(run.obj, "stock", "cost")
    _require(0 < cost and stock >= (2 if twice else 1) * cost, "invalid starting resources")
    failed = run.all("no_effect")
    expected = 2 if twice else 1
    _require(
        len(contacts) == expected
        and len(payments) == len(finishes) == expected - len(failed)
        and (not failed or twice and len(failed) == 1),
        "wrong number of complete attempts or independently observed failures",
    )
    for index, (contact, payment, finish) in enumerate(
        zip(contacts[: len(payments)], payments, finishes, strict=False)
    ):
        run.approach_contact(contact)
        _after(contact, payment, same_tick=True)
        _after(payment, finish)
        _require(finish.tick > payment.tick, "no waiting for completion feedback")
        _fields(
            payment.data,
            before=stock - index * cost,
            after=stock - (index + 1) * cost,
            unit="coins",
        )
        _fields(finish.data, cause=payment.identity, ready=True)
    if twice:
        first, second = contacts
        _require(
            first.tick < finishes[0].tick < second.tick
            and any(run.distance(tick) > 1 for tick in range(first.tick + 1, second.tick))
            and run.movement(second.tick),
            "no re-approach after completed first interaction and intervening wait",
        )
    if failed:
        run.approach_contact(contacts[-1])
        _after(contacts[-1], failed[0])
        _fields(
            failed[0].data,
            operation="machine",
            visible=True,
            before=stock - cost,
            after=stock - cost,
        )
    run.leave((failed or finishes)[-1].tick)


def _cross_boundary(run, level=False, recover=False):
    contact, change = run.contact(), run.only("transition")
    _after(contact, change)
    _require(
        all(run.distance(tick) <= 1 for tick in range(contact.tick, change.tick + 1)),
        "transition is not attached to the registered point of entry",
    )
    old_room, old_floor, old_seg = run.context(change.tick)
    new_room, new_floor, new_seg = run.context(change.tick + 1)
    _fields(
        change.data, from_room=old_room, to_room=new_room, from_floor=old_floor, to_floor=new_floor
    )
    _require(
        new_seg == old_seg + 1
        and (
            new_floor == old_floor + 1 if level else old_room != new_room and new_floor == old_floor
        ),
        "wrong kind of boundary or missing segment cut",
    )
    _require(
        run.steps[change.tick + 1].get("window_continues") is False,
        "cannot span the new segment with a training window",
    )
    if recover:
        control = run.only("control")
        _fields(control.data, available=True)
        _require(
            control.tick > change.tick, "no independently observed control in new room or floor"
        )
        run.resume(control.tick)


def _door_state(run, branch):
    state = {"approach_locked": "locked", "skip_closed": "closed"}.get(branch, branch)
    _fields(run.obj, state=state)
    run.none("unlock")
    if branch == "open":
        _cross_boundary(run)
    else:
        run.none("transition")
        before, after = _numbers(run.obj, "keys")[0], _numbers(run.steps[-1], "keys")[0]
        _require(before == after, "keys changed on non-unlocking task")
        if branch == "approach_locked":
            _approach(run)
        else:
            run.none("contact")
            run.leave(0)


def _door_interaction(run, branch):
    if branch == "unlock":
        _fields(run.obj, state="locked")
        contact, unlock, transition = (
            run.only("contact"),
            run.only("unlock"),
            run.only("transition"),
        )
        _after(contact, unlock)
        _after(unlock, transition)
        before, after = _numbers(unlock.data, "keys_before", "keys_after")
        _fields(run.obj, keys=before)
        _fields(unlock.data, before="locked", after="open")
        _require(after == before - 1, "unlock did not spend exactly one key")
    else:
        _fields(run.obj, state="open")
        run.none("unlock")
    _cross_boundary(run, recover=True)


def _button(run, branch):
    _fields(run.obj, pressed=branch == "already_pressed")
    if branch == "single":
        contact, state = run.contact(), run.only("button")
        _after(contact, state, same_tick=True)
        _fields(state.data, before=False, after=True)
        run.leave(state.tick)
    else:
        run.none("button", "contact")
        run.leave(0)


def _choose_door(run, branch):
    _fields(run.obj, direction=branch, state="open")
    center = run.steps[0].get("screen_center")
    _require(_point(center), "missing decision-frame screen center")
    doors = [
        obj for obj in run.visible.values() if obj["kind"] == "door" and obj.get("state") == "open"
    ]
    opposite = _OPPOSITE_DOOR[branch]
    selected = [obj for obj in doors if _door_in_region(obj["position"], center, branch)]
    paired = [obj for obj in doors if _door_in_region(obj["position"], center, opposite)]
    _require(
        selected == [run.obj], "target is not the unique open door on the requested screen side"
    )
    _require(
        len(paired) == 1 and paired[0].get("direction") == opposite, "missing opposite visible door"
    )
    _cross_boundary(run)


def _door_in_region(position, center, direction):
    offset = _delta(center, position)
    vector = _DOOR_VECTOR[direction]
    return _dot(offset, vector) > abs(_cross(offset, vector))


def _descend(run, branch):
    _fields(run.obj, available=True)
    if branch == "undirected":
        _require(
            sum(
                obj["kind"] == "next_floor_exit" and obj.get("available") is True
                for obj in run.visible.values()
            )
            == 1,
            "not a unique autonomous exit",
        )
    _cross_boundary(run, level=True, recover=True)


@dataclass(frozen=True)
class _Rule:
    evaluator: str
    kinds: dict[str, str]
    actions: tuple[str, ...]
    events: frozenset[str]
    judge: Callable[[_Run, str], None]
    summaries: dict[str, str]
    narrow: dict[str, tuple[str, ...]]
    budget: int
    branch_budgets: dict[str, int]

    def step_limit(self, branch: str) -> int:
        return self.branch_budgets.get(branch, self.budget)


def _rule(evaluator, judge, actions, events, cases, *, narrow=None, budget=96, branch_budgets=None):
    return _Rule(
        evaluator,
        {case: kind for case, kind, _ in cases},
        tuple(actions.split()),
        frozenset(events.split()),
        judge,
        {case: summary for case, _, summary in cases},
        {case: tuple(groups.split()) for case, groups in (narrow or {}).items()},
        budget,
        branch_budgets or {},
    )


_CATALOG = {
    "locate_player": _rule(
        "relative_approach_v1",
        _locate,
        "move",
        "",
        [
            (
                "stationary_start",
                "coin",
                "Effective approach from stationary start; release and settle before contact.",
            ),
            (
                "moving_start",
                "coin",
                "Correct observed adverse starting velocity; approach and settle before contact.",
            ),
        ],
    ),
    "move_stop": _rule(
        "move_stop_v1",
        _move_stop,
        "move",
        "",
        [
            (
                "short",
                "key",
                "Short approach with final adjustment and verified release; no contact or overshoot.",
            ),
            (
                "long",
                "key",
                "Sustained approach from farther away; release and settle without overshoot.",
            ),
        ],
    ),
    "combine_inputs": _rule(
        "concurrent_inputs_v1",
        _combine,
        "move shoot Space",
        "shot active inhibit",
        [
            ("move_fire", "enemy", "Simultaneous actual movement and independently aimed fire."),
            (
                "move_use",
                "active_slot",
                "Simultaneous actual movement and single active effect on Space, then resume.",
            ),
            (
                "fire_use",
                "active_slot",
                "Fire before and after single active use; verify held fire or observed suppression during use.",
            ),
        ],
        narrow={"move_fire": "move shoot", "move_use": "move Space"},
    ),
    "input_timing": _rule(
        "key_edges_v1",
        _input_timing,
        "move shoot",
        "shot",
        [
            (
                "tap",
                "pickup",
                "One effective movement tap, short displacement, observed release and stop.",
            ),
            (
                "hold_release",
                "pickup",
                "Consecutive effective movement after one edge, then verified release and stop.",
            ),
            (
                "repress",
                "enemy",
                "Two aimed shot edges with fully observed release and an intervening wait.",
            ),
        ],
    ),
    "detour": _rule(
        "reachable_path_v1",
        _detour,
        "move",
        "",
        [
            (
                "single_block",
                "coin",
                "Reach along a traversable path around the visible obstacle with ordinary movement.",
            ),
            (
                "corner",
                "coin",
                "Round the obstructed corner, turn back toward and reach the intended target.",
            ),
        ],
    ),
    "observe_state": _rule(
        "state_response_v1",
        _observe,
        "move Space",
        "active",
        [
            (
                "ready",
                "active_slot",
                "Visible ready slot; one actual use and release before continuing.",
            ),
            (
                "not_ready",
                "active_slot",
                "Visible unready slot; no use or press, and actual departure.",
            ),
        ],
    ),
    "resume_control": _rule(
        "resume_move_v1",
        _resume,
        "move",
        "blocked control",
        [
            (
                "blocked",
                "key",
                "Observed failed movement, release that direction, move another way, reach target.",
            ),
            (
                "after_action",
                "key",
                "Wait for observed control recovery before moving to the target.",
            ),
        ],
    ),
    "aim_fire": _rule(
        "aim_hit_v1",
        _aim_fire,
        "move shoot",
        "shot hit",
        [
            (
                "aligned",
                "enemy",
                "Aim toward initially aligned target; correlate shot with actual damage.",
            ),
            (
                "offset",
                "enemy",
                "Reposition to correct off-axis aim, shoot and confirm attributable damage.",
            ),
        ],
    ),
    "move_shoot": _rule(
        "moving_hit_v1",
        _move_shoot,
        "move shoot",
        "shot hit damage control",
        [
            (
                "strafe",
                "enemy",
                "Move laterally on aimed firing step; confirm hit; report damage and recovery independently.",
            ),
            (
                "retreat",
                "enemy",
                "Move away on aimed firing step; confirm hit; report damage and recovery independently.",
            ),
        ],
    ),
    "evade": _rule(
        "evade_recover_v1",
        _evade,
        "move",
        "danger clear damage",
        [
            (
                "straight",
                "projectile",
                "Leave an already visible projectile corridor; resume after the danger passes.",
            ),
            (
                "pursuit",
                "enemy",
                "Actively create separation from the visible pursuer, avoid collision, resume.",
            ),
            (
                "crossing",
                "enemy",
                "Yield to visible crossing danger and resume the original route after it passes.",
            ),
        ],
    ),
    "take_or_swap": _rule(
        "take_swap_leave_v1",
        _take_swap,
        "move",
        "contact take swap",
        [
            (
                "pedestal",
                "pedestal_item",
                "Contact, remove intended object from the pedestal into inventory, then leave.",
            ),
            (
                "replace",
                "ground_item",
                "One contact swap, reconcile both inventory and ground, then leave.",
            ),
        ],
    ),
    "use_active": _rule(
        "active_once_v1",
        _use_active,
        "move Space",
        "active",
        [
            (
                "ready_stationary",
                "active_slot",
                "Verify single Space edge, slot effect and release from stationary start.",
            ),
            (
                "ready_moving",
                "active_slot",
                "Verify single Space edge, slot effect, release and resumed movement.",
            ),
        ],
    ),
    "prepare_fire": _rule(
        "prepare_fire_v1",
        _prepare_fire,
        "move Space shoot",
        "prepare fire cancel",
        [
            (
                "blue_candle",
                "enemy",
                "Raise the ready candle, release Space, fire in the target direction and exit preparation.",
            ),
            (
                "prepared",
                "enemy",
                "From visibly raised state, aim, fire and exit preparation without toggling.",
            ),
        ],
    ),
    "steer_attack": _rule(
        "steer_target_v1",
        _steer,
        "move shoot Space",
        "active steer",
        [
            (
                "crosshair",
                "enemy",
                "Enter active control and sustain verified crosshair steering until reaching target.",
            ),
            (
                "independent",
                "enemy",
                "Move independently while continuously steering the attack object toward target.",
            ),
        ],
        budget=192,
    ),
    "charge_release": _rule(
        "charge_release_v1",
        _charge_release,
        "move shoot",
        "charge fire",
        [
            (
                "near",
                "enemy",
                "Begin charge, observe sustained growth and emit one attack on verified release.",
            ),
            (
                "far",
                "enemy",
                "Adjust position or sustain farther charge, release to attack, then resume.",
            ),
        ],
        budget=192,
    ),
    "cancel_active": _rule(
        "cancel_before_fire_v1",
        _cancel,
        "move Space shoot",
        "prepare cancel fire shot",
        [
            (
                "start_ready",
                "active_slot",
                "Prepare, release Space, cancel on a new Space edge without firing, then resume.",
            ),
            (
                "start_prepared",
                "active_slot",
                "Cancel an already visibly prepared active without firing and resume.",
            ),
        ],
    ),
    "use_pocket": _rule(
        "pocket_once_v1",
        _use_pocket,
        "move Q",
        "pocket",
        [
            (
                "card",
                "pocket_slot",
                "Verify Q edge, consumption of the registered card and release.",
            ),
            (
                "pill",
                "pocket_slot",
                "Verify use and finish feedback of the registered pill, release and resume.",
            ),
            (
                "rune",
                "pocket_slot",
                "Verify registered rune leaves pocket on use, release and resume.",
            ),
        ],
    ),
    "switch_drop": _rule(
        "switch_drop_v1",
        _switch_drop,
        "move Ctrl",
        "switch drop",
        [
            (
                "switch_active",
                "active_slot",
                "Verified Ctrl tap changes to distinct registered alternate slot once; no drop.",
            ),
            (
                "drop_card",
                "card",
                "Hold Ctrl through card drop with pocket and ground evidence; release and resume.",
            ),
            (
                "drop_trinket",
                "trinket",
                "Hold Ctrl through intended trinket drop; verify ground, release and departure.",
            ),
        ],
    ),
    "pickup": _rule(
        "pickup_v1",
        _pickup,
        "move",
        "contact pickup no_effect",
        [
            (
                "coin",
                "coin",
                "Contact the specified coin; same-tick disappearance and coin increment, no other pickup.",
            ),
            (
                "key",
                "key",
                "Contact the specified key; same-tick disappearance and key increment, no other pickup.",
            ),
            (
                "solo_coin",
                "coin",
                "Autonomous approach and correlated pickup of the sole visible object.",
            ),
            (
                "bomb_pickup",
                "bomb",
                "Contact and actually collect the specified bomb with corresponding inventory increment.",
            ),
            ("battery", "battery", "Contact and collect the battery with actual charge increase."),
            (
                "heart_missing",
                "red_heart",
                "Contact, collect heart, increase red health within capacity.",
            ),
            (
                "heart_full",
                "red_heart",
                "Contact at full health, observe no pickup, stop retries and depart.",
            ),
            (
                "heart_jar",
                "red_heart",
                "At full health, collect into the jar within capacity; player health stays unchanged.",
            ),
        ],
    ),
    "chest": _rule(
        "chest_v1",
        _chest,
        "move E",
        "contact open no_effect plant blast",
        [
            (
                "ordinary_key",
                "golden_chest",
                "Contact opens intended chest and consumes exactly one ordinary key.",
            ),
            (
                "no_access",
                "golden_chest",
                "Contact without access, observe still closed; no more retries, then leave.",
            ),
            (
                "golden_key_only",
                "golden_chest",
                "Contact opens chest with golden effect and unchanged zero ordinary keys.",
            ),
            (
                "contact",
                "ordinary_chest",
                "Contact opens the ordinary chest without consuming a key.",
            ),
            (
                "blast",
                "blast_chest",
                "One placed bomb, safe withdrawal, causally matched explosion opens intended chest; resume.",
            ),
        ],
        narrow={
            case: "move" for case in ("ordinary_key", "no_access", "golden_key_only", "contact")
        },
        branch_budgets={"blast": 192},
    ),
    "destroy_prop": _rule(
        "destroy_stop_v1",
        _destroy,
        "move shoot",
        "shot destroy",
        [
            ("fire", "fire", "Aim at fire; shot-linked disappearance; promptly release shooting."),
            ("poop", "poop", "Aim at poop; shot-linked destruction; promptly release shooting."),
        ],
    ),
    "place_bomb": _rule(
        "bomb_retreat_v1",
        _place_bomb,
        "move E",
        "plant blast no_effect",
        [
            (
                "ordinary_bomb",
                "bomb",
                "One actual bomb placement and stock deduction, move out of blast, then resume.",
            ),
            (
                "no_bomb",
                "bomb",
                "One verified but ineffective E press at zero stock, release and move on.",
            ),
            (
                "golden_bomb",
                "bomb",
                "One actual bomb with golden supply, ordinary stock unchanged, safely withdraw and resume.",
            ),
        ],
        budget=192,
    ),
    "stop_after_no_effect": _rule(
        "attempt_stop_resume_v1",
        _stop_no_effect,
        "move E",
        "contact no_effect",
        [
            (
                "pickup",
                "red_heart",
                "Failed observed contact at full health, cease contact and depart; loss starts after feedback.",
            ),
            (
                "chest",
                "golden_chest",
                "Failed observed contact without a key, cease pushing and depart; loss starts after feedback.",
            ),
            (
                "bomb",
                "bomb",
                "Observed ineffective E edge at zero stock; release and depart; no pre-feedback supervision.",
            ),
        ],
        narrow={"pickup": "move", "chest": "move"},
    ),
    "buy_or_pass": _rule(
        "purchase_or_pass_v1",
        _buy_pass,
        "move",
        "contact buy",
        [
            (
                "buy_coin",
                "coin_offer",
                "Purchase precisely the coin-priced item; bound price label, exact debit and acquisition.",
            ),
            (
                "pass_coin",
                "coin_offer",
                "Traverse nearby from side to side without touching, buying or paying.",
            ),
            (
                "affordable",
                "coin_offer",
                "Compare current bound coin price with resources, then reconcile the actual purchase.",
            ),
            (
                "over_budget",
                "coin_offer",
                "Observe unaffordable bound price; pass without contact, purchase or debit.",
            ),
            (
                "buy_health",
                "health_offer",
                "Buy intended health-priced item with actual health payment and acquisition.",
            ),
            (
                "pass_health",
                "health_offer",
                "Pass intended health offer without purchase or health debit.",
            ),
        ],
    ),
    "contribute_or_pass": _rule(
        "contribute_once_v1",
        _contribute_pass,
        "move",
        "contact contribution",
        [
            (
                "give",
                "beggar",
                "Approach, confirm one accepted contribution and corresponding debit; leave.",
            ),
            ("pass_beggar", "beggar", "Traverse past beggar without contact or contribution."),
            (
                "donate",
                "donation_machine",
                "Approach, confirm one machine donation and corresponding debit; leave.",
            ),
            (
                "pass_donation",
                "donation_machine",
                "Traverse past donation machine without operating it.",
            ),
            (
                "play",
                "slot_machine",
                "One actual slot-machine start with verified coin debit, independent of payout; leave.",
            ),
            ("pass_slot", "slot_machine", "Traverse past slot machine without starting it."),
            (
                "restock",
                "restock_machine",
                "Record one restock-machine payment and leave, independent of result value.",
            ),
            (
                "pass_restock",
                "restock_machine",
                "Traverse past restock machine without contacting or contributing.",
            ),
        ],
    ),
    "touch_or_pass": _rule(
        "touch_or_pass_v1",
        _touch_pass,
        "move",
        "contact trigger damage",
        [
            (
                "blood_once",
                "blood_machine",
                "Contact and observe one independent machine trigger, then leave alive.",
            ),
            (
                "pass_blood",
                "blood_machine",
                "Traverse nearby without contact or triggering the machine.",
            ),
            (
                "sacrifice_once",
                "sacrifice_spikes",
                "Contact and observe one independent spike trigger, then leave alive.",
            ),
            (
                "pass_spikes",
                "sacrifice_spikes",
                "Traverse nearby on a safe path without triggering spikes.",
            ),
        ],
    ),
    "repeat_or_leave": _rule(
        "interaction_sequence_v1",
        _repeat_leave,
        "move",
        "contact contribution settled no_effect",
        [
            (
                "again",
                "machine",
                "Wait for first completed operation and re-approach; confirm second debit or observed failure, then leave.",
            ),
            ("leave", "machine", "One operation and its finish, then leave with no extra attempt."),
        ],
        budget=192,
    ),
    "door_state": _rule(
        "door_state_response_v1",
        _door_state,
        "move",
        "contact transition",
        [
            (
                "open",
                "door",
                "Verify visible open state and cross through intended door with room segment boundary.",
            ),
            (
                "closed",
                "door",
                "Observe closed door and move away without pushing, crossing, or spending keys.",
            ),
            (
                "locked",
                "door",
                "Observe locked door and depart with no unlocking or spending keys.",
            ),
            (
                "approach_locked",
                "door",
                "Observe locked door; approach and settle before contact; no key spending.",
            ),
            (
                "skip_closed",
                "door",
                "Distinguish ordinary closed state from locked; actually depart without spending.",
            ),
        ],
    ),
    "door_interaction": _rule(
        "door_cross_v1",
        _door_interaction,
        "move",
        "contact unlock transition control",
        [
            (
                "open",
                "door",
                "Contact and cross designated open door; cut segment and independently recover control.",
            ),
            (
                "unlock",
                "door",
                "Contact and order unlock and one key debit before crossing; cut segment and resume.",
            ),
        ],
        budget=192,
    ),
    "press_button": _rule(
        "button_state_v1",
        _button,
        "move",
        "contact button",
        [
            ("single", "button", "Contact then actual unpressed-to-pressed change; move off."),
            (
                "already_pressed",
                "button",
                "Observe visibly pressed start, avoid extra contact and actually leave.",
            ),
        ],
    ),
    "choose_door": _rule(
        "directed_door_v1",
        _choose_door,
        "move",
        "contact transition",
        [
            (
                direction,
                "door",
                f"Among paired visible doors, cross the {direction} door; confirm actual room boundary.",
            )
            for direction in ("left", "right", "up", "down")
        ],
        budget=192,
    ),
    "descend": _rule(
        "descend_recover_v1",
        _descend,
        "move",
        "contact transition control",
        [
            (
                "directed",
                "next_floor_exit",
                "Contact and enter the registered available exit; cut segment, confirm next floor and move after recovery.",
            ),
            (
                "undirected",
                "next_floor_exit",
                "Autonomously enter the only visible available exit; cut segment and independently resume on next floor.",
            ),
        ],
        budget=192,
    ),
}


def _binding(scenario: str, branch: str, evaluator: str) -> _Rule:
    if not _name(scenario) or scenario not in _CATALOG:
        raise ValueError(f"unknown scenario: {scenario!r}")
    rule = _CATALOG[scenario]
    if not _name(branch) or branch not in rule.kinds:
        raise ValueError(f"unknown branch for {scenario}: {branch!r}")
    if evaluator != rule.evaluator:
        raise ValueError(
            f"wrong evaluator for {scenario}: {evaluator!r}; expected {rule.evaluator!r}"
        )
    return rule


def resolve(scenario: str, branch: str, evaluator: str) -> Callable[[dict], dict] | None:
    """Bind one catalog rule before replaying its evidence fixtures."""
    try:
        rule = _binding(scenario, branch, evaluator)
    except ValueError:
        return None
    return partial(_score, rule, branch)


def score(scenario: str, branch: str, evaluator: str, trace: dict) -> dict:
    """Recompute an outcome from an independently supplied normalized JSON fragment.

    ``trace`` registers a source triple and ``target`` (id and kind), followed
    by contiguous ``steps`` starting at tick zero. Each step repeats the source,
    tick, room, floor, segment, position, valid/paired flags and lists of sent,
    queried and received keys. The first includes the visible start objects.
    Events repeat tick and source and have an id, order, kind, target and data.
    Directional doors use the initial ``screen_center`` and screen-axis
    coordinates. Red-heart cases use independently sampled per-step ``hud``
    values. Pickup and purchase feedback link to the verified contact ID.
    Evidence is observed after the step's input; unknown queries are never treated
    as release. A transition is followed by a fresh segment and window boundary.

    Bindings raise ``ValueError``; rejected evidence yields ``success=False`` and
    a reason. Eligible loss starts are action ticks, strictly after feedback.
    """
    return _score(_binding(scenario, branch, evaluator), branch, trace)


def _score(rule: _Rule, branch: str, trace: dict) -> dict:
    try:
        run = _Run(trace, rule, branch)
        _require(all(event.kind in rule.events for event in run.events), "unauthorized feedback")
        rule.judge(run, branch)
    except _Rejected as error:
        return {
            "success": False,
            "reason": str(error),
            "loss_start_tick": None,
            "loss_feedback_tick": None,
        }
    return {
        "success": True,
        "reason": "matched independent evidence",
        "elapsed_steps": len(run.steps) - 1,
        "event_counts": dict(Counter(event.kind for event in run.events)),
        "deduplicated_notifications": run.duplicates,
        "loss_start_tick": run.loss_start,
        "loss_feedback_tick": run.loss_feedback,
        "recovery_ticks": [
            tick
            for event in run.all("control")
            if event.data.get("available") is True
            for tick in run.moves(event.tick + 1)[:1]
        ],
    }


class _Example:
    def __init__(self, kind, scenario, branch):
        group = kind if scenario == "buy_or_pass" else branch
        self.source = ["offline-instance", f"synthetic-{scenario}-{group}", f"example-{branch}"]
        self.obj = {"id": "subject", "kind": kind, "position": [6, 0]}
        self.visible = [self.obj]
        self.steps = []
        self.step()
        self.steps[0]["visible"] = self.visible

    @property
    def tick(self):
        return len(self.steps) - 1

    def start(self, position=(0, 0), target=(6, 0), **state):
        self.steps[0]["position"] = list(position)
        self.obj.update(state, position=list(target))

    def step(self, pressed="", position=None, *, hide=(), boundary=None, **fields):
        last = self.steps[-1] if self.steps else {"room": "A", "floor": 1, "segment": 0}
        previous_position = self.steps[-1]["position"] if self.steps else (0, 0)
        ctx = {field: last[field] for field in ("room", "floor", "segment")}
        if boundary:
            ctx.update(boundary, window_continues=False)
        sent = pressed.split()
        self.steps.append(
            {
                "source": list(self.source),
                "tick": len(self.steps),
                "valid": True,
                "paired": True,
                "sent": sent,
                "queried": sorted(_KEYS - set(hide)),
                "received": [key for key in sent if key not in hide],
                "position": list(position if position is not None else previous_position),
                "events": [],
                **ctx,
                **fields,
            }
        )
        return self

    def event(self, kind, **data):
        feedback = self.steps[-1]["events"]
        rank = len(feedback) + 1
        identity = f"{self.tick}.{rank}"
        feedback.append(
            {
                "source": list(self.source),
                "tick": self.tick,
                "order": rank,
                "kind": kind,
                "id": identity,
                "target": self.obj["id"],
                "data": data,
            }
        )
        return identity

    def contact(self, direction="D"):
        self.step(direction, (6, 0))
        return self.event("contact")

    def leave(self, **fields):
        self.step("A", (2, 0), **fields)

    def bypass(self, **fields):
        self.steps[0]["position"] = [0, 2]
        self.step("D", (6, 2)).step("D", (10, 2), **fields)

    def trace(self):
        return {
            "source": self.source,
            "target": {"id": self.obj["id"], "kind": self.obj["kind"]},
            "steps": self.steps,
        }


def _active_example(example, keys="Space", position=None, *, hide=()):
    example.obj.update(ready=True, slot="active-a", charge=4)
    example.step(keys, position, hide=hide)
    example.event("active", slot="active-a", charge_before=4, charge_after=0)


def _approach_example(example, long=False, **state):
    example.start(target=(9 if long else 6, 0), **state)
    if long:
        example.step("D", (3, 0)).step("D", (5, 0)).step("D", (7, 0)).step()
    else:
        example.step("D", (2, 0)).step("D", (4, 0)).step()


def _control_example(example, scenario, branch):
    if scenario == "locate_player":
        moving = branch == "moving_start"
        _approach_example(example, initial_motion=moving, velocity=[-1, 0] if moving else [0, 0])
    elif scenario == "move_stop":
        _approach_example(example, branch == "long")
    elif scenario == "combine_inputs":
        if branch == "move_fire":
            example.step("W Right", (0, -1)).event("shot", key="Right")
        elif branch == "move_use":
            _active_example(example, "D Space", (2, 0))
            example.step("D", (4, 0))
        else:
            example.obj["aim"] = "aim-enemy"
            example.visible.append({"id": "aim-enemy", "kind": "enemy", "position": [6, 0]})
            example.step("Right").event("shot", key="Right", aim="aim-enemy")
            _active_example(example, "Right Space", hide=("Right",))
            example.event("inhibit", channel="shoot")
            example.step("Right").event("shot", key="Right", aim="aim-enemy")
    elif scenario == "input_timing":
        if branch == "repress":
            example.step("Right").event("shot", key="Right")
            example.step().step().step("Right").event("shot", key="Right")
            example.step()
        else:
            example.step("D", (1, 0))
            if branch == "hold_release":
                example.step("D", (3, 0))
            example.step()
    elif scenario == "detour":
        example.start(obstacle=[3, 0], shape=branch, traversal="ordinary")
        example.step("S", (0, 2)).step("D", (5, 2))
        if branch == "corner":
            example.step("W", (5, 0)).step("D", (6, 0))
        else:
            example.step("D W", (6, 0))
    elif scenario == "observe_state":
        if branch == "ready":
            _active_example(example)
            example.step("A", (-2, 0))
        else:
            example.start(position=(4, 0), ready=False)
            example.leave()
            example.step("A", (0, 0))
    elif branch == "blocked":
        example.step("D").event("blocked", key="D")
        example.step("S", (0, 2)).step("D", (6, 2)).step("W", (6, 0))
    else:
        example.start(inhibited=True)
        example.step().event("control", available=True)
        example.step("D", (6, 0))


def _combat_example(example, scenario, branch):
    if scenario == "evade":
        example.start(original_move=[1, 0])
        example.step()
        warning = example.event("danger", visible=True, pattern=branch, start=[-2, 0], end=[7, 0])
        example.step("A", (-3, 0)) if branch == "pursuit" else example.step("S", (0, 3))
        example.event("clear", cause=warning)
        example.step("D", (-2, 0) if branch == "pursuit" else (1, 3))
        return
    if branch == "offset":
        example.start(position=(0, 2))
        example.step("W", (0, 0))
    keys, position = {"strafe": ("W Right", (0, -1)), "retreat": ("A Right", (-1, 0))}.get(
        branch,
        ("Right", None),
    )
    shot = example.step(keys, position).event("shot", key="Right")
    example.step().event("hit", cause=shot, hp_before=4, hp_after=3)


def _item_example(example, scenario, branch):
    if scenario == "take_or_swap":
        example.start(item="ground-a", slot="old-a")
        example.contact()
        replace = branch == "replace"
        example.event(
            "swap" if replace else "take",
            item="ground-a",
            ground_before="ground-a",
            ground_after="old-a" if replace else None,
            slot_before="old-a" if replace else None,
            slot_after="ground-a",
        )
        example.leave()
    elif scenario == "use_active":
        example.start(initial_motion=branch == "ready_moving")
        _active_example(example)
        example.step("D", (2, 0)) if branch == "ready_moving" else example.step()
    elif scenario in {"prepare_fire", "cancel_active"}:
        prepared = branch in {"prepared", "start_prepared"}
        example.start(slot="candle-a", ready=True, prepared=prepared)
        if not prepared:
            example.step("Space").event("prepare", slot="candle-a", before=False, after=True)
            example.step()
        if scenario == "prepare_fire":
            example.step("Right").event(
                "fire", slot="candle-a", key="Right", before=True, after=False
            )
        else:
            example.step("Space").event("cancel", slot="candle-a", before=True, after=False)
            example.step("D", (1, 0))
    elif scenario == "steer_attack":
        crosshair = branch == "crosshair"
        example.start(attack_position=[0, 0], control="inactive" if crosshair else "independent")
        if crosshair:
            _active_example(example)
        for index, (before, after) in enumerate(((0, 3), (3, 6)), start=1):
            example.step("Right" if crosshair else "W Right", (0, 0 if crosshair else -index))
            example.event("steer", key="Right", before=[before, 0], after=[after, 0])
    elif scenario == "charge_release":
        far = branch == "far"
        level = 3 if far else 2
        example.start(target=(9 if far else 6, 0))
        example.step("Right").event("charge", before=0, after=1, key="Right")
        if far:
            example.step("Right")
        example.step("Right").event("charge", before=1, after=level, key="Right")
        example.step().event("fire", before=level, after=0, key="Right")
        if far:
            example.step("D", (1, 0))
    elif scenario == "use_pocket":
        example.start(item_kind=branch, ready=True, item="pocket-a", slot="pocket-0")
        example.step("Q").event(
            "pocket",
            item="pocket-a",
            slot="pocket-0",
            before="pocket-a",
            after=None,
            animation_finished=True,
        )
        example.step("D", (1, 0)) if branch != "card" else example.step()
    elif branch == "switch_active":
        example.start(slot="slot-a", alternate="slot-b")
        example.step("Ctrl").step().event("switch", before="slot-a", after="slot-b")
    else:
        example.start(position=(6, 0), item="held-a")
        example.step("Ctrl").step("Ctrl").step("Ctrl")
        example.event(
            "drop",
            item="held-a",
            before="held-a",
            after=None,
            ground_before=None,
            ground_after="held-a",
            position=[6, 0],
        )
        example.leave()


def _no_effect_example(example, operation):
    if operation == "bomb":
        example.start(stock=0, golden=False)
        example.step("E").event("no_effect", operation=operation, visible=True, before=0, after=0)
        example.step("A", (-2, 0))
        return
    else:
        if operation == "pickup":
            example.start(full=True, jar=False)
            example.steps[0]["hud"] = {"red_health": 6, "red_health_max": 6}
            state = "present"
        else:
            example.start(keys=0, golden=False)
            state = "closed"
        example.contact()
        if operation == "pickup":
            example.steps[-1]["hud"] = dict(example.steps[0]["hud"])
        example.event("no_effect", operation=operation, visible=True, before=state, after=state)
    example.leave()


def _bomb_example(example, special=False, chest=False):
    example.start(target=(2, 0), stock=0 if special else 2, golden=special, state="closed")
    bomb = example.step("E").event(
        "plant",
        position=[0, 0],
        present_before=False,
        present_after=True,
        before=0 if special else 2,
        after=0 if special else 1,
    )
    example.step("A", (-4, 0))
    explosion = example.step().event(
        "blast",
        cause=bomb,
        present_before=True,
        present_after=False,
        radius=3,
    )
    if chest:
        example.event("open", cause=explosion, before="closed", after="open")
    example.step("A", (-5, 0))


def _resource_example(example, scenario, branch):
    if scenario == "stop_after_no_effect":
        _no_effect_example(example, branch)
    elif scenario == "pickup":
        if branch == "heart_full":
            _no_effect_example(example, "pickup")
            return
        if branch in {"key", "coin"}:
            example.visible.append(
                {
                    "id": "other-pickup",
                    "kind": "key" if branch == "coin" else "coin",
                    "position": [0, 6],
                }
            )
        if branch in {"heart_missing", "heart_jar"}:
            jar = branch == "heart_jar"
            example.start(full=jar, jar=jar, maximum=6, jar_capacity=4)
            example.steps[0]["hud"] = {"red_health": 6 if jar else 4, "red_health_max": 6}
            if jar:
                example.steps[0]["hud"]["jar_hearts"] = 0
        contact = example.contact()
        if branch in {"heart_missing", "heart_jar"}:
            example.steps[-1]["hud"] = {"red_health": 6, "red_health_max": 6}
            if branch == "heart_jar":
                example.steps[-1]["hud"]["jar_hearts"] = 1
        before, after = {
            "heart_missing": (4, 6),
            "battery": (0, 2),
        }.get(branch, (0, 1))
        example.event(
            "pickup",
            cause=contact,
            ground_before=True,
            ground_after=False,
            counter=_PICKUP_COUNTER[branch],
            before=before,
            after=after,
        )
    elif scenario == "chest":
        if branch == "no_access":
            _no_effect_example(example, "chest")
        elif branch == "blast":
            _bomb_example(example, chest=True)
        else:
            key = branch == "ordinary_key"
            example.start(keys=int(key), golden=branch == "golden_key_only", state="closed")
            contact = example.contact()
            example.event(
                "open",
                cause=contact,
                before="closed",
                after="open",
                keys_before=int(key),
                keys_after=0,
            )
    elif scenario == "destroy_prop":
        shot = example.step("Right").event("shot", key="Right")
        example.step("Right").event("destroy", cause=shot, before=True, after=False)
        example.step()
    elif branch == "no_bomb":
        _no_effect_example(example, "bomb")
    else:
        _bomb_example(example, special=branch == "golden_bomb")


def _commerce_example(example, scenario, branch):
    if scenario == "buy_or_pass":
        unit = "health" if example.obj["kind"] == "health_offer" else "coins"
        price, stock = (6, 4) if branch == "over_budget" else (2, 4)
        example.start(
            position=(0, 2),
            unit=unit,
            price=price,
            stock=stock,
            displayed=True,
            label_for="subject",
            item="offer-a",
        )
        example.steps[0]["offer"] = {
            "target": "subject",
            "displayed": True,
            "price": price,
            "stock": stock,
            "unit": unit,
        }
        if branch.startswith("pass_") or branch == "over_budget":
            example.bypass(balance=stock)
        else:
            contact = example.contact("D W")
            example.event(
                "buy",
                cause=contact,
                price=price,
                unit=unit,
                before=stock,
                after=stock - price,
                item="offer-a",
                acquisition=True,
                available_before=True,
                available_after=False,
            )
    elif branch.startswith("pass_"):
        example.start(stock=3)
        example.bypass(balance=3)
    elif scenario == "contribute_or_pass":
        example.start(cost=1, stock=3)
        example.contact()
        example.event(
            "contribution", before=3, after=2, unit="coins", feedback=_MACHINE_FEEDBACK[branch]
        )
        example.leave()
    elif scenario == "touch_or_pass":
        contact = example.contact()
        example.event("trigger", before=False, after=True, alive=True, cause=contact)
        example.leave()
    else:
        example.start(cost=1, stock=3)
        for index in range(2 if branch == "again" else 1):
            example.contact()
            payment = example.event("contribution", before=3 - index, after=2 - index, unit="coins")
            example.step().event("settled", cause=payment, ready=True)
            if index == 0 and branch == "again":
                example.leave()
        example.leave()


def _room_example(example, scenario, branch):
    if scenario == "press_button":
        example.start(pressed=branch == "already_pressed")
        if branch == "single":
            example.contact()
            example.event("button", before=False, after=True)
        else:
            example.step("D", (2, 0))
        example.step("A", (0, 0))
        return
    if scenario == "door_state" and branch != "open":
        state = {"approach_locked": "locked", "skip_closed": "closed"}.get(branch, branch)
        if branch == "approach_locked":
            _approach_example(example, state=state, keys=1)
            example.steps[-1]["keys"] = 1
        else:
            example.start(position=(4, 0), state=state, keys=1)
            example.leave(keys=1)
        return
    floor = 2 if scenario == "descend" else 1
    if scenario == "choose_door":
        positions = {"left": (-6, 0), "right": (6, 0), "up": (0, -6), "down": (0, 6)}
        keys = {"left": "A", "right": "D", "up": "W", "down": "S"}
        opposite = _OPPOSITE_DOOR[branch]
        example.start(target=positions[branch], direction=branch, state="open")
        example.steps[0]["screen_center"] = [0, 0]
        example.visible.append(
            {
                "id": "other-door",
                "kind": "door",
                "position": list(positions[opposite]),
                "direction": opposite,
                "state": "open",
            }
        )
        example.step(keys[branch], positions[branch]).event("contact")
    else:
        example.start(state="locked" if branch == "unlock" else "open", keys=1, available=True)
        example.contact()
    if branch == "unlock":
        example.event("unlock", before="locked", after="open", keys_before=1, keys_after=0)
    example.event("transition", from_room="A", to_room="B", from_floor=1, to_floor=floor)
    example.step(boundary={"room": "B", "floor": floor, "segment": 1}, position=(0, 0))
    if scenario in {"door_interaction", "descend"}:
        example.event("control", available=True)
        example.step("D", (2, 0))


_EXAMPLE_FAMILIES = {
    **dict.fromkeys(
        (
            "locate_player",
            "move_stop",
            "combine_inputs",
            "input_timing",
            "detour",
            "observe_state",
            "resume_control",
        ),
        _control_example,
    ),
    **dict.fromkeys(("aim_fire", "move_shoot", "evade"), _combat_example),
    **dict.fromkeys(
        (
            "take_or_swap",
            "use_active",
            "prepare_fire",
            "steer_attack",
            "charge_release",
            "cancel_active",
            "use_pocket",
            "switch_drop",
        ),
        _item_example,
    ),
    **dict.fromkeys(
        ("pickup", "chest", "destroy_prop", "place_bomb", "stop_after_no_effect"), _resource_example
    ),
    **dict.fromkeys(
        ("buy_or_pass", "contribute_or_pass", "touch_or_pass", "repeat_or_leave"), _commerce_example
    ),
    **dict.fromkeys(
        ("door_state", "door_interaction", "press_button", "choose_door", "descend"), _room_example
    ),
}


def _exercise_counterexample(scenario, branch, good):
    if scenario == "buy_or_pass" and branch in {"pass_coin", "pass_health"}:
        # Keep the registered offer and the same starting view; perform the
        # other member's actual transaction instead of passing it.
        buy = branch.replace("pass", "buy")
        builder = _Example(good["target"]["kind"], scenario, buy)
        _commerce_example(builder, scenario, buy)
        return builder.trace(), "Same visible offer; make a valid purchase instead of passing."

    bad = deepcopy(good)
    if scenario == "choose_door":
        axis = 0 if branch in {"left", "right"} else 1
        first = bad["steps"][0]
        center = first["screen_center"][axis]
        points = [step["position"] for step in bad["steps"]]
        points.extend(obj["position"] for obj in first["visible"])
        for point in points:
            point[axis] = 2 * center - point[axis]
        flip = {"A": "D", "D": "A"} if axis == 0 else {"W": "S", "S": "W"}
        for step in bad["steps"]:
            for field in ("sent", "received"):
                step[field] = [flip.get(key, key) for key in step[field]]
        return bad, "Keep real transition and door labels, but cross the mirrored, wrong-side door."

    for step in reversed(bad["steps"]):
        if not step["events"]:
            continue
        event = step["events"][-1]
        if scenario == "pickup" and branch == "heart_missing":
            step["hud"]["red_health"] = bad["steps"][0]["hud"]["red_health"]
            return bad, "Report pickup healing but independently sample unchanged red-heart HUD."
        if event["kind"] in {"pickup", "buy", "hit"}:
            event["data"]["cause"] = "unrelated-trigger"
            return (
                bad,
                f"Keep the real {event['kind']} feedback but link it to a different trigger.",
            )
        removed = step["events"].pop()
        return bad, f"Remove {removed['kind']} at tick {step['tick']}; no valid completion."

    for step in bad["steps"][1:]:
        step.update(position=bad["steps"][0]["position"], sent=[], received=[])
    return bad, "Replace movement with waiting; zero effective movement cannot qualify."


def exercise(scenario: str, branch: str, evaluator: str) -> dict:
    """Replay one auditable positive and one independently altered negative.

    These worked examples are synthetic and carry no permission to run a game.
    A positive qualifying no-effect/pass example is distinct from a qualifying
    interaction: its negative lacks the required response to the visible state.
    """
    rule = _binding(scenario, branch, evaluator)
    builder = _Example(rule.kinds[branch], scenario, branch)
    _EXAMPLE_FAMILIES[scenario](builder, scenario, branch)
    good = builder.trace()
    bad, counterexample = _exercise_counterexample(scenario, branch, good)
    positive = _score(rule, branch, good)
    negative = _score(rule, branch, bad)
    if not positive["success"] or negative["success"]:
        raise RuntimeError(
            f"offline example mismatch for {scenario}.{branch}: {positive}, {negative}"
        )
    return {
        "scenario": scenario,
        "branch": branch,
        "evaluator": evaluator,
        "synthetic": True,
        "positive": positive["success"],
        "negative": negative["success"],
        "rules": {
            "target_kind": rule.kinds[branch],
            "actions": list(rule.narrow.get(branch, rule.actions)),
            "max_steps": rule.step_limit(branch),
            "evidence": rule.summaries[branch],
            "reject": counterexample,
            "binding": "source triple, contiguous ticks, verified receipts, visible target identity",
        },
        "hand_check": {"positive": True, "negative": False, "counterexample": counterexample},
        "traces": {"positive": good, "negative": bad},
        "results": {"positive": positive, "negative": negative},
    }
