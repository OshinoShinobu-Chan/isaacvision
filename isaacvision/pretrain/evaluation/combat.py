"""Score single-target movement and shooting from checked J835 receipts."""

from math import isclose
from typing import TypedDict

from isaacvision.gym.bridge.actions import MOVE_MASK, SHOOT_MASK

_PLAYER = 1
_TEAR = 2
_DAMAGE = 11
# Native FireDirection is left, up, right, down (unlike the keyboard bit order).
_AIM = {32: (0, (-1, 0)), 16: (1, (0, -1)), 128: (2, (1, 0)), 64: (3, (0, 1))}
_EPS = 1e-5


class _CombatEvent(TypedDict):
    kind: str
    step: int


class _Shot(_CombatEvent):
    source: int
    target: int | None
    movement_step: int | None
    reason: str | None


class _Hit(_CombatEvent):
    impact_step: int
    impact_tick: int
    shot_step: int
    target: int
    source: int
    amount: int | float
    before: int | float
    after: int | float
    moving: bool


class _Damage(_CombatEvent):
    target: int
    source: int
    source_type: int
    before: int
    after: int


class _Recovery(_CombatEvent):
    after_steps: list[int]


def _position(row: dict) -> tuple[float, float]:
    return row["x"], row["y"]


def _velocity(row: dict) -> tuple[float, float]:
    return row["vx"], row["vy"]


def _difference(before, after):
    return after[0] - before[0], after[1] - before[1]


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def _move(mask):
    return bool(mask & 8) - bool(mask & 2), bool(mask & 4) - bool(mask & 1)


def _hearts(state: dict) -> int:
    return state["red_hearts"] + state["soul_hearts"]


def _cooldown(frame: dict) -> int:
    return frame["audit"]["player"]["damage_cooldown"]


def _notices(audit, seen):
    fields = (
        "tick",
        "target_type",
        "target_variant",
        "target_seed",
        "source_type",
        "source_seed",
        "source_spawner",
        "amount",
    )
    result = []
    raw = 0
    for notice in audit["notices"]:
        if notice["kind"] != _DAMAGE:
            continue
        raw += 1
        identity = tuple(notice[key] for key in fields)
        if identity not in seen:
            seen.add(identity)
            result.append(notice)
    return result, raw


def _target(actors):
    active = [actor for actor in actors.values() if actor["active"] and not actor["dead"]]
    if len(active) != 1:
        return None
    enemy = active[0]
    if enemy["visible"] and enemy["vulnerable"] and enemy["hp"] > 0:
        return enemy
    return None


def _movement(before, after, direction, across=None):
    state = after["info"]["state"]
    delta = _difference(_position(before["info"]["state"]), _position(state))
    return (
        _cooldown(after) <= _cooldown(before)
        and _dot(_velocity(state), direction) > _EPS
        and _dot(delta, direction) > _EPS
        and (across is None or _dot(delta, direction) > abs(_dot(delta, across)))
    )


def _directions(frame: dict) -> tuple[int, int]:
    received = frame["info"]["state"]["received"]
    return received & MOVE_MASK, received & SHOOT_MASK


def _shot(
    case: str, frames: list[dict], target, step: int, tear, move: int, shoot: int
) -> tuple[str | None, int | None]:
    frame = frames[step]
    state = frame["info"]["state"]
    direction_receipt = _AIM.get(shoot)
    if direction_receipt is None:
        return "unconfirmed_fire", None
    native, aim = direction_receipt
    tear_velocity = _velocity(tear)
    cross = (-aim[1], aim[0])
    if not (
        state["held_shoot"] == shoot
        and state["fire_direction"] == native
        and _dot(tear_velocity, aim) > max(_EPS, abs(_dot(tear_velocity, cross)))
    ):
        return "unconfirmed_fire", None
    if target is None or target["dead"]:
        return "no_target", None
    target_position = _position(target)
    bearing = _difference(_position(state), target_position)
    forward = _dot(bearing, aim)
    if (
        forward <= _EPS
        or forward < abs(_dot(bearing, cross))
        or _dot(_difference(_position(tear), target_position), tear_velocity) <= 0
    ):
        return "wrong_aim", None

    # For retreat, verify the away component, even with a diagonal input.
    direction = _move(move)
    if case == "strafe":
        if not move or _dot(direction, aim) != 0:
            return "wrong_movement", None
        across = aim
    else:
        if _dot(direction, aim) >= 0:
            return "wrong_movement", None
        direction = (-aim[0], -aim[1])
        across = None
    previous = frames[step - 1]
    if _movement(previous, frame, direction, across):
        return None, step

    # The first J835 draw can contain a new tear and updated player velocity,
    # with no position change yet. Only the next draw with the same directional
    # input can corroborate that motion; later movement cannot qualify the shot.
    delta = _difference(_position(previous["info"]["state"]), _position(state))
    if (
        step + 1 < len(frames)
        and abs(_dot(delta, direction)) <= _EPS
        and _dot(_velocity(state), direction) > _EPS
    ):
        following = frames[step + 1]
        if _directions(following) == (move, shoot) and _movement(
            frame, following, direction, across
        ):
            return None, step + 1
    return "no_movement", None


def _source_seen(notice, *snapshots):
    for actors in snapshots:
        actor = actors.get(notice["source_seed"])
        if actor is not None:
            return (
                actor["type"] == notice["source_type"]
                and actor["spawner"] == notice["source_spawner"]
            )
    return False


def _is_target(notice, target):
    return (
        notice["target_seed"] == target["init_seed"]
        and notice["target_type"] == target["type"]
        and notice["target_variant"] == target["variant"]
    )


def _hits(target, actors, notices, shots):
    hits: list[_Hit] = []
    settlements = 0
    for impact in range(1, len(actors) - 1):
        before = actors[impact].get(target["init_seed"])
        after = actors[impact + 1].get(target["init_seed"])
        if before is None or after is None:
            continue
        hp, remaining = before["hp"], after["hp"]
        candidates = [n for n in notices[impact] if n["amount"] > 0 and _is_target(n, target)]
        # The target's collision callback is pre-effect in J835. Confirm the
        # entire batch against the next draw before attributing any individual
        # effects. A partial match cannot distinguish cancelled or competing hits.
        if (
            not candidates
            or not hp > remaining
            or not isclose(hp - remaining, sum(n["amount"] for n in candidates), abs_tol=_EPS)
        ):
            continue
        settlements += 1
        for n in candidates:
            source = n["source_seed"]
            shot = shots.get(source)
            if (
                shot is not None
                and shot["step"] <= impact
                and n["source_type"] == _TEAR
                and n["source_spawner"] == _PLAYER
                and _source_seen(n, actors[impact], actors[impact - 1])
            ):
                hits.append(
                    _Hit(
                        kind="hit",
                        step=impact + 1,
                        impact_step=impact,
                        impact_tick=n["tick"],
                        shot_step=shot["step"],
                        target=target["init_seed"],
                        source=source,
                        amount=n["amount"],
                        before=hp,
                        after=remaining,
                        moving=shot["movement_step"] is not None,
                    )
                )
    return hits, settlements


def _player_damage(frames, actors, notices):
    damage: list[_Damage] = []
    health_drops = 0
    for step in range(1, len(frames)):
        before, after = frames[step - 1], frames[step]
        old_hp = _hearts(before["info"]["state"])
        new_hp = _hearts(after["info"]["state"])
        if old_hp <= new_hp:
            continue
        health_drops += 1
        candidates = [n for n in notices[step] if n["target_type"] == _PLAYER and n["amount"] > 0]
        if len(candidates) != 1 or _cooldown(after) <= _cooldown(before):
            continue
        notice = candidates[0]
        if notice["source_type"] == 0 or _source_seen(notice, actors[step], actors[step - 1]):
            damage.append(
                _Damage(
                    kind="player_damage",
                    step=step,
                    target=notice["target_seed"],
                    source=notice["source_seed"],
                    source_type=notice["source_type"],
                    before=old_hp,
                    after=new_hp,
                )
            )
    return damage, health_drops


def evaluate(case: str, frames: list[dict]) -> dict:
    """Score strafe or retreat relative to the admitted opening draw.

    A confirmed moving hit is sufficient for completion. Player damage,
    subsequent effective input and additional hits are measured independently.
    Mistakes count individual observed shots with wrong aim or movement.
    Recovery measures the first later input-driven motion or confirmed launch,
    from completion (or from the first verified injury without completion).
    """
    actors = [{e["init_seed"]: e for e in frame["audit"]["entities"]} for frame in frames]
    target = _target(actors[0])
    seed = target["init_seed"] if target is not None else None
    if target is not None and any(
        (current["type"], current["variant"]) != (target["type"], target["variant"])
        for view in actors[1:]
        if (current := view.get(seed)) is not None
    ):
        raise ValueError("combat target identity changed between draws")
    notices = [[]]
    seen_notices = set()
    raw_notices = 0
    shots: dict[int, _Shot] = {}
    seen = set(actors[0])
    active_steps = []
    combo_steps = 0
    for step, frame in enumerate(frames[1:], 1):
        batch, raw = _notices(frame["audit"], seen_notices)
        notices.append(batch)
        raw_notices += raw
        move, shoot = _directions(frame)
        combo_steps += bool(move and shoot)
        moving = move and _movement(frames[step - 1], frame, _move(move))
        firing = False
        for source, tear in actors[step].items():
            if source in seen or tear["type"] != _TEAR or tear["spawner"] != _PLAYER or tear["age"]:
                continue
            wrong, shift = _shot(case, frames, actors[step].get(seed), step, tear, move, shoot)
            shots[source] = _Shot(
                kind="shot",
                step=step,
                source=source,
                target=seed,
                movement_step=shift,
                reason=wrong,
            )
            firing |= wrong != "unconfirmed_fire"
        seen.update(actors[step])
        if moving or firing:
            active_steps.append(step)

    hits, settlements = _hits(target, actors, notices, shots) if target is not None else ([], 0)
    damage, health_drops = _player_damage(frames, actors, notices)
    completed = next((hit["step"] for hit in hits if hit["moving"]), None)
    effects = [event["step"] for event in damage]
    if completed is not None:
        effects.append(completed)
    resumptions = {}
    recovery_events = {}
    for effect in sorted(set(effects)):
        resumed = next((step for step in active_steps if step > effect), None)
        resumptions[effect] = None if resumed is None else resumed - effect
        if resumed is not None:
            recovery_events.setdefault(resumed, []).append(effect)
    events: list[_Shot | _Hit | _Damage | _Recovery] = [*shots.values(), *hits, *damage]
    events.extend(
        _Recovery(kind="recovery", step=step, after_steps=after_steps)
        for step, after_steps in recovery_events.items()
    )
    qualified = sum(shot["movement_step"] is not None for shot in shots.values())
    if completed is not None:
        reason = "completed"
    elif target is None:
        reason = "no_unique_target"
    elif qualified:
        reason = "no_confirmed_moving_hit"
    else:
        reason = "no_qualified_shot"
    main_effect = completed if completed is not None else next(iter(effects), None)
    return dict(
        success=completed is not None,
        reason=reason,
        completed=completed,
        mistakes=sum(
            shot["reason"] in {"wrong_aim", "wrong_movement", "no_movement"}
            for shot in shots.values()
        ),
        recovery=resumptions.get(main_effect),
        events=sorted(events, key=lambda event: event["step"]),
        metrics=dict(
            steps=len(frames) - 1,
            combo_receipts=combo_steps,
            player_tears=len(shots),
            qualified_shots=qualified,
            damage_callbacks=raw_notices,
            duplicate_callbacks=raw_notices - sum(map(len, notices)),
            target_hp_settlements=settlements,
            target_hits=len(hits),
            moving_hits=sum(hit["moving"] for hit in hits),
            player_health_drops=health_drops,
            player_damage=len(damage),
            player_damage_recovery=[
                dict(step=event["step"], delay=resumptions[event["step"]]) for event in damage
            ],
        ),
    )
