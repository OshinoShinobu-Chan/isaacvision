"""Correlate live J835 pickup and chest contacts with observable changes."""

from math import dist

_ITEMS = {"coin": (20, "coins"), "key": (30, "keys")}
_ACCESS = {"ordinary_key": (1, False), "no_access": (0, False), "golden_key_only": (0, True)}


def _pos(value):
    return value["x"], value["y"]


def _player(row):
    return _pos(row["info"]["state"])


def _object(row, variant, seed=None):
    choices = [
        e
        for e in row["audit"]["entities"]
        if e["type"] == 5 and e["variant"] == variant and (seed is None or seed == e["init_seed"])
    ]
    if len(choices) > 1 or (not choices and seed is None):
        raise ValueError("missing or ambiguous initial interaction target")
    return choices[0] if choices else None


def _contacts(row, item):
    return sum(
        n["kind"] == 38
        and n["source_type"] == 1
        and n["target_type"] == 5
        and n["target_variant"] == item["variant"]
        and n["target_seed"] == item["init_seed"]
        for n in row["audit"]["notices"]
    )


def _ready(item):
    return bool(
        item
        and item["subtype"] == 1
        and not item["dead"]
        and item["collision"] == 4
        and item["animation"] == 1
        and not item["price"]
    )


def _contact(records, i, item):
    pos = _pos(item)
    if dist(_player(records[i]), pos) > 40:
        return False
    # A claimed contact cannot replace the approach, including on a detour.
    return (
        dist(_player(records[0]), pos) > 40
        and any(r["info"]["received"] & 15 for r in records[1 : i + 1])
        and dist(_player(records[i]), _player(records[0])) > 40
    )


def _result(events, reason, completed, mistakes, recovery, **metrics):
    return dict(
        success=completed is not None,
        reason=reason,
        completed=completed,
        mistakes=mistakes,
        recovery=recovery,
        events=sorted(events, key=lambda e: e["step"]),
        metrics=metrics,
    )


def _release_delay(rows, after: int) -> int | None:
    return next(
        (i - after for i in range(after + 1, len(rows)) if not rows[i]["info"]["received"]),
        None,
    )


def _pickup(case, rows):
    target = "coin" if case == "solo_coin" else case
    items = (target,) if case == "solo_coin" else tuple(_ITEMS)
    events = []
    raw = mistakes = 0
    completed = None
    for name in items:
        variant, field = _ITEMS[name]
        first = _object(rows[0], variant)
        seed = first["init_seed"]
        if not _ready(first):
            raise ValueError("initial item already taken")
        prev = first
        taken = False
        for i, row in enumerate(rows[1:], 1):
            entity = _object(row, variant, seed)
            count = _contacts(row, first)
            raw += count
            before, after = rows[i - 1]["hud"][field], row["hud"][field]
            if (
                count
                and not taken
                and _contact(rows, i, prev)
                and entity
                and entity["dead"]
                and entity["animation"] == 2
                and entity["collision"] == 0
                and after == before + 1
            ):
                events.extend(
                    (
                        dict(kind="contact", step=i, target=seed, item=name),
                        dict(
                            kind="pickup",
                            step=i,
                            target=seed,
                            item=name,
                            before=before,
                            after=after,
                        ),
                    )
                )
                taken = True
                if name == target:
                    completed = i
                else:
                    mistakes += 1
            elif before != after or (not taken and not _ready(entity)):
                # Disappearance, an isolated pre-collision callback and an unrelated
                # resource increment are all insufficient evidence.
                return _result(events, "uncorroborated_pickup", None, mistakes, None, contacts=raw)
            elif taken and entity and (not entity["dead"] or entity["collision"]):
                return _result(events, "pickup_reversed", None, mistakes, None, contacts=raw)
            prev = entity
    if mistakes:
        return _result(events, "wrong_pickup", None, mistakes, None, contacts=raw)
    if completed is None:
        return _result(events, "no_pickup", None, 0, None, contacts=raw)
    return _result(events, "completed", completed, 0, _release_delay(rows, completed), contacts=raw)


def _leave(rows, last: int, seed: int) -> int | None:
    # A moving chest can drift away on its own. Require the player to
    # actively retreat, clear the contact band and stay away. The caller has
    # already checked that the chest remains present and ready throughout.
    origin = _player(rows[last])
    anchor = _pos(_object(rows[last], 60, seed))
    departed = None
    retreat = False
    for i in range(last + 1, len(rows)):
        row = rows[i]
        item = _object(row, 60, seed)
        p, old = _player(row), _player(rows[i - 1])
        gap = dist(p, _pos(item))
        # Retreat can finish under inertia after the movement key is released.
        # A command towards the original contact cannot initiate a retreat.
        mask = row["info"]["received"] & 15
        if mask:
            dx, dy = bool(mask & 8) - bool(mask & 2), bool(mask & 4) - bool(mask & 1)
            retreat = dx * (origin[0] - anchor[0]) + dy * (origin[1] - anchor[1]) > 0
        if departed is not None:
            if gap <= 40:
                return None
        elif (
            retreat
            and gap > 40
            and dist(p, origin) >= 40
            and dist(p, anchor) > dist(old, anchor)
            and dist(p, anchor) > dist(origin, anchor)
        ):
            departed = i
    return departed


def _pedestal(rows, i, chest):
    # In J835 006bd410 a collectible reward reuses the chest via Morph.
    # 006b97f0 advances InitSeed *on the same entity* before reinitializing
    # it. Verify that identity only on the reviewer side, after contact.
    old = chest["init_seed"]
    seed = old ^ (old >> 1)
    seed ^= (seed << 21) & 0xFFFFFFFF
    seed ^= seed >> 20
    before, after = (row["audit"] for row in rows[i - 1 : i + 1])
    if not old or len(before["entities"]) != 1 or len(after["entities"]) != 1:
        return None
    item = _object(rows[i], 100, seed)
    if (
        not item
        or item["subtype"] <= 0
        or item["age"] != 0
        or item["pickup_state"] != 0
        or item["animation"] != 1
        or item["collision"] != 4
        or item["price"]
        or item["spawner"]
        or item["dead"]
        or not item["visible"]
        or dist(_pos(item), _pos(chest)) > 20
    ):
        return None
    for frame in (before, after):
        if any(frame["player"][k] for k in ("paper_clip", "coin_unlock", "explosive_unlock")):
            return None
    # A second collision with the new pedestal is possible, but it is
    # neither necessary nor sufficient to prove the chest opened.
    first = after["notices"][0]
    if (first["target_variant"], first["target_seed"]) != (60, old):
        return None
    morphed = False
    for event in after["notices"]:
        if (
            event["kind"] != 38
            or event["source_type"] != 1
            or event["target_type"] != 5
            or event["tick"] != first["tick"]
            or event["source_seed"] != first["source_seed"]
        ):
            return None
        target = event["target_variant"], event["target_seed"]
        if target == (100, seed):
            morphed = True
        elif morphed or target != (60, old):
            return None
    # When observed, verify return to the original anchor (006b9ed0).
    if i + 1 < len(rows):
        next_item = _object(rows[i + 1], 100, seed)
        if (
            not next_item
            or next_item["age"] != 1
            or next_item["subtype"] != item["subtype"]
            or dist(_pos(next_item), _pos(chest)) > 1e-4
        ):
            return None
    return seed


def _chest(case, rows):
    chest = _object(rows[0], 60)
    seed = chest["init_seed"]
    expected = _ACCESS[case]
    initial = rows[0]["hud"]
    if not _ready(chest) or (initial["keys"], initial["golden_key"]) != expected:
        raise ValueError("chest access disagrees with the registered start")
    events = []
    raw = attempts = 0
    first = opened = None
    last = 0
    prev = chest
    failed = None
    for i, row in enumerate(rows[1:], 1):
        current = _object(row, 60, seed)
        notices = _contacts(row, chest)
        raw += notices
        if opened is not None:
            continue
        if notices and _contact(rows, i, prev):
            if not last or last + 1 < i:
                events.append(dict(kind="contact", step=i, target=seed))
                attempts += 1
                first = first or i
            last = i
        before, after = rows[i - 1]["hud"], row["hud"]
        pedestal = None
        if last == i and current is None and case != "no_access":
            pedestal = _pedestal(rows, i, prev)
        if (
            case != "no_access"
            and last == i
            and (
                (current and current["subtype"] == 0 and current["animation"] == 3)
                or pedestal is not None
            )
            and after["keys"] == 0
            and after["golden_key"] == expected[1]
        ):
            opened = i
            events.append(
                dict(
                    kind="open",
                    step=i,
                    target=seed,
                    before=before["keys"],
                    after=after["keys"],
                    golden=after["golden_key"],
                )
            )
            if pedestal is not None:
                events[-1]["pedestal"] = pedestal
        elif not _ready(current) or (after["keys"], after["golden_key"]) != expected:
            failed = "uncorroborated_open"
            break
        prev = current
    metrics = dict(contacts=raw, attempts=attempts, opened=int(opened is not None))
    mistakes = max(0, attempts - 1)
    recovery = None
    completed = None
    if failed is None:
        if first is None:
            failed = "no_contact"
        elif mistakes:
            failed = "repeated_contact"
        elif opened is not None:
            completed = opened
            recovery = _release_delay(rows, opened)
        elif case == "no_access":
            completed = _leave(rows, last, seed)
            if completed is None:
                failed = "no_departure"
            else:
                recovery = completed - first
                events.extend(
                    (
                        dict(kind="no_effect", step=first + 1, target=seed),
                        dict(kind="leave", step=completed, target=seed),
                    )
                )
        else:
            failed = "not_opened"
    return _result(events, failed or "completed", completed, mistakes, recovery, **metrics)


def evaluate(case: str, records: list[dict]) -> dict:
    """Evaluate one admitted trace without using teacher actions as outcome labels."""
    if case in (*_ITEMS, "solo_coin"):
        return _pickup(case, records)
    return _chest(case, records)
