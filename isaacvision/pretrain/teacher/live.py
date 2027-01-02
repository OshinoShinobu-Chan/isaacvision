"""Deterministic local teachers using visible opening geometry and subsequent HUD feedback."""

from collections.abc import Iterable, Sequence
from math import ceil

from isaacvision.gym.bridge.actions import CTRL

from ..scenario.permissions import live_subject
from ..scenario.recipe import Recipe

VERSION = "j835-rgb-v1"
_ANCHORS = ("player", "coin", "key", "golden_chest", "enemy", "projectile", "rocks")
_SLOTS = ("primary", "backpack", "card")
_OPPOSITE = {1: 4, 4: 1, 2: 8, 8: 2}


def snapshot(record: dict, *, opening: bool) -> dict:
    """Return an independent, JSON-safe copy of the visual evidence allowed here.

    Only the first task observation contributes geometry. Subsequent views
    contain the three HUD counts and, where available, visible slot feedback.
    No metadata, game coordinates or event callbacks cross this boundary.
    """
    counts = [record["public"][k] for k in ("coins", "bombs", "keys")]
    p = record["pixels"]
    out = {"counts": counts}
    if p:
        out.update({k: p[k] for k in _SLOTS})
    if opening:
        out["golden_key"] = p["golden_key"]
        for key in _ANCHORS:
            if key == "rocks":
                out[key] = [list(xy) for xy in p[key]]
            else:
                out[key] = list(p[key]) if p[key] is not None else None
    return out


def group_for(start: dict, goal: dict) -> str:
    """Identify an admitted task by goal and first-draw visible conditions alone."""
    family, obj = live_subject(goal)
    empty = "empty" in goal
    if empty and (start["coin"] is None or start["key"] is not None or start["rocks"]):
        raise ValueError("ambiguous autonomous pickup")
    if family == "switch_drop":
        if start["primary"] != "book" or not start["card"] or not start["backpack"]:
            raise ValueError("unverified public slots")
        return f"switch_drop.{goal['verb']}.slots"
    actor, target = start["player"], start[obj]
    if actor is None or target is None or actor[0] == target[0]:
        raise ValueError("missing or ambiguous visible target")
    if family == "move_shoot":
        threat = "clear" if start["projectile"] is None else "threat"
        return f"move_shoot.{goal['verb'].split('_')[0]}.{threat}"
    layout = "detour" if _blocked(actor, target, start["rocks"]) else "clear"
    if family == "pickup":
        if empty:
            return "pickup.empty.clear"
        if start["key"] is None or start["coin"] is None:
            raise ValueError("both pickup alternatives must be visible")
        return f"pickup.{obj}.{layout}"
    key = start["counts"][2], start["golden_key"]
    access = {(1, False): "ordinary", (0, False): "none", (0, True): "golden"}.get(key)
    if not access:
        raise ValueError("unsupported visible key combination")
    return f"chest.{access}.{layout}"


def group_weights(recipe: Recipe) -> dict[str, float]:
    """Apportion the planned training segments equally over the visible layouts."""
    groups = {}
    for task in recipe.smoke.groups:
        for case, count in zip(task.cases, task.train, strict=True):
            key = {
                "switch_active": "switch",
                "drop_card": "drop",
                "ordinary_key": "ordinary",
                "golden_key_only": "golden",
                "no_access": "none",
            }.get(case, case)
            layouts = {
                "pickup": ("clear", "detour"),
                "chest": ("clear", "detour"),
                "switch_drop": ("slots",),
                "move_shoot": ("clear", "threat"),
            }[task.scenario]
            for layout in layouts:
                groups[f"{task.scenario}.{key}.{layout}"] = count / len(layouts)
    return groups


def _blocked(actor: Sequence[int], target: Sequence[int], rocks: Iterable[Sequence[int]]) -> bool:
    left, right = sorted((actor[0], target[0]))
    return any(left < x < right and abs(y - actor[1]) <= 16 for x, y in rocks)


def _route(name: str, start, obj: str) -> list[int]:
    actor, target = start["player"], start[obj]
    x, y = actor
    tx, _ = target
    forward = 2 if tx < x else 8
    # Distance is measured in logical pixels. The estimates below describe
    # the calibrated full-speed Isaac only; no private subpixel position or
    # predicted random drop is available. Leave room to coast on both bends.
    gap = abs(tx - x)
    if name == "grid_fsm" and _blocked(actor, target, start["rocks"]):
        across = 4 if y < 120 else 1
        length = round(gap / 5.72)
        # One clear lane inwards, then align to the target column and return.
        return [across] * 9 + [0] * 5 + [forward] * length + [0] * 6 + [_OPPOSITE[across]] * 13
    contact = ceil((gap - 13) / 5.72) + 5
    return [forward] * (contact + (2 if name == "direct_fsm" else 1))


def _interaction(name: str, start, obj: str, observations) -> list[int]:
    route = _route(name, start, obj)
    index = {"coin": 0, "key": 2, "golden_chest": 2}[obj]
    initial = start["counts"][index]
    # Stop at an observed change. A golden key has no counter transition;
    # stay for the estimated contact and then release without consulting loot.
    for step, feedback in enumerate(observations[1:], 1):
        if (obj != "golden_chest" or initial) and feedback["counts"][index] != initial:
            route = route[:step]
            break
    if obj == "golden_chest" and not initial and not start["golden_key"]:
        # Allow contact feedback time before backing out of the contact band.
        away = _OPPOSITE[route[-1]]
        route += [0] * 2 + [away] * 14
    return route + [0] * 4


def _slots(name: str, goal, observations) -> list[int]:
    if goal["verb"] == "switch":
        length = 1
    elif name == "slot_fsm":
        # Wait for the card icon to clear, with a bounded fail-safe release.
        length = next((i for i, v in enumerate(observations[:75]) if v["card"] is False), 74)
    else:
        length = 68
    settle = 2 if name == "slot_fsm" else 4
    return [CTRL] * length + [0] * settle + [8] * 5 + [0] * 3


def _combat(name: str, start, goal) -> list[int]:
    x, y = start["player"]
    dx = start["enemy"][0] - x
    fire = 32 if dx < 0 else 128
    away = 8 if dx < 0 else 2
    across = 4 if y < 120 else 1
    predicted = name == "predictive_aim_fsm"
    if goal["verb"] == "strafe_fire":
        # Keep the opening shot perpendicular to motion. With a visible
        # projectile, sidestep its column once the strafe is established.
        if predicted and start["projectile"] is not None:
            across = 4 if start["projectile"][1] < y else 1
            first = [across] * 2 + [away] * 7
        else:
            n = 2 if predicted else 3
            first = [across] * n + [_OPPOSITE[across]] * n + [0] * 3
    else:
        first = [away] * (8 if predicted else 6) + [0]
    flight = ceil(abs(dx) / 6.5) + 2 if predicted else 23
    return [m | fire for m in first] + [0] * max(1, flight - len(first)) + [across] * 5 + [0] * 3


def suggest(name: str, goal: dict, observations: list[dict]) -> int | None:
    """Propose one action from an admitted visible prefix; None ends the segment.

    The caller admits the opening with group_for(), then appends one
    observation after each confirmed step.
    Ending never awards credit.
    """
    start = observations[0]
    family, obj = live_subject(goal)
    if family == "switch_drop":
        route = _slots(name, goal, observations)
    elif family == "move_shoot":
        route = _combat(name, start, goal)
    else:
        route = _interaction(name, start, obj, observations)
    completed = len(observations) - 1
    return route[completed] if completed < len(route) else None
