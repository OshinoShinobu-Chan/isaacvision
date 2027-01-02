"""Public goal vocabulary and field rules of the WorldToken feature format."""

from types import MappingProxyType

DIRECTIONS = ("down", "left", "right", "up")

# Static vocabulary; concrete object references and readiness belong to the runtime protocol.
GOAL_OBJECTS = MappingProxyType(
    {
        "approach": "coin",
        "align_stop": "key",
        "strafe_fire": "enemy",
        "use_while_moving": "active_slot",
        "use_while_firing": "active_slot",
        "nudge": "pickup",
        "approach_stop": "pickup",
        "fire_twice": "enemy",
        "reach": "coin key",
        "use_if_ready": "active_slot",
        "hit": "enemy",
        "retreat_fire": "enemy",
        "avoid": "projectile enemy",
        "take_leave": "pedestal_item",
        "swap_once": "ground_item",
        "use_once": "active_slot pocket_slot",
        "prepare_fire": "enemy",
        "finish_fire": "enemy",
        "steer_crosshair": "enemy",
        "steer_while_moving": "enemy",
        "charge_release": "enemy",
        "prepare_cancel": "active_slot",
        "cancel": "active_slot",
        "switch": "active_slot",
        "drop": "card trinket",
        "pickup": "coin key bomb battery",
        "try_pickup": "red_heart",
        "try_open": "golden_chest",
        "open": "ordinary_chest",
        "blast_open": "blast_chest",
        "destroy": "fire poop",
        "try_place": "bomb",
        "buy_once": "coin_offer health_offer",
        "buy_if_affordable": "coin_offer",
        "pass": "coin_offer health_offer beggar donation_machine slot_machine restock_machine "
        "blood_machine sacrifice_spikes",
        "give_once": "beggar donation_machine slot_machine restock_machine",
        "touch_once": "blood_machine sacrifice_spikes",
        "use_twice": "machine",
        "use_once_leave": "machine",
        "cross_if_open": "door",
        "approach_if_locked": "door",
        "cross": "door",
        "unlock_cross": "door",
        "press_if_needed": "button",
        "enter": "next_floor_exit",
    }
)
ON_FAILURE = MappingProxyType(
    {
        "use_if_ready": "leave",
        "try_pickup": "leave",
        "try_open": "leave",
        "try_place": "leave",
        "buy_if_affordable": "pass",
        "use_twice": "leave",
        "cross_if_open": "leave",
        "approach_if_locked": "leave",
        "press_if_needed": "leave",
    }
)
RESOURCE_LIMITS = MappingProxyType(
    {
        "blast_open": ("bomb_limit", 1),
        "try_place": ("bomb_limit", 1),
        "approach_if_locked": ("key_limit", 0),
        "unlock_cross": ("key_limit", 1),
    }
)


def goal_parts(goal: object, path: str = "goal") -> tuple[str, str, str | None] | None:
    """Validate public fields and return the verb, object and direction, or an empty goal."""
    if type(goal) is not dict:
        raise ValueError(f"{path}: expected a public goal dict")
    if "empty" in goal:
        if goal.get("empty") is not True:
            raise ValueError(f"{path}.empty: expected true")
        if goal.keys() != {"empty"}:
            raise ValueError(f"{path}: unknown fields on an empty goal")
        return None
    verb, obj = goal.get("verb"), goal.get("object")
    if type(verb) is not str or verb not in GOAL_OBJECTS:
        raise ValueError(f"{path}.verb: unsupported public action")
    if type(obj) is not str or obj not in GOAL_OBJECTS[verb].split():
        raise ValueError(f"{path}.object: unsupported target for {verb}")
    fields = {"verb", "object"}
    if verb in ON_FAILURE:
        fields.add("on_failure")
        failure = goal.get("on_failure")
        if type(failure) is not str or failure != ON_FAILURE[verb]:
            raise ValueError(f"{path}.on_failure: expected {ON_FAILURE[verb]!r}")
    if verb in RESOURCE_LIMITS:
        key, limit = RESOURCE_LIMITS[verb]
        fields.add(key)
        value = goal.get(key)
        if type(value) is not int or value != limit:
            raise ValueError(f"{path}.{key}: expected {limit}")
    direction = None
    if verb == "cross" and "direction" in goal:
        fields.add("direction")
        direction = goal.get("direction")
        if type(direction) is not str or direction not in DIRECTIONS:
            raise ValueError(f"{path}.direction: invalid public door direction")
    if goal.keys() != fields:
        raise ValueError(f"{path}: unknown fields {goal.keys() - fields}")
    return verb, obj, direction
