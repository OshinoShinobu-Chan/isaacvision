"""Validate the public task vocabulary at the recipe and saved-record parser."""

import pytest

from isaacvision.models.worldtoken.goals import goal_parts


@pytest.mark.parametrize(
    "goal",
    [
        None,
        {},
        {"empty": False},
        {"empty": True, "verb": "pickup"},
        {"verb": "pickup", "object": "coin", "scenario": "pickup"},
        {"verb": "unknown", "object": "coin"},
        {"verb": "pickup", "object": "unknown"},
        {"verb": "pickup", "object": "enemy"},
        {"verb": "pickup", "object": "coin", "direction": "left"},
        {"verb": "try_place", "object": "bomb", "on_failure": "leave", "bomb_limit": True},
        {"verb": "approach_if_locked", "object": "door", "on_failure": "leave", "key_limit": 1},
        {"verb": "pickup", "object": "coin", "bomb_limit": 0},
        {"verb": "pickup", "object": "coin", "on_failure": "leave"},
        {"verb": "try_place", "object": "bomb", "on_failure": "leave"},
        {"verb": "blast_open", "object": "blast_chest", "bomb_limit": 1, "key_limit": 1},
        {"verb": "try_open", "object": "golden_chest", "on_failure": None},
        {"verb": "try_open", "object": "golden_chest"},
        {"verb": "try_open", "object": "golden_chest", "on_failure": "pass"},
        {"verb": "cross", "object": "door", "direction": None},
        {"verb": "cross", "object": "door", "direction": "sideways"},
    ],
)
def test_rejects_non_recipe_fields_and_inconsistent_semantics(goal):
    with pytest.raises(ValueError):
        goal_parts(goal)


def test_parse_goal_fields_and_distinguish_explicit_empty_condition():
    assert goal_parts({"empty": True}) is None
    assert goal_parts({"verb": "pickup", "object": "coin"}) == ("pickup", "coin", None)
    assert goal_parts({"verb": "cross", "object": "door", "direction": "up"}) == (
        "cross",
        "door",
        "up",
    )
