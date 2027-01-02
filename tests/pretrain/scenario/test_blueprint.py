import json
import tomllib
from dataclasses import FrozenInstanceError, asdict, replace
from itertools import combinations
from math import dist
from pathlib import Path

import pytest

from isaacvision.pretrain.evaluation import catalog as evaluation
from isaacvision.pretrain.scenario import blueprint
from isaacvision.pretrain.scenario.blueprint import Blueprint, _validate, construct
from isaacvision.pretrain.scenario.permissions import permissions

ROOT = Path(__file__).resolve().parents[3]
RECIPE = ROOT / "recipes/pretraining.toml"
with RECIPE.open("rb") as stream:
    RECIPE_DATA = tomllib.load(stream)

SCENARIOS = {scenario["name"]: scenario for scenario in RECIPE_DATA["scenario"]}
COMBINATIONS = [
    (name, case["id"], layout)
    for name, scenario in SCENARIOS.items()
    for case in scenario["cases"]
    for layout in scenario["layout"]
]
OBJECTS = frozenset(
    "coin key bomb battery red_heart enemy projectile pedestal_item ground_item steerable_tear "
    "golden_chest ordinary_chest blast_chest fire poop coin_offer other_coin_offer health_offer "
    "beggar donation_machine slot_machine restock_machine blood_machine sacrifice_spikes door "
    "button next_floor_exit".split()
)
BASE_SIGNALS = frozenset(
    "coins keys bombs golden_key golden_bomb red_hearts max_red_hearts".split()
)
OPTIONAL_SIGNALS = frozenset(
    "player_dx player_dy enemy_dx enemy_dy projectile_dx projectile_dy recovering active_item "
    "active_charge active_charge_max active_prepared secondary_active_item secondary_active_charge "
    "secondary_active_charge_max pocket_item trinket jar_hearts firing displayed_coin_price "
    "displayed_other_coin_price displayed_health_price door_state button_state".split()
)


def test_recipe_coverage_count():
    assert len(SCENARIOS) == 32
    assert sum(len(scenario["cases"]) for scenario in SCENARIOS.values()) == 97
    assert len(set(COMBINATIONS)) == len(COMBINATIONS) == 266
    assert len(RECIPE_DATA["contrast"]) == 22


@pytest.mark.parametrize(("scenario", "branch", "layout"), COMBINATIONS)
def test_construct_exact_recipe_combination(scenario, branch, layout):
    starts = [construct(scenario, branch, layout, replica) for replica in range(3)]
    distance = SCENARIOS[scenario].get("player_distance_tiles")
    assert len(set(starts)) == 3
    assert construct(scenario, branch, layout) == starts[0]
    for replica, start in enumerate(starts):
        assert isinstance(start, Blueprint)
        blueprint.validate_start(
            start, scenario, branch, layout, tuple(distance) if distance is not None else None
        )
        assert blueprint.supports(scenario, branch, layout)
        assert start == construct(scenario, branch, layout, replica)
        document = asdict(start)
        json.dumps(document, allow_nan=False)
        assert (
            not {
                "scenario",
                "branch",
                "case",
                "layout",
                "replica",
                "seed",
                "public_goal",
                "goal",
                "target",
                "recipe",
                "evaluator",
                "answer",
            }
            & document.keys()
        )
        visible = start.visible()
        assert set(visible) == {"player", "objects", "blocks", "signals"}
        assert BASE_SIGNALS <= visible["signals"].keys() <= BASE_SIGNALS | OPTIONAL_SIGNALS
        assert all(type(value) in {int, bool, str} for value in visible["signals"].values())
        signals = visible["signals"]
        for name in ("coins", "bombs", "keys", "red_hearts", "max_red_hearts"):
            assert type(signals[name]) is int and signals[name] >= 0
        assert signals["red_hearts"] <= signals["max_red_hearts"]
        for name in ("golden_key", "golden_bomb"):
            assert type(signals[name]) is bool
        for prefix in ("", "secondary_"):
            charge, maximum = f"{prefix}active_charge", f"{prefix}active_charge_max"
            if charge in signals or maximum in signals:
                assert f"{prefix}active_item" in signals
                assert 0 <= signals[charge] <= signals[maximum]
        for kind in ("player", "enemy", "projectile"):
            assert (f"{kind}_dx" in signals) == (f"{kind}_dy" in signals)
        assert visible["player"] == start.player
        for point in (*visible["blocks"], visible["player"]):
            assert all(type(axis) is int and 0 < axis < 14 for axis in point)
        assert visible["objects"] == tuple(
            sorted(visible["objects"], key=lambda obj: (obj[2], obj[1]))
        )
        assert visible["blocks"] == tuple(
            sorted(visible["blocks"], key=lambda tile: (tile[1], tile[0]))
        )
        for kind, x, y in visible["objects"]:
            assert kind in OBJECTS
            assert type(x) is type(y) is int and 0 <= x <= 14 and 0 <= y <= 14


def _contrast_id(contrast):
    return "+".join(contrast["members"])


@pytest.mark.parametrize("contrast", RECIPE_DATA["contrast"], ids=_contrast_id)
def test_contrasts_change_only_the_declared_factor_or_goal(contrast):
    members = [tuple(member.split(".")) for member in contrast["members"]]
    layout_lists = [SCENARIOS[scenario]["layout"] for scenario, _ in members]
    assert all(layouts == layout_lists[0] for layouts in layout_lists)
    visible_effect = {
        "active_charge": {"active_charge"},
        "heart_capacity": {"red_hearts", "active_item", "jar_hearts"},
        "key_access": {"keys", "golden_key"},
        "bomb_supply": {"bombs", "golden_bomb"},
        "displayed_coin_price": {"displayed_coin_price"},
        "door_state": {"door_state"},
        "door_lock": {"door_state"},
        "button_state": {"button_state"},
    }
    for layout in layout_lists[0]:
        for replica in range(3):
            starts = [construct(scenario, branch, layout, replica) for scenario, branch in members]
            for a, b in combinations(starts, 2):
                if contrast["vary"] == "goal":
                    assert a == b
                    assert a.visible() == b.visible()
                    continue
                factor = contrast["factor"]
                before, after = asdict(a), asdict(b)
                assert {key for key in before if before[key] != after[key]} == {factor}
                va, vb = a.visible(), b.visible()
                assert all(va[key] == vb[key] for key in ("player", "objects", "blocks"))
                sa, sb = va["signals"], vb["signals"]
                changed = {key for key in sa.keys() | sb.keys() if sa.get(key) != sb.get(key)}
                assert changed and changed <= visible_effect[factor]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (("other", "coin", "clear_path"), "unknown scenario"),
        (("pickup", "open", "clear_path"), "unknown branch"),
        (("pickup", "coin", "target_left"), "unknown layout"),
    ],
)
def test_unknown_requests_fail_closed(arguments, message):
    assert not blueprint.supports(*arguments)
    with pytest.raises(ValueError, match=message):
        blueprint.validate_start(construct("pickup", "coin", "clear_path"), *arguments, None)
    with pytest.raises(ValueError, match=message):
        construct(*arguments)


def test_private_preparation_and_representatives_do_not_leak():
    start = construct("evade", "crossing", "approach_left", 1)
    assert start.preparation.previous_player is not None
    with pytest.raises(FrozenInstanceError):
        start.coins = 2  # ty: ignore[invalid-assignment]
    with pytest.raises(FrozenInstanceError):
        start.objects[0].representative = "different"  # ty: ignore[invalid-assignment]
    modified = replace(
        start,
        attack_item="private_item",
        objects=(replace(start.objects[0], representative="different"),),
        preparation=replace(start.preparation, warmup_ticks=99),
        escape=None,
    )
    assert modified != start
    assert modified.visible() == start.visible()
    start.visible()["signals"]["coins"] = 99
    assert start.visible()["signals"]["coins"] == 0


def test_distance_detour_and_mirroring_are_geometric():
    for layout in ("clear_path", "detour"):
        for replica in range(3):
            start = construct("pickup", "coin", layout, replica)
            px, py = start.player
            positions = {obj.kind: obj.tile for obj in start.objects}
            coin, key = positions["coin"], positions["key"]
            assert coin[1] == key[1] == py
            assert 2 <= abs(coin[0] - px) <= 5
            assert 2 <= abs(key[0] - px) <= 5
            assert (coin[0] < px) == (replica != 1)
            assert (key[0] < px) != (coin[0] < px)
            for tx, ty in (coin, key):
                intersects = any((x, ty) in start.blocks for x in range(min(px, tx), max(px, tx)))
                assert intersects == (layout == "detour")

    corner = construct("detour", "corner", "gap_above")
    simple = construct("detour", "single_block", "gap_above")
    assert set(simple.blocks) < set(corner.blocks)


@pytest.mark.parametrize(
    ("scenario", "branch", "condition"),
    [
        ("locate_player", "stationary_start", lambda d: d > 3),
        ("locate_player", "moving_start", lambda d: d > 3),
        ("move_stop", "short", lambda d: 3 < d < 7),
        ("move_stop", "long", lambda d: d >= 7),
        ("charge_release", "near", lambda d: d < 7),
        ("charge_release", "far", lambda d: d >= 7),
        ("buy_or_pass", "pass_coin", lambda d: d > 2),
        ("buy_or_pass", "pass_health", lambda d: d > 2),
        ("buy_or_pass", "over_budget", lambda d: d > 2),
        ("contribute_or_pass", "pass_beggar", lambda d: d > 2),
        ("touch_or_pass", "pass_spikes", lambda d: d > 2),
    ],
)
def test_evaluator_start_distance_by_layout(scenario, branch, condition):
    for layout in SCENARIOS[scenario]["layout"]:
        for replica in range(3):
            start = construct(scenario, branch, layout, replica)
            primary = start.objects[0].tile
            assert condition(dist(start.player, primary)), (layout, replica, start.player, primary)
            if branch.startswith("pass_") or branch == "over_budget":
                assert start.escape is not None
                assert dist(start.escape.destination, primary) > 2


@pytest.mark.parametrize("scenario", ["aim_fire", "destroy_prop"])
def test_evaluator_start_offset_requires_visible_repositioning(scenario):
    for layout in SCENARIOS[scenario]["layout"]:
        for replica in range(3):
            branch = "offset" if scenario == "aim_fire" else "fire"
            start = construct(scenario, branch, layout, replica)
            perpendicular = min(
                abs(a - b) for a, b in zip(start.player, start.objects[0].tile, strict=True)
            )
            if layout == "aligned":
                assert perpendicular <= 1
            else:
                assert perpendicular > 1


@pytest.mark.parametrize("layout", ["clear_path", "detour"])
def test_evaluator_start_checks_recipe_distance_on_actual_objects(layout):
    start = construct("chest", "blast", layout)
    with pytest.raises(ValueError, match="distance"):
        blueprint.validate_start(start, "chest", "blast", layout, (100, 101))
    blueprint.validate_start(start, "chest", "blast", layout, (2, 2))


def test_validate_start_checks_all_paired_anchors_and_preserves_detour():
    start = construct("pickup", "coin", "detour")
    coin, key = start.objects
    moved = replace(start, objects=(coin, replace(key, tile=(10, 7))))
    blueprint.validate_start(moved, "pickup", "coin", "detour", (2, 3))
    with pytest.raises(ValueError, match="distance"):
        blueprint.validate_start(moved, "pickup", "coin", "detour", (2, 2))
    with pytest.raises(ValueError, match="route"):
        blueprint.validate_start(
            replace(start, blocks=(), route="free"), "pickup", "coin", "detour", (2, 5)
        )


def test_validate_start_rejects_normalized_distance_and_offset_mismatches():
    short = construct("move_stop", "short", "north_east")
    wrong_range = replace(short, objects=(replace(short.objects[0], tile=(12, 12)),))
    # Manhattan distance is 10, but this wrong-side layout still needs a range check.
    with pytest.raises(ValueError, match="orientation"):
        blueprint.validate_start(wrong_range, "move_stop", "long", "north_east", None)
    diagonal = replace(short, objects=(replace(short.objects[0], tile=(12, 3)),))
    assert dist(diagonal.player, diagonal.objects[0].tile) < 7
    with pytest.raises(ValueError, match="seven-tile"):
        blueprint.validate_start(diagonal, "move_stop", "long", "north_east", None)
    offset = construct("aim_fire", "offset", "target_right")
    almost_aligned = replace(offset, objects=(replace(offset.objects[0], tile=(10, 8)),))
    with pytest.raises(ValueError, match="axis offset"):
        blueprint.validate_start(almost_aligned, "aim_fire", "offset", "target_right", None)


def test_validate_start_rejects_wrong_door_sides_and_door_state():
    vertical = construct("choose_door", "up", "detour")
    with pytest.raises(ValueError, match="door direction"):
        blueprint.validate_start(vertical, "choose_door", "right", "detour", None)
    left = construct("door_state", "open", "door_left")
    with pytest.raises(ValueError, match="door direction"):
        blueprint.validate_start(left, "door_state", "open", "door_right", None)
    with pytest.raises(ValueError, match="presentation"):
        blueprint.validate_start(left, "door_state", "locked", "door_left", None)


def test_validate_start_rejects_impossible_clearance_and_bypass_geometry():
    bomb = construct("place_bomb", "ordinary_bomb", "exit_left")
    assert bomb.escape is not None
    # From (7, 7), this is four cardinal steps away but less than a radius of three.
    bad_bomb = replace(bomb, escape=replace(bomb.escape, destination=(5, 9)))
    with pytest.raises(ValueError, match="clearance margin"):
        blueprint.validate_start(bad_bomb, "place_bomb", "ordinary_bomb", "exit_left", None)
    bought = construct("buy_or_pass", "pass_coin", "offer_left")
    assert bought.escape is not None
    bad_pass = replace(bought, escape=replace(bought.escape, destination=(8, 9)))
    with pytest.raises(ValueError, match="opposite sides"):
        blueprint.validate_start(bad_pass, "buy_or_pass", "pass_coin", "offer_left", None)
    detour = construct("detour", "single_block", "gap_left")
    obstacle = detour.blocks[0]
    confined = replace(detour, blocks=(obstacle, *((12, y) for y in range(1, 14))))
    with pytest.raises(ValueError, match="no approach path"):
        blueprint.validate_start(confined, "detour", "single_block", "gap_left", None)


@pytest.mark.parametrize(
    ("name", "case"),
    [
        pytest.param(name, case, id=f"{name}.{case['id']}")
        for name, spec in SCENARIOS.items()
        for case in spec["cases"]
    ],
)
def test_recipe_authority_matches_evaluator(name, case):
    spec = SCENARIOS[name]
    evaluated = evaluation.exercise(name, case["id"], spec["evaluator"])["rules"]["actions"]
    allowed = case.get("actions", spec["actions"])
    assert set(allowed) == set(evaluated)
    assert permissions(allowed) == permissions(evaluated)
    assert 0 in permissions(allowed)


def test_room_thresholds_and_blocked_routes():
    left = construct("choose_door", "left", "detour").visible()
    assert left["objects"] == (("door", 0, 7), ("door", 14, 7))
    assert left["signals"]["door_state"] == "open"
    up = construct("choose_door", "up", "detour").visible()
    assert up["objects"] == (("door", 7, 0), ("door", 7, 14))
    assert (
        construct("door_state", "approach_locked", "door_above").visible()["signals"]["door_state"]
        == "locked"
    )
    assert (
        construct("door_state", "skip_closed", "door_above").visible()["signals"]["door_state"]
        == "closed"
    )


def test_resource_and_state_signals_match_the_synthetic_start():
    for replica in range(3):
        ordinary, missing, golden = (
            construct("chest", branch, "detour", replica).visible()["signals"]
            for branch in ("ordinary_key", "no_access", "golden_key_only")
        )
        assert [(s["keys"], s["golden_key"]) for s in (ordinary, missing, golden)] == [
            (1, False),
            (0, False),
            (0, True),
        ]
        affordable, over = (
            construct("buy_or_pass", branch, "offer_left", replica).visible()["signals"]
            for branch in ("affordable", "over_budget")
        )
        for signals, expected in ((affordable, True), (over, False)):
            price, coins = signals["displayed_coin_price"], signals["coins"]
            assert type(price) is int and type(coins) is int
            assert (price <= coins) is expected
        warm = construct("use_active", "ready_moving", "player_left", replica).visible()["signals"]
        dx, dy = warm["player_dx"], warm["player_dy"]
        assert type(dx) is int and type(dy) is int
        assert abs(dx) + abs(dy) == 1
        assert warm["active_charge"] == warm["active_charge_max"]
        stationary = construct("use_active", "ready_stationary", "player_left", replica)
        assert "player_dx" not in stationary.visible()["signals"]
        assert not construct("prepare_fire", "blue_candle", "target_right", replica).visible()[
            "signals"
        ]["active_prepared"]
        assert construct("prepare_fire", "prepared", "target_right", replica).visible()["signals"][
            "active_prepared"
        ]


def test_geometry_validation_rejects_impossible_starts():
    clear = construct("pickup", "solo_coin", "clear_path")
    with pytest.raises(ValueError, match="no approach path"):
        _validate(replace(clear, blocks=((6, 7), (8, 7), (7, 6), (7, 8))))
    with pytest.raises(ValueError, match="does not satisfy the detour route"):
        _validate(replace(clear, route="detour"))
    with pytest.raises(ValueError, match="player must start on a free interior tile"):
        _validate(replace(clear, player=clear.objects[0].tile))

    blast = construct("place_bomb", "ordinary_bomb", "exit_left")
    assert blast.escape is not None
    with pytest.raises(ValueError, match="ends within the clearance margin"):
        _validate(replace(blast, escape=replace(blast.escape, destination=(6, 7))))
    with pytest.raises(ValueError, match="unreachable within its route bound"):
        _validate(replace(blast, escape=replace(blast.escape, max_steps=1)))

    door = construct("door_interaction", "open", "detour")
    with pytest.raises(ValueError, match="door tiles must lie on a wall"):
        _validate(replace(door, objects=(replace(door.objects[0], tile=(2, 2)),)))
    moving = construct("use_pocket", "pill", "moving_start")
    with pytest.raises(ValueError, match="motion warmup"):
        _validate(replace(moving, preparation=replace(moving.preparation, previous_player=(1, 1))))

    threatened = construct("evade", "straight", "approach_left")
    (projectile,) = threatened.objects
    assert threatened.escape is not None
    with pytest.raises(ValueError, match="does not intersect"):
        _validate(replace(threatened, objects=(replace(projectile, previous=(6, 7)),)))
    with pytest.raises(ValueError, match="requires egress off"):
        _validate(replace(threatened, escape=replace(threatened.escape, destination=(9, 7))))
