"""Behavior checks for goto room award seeds, initial shop stock and discounts."""

import unittest
from copy import deepcopy

from isaacvision.controlled.capture.room_seeds import check_room_seeds

SEED = 776620146
SHOP = [5, 150, 0, 1065353216]
OTHER = [4, 0, 0, 1065353216]


def _point(*entries):
    return [0, 0, [list(entry) for entry in entries]]


def _guaranteed(count):
    return [_point(SHOP) for _ in range(count)]


def _fixture(*, seed=SEED, kind=14, subtype=0, points=None, setup=(1, 4),
             award_seed=3275091106, room="d.1"):
    if points is None:
        points = _guaranteed(1)
    config = [kind, 3, subtype, 1, 13, 7, 1, 1065353216, 15, points]
    scene = {"seed": seed, "room": room, "tick": 5}
    obs = {
        "seed": seed,
        "spawn_seed": seed,
        "decoration_seed": seed + 1,
        "room_index": -3,
        "frame": 80,
        "room_frame": 20,
        "tick": 5,
        "difficulty": 0,
        "greedy": False,
        "type": kind,
        "subtype": subtype,
        "room_config": config,
        "award_seed": award_seed,
    }
    if setup is not None:
        obs["shop_setup"] = list(setup) if isinstance(setup, tuple) else setup
    return scene, obs


def _with_points(points):
    scene, obs = _fixture(setup=None, award_seed=SEED + 2)
    obs["room_config"][9] = points
    return scene, obs


class _RoomSeedTests(unittest.TestCase):
    def test_goto_cannot_attest_a_zero_decoration_roll(self):
        scene, obs = _fixture(room="d.36", seed=2, kind=1, points=[], setup=None, award_seed=4)
        with self.assertRaisesRegex(ValueError, "zero decoration RNG"):
            check_room_seeds(scene, obs)

    def test_measured_goto_stock_readbacks_and_cursor_wrap(self):
        cases = (
            # room, seed, type, subtype, stock points, setup, final award seed
            ("s.shop.1", 776620146, 2, 1, 3, (3, 3), 3500524191),
            ("s.shop.7", 776620146, 2, 100, 4, (4, 3), 1404368531),
            ("s.shop.11", 776620146, 2, 104, 8, (0, 3), 1404368531),
            # Nine goods wrap the eight-entry cursor back to one.
            ("s.shop.12", 776620146, 2, 110, 9, (1, 3), 1404368531),
            ("s.devil.3", 776620146, 14, 0, 1, (1, 4), 3275091106),
            ("s.angel.40", 776620146, 15, 1, 3, (3, 5), 3299648021),
            ("s.blackmarket.0", 776620146, 22, 0, 5, (5, 4), 3275091106),
            ("s.shop.1", 776620138, 2, 1, 3, (3, -1), 3189518589),
            ("s.shop.7", 776620138, 2, 100, 4, (4, -1), 1560252612),
            ("s.devil.3", 776620145, 14, 0, 1, (1, -1), 1605526212),
        )
        for room, seed, kind, subtype, count, setup, award in cases:
            with self.subTest(room=room, seed=seed):
                scene, obs = _fixture(
                    seed=seed, kind=kind, subtype=subtype, points=_guaranteed(count),
                    setup=setup, award_seed=award, room=room,
                )
                check_room_seeds(scene, obs)

    def test_no_stock_room_keeps_pending_award_seed(self):
        for points in ([], [_point(OTHER)]):
            with self.subTest(points=points):
                scene, obs = _fixture(
                    points=points, setup=None, award_seed=SEED + 2, room="s.devil.5",
                )
                check_room_seeds(scene, obs)
                obs["award_seed"] = SEED
                with self.assertRaisesRegex(ValueError, "unexpected room award seed"):
                    check_room_seeds(scene, obs)

    def test_non_goto_observation_skips_room_checks_but_forbids_stock(self):
        scene = {"seed": SEED, "room": None}
        check_room_seeds(scene, {})
        for value in (None, [0, -1], [1, 4]):
            with self.subTest(value=value), self.assertRaisesRegex(
                    ValueError, "unexpected goto stock outside a destination"):
                check_room_seeds(scene, {"shop_setup": value})

    def test_fixed_goto_seed_mode_and_transition_fields_are_enforced(self):
        for key, value in (
            ("seed", SEED + 1), ("seed", True), ("spawn_seed", SEED + 1),
            ("spawn_seed", None), ("decoration_seed", SEED),
            ("decoration_seed", SEED + 1.0), ("room_index", -2),
            ("room_index", False), ("difficulty", 1), ("difficulty", False),
            ("greedy", True), ("greedy", 0), ("greedy", None),
            ("tick", 0), ("frame", 81), ("room_frame", 19), ("room_frame", 20.0),
        ):
            scene, obs = _fixture()
            obs[key] = value
            with self.subTest(key=key, value=value), self.assertRaisesRegex(
                    ValueError, "goto seed or mode mismatch"):
                check_room_seeds(scene, obs)
        for key in ("seed", "spawn_seed", "decoration_seed", "room_index",
                    "difficulty", "greedy"):
            scene, obs = _fixture()
            del obs[key]
            with self.subTest(missing=key), self.assertRaisesRegex(
                    ValueError, "goto seed or mode mismatch"):
                check_room_seeds(scene, obs)

    def test_room_configuration_identity_and_shape_are_enforced(self):
        for mutate in (
            lambda obs: obs.pop("room_config"),
            lambda obs: obs.update(room_config=None),
            lambda obs: obs.update(room_config=tuple(obs["room_config"])),
            lambda obs: obs["room_config"].pop(),
            lambda obs: obs["room_config"].append(0),
            lambda obs: obs["room_config"].__setitem__(0, obs["type"] + 1),
            lambda obs: obs["room_config"].__setitem__(2, obs["subtype"] + 1),
            lambda obs: obs["room_config"].__setitem__(0, True),
            lambda obs: obs["room_config"].__setitem__(2, 1.0),
            lambda obs: obs.__setitem__("type", True),
            lambda obs: obs.__setitem__("subtype", "0"),
            lambda obs: obs.pop("type"),
            lambda obs: obs.pop("subtype"),
        ):
            scene, obs = _fixture()
            mutate(obs)
            with self.subTest(obs=obs), self.assertRaisesRegex(
                    ValueError, "invalid room configuration"):
                check_room_seeds(scene, obs)

    def test_corrupt_spawn_points_and_candidates_are_rejected(self):
        for points, message in (
            (None, "invalid room spawn points"),
            ("points", "invalid room spawn points"),
            (tuple(_guaranteed(1)), "invalid room spawn points"),
            ({"points": []}, "invalid room spawn points"),
            ([_point(OTHER)] * 1025, "invalid room spawn points"),
            (["point"], "invalid room spawn point"),
            ([[0, 0]], "invalid room spawn point"),
            ([[0, 0, [SHOP], 1]], "invalid room spawn point"),
            ([[0, 0, "entries"]], "invalid room spawn point"),
            ([[0, 0, []]], "invalid room spawn point"),
            ([[True, 0, [OTHER]]], "invalid room spawn point"),
            ([[0, 0, [OTHER] * 256]], "invalid room spawn point"),
            ([[0, 0, ["entry"]]], "invalid room spawn candidate"),
            ([[0, 0, [[5, 150, 0]]]], "invalid room spawn candidate"),
            ([[0, 0, [[5, 150, 0, 0, 0]]]], "invalid room spawn candidate"),
            ([[0, 0, [[True, 150, 0, 0]]]], "invalid room spawn candidate"),
            ([[0, 0, [[5, 150.0, 0, 0]]]], "invalid room spawn candidate"),
            ([[0, 0, [[5, 150, "0", 0]]]], "invalid room spawn candidate"),
            ([[0, 0, [[5, 150, 0, None]]]], "invalid room spawn candidate"),
            ([_point([5, 150, 0, 0x7fc00000])], "invalid room spawn candidate"),
            ([_point([5, 150, 0, 0xff800000])], "invalid room spawn candidate"),
            ([_point([5, 150, 0, 0])], "invalid room spawn candidate"),
            ([_point([5, 150, 0, -2])], "invalid room spawn candidate"),
            ([_point([5, 150, 65536, 1065353216])], "invalid room spawn candidate"),
        ):
            with self.subTest(points=points), self.assertRaisesRegex(
                    ValueError, f"^{message}$"):
                check_room_seeds(*_with_points(points))

    def test_spawn_structure_limits_accept_inclusive_boundaries(self):
        check_room_seeds(*_with_points([_point(OTHER)] * 1024))
        check_room_seeds(*_with_points([_point(*([OTHER] * 255))]))

    def test_seed_selects_the_actual_weighted_pickup_even_when_stock_is_optional(self):
        # Cellar d.969: the 14th point is a five-way draw. All the preceding
        # singletons consume spawn rolls too. These are live seed readbacks.
        point = _point(*([5, variant, 0, 1045220557] for variant in (150, 20, 69, 70, 100)))
        points = [_point(OTHER)] * 13 + [point]
        for seed, setup, award in ((776620135, (1, 2), 985889288),
                                   (776620136, (1, 3), 4103566395),
                                   (776620146, None, 776620148)):
            scene, obs = _fixture(seed=seed, kind=1, points=points, setup=setup, award_seed=award)
            check_room_seeds(scene, obs)
            if setup:
                del obs["shop_setup"]
                obs["award_seed"] = seed + 2
            else:
                obs.update(shop_setup=[1, 3], award_seed=3500524191)
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                check_room_seeds(scene, obs)

    def test_same_award_roll_does_not_authorize_another_weighted_stock_cursor(self):
        # s.devil.24: two fixed pickups and two of five last-point choices.
        point = _point(*([5, variant, 0, 1045220557] for variant in (150, 150, 360)),
                       [5, 69, 2, 1045220557], [6, 5, 0, 1045220557])
        points = [_point(OTHER)] * 7 + _guaranteed(2) + [point]
        for seed, count, discount, award in ((776620146, 3, 4, 3275091106),
                                             (776620145, 2, -1, 1605526212)):
            scene, obs = _fixture(seed=seed, points=points, setup=(count, discount), award_seed=award)
            check_room_seeds(scene, obs)
            for cursor in (-1, 0, 1, 5 - count, 8, 10):
                with self.subTest(seed=seed, cursor=cursor), self.assertRaisesRegex(
                        ValueError, "unverified room stock cursor"):
                    check_room_seeds(scene, obs | {"shop_setup": [cursor, discount]})

    def test_setup_shape_cursor_and_discount_mismatches_are_rejected(self):
        scene, obs = _fixture()
        check_room_seeds(scene, obs)
        for setup in ((1,), (1, 4, 0), (1, True), (True, 4), (1.0, 4),
                      (1, "4"), {1: 4}):
            bad = deepcopy(obs)
            bad["shop_setup"] = setup
            with self.subTest(setup=setup), self.assertRaisesRegex(
                    ValueError, "unverified room stock cursor"):
                check_room_seeds(scene, bad)
        for discount in (-2, 0, 3, 5):
            bad = deepcopy(obs)
            bad["shop_setup"] = [1, discount]
            with self.subTest(discount=discount), self.assertRaisesRegex(
                    ValueError, "unexpected room stock discount"):
                check_room_seeds(scene, bad)
        for award in (SEED + 2, 3500524191, SEED + 3, True, None):
            bad = deepcopy(obs)
            bad["award_seed"] = award
            with self.subTest(award=award), self.assertRaisesRegex(
                    ValueError, "unexpected room award seed"):
                check_room_seeds(scene, bad)

    def test_no_stock_room_rejects_any_shop_setup(self):
        scene, obs = _fixture(points=[_point(OTHER)], setup=(0, 4), award_seed=SEED + 2)
        with self.assertRaisesRegex(ValueError, "unverified room stock cursor"):
            check_room_seeds(scene, obs)

    def test_generic_fresh_save_types_share_reward_roll(self):
        # FUN_007cf800:454-554 covers fresh non-Greed rooms without upgrades.
        for kind in (1, 3, 9):
            scene, obs = _fixture(
                kind=kind, subtype=0, points=_guaranteed(1), setup=(1, 3),
                award_seed=3500524191,
            )
            with self.subTest(kind=kind):
                check_room_seeds(scene, obs)

    def test_shop_subtype_range_and_slot_width(self):
        # Seed 1 distinguishes the subtype 100-119 modulo-eight discount from
        # the other fresh shop branch; both outcomes follow FUN_007cf800:217-298.
        for subtype, award, discount in (
            (99, 3461615155, 1), (100, 649023951, 7),
            (119, 649023951, 7), (120, 3461615155, 1),
        ):
            scene, obs = _fixture(
                seed=1, kind=2, subtype=subtype, points=_guaranteed(1),
                setup=(1, discount), award_seed=award,
            )
            with self.subTest(subtype=subtype):
                check_room_seeds(scene, obs)

    def test_unsupported_stock_types_fail_only_with_initialization(self):
        for kind in (0, 4, 13, 16, 29):
            scene, obs = _fixture(kind=kind, points=_guaranteed(1), setup=(1, 0),
                                  award_seed=SEED + 2)
            with self.subTest(kind=kind), self.assertRaisesRegex(
                    ValueError, "unsupported room stock initialization"):
                check_room_seeds(scene, obs)
        scene, obs = _fixture(kind=4, points=[_point(OTHER)], setup=None,
                              award_seed=SEED + 2)
        check_room_seeds(scene, obs)
