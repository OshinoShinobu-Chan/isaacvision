import json
import unittest
from copy import deepcopy

from isaacvision.controlled.capture.game import validate_scene
from isaacvision.controlled.planning.exposures import EXPOSURE_CURSES, EXPOSURE_STAGES
from isaacvision.controlled.planning.pickups import pickup_requests
from isaacvision.controlled.planning.recipe import _episode, _room_scene, _seed


def _actor(variant, subtype=0, animation=None):
    return {"id": [5, variant, subtype],
            "animation": animation or f"gfx/005.{variant:03d}.{subtype:03d}.anm2"}


def _visual(actors, *, textures=None, collisions=None, missing=()):
    animations = {}
    for actor in actors:
        name = actor.get("animation")
        if not isinstance(name, str) or not name:
            continue
        animations[name] = {
            "phases": [["Idle", 1]],
            "textures": list((textures or {}).get(name, [f"gfx/{name}.png"])),
        }
    result = {
        "actors": actors,
        "animations": animations,
        "missing": list(missing),
        "collisions": collisions or {},
        "upload_collisions": {},
    }
    return result


def _row():
    return {
        "type": 1, "variant": 2, "subtype": 0, "shape": 1,
        "destination": {"stage": "1", "room": "s.default.2", "config_stage_id": 0},
        "split": "train", "file": "s.default.stb", "index": 0,
        "layout_sha256": "a" * 64, "record_sha256": "b" * 64, "reason": "selected",
    }


def _validated(requests, base_seed=123):
    rows = []
    for i, (stage, commands, tick, tags) in enumerate(requests):
        scene = _room_scene(_row(), _seed(base_seed, "pickups", i), tick, commands)
        scene["stage"] = stage
        validate_scene(scene)
        rows.append(_episode(i, scene, tags, _row()))
    return rows


def _target(tags):
    values = [tag.removeprefix("目标 ") for tag in tags if tag.startswith("目标 ")]
    assert len(values) == 1
    return values[0]


def _exposure(tags):
    values = [tag for tag in tags if tag.startswith("曝光 ")]
    assert len(values) == 1
    return int(values[0].split()[1].split("/")[0])


def _by_reason(report):
    return {tuple(item["triple"]): item for item in report["exclusions"]}


class _PickupSelectionTests(unittest.TestCase):
    def test_selection_protocol_boundaries_and_report_reasons(self):
        actors = [
            _actor(10, 1), _actor(10, 9),  # normal and scared heart -> red_heart
            _actor(20, 7), _actor(40, 1), _actor(50, 0),
            _actor(110, 0), _actor(370, 0),
            _actor(100, 0),  # pedestal / collectible exposure handled elsewhere
            _actor(70, 1), _actor(70, 2049),  # pill appearances
            _actor(300, 0),  # card animation subtype
            _actor(350, 0),  # trinket
            _actor(380, 0), _actor(380, 10),  # 7.7 props, not 7.3/7.4
            _actor(150, 0),  # random shop-item selector placeholder
            _actor(40, 7),  # No evidence for excluding the configured actor.
            _actor(57, 0, animation="gfx/mega.anm2"),
            _actor(40, 3, animation="gfx/troll.anm2"),
            _actor(40, 2, animation="gfx/missing.anm2"),
            {"id": [5, 999, 0], "animation": None},
        ]
        visual = _visual(
            actors,
            textures={
                "gfx/mega.anm2": ["gfx/colliding.png"],
                "gfx/troll.anm2": ["gfx/colliding.png"],
                "gfx/missing.anm2": ["gfx/absent.png"],
            },
            collisions={"1x1:aaaaaaaa": ["gfx/colliding.png", "gfx/other.png"]},
            missing=["gfx/absent.png"],
        )
        before = deepcopy(visual)
        requests, report = pickup_requests(visual, 17)
        self.assertEqual(visual, before)
        candidates = report["candidates"]
        expected = [
            [5, 10, 1], [5, 10, 9], [5, 20, 7], [5, 40, 1],
            [5, 40, 3], [5, 40, 7], [5, 50, 0], [5, 57, 0], [5, 110, 0], [5, 370, 0],
        ]
        self.assertEqual(candidates, expected)
        self.assertEqual(len(requests), len(expected) * 16)
        self.assertEqual(report["status"], "planned_candidates_only")
        self.assertFalse(report["training_eligible"])
        self.assertEqual(report["per_identity"], 16)
        self.assertEqual(report["request_count"], len(requests))
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)

        exclusions = _by_reason(report)
        for triple in ((5, 100, 0), (5, 70, 1), (5, 70, 2049),
                       (5, 300, 0), (5, 350, 0)):
            self.assertEqual(exclusions[triple]["reason"], "exposures_implemented")
        for variant in (100, 300, 350):
            self.assertIn("random_placeholder", exclusions[(5, variant, 0)]["reasons"])
        for triple in ((5, 380, 0), (5, 380, 10), (5, 999, 0)):
            self.assertEqual(exclusions[triple]["reason"], "out_of_protocol")
        self.assertEqual(exclusions[(5, 150, 0)]["reason"], "random_placeholder")
        ambiguous = [item["triple"] for item in report["candidate_details"]
                     if item.get("colliding_textures")]
        self.assertEqual(ambiguous, [[5, 40, 3], [5, 57, 0]])
        self.assertEqual(exclusions[(5, 40, 2)]["reason"], "missing_texture")
        self.assertEqual([entry["triple"] for entry in report["gaps"]], [[5, 40, 6]])
        self.assertEqual(report["gaps"][0]["kind"], "bomb")
        self.assertEqual(report["gaps"][0]["subtype"], "golden_troll_bomb")
        self.assertEqual(report["gaps"][0]["reason"], "missing_actor_configuration")
        self.assertEqual(report["gap_count"], 1)
        self.assertEqual(report["excluded_count"], len(exclusions))

    def test_missing_candidate_animation_is_rejected(self):
        visual = _visual([_actor(10, 1)])
        visual["animations"].pop("gfx/005.010.001.anm2")
        with self.assertRaises(ValueError):
            pickup_requests(visual, 1)

    def test_malformed_visual_and_seed_are_rejected(self):
        valid = _visual([_actor(10, 1)])
        bad_visuals = [
            None, {}, {"actors": [], "animations": {}},
            {"actors": [_actor(10, 1)], "animations": None},
            {"actors": [{"id": [5, 10, 1]}], "animations": {}},
            _visual([_actor(10, 1), _actor(10, 1)]),
            _visual([{"id": [5, 10], "animation": "gfx/a.anm2"}]),
            _visual([{"id": [5, True, 0], "animation": "gfx/a.anm2"}]),
            {**valid, "missing": "gfx/absent.png"},
            {**valid, "collisions": []},
        ]
        for visual in bad_visuals:
            with self.subTest(visual=visual), self.assertRaises(ValueError):
                pickup_requests(visual, 1)
        for seed in (True, 1.0, "1", None):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                pickup_requests(valid, seed)
        with self.assertRaises(ValueError):
            pickup_requests(_visual([_actor(380, 0)]), 1)


class _PickupRequestTests(unittest.TestCase):
    def test_chest_actor_configuration_is_separate_from_concrete_spawn(self):
        actors = [_actor(n) for n in (50, 51, 52, 53, 54, 55, 56, 57, 58, 60, 340, 360, 390)]
        requests, report = pickup_requests(_visual(actors), 71)
        for item in report["candidate_details"]:
            _, variant, zero = item["triple"]
            self.assertEqual(zero, 0)
            self.assertEqual(item["spawn_triple"], [5, variant, {53: 2, 340: 0}.get(variant, 1)])
        for _, commands, _, tags in requests:
            for command in commands[1:]:
                _, v, s = map(int, command.split()[1].split("."))
                self.assertEqual(s, {53: 2, 340: 0}.get(v, 1))
            self.assertTrue(_target(tags).endswith(".0"))
        self.assertEqual(report["mixed_fallback_requests"], 2 * len(actors))

    def test_shovel_always_initializes_with_subtype_550(self):
        requests, report = pickup_requests(_visual([_actor(110)]), 71)
        self.assertEqual(report["candidates"], [[5, 110, 0]])
        self.assertTrue(all(c.startswith("spawn 5.110.550 ") for _, commands, _, _ in requests
                            for c in commands[1:]))

    def test_single_family_or_single_identity_does_not_claim_mixed_arrangements(self):
        for actors in ([_actor(10, 1)], [_actor(10, 1), _actor(10, 2)]):
            requests, report = pickup_requests(_visual(actors), 71)
            self.assertEqual(report["mixed_fallback_requests"], 2 * len(actors))
            self.assertEqual(report["primary_reuse_requests"], 4 if len(actors) == 1 else 0)
            for _, _, _, tags in requests:
                self.assertFalse(any(t.startswith("混合") for t in tags))
                if _exposure(tags) >= 15:
                    self.assertTrue(any("回退" in t for t in tags))

    def test_sixteen_phases_ticks_controls_and_near_neighbor_pairs(self):
        visual = _visual([_actor(10, 1), _actor(20, 7), _actor(50, 0), _actor(370, 0)])
        requests, report = pickup_requests(visual, 19)
        self.assertEqual(len(requests), 4 * 16)
        self.assertEqual(len(report["candidates"]), 4)
        rows = _validated(requests)
        self.assertEqual(len({row["episode_id"] for row in rows}), len(rows))

        grouped = {}
        for stage, commands, tick, tags in requests:
            grouped.setdefault(_target(tags), []).append((stage, commands, tick, tags))
        self.assertEqual(set(grouped), {"5.10.1", "5.20.7", "5.50.0", "5.370.0"})
        for triple, scenes in grouped.items():
            self.assertEqual([_exposure(tags) for *_, tags in scenes], list(range(1, 17)))
            self.assertEqual(len({tick for _, _, tick, _ in scenes}), 16)
            for round_no, (stage, commands, tick, tags) in enumerate(scenes):
                self.assertTrue(0 <= tick <= 600)
                self.assertTrue(all(type(tag) is str and tag.isprintable()
                                    and 1 <= len(tag) <= 96 for tag in tags))
                self.assertLessEqual(len(tags), 32)
                self.assertTrue(all(command.startswith(("spawn ", "curse "))
                                    for command in commands))
                spawns = [c for c in commands if c.startswith("spawn ")]
                curses = [c for c in commands if c.startswith("curse ")]
                self.assertEqual(len(curses), 1)
                self.assertIn(int(curses[0].split()[1]), EXPOSURE_CURSES)
                if round_no < 4:
                    self.assertIn("清晰对照", tags)
                    self.assertEqual(stage, "1")
                    self.assertEqual(curses[0], "curse 0")
                    self.assertEqual(len(spawns), 1)
                elif round_no < 12:
                    self.assertIn("背景与诅咒", tags)
                    self.assertEqual(len(spawns), 1)
                    self.assertIn(stage, EXPOSURE_STAGES)
                    self.assertEqual(f"关卡 {stage}", tags[2])
                    self.assertEqual(f"诅咒 {int(curses[0].split()[1])}", tags[3])
                else:
                    self.assertIn("近邻与遮挡", tags)
                    self.assertEqual(len(spawns), 2)
                    companion = next(tag.removeprefix("同伴 ") for tag in tags
                                     if tag.startswith("同伴 "))
                    self.assertIn(f"目标 {triple}", tags)
                    companion_triple = tuple(map(int, companion.split(".")))
                    self.assertNotEqual(companion_triple, (5, *map(int, triple.split(".")[1:])))
                    if round_no in (12, 14):
                        velocities = [tuple(map(int, spawn.split()[4:6]))
                                      for spawn in spawns]
                        self.assertEqual(sum(velocity[0] for velocity in velocities), 0)
                        self.assertTrue(all(velocity[0] != 0 for velocity in velocities))
                    else:
                        self.assertTrue(all(len(spawn.split()) == 4 for spawn in spawns))
                    if round_no >= 14:
                        self.assertNotEqual(companion.split(".")[1], triple.split(".")[1])

            stages = {stage for stage, *_ in scenes[4:12]}
            curses = {int(commands[0].split()[1]) for _, commands, _, _ in scenes[4:12]}
            self.assertEqual(stages, set(EXPOSURE_STAGES))
            self.assertEqual(curses, set(EXPOSURE_CURSES))

    def test_reproducible_seeded_order_and_companion_identity(self):
        actors = [_actor(10, 1), _actor(20, 7), _actor(40, 1), _actor(50, 0), _actor(370, 0)]
        visual = _visual(actors)
        a = pickup_requests(visual, 12345)
        b = pickup_requests(_visual(list(reversed(actors))), 12345)
        c = pickup_requests(visual, 54321)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        requests, report = a
        first_segments = [
            [_target(tags) for _, _, _, tags in requests[i * 16:(i + 1) * 16]]
            for i in range(len(actors))
        ]
        self.assertTrue(all(segment == [segment[0]] * 16 for segment in first_segments))
        self.assertEqual({segment[0] for segment in first_segments},
                         {"5.10.1", "5.20.7", "5.40.1", "5.50.0", "5.370.0"})
        self.assertEqual([tuple(v) for v in report["identity_order"]],
                         [tuple(map(int, segment[0].split("."))) for segment in first_segments])
