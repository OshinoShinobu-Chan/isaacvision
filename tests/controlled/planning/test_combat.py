import unittest

from isaacvision.controlled.capture.game import validate_scene
from isaacvision.controlled.planning.combat import combat_scenes
from isaacvision.controlled.planning.recipe import _episode, _room_scene, _seed


def _actor(kind, variant, subtype=0, animation="gfx/test.anm2"):
    return {"id": [kind, variant, subtype], "animation": animation}


def _visual(actors, animations=("gfx/test.anm2",)):
    return {"actors": actors, "animations": {name: {} for name in animations}}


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
        scene = _room_scene(_row(), _seed(base_seed, "combat", i), tick, commands)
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


class _CombatSceneTests(unittest.TestCase):
    def test_selection_skips_unconfigured_exclusion_and_missing_unrelated(self):
        actors = [
            _actor(2, 0), _actor(2, 50, animation="gfx/two.anm2"),
            _actor(4, 0), _actor(4, 20, animation="gfx/two.anm2"),
            _actor(9, 0), _actor(9, 9, animation="gfx/two.anm2"),
            _actor(9, 11), _actor(9, 16, animation="gfx/two.anm2"),
            _actor(9, 10),  # explicitly excluded triple
            {"id": [5, 1, 0], "animation": None},  # unrelated missing reference
        ]
        visual = _visual(actors, ("gfx/test.anm2", "gfx/two.anm2"))
        requests = list(combat_scenes(visual, 7))
        self.assertEqual(len(requests), 8 * 16)
        expected = {
            "2.0.0", "2.50.0", "4.0.0", "4.20.0",
            "9.0.0", "9.9.0", "9.11.0", "9.16.0",
        }
        self.assertEqual({_target(tags) for _, _, _, tags in requests}, expected)
        for triple in expected:
            rounds = [_exposure(tags) for _, _, _, tags in requests
                      if _target(tags) == triple]
            self.assertEqual(rounds, list(range(1, 17)))
        self.assertFalse(any("spawn 9.10." in command
                             for _, commands, _, _ in requests for command in commands))
        _validated(requests)

    def test_phases_controls_ticks_renders_and_pairs(self):
        visual = _visual([_actor(2, 0), _actor(4, 5), _actor(9, 11)])
        requests = list(combat_scenes(visual, 19))
        self.assertEqual(len(requests), 48)
        rows = _validated(requests)
        self.assertEqual(len({row["episode_id"] for row in rows}), 48)

        by_target = {}
        for (stage, commands, tick, tags) in requests:
            by_target.setdefault(_target(tags), []).append((stage, commands, tick, tags))
        for triple, scenes in by_target.items():
            self.assertEqual([_exposure(tags) for *_, tags in scenes], list(range(1, 17)))
            for round_no, (stage, commands, tick, tags) in enumerate(scenes):
                self.assertTrue(0 <= tick <= 600)
                self.assertTrue(all(type(tag) is str and tag.isprintable()
                                    and 1 <= len(tag) <= 96 for tag in tags))
                self.assertLessEqual(len(tags), 32)
                self.assertTrue(all(command.startswith(("spawn ", "curse ", "render "))
                                    for command in commands))
                spawns = [command for command in commands if command.startswith("spawn ")]
                curses = [command for command in commands if command.startswith("curse ")]
                renders = [command for command in commands if command.startswith("render ")]
                self.assertEqual(len(curses), 1)
                self.assertEqual(len(renders), 1)
                self.assertIn(int(renders[0].split()[1]), (1, 2))
                if round_no < 4:
                    self.assertIn("清晰对照", tags)
                    self.assertEqual(stage, "1")
                    self.assertEqual(curses[0], "curse 0")
                    self.assertEqual(len(spawns), 1)
                elif round_no < 12:
                    self.assertIn("背景与诅咒", tags)
                    self.assertEqual(len(spawns), 1)
                    self.assertEqual(f"关卡 {stage}", tags[2])
                    self.assertEqual(curses[0], f"curse {tags[3].split()[1]}")
                else:
                    self.assertIn("近邻与遮挡", tags)
                    self.assertIn(("成对交叉", "成对近邻", "混合交叉", "混合近邻")[round_no - 12],
                                  tags)
                    self.assertEqual(len(spawns), 2)
                    self.assertIn("同伴 ", " ".join(tags))
                    if round_no in (12, 14):
                        velocities = [tuple(map(int, spawn.split()[4:6]))
                                      for spawn in spawns]
                        self.assertEqual(sum(velocity[0] for velocity in velocities), 0)
                        self.assertTrue(all(velocity[0] != 0 for velocity in velocities))
                    else:
                        self.assertTrue(all(len(spawn.split()) == 4 for spawn in spawns))
                    if round_no >= 14:
                        companion = next(tag.removeprefix("同伴 ") for tag in tags
                                         if tag.startswith("同伴 "))
                        self.assertNotEqual(companion.split(".")[0], triple.split(".")[0])
            self.assertEqual({rounds[2] for rounds in scenes}, {0, 1, 2, 3, 4, 6, 8, 12, 16, 24})
            self.assertEqual({scenes[i][1][-1] for i in range(16)}, {"render 1", "render 2"})
            for tick in (8, 16):
                selected = [scenes[i][1][-1] for i in range(16) if scenes[i][2] == tick]
                self.assertEqual(set(selected), {"render 1", "render 2"})
            stages = {stage for stage, *_ in scenes[4:12]}
            curses = {int(commands[0].split()[1]) for _, commands, _, _ in scenes[4:12]}
            self.assertEqual(stages, {"1", "1a", "3", "1c"})
            self.assertEqual(curses, {0, 1, 4, 8, 32})

    def test_reproducible_seeded_order_and_pairing(self):
        actors = [_actor(2, 0), _actor(2, 1), _actor(4, 0), _actor(9, 11), _actor(9, 12)]
        visual = _visual(actors)
        a = list(combat_scenes(visual, 12345))
        b = list(combat_scenes(_visual(list(reversed(actors))), 12345))
        c = list(combat_scenes(visual, 54321))
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertEqual(len(a), 5 * 16)
        first_segments = [[_target(tags) for _, _, _, tags in a[i * 16:(i + 1) * 16]]
                          for i in range(5)]
        self.assertTrue(all(segment == [segment[0]] * 16 for segment in first_segments))
        self.assertEqual({segment[0] for segment in first_segments},
                         {"2.0.0", "2.1.0", "4.0.0", "9.11.0", "9.12.0"})

    def test_fallbacks_are_disclosed_without_mixed_label(self):
        same_kind = _visual([_actor(2, 0), _actor(2, 1)])
        requests = list(combat_scenes(same_kind, 7))
        for index in range(2):
            paired = requests[index * 16 + 12:index * 16 + 16]
            for fallback_index in (2, 3):
                _, _, _, tags = paired[fallback_index]
                self.assertTrue(any("回退" in tag for tag in tags))
                self.assertFalse(any("混合" in tag for tag in tags))
            for normal_index in (0, 1):
                _, _, _, tags = paired[normal_index]
                self.assertFalse(any("回退" in tag for tag in tags))

        single = _visual([_actor(4, 5)])
        requests = list(combat_scenes(single, 7))
        self.assertEqual(len(requests), 16)
        for index in range(12, 16):
            _, commands, _, tags = requests[index]
            self.assertTrue(any("回退" in tag for tag in tags))
            self.assertTrue(any("单候选自复用" in tag for tag in tags))
            if index >= 14:
                self.assertFalse(any("混合" in tag for tag in tags))
            spawns = [command for command in commands if command.startswith("spawn ")]
            self.assertEqual(len(spawns), 2)
            self.assertEqual(spawns[0].split()[1], spawns[1].split()[1])
        _validated(requests)

        normal = _visual([_actor(2, 0), _actor(4, 5), _actor(9, 11)])
        requests = list(combat_scenes(normal, 19))
        for index in range(3):
            _, _, _, tags = requests[index * 16 + 14]
            self.assertIn("混合交叉", tags)
            self.assertFalse(any("回退" in tag for tag in tags))
            _, _, _, tags = requests[index * 16 + 15]
            self.assertIn("混合近邻", tags)
            self.assertFalse(any("回退" in tag for tag in tags))

    def test_rejects_missing_duplicate_and_missing_reference(self):
        bad_visuals = [
            None,
            {},
            {"actors": [], "animations": {}},
            {"actors": [_actor(2, 0)], "animations": None},
            {"actors": [{"id": [2, 0, 0]}], "animations": {"gfx/test.anm2": {}}},
            _visual([_actor(2, 0), _actor(2, 0)]),
            _visual([_actor(2, 0, animation=None)]),
            _visual([_actor(4, 1, animation="gfx/absent.anm2")]),
            _visual([_actor(2, -1)]),
            _visual([_actor(2, 51)]),
            _visual([_actor(4, 21)]),
            _visual([_actor(9, 10, subtype=1)]),
            _visual([_actor(9, 17)]),
            _visual([_actor(2, 0, subtype=1)]),
        ]
        for visual in bad_visuals:
            with self.subTest(visual=visual), self.assertRaises(ValueError):
                list(combat_scenes(visual, 1))
        with self.assertRaises(ValueError):
            list(combat_scenes(_visual([_actor(2, 0)]), True))

    def test_full_configured_domain_scene_count(self):
        visual = _visual([_actor(kind, variant) for kind, count in ((2, 51), (4, 21), (9, 17))
                          for variant in range(count)])
        requests = list(combat_scenes(visual, 1234567))
        self.assertEqual(len(requests), 88 * 16)
        targets = {}
        for _, commands, _, tags in requests:
            triple = _target(tags)
            targets[triple] = targets.get(triple, 0) + 1
            self.assertTrue(all("9.10." not in command for command in commands))
        self.assertEqual(len(targets), 88)
        self.assertEqual(set(targets.values()), {16})
        self.assertEqual(sum(triple.startswith("2.") for triple in targets), 51)
        self.assertEqual(sum(triple.startswith("4.") for triple in targets), 21)
        self.assertEqual(sum(triple.startswith("9.") for triple in targets), 16)
        _validated(requests, 1234567)
