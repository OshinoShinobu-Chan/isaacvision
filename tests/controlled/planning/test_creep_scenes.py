import json
import os
import unittest
from pathlib import Path

from isaacvision.controlled.capture.game import validate_scene
from isaacvision.controlled.planning.creep_scenes import creep_requests
from isaacvision.controlled.planning.exposures import EXPOSURE_CURSES, EXPOSURE_STAGES
from isaacvision.controlled.planning.recipe import _episode, _room_scene, _seed

_VISUAL_ENV = os.environ.get("IV_TEST_VISUAL")
_VISUAL = Path(_VISUAL_ENV) if _VISUAL_ENV else None
_EXPECTED_EFFECTS = {
    22, 46, 54, 23, 53, 24, 32, 78, 25, 44, 90,
    26, 45, 92, 56, 94, 155, 168, 195, 37, 169,
}
_TICKS = (0, 1, 2, 4, 1, 2, 3, 6, 8, 12, 16, 24, 4, 8, 12, 20)


def _actor(kind, variant, subtype=0, animation="gfx/test.anm2"):
    return {"id": [kind, variant, subtype], "animation": animation}


def _visual(actors, animations):
    return {"actors": actors, "animations": {name: {} for name in animations}}


def _inventory():
    actors = [
        _actor(1000, 22, animation="gfx/misleading_green_name.anm2"),
        _actor(1000, 46, animation="gfx/misleading_green_name.anm2"),
        _actor(1000, 23, animation="gfx/green.anm2"),
        _actor(1000, 37, animation="gfx/blue.anm2"),
        _actor(1000, 169, animation="gfx/static.anm2"),
        _actor(1000, 22, subtype=1, animation="gfx/ignored_subtype.anm2"),
        _actor(1000, 999, animation="gfx/uncited_effect.anm2"),
        _actor(5, 50, animation="gfx/chest.anm2"),
        {"id": [9001, 1, 0], "animation": None},
    ]
    animations = (
        "gfx/misleading_green_name.anm2", "gfx/green.anm2", "gfx/blue.anm2",
        "gfx/static.anm2", "gfx/ignored_subtype.anm2", "gfx/uncited_effect.anm2",
        "gfx/chest.anm2",
    )
    return _visual(actors, animations)


def _row():
    return {
        "type": 1, "variant": 2, "subtype": 0, "shape": 1,
        "destination": {"stage": "1", "room": "s.default.2", "config_stage_id": 0},
        "split": "train", "file": "s.default.stb", "index": 0,
        "layout_sha256": "a" * 64, "record_sha256": "b" * 64, "reason": "selected",
    }


def _validated(requests, base_seed=123, domain="creep"):
    rows = []
    for i, (stage, commands, tick, tags) in enumerate(requests):
        scene = _room_scene(_row(), _seed(base_seed, domain, i), tick, commands)
        scene["stage"] = stage
        validate_scene(scene)
        rows.append(_episode(i, scene, tags, _row()))
    return rows


def _effect(tags):
    values = [tag.split()[1] for tag in tags if tag.startswith("Effect ")]
    assert len(values) == 1
    return values[0]


def _round(tags):
    values = [tag for tag in tags if tag.startswith("轮次 ")]
    assert len(values) == 1
    return int(values[0].split()[1].split("/")[0])


def _spawns(commands):
    return [command for command in commands if command.startswith("spawn ")]


class _CreepSceneTests(unittest.TestCase):
    def test_selection_phases_ticks_and_reproducibility(self):
        visual = _inventory()
        requests, report = creep_requests(visual, 7)
        self.assertEqual(len(requests), 5 * 16)
        self.assertFalse(report["certification"])
        self.assertTrue(report["diagnostic_only"])
        self.assertFalse(report["training_eligible"])
        self.assertEqual(report["status"], "planned_effect_requests_only")
        self.assertEqual(
            [item["effect"] for item in report["candidate_sources"]],
            [22, 23, 37, 46, 169],
        )
        by_effect = {
            item["effect"]: item["schema_kind_reference"]
            for item in report["candidate_sources"]
        }
        self.assertEqual(by_effect[22], "red")
        self.assertEqual(by_effect[37], "blue")
        self.assertEqual(by_effect[169], "static")
        self.assertEqual(report["occluder_candidate"]["triple"], [5, 50, 0])
        self.assertEqual(report["occluder_candidate"]["spawn_triple"], [5, 50, 1])
        counts = report["counts"]
        self.assertEqual(counts["schema_effect_references"], 21)
        self.assertEqual(counts["requested_sources"], 5)
        self.assertEqual(counts["missing_actor_sources"], 16)
        self.assertEqual(counts["missing_animation_sources"], 0)
        self.assertEqual(counts["unverified_reference_gaps"], 5)
        self.assertEqual(counts["requests"], 80)
        self.assertEqual(counts["clear_baseline_requests"], 20)
        self.assertEqual(counts["background_curse_requests"], 40)
        self.assertEqual(counts["joint_ablation_requests"], 10)
        self.assertEqual(counts["mixed_color_requests"], 5)
        self.assertEqual(counts["mixed_color_fallback_requests"], 0)
        self.assertEqual(counts["occlusion_control_requests"], 5)
        self.assertEqual(counts["occlusion_fallback_requests"], 0)
        self.assertEqual(
            counts["clear_baseline_requests"]
            + counts["background_curse_requests"]
            + counts["joint_ablation_requests"]
            + counts["mixed_color_requests"]
            + counts["mixed_color_fallback_requests"]
            + counts["occlusion_control_requests"]
            + counts["occlusion_fallback_requests"],
            counts["requests"],
        )
        self.assertEqual(counts["uncited_subtype0_effect_actors"], 1)
        self.assertEqual(
            counts["requested_sources_by_schema_kind_reference"],
            {"red": 2, "green": 1, "yellow": 0, "white": 0, "black": 0,
             "brown": 0, "blue": 1, "static": 1},
        )
        reasons = [gap["reason"] for gap in report["gaps"]]
        self.assertEqual(reasons.count("unverified_reference"), 5)
        self.assertEqual(reasons.count("missing_actor_subtype_0"), 16)
        self.assertIn("additional_effect_sources_unresolved", reasons)

        target_map = {}
        for stage, commands, tick, tags in requests:
            target = _effect(tags)
            target_map.setdefault(target, []).append((stage, commands, tick, tags))
            self.assertIn("引用类别 ", " ".join(tags))
            self.assertIn("（未核实）", " ".join(tags))
        self.assertEqual(set(target_map), {"1000.22.0", "1000.23.0", "1000.37.0",
                                           "1000.46.0", "1000.169.0"})
        self.assertFalse(any("1000.999" in command or "1000.22.1" in command
                             for _, commands, _, _ in requests for command in commands))

        for target, scenes in target_map.items():
            effect = int(target.split(".")[1])
            self.assertEqual([_round(tags) for *_, tags in scenes], list(range(1, 17)))
            self.assertEqual([tick for _, _, tick, _ in scenes], list(_TICKS))
            for round_no in range(4):
                stage, commands, _, tags = scenes[round_no]
                self.assertEqual(stage, "1")
                self.assertEqual(commands[0], "curse 0")
                self.assertEqual(len(_spawns(commands)), 1)
                self.assertIn("清晰基准", tags)
            stages, curses = set(), set()
            for round_no in range(4, 12):
                stage, commands, _, tags = scenes[round_no]
                self.assertEqual(len(_spawns(commands)), 1)
                self.assertIn("背景与诅咒", tags)
                curses.add(int(commands[0].split()[1]))
                stages.add(stage)
            self.assertEqual(stages, set(EXPOSURE_STAGES))
            self.assertEqual(curses, set(EXPOSURE_CURSES))

            _, commands, _, tags = scenes[12]
            self.assertIn("联合消融·重叠", tags)
            self.assertEqual(len(_spawns(commands)), 2)
            self.assertIn("同引用同伴 Effect ", " ".join(tags))
            companion = int(next(tag for tag in tags
                                 if tag.startswith("同引用同伴 Effect ")).split()[-1])
            self.assertEqual(by_effect[companion], by_effect[effect])

            _, commands, _, tags = scenes[13]
            self.assertIn("联合消融·相邻", tags)
            spawns = _spawns(commands)
            self.assertEqual(len(spawns), 2)
            xs = [int(spawn.split()[2]) for spawn in spawns]
            self.assertEqual(abs(xs[1] - xs[0]), 64)

            _, commands, _, tags = scenes[14]
            self.assertIn("混色干扰·重叠", tags)
            self.assertEqual(len(_spawns(commands)), 2)
            mixed = int(next(tag for tag in tags
                             if tag.startswith("异引用同伴 Effect ")).split()[-1])
            self.assertNotEqual(by_effect[mixed], by_effect[effect])

            _, commands, _, tags = scenes[15]
            self.assertIn("遮挡对照", tags)
            spawns = _spawns(commands)
            self.assertEqual(len(spawns), 2)
            self.assertTrue(spawns[1].startswith("spawn 5.50.1 "))

        rows = _validated(requests)
        self.assertEqual(len({row["episode_id"] for row in rows}), len(requests))
        reversed_visual = _visual(list(reversed(visual["actors"])),
                                  tuple(visual["animations"]))
        self.assertEqual(creep_requests(reversed_visual, 7), (requests, report))
        other_requests, other_report = creep_requests(visual, 8)
        self.assertNotEqual(requests, other_requests)
        self.assertEqual(other_report["seed"], 8)
        json.dumps(report, ensure_ascii=False, allow_nan=False, sort_keys=True)

    def test_gaps_and_fallbacks_are_reported_without_guessing(self):
        visual = _visual(
            [
                _actor(1000, 22, animation="gfx/ok.anm2"),
                _actor(1000, 37, animation="gfx/absent.anm2"),
                _actor(1000, 23, animation=None),
                _actor(1000, 169, subtype=2, animation="gfx/ok.anm2"),
            ],
            ("gfx/ok.anm2",),
        )
        requests, report = creep_requests(visual, 11)
        self.assertEqual(len(requests), 16)
        gaps = report["gaps"]
        by_reason = {}
        for gap in gaps:
            by_reason.setdefault(gap["reason"], []).append(gap)
        self.assertEqual([gap["effect"] for gap in by_reason["missing_actor_subtype_0"]],
                         [24, 25, 26, 32, 44, 45, 46, 53, 54, 56, 78, 90,
                          92, 94, 155, 168, 169, 195])
        ignored = next(gap for gap in by_reason["missing_actor_subtype_0"]
                       if gap["effect"] == 169)
        self.assertEqual(ignored["ignored_nonzero_subtypes"], [2])
        self.assertEqual([gap["effect"] for gap in by_reason["missing_animation_reference"]],
                         [23, 37])
        self.assertEqual([gap["effect"] for gap in by_reason["unverified_reference"]], [22])
        self.assertEqual(report["occluder_candidate"], None)
        self.assertIn("occluder_candidate_unavailable", by_reason)
        self.assertIn("mixed_color_companion_unavailable", by_reason)
        self.assertIn("additional_effect_sources_unresolved", by_reason)
        self.assertEqual(report["counts"]["requested_sources"], 1)
        self.assertEqual(report["counts"]["occlusion_control_requests"], 0)
        self.assertEqual(report["counts"]["occlusion_fallback_requests"], 1)
        self.assertEqual(report["counts"]["same_kind_primary_reuse"], 3)
        self.assertEqual(report["counts"]["mixed_color_requests"], 0)
        self.assertEqual(report["counts"]["mixed_color_fallback_requests"], 1)
        self.assertEqual(report["counts"]["mixed_color_primary_reuse"], 1)
        self.assertEqual(report["counts"]["mixed_color_same_kind_fallback"], 0)
        counts = report["counts"]
        self.assertEqual(
            counts["clear_baseline_requests"]
            + counts["background_curse_requests"]
            + counts["joint_ablation_requests"]
            + counts["mixed_color_requests"]
            + counts["mixed_color_fallback_requests"]
            + counts["occlusion_control_requests"]
            + counts["occlusion_fallback_requests"],
            counts["requests"],
        )
        _, commands, _, tags = requests[-1]
        self.assertIn("遮挡对照·缺口", tags)
        self.assertEqual(len(_spawns(commands)), 2)
        self.assertTrue(any("回退" in tag for tag in tags))
        _validated(requests)

    def test_same_kind_mixed_fallback_disclosed_without_mixed_label(self):
        visual = _visual(
            [
                _actor(1000, 22, animation="gfx/red.anm2"),
                _actor(1000, 46, animation="gfx/red.anm2"),
                _actor(5, 50, animation="gfx/chest.anm2"),
            ],
            ("gfx/red.anm2", "gfx/chest.anm2"),
        )
        requests, report = creep_requests(visual, 7)
        by_target = {}
        for stage, commands, tick, tags in requests:
            by_target.setdefault(_effect(tags), []).append((stage, commands, tick, tags))
        for target, scenes in by_target.items():
            effect = int(target.split(".")[1])
            other = 46 if effect == 22 else 22
            _, commands, _, tags = scenes[14]
            self.assertEqual(len(_spawns(commands)), 2)
            self.assertEqual(_spawns(commands)[1].split()[1], f"1000.{other}.0")
            self.assertTrue(any("回退" in tag for tag in tags))
            self.assertFalse(any("混色" in tag or "异引用" in tag for tag in tags))
            self.assertIn(f"同引用回退同伴 Effect {other}", tags)

        counts = report["counts"]
        self.assertEqual(counts["mixed_color_requests"], 0)
        self.assertEqual(counts["mixed_color_fallback_requests"], 2)
        self.assertEqual(counts["mixed_color_same_kind_fallback"], 2)
        self.assertEqual(counts["mixed_color_primary_reuse"], 0)
        self.assertEqual(counts["same_kind_primary_reuse"], 0)
        self.assertEqual(counts["occlusion_control_requests"], 2)
        self.assertEqual(counts["occlusion_fallback_requests"], 0)
        mixed_gaps = [gap for gap in report["gaps"]
                      if gap["reason"] == "mixed_color_companion_unavailable"]
        self.assertEqual(len(mixed_gaps), 1)
        self.assertEqual(mixed_gaps[0]["count"], 2)
        self.assertEqual(
            counts["clear_baseline_requests"]
            + counts["background_curse_requests"]
            + counts["joint_ablation_requests"]
            + counts["mixed_color_requests"]
            + counts["mixed_color_fallback_requests"]
            + counts["occlusion_control_requests"]
            + counts["occlusion_fallback_requests"],
            counts["requests"],
        )
        _validated(requests)

    def test_occluder_spawn_triple_keeps_config_and_avoids_random_subtype(self):
        for candidate, expected_spawn in (
            ((4, 0, 0), [4, 0, 0]),
            ((9, 0, 0), [9, 0, 0]),
        ):
            visual = _visual(
                [_actor(1000, 22, animation="gfx/red.anm2"),
                 _actor(*candidate, animation="gfx/occ.anm2")],
                ("gfx/red.anm2", "gfx/occ.anm2"),
            )
            requests, report = creep_requests(visual, 3)
            self.assertEqual(report["occluder_candidate"]["triple"], list(candidate))
            self.assertEqual(report["occluder_candidate"]["spawn_triple"], expected_spawn)
            _, commands, _, tags = requests[15]
            spawns = _spawns(commands)
            self.assertEqual(len(spawns), 2)
            self.assertEqual(
                spawns[1].split()[1],
                ".".join(str(value) for value in expected_spawn),
            )
            self.assertIn("遮挡候选 " + ".".join(map(str, candidate)), tags)

    def test_unsupported_actor_cannot_be_selected_as_an_occluder(self):
        inventory = _visual([_actor(1000, 22), _actor(1, 0), _actor(5, 100)],
                            ("gfx/test.anm2",))
        requests, report = creep_requests(inventory, 1)
        self.assertIsNone(report["occluder_candidate"])
        _validated(requests)

    def test_empty_inventory_reports_gaps_and_rejects_invalid_input(self):
        requests, report = creep_requests(_visual([], ()), 1)
        self.assertEqual(requests, [])
        self.assertEqual(report["candidate_sources"], [])
        self.assertEqual(report["counts"]["requested_sources"], 0)
        self.assertEqual(report["counts"]["missing_actor_sources"], 21)
        bad_visuals = (
            None, {}, {"actors": [], "animations": None},
            {"actors": "not-a-list", "animations": {}},
            {"actors": [None], "animations": {}},
            {"actors": [{"id": [1000, 22, 0]}], "animations": {}},
            _visual([{"id": [1000, 22], "animation": None}], ()),
            _visual([{"id": [1000, True, 0], "animation": "x.anm2"}], ("x.anm2",)),
            _visual([_actor(1000, 22), _actor(1000, 22)], ("gfx/test.anm2",)),
        )
        for visual in bad_visuals:
            with self.subTest(visual=visual), self.assertRaises(ValueError):
                creep_requests(visual, 1)
        for seed in (True, "1", 1.0, None):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                creep_requests(_visual([], ()), seed)

    @unittest.skipUnless(
        _VISUAL is not None and _VISUAL.is_file(),
        "set IV_TEST_VISUAL to a read-only visual inventory",
    )
    def test_read_only_visual_inventory_smoke(self):
        with _VISUAL.open("rb") as stream:
            visual = json.load(stream)
        requests, report = creep_requests(visual, 20261225)
        self.assertEqual(report["counts"]["schema_effect_references"], 21)
        self.assertEqual(report["counts"]["requested_sources"], 21)
        self.assertEqual(report["counts"]["missing_actor_sources"], 0)
        self.assertEqual(report["counts"]["missing_animation_sources"], 0)
        self.assertEqual(report["counts"]["unverified_reference_gaps"], 21)
        self.assertEqual(report["counts"]["requests"], 21 * 16)
        self.assertEqual(len(requests), 21 * 16)
        self.assertEqual(
            {item["effect"] for item in report["candidate_sources"]},
            _EXPECTED_EFFECTS,
        )
        self.assertIsNotNone(report["occluder_candidate"])
        self.assertIn(report["occluder_candidate"]["triple"], [a["id"] for a in visual["actors"]])
        self.assertFalse(report["certification"])
        self.assertFalse(report["training_eligible"])
        json.dumps(report, ensure_ascii=False, allow_nan=False, sort_keys=True)
        _validated(requests, 20261225)
