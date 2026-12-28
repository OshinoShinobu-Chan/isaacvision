"""Tests for deterministic HUD/world exposure request packing."""

from __future__ import annotations

import json
import unittest
from copy import deepcopy

from isaacvision.controlled.planning.packing import pack_exposures
from isaacvision.controlled.planning.recipe import _episode


def _hash(value: int) -> str:
    return f"{value:064x}"


def _layout(*, variant: int = 1, config: bool = False, salt: int = 0) -> dict:
    result = {
        "file": f"room-{variant}.stb",
        "index": variant,
        "layout_sha256": _hash(100 + variant + salt),
        "record_sha256": _hash(200 + variant + salt),
        "reason": "selected",
    }
    if config:
        result["config_sha256"] = _hash(300 + variant + salt)
    return result


def _expected(*, variant: int = 1, config_stage_id: int = 0) -> dict:
    return {
        "config_stage_id": config_stage_id,
        "shape": 1,
        "subtype": 0,
        "type": 1,
        "variant": variant,
    }


def _scene(*, seed: int = 101, stage: str = "1", room: str = "d.1",
           expected: dict | None = None, tick: int = 30,
           commands: list[str] | None = None) -> dict:
    return {
        "seed": seed,
        "stage": stage,
        "room": room,
        "expected": _expected() if expected is None else expected,
        "tick": tick,
        "commands": ["curse 0", "active 1"] if commands is None else commands,
    }


def _row(number: int, scene: dict, *, tags: list[str] | None = None,
         layout: dict | None = None, split: str = "train") -> dict:
    template = {**(_layout() if layout is None else layout), "split": split}
    episode_tags = [f"请求 {number}"] if tags is None else tags
    return _episode(number, scene, episode_tags, template)


def _hud_row(number: int = 0, **kwargs) -> dict:
    return _row(number, _scene(**kwargs))


def _world_row(number: int = 0, **kwargs) -> dict:
    kwargs.setdefault("commands", ["curse 0", "spawn 5.100.1 185 205"])
    return _row(number, _scene(**kwargs))


def _members(output: list[dict]) -> list[list[list]]:
    return [item["members"] for item in output]


def _tagged(number: int, *, profile: str, round_no: int = 9,
            phase: str = "背景与诅咒", tags: list[str] | None = None,
            commands: list[str] | None = None, **scene_kwargs) -> dict:
    if commands is None:
        commands = (
            ["curse 0", "active 1"] if profile == "hud"
            else ["curse 0", "trinket 4", "spawn 5.100.1 185 205"]
        )
    if tags is None:
        tags = [phase, f"曝光 {round_no}/24"]
    return _row(number, _scene(commands=commands, **scene_kwargs), tags=tags)


class _PackingTests(unittest.TestCase):
    def _assert_partition(self, output, by_profile):
        expected = [
            [profile, number]
            for profile, rows in by_profile.items()
            for number in range(len(rows))
        ]
        actual = [
            member for item in output for member in item["members"]
        ]
        self.assertEqual(len(actual), len(expected))
        self.assertEqual(sorted(actual), sorted(expected))
        self.assertEqual(len({tuple(member) for member in actual}), len(actual))
        for item in output:
            self.assertEqual(
                set(item),
                {"scene", "tags", "template", "split", "members"},
            )
            self.assertIn(len(item["members"]), (1, 2))
            curse_commands = [
                command for command in item["scene"]["commands"]
                if command.startswith("curse ")
            ]
            self.assertLessEqual(len(curse_commands), 1)

    def test_merges_one_world_request_onto_hud_base(self):
        hud = _row(
            0,
            _scene(seed=111, commands=["curse 4", "active 1", "secondary 2"]),
            tags=["HUD", "共享"],
        )
        world = _row(
            0,
            _scene(
                seed=999,
                commands=[
                    "curse 4",
                    "spawn 5.100.3 185 205",
                    "spawn 5.350.44 230 340",
                ],
            ),
            tags=["WORLD", "共享"],
            split="train",
        )
        original_hud = deepcopy(hud)
        original_world = deepcopy(world)
        output, report = pack_exposures({"hud": [hud], "combat": [world]})

        self.assertEqual(len(output), 1)
        item = output[0]
        self.assertEqual(item["members"], [["hud", 0], ["combat", 0]])
        self.assertEqual(item["scene"]["seed"], 111)
        self.assertEqual(item["scene"]["tick"], 30)
        self.assertEqual(
            item["scene"]["commands"],
            [
                "curse 4",
                "active 1",
                "secondary 2",
                "spawn 5.100.3 185 205",
                "spawn 5.350.44 230 340",
            ],
        )
        self.assertEqual(
            item["tags"],
            ["HUD", "共享", "WORLD", "共享"],
        )
        self.assertEqual(item["template"], hud["template"])
        self.assertEqual(item["split"], "train")
        self.assertEqual(hud, original_hud)
        self.assertEqual(world, original_world)

        self.assertFalse(report["training_eligible"])
        self.assertFalse(report["certification"])
        self.assertTrue(report["diagnostic_only"])
        self.assertEqual(report["requests_before"]["total"], 2)
        self.assertEqual(report["requests_after"]["total"], 1)
        self.assertEqual(report["merged_pairs"], 1)
        self.assertEqual(report["requests_after"]["merged"], 1)
        self.assertEqual(report["requests_after"]["standalone"], 0)
        self.assertEqual(
            report["requests_after"]["members_by_profile"],
            {"hud": 1, "combat": 1},
        )
        self.assertEqual(report["merged_by_split"]["train"], 1)
        self.assertEqual(report["eligible"], {"hud": 1, "world": 1})
        self.assertEqual(report["unmerged"]["unmatched_hud"], 0)
        self.assertEqual(report["unmerged"]["unmatched_world"], 0)
        self.assertEqual(report["gaps"], [])
        json.dumps(report, ensure_ascii=False, allow_nan=False, sort_keys=True)
        self.assertNotIn("answer", json.dumps(report).lower())

    def test_bucket_queues_maximize_pairs_and_are_independent_of_dict_order(self):
        hud = [
            _hud_row(0, seed=101),
            _hud_row(1, seed=102),
        ]
        combat = [
            _world_row(0, seed=901, commands=["curse 0", "spawn 5.100.1 185 205"]),
            _world_row(1, seed=902, commands=["curse 0", "spawn 5.100.2 185 205"]),
        ]
        creeps = [
            _world_row(0, seed=903, commands=["curse 0", "spawn 1000.22.0 300 240"]),
        ]
        by_profile = {"creeps": creeps, "combat": combat, "hud": hud}
        output, report = pack_exposures(by_profile)
        reverse_output, reverse_report = pack_exposures({
            "hud": hud, "combat": combat, "creeps": creeps,
        })

        self.assertEqual(output, reverse_output)
        self.assertEqual(report, reverse_report)
        self.assertEqual(len(output), 3)
        self.assertEqual(_members(output), [
            [["hud", 0], ["combat", 0]],
            [["hud", 1], ["combat", 1]],
            [["creeps", 0]],
        ])
        self.assertEqual(output[0]["scene"]["seed"], 101)
        self.assertEqual(output[1]["scene"]["seed"], 102)
        self.assertEqual(output[2]["scene"]["seed"], 903)
        self._assert_partition(output, by_profile)
        self.assertEqual(report["merged_pairs"], 2)
        self.assertEqual(report["requests_after"]["total"], 3)
        self.assertEqual(
            report["merged_by_world_profile"],
            {"combat": 2, "creeps": 0, "pickups": 0, "icons": 0},
        )
        self.assertEqual(report["unmerged"]["unmatched_world"], 1)

    def test_incompatible_fields_keep_both_requests_standalone(self):
        def pair(hud_kwargs=None, world_kwargs=None):
            hud_kwargs = {} if hud_kwargs is None else hud_kwargs
            world_kwargs = {} if world_kwargs is None else world_kwargs
            hud_layout = hud_kwargs.pop("layout", None)
            world_layout = world_kwargs.pop("layout", None)
            hud_split = hud_kwargs.pop("split", "train")
            world_split = world_kwargs.pop("split", "train")
            hud = _row(0, _scene(**hud_kwargs), layout=hud_layout, split=hud_split)
            world_commands = world_kwargs.pop(
                "commands", ["curse 0", "spawn 5.100.1 185 205"],
            )
            world = _row(
                0,
                _scene(commands=world_commands, **world_kwargs),
                layout=world_layout,
                split=world_split,
            )
            return hud, world

        cases = {
            "split": (
                {}, {"split": "validation"},
            ),
            "template": (
                {}, {"layout": _layout(salt=1)},
            ),
            "template_config_sha": (
                {"layout": _layout(config=True)}, {},
            ),
            "stage": (
                {}, {"stage": "3"},
            ),
            "room": (
                {}, {
                    "room": "d.2",
                    "expected": _expected(variant=2),
                },
            ),
            "expected": (
                {}, {"expected": _expected(config_stage_id=1)},
            ),
            "tick": (
                {}, {"tick": 24},
            ),
            "curse": (
                {}, {"commands": ["curse 1", "spawn 5.100.1 185 205"]},
            ),
            "targeted": (
                {"split": "targeted"}, {"split": "targeted"},
            ),
        }
        for name, (hud_kwargs, world_kwargs) in cases.items():
            with self.subTest(case=name):
                hud, world = pair(deepcopy(hud_kwargs), deepcopy(world_kwargs))
                output, report = pack_exposures({"hud": [hud], "combat": [world]})
                self.assertEqual(report["merged_pairs"], 0)
                self.assertEqual(len(output), 2)
                self.assertEqual(_members(output), [[["hud", 0]], [["combat", 0]]])
                by_member = {item["members"][0][0]: item for item in output}
                self.assertEqual(by_member["hud"]["scene"], hud["scene"])
                self.assertEqual(by_member["hud"]["tags"], hud["tags"])
                self.assertEqual(by_member["combat"]["scene"], world["scene"])
                self.assertEqual(by_member["combat"]["tags"], world["tags"])
                self.assertNotIn("answer", json.dumps(report).lower())

    def test_hud_eligibility_excludes_spawn_character_overlay_render_and_view(self):
        world = _world_row(0)
        cases = {
            "spawn": (
                _scene(commands=["curse 0", "active 1", "spawn 9.0.0 300 240"]),
                "spawn_present",
            ),
            "character": (
                _scene(commands=["curse 0", "character 18"]),
                "control:character",
            ),
            "render": (
                _scene(commands=["curse 0", "active 1", "render 1"]),
                "control:render",
            ),
            "view": (
                _scene(commands=["curse 0", "active 1", "view 0"]),
                "control:view",
            ),
            "overlay": (
                {
                    "seed": 101,
                    "stage": None,
                    "room": None,
                    "expected": None,
                    "tick": 0,
                    "commands": ["overlay 1"],
                },
                "control:overlay",
            ),
            "trinket": (
                _scene(commands=["curse 0", "trinket 4"]),
                "control:trinket",
            ),
            "no_active_or_pocket": (
                _scene(commands=["curse 0"]),
                "no_active_or_pocket_control",
            ),
        }
        for name, (scene, reason) in cases.items():
            with self.subTest(case=name):
                hud = _row(0, scene)
                output, report = pack_exposures({"hud": [hud], "combat": [world]})
                self.assertEqual(report["merged_pairs"], 0)
                self.assertEqual(len(output), 2)
                self.assertEqual(_members(output), [[["hud", 0]], [["combat", 0]]])
                self.assertEqual(
                    report["reasons"]["hud_ineligible"],
                    {reason: 1},
                )
                self.assertEqual(report["eligible"]["hud"], 0)

    def test_world_eligibility_requires_only_spawn_plus_one_curse(self):
        hud = _hud_row(0)
        cases = {
            "render": (
                ["curse 0", "render 1", "spawn 5.100.1 185 205"],
                "control:render",
            ),
            "active": (
                ["curse 0", "active 1", "spawn 5.100.1 185 205"],
                "control:active",
            ),
            "character": (
                ["curse 0", "character 18", "spawn 5.100.1 185 205"],
                "control:character",
            ),
            "missing_curse": (
                ["spawn 5.100.1 185 205"],
                "missing_curse",
            ),
            "no_spawn": (
                ["curse 0"],
                "no_spawn",
            ),
        }
        for name, (commands, reason) in cases.items():
            with self.subTest(case=name):
                world = _row(0, _scene(commands=commands))
                output, report = pack_exposures({"hud": [hud], "creeps": [world]})
                self.assertEqual(report["merged_pairs"], 0)
                self.assertEqual(len(output), 2)
                self.assertEqual(_members(output), [[["hud", 0]], [["creeps", 0]]])
                self.assertEqual(
                    report["reasons"]["world_ineligible"],
                    {reason: 1},
                )
                self.assertEqual(report["eligible"]["world"], 0)

    def test_overlength_merged_tags_or_commands_are_left_separate_without_truncation(self):
        hud = _row(
            0,
            _scene(),
            tags=[f"hud-{i}" for i in range(20)],
        )
        world = _row(
            0,
            _scene(commands=["curse 0", "spawn 5.100.1 185 205"]),
            tags=[f"world-{i}" for i in range(13)],
        )
        output, report = pack_exposures({"hud": [hud], "combat": [world]})
        self.assertEqual(report["merged_pairs"], 0)
        self.assertEqual(len(output), 2)
        self.assertEqual(output[0]["tags"], hud["tags"])
        self.assertEqual(output[1]["tags"], world["tags"])
        self.assertEqual(report["reasons"]["merge_failed"], {"merged_tags_too_long": 1})
        self.assertEqual(report["unmerged"]["failed_pair_attempts"], 1)

        spawns = [
            f"spawn 5.100.1 {100 + (i % 15) * 50} {100 + (i // 15) * 30}"
            for i in range(127)
        ]
        long_world = _row(
            0,
            _scene(commands=["curse 0", *spawns]),
        )
        self.assertEqual(len(long_world["scene"]["commands"]), 128)
        output, report = pack_exposures({"hud": [hud], "pickups": [long_world]})
        self.assertEqual(report["merged_pairs"], 0)
        self.assertEqual(len(output), 2)
        self.assertEqual(output[0]["scene"]["commands"], hud["scene"]["commands"])
        self.assertEqual(
            output[1]["scene"]["commands"],
            long_world["scene"]["commands"],
        )
        self.assertEqual(
            report["reasons"]["merge_failed"],
            {"merged_commands_too_long": 1},
        )

    def test_output_is_ordered_by_fixed_split_order_and_anchor(self):
        hud_rows = [
            _row(0, _scene(), split="test"),
            _row(1, _scene(), split="train"),
            _row(2, _scene(), split="validation"),
            _row(3, _scene(), split="targeted"),
        ]
        combat = [
            _row(0, _scene(tick=24, commands=["curse 0", "spawn 5.100.1 185 205"])),
        ]
        by_profile = {"hud": hud_rows, "combat": combat}
        output, report = pack_exposures(by_profile)
        self.assertEqual(report["merged_pairs"], 0)
        self.assertEqual(
            [(item["split"], item["members"][0]) for item in output],
            [
                ("train", ["hud", 1]),
                ("train", ["combat", 0]),
                ("validation", ["hud", 2]),
                ("test", ["hud", 0]),
                ("targeted", ["hud", 3]),
            ],
        )
        self.assertEqual(report["requests_before"]["by_split"], {
            "train": 2, "validation": 1, "test": 1, "targeted": 1,
        })
        self.assertEqual(report["requests_after"]["by_split"], {
            "train": 2, "validation": 1, "test": 1, "targeted": 1,
        })
        self.assertEqual(pack_exposures({
            "combat": combat, "hud": hud_rows,
        })[0], output)

    def test_invalid_inputs_are_rejected(self):
        hud = _hud_row(0)
        world = _world_row(0)
        for value in (
            None, [], {},
            {"layouts": [hud]},
            {"hud": []},
            {"hud": [hud], "unknown": [world]},
            {"hud": "not-a-list"},
            {"hud": (hud,)},
        ):
            with self.subTest(profiles=value), self.assertRaises(ValueError):
                pack_exposures(value)

        def mutated(row, mutate):
            copy = deepcopy(row)
            mutate(copy)
            return copy

        bad_rows = {
            "not_dict": ["not-a-row"],
            "missing_key": [mutated(hud, lambda r: r.pop("step_id"))],
            "extra_key": [mutated(hud, lambda r: r.__setitem__("extra", 1))],
            "gap": [hud, mutated(hud, lambda r: r.__setitem__("number", 2))],
            "duplicate_number": [hud, mutated(hud, lambda r: r.__setitem__("number", 0))],
            "start_not_zero": [mutated(hud, lambda r: r.__setitem__("number", 1))],
            "bool_seed": [mutated(hud, lambda r: r["scene"].__setitem__("seed", True))],
            "bool_tick": [mutated(hud, lambda r: r["scene"].__setitem__("tick", False))],
            "bool_expected": (
                [mutated(hud, lambda r: r["scene"]["expected"].__setitem__("shape", True))]
            ),
            "duplicate_control": [
                mutated(hud, lambda r: r["scene"].__setitem__(
                    "commands", ["curse 0", "curse 0"],
                ))
            ],
            "duplicate_active": [
                mutated(hud, lambda r: r["scene"].__setitem__(
                    "commands", ["curse 0", "active 1", "active 2"],
                ))
            ],
            "unknown_command": [
                mutated(hud, lambda r: r["scene"].__setitem__(
                    "commands", ["curse 0", "active 1", "bogus 1"],
                ))
            ],
            "missing_template": [
                mutated(hud, lambda r: r.__setitem__("template", None))
            ],
            "incomplete_template": [
                mutated(hud, lambda r: r.__setitem__("template", {"file": "x"}))
            ],
            "bad_template_hash": [
                mutated(hud, lambda r: r["template"].__setitem__("layout_sha256", "bad"))
            ],
            "bool_template_index": [
                mutated(hud, lambda r: r["template"].__setitem__("index", True))
            ],
            "invalid_split": [
                mutated(hud, lambda r: r.__setitem__("split", "val"))
            ],
            "bool_split": [
                mutated(hud, lambda r: r.__setitem__("split", True))
            ],
            "empty_tags": [
                mutated(hud, lambda r: r.__setitem__("tags", []))
            ],
            "too_many_tags": [
                mutated(hud, lambda r: r.__setitem__("tags", [f"t{i}" for i in range(33)]))
            ],
            "long_tag": [
                mutated(hud, lambda r: r.__setitem__("tags", ["x" * 97]))
            ],
            "nonprintable_tag": [
                mutated(hud, lambda r: r.__setitem__("tags", ["bad\n"]))
            ],
            "non_text_tag": [
                mutated(hud, lambda r: r.__setitem__("tags", [1]))
            ],
        }
        for name, rows in bad_rows.items():
            with self.subTest(case=name), self.assertRaises(ValueError):
                pack_exposures({"hud": rows})

    def test_icons_merge_with_matching_round_phase_and_phase_mapping(self):
        cases = (
            (9, "背景与诅咒", "背景与诅咒"),
            (17, "近邻与干扰", "近邻与遮挡"),
        )
        for round_no, hud_phase, icon_phase in cases:
            with self.subTest(round=round_no):
                hud = _tagged(
                    0, profile="hud", round_no=round_no,
                    tags=[hud_phase, f"曝光 {round_no}/24", "HUD"],
                )
                icon = _tagged(
                    0, profile="icons", round_no=round_no, seed=777,
                    tags=[icon_phase, f"曝光 {round_no}/24", "ICONS"],
                    commands=["curse 0", "trinket 4", "spawn 5.100.1 185 205"],
                )
                output, report = pack_exposures({"hud": [hud], "icons": [icon]})
                self.assertEqual(len(output), 1)
                item = output[0]
                self.assertEqual(item["members"], [["hud", 0], ["icons", 0]])
                self.assertEqual(item["scene"]["seed"], hud["scene"]["seed"])
                self.assertEqual(item["scene"]["tick"], hud["scene"]["tick"])
                self.assertEqual(item["scene"]["commands"], [
                    "curse 0", "active 1", "trinket 4",
                    "spawn 5.100.1 185 205",
                ])
                self.assertEqual(item["tags"], hud["tags"] + icon["tags"])
                self.assertEqual(item["template"], hud["template"])
                self.assertEqual(report["merged_pairs"], 1)
                self.assertEqual(
                    report["merged_by_world_profile"],
                    {"combat": 0, "creeps": 0, "pickups": 0, "icons": 1},
                )
                self.assertFalse(report["training_eligible"])

    def test_icons_missing_conflicting_or_different_round_phase_stay_standalone(self):
        valid_hud = _tagged(
            0, profile="hud",
            tags=["背景与诅咒", "曝光 9/24", "HUD"],
        )
        valid_icon = _tagged(
            0, profile="icons",
            tags=["背景与诅咒", "曝光 9/24", "ICONS"],
        )
        cases = (
            (
                "different_round",
                valid_hud,
                _tagged(0, profile="icons", tags=[
                    "背景与诅咒", "曝光 10/24", "ICONS",
                ]),
                None,
            ),
            (
                "hud_missing",
                _tagged(0, profile="hud", tags=["背景与诅咒", "HUD"]),
                valid_icon,
                None,
            ),
            (
                "icon_missing",
                valid_hud,
                _tagged(0, profile="icons", tags=["背景与诅咒", "ICONS"]),
                "invalid_round_phase_tags",
            ),
            (
                "icon_conflicting_rounds",
                valid_hud,
                _tagged(0, profile="icons", tags=[
                    "背景与诅咒", "曝光 9/24", "曝光 10/24", "ICONS",
                ]),
                "invalid_round_phase_tags",
            ),
            (
                "icon_conflicting_phases",
                valid_hud,
                _tagged(0, profile="icons", tags=[
                    "背景与诅咒", "近邻与遮挡", "曝光 9/24", "ICONS",
                ]),
                "invalid_round_phase_tags",
            ),
            (
                "icon_round_phase_conflict",
                valid_hud,
                _tagged(0, profile="icons", tags=[
                    "清晰对照", "曝光 9/24", "ICONS",
                ]),
                "invalid_round_phase_tags",
            ),
            (
                "hud_round_phase_conflict",
                _tagged(0, profile="hud", tags=[
                    "背景与诅咒", "曝光 1/24", "HUD",
                ]),
                valid_icon,
                None,
            ),
        )
        for name, hud, icon, icon_reason in cases:
            with self.subTest(case=name):
                by_profile = {"hud": [hud], "icons": [icon]}
                output, report = pack_exposures(by_profile)
                self.assertEqual(report["merged_pairs"], 0)
                self.assertEqual(len(output), 2)
                self._assert_partition(output, by_profile)
                self.assertEqual(
                    report["reasons"]["world_ineligible"].get(
                        "invalid_round_phase_tags", 0,
                    ),
                    1 if icon_reason else 0,
                )
                by_member = {tuple(item["members"][0]): item for item in output}
                self.assertEqual(by_member[("hud", 0)]["tags"], hud["tags"])
                self.assertEqual(by_member[("icons", 0)]["tags"], icon["tags"])
                self.assertEqual(by_member[("hud", 0)]["scene"], hud["scene"])
                self.assertEqual(by_member[("icons", 0)]["scene"], icon["scene"])

    def test_icons_require_trinket_only_beside_curse_and_spawn(self):
        hud = _tagged(0, profile="hud")
        cases = {
            "missing_trinket": (
                ["curse 0", "spawn 5.100.1 185 205"],
                "missing_trinket",
            ),
            "extra_active": (
                ["curse 0", "trinket 4", "active 1", "spawn 5.100.1 185 205"],
                "control:active",
            ),
            "extra_card": (
                ["curse 0", "trinket 4", "card 1", "spawn 5.100.1 185 205"],
                "control:card",
            ),
            "extra_pill": (
                ["curse 0", "trinket 4", "pill 2", "spawn 5.100.1 185 205"],
                "control:pill",
            ),
            "single_pedestal_like": (
                [
                    "curse 0", "trinket 4", "active 1", "card 1",
                    "spawn 5.100.1 185 205",
                ],
                "control:active",
            ),
            "missing_curse": (
                ["trinket 4", "spawn 5.100.1 185 205"],
                "missing_curse",
            ),
            "no_spawn": (
                ["curse 0", "trinket 4"],
                "no_spawn",
            ),
        }
        for name, (commands, reason) in cases.items():
            with self.subTest(case=name):
                icon = _tagged(0, profile="icons", commands=commands)
                by_profile = {"hud": [hud], "icons": [icon]}
                output, report = pack_exposures(by_profile)
                self.assertEqual(report["merged_pairs"], 0)
                self.assertEqual(len(output), 2)
                self._assert_partition(output, by_profile)
                self.assertEqual(
                    report["reasons"]["world_ineligible"],
                    {reason: 1},
                )
                self.assertEqual(report["eligible"]["world"], 0)

    def test_clear_baseline_reserves_independent_hud_control(self):
        hud = _tagged(
            0, profile="hud", round_no=1, phase="清晰对照",
            tags=["清晰对照", "曝光 1/24", "HUD"],
        )
        icon = _tagged(
            0, profile="icons", round_no=1, phase="清晰对照",
            tags=["清晰对照", "曝光 1/24", "ICONS"],
        )
        output, report = pack_exposures({"hud": [hud], "icons": [icon]})
        self.assertEqual(report["merged_pairs"], 0)
        self.assertEqual(report["unmerged"]["reserved_clear_hud"], 1)
        self.assertEqual(len(output), 2)
        self.assertEqual(_members(output), [[["hud", 0]], [["icons", 0]]])
        self.assertEqual(
            report["gaps"][0]["reason"],
            "clear_baseline_control_reserved",
        )
        self.assertEqual(output[0]["tags"], hud["tags"])
        self.assertEqual(output[1]["tags"], icon["tags"])

        hud_two = [
            _tagged(0, profile="hud", round_no=2, phase="清晰对照",
                    tags=["清晰对照", "曝光 2/24", "H0"]),
            _tagged(1, profile="hud", round_no=2, phase="清晰对照",
                    tags=["清晰对照", "曝光 2/24", "H1"]),
        ]
        icon_two = [
            _tagged(0, profile="icons", round_no=2, phase="清晰对照",
                    tags=["清晰对照", "曝光 2/24", "I0"]),
            _tagged(1, profile="icons", round_no=2, phase="清晰对照",
                    tags=["清晰对照", "曝光 2/24", "I1"]),
        ]
        output, report = pack_exposures({"hud": hud_two, "icons": icon_two})
        self.assertEqual(report["merged_pairs"], 1)
        self.assertEqual(report["unmerged"]["reserved_clear_hud"], 1)
        self.assertEqual(len(output), 3)
        self.assertEqual(_members(output), [
            [["hud", 0]],
            [["hud", 1], ["icons", 1]],
            [["icons", 0]],
        ])
        self._assert_partition(output, {"hud": hud_two, "icons": icon_two})

        hud_bg = _tagged(
            0, profile="hud", round_no=9,
            tags=["背景与诅咒", "曝光 9/24", "HUD"],
        )
        icon_bg = _tagged(
            0, profile="icons", round_no=9,
            tags=["背景与诅咒", "曝光 9/24", "ICONS"],
        )
        output, report = pack_exposures({"hud": [hud_bg], "icons": [icon_bg]})
        self.assertEqual(report["merged_pairs"], 1)
        self.assertEqual(report["unmerged"]["reserved_clear_hud"], 0)
        self.assertEqual(len(output), 1)

    def test_fifo_overlength_head_does_not_block_later_pairs(self):
        tags = ["背景与诅咒", "曝光 9/24"]
        heavy_hud = _tagged(
            0, profile="hud",
            tags=tags + [f"hud-filler-{i}" for i in range(30)],
        )
        normal_hud = _tagged(1, profile="hud", tags=tags)
        icon = _tagged(0, profile="icons", tags=tags)
        output, report = pack_exposures({
            "hud": [heavy_hud, normal_hud],
            "icons": [icon],
        })
        self.assertEqual(report["merged_pairs"], 1)
        self.assertEqual(len(output), 2)
        self.assertEqual(_members(output), [
            [["hud", 0]],
            [["hud", 1], ["icons", 0]],
        ])
        self.assertEqual(output[0]["tags"], heavy_hud["tags"])
        self.assertEqual(report["reasons"]["merge_failed"], {
            "merged_tags_too_long": 1,
        })
        self._assert_partition(output, {
            "hud": [heavy_hud, normal_hud], "icons": [icon],
        })

        heavy_icon = _tagged(
            0, profile="icons",
            tags=tags + [f"icon-filler-{i}" for i in range(30)],
        )
        normal_icon = _tagged(1, profile="icons", tags=tags)
        hud = _tagged(0, profile="hud", tags=tags)
        output, report = pack_exposures({
            "hud": [hud],
            "icons": [heavy_icon, normal_icon],
        })
        self.assertEqual(report["merged_pairs"], 1)
        self.assertEqual(_members(output), [
            [["hud", 0], ["icons", 1]],
            [["icons", 0]],
        ])
        self.assertEqual(report["reasons"]["merge_failed"], {
            "merged_tags_too_long": 1,
        })

        heavy_commands = [
            "curse 0", "trinket 4",
            *[
                f"spawn 5.100.1 {100 + (i % 15) * 50} {100 + (i // 15) * 30}"
                for i in range(126)
            ],
        ]
        heavy_icon_commands = _tagged(
            0, profile="icons", tags=tags, commands=heavy_commands,
        )
        output, report = pack_exposures({
            "hud": [hud],
            "icons": [heavy_icon_commands, normal_icon],
        })
        self.assertEqual(report["merged_pairs"], 1)
        self.assertEqual(_members(output), [
            [["hud", 0], ["icons", 1]],
            [["icons", 0]],
        ])
        self.assertEqual(report["reasons"]["merge_failed"], {
            "merged_commands_too_long": 1,
        })
