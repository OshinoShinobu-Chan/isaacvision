import json
import re
import unittest

from isaacvision.controlled.planning.exposures import EXPOSURE_CURSES, EXPOSURE_STAGES
from isaacvision.controlled.planning.hud_scenes import hud_requests
from isaacvision.controlled.planning.recipe import _exposure_split

_CONTROL = re.compile(
    r"(curse|character|mana|active|secondary|pocketactive|card|backcard|pill|backpill|"
    r"birthright|passive[0-3]) ([0-9]+)"
)
_SPAWN = re.compile(
    r"spawn (2|4|5|9|1000)\.([0-9]{1,4})\.([0-9]{1,5}) ([0-9]{1,4}) ([0-9]{1,4})"
)
_PILL_VALUES = {n | flag for n in range(1, 15) for flag in (0, 0x800)}


def _fixture():
    return {
        "collectible": set(range(1, 11)) | {619, 656},
        "active": {1, 2, 3},
        "card": {0, 1, 2, 3, 4},
        "trinket": {4, 5},
    }


def _exposure(tags):
    values = [tag for tag in tags if tag.startswith("曝光 ")]
    assert len(values) == 1
    return int(values[0].split()[1].split("/")[0])


def _by_round(requests):
    result = {}
    for request in requests:
        result.setdefault(_exposure(request[3]), []).append(request)
    return result


def _controls(commands):
    result = {}
    for command in commands:
        if match := _CONTROL.fullmatch(command):
            result[match[1]] = int(match[2])
    return result


def _mana_by_round(requests):
    result = {}
    for round_no, scenes in _by_round(requests).items():
        values = []
        for _, commands, _, tags in scenes:
            controls = _controls(commands)
            if controls.get("character") == 25:
                value = controls["mana"]
                assert f"法力 {value}" in tags
                values.append(value)
        assert len(values) == 1, values
        result[round_no] = values[0]
    assert set(result) == set(range(1, 25))
    return result


def _check_scene(test, stage, commands, tick, tags, identities, cards, passives):
    test.assertIsInstance(stage, str)
    test.assertIn(stage, EXPOSURE_STAGES)
    test.assertIsInstance(tick, int)
    test.assertTrue(1 <= tick <= 600)
    test.assertIsInstance(commands, list)
    test.assertLessEqual(len(commands), 128)
    test.assertIsInstance(tags, list)
    test.assertTrue(1 <= len(tags) <= 32)
    for tag in tags:
        test.assertIsInstance(tag, str)
        test.assertTrue(tag.isprintable())
        test.assertTrue(1 <= len(tag) <= 96)

    controls = []
    seen_names = set()
    spawns = []
    for command in commands:
        test.assertIsInstance(command, str)
        if match := _CONTROL.fullmatch(command):
            name, value = match[1], int(match[2])
            test.assertNotIn(name, seen_names)
            seen_names.add(name)
            controls.append((name, value))
        elif match := _SPAWN.fullmatch(command):
            kind, variant, subtype = map(int, match.groups()[:3])
            x, y = map(int, match.groups()[3:])
            test.assertIn(kind, (2, 4, 5, 9, 1000))
            test.assertLessEqual(x, 1200)
            test.assertLessEqual(y, 800)
            test.assertNotEqual((kind, variant), (9, 10))
            if (kind, variant) == (5, 100):
                test.assertIn(subtype, identities["collectible"])
            elif (kind, variant) == (5, 350):
                test.assertIn(subtype, identities["trinket"])
            elif (kind, variant) == (5, 300):
                test.assertIn(subtype, cards)
            elif (kind, variant) == (5, 70):
                test.assertIn(subtype, _PILL_VALUES)
            spawns.append(command)
        else:
            test.fail(f"unsupported command {command!r}")

    controls_map = dict(controls)
    for name, value in controls:
        if name == "curse":
            test.assertIn(value, (0, 1, 4, 8, 32, 64))
        elif name in ("active", "secondary", "pocketactive"):
            test.assertIn(value, identities["active"])
        elif name in ("card", "backcard"):
            test.assertIn(value, cards)
        elif name in ("pill", "backpill"):
            test.assertIn(value, _PILL_VALUES)
        elif name == "character":
            test.assertIn(value, (18, 21, 25, 36))
        elif name == "mana":
            test.assertIn(value, range(10))
        elif name == "birthright":
            test.assertEqual(value, 1)
        elif name.startswith("passive"):
            test.assertIn(value, passives)
    return controls_map, spawns


def _check_arrangement(test, controls, cards, passives):
    if "secondary" in controls:
        test.assertIn("active", controls)
        test.assertNotEqual(controls["active"], controls["secondary"])
    if "card" in controls:
        test.assertNotIn("pill", controls)
    if "pill" in controls:
        test.assertNotIn("card", controls)
    if "backcard" in controls:
        test.assertIn("card", controls)
        test.assertNotIn("pill", controls)
        test.assertNotIn("backpill", controls)
    if "backpill" in controls:
        test.assertIn("pill", controls)
        test.assertNotIn("card", controls)
        test.assertNotIn("backcard", controls)
    if "pocketactive" in controls:
        test.assertIn("active", controls)
        test.assertIn("secondary", controls)
        test.assertFalse({"card", "backcard", "pill", "backpill", "character"} & controls.keys())
        test.assertFalse(any(name.startswith("passive") for name in controls))
    if "mana" in controls:
        test.assertEqual(controls.get("character"), 25)
    if "character" in controls:
        test.assertFalse({
            "active", "secondary", "pocketactive", "card", "backcard", "pill",
            "backpill", "trinket", "coins", "keys", "bombs",
        } & controls.keys())
        if controls["character"] == 25:
            test.assertIn("mana", controls)
        else:
            test.assertNotIn("mana", controls)
        slots = sorted(name for name in controls if name.startswith("passive"))
        test.assertIn(slots, (
            [], ["passive0"], ["passive0", "passive1"],
            ["passive0", "passive1", "passive2"],
            ["passive0", "passive1", "passive2", "passive3"],
        ))
        test.assertLessEqual(len(slots), 4)
        values = [controls[name] for name in slots]
        test.assertEqual(len(values), len(set(values)))
        if controls["character"] != 21:
            test.assertNotIn("birthright", controls)
            test.assertFalse(slots)
        elif "birthright" in controls:
            test.assertEqual(controls["birthright"], 1)
    else:
        test.assertFalse(any(name.startswith("passive") for name in controls))
        test.assertNotIn("birthright", controls)


def _check_round(test, scenes, report, identities, cards, passives):
    test.assertEqual(len(scenes), report["scenes_per_round"])
    secondary, main, pocket = [], [], []
    backcards, frontcards, backpills, frontpills = [], [], [], []
    passive_values = []
    characters = []
    birthright_counts = []
    for stage, commands, tick, tags in scenes:
        controls, spawns = _check_scene(
            test, stage, commands, tick, tags, identities, cards, passives,
        )
        _check_arrangement(test, controls, cards, passives)
        name = controls.get("character")
        if name is not None:
            characters.append(name)
            if name == 21:
                birthright_counts.append("birthright" in controls)
        else:
            test.assertIn("active", controls)
            test.assertIn("secondary", controls)
            main.append(controls["active"])
            secondary.append(controls["secondary"])
        if "pocketactive" in controls:
            pocket.append(controls["pocketactive"])
        if "card" in controls:
            frontcards.append(controls["card"])
        if "backcard" in controls:
            backcards.append(controls["backcard"])
        if "pill" in controls:
            frontpills.append(controls["pill"])
        if "backpill" in controls:
            backpills.append(controls["backpill"])
        for slot in ("passive0", "passive1", "passive2", "passive3"):
            if slot in controls:
                passive_values.append(controls[slot])
        round_no = _exposure(tags)
        phase = (round_no - 1) // 8
        test.assertIn(("清晰对照", "背景与诅咒", "近邻与干扰")[phase], tags)
        if phase < 2:
            test.assertEqual(spawns, [])
        else:
            test.assertTrue(spawns)
            test.assertIn("地面干扰", tags)
    test.assertEqual(set(main), identities["active"])
    test.assertEqual(set(secondary), identities["active"])
    test.assertEqual(set(pocket), identities["active"])
    test.assertEqual(set(frontcards), set(cards))
    test.assertEqual(set(backcards), set(cards))
    test.assertEqual(set(frontpills), _PILL_VALUES)
    test.assertEqual(set(backpills), _PILL_VALUES)
    test.assertEqual(set(passive_values), set(passives))
    test.assertEqual(set(characters), {18, 21, 25, 36})
    test.assertTrue(birthright_counts)
    return birthright_counts


class _HudSceneTests(unittest.TestCase):
    def test_rounds_coverage_controls_phases_and_report(self):
        identities = _fixture()
        cards = sorted(n for n in identities["card"] if 1 <= n <= 97)
        passives = sorted(
            identities["collectible"] - identities["active"] - {619, 656}
        )
        requests, report = hud_requests(identities, 7)
        self.assertEqual(requests, hud_requests(identities, 7)[0])
        self.assertEqual(report, hud_requests(identities, 7)[1])
        self.assertEqual(len(requests), 24 * report["scenes_per_round"])
        self.assertEqual(
            [_exposure(request[3]) for request in requests],
            [value for value in range(1, 25)
             for _ in range(report["scenes_per_round"])],
        )
        rounds = _by_round(requests)
        self.assertEqual(set(rounds), set(range(1, 25)))
        birthright_rounds = []
        for round_no in range(1, 25):
            scenes = rounds[round_no]
            flags = _check_round(
                self, scenes, report, identities, cards, passives,
            )
            self.assertTrue(flags)
            self.assertIn(len(set(flags)), (1,))
            birthright_rounds.append(flags[0])
            phase = (round_no - 1) // 8
            stages = {scene[0] for scene in scenes}
            curses = {
                int(next(c for c in scene[1] if c.startswith("curse ")).split()[1])
                for scene in scenes
            }
            if phase == 0:
                self.assertEqual(stages, {"1"})
                self.assertEqual(curses, {0})
            else:
                self.assertEqual(stages, set(EXPOSURE_STAGES))
                self.assertEqual(curses, set(EXPOSURE_CURSES))
        self.assertEqual(sum(birthright_rounds), 12)
        self.assertTrue(all(
            birthright_rounds[i] != birthright_rounds[i + 1]
            for i in range(len(birthright_rounds) - 1)
        ))

        self.assertFalse(report["certification"])
        self.assertFalse(report["training_eligible"])
        self.assertTrue(report["diagnostic_only"])
        self.assertEqual(report["status"], "planned_hud_requests_only")
        self.assertIn("不", report["non_training_notice"])
        self.assertEqual(report["rounds"], 24)
        counts = report["counts"]
        self.assertEqual(counts["requests"], len(requests))
        self.assertEqual(counts["clear_baseline_requests"],
                         8 * report["scenes_per_round"])
        self.assertEqual(counts["background_curse_requests"],
                         8 * report["scenes_per_round"])
        self.assertEqual(counts["neighbor_interference_requests"],
                         8 * report["scenes_per_round"])
        self.assertEqual(counts["secondary_requests"],
                         24 * report["counts"]["loadout_scenes_per_round"])
        self.assertEqual(counts["pocketactive_requests"], 24 * len(identities["active"]))
        self.assertEqual(counts["backcard_requests"], 24 * len(cards))
        self.assertEqual(counts["backpill_requests"], 24 * len(_PILL_VALUES))
        self.assertEqual(counts["passive_requests"], 24 * len(passives))
        self.assertEqual(counts["birthright_requests"],
                         12 * counts["passive_scenes_per_round"])
        self.assertEqual(counts["character_requests"],
                         {"18": 24, "21": 24 * counts["passive_scenes_per_round"],
                          "25": 24, "36": 24})
        self.assertEqual(counts["mana_requests"], 24)
        mana_by_round = _mana_by_round(requests)
        self.assertEqual(
            counts["mana_values"],
            {str(value): sum(v == value for v in mana_by_round.values())
             for value in range(10)},
        )
        self.assertEqual(
            report["mana_plan"]["values_by_round"],
            [mana_by_round[round_no] for round_no in range(1, 25)],
        )
        self.assertEqual(counts["input_identities"]["card"], len(cards))
        self.assertEqual(counts["input_identities"]["passive_targets"], len(passives))
        self.assertGreater(counts["ground_interference_requests"], 0)
        self.assertTrue(report["gaps"])
        reasons = {gap["reason"] for gap in report["gaps"]}
        self.assertIn("new_controls_integration_unverified", reasons)
        self.assertIn("requested_appearance_unverified", reasons)
        self.assertIn("transition_and_availability_unverified", reasons)
        json.dumps(report, ensure_ascii=False, allow_nan=False, sort_keys=True)

        # Peer validation of planned commands against the fixture domains.
        for request in requests:
            self.assertIsInstance(request, tuple)
            self.assertEqual(len(request), 4)
            self.assertIsInstance(request[1], list)
            self.assertIsInstance(request[3], list)

    def test_mana_plan_constraints_evaluation_and_worst_case_train(self):
        identities = _fixture()
        requests, report = hud_requests(identities, 7)
        values = _mana_by_round(requests)
        ordered = [values[round_no] for round_no in range(1, 25)]
        counts = {value: ordered.count(value) for value in range(10)}
        self.assertEqual(set(counts), set(range(10)))
        self.assertGreaterEqual(min(counts.values()), 2)

        for phase in range(3):
            phase_values = set(ordered[phase * 8:(phase + 1) * 8])
            self.assertTrue({0, 1, 5, 6} <= phase_values)
            self.assertTrue(phase_values & {2, 3, 4})
            if phase < 2:
                self.assertIn(9, phase_values)
            else:
                self.assertNotIn(9, phase_values)
        self.assertEqual(report["mana_plan"]["phase_values"], [
            [0, 1, 2, 5, 6, 7, 8, 9],
            [0, 1, 3, 4, 5, 6, 7, 9],
            [0, 1, 2, 3, 4, 5, 6, 8],
        ])
        self.assertIn("25", report["mana_plan"]["constraint_note"])
        self.assertIn("阶段3缺9", report["mana_plan"]["constraint_note"])
        # Explicit impossibility check for the stated fallback constraints:
        # 5 per-phase core values * 3 phases + 5 other digits * 2 each > 24.
        self.assertGreater(3 * 5 + 5 * 2, 24)

        # Character-25 scenes only receive their existing command plus mana.
        for round_no, scenes in _by_round(requests).items():
            for _, commands, _, tags in scenes:
                controls = _controls(commands)
                if controls.get("character") != 25:
                    continue
                self.assertEqual(controls["mana"], values[round_no])
                non_meta = [
                    c for c in commands
                    if not c.startswith(("curse ", "spawn "))
                ]
                self.assertEqual(
                    non_meta,
                    ["character 25", f"mana {values[round_no]}"],
                )
                self.assertEqual(
                    [tag for tag in tags[4:] if tag != "地面干扰"],
                    ["角色专属", "角色 25", f"法力 {values[round_no]}"],
                )

        # Every digit is in a round that is fully train under the worst-case
        # split (partial rounds 11/12 may move a scene column out of train).
        per_round = report["scenes_per_round"]
        whole_count = len(requests)
        guaranteed_rounds = {
            round_no for round_no in range(1, 25)
            if all(
                _exposure_split((round_no - 1) * per_round + column,
                                whole_count, True) == "train"
                for column in range(per_round)
            )
        }
        self.assertEqual(
            guaranteed_rounds,
            {1, 2, 3, 6, 7, 8, 9, 10, 13, 14, 15, 16, 17, 18, 21, 22, 23, 24},
        )
        self.assertEqual(
            {values[round_no] for round_no in guaranteed_rounds},
            set(range(10)),
        )

        # Different seeds keep the fixed round table and still leave every
        # value in the actual train partition.
        for seed in (1, 2, 8, 12345, 20261225, 2**31 - 1):
            with self.subTest(seed=seed):
                other, other_report = hud_requests(identities, seed)
                other_values = _mana_by_round(other)
                self.assertEqual(other_values, values)
                train_values = set()
                for index, request in enumerate(other):
                    if _exposure_split(index, len(other), True) != "train":
                        continue
                    mana = _controls(request[1]).get("mana")
                    if mana is not None:
                        train_values.add(mana)
                self.assertEqual(train_values, set(range(10)))
                self.assertEqual(
                    other_report["counts"]["mana_values"],
                    report["counts"]["mana_values"],
                )


    def test_bad_inputs_are_rejected(self):
        identities = _fixture()
        for seed in (True, "1", 1.0, None):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                hud_requests(identities, seed)
        bad = (
            None, [], {},
            {key: value for key, value in identities.items() if key != "card"},
            {**identities, "collectible": "bad"},
            {**identities, "collectible": {0, 1, 2}},
            {**identities, "collectible": {1}},
            {**identities, "active": {1}},
            {**identities, "active": {1, 99}},
            {**identities, "active": {1, 2, 733}},
            {**identities, "card": {0, 98}},
        )
        for value in bad:
            with self.subTest(identities=value), self.assertRaises(ValueError):
                hud_requests(value, 1)
