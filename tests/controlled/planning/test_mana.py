"""Regression checks for the character-25 mana control and HUD readback."""

import unittest

from isaacvision.controlled.capture.game import (
    _confirm_controls,
    parse_controls,
    validate_scene,
)

_MISSING = object()


def _scene(**changes):
    return {"seed": 12345, "stage": None, "room": None, "expected": None,
            "commands": [], "tick": 0} | changes


def _obs(mana=0, **changes):
    hud = {
        "active": [{"item": 0} for _ in range(4)],
        "pockets": [{"card": 0, "pill": 0} for _ in range(2)],
        "trinkets": [0, 0],
        "coins": 0,
        "keys": 0,
        "bombs": 0,
        "character": 25,
        "poop_mana": mana,
        "max_poop_mana": 9,
        "poop_spells": [1, 2, 3, 4, 5, 11],
    }
    for name, value in changes.items():
        if value is _MISSING:
            del hud[name]
        else:
            hud[name] = value
    return {"hud": hud, "curses": 0, "render_ordinal": 2}


class _ManaTests(unittest.TestCase):
    def test_mana_requires_character_25_and_valid_range(self):
        for value in range(10):
            with self.subTest(value=value):
                commands = ["character 25", f"mana {value}"]
                validate_scene(_scene(commands=commands, tick=1))
                self.assertEqual(parse_controls(commands), {"character": 25, "mana": value})
        validate_scene(_scene(commands=["character 21", "birthright 1"], tick=1))
        for commands in (
            ["mana 0"],
            ["mana 9"],
            ["character 21", "mana 0"],
            ["character 18", "mana 0"],
            ["character 25", "mana 10"],
            ["character 25", "mana 0", "mana 1"],
            ["character 25", "birthright 1"],
            ["character 25", "mana 0", "birthright 1"],
        ):
            with self.subTest(commands=commands), self.assertRaises(ValueError):
                validate_scene(_scene(commands=commands, tick=1))

    def test_character_25_requires_poop_hud_structure_without_mana_command(self):
        controls = parse_controls(["character 25"])
        for mana in (0, 5, 9):
            with self.subTest(mana=mana):
                _confirm_controls(_obs(mana), controls)
        bad_fields = (
            ("poop_mana", _MISSING),
            ("poop_mana", -1),
            ("poop_mana", 10),
            ("poop_mana", True),
            ("poop_mana", 3.0),
            ("poop_mana", "3"),
            ("poop_mana", None),
            ("max_poop_mana", _MISSING),
            ("max_poop_mana", 8),
            ("max_poop_mana", 9.0),
            ("max_poop_mana", "9"),
            ("max_poop_mana", True),
            ("poop_spells", _MISSING),
            ("poop_spells", None),
            ("poop_spells", "123456"),
            ("poop_spells", [1, 2, 3, 4, 5]),
            ("poop_spells", [1, 2, 3, 4, 5, 6, 7]),
            ("poop_spells", [0, 2, 3, 4, 5, 6]),
            ("poop_spells", [1, 2, 3, 4, 5, 12]),
            ("poop_spells", [1, 2, 3, 4, 5, True]),
            ("poop_spells", [1, 2, 3, 4, 5, 6.0]),
        )
        for name, value in bad_fields:
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                _confirm_controls(_obs(0, **{name: value}), controls)

    def test_requested_mana_must_match_readback(self):
        for value in (0, 1, 3, 5, 6, 9):
            with self.subTest(value=value):
                commands = ["character 25", f"mana {value}"]
                controls = parse_controls(commands)
                _confirm_controls(_obs(value), controls)
                with self.assertRaises(ValueError):
                    _confirm_controls(_obs((value + 1) % 10), controls)
