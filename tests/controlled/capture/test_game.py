"""Unit and opt-in local integration checks for the Wine capture driver."""

import json
import os
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from isaacvision.controlled.capture.game import (
    Game,
    _confirm_controls,
    check_door_event,
    check_room_controls,
    parse_controls,
    validate_scene,
)


def _scene(**changes):
    return {"seed": 12345, "stage": None, "room": None, "expected": None,
            "commands": [], "tick": 0} | changes


class _ControlTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.source = Path(directory.name) / "source"
        self.source.mkdir()
        self.scratch = Path(directory.name) / "scratch"
        self.scratch.mkdir()
        self.wine = Path(directory.name) / "wine"
        self.wine.touch()
        self.game = Game(self.source, self.wine, self.scratch)

    def test_command_and_seed_boundaries(self):
        validate_scene(_scene(seed=1))
        validate_scene(_scene(seed=2**31 - 1, room="d.1", stage="1", tick=600,
                         commands=["spawn 5.100.1 200 200", "spawn 9.0.0 300 200 -5 4"]))
        for invalid in (
            {"seed": 0}, {"seed": True}, {"seed": 2**31}, {"tick": -1}, {"tick": 0.0},
            {"room": "d.1\nrestart"}, {"stage": "1;reset"}, {"stage": "15"},
            {"commands": "spawn 5.100.1 200 200"}, {"commands": ["restart"]},
            {"commands": ["spawn 5.100.0 1 2"]}, {"commands": ["spawn 5.100.1 1 2\n"]},
            {"commands": ["spawn 9.0.0 1 2"] * 129}, {"commands": ["lua return true"]},
            {"expected": {}}, {"unknown": True},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_scene(_scene(**invalid))

    def test_zero_decoration_roll_is_rejected_only_for_goto(self):
        for stage in (None, "1"):
            validate_scene(_scene(stage=stage, seed=2))
            for room in ("d.36", "s.shop.1"):
                for seed in (1, 3):
                    validate_scene(_scene(stage=stage, room=room, seed=seed))
                with self.subTest(stage=stage, room=room), self.assertRaisesRegex(
                        ValueError, "zero decoration RNG"):
                    validate_scene(_scene(stage=stage, room=room, seed=2))

    def test_delayed_volley_is_a_bounded_final_projectile_batch(self):
        projectile = "spawn 9.0.0 200 240 0 0"
        icon = "spawn 5.100.1 200 175"
        scene = _scene(stage="1", room="s.default.2", tick=30, expected={
            "type": 1, "variant": 2, "subtype": 0, "shape": 1, "config_stage_id": 0},
            commands=["curse 0", icon, "render 1", "volley 2", projectile, projectile])
        for tick in (9, 30, 40):
            validate_scene(scene | {"tick": tick})
        for bad in ({"room": None}, {"expected": None}, {"stage": None}, {"tick": 8}, {"tick": 41},
                    {"commands": ["volley 0"]}, {"commands": ["volley 2", projectile]},
                    {"commands": ["volley 1", projectile, projectile]},
                    {"commands": ["volley 1", "render 2"]}, {"commands": ["volley 1", icon]},
                    {"commands": ["volley 1", "spawn 9.0.1 200 250 0 0"]},
                    {"commands": ["volley 1", "volley 1", projectile]},
                    {"commands": ["volley 109", *([projectile] * 109)]}):
            with self.subTest(change=bad), self.assertRaises(ValueError):
                validate_scene(scene | bad)

    def test_volley_readback_checks_the_actual_update_count_and_seeds(self):
        controls = {"volley": 2}
        commands = ["spawn 5.100.1 200 175", "volley 2", "spawn 9.0.0 200 225 -1 2", "spawn 9.0.0 240 220"]
        icon = {"type": 5, "variant": 100, "subtype": 1, "init_seed": 12348,
                "x": 200., "y": 175., "vx": 0., "vy": 0.}
        first = {"type": 9, "variant": 0, "subtype": 0, "init_seed": 12349,
                 "x": 200., "y": 225., "vx": -1., "vy": 2.}
        second = dict(first, init_seed=12350, x=240., y=220., vx=0., vy=0.)
        shots = [first, second]
        obs = {"seed": 12345, "tick": 30, "curses": 0, "volley_tick": 26,
               "volley_count": 2, "spawned": [icon, *shots]}
        with self.assertRaisesRegex(ValueError, "volley"):
            check_room_controls(obs, controls)
        check_room_controls(obs, controls, commands=commands)
        for change in ({"volley_tick": 25}, {"volley_tick": 26.0}, {"tick": 31}, {"volley_count": 1},
                       {"volley_count": 2.0}, {"spawned": shots}, {"spawned": [icon, *shots[::-1]]},
                       {"spawned": [icon, first | {"variant": False}, second]},
                       {"spawned": [icon, first, second | {"vx": False}]},
                       {"spawned": [icon, first | {"x": 999., "y": -999., "vx": 40., "vy": 40.}, second]},
                       {"spawned": [icon, first, {k: v for k, v in second.items() if k != "y"}]},
                       {"spawned": [icon | {"type": 4}, *shots]},
                       {"spawned": [first | {"init_seed": 12348}, second | {"init_seed": 12349}]}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "volley"):
                check_room_controls(obs | change, controls, commands=commands)
        for key in ("volley_tick", "volley_count"):
            with self.assertRaisesRegex(ValueError, "volley"):
                check_room_controls({k: v for k, v in obs.items() if k != key}, controls, commands=commands)
            with self.assertRaisesRegex(ValueError, "volley"):
                check_room_controls({"curses": 0, key: None}, {})

    def test_door_event_is_limited_to_one_existing_slot_in_the_fresh_room(self):
        scene = _scene(seed=1234567, tick=12, commands=["closedoor 3"])
        for slot in (0, 2, 3):
            for tail in ([], ["render 1"], ["render 2"]):
                validate_scene(scene | {"commands": [f"closedoor {slot}", *tail]})
            obs = {"doors": [{"slot": i} for i in (0, 2, 3)], "door_setup": slot}
            check_door_event(obs, {"closedoor": slot})
            with self.assertRaises(ValueError):
                check_door_event(obs, {})
            for bad in ({"door_setup": False}, {"door_setup": 1}, {"door_setup": None},
                        {"doors": [{"slot": i} for i in (0, 2, 2)]}, {"doors": obs["doors"][:2]}):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    check_door_event(obs | bad, {"closedoor": slot})
        for change in ({"seed": 1}, {"stage": "1"}, {"room": "d.36"}, {"tick": 13},
                       {"commands": ["closedoor 1"]}, {"commands": ["closedoor 4"]},
                       {"commands": ["closedoor 0", "closedoor 2"]},
                       {"commands": ["closedoor 3", "curse 8"]},
                       {"commands": ["closedoor 3", "spawn 4.0.0 400 210"]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_scene(scene | change)

    def test_extended_controls_are_coupled_and_checked_after_capture(self):
        for commands in (["secondary 44"], ["active 33", "secondary 33"], ["backcard 4"],
                         ["card 4", "backpill 1"], ["card 4", "pocketactive 44"],
                         ["pill 1", "backpill 2048"], ["character 1"], ["character 25", "bombs 99"],
                         ["birthright 1"], ["character 21", "passive1 2"],
                         ["character 21", "passive0 2", "passive1 2"],
                         ["character 21", "passive0 656"], ["character 18", "passive0 1"]):
            with self.subTest(commands=commands), self.assertRaises(ValueError):
                validate_scene(_scene(commands=commands, tick=1))
        with self.assertRaisesRegex(ValueError, "settling"):
            validate_scene(_scene(commands=["character 18"]))
        hud = {"active": [{"item": i} for i in (33, 44, 35, 0)],
               "pockets": [{"pill": n, "card": 0} for n in (1, 2062)],
               "coins": 0, "bombs": 0, "keys": 0, "trinkets": [0, 0],
               "character": 21, "confirmed_inventory": [619, 1, 2]}
        obs = {"hud": hud, "curses": 0, "render_ordinal": 2}
        for commands in (["active 33", "secondary 44", "pocketactive 35"],
                         ["pill 1", "backpill 2062"],
                         ["character 21", "birthright 1", "passive0 1", "passive1 2"]):
            validate_scene(_scene(commands=commands, tick=1))
            _confirm_controls(obs, parse_controls(commands))
        for commands in (["active 33", "secondary 35"], ["pill 1", "backpill 14"],
                          ["character 21", "passive0 3"], ["character 25"]):
            with self.subTest(commands=commands), self.assertRaises(ValueError):
                _confirm_controls(obs, parse_controls(commands))

    def test_resource_setup_is_independent_of_displayed_icon(self):
        commands = ["goldenkey 1", "goldenbomb 1", "bombs 3", "gigabombs 2"]
        validate_scene(_scene(commands=commands, tick=12))
        self.assertEqual(parse_controls(commands),
                         {"goldenkey": 1, "goldenbomb": 1, "bombs": 3, "gigabombs": 2})
        for invalid in (["goldenbomb 0"], ["goldenkey 2"], ["gigabombs 1"],
                        ["bombs 1", "gigabombs 2"], ["character 25", "goldenbomb 1"]):
            with self.subTest(commands=invalid), self.assertRaises(ValueError):
                validate_scene(_scene(commands=invalid, tick=12))

    def test_two_trinkets_must_round_trip_in_physical_slot_order(self):
        hud = {"active": [{"item": 0}] * 4, "pockets": [{"card": 0, "pill": 0}] * 2,
               "character": 0, "coins": 0, "keys": 0, "bombs": 1}
        obs = {"curses": 0, "render_ordinal": 2}
        for first, second in ((1, 55), (32769, 1), (1, 32769), (20, 20), (166, 32957)):
            commands = [f"backtrinket {second}", f"trinket {first}"]
            validate_scene(_scene(commands=commands, tick=30))
            controls = parse_controls(commands)
            self.assertEqual(controls, {"trinket": first, "backtrinket": second})
            _confirm_controls(obs | {"hud": hud | {"trinkets": [first, second]}}, controls)
            for bad in ([first, 0], [first, True], [first], [first, second, 0], None):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    _confirm_controls(obs | {"hud": hud | {"trinkets": bad}}, controls)
        for commands in (["backtrinket 1"], ["trinket 1", "backtrinket 32768"],
                         ["trinket 1", "backtrinket 190"], ["trinket 1", "backtrinket 32958"],
                         ["trinket 1", "backtrinket 2", "backtrinket 3"],
                         ["character 21", "trinket 1", "backtrinket 2"]):
            with self.subTest(commands=commands), self.assertRaises(ValueError):
                validate_scene(_scene(commands=commands, tick=30))

    def test_external_overlay_edges_are_not_general_keyboard_commands(self):
        for key in (1, 2):
            validate_scene(_scene(commands=[f"overlay {key}"]))
        for changes in ({"commands": ["overlay 3"]}, {"commands": ["overlay Escape"]},
                        {"commands": ["overlay 1", "render 1"]},
                        {"commands": ["overlay 1", "spawn 9.0.0 100 100"]},
                        {"commands": ["overlay 1"], "tick": 1},
                        {"commands": ["overlay 2"], "stage": "1"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_scene(_scene(**changes))

    def test_refuses_private_data_and_invalid_game_before_launch(self):
        with patch("subprocess.Popen") as launch:
            unrelated = self.scratch / "savedatapath.txt"
            unrelated.write_bytes(b"existing")
            with self.assertRaisesRegex(ValueError, "empty"), self.game:
                self.fail("unexpected startup")
            self.assertEqual(unrelated.read_bytes(), b"existing")
            unrelated.unlink()
            (self.source / "isaac-ng.exe").write_bytes(b"unknown version")
            with self.assertRaisesRegex(ValueError, "unsupported"), self.game:
                self.fail("unexpected startup")
            self.assertFalse(list(self.scratch.iterdir()))
            launch.assert_not_called()

    def test_environment_and_lifetime(self):
        for override in ({"HOME": "/"}, {"WINEPREFIX": "/old"}, {"DISPLAY": ":1"},
                         {"IV_GL_DIR": "relative"}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                Game(self.source, self.wine, self.scratch, extra_env=override)
        with self.assertRaisesRegex(RuntimeError, "not running"):
            self.game.capture(_scene())

    def test_response_ownership_errors_and_deadline(self):
        self.game._mailbox = self.scratch / "save1.dat"
        with patch.object(self.game, "_alive"):
            for packet, error in (
                (b"R old\n{}\nEND", "mismatched"),
                (b"E now\nwrong room\nEND", "wrong room"),
                (b"x" * 2**20, "oversized"),
            ):
                self.game._mailbox.write_bytes(packet)
                with self.assertRaisesRegex(RuntimeError, error):
                    self.game._receive("now", float("inf"))
            with self.assertRaises(TimeoutError):
                self.game._receive("now", 0)

    def test_cleanup_on_late_startup_failure(self):
        with (patch("isaacvision.controlled.capture.game._install"),
              patch("subprocess.Popen") as launch, patch("subprocess.run"),
              patch("select.select", return_value=([1], [], [])),
              patch("os.read", return_value=b"10\n"),
              patch.object(self.game, "_start", side_effect=TimeoutError)):
            proc = launch.return_value
            proc.poll.return_value = None
            proc.wait.side_effect = [subprocess.TimeoutExpired("wine", 3), 0, 0]
            with self.assertRaises(TimeoutError), self.game:
                self.fail("startup unexpectedly succeeded")
            self.assertEqual(proc.terminate.call_count, 2)
            proc.kill.assert_called_once()
            self.assertFalse(list(self.scratch.iterdir()))


@unittest.skipUnless(os.environ.get("IV_TEST_WINE"), "set IV_TEST_WINE for local game integration")
class _WineTests(unittest.TestCase):
    def test_late_world_capture_preserves_pickup_and_changes_only_spawn_schedule(self):
        # world-1 #18226. Check the actual presentation separately from the
        # immediately recorded spawns. Neither readback certifies a B box.
        scene = _scene(seed=410541923, stage="3", room="d.170", tick=30,
                       expected={"config_stage_id": 4, "type": 1, "variant": 170, "subtype": 0, "shape": 1})
        prefix = ["curse 1", "spawn 5.57.1 250 250"]
        shots = [f"spawn 9.0.0 {x} {y} 0 0" for x, y in (
            (500, 179), (375, 207), (257, 244), (139, 281), (450, 272), (333, 307), (207, 345))]
        source = Path(os.environ.get("IV_TEST_GAME", "runs/game"))
        wine = Path(os.environ["IV_TEST_WINE"])
        with TemporaryDirectory() as directory, Game(source, wine, Path(directory)) as game:
            for tick, delayed in ((30, False), (30, True), (30, False), (9, True), (40, True)):
                with self.subTest(tick=tick, delayed=delayed):
                    commands = prefix + (["volley 7"] if delayed else []) + shots
                    _, obs = game.capture({**scene, "commands": commands, "tick": tick})
                    self.assertEqual(obs.get("volley_tick"), tick - 4 if delayed else None)
                    self.assertEqual(obs.get("volley_count"), 7 if delayed else None)
                    self.assertEqual([e["init_seed"] for e in obs["spawned"]],
                                     list(range(scene["seed"] + 3, scene["seed"] + 11)))
                    self.assertEqual([e["init_seed"] for e in obs["entities"] if e["type"] == 5],
                                     [scene["seed"] + 3])
                    visible = [(e["init_seed"], e["frame"]) for e in obs["entities"] if e["type"] == 9]
                    self.assertCountEqual(visible, [(scene["seed"] + i, 4) for i in range(4, 11)]
                                          if delayed else [])

    def test_explicit_curse_overrides_labyrinth_without_changing_the_seed(self):
        # pilot 1773 rolls Curse of the Labyrinth on the requested floor.
        # Compare against native rolls on both sides of the controlled runs.
        source = Path(os.environ.get("IV_TEST_GAME", "runs/game"))
        wine = Path(os.environ["IV_TEST_WINE"])
        seed = 1019583331
        scene = _scene(seed=seed, stage="3", room="d.170", tick=4,
                       expected={"config_stage_id": 4, "type": 1, "variant": 170,
                                 "subtype": 0, "shape": 1})
        with TemporaryDirectory() as directory, Game(source, wine, Path(directory)) as game:
            for requested in (None, 0, 1, 4, 8, 32, 64, None):
                with self.subTest(requested=requested):
                    commands = [] if requested is None else [f"curse {requested}"]
                    _, obs = game.capture({**scene, "commands": commands})
                    self.assertEqual((obs["seed"], obs["spawn_seed"], obs["decoration_seed"],
                                      obs["award_seed"]), (seed, seed, seed + 1, seed + 2))
                    self.assertEqual((obs["stage"], obs["stage_type"], obs["room_index"]), (3, 0, -3))
                    self.assertIs(type(obs["curses"]), int)
                    self.assertEqual(obs["curses"], 2 if requested is None else requested)

    def test_special_room_award_seed_after_initial_shop_stock(self):
        source = Path(os.environ.get("IV_TEST_GAME", "runs/game"))
        wine = Path(os.environ["IV_TEST_WINE"])
        with TemporaryDirectory() as directory, Game(source, wine, Path(directory)) as game:
            for room, seed, expected in (
                ("s.shop.1", 776620146, 3500524191),
                ("s.devil.3", 776620146, 3275091106),
                ("s.shop.7", 776620146, 1404368531),
                ("s.devil.5", 776620146, 776620148),
                ("s.shop.1", 776620138, 3189518589),
                ("s.shop.7", 776620138, 1560252612),
                ("s.devil.3", 776620145, 1605526212),
                ("s.angel.40", 776620146, 3299648021),
                ("s.blackmarket.0", 776620146, 3275091106),
                ("s.devil.24", 776620145, 1605526212),
                ("s.devil.24", 776620146, 3275091106),
                ("d.969", 776620135, 985889288),
                ("d.969", 776620146, 776620148),
                ("d.36", 776620146, 776620148),
            ):
                with self.subTest(room=room, seed=seed):
                    _, obs = game.capture(_scene(seed=seed, stage="1", room=room,
                                                 commands=["curse 0"], tick=5))
                    self.assertEqual((obs["spawn_seed"], obs["decoration_seed"], obs["award_seed"]),
                                     (seed, seed + 1, expected))

    def test_new_runs_template_and_render_markers(self):
        source = Path(os.environ.get("IV_TEST_GAME", "runs/game"))
        wine = Path(os.environ["IV_TEST_WINE"])
        with TemporaryDirectory() as directory:
            scratch = Path(directory) / "scratch"
            scratch.mkdir()
            env = {"IV_GL_DIR": directory}
            with Game(source, wine, scratch, extra_env=env) as game:
                pixels, first = game.capture(_scene(seed=1))
                self.assertEqual(len(pixels), 854 * 480 * 3)
                self.assertGreater(len(set(pixels)), 32)
                self.assertEqual(first["seed"], 1)
                self.assertEqual(first["binding"], "unbound")
                self.assertEqual(first["spawned"], [])
                self.assertEqual(first["players"], 1)
                self.assertFalse(first["greedy"])
                with self.assertRaisesRegex(RuntimeError, "goto failed"):
                    game.capture(_scene(stage="1", room="d.9999999"))
                expected = {"type": 1, "variant": 1, "subtype": 0, "shape": 1}
                _, second = game.capture(_scene(stage="1", room="d.1", tick=20,
                                                expected=expected,
                                                commands=["spawn 5.100.1 200 200"]))
                json.dumps(second, allow_nan=False)
                self.assertEqual(second["tick"], 20)
                self.assertEqual(second["seed"], 12345)
                self.assertEqual(second["spawn_seed"], 12345)
                self.assertEqual({k: second[k] for k in expected}, expected)
                self.assertTrue(any(
                    (e["type"], e["variant"], e["subtype"], e["frame"]) == (5, 100, 1, 20)
                    for e in second["entities"]
                ))
                self.assertNotEqual(first["bind_token"], second["bind_token"])
                log = game.log_path.read_bytes()
                for observation in (first, second):
                    token = observation["bind_token"]
                    self.assertRegex(token, "^[0-9a-f]{64}$")
                    self.assertTrue(observation["gl_markers_logged"])
                    for event in ("ARM", "BIND"):
                        self.assertEqual(log.count(f"IV_{event} {token}".encode()), 1)
            self.assertFalse(list(scratch.iterdir()))
