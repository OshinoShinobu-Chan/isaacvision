"""Check template identity independently of seeds and visible room contents."""

import os
import struct
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from isaacvision.controlled.io import canonical, digest
from isaacvision.controlled.planning.recipe import _room_rows
from isaacvision.controlled.planning.room_binding import (
    _door_slot,
    check_bound_room,
    check_template,
    config_digest,
    diagnostic_configs,
    mapped_content,
    mapped_variant,
)

_GAME_ENV = os.environ.get("IV_TEST_GAME")
_GAME = Path(_GAME_ENV) if _GAME_ENV else None


def _template():
    row = {"file": "26.the void.stb", "index": 0, "type": 1, "variant": 133, "subtype": 15,
           "shape": 6, "width": 26, "height": 7, "weight": 1., "difficulty": 5,
           "enabled_doors": [[-1, 3], [6, -1], [6, 7]],
           "spawn_points": [{"x": 9, "y": -1, "candidates": [
               {"type": 206, "variant": 0, "subtype": 0, "weight": .5},
               {"type": 1000, "variant": 0, "subtype": 0, "weight": .5}]}],
           "positions": 3, "multi_candidate": True, "split": "train", "selected": True,
           "load_gap": "missing_matching_stage_path", "record_sha256": "a"*64,
           "layout_sha256": "b"*64, "reason": "initial"}
    return {**row, "config_sha256": config_digest(row)}


class _RoomBindingTests(unittest.TestCase):
    def test_diagnostic_goto_requires_one_original_config_but_never_a_training_layout(self):
        dest = {"stage": "1", "room": "d.133", "config_stage_id": 1}
        row = _template() | {"destination": dest}
        other = row | {"destination": dict(dest, config_stage_id=2, stage="1a")}
        scene = {"room": "d.133", "stage": "1", "expected": None}
        ep = {"scene": scene, "template": None, "episode_id": "case", "split": "targeted"}
        config = [1, 133, 15, 6, 26, 7, 5, 1065353216, 11,
                  [[9, -1, [[206, 0, 0, 1056964608], [1000, 0, 0, 1056964608]]]]]
        obs = {"type": 1, "shape": 6, "variant": 133, "subtype": 15, "config_stage_id": 1,
               "stage": 1, "stage_type": 0,
               "original_variant": 133, "room_config": config, "config_type": 1, "config_shape": 6}
        for entries in ([row], [row, other]):
            pins = diagnostic_configs({"rooms": entries}, [ep])
            self.assertEqual(pins, {"case": (1, row["config_sha256"])})
            check_bound_room(ep, obs, pins["case"])
            self.assertIsNone(ep["template"])
            self.assertEqual(ep["split"], "targeted")
        for field, value in (("config_type", True), ("variant", 134), ("config_stage_id", True),
                             ("original_variant", 133.), ("shape", 7), ("room_config", config[:8] + [0, []])):
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_bound_room(ep, {**obs, field: value}, pins["case"])
        for pin in (None, (1, "c"*64), (2, row["config_sha256"])):
            with self.subTest(pin=pin), self.assertRaises(ValueError):
                check_bound_room(ep, obs, pin)
        for entries in ([], [other], [row, row], [dict(row, width=27)]):
            with self.subTest(count=len(entries)), self.assertRaises(ValueError):
                diagnostic_configs({"rooms": entries}, [ep])
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            diagnostic_configs({"rooms": [row, other]}, [ep | {"scene": scene | {"stage": None}}])
        pinned = {**scene, "expected": {"config_stage_id": 2}}
        with self.assertRaises(ValueError):
            diagnostic_configs({"rooms": [row, other]}, [ep | {"scene": pinned}])
        for stage in ("1a", "2a"):
            plan = ep | {"scene": dict(pinned, stage=stage)}
            self.assertEqual(diagnostic_configs({"rooms": [row, other]}, [plan]),
                             {"case": (2, other["config_sha256"])})
        special = dict(row, destination=dict(dest, room="s.default.133", config_stage_id=0))
        plan = ep | {"scene": dict(scene, stage="10a", room="s.default.133")}
        self.assertEqual(diagnostic_configs({"rooms": [special]}, [plan]),
                         {"case": (0, special["config_sha256"])})

    def test_new_run_needs_the_original_start_cell_and_uninterrupted_clock(self):
        config = [1, 2, 0, 1, 13, 7, 1, 1065353216, 15, []]
        expected = {"type": 1, "variant": 2, "subtype": 0, "shape": 1, "config_stage_id": 0}
        scene = {"stage": None, "room": None, "seed": 1234567, "tick": 16,
                 "expected": expected, "commands": ["spawn 9.0.0 110 175 0 0"]}
        observation = {**expected, "original_variant": 2, "config_type": 1, "config_shape": 1,
                       "room_config": config, "stage": 1, "stage_type": 0, "room_index": 84,
                       "enter_door": -1, "frame": 91, "room_frame": 91, "difficulty": 0,
                       "seed": 1234567, "tick": 16, "curses": 0}
        for template in (None, {"config_sha256": digest(canonical(config))}):
            episode = {"scene": scene, "template": template}
            check_template(episode, observation)
            for key, value in (("room_index", -3), ("enter_door", 0), ("frame", 90),
                               ("room_frame", 31), ("tick", 17), ("curses", 1), ("seed", 42),
                               ("difficulty", 1), ("stage", True), ("stage_type", 1),
                               ("room_config", [*config[:8], 7, []])):
                with self.subTest(key=key, template=template), self.assertRaisesRegex(ValueError, "start"):
                    check_template(episode, {**observation, key: value})

    def test_door_window_still_requires_the_measured_start_without_assigning_a_template(self):
        scene = {"stage": None, "room": None, "seed": 1234567, "tick": 2,
                 "expected": None, "commands": ["closedoor 0", "render 1"]}
        ep = {"scene": scene, "template": None, "split": "targeted"}
        config = [1, 2, 0, 1, 13, 7, 1, 1065353216, 15, []]
        obs = {"variant": 2, "type": 1, "shape": 1, "subtype": 0, "config_stage_id": 0,
               "original_variant": 2, "config_type": 1, "config_shape": 1, "room_config": config,
               "stage": 1, "stage_type": 0, "room_index": 84, "enter_door": -1, "frame": 77,
               "room_frame": 77, "difficulty": 0, "seed": 1234567, "tick": 2, "curses": 0}
        check_bound_room(ep, obs, None)
        self.assertIsNone(ep["template"])
        self.assertIsNone(scene["expected"])
        for key, value in (("variant", 3), ("room_frame", 17), ("frame", 78), ("tick", 1),
                           ("room_index", -3), ("stage_type", False), ("config_stage_id", 1),
                           ("original_variant", 2.), ("room_config", [*config[:8], 7, []])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_bound_room(ep, {**obs, key: value}, None)
        with self.assertRaises(ValueError):
            check_bound_room(dict(ep, split="train"), obs, None)

    def test_ordered_spawns_original_and_effective_ids_and_door_bits(self):
        template = _template()
        source = {"rooms": [template]}
        self.assertEqual(list(_room_rows(source, 7)), [])
        rows = list(_room_rows(source, 7, mapped=True))
        self.assertEqual(len(rows), 3)
        self.assertEqual([e["split"] for e in rows], ["targeted"] * 3)
        self.assertEqual(template, _template())
        row = rows[0]
        self.assertEqual(row["scene"]["room"], "d.1162")
        config = [1, 133, 15, 6, 26, 7, 5, 1065353216, 11,
                  [[9, -1, [[206, 0, 0, 1056964608], [1000, 0, 0, 1056964608]]]]]
        self.assertEqual(row["template"]["config_sha256"], digest(canonical(config)))
        obs = {**row["scene"]["expected"], "original_variant": 133, "room_config": config,
               "config_type": 1, "config_shape": 6, "stage": 1, "stage_type": 0}
        check_template(row, obs)
        for key in ("variant", "original_variant", "config_stage_id", "config_shape", "type"):
            with self.subTest(field=key), self.assertRaises(ValueError):
                check_template(row, {**obs, key: 0})
        for index in range(9):
            changed = deepcopy(config)
            changed[index] += 1
            with self.subTest(index=index), self.assertRaises(ValueError):
                check_template(row, obs | {"room_config": changed})
        for action in ("weight", "order", "missing"):
            changed = deepcopy(config)
            choices = changed[-1][0][2]
            if action == "order":
                choices.reverse()
            elif action == "missing":
                choices.pop()
            else:
                choices[0][-1] += 1
            with self.subTest(action=action), self.assertRaises(ValueError):
                check_template(row, obs | {"room_config": changed})

    def test_requested_stage_is_independent_of_template_and_config_stage(self):
        config = [1, 133, 15, 6, 26, 7, 5, 1065353216, 11,
                  [[9, -1, [[206, 0, 0, 1056964608], [1000, 0, 0, 1056964608]]]]]
        row = next(_room_rows({"rooms": [_template()]}, 7, mapped=True))
        for room, command, stage, kind, sid in (
                ("d.1162", "1", 1, 0, 1), ("d.133", "2a", 2, 1, 2),
                ("s.default.133", "10a", 10, 1, 0), ("d.133", "5c", 5, 4, 31)):
            expected = dict(row["scene"]["expected"], config_stage_id=sid, variant=int(room.split(".")[-1]))
            episode = dict(row, scene=dict(row["scene"], stage=command, room=room, expected=expected))
            obs = {**expected, "original_variant": 133, "room_config": config,
                   "config_type": 1, "config_shape": 6, "stage": stage, "stage_type": kind}
            check_bound_room(episode, obs, None)
            for change in ({"stage": stage + 1}, {"stage_type": (kind + 1) % 6},
                           {"stage": float(stage)}, {"stage_type": bool(kind)}):
                with self.subTest(command=command, change=change), self.assertRaisesRegex(ValueError, "stage"):
                    check_bound_room(episode, obs | change, None)
            # Even a self-consistent expected/observed pair must agree with
            # the configuration stage selected by the console command.
            bad = dict(expected, config_stage_id=sid + 1)
            with self.subTest(room=room), self.assertRaisesRegex(ValueError, "stage"):
                check_bound_room(dict(episode, scene=dict(episode["scene"], expected=bad)), obs | bad, None)

    def test_explicit_stage_without_goto_still_checks_the_suffix(self):
        ep = {"template": None, "scene": {"room": None, "stage": "1b", "expected": None}}
        check_bound_room(ep, {"stage": 1, "stage_type": 2}, None)
        with self.assertRaisesRegex(ValueError, "stage"):
            check_bound_room(ep, {"stage": 1, "stage_type": 1}, None)

    def test_inside_concave_corners_and_invalid_positions(self):
        for shape, x, y, slot in ((9, 6, 6, 1), (10, 19, 6, 5), (11, 6, 14, 1),
                                  (12, 19, 14, 5), (8, 6, 14, 3), (8, 19, 14, 7),
                                  (11, 12, 10, 4), (9, 12, 3, 0), (8, 26, 10, 6)):
            self.assertEqual(_door_slot(shape, x, y), slot)
        for x, y in ((19, 6), (6, 6), (0, 0)):
            with self.assertRaisesRegex(ValueError, "unsupported"):
                _door_slot(1, x, y)

    def test_isolated_mapping_cannot_address_other_files_or_records(self):
        self.assertEqual(mapped_variant("26.the void.stb", 133), 1295)
        self.assertEqual(mapped_variant("34.mortis.stb", 0), 1296)
        for name, index in (("01.basement.stb", 0), ("26.the void.stb", 134),
                            ("34.mortis.stb", False), ("34.mortis.stb", -1)):
            with self.assertRaisesRegex(ValueError, "unknown mapped"):
                mapped_variant(name, index)
        with TemporaryDirectory() as root:
            tree = Path(root) / "resources-dlc3/rooms"
            tree.mkdir(parents=True)
            (tree / "01.basement.stb").write_bytes(b"STB1")
            with self.assertRaisesRegex(ValueError, "pinned Basement"):
                mapped_content(Path(root))

    @unittest.skipUnless(
        _GAME is not None and (_GAME / "resources-dlc3/rooms/34.mortis.stb").is_file(),
        "set IV_TEST_GAME to a local game root",
    )
    def test_local_pack_changes_only_the_container_header(self):
        assert _GAME is not None
        base = _GAME
        pack = mapped_content(base)
        self.assertEqual(pack[:8], struct.pack("<4sI", b"STB1", 135))
        expected = b"".join((base / "resources-dlc3/rooms" / name).read_bytes()[8:]
                            for name in ("26.the void.stb", "34.mortis.stb"))
        self.assertEqual(pack[8:], expected)

    @unittest.skipUnless(
        os.environ.get("IV_TEST_WINE") and os.environ.get("IV_TEST_GAME"),
        "set IV_TEST_WINE and IV_TEST_GAME for the local game readback",
    )
    def test_room_config_readback_for_weighted_alternatives_and_all_shapes(self):
        from isaacvision.controlled.capture.game import Game
        from isaacvision.controlled.planning.recipe import (
            _destinations,
            _episode,
            _room_scene,
        )
        from isaacvision.controlled.planning.rooms import catalog

        game = Path(os.environ["IV_TEST_GAME"])
        inventory = catalog(game, diverse=True)
        _destinations(inventory, game)
        choices = [r for r in inventory["rooms"] if r["file"] == "01.basement.stb"
                   and r["type"] == 1 and r["subtype"] == 0 and "destination" in r]
        with TemporaryDirectory() as tmp, Game(
                game, Path(os.environ["IV_TEST_WINE"]), Path(tmp)) as instance:
            for shape in range(1, 13):
                candidates = [r for r in choices if r["shape"] == shape]
                if shape == 1:
                    candidates = [r for r in candidates if r["multi_candidate"] and r["weight"] != 1]
                row = min(candidates, key=lambda r: len(r["spawn_points"]))
                episode = _episode(shape, _room_scene(row, 1234567, 0, []), ["binding"], row)
                with self.subTest(shape=shape, destination=row["destination"]):
                    _, observation = instance.capture(episode["scene"])
                    check_template(episode, observation)
