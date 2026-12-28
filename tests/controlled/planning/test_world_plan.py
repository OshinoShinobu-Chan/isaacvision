from __future__ import annotations

import io
import json
import os
import re
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from isaacvision.controlled import __main__ as cli
from isaacvision.controlled.io import canonical, digest
from isaacvision.controlled.planning import recipe
from isaacvision.controlled.planning.rooms import catalog
from isaacvision.controlled.visual.references import reference_gaps
from isaacvision.dataset import coverage
from isaacvision.dataset.domains import field_matrix

_PROFILES = ("world-1", "world-2", "world-3", "world-4")
_SEED = 1234567
_CAP = 4
_SHARD_ROWS = 20_000
_STATIC_MINIMUM = 500
_LEVEL_TAG = re.compile(r"世界负载目标 ([0-6])")
_PROJECTILE_PREFIX = "spawn 9.0.0 "
_STATIC_SPAWNS = (
    frozenset({"1000.29.0"}),
    frozenset({"1000.30.0", "1000.153.0"}),
    frozenset(f"1000.{effect}.0" for effect in range(22, 27)),
)
_LARGE_ROOMS = 800
_LARGE_ROOM_SPLITS = {"train": 640, "validation": 80, "test": 80}
_LARGE_ROOM_SHAPES = frozenset(range(4, 13))
_WORLD_CURSES = frozenset((0, 1, 4, 8, 32, 64))
_CURSE_COMMAND = re.compile(r"curse ([0-9]+)")
_VIEW_COMMAND = re.compile(r"view (0|[1-9][0-9]*)")

_GAME_ENV = os.environ.get("IV_TEST_GAME")
_GAME = Path(_GAME_ENV) if _GAME_ENV else None
_VISUAL_ENV = os.environ.get("IV_TEST_VISUAL")
_VISUAL = Path(_VISUAL_ENV) if _VISUAL_ENV else None
_HAS_REAL = bool(
    _GAME is not None and _GAME.is_dir()
    and _VISUAL is not None and _VISUAL.is_file()
    and (_GAME / "resources-dlc3" / "stages.xml").is_file()
    and (_GAME / "resources-dlc3" / "items.xml").is_file()
    and (_GAME / "resources-dlc3" / "pocketitems.xml").is_file()
    and (_GAME / "resources-dlc3" / "rooms").is_dir()
)


def _expected_targets() -> dict[str, list[int]]:
    """Return quarter-quota targets for each split and target level."""
    size = len(_PROFILES)
    return {
        split: [row[index] // size for row in coverage.WORLD_BIN_QUOTAS]
        for index, split in enumerate(coverage.SPLITS)
    }


def _spawn_tokens(scene: dict) -> set[str]:
    return {
        command.split()[1]
        for command in scene["commands"]
        if command.startswith("spawn ")
    }


class _WorldCliTests(unittest.TestCase):
    def test_cli_accepts_four_world_profiles_and_forwards_options(self):
        parser = cli._parser()
        for profile in _PROFILES:
            args = parser.parse_args(["plan", "out", "--profile", profile])
            self.assertEqual(args.profile, profile)

        with TemporaryDirectory() as tmp:
            for profile in _PROFILES:
                folder = Path(tmp) / f"plan-{profile}"
                with self.subTest(profile=profile), patch.object(
                    cli, "plan",
                    return_value={"plan_id": "x", "profile": profile, "episodes": _SHARD_ROWS},
                ) as planned, redirect_stdout(io.StringIO()) as output:
                    code = cli.main([
                        "plan", str(folder), "--profile", profile,
                        "--seed", "4321", "--cap", "8",
                    ])
                self.assertEqual(code, 0)
                self.assertEqual(json.loads(output.getvalue()), {
                    "plan_id": "x", "profile": profile, "episodes": _SHARD_ROWS,
                })
                planned.assert_called_once()
                self.assertEqual(planned.call_args.args[0], folder)
                options = planned.call_args.kwargs
                self.assertEqual(options["profile"], profile)
                self.assertEqual(options["seed"], 4321)
                self.assertEqual(options["cap"], 8)
                self.assertIsNone(options["limit"])
                self.assertIsNone(options["custom"])
                self.assertIsNone(options["include"])

    def test_cli_rejects_world_limit_before_environment_preflight(self):
        with TemporaryDirectory() as tmp:
            for profile in _PROFILES:
                for limit, message in (
                    ("1", "cannot truncate a balanced or event plan"),
                    ("0", "invalid plan length"),
                ):
                    folder = Path(tmp) / f"{profile}-{limit}"
                    with self.subTest(profile=profile, limit=limit), patch.object(
                        recipe, "environment",
                    ) as environment, patch.object(
                        recipe, "catalog",
                    ) as catalog_mock, redirect_stdout(io.StringIO()), \
                            redirect_stderr(io.StringIO()) as error:
                        code = cli.main([
                            "plan", str(folder), "--profile", profile,
                            "--limit", limit,
                        ])
                    self.assertEqual(code, 2)
                    self.assertIn(message, error.getvalue())
                    environment.assert_not_called()
                    catalog_mock.assert_not_called()
                    self.assertFalse(folder.exists())


@unittest.skipUnless(
    _HAS_REAL,
    "set IV_TEST_GAME and IV_TEST_VISUAL to local static game/visual inventories",
)
class _WorldStaticIntegrationTests(unittest.TestCase):
    def test_real_world_profiles_follow_quota_anchor_and_static_contract(self):
        assert _GAME is not None and _VISUAL is not None
        visual = json.loads(_VISUAL.read_text(encoding="utf-8"))
        inventory = catalog(_GAME, cap=_CAP, diverse=True, seed=_SEED)
        self.assertEqual(inventory["fingerprint"], recipe._ROOM_HASH)
        recipe._destinations(inventory, _GAME)
        inventory.update(
            visual=visual,
            reference_gaps=reference_gaps(visual),
            fields=field_matrix(),
        )

        packed_rows = recipe._original_rows(inventory, _GAME, _SEED, "packed")
        self.assertGreater(len(packed_rows), 0)
        packed_digest = digest(b"".join(map(canonical, packed_rows)))
        expected_targets = _expected_targets()
        expected_total = sum(map(sum, expected_targets.values()))
        self.assertEqual(expected_total, _SHARD_ROWS)
        for row in coverage.WORLD_BIN_QUOTAS:
            for quota in row:
                self.assertEqual(quota % len(_PROFILES), 0)

        rooms_by_key = {
            (row["file"], row["index"]): row for row in inventory["rooms"]
        }
        seen_scenes: set[str] = set()
        consumed_packed: set[int] = set()
        large_layouts: set[str] = set()
        static_counts = {
            split: [0] * len(_STATIC_SPAWNS) for split in coverage.SPLITS
        }

        for profile in _PROFILES:
            with self.subTest(profile=profile):
                rows = recipe._original_rows(inventory, _GAME, _SEED, profile)
                report = inventory.get("world_requests")
                self.assertIsInstance(report, dict)
                self.assertIs(report.get("training_eligible"), False)
                positions = report.get("packed_positions")
                self.assertIsInstance(positions, list)
                self.assertEqual(report["format"], "iv-world/3")
                self.assertEqual(report["profile"], profile)
                self.assertEqual(report["packed_sha256"], packed_digest)
                self.assertEqual(report["targets"], expected_targets)
                self.assertEqual(len(rows), expected_total)

                large_positions = report.get("large_room_positions")
                self.assertIsInstance(large_positions, list)
                self.assertEqual(len(large_positions), _LARGE_ROOMS)
                self.assertTrue(all(type(number) is int for number in large_positions))
                self.assertEqual(large_positions, sorted(set(large_positions)))
                self.assertTrue(all(0 <= number < len(rows) for number in large_positions))
                large_set = set(large_positions)

                anchors: dict[int, int] = {}
                shard_packed: set[int] = set()
                for pair in positions:
                    self.assertIsInstance(pair, list)
                    self.assertEqual(len(pair), 2)
                    new_number, packed_number = pair
                    self.assertIs(type(new_number), int)
                    self.assertIs(type(packed_number), int)
                    self.assertIn(new_number, range(len(rows)))
                    self.assertIn(packed_number, range(len(packed_rows)))
                    self.assertNotIn(new_number, anchors)
                    self.assertNotIn(packed_number, shard_packed)
                    anchors[new_number] = packed_number
                    shard_packed.add(packed_number)
                self.assertTrue(large_set.isdisjoint(anchors))

                counts = {split: [0] * 7 for split in coverage.SPLITS}
                large_splits = {split: 0 for split in coverage.SPLITS}
                large_shapes: set[int] = set()
                large_curses: set[int] = set()
                for number, row in enumerate(rows):
                    self.assertEqual(row["number"], number)
                    self.assertIn(row["split"], coverage.SPLITS)
                    self.assertNotIn(row["split"], ("targeted",))
                    self.assertIsInstance(row["template"], dict)
                    scene = row["scene"]
                    commands = scene["commands"]
                    self.assertLessEqual(len(commands), 128)
                    self.assertIsInstance(row["tags"], list)
                    self.assertGreater(len(row["tags"]), 1)
                    match = _LEVEL_TAG.fullmatch(row["tags"][0])
                    self.assertIsNotNone(match)
                    level = int(match.group(1))
                    counts[row["split"]][level] += 1
                    is_large = number in large_set
                    if is_large:
                        self.assertEqual(row["tags"][1], "大房间原版生成点")
                    else:
                        self.assertNotEqual(row["tags"][1], "大房间原版生成点")
                    volley = [cmd for cmd in commands if cmd.startswith("volley ")]
                    if is_large:
                        self.assertEqual(volley, [])
                    else:
                        self.assertEqual(len(volley), int(scene["tick"] > 8 and level > 0))
                    if volley:
                        tail = commands[commands.index(volley[0]) + 1:]
                        self.assertEqual(volley, [f"volley {len(tail)}"])
                        self.assertTrue(tail and all(c.startswith(_PROJECTILE_PREFIX) for c in tail))

                    if is_large:
                        self.assertEqual(scene["tick"], 30)
                        curses = [int(m.group(1)) for command in commands
                                  if (m := _CURSE_COMMAND.fullmatch(command))]
                        views = [int(m.group(1)) for command in commands
                                 if (m := _VIEW_COMMAND.fullmatch(command))]
                        self.assertEqual(len(curses), 1)
                        self.assertEqual(len(views), 1)
                        self.assertEqual(len(curses) + len(views), len(commands))
                        large_curses.add(curses[0])
                        self.assertIn(curses[0], _WORLD_CURSES)
                        large_view = views[0]
                        large_splits[row["split"]] += 1

                    rebuilt = recipe._episode(
                        number, scene, row["tags"],
                        {**row["template"], "split": row["split"]},
                    )
                    self.assertEqual(canonical(rebuilt), canonical(row))

                    scene_key = digest(canonical(scene))
                    self.assertNotIn(
                        scene_key, seen_scenes,
                        f"duplicate canonical scene at {profile} row {number}",
                    )
                    seen_scenes.add(scene_key)

                    tokens = _spawn_tokens(scene)
                    if row["split"] in ("validation", "test"):
                        for index, category in enumerate(_STATIC_SPAWNS):
                            if tokens & category:
                                static_counts[row["split"]][index] += 1

                    if number in anchors:
                        source = packed_rows[anchors[number]]
                        self.assertEqual(row["split"], source["split"])
                        for field in ("seed", "stage", "room", "tick", "expected"):
                            self.assertEqual(
                                scene[field], source["scene"][field],
                                f"{profile} row {number} changed {field}",
                            )
                        self.assertEqual(row["template"], source["template"])
                        original_commands = source["scene"]["commands"]
                        self.assertEqual(
                            commands[:len(original_commands)], original_commands,
                        )
                        added = commands[len(original_commands):]
                        if volley:
                            self.assertEqual(added[:1], volley)
                            added = added[1:]
                        self.assertGreater(len(added), 0)
                        for command in added:
                            self.assertTrue(
                                command.startswith(_PROJECTILE_PREFIX),
                                f"{profile} row {number} added non-projectile {command!r}",
                            )
                    else:
                        room = rooms_by_key.get(
                            (row["template"]["file"], row["template"]["index"]),
                        )
                        self.assertIsNotNone(room)
                        expected_template = {
                            key: room[key]
                            for key in (
                                "file", "index", "layout_sha256",
                                "record_sha256", "reason",
                            )
                        }
                        if "config_sha256" in room:
                            expected_template["config_sha256"] = room["config_sha256"]
                        self.assertEqual(row["template"], expected_template)
                        expected_split = (
                            "validation" if room["split"] == "val" else room["split"]
                        )
                        self.assertEqual(row["split"], expected_split)
                        self.assertIn(room["split"], ("train", "val", "test"))
                        self.assertEqual(
                            scene,
                            recipe._room_scene(
                                room, scene["seed"], scene["tick"], commands,
                            ),
                        )
                        if is_large:
                            self.assertEqual(room["type"], 1)
                            self.assertIn(room["shape"], _LARGE_ROOM_SHAPES)
                            large_shapes.add(room["shape"])
                            self.assertIn("destination", room)
                            self.assertNotIn("load_gap", room)
                            views = room["positions"] - int(room["multi_candidate"])
                            self.assertIn(large_view, range(views))
                            layout = room["layout_sha256"]
                            self.assertNotIn(
                                layout, large_layouts,
                                f"large room layout reused at {profile} row {number}",
                            )
                            large_layouts.add(layout)

                self.assertEqual(counts, expected_targets)
                self.assertEqual(large_splits, _LARGE_ROOM_SPLITS)
                self.assertEqual(large_shapes, set(_LARGE_ROOM_SHAPES))
                self.assertEqual(large_curses, set(_WORLD_CURSES))
                self.assertEqual(sum(map(sum, counts.values())), expected_total)
                self.assertEqual(
                    len(consumed_packed | shard_packed),
                    len(consumed_packed) + len(shard_packed),
                    f"packed source reused across shards at {profile}",
                )
                consumed_packed.update(shard_packed)
                del rows

        self.assertEqual(consumed_packed, set(range(len(packed_rows))))
        self.assertEqual(len(large_layouts), _LARGE_ROOMS * len(_PROFILES))
        self.assertEqual(len(seen_scenes), expected_total * len(_PROFILES))
        for split in ("validation", "test"):
            for index, count in enumerate(static_counts[split]):
                self.assertGreaterEqual(
                    count, _STATIC_MINIMUM,
                    f"{split} static spawn category {index} has only {count} requests",
                )
