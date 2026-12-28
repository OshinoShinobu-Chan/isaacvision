"""Bounded planning vectors for packed world requests, without running the game."""

from collections import Counter
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from isaacvision.controlled import io
from isaacvision.controlled.planning import recipe, world_scenes
from isaacvision.dataset import coverage

_SMALL_TARGETS = {split: (0,) * 7 for split in coverage.SPLITS}


def _background(split, filled):
    index = ("train", "val", "test").index(split) * 2 + int(filled)
    return {
        "file": "01.basement.stb", "index": index, "split": split,
        "type": 1, "subtype": 0, "shape": 1, "variant": index,
        "record_sha256": f"{index:064x}", "layout_sha256": f"{index + 6:064x}",
        "reason": "selected", "spawn_points": [None] if filled else [],
        "destination": {"config_stage_id": 1, "room": f"d.{index}", "stage": "1"},
    }


def _fixture():
    rooms = [_background(split, filled) for split in ("train", "val", "test") for filled in (False, True)]
    packed = []
    for room in rooms[::2]:
        for i in range(8):
            number = len(packed)
            scene = recipe._room_scene(room, 120 + number, i, [
                "curse 0", "spawn 5.100.1 200 175", "spawn 5.100.3 280 175",
                "spawn 5.350.6 200 300", "spawn 5.70.1 260 300",
            ])
            packed.append(recipe._episode(number, scene, ["fixture"], room))
    return rooms, packed


def _large_rooms():
    rooms = []
    for split in ("train", "val", "test"):
        for shape, views in enumerate((2, 2, 2, 2, 4, 3, 3, 3, 3), 4):
            for i in range(6):
                index = 100 + len(rooms)
                rooms.append({
                    **_background(split, True), "index": index, "variant": index, "shape": shape,
                    "record_sha256": f"{index:064x}", "layout_sha256": f"{index:064x}",
                    "config_sha256": f"{index:064x}", "selected": i >= 4,
                    "positions": views + int(i == 0), "multi_candidate": i == 0,
                    "destination": {"config_stage_id": 1, "room": f"d.{index}", "stage": "1"},
                    "spawn_points": [None] * (i + 1) * views,
                })
    return rooms


class _WorldRequestTests(TestCase):
    @patch.object(world_scenes, "_LARGE_TARGETS", _SMALL_TARGETS)
    def test_late_capture_keeps_the_original_tick_and_delays_only_the_added_shots(self):
        rooms, packed = _fixture()
        for row in packed:
            row["scene"]["tick"] = 30
        with patch.object(coverage, "WORLD_BIN_QUOTAS", ((32, 32, 32),) * 7):
            requests = list(world_scenes.requests(rooms, packed, 1234567, "world-1"))
        for level, _, commands, tick, _, anchor in requests:
            delayed = [c for c in commands if c.startswith("volley ")]
            if tick <= 8 or not level:
                self.assertFalse(delayed)
                continue
            self.assertEqual(len(delayed), 1)
            index = commands.index(delayed[0])
            shots = commands[index + 1:]
            self.assertEqual(delayed, [f"volley {len(shots)}"])
            self.assertTrue(shots and all(c.startswith("spawn 9.0.0 ") for c in shots))
            if anchor:
                self.assertEqual(tick, 30)
                self.assertEqual(commands[:index], anchor["scene"]["commands"])

    def test_heaviest_packed_prefix_can_still_receive_a_projectile_in_bin_two(self):
        _, packed = _fixture()
        prefix = packed[0]["scene"]["commands"]
        for value in range(5):
            with self.subTest(value=value):
                extra = world_scenes._barrage(2, bytes([value]) * 32, prefix, moving=False)
                self.assertGreaterEqual(len(extra), 1)
                self.assertLess(13 + len(extra), coverage.WORLD_BIN_THRESHOLDS[2])
                self.assertTrue(all(cmd.startswith("spawn 9.0.0 ") for cmd in extra))
        with self.assertRaisesRegex(ValueError, "budget"):
            world_scenes._barrage(2, bytes(32), prefix * 8, moving=False)

    @patch.object(world_scenes, "_LARGE_TARGETS", _SMALL_TARGETS)
    def test_every_cell_and_anchor_is_rebuilt_and_bound_exactly_once(self):
        rooms, packed = _fixture()
        before = deepcopy((rooms, packed))

        def pack(source, game, seed):
            source["exposure_requests"] = {"profile": "packed", "training_eligible": False}
            return packed

        covered, distinct = Counter(), set()
        with patch.object(coverage, "WORLD_BIN_QUOTAS", ((32, 32, 32),) * 7), \
                patch.object(recipe, "_packed_rows", side_effect=pack):
            for profile in world_scenes.PROFILES:
                inventory = {"rooms": rooms, "visual": {}}
                rows = recipe._original_rows(inventory, None, 1234567, profile)
                other = {"rooms": rooms[::-1], "visual": {}}
                self.assertEqual(rows, recipe._original_rows(other, None, 1234567, profile))
                report = inventory["world_requests"]
                self.assertEqual(other["world_requests"], report)
                self.assertIs(report["training_eligible"], False)
                self.assertEqual(report["packed_sha256"], io.digest(b"".join(map(io.canonical, packed))))
                self.assertEqual(Counter((r["split"], r["tags"][0]) for r in rows),
                                 {(s, f"世界负载目标 {i}"): 8 for s in coverage.SPLITS for i in range(7)})
                for row in rows:
                    key = io.canonical(row["scene"])
                    self.assertNotIn(key, distinct)
                    distinct.add(key)
                for new, old in report["packed_positions"]:
                    covered[old] += 1
                    a, b = packed[old], rows[new]
                    for key in ("split", "template"):
                        self.assertEqual(a[key], b[key])
                    prefix = a["scene"]["commands"]
                    self.assertLess(len(prefix), len(b["scene"]["commands"]))
                    self.assertEqual({**b["scene"], "commands": b["scene"]["commands"][:len(prefix)]},
                                     a["scene"])
        self.assertEqual(covered, dict.fromkeys(range(24), 1))
        self.assertEqual((rooms, packed), before)

    def test_large_rooms_replace_only_native_slots_across_all_shards(self):
        rooms, packed = _fixture()
        for room in rooms:
            room["selected"] = True
        large = _large_rooms()
        rooms += large
        # An alias of a baseline layout cannot compete as a new layout.
        rooms.append({**large[4], "selected": False, "index": 600})
        rooms.append({**large[2], "index": 601})
        before = deepcopy((rooms, packed))
        seen = set()
        quotas = {s: (0, 2, 2, 2, 1, 1, 1) for s in coverage.SPLITS}
        def compile_rows(profile, targets, catalog):
            with patch.object(coverage, "WORLD_BIN_QUOTAS", ((64, 64, 64),) * 7), \
                    patch.object(world_scenes, "_LARGE_TARGETS", targets):
                return list(world_scenes.requests(catalog, packed, 1234567, profile))

        for profile in world_scenes.PROFILES:
            old = compile_rows(profile, _SMALL_TARGETS, rooms)
            new = compile_rows(profile, quotas, rooms)
            self.assertEqual(new, compile_rows(profile, quotas, rooms[::-1]))
            tally = Counter()
            for original, replacement in zip(old, new, strict=True):
                if original == replacement:
                    continue
                level, room, commands, tick, kind, anchor = replacement
                self.assertEqual((original[0], original[4], original[5]), (level, "原版生成点", None))
                self.assertEqual((kind, anchor, tick), ("大房间原版生成点", None, 30))
                self.assertEqual(room["split"], original[1]["split"])
                self.assertFalse(room["selected"])
                self.assertNotIn(room["layout_sha256"], seen)
                seen.add(room["layout_sha256"])
                self.assertEqual(len(commands), 2)
                self.assertRegex(commands[0], r"^curse (0|1|4|8|32|64)$")
                views = room["positions"] - int(room["multi_candidate"])
                self.assertIn(commands[1], [f"view {v}" for v in range(views)])
                tally[room["split"], room["shape"]] += 1
            self.assertEqual(tally, {(s, k): 1 for s in ("train", "val", "test") for k in range(4, 13)})
        self.assertEqual(seen, {r["layout_sha256"] for r in large if not r["selected"]})
        self.assertEqual((rooms, packed), before)

    def test_insufficient_independent_layouts_or_native_slots_never_silently_shrink(self):
        rooms, packed = _fixture()
        for room in rooms:
            room["selected"] = True
        large = _large_rooms()
        with patch.object(world_scenes, "_LARGE_TARGETS", {s: (0, 9, 0, 0, 0, 0, 0) for s in coverage.SPLITS}):
            for invalid in ([], [r for r in large if r["shape"] != 9], large[:20] * 4):
                with self.subTest(size=len(invalid)), self.assertRaisesRegex(ValueError, "large room"):
                    list(world_scenes.requests(rooms + invalid, packed, 123, "world-1"))
            with patch.object(coverage, "WORLD_BIN_QUOTAS", ((32, 32, 32),) * 7), \
                    self.assertRaisesRegex(ValueError, "native slots"):
                list(world_scenes.requests(rooms + large, packed, 123, "world-1"))

    def test_invalid_shard_quota_anchor_and_missing_background_fail_closed(self):
        rooms, packed = _fixture()
        with self.assertRaisesRegex(ValueError, "profile"):
            world_scenes.targets("world-5")
        with patch.object(coverage, "WORLD_BIN_QUOTAS", ((8, 8, 5),) * 7), \
                self.assertRaisesRegex(ValueError, "indivisible"):
            world_scenes.targets("world-1")
        with self.assertRaisesRegex(ValueError, "invalid packed"):
            next(world_scenes.requests(rooms, packed[1:], 123, "world-1"))
        with self.assertRaisesRegex(ValueError, "backgrounds for train"):
            next(world_scenes.requests(rooms[1:], packed, 123, "world-1"))
        with patch.object(coverage, "WORLD_BIN_QUOTAS", ((4, 4, 4),) * 7), \
                self.assertRaisesRegex(ValueError, "exceed world request slots"):
            next(world_scenes.requests(rooms, [{**a, "split": "train"} for a in packed], 123, "world-1"))
