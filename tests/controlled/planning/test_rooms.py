import json
import math
import unittest
from hashlib import sha256
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
from unittest.mock import patch

from isaacvision.controlled.planning.rooms import catalog


def _stb(*rooms):
    return pack("<4sI", b"STB1", len(rooms)) + b"".join(rooms)


def _room(variant, layout, *, room_type=1, subtype=0, difficulty=5,
          name=b"test", weight=1.0):
    return (
        pack("<IIIBh", room_type, variant, subtype, difficulty, len(name))
        + name + pack("<f", weight) + layout
    )


def _layout(*, shape=1, size=(13, 7), doors=(), points=()):
    return (
        pack("<BBBBH", *size, shape, len(doors), len(points))
        + b"".join(pack("<hhB", *door) for door in doors)
        + b"".join(
            pack("<hhB", x, y, len(candidates))
            + b"".join(pack("<HHHf", *candidate) for candidate in candidates)
            for x, y, candidates in points
        )
    )


def _entities(*types, doors=(), shape=1):
    return _layout(
        doors=doors, shape=shape,
        points=[(index, 0, ((entity_type, 0, 0, 1.0),))
                for index, entity_type in enumerate(types)],
    )


class _CatalogTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.game = Path(directory.name)
        self.rooms = self.game / "resources-dlc3" / "rooms"
        self.rooms.mkdir(parents=True)

    def test_full_fingerprint_record_and_original_layout(self):
        layout = _layout(
            shape=9,
            size=(26, 14),
            doors=((19, 14, 1), (6, -1, 1), (-1, 10, 0)),
            points=((-2, 17, ((2, 3, 4, 0.25), (65535, 6, 7, 0.75))), (3, 2, ())),
        )
        raw_room = _room(240, layout, subtype=100, name="凹角".encode(), weight=0.5)
        files = {"z.stb": _stb(raw_room), "a.stb": _stb(_room(50, _layout())), "é.stb": _stb()}
        for name, data in files.items():
            (self.rooms / name).write_bytes(data)
        (self.rooms / "greed").mkdir()
        (self.rooms / "greed" / "not-stb.stb").write_bytes(b"not read")
        (self.rooms / "notes.txt").write_bytes(b"not read")

        result = catalog(self.game)
        expected = b"".join(
            name.encode() + b"\0" + sha256(files[name]).digest() for name in sorted(files)
        )
        self.assertEqual(result["fingerprint"], sha256(expected).hexdigest())
        self.assertEqual([file["file"] for file in result["files"]], ["a.stb", "z.stb", "é.stb"])
        self.assertEqual([row["file"] for row in result["rooms"]], ["a.stb", "z.stb"])
        row = result["rooms"][1]
        self.assertEqual(
            (row["index"], row["type"], row["variant"], row["subtype"]), (0, 1, 240, 100),
        )
        self.assertEqual(
            (row["shape"], row["width"], row["height"], row["positions"]), (9, 26, 14, 4),
        )
        self.assertEqual((row["name"], row["weight"], row["difficulty"]), ("凹角", 0.5, 5))
        self.assertEqual(row["record_sha256"], sha256(raw_room).hexdigest())
        self.assertEqual(row["layout_sha256"], sha256(layout).hexdigest())
        self.assertEqual(row["enabled_doors"], [[6, -1], [19, 14]])
        self.assertEqual(row["doors"], [
            {"x": 19, "y": 14, "enabled": True},
            {"x": 6, "y": -1, "enabled": True},
            {"x": -1, "y": 10, "enabled": False},
        ])
        self.assertEqual(row["spawn_points"], [
            {"x": -2, "y": 17, "candidates": [
                {"type": 2, "variant": 3, "subtype": 4, "weight": 0.25},
                {"type": 65535, "variant": 6, "subtype": 7, "weight": 0.75},
            ]},
            {"x": 3, "y": 2, "candidates": []},
        ])
        serialized = json.dumps(result, ensure_ascii=False, allow_nan=False)
        self.assertEqual(json.loads(serialized), result)

    def test_priority_and_supplement_count_a_triple_once_per_room(self):
        path = self.rooms / "rooms.stb"
        path.write_bytes(_stb(
            _room(10, _entities(3, 3, 4)),
            _room(1, _entities(4)),
            _room(2, _entities(5)),
            _room(3, _entities(5)),
            _room(11, _entities(4), room_type=2),
            _room(12, _entities(6, shape=4)),
            _room(13, _entities(99, shape=8), room_type=25),
        ))
        result = catalog(self.game, cap=1)
        rows = {row["variant"]: row for row in result["rooms"]}
        self.assertEqual([row["index"] for row in rows.values()], list(range(7)))
        self.assertEqual({variant: row["reason"] for variant, row in rows.items()}, {
            10: "triple_priority", 1: "not_selected", 2: "triple_supplement",
            3: "not_selected", 11: "non_normal", 12: "group_within_cap", 13: "targeted_only",
        })
        self.assertEqual(rows[10]["selection_triple"], [3, 0, 0])
        self.assertEqual(rows[2]["selection_triple"], [5, 0, 0])
        self.assertEqual(rows[13]["split"], "targeted")
        self.assertFalse(rows[13]["selected"])
        stats = result["stats"]
        self.assertEqual([stats[key] for key in (
            "total", "groups", "initial_selected", "selected", "positions",
            "initial_triples", "triples", "targeted_positions",
        )], [7, 2, 3, 4, 5, 3, 4, 4])
        self.assertEqual(stats["triple_coverage"], [
            {"triple": [3, 0, 0], "templates": 1,
             "initial_selected_templates": 1, "selected_templates": 1},
            {"triple": [6, 0, 0], "templates": 1,
             "initial_selected_templates": 1, "selected_templates": 1},
            {"triple": [5, 0, 0], "templates": 2,
             "initial_selected_templates": 0, "selected_templates": 1},
            {"triple": [4, 0, 0], "templates": 3,
             "initial_selected_templates": 2, "selected_templates": 2},
        ])

    def test_priority_uses_gain_then_structure_then_variant(self):
        first_doors = ((0, -1, 1), (-1, 3, 1))
        second_doors = ((1, -1, 1),)
        first_layout = _entities(1, 2, 3, doors=first_doors)
        second_layout = _entities(1, 2, 3, doors=second_doors)
        extra_layout = _entities(2, 3, doors=second_doors)
        (self.rooms / "b.stb").write_bytes(_stb(
            _room(25, first_layout), _room(24, first_layout),
            _room(4, extra_layout), _room(6, extra_layout), _room(5, extra_layout),
        ))
        reversed_doors = ((100, 3, 0), *reversed(first_doors))
        (self.rooms / "a.stb").write_bytes(_stb(
            _room(30, first_layout),
            _room(1, _entities(1, 2, doors=first_doors)),
            _room(2, _entities(1, 2, 3, doors=reversed_doors)),
            _room(4, second_layout), _room(3, second_layout),
        ))

        result = catalog(self.game, cap=1)
        selected = {
            (row["file"], row["variant"]): row["reason"]
            for row in result["rooms"] if row["selected"]
        }
        self.assertEqual(selected, {
            ("a.stb", 2): "triple_priority",
            ("a.stb", 3): "variant_fill",
            ("b.stb", 24): "variant_fill",
            ("b.stb", 4): "variant_fill",
        })
        winner = result["rooms"][2]
        self.assertEqual(winner["selection_triple"], [1, 0, 0])
        self.assertEqual(result["stats"]["groups"], 4)
        self.assertEqual(result["stats"]["supplemental_selected"], 0)

    def test_diverse_fill_keeps_a_different_layout_and_is_reproducible(self):
        common = _layout(points=((4, 4, ((4, 0, 0, 1.0),)),))
        distinct = _layout(points=((8, 1, ((4, 0, 0, 1.0),)),))
        (self.rooms / "rooms.stb").write_bytes(_stb(
            _room(1, common), _room(2, common), _room(3, common), _room(20, distinct),
            _room(25, common, room_type=2),
        ))
        static = catalog(self.game, cap=2)
        diverse = catalog(self.game, cap=2, diverse=True, seed=21)
        other_seed = catalog(self.game, cap=2, diverse=True, seed=22)
        self.assertEqual(diverse, catalog(self.game, cap=2, diverse=True, seed=21))
        self.assertEqual(static, catalog(self.game, cap=2, seed=101))
        self.assertEqual(
            [row["variant"] for row in static["rooms"] if row["selected"]], [1, 2, 25],
        )
        for result, expected in ((diverse, [2, 20]), (other_seed, [3, 20])):
            self.assertEqual(
                [row["variant"] for row in result["rooms"] if row["reason"] == "diverse_fill"],
                expected,
            )
        self.assertEqual(static["fingerprint"], diverse["fingerprint"])
        self.assertEqual([row["split"] for row in static["rooms"]],
                         [row["split"] for row in diverse["rooms"]])

    def test_split_is_fixed_by_raw_layout_across_files_and_selection_policy(self):
        layouts = [
            _layout(points=((x, 0, ((4, 0, 0, 1.0),)),)) for x in range(64)
        ]
        same_point_different_weight = _layout(points=((0, 0, ((4, 0, 0, 0.5),)),))
        (self.rooms / "a.stb").write_bytes(_stb(*(
            _room(index, layout) for index, layout in enumerate(layouts)
        )))
        (self.rooms / "b.stb").write_bytes(_stb(
            *(_room(index, layout, room_type=2, subtype=12, name=b"\xff", weight=0.5)
              for index, layout in enumerate(reversed(layouts))),
            _room(64, same_point_different_weight, room_type=2),
        ))
        original = catalog(self.game, cap=2)
        alternate = catalog(self.game, cap=8, diverse=True, seed=3)
        first = original["rooms"][:64]
        second = original["rooms"][64:128]
        self.assertEqual({row["split"] for row in first}, {"train", "val", "test"})
        for one, two in zip(first, reversed(second), strict=True):
            self.assertEqual(one["layout_sha256"], two["layout_sha256"])
            self.assertEqual(one["split"], two["split"])
            self.assertNotEqual(one["record_sha256"], two["record_sha256"])
            self.assertIsNone(two["name"])
            self.assertEqual(two["name_hex"], "ff")
        self.assertEqual([row["split"] for row in original["rooms"]],
                         [row["split"] for row in alternate["rooms"]])
        self.assertNotEqual(first[0]["layout_sha256"], original["rooms"][-1]["layout_sha256"])
        self.assertEqual(original["stats"]["shared_layout_groups"], 64)

    def test_targeted_layout_cannot_cross_into_regular_splits(self):
        layout = _entities(12)
        (self.rooms / "rooms.stb").write_bytes(_stb(
            _room(1, layout, room_type=25), _room(2, layout, room_type=26),
        ))
        result = catalog(self.game)
        self.assertEqual([row["split"] for row in result["rooms"]], ["targeted", "targeted"])
        (self.rooms / "regular.stb").write_bytes(_stb(_room(1, layout)))
        with self.assertRaisesRegex(ValueError, "both targeted and regular"):
            catalog(self.game)

    def test_invalid_stb_files_fail_without_partial_inventory(self):
        path = self.rooms / "broken.stb"
        raw_room = _room(4, _entities(7, doors=((6, -1, 1),)))
        valid = _stb(raw_room)
        bad_name = bytearray(raw_room)
        bad_name[13:15] = pack("<h", -1)
        tests = [
            (b"STB1", "header"),
            (b"STB2" + valid[4:], "magic"),
            (pack("<4sI", b"STB1", 0xFFFFFFFF), "count limit"),
            (pack("<4sI", b"STB1", 2) + raw_room, "declared STB1 records"),
            (_stb(bytes(bad_name)), "name length"),
            (valid[:24], "declared STB1 records"),
            (valid[:-11], "layout entries"),
            (valid[:-1], "spawn candidates"),
            (valid + b"\0", "trailing bytes"),
            (_stb(raw_room, raw_room), "duplicate"),
            (_stb(_room(1, _layout(shape=255))), "dimensions or shape"),
            (_stb(_room(1, _layout(size=(13, 0)))), "dimensions or shape"),
            (_stb(_room(1, _layout(), weight=math.inf)), "weight"),
            (_stb(_room(1, _layout(points=((0, 0, ((1, 2, 3, math.nan),)),)))), "weight"),
        ]
        for data, expected in tests:
            with self.subTest(expected=expected, data=data):
                path.write_bytes(data)
                with self.assertRaisesRegex(ValueError, rf"broken\.stb.*{expected}"):
                    catalog(self.game)
        path.write_bytes(valid)
        self.assertEqual(catalog(self.game)["stats"]["total"], 1)

    def test_bounds_and_source_validation(self):
        with self.assertRaisesRegex(ValueError, "no direct .stb"):
            catalog(self.game)
        valid = _stb(_room(1, _layout()))
        (self.rooms / "a.stb").write_bytes(valid)
        (self.rooms / "b.stb").write_bytes(valid)
        for key, limit, expected in (
            ("_MAX_FILES", 1, "file count limit"),
            ("_MAX_DIRECTORY_ENTRIES", 1, "directory entry limit"),
            ("_MAX_FILE_BYTES", len(valid) - 1, "byte limit"),
            ("_MAX_CATALOG_BYTES", len(valid) * 2 - 1, "byte limit"),
            ("_MAX_ROOMS", 1, "room count limit"),
        ):
            with self.subTest(limit=key), patch(
                    f"isaacvision.controlled.planning.rooms.{key}", limit), \
                    self.assertRaisesRegex(ValueError, expected):
                catalog(self.game)
        (self.rooms / "directory.stb").mkdir()
        with self.assertRaisesRegex(ValueError, "must be a regular file"):
            catalog(self.game)
