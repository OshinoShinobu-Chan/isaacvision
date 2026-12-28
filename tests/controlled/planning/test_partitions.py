import copy
import tempfile
import unittest
from pathlib import Path

from isaacvision.controlled.capture.game import identity_domains
from isaacvision.controlled.planning.combat import combat_scenes
from isaacvision.controlled.planning.creep_scenes import creep_requests
from isaacvision.controlled.planning.exposures import icon_scenes
from isaacvision.controlled.planning.hud_scenes import hud_requests
from isaacvision.controlled.planning.pickups import pickup_requests
from isaacvision.controlled.planning.recipe import (
    _backgrounds,
    _episode,
    _exposure_rows,
    _exposure_split,
    _room_scene,
    _seed,
)

_PACKED = ("icons", "hud")
_UNPACKED = ("combat", "pickups", "creeps")
_ALL_PROFILES = (*_PACKED, *_UNPACKED)
_TARGETS = {
    "train": (0, "s.default.2"),
    "val": (36, "d.119"),
    "test": (4, "d.170"),
}


def _background(split):
    stage_id, room = _TARGETS[split]
    stage = {"train": "1", "val": "9", "test": "11a"}[split]
    return {
        "type": 1, "variant": int(room.rsplit(".", 1)[1]), "subtype": 0, "shape": 1,
        "spawn_points": [], "destination": {
            "stage": stage, "room": room, "config_stage_id": stage_id,
        },
        "split": split, "file": f"{split}.stb", "index": 0,
        "layout_sha256": {"train": "a" * 64, "val": "b" * 64, "test": "c" * 64}[split],
        "record_sha256": {"train": "d" * 64, "val": "e" * 64, "test": "f" * 64}[split],
        "reason": "selected",
    }


def _background_rows():
    return [_background(split) for split in ("train", "val", "test")]


def _visual():
    actors = [
        {"id": [2, 0, 0], "animation": "gfx/combat.anm2"},
        {"id": [4, 0, 0], "animation": "gfx/combat.anm2"},
        {"id": [9, 0, 0], "animation": "gfx/combat.anm2"},
        {"id": [5, 10, 1], "animation": "gfx/pickup.anm2"},
        {"id": [1000, 22, 0], "animation": "gfx/creep.anm2"},
        {"id": [1000, 23, 0], "animation": "gfx/creep.anm2"},
    ]
    animations = {
        "gfx/combat.anm2": {"textures": ["gfx/combat.png"]},
        "gfx/pickup.anm2": {"textures": ["gfx/pickup.png"]},
        "gfx/creep.anm2": {"textures": ["gfx/creep.png"]},
    }
    return {
        "actors": actors, "animations": animations,
        "missing": [], "collisions": {}, "upload_collisions": {},
    }


def _write_game(folder):
    resources = Path(folder) / "resources-dlc3"
    resources.mkdir(parents=True)
    (resources / "items.xml").write_text(
        "<items>"
        '<active id="1" gfx="active_a.png"/>'
        '<active id="2" gfx="active_b.png"/>'
        '<passive id="3" gfx="passive_c.png"/>'
        '<trinket id="4" gfx="trinket_d.png"/>'
        "</items>",
        encoding="utf-8",
    )
    (resources / "pocketitems.xml").write_text(
        '<pocketitems><card id="1"/></pocketitems>', encoding="utf-8",
    )


def _generator_requests(profile, game, visual, seed):
    if profile == "icons":
        return [(stage, commands, 30, tags)
                for stage, commands, tags in icon_scenes(identity_domains(game), seed)]
    if profile == "hud":
        return hud_requests(identity_domains(game), seed)[0]
    if profile == "combat":
        return list(combat_scenes(visual, seed))
    if profile == "pickups":
        return pickup_requests(visual, seed)[0]
    if profile == "creeps":
        return creep_requests(visual, seed)[0]
    raise AssertionError(profile)


def _tag_value(tags, prefix):
    values = [tag for tag in tags if tag.startswith(prefix)]
    assert len(values) == 1, (prefix, values, tags)
    return values[0]


def _round_number(profile, tags):
    if profile in _PACKED:
        tag = _tag_value(tags, "曝光 ")
        return int(tag.split()[1].split("/")[0])
    if profile == "creeps":
        tag = _tag_value(tags, "轮次 ")
    else:
        tag = _tag_value(tags, "曝光 ")
    return int(tag.split()[1].split("/")[0])


def _target(profile, tags):
    if profile == "creeps":
        return _tag_value(tags, "Effect ").removeprefix("Effect ")
    return _tag_value(tags, "目标 ").removeprefix("目标 ")


def _phase(profile, round_no, tags):
    if profile == "icons":
        return ("清晰对照", "背景与诅咒", "近邻与遮挡")[(round_no - 1) // 8]
    if profile == "hud":
        return ("清晰对照", "背景与诅咒", "近邻与干扰")[(round_no - 1) // 8]
    if profile in ("combat", "pickups"):
        if round_no <= 4:
            return "清晰对照"
        if round_no <= 12:
            return "背景与诅咒"
        return "近邻与遮挡"
    if round_no <= 4:
        return "清晰基准"
    if round_no <= 12:
        return "背景与诅咒"
    return {
        13: "联合消融·重叠", 14: "联合消融·相邻",
        15: "混色干扰·重叠", 16: "遮挡对照",
    }[round_no]


def _expected_split(profile, index, count):
    if profile in _PACKED:
        per_round = count // 24
        column, exposure = index % per_round, index // per_round
        if exposure in (3, 18) or (exposure == 10 and column % 5 < 2):
            return "val"
        if exposure in (4, 19) or (exposure == 11 and column % 5 < 2):
            return "test"
        return "train"
    column, exposure = divmod(index, 16)
    if exposure == 2 or (exposure == 13 and column % 5 < 3):
        return "val"
    if exposure == 3 or (exposure == 15 and column % 5 < 3):
        return "test"
    return "train"


class _BackgroundTests(unittest.TestCase):
    def test_accepts_exact_targets_and_ignores_unrelated_rooms(self):
        rows = _background_rows()
        extra = _background("val")
        extra["destination"] = {"stage": "1", "room": "d.1", "config_stage_id": 1}
        extra["split"] = "train"
        extra["file"] = "other.stb"
        rows.append(extra)
        result = _backgrounds({"rooms": rows})
        self.assertEqual(result, {split: row for split, row in zip(
            ("train", "val", "test"), _background_rows())})
        self.assertEqual([result[split]["split"] for split in ("train", "val", "test")],
                         ["train", "val", "test"])

    def test_rejects_duplicate_missing_nonempty_wrong_split_and_dependent_layout(self):
        def duplicate(rows):
            rows.append(copy.deepcopy(rows[0]))
            rows[-1]["index"] = 1

        def missing(rows):
            rows.pop(1)

        def nonempty(rows):
            rows[0]["spawn_points"] = [{"x": 1, "y": 2}]

        def wrong_split(rows):
            rows[0]["split"] = "val"

        def swapped_splits(rows):
            rows[0]["split"], rows[1]["split"] = rows[1]["split"], rows[0]["split"]

        def wrong_type(rows):
            rows[0]["type"] = 2

        def wrong_shape(rows):
            rows[0]["shape"] = 4

        def shared_layout(rows):
            rows[1]["layout_sha256"] = rows[0]["layout_sha256"]

        def all_shared_layout(rows):
            for row in rows[1:]:
                row["layout_sha256"] = rows[0]["layout_sha256"]

        for name, mutate in (
            ("duplicate", duplicate), ("missing", missing), ("nonempty", nonempty),
            ("wrong_split", wrong_split), ("swapped_splits", swapped_splits),
            ("wrong_type", wrong_type), ("wrong_shape", wrong_shape),
            ("shared_layout", shared_layout), ("all_shared_layout", all_shared_layout),
        ):
            rows = _background_rows()
            mutate(rows)
            with self.subTest(name=name), self.assertRaises(ValueError):
                _backgrounds({"rooms": rows})


class _ExposureSplitTests(unittest.TestCase):
    def test_split_boundaries_for_packed_and_unpacked_order(self):
        for packed_columns, packed in ((5, True), (10, True), (5, False), (10, False)):
            count = packed_columns * (24 if packed else 16)
            splits = [_exposure_split(i, count, packed) for i in range(count)]
            self.assertEqual(splits, [
                _expected_split("icons" if packed else "combat", i, count)
                for i in range(count)
            ])
            per_round = count // (24 if packed else 16)
            for exposure in range(24 if packed else 16):
                if packed:
                    values = {splits[exposure * per_round + c] for c in range(per_round)}
                else:
                    values = {splits[c * 16 + exposure] for c in range(per_round)}
                if packed:
                    if exposure in (3, 18):
                        self.assertEqual(values, {"val"})
                    elif exposure in (4, 19):
                        self.assertEqual(values, {"test"})
                    elif exposure not in (10, 11):
                        self.assertEqual(values, {"train"})
                else:
                    if exposure == 2:
                        self.assertEqual(values, {"val"})
                    elif exposure == 3:
                        self.assertEqual(values, {"test"})
                    elif exposure not in (13, 15):
                        self.assertEqual(values, {"train"})
            self.assertEqual(splits.count("val"), splits.count("test"))
            self.assertGreater(splits.count("val"), 0)
            self.assertGreater(splits.count("train"), 0)


class _ExposureRowsTests(unittest.TestCase):
    def _run_profile(self, profile, seed=12345):
        with tempfile.TemporaryDirectory() as tmp:
            game = Path(tmp)
            _write_game(game)
            visual = _visual()
            inventory = {"rooms": _background_rows(), "visual": copy.deepcopy(visual)}
            rows = _exposure_rows(inventory, game, seed, profile)
            report = inventory["exposure_requests"]
            requests = _generator_requests(profile, game, visual, seed)
            return rows, report, requests

    def test_five_profiles_order_phases_stages_splits_and_reproducibility(self):
        for profile in _ALL_PROFILES:
            with self.subTest(profile=profile):
                seed = 12345
                with tempfile.TemporaryDirectory() as tmp:
                    game = Path(tmp)
                    _write_game(game)
                    visual = _visual()
                    inventory = {"rooms": _background_rows(), "visual": copy.deepcopy(visual)}
                    rows = _exposure_rows(inventory, game, seed, profile)
                    report = copy.deepcopy(inventory["exposure_requests"])
                    requests = _generator_requests(profile, game, visual, seed)

                    packed = profile in _PACKED
                    self.assertEqual(len(requests) % (24 if packed else 16), 0)
                    self.assertGreater(len(requests), 0)
                    self.assertEqual(report["profile"], profile)
                    self.assertEqual(report["rounds"], 24 if packed else 16)
                    self.assertEqual(report["order"], "round_first" if packed else "identity_first")
                    self.assertFalse(report["training_eligible"])

                    # The concrete generator order must match the split layout:
                    # 24-round profiles are round-first; 16-round profiles are
                    # identity-first with sixteen consecutive rounds per target.
                    if packed:
                        round_numbers = [_round_number(profile, request[3])
                                         for request in requests]
                        per_round = len(requests) // 24
                        self.assertEqual(round_numbers, [
                            exposure for exposure in range(1, 25)
                            for _ in range(per_round)
                        ])
                    else:
                        self.assertEqual(len(requests) % 16, 0)
                        blocks = [requests[i:i + 16] for i in range(0, len(requests), 16)]
                        identities = []
                        for block in blocks:
                            target = _target(profile, block[0][3])
                            identities.append(target)
                            self.assertEqual(
                                [_round_number(profile, request[3]) for request in block],
                                list(range(1, 17)),
                            )
                            self.assertTrue(all(_target(profile, request[3]) == target
                                                for request in block))
                        self.assertEqual(len(identities), len(set(identities)))

                    expected_splits = [
                        _expected_split(profile, i, len(requests))
                        for i in range(len(requests))
                    ]
                    self.assertEqual(set(expected_splits), {"train", "val", "test"})
                    expected_indices = [
                        i for split in ("train", "val", "test")
                        for i, value in enumerate(expected_splits) if value == split
                    ]
                    self.assertEqual(report["request_indices"], expected_indices)
                    self.assertEqual(len(rows), len(requests))
                    backgrounds = _backgrounds({"rooms": _background_rows()})
                    self.assertEqual(
                        {row["split"] for row in rows},
                        {"train", "validation", "test"},
                    )
                    for number, row in enumerate(rows):
                        request_index = expected_indices[number]
                        requested_split = expected_splits[request_index]
                        stage, commands, tick, tags = requests[request_index]
                        base = backgrounds[requested_split]
                        scene = _room_scene(
                            base, _seed(seed, profile, request_index), tick, commands,
                        )
                        if requested_split == "train":
                            scene["stage"] = stage
                        episode_tags = [tag for tag in tags if not tag.startswith("关卡 ")]
                        episode_tags.extend([f"关卡 {scene['stage']}", scene["room"]])
                        expected = _episode(number, scene, episode_tags, base)
                        self.assertEqual(row, expected)
                        self.assertEqual(row["split"],
                                         "validation" if requested_split == "val"
                                         else requested_split)
                        self.assertEqual(row["number"], number)
                        self.assertEqual(row["template"], {
                            key: base[key] for key in
                            ("file", "index", "layout_sha256", "record_sha256", "reason")
                        })
                        self.assertEqual(row["scene"]["room"], base["destination"]["room"])
                        self.assertEqual(row["scene"]["expected"]["config_stage_id"],
                                         base["destination"]["config_stage_id"])
                        round_no = _round_number(profile, tags)
                        self.assertIn(_phase(profile, round_no, tags), row["tags"])
                        stage_tags = [tag for tag in row["tags"] if tag.startswith("关卡 ")]
                        self.assertEqual(stage_tags, [f"关卡 {row['scene']['stage']}"])
                        if requested_split == "train":
                            self.assertEqual(row["scene"]["stage"], stage)
                        else:
                            self.assertEqual(row["scene"]["stage"],
                                             base["destination"]["stage"])
                            if stage != base["destination"]["stage"]:
                                self.assertNotEqual(row["scene"]["stage"], stage)

                    # Repeating the same plan is byte-for-byte stable.
                    again_inventory = {
                        "rooms": _background_rows(), "visual": copy.deepcopy(visual),
                    }
                    again_rows = _exposure_rows(again_inventory, game, seed, profile)
                    self.assertEqual(again_rows, rows)
                    self.assertEqual(again_inventory["exposure_requests"], report)

    def test_rejects_unknown_profile_and_incomplete_exposure_rounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            game = Path(tmp)
            _write_game(game)
            inventory = {"rooms": _background_rows(), "visual": _visual()}
            with self.assertRaises(ValueError):
                _exposure_rows(inventory, game, 1, "unknown")
        with self.assertRaises(ValueError):
            _exposure_rows({"rooms": _background_rows()[1:]}, None, 1, "combat")
