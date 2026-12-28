"""Tests for packed exposure plans, member locking and CLI truncation guards."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from isaacvision.controlled import __main__ as cli
from isaacvision.controlled.io import canonical, digest
from isaacvision.controlled.planning.packing import pack_exposures
from isaacvision.controlled.planning.recipe import (
    _EXPOSURE_INPUTS,
    _ROOM_HASH,
    _episode,
    _exposure_rows,
    _packed_rows,
    _room_scene,
    _seed,
    load_catalog,
    load_plan,
    plan,
)

_TARGETS = {
    "train": (0, "s.default.2"),
    "validation": (36, "d.119"),
    "test": (4, "d.170"),
}


def _hash(value: int) -> str:
    return f"{value:064x}"


def _background(split: str) -> dict:
    stage_id, room = _TARGETS[split]
    stage = {"train": "1", "validation": "9", "test": "11a"}[split]
    return {
        "type": 1, "variant": int(room.rsplit(".", 1)[1]), "subtype": 0, "shape": 1,
        "spawn_points": [], "destination": {
            "stage": stage, "room": room, "config_stage_id": stage_id,
        },
        "split": split, "file": f"{split}.stb", "index": 0,
        "layout_sha256": {"train": "a" * 64, "validation": "b" * 64, "test": "c" * 64}[split],
        "record_sha256": {"train": "d" * 64, "validation": "e" * 64, "test": "f" * 64}[split],
        "reason": "selected",
    }


def _background_rows() -> list[dict]:
    return [_background(split) for split in ("train", "validation", "test")]


def _source_rows(seed: int = 12345) -> dict[str, list[dict]]:
    train = _background("train")

    def row(number: int, row_seed: int, tick: int, commands: list[str],
            tags: list[str]) -> dict:
        scene = _room_scene(train, _seed(seed, tags[0], row_seed), tick, commands)
        return _episode(number, scene, tags, train)

    return {
        "hud": [row(
            0, 111, 30, ["curse 4", "active 1"],
            ["近邻与干扰", "曝光 17/24", "HUD", "关卡 1", "s.default.2"],
        )],
        "icons": [row(
            0, 222, 30, ["curse 4", "trinket 5", "spawn 5.100.1 185 205"],
            ["近邻与遮挡", "曝光 17/24", "ICONS", "关卡 1", "s.default.2"],
        )],
        "combat": [row(
            0, 333, 16, ["curse 0", "spawn 9.0.0 230 200 1 0"],
            ["战斗", "关卡 1", "s.default.2"],
        )],
        "creeps": [row(
            0, 444, 8, ["curse 0", "spawn 1000.22.0 245 270"],
            ["生物", "关卡 1", "s.default.2"],
        )],
        "pickups": [row(
            0, 555, 12, ["curse 0", "spawn 5.10.1 200 220"],
            ["拾取", "关卡 1", "s.default.2"],
        )],
    }


def _fake_exposure_rows(rows_by_profile: dict[str, list[dict]]):
    def generate(inventory, game, seed, profile):
        rows = rows_by_profile[profile]
        packed = profile in ("hud", "icons")
        inventory["exposure_requests"] = {
            "profile": profile,
            "training_eligible": False,
            "details": {"profile": profile},
            "rounds": 24 if packed else 16,
            "order": "round_first" if packed else "identity_first",
            "request_indices": list(range(len(rows))),
        }
        return rows

    return generate


def _rebuild_expected_episode(number: int, origins: list[list],
                              sources: dict[str, list[dict]]) -> tuple[dict, list]:
    original_rows = [sources[profile][index] for profile, index in origins]
    if len(original_rows) == 1:
        original = original_rows[0]
        scene = original["scene"]
        tags = original["tags"]
        template = original["template"]
    else:
        hud, icon = original_rows
        curse = [command for command in icon["scene"]["commands"]
                 if command.startswith("curse ")]
        scene = {
            **hud["scene"],
            "commands": [
                *hud["scene"]["commands"],
                *(command for command in icon["scene"]["commands"] if command != curse[0]),
            ],
        }
        tags = [*hud["tags"], *icon["tags"]]
        template = hud["template"]
    row = _episode(
        number, scene, tags, {**template, "split": original_rows[0]["split"]},
    )
    return row, original_rows


class _PackedRowsTests(unittest.TestCase):
    def test_exposure_rows_dispatches_packed_profile(self):
        inventory = {"rooms": _background_rows(), "visual": {"x": 1}}
        sentinel = [{"packed": True}]
        with patch(
            "isaacvision.controlled.planning.recipe._packed_rows",
            return_value=sentinel,
        ) as packed:
            rows = _exposure_rows(inventory, Path("."), 12345, "packed")
        self.assertIs(rows, sentinel)
        packed.assert_called_once_with(inventory, Path("."), 12345)

    def test_packed_rows_binds_members_and_keeps_source_reports(self):
        sources = _source_rows()
        original_sources = {
            profile: deepcopy(rows) for profile, rows in sources.items()
        }
        inventory = {"rooms": _background_rows(), "visual": {"x": 1}}
        with patch(
            "isaacvision.controlled.planning.recipe._exposure_rows",
            side_effect=_fake_exposure_rows(sources),
        ):
            episodes = _packed_rows(inventory, Path("."), 12345)
        packed_output, packed_counts = pack_exposures(
            deepcopy(original_sources),
        )
        report = inventory["exposure_requests"]

        expected_members = [
            [["hud", 0], ["icons", 0]],
            [["combat", 0]],
            [["creeps", 0]],
            [["pickups", 0]],
        ]
        self.assertEqual(report["members"], expected_members)
        self.assertEqual(report["details"], packed_counts)
        self.assertEqual(report["profile"], "packed")
        self.assertFalse(report["training_eligible"])
        self.assertEqual(set(report["sources"]), set(_EXPOSURE_INPUTS))
        for profile in _EXPOSURE_INPUTS:
            source_report = report["sources"][profile]
            self.assertEqual(source_report["profile"], profile)
            self.assertFalse(source_report["training_eligible"])
            self.assertEqual(source_report["request_indices"], [0])
            self.assertEqual(
                source_report["episodes_sha256"],
                digest(b"".join(map(canonical, sources[profile]))),
            )

        for number, (row, item) in enumerate(zip(episodes, packed_output, strict=True)):
            expected, originals = _rebuild_expected_episode(
                number, item["members"], original_sources,
            )
            self.assertEqual(row, expected)
            self.assertEqual(row["number"], number)
            self.assertEqual(row["tags"], item["tags"])
            self.assertEqual(row["template"], item["template"])
            self.assertEqual(row["split"], item["split"])
            if len(originals) == 2:
                hud, icon = originals
                self.assertEqual(hud["scene"]["seed"], row["scene"]["seed"])
                self.assertEqual(hud["scene"]["tick"], row["scene"]["tick"])
                self.assertEqual(len(row["scene"]["commands"]), 4)
                self.assertEqual(
                    len([command for command in row["scene"]["commands"]
                         if command.startswith("curse ")]),
                    1,
                )
                self.assertEqual(row["tags"], hud["tags"] + icon["tags"])
            else:
                original = originals[0]
                self.assertEqual(row["scene"], original["scene"])
                self.assertEqual(row["tags"], original["tags"])
                self.assertEqual(row["template"], original["template"])
                self.assertEqual(row["split"], original["split"])

    def test_packed_rows_rejects_incomplete_membership(self):
        sources = _source_rows()
        packed, counts = pack_exposures(deepcopy(sources))
        pair_index = next(
            index for index, item in enumerate(packed)
            if len(item["members"]) == 2
        )
        single_index = next(
            index for index, item in enumerate(packed)
            if item["members"] == [["pickups", 0]]
        )
        cases = {}
        missing_pair = deepcopy(packed)
        missing_pair[pair_index]["members"] = [["hud", 0]]
        cases["missing_pair_member"] = (missing_pair, "incomplete packed exposure plan")
        missing_single = deepcopy(packed)
        del missing_single[single_index]
        cases["missing_standalone_item"] = (missing_single, "incomplete packed exposure plan")
        for name, (items, message) in cases.items():
            with self.subTest(case=name), self.assertRaisesRegex(ValueError, message):
                inventory = {"rooms": _background_rows(), "visual": {}}
                with patch(
                    "isaacvision.controlled.planning.recipe._exposure_rows",
                    side_effect=_fake_exposure_rows(sources),
                ), patch(
                    "isaacvision.controlled.planning.packing.pack_exposures",
                    return_value=(items, counts),
                ):
                    _packed_rows(inventory, Path("."), 12345)

    def test_packed_rows_rejects_invalid_membership_length(self):
        sources = _source_rows()
        packed, counts = pack_exposures(deepcopy(sources))
        pair_index = next(
            index for index, item in enumerate(packed)
            if len(item["members"]) == 2
        )
        for name, members in (
            ("empty", []),
            ("three_origins", [["hud", 0], ["icons", 0], ["combat", 0]]),
            ("string_member", "hud"),
        ):
            items = deepcopy(packed)
            items[pair_index]["members"] = members
            with self.subTest(case=name), self.assertRaisesRegex(
                ValueError, "invalid exposure membership",
            ):
                inventory = {"rooms": _background_rows(), "visual": {}}
                with patch(
                    "isaacvision.controlled.planning.recipe._exposure_rows",
                    side_effect=_fake_exposure_rows(sources),
                ), patch(
                    "isaacvision.controlled.planning.packing.pack_exposures",
                    return_value=(items, counts),
                ):
                    _packed_rows(inventory, Path("."), 12345)

    def test_packed_rows_rejects_duplicate_unknown_or_invalid_member_ids(self):
        sources = _source_rows()
        packed, counts = pack_exposures(deepcopy(sources))
        pair_index = next(
            index for index, item in enumerate(packed)
            if len(item["members"]) == 2
        )
        single_index = next(
            index for index, item in enumerate(packed)
            if item["members"] == [["combat", 0]]
        )

        cases = {}
        duplicate_in_pair = deepcopy(packed)
        duplicate_in_pair[pair_index]["members"] = [["hud", 0], ["hud", 0]]
        cases["duplicate_in_pair"] = duplicate_in_pair
        duplicate_item = deepcopy(packed)
        duplicate_item.append(deepcopy(packed[pair_index]))
        cases["duplicate_item"] = duplicate_item
        unknown_profile = deepcopy(packed)
        unknown_profile[single_index]["members"] = [["unknown", 0]]
        cases["unknown_profile"] = unknown_profile
        negative_number = deepcopy(packed)
        negative_number[single_index]["members"] = [["combat", -1]]
        cases["negative_number"] = negative_number
        out_of_range = deepcopy(packed)
        out_of_range[single_index]["members"] = [["combat", 1]]
        cases["out_of_range"] = out_of_range
        bool_number = deepcopy(packed)
        bool_number[single_index]["members"] = [["combat", True]]
        cases["bool_number"] = bool_number
        string_number = deepcopy(packed)
        string_number[single_index]["members"] = [["combat", "0"]]
        cases["string_number"] = string_number

        for name, items in cases.items():
            with self.subTest(case=name), self.assertRaisesRegex(
                ValueError, "missing or duplicated exposure member",
            ):
                inventory = {"rooms": _background_rows(), "visual": {}}
                with patch(
                    "isaacvision.controlled.planning.recipe._exposure_rows",
                    side_effect=_fake_exposure_rows(sources),
                ), patch(
                    "isaacvision.controlled.planning.packing.pack_exposures",
                    return_value=(items, counts),
                ):
                    _packed_rows(inventory, Path("."), 12345)

    def test_packed_rows_rejects_cross_partition_member_or_anchor(self):
        sources = _source_rows()
        packed, counts = pack_exposures(deepcopy(sources))
        pair_index = next(
            index for index, item in enumerate(packed)
            if len(item["members"]) == 2
        )
        for split in ("validation", "test", "targeted"):
            with self.subTest(case="item_split", split=split):
                items = deepcopy(packed)
                items[pair_index]["split"] = split
                with self.assertRaisesRegex(
                    ValueError, "packed exposure changed partition or layout",
                ):
                    inventory = {"rooms": _background_rows(), "visual": {}}
                    with patch(
                        "isaacvision.controlled.planning.recipe._exposure_rows",
                        side_effect=_fake_exposure_rows(sources),
                    ), patch(
                        "isaacvision.controlled.planning.packing.pack_exposures",
                        return_value=(items, counts),
                    ):
                        _packed_rows(inventory, Path("."), 12345)
        for split in ("validation", "test", "targeted"):
            with self.subTest(case="second_member_split", split=split):
                changed = deepcopy(sources)
                changed["icons"][0]["split"] = split
                inventory = {"rooms": _background_rows(), "visual": {}}
                with patch(
                    "isaacvision.controlled.planning.recipe._exposure_rows",
                    side_effect=_fake_exposure_rows(changed),
                ), patch(
                    "isaacvision.controlled.planning.packing.pack_exposures",
                    return_value=(deepcopy(packed), counts),
                ), self.assertRaisesRegex(
                    ValueError, "packed exposure changed partition or layout",
                ):
                    _packed_rows(inventory, Path("."), 12345)

    def test_packed_rows_rejects_wrong_template_on_anchor_or_member(self):
        sources = _source_rows()
        packed, counts = pack_exposures(deepcopy(sources))
        pair_index = next(
            index for index, item in enumerate(packed)
            if len(item["members"]) == 2
        )
        mutations = {
            "file": lambda template: template.__setitem__("file", "other.stb"),
            "index": lambda template: template.__setitem__("index", 9),
            "layout_sha256": lambda template: template.__setitem__(
                "layout_sha256", _hash(900),
            ),
            "record_sha256": lambda template: template.__setitem__(
                "record_sha256", _hash(901),
            ),
            "reason": lambda template: template.__setitem__("reason", "other"),
            "config_sha256": lambda template: template.__setitem__(
                "config_sha256", _hash(902),
            ),
        }
        for name, mutate in mutations.items():
            with self.subTest(case=f"item_template_{name}"):
                items = deepcopy(packed)
                mutate(items[pair_index]["template"])
                inventory = {"rooms": _background_rows(), "visual": {}}
                with patch(
                    "isaacvision.controlled.planning.recipe._exposure_rows",
                    side_effect=_fake_exposure_rows(sources),
                ), patch(
                    "isaacvision.controlled.planning.packing.pack_exposures",
                    return_value=(items, counts),
                ), self.assertRaisesRegex(
                    ValueError, "packed exposure changed partition or layout",
                ):
                    _packed_rows(inventory, Path("."), 12345)
        for name in ("layout_sha256", "file", "config_sha256"):
            with self.subTest(case=f"second_member_template_{name}"):
                changed = deepcopy(sources)
                if name == "config_sha256":
                    changed["icons"][0]["template"]["config_sha256"] = _hash(903)
                elif name == "file":
                    changed["icons"][0]["template"]["file"] = "icon-other.stb"
                else:
                    changed["icons"][0]["template"]["layout_sha256"] = _hash(904)
                inventory = {"rooms": _background_rows(), "visual": {}}
                with patch(
                    "isaacvision.controlled.planning.recipe._exposure_rows",
                    side_effect=_fake_exposure_rows(changed),
                ), patch(
                    "isaacvision.controlled.planning.packing.pack_exposures",
                    return_value=(deepcopy(packed), counts),
                ), self.assertRaisesRegex(
                    ValueError, "packed exposure changed partition or layout",
                ):
                    _packed_rows(inventory, Path("."), 12345)


class _PackedPlanTests(unittest.TestCase):
    def test_plan_profile_packed_writes_locks_and_is_loadable(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "plan"
            fake_inventory = {
                "fingerprint": _ROOM_HASH,
                "stats": {"total": 3, "selected": 2, "selected_load_gaps": 0},
                "visual": {"supplements_sha256": "a" * 64},
                "rooms": [],
            }
            fake_environment = {
                "resources": {"overlay_sha256": "a" * 64}, "mods": {},
            }
            base = _background("train")
            row = _episode(
                0, _room_scene(base, 777, 30, ["curse 0"]), ["packed"], base,
            )

            def exposure_rows(inventory, game, seed, profile):
                self.assertEqual(profile, "packed")
                inventory["exposure_requests"] = {
                    "profile": "packed",
                    "training_eligible": False,
                    "sources": {},
                    "members": [[["hud", 0]]],
                    "details": {"merged_pairs": 0},
                }
                return [row]

            with patch(
                "isaacvision.controlled.planning.recipe.environment",
                return_value=fake_environment,
            ), patch(
                "isaacvision.controlled.planning.recipe.catalog",
                return_value=fake_inventory,
            ), patch(
                "isaacvision.controlled.planning.recipe._destinations",
            ), patch(
                "isaacvision.controlled.planning.recipe.visual_inventory",
                return_value={"supplements_sha256": "a" * 64},
            ), patch(
                "isaacvision.controlled.planning.recipe.reference_gaps",
                return_value=[],
            ), patch(
                "isaacvision.controlled.planning.recipe.field_matrix",
                return_value={"fields": 1},
            ), patch(
                "isaacvision.controlled.planning.recipe._exposure_rows",
                side_effect=exposure_rows,
            ):
                result = plan(
                    folder, Path("."), Path("."), profile="packed", seed=12345, cap=4,
                )

            self.assertEqual(result["profile"], "packed")
            self.assertEqual(result["episodes"], 1)
            self.assertEqual(result["indexed"], 3)
            self.assertEqual(result["selected"], 2)
            self.assertEqual(result["selected_load_gaps"], 0)
            checks = json.loads(
                (folder / "checksums.json").read_text(encoding="utf-8"),
            )
            self.assertEqual(set(checks), {
                "environment.lock.json", "catalog.lock.json", "policy.json",
                "episodes.jsonl",
            })
            self.assertEqual(
                result["plan_id"],
                digest(b"".join(bytes.fromhex(checks[key]) for key in (
                    "environment.lock.json", "catalog.lock.json", "policy.json",
                ))),
            )
            plan_id, _, policy, rows = load_plan(folder)
            self.assertEqual(plan_id, result["plan_id"])
            self.assertEqual(policy["profile"], "packed")
            self.assertEqual(policy["episodes"], 1)
            self.assertEqual(rows, [row])
            locked_catalog = load_catalog(folder, plan_id)
            self.assertEqual(
                locked_catalog["exposure_requests"]["profile"], "packed",
            )
            self.assertEqual(
                locked_catalog["exposure_requests"]["members"], [[["hud", 0]]],
            )

    def test_plan_rejects_limit_truncation_before_environment(self):
        blocked = ("layouts", "pilot", "load-probe", *_EXPOSURE_INPUTS, "packed")
        with tempfile.TemporaryDirectory() as tmp:
            for profile in blocked:
                folder = Path(tmp) / f"plan-{profile}"
                with self.subTest(profile=profile), patch(
                    "isaacvision.controlled.planning.recipe.environment",
                ) as environment:
                    with self.assertRaisesRegex(
                        ValueError, "cannot truncate a balanced or event plan",
                    ):
                        plan(folder, Path("."), Path("."), profile=profile, limit=1)
                    environment.assert_not_called()
                    self.assertFalse(folder.exists())
            folder = Path(tmp) / "plan-window"
            with patch(
                "isaacvision.controlled.planning.recipe.environment",
            ) as environment, self.assertRaisesRegex(
                ValueError, "cannot truncate a balanced or event plan",
            ):
                plan(
                    folder, Path("."), Path("."), profile="window", limit=1,
                    custom=Path(tmp) / "scenes.jsonl",
                )
            environment.assert_not_called()
            self.assertFalse(folder.exists())
            for limit in (0, True):
                folder = Path(tmp) / f"plan-invalid-{limit}"
                with self.subTest(limit=limit), patch(
                    "isaacvision.controlled.planning.recipe.environment",
                ) as environment:
                    with self.assertRaisesRegex(ValueError, "invalid plan length"):
                        plan(
                            folder, Path("."), Path("."), profile="packed",
                            limit=limit,
                        )
                    environment.assert_not_called()
                    self.assertFalse(folder.exists())

    def test_cli_accepts_packed_profile_and_forwards_options(self):
        parser = cli._parser()
        args = parser.parse_args(["plan", "out", "--profile", "packed"])
        self.assertEqual(args.profile, "packed")
        self.assertIsNone(args.limit)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "plan"
            with patch(
                "isaacvision.controlled.__main__.plan",
                return_value={"plan_id": "x", "profile": "packed", "episodes": 4},
            ) as planned, redirect_stdout(io.StringIO()) as output:
                code = cli.main([
                    "plan", str(folder), "--profile", "packed",
                    "--seed", "4321", "--cap", "8",
                ])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(output.getvalue()), {
                "plan_id": "x", "profile": "packed", "episodes": 4,
            })
            planned.assert_called_once()
            positional = planned.call_args.args
            options = planned.call_args.kwargs
            self.assertEqual(positional[0], folder)
            self.assertEqual(options["profile"], "packed")
            self.assertEqual(options["seed"], 4321)
            self.assertEqual(options["cap"], 8)
            self.assertIsNone(options["limit"])
            self.assertIsNone(options["custom"])
            self.assertIsNone(options["include"])

    def test_cli_rejects_packed_limit_without_creating_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            for limit, message in (
                ("1", "cannot truncate a balanced or event plan"),
                ("0", "invalid plan length"),
            ):
                folder = Path(tmp) / f"plan-{limit}"
                with self.subTest(limit=limit), patch(
                    "isaacvision.controlled.planning.recipe.environment",
                ) as environment, redirect_stdout(io.StringIO()), \
                        redirect_stderr(io.StringIO()) as error:
                    code = cli.main([
                        "plan", str(folder), "--profile", "packed",
                        "--limit", limit,
                    ])
                self.assertEqual(code, 2)
                self.assertIn(message, error.getvalue())
                environment.assert_not_called()
                self.assertFalse(folder.exists())
