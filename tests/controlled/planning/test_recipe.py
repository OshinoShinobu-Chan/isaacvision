import os
import struct
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from isaacvision.controlled.capture.window import presentations
from isaacvision.controlled.io import canonical, digest
from isaacvision.controlled.io import read as io_read
from isaacvision.controlled.planning import impact_scenes, pilot_start
from isaacvision.controlled.planning.exposures import icon_scenes
from isaacvision.controlled.planning.recipe import (
    _episode,
    _load_probes,
    _pilot_rows,
    _quota_policy,
    _room_rows,
    _window_rows,
    load_plan,
    plan,
)
from isaacvision.dataset.views import iv480


def _start_record():
    return {
        "file": "00.special rooms.stb", "index": 2, "variant": 2, "shape": 1,
        "type": 1, "subtype": 0, "split": "train", "selected": True, "positions": 1,
        "record_sha256": "9ce3f93e59ab8c5e4e3b79ed11c3f4f9a05bca9a15099bb39084b9c735bcc99a",
        "layout_sha256": "bbdee16a72775ef4ba0bfcfe45b03b1e888fa9391a729776c82519f7a4f29cd4",
        "config_sha256": "3e716dfbd850de5832474e2195de6f0c8d2fbbeef1c5ec8877120435e3a1b699",
        "multi_candidate": False, "reason": "diverse_fill", "spawn_points": [],
        "enabled_doors": [[-1, 3], [6, -1], [6, 7], [13, 3]],
        "destination": {"stage": "1", "config_stage_id": 0, "room": "s.default.2"},
    }


class _RecipeTests(unittest.TestCase):
    def test_rejects_goto_seed_two_before_scanning_or_publishing(self):
        scene = {"seed": 2, "stage": "1", "room": "s.shop.1", "expected": None,
                 "commands": ["curse 0"], "tick": 5}
        with TemporaryDirectory() as tmp, patch("isaacvision.controlled.planning.recipe.environment") as env:
            request = Path(tmp) / "scene.jsonl"
            request.write_bytes(canonical({"scene": scene, "tags": ["stock"]}))
            for profile in ("custom", "window"):
                dest = Path(tmp) / profile
                with self.subTest(profile=profile), self.assertRaisesRegex(ValueError, "zero decoration RNG"):
                    plan(dest, Path("."), Path("wine"), profile=profile, custom=request)
                self.assertFalse(dest.exists())
            env.assert_not_called()

    def test_scout_rechecks_the_layer_before_booting_the_game(self):
        from isaacvision.controlled.capture import window

        with (patch.object(window, "build_layer", return_value="a" * 64) as build,
              patch.object(window, "Game") as game,
              self.assertRaisesRegex(ValueError, "capture layer")):
            window.scout(Path("."), Path("wine"), [{}], Path("headers"), layer_sha256="b" * 64)
        self.assertEqual(build.call_args.args[1], Path("headers"))
        self.assertFalse(build.call_args.args[0].exists())
        game.assert_not_called()

    def test_density_probes_are_targeted_and_keep_every_control_fixed(self):
        rows = list(_load_probes(1234567))
        self.assertEqual(len(rows), 7)
        self.assertEqual(len({row["episode_id"] for row in rows}), 7)
        previous = []
        for row, n in zip(rows, (0, 5, 12, 21, 34, 56, 81), strict=True):
            self.assertEqual(row["split"], "targeted")
            self.assertIsNone(row["template"])
            self.assertEqual(row["scene"] | {"commands": []}, rows[0]["scene"])
            commands = row["scene"]["commands"]
            self.assertEqual(len(set(commands)), n)
            self.assertEqual(commands[:len(previous)], previous)
            previous = commands
        with TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "truncate"):
            plan(Path(tmp) / "probe", Path("."), Path("."), profile="load-probe", limit=1)

    def test_paused_presentation_has_its_own_ordinal(self):
        scene = {"seed": 1, "stage": None, "room": None, "expected": None,
                 "tick": 0, "commands": ["overlay 1"]}
        self.assertEqual(_episode(7, scene, ["pause"])["step_id"], "s7-t0-r41")

    def test_reader_checks_step_scheme_and_all_quota_fields_even_if_rehashed(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene = {"seed": 1, "stage": None, "room": None, "expected": None,
                     "tick": 2, "commands": ["render 1"]}

            def load(legacy=False, **changes):
                episodes = canonical(_episode(0, scene, ["x"], legacy=legacy))
                policy = {"profile": "custom", "format": "iv-plan/2", "attempts": 3, "episodes": 1,
                          "episodes_sha256": digest(episodes), **_quota_policy(), **changes}
                files = {"episodes.jsonl": episodes, "environment.lock.json": b"{}",
                         "catalog.lock.json": b"{}", "policy.json": canonical(policy)}
                for name, data in files.items():
                    (root / name).write_bytes(data)
                (root / "checksums.json").write_bytes(canonical({k: digest(v) for k, v in files.items()}))
                return load_plan(root)[3][0]["step_id"]

            self.assertEqual(load(), "s0-t2-r1")
            self.assertEqual(load(True, format="iv-plan/1"), "t2-r1")
            for changes in ({"reuse": 10}, {"world_minima": {}}, {"room_splits": []}, {"pilot": None}):
                with self.assertRaisesRegex(ValueError, "coverage policy"):
                    load(**changes)
            with self.assertRaisesRegex(ValueError, "episode ID"):
                load(True)

    def test_reader_enforces_diagnostic_and_template_split_semantics(self):
        scene = {"seed": 1, "stage": None, "room": None, "expected": None,
                 "tick": 2, "commands": ["render 1"]}
        template = {"file": "fixture.stb", "index": 0,
                    "layout_sha256": "a" * 64, "record_sha256": "b" * 64,
                    "reason": "fixture"}

        def check(profile, split, use_template, *, rejected):
            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                base = None if not use_template else {**template, "split": split}
                row = _episode(0, scene, ["x"], base)
                if split != row["split"]:
                    row = {**row, "split": split}
                windows = []
                if profile == "window":
                    windows = [[{"tick": i // 2 - 1, "render": 1 + i % 2,
                                 "scene_sha256": f"{i:064x}", "rgb_sha256": "d" * 64,
                                 "selected": i == 2} for i in range(8)]]
                    row = {**row, "reference": {"event": 0, **windows[0][2]},
                           "tags": ["x", "事件 1 · 更新 0 · 呈现 1"],
                           "scene": {**scene, "tick": 0}, "step_id": "s0-t0-r1"}
                spec = {k: v for k, v in row.items() if k != "episode_id"}
                row = {**row, "episode_id": digest(canonical(spec))}
                episodes = canonical(row)
                policy = {"profile": profile, "format": "iv-plan/2", "attempts": 3,
                          "episodes": 1, "episodes_sha256": digest(episodes),
                          **_quota_policy()}
                if profile == "window":
                    policy["windows"] = windows
                files = {"episodes.jsonl": episodes, "environment.lock.json": b"{}",
                         "catalog.lock.json": b"{}", "policy.json": canonical(policy)}
                for name, data in files.items():
                    (root / name).write_bytes(data)
                (root / "checksums.json").write_bytes(canonical(
                    {name: digest(data) for name, data in files.items()}))
                if rejected:
                    with self.assertRaisesRegex(ValueError, "template or split"):
                        load_plan(root)
                else:
                    self.assertEqual(load_plan(root)[3], [row])

        for profile, split, use_template in (
                ("custom", "train", True), ("custom", "targeted", True),
                ("custom", "train", False), ("probe", "targeted", True),
                ("probe", "train", False), ("load-probe", "targeted", True),
                ("impact-check", "targeted", True), ("impact-check", "train", False),
                ("window", "targeted", True), ("window", "train", False),
                ("pilot", "train", True), ("pilot", "targeted", False),
                ("rooms", "train", True)):
            with self.subTest(profile=profile, split=split, template=use_template):
                check(profile, split, use_template, rejected=True)
        for profile, split, use_template in (
                ("custom", "targeted", False), ("probe", "targeted", False),
                ("load-probe", "targeted", False), ("window", "targeted", False),
                ("unknown-history", "targeted", False)):
            with self.subTest(profile=profile, split=split, template=use_template):
                check(profile, split, use_template, rejected=False)

    def test_load_plan_rejects_file_replaced_after_fingerprint(self):
        scene = {"seed": 1, "stage": None, "room": None, "expected": None,
                 "tick": 2, "commands": ["render 1"]}
        episode = canonical(_episode(0, scene, ["x"]))
        policy = {"profile": "custom", "format": "iv-plan/2", "attempts": 3, "episodes": 1,
                  "episodes_sha256": digest(episode), **_quota_policy()}
        files = {
            "episodes.jsonl": episode,
            "environment.lock.json": canonical({"profile": "original"}),
            "catalog.lock.json": canonical({"rooms": []}),
            "policy.json": canonical(policy),
        }
        changed = {
            "environment.lock.json": canonical({"profile": "changed"}),
            "policy.json": canonical({**policy, "seed": 99}),
            "episodes.jsonl": canonical(_episode(0, scene, ["changed"])),
        }
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            checks = {name: digest(data) for name, data in files.items()}
            (root / "checksums.json").write_bytes(canonical(checks))
            for target, replacement in changed.items():
                for name, data in files.items():
                    (root / name).write_bytes(data)

                def swap(path, *args, target=target, replacement=replacement, **kwargs):
                    if Path(path).name == target:
                        (root / target).write_bytes(replacement)
                    return io_read(path, *args, **kwargs)

                with self.subTest(target=target), patch(
                        "isaacvision.controlled.planning.recipe.read", side_effect=swap), \
                        self.assertRaisesRegex(ValueError, "invalid plan file"):
                    load_plan(root)

    def test_load_plan_rejects_invalid_file_types_and_sizes(self):
        scene = {"seed": 1, "stage": None, "room": None, "expected": None,
                 "tick": 2, "commands": ["render 1"]}
        episode = canonical(_episode(0, scene, ["x"]))
        policy = {"profile": "custom", "format": "iv-plan/2", "attempts": 3, "episodes": 1,
                  "episodes_sha256": digest(episode), **_quota_policy()}
        files = {
            "episodes.jsonl": episode,
            "environment.lock.json": canonical({"profile": "original"}),
            "catalog.lock.json": canonical({"rooms": []}),
            "policy.json": canonical(policy),
        }
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "checksums.json").write_bytes(canonical(
                {name: digest(data) for name, data in files.items()}))

            def reset():
                for path in root.iterdir():
                    if path.name != "checksums.json":
                        path.unlink()
                for name, data in files.items():
                    (root / name).write_bytes(data)

            reset()
            original = root / "original"
            original.write_bytes(files["environment.lock.json"])
            (root / "environment.lock.json").unlink()
            (root / "environment.lock.json").symlink_to(original)
            with self.assertRaisesRegex(ValueError, "invalid plan file: environment"):
                load_plan(root)

            reset()
            (root / "catalog.lock.json").unlink()
            os.mkfifo(root / "catalog.lock.json")
            with self.assertRaisesRegex(ValueError, "invalid plan file: catalog"):
                load_plan(root)

            for name, limit in (("policy.json", 4 << 20), ("episodes.jsonl", 64 << 20),
                                ("catalog.lock.json", 256 << 20)):
                with self.subTest(oversize=name):
                    reset()
                    with open(root / name, "wb") as file:
                        file.truncate(limit + 1)
                    with self.assertRaisesRegex(ValueError, f"invalid plan file: {name}"):
                        load_plan(root)

    def test_pilot_has_real_layout_groups_and_sparse_impact_positions(self):
        rooms = []
        for i, split in enumerate(("train", "val", "test")):
            for j, shape in enumerate((1, 4)):
                key = 2*i + j
                rooms.append({
                    "file": "fixture.stb", "index": key, "variant": key, "shape": shape,
                    "type": 1, "subtype": 0, "selected": True, "split": split, "positions": j + 1,
                    "record_sha256": f"{key:064x}", "layout_sha256": f"{key+10:064x}",
                    "multi_candidate": False, "reason": "fixture", "spawn_points": [],
                    "destination": {"stage": "1", "config_stage_id": 1, "room": f"d.{key}"},
                })
        rooms.append(_start_record())
        with patch("isaacvision.controlled.planning.recipe.identity_domains", return_value={"collectible": {1, 2, 3}}):
            result = list(_pilot_rows({"rooms": rooms}, None, 201))
            self.assertEqual(result, list(_pilot_rows({"rooms": rooms[::-1]}, None, 201)))
        self.assertEqual(len(result), 1820)
        self.assertEqual(Counter(row["split"] for row in result),
                         {"train": 1456, "validation": 182, "test": 182})
        self.assertEqual(sorted(Counter(row["tags"][0] for row in result).values()), [20] + [200] * 9)
        with self.subTest("sampling steps"):
            self.assertEqual(len({r["step_id"] for r in result}), 1820)
        by_key = {(r["file"], r["index"]): r for r in rooms}
        for i, row in enumerate(result):
            self.assertEqual(row["number"], i)
            origin = by_key[row["template"]["file"], row["template"]["index"]]
            self.assertEqual(row["scene"]["expected"]["variant"], origin["variant"])
            self.assertEqual(row["split"], "validation" if origin["split"] == "val" else origin["split"])
        starts = [r for r in result if r["scene"]["room"] is None]
        self.assertEqual([r["number"] for r in starts], list(range(270, 277)))
        self.assertEqual([len(r["scene"]["commands"]) for r in starts], [1, 6, 13, 22, 35, 57, 81])
        self.assertEqual(len(set(starts[-1]["scene"]["commands"])), 81)
        for i, row in enumerate(starts):
            self.assertEqual(row["split"], "train")
            self.assertEqual(row["tags"][0], f"世界负载目标 {i}")
            self.assertEqual(row["template"]["config_sha256"], rooms[-1]["config_sha256"])
            self.assertIsNone(row["scene"]["stage"])
            self.assertEqual(row["scene"]["seed"], 1234567)
            self.assertEqual(row["scene"]["tick"], 16)
            self.assertEqual(row["scene"]["commands"],
                             starts[-1]["scene"]["commands"][:len(row["scene"]["commands"])])
        events = [r for r in result if r["tags"][0] == "显著视觉变化"]
        self.assertEqual(Counter(r["split"] for r in events), {"train": 16, "validation": 2, "test": 2})
        self.assertEqual(len({r["scene"]["seed"] for r in events}), 20)
        self.assertEqual({tuple(r["scene"]["commands"]) for r in events}, {(f"impact {i}",) for i in range(1, 8)})
        self.assertEqual([r["number"] for r in events], [*range(1440, 1456), 1636, 1637, 1818, 1819])
        checks = [_episode(i, *request) for i, request in enumerate(impact_scenes.diagnostics(result))]
        self.assertEqual([r["scene"] for r in checks[:-2]], [r["scene"] for r in events])
        self.assertEqual([r["step_id"] for r in checks[-2:]], ["s20-t0-r99", "s21-t0-r119"])
        self.assertTrue(all(r["split"] == "targeted" and r["template"] is None for r in checks))
        with TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "truncate"):
            plan(Path(tmp) / "partial", Path("."), Path("."), profile="impact-check", limit=20)
        cameras = [r["scene"] for r in result if r["tags"][0] == "大房间及门位"]
        for first, second in zip(cameras[::2], cameras[1::2], strict=True):
            self.assertEqual(first["seed"], second["seed"])
            self.assertEqual(first["room"], second["room"])
            self.assertNotEqual(first["commands"], second["commands"])

    def test_pilot_samples_consecutive_natural_ranks_and_distinct_icon_triples(self):
        rooms = []
        for split in ("train", "val", "test"):
            for j in range(82):
                key = len(rooms)
                rooms.append({
                    "file": "fixture.stb", "index": key, "variant": key, "type": 1,
                    "subtype": 0, "shape": 4 if j > 79 else 1, "selected": True,
                    "split": split, "positions": 2 if j > 79 else 1,
                    "record_sha256": f"{key:064x}", "layout_sha256": f"{key+10:064x}",
                    "multi_candidate": False, "reason": "fixture", "spawn_points": [],
                    "destination": {"stage": "1", "config_stage_id": 1, "room": f"d.{key}"},
                })
        rooms.append(_start_record())
        identities = {"collectible": set(range(1, 722))}
        with patch("isaacvision.controlled.planning.recipe.identity_domains", return_value=identities):
            result = list(_pilot_rows({"rooms": rooms}, None, 201))
        natural = [(r["template"]["file"], r["template"]["index"]) for r in result[:1440:9]
                   if r["number"] // 9 % 4 < 2]
        self.assertEqual(len(set(natural)), 80)
        icons = [s.split()[1] for r in result if r["tags"][0] == "图标与遮挡" for s in r["scene"]["commands"]]
        self.assertEqual(len(set(icons)), 600)

    def test_start_controls_check_readback_and_count_only_as_pilot_extras(self):
        from isaacvision.controlled.planning.room_exposure import room_exposure

        room = _start_record()
        inventory = {"rooms": [room]}
        start = _episode(270, *pilot_start.request(270), room)
        report, = room_exposure(inventory, [start], {start["episode_id"]}, set())["rows"]
        self.assertEqual((report["extra_successful"], report["baseline_successful"]), (1, 0))
        for change in ({"number": 301}, {"tags": ["原版模板"]}, {"split": "test"},
                       {"template": {**start["template"], "config_sha256": "a" * 64}},
                       *({"scene": {**start["scene"], k: v}} for k, v in (
                           ("stage", "1"), ("commands", []), ("seed", 2), ("tick", 2)))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                room_exposure(inventory, [{**start, **change}], set(), set())
        for changed in ([], [room, room], [{**room, "record_sha256": "a" * 64}],
                        [{**room, "split": "test"}], [{**room, "variant": 0}],
                        [{**room, "spawn_points": [{}]}]):
            with self.subTest(rows=changed), self.assertRaisesRegex(ValueError, "start template"):
                pilot_start.template({"rooms": changed})

    def test_room_rows_emit_every_view_and_one_extra_multi_candidate(self):
        rows = [
            {
                "selected": True, "destination": {"stage": "1", "room": "d.10",
                 "config_stage_id": 1},
                "split": "train", "file": "a.stb", "index": 2, "positions": 4,
                "multi_candidate": True, "record_sha256": "a" * 64,
                "layout_sha256": "b" * 64, "reason": "selected", "shape": 9,
                "type": 1, "variant": 10, "subtype": 0,
            },
            {
                "selected": True, "destination": {"stage": "1a", "room": "d.11",
                 "config_stage_id": 2},
                "split": "val", "file": "b.stb", "index": 0, "positions": 2,
                "multi_candidate": False, "record_sha256": "c" * 64,
                "layout_sha256": "d" * 64, "reason": "selected", "shape": 4,
                "type": 1, "variant": 11, "subtype": 0,
            },
            {"selected": False, "destination": {"stage": "1", "room": "d.12"}},
            {"selected": True, "file": "missing.stb", "index": 0},
        ]
        result = list(_room_rows({"rooms": rows}, 7))
        self.assertEqual([r["number"] for r in result], list(range(6)))
        first = result[:4]
        self.assertEqual([r["scene"]["commands"] for r in first],
                         [["view 0"], ["view 1"], ["view 2"], ["view 0"]])
        self.assertEqual([r["scene"]["tick"] for r in first], [30, 30, 30, 30])
        self.assertEqual([r["tags"][0] for r in first],
                         ["原版模板"] * 3 + ["多候选生成复测"])
        self.assertEqual(first[0]["scene"]["seed"], first[1]["scene"]["seed"])
        self.assertNotEqual(first[3]["scene"]["seed"], first[0]["scene"]["seed"])
        self.assertEqual([r["split"] for r in result], ["train"] * 4 + ["validation"] * 2)

    def test_window_rows_filters_unselected_and_keeps_event_reference(self):
        requests = [
            {"scene": {"seed": 5, "stage": None, "room": None, "expected": None,
                       "tick": 2, "commands": ["spawn 5.100.1 205 230"]}, "tags": ["test"]},
            {"scene": {"seed": 6, "stage": None, "room": None, "expected": None,
                       "tick": 0, "commands": []}, "tags": ["other"]},
        ]
        windows = [
            [{"tick": -1, "render": 1, "selected": False},
             {"tick": 0, "render": 2, "selected": True},
             {"tick": 1, "render": 1, "selected": True}],
            [{"tick": 0, "render": 1, "selected": True}],
        ]
        rows = list(_window_rows(requests, windows))
        self.assertEqual([(r["number"], r["reference"]["event"]) for r in rows],
                         [(0, 0), (1, 0), (2, 1)])
        self.assertEqual([r["scene"]["commands"][-1] for r in rows],
                         ["render 2", "render 1", "render 1"])
        self.assertEqual([r["scene"]["tick"] for r in rows], [0, 1, 0])
        self.assertEqual([r["tags"][0] for r in rows], ["test", "test", "other"])
        with self.assertRaises(ValueError):
            list(_window_rows(requests, windows[:1]))

    def test_window_request_must_allow_recapture_at_tick_zero_before_preflight(self):
        scene = {"seed": 7, "stage": None, "room": None, "expected": None,
                 "tick": 1, "commands": []}
        with TemporaryDirectory() as tmp:
            request = Path(tmp) / "scenes.jsonl"
            for label, changes, tags in (
                    ("render", {"commands": ["render 2"]}, ["a"]),
                    ("overflow", {"commands": ["spawn 4.0.0 220 240"] * 128}, ["a"]),
                    ("settling", {"commands": ["character 21"]}, ["a"]),
                    ("overlay", {"commands": ["overlay 1"], "tick": 0}, ["a"]),
                    ("long", {"tick": 61}, ["a"]),
                    ("tags", {}, ["a"] * 32)):
                request.write_bytes(canonical({"scene": {**scene, **changes}, "tags": tags}))
                with (self.subTest(label=label), patch("isaacvision.controlled.planning.recipe.environment",
                                                       side_effect=AssertionError("preflight started")),
                      self.assertRaises(ValueError)):
                    plan(Path(tmp) / "out", Path("."), Path("wine"), profile="window", custom=request)

    def test_window_reader_recomputes_continuity_and_selection_even_when_rehashed(self):
        request = {"scene": {"seed": 7, "stage": None, "room": None, "expected": None,
                             "tick": 1, "commands": []}, "tags": ["event"]}
        frames = [{"tick": i // 2 - 1, "render": i % 2 + 1, "scene_sha256": f"{i:064x}",
                   "rgb_sha256": f"{i // 2:064x}", "selected": i in (2, 4)} for i in range(6)]

        def load(window, change_seed=False, replacement=None):
            rows = list(_window_rows([request], [window]))
            if change_seed:
                row = rows[-1]
                row["scene"]["seed"] += 1
                row["episode_id"] = digest(canonical({k: v for k, v in row.items() if k != "episode_id"}))
            episodes = b"".join(map(canonical, rows))
            policy = {"format": "iv-plan/2", "profile": "window", **_quota_policy(),
                      "episodes": len(rows), "episodes_sha256": digest(episodes), "attempts": 3,
                      "windows": [window]}
            files = {"catalog.lock.json": b"{}", "environment.lock.json": b"{}",
                     "policy.json": canonical(policy), "episodes.jsonl": episodes}
            if replacement:
                files.update(replacement)
            with TemporaryDirectory() as tmp:
                for name, data in files.items():
                    (Path(tmp) / name).write_bytes(data)
                (Path(tmp) / "checksums.json").write_bytes(canonical({k: digest(v) for k, v in files.items()}))
                return load_plan(Path(tmp))[3]

        self.assertEqual([row["step_id"] for row in load(frames)], ["s0-t0-r1", "s1-t1-r1"])
        for name in ("environment.lock.json", "policy.json"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                load(frames, replacement={name: b"[]"})
        for name, mutate in (
                ("unselected dropped", lambda w: w.pop(3)),
                ("missing pre-roll", lambda w: w.__delitem__(slice(0, 2))),
                ("wrong ordinal", lambda w: w[5].update(render=1)),
                ("boolean clock", lambda w: w[5].update(tick=True)),
                ("nonboolean selection", lambda w: w[4].update(selected=1)),
                ("missing selected", lambda w: w[4].update(selected=False)),
                ("duplicate selected", lambda w: w[3].update(selected=True)),
                ("unselected stale hash", lambda w: w[3].update(rgb_sha256="b" * 64)),
                ("invalid signature", lambda w: w[0].update(scene_sha256="X" * 64)),
                ("repeated scene", lambda w: w[1].update(scene_sha256=w[0]["scene_sha256"])),
                ("extra event", lambda w: w[2].update(event=8))):
            window = deepcopy(frames)
            mutate(window)
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "window"):
                load(window)
        with self.assertRaisesRegex(ValueError, "window"):
            load(frames, change_seed=True)

    def test_icon_scenes_are_deterministic_and_cover_24_exposures(self):
        identities = {"collectible": {1, 2}, "active": {1}, "trinket": [3],
                      "card": [1, 2]}
        a = list(icon_scenes(identities, 123))
        b = list(icon_scenes(identities, 123))
        self.assertEqual(a, b)
        exposure_tags = {tag for _, _, tags in a for tag in tags if tag.startswith("曝光 ")}
        self.assertEqual(exposure_tags, {f"曝光 {n}/24" for n in range(1, 25)})
        commands = [command for _, scene, _ in a for command in scene]
        for expected in ("active ", "trinket ", "card ", "pill ", "spawn 5.100.",
                         "spawn 5.350.", "spawn 5.300.", "spawn 5.70."):
            self.assertTrue(any(c.startswith(expected) for c in commands), expected)
        for exposure in range(24):
            selected = [scene for _, scene, tags in a if f"曝光 {exposure+1}/24" in tags]
            self.assertTrue(selected)
            self.assertTrue(all(command.startswith("curse ") for scene in selected
                                for command in scene[:1]))
            packed = [command for scene in selected for command in scene]
            for form in ("active ", "trinket ", "card ", "pill ", "spawn 5.100.",
                         "spawn 5.350.", "spawn 5.300.", "spawn 5.70."):
                self.assertTrue(any(command.startswith(form) for command in packed),
                                f"exposure {exposure+1} lacks {form}")


class _WindowPresentationTests(unittest.TestCase):
    def _write(self, folder, token, i, reply, *, seq=None, ns=None, obs_change=None,
               rgb=None, token_override=None):
        elapsed, ordinal = i // 2 - 1, i % 2 + 1
        obs = {k: v for k, v in reply.items()
               if k not in ("binding", "bind_token", "gl_markers_logged")}
        obs.update(frame=75 + elapsed, tick=elapsed, render_ordinal=ordinal,
                   room_frame=reply["room_frame"] - reply["tick"] + elapsed,
                   players=1, greedy=False)
        if obs_change:
            obs.update(obs_change)
        payload = canonical(obs)
        token = token if token_override is None else token_override
        data = (b"IVW1" + token.encode() + struct.pack("<Q", i + 1 if seq is None else seq)
                + payload + struct.pack("<I", len(payload)) + b"F\0\0\0"
                + struct.pack("<Q", 1000 + i if ns is None else ns)
                + (rgb if rgb is not None else bytes([i % 256]) * (854 * 480 * 4)))
        (folder / f"{token}-{i:03d}").write_bytes(data)

    def _fixture(self, folder, tick=1):
        token = "1" * 64
        reply = {"bind_token": token, "tick": tick, "seed": 9, "curses": 2,
                 "room_frame": 80 + tick, "players": 1, "greedy": False,
                 "frame": 75 + tick, "render_ordinal": 2}
        count = 2 * (tick + 2)
        for i in range(count):
            self._write(folder, token, i, reply)
        raw = (folder / f"{token}-{count-1:03d}").read_bytes()[-854*480*4:]
        last = iv480(raw, 854, 480)
        return token, reply, last

    def test_contiguous_window_phase_and_unique_selection(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            _token, reply, rgb = self._fixture(folder)
            rows = presentations(folder, reply, rgb)
            self.assertEqual([(r["tick"], r["render"]) for r in rows],
                             [(-1, 1), (-1, 2), (0, 1), (0, 2), (1, 1), (1, 2)])
            self.assertEqual([r["selected"] for r in rows],
                             [False, False, True, True, True, True])
            self.assertEqual(list(folder.iterdir()), [])

    def test_native_curse_is_required_on_intermediate_swaps(self):
        for index in (0, 3):
            with self.subTest(index=index), TemporaryDirectory() as tmp:
                folder = Path(tmp)
                token, reply, rgb = self._fixture(folder)
                invalid = dict(reply)
                del invalid["curses"]
                self._write(folder, token, index, invalid)
                with self.assertRaisesRegex(ValueError, "curse"):
                    presentations(folder, reply, rgb)

    def test_requested_curse_applies_from_pre_event_through_duplicate_swaps(self):
        for index, value in ((0, 2), (1, False), (2, 1), (3, 0.), (4, None), (5, 2), (None, 0)):
            with self.subTest(index=index, value=value), TemporaryDirectory() as tmp:
                folder = Path(tmp)
                token, reply, rgb = self._fixture(folder)
                reply["curses"] = 0
                for i in range(6):
                    obs = reply
                    if i == index:
                        obs = dict(reply, curses=value)
                        if value is None:
                            del obs["curses"]
                    self._write(folder, token, i, obs, rgb=bytes([5]) * (854 * 480 * 4))
                if index is None:
                    selected = presentations(folder, reply, rgb, commands=["curse 0"])
                    self.assertEqual([i for i, row in enumerate(selected) if row["selected"]], [2])
                else:
                    with self.assertRaisesRegex(ValueError, "requested curse=0"):
                        presentations(folder, reply, rgb, commands=["curse 0"])

    def test_door_close_is_applied_after_both_pre_event_swaps(self):
        for index in (None, 0, 1, 2, 3, 4):
            with self.subTest(index=index), TemporaryDirectory() as tmp:
                folder = Path(tmp)
                token, reply, rgb = self._fixture(folder)
                reply.update(door_setup=0, doors=[{"slot": i} for i in (0, 2, 3)])
                for i in range(6):
                    obs = dict(reply)
                    if (i < 2) != (i == index):
                        del obs["door_setup"]
                    self._write(folder, token, i, obs)
                if index is None:
                    self.assertEqual(len(presentations(folder, reply, rgb, commands=["closedoor 0"])), 6)
                else:
                    with self.assertRaisesRegex(ValueError, "door event"):
                        presentations(folder, reply, rgb, commands=["closedoor 0"])

    def test_door_shots_are_absent_before_setup_and_verified_on_every_swap(self):
        commands = ["closedoor 0", "spawn 9.0.0 110 175 0 0"]
        shot = {"type": 9, "variant": 0, "subtype": 0, "init_seed": 1234570, "x": 110, "y": 175, "vx": 0, "vy": 0}
        for bad in (None, 0, 1, 2, 3, 4):
            with self.subTest(bad=bad), TemporaryDirectory() as tmp:
                folder = Path(tmp)
                token, reply, rgb = self._fixture(folder)
                reply.update(seed=1234567, curses=0, door_setup=0, doors=[{"slot": i} for i in (0, 2, 3)],
                             spawned=[shot])
                for i in range(6):
                    obs = dict(reply)
                    if i < 2:
                        del obs["door_setup"]
                    if (i < 2) != (bad == i):
                        obs["spawned"] = []
                    self._write(folder, token, i, obs)
                if bad is None:
                    self.assertEqual(len(presentations(folder, reply, rgb, commands=commands)), 6)
                else:
                    with self.assertRaisesRegex(ValueError, "door"):
                        presentations(folder, reply, rgb, commands=commands)

    def test_window_rejects_malformed_intermediate_observations(self):
        for key, value in (("tick", True), ("render_ordinal", True), ("players", True),
                           ("seed", 9.), ("frame", 76.), ("room_frame", 81.), ("greedy", 0),
                           ("missing", None), ("non-object", None)):
            with self.subTest(key=key), TemporaryDirectory() as tmp:
                folder = Path(tmp)
                token, reply, rgb = self._fixture(folder, tick=2)
                if value is not None:
                    self._write(folder, token, 4, reply, obs_change={key: value})
                else:
                    path = folder / f"{token}-004"
                    data = path.read_bytes()
                    payload = b"[]" if key == "non-object" else b"{}"
                    path.write_bytes(data[:76] + payload + struct.pack("<I", len(payload))
                                     + data[-854*480*4-12:])
                with self.assertRaises(ValueError):
                    presentations(folder, reply, rgb)

    def test_window_rejects_gap_clock_mode_and_end_mismatch(self):
        for fault in ("gap", "clock", "mode", "end"):
            with self.subTest(fault=fault), TemporaryDirectory() as tmp:
                folder = Path(tmp)
                token, reply, rgb = self._fixture(folder)
                if fault == "gap":
                    (folder / f"{token}-002").unlink()
                elif fault == "clock":
                    path = folder / f"{token}-002"
                    data = path.read_bytes()
                    payload_start = 76
                    length = struct.unpack_from("<I", data, len(data)-854*480*4-16)[0]
                    obs = __import__("json").loads(data[payload_start:payload_start+length])
                    obs["tick"] = 99
                    payload = canonical(obs)
                    path.write_bytes(data[:76] + payload + struct.pack("<I", len(payload))
                                     + data[-854*480*4-12:])
                elif fault == "mode":
                    path = folder / f"{token}-002"
                    data = path.read_bytes()
                    self._write(folder, token, 2, reply, obs_change={"greedy": True})
                else:
                    rgb = bytes([77]) * (854 * 480 * 4)
                with self.assertRaises(ValueError):
                    presentations(folder, reply, rgb)
