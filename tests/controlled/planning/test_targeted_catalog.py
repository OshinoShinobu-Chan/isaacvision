from __future__ import annotations

import os
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from isaacvision.controlled.io import canonical, digest
from isaacvision.controlled.planning.recipe import (
    _ROOM_HASH,
    _check_room_prefix,
    _destinations,
    _plan_policy,
    _room_rows,
    load_plan,
)
from isaacvision.controlled.planning.room_binding import (
    VERSION,
    check_stage,
    config_digest,
    mapped_variant,
)
from isaacvision.controlled.planning.room_exposure import room_exposure
from isaacvision.controlled.planning.rooms import catalog

_GAME = Path(os.environ.get("IV_TEST_GAME", "."))


@unittest.skipUnless(os.getenv("IV_TEST_GAME"), "set IV_TEST_GAME for the room catalog")
class _TargetedCatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inventory = catalog(_GAME, cap=4, diverse=True, seed=1234567)
        _destinations(cls.inventory, _GAME)
        cls.stats = cls.inventory["stats"]
        cls.rows = {(r["file"], r["index"]): r for r in cls.inventory["rooms"]}
        cls.targeted_catalog = [r for r in cls.inventory["rooms"] if r["type"] in (25, 26)]
        cls.gap_catalog = [r for r in cls.inventory["rooms"]
                           if r["selected"] and r.get("load_gap") == "missing_matching_stage_path"]
        cls.targeted_rows = list(_room_rows(cls.inventory, 1234567, targeted=True))
        cls.mapped_rows = list(_room_rows(cls.inventory, 1234567, mapped=True))

    def _check_views(self, episodes, ordered_rows, *, mapped):
        self.assertEqual([e["number"] for e in episodes], list(range(len(episodes))))
        cursor = 0
        for row in ordered_rows:
            key = row["file"], row["index"]
            views = row["positions"] - int(row["multi_candidate"])
            self.assertGreaterEqual(views, 1)
            self.assertEqual(config_digest(row), row["config_sha256"])
            variant = mapped_variant(*key) if mapped else row["variant"]
            expected = {"type": row["type"], "variant": variant, "subtype": row["subtype"],
                        "shape": row["shape"],
                        "config_stage_id": 1 if mapped else row["destination"]["config_stage_id"]}
            template = {"file": key[0], "index": key[1],
                        "layout_sha256": row["layout_sha256"],
                        "record_sha256": row["record_sha256"],
                        "config_sha256": row["config_sha256"],
                        "reason": "isolated_mod_content" if mapped else row["reason"]}
            stage, room = (("1", f"d.{variant}") if mapped else
                           (row["destination"]["stage"], row["destination"]["room"]))
            group = episodes[cursor:cursor + row["positions"]]
            self.assertEqual(len(group), row["positions"])
            base_seed = group[0]["scene"]["seed"]
            for pos, episode in enumerate(group):
                extra = pos == views
                view = pos % views
                scene = episode["scene"]
                self.assertEqual(episode["template"], template)
                self.assertEqual((episode["split"], scene["stage"], scene["room"]),
                                 ("targeted", stage, room))
                self.assertEqual(scene["expected"], expected)
                self.assertEqual(scene["commands"], [f"view {view}"] if views > 1 else [])
                if extra:
                    self.assertNotEqual(scene["seed"], base_seed)
                else:
                    self.assertEqual(scene["seed"], base_seed)
                if mapped:
                    tag = f"仅定向 · Mod 追加 · 原变体 {row['variant']}"
                else:
                    tag = f"仅定向 · {'多候选生成复测' if extra else '原版模板'}"
                self.assertEqual(episode["tags"], [
                    tag, row["file"], room, f"形状 {row['shape']}", f"视口 {view+1}/{views}",
                ])
            cursor += row["positions"]
        self.assertEqual(cursor, len(episodes))

    def test_destinations_pin_targeted_and_mark_only_selected_gaps(self):
        self.assertEqual(self.inventory["fingerprint"], _ROOM_HASH)
        self.assertEqual((self.stats["total"], self.stats["targeted"],
                          self.stats["targeted_positions"]), (23859, 24, 25))
        self.assertEqual((self.stats["selected"], self.stats["selected_load_gaps"]), (7056, 127))
        self.assertEqual(len(self.targeted_catalog), 24)
        self.assertEqual(sum(r["positions"] for r in self.targeted_catalog), 25)
        self.assertEqual(Counter(r["type"] for r in self.targeted_catalog),
                         Counter({25: 12, 26: 12}))
        self.assertTrue(all(r["split"] == "targeted" for r in self.targeted_catalog))
        self.assertFalse(any(r["split"] == "targeted" and r["type"] not in (25, 26)
                             for r in self.inventory["rooms"]))
        for row in self.targeted_catalog:
            stage, config_stage_id = ("5c", 31) if row["file"].startswith("31.") else ("5d", 32)
            kind = "teleporter" if row["type"] == 25 else "teleporterexit"
            self.assertEqual(row["destination"], {
                "config_stage_id": config_stage_id, "stage": stage,
                "room": f"x.{kind}.{row['variant']}",
            })
            self.assertEqual(row["config_sha256"], config_digest(row))
            self.assertNotIn("load_gap", row)
        gaps = [r for r in self.inventory["rooms"]
                if r.get("load_gap") == "missing_matching_stage_path"]
        self.assertEqual(len(gaps), 135)
        self.assertTrue(all("destination" not in r for r in gaps))
        self.assertEqual(len(self.gap_catalog), 127)
        self.assertEqual(Counter(r["file"] for r in self.gap_catalog),
                         Counter({"26.the void.stb": 126, "34.mortis.stb": 1}))

    def test_targeted_rows_cover_25_positions_from_24_original_configs(self):
        self.assertEqual(len(self.targeted_rows), 25)
        self.assertEqual(len({(r["template"]["file"], r["template"]["index"])
                              for r in self.targeted_rows}), 24)
        ordered = sorted(self.targeted_catalog, key=lambda r: (r["split"], r["file"], r["index"]))
        self._check_views(self.targeted_rows, ordered, mapped=False)

    def test_same_teleporter_readback_has_two_distinct_stage_sources(self):
        pair = [r for r in self.targeted_catalog if r["destination"]["room"] == "x.teleporter.2"]
        self.assertEqual([(r["destination"]["stage"], r["destination"]["config_stage_id"])
                          for r in pair], [("5c", 31), ("5d", 32)])
        first, second = pair
        self.assertEqual(first["config_sha256"], second["config_sha256"])
        self.assertNotEqual(first["layout_sha256"], second["layout_sha256"])
        self.assertNotEqual(first["record_sha256"], second["record_sha256"])
        self.assertEqual(first["doors"], second["doors"][::-1])
        left, right = [e for e in self.targeted_rows if e["scene"]["room"] == "x.teleporter.2"]
        for episode, other, kind, sid in ((left, right, 4, 31), (right, left, 5, 32)):
            obs = {"stage": 5, "stage_type": kind, "config_stage_id": sid}
            check_stage(episode["scene"], obs)
            with self.assertRaisesRegex(ValueError, "runtime stage"):
                check_stage(other["scene"], obs)
            with self.assertRaisesRegex(ValueError, "configuration stage"):
                check_stage(episode["scene"], {**obs, "config_stage_id": 63 - sid})
            with self.assertRaisesRegex(ValueError, "scene stage"):
                room_exposure(self.inventory, [{**episode, "template": other["template"]}], set(), set())

    def test_locked_diagnostic_prefix_cannot_be_rebound_by_rehashing_a_row(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        for profile, catalog_rows, rows in (("targeted", self.targeted_catalog, self.targeted_rows),
                                            ("mapped", self.gap_catalog, self.mapped_rows)):
            mods = {"room_content_sha256": "1" * 64} if profile == "mapped" else {}
            raw = {"catalog.lock.json": canonical({"rooms": catalog_rows}),
                   "environment.lock.json": canonical({"mods": mods, "template_readback": VERSION})}

            def load(edited, files=raw, label=profile):
                edited = deepcopy(edited)
                for ep in edited:
                    del ep["episode_id"]
                    ep["episode_id"] = digest(canonical(ep))
                episodes = b"".join(map(canonical, edited))
                policy = _plan_policy(label, 1234567, 4, len(edited), digest(episodes), [])
                payload = {**files, "episodes.jsonl": episodes, "policy.json": canonical(policy)}
                for name, data in payload.items():
                    (root / name).write_bytes(data)
                (root / "checksums.json").write_bytes(canonical({n: digest(v) for n, v in payload.items()}))
                return load_plan(root)[3]

            self.assertEqual(load(rows[:3]), rows[:3])
            changes = ({"split": "train"}, {"template": None}, {"template": rows[-1]["template"]},
                       {"scene": {**rows[2]["scene"], "seed": 98765}})
            if profile == "targeted":
                # Same runtime RoomConfig digest; different catalog sources.
                changes += ({"template": rows[14]["template"]},)
            for change in changes:
                with self.subTest(profile=profile, change=change), self.assertRaises(ValueError):
                    load([*rows[:2], {**rows[2], **change}])

    def test_mapped_rows_cover_181_positions_from_127_original_configs(self):
        self.assertEqual(len(self.mapped_rows), 181)
        self.assertEqual(Counter(r["template"]["file"] for r in self.mapped_rows),
                         Counter({"26.the void.stb": 180, "34.mortis.stb": 1}))
        self.assertEqual(len({(r["template"]["file"], r["template"]["index"])
                              for r in self.mapped_rows}), 127)
        ordered = sorted(self.gap_catalog, key=lambda r: (r["index"], r["file"]))
        self._check_views(self.mapped_rows, ordered, mapped=True)

    def test_diagnostic_prefix_requires_valid_catalog_even_for_a_single_position(self):
        for mapped, entries, rows in ((False, self.targeted_catalog, self.targeted_rows),
                                      (True, self.gap_catalog, self.mapped_rows)):
            first = entries[0]
            changes = (
                [*entries, first],
                [*entries, None],
                [{**first, "positions": True}, *entries[1:]],
                [{**first, "multi_candidate": 0}, *entries[1:]],
                [{**first, "selected": int(first["selected"])}, *entries[1:]],
                [{**first, "weight": 0.25}, *entries[1:]],
                [{**first, "destination": None}, *entries[1:]],
            )
            for i, changed in enumerate(changes):
                with self.subTest(mapped=mapped, case=i), self.assertRaises(ValueError):
                    _check_room_prefix({"rooms": changed}, 1234567, rows[:1], mapped=mapped, legacy=False)
            for seed in (True, 0, 2**31 - 131):
                with self.subTest(seed=seed), self.assertRaises(ValueError):
                    _check_room_prefix({"rooms": entries}, seed, rows, mapped=mapped, legacy=False)
            for legacy in (False, True):
                subset = {"rooms": entries}
                expected = list(_room_rows(subset, 1234567, targeted=not mapped, mapped=mapped, legacy=legacy))
                for n in (1, 3, len(expected)):
                    _check_room_prefix(subset, 1234567, expected[:n], mapped=mapped, legacy=legacy)
                with self.assertRaisesRegex(ValueError, "catalog prefix"):
                    _check_room_prefix(subset, 1234567, [*expected, expected[0]], mapped=mapped, legacy=legacy)

    def test_room_exposure_keeps_targeted_and_mapped_outside_regular_baseline(self):
        baseline = next(iter(_room_rows(self.inventory, 1234567)))
        captured = {r["episode_id"] for r in self.targeted_rows + self.mapped_rows}
        episodes = [baseline, *self.targeted_rows, *self.mapped_rows]
        result = room_exposure(self.inventory, episodes, captured, set())
        summary = result["summary"]
        self.assertEqual((summary["total"], summary["candidates"], summary["targeted_only"]),
                         (23859, 23835, 24))
        self.assertEqual((summary["selected"], summary["selected_load_gaps"]), (7056, 127))
        self.assertEqual((summary["baseline_planned"], summary["baseline_successful"]), (1, 0))
        self.assertEqual((summary["extra_planned"], summary["extra_successful"]), (206, 206))
        self.assertEqual((summary["planned_positions"], summary["successful_positions"],
                          summary["pending_positions"]), (207, 206, 1))
        self.assertEqual((summary["verified_templates"], summary["baseline_loaded_templates"],
                          summary["selected_baseline_loaded_templates"],
                          summary["extra_loaded_templates"]), (151, 0, 0, 151))
        rows = {(r["file"], r["index"]): r for r in result["rows"]}
        base_key = baseline["template"]["file"], baseline["template"]["index"]
        self.assertEqual((rows[base_key]["status"], rows[base_key]["baseline_planned"],
                          rows[base_key]["baseline_successful"], rows[base_key]["extra_planned"],
                          rows[base_key]["gap_reason"]), ("pending", 1, 0, 0, "pending_positions"))
        for row in self.targeted_catalog:
            item = rows[row["file"], row["index"]]
            self.assertEqual((item["kind"], item["status"], item["baseline_successful"],
                              item["extra_successful"]),
                             ("targeted_only", "verified", 0, row["positions"]))
        for row in self.gap_catalog:
            item = rows[row["file"], row["index"]]
            self.assertEqual((item["kind"], item["status"], item["baseline_planned"],
                              item["baseline_successful"], item["extra_successful"]),
                             ("regular", "verified", 0, 0, row["positions"]))
