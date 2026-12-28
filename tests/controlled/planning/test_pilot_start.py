import unittest
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from isaacvision.controlled import CONFIG
from isaacvision.controlled.io import canonical, digest
from isaacvision.controlled.planning import impact_scenes, pilot_start
from isaacvision.controlled.planning.recipe import (
    _episode,
    _pilot_rows,
    _quota_policy,
    load_plan,
)

_UNSET = object()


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


@cache
def _fixture():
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
    catalog = {"rooms": rooms}
    with patch("isaacvision.controlled.planning.recipe.identity_domains",
               return_value={"collectible": set(range(1, 722))}):
        return catalog, tuple(_pilot_rows(catalog, None, 201))


def _fixture_rows():
    return list(_fixture()[1])


def _replace(rows, index, *, scene=_UNSET, tags=_UNSET, template=_UNSET):
    row = rows[index]
    new_scene = row["scene"] if scene is _UNSET else scene
    new_tags = row["tags"] if tags is _UNSET else tags
    new_template = row["template"] if template is _UNSET else template
    if new_template is None:
        replacement = _episode(index, new_scene, new_tags, None)
    else:
        replacement = _episode(index, new_scene, new_tags,
                               {**new_template, "split": row["split"]})
    return [*rows[:index], replacement, *rows[index + 1:]]


def _write_plan(root, rows, *, profile="pilot", format="iv-plan/2",
                pilot_start_version=pilot_start.VERSION, catalog=None, env=None):
    root.mkdir(parents=True, exist_ok=True)
    episodes = b"".join(map(canonical, rows))
    policy = {
        "profile": profile, "format": format, "attempts": 3, "seed": 201,
        "episodes": len(rows), "episodes_sha256": digest(episodes), **_quota_policy(),
    }
    if pilot_start_version is not None:
        policy["pilot_start"] = pilot_start_version
    files = {
        "episodes.jsonl": episodes,
        "environment.lock.json": canonical({} if env is None else env),
        "catalog.lock.json": canonical(_fixture()[0] if catalog is None else catalog),
        "policy.json": canonical(policy),
    }
    for name, data in files.items():
        (root / name).write_bytes(data)
    (root / "checksums.json").write_bytes(canonical(
        {name: digest(data) for name, data in files.items()}))
    return root


class _PilotStartPlanTests(unittest.TestCase):
    def test_diagnostic_start_numbers_and_scenes_follow_the_pilot(self):
        lines = (CONFIG / "start-check.jsonl").read_bytes().splitlines(keepends=True)
        for number, line in zip(pilot_start.POSITIONS, lines, strict=True):
            scene, tags = pilot_start.request(number)
            with self.subTest(number=number):
                self.assertEqual(line, canonical({
                    "scene": scene, "tags": [f"诊断 · pilot {number}", *tags],
                }))

    def test_rehashed_controls_must_match_the_full_locked_impact_sequence(self):
        pilot = _fixture_rows()
        controls = [_episode(i, *req) for i, req in enumerate(impact_scenes.diagnostics(pilot))]
        options = {"profile": "impact-check", "pilot_start_version": None}
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "plan"
            self.assertEqual(load_plan(_write_plan(root, controls, **options))[3], controls)
            for desc, rows in (
                    ("truncated", controls[:-1]),
                    ("seed", _replace(controls, 0, scene={**controls[0]["scene"], "seed": 987})),
                    ("different phase", _replace(controls, 1, scene={**controls[1]["scene"], "tick": 18})),
                    ("repeated cutscene", _replace(controls, 21, scene=controls[20]["scene"]))):
                with self.subTest(desc=desc), self.assertRaisesRegex(ValueError, "impact"):
                    load_plan(_write_plan(root, rows, **options))
            for desc, rows in (
                    ("missing", _replace(pilot, 1440, scene=pilot[0]["scene"])),
                    ("extra", _replace(pilot, 0, scene=pilot[1440]["scene"])),
                    ("substitution", _replace(pilot, 1636, scene=pilot[1445]["scene"]))):
                with self.subTest(desc=desc), self.assertRaisesRegex(ValueError, "impact"):
                    load_plan(_write_plan(root, rows))

    def test_pilot_start_plan_loads_and_round_trips(self):
        rows = _fixture_rows()
        self.assertEqual(len(rows), 1820)
        with TemporaryDirectory() as tmp:
            root = _write_plan(Path(tmp) / "plan", rows)
            plan_id, env, policy, loaded = load_plan(root)
        self.assertEqual(env, {})
        self.assertEqual(policy["profile"], "pilot")
        self.assertEqual(policy["pilot_start"], pilot_start.VERSION)
        self.assertEqual(len(loaded), 1820)
        self.assertEqual(loaded, rows)
        for number in pilot_start.POSITIONS:
            pilot_start.check(loaded[number])
        self.assertEqual(len(plan_id), 64)

    def test_old_pilot_recipe_without_start_policy_still_loads(self):
        rows = _fixture_rows()
        ordinary = rows[0]
        for number in pilot_start.POSITIONS:
            rows[number] = _episode(
                number, ordinary["scene"], ordinary["tags"],
                {**ordinary["template"], "split": ordinary["split"]})
        with TemporaryDirectory() as tmp:
            root = _write_plan(Path(tmp) / "plan", rows, pilot_start_version=None)
            _, _, policy, loaded = load_plan(root)
        self.assertNotIn("pilot_start", policy)
        self.assertEqual(len(loaded), 1820)
        self.assertEqual(loaded[270]["scene"]["stage"], "1")
        self.assertIsNotNone(loaded[270]["scene"]["room"])

    def test_resigned_tampering_of_start_episode_is_rejected(self):
        rows = _fixture_rows()
        start = rows[270]
        scene = {**start["scene"], "commands": [*start["scene"]["commands"],
                                                "spawn 9.0.0 0 0 0 0"]}
        template = {**start["template"], "config_sha256": "b" * 64}
        for change in (
                {"scene": scene},
                {"scene": {**start["scene"], "seed": 999}},
                {"tags": ["tampered", *start["tags"][1:]]},
                {"template": template}):
            with self.subTest(change=change), TemporaryDirectory() as tmp:
                changed = _replace(rows, 270, **change)
                root = _write_plan(Path(tmp) / "plan", changed)
                with self.assertRaisesRegex(ValueError, "invalid pilot start binding"):
                    load_plan(root)

    def test_profile_format_and_pilot_start_version_must_match(self):
        rows = _fixture_rows()
        for name, kwargs in (
                ("profile", {"profile": "rooms"}),
                ("format", {"format": "iv-plan/1"}),
                ("version", {"pilot_start_version": "iv-pilot-start/2"})):
            with self.subTest(name=name), TemporaryDirectory() as tmp:
                root = _write_plan(Path(tmp) / "plan", rows, **kwargs)
                with self.assertRaisesRegex(ValueError, "unexpected pilot start policy"):
                    load_plan(root)

    def test_removing_start_policy_cannot_turn_new_run_into_ordinary_pilot(self):
        rows = _fixture_rows()
        with TemporaryDirectory() as tmp:
            root = _write_plan(Path(tmp) / "plan", rows, pilot_start_version=None)
            with self.assertRaisesRegex(ValueError, "unexpected template or split"):
                load_plan(root)

    def test_goto_or_missing_template_cannot_replace_new_run_start(self):
        rows = _fixture_rows()
        start = rows[270]
        goto_scene = {**start["scene"], "stage": "1", "room": "s.default.2"}
        for name, change, message in (
                ("goto", {"scene": goto_scene}, "invalid pilot start binding"),
                ("no-template", {"template": None}, "invalid pilot start binding")):
            with self.subTest(name=name), TemporaryDirectory() as tmp:
                changed = _replace(rows, 270, **change)
                root = _write_plan(Path(tmp) / "plan", changed)
                with self.assertRaisesRegex(ValueError, message):
                    load_plan(root)

    def test_new_run_binding_applies_only_to_the_seven_start_positions(self):
        rows = _fixture_rows()
        start = rows[270]
        moved = _episode(
            269, start["scene"], start["tags"],
            {**start["template"], "split": start["split"]})
        rows[269] = moved
        with TemporaryDirectory() as tmp:
            root = _write_plan(Path(tmp) / "plan", rows)
            with self.assertRaisesRegex(ValueError, "unexpected template or split"):
                load_plan(root)

    def test_catalog_start_template_must_match_plan_templates(self):
        rows = _fixture_rows()
        original = _start_record()
        for name, catalog, message in (
                ("reason", {"rooms": [{**original, "reason": "other"}]},
                 "pilot start template disagrees with catalog"),
                ("record", {"rooms": [{**original, "record_sha256": "a" * 64}]},
                 "wrong pilot start template")):
            with self.subTest(name=name), TemporaryDirectory() as tmp:
                root = _write_plan(Path(tmp) / "plan", rows, catalog=catalog)
                with self.assertRaisesRegex(ValueError, message):
                    load_plan(root)


class _PilotStartReviewRegressionTests(unittest.TestCase):
    def test_plan2_pilot_rejects_any_templateless_or_targeted_row(self):
        rows = _fixture_rows()
        # Removing the pilot_start lock and re-signing the seven start rows as
        # template-less targeted episodes must not turn them into ordinary rows.
        changed = list(rows)
        for number in pilot_start.POSITIONS:
            changed[number] = _episode(
                number, changed[number]["scene"], changed[number]["tags"], None)
        with TemporaryDirectory() as tmp:
            root = _write_plan(Path(tmp) / "plan", changed, pilot_start_version=None)
            with self.assertRaisesRegex(ValueError, "unexpected template or split"):
                load_plan(root)
        # Inserting a template-less row elsewhere is rejected under the lock too.
        inserted = _replace(rows, 0, template=None)
        with TemporaryDirectory() as tmp:
            root = _write_plan(Path(tmp) / "plan", inserted)
            with self.assertRaisesRegex(ValueError, "unexpected template or split"):
                load_plan(root)
        # A template-bearing row cannot claim the targeted split either.
        targeted = list(rows)
        targeted[0] = _episode(
            0, rows[0]["scene"], rows[0]["tags"],
            {**rows[0]["template"], "split": "targeted"})
        with TemporaryDirectory() as tmp:
            root = _write_plan(Path(tmp) / "plan", targeted)
            with self.assertRaisesRegex(ValueError, "unexpected template or split"):
                load_plan(root)

    def test_room_exposure_rejects_tampered_start_catalog_row(self):
        from isaacvision.controlled.planning.room_exposure import room_exposure

        row = _start_record()
        start = _episode(270, *pilot_start.request(270), row)
        good = room_exposure({"rooms": [row]}, [start], {start["episode_id"]}, set())
        report, = good["rows"]
        self.assertEqual(report["extra_successful"], 1)
        tampered = {
            **row,
            "spawn_points": [{
                "x": 0, "y": 0,
                "candidates": [
                    {"type": 5, "variant": 100, "subtype": 0, "weight": 1.0},
                ],
            }],
        }
        with self.assertRaisesRegex(ValueError, "wrong pilot start template"):
            room_exposure({"rooms": [tampered]}, [start], {start["episode_id"]}, set())

    def test_isolated_mod_reason_is_rejected_on_both_sides(self):
        rows = _fixture_rows()
        start = rows[270]
        changed_episode = _replace(
            rows, 270,
            template={**start["template"], "reason": "isolated_mod_content"})
        with self.assertRaisesRegex(ValueError, "invalid pilot start binding"):
            pilot_start.check(changed_episode[270])
        catalog = {"rooms": [{**_start_record(), "reason": "isolated_mod_content"}]}
        with self.assertRaisesRegex(ValueError, "wrong pilot start template"):
            pilot_start.template(catalog)
        resigned = list(rows)
        for number in pilot_start.POSITIONS:
            resigned[number] = _replace(
                resigned, number,
                template={**resigned[number]["template"],
                          "reason": "isolated_mod_content"})[number]
        with TemporaryDirectory() as tmp:
            root = _write_plan(Path(tmp) / "plan", resigned, catalog=catalog)
            with self.assertRaisesRegex(ValueError, "invalid pilot start binding"):
                load_plan(root)
