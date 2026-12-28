from __future__ import annotations

import copy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from isaacvision.controlled.io import canonical, digest
from isaacvision.controlled.planning import recipe

_SEED = 20240601
_CAP = 4
_VISUAL = {"supplements_sha256": "e" * 64}
_ENVIRONMENT = {
    "resources": {"overlay_sha256": _VISUAL["supplements_sha256"]},
    "mods": {},
    "profile": "original-fixture",
}


def _hash(value: int) -> str:
    return f"{value:064x}"


def _room(index: int, variant: int) -> dict:
    return {
        "file": "01.basement.stb",
        "index": index,
        "type": 1,
        "variant": variant,
        "subtype": 0,
        "difficulty": 0,
        "weight": 1.0,
        "width": 13,
        "height": 7,
        "shape": 1,
        "enabled_doors": [],
        "spawn_points": [],
        "multi_candidate": False,
        "record_sha256": _hash(0x100 + index),
        "layout_sha256": _hash(0x200 + index),
        "positions": 1,
        "selected": True,
        "reason": "selected",
        "split": "train",
    }


class _OriginalPlanTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.game = Path(tmp.name)
        stage_dir = self.game / "resources-dlc3"
        stage_dir.mkdir(parents=True)
        self.stages = stage_dir / "stages.xml"
        self.stages.write_text(
            '<stages><stage id="1" name="Basement" path="01.Basement.xml"/></stages>\n',
            encoding="utf-8",
        )
        self.enterContext(patch.object(recipe, "_STAGES_HASH", digest(self.stages.read_bytes())))

    def _inventory(self, *, cap=4):
        rooms = [_room(0, 7), _room(1, 8)]
        if cap < 4:
            rooms[1]["selected"] = False
            rooms[1]["reason"] = "over_cap"
        return {
            "fingerprint": recipe._ROOM_HASH,
            "rooms": rooms,
            "stats": {
                "total": len(rooms),
                "selected": sum(row["selected"] for row in rooms),
                "selected_load_gaps": 0,
            },
        }

    def _catalog(self, *args, **kwargs):
        self.assertIs(kwargs.get("diverse"), True)
        return self._inventory(cap=kwargs.get("cap", 4))

    def _publish(self, folder: Path, *, profile: str, seed: int = _SEED,
                 cap: int = _CAP, limit: int | None = None):
        with patch.object(recipe, "environment", return_value=copy.deepcopy(_ENVIRONMENT)), \
                patch.object(recipe, "catalog", side_effect=self._catalog), \
                patch.object(recipe, "visual_inventory", return_value=copy.deepcopy(_VISUAL)):
            result = recipe.plan(
                folder, self.game, Path("wine"), profile=profile,
                seed=seed, cap=cap, limit=limit,
            )
        plan_id, environment, policy, rows = recipe.load_plan(folder)
        return result, plan_id, environment, policy, rows

    def _verify(self, plan_id: str, environment: dict, policy: dict, rows: list[dict],
                visual: dict | None = None):
        with patch.object(recipe, "catalog", side_effect=self._catalog):
            return recipe.verify_original_plan(
                plan_id, environment, policy, rows, self.game,
                copy.deepcopy(_VISUAL if visual is None else visual),
            )

    def _resign(self, environment: dict, inventory: dict, policy: dict) -> str:
        pins = {
            name: digest(canonical(value))
            for name, value in zip(recipe.LOCKS, (environment, inventory, policy), strict=True)
        }
        return recipe._plan_id(pins)

    def test_correct_rebuild_is_accepted_and_matches_locked_catalog(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "plan"
            result, plan_id, environment, policy, rows = self._publish(
                folder, profile="rooms",
            )
            self.assertEqual(result["profile"], "rooms")
            self.assertEqual(len(rows), 2)
            self.assertEqual([row["scene"]["room"] for row in rows], ["d.7", "d.8"])
            self.assertEqual(
                {row["template"]["file"] for row in rows}, {"01.basement.stb"},
            )
            locked = recipe.load_catalog(folder, plan_id)
            inventory = self._verify(plan_id, environment, policy, rows)
            self.assertEqual(inventory, locked)
            self.assertEqual(inventory["fingerprint"], recipe._ROOM_HASH)

    def test_modified_stage_table_cannot_drop_groups_or_reuse_original_plan(self):
        with TemporaryDirectory() as tmp:
            _, pid, env, policy, rows = self._publish(Path(tmp) / "valid", profile="rooms")
            # Adding an alias leaves every generated destination unchanged
            # while changing which source files have a native path.
            self.stages.write_text(
                '<stages><stage id="1" name="Basement" path="01.Basement.xml"/>'
                '<stage id="26" name="Void" path="26.The Void.xml"/></stages>\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "stage configuration"):
                self._verify(pid, env, policy, rows)
            folder = Path(tmp) / "changed"
            with self.assertRaisesRegex(ValueError, "stage configuration"):
                self._publish(folder, profile="rooms")
            self.assertFalse(folder.exists())

    def test_rooms_accepts_sealed_prefix_but_layouts_rejects_truncation(self):
        with TemporaryDirectory() as tmp:
            prefix_folder = Path(tmp) / "rooms-prefix"
            _, prefix_id, prefix_env, prefix_policy, prefix_rows = self._publish(
                prefix_folder, profile="rooms", limit=1,
            )
            self.assertEqual(len(prefix_rows), 1)
            prefix_inventory = self._verify(
                prefix_id, prefix_env, prefix_policy, prefix_rows,
            )
            self.assertEqual(
                prefix_inventory, recipe.load_catalog(prefix_folder, prefix_id),
            )

            balanced_folder = Path(tmp) / "layouts"
            _, balanced_id, balanced_env, balanced_policy, balanced_rows = self._publish(
                balanced_folder, profile="layouts",
            )
            self.assertEqual(len(balanced_rows), 2)
            self.assertEqual(
                self._verify(
                    balanced_id, balanced_env, balanced_policy, balanced_rows,
                ),
                recipe.load_catalog(balanced_folder, balanced_id),
            )
            with self.assertRaisesRegex(ValueError, "incomplete original request set"):
                self._verify(
                    balanced_id, balanced_env, balanced_policy, balanced_rows[:-1],
                )

    def test_changed_seed_or_cap_is_rejected(self):
        with TemporaryDirectory() as tmp:
            _, plan_id, environment, policy, rows = self._publish(
                Path(tmp) / "plan", profile="rooms",
            )
            for field, value, message in (
                    ("seed", _SEED + 1, "request differs from regenerated template or scene"),
                    ("cap", 8, "regenerated plan or catalog differs"),
                    ("cap", 2, "incomplete original request set")):
                with self.subTest(field=field, value=value):
                    changed = {**policy, field: value}
                    with self.assertRaisesRegex(ValueError, message):
                        self._verify(plan_id, environment, changed, rows)
            for changes in ({"seed": 0}, {"seed": True}, {"cap": 5}, {"cap": True}):
                with self.subTest(changes=changes), self.assertRaisesRegex(
                        ValueError, "invalid seed or room cap",
                ):
                    self._verify(plan_id, environment, {**policy, **changes}, rows)

    def test_changed_template_or_scene_is_rejected(self):
        with TemporaryDirectory() as tmp:
            _, plan_id, environment, policy, rows = self._publish(
                Path(tmp) / "plan", profile="rooms",
            )
            for field, value in (
                    ("file", "other.stb"),
                    ("layout_sha256", _hash(900)),
                    ("record_sha256", _hash(901)),
                    ("reason", "tampered")):
                with self.subTest(template=field):
                    changed = copy.deepcopy(rows)
                    changed[0]["template"][field] = value
                    with self.assertRaisesRegex(
                            ValueError, "request differs from regenerated template or scene",
                    ):
                        self._verify(plan_id, environment, policy, changed)
            for field, value in (
                    ("seed", _SEED + 1),
                    ("tick", rows[0]["scene"]["tick"] + 1),
                    ("commands", ["view 0"])):
                with self.subTest(scene=field):
                    changed = copy.deepcopy(rows)
                    changed[0]["scene"][field] = value
                    with self.assertRaisesRegex(
                            ValueError, "request differs from regenerated template or scene",
                    ):
                        self._verify(plan_id, environment, policy, changed)

    def test_extra_policy_field_is_rejected_even_after_resigning(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "plan"
            _, plan_id, environment, policy, rows = self._publish(
                folder, profile="rooms",
            )
            locked = recipe.load_catalog(folder, plan_id)
            changed = {**policy, "unreviewed_profile": True}
            changed_id = self._resign(environment, locked, changed)
            with self.assertRaisesRegex(
                    ValueError, "regenerated plan or catalog differs from sealed selection",
            ):
                self._verify(changed_id, environment, changed, rows)

    def test_modified_catalog_is_rejected_even_after_replan_signing(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "plan"
            _, plan_id, environment, policy, rows = self._publish(
                folder, profile="rooms",
            )
            locked = recipe.load_catalog(folder, plan_id)
            modified = copy.deepcopy(locked)
            modified["rooms"][0]["layout_sha256"] = _hash(999)
            modified_id = self._resign(environment, modified, policy)
            with self.assertRaisesRegex(
                    ValueError, "regenerated plan or catalog differs from sealed selection",
            ):
                self._verify(modified_id, environment, policy, rows)

    def test_plan_requires_current_logical_layout_even_after_resigning(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "plan"
            _, plan_id, env, policy, rows = self._publish(folder, profile="rooms")
            self.assertEqual(policy["layout_sha256"], digest((recipe.ROOT / "configs/hud/layout.json").read_bytes()))
            historical = policy | {"layout_sha256": "6ed9c7f7887089ab74a365f0d917c6ed76cb7506b4da217424022683894b31d0"}
            old_id = self._resign(env, recipe.load_catalog(folder, plan_id), historical)
            self.assertNotEqual(old_id, plan_id)
            with self.assertRaisesRegex(ValueError, "regenerated plan or catalog differs"):
                self._verify(old_id, env, historical, rows)
