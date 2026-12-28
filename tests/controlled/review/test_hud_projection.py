"""Synthetic and optional historical checks for strict HUD A-crop supervision."""

from __future__ import annotations

import unittest
from copy import deepcopy
from dataclasses import asdict

from isaacvision.controlled import io
from isaacvision.controlled.hud import (
    hud_active,
    hud_empty,
    hud_passive,
    hud_pocket,
    hud_resources,
    hud_spells,
    hud_trinkets,
)
from isaacvision.controlled.review import hud_projection, view_checks
from isaacvision.dataset import index as dataset_index
from isaacvision.dataset import views
from isaacvision.dataset.replay import (
    LeafConclusion,
    ReplayError,
    TaskLabels,
    validate_labels,
)
from tests.controlled.hud.test_hud_resources import _proof as resource_proof
from tests.controlled.hud.test_hud_spells import _proof as spell_proof

_UID = "c:plan:episode:step"
_ACTIVE = "TG-2B-ACTIVE"
_POCKET = "TG-2C-POCKET"
_TRINKET = "TG-2D-TRINKET"
_RESOURCES = "TG-2E-RESOURCES"
_RGB = bytes(views.FRAME_WIDTH * views.FRAME_HEIGHT * 3)


def _checked(labels: TaskLabels) -> dict:
    return {
        "status": "checked",
        "label_sha256": validate_labels(labels, frozenset(labels.leaves)),
        **asdict(labels),
    }


def _screen() -> dict:
    return _checked(TaskLabels(
        {"screen": {"playable": True}},
        {"/screen/playable": LeafConclusion("VALUE", "AL-SCR-01")},
    ))


def _passive_parent(
    count: int = 8,
    *,
    occupied: tuple[int, ...] = (0, 4),
    selected: int = 4,
) -> TaskLabels:
    slots = []
    for slot in range(count):
        present = slot in occupied
        collectible_id = None
        if present:
            collectible_id = 1 if slot == occupied[0] else 2
        slots.append({
            "slot": slot,
            "present": present,
            "selected": slot == selected,
            "collectible_id": collectible_id,
        })
    passive = hud_passive._labels(slots)
    return hud_resources._plain_labels(21, *resource_proof(), passive=passive)


def _spell_parent(mana: int = 2) -> TaskLabels:
    counters, icons, proof = spell_proof()
    counters["rows"][1]["value"] = mana
    for tile in proof["tiles"]:
        tile["bright"] = tile["slot"] < mana
    return hud_spells.spell_resources(counters, icons, proof)


def _projection_snapshot(projection: dataset_index.Projection) -> dict:
    return {
        "view": projection.view,
        "subject": projection.subject,
        "route": projection.route,
        "crop": projection.crop,
    }


def _assert_strict_supervision(test: unittest.TestCase, projection: dataset_index.Projection) -> None:
    test.assertIsInstance(projection, dataset_index.Projection)
    test.assertEqual(projection.view, "A")
    test.assertEqual(projection.conditions, ())
    supervision = projection.supervision
    test.assertIsInstance(supervision, TaskLabels)
    validate_labels(supervision, frozenset(supervision.leaves))
    test.assertNotIn("slot", supervision.labels)
    test.assertFalse(any(key.startswith("hud") for key in supervision.labels))
    test.assertFalse(any(pointer.startswith("/hud") for pointer in supervision.leaves))
    test.assertFalse(any(
        leaf.rule_id in ("AL-PRG-01", "AL-HUD-08")
        for leaf in supervision.leaves.values()
    ))
    test.assertNotIn(_UID, io.canonical(supervision.labels).decode("utf-8"))
    test.assertNotIn("player_character_id", supervision.labels)
    test.assertNotIn("visible_grid", supervision.labels)
    test.assertNotIn("display_slot", supervision.labels)


class _ActiveTests(unittest.TestCase):
    def test_active_slots_add_present_and_drop_program_fields(self):
        parent = hud_active._labels(_ACTIVE)
        before = deepcopy(parent)
        projections = hud_projection.hud_projections(_UID, {
            _ACTIVE: parent,
            "TG-X-UNRELATED": object(),
        })
        self.assertEqual(parent, before)
        self.assertEqual(len(projections), 2)
        for index, (slot_name, physical) in enumerate((
                ("primary", "active_primary"),
                ("secondary", "active_secondary"),
        )):
            projection = projections[index]
            _assert_strict_supervision(self, projection)
            crop = views.hud_crop_index(_UID, "active_items_top_left", physical)
            self.assertEqual(projection.subject, crop["subject"])
            self.assertEqual(projection.route, crop["route"])
            self.assertEqual(projection.crop, crop)
            source = parent.labels["hud"]["active_items"][index]
            labels = projection.supervision.labels
            expected = {
                key: value for key, value in source.items()
                if key not in ("slot", "selected", "charge_mode")
            }
            expected["present"] = True
            self.assertEqual(labels, expected)
            self.assertIsNone(labels.get("slot"))
            self.assertNotIn("selected", labels)
            self.assertNotIn("charge_mode", labels)
            self.assertEqual(projection.supervision.leaves, {
                "/present": LeafConclusion("VALUE", "AL-HUD-02"),
                "/item_id": LeafConclusion("VALUE", "AL-HUD-02"),
                "/charge": LeafConclusion("VALUE", "AL-HUD-02"),
                "/full": LeafConclusion("NA", "AL-HUD-02", "ticked_charge_bar"),
                "/overcharge": LeafConclusion("VALUE", "AL-HUD-02"),
                "/extra_hud": LeafConclusion("VALUE", "AL-HUD-02"),
            })
            self.assertEqual(slot_name, source["slot"])

    def test_hourglass_nested_extra_hud_leaves_are_relocated(self):
        parent = hud_active._labels(_ACTIVE, (56, 422))
        projections = hud_projection.hud_projections(_UID, {_ACTIVE: parent})
        self.assertEqual(len(projections), 2)
        supervision = projections[1].supervision
        _assert_strict_supervision(self, projections[1])
        self.assertEqual(supervision.labels, {
            "present": True, "item_id": 422, "charge": None, "full": None,
            "overcharge": None,
            "extra_hud": [{
                "kind": "glowing_hour_glass", "active": True,
                "count": None, "icon_index": None,
            }],
        })
        self.assertEqual(supervision.leaves["/extra_hud/0/kind"],
                         LeafConclusion("VALUE", "AL-HUD-02"))
        self.assertEqual(supervision.leaves["/extra_hud/0/active"],
                         LeafConclusion("VALUE", "AL-HUD-02"))
        self.assertEqual(supervision.leaves["/extra_hud/0/count"],
                         LeafConclusion("NA", "AL-HUD-02", "state_only_icon"))
        self.assertEqual(supervision.leaves["/extra_hud/0/icon_index"],
                         LeafConclusion("NA", "AL-HUD-02", "state_only_icon"))
        self.assertNotIn("/extra_hud", supervision.leaves)


class _PocketAndTrinketTests(unittest.TestCase):
    def test_pocket_keeps_siblings_and_existing_present(self):
        parent = hud_pocket._labels(hud_pocket._EMPRESS, hud_pocket._MAGIC)
        projections = hud_projection.hud_projections(_UID, {_POCKET: parent})
        self.assertEqual(len(projections), 4)
        source_slots = parent.labels["hud"]["pocket"]["slots"]
        for index, projection in enumerate(projections):
            _assert_strict_supervision(self, projection)
            crop = views.hud_crop_index(_UID, "pocket", f"pocket_slot_{index}")
            self.assertEqual(projection.subject, crop["subject"])
            self.assertEqual(projection.route, crop["route"])
            self.assertEqual(projection.crop, crop)
            source = source_slots[index]
            expected = {
                key: value for key, value in source.items()
                if key not in ("slot", "charge_mode")
            }
            self.assertEqual(projection.supervision.labels, expected)
            self.assertEqual(projection.supervision.labels["present"],
                             source["present"])
            self.assertNotIn("charge_mode", projection.supervision.labels)
            self.assertNotIn("/charge_mode", projection.supervision.leaves)
            self.assertFalse(any(pointer == "/slot"
                                 for pointer in projection.supervision.leaves))
            for pointer, leaf in parent.leaves.items():
                prefix = f"/hud/pocket/slots/{index}"
                if not pointer.startswith(prefix + "/"):
                    continue
                relative = pointer[len(prefix):]
                if relative in ("/slot", "/charge_mode"):
                    continue
                self.assertEqual(projection.supervision.leaves[relative], leaf)
        self.assertEqual(projections[1].supervision.leaves["/card_id"],
                         LeafConclusion("NA", "AL-HUD-03", "rear_card_uses_back_category"))
        self.assertIsNone(projections[1].supervision.labels["card_id"])


    def test_trinket_array_projects_present_slots_and_empty_bool_slots(self):
        pair = hud_trinkets._labels("trinket-1", True, ("trinket-55", False))
        projections = hud_projection.hud_projections(_UID, {_TRINKET: pair})
        self.assertEqual(len(projections), 2)
        for index, projection in enumerate(projections):
            _assert_strict_supervision(self, projection)
            crop = views.hud_crop_index(_UID, "held_trinkets", f"trinket_{index}")
            self.assertEqual(projection.subject, crop["subject"])
            self.assertEqual(projection.route, crop["route"])
            self.assertEqual(projection.crop, crop)
            source = pair.labels["hud"]["held_items"]["trinkets"][index]
            expected = {key: value for key, value in source.items() if key != "slot"}
            expected["present"] = True
            self.assertEqual(projection.supervision.labels, expected)
            self.assertEqual(projection.supervision.leaves["/present"],
                             LeafConclusion("VALUE", "AL-HUD-04"))
            self.assertNotIn("/slot", projection.supervision.leaves)

        single = hud_trinkets._labels("trinket-166", False)
        one = hud_projection.hud_projections(_UID, {_TRINKET: single})
        self.assertEqual(len(one), 2)
        _assert_strict_supervision(self, one[0])
        self.assertIs(one[0].supervision.labels["present"], True)
        self.assertEqual(one[0].supervision.labels["display_collectible_id"], None)
        self.assertEqual(one[0].supervision.leaves["/display_collectible_id"],
                         LeafConclusion("NA", "AL-HUD-04", "no_visible_replacement"))
        self.assertEqual(one[1].supervision, TaskLabels(
            {"present": False},
            {"/present": LeafConclusion("VALUE", "AL-HUD-04")},
        ))

        empty = hud_projection.hud_projections(
            _UID, {_TRINKET: hud_empty.slot_labels(_TRINKET)})
        self.assertEqual(len(empty), 2)
        for index, projection in enumerate(empty):
            _assert_strict_supervision(self, projection)
            self.assertEqual(projection.supervision, TaskLabels(
                {"present": False},
                {"/present": LeafConclusion("VALUE", "AL-HUD-04")},
            ))
            self.assertEqual(projection.crop, views.hud_crop_index(
                _UID, "held_trinkets", f"trinket_{index}"))


class _ResourceTests(unittest.TestCase):
    def test_passive_2x4_uses_physical_subject_order_and_display_slot_labels(self):
        parent = _passive_parent(8, occupied=(0, 4), selected=4)
        projections = hud_projection.hud_projections(_UID, {_RESOURCES: parent})
        self.assertEqual(len(projections), 8)
        physicals = (0, 1, 2, 3, 6, 7, 8, 9)
        source_slots = parent.labels["hud"]["passive_items"]["slots"]
        for display, (projection, physical) in enumerate(
                zip(projections, physicals, strict=True)):
            _assert_strict_supervision(self, projection)
            crop = views.hud_crop_index(
                _UID, "passive_items", f"passive_item_{physical}",
                player_character_id=21, visible_grid="grid_2x4")
            self.assertEqual(projection.subject, crop["subject"])
            self.assertEqual(projection.route, crop["route"])
            self.assertEqual(projection.crop, crop)
            source = source_slots[display]
            expected = {key: value for key, value in source.items() if key != "slot"}
            self.assertEqual(projection.supervision.labels, expected)
            self.assertEqual(projection.supervision.leaves, {
                "/present": LeafConclusion("VALUE", "AL-HUD-05"),
                "/collectible_id": (
                    LeafConclusion("VALUE", "AL-HUD-05") if source["present"]
                    else LeafConclusion("NA", "AL-HUD-05", "empty_passive_slot")
                ),
                "/selected": LeafConclusion("VALUE", "AL-HUD-05"),
            })
        self.assertIs(projections[4].supervision.labels["present"], True)
        self.assertEqual(projections[4].supervision.labels["collectible_id"], 2)
        self.assertIs(projections[4].supervision.labels["selected"], True)
        self.assertEqual(
            views.hud_crop_index(
                _UID, "passive_items", "passive_item_6",
                player_character_id=21, visible_grid="grid_2x4")["selectors"]["display_slot"],
            4,
        )

    def test_passive_2x6_and_selected_empty_slot_keep_selected(self):
        parent = _passive_parent(12, occupied=(0, 11), selected=4)
        projections = hud_projection.hud_projections(_UID, {_RESOURCES: parent})
        self.assertEqual(len(projections), 12)
        for display, projection in enumerate(projections):
            _assert_strict_supervision(self, projection)
            crop = views.hud_crop_index(
                _UID, "passive_items", f"passive_item_{display}",
                player_character_id=21, visible_grid="grid_2x6")
            self.assertEqual(projection.subject, crop["subject"])
            self.assertEqual(projection.route, crop["route"])
            self.assertEqual(projection.crop, crop)
        selected = projections[4].supervision
        self.assertEqual(selected.labels, {
            "present": False, "collectible_id": None, "selected": True,
        })
        self.assertEqual(selected.leaves["/collectible_id"],
                         LeafConclusion("NA", "AL-HUD-05", "empty_passive_slot"))
        self.assertEqual(selected.leaves["/selected"],
                         LeafConclusion("VALUE", "AL-HUD-05"))

    def test_spells_project_in_fixed_order_with_selected_retained(self):
        parent = _spell_parent(mana=3)
        projections = hud_projection.hud_projections(_UID, {_RESOURCES: parent})
        self.assertEqual(len(projections), 6)
        expected_spells = ("bomb", "black", "fart", "stinky", "stinky", "burning")
        source_slots = (
            parent.labels["hud"]["resources"]["character_specific"]["poop_spell_slots"])
        for index, projection in enumerate(projections):
            _assert_strict_supervision(self, projection)
            crop = views.hud_crop_index(
                _UID, "poop_spell_slots", f"poop_spell_slot_{index}",
                player_character_id=25)
            self.assertEqual(projection.subject, crop["subject"])
            self.assertEqual(projection.route, crop["route"])
            self.assertEqual(projection.crop, crop)
            self.assertEqual(projection.supervision.labels, {
                "spell": expected_spells[index],
                "active": index < 3,
                "selected": index == 0,
            })
            self.assertEqual(projection.supervision.leaves, {
                "/spell": LeafConclusion("VALUE", "AL-HUD-05"),
                "/active": LeafConclusion("VALUE", "AL-HUD-05"),
                "/selected": LeafConclusion("VALUE", "AL-HUD-05"),
            })
            source = source_slots[index]
            self.assertEqual(projection.supervision.labels["spell"], source["spell"])
            self.assertIs(projection.supervision.labels["active"], source["active"])
            self.assertIs(projection.supervision.labels["selected"], source["selected"])


class _CompatibilityAndIsolationTests(unittest.TestCase):
    def test_order_and_crops_match_view_checks_for_passive_and_spell_parents(self):
        for resources_parent in (
            _passive_parent(8),
            _spell_parent(mana=1),
        ):
            with self.subTest(kind="resources"):
                tasks = {
                    _ACTIVE: hud_active._labels(_ACTIVE),
                    _POCKET: hud_active._labels(_POCKET),
                    _TRINKET: hud_trinkets._labels("trinket-1", False),
                    _RESOURCES: resources_parent,
                }
                projections = hud_projection.hud_projections(_UID, tasks)
                outcomes = {view_checks.SCREEN: _screen()}
                outcomes.update({task: _checked(parent)
                                 for task, parent in tasks.items()})
                entries = view_checks.check_views(_UID, _RGB, outcomes)["entries"]
                self.assertEqual(
                    io.canonical([_projection_snapshot(item) for item in projections]),
                    io.canonical([
                        {key: entry[key] for key in ("view", "subject", "route", "crop")}
                        for entry in entries if entry["view"] == "A"
                    ]),
                )

    def test_inputs_are_not_modified_and_supervision_is_independent(self):
        tasks = {
            _ACTIVE: hud_active._labels(_ACTIVE),
            _POCKET: hud_pocket._labels(hud_pocket._EMPRESS, hud_pocket._MAGIC),
            _TRINKET: hud_trinkets._labels("trinket-1", False),
            _RESOURCES: _passive_parent(8),
            "TG-X-OTHER": ["ignored", None, 1],
        }
        before = deepcopy({key: value for key, value in tasks.items()
                           if key != "TG-X-OTHER"})
        projections = hud_projection.hud_projections(_UID, tasks)
        for key, value in tasks.items():
            if key != "TG-X-OTHER":
                self.assertEqual(value, before[key])
        projection = projections[1]
        projection.supervision.labels["present"] = False
        self.assertEqual(tasks[_ACTIVE], before[_ACTIVE])

    def test_unknown_visual_fields_are_preserved_while_program_rules_drop(self):
        parent = TaskLabels({
            "slot": {
                "future_visual": 7,
                "other": 5,
                "slot": "primary",
                "selected": True,
                "charge_mode": "rooms",
                "program_only": 9,
            },
            "hud": {"outside": 1},
        }, {
            "/slot/future_visual": LeafConclusion("VALUE", "AL-HUD-02"),
            "/slot/other": LeafConclusion("VALUE", "AL-HUD-02"),
            "/slot/slot": LeafConclusion("VALUE", "AL-HUD-02"),
            "/slot/selected": LeafConclusion("VALUE", "AL-PRG-01"),
            "/slot/charge_mode": LeafConclusion("VALUE", "AL-PRG-01"),
            "/slot/program_only": LeafConclusion("VALUE", "AL-PRG-01"),
        })
        result = hud_projection._relocate(
            parent, "/slot", parent.labels["slot"],
            ("slot", "selected", "charge_mode"),
            present=True, present_rule="AL-HUD-02",
        )
        validate_labels(result, frozenset(result.leaves))
        self.assertEqual(result.labels, {
            "future_visual": 7, "other": 5, "present": True,
        })
        self.assertEqual(result.leaves, {
            "/future_visual": LeafConclusion("VALUE", "AL-HUD-02"),
            "/other": LeafConclusion("VALUE", "AL-HUD-02"),
            "/present": LeafConclusion("VALUE", "AL-HUD-02"),
        })


    def test_unchecked_or_tampered_parents_are_rejected_not_projected(self):
        active = hud_active._labels(_ACTIVE)
        pocket = hud_pocket._labels(hud_pocket._EMPRESS, hud_pocket._MAGIC)
        trinket = hud_trinkets._labels("trinket-1", False)
        passive = _passive_parent(8)
        spell = _spell_parent(mana=2)

        def alter(labels, fn):
            altered = deepcopy(labels)
            fn(altered)
            return altered

        cases = [
            (_ACTIVE, alter(active, lambda p: p.labels["hud"]["active_items"][1].update(
                item_id=33))),
            (_ACTIVE, alter(active, lambda p: p.labels["hud"]["active_items"][0].update(
                extra=1))),
            (_ACTIVE, alter(active, lambda p: p.labels["hud"]["active_items"].pop())),
            (_ACTIVE, alter(active, lambda p: p.leaves.update({
                "/hud/active_items/0/selected": LeafConclusion("VALUE", "AL-HUD-02"),
            }))),
            (_ACTIVE, alter(active, lambda p: p.leaves.pop(
                "/hud/active_items/0/item_id"))),
            (_POCKET, alter(pocket, lambda p: p.labels["hud"]["pocket"]["slots"][1].update(
                card_id=42))),
            (_POCKET, alter(pocket, lambda p: p.labels["hud"]["pocket"]["slots"][0].update(
                slot=False))),
            (_POCKET, alter(pocket, lambda p: p.labels["hud"]["pocket"]["slots"].pop())),
            (_POCKET, alter(pocket, lambda p: p.leaves.update({
                "/hud/pocket/slots/0/charge_mode": LeafConclusion("VALUE", "AL-HUD-03"),
            }))),
            (_TRINKET, alter(trinket, lambda p: p.labels["hud"]["held_items"]["trinkets"][0]
                             .update(slot=1))),
            (_TRINKET, alter(trinket, lambda p: p.labels["hud"]["held_items"]["trinkets"][0]
                             .update(extra=1))),
            (_TRINKET, alter(trinket, lambda p: p.leaves.pop(
                "/hud/held_items/trinkets/0/trinket_id"))),
            (_RESOURCES, alter(passive, lambda p: p.labels["hud"]["passive_items"]["slots"][0]
                               .update(extra=1))),
            (_RESOURCES, alter(passive, lambda p: p.labels["hud"]["resources"].update(
                extra=1))),
            (_RESOURCES, alter(passive, lambda p: p.leaves.pop(
                "/hud/passive_items/slots/0/present"))),
            (_RESOURCES, alter(passive, lambda p: [
                p.labels["hud"]["passive_items"]["slots"][i].update(selected=False)
                for i in range(8)
            ])),
            (_RESOURCES, alter(spell, lambda p: p.labels["hud"]["resources"]
                               ["character_specific"]["poop_spell_slots"][0]
                               .update(spell="unknown"))),
            (_RESOURCES, alter(spell, lambda p: p.labels.update(hidden={}))),
            (_RESOURCES, alter(spell, lambda p: p.leaves.pop("/hud/resources/coins"))),
            (_RESOURCES, alter(spell, lambda p: p.labels["hud"]["resources"].update(
                bombs=0))),
        ]
        for task, parent in cases:
            with self.subTest(task=task), self.assertRaises((ReplayError, ValueError)):
                hud_projection.hud_projections(_UID, {task: parent})

        unsupported = hud_trinkets._labels("trinket-138", False, ("trinket-1", False))
        with self.assertRaises((ReplayError, ValueError)):
            hud_projection.hud_projections(_UID, {_TRINKET: unsupported})
