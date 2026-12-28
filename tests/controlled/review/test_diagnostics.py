"""Synthetic contract regressions for controlled field diagnostics and audit I/O."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from isaacvision.controlled.io import digest
from isaacvision.controlled.review import audit
from isaacvision.controlled.review.audit import _door_masks, _heart_masks, _write_report
from isaacvision.controlled.review.diagnostics import (
    FieldAudit,
    _probes,
    effect_masks,
    joint_effects,
)
from isaacvision.dataset.domains import pending_report
from isaacvision.dataset.views import decode_creep_mask


def _diag(**overrides):
    result = {
        "floor": {"status": "unresolved"},
        "tutorial": {"status": "unresolved"},
        "walls": {"status": "unresolved", "walls": []},
        "shadows": {"status": "unresolved", "shadows": []},
        "protected_sources": [],
        "plain_hearts": {"status": "unresolved", "slots": []},
        "doors": {"status": "unresolved", "doors": []},
        "digits": {},
        "screen": {"status": "unresolved"},
        "counters": {"status": "unresolved", "direct_bound": False, "rows": []},
        "resource_icons": {"status": "unresolved", "tiles": [], "values": {}},
        "hearts": {"status": "unresolved", "tiles": []},
        "pocket": {"status": "unresolved", "tiles": []},
        "materials": {"counts": {}},
        "spawn": {"counts": {}},
        "groups": {},
        "joint_effects": None,
        "unresolved_groups": 0,
        "entities_without_tagged_triangles": [],
        "grid_without_tagged_triangles": [],
    }
    result.update(overrides)
    return result


def _rich_diagnostics():
    return _diag(
        floor={"status": "matched"},
        doors={"status": "matched", "doors": [
            {"status": "matched", "contribution": {"box": {"x_min": 0.0}}},
        ]},
        digits={"coins": {"status": "matched"}},
        hearts={"status": "candidate", "tiles": [
            {"in_crop_rgb": 2, "animations": ["RedHeartFull"]},
        ]},
        groups={"g": {
            "effect_masks": {"model": [{"mask": {}}]},
            "icon_tests": [
                {"location": "active_items_top_left", "matches": ["a"], "tested": 1},
                {"location": "held_trinkets", "matches": ["a", "b"], "tested": 2},
                {"location": "pedestal_item", "matches": [], "tested": 1},
                {"location": "pickup", "matches": ["a"], "tested": 1},
            ],
        }},
    )


def _icon(location, count):
    return {"location": location, "matches": [str(i) for i in range(count)],
            "tested": count}


def _tile(animations, in_crop_rgb):
    return {"animations": list(animations), "in_crop_rgb": in_crop_rgb}


class _FieldProbeTests(unittest.TestCase):
    """Field path, precedence, CurseHeart and measurement-count contracts."""

    def test_dice_pattern_is_diagnostic_only_and_does_not_prove_a_function_or_room_type(self):
        fields = FieldAudit()
        for status in ("candidate", "unresolved"):
            fields.add(_diag(groups={"entity-4": {"dice_floor_comparison": {"status": status}}}))
        summary = fields.summary()
        self.assertIs(summary["training_eligible"], False)
        items = summary["fields"]
        prefix = "room.functional_decorations[]."
        self.assertEqual(items[prefix + "dice_pips"]["observations"],
                         {"single_pattern_match": 1, "unresolved": 1})
        self.assertEqual(items[prefix + "box.x_min"]["observations"], {"per_source_only": 2})
        for path in (prefix + "kind", "room.room_type_id"):
            self.assertEqual(items[path]["not_measured"], 2)
        self.assertEqual(items[prefix + "dice_pips"]["rejected_frames"], 2)

    def test_mapped_paths_are_current_protocol_fields(self):
        fields = pending_report()["fields"]
        self.assertEqual(len(fields), 277)
        probes = _probes(_rich_diagnostics())
        self.assertEqual(len(probes), 26)
        self.assertLessEqual(set(probes), set(fields))
        expected = {
            "screen.playable",
            "room.floor_box.x_min", "room.floor_box.x_max",
            "room.floor_box.y_min", "room.floor_box.y_max",
            "room.floor_outline[].x", "room.floor_outline[].y",
            "room.doors[].box.x_min", "room.doors[].box.x_max",
            "room.doors[].box.y_min", "room.doors[].box.y_max",
            "hud.resources.coins", "hud.health.visible",
            "hud.health.hearts[].type", "hud.health.hearts[].fill",
            "combat_effects.creeps[].box.x_min",
            "combat_effects.creeps[].box.x_max",
            "combat_effects.creeps[].box.y_min",
            "combat_effects.creeps[].box.y_max",
            "combat_effects.creeps[].mask.width",
            "combat_effects.creeps[].mask.height",
            "combat_effects.creeps[].mask.counts",
            "hud.active_items[].item_id",
            "hud.held_items.trinkets[].trinket_id",
            "scene_objects.pedestal_items[].item_id",
            "scene_objects.pickups[].trinket.trinket_id",
        }
        self.assertEqual(set(probes), expected)

        field_audit = FieldAudit()
        self.assertEqual(len(field_audit.report["fields"]), 277)
        self.assertEqual(set(field_audit.counts), set(fields))
        field_audit.add(_rich_diagnostics())

    def test_new_icon_locations_and_character_digits_have_distinct_paths(self):
        d = _diag(groups={"slot": {"icon_tests": [
            _icon("pocket", 1), _icon("passive_items", 2)]}},
            digits={"character_specific.soul_charges": {"status": "matched"}})
        report = FieldAudit()
        report.add(d)
        self.assertEqual({k: v for k, v in _probes(d).items() if k.startswith("hud.")}, {
            "hud.pocket.slots[].item_id": "single_crop_match",
            "hud.passive_items.slots[].collectible_id": "collision",
            "hud.resources.character_specific.soul_charges": "matched",
        })

    def test_pocket_contribution_uses_each_physical_crop_and_rejects_ambiguous_slot(self):
        front = {"slot": "pocket_slot_0", "draw": 9, "first": 2}
        back = {"slot": "pocket_slot_1", "draw": 9, "first": 0}
        pocket = {"status": "candidate", "tiles": [front, back]}
        replay = unittest.mock.Mock()
        mask = np.zeros((480, 854), bool)
        mask[410, 760] = mask[399, 810] = mask[467, 827] = True
        replay.ablate_primitives.return_value = mask, mask
        audit._pocket_masks(pocket, replay, "frame")
        self.assertEqual([args[0][0] for args in replay.ablate_primitives.call_args_list],
                         ["d9-t2-n2", "d9-t0-n2"])
        self.assertEqual((front["in_crop_rgb"], back["in_crop_rgb"]), (1, 1))
        self.assertEqual([t["contribution"]["changed_rgb"] for t in pocket["tiles"]], [3, 3])

        def measured():
            probes = _probes(_diag(pocket=pocket))
            return {p: v for p, v in probes.items() if p.startswith("hud.pocket.")}

        fields = {"hud.pocket.slots[]." + field for field in ("present", "slot")}
        self.assertEqual(measured(), dict.fromkeys(fields, "atlas_contribution"))
        back["in_crop_rgb"] = 0
        self.assertEqual(measured(), dict.fromkeys(fields, "incomplete_contribution"))
        pocket["tiles"].append({**front, "draw": 10})
        self.assertEqual(measured(), dict.fromkeys(fields, "ambiguous_slot"))
        pocket["status"] = "unresolved"
        self.assertEqual(measured(), {})

    def test_visible_passive_layout_requires_every_physical_crop_including_empty_selected(self):
        grid = {"visible_grid": "grid_2x4",
                "cells": tuple((i, i, 0, 4 if i == 0 else 2) for i in (0, 1, 2, 3, 6, 7, 8, 9)),
                "selection": (6, 10, 0, 2)}
        full = np.ones((480, 854), bool)
        blank = np.zeros_like(full)
        replay = unittest.mock.Mock()
        replay.ablate_primitives.return_value = full, full
        panel = audit._passive_masks(grid, replay, "frame", 21)
        self.assertEqual(panel["status"], "candidate")
        self.assertEqual([s["slot"] for s in panel["slots"]], list(range(8)))
        self.assertEqual([s["present"] for s in panel["slots"]], [True] + [False] * 7)
        self.assertEqual([s["slot"] for s in panel["slots"] if s["selected"]], [4])
        self.assertEqual(panel["slots"][4]["physical"], 6)
        self.assertEqual(panel["slots"][4]["in_crop_rgb"], 32*32)
        self.assertEqual(audit._passive_masks(grid, replay, "frame", None)["status"], "unresolved")
        replay.ablate_primitives.side_effect = lambda *ids: (
            (blank, blank) if "d6-t0-n2" in ids else (full, full))
        hidden = audit._passive_masks(grid, replay, "frame", 21)
        self.assertEqual(hidden["status"], "unresolved")
        self.assertIsNone(hidden["visible_grid"])
        self.assertEqual(hidden["slots"], [])

    def test_icon_precedence_and_once_per_frame_counting(self):
        path = "hud.active_items[].item_id"

        def outcome(*counts):
            diagnostics = _diag(groups={"g": {"icon_tests": [
                _icon("active_items_top_left", count) for count in counts
            ]}})
            return _probes(diagnostics)[path]

        cases = [
            ((1,), "single_crop_match"),
            ((2,), "collision"),
            ((0,), "no_match"),
            ((1, 1), "single_crop_match"),
            ((1, 2), "collision"),
            ((2, 1), "collision"),
            ((1, 0), "no_match"),
            ((0, 1), "no_match"),
            ((2, 0), "no_match"),
            ((0, 2), "no_match"),
            ((2, 1, 0), "no_match"),
            ((0, 2, 1), "no_match"),
        ]
        for counts, expected in cases:
            with self.subTest(counts=counts):
                self.assertEqual(outcome(*counts), expected)

        separate = _probes(_diag(groups={"g": {"icon_tests": [
            _icon("active_items_top_left", 2),
            _icon("held_trinkets", 1),
        ]}}))
        self.assertEqual(separate["hud.active_items[].item_id"], "collision")
        self.assertEqual(separate["hud.held_items.trinkets[].trinket_id"],
                         "single_crop_match")

        field_audit = FieldAudit()
        field_audit.add(_diag(groups={"g": {"icon_tests": [
            _icon("active_items_top_left", 1),
            _icon("active_items_top_left", 1),
        ]}}))
        field_audit.add(_diag(groups={"g": {"icon_tests": [
            _icon("active_items_top_left", 2),
            _icon("active_items_top_left", 1),
        ]}}))
        field_audit.add(_diag())
        summary = field_audit.summary()
        active = summary["fields"][path]
        self.assertEqual(active["observations"],
                         {"single_crop_match": 1, "collision": 1})
        self.assertEqual(active["not_measured"], 1)
        self.assertEqual(active["rejected_frames"], 3)
        self.assertEqual(active["rejection_rule"], "AL-CER-01")
        unmeasured = summary["fields"]["hud.health.hearts[].type"]
        self.assertEqual(unmeasured["observations"], {})
        self.assertEqual(unmeasured["not_measured"], 3)
        self.assertEqual(unmeasured["rejected_frames"], 3)
        self.assertEqual(unmeasured["rejection_rule"], "AL-CER-01")

    def test_curse_heart_masks_type_and_fill_but_keeps_visibility(self):
        def probes(tiles, status="candidate"):
            return _probes(_diag(hearts={"status": status, "tiles": tiles}))

        visible = "hud.health.visible"
        heart_type = "hud.health.hearts[].type"
        fill = "hud.health.hearts[].fill"

        curse = probes([_tile(["CurseHeart"], 4), _tile(["CurseHeart"], 2)])
        self.assertEqual(curse[visible], "atlas_contribution")
        self.assertNotIn(heart_type, curse)
        self.assertNotIn(fill, curse)

        mixed = probes([
            _tile(["CurseHeart"], 4),
            _tile(["RedHeartFull"], 4),
        ])
        self.assertEqual(mixed[visible], "atlas_contribution")
        self.assertNotIn(heart_type, mixed)
        self.assertNotIn(fill, mixed)

        incomplete_curse = probes([
            _tile(["CurseHeart"], 0),
            _tile(["CurseHeart"], 3),
        ])
        self.assertEqual(incomplete_curse[visible], "incomplete_contribution")
        self.assertNotIn(heart_type, incomplete_curse)
        self.assertNotIn(fill, incomplete_curse)

        normal = probes([
            _tile(["RedHeartFull"], 2),
            _tile(["BlueHeartHalf"], 1),
        ])
        self.assertEqual(normal[visible], "atlas_contribution")
        self.assertEqual(normal[heart_type], "atlas_contribution")
        self.assertEqual(normal[fill], "atlas_contribution")

        incomplete_normal = probes([
            _tile(["RedHeartFull"], 2),
            _tile(["BlueHeartHalf"], 0),
        ])
        self.assertEqual(incomplete_normal[visible], "incomplete_contribution")
        self.assertEqual(incomplete_normal[heart_type], "incomplete_contribution")
        self.assertEqual(incomplete_normal[fill], "incomplete_contribution")

        unresolved = probes([], status="unresolved")
        for path in (visible, heart_type, fill):
            self.assertNotIn(path, unresolved)

    def test_floor_and_door_geometry_probe_clipping_boundaries(self):
        floor_paths = ("room.floor_box.x_min", "room.floor_box.x_max",
                       "room.floor_box.y_min", "room.floor_box.y_max",
                       "room.floor_outline[].x", "room.floor_outline[].y")
        for status in ("matched", "unresolved", "conflict"):
            with self.subTest(floor=status):
                probes = _probes(_diag(floor={"status": status}))
                for path in floor_paths:
                    self.assertEqual(probes[path], status)

        door_paths = ("room.doors[].box.x_min", "room.doors[].box.x_max",
                      "room.doors[].box.y_min", "room.doors[].box.y_max")
        unresolved = _probes(_diag(doors={"status": "unresolved", "doors": [
            {"contribution": {"box": {"x_min": 0.0}}},
        ]}))
        for path in door_paths:
            self.assertEqual(unresolved[path], "unresolved")

        # A matched frame whose doors are all clipped out has no box probe.
        clipped = _probes(_diag(doors={"status": "matched", "doors": [
            {"status": "outside_viewport",
             "contribution": {"changed_rgb": 0, "box": None}},
            {"status": "outside_viewport", "ranges": []},
        ]}))
        for path in door_paths:
            self.assertNotIn(path, clipped)

        one_visible = _probes(_diag(doors={"status": "matched", "doors": [
            {"status": "outside_viewport",
             "contribution": {"changed_rgb": 0, "box": None}},
            {"status": "matched", "contribution": {
                "changed_rgb": 3, "box": {"x_min": 0.1}}},
        ]}))
        for path in door_paths:
            self.assertEqual(one_visible[path], "matched")

        digits = _probes(_diag(digits={
            "coins": {"status": "matched"},
            "keys": {"status": "unresolved"},
        }))
        self.assertEqual(digits["hud.resources.coins"], "matched")
        self.assertEqual(digits["hud.resources.keys"], "unresolved")


class _Replay:
    def __init__(self, native, model):
        self.native, self.model = native, model
        self.calls = []

    def ablate(self, *ids):
        self.calls.append(ids)
        return self.native, self.model


class _JointEffectTests(unittest.TestCase):
    """Joint edits measure native and model grids independently and read back."""

    def test_joint_effects_two_grids_and_rle_round_trip(self):
        native = np.zeros((5, 7), dtype=np.bool_)
        native[1, 1:3] = True
        native[2, 1] = True
        native[4, 6] = True
        model = np.zeros((4, 6), dtype=np.bool_)
        model[0, 0] = True
        model[1, 1] = True
        replay = _Replay(native, model)
        groups = {
            "b": {"effect_masks": {"model": []}},
            "a": {"effect_masks": {"model": []}},
            "c": {},
        }
        result = joint_effects(groups, replay)
        self.assertEqual(replay.calls, [("a", "b")])
        self.assertEqual(result["groups"], ["a", "b"])
        self.assertEqual(result["changed_rgb"], int(model.sum()))
        self.assertEqual(set(result["masks"]), {"native", "model"})

        self.assertEqual(effect_masks(native, model), result["masks"])
        for grid, shape, count in (("native", (5, 7), 2), ("model", (4, 6), 1)):
            with self.subTest(grid=grid):
                components = result["masks"][grid]
                self.assertEqual(len(components), count)
                decoded = np.zeros(shape, dtype=np.bool_)
                for component in components:
                    self.assertEqual(set(component), {"box_px", "box", "mask"})
                    mask = component["mask"]
                    self.assertEqual((mask["height"], mask["width"]), shape)
                    part = decode_creep_mask(mask, component["box_px"])
                    decoded |= part
                source = native if grid == "native" else model
                np.testing.assert_array_equal(decoded, source)

    def test_joint_effects_requires_two_effect_groups(self):
        replay = _Replay(np.zeros((1, 2), dtype=np.bool_),
                         np.zeros((1, 2), dtype=np.bool_))
        for groups in (
            {},
            {"a": {"effect_masks": {"model": []}}},
            {"a": {"effect_masks": {"model": []}}, "b": {}},
        ):
            with self.subTest(groups=groups):
                self.assertIsNone(joint_effects(groups, replay))
        self.assertEqual(replay.calls, [])


class _HeartMaskTests(unittest.TestCase):
    """Heart crop counts include only pixels inside the health ROI."""

    def test_heart_masks_respect_health_crop_boundaries(self):
        def mask_at(points):
            mask = np.zeros((480, 854), dtype=np.bool_)
            for x, y in points:
                mask[y, x] = True
            return mask

        inside = [(112, 24), (327, 131), (112, 131), (327, 24)]
        outside = [(111, 24), (328, 131), (112, 23), (112, 132)]
        masks = {
            "d2-t6-n2": mask_at(inside + outside),
            "d3-t0-n2": mask_at(outside),
        }

        class Replay:
            def __init__(self):
                self.calls = []

            def ablate_primitives(self, key):
                self.calls.append(key)
                return np.zeros((480, 854, 3), dtype=np.uint8), masks[key]

        replay = Replay()
        hearts = {"tiles": [
            {"draw": 2, "first": 6},
            {"draw": 3, "first": 0},
        ]}
        _heart_masks(hearts, replay, "frame-a")
        self.assertEqual(replay.calls, ["d2-t6-n2", "d3-t0-n2"])

        first, second = hearts["tiles"]
        self.assertEqual(first["in_crop_rgb"], len(inside))
        self.assertEqual(second["in_crop_rgb"], 0)
        self.assertGreater(first["contribution"]["changed_rgb"], len(inside))
        self.assertEqual(first["contribution"]["mask_sha256"],
                         digest(masks["d2-t6-n2"].tobytes()))
        self.assertEqual(second["contribution"]["changed_rgb"], len(outside))
        self.assertEqual(first["contribution"]["box_px"], (111, 23, 329, 133))


class _DoorMaskTests(unittest.TestCase):
    """Door mask ownership and draw ranges are validated before ablation."""

    def test_door_masks_ablate_valid_ranges_and_reject_invalid_bounds(self):
        native = np.zeros((4, 5, 3), dtype=np.uint8)
        mask = np.zeros((4, 5), dtype=np.bool_)
        mask[1, 2] = True

        class Replay:
            def __init__(self):
                self.calls = []

            def ablate_primitives(self, *ids):
                self.calls.append(ids)
                return native, mask

        draws = [{"triangles": 8}, {"triangles": 4}]
        replay = Replay()
        doors = {"doors": [
            {"ranges": []},
            {"ranges": [[0, 0, 2], [1, 0, 4]]},
            {"ranges": [[0, 2, 2]]},
        ]}
        _door_masks(doors, replay, draws)
        self.assertEqual(replay.calls, [
            ("d0-t0-n2", "d1-t0-n2", "d1-t2-n2"),
            ("d0-t2-n2",),
        ])
        self.assertNotIn("contribution", doors["doors"][0])
        self.assertEqual(doors["doors"][1]["contribution"]["changed_rgb"], 1)
        self.assertEqual(doors["doors"][1]["contribution"]["box_px"],
                         (2, 1, 3, 2))

        invalid_ranges = (
            [[-1, 0, 2]],
            [[2, 0, 2]],
            [[0, -1, 2]],
            [[0, 0, 0]],
            [[0, 0, 1]],
            [[0, 1, 2]],
            [[0, 0, 3]],
            [[0, 0, 10]],
            [[True, 0, 2]],
            [[0, False, 2]],
            [[0, 0, True]],
        )
        for ranges in invalid_ranges:
            with self.subTest(ranges=ranges):
                replay = Replay()
                with self.assertRaisesRegex(ValueError, "invalid door layer range"):
                    _door_masks({"doors": [{"ranges": ranges}]}, replay, draws)
                self.assertEqual(replay.calls, [])

        for doors in (
            {"doors": [{"ranges": [[0, 0, 2], [0, 0, 2]]}]},
            {"doors": [{"ranges": [[0, 0, 2]]}, {"ranges": [[0, 0, 2]]}]},
        ):
            with self.subTest(doors=doors), self.assertRaisesRegex(
                    ValueError, "door layer claimed twice"):
                _door_masks(doors, Replay(), draws)


class _ReportTests(unittest.TestCase):
    """Atomic report writing, counts and cleanup on every failure path."""

    def setUp(self):
        self.tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.folder = Path(self.tmp)
        self.report = self.folder / "report.json"
        self.metadata = {
            "summary": {
                "format": "iv-attribution/1",
                "plan_id": "plan-a",
                "passes": 2,
                "fields_pending": 277,
                "training_eligible": False,
            },
            "details": {
                "versions": {"diagnostics": "a" * 64},
                "visual_sha256": "b" * 64,
            },
        }

    def assert_clean(self, names):
        self.assertEqual(sorted(path.name for path in self.folder.iterdir()),
                         sorted(names))

    def test_empty_report_raises_without_publishing_or_leaving_temp(self):
        with self.assertRaisesRegex(ValueError, "empty attribution audit"):
            _write_report(self.report, iter(()), self.metadata)
        self.assert_clean([])

    def test_report_writes_content_counts_and_qualification(self):
        icons = [
            _icon("active_items_top_left", 1),
            _icon("active_items_top_left", 2),
            _icon("pickup", 0),
        ]
        icons[2]["tested"] = 3
        diagnostics = _diag(
            screen={"status": "candidate"},
            counters={"status": "candidate", "direct_bound": True, "rows": [{"glyphs": [{}, {}]}]},
            resource_icons={"status": "candidate", "tiles": [{}, {"tested": 3}, {"tested": 2}],
                            "values": {"golden_key": False, "golden_bomb": None, "giga_bomb": True}},
            floor={"status": "matched", "water_transfer": {"active": True}},
            doors={"status": "matched", "doors": [
                {"status": "outside_viewport",
                 "contribution": {"changed_rgb": 0, "box": None}},
                {"status": "matched",
                 "contribution": {"changed_rgb": 3, "box": {"x_min": 0.5}}},
            ]},
            digits={"coins": {"status": "matched"},
                    "keys": {"status": "conflict"}},
            hearts={"status": "candidate", "tiles": [
                {"in_crop_rgb": 1, "animations": ["RedHeartFull"]},
                {"in_crop_rgb": 0, "animations": ["RedHeartFull"]},
            ]},
            pocket={"status": "candidate", "tiles": [
                {"in_crop_rgb": 0, "slot": "pocket_slot_1"},
                {"in_crop_rgb": 16, "slot": "pocket_slot_0"},
            ]},
            materials={"counts": {"solid": 2, "opaque": 1}},
            spawn={"counts": {"spawned": 1}},
            groups={
                "g1": {
                    "animation": {"reason": "matched"},
                    "layers": {"reason": "single"},
                    "effect_masks": {"model": [{"mask": {}}, {"mask": {}}]},
                    "icon_tests": icons,
                },
                "g2": {
                    "animation": {"reason": "absent"},
                    "layers": {"reason": "overlap"},
                },
            },
            joint_effects={"groups": ["g1", "g2"]},
            unresolved_groups=2,
            entities_without_tagged_triangles=["entity-a"],
            grid_without_tagged_triangles=[1, 2],
        )
        check = {
            "frame_uid": "c:plan-a:episode:step",
            "training_eligible": False,
            "diagnostics": diagnostics,
        }
        summary = _write_report(self.report, [check], self.metadata)
        expected_counts = {
            "frames": 1,
            "icon_tests": 3,
            "icon_comparisons_per_pass": 6,
            "matched_floors": 1,
            "tutorial_floor_candidates": 0,
            "water_transfers": 1,
            "matched_door_frames": 1,
            "offscreen_doors": 1,
            "visible_door_groups": 1,
            "untagged_groups": 2,
            "untagged_entities": 1,
            "untagged_grid": 2,
            "joint_effect_edits": 1,
            "heart_atlas_frames": 1,
            "heart_tiles_in_crop": 1,
            "pocket_atlas_frames": 1,
            "pocket_tiles_in_crop": 1,
            "pocket_comparisons_per_pass": 0,
            "icon_collisions_on_input": 1,
            "effect_source_components": 2,
            "matched_digits": 1,
            "digit_conflicts": 1,
            "screen_candidates": 1,
            "nonplayable_candidates": 0,
            "counter_frames": 1,
            "bound_counter_frames": 1,
            "visible_glyphs": 2,
            "resource_icon_frames": 1,
            "resource_comparisons_per_pass": 5,
            "wall_frames": 0,
            "visible_wall_strips": 0,
            "persistent_shadow_frames": 0,
            "persistent_shadow_quads": 0,
            "protected_sources": 0,
            "plain_heart_frames": 0,
            "plain_heart_slots": 0,
        }
        expected = {
            **self.metadata["summary"],
            **expected_counts,
            "material_inputs": {"solid": 2, "opaque": 1},
            "tagged_animations": {"matched": 1, "absent": 1},
            "current_layers": {"single": 1, "overlap": 1},
            "spawn_requests": {"spawned": 1},
        }
        self.assertEqual(summary, expected)
        self.assert_clean(["report.json"])

        payload = json.loads(self.report.read_bytes().decode("utf-8"))
        self.assertEqual(payload["checks"], [check])
        self.assertEqual(payload["summary_version"], 8)
        for key, value in expected.items():
            self.assertEqual(payload[key], value)
        self.assertEqual(payload["versions"], self.metadata["details"]["versions"])
        self.assertEqual(payload["visual_sha256"], "b" * 64)
        qualification = payload["qualification"]
        self.assertEqual(len(qualification["fields"]), 277)
        self.assertEqual(qualification["gate"], "AL-CER-01")
        self.assertFalse(qualification["training_eligible"])
        self.assertEqual(qualification["fields"]["screen.playable"]["observations"], {"candidate": 1})
        self.assertEqual(qualification["fields"]["hud.resources.golden_bomb"]["observations"],
                         {"covered_by_giga": 1})
        active = qualification["fields"]["hud.active_items[].item_id"]
        self.assertEqual(active["observations"], {"collision": 1})
        self.assertEqual(active["not_measured"], 0)
        self.assertEqual(active["rejected_frames"], 1)
        self.assertEqual(active["rejection_rule"], "AL-CER-01")
        unmeasured = qualification["fields"]["hud.resources.bombs"]
        self.assertEqual(unmeasured["observations"], {})
        self.assertEqual(unmeasured["not_measured"], 1)
        self.assertEqual(unmeasured["rejected_frames"], 1)

    def test_existing_report_is_not_replaced_and_temp_is_removed(self):
        self.report.write_bytes(b"sentinel")
        check = {"diagnostics": _diag()}
        with self.assertRaises(FileExistsError):
            _write_report(self.report, [check], self.metadata)
        self.assertEqual(self.report.read_bytes(), b"sentinel")
        self.assert_clean(["report.json"])

    def test_report_limit_failure_publishes_nothing_and_cleans_temp(self):
        check = {"diagnostics": _diag()}
        with patch.object(audit, "_MAX_REPORT", 20), self.assertRaisesRegex(
                OSError, "audit exceeds report limit or short write"):
            _write_report(self.report, [check], self.metadata)
        self.assert_clean([])

    def test_iterator_failure_publishes_nothing_and_cleans_temp(self):
        def failing():
            yield {"diagnostics": _diag(floor={"status": "matched"})}
            raise RuntimeError("iteration fault")

        with self.assertRaisesRegex(RuntimeError, "iteration fault"):
            _write_report(self.report, failing(), self.metadata)
        self.assert_clean([])
