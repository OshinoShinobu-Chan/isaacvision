"""Synthetic coverage vectors exercise actual selected and certified view accounting."""

import unittest

from isaacvision.dataset.coverage import (
    ROOM_GEOMETRY_SUBJECT,
    ROOM_GEOMETRY_TASK,
    ROOM_PURPOSE_QUOTAS,
    ROOM_SPLIT_QUOTAS,
    WORLD_LANES,
    CoverageFrame,
    audit_controlled_coverage,
    world_load,
)


def _boxes(**lanes):
    return {lane: [] for lane in WORLD_LANES} | lanes


class _WorldLoadTests(unittest.TestCase):
    """Check thresholds, directionality and strict geometry input."""

    def test_all_seven_bins_have_inclusive_lower_edge(self):
        for count, expected in ((0, 0), (5, 0), (6, 1), (20, 3), (32, 4), (80, 6)):
            with self.subTest(count=count):
                boxes = _boxes(player=[(9 * i, 0, 9 * i + 9, 9) for i in range(count)])
                self.assertEqual(world_load(boxes), {
                    "N": count, "K": int(count > 0), "S": 0, "O": 0, "L": count, "bin": expected,
                })

    def test_small_and_directed_overlaps_count_once_across_all_routes(self):
        boxes = _boxes(
            player=[(0, 0, 16, 16), (0, 0, 4, 4), (16, 0, 24, 8)],
            indicator=[(100, 20, 108, 28), (106, 20, 114, 28)],
            creeps=[(120, 20, 129, 29), (127, 20, 136, 29)],
        )
        self.assertEqual(world_load(boxes), {"N": 7, "K": 3, "S": 4, "O": 3, "L": 14, "bin": 2})
        same = (852, 478, 854, 480)
        repeated = _boxes(player=[same, same], landing_shadows=[same])
        self.assertEqual(world_load(repeated), {"N": 3, "K": 2, "S": 3, "O": 3, "L": 8, "bin": 1})

    def test_overlap_across_blocks(self):
        locations = [(i % 23 * 10, i // 23 * 10, i % 23 * 10 + 9, i // 23 * 10 + 9) for i in range(257)]
        boxes = _boxes(projectile=locations, landing_shadows=[locations[0]])
        self.assertEqual(world_load(boxes)["O"], 2)

    def test_requires_explicit_complete_lanes_and_half_open_boxes(self):
        incomplete = _boxes()
        del incomplete["landing_shadows"]
        for boxes in (incomplete, _boxes(water=[]), _boxes(creeps=None), _boxes(creeps=[None])):
            with self.subTest(boxes=boxes), self.assertRaises(ValueError):
                world_load(boxes)
        for invalid in (
            (0, 0, 0, 1), (-1, 0, 1, 1), (1, 1, 3, 481), (0, 0, 855, 1),
            (False, 0, 1, 1), (0, 0, 1.0, 1), [0, 0, 1, 1],
        ):
            with self.subTest(box=invalid), self.assertRaises(ValueError):
                world_load(_boxes(projectile=[invalid]))


class _CoverageAuditTests(unittest.TestCase):
    """Verify accepted parents, selected children, dedicated/source isolation and quotas."""

    def test_only_actual_certified_view_selections_count(self):
        screen, world = "TG-1-SCREEN", "TG-B-WORLD"
        room_a, room_b = "TG-6A-ROOM", "TG-6B-DOORS-ENTR"
        hud = "TG-2C-POCKET"
        default_boxes = _boxes(player=[(0, 0, 2, 2)])
        frames = {
            "triple": CoverageFrame("controlled", "validation", True, world_boxes=default_boxes,
                                    room_purpose="doors", scene_group="g1"),
            "d-only": CoverageFrame("controlled", "train", True),
            "bad-room": CoverageFrame("controlled", "train", True, world_boxes=default_boxes,
                                      room_purpose="scrolling_complex", scene_group="g1"),
            "uncert-world": CoverageFrame("controlled", "test", True, world_boxes=default_boxes),
            "bad-screen": CoverageFrame("controlled", "train", True),
            "not-playable": CoverageFrame("controlled", "train", False),
            "human": CoverageFrame("human", "test", True, world_boxes=default_boxes, scene_group="human-1"),
            "directed": CoverageFrame("controlled", "test", True, dedicated=True, world_boxes=default_boxes),
            "certified-unselected": CoverageFrame("controlled", "test", True, world_boxes=default_boxes),
        }
        selection = [
            ("triple", "B", "frame", "world"),
            ("triple", "E", "frame", "room"),
            ("triple", "A", "480p-v1/pocket/pocket_slot_0", "hud_pocket_slot"),
            ("triple", "A", "480p-v1/pocket/pocket_slot_1", "hud_pocket_slot"),
            ("triple", "D", "target-1", "prop"),
            ("d-only", "D", "target-2", "enemy"),
            ("bad-room", "B", "frame", "world"),
            ("bad-room", "E", "frame", "room"),
            ("uncert-world", "B", "frame", "world"),
            ("uncert-world", "D", "target-1", "projectile"),
            ("bad-screen", "D", "target-1", "projectile"),
            ("not-playable", "D", "target-1", "projectile"),
            ("human", "B", "frame", "world"),
            ("directed", "B", "frame", "world"),
        ]
        passed_tasks = {
            "triple": (screen, world, room_a, room_b, ROOM_GEOMETRY_TASK, hud),
            "d-only": (screen, world),
            "bad-room": (screen, world, room_a, ROOM_GEOMETRY_TASK),
            "uncert-world": (screen,),
            "bad-screen": (world,),
            "not-playable": (screen, world),
            "human": (screen, world, room_a, room_b, ROOM_GEOMETRY_TASK),
            "directed": (screen, world, room_a, room_b, ROOM_GEOMETRY_TASK),
            "certified-unselected": (screen, world, room_a, room_b, ROOM_GEOMETRY_TASK),
        }
        report = audit_controlled_coverage(
            frames, selection,
            passed_frame_tasks={(uid, task) for uid, tasks in passed_tasks.items() for task in tasks},
            passed_local_views={selection[i] for i in (2, 4, 5, 9, 10, 11)},
            proved_conditions={
                ("bad-room", "no_attack_effects"), ("triple", "door_transition"),
                ("human", "door_transition"), ("certified-unselected", "door_transition"),
                ("directed", "door_transition"), ("bad-room", "door_transition"),
                ("uncert-world", "no_attack_effects"),
            },
        )
        self.assertEqual(report["view_counts"]["controlled"], {"B": 2, "E": 1, "A": 1, "D": 2})
        self.assertEqual(report["view_counts"]["human"], {"B": 1, "E": 0, "A": 0, "D": 0})
        self.assertEqual(report["room_purposes"]["doors"], 1)
        self.assertEqual(report["room_purposes"]["scrolling_complex"], 0)
        self.assertEqual(report["local_heads"], {"icons": 1, "units": 1, "objects": 1, "effects": 0})
        self.assertEqual(report["reused_frames"], 1)
        self.assertEqual(report["world_bins"]["controlled"]["train"], [1, 0, 0, 0, 0, 0, 0])
        self.assertEqual(report["world_bins"]["controlled"]["validation"], [1, 0, 0, 0, 0, 0, 0])
        self.assertEqual(sum(report["world_bins"]["controlled"]["test"]), 0)
        self.assertEqual(report["world_bins"]["human"]["test"], [1, 0, 0, 0, 0, 0, 0])
        self.assertEqual(report["world_positive_frames"]["player"], {"train": 1, "validation": 1, "test": 0})
        self.assertEqual(report["world_lane_instances"]["controlled"]["player"], 2)
        self.assertEqual(report["world_independent_scenes"]["controlled"]["player"], 1)
        self.assertEqual(report["world_special_counts"],
                         {"high_N": 0, "door_transition": 1, "no_attack_effects": 1})
        self.assertEqual(report["dedicated_selections"], 1)
        self.assertEqual([item["key"] for item in report["rejected_selections"]], [
            selection[3], selection[7], selection[8], selection[9], selection[10], selection[11],
        ])
        self.assertFalse(report["quotas_met"])
        self.assertEqual(report["gaps"]["B.bin0.validation"], {"actual": 1, "minimum": 160})
        self.assertEqual(report["gaps"]["B.positive.player.test"], {"actual": 0, "minimum": 500})
        self.assertEqual(report["gaps"]["reuse.total"], {"actual": 1, "minimum": 20_000})
        self.assertNotIn("reuse.E_fraction", report["gaps"])

    def test_door_transition_has_no_quota_and_the_legacy_condition_is_ignored(self):
        frames = {"f": CoverageFrame("controlled", "train", True, world_boxes=_boxes())}
        selection = [("f", "B", "frame", "world")]
        passed = {("f", task) for task in
                  ("TG-1-SCREEN", "TG-B-WORLD", "TG-6A-ROOM", "TG-6B-DOORS-ENTR", ROOM_GEOMETRY_TASK)}
        reports = [audit_controlled_coverage(
            frames, selection, passed_frame_tasks=passed, passed_local_views=set(),
            proved_conditions={("f", condition)},
        ) for condition in ("dynamic_intermediate", "door_transition")]
        legacy, transition = reports
        self.assertEqual(legacy["world_special_counts"]["door_transition"], 0)
        self.assertEqual(transition["world_special_counts"]["door_transition"], 1)
        self.assertEqual(legacy["gaps"], transition["gaps"])
        for condition in ("dynamic_intermediate", "door_transition"):
            self.assertNotIn(f"B.{condition}", transition["gaps"])

    def test_duplicate_and_non_training_hud_references_are_not_counted(self):
        frame = CoverageFrame("controlled", "train", True, world_boxes=_boxes())
        b = ("f", "B", "frame", "world")
        hud = ("f", "A", "480p-v1/boss_health_bar", "hud_boss_health_bar")
        with self.assertRaisesRegex(ValueError, "duplicate selection"):
            audit_controlled_coverage({"f": frame}, [b, b], passed_frame_tasks=set(), passed_local_views=set())
        with self.assertRaisesRegex(ValueError, "view key"):
            audit_controlled_coverage({"f": frame}, [hud], passed_frame_tasks=set(), passed_local_views={hud})

    def test_full_room_quota_requires_geometry_and_world_even_if_b_was_not_selected(self):
        frame = CoverageFrame("controlled", "train", True, room_purpose="doors")
        key = ("f", "E", "frame", "room")
        for omitted in ("TG-B-WORLD", ROOM_GEOMETRY_TASK):
            tasks = {"TG-1-SCREEN", "TG-B-WORLD", "TG-6A-ROOM", "TG-6B-DOORS-ENTR", ROOM_GEOMETRY_TASK}
            passed = {("f", task) for task in tasks - {omitted}}
            report = audit_controlled_coverage({"f": frame}, [key], passed_frame_tasks=passed,
                                               passed_local_views=set())
            with self.subTest(omitted=omitted):
                self.assertEqual(report["room_splits"]["train"], 0)
                self.assertEqual(report["rejected_selections"], [{"key": key, "missing": [omitted]}])

    @staticmethod
    def _geometry_only_inputs():
        screen, world = "TG-1-SCREEN", "TG-B-WORLD"
        doors, hud = "TG-6B-DOORS-ENTR", "TG-2C-POCKET"
        boxes = _boxes(player=[(0, 0, 2, 2)])
        frames = {
            "reused": CoverageFrame("controlled", "validation", True,
                                    world_boxes=boxes, room_purpose="doors"),
            "other": CoverageFrame("controlled", "train", True, room_purpose="doors"),
            "human": CoverageFrame("human", "test", True),
        }
        selection = [
            ("reused", "B", "frame", "world"),
            ("reused", "E", ROOM_GEOMETRY_SUBJECT, "room"),
            ("reused", "A", "480p-v1/pocket/pocket_slot_0", "hud_pocket_slot"),
            ("reused", "A", "480p-v1/pocket/pocket_slot_1", "hud_pocket_slot"),
            ("reused", "D", "target-1", "prop"),
            ("other", "E", ROOM_GEOMETRY_SUBJECT, "room"),
            ("human", "E", ROOM_GEOMETRY_SUBJECT, "room"),
        ]
        passed_tasks = {
            "reused": (screen, world, ROOM_GEOMETRY_TASK, doors, hud),
            "other": (screen, world, ROOM_GEOMETRY_TASK, doors),
            "human": (screen, world, ROOM_GEOMETRY_TASK, doors),
        }
        return frames, selection, {
            (uid, task) for uid, tasks in passed_tasks.items() for task in tasks
        }

    def test_unapproved_geometry_only_e_gets_no_credit(self):
        frames, selection, passed = self._geometry_only_inputs()
        report = audit_controlled_coverage(
            frames, selection,
            passed_frame_tasks=passed,
            passed_local_views={selection[2], selection[3], selection[4]},
            proved_conditions={("reused", "door_transition")},
        )
        self.assertEqual(report["room_geometry_only"], {
            "controlled": {"train": 0, "validation": 0, "test": 0},
            "human": {"train": 0, "validation": 0, "test": 0},
        })
        self.assertEqual(report["view_counts"]["controlled"], {"B": 1, "E": 0, "A": 2, "D": 1})
        self.assertEqual(report["view_counts"]["human"], {"B": 0, "E": 0, "A": 0, "D": 0})
        self.assertEqual(report["room_splits"], {"train": 0, "validation": 0, "test": 0})
        self.assertEqual(report["room_full_splits"], {"train": 0, "validation": 0, "test": 0})
        self.assertEqual(report["room_purposes"], dict.fromkeys(ROOM_PURPOSE_QUOTAS, 0))
        self.assertEqual(report["reused_frames"], 0)
        self.assertEqual(report["reused_geometry_only_frames"], 0)
        self.assertEqual(report["reused_full_room_frames"], 0)
        self.assertEqual(report["world_special_counts"]["door_transition"], 0)
        self.assertEqual(
            [item["key"] for item in report["rejected_selections"]],
            [selection[1], selection[5], selection[6]],
        )
        for item in report["rejected_selections"]:
            self.assertEqual(item["missing"], ["unapproved_geometry_only"])
        for split, minimum in zip(("train", "validation", "test"), ROOM_SPLIT_QUOTAS):
            self.assertEqual(report["gaps"][f"E.{split}"], {"actual": 0, "minimum": minimum})
        self.assertEqual(report["gaps"]["reuse.total"], {"actual": 0, "minimum": 20_000})
        self.assertNotIn("reuse.E_fraction", report["gaps"])

    def test_approved_geometry_only_e_counts_structure_purpose_and_reuse(self):
        frames, selection, passed = self._geometry_only_inputs()
        report = audit_controlled_coverage(
            frames, selection,
            passed_frame_tasks=passed,
            passed_local_views={selection[2], selection[3], selection[4]},
            proved_conditions={("reused", "door_transition")},
            approved_geometry_only={"reused", "other", "human"},
        )
        self.assertEqual(report["room_geometry_only"], {
            "controlled": {"train": 1, "validation": 1, "test": 0},
            "human": {"train": 0, "validation": 0, "test": 1},
        })
        self.assertEqual(report["view_counts"]["controlled"], {"B": 1, "E": 0, "A": 2, "D": 1})
        self.assertEqual(report["view_counts"]["human"], {"B": 0, "E": 0, "A": 0, "D": 0})
        self.assertEqual(report["room_splits"], {"train": 1, "validation": 1, "test": 0})
        self.assertEqual(report["room_full_splits"], {"train": 0, "validation": 0, "test": 0})
        purposes = dict.fromkeys(ROOM_PURPOSE_QUOTAS, 0)
        purposes["doors"] = 2
        self.assertEqual(report["room_purposes"], purposes)
        self.assertEqual(report["reused_frames"], 1)
        self.assertEqual(report["reused_geometry_only_frames"], 1)
        self.assertEqual(report["reused_full_room_frames"], 0)
        self.assertEqual(report["world_special_counts"]["door_transition"], 0)
        self.assertEqual(report["rejected_selections"], [])
        for split, minimum in zip(("train", "validation", "test"), ROOM_SPLIT_QUOTAS):
            self.assertEqual(
                report["gaps"][f"E.{split}"],
                {"actual": report["room_splits"][split], "minimum": minimum},
            )
        self.assertEqual(report["gaps"]["E.purpose.doors"], {"actual": 2, "minimum": 4_000})
        self.assertEqual(report["gaps"]["reuse.total"], {"actual": 1, "minimum": 20_000})
        self.assertEqual(report["gaps"]["reuse.E_fraction"], {"actual": 1, "minimum": 2})

    def test_full_and_approved_geometry_only_e_aggregate_with_independent_views(self):
        screen, world = "TG-1-SCREEN", "TG-B-WORLD"
        room_a, doors = "TG-6A-ROOM", "TG-6B-DOORS-ENTR"
        hud = "TG-2C-POCKET"
        boxes = _boxes(player=[(0, 0, 2, 2)])
        frames = {
            "full": CoverageFrame("controlled", "train", True, world_boxes=boxes,
                                  room_purpose="doors"),
            "aux": CoverageFrame("controlled", "validation", True, world_boxes=boxes,
                                 room_purpose="doors"),
            "aux-only": CoverageFrame("controlled", "test", True,
                                      room_purpose="representative"),
            "human-full": CoverageFrame("human", "test", True, room_purpose="doors"),
            "human-aux": CoverageFrame("human", "test", True),
        }
        full_a = ("full", "A", "480p-v1/pocket/pocket_slot_0", "hud_pocket_slot")
        aux_d = ("aux", "D", "target-1", "prop")
        selection = [
            ("full", "B", "frame", "world"),
            ("full", "E", "frame", "room"),
            full_a,
            ("aux", "B", "frame", "world"),
            ("aux", "E", ROOM_GEOMETRY_SUBJECT, "room"),
            aux_d,
            ("aux-only", "E", ROOM_GEOMETRY_SUBJECT, "room"),
            ("human-full", "E", "frame", "room"),
            ("human-aux", "E", ROOM_GEOMETRY_SUBJECT, "room"),
        ]
        passed_tasks = {
            "full": (screen, world, room_a, doors, ROOM_GEOMETRY_TASK, hud),
            "aux": (screen, world, ROOM_GEOMETRY_TASK, doors),
            "aux-only": (screen, world, ROOM_GEOMETRY_TASK, doors),
            "human-full": (screen, world, room_a, doors, ROOM_GEOMETRY_TASK),
            "human-aux": (screen, world, ROOM_GEOMETRY_TASK, doors),
        }
        report = audit_controlled_coverage(
            frames, selection,
            passed_frame_tasks={(uid, task) for uid, tasks in passed_tasks.items() for task in tasks},
            passed_local_views={full_a, aux_d},
            approved_geometry_only={"aux", "aux-only", "human-aux"},
        )
        self.assertEqual(report["view_counts"]["controlled"], {"B": 2, "E": 1, "A": 1, "D": 1})
        self.assertEqual(report["view_counts"]["human"], {"B": 0, "E": 1, "A": 0, "D": 0})
        self.assertEqual(report["room_geometry_only"], {
            "controlled": {"train": 0, "validation": 1, "test": 1},
            "human": {"train": 0, "validation": 0, "test": 1},
        })
        self.assertEqual(report["room_splits"], {"train": 1, "validation": 1, "test": 1})
        self.assertEqual(report["room_full_splits"], {"train": 1, "validation": 0, "test": 0})
        purposes = dict.fromkeys(ROOM_PURPOSE_QUOTAS, 0)
        purposes["doors"] = 2
        purposes["representative"] = 1
        self.assertEqual(report["room_purposes"], purposes)
        self.assertEqual(report["reused_frames"], 2)
        self.assertEqual(report["reused_full_room_frames"], 1)
        self.assertEqual(report["reused_geometry_only_frames"], 1)
        self.assertEqual(report["rejected_selections"], [])
        self.assertEqual(report["gaps"]["E.train"]["actual"], 1)
        self.assertEqual(report["gaps"]["E.validation"]["actual"], 1)
        self.assertEqual(report["gaps"]["E.test"]["actual"], 1)
        self.assertEqual(report["gaps"]["E.purpose.doors"], {"actual": 2, "minimum": 4_000})
        self.assertEqual(
            report["gaps"]["E.purpose.representative"], {"actual": 1, "minimum": 12_000})
        self.assertEqual(report["gaps"]["reuse.total"], {"actual": 2, "minimum": 20_000})
        self.assertEqual(report["gaps"]["reuse.E_fraction"], {"actual": 2, "minimum": 3})

    def test_qualifying_controlled_e_requires_room_purpose(self):
        screen, world = "TG-1-SCREEN", "TG-B-WORLD"
        doors, room_a = "TG-6B-DOORS-ENTR", "TG-6A-ROOM"
        aux_key = ("aux", "E", ROOM_GEOMETRY_SUBJECT, "room")
        full_key = ("full", "E", "frame", "room")
        aux_tasks = {("aux", task) for task in (screen, world, doors, ROOM_GEOMETRY_TASK)}
        full_tasks = {("full", task) for task in (screen, world, room_a, doors, ROOM_GEOMETRY_TASK)}
        for key, frame, tasks, approved in (
            (aux_key, "aux", aux_tasks, {"aux"}),
            (full_key, "full", full_tasks, None),
        ):
            kwargs = {"approved_geometry_only": approved} if approved else {}
            with self.assertRaisesRegex(ValueError, "no primary purpose"):
                audit_controlled_coverage(
                    {frame: CoverageFrame("controlled", "train", True)}, [key],
                    passed_frame_tasks=tasks, passed_local_views=set(), **kwargs,
                )
        report = audit_controlled_coverage(
            {"aux": CoverageFrame("controlled", "train", True)}, [aux_key],
            passed_frame_tasks={("aux", task) for task in (world, doors, ROOM_GEOMETRY_TASK)},
            passed_local_views=set(), approved_geometry_only={"aux"},
        )
        self.assertEqual(report["rejected_selections"],
                         [{"key": aux_key, "missing": [screen]}])
        report = audit_controlled_coverage(
            {"human": CoverageFrame("human", "test", True)},
            [("human", "E", ROOM_GEOMETRY_SUBJECT, "room")],
            passed_frame_tasks={("human", task) for task in
                                (screen, world, doors, ROOM_GEOMETRY_TASK)},
            passed_local_views=set(), approved_geometry_only={"human"},
        )
        self.assertEqual(report["room_geometry_only"]["human"]["test"], 1)
        self.assertEqual(report["room_splits"], {"train": 0, "validation": 0, "test": 0})

    def test_geometry_only_e_rejects_missing_dependencies_and_conflicts(self):
        screen = "TG-1-SCREEN"
        room_a, doors = "TG-6A-ROOM", "TG-6B-DOORS-ENTR"
        frames = {
            "no-screen": CoverageFrame("controlled", "train", True),
            "no-geometry": CoverageFrame("controlled", "train", True),
            "no-doors": CoverageFrame("controlled", "train", True),
            "no-world": CoverageFrame("controlled", "train", True),
            "purpose": CoverageFrame("controlled", "train", True, room_purpose="doors"),
            "not-playable": CoverageFrame("controlled", "train", False),
            "full-checked": CoverageFrame("controlled", "train", True),
            "dual": CoverageFrame("controlled", "train", True, room_purpose="doors"),
            "dedicated": CoverageFrame("controlled", "test", True, dedicated=True),
        }
        geometry = ("E", ROOM_GEOMETRY_SUBJECT, "room")
        full = ("E", "frame", "room")
        selection = [
            ("no-screen", *geometry),
            ("no-geometry", *geometry),
            ("no-doors", *geometry),
            ("not-playable", *geometry),
            ("full-checked", *geometry),
            ("dual", *geometry),
            ("dual", *full),
            ("dedicated", *geometry),
            ("no-world", *geometry),
            ("purpose", *geometry),
        ]
        passed_tasks = {
            "no-screen": (ROOM_GEOMETRY_TASK, doors),
            "no-geometry": (screen, doors),
            "no-doors": (screen, ROOM_GEOMETRY_TASK),
            "not-playable": (screen, ROOM_GEOMETRY_TASK, doors),
            "full-checked": (screen, ROOM_GEOMETRY_TASK, doors, room_a),
            "dual": (screen, ROOM_GEOMETRY_TASK, doors, room_a),
            "dedicated": (screen, ROOM_GEOMETRY_TASK, doors),
            "no-world": (screen, ROOM_GEOMETRY_TASK, doors),
            "purpose": (screen, ROOM_GEOMETRY_TASK, doors),
        }
        report = audit_controlled_coverage(
            frames, iter(selection),
            passed_frame_tasks={(uid, task) for uid, tasks in passed_tasks.items() for task in tasks}
            | {(uid, "TG-B-WORLD") for uid in frames if uid != "no-world"},
            passed_local_views=set(),
            approved_geometry_only=set(frames) - {"dedicated"},
        )
        self.assertEqual(report["room_geometry_only"], {
            "controlled": {"train": 1, "validation": 0, "test": 0},
            "human": {"train": 0, "validation": 0, "test": 0},
        })
        rejected = {item["key"]: item["missing"] for item in report["rejected_selections"]}
        self.assertEqual(set(rejected), {selection[i] for i in (0, 1, 2, 3, 4, 5, 8)})
        self.assertEqual(rejected[selection[0]], [screen])
        self.assertEqual(rejected[selection[1]], [ROOM_GEOMETRY_TASK])
        self.assertEqual(rejected[selection[2]], [doors])
        self.assertEqual(rejected[selection[3]], ["playable"])
        self.assertIn("conflict:full_room_checked", rejected[selection[4]])
        self.assertIn("conflict:multiple_E", rejected[selection[5]])
        self.assertNotIn("conflict:room_purpose", rejected[selection[5]])
        self.assertEqual(rejected[selection[8]], ["TG-B-WORLD"])
        self.assertEqual(report["view_counts"]["controlled"], {"B": 0, "E": 1, "A": 0, "D": 0})
        self.assertEqual(report["view_counts"]["human"], {"B": 0, "E": 0, "A": 0, "D": 0})
        self.assertEqual(report["room_splits"], {"train": 2, "validation": 0, "test": 0})
        self.assertEqual(report["room_full_splits"], {"train": 1, "validation": 0, "test": 0})
        self.assertEqual(report["room_purposes"]["doors"], 2)
        self.assertEqual(report["dedicated_selections"], 1)

    def test_stream_checks_before_advancing_and_conflicts_are_order_independent(self):
        frame = CoverageFrame("controlled", "train", True, room_purpose="doors")
        full = ("f", "E", "frame", "room")
        aux = ("f", "E", ROOM_GEOMETRY_SUBJECT, "room")
        passed = {("f", task) for task in ("TG-1-SCREEN", "TG-B-WORLD", "TG-6A-ROOM",
                                           ROOM_GEOMETRY_TASK, "TG-6B-DOORS-ENTR")}
        for keys in ((full, aux), (aux, full)):
            report = audit_controlled_coverage(
                {"f": frame}, iter(keys), passed_frame_tasks=passed, passed_local_views=set(),
                approved_geometry_only={"f"})
            rejected, = report["rejected_selections"]
            self.assertEqual(rejected["key"], aux)
            self.assertIn("conflict:multiple_E", rejected["missing"])
            self.assertIn("conflict:full_room_checked", rejected["missing"])
            self.assertNotIn("conflict:room_purpose", rejected["missing"])
            self.assertEqual(report["view_counts"]["controlled"]["E"], 1)
            self.assertEqual(report["room_geometry_only"]["controlled"]["train"], 0)
            self.assertEqual(report["room_splits"]["train"], 1)
            self.assertEqual(report["room_full_splits"]["train"], 1)

        def broken():
            yield ("missing", "E", "frame", "room")
            self.fail("invalid selection was not checked before reading the next one")

        with self.assertRaisesRegex(ValueError, "no known frame"):
            audit_controlled_coverage({}, broken(), passed_frame_tasks=set(), passed_local_views=set())

    def test_streaming_retains_yield_time_checks_until_eof(self):
        screen, world = "TG-1-SCREEN", "TG-B-WORLD"
        doors, hud = "TG-6B-DOORS-ENTR", "TG-2C-POCKET"
        b_key = ("f", "B", "frame", "world")
        aux_key = ("f", "E", ROOM_GEOMETRY_SUBJECT, "room")
        a_key = ("f", "A", "480p-v1/pocket/pocket_slot_0", "hud_pocket_slot")
        d_key = ("f", "D", "target-1", "prop")
        for order in ((b_key, aux_key, a_key, d_key), (aux_key, d_key, b_key, a_key)):
            with self.subTest(order=order):
                frame = CoverageFrame("controlled", "validation", True,
                                      world_boxes=_boxes(player=[(0, 0, 2, 2)]),
                                      room_purpose="doors")
                passed_tasks = {("f", task) for task in
                                (screen, world, doors, hud, ROOM_GEOMETRY_TASK)}
                passed_local = {a_key, d_key}
                approved = {"f"}

                def stream(keys=order, tasks=passed_tasks, local=passed_local, approval=approved):
                    yield from keys
                    tasks.clear()
                    local.clear()
                    approval.clear()

                report = audit_controlled_coverage(
                    {"f": frame}, stream(),
                    passed_frame_tasks=passed_tasks,
                    passed_local_views=passed_local,
                    approved_geometry_only=approved,
                )
                self.assertEqual(report["rejected_selections"], [])
                self.assertEqual(
                    report["room_geometry_only"]["controlled"]["validation"], 1)
                self.assertEqual(
                    report["room_splits"], {"train": 0, "validation": 1, "test": 0})
                self.assertEqual(report["room_purposes"]["doors"], 1)
                self.assertEqual(report["reused_frames"], 1)
                self.assertEqual(report["reused_geometry_only_frames"], 1)
                self.assertEqual(
                    report["view_counts"]["controlled"], {"B": 1, "E": 0, "A": 1, "D": 1})
                self.assertNotIn("reuse.E_fraction", report["gaps"])

    def test_b_bin_quota_gaps_distinguish_under_and_over_exact_quota(self):
        screen, world = "TG-1-SCREEN", "TG-B-WORLD"

        def audit_count(count):
            frames = {
                f"f{i}": CoverageFrame("controlled", "validation", True,
                                       world_boxes=_boxes())
                for i in range(count)
            }
            keys = [(uid, "B", "frame", "world") for uid in frames]
            passed = {(uid, task) for uid in frames for task in (screen, world)}
            return audit_controlled_coverage(
                frames, keys, passed_frame_tasks=passed, passed_local_views=set())

        self.assertEqual(
            audit_count(159)["gaps"]["B.bin0.validation"],
            {"actual": 159, "minimum": 160},
        )
        exact = audit_count(160)
        self.assertEqual(exact["world_bins"]["controlled"]["validation"][0], 160)
        self.assertNotIn("B.bin0.validation", exact["gaps"])
        self.assertEqual(
            audit_count(161)["gaps"]["B.bin0.validation"],
            {"actual": 161, "maximum": 160},
        )
