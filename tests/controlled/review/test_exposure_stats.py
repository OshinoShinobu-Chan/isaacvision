"""Regression tests for bounded exposure diagnostics; no game files needed."""

from __future__ import annotations

import json
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from isaacvision.controlled.review import exposure_stats
from isaacvision.controlled.review.exposure_stats import ExposureStats
from isaacvision.controlled.review.realization import inspect_realization

_UID1 = "c:plan:frame-1:step"
_UID2 = "c:plan:frame-2:step"


def _scene(seed=100, commands=()):
    return {"seed": seed, "stage": None, "room": None, "expected": None,
            "tick": 0, "commands": list(commands)}


def _spawned(seed, triple=(5, 100, 1)):
    return {"type": triple[0], "variant": triple[1], "subtype": triple[2],
            "init_seed": seed, "animation": ""}


def _entity(source, seed, triple=(5, 100, 1), animation="Idle"):
    return {"source": source, "type": triple[0], "variant": triple[1],
            "subtype": triple[2], "init_seed": seed, "animation": animation,
            "animation_frame": 0}


def _icon(primitive="d1-t0-n2", *, matches=("item-33",), sha=1, uid=_UID1,
          tested=721):
    return {
        "primitive": primitive,
        "draws": [1],
        "tested": tested,
        "contribution": {"changed_rgb": 5},
        "location": "active_items_top_left",
        "matches": list(matches),
        "crop": {
            "frame_uid": uid,
            "route": "hud_active_item_slot",
            "subject": "480p-v1/active_items_top_left/active_primary",
            "view": "A",
            "selectors": {"display_slot": "primary"},
        },
        "input_sha256": f"{sha:064x}",
    }


def _diag(scene, spawned, entities, draw_groups, groups):
    spawn = inspect_realization(
        scene,
        {"seed": scene["seed"], "tick": scene.get("tick", 0),
         "spawned": spawned, "entities": entities},
        draw_groups, groups,
    )
    return {"groups": groups, "spawn": spawn, "floor": {"status": "unresolved"}}


def _combined():
    scene = _scene(100, ["spawn 5.100.1 205 230"])
    groups = {"g": {"changed_rgb": 5, "icon_tests": [_icon()]}}
    diag = _diag(
        scene, [_spawned(103)], [_entity(1, 103)],
        [{"id": "g", "source": 1}], groups,
    )
    return scene, diag


class _ExposureStatsTests(TestCase):
    def test_initial_summary_and_copy_are_detached(self):
        stats = ExposureStats()
        summary = stats.summary()
        self.assertEqual(summary["format"], "iv-exposure-stats/1")
        self.assertIs(summary["diagnostic_only"], True)
        self.assertIs(summary["training_eligible"], False)
        self.assertEqual(summary["frames"], 0)
        self.assertEqual(summary["spawn"]["requests"], 0)
        self.assertEqual(summary["spawn"]["frames"], 0)
        self.assertEqual(summary["spawn"]["statuses"], {
            status: 0 for status in exposure_stats.REALIZATION_STATUSES
        })
        self.assertEqual(summary["spawn"]["by_triple"], [])
        self.assertEqual(summary["icons"], {
            "tests": 0, "frames": 0, "unique_matches": 0,
            "ambiguous_matches": 0, "distinct_inputs": 0,
            "by_candidate": {},
        })
        summary["spawn"]["by_triple"].append({"triple": [1, 2, 3]})
        summary["icons"]["by_candidate"]["item-33"] = {"tests": 9}
        fresh = stats.summary()
        self.assertEqual(fresh["spawn"]["by_triple"], [])
        self.assertEqual(fresh["icons"]["by_candidate"], {})

    def test_spawn_triples_separate_commands_frames_stages_and_reasons(self):
        stats = ExposureStats()
        scene1 = _scene(100, [
            "spawn 9.0.0 230 200 5 2",
            "spawn 9.0.0 410 205 -5 2",
            "spawn 5.100.1 205 230",
        ])
        groups1 = {
            "g1": {"changed_rgb": 5},
            "g1b": {"changed_rgb": 0},
            "g2": {"changed_rgb": 0},
            "g3": {"changed_rgb": 7},
        }
        diag1 = _diag(
            scene1,
            [_spawned(103, (9, 0, 0)), _spawned(104, (9, 0, 0)),
             _spawned(105, (5, 100, 1))],
            [_entity(1, 103, (9, 0, 0), "RegularTear6"),
             _entity(2, 104, (9, 0, 0), "RegularTear6"),
             _entity(3, 105, (5, 100, 1), "")],
            [{"id": "g1", "source": 1}, {"id": "g1b", "source": 1},
             {"id": "g2", "source": 2}, {"id": "g3", "source": 3}],
            groups1,
        )
        self.assertEqual(
            [r["status"] for r in diag1["spawn"]["requests"]],
            ["contributing_candidate", "zero_contribution", "animation_missing"],
        )
        stats.add(scene1, diag1)

        scene2 = _scene(200, [
            "spawn 5.100.1 205 230",
            "spawn 5.350.1 230 340",
            "spawn 2.0.0 100 100",
            "spawn 4.0.0 100 100",
        ])
        diag2 = _diag(
            scene2,
            [_spawned(203, (5, 100, 1)), _spawned(204, (5, 350, 1)),
             _spawned(205, (2, 0, 0)), _spawned(206, (7, 0, 0))],
            [_entity(1, 203, (5, 100, 1)),
             _entity(2, 205, (2, 0, 0)), _entity(3, 205, (2, 0, 0))],
            [{"id": "untagged", "source": None}],
            {"untagged": {"changed_rgb": 9}},
        )
        self.assertEqual(
            [r["status"] for r in diag2["spawn"]["requests"]],
            ["untagged_primitive", "entity_changed_or_missing",
             "same_seed_ambiguity", "spawn_readback_conflict"],
        )
        stats.add(scene2, diag2)

        summary = stats.summary()
        self.assertEqual(summary["frames"], 2)
        self.assertEqual(summary["spawn"]["frames"], 2)
        self.assertEqual(summary["spawn"]["requests"], 7)
        expected_totals = {status: 0 for status in exposure_stats.REALIZATION_STATUSES}
        expected_totals.update({
            "contributing_candidate": 1, "zero_contribution": 1,
            "animation_missing": 1, "untagged_primitive": 1,
            "entity_changed_or_missing": 1, "same_seed_ambiguity": 1,
            "spawn_readback_conflict": 1,
        })
        self.assertEqual(summary["spawn"]["statuses"], expected_totals)
        rows = {tuple(row["triple"]): row for row in summary["spawn"]["by_triple"]}
        self.assertEqual(list(rows), sorted(rows))
        self.assertEqual(rows[(9, 0, 0)]["requested"], 2)
        self.assertEqual(rows[(9, 0, 0)]["frames"], 1)
        self.assertEqual(rows[(9, 0, 0)]["statuses"]["contributing_candidate"], 1)
        self.assertEqual(rows[(9, 0, 0)]["statuses"]["zero_contribution"], 1)
        self.assertEqual(rows[(9, 0, 0)]["stages"], {
            "wanted": 2, "spawned": 2, "entity_retained": 2,
            "animation_present": 2, "tagged_group": 2,
            "visible_candidate": 1, "partial_candidate_groups": 1,
        })
        self.assertEqual(rows[(9, 0, 0)]["stage_frames"], {
            "wanted": 1, "spawned": 1, "entity_retained": 1,
            "animation_present": 1, "tagged_group": 1,
            "visible_candidate": 1, "partial_candidate_groups": 1,
        })

        self.assertEqual(rows[(5, 100, 1)]["requested"], 2)
        self.assertEqual(rows[(5, 100, 1)]["frames"], 2)
        self.assertEqual(rows[(5, 100, 1)]["statuses"]["animation_missing"], 1)
        self.assertEqual(rows[(5, 100, 1)]["statuses"]["untagged_primitive"], 1)
        self.assertEqual(rows[(5, 100, 1)]["stages"], {
            "wanted": 2, "spawned": 2, "entity_retained": 2,
            "animation_present": 1, "tagged_group": 0,
            "visible_candidate": 0, "partial_candidate_groups": 0,
        })
        self.assertEqual(rows[(5, 100, 1)]["stage_frames"], {
            "wanted": 2, "spawned": 2, "entity_retained": 2,
            "animation_present": 1, "tagged_group": 0,
            "visible_candidate": 0, "partial_candidate_groups": 0,
        })

        self.assertEqual(rows[(5, 350, 1)]["requested"], 1)
        self.assertEqual(rows[(5, 350, 1)]["frames"], 1)
        self.assertEqual(rows[(5, 350, 1)]["stages"]["entity_retained"], 0)
        self.assertEqual(rows[(2, 0, 0)]["statuses"]["same_seed_ambiguity"], 1)
        self.assertEqual(rows[(2, 0, 0)]["stages"]["entity_retained"], 0)
        self.assertEqual(rows[(4, 0, 0)]["statuses"]["spawn_readback_conflict"], 1)
        self.assertEqual(rows[(4, 0, 0)]["stages"], {
            "wanted": 1, "spawned": 0, "entity_retained": 0,
            "animation_present": 0, "tagged_group": 0,
            "visible_candidate": 0, "partial_candidate_groups": 0,
        })

    def test_icon_matches_keep_unique_ambiguous_frames_and_inputs_separate(self):
        stats = ExposureStats()

        def icon_frame(seed, uid, tests):
            scene = _scene(seed, [])
            diag = _diag(
                scene, [], [], [{"id": "g", "source": None}],
                {"g": {"changed_rgb": 0, "icon_tests": tests}},
            )
            stats.add(scene, diag)

        icon_frame(1, _UID1, [
            _icon("d1-t0-n2", sha=1, uid=_UID1, matches=("item-33",)),
            _icon("d2-t0-n2", sha=1, uid=_UID1, matches=("item-33",)),
            _icon("d3-t0-n2", sha=2, uid=_UID1, matches=("item-33",)),
            _icon("d4-t0-n2", sha=3, uid=_UID1, matches=("item-34", "item-59")),
        ])
        icon_frame(2, _UID2, [
            _icon("d1-t0-n2", sha=4, uid=_UID2, matches=("item-33",)),
            _icon("d2-t0-n2", sha=1, uid=_UID2, matches=("item-33", "item-70")),
        ])

        summary = stats.summary()["icons"]
        self.assertEqual(summary["tests"], 6)
        self.assertEqual(summary["frames"], 2)
        self.assertEqual(summary["unique_matches"], 4)
        self.assertEqual(summary["ambiguous_matches"], 2)
        self.assertEqual(summary["distinct_inputs"], 4)
        self.assertEqual(set(summary["by_candidate"]), {
            "item-33", "item-34", "item-59", "item-70",
        })
        self.assertEqual(summary["by_candidate"]["item-33"], {
            "tests": 5,
            "unique_matches": 4,
            "ambiguous_matches": 1,
            "frames": 2,
            "unique_match_frames": 2,
            "ambiguous_match_frames": 1,
            "distinct_inputs": 3,
        })
        self.assertEqual(summary["by_candidate"]["item-34"], {
            "tests": 1, "unique_matches": 0, "ambiguous_matches": 1,
            "frames": 1, "unique_match_frames": 0,
            "ambiguous_match_frames": 1, "distinct_inputs": 1,
        })
        self.assertEqual(summary["by_candidate"]["item-59"], {
            "tests": 1, "unique_matches": 0, "ambiguous_matches": 1,
            "frames": 1, "unique_match_frames": 0,
            "ambiguous_match_frames": 1, "distinct_inputs": 1,
        })
        self.assertEqual(summary["by_candidate"]["item-70"], {
            "tests": 1, "unique_matches": 0, "ambiguous_matches": 1,
            "frames": 1, "unique_match_frames": 0,
            "ambiguous_match_frames": 1, "distinct_inputs": 1,
        })
        self.assertEqual(summary["by_candidate"]["item-33"]["distinct_inputs"], 3)

    def test_invalid_adds_leave_state_unchanged(self):
        scene, diag = _combined()
        mutations = []

        def mutate(fn):
            pair = deepcopy((scene, diag))
            fn(*pair)
            mutations.append(pair)

        mutate(lambda s, d: s.pop("commands"))
        mutate(lambda s, d: s.update(seed=True))
        mutate(lambda s, d: s.update(commands=["spawn 1.2.3 4 5"]))
        mutate(lambda s, d: (s.update(tick=True), d["spawn"].update(requests=[])))
        mutate(lambda s, d: d.pop("groups"))
        mutate(lambda s, d: d.pop("spawn"))
        mutate(lambda s, d: d.update(groups=[]))
        mutate(lambda s, d: d["spawn"].update(extra=1))
        mutate(lambda s, d: d["spawn"].update(format="iv-spawn-realization/2"))
        mutate(lambda s, d: d["spawn"].update(diagnostic_only=False))
        mutate(lambda s, d: d["spawn"].update(training_eligible=True))
        mutate(lambda s, d: d["spawn"]["counts"].pop("untagged_primitive"))
        mutate(lambda s, d: d["spawn"]["counts"].update(extra=0))
        mutate(lambda s, d: d["spawn"]["counts"].update(contributing_candidate=True))
        mutate(lambda s, d: d["spawn"]["counts"].update(contributing_candidate=0))
        mutate(lambda s, d: d["spawn"]["counts"].update(contributing_candidate=-1))
        mutate(lambda s, d: d["spawn"]["requests"].pop())
        mutate(lambda s, d: d["spawn"].update(requests=tuple(d["spawn"]["requests"])))
        mutate(lambda s, d: d["spawn"]["requests"][0].update(index=True))
        mutate(lambda s, d: d["spawn"]["requests"][0].update(index=1))
        mutate(lambda s, d: d["spawn"]["requests"][0].update(
            triple=[5, 100, True]))
        mutate(lambda s, d: d["spawn"]["requests"][0].update(triple=[5, 350, 1]))
        mutate(lambda s, d: d["spawn"]["requests"][0].update(status="unknown"))
        mutate(lambda s, d: d["spawn"]["requests"][0].update(
            candidate_group_ids=["missing"]))
        mutate(lambda s, d: d["spawn"]["requests"][0].update(
            candidate_group_ids=["g", "g"]))
        mutate(lambda s, d: d["spawn"]["requests"][0].update(
            candidate_group_ids=[], status="contributing_candidate"))
        mutate(lambda s, d: d["spawn"]["requests"][0].update(
            status="untagged_primitive"))
        mutate(lambda s, d: (
            d["groups"]["g"].update(changed_rgb=0),
            d["spawn"]["requests"][0].update(status="contributing_candidate"),
        ))
        mutate(lambda s, d: (
            d["spawn"]["requests"][0].update(status="zero_contribution"),
            d["spawn"]["counts"].update(
                contributing_candidate=0, zero_contribution=1),
        ))
        mutate(lambda s, d: d["groups"]["g"].update(changed_rgb=-1))
        mutate(lambda s, d: d["groups"]["g"].update(changed_rgb=True))
        mutate(lambda s, d: d["groups"]["g"].update(changed_rgb=1.0))
        mutate(lambda s, d: d["groups"]["g"].update(changed_rgb=854 * 480 + 1))
        mutate(lambda s, d: d["groups"].update({"bad id": {"changed_rgb": 1}}))
        mutate(lambda s, d: d["groups"].update({"": {"changed_rgb": 1}}))
        mutate(lambda s, d: d["groups"].update(g=[]))
        mutate(lambda s, d: d["groups"]["g"].pop("changed_rgb"))
        mutate(lambda s, d: d["groups"]["g"].update(icon_tests=None))
        mutate(lambda s, d: d["groups"]["g"].update(icon_tests={}))

        def edit_icon(fn):
            mutate(lambda s, d: fn(s, d["groups"]["g"]["icon_tests"][0]))

        edit_icon(lambda s, t: t.pop("input_sha256"))
        edit_icon(lambda s, t: t.update(input_sha256="A" * 64))
        edit_icon(lambda s, t: t.update(input_sha256="a" * 63))
        edit_icon(lambda s, t: t.update(input_sha256="g" * 64))
        edit_icon(lambda s, t: t.update(input_sha256=1))
        edit_icon(lambda s, t: t.update(extra=1))
        edit_icon(lambda s, t: t.update(primitive=""))
        edit_icon(lambda s, t: t.update(draws=[]))
        edit_icon(lambda s, t: t.update(draws=[True]))
        edit_icon(lambda s, t: t.update(draws=[1, 1]))
        edit_icon(lambda s, t: t.update(tested=True))
        edit_icon(lambda s, t: t.update(tested=0))
        edit_icon(lambda s, t: t.update(tested=1, matches=["item-1", "item-2"]))
        edit_icon(lambda s, t: t.update(contribution=[]))
        edit_icon(lambda s, t: t["contribution"].update(changed_rgb=0))
        edit_icon(lambda s, t: t["contribution"].update(changed_rgb=True))
        edit_icon(lambda s, t: t.update(location=False))
        edit_icon(lambda s, t: t.update(matches=[]))
        edit_icon(lambda s, t: t.update(matches=["item-33", "item-33"]))
        edit_icon(lambda s, t: t.update(matches=[1]))
        edit_icon(lambda s, t: t.update(crop=[]))
        edit_icon(lambda s, t: t["crop"].pop("frame_uid"))
        edit_icon(lambda s, t: t["crop"].update(route=""))
        edit_icon(lambda s, t: t["crop"].update(subject=""))
        edit_icon(lambda s, t: t["crop"].update(view="B"))
        edit_icon(lambda s, t: t["crop"].update(selectors=[]))

        def duplicate_primitive(s, d):
            tests = d["groups"]["g"]["icon_tests"]
            tests.append(deepcopy(tests[0]))

        def mixed_frames(s, d):
            tests = d["groups"]["g"]["icon_tests"]
            second = deepcopy(tests[0])
            second.update(primitive="d2-t0-n2")
            second["crop"]["frame_uid"] = _UID2
            tests.append(second)

        for alter in (duplicate_primitive, mixed_frames):
            mutate(alter)

        stats = ExposureStats()
        stats.add(scene, diag)
        snapshot = stats.summary()
        for number, pair in enumerate(mutations):
            with self.subTest(number=number, pair=str(pair[1].get("spawn"))[:80]), \
                    self.assertRaises(ValueError):
                stats.add(*pair)
            self.assertEqual(stats.summary(), snapshot)

        fresh = ExposureStats()
        fresh.add(scene, diag)
        self.assertEqual(fresh.summary(), snapshot)

    def test_summary_is_json_safe_detached_and_never_claims_eligibility(self):
        stats = ExposureStats()
        stats.add(*_combined())
        summary = stats.summary()
        self.assertIs(summary["diagnostic_only"], True)
        self.assertIs(summary["training_eligible"], False)
        stable = deepcopy(summary)
        summary["spawn"]["by_triple"][0]["requested"] = 99
        summary["spawn"]["statuses"]["contributing_candidate"] = 99
        summary["icons"]["by_candidate"]["item-33"]["unique_matches"] = 99
        summary["icons"]["distinct_inputs"] = 99
        self.assertEqual(stats.summary(), stable)

        encoded = json.dumps(strict := stats.summary(), sort_keys=True)
        self.assertGreater(len(encoded), 0)
        self.assertNotIn('"primitive"', encoded)
        self.assertNotIn("d1-t0-n2", encoded)
        self.assertNotIn('"input_sha256"', encoded)

        def no_bytes(value):
            self.assertNotIsInstance(value, (bytes, bytearray, memoryview))
            if isinstance(value, dict):
                for key, item in value.items():
                    self.assertIsInstance(key, str)
                    self.assertNotIn(key, ("crop", "matches", "pixels", "rgb"))
                    no_bytes(item)
            elif isinstance(value, list):
                for item in value:
                    no_bytes(item)

        no_bytes(strict)
        self.assertEqual(strict["icons"]["by_candidate"]["item-33"]["tests"], 1)
        self.assertEqual(strict["icons"]["by_candidate"]["item-33"]["distinct_inputs"], 1)
        self.assertEqual(strict["spawn"]["by_triple"][0]["triple"], [5, 100, 1])

    def test_limits_reject_without_partial_commit(self):
        scene, diag = _combined()
        limits = (
            "_MAX_FRAMES", "_MAX_TRIPLES", "_MAX_GROUPS", "_MAX_ICON_TESTS",
            "_MAX_FRAME_ICON_TESTS", "_MAX_CANDIDATE_KEYS", "_MAX_INPUTS",
            "_MAX_CANDIDATE_INPUTS",
        )
        for name in limits:
            with self.subTest(name=name):
                stats = ExposureStats()
                before = stats.summary()
                with patch.object(exposure_stats, name, 0), \
                        self.assertRaises(ValueError):
                    stats.add(scene, diag)
                self.assertEqual(stats.summary(), before)

        stats = ExposureStats()
        with patch.object(exposure_stats, "_MAX_TRIPLES", 0), \
                self.assertRaises(ValueError):
            stats.add(scene, diag)
        self.assertEqual(stats.summary(), ExposureStats().summary())
        with patch.object(exposure_stats, "_MAX_TRIPLES", 1):
            stats.add(scene, diag)
        self.assertEqual(stats.summary()["frames"], 1)
        self.assertEqual(stats.summary()["spawn"]["requests"], 1)

    def test_real_looking_icon_crop_shapes_are_accepted_without_retaining_images(self):
        # Existing NAS reports use full HUD/world crop references; the new
        # input_sha256 is supplied as a placeholder digest as required by contract.
        scene = _scene(7, [])
        world_test = _icon(
            "d9-t0-n2", matches=("trinket-1",), sha=0x1234, uid=_UID1,
            tested=191,
        )
        world_test["location"] = "pickup"
        world_test["crop"] = {
            "frame_uid": _UID1,
            "view": "D",
            "subject": "entity-2",
            "route": "pickup",
            "parent_task": "TG-B-WORLD",
            "view_profile": "iv480-area-v1",
            "crop_version": "pedestal-probe-v1",
            "source_px": [230, 340, 262, 372],
            "margin_px": [8, 8, 8, 8],
            "fill_rgb": [0, 0, 0],
            "roi_px": [222, 332, 270, 380],
            "canvas_px": [128, 128],
            "crop_spec": {"source_box": {}, "padding": [0.0] * 4,
                          "mask_ref": None},
            "frame_to_crop": {"scale": [1, 1], "offset": [[0, 1], [0, 1]]},
            "crop_to_frame": {"scale": [1, 1], "offset": [[0, 1], [0, 1]]},
            "source_on_canvas_px": [[0, 1], [0, 1], [0, 1], [0, 1]],
            "selectors": {"head": "icons"},
        }
        diag = _diag(
            scene, [], [], [{"id": "g", "source": None}],
            {"g": {"changed_rgb": 0, "icon_tests": [world_test]}},
        )
        stats = ExposureStats()
        stats.add(scene, diag)
        summary = stats.summary()
        self.assertEqual(summary["icons"]["tests"], 1)
        self.assertEqual(summary["icons"]["by_candidate"]["trinket-1"]["unique_matches"], 1)
        self.assertNotIn("crop", json.dumps(summary))
