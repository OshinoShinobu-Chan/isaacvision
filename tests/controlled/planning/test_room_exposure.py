"""Static room-catalog exposure accounting, without game or coverage claims."""

from __future__ import annotations

import unittest
from copy import deepcopy
from hashlib import sha256

from isaacvision.controlled.planning.room_binding import mapped_variant
from isaacvision.controlled.planning.room_exposure import (
    loaded_room_roles,
    normal_group_index,
    normal_group_progress,
    room_exposure,
)

_VIEWS = (0, 1, 1, 1, 2, 2, 2, 2, 4, 3, 3, 3, 3)
_MAPPED_ROW = {
    "file": "26.the void.stb", "index": 0, "type": 1, "variant": 133, "subtype": 15,
    "shape": 6, "split": "train", "selected": True,
    "enabled_doors": [[-1, 3], [6, -1], [6, 7]], "multi_candidate": False,
    "positions": 2, "load_gap": "missing_matching_stage_path",
    "reason": "group_within_cap",
    "layout_sha256": sha256(b"mapped-layout").hexdigest(),
    "record_sha256": sha256(b"mapped-record").hexdigest(),
    "config_sha256": sha256(b"mapped-config").hexdigest(),
    "spawn_points": [{"x": 9, "y": -1, "candidates": [
        {"type": 206, "variant": 0, "subtype": 0, "weight": 0.5},
        {"type": 1000, "variant": 0, "subtype": 0, "weight": 0.5},
    ]}],
}


def _row(file="a.stb", index=0, *, type=1, variant=0, subtype=0, shape=1, split="train",
         selected=False, doors=None, spawn=None, multi=False, positions=None,
         reason="selected", config=True, load_gap=None, destination=None,
         layout=None, record=None, config_sha=None):
    doors = [[-1, 3]] if doors is None else doors
    spawn = ([{"x": 0, "y": 0, "candidates": [
        {"type": 5, "variant": 100, "subtype": 0, "weight": 1.0},
    ]}] if spawn is None else spawn)
    if positions is None:
        positions = _VIEWS[shape] + int(multi)
    if load_gap is None and destination is None:
        room = f"x.teleporter.{variant}" if type in (25, 26) else f"d.{variant}"
        destination = {"config_stage_id": 1, "stage": "1", "room": room}
    row = {
        "file": file, "index": index, "type": type, "variant": variant, "subtype": subtype,
        "shape": shape, "split": split, "selected": selected, "reason": reason,
        "enabled_doors": doors, "spawn_points": spawn, "multi_candidate": multi,
        "positions": positions,
        "layout_sha256": layout or sha256(f"layout:{file}:{index}".encode()).hexdigest(),
        "record_sha256": record or sha256(f"record:{file}:{index}".encode()).hexdigest(),
    }
    if config:
        row["config_sha256"] = config_sha or sha256(
            f"config:{file}:{index}".encode()).hexdigest()
    if load_gap is not None:
        row["load_gap"] = load_gap
    if destination is not None:
        row["destination"] = destination
    return row


def _episode(episode_id, row, *, role="baseline", locked=True, split=None,
             variant=None, template_reason=None, scene_expected=None, tags=None,
             stage=None, room=None, commands=None):
    expected_variant = row["variant"] if variant is None else variant
    destination = row.get("destination") or {
        "config_stage_id": 1, "stage": "1", "room": f"d.{expected_variant}",
    }
    scene = {
        "seed": 1, "stage": destination["stage"] if stage is None else stage,
        "room": destination["room"] if room is None else room,
        "tick": 0, "commands": [] if commands is None else commands,
        "expected": {
            "type": row["type"], "variant": expected_variant,
            "subtype": row["subtype"], "shape": row["shape"],
            "config_stage_id": destination["config_stage_id"],
        },
    }
    if scene_expected is not None:
        scene["expected"] = scene_expected
    if split is None:
        split = "validation" if row["split"] == "val" else row["split"]
    template = {
        "file": row["file"], "index": row["index"],
        "layout_sha256": row["layout_sha256"], "record_sha256": row["record_sha256"],
        "reason": row["reason"] if template_reason is None else template_reason,
    }
    if locked:
        template["config_sha256"] = row["config_sha256"]
    if tags is None:
        tags = ["原版模板"] if role == "baseline" else ["原版模板补采"]
    return {"episode_id": episode_id, "number": 0, "scene": scene,
            "tags": tags, "template": template, "split": split}


def _probe_episode(episode_id):
    return {
        "episode_id": episode_id, "number": 0, "tags": ["原版基准"],
        "template": None, "split": "targeted",
        "scene": {"seed": 1, "stage": None, "room": None, "expected": None,
                  "tick": 0, "commands": []},
    }


def _mapped_episode(episode_id, row):
    variant = mapped_variant(row["file"], row["index"])
    return _episode(
        episode_id, row, role="extra", split="targeted", variant=variant,
        template_reason="isolated_mod_content",
        tags=["仅定向 · Mod 追加 · 原变体 133"],
        scene_expected={
            "type": row["type"], "variant": variant, "subtype": row["subtype"],
            "shape": row["shape"], "config_stage_id": 1,
        },
        stage="1", room=f"d.{variant}",
    )


class _RoomExposureTests(unittest.TestCase):
    def test_group_progress_does_not_transfer_a_planned_load_to_a_sibling(self):
        rows = [_row("a.stb", index, selected=True) for index in (0, 1)]
        with self.assertRaisesRegex(ValueError, "unplanned"):
            normal_group_progress(normal_group_index(rows), {("a.stb", 0)}, {("a.stb", 1)})

    def test_group_progress_needs_one_locked_original_load_per_distinct_structure(self):
        first = _row("a.stb", 0, selected=True)
        same = _row("a.stb", 1, selected=True, split="test")
        extra = _row("b.stb", 0, selected=True, layout=first["layout_sha256"])
        altered = _row("a.stb", 2, selected=True, doors=[[6, -1]])
        modified = _row("a.stb", 3, selected=True, subtype=7)
        other = _row("a.stb", 4, selected=True, type=2)
        missing = deepcopy(_MAPPED_ROW)
        rows = [first, same, extra, altered, modified, other, missing]
        episodes = [_episode("a", first), _episode("b", same), _episode("extra", extra, role="extra"),
                    _episode("old", altered, locked=False), _episode("failed", modified),
                    _episode("special", other), _mapped_episode("mapped", missing)]
        captured = {"a", "b", "extra", "old", "special", "mapped"}
        progress = room_exposure({"rooms": rows}, episodes, captured, {"failed"})["summary"]
        self.assertEqual(progress["normal_groups"], 5)
        self.assertEqual(progress["normal_group_progress"], {
            "addressable": 4, "missing_destination_by_file": {"26.the void.stb": 1},
            "baseline_planned": 3, "baseline_loaded": 1,
            "missing_baseline_by_file": {"a.stb": 2, "b.stb": 1},
        })
        self.assertFalse(progress["coverage_passed"])

    def test_loaded_roles_keep_baselines_separate_from_extra_requests_on_the_same_layout(self):
        row = _row(selected=True)
        inventory = {"rooms": [row]}
        episodes = [
            _episode("base", row), _episode("extra", row, role="extra"),
            _episode("legacy", row, locked=False), _episode("modified", row, commands=["curse 1"]),
            _probe_episode("probe"), _episode("pending", row),
        ]
        captured = {"extra", "modified", "base", "probe", "legacy"}
        self.assertEqual(loaded_room_roles(inventory, episodes, captured),
                         {"base": "baseline", "extra": "extra", "modified": "extra"})
        with self.assertRaisesRegex(ValueError, "outside the plan"):
            loaded_room_roles(inventory, episodes, captured | {"alien"})
        episodes[0]["template"]["config_sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "config digest mismatch"):
            loaded_room_roles(inventory, episodes, captured)

    def test_complete_rows_and_summary_keep_baseline_and_extra_separate(self):
        rows = [
            _row("b.stb", 1, selected=True),                           # 0 partial
            _row("a.stb", 0, selected=True),                           # 1 exhausted
            _row("a.stb", 1, selected=True, split="val"),              # 2 verified
            _row("a.stb", 2),                                          # 3 unselected
            _row("a.stb", 3, selected=True, load_gap="missing_matching_stage_path",
                 destination=None),                                    # 4 unscheduled gap
            _row("a.stb", 4, selected=True),                           # 5 not scheduled
            _row("t.stb", 0, type=25, split="targeted"),               # 6 targeted-only
            _row("t.stb", 1, type=26, split="targeted"),               # 7 targeted verified
        ]
        # Put rows out of order and verify output ordering is canonical.
        inventory = {"rooms": list(reversed(rows))}
        episodes = [
            _episode("a-base", rows[0], role="baseline"),
            _episode("a-extra", rows[0], role="extra"),
            _episode("b-base", rows[1], role="baseline"),
            _episode("c-base", rows[2], role="baseline"),
            _episode("t-base", rows[7], role="baseline"),
        ]
        original = deepcopy((inventory, episodes))
        result = room_exposure(inventory, episodes, {"a-base", "c-base", "t-base"}, {"b-base"})
        self.assertEqual((inventory, episodes), original)
        output = result["rows"]
        self.assertEqual([(r["file"], r["index"]) for r in output], [
            ("a.stb", 0), ("a.stb", 1), ("a.stb", 2), ("a.stb", 3), ("a.stb", 4),
            ("b.stb", 1), ("t.stb", 0), ("t.stb", 1),
        ])
        by_key = {(r["file"], r["index"]): r for r in output}
        self.assertEqual(by_key["b.stb", 1]["planned_positions"], 2)
        self.assertEqual(by_key["b.stb", 1]["successful_positions"], 1)
        self.assertEqual(by_key["b.stb", 1]["baseline_successful"], 1)
        self.assertEqual(by_key["b.stb", 1]["extra_planned"], 1)
        self.assertEqual(by_key["b.stb", 1]["extra_successful"], 0)
        self.assertEqual(by_key["b.stb", 1]["pending_positions"], 1)
        self.assertEqual(by_key["b.stb", 1]["status"], "partial")
        self.assertEqual(by_key["b.stb", 1]["gap_reasons"], ["pending_positions"])
        self.assertEqual(by_key["a.stb", 0]["status"], "exhausted")
        self.assertEqual(by_key["a.stb", 0]["exhausted_positions"], 1)
        self.assertEqual(by_key["a.stb", 0]["gap_reason"], "exhausted_positions")
        self.assertEqual(by_key["a.stb", 1]["status"], "verified")
        self.assertIsNone(by_key["a.stb", 1]["gap_reason"])
        self.assertEqual(by_key["a.stb", 2]["status"], "unselected")
        self.assertEqual(by_key["a.stb", 3]["status"], "unscheduled")
        self.assertEqual(by_key["a.stb", 3]["gap_reason"], "missing_matching_stage_path")
        self.assertEqual(by_key["a.stb", 4]["status"], "unscheduled")
        self.assertEqual(by_key["a.stb", 4]["gap_reason"], "not_scheduled")
        self.assertEqual(by_key["t.stb", 0]["kind"], "targeted_only")
        self.assertEqual(by_key["t.stb", 0]["status"], "unselected")
        self.assertEqual(by_key["t.stb", 1]["status"], "verified")
        self.assertEqual(by_key["a.stb", 0]["structure_group"],
                         ["a.stb", 0, 1, [[-1, 3]]])
        self.assertEqual(by_key["a.stb", 0]["triples"], [[5, 100, 0]])

        summary = result["summary"]
        self.assertFalse(summary["training_eligible"])
        self.assertFalse(summary["coverage_passed"])
        self.assertFalse(summary["coverage_certified"])
        self.assertEqual(summary["mode"], "diagnostic_plan_progress_only")
        self.assertEqual((summary["total"], summary["candidates"], summary["targeted_only"]),
                         (8, 6, 2))
        self.assertEqual((summary["selected"], summary["selected_load_gaps"]),
                         (5, 1))
        self.assertEqual((summary["layouts"], summary["shared_layouts"]), (8, 0))
        self.assertEqual(summary["normal_groups"], 2)  # files a.stb and b.stb
        self.assertEqual(summary["structure_groups"], 3)
        self.assertEqual(summary["planned_positions"], 5)
        self.assertEqual(summary["successful_positions"], 3)
        self.assertEqual(summary["exhausted_positions"], 1)
        self.assertEqual(summary["pending_positions"], 1)
        self.assertEqual(summary["baseline_planned"], 3)
        self.assertEqual(summary["baseline_successful"], 2)
        self.assertEqual(summary["extra_planned"], 2)
        self.assertEqual(summary["extra_successful"], 1)
        self.assertEqual(summary["baseline_loaded_templates"], 2)
        self.assertEqual(summary["selected_baseline_loaded_templates"], 2)
        self.assertEqual(summary["extra_loaded_templates"], 1)
        self.assertEqual(summary["loaded_templates"], 3)
        self.assertEqual(summary["verified_templates"], 2)
        self.assertEqual(summary["by_status"], {
            "unselected": 2, "unscheduled": 2, "pending": 0,
            "partial": 1, "exhausted": 1, "verified": 2,
        })
        self.assertEqual(summary["by_shape"]["1"]["loaded_templates"], 3)
        self.assertEqual(summary["by_triple"], [{
            "triple": [5, 100, 0], "templates": 8, "candidates": 6, "selected": 5,
            "loaded_templates": 3, "baseline_loaded_templates": 2,
            "extra_loaded_templates": 1, "verified_templates": 2,
            "successful_positions": 3, "baseline_successful_positions": 2,
        }])
        self.assertEqual(summary["gap_reasons"]["not_scheduled"], 1)
        self.assertEqual(summary["gap_reasons"]["missing_matching_stage_path"], 1)

    def test_legacy_templates_missing_config_sha_are_never_verified_loads(self):
        locked_row = _row("a.stb", 0, selected=True)
        unlocked_row = _row("a.stb", 1, selected=True, config=False)
        episodes = [
            _episode("legacy-template", locked_row, locked=False),
            _episode("legacy-row", unlocked_row, locked=False),
        ]
        result = room_exposure(
            {"rooms": [locked_row, unlocked_row]}, episodes,
            {"legacy-template", "legacy-row"}, set(),
        )
        rows = {r["index"]: r for r in result["rows"]}
        for index in (0, 1):
            row = rows[index]
            self.assertEqual(row["status"], "pending")
            self.assertEqual(row["planned_positions"], 1)
            self.assertEqual(row["successful_positions"], 0)
            self.assertEqual(row["pending_positions"], 1)
            self.assertEqual(row["unlocked_positions"], 1)
            self.assertIn("unlocked_config_sha256", row["gap_reasons"])
        self.assertTrue(rows[0]["config_locked"])
        self.assertFalse(rows[1]["config_locked"])
        summary = result["summary"]
        self.assertEqual(summary["successful_positions"], 0)
        self.assertEqual(summary["loaded_templates"], 0)
        self.assertEqual(summary["verified_templates"], 0)
        self.assertEqual(summary["unlocked_positions"], 2)
        self.assertEqual(summary["config_unlocked"], 1)
        self.assertEqual(summary["episodes"]["unlocked_captures"], 2)
        self.assertEqual(summary["gap_reasons"]["unlocked_config_sha256"], 2)

    def test_mapped_targeted_load_does_not_fill_natural_baseline_gap(self):
        row = deepcopy(_MAPPED_ROW)
        episodes = [_mapped_episode("mapped-0", row)]
        result = room_exposure({"rooms": [row]}, episodes, {"mapped-0"}, set())
        output, = result["rows"]
        self.assertEqual(output["kind"], "regular")
        self.assertEqual(output["status"], "verified")
        self.assertEqual(output["baseline_planned"], 0)
        self.assertEqual(output["baseline_successful"], 0)
        self.assertEqual(output["extra_planned"], 1)
        self.assertEqual(output["extra_successful"], 1)
        self.assertEqual(output["gap_reason"], "missing_matching_stage_path")
        summary = result["summary"]
        self.assertEqual(summary["selected_templates"], 1)
        self.assertEqual(summary["loaded_templates"], 1)
        self.assertEqual(summary["extra_loaded_templates"], 1)
        self.assertEqual(summary["baseline_loaded_templates"], 0)
        self.assertEqual(summary["selected_baseline_loaded_templates"], 0)

    def test_template_less_probe_episodes_are_ignored_as_non_candidates(self):
        row = _row("a.stb", 0, selected=True)
        episodes = [_probe_episode("probe-0"), _probe_episode("probe-1")]
        result = room_exposure(
            {"rooms": [row]}, episodes, {"probe-0"}, {"probe-1"},
        )
        output, = result["rows"]
        self.assertEqual(output["status"], "unscheduled")
        self.assertEqual(output["planned_positions"], 0)
        summary = result["summary"]
        self.assertEqual(summary["successful_positions"], 0)
        self.assertEqual(summary["episodes"]["matched"], 0)
        self.assertEqual(summary["episodes"]["unmatched"], 2)
        self.assertEqual(summary["episodes"]["unmatched_captured"], 1)
        self.assertEqual(summary["episodes"]["unmatched_exhausted"], 1)

    def test_shared_layouts_are_counted_and_output_is_order_independent(self):
        points = [{"x": 0, "y": 0, "candidates": [
            {"type": 5, "variant": 100, "subtype": 0, "weight": 1.0},
        ]}]
        layout = sha256(b"shared").hexdigest()
        first = _row("a.stb", 0, selected=True, layout=layout, spawn=points)
        second = _row("a.stb", 1, selected=True, layout=layout, spawn=points)
        episodes = [_episode("e0", first), _episode("e1", second)]
        inventory = {"rooms": [second, first]}
        forward = room_exposure(inventory, episodes, {"e0", "e1"}, set())
        reversed_result = room_exposure(
            {"rooms": list(reversed(inventory["rooms"]))}, list(reversed(episodes)),
            {"e0", "e1"}, set(),
        )
        self.assertEqual(forward, reversed_result)
        self.assertEqual(forward["summary"]["layouts"], 1)
        self.assertEqual(forward["summary"]["shared_layouts"], 1)
        self.assertEqual(forward["summary"]["loaded_templates"], 2)

    def test_invalid_inputs_and_template_bindings_are_rejected(self):
        row = _row("a.stb", 0, selected=True)
        episode = _episode("e0", row)
        good_inventory = {"rooms": [row]}

        def mutate_episode(**changes):
            result = deepcopy(episode)
            if "template" in changes:
                result["template"].update(changes.pop("template"))
            result.update(changes)
            return result

        cases = {
            "duplicate catalog": (
                {"rooms": [row, deepcopy(row)]}, [episode], {"e0"}, set(), "duplicate"),
            "stats mismatch": (
                {"rooms": [row], "stats": {"total": 2}}, [episode], {"e0"}, set(), "stats"),
            "files mismatch": (
                {"rooms": [row], "files": [{"file": "a.stb", "records": 2}]},
                [episode], {"e0"}, set(), "record count"),
            "positions mismatch": (
                {"rooms": [{**deepcopy(row), "positions": 2}]},
                [episode], {"e0"}, set(), "position count"),
            "shared layout mismatch": (
                {"rooms": [row, {**_row("a.stb", 1, selected=True, shape=2),
                                 "layout_sha256": row["layout_sha256"]}]},
                [episode], {"e0"}, set(), "shared layout"),
            "duplicate episode": (
                good_inventory, [episode, deepcopy(episode)], {"e0"}, set(), "duplicate"),
            "unknown captured": (
                good_inventory, [episode], {"missing"}, set(), "outside the plan"),
            "unknown exhausted": (
                good_inventory, [episode], set(), {"missing"}, "outside the plan"),
            "overlap results": (
                good_inventory, [episode], {"e0"}, {"e0"}, "both"),
            "invalid template fields": (
                good_inventory,
                [mutate_episode(template={"extra": "x"})], {"e0"}, set(), "template"),
            "missing template field": (
                good_inventory,
                [mutate_episode(template={"config_sha256": None})], {"e0"}, set(), "template"),
            "unknown template row": (
                good_inventory,
                [mutate_episode(template={"index": 9})], {"e0"}, set(), "not in"),
            "layout digest mismatch": (
                good_inventory,
                [mutate_episode(template={"layout_sha256": "0" * 64})],
                {"e0"}, set(), "layout digest"),
            "record digest mismatch": (
                good_inventory,
                [mutate_episode(template={"record_sha256": "0" * 64})],
                {"e0"}, set(), "record digest"),
            "config digest mismatch": (
                good_inventory,
                [mutate_episode(template={"config_sha256": "0" * 64})],
                {"e0"}, set(), "config digest"),
            "config absent catalog": (
                {"rooms": [{**_row("a.stb", 0, selected=True, config=False)}]},
                [episode], {"e0"}, set(), "configuration absent"),
            "template reason mismatch": (
                good_inventory,
                [mutate_episode(template={"reason": "wrong"})],
                {"e0"}, set(), "reason mismatch"),
            "split mismatch": (
                good_inventory, [mutate_episode(split="test")],
                {"e0"}, set(), "split"),
            "scene type mismatch": (
                good_inventory,
                [mutate_episode(scene={
                    **deepcopy(episode["scene"]),
                    "expected": {**episode["scene"]["expected"], "type": 2},
                })], {"e0"}, set(), "expected type"),
            "scene room mismatch": (
                good_inventory, [mutate_episode(scene={
                    **deepcopy(episode["scene"]), "room": "d.99",
                })], {"e0"}, set(), "destination"),
            "invalid tags": (
                good_inventory, [mutate_episode(tags=["ok", 1])],
                {"e0"}, set(), "tags"),
            "non-dict episode": (
                good_inventory, ["episode"], {"e0"}, set(), "episode row"),
            "list result set": (
                good_inventory, [episode], ["e0"], set(), "must be a set"),
        }
        for name, (inventory, episodes, captured, exhausted, text) in cases.items():
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, text):
                room_exposure(inventory, episodes, captured, exhausted)

    def test_mapped_binding_requires_selected_isolated_stage_and_room(self):
        row = deepcopy(_MAPPED_ROW)
        original = _mapped_episode("mapped", row)
        bad_cases = {
            "not selected": ({**deepcopy(row), "selected": False}, original),
            "natural no gap": ({**deepcopy(row), "load_gap": "other"},
                               original),
            "wrong split": (row, {**deepcopy(original), "split": "train"}),
            "wrong stage": (row, {**deepcopy(original),
                                  "scene": {**original["scene"], "stage": "2"}}),
            "wrong room": (row, {**deepcopy(original),
                                 "scene": {**original["scene"], "room": "d.1"}}),
            "wrong variant": (row, {**deepcopy(original), "scene": {
                **original["scene"],
                "expected": {**original["scene"]["expected"], "variant": 1},
            }}),
        }
        for name, (bad_row, bad_episode) in bad_cases.items():
            # Natural no gap changes the template binding reason check too;
            # both paths must reject.
            with self.subTest(name=name), self.assertRaises(ValueError):
                room_exposure({"rooms": [bad_row]}, [bad_episode], {"mapped"}, set())

    def test_baseline_needs_positive_marker_view_only_selected_and_exact_stage(self):
        rows = [
            _row("base.stb", 0, selected=True),                         # 0 baseline
            _row("base.stb", 1, selected=True, shape=4, split="val"),   # 1 multi retest
            _row("base.stb", 2),                                        # 2 unselected
            _row("base.stb", 3, selected=True),                         # 3 extra tag
            _row("base.stb", 4, selected=True),                         # 4 extra command
            _row("base.stb", 5, selected=True),                         # 5 two views
            _row("base.stb", 6, selected=True),                         # 6 pilot tag
            _row("base.stb", 7, selected=True),                         # 7 exposure tag
            _row("target.stb", 0, type=25, split="targeted", selected=True),  # 8 type 25
            _row("special.stb", 0, selected=True, spawn=[],               # 9 special stage
                 destination={"config_stage_id": 0, "stage": "1",
                              "room": "s.default.2"}),
        ]
        episodes = [
            _episode("e0", rows[0], tags=["原版模板", "形状 1"]),
            _episode("e1", rows[1], role="baseline", tags=["多候选生成复测"],
                     commands=["view 1"]),
            _episode("e2", rows[2], tags=["原版模板"]),
            _episode("e3", rows[3], tags=["原版模板补采"]),
            _episode("e4", rows[4], tags=["原版模板"],
                     commands=["view 0", "spawn 5.100.0 1 1"]),
            _episode("e5", rows[5], tags=["原版模板"],
                     commands=["view 0", "view 1"]),
            _episode("e6", rows[6], tags=["世界负载目标 0"]),
            _episode("e7", rows[7], tags=["清晰对照", "曝光 1/24"], commands=["curse 0"]),
            _episode("e8", rows[8], tags=["原版模板"]),
            _episode("e9", rows[9], tags=["原版模板"], stage="3"),
        ]
        result = room_exposure(
            {"rooms": rows}, episodes, {episode["episode_id"] for episode in episodes}, set())
        summary = result["summary"]
        self.assertEqual(summary["planned_positions"], 10)
        self.assertEqual(summary["baseline_planned"], 2)
        self.assertEqual(summary["baseline_successful"], 2)
        self.assertEqual(summary["extra_planned"], 8)
        self.assertEqual(summary["extra_successful"], 8)
        self.assertEqual(summary["baseline_loaded_templates"], 2)
        self.assertEqual(summary["extra_loaded_templates"], 8)
        self.assertEqual(summary["successful_positions"], 10)
        output = {(row["file"], row["index"]): row for row in result["rows"]}
        self.assertEqual((output["base.stb", 0]["baseline_successful"],
                          output["base.stb", 0]["extra_successful"]), (1, 0))
        self.assertEqual((output["base.stb", 1]["baseline_successful"],
                          output["base.stb", 1]["extra_successful"]), (1, 0))
        self.assertEqual((output["special.stb", 0]["baseline_successful"],
                          output["special.stb", 0]["extra_successful"]), (0, 1))

    def test_special_train_background_allows_stage_override_but_keeps_config_checks(self):
        row = _row("00.special rooms.stb", 2, selected=True, spawn=[],
                   destination={"config_stage_id": 0, "stage": "1",
                                "room": "s.default.2"})
        episode = _episode("icons-0", row, tags=["清晰对照", "曝光 1/24"],
                           commands=["curse 0", "active 1"], stage="3",
                           room="s.default.2")
        result = room_exposure({"rooms": [row]}, [episode], {"icons-0"}, set())
        output, = result["rows"]
        self.assertEqual((output["status"], output["successful_positions"]), ("verified", 1))
        self.assertEqual(output["extra_planned"], 1)
        self.assertEqual(output["baseline_planned"], 0)

        expected = deepcopy(episode["scene"]["expected"])
        unselected = {**deepcopy(row), "selected": False}
        other = _row("v.stb", 0, selected=True, split="val",
                     destination={"config_stage_id": 36, "stage": "9c",
                                  "room": "d.119"})
        bad_cases = {
            "wrong config stage": ([row], _episode(
                "bad", row, commands=[], stage="1", room="s.default.2",
                scene_expected={**expected, "config_stage_id": 1})),
            "wrong config variant": ([row], _episode(
                "bad", row, commands=[], stage="1", room="s.default.2",
                scene_expected={**expected, "variant": 9})),
            "wrong room": ([row], _episode(
                "bad", row, commands=[], stage="1", room="d.1")),
            "other background stage change": ([other], _episode(
                "bad", other, commands=[], stage="1")),
            "unselected train background": ([unselected], _episode(
                "bad", unselected, commands=[], stage="3")),
        }
        for name, (rooms, bad) in bad_cases.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                room_exposure({"rooms": rooms}, [bad], set(), set())
