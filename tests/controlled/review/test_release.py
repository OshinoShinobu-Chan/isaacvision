import unittest
from contextlib import closing
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

from isaacvision.controlled import io, release
from isaacvision.controlled.review import projection
from isaacvision.controlled.review.projection import (
    DISPLAY_TASK,
    DOOR_TASK,
    PROJECTION_TASKS,
    ROOM_TASK,
    TASK_REJECTIONS,
    WORLD,
)
from isaacvision.controlled.review.task_batch import SCREEN
from isaacvision.controlled.room import basic_room
from isaacvision.controlled.world import basic_world, pedestals, prop_inputs
from isaacvision.dataset import index, room_supervision, world_selection
from isaacvision.dataset.coverage import ROOM_GEOMETRY_SUBJECT, ROOM_GEOMETRY_TASK
from isaacvision.dataset.replay import ReplayError, TaskDeclined, validate_labels
from tests.controlled.review.test_projection import (
    _dry_proof,
    _dry_tasks,
    _world_labels,
    _world_proof,
    checked_tasks,
    single_door,
)
from tests.controlled.room.test_basic_room import _REPLAY as ROOM_REPLAY
from tests.controlled.room.test_basic_room import _proof as room_proof
from tests.controlled.world.test_basic_world import _single_creep_proof

_PLAN = "plan"
_UID = "c:plan:ep:step"
_LAYOUT = "a" * 64
_SCOPE = ["controlled", "e" * 64, "linux-egl-ivg", "1", 854, 480]
_BGRA = bytes(854 * 480 * 4)
_SHA = "c" * 64
_REJECTIONS = {
    ROOM_TASK: ("AL-ROOM-04", "missing tutorial room proof"),
    DISPLAY_TASK: ("AL-OBJ-03", "unverified or ambiguous display identity"),
}


def _episode(split="train", template=True):
    return {
        "number": 0, "episode_id": "ep", "step_id": "step", "split": split,
        "template": {"layout_sha256": _LAYOUT} if template else None,
    }


def _selected(uid=_UID, split="train"):
    return {
        "frame_uid": uid, "number": 0, "episode_id": "ep", "step_id": "step",
        "split": split, "source_sha256": "1" * 64, "pixels_sha256": "2" * 64,
        "scene_sha256": "3" * 64, "session_id": "sess", "bind_token": "tok",
        "present_seq": 7, "timestamp_ns": 100,
    }


def _frame(uid=_UID, *, layout=_LAYOUT, split="train"):
    return {
        "origin": "controlled", "environment_sha256": _SCOPE[1],
        "backend_id": _SCOPE[2], "backend_version": _SCOPE[3],
        "source_sha256": "1" * 64, "session_id": "sess", "split": split,
        "run_id": "4" * 32, "segment_id": "5" * 32, "layout": layout, "row": {
            "frame_uid": uid, "width": 854, "height": 480,
            "environment_sha256": _SCOPE[1], "pixels_sha256": "2" * 64,
            "bind_token": "tok", "timestamp_ns": 100, "present_seq": 7,
            "frame_id": 7, "record_index": 0, "block_sha256": "6" * 64,
            "observation_ref": {"path": "evidence/observation.json", "sha256": "7" * 64},
            "snapshot_ref": {"path": "evidence/snapshot.json", "sha256": "8" * 64},
            "scene_ref": {"path": "evidence/scene.json", "sha256": "9" * 64},
        },
    }


def _state(split="train", template=True):
    episode = _episode(split, template)
    frames = _selection([episode], [_selected(split=split)])
    return _frame(layout=_LAYOUT if template else None, split=split), frames


def _selection(episodes, selected):
    return release._selection(_PLAN, episodes, selected, [(_frame(), _frame()["row"]) for _ in episodes])


def _obscured():
    proof = {**room_proof(), **_world_proof(), "isolated_bomb": True}
    proof["world"]["bomb"] = [(279, 150, 315, 192)]
    proof["tutorial"] = {"status": "unresolved", "reason": "tutorial_strokes_occluded_or_changed",
                         "room_type_id": None}
    return proof


def _checks(tasks, rejected=()):
    checks = {task: {
        **index._labels(result), "replay_sha256": _SHA,
        "label_sha256": validate_labels(result, frozenset(result.leaves)),
    } for task, result in tasks.items()}
    for task in rejected:
        rule, detail = _REJECTIONS[task]
        checks[task] = {
            "status": "rejected", "rule": rule, "detail": detail,
            "replay_sha256": _SHA,
        }
    return checks


def _policy(frames, scope=_SCOPE):
    return SimpleNamespace(
        validate_frame=lambda frame: release._validate_frame(frame, scope, frames),
        tasks=PROJECTION_TASKS,
        project=projection.project_checked_groups,
        world_box=projection.world_box,
        task_rejections=TASK_REJECTIONS,
        validate_rejections=projection.validate_rejections,
    )


def _rows(tasks, rejected=()):
    frame, frames = _state()
    checks = _checks(tasks, rejected)
    projector = _policy(frames)
    items = index._projections(
        projector, {"frame_uid": _UID, "width": 854, "height": 480},
        _BGRA, tasks, checks,
    )
    rows = [{
        "frame": frame, "tasks": checks, "split": "train", "subset": 100,
        **item,
    } for item in items]
    return rows, _policy(frames), frames


def _door_records(policy, frames, splits, *, distinct_frames=False):
    """Project the same measured appearance in otherwise independent parent groups."""
    from isaacvision.controlled.room.door_poses import measurements

    tasks = checked_tasks()
    pose = next(p for p in measurements().values() if p.slot == 0 and p.pose == 2)
    tasks[DOOR_TASK] = basic_room._three_projection(pose)
    tasks[WORLD] = _world_labels()
    tasks[DISPLAY_TASK] = basic_world.world_labels(pedestals.TASK, _world_proof())
    for i, split in enumerate(splits):
        ep = dict(_episode(split), episode_id=f"episode-{i}")
        layout = ep["template"]["layout_sha256"] = f"{i:064x}"
        uid = f"c:plan:episode-{i}:step"
        frame = dict(_frame(uid, split=split, layout=layout), session_id=f"session-{i}",
                     run_id=f"{i:032x}", segment_id=f"{i+5:032x}", source_sha256=f"{i+5:064x}")
        selected = dict(_selected(uid, split), session_id=frame["session_id"], episode_id=ep["episode_id"],
                        source_sha256=frame["source_sha256"])
        frames.update(release._selection(_PLAN, [ep], [selected], [(frame, frame["row"])]))
        checks = _checks(tasks)
        pixels = (_BGRA[:-4] + bytes((i, 0, 0, 0))) if distinct_frames else _BGRA
        items = index._projections(policy, frame["row"], pixels, tasks, checks)
        yield {"frame": frame, "tasks": checks, "items": items}


class _SyntheticReleaseTests(unittest.TestCase):
    def test_clear_bin_zero_is_proved_by_complete_world_geometry_at_both_gates(self):
        for clear in (False, True):
            tasks = checked_tasks()
            if clear:
                tasks[WORLD] = _world_labels()
                tasks[DISPLAY_TASK] = basic_world.world_labels(pedestals.TASK, _world_proof())
            rows, policy, frames = _rows(tasks)
            world = rows[0]
            self.assertEqual((world["view"], world["conditions"]), ("B", []))
            level, features = world_selection.measure(world)
            self.assertEqual(level, 0)
            self.assertEqual("no_attack_effects" in features.split(","), clear)
            for selected, expected in ((rows, int(clear)), (rows[1:], 0)):
                quotas = release._selection_coverage(selected, policy, frames)["quotas"]
                self.assertEqual(quotas["world_special_counts"]["no_attack_effects"], expected)
            forged = dict(world, conditions=["no_attack_effects"])
            with self.assertRaisesRegex(ReplayError, "changed selected projection"):
                release._selection_coverage([forged], policy, frames)

    def test_local_quarantine_does_not_earn_reuse_across_three_splits(self):
        frames = {}
        policy = _policy(frames)
        splits = ("train", "validation", "test")
        with closing(index._connect()) as db:
            for record in _door_records(policy, frames, splits, distinct_frames=True):
                index._add(db, record)
            index._partition(db)
            selected = list(index._domain_rows(db, index.scope_key(record["frame"])))
            self.assertCountEqual([(v["split"], v["view"]) for v in selected],
                                  [(s, view) for s in splits for view in "BE"])
            report = release._selection_coverage(selected, policy, frames)["quotas"]
            self.assertEqual(report["room_splits"], dict.fromkeys(splits, 1))
            self.assertEqual(report["world_special_counts"]["door_transition"], 3)
            self.assertFalse(any(report["local_heads"].values()))
            self.assertEqual(report["reused_frames"], 0)
            self.assertEqual(report["gaps"]["reuse.E_fraction"], {"actual": 0, "minimum": 3})

    def test_identical_door_frames_count_only_the_selected_detector_input(self):
        frames = {}
        policy = _policy(frames)
        with closing(index._connect()) as db:
            for record in _door_records(policy, frames, ("train", "train")):
                index._add(db, record)
            index._partition(db)
            selected = list(index._domain_rows(db, index.scope_key(record["frame"])))
            self.assertEqual(sum(r["view"] == "B" for r in selected), 1)
            self.assertEqual(sum(r["view"] == "E" for r in selected), 1)
            report = release._selection_coverage(selected, policy, frames)["quotas"]
            self.assertEqual(report["world_special_counts"]["door_transition"], 1)

    def test_door_transition_input_cannot_cross_splits_even_in_independent_groups(self):
        frames = {}
        policy = _policy(frames)
        with closing(index._connect()) as db:
            for record in _door_records(policy, frames, ("train", "validation")):
                policy.validate_frame(record["frame"])
                detector, = [v for v in record["items"] if v["view"] == "B"]
                self.assertEqual(detector["conditions"], ["door_transition"])
                index._add(db, dict(record, items=[detector]))
            with self.assertRaisesRegex(ValueError, "identical model input crosses partitions"):
                index._partition(db)

    def test_targeted_door_transition_cannot_earn_credit_even_with_a_template(self):
        frames = {}
        policy = _policy(frames)
        record, = _door_records(policy, frames, ("targeted",))
        detector, = [v for v in record["items"] if v["view"] == "B"]
        self.assertEqual(detector["conditions"], ["door_transition"])
        for split in ("targeted", "train"):
            frame = dict(record["frame"], split=split)
            row = dict(detector, frame=frame, tasks=record["tasks"], split=split, subset=100)
            with self.subTest(split=split), self.assertRaisesRegex(ReplayError, "frame outside"):
                release._selection_coverage([row], policy, frames)

    def test_door_transition_count_requires_the_checked_pair_and_a_selected_b_input(self):
        from isaacvision.controlled.room.door_poses import measurements

        tasks = checked_tasks()
        pose = next(p for p in measurements().values() if p.slot == 2 and p.pose == 6)
        tasks[DOOR_TASK] = basic_room._three_projection(pose)
        # This pose has the same tight box as the open door. The leaf
        # conclusion, measured by 6B on the full input, distinguishes it.
        self.assertEqual(tasks[DOOR_TASK].labels, basic_room._three_projection().labels)
        with self.assertRaisesRegex(ReplayError, "AL-ROOM-02"):
            _rows(tasks)  # A pedestal pair does not belong to this stack.
        tasks[WORLD] = _world_labels()
        tasks[DISPLAY_TASK] = basic_world.world_labels(pedestals.TASK, _world_proof())
        rows, policy, frames = _rows(tasks)
        self.assertEqual(rows[0]["conditions"], ["door_transition"])
        self.assertTrue(all(not row["conditions"] for row in rows[1:]))
        for subset, expected in ((rows, 1), (rows[:1], 1), (rows[1:], 0)):
            report = release._selection_coverage(subset, policy, frames)["quotas"]
            self.assertEqual(report["world_special_counts"]["door_transition"], expected)
            self.assertNotIn("B.dynamic_intermediate", report["gaps"])
            self.assertNotIn("B.door_transition", report["gaps"])
        for task in (ROOM_TASK, DOOR_TASK):
            changed = deepcopy(rows[0]["tasks"])
            changed[task]["label_sha256"] = "0" * 64
            self.assertNotEqual(index.projection_digest(_UID, rows[0], changed), rows[0]["projection_sha256"])
        tasks[DOOR_TASK] = basic_room._three_projection()
        static, policy, frames = _rows(tasks)
        self.assertEqual(static[0]["conditions"], [])
        for row, claim in ((static[0], ["door_transition"]), (rows[0], []),
                           (rows[0], ["dynamic_intermediate"])):
            forged = deepcopy(row)
            forged["conditions"] = claim
            forged["projection_sha256"] = index.projection_digest(_UID, forged, forged["tasks"])
            with self.assertRaisesRegex(ReplayError, "changed selected projection"):
                release._selection_coverage([forged], policy, frames)

    def test_indicator_requires_independent_crop_and_checked_full_frame_siblings(self):
        tasks = checked_tasks()
        proof = _world_proof()
        box = (557, 339, 611, 375)
        proof["world"]["indicator"] = [box]
        for task in (WORLD, "TG-8F-INDICATOR", pedestals.TASK):
            result = basic_world.world_labels(task, proof)
            tasks[DISPLAY_TASK if task == pedestals.TASK else task] = result
        with self.assertRaisesRegex(ReplayError, "AL-IND-01"):
            _rows(tasks)
        tasks["TG-D-INDICATOR"] = deepcopy(tasks["TG-8F-INDICATOR"])
        rows, policy, frames = _rows(tasks)
        crop, = [row for row in rows if row["view"] == "D"]
        self.assertEqual((crop["subject"], crop["route"]), ("indicator-0", "indicator"))
        self.assertEqual(crop["basis"]["source_px"], list(box))
        self.assertEqual(crop["basis"]["sibling"], crop["tasks"]["TG-D-INDICATOR"]["label_sha256"])
        self.assertEqual(crop["supervision"]["labels"], {"kind": "target", "start": None, "end": None})
        self.assertEqual({k: v["state"] for k, v in crop["supervision"]["leaves"].items()},
                         {"/kind": "VALUE", "/start": "NA", "/end": "NA"})
        self.assertEqual(release._selection_coverage(rows, policy, frames)["quotas"]["local_heads"]["effects"], 1)
        for task in ("TG-8D-CREEP", "TG-8E-SHADOW", "TG-8F-INDICATOR", "TG-D-INDICATOR"):
            bad = deepcopy(tasks)
            bad.pop(task)
            with self.subTest(missing=task), self.assertRaisesRegex(ReplayError, "AL-LBL-01"):
                projection.project_checked_groups(_UID, bad)
            with self.subTest(forged=task), self.assertRaises(ReplayError):
                projection.project_checked_groups(_UID, {**bad, task: tasks[WORLD]})
        with self.assertRaisesRegex(ReplayError, "AL-LBL-01"):
            projection.world_box(tasks[WORLD].labels, "indicator-1", "indicator")
        with self.assertRaisesRegex(ReplayError, "AL-LBL-01"):
            projection.world_box(_world_labels().labels, "indicator-0", "indicator")
        diagnostic = {k: tasks[k] for k in (SCREEN, WORLD, "TG-8F-INDICATOR")}
        self.assertEqual([v.view for v in projection.project(_UID, diagnostic)], ["B"])
        del diagnostic["TG-8F-INDICATOR"]
        with self.assertRaisesRegex(ReplayError, "AL-LBL-01"):
            projection.project(_UID, {**diagnostic, "TG-D-INDICATOR": tasks["TG-D-INDICATOR"]})

    def test_unapproved_auxiliary_compositions_cannot_keep_b_or_d_by_dropping_e(self):
        bed = (213, 283, 317, 439)
        for lane, box in (("indicator", (557, 339, 611, 375)),
                          ("landing_shadows", (528, 348, 648, 396)),
                          ("creeps", (100, 100, 104, 104)), ("prop", bed)):
            with self.subTest(lane=lane):
                tasks = checked_tasks()
                if lane == "creeps":
                    proof = _single_creep_proof("red", box)
                else:
                    proof = _world_proof()
                    proof["world"][lane] = [box]
                tasks[WORLD] = basic_world.world_labels(WORLD, proof)
                tasks[DISPLAY_TASK] = basic_world.world_labels(pedestals.TASK, proof)
                for task in projection.MEASURED_TASKS:
                    tasks[task] = basic_world.world_labels(task, proof)
                tasks["TG-D-INDICATOR"] = deepcopy(tasks["TG-8F-INDICATOR"])
                if lane == "prop":
                    tasks[prop_inputs.TASK] = prop_inputs._labels(bed, "isaacs_bed")
                rows, policy, frames = _rows(tasks)
                chosen = [r for r in rows if r["view"] in ("B", "D")]
                self.assertEqual([r["route"] for r in chosen],
                                 ["world", lane] if lane in ("indicator", "prop") else ["world"])
                # A valid full E may lose the selection while its evidence remains mandatory.
                report = release._selection_coverage(chosen, policy, frames)["quotas"]
                self.assertEqual(report["view_counts"]["controlled"]["B"], 1)
                self.assertEqual(report["view_counts"]["controlled"]["E"], 0)
                del tasks[ROOM_TASK]
                for detail, doors in ((room_supervision.DRY_DECLINE, single_door(0)),
                                      (room_supervision.PHASE_DECLINE, tasks[DOOR_TASK])):
                    tasks[DOOR_TASK] = doors
                    checks = _checks(tasks, (ROOM_TASK,))
                    checks[ROOM_TASK]["detail"] = detail
                    geometry = tasks[ROOM_GEOMETRY_TASK]
                    with self.assertRaisesRegex(ValueError, "decline disagrees"):
                        room_supervision.loss_mask(ROOM_GEOMETRY_SUBJECT, geometry, tasks, checks)
                    with self.assertRaises(ReplayError):
                        index.project_checked(policy, _UID, tasks, checks)

    def test_rules_cover_capture_and_contract_dependencies(self):
        baseline = release._rules_digest()
        with patch.object(release.audit.hud_layout, "fingerprint", return_value="a" * 64):
            self.assertNotEqual(release._rules_digest(), baseline)
        original = io.fingerprint
        for name in ("contracts/world", "contracts/geometry", "contracts/tasks", "capture/lossless",
                     "capture/aspect", "capture/archive", "capture/trace", "dataset/capacity", "dataset/hud_layout",
                     "controlled/capture/graphics", "controlled/capture/game", "controlled/capture/window"):
            def changed(path, name=name):
                return "a" * 64 if path.as_posix().endswith(f"isaacvision/{name}.py") else original(path)

            with (self.subTest(name=name), patch.object(release.audit, "fingerprint", changed),
                  patch.object(io, "fingerprint", changed)):
                self.assertNotEqual(release._rules_digest(), baseline)

    def test_selection_binds_locked_episodes_and_rejects_mismatches(self):
        episode = _episode()
        frames = _selection([episode], [_selected()])
        self.assertEqual(tuple(frames), (_UID,))
        self.assertEqual(frames[_UID].layout, _LAYOUT)
        frames = _selection([_episode(template=False)], [_selected()])
        self.assertIsNone(frames[_UID].layout)

        for field, value in (
            ("frame_uid", "other"), ("number", 1), ("number", False), ("episode_id", "other"),
            ("step_id", "other"), ("split", "validation"),
        ):
            item = _selected()
            item[field] = value
            with self.subTest(field=field), self.assertRaisesRegex(
                    ReplayError, "AL-CER-01"):
                _selection([_episode()], [item])
        with self.assertRaisesRegex(ReplayError, "AL-CER-01"):
            _selection([_episode(), _episode()], [_selected(), _selected()])
        with self.assertRaisesRegex(ReplayError, "unexpected controlled frame metadata"):
            release._selection(_PLAN, [episode], [_selected()], [(_frame(), {**_frame()["row"], "extra": 1})])

    def test_validate_frame_blocks_field_splits_layouts_scopes_and_targeted(self):
        frame, frames = _state()
        release._validate_frame(deepcopy(frame), _SCOPE, frames)
        cases = (
            ("unknown uid", lambda f: f["row"].update(frame_uid="unknown")),
            ("unexpected frame key", lambda f: f.update(extra=1)),
            ("unexpected row key", lambda f: f["row"].update(extra=1)),
            ("run", lambda f: f.update(run_id="a" * 32)),
            ("segment", lambda f: f.update(segment_id="a" * 32)),
            ("block", lambda f: f["row"].update(block_sha256="b" * 64)),
            ("source", lambda f: f.update(source_sha256="4" * 64)),
            ("session", lambda f: f.update(session_id="other")),
            ("split", lambda f: f.update(split="validation")),
            ("layout", lambda f: f.update(layout="b" * 64)),
            ("row environment", lambda f: f["row"].update(environment_sha256="4" * 64)),
            ("pixels", lambda f: f["row"].update(pixels_sha256="4" * 64)),
            ("bind token", lambda f: f["row"].update(bind_token="other")),
            ("timestamp bool", lambda f: f["row"].update(timestamp_ns=True)),
            ("timestamp", lambda f: f["row"].update(timestamp_ns=101)),
            ("present bool", lambda f: f["row"].update(present_seq=True)),
            ("present", lambda f: f["row"].update(present_seq=8)),
            ("frame id bool", lambda f: f["row"].update(frame_id=True)),
            ("frame id", lambda f: f["row"].update(frame_id=8)),
            ("origin", lambda f: f.update(origin="human")),
            ("backend", lambda f: f.update(backend_id="other")),
            ("width", lambda f: f["row"].update(width=855)),
        )
        for name, mutate in cases:
            forged = deepcopy(frame)
            mutate(forged)
            with self.subTest(name=name), self.assertRaisesRegex(
                    ReplayError, "AL-CER-01"):
                release._validate_frame(forged, _SCOPE, frames)

        targeted, targeted_frames = _state(split="targeted")
        with self.assertRaisesRegex(ReplayError, "AL-CER-01"):
            release._validate_frame(targeted, _SCOPE, targeted_frames)
        missing_layout, missing_frames = _state(template=False)
        with self.assertRaisesRegex(ReplayError, "AL-CER-01"):
            release._validate_frame(missing_layout, _SCOPE, missing_frames)

    def test_selection_coverage_binds_complete_projection_and_refuses_quotas(self):
        tasks = checked_tasks()
        rows, policy, frames = _rows(tasks)
        self.assertEqual(
            [(row["view"], row["subject"]) for row in rows[:3]],
            [("B", "frame"), ("E", "frame"),
             ("A", "480p-v1/active_items_top_left/active_primary")],
        )
        report = release._selection_coverage(rows, policy, frames)
        quotas = report["quotas"]
        self.assertEqual(
            quotas["view_counts"]["controlled"],
            {"B": 1, "E": 1, "A": 8, "D": 2},
        )
        self.assertEqual(quotas["rejected_selections"], [])
        self.assertEqual(quotas["room_purposes"]["doors"], 1)
        self.assertEqual(quotas["room_type_frames"]["train"]["1"], 1)
        self.assertEqual(sum(sum(counts.values()) for counts in quotas["room_type_frames"].values()), 1)
        self.assertEqual(set(quotas["room_type_frames"]["validation"]), {str(i) for i in range(1, 30)})
        only_b = release._selection_coverage(rows[:1], policy, frames)["quotas"]
        self.assertEqual(sum(only_b["room_type_frames"]["train"].values()), 0)
        self.assertEqual(quotas["local_heads"]["icons"], 10)
        self.assertFalse(quotas["quotas_met"])
        self.assertIn("B.bin0.train", quotas["gaps"])
        self.assertEqual(
            release._selection_coverage([deepcopy(row) for row in rows], policy, frames)["selected_sha256"],
            report["selected_sha256"],
        )
        with self.assertRaisesRegex(ReplayError, "controlled coverage incomplete"):
            release._review(_SCOPE, "rules", "resources", report, None)

    def test_room_purpose_is_bound_to_selected_e_and_verified_original_request(self):
        tasks = checked_tasks()
        rows, policy, frames = _rows(tasks)
        # Only the locally rebuilt, successfully loaded baseline may win
        # representative credit. It still needs selected room structure.
        frames.update(release._selection(_PLAN, [_episode()], [_selected()], [(_frame(), _frame()["row"])],
                                         baselines={"ep"}))
        for selected, count in ((rows, 1), (rows[1:2], 1), (rows[:1], 0)):
            report = release._selection_coverage(selected, policy, frames)["quotas"]
            self.assertEqual(report["room_purposes"]["representative"], count)
            self.assertEqual(sum(report["room_purposes"].values()), count)
        forged = deepcopy(rows[1])
        forged["room_purpose"] = "doors"
        with self.assertRaisesRegex(ReplayError, "changed selected projection"):
            release._selection_coverage([forged], policy, frames)

    def test_room_type_requires_selected_full_train_positive_per_regular_kind(self):
        tasks = checked_tasks()
        rows, policy, frames = _rows(tasks)
        for selected, positive in ((rows, True), (rows[:1], False)):
            report = release._selection_coverage(selected, policy, frames)["quotas"]
            missing = set(range(1, 30)) - {23, 25, 26}
            if positive:
                missing.remove(1)
            self.assertEqual({k: v for k, v in report["gaps"].items() if k.startswith("E.type.")},
                             {f"E.type.{k}.train": {"actual": 0, "minimum": 1} for k in missing})
            self.assertFalse(report["quotas_met"])
        frames = {}
        policy = _policy(frames)
        with closing(index._connect()) as db:
            for record in _door_records(policy, frames, ("validation", "test"), distinct_frames=True):
                index._add(db, record)
            index._partition(db)
            report = release._selection_coverage(index._domain_rows(db, index.scope_key(record["frame"])),
                                                 policy, frames)["quotas"]
            self.assertEqual(report["room_type_frames"]["validation"]["1"], 1)
            self.assertEqual(report["room_type_frames"]["test"]["1"], 1)
            self.assertIn("E.type.1.train", report["gaps"])

    def test_visible_floor_effect_is_interference_even_if_detector_view_is_deduplicated(self):
        tasks = checked_tasks()
        world = _world_proof()
        tasks[DISPLAY_TASK] = basic_world.world_labels(pedestals.TASK, world)
        for box, purpose in (((98, 128, 110, 140), "visual_interference"),
                             ((85, 128, 90, 140), "doors"), ((4, 3, 16, 15), "doors")):
            world["world"]["projectile"] = [box]
            tasks[WORLD] = basic_world.world_labels(WORLD, world)
            rows, policy, frames = _rows(tasks)
            for selected, count in ((rows, 1), (rows[1:2], 1), (rows[:1], 0)):
                with self.subTest(box=box, selected=len(selected)):
                    report = release._selection_coverage(selected, policy, frames)["quotas"]
                    self.assertEqual(report["room_purposes"][purpose], count)
                    self.assertEqual(sum(report["room_purposes"].values()), count)
                    self.assertEqual(report["world_special_counts"]["door_transition"], 0)

    def test_primary_purpose_precedence_does_not_grant_new_projection_support(self):
        tasks = checked_tasks()
        boxes = basic_world.detector_boxes(tasks[WORLD].labels)
        room = {**tasks[ROOM_TASK].labels["room"], **tasks[DOOR_TASK].labels["room"]}
        # Exercise the quota classifier on synthetic, already checked fields.
        # The installed three-door rule still rejects these new compositions.
        for change in ({"entrances": [{"type": "downstairs"}]},
                       {"functional_decorations": [{"kind": "dice_floor"}]},
                       {"water_current_direction": "left"}):
            complex_room = dict(room, shape="l_tr", **change)
            self.assertEqual(release._room_purpose(True, complex_room, boxes), "representative")
            self.assertEqual(release._room_purpose(False, complex_room, boxes), "entrances_decor_flow")
        for shape in ("wide", "tall_tight", "large", "l_bl"):
            self.assertEqual(release._room_purpose(False, dict(room, shape=shape), boxes), "scrolling_complex")
        with self.assertRaisesRegex(ReplayError, "no proved primary purpose"):
            release._room_purpose(False, dict(room, doors=[], water_current_direction=None), boxes)
        tasks[ROOM_TASK].labels["room"]["shape"] = "wide"
        with self.assertRaisesRegex(ReplayError, "unsupported checked room"):
            _rows(tasks)

    def test_selection_coverage_rejects_forged_duplicate_and_inconsistent_rows(self):
        tasks = checked_tasks()
        rows, policy, frames = _rows(tasks)
        forged = deepcopy(rows)
        forged[0]["input"] = "f" * 64
        with self.assertRaisesRegex(ReplayError, "changed selected projection"):
            release._selection_coverage(forged, policy, frames)
        forged = deepcopy(rows)
        forged[1]["supervision"]["labels"]["room"]["shape"] = "other"
        with self.assertRaisesRegex(ReplayError, "changed selected projection"):
            release._selection_coverage(forged, policy, frames)
        with self.assertRaisesRegex(ReplayError, "unbound or repeated selected view"):
            release._selection_coverage(rows + [deepcopy(rows[0])], policy, frames)

        mismatched = deepcopy(rows)
        mismatched[1]["frame"] = deepcopy(mismatched[0]["frame"])
        mismatched[1]["frame"]["row"]["timestamp_ns"] += 1
        with self.assertRaisesRegex(ReplayError, "AL-CER-01"):
            release._selection_coverage(mismatched, policy, frames)
        mismatched = deepcopy(rows)
        mismatched[1]["tasks"] = deepcopy(mismatched[0]["tasks"])
        mismatched[1]["tasks"][WORLD]["replay_sha256"] = "d" * 64
        with self.assertRaisesRegex(ReplayError, "AL-CER-01"):
            release._selection_coverage(mismatched, policy, frames)

        missing = deepcopy(rows)
        missing[0]["tasks"].pop("TG-2C-POCKET")
        with self.assertRaisesRegex(ValueError, "missing local projection tasks"):
            release._selection_coverage(missing, policy, frames)
        wrong_scope = _policy(frames, ["controlled", "x" * 64, *_SCOPE[2:]])
        with self.assertRaisesRegex(ReplayError, "frame outside"):
            release._selection_coverage(rows, wrong_scope, frames)

    def test_geometry_rule_remeasures_the_scene_without_a_type_or_hidden_observation(self):
        for proof in (room_proof(), _obscured()):
            calls = []

            def measure(evidence, replay, proof=proof, calls=calls):
                calls.append((evidence, replay))
                return deepcopy(proof)

            rule = basic_room.geometry_rule(measure)
            result = rule.new_labeler()(None, ROOM_REPLAY)
            full = basic_room._room_labels(room_proof())
            del full.labels["room"]["room_type_id"], full.leaves["/room/room_type_id"]
            self.assertEqual(result, full)
            self.assertEqual(rule.validator(None, ROOM_REPLAY, result), frozenset(result.leaves))
            self.assertEqual(len(calls), 2)
            for change in (lambda p: p.pop("floor"), lambda p: p["walls"]["walls"].pop(),
                           lambda p: p["floor"].update(water_transfer=7),
                           lambda p: p["open_doors"]["doors"].pop()):
                bad = deepcopy(proof)
                change(bad)
                with self.assertRaises(ReplayError):
                    basic_room.geometry_rule(lambda e, r, p=bad: p).new_labeler()(None, ROOM_REPLAY)
            for update in ({"room_type_id": None}, {"water_current_direction": "left"}):
                bad = deepcopy(result)
                bad.labels["room"].update(update)
                with self.assertRaises(ReplayError):
                    rule.validator(None, ROOM_REPLAY, bad)

    def test_full_e_mask_requires_an_independently_consistent_geometry_task(self):
        tasks = checked_tasks()
        rows, policy, frames = _rows(tasks)
        room, = (row for row in rows if row["view"] == "E")
        self.assertEqual(room["subject"], "frame")
        self.assertIs(room["supervision"]["loss_mask"]["/room/room_type_id"], True)
        for task in (ROOM_GEOMETRY_TASK, ROOM_TASK, DOOR_TASK, WORLD):
            changes = deepcopy(room["tasks"])
            changes[task]["label_sha256"] = "f" * 64
            self.assertNotEqual(index.projection_digest(_UID, room, changes), room["projection_sha256"])
        for mutate in (lambda t: t.pop(ROOM_GEOMETRY_TASK),
                       lambda t: t[ROOM_GEOMETRY_TASK].labels["room"].update(room_type_id=1),
                       lambda t: t[ROOM_GEOMETRY_TASK].labels["room"].update(shape="other"),
                       lambda t: t[ROOM_GEOMETRY_TASK].leaves.pop("/room/shape")):
            bad = deepcopy(tasks)
            mutate(bad)
            with self.assertRaises(ReplayError):
                projection.project_checked_groups(_UID, bad)
        forged = deepcopy(room)
        forged["supervision"]["loss_mask"]["/room/room_type_id"] = 1
        forged["projection_sha256"] = index.projection_digest(_UID, forged, forged["tasks"])
        with self.assertRaisesRegex(ReplayError, "changed selected projection"):
            release._selection_coverage([forged], policy, frames)

    def test_single_door_without_type_counts_structure_and_reuse_but_no_type(self):
        tasks = _dry_tasks(3, displays=True)
        rows, policy, frames = _rows(tasks, rejected=(ROOM_TASK,))
        report = release._selection_coverage(rows, policy, frames)
        self.assertEqual(
            report["quotas"]["view_counts"]["controlled"],
            {"B": 1, "E": 0, "A": 8, "D": 3},
        )
        self.assertEqual(report["quotas"]["rejected_selections"], [])
        self.assertEqual(report["quotas"]["room_geometry_only"]["controlled"]["train"], 1)
        self.assertEqual(report["quotas"]["reused_geometry_only_frames"], 1)
        self.assertEqual(report["quotas"]["reused_frames"], 1)
        self.assertEqual(report["quotas"]["reused_full_room_frames"], 0)
        self.assertEqual(report["quotas"]["room_splits"]["train"], 1)
        self.assertEqual(report["quotas"]["room_full_splits"]["train"], 0)
        self.assertNotIn("reuse.E_fraction", report["quotas"]["gaps"])
        self.assertEqual(report["quotas"]["gaps"]["reuse.total"]["actual"], 1)
        self.assertEqual(report["quotas"]["world_special_counts"]["door_transition"], 0)
        self.assertEqual(report["quotas"]["room_purposes"]["doors"], 1)
        self.assertEqual(sum(report["quotas"]["room_purposes"].values()), 1)
        self.assertEqual(sum(report["quotas"]["room_type_frames"]["train"].values()), 0)
        self.assertEqual(sum(k.startswith("E.type.") for k in report["quotas"]["gaps"]), 26)
        room, = (row for row in rows if row["view"] == "E")
        self.assertEqual(room["subject"], ROOM_GEOMETRY_SUBJECT)
        self.assertIs(room["supervision"]["loss_mask"]["/room/room_type_id"], False)
        self.assertNotIn("room_type_id", room["supervision"]["labels"]["room"])
        self.assertNotIn("/room/room_type_id", room["supervision"]["leaves"])

    def test_only_selected_geometry_can_earn_original_baseline_without_a_detector_view(self):
        rows, policy, frames = _rows(_dry_tasks(3, displays=True), rejected=(ROOM_TASK,))
        frames.update(release._selection(_PLAN, [_episode()], [_selected()], [(_frame(), _frame()["row"])],
                                         baselines={"ep"}))
        for selected, count in ((rows[1:2], 1), (rows[:1], 0)):
            quotas = release._selection_coverage(selected, policy, frames)["quotas"]
            self.assertEqual(quotas["room_purposes"]["representative"], count)
            self.assertEqual(quotas["room_splits"]["train"], count)
            self.assertEqual(quotas["room_full_splits"]["train"], 0)
            self.assertEqual(quotas["reused_frames"], 0)
            self.assertIn("E.type.1.train", quotas["gaps"])
        forged = deepcopy(rows[1])
        forged["supervision"]["loss_mask"]["/room/room_type_id"] = True
        forged["projection_sha256"] = index.projection_digest(_UID, forged, forged["tasks"])
        with self.assertRaisesRegex(ReplayError, "changed selected projection"):
            release._selection_coverage([forged], policy, frames)

    def test_reviewed_room_declines_cannot_be_exchanged_between_worlds(self):
        _, frames = _state()
        policy = _policy(frames)
        for isolated in (False, True):
            if isolated:
                tasks = checked_tasks()
                del tasks[ROOM_TASK]
                tasks[WORLD] = basic_world.world_labels(WORLD, _obscured())
                tasks[DISPLAY_TASK] = basic_world.expected_labels(pedestals.TASK, tasks[WORLD].labels)
            else:
                tasks = _dry_tasks(1)
            checks = _checks(tasks, (ROOM_TASK,))
            for phase in (False, True):
                checks[ROOM_TASK]["detail"] = (
                    basic_room.PHASE_DECLINE if phase else _REJECTIONS[ROOM_TASK][1])
                decoded = index.decode_task_checks(checks, policy)
                with self.subTest(isolated=isolated, phase=phase):
                    if isolated == phase:
                        views = index.project_checked(policy, _UID, decoded, checks)
                        e, = (v for v in views if v["view"] == "E")
                        self.assertEqual(e["subject"], ROOM_GEOMETRY_SUBJECT)
                        self.assertIs(e["supervision"]["loss_mask"]["/room/room_type_id"], False)
                    else:
                        with self.assertRaisesRegex(ReplayError, "AL-ROOM-04"):
                            index.project_checked(policy, _UID, decoded, checks)

    def test_dry_decline_requires_a_consistent_scene_and_an_actual_door_address(self):
        proof = _dry_proof(1)
        with self.assertRaises(TaskDeclined) as caught:
            basic_room._room_labels(proof)
        self.assertEqual((caught.exception.rule_id, caught.exception.detail), _REJECTIONS[ROOM_TASK])
        rule = basic_room.geometry_rule(lambda e, r: proof)
        geometry = rule.new_labeler()(None, ROOM_REPLAY)
        self.assertEqual(geometry, basic_room._geometry_projection())
        for name, mutate in (
                ("missing inventory", lambda p: p.pop("world")),
                ("null inventory", lambda p: p.update(world=None)),
                ("empty inventory", lambda p: p.update(world={})),
                ("incomplete lanes", lambda p: p["world"].pop("enemy")),
                ("unmeasured actor", lambda p: p["world"].update(enemy=[(1, 2, 3, 4)])),
                ("start player", lambda p: p["world"].update(player=[(399, 308, 455, 374)])),
                ("other doorway", lambda p: p.update(single_door=(7, 0))),
                ("mixed address", lambda p: p.update(single_door=(8, 1))),
                ("missing stack", lambda p: p.pop("empty_stack")),
                ("missing decoration count", lambda p: p.pop("empty_props")),
                ("float decoration count", lambda p: p.update(empty_props=6.0)),
                ("different prop layout", lambda p: p.update(
                    empty_stack="526a826b88aabbe8f2ee27f113ec90a47b96b816a4a03b899be83d360b007639")),
                ("stack from another slot", lambda p: p.update(empty_stack=_dry_proof(2)["empty_stack"])),
                ("wrong wall", lambda p: p["walls"]["walls"][0].update(draw=5)),
                ("extra actor", lambda p: p["world"].update(projectile=[(143, 52, 167, 74)])),
                ("unmeasured draw", lambda p: p.update(single_door=(6, 1))),
                ("bool slot", lambda p: p.update(single_door=(7, True))),
                ("invalid address", lambda p: p.update(single_door={})),
                ("conflicting doors", lambda p: p.update(open_doors={})),
                ("cropped door", lambda p: p.update(lower_door={})),
                ("conflicting tutorial", lambda p: p.update(tutorial=room_proof()["tutorial"])),
                ("bomb floor", lambda p: p.update(bomb_floor=None)),
                ("bomb marker", lambda p: p.update(isolated_bomb=False))):
            bad = deepcopy(proof)
            mutate(bad)
            rule = basic_room.geometry_rule(lambda e, r, p=bad: p)
            for task, run, args in (("6A", basic_room._room_labels, (bad,)),
                                    ("geometry", rule.new_labeler(), (None, ROOM_REPLAY)),
                                    ("validation", rule.validator, (None, ROOM_REPLAY, geometry))):
                with self.subTest(name=name, task=task):
                    with self.assertRaises(ReplayError) as failure:
                        run(*args)
                    self.assertNotIsInstance(failure.exception, TaskDeclined)

    def test_obscured_controls_only_decline_for_a_measured_isolated_bomb(self):
        proof = _obscured()
        with self.assertRaises(TaskDeclined) as caught:
            basic_room._room_labels(proof)
        decline = (ROOM_TASK, caught.exception.rule_id, caught.exception.detail)
        self.assertEqual(decline, (ROOM_TASK, "AL-ROOM-04",
                                   "tutorial strokes obscured in measured single-bomb scene"))
        self.assertIn(decline, TASK_REJECTIONS)
        self.assertNotIn((ROOM_TASK, "AL-ROOM-04", "tutorial room type is not a candidate"),
                         TASK_REJECTIONS)
        for name, mutate in (
                ("no signature", lambda p: p.pop("isolated_bomb")),
                ("false signature", lambda p: p.update(isolated_bomb=1)),
                ("unverified start", lambda p: p["tutorial"].update(reason="unverified_start_room")),
                ("hidden type", lambda p: p["tutorial"].update(room_type_id=1)),
                ("unknown cause", lambda p: p["tutorial"].update(extra=True)),
                ("other composition", lambda p: p["world"].update(projectile=[(2, 2, 5, 5)])),
                ("displaced", lambda p: p["world"].update(bomb=[(280, 150, 315, 192)])),
                ("incomplete inventory", lambda p: p["world"].pop("enemy")),
                ("no bomb", lambda p: p["world"].update(bomb=[])),
                ("missing door", lambda p: p["open_doors"]["doors"].pop()),
                ("conflicting doors", lambda p: p.update(single_door={})),
                ("unverified walls", lambda p: p["walls"].update(status="unresolved"))):
            bad = deepcopy(proof)
            mutate(bad)
            with self.subTest(name=name):
                with self.assertRaises(ReplayError) as failure:
                    basic_room._room_labels(bad)
                self.assertNotIsInstance(failure.exception, TaskDeclined)

    def test_measured_clear_bomb_requires_room_proof_and_static_doors(self):
        tasks = checked_tasks()
        proof = _obscured()
        proof["world"]["bomb"] = [(292, 76, 302, 199)]
        tasks[WORLD] = basic_world.world_labels(WORLD, proof)
        tasks[DISPLAY_TASK] = basic_world.expected_labels(pedestals.TASK, tasks[WORLD].labels)
        views = projection.project_checked_groups(_UID, tasks)
        self.assertEqual([v.view for v in views], ["B", "E"] + ["A"] * 8)
        self.assertTrue(all(not v.conditions for v in views))
        with self.assertRaisesRegex(ReplayError, "AL-ROOM-02"):
            projection.project_checked_groups(_UID, {**tasks, DOOR_TASK: single_door(0)})
        del tasks[ROOM_TASK]
        with self.assertRaisesRegex(ReplayError, "AL-ROOM-04"):
            projection.project_checked_groups(_UID, tasks)
        with self.assertRaisesRegex(ReplayError, "AL-ROOM-04"):
            projection.validate_rejections(tasks, [(ROOM_TASK, "AL-ROOM-04", basic_room.PHASE_DECLINE)])

    def test_phase_decline_still_requires_matching_world_and_complete_three_doors(self):
        tasks = checked_tasks()
        del tasks[ROOM_TASK]
        with self.assertRaisesRegex(ReplayError, "AL-ROOM-02"):
            projection.project_checked_groups(_UID, tasks)
        tasks[WORLD] = basic_world.world_labels(WORLD, _obscured())
        tasks[DISPLAY_TASK] = basic_world.expected_labels(pedestals.TASK, tasks[WORLD].labels)
        results = projection.project_checked_groups(_UID, tasks)
        self.assertEqual([v.view for v in results], ["B", "E"] + ["A"] * 8)
        self.assertEqual(results[1].subject, ROOM_GEOMETRY_SUBJECT)
        with self.assertRaisesRegex(ReplayError, "AL-ROOM-04"):
            projection.project_checked_groups(_UID, {**tasks, ROOM_TASK: basic_room._room_labels(room_proof())})
        for name, mutate in (
                ("single", lambda t: t.update({DOOR_TASK: single_door(0)})),
                ("missing", lambda t: t[DOOR_TASK].labels["room"]["doors"].pop()),
                ("known state", lambda t: t[DOOR_TASK].labels["room"]["doors"][0].update(state="open")),
                ("leaf", lambda t: t[DOOR_TASK].leaves.pop("/room/entrances")),
                ("wrong geometry", lambda t: t[DOOR_TASK].labels["room"]["doors"][1]["box"].update(x_min=0)),
                ("wrong world", lambda t: t.update({WORLD: _world_labels()}))):
            bad = deepcopy(tasks)
            mutate(bad)
            with self.subTest(name=name), self.assertRaisesRegex(ReplayError, "AL-ROOM-02"):
                projection.project_checked_groups(_UID, bad)

    def test_selection_coverage_declined_display_requires_detector_target(self):
        tasks = checked_tasks()
        del tasks[DISPLAY_TASK]
        rows, policy, frames = _rows(tasks, rejected=(DISPLAY_TASK,))
        report = release._selection_coverage(rows, policy, frames)
        self.assertEqual(
            report["quotas"]["view_counts"]["controlled"],
            {"B": 1, "E": 1, "A": 8, "D": 0},
        )
        self.assertEqual(report["quotas"]["rejected_selections"], [])

        empty_tasks = checked_tasks()
        del empty_tasks[DISPLAY_TASK]
        empty_tasks[WORLD] = _world_labels()
        with self.assertRaisesRegex(ReplayError, "declined display task has no detector target"):
            _rows(empty_tasks, rejected=(DISPLAY_TASK,))
