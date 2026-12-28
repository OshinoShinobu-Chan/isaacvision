from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from isaacvision.controlled.review import projection, view_checks
from isaacvision.controlled.world import (
    basic_world,
    bed_edits,
    pedestals,
    prop_inputs,
)
from isaacvision.dataset import index, views
from isaacvision.dataset.replay import (
    DrawGroup,
    DrawPrimitive,
    LeafConclusion,
    ReplayError,
)
from tests.controlled.review.test_projection import _world_proof, checked_tasks
from tests.controlled.review.test_release import _UID, _rows
from tests.controlled.review.test_view_checks import _RGB, _checked, _screen

_BED = (213, 283, 317, 439)
_MOM = (185, 233, 349, 469)
_POLICY = views.WorldCropPolicy("prop-probe-v1", (8, 8, 8, 8), (192, 192))
_BODY = "d11-t0-n2"
_OWNER = "entity-2"
_CASES = {
    1: (_BED, "isaacs_bed"), 2: (_MOM, "moms_bed"),
    3: ((209, 283, 313, 439), "isaacs_bed"), 4: ((181, 233, 345, 469), "moms_bed"),
    5: ((217, 284, 321, 440), "isaacs_bed"), 6: ((189, 234, 353, 470), "moms_bed"),
    7: ((559, 251, 663, 407), "isaacs_bed"), 9: ((221, 257, 325, 413), "isaacs_bed"),
}


def _fake(*, group=_OWNER, primitive=_BODY, owner=_OWNER, keys=bed_edits.KEYS):
    return SimpleNamespace(inventory=(DrawGroup(group, (DrawPrimitive(primitive, owner, keys),)),),
                           matching_candidates=Mock())


def _proof(*boxes):
    proof = _world_proof()
    proof["world"]["prop"] = list(boxes)
    return proof


def _tasks(box=_BED, kind="isaacs_bed"):
    result = checked_tasks()
    result[projection.WORLD] = basic_world.world_labels(projection.WORLD, _proof(box))
    result[prop_inputs.TASK] = prop_inputs._labels(box, kind)
    result[projection.DISPLAY_TASK] = basic_world.world_labels(pedestals.TASK, _proof(box))
    return result


class _PropTests(TestCase):
    def test_requires_the_same_unique_match_on_both_inputs(self):
        for name, box, kind in (("bed-isaac", _BED, "isaacs_bed"), ("bed-mom", _MOM, "moms_bed")):
            rp = _fake()
            rp.matching_candidates.return_value = (name,)
            labels = prop_inputs.measure(_UID, rp, box)
            f, d = rp.matching_candidates.call_args_list
            self.assertEqual(f.args[:2], (_BODY, "prop-frame"))
            self.assertEqual(d.args[:2], (_BODY, "prop-0"))
            crop = views.world_crop_index(_UID, "prop-0", "prop", box, _POLICY)
            for rgb in (_RGB, bytes(len(_RGB))):
                self.assertEqual(f.args[2](rgb), rgb)
                self.assertEqual(d.args[2](rgb), index.crop_input_bytes(rgb, crop, expected=crop))
            self.assertEqual(labels.labels["scene_objects"]["props"][0]["type"], kind)
        for full, local in (((), ()), (("bed-isaac",), ("bed-isaac", "tv")),
                            (("bed-isaac", "dresser"), ("bed-isaac",)), (("bed-mom",), ("bed-isaac",)),
                            (("bed-mom",), ("bed-mom",)), (("bed-barren",), ("bed-barren",))):
            rp = _fake()
            rp.matching_candidates.side_effect = (full, local)
            with self.subTest(full=full, local=local), self.assertRaisesRegex(ReplayError, "AL-OBJ-05"):
                prop_inputs.measure(_UID, rp, _BED)

    def test_missing_candidates_and_wrong_owners_fail_before_measurement(self):
        self.assertEqual(len(bed_edits.KEYS), 11)
        cases = [{"keys": tuple(k for k in bed_edits.KEYS if k != missing)} for missing in bed_edits.KEYS]
        for kwargs in [*cases, {"owner": "entity-1"}, {"group": "entity-1"}, {"primitive": "d12-t0-n2"}]:
            rp = _fake(**kwargs)
            with self.subTest(change=kwargs), self.assertRaisesRegex(ReplayError, "AL-RPL-04"):
                prop_inputs.measure(_UID, rp, _BED)
            rp.matching_candidates.assert_not_called()

    def test_detector_does_not_authorize_identity_or_mixed_scenes(self):
        world = basic_world.world_labels(projection.WORLD, _proof(_BED))
        with self.assertRaisesRegex(ValueError, "independent comparisons"):
            basic_world.expected_labels(prop_inputs.EXPERT, world.labels)
        with self.assertRaisesRegex(ReplayError, "same-frame"):
            basic_world.world_labels(prop_inputs.EXPERT, _proof(_BED))
        mixed = _proof(_BED)
        mixed["world"]["projectile"] = [(30, 60, 42, 72)]
        for proof in (mixed, _proof(_BED, _MOM), _proof((214, 283, 318, 439)), _proof(list(_BED))):
            with self.assertRaisesRegex(ReplayError, "unsupported basic-scene"):
                basic_world.world_labels(projection.WORLD, proof)
        with self.assertRaisesRegex(ReplayError, "AL-ROOM-02"):
            basic_world.check_dry_inventory(_proof(_BED)["world"], 0)

    def test_validator_measures_again_and_rejects_changed_labels(self):
        proof = Mock(return_value=_proof(_BED))
        rule = basic_world.world_rules(proof)[prop_inputs.EXPERT]
        evidence = SimpleNamespace(row={"frame_uid": _UID})
        rp = _fake()
        rp.matching_candidates.return_value = ("bed-isaac",)
        labels = rule.new_labeler()(evidence, rp)
        self.assertEqual(rule.validator(evidence, rp, labels), frozenset(labels.leaves))
        self.assertEqual(proof.call_count, 2)
        self.assertEqual(rp.matching_candidates.call_count, 4)
        labels.labels["scene_objects"]["props"][0]["type"] = "moms_bed"
        with self.assertRaisesRegex(ReplayError, "independently measured"):
            rule.validator(evidence, rp, labels)

    def test_authoritative_d_basis_and_diagnostics(self):
        for box, kind in _CASES.values():
            tasks = _tasks(box, kind)
            world, family = tasks[projection.WORLD], tasks[prop_inputs.TASK]
            self.assertEqual(projection.world_box(world.labels, "prop-0", "prop"), (box, _POLICY))
            rows, _, _ = _rows(tasks)
            d, = (r for r in rows if r["view"] == "D")
            self.assertEqual((d["subject"], d["route"], d["conditions"]), ("prop-0", "prop", []))
            self.assertEqual(d["supervision"], {"labels": {"type": kind}, "leaves": {
                "/type": {"state": "VALUE", "rule_id": "AL-OBJ-05", "reason": None}}})
            self.assertEqual(d["basis"]["parent"], d["tasks"][projection.WORLD]["label_sha256"])
            self.assertEqual(d["basis"]["sibling"], d["tasks"][prop_inputs.TASK]["label_sha256"])
            crop = views.world_crop_index(_UID, "prop-0", "prop", box, _POLICY)
            self.assertEqual(index._read_crop(d["frame"]["row"], d, d["tasks"]), crop)
            outcomes = {view_checks.SCREEN: _screen(), projection.WORLD: _checked(world),
                        prop_inputs.EXPERT: _checked(family)}
            b, entry = view_checks.check_views(_UID, _RGB, outcomes)["entries"]
            self.assertEqual(b["view"], "B")
            self.assertEqual(entry["crop"], crop)
            self.assertEqual(entry["input"], index.model_input_key(_RGB, "D", "prop", crop))
            outcomes.pop(prop_inputs.EXPERT)
            self.assertEqual(view_checks.check_views(_UID, _RGB, outcomes)["entries"], [b])

    def test_missing_or_inconsistent_siblings_cannot_be_reused(self):
        tasks = _tasks()
        with self.assertRaisesRegex(ReplayError, "incomplete controlled"):
            projection.project_checked_groups(_UID, {k: v for k, v in tasks.items() if k != prop_inputs.TASK})
        for key, replacement in (("obstacles", [{}]), ("mechanisms", None), ("props", [])):
            bad = deepcopy(tasks)
            bad[prop_inputs.TASK].labels["scene_objects"][key] = replacement
            with self.subTest(key=key), self.assertRaisesRegex(ReplayError, "AL-OBJ-05"):
                projection.project_checked_groups(_UID, bad)
        for path in tasks[prop_inputs.TASK].leaves:
            bad = deepcopy(tasks)
            bad[prop_inputs.TASK].leaves[path] = LeafConclusion("VALUE", "AL-OBJ-04")
            with self.subTest(path=path), self.assertRaisesRegex(ReplayError, "AL-OBJ-05"):
                projection.project_checked_groups(_UID, bad)
        for proof in (_proof(), _proof(_MOM), _proof(_CASES[3][0])):
            bad = {**tasks, projection.WORLD: basic_world.world_labels(projection.WORLD, proof)}
            with self.assertRaisesRegex(ReplayError, "AL-OBJ-05"):
                projection.project_checked_groups(_UID, bad)
        world = tasks[projection.WORLD].labels
        for subject, route in (("prop-1", "prop"), ("prop-0", "pickup"), ("prop-0", "indicator")):
            with self.assertRaisesRegex(ReplayError, "subject or route"):
                projection.world_box(world, subject, route)
