"""Full task coverage, including empty lanes and overlapping instances."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from isaacvision.controlled.io import canonical
from isaacvision.controlled.world import basic_world
from isaacvision.controlled.world.basic_world import detector_load, world_rules
from isaacvision.dataset import views
from isaacvision.dataset.condition_gaps import ConditionGaps
from isaacvision.dataset.coverage import WORLD_LANES, world_load
from isaacvision.dataset.domains import task_group
from isaacvision.dataset.observations import FieldObservations
from isaacvision.dataset.replay import LeafConclusion, ReplayError, validate_labels


def _proof(crossing=False):
    lanes = {k: [] for k in WORLD_LANES}
    lanes["player"] = [(399, 308, 455, 374)]
    if crossing:
        lanes["projectile"] = [(405, 149, 429, 173), (425, 155, 449, 179)]
    return {"world": lanes}


def _mask(*boxes):
    mask = np.zeros((480, 854), dtype=np.bool_)
    for x0, y0, x1, y1 in boxes:
        mask[y0:y1, x0:x1] = True
    return mask


def _overlap_masks():
    return {"red": _mask((100, 100, 120, 115)),
            "blue": _mask((110, 105, 135, 125))}


def _proof_with_creeps(masks):
    lanes = {k: [] for k in WORLD_LANES}
    lanes["player"] = [(399, 308, 455, 374)]
    components = views.creep_components(masks, 854, 480)
    lanes["creeps"] = [item["box_px"] for item in components]
    return {"world": lanes, "creeps": components}


def _single_creep_proof(kind, *boxes):
    components = [views.creep_components({kind: _mask(box)}, 854, 480)[0]
                  for box in boxes]
    proof = _proof()
    proof["world"]["creeps"] = [item["box_px"] for item in components]
    proof["creeps"] = components
    return proof


def _creep_values(components):
    return [{"kind": item["kind"], "box": deepcopy(item["box"]),
             "mask": deepcopy(item["mask"])} for item in components]


def _creep_leaf_paths(prefix, values):
    paths = set()
    for index, item in enumerate(values):
        base = f"{prefix}/{index}"
        paths.add(f"{base}/kind")
        paths.update(f"{base}/box/{edge}" for edge in item["box"])
        paths.add(f"{base}/mask/width")
        paths.add(f"{base}/mask/height")
        paths.update(f"{base}/mask/counts/{i}"
                     for i in range(len(item["mask"]["counts"])))
    return paths


def _checked(result):
    digest = validate_labels(result, frozenset(result.leaves))
    return {
        "status": "checked",
        "labels": deepcopy(result.labels),
        "leaves": {pointer: {"state": leaf.state, "rule_id": leaf.rule_id,
                             "reason": leaf.reason}
                   for pointer, leaf in result.leaves.items()},
        "replay_sha256": "a" * 64,
        "label_sha256": digest,
    }


class _WorldTests(TestCase):
    def test_complete_inventory_and_position_recovery(self):
        for crossing in (False, True):
            prove = Mock(return_value=_proof(crossing))
            rule = world_rules(prove)["TG-B-WORLD"]
            result = rule.new_labeler()(None, None)
            self.assertEqual(set(result.labels["world"]), set(WORLD_LANES))
            self.assertEqual(len(result.leaves), 31 if crossing else 24)
            self.assertEqual(detector_load(result.labels), {
                "N": 3 if crossing else 1, "K": 2 if crossing else 1, "S": 0, "O": 0,
                "L": 5 if crossing else 1, "bin": 0})
            self.assertEqual(result.leaves["/world/creeps"], LeafConclusion("VALUE", "AL-ENU-02"))
            validate_labels(result, rule.validator(None, None, deepcopy(result)))
            self.assertEqual(prove.call_count, 2)

    def test_no_missing_duplicate_unknown_or_invalid_lane_can_establish_an_empty_array(self):
        for mutate in (lambda d: d.pop("indicator"), lambda d: d.update(invalid=[]),
                       lambda d: d.update(player=[]), lambda d: d.update(player=[(0, 0, True, 1)]),
                       lambda d: d.update(projectile=d["projectile"][:1]*2),
                       lambda d: d.update(landing_shadows=d["player"])):
            proof = _proof(True)
            mutate(proof["world"])
            for task in ("TG-B-WORLD", "TG-4A-ENEMY", "TG-8D-CREEP"):
                with self.subTest(task=task), self.assertRaises(ReplayError):
                    world_rules(Mock(return_value=proof))[task].new_labeler()(None, None)

    def test_labels_and_conclusions_must_match_a_new_measurement(self):
        proof = _proof(True)
        rule = world_rules(Mock(return_value=proof))["TG-B-WORLD"]
        original = rule.new_labeler()(None, None)
        bad = deepcopy(original)
        bad.labels["world"]["player"][0]["box"]["y_max"] -= 1e-7
        with self.assertRaisesRegex(ValueError, "round-trip"):
            detector_load(bad.labels)
        with self.assertRaises(ReplayError):
            rule.validator(None, None, bad)
        bad = deepcopy(original)
        bad.leaves.pop("/world/creeps")
        with self.assertRaises(ReplayError):
            rule.validator(None, None, bad)
        proof["world"]["projectile"].clear()
        with self.assertRaises(ReplayError):
            rule.validator(None, None, original)

    def test_expected_labels_reuse_the_actual_task_projection(self):
        for proof in (_proof(), _proof(True), _proof_with_creeps(_overlap_masks())):
            rules = world_rules(Mock(return_value=proof))
            world = rules["TG-B-WORLD"].new_labeler()(None, None)
            for task in ("TG-B-WORLD", "TG-8D-CREEP"):
                with self.subTest(task=task, creeps=bool(proof["world"]["creeps"])):
                    expected = rules[task].new_labeler()(None, None)
                    recovered = basic_world.expected_labels(task, world.labels)
                    self.assertEqual(canonical(recovered.labels), canonical(expected.labels))
                    self.assertEqual(recovered.leaves, expected.leaves)
        with self.assertRaises(ValueError):
            basic_world.expected_labels("TG-4A-ENEMY", _proof())

    def test_every_supported_array_routes_to_its_protocol_task(self):
        for crossing in (False, True):
            rules = world_rules(Mock(return_value=_proof(crossing)))
            self.assertEqual(len(rules), 14)
            for task, rule in rules.items():
                if task == "TG-B-WORLD":
                    continue
                with self.subTest(task=task):
                    if crossing and task == "TG-8A-PROJECTILE":
                        with self.assertRaisesRegex(ReplayError, "AL-FX-01"):
                            rule.new_labeler()(None, None)
                        continue
                    result = rule.new_labeler()(None, None)
                    validate_labels(result, rule.validator(None, None, deepcopy(result)))
                    for key in result.leaves:
                        self.assertEqual(task_group(key[1:].replace("/", ".")), task)
                        self.assertEqual(result.leaves[key].state, "VALUE")


class _CreepWorldTests(TestCase):
    def test_creep_components_bind_same_order_and_output_protocol_shape(self):
        proof = _proof_with_creeps(_overlap_masks())
        raw = proof["creeps"]
        self.assertEqual([item["kind"] for item in raw], ["red", "blue"])
        expected = _creep_values(raw)
        rules = world_rules(Mock(return_value=proof))
        b_rule, c_rule = rules["TG-B-WORLD"], rules["TG-8D-CREEP"]
        b = b_rule.new_labeler()(None, None)
        c = c_rule.new_labeler()(None, None)
        self.assertEqual(b.labels["world"]["creeps"], expected)
        self.assertEqual(c.labels, {"combat_effects": {"creeps": expected}})
        for item in expected:
            self.assertEqual(set(item), {"kind", "box", "mask"})
            self.assertEqual(set(item["box"]), {"x_min", "y_min", "x_max", "y_max"})
            self.assertEqual(set(item["mask"]), {"width", "height", "counts"})
            self.assertEqual(item["mask"]["width"], 854)
            self.assertEqual(item["mask"]["height"], 480)
            self.assertIsInstance(item["mask"]["counts"], list)
        b_paths = _creep_leaf_paths("/world/creeps", expected)
        selected = {path: leaf for path, leaf in b.leaves.items()
                    if path == "/world/creeps" or path.startswith("/world/creeps/")}
        self.assertEqual(set(selected), b_paths)
        self.assertNotIn("/world/creeps", b.leaves)
        for path in b_paths:
            self.assertEqual(b.leaves[path], LeafConclusion("VALUE", "AL-FX-04"))
        self.assertEqual(b.leaves["/world/player/0/box/x_min"],
                         LeafConclusion("VALUE", "AL-RPL-03"))
        c_paths = _creep_leaf_paths("/combat_effects/creeps", expected)
        self.assertEqual(set(c.leaves), c_paths)
        for path in c_paths:
            self.assertEqual(c.leaves[path], LeafConclusion("VALUE", "AL-FX-04"))
        validate_labels(b, b_rule.validator(None, None, deepcopy(b)))
        validate_labels(c, c_rule.validator(None, None, deepcopy(c)))
        self.assertEqual(detector_load(b.labels), world_load(proof["world"]))
        self.assertEqual(basic_world.world_lanes(proof), proof["world"])

    def test_mixed_color_overlap_and_disjoint_same_color_are_supported(self):
        masks = _overlap_masks()
        self.assertTrue(np.any(masks["red"] & masks["blue"]))
        proof = _proof_with_creeps(masks)
        result = world_rules(Mock(return_value=proof))[
            "TG-8D-CREEP"].new_labeler()(None, None)
        self.assertEqual([item["kind"] for item in result.labels["combat_effects"]["creeps"]],
                         ["red", "blue"])
        identical = {"red": _mask((200, 200, 210, 210)),
                     "green": _mask((200, 200, 210, 210))}
        overlap = _proof_with_creeps(identical)
        b = world_rules(Mock(return_value=overlap))["TG-B-WORLD"].new_labeler()(None, None)
        self.assertEqual([item["kind"] for item in b.labels["world"]["creeps"]],
                         ["red", "green"])
        self.assertEqual(detector_load(b.labels), world_load(overlap["world"]))
        disjoint = _single_creep_proof("red", (100, 100, 104, 104), (110, 110, 114, 114))
        c = world_rules(Mock(return_value=disjoint))[
            "TG-8D-CREEP"].new_labeler()(None, None)
        self.assertEqual(len(c.labels["combat_effects"]["creeps"]), 2)
        self.assertTrue(all(item["kind"] == "red"
                            for item in c.labels["combat_effects"]["creeps"]))

    def test_empty_creeps_keep_old_rules_and_reject_stale_components(self):
        proof = _proof()
        rules = world_rules(Mock(return_value=proof))
        b = rules["TG-B-WORLD"].new_labeler()(None, None)
        c = rules["TG-8D-CREEP"].new_labeler()(None, None)
        self.assertEqual(b.labels["world"]["creeps"], [])
        self.assertEqual(b.leaves["/world/creeps"], LeafConclusion("VALUE", "AL-ENU-02"))
        self.assertEqual(c.labels, {"combat_effects": {"creeps": []}})
        self.assertEqual(c.leaves, {
            "/combat_effects/creeps": LeafConclusion("VALUE", "AL-FX-04")})
        self.assertEqual(detector_load(b.labels), world_load(proof["world"]))
        empty_obs = FieldObservations()
        empty_obs.add({"TG-8D-CREEP": _checked(c)})
        self.assertEqual(
            empty_obs.summary()["short_circuit_details"]["combat_effects.creeps"]["empty_array"], 1)
        empty_gaps = ConditionGaps()
        empty_gaps.add({"TG-8D-CREEP": _checked(c)})
        self.assertEqual(
            empty_gaps.summary()["splits"]["targeted"]["fields"]
            ["combat_effects.creeps[].mask.counts"]["observed_frames"], 0)
        stale = deepcopy(proof)
        stale["creeps"] = []
        for task in ("TG-B-WORLD", "TG-8D-CREEP", "TG-4A-ENEMY"):
            with self.subTest(task=task), self.assertRaises(ReplayError):
                world_rules(Mock(return_value=stale))[task].new_labeler()(None, None)

    def test_creep_proof_rejects_missing_tampered_or_incomplete_bindings(self):
        base = _proof_with_creeps(_overlap_masks())
        mutations = [
            ("missing components", lambda p: p.pop("creeps")),
            ("wrong components type", lambda p: p.update(creeps=tuple(p["creeps"]))),
            ("missing component", lambda p: p["creeps"].pop()),
            ("extra component", lambda p: p["creeps"].append(deepcopy(p["creeps"][0]))),
            ("missing box_px", lambda p: p["creeps"][0].pop("box_px")),
            ("box_px type", lambda p: p["creeps"][0].update(
                box_px=list(p["creeps"][0]["box_px"]))),
            ("normalized box", lambda p: p["creeps"][0]["box"].update(x_min=0.5)),
            ("box extra field", lambda p: p["creeps"][0]["box"].update(extra=1)),
            ("component extra field", lambda p: p["creeps"][0].update(extra=1)),
            ("missing box field", lambda p: p["creeps"][0].pop("box")),
            ("missing mask field", lambda p: p["creeps"][0]["mask"].pop("width")),
            ("mask extra field", lambda p: p["creeps"][0]["mask"].update(extra=1)),
            ("kind unknown", lambda p: p["creeps"][0].update(kind=None)),
            ("kind static", lambda p: p["creeps"][0].update(kind="static")),
            ("kind other", lambda p: p["creeps"][0].update(kind="purple")),
            ("width", lambda p: p["creeps"][0]["mask"].update(width=853)),
            ("height", lambda p: p["creeps"][0]["mask"].update(height=479)),
            ("counts type", lambda p: p["creeps"][0]["mask"].update(
                counts=tuple(p["creeps"][0]["mask"]["counts"]))),
            ("rle sum", lambda p: p["creeps"][0]["mask"]["counts"].__setitem__(
                0, p["creeps"][0]["mask"]["counts"][0] + 1)),
            ("world box order", lambda p: p["world"]["creeps"].reverse()),
            ("component order", lambda p: (
                p["creeps"].reverse(), p["world"]["creeps"].reverse())),
        ]
        for name, mutate in mutations:
            proof = deepcopy(base)
            mutate(proof)
            for task in ("TG-B-WORLD", "TG-8D-CREEP", "TG-4A-ENEMY"):
                with self.subTest(name=name, task=task), self.assertRaises(ReplayError):
                    world_rules(Mock(return_value=proof))[task].new_labeler()(None, None)

    def test_malformed_or_oversized_masks_are_rejected_before_decode(self):
        base = _proof_with_creeps(_overlap_masks())

        def single_counts(p):
            p["creeps"][0]["mask"]["counts"] = [1] * 4097

        def total_counts(p):
            for item in p["creeps"]:
                item["mask"]["counts"] = [1] * 2049

        cases = [
            ("width 1708", lambda p: p["creeps"][0]["mask"].update(width=1708)),
            ("height 960", lambda p: p["creeps"][0]["mask"].update(height=960)),
            ("width bool", lambda p: p["creeps"][0]["mask"].update(width=True)),
            ("single counts", single_counts),
            ("total counts", total_counts),
        ]
        for name, mutate in cases:
            proof = deepcopy(base)
            mutate(proof)
            with patch.object(basic_world, "decode_creep_mask",
                              wraps=views.decode_creep_mask) as decode:
                with self.subTest(name=name), self.assertRaises(ReplayError):
                    world_rules(Mock(return_value=proof))[
                        "TG-8D-CREEP"].new_labeler()(None, None)
                decode.assert_not_called()

    def test_same_color_overlap_adjacent_and_duplicates_are_rejected(self):
        cases = [
            ("overlap", ((100, 100, 104, 104), (102, 102, 106, 106))),
            ("orthogonal adjacency", ((100, 100, 101, 101), (101, 100, 102, 101))),
            ("diagonal adjacency", ((100, 100, 101, 101), (101, 101, 102, 102))),
            ("duplicate", ((100, 100, 104, 104), (100, 100, 104, 104))),
        ]
        for name, boxes in cases:
            proof = _single_creep_proof("red", *boxes)
            self.assertEqual(len(proof["creeps"]), 2)
            for task in ("TG-B-WORLD", "TG-8D-CREEP"):
                with self.subTest(name=name, task=task), self.assertRaises(ReplayError):
                    world_rules(Mock(return_value=proof))[task].new_labeler()(None, None)

    def test_creep_component_limit_and_composition_restrictions(self):
        boxes = [(20 + 20 * i, 100, 24 + 20 * i, 104) for i in range(6)]
        proof = _single_creep_proof("red", *boxes)
        b = world_rules(Mock(return_value=proof))["TG-B-WORLD"].new_labeler()(None, None)
        self.assertEqual(len(b.labels["world"]["creeps"]), 6)
        self.assertEqual(detector_load(b.labels)["N"], 7)
        seven = _single_creep_proof("red", *(boxes + [(140, 100, 144, 104)]))
        with self.assertRaises(ReplayError):
            world_rules(Mock(return_value=seven))["TG-B-WORLD"].new_labeler()(None, None)
        base = _proof_with_creeps(_overlap_masks())
        for lane, box in (("projectile", (405, 149, 429, 173)),
                          ("obstacle", (89, 58, 100, 70)),
                          ("pedestal_item", (250, 103, 304, 199)),
                          ("landing_shadows", (399, 308, 455, 374))):
            bad = deepcopy(base)
            bad["world"][lane] = [box]
            for task in ("TG-B-WORLD", "TG-8D-CREEP"):
                with self.subTest(lane=lane, task=task), self.assertRaises(ReplayError):
                    world_rules(Mock(return_value=bad))[task].new_labeler()(None, None)
        for players in ([], [(399, 308, 455, 374)] * 2):
            bad = deepcopy(base)
            bad["world"]["player"] = players
            with self.subTest(players=len(players)), self.assertRaises(ReplayError):
                world_rules(Mock(return_value=bad))[
                    "TG-B-WORLD"].new_labeler()(None, None)

    def test_detector_load_roundtrips_and_rejects_tampered_creep_labels(self):
        proof = _proof_with_creeps(_overlap_masks())
        b = world_rules(Mock(return_value=proof))["TG-B-WORLD"].new_labeler()(None, None)
        self.assertEqual(detector_load(b.labels), world_load(proof["world"]))

        def rejected(mutate, pattern=None):
            labels = deepcopy(b.labels)
            mutate(labels)
            context = (self.assertRaisesRegex(ValueError, pattern) if pattern
                       else self.assertRaises(ValueError))
            with context:
                detector_load(labels)

        rejected(lambda labels: labels["world"]["creeps"][0]["mask"]["counts"].__setitem__(
            0, labels["world"]["creeps"][0]["mask"]["counts"][0] + 1))
        rejected(lambda labels: labels["world"]["creeps"][0]["mask"].pop("width"))
        rejected(lambda labels: labels["world"]["creeps"][0].update(kind="static"))
        rejected(lambda labels: labels["world"]["creeps"][0].update(kind=None))
        rejected(lambda labels: labels["world"]["creeps"][0].pop("mask"))
        rejected(lambda labels: labels["world"]["creeps"][0].update(box_px=[100, 100, 120, 115]))
        rejected(lambda labels: labels["world"]["creeps"][0]["box"].update(
            x_min=labels["world"]["creeps"][0]["box"]["x_min"] - 1e-7),
            "round-trip")
        rejected(lambda labels: labels["world"]["creeps"].reverse())
        single = _single_creep_proof("red", (100, 100, 104, 104))
        single_b = world_rules(Mock(return_value=single))[
            "TG-B-WORLD"].new_labeler()(None, None)
        duplicated = deepcopy(single_b.labels)
        duplicated["world"]["creeps"].append(
            deepcopy(duplicated["world"]["creeps"][0]))
        with self.assertRaises(ValueError):
            detector_load(duplicated)

    def test_creep_observations_and_condition_gaps_ingest_and_recover(self):
        proof = _proof_with_creeps(_overlap_masks())
        result = world_rules(Mock(return_value=proof))[
            "TG-8D-CREEP"].new_labeler()(None, None)
        outcome = _checked(result)
        counts = sum(len(item["mask"]["counts"])
                     for item in result.labels["combat_effects"]["creeps"])
        self.assertGreater(counts, 0)
        obs = FieldObservations()
        obs.add({"TG-8D-CREEP": outcome})
        summary = obs.summary()
        self.assertIs(summary["training_eligible"], False)
        fields = summary["fields"]
        self.assertEqual(fields["combat_effects.creeps[].kind"]["observed_state_counts"],
                         {"VALUE": 2, "NA": 0, "UNK": 0})
        self.assertEqual(
            {entry["value"]: entry["count"]
             for entry in fields["combat_effects.creeps[].kind"]["enum"]},
            {"red": 1, "green": 0, "yellow": 0, "white": 0,
             "black": 0, "brown": 0, "blue": 1, "static": 0})
        for field in ("box.x_min", "box.y_min", "box.x_max", "box.y_max",
                      "mask.width", "mask.height"):
            self.assertEqual(
                fields[f"combat_effects.creeps[].{field}"]["observed_state_counts"],
                {"VALUE": 2, "NA": 0, "UNK": 0})
        self.assertEqual(
            fields["combat_effects.creeps[].mask.counts"]["observed_state_counts"],
            {"VALUE": counts, "NA": 0, "UNK": 0})
        self.assertEqual(summary["short_circuits"], 0)
        self.assertEqual(summary["observed_paths"], 8)

        gaps = ConditionGaps()
        gaps.add({"TG-8D-CREEP": outcome}, split="targeted")
        gap_summary = gaps.summary()
        self.assertIs(gap_summary["training_eligible"], False)
        targeted = gap_summary["splits"]["targeted"]
        self.assertEqual(targeted["frames"], 1)
        kind_field = targeted["fields"]["combat_effects.creeps[].kind"]
        self.assertEqual((kind_field["kind"], kind_field["observed_frames"]),
                         ("enum", 1))
        self.assertEqual(
            {entry["value"]: entry["frames"]
             for entry in kind_field["enum"] if entry["frames"]},
            {"red": 1, "blue": 1})
        counts_field = targeted["fields"]["combat_effects.creeps[].mask.counts"]
        self.assertEqual((counts_field["kind"], counts_field["observed_frames"],
                          counts_field["gap"]), ("non_enum", 1, False))
        for field in ("box.x_min", "box.y_min", "box.x_max", "box.y_max",
                      "mask.width", "mask.height"):
            observed = targeted["fields"][f"combat_effects.creeps[].{field}"]
            self.assertEqual((observed["observed_frames"], observed["gap"]), (1, False))
        self.assertTrue(any(
            item["field"] == "combat_effects.creeps[].mask.counts"
            for item in gap_summary["training_gaps"]["non_enum"]))
        self.assertTrue(any(
            item["field"] == "combat_effects.creeps[].mask.counts"
            for item in gap_summary["targeted_hits_without_train"]["non_enum"]))
        self.assertTrue(any(
            item["field"] == "combat_effects.creeps[].kind" and item["value"] == "red"
            for item in gap_summary["targeted_hits_without_train"]["enum"]))

        before = deepcopy(obs.summary())
        invalid = deepcopy(outcome)
        invalid["leaves"].pop(next(iter(invalid["leaves"])))
        with self.assertRaises(ValueError):
            obs.add({"TG-8D-CREEP": invalid})
        self.assertEqual(obs.summary(), before)
        invalid = deepcopy(outcome)
        kind_pointer = next(pointer for pointer in invalid["leaves"]
                            if pointer.endswith("/kind"))
        invalid["leaves"][kind_pointer]["rule_id"] = "AL-ENU-02"
        invalid.pop("label_sha256")
        with self.assertRaisesRegex(ValueError, "wrong rule_id"):
            obs.add({"TG-8D-CREEP": invalid})
        self.assertEqual(obs.summary(), before)
        obs.add({"TG-8D-CREEP": outcome})
        recovered = obs.summary()["fields"]
        self.assertEqual(recovered["combat_effects.creeps[].kind"]
                         ["observed_state_counts"], {"VALUE": 4, "NA": 0, "UNK": 0})
        self.assertEqual(recovered["combat_effects.creeps[].mask.counts"]
                         ["observed_state_counts"], {"VALUE": counts * 2, "NA": 0, "UNK": 0})

        gap_before = deepcopy(gaps.summary())
        invalid = deepcopy(outcome)
        counts_pointer = next(pointer for pointer in invalid["leaves"]
                              if "/mask/counts/" in pointer)
        invalid["leaves"][counts_pointer]["rule_id"] = "AL-ENU-02"
        invalid.pop("label_sha256")
        with self.assertRaisesRegex(ValueError, "wrong rule_id"):
            gaps.add({"TG-8D-CREEP": invalid}, split="train")
        self.assertEqual(gaps.summary(), gap_before)
        gaps.add({"TG-8D-CREEP": outcome}, split="train")
        train = gaps.summary()["splits"]["train"]
        self.assertEqual(train["frames"], 1)
        self.assertEqual(train["fields"]["combat_effects.creeps[].kind"]["observed_frames"], 1)
        self.assertEqual(train["fields"]["combat_effects.creeps[].mask.counts"]
                         ["observed_frames"], 1)


_INDICATOR_BOXES = (
    (557, 339, 611, 375),
    (551, 337, 615, 377),
    (245, 339, 299, 375),
    (239, 337, 303, 377),
)
_SHADOW_BOXES = (
    (528, 348, 648, 396),
    (524, 346, 652, 398),
    (520, 344, 654, 400),
    (212, 346, 340, 398),
)


def _indicator_proof(box):
    proof = _proof()
    proof["world"]["indicator"] = [box]
    return proof


def _shadow_proof(box):
    proof = _proof()
    proof["world"]["landing_shadows"] = [box]
    return proof


class _IndicatorTests(TestCase):
    def test_measured_static_targets_support_joint_b_and_8f_labels(self):
        for box in _INDICATOR_BOXES:
            proof = _indicator_proof(box)
            rules = world_rules(Mock(return_value=proof))
            b = rules["TG-B-WORLD"].new_labeler()(None, None)
            f = rules["TG-8F-INDICATOR"].new_labeler()(None, None)
            expected_box = {
                "x_min": box[0] / 854,
                "y_min": box[1] / 480,
                "x_max": box[2] / 854,
                "y_max": box[3] / 480,
            }
            with self.subTest(box=box):
                self.assertEqual(
                    b.labels["world"]["indicator"], [{"box": expected_box}])
                self.assertEqual(b.leaves["/world/indicator/0/box/x_min"],
                                 LeafConclusion("VALUE", "AL-RPL-03"))
                self.assertEqual(
                    f.labels,
                    {"combat_effects": {"indicators": [{
                        "kind": "target",
                        "box": b.labels["world"]["indicator"][0]["box"],
                        "start": None,
                        "end": None,
                    }]}},
                )
                base = "/combat_effects/indicators/0"
                self.assertEqual(f.leaves[f"{base}/kind"],
                                 LeafConclusion("VALUE", "AL-IND-01"))
                for edge in expected_box:
                    self.assertEqual(f.leaves[f"{base}/box/{edge}"],
                                     LeafConclusion("VALUE", "AL-IND-01"))
                for field in ("start", "end"):
                    leaf = f.leaves[f"{base}/{field}"]
                    self.assertEqual((leaf.state, leaf.rule_id), ("NA", "AL-IND-01"))
                    self.assertTrue(leaf.reason and leaf.reason.strip())
                validate_labels(f, frozenset(f.leaves))
                validate_labels(b, frozenset(b.leaves))
                self.assertEqual(rules["TG-B-WORLD"].validator(
                    None, None, deepcopy(b)), frozenset(b.leaves))
                self.assertEqual(rules["TG-8F-INDICATOR"].validator(
                    None, None, deepcopy(f)), frozenset(f.leaves))
                recovered = basic_world.expected_labels("TG-8F-INDICATOR", b.labels)
                self.assertEqual(canonical(recovered.labels), canonical(f.labels))
                self.assertEqual(recovered.leaves, f.leaves)
                lanes = basic_world.detector_boxes(b.labels)
                self.assertEqual(lanes["indicator"], [box])
                self.assertEqual(basic_world.detector_load(b.labels),
                                 world_load(proof["world"]))
                self.assertEqual(basic_world._recover_proof(b.labels)[0]["indicator"], [box])

    def test_empty_indicator_labels_and_expected_labels_are_unchanged(self):
        proof = _proof()
        rules = world_rules(Mock(return_value=proof))
        b = rules["TG-B-WORLD"].new_labeler()(None, None)
        f = rules["TG-8F-INDICATOR"].new_labeler()(None, None)
        self.assertEqual(f.labels, {"combat_effects": {"indicators": []}})
        self.assertEqual(f.leaves, {
            "/combat_effects/indicators": LeafConclusion("VALUE", "AL-IND-01")})
        self.assertEqual(b.labels["world"]["indicator"], [])
        recovered = basic_world.expected_labels("TG-8F-INDICATOR", b.labels)
        self.assertEqual(canonical(recovered.labels), canonical(f.labels))
        self.assertEqual(recovered.leaves, f.leaves)
        self.assertEqual(basic_world.detector_boxes(b.labels)["indicator"], [])

    def test_indicator_only_accepts_measured_boxes_with_standard_player_and_empty_lanes(self):
        for box in ((557, 339, 611, 376), (552, 337, 615, 377),
                    (246, 339, 299, 375), (238, 337, 303, 377),
                    (100, 100, 200, 102)):
            with self.subTest(box=box), self.assertRaises(ReplayError):
                world_rules(Mock(return_value=_indicator_proof(box)))[
                    "TG-B-WORLD"].new_labeler()(None, None)
        first = _INDICATOR_BOXES[0]
        for boxes in ([first, _INDICATOR_BOXES[1]], [first, first]):
            proof = _proof()
            proof["world"]["indicator"] = list(boxes)
            with self.subTest(boxes=boxes), self.assertRaises(ReplayError):
                world_rules(Mock(return_value=proof))[
                    "TG-8F-INDICATOR"].new_labeler()(None, None)
        for player in ((399, 308, 455, 373), (100, 100, 164, 166)):
            proof = _indicator_proof(first)
            proof["world"]["player"] = [player]
            with self.subTest(player=player), self.assertRaises(ReplayError):
                world_rules(Mock(return_value=proof))[
                    "TG-B-WORLD"].new_labeler()(None, None)
        for lane, box in (("projectile", (405, 149, 429, 173)),
                          ("landing_shadows", (399, 308, 455, 374)),
                          ("pedestal_item", (250, 103, 304, 199))):
            proof = _indicator_proof(first)
            proof["world"][lane] = [box]
            for task in ("TG-B-WORLD", "TG-8F-INDICATOR"):
                with self.subTest(lane=lane, task=task), self.assertRaises(ReplayError):
                    world_rules(Mock(return_value=proof))[task].new_labeler()(None, None)
        proof = _single_creep_proof("red", (100, 100, 104, 104))
        proof["world"]["indicator"] = [first]
        for task in ("TG-B-WORLD", "TG-8F-INDICATOR"):
            with self.subTest(lane="creeps", task=task), self.assertRaises(ReplayError):
                world_rules(Mock(return_value=proof))[task].new_labeler()(None, None)

    def test_indicator_recovery_and_detector_roundtrip_reject_tampering_and_lines(self):
        proof = _indicator_proof(_INDICATOR_BOXES[0])
        rules = world_rules(Mock(return_value=proof))
        b = rules["TG-B-WORLD"].new_labeler()(None, None)
        f = rules["TG-8F-INDICATOR"].new_labeler()(None, None)

        tampered = deepcopy(f)
        tampered.labels["combat_effects"]["indicators"][0]["kind"] = "line"
        with self.assertRaises(ReplayError):
            rules["TG-8F-INDICATOR"].validator(None, None, tampered)
        tampered = deepcopy(f)
        tampered.labels["combat_effects"]["indicators"][0]["start"] = {
            "x": 0.1, "y": 0.2}
        with self.assertRaises(ReplayError):
            rules["TG-8F-INDICATOR"].validator(None, None, tampered)

        shifted = deepcopy(b.labels)
        shifted["world"]["indicator"][0]["box"]["x_min"] -= 1 / 854
        for callback in (basic_world.detector_boxes, basic_world.detector_load):
            with self.subTest(callback=callback.__name__), self.assertRaises(ValueError):
                callback(shifted)
        mixed = deepcopy(b.labels)
        mixed["world"]["projectile"] = [{
            "box": {"x_min": 405 / 854, "y_min": 149 / 480,
                    "x_max": 429 / 854, "y_max": 173 / 480}}]
        for callback in (basic_world.detector_boxes, basic_world.detector_load):
            with self.subTest(mixed=callback.__name__), self.assertRaises(ValueError):
                callback(mixed)
        with self.assertRaises(ValueError):
            basic_world.expected_labels("TG-8F-INDICATOR", mixed)

        rounded = deepcopy(b.labels)
        rounded["world"]["indicator"][0]["box"]["x_min"] -= 1e-7
        for callback in (basic_world.detector_boxes, basic_world.detector_load):
            with self.subTest(rounded=callback.__name__), self.assertRaises(ValueError):
                callback(rounded)


class _ShadowTests(TestCase):
    def test_measured_shadow_targets_support_joint_b_and_8e_labels(self):
        for box in _SHADOW_BOXES:
            proof = _shadow_proof(box)
            rules = world_rules(Mock(return_value=proof))
            b = rules["TG-B-WORLD"].new_labeler()(None, None)
            e = rules["TG-8E-SHADOW"].new_labeler()(None, None)
            expected_box = {
                "x_min": box[0] / 854,
                "y_min": box[1] / 480,
                "x_max": box[2] / 854,
                "y_max": box[3] / 480,
            }
            with self.subTest(box=box):
                self.assertEqual(
                    b.labels["world"]["landing_shadows"], [{"box": expected_box}])
                self.assertEqual(
                    {path: leaf for path, leaf in b.leaves.items()
                     if path.startswith("/world/landing_shadows")},
                    {f"/world/landing_shadows/0/box/{edge}":
                     LeafConclusion("VALUE", "AL-RPL-03") for edge in expected_box},
                )
                self.assertEqual(
                    e.labels,
                    {"combat_effects": {"landing_shadows": [{"box": expected_box}]}},
                )
                base = "/combat_effects/landing_shadows/0"
                self.assertEqual(
                    e.leaves,
                    {f"{base}/box/{edge}": LeafConclusion("VALUE", "AL-FX-05")
                     for edge in expected_box},
                )
                validate_labels(b, frozenset(b.leaves))
                validate_labels(e, frozenset(e.leaves))
                self.assertEqual(rules["TG-B-WORLD"].validator(
                    None, None, deepcopy(b)), frozenset(b.leaves))
                self.assertEqual(rules["TG-8E-SHADOW"].validator(
                    None, None, deepcopy(e)), frozenset(e.leaves))
                for task, expected in (("TG-B-WORLD", b), ("TG-8E-SHADOW", e)):
                    recovered = basic_world.expected_labels(task, b.labels)
                    self.assertEqual(canonical(recovered.labels), canonical(expected.labels))
                    self.assertEqual(recovered.leaves, expected.leaves)
                lanes = basic_world.detector_boxes(b.labels)
                self.assertEqual(lanes["landing_shadows"], [box])
                self.assertEqual(basic_world.detector_load(b.labels),
                                 world_load(proof["world"]))
                self.assertEqual(
                    basic_world._recover_proof(b.labels)[0]["landing_shadows"], [box])

    def test_empty_shadow_labels_and_expected_labels_are_unchanged(self):
        proof = _proof()
        rules = world_rules(Mock(return_value=proof))
        b = rules["TG-B-WORLD"].new_labeler()(None, None)
        e = rules["TG-8E-SHADOW"].new_labeler()(None, None)
        self.assertEqual(b.labels["world"]["landing_shadows"], [])
        self.assertEqual(b.leaves["/world/landing_shadows"],
                         LeafConclusion("VALUE", "AL-ENU-02"))
        self.assertEqual(e.labels, {"combat_effects": {"landing_shadows": []}})
        self.assertEqual(e.leaves, {
            "/combat_effects/landing_shadows": LeafConclusion("VALUE", "AL-FX-05")})
        for task, expected in (("TG-B-WORLD", b), ("TG-8E-SHADOW", e)):
            recovered = basic_world.expected_labels(task, b.labels)
            self.assertEqual(canonical(recovered.labels), canonical(expected.labels))
            self.assertEqual(recovered.leaves, expected.leaves)
        self.assertEqual(basic_world.detector_boxes(b.labels)["landing_shadows"], [])

    def test_shadow_only_accepts_measured_boxes_with_standard_player_and_empty_lanes(self):
        for box in (
            (527, 348, 648, 396),
            (528, 347, 648, 396),
            (528, 348, 647, 396),
            (528, 348, 648, 395),
            (520, 344, 654, 399),
            (212, 346, 340, 397),
            (399, 308, 455, 374),
            (528.0, 348, 648, 396),
            (528, 348, 648, 396.0),
            (528, 348, 648, True),
            [528, 348, 648, 396],
            ("528", 348, 648, 396),
        ):
            proof = _shadow_proof(box)
            for task in ("TG-B-WORLD", "TG-8E-SHADOW"):
                with self.subTest(box=box, task=task), self.assertRaises(ReplayError):
                    world_rules(Mock(return_value=proof))[task].new_labeler()(None, None)
        first = _SHADOW_BOXES[0]
        for boxes in ([first, first], [first, _SHADOW_BOXES[1]], (first,)):
            proof = _shadow_proof(first)
            proof["world"]["landing_shadows"] = list(boxes) if type(boxes) is not tuple else boxes
            for task in ("TG-B-WORLD", "TG-8E-SHADOW"):
                with self.subTest(boxes=boxes, task=task), self.assertRaises(ReplayError):
                    world_rules(Mock(return_value=proof))[task].new_labeler()(None, None)
        for player in ([(399, 308, 455, 373)], [(100, 100, 164, 166)],
                       [], [(399, 308, 455, 374)] * 2):
            proof = _shadow_proof(first)
            proof["world"]["player"] = player
            for task in ("TG-B-WORLD", "TG-8E-SHADOW"):
                with self.subTest(player=player, task=task), self.assertRaises(ReplayError):
                    world_rules(Mock(return_value=proof))[task].new_labeler()(None, None)
        for lane, box in (("projectile", (405, 149, 429, 173)),
                          ("bomb", (405, 149, 429, 173)),
                          ("indicator", _INDICATOR_BOXES[0]),
                          ("creeps", (100, 100, 104, 104)),
                          ("pedestal_item", (250, 103, 304, 199)),
                          ("obstacle", (89, 58, 100, 70))):
            proof = _shadow_proof(first)
            proof["world"][lane] = [box]
            for task in ("TG-B-WORLD", "TG-8E-SHADOW"):
                with self.subTest(lane=lane, task=task), self.assertRaises(ReplayError):
                    world_rules(Mock(return_value=proof))[task].new_labeler()(None, None)

    def test_shadow_expected_labels_and_detector_reject_geometry_mixed_and_forged_truth(self):
        proof = _shadow_proof(_SHADOW_BOXES[0])
        b = world_rules(Mock(return_value=proof))["TG-B-WORLD"].new_labeler()(None, None)

        def rejected(mutate):
            labels = deepcopy(b.labels)
            mutate(labels)
            with self.assertRaises(ValueError):
                basic_world.expected_labels("TG-8E-SHADOW", labels)
            for callback in (basic_world.detector_boxes, basic_world.detector_load):
                with self.subTest(callback=callback.__name__), self.assertRaises(ValueError):
                    callback(labels)

        rejected(lambda labels: labels["world"]["landing_shadows"][0]["box"].update(
            x_min=527 / 854))
        rejected(lambda labels: labels["world"]["landing_shadows"][0]["box"].update(
            x_min=labels["world"]["landing_shadows"][0]["box"]["x_min"] - 1e-7))
        rejected(lambda labels: labels["world"]["landing_shadows"][0]["box"].update(
            x_min=True))
        rejected(lambda labels: labels["world"]["landing_shadows"][0]["box"].update(
            x_min=str(528 / 854)))
        rejected(lambda labels: labels["world"]["landing_shadows"][0]["box"].update(extra=0))
        rejected(lambda labels: labels["world"]["landing_shadows"][0].update(extra=False))
        rejected(lambda labels: labels.update(extra=False))
        rejected(lambda labels: labels["world"].update(landing_shadows=[True]))
        rejected(lambda labels: labels["world"].update(projectile=[{
            "box": {"x_min": 405 / 854, "y_min": 149 / 480,
                    "x_max": 429 / 854, "y_max": 173 / 480}}]))
        rejected(lambda labels: labels["world"].update(player=[{
            "box": {"x_min": 399 / 854, "y_min": 308 / 480,
                    "x_max": 455 / 854, "y_max": 373 / 480}}]))
        rejected(lambda labels: labels["world"].pop("landing_shadows"))
