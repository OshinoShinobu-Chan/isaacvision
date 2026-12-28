"""Task outcome statistics validation and aggregation, without certification."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from isaacvision.controlled.review import task_stats
from isaacvision.controlled.review.task_stats import TaskStats
from isaacvision.dataset.replay import (
    LeafConclusion,
    ReplayError,
    TaskLabels,
    validate_labels,
)

SCREEN = "TG-1-SCREEN"
RESOURCES = "TG-2E-RESOURCES"
TASKS = (SCREEN, RESOURCES)


def _checked(labels, leaves, *, digest=True):
    converted = {
        pointer: LeafConclusion(item["state"], item["rule_id"], item.get("reason"))
        for pointer, item in leaves.items()
    }
    label_digest = validate_labels(TaskLabels(labels, converted), frozenset(leaves))
    result = {"status": "checked", "labels": labels, "leaves": leaves,
              "replay_sha256": "a" * 64}
    if digest:
        result["label_sha256"] = label_digest
    return result


def _screen(playable=True):
    return _checked(
        {"screen": {"playable": playable}},
        {"/screen/playable": {"state": "VALUE", "rule_id": "AL-SCR-01", "reason": None}},
    )


def _resource(labels=None, leaves=None):
    labels = labels or {
        "hud": {
            "passive_items": None,
            "resources": {"bombs": 7, "coins": 98, "golden_bomb": None},
        }
    }
    leaves = leaves or {
        "/hud/passive_items": {"state": "NA", "rule_id": "AL-HUD-05", "reason": "none"},
        "/hud/resources/bombs": {"state": "VALUE", "rule_id": "AL-HUD-08", "reason": None},
        "/hud/resources/coins": {"state": "VALUE", "rule_id": "AL-HUD-08", "reason": None},
        "/hud/resources/golden_bomb": {"state": "UNK", "rule_id": "AL-HUD-05", "reason": "covered"},
    }
    return _checked(labels, leaves)


class _TaskStatsTests(TestCase):
    def test_initial_summary_has_zero_status_and_no_fabricated_leaves(self):
        stats = TaskStats(TASKS)
        self.assertEqual(stats.summary(), {
            task: {"checked": 0, "blocked": 0, "rejected": 0, "by_rule": {}, "leaves": {}}
            for task in TASKS
        })
        snapshot = stats.summary()
        snapshot[SCREEN]["checked"] = 99
        snapshot[SCREEN]["leaves"]["/x"] = {"VALUE": 1}
        self.assertEqual(stats.summary()[SCREEN]["checked"], 0)
        self.assertEqual(stats.summary()[SCREEN]["leaves"], {})
        self.assertNotIn("training_eligible", stats.summary())

    def test_checked_leaves_keep_three_states_with_zero_counts(self):
        stats = TaskStats(TASKS)
        stats.add({SCREEN: _screen(), RESOURCES: _resource()})
        summary = stats.summary()
        self.assertEqual(summary[SCREEN]["checked"], 1)
        self.assertEqual(summary[SCREEN]["leaves"], {
            "/screen/playable": {"VALUE": 1, "NA": 0, "UNK": 0},
        })
        self.assertEqual(summary[RESOURCES]["leaves"]["/hud/passive_items"],
                         {"VALUE": 0, "NA": 1, "UNK": 0})
        self.assertEqual(summary[RESOURCES]["leaves"]["/hud/resources/golden_bomb"],
                         {"VALUE": 0, "NA": 0, "UNK": 1})
        self.assertEqual(summary[RESOURCES]["by_rule"], {})

    def test_array_indices_aggregate_but_escaped_and_numeric_keys_stay_distinct(self):
        labels = {
            "items": [
                {"value": 1, "a/b~c": 2},
                {"value": 3, "a/b~c": 4},
            ],
            "map": {"0": None, "~1": None, "0~1": None},
        }
        leaves = {
            "/items/0/value": {"state": "VALUE", "rule_id": "AL-X-01", "reason": None},
            "/items/1/value": {"state": "VALUE", "rule_id": "AL-X-01", "reason": None},
            "/items/0/a~1b~0c": {"state": "VALUE", "rule_id": "AL-X-01", "reason": None},
            "/items/1/a~1b~0c": {"state": "VALUE", "rule_id": "AL-X-01", "reason": None},
            "/map/0": {"state": "NA", "rule_id": "AL-X-01", "reason": "not applicable"},
            "/map/~01": {"state": "NA", "rule_id": "AL-X-01", "reason": "not applicable"},
            "/map/0~01": {"state": "UNK", "rule_id": "AL-X-01", "reason": "cannot tell"},
        }
        stats = TaskStats(TASKS)
        stats.add({SCREEN: _screen(), RESOURCES: _checked(labels, leaves)})
        result = stats.summary()[RESOURCES]["leaves"]
        self.assertEqual(set(result), {
            "/items/[]/value", "/items/[]/a~1b~0c", "/map/0", "/map/~01", "/map/0~01",
        })
        self.assertEqual(result["/items/[]/value"], {"VALUE": 2, "NA": 0, "UNK": 0})
        self.assertEqual(result["/items/[]/a~1b~0c"], {"VALUE": 2, "NA": 0, "UNK": 0})
        self.assertEqual(result["/map/0"], {"VALUE": 0, "NA": 1, "UNK": 0})
        self.assertEqual(result["/map/~01"], {"VALUE": 0, "NA": 1, "UNK": 0})
        self.assertEqual(result["/map/0~01"], {"VALUE": 0, "NA": 0, "UNK": 1})

    def test_shared_structural_pointer_preserves_dotted_and_bracketed_keys(self):
        labels = {
            "a.b": {"x": 1},
            "a": {"b": {"x": 2}},
            "keys": {"[]": 3, "~": 4, "/": 5, "0": 6},
            "items": [{"v": 7}, {"v": 8}],
        }
        leaves = {
            "/a.b/x": {"state": "VALUE", "rule_id": "AL-X-01", "reason": None},
            "/a/b/x": {"state": "VALUE", "rule_id": "AL-X-01", "reason": None},
            "/keys/[]": {"state": "VALUE", "rule_id": "AL-X-01", "reason": None},
            "/keys/~0": {"state": "VALUE", "rule_id": "AL-X-01", "reason": None},
            "/keys/~1": {"state": "VALUE", "rule_id": "AL-X-01", "reason": None},
            "/keys/0": {"state": "VALUE", "rule_id": "AL-X-01", "reason": None},
            "/items/0/v": {"state": "VALUE", "rule_id": "AL-X-01", "reason": None},
            "/items/1/v": {"state": "VALUE", "rule_id": "AL-X-01", "reason": None},
        }
        stats = TaskStats(TASKS)
        stats.add({SCREEN: _screen(), RESOURCES: _checked(labels, leaves)})
        result = stats.summary()[RESOURCES]["leaves"]
        self.assertEqual(set(result), {
            "/a.b/x", "/a/b/x", "/keys/[]", "/keys/~0", "/keys/~1", "/keys/0",
            "/items/[]/v",
        })
        self.assertEqual(result["/a.b/x"], {"VALUE": 1, "NA": 0, "UNK": 0})
        self.assertEqual(result["/a/b/x"], {"VALUE": 1, "NA": 0, "UNK": 0})
        self.assertEqual(result["/keys/[]"], {"VALUE": 1, "NA": 0, "UNK": 0})
        self.assertEqual(result["/keys/~0"], {"VALUE": 1, "NA": 0, "UNK": 0})
        self.assertEqual(result["/keys/~1"], {"VALUE": 1, "NA": 0, "UNK": 0})
        self.assertEqual(result["/keys/0"], {"VALUE": 1, "NA": 0, "UNK": 0})
        self.assertEqual(result["/items/[]/v"], {"VALUE": 2, "NA": 0, "UNK": 0})

    def test_rejected_and_blocked_outcomes_accumulate_by_rule_without_leaves(self):
        stats = TaskStats(TASKS)
        stats.add({
            SCREEN: {"status": "rejected", "rule": "AL-SCR-01", "detail": "not playable"},
            RESOURCES: {"status": "blocked", "rule": "AL-SCR-01"},
        })
        summary = stats.summary()
        self.assertEqual(summary[SCREEN], {
            "checked": 0, "blocked": 0, "rejected": 1,
            "by_rule": {"AL-SCR-01": 1}, "leaves": {},
        })
        self.assertEqual(summary[RESOURCES], {
            "checked": 0, "blocked": 1, "rejected": 0,
            "by_rule": {"AL-SCR-01": 1}, "leaves": {},
        })
        stats.add({
            SCREEN: _screen(),
            RESOURCES: {"status": "rejected", "rule": "AL-HUD-08", "detail": "mismatch"},
        })
        summary = stats.summary()
        self.assertEqual(summary[SCREEN]["checked"], 1)
        self.assertEqual(summary[RESOURCES]["by_rule"], {
            "AL-SCR-01": 1, "AL-HUD-08": 1,
        })
        self.assertEqual(summary[RESOURCES]["leaves"], {})

    def test_task_tuple_and_screen_gate_are_strict(self):
        invalid = [
            (), ("TG-2E-RESOURCES",), (RESOURCES, SCREEN), (SCREEN, SCREEN),
            (SCREEN, "bad task"), (SCREEN, ""), "not-a-tuple",
        ]
        for tasks in invalid:
            with self.subTest(tasks=tasks), self.assertRaises(ValueError):
                TaskStats(tasks)
        too_many = (SCREEN,) + tuple(f"TG-X-{index:02d}" for index in range(65))
        with self.assertRaises(ValueError):
            TaskStats(too_many)
        stats = TaskStats(TASKS)
        with self.assertRaisesRegex(ValueError, "task set"):
            stats.add({SCREEN: _screen()})
        with self.assertRaisesRegex(ValueError, "task set"):
            stats.add({SCREEN: _screen(), RESOURCES: _resource(), "TG-X-01": _screen()})

    def test_blocked_rules_require_screen_rejection_and_screen_block_rule(self):
        checked_screen = _screen()
        valid_block = {"status": "blocked", "rule": "AL-SCR-01"}
        rejected_screen = {"status": "rejected", "rule": "AL-SCR-01", "detail": "no"}
        cases = [
            {SCREEN: checked_screen, RESOURCES: valid_block},
            {SCREEN: valid_block, RESOURCES: valid_block},
            {SCREEN: rejected_screen, RESOURCES: {"status": "blocked", "rule": "AL-HUD-05"}},
            {SCREEN: rejected_screen, RESOURCES: _resource()},
            {SCREEN: rejected_screen, RESOURCES: {
                "status": "rejected", "rule": "AL-HUD-05", "detail": "no"}},
        ]
        stats = TaskStats(TASKS)
        for outcome in cases:
            with self.subTest(outcome=outcome), self.assertRaises(ValueError):
                stats.add(outcome)
        self.assertEqual(stats.summary()[SCREEN]["checked"], 0)
        self.assertEqual(stats.summary()[RESOURCES]["leaves"], {})

    def test_invalid_rules_outcomes_and_extra_fields_are_rejected(self):
        stats = TaskStats(TASKS)
        valid_block = {"status": "blocked", "rule": "AL-SCR-01"}
        bad_returns = [
            {SCREEN: _screen(), RESOURCES: {"status": "rejected", "rule": "BAD", "detail": "x"}},
            {SCREEN: _screen(), RESOURCES: {"status": "rejected", "rule": "AL-X-1", "detail": "x"}},
            {SCREEN: _screen(), RESOURCES: {"status": "rejected", "rule": "AL-X-01", "detail": 1}},
            {SCREEN: _screen(), RESOURCES: {"status": "rejected", "rule": "AL-X-01", "extra": 1}},
            {SCREEN: _screen(), RESOURCES: {"status": "blocked", "rule": "AL-SCR-01", "detail": "x"}},
            {SCREEN: _screen(), RESOURCES: {"status": "unknown"}},
            {SCREEN: {"status": "rejected", "rule": "bad", "detail": "x"}, RESOURCES: valid_block},
            {SCREEN: {"status": "checked", "labels": {}, "leaves": {}}, RESOURCES: _resource()},
        ]
        for outcomes in bad_returns:
            with self.subTest(outcomes=outcomes), self.assertRaises(ValueError):
                stats.add(outcomes)
        self.assertEqual(stats.summary()[SCREEN]["checked"], 0)

    def test_fail_and_broken_leaf_structure_are_never_downgraded_to_null(self):
        stats = TaskStats(TASKS)
        base_labels = {"hud": {"resources": {"coins": None}}}
        bad_leaves = [
            {"/hud/resources/coins": {"state": "FAIL", "rule_id": "AL-HUD-08", "reason": "failed"}},
            {"/hud/resources/coins": {"state": "NA", "rule_id": "AL-HUD-08", "reason": None}},
            {"/hud/resources/coins": {"state": "VALUE", "rule_id": "AL-HUD-08", "reason": None}},
            {"/hud/resources/coins": {"state": "NA", "rule_id": "bad", "reason": "x"}},
            {"/hud/resources/missing": {"state": "NA", "rule_id": "AL-HUD-08", "reason": "x"}},
        ]
        for leaves in bad_leaves:
            with self.subTest(leaves=leaves), self.assertRaises((ReplayError, ValueError)):
                _checked(base_labels, leaves, digest=False)
        extra_leaf = {"/hud/resources/coins": {
            "state": "NA", "rule_id": "AL-HUD-08", "reason": "x", "extra": 1}}
        bad_outcomes = [
            *({"status": "checked", "labels": base_labels, "leaves": leaves,
               "replay_sha256": "a" * 64} for leaves in bad_leaves),
            {"status": "checked", "labels": base_labels, "leaves": extra_leaf,
             "replay_sha256": "a" * 64},
        ]
        for outcome in bad_outcomes:
            with self.subTest(outcome=outcome), self.assertRaises((ReplayError, ValueError)):
                stats.add({SCREEN: _screen(), RESOURCES: outcome})
            self.assertEqual(stats.summary()[SCREEN]["checked"], 0)
            self.assertEqual(stats.summary()[RESOURCES]["leaves"], {})
        with self.assertRaisesRegex(ReplayError, "AL-HUD-08"):
            stats.add({SCREEN: _screen(), RESOURCES: {
                "status": "checked", "labels": base_labels,
                "leaves": {"/hud/resources/coins": {
                    "state": "FAIL", "rule_id": "AL-HUD-08", "reason": "failed"}},
                "replay_sha256": "a" * 64,
            }})

    def test_negative_screen_is_a_checked_value_and_requires_blocked_children(self):
        stats = TaskStats(TASKS)
        block = {"status": "blocked", "rule": "AL-SCR-01"}
        stats.add({SCREEN: _screen(False), RESOURCES: block})
        counts = stats.summary()
        self.assertEqual(counts[SCREEN]["checked"], 1)
        self.assertEqual(counts[SCREEN]["leaves"]["/screen/playable"]["VALUE"], 1)
        self.assertEqual(counts[RESOURCES]["blocked"], 1)
        for value in (0, 1, "false"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                stats.add({SCREEN: _screen(value), RESOURCES: block})
        self.assertEqual(stats.summary(), counts)

    def test_screen_checked_requires_consistent_children_and_digest_matches(self):
        stats = TaskStats(TASKS)
        with self.assertRaisesRegex(ValueError, "screen"):
            stats.add({SCREEN: _screen(False), RESOURCES: _resource()})
        outcome = _resource()
        outcome["label_sha256"] = "0" * 64
        with self.assertRaisesRegex(ReplayError, "digest"):
            stats.add({SCREEN: _screen(), RESOURCES: outcome})
        self.assertEqual(stats.summary()[SCREEN]["checked"], 0)
        self.assertEqual(stats.summary()[RESOURCES]["checked"], 0)

    def test_invalid_frame_does_not_partially_update(self):
        stats = TaskStats(TASKS)
        stats.add({SCREEN: _screen(), RESOURCES: _resource()})
        before = deepcopy(stats.summary())
        with self.assertRaises((ReplayError, ValueError)):
            stats.add({
                SCREEN: _screen(),
                RESOURCES: {
                    "status": "checked",
                    "labels": {"hud": {"resources": {"coins": 5}}},
                    "leaves": {"/hud/resources/coins": {
                        "state": "VALUE", "rule_id": "bad", "reason": None}},
                    "replay_sha256": "a" * 64,
                },
            })
        self.assertEqual(stats.summary(), before)

    def test_bounded_memory_caps_reject_without_partial_update(self):
        stats = TaskStats(TASKS)
        stats.add({SCREEN: _screen(), RESOURCES: _resource()})
        before = deepcopy(stats.summary())
        with patch.object(task_stats, "_MAX_RULES", 0), \
                self.assertRaisesRegex(ValueError, "rule limit"):
            stats.add({
                SCREEN: _screen(),
                RESOURCES: {"status": "rejected", "rule": "AL-HUD-06", "detail": "x"},
            })
        with patch.object(task_stats, "_MAX_LEAVES", 3), \
                self.assertRaisesRegex(ValueError, "leaf limit"):
            stats.add({SCREEN: _screen(), RESOURCES: _resource()})
        with patch.object(task_stats, "_MAX_FRAMES", 1), \
                self.assertRaisesRegex(ValueError, "frame limit"):
            stats.add({SCREEN: _screen(), RESOURCES: _resource()})
        self.assertEqual(stats.summary(), before)
