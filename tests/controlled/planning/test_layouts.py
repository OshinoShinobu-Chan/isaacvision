import unittest
from collections import Counter
from copy import deepcopy
from hashlib import sha256

from isaacvision.controlled.capture.game import parse_controls
from isaacvision.controlled.planning.layouts import layout_requests
from isaacvision.controlled.planning.recipe import _episode, _room_scene, _seed


def _row(index, points, *, shape=1, room_type=1, selected=False, addressable=True,
         split="train", layout=None):
    layout_key = index if layout is None else layout
    return {
        "file": "01.basement.stb", "index": index, "type": room_type, "variant": index,
        "subtype": 0, "layout_sha256": sha256(str(layout_key).encode()).hexdigest(),
        "record_sha256": sha256(str(index).encode()).hexdigest(), "reason": "fixture",
        "shape": shape, "selected": selected, "split": split,
        **({"destination": {"config_stage_id": 1, "stage": "1", "room": f"d.{index}"}}
           if addressable else {}),
        "spawn_points": [
            {"x": x, "y": 1, "candidates": [
                {"type": kind, "variant": variant, "subtype": subtype, "weight": 1.0}
                for kind, variant, subtype in choices
            ]}
            for x, choices in points
        ],
    }


def _coverage(report):
    return {tuple(entry["triple"]): entry for entry in report["triple_coverage"]}


class _LayoutRequestsTests(unittest.TestCase):
    def test_rarity_and_augmenting_pack_respect_choices_and_duplicate_triples(self):
        a, b, c, d = (42, 1, 9), (42, 2, 9), (42, 2, 10), (1000, 12, 0)
        shared = _row(1, [(0, [a, a, b]), (1, [a, c]), (2, [d, d]), (3, [d])])
        alternatives = [_row(i, [(0, [c]), (1, [d])]) for i in (2, 3)]
        inventory = {"rooms": [*alternatives, shared]}
        requests, report = layout_requests(inventory, 17, repetitions=1)
        self.assertEqual(len(requests), 2)
        self.assertIs(requests[0]["row"], shared)
        self.assertEqual(report["request_triples"], [
            [list(x) for x in (a, b, d)], [list(c)],
        ])
        coverage = _coverage(report)
        self.assertEqual([coverage[t]["templates"] for t in (a, b, c, d)], [1, 1, 3, 3])
        self.assertEqual([coverage[t]["scheduled"] for t in (a, b, c, d)], [1, 1, 1, 1])

    def test_shared_layout_budget_leaves_fair_explicit_shortfalls(self):
        a, b = (3, 2, 1), (3, 2, 2)
        # Coincident records get a single planning slot even if each lists
        # only one candidate. Aliases of a raw layout share the budget.
        points = [(0, [a]), (0, [b])]
        unselected = _row(1, points, shape=8, layout="shared", split="val")
        selected = _row(2, points, shape=8, layout="shared", split="val", selected=True)
        requests, report = layout_requests({"rooms": [unselected, selected]}, 11)
        self.assertEqual(len(requests), 16)
        self.assertTrue(all(r["row"] is selected for r in requests))
        self.assertEqual(Counter(tuple(p[0]) for p in report["request_triples"]), {a: 8, b: 8})
        for entry in _coverage(report).values():
            self.assertEqual([entry[k] for k in (
                "templates", "addressable_templates", "addressable_layouts",
                "baseline_templates", "goal", "scheduled", "shortfall", "status",
            )], [2, 2, 1, 1, 16, 8, 8, "layout_limit"])

    def test_gaps_and_exclusions_are_reported_without_training_claims(self):
        a, b, c, d = (4, 7, 0), (5, 100, 1), (8, 0, 0), (999, 0, 42)
        addressed = _row(1, [(0, [a])], split="test")
        gap = _row(2, [(0, [a]), (1, [b])], selected=True, addressable=False)
        gap["load_gap"] = "missing_matching_stage_path"
        targeted = _row(3, [(0, [a, c])], room_type=25, split="targeted", selected=True)
        target_alias = _row(4, [(0, [c])], room_type=26)
        greed = _row(5, [(0, [d])])
        greed["greedy"] = True
        inventory = {"rooms": [addressed, gap, targeted, target_alias, greed]}
        original = deepcopy(inventory)
        requests, report = layout_requests(inventory, 19, repetitions=2)
        self.assertEqual(inventory, original)
        self.assertTrue(all(r["row"] is addressed for r in requests))
        self.assertEqual([r["commands"] for r in requests], [[], ["curse 1"]])
        self.assertEqual([r["tick"] for r in requests], [0, 3])
        self.assertEqual(report["status"], "planned_candidates_only")
        self.assertFalse(report["training_eligible"])
        self.assertEqual([(r["index"], r["reason"]) for r in report["unaddressable"]],
                         [(2, "missing_matching_stage_path")])
        self.assertEqual([(r["index"], r["reason"]) for r in report["excluded"]],
                         [(3, "targeted_only"), (4, "targeted_only"), (5, "greed_mode")])
        coverage = _coverage(report)
        self.assertEqual(coverage[a]["templates"], 3)
        self.assertEqual(coverage[a]["scheduled"], 2)
        self.assertEqual(coverage[a]["baseline_templates"], 0)
        self.assertEqual(coverage[b]["unaddressable_templates"], 1)
        self.assertEqual((coverage[b]["status"], coverage[b]["shortfall"]), ("no_destination", 2))
        for triple in (c, d):
            self.assertEqual((coverage[triple]["status"], coverage[triple]["goal"]),
                             ("excluded_only", 0))

    def test_scene_contract_view_bounds_and_reproducibility(self):
        rows = [
            _row(shape, [(1, [(shape, 1, 1)])], shape=shape, selected=True, split="val")
            for shape in range(1, 13)
        ]
        seed = 173
        requests, report = layout_requests({"rooms": rows}, seed)
        self.assertEqual((requests, report), layout_requests({"rooms": list(reversed(rows))}, seed))
        self.assertEqual(len(requests), 12 * 16)
        views, curses, times, seeds = {}, {}, {}, set()
        for i, request in enumerate(requests):
            self.assertEqual(request.keys(), {"row", "commands", "tick", "tags"})
            row = request["row"]
            shape = row["shape"]
            self.assertIs(row, rows[shape-1])
            self.assertLessEqual(len(request["tags"]), 8)
            controls = parse_controls(request["commands"])
            self.assertLessEqual(controls.keys(), {"view", "curse"})
            if "view" in controls:
                self.assertGreaterEqual(request["tick"], 30)
                views.setdefault(shape, set()).add(controls["view"])
            curses.setdefault(shape, set()).add(controls["curse"])
            times.setdefault(shape, set()).add(request["tick"])
            game_seed = _seed(seed, "layouts", i)
            seeds.add(game_seed)
            scene = _room_scene(row, game_seed, request["tick"], request["commands"])
            self.assertEqual(_episode(i, scene, request["tags"], row)["split"], "validation")
        self.assertEqual(len(seeds), len(requests))
        self.assertEqual(views, {shape: set(range(n)) for shape, n in enumerate(
            (0, 1, 1, 1, 2, 2, 2, 2, 4, 3, 3, 3, 3)) if n > 1})
        self.assertTrue(all(values == {0, 1, 4, 8, 32} for values in curses.values()))
        self.assertTrue(all(len(values) == 16 for values in times.values()))

    def test_empty_and_invalid_goals(self):
        row = _row(1, [(0, [(1, 2, 3)])])
        requests, report = layout_requests({"rooms": [row]}, 11, repetitions=0)
        self.assertEqual(requests, [])
        self.assertEqual(report["request_triples"], [])
        self.assertEqual(report["triple_coverage"][0]["scheduled"], 0)
        self.assertEqual(report["triple_coverage"][0]["status"], "not_requested")
        requests, report = layout_requests({"rooms": []}, -9)
        self.assertEqual(requests, [])
        self.assertEqual(report["triple_coverage"], [])
        for seed, repetitions in ((True, 1), (1, True), (1, -1), (1, 17)):
            with self.subTest(seed=seed, repetitions=repetitions), self.assertRaises(ValueError):
                layout_requests({"rooms": []}, seed, repetitions=repetitions)

    def test_rejects_shared_digest_with_divergent_split_or_points(self):
        points = [(0, [(1, 2, 3)])]
        original = _row(1, points, layout="shared")
        for other in (_row(2, points, layout="shared", split="test"),
                      _row(2, [(1, [(1, 2, 3)])], layout="shared")):
            with self.subTest(other=other), self.assertRaisesRegex(ValueError, "inconsistent"):
                layout_requests({"rooms": [original, other]}, 11)
