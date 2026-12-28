"""Small synthetic tests for diagnostic spawn realization. No game files needed."""

import unittest
from copy import deepcopy

from isaacvision.controlled.review.realization import inspect_realization

_STATUSES = {
    "spawn_readback_conflict",
    "same_seed_ambiguity",
    "entity_changed_or_missing",
    "animation_missing",
    "untagged_primitive",
    "zero_contribution",
    "contributing_candidate",
}


def _entity(source, init_seed, triple=(5, 100, 1), animation="Idle"):
    return {
        "source": source,
        "type": triple[0],
        "variant": triple[1],
        "subtype": triple[2],
        "init_seed": init_seed,
        "animation": animation,
        "animation_frame": 0,
    }


def _spawned(init_seed, triple=(5, 100, 1)):
    return {
        "type": triple[0],
        "variant": triple[1],
        "subtype": triple[2],
        "init_seed": init_seed,
        "animation": "",
    }


def _case():
    scene = {"seed": 100, "commands": ["spawn 5.100.1 205 230"]}
    observations = {"seed": 100, "spawned": [_spawned(103)], "entities": [_entity(1, 103)]}
    draws = [{"id": "group-a", "source": 1}]
    groups = {"group-a": {"changed_rgb": 25}}
    return scene, observations, draws, groups


class _RealizationTests(unittest.TestCase):
    def test_delayed_readback_must_match_even_if_the_final_entity_is_missing(self):
        scene = {"seed": 100, "tick": 12, "stage": "3", "room": "d.170",
                 "expected": {"type": 1, "variant": 170, "shape": 1, "subtype": 0},
                 "commands": ["volley 1", "spawn 9.0.0 180 210 -1 2"]}
        shot = dict(_spawned(103, (9, 0, 0)), x=180., y=210., vx=-1., vy=2.)
        obs = {"seed": 100, "tick": 12, "volley_tick": 8, "volley_count": 1,
               "spawned": [shot], "entities": []}
        result = inspect_realization(scene, obs, [], {})
        self.assertEqual(result["requests"][0]["status"], "entity_changed_or_missing")
        for change in ({"volley_tick": 9}, {"spawned": [dict(shot, x=181.)]}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "volley"):
                inspect_realization(scene, obs | change, [], {})

    def test_contributing_candidate_uses_source_not_group_id_or_command(self):
        result = inspect_realization(*_case())
        self.assertEqual(result["format"], "iv-spawn-realization/1")
        self.assertTrue(result["diagnostic_only"])
        self.assertFalse(result["training_eligible"])
        self.assertEqual(set(result["counts"]), _STATUSES)
        self.assertEqual(result["counts"]["contributing_candidate"], 1)
        self.assertEqual(sum(result["counts"].values()), 1)
        self.assertEqual(result["requests"], [{
            "index": 0,
            "triple": [5, 100, 1],
            "candidate_group_ids": ["group-a"],
            "status": "contributing_candidate",
        }])

    def test_zero_contribution_untagged_and_animation_missing_are_distinct(self):
        scene, observations, draws, groups = _case()
        groups["group-a"]["changed_rgb"] = 0
        result = inspect_realization(scene, observations, draws, groups)
        self.assertEqual(result["requests"][0]["status"], "zero_contribution")
        self.assertEqual(result["requests"][0]["candidate_group_ids"], ["group-a"])

        result = inspect_realization(
            scene, observations, [{"id": "untagged", "source": None}],
            {"untagged": {"changed_rgb": 9}},
        )
        self.assertEqual(result["requests"][0]["status"], "untagged_primitive")
        self.assertEqual(result["requests"][0]["candidate_group_ids"], [])

        for animation in ("", "   ", None):
            observations = {"seed": 100, "spawned": [_spawned(103)],
                            "entities": [_entity(1, 103, animation=animation)]}
            result = inspect_realization(scene, observations, draws, groups)
            self.assertEqual(result["requests"][0]["status"], "animation_missing")
            self.assertEqual(result["requests"][0]["candidate_group_ids"], ["group-a"])
        for frame in (None, True, -1):
            observations["entities"][0].update(animation="Idle", animation_frame=frame)
            result = inspect_realization(scene, observations, draws, groups)
            self.assertEqual(result["requests"][0]["status"], "animation_missing")

    def test_spawn_readback_conflicts_are_per_request_statuses(self):
        scene, observations, draws, groups = _case()
        observations["spawned"] = [_spawned(103, triple=(9, 0, 0))]
        result = inspect_realization(scene, observations, draws, groups)
        self.assertEqual(result["requests"][0]["status"], "spawn_readback_conflict")
        self.assertEqual(result["requests"][0]["candidate_group_ids"], [])

        observations["spawned"] = [_spawned(104)]
        result = inspect_realization(scene, observations, draws, groups)
        self.assertEqual(result["requests"][0]["status"], "spawn_readback_conflict")

    def test_same_seed_ambiguity_changed_triple_and_disappearance(self):
        scene, observations, draws, groups = _case()
        observations["entities"] = [
            _entity(1, 103), _entity(2, 103),
        ]
        result = inspect_realization(scene, observations, [], {})
        self.assertEqual(result["requests"][0]["status"], "same_seed_ambiguity")
        self.assertEqual(result["requests"][0]["candidate_group_ids"], [])

        observations["entities"] = [_entity(1, 103, triple=(5, 100, 2))]
        result = inspect_realization(scene, observations, draws, groups)
        self.assertEqual(result["requests"][0]["status"], "entity_changed_or_missing")
        self.assertEqual(result["requests"][0]["candidate_group_ids"], [])

        observations["entities"] = []
        result = inspect_realization(scene, observations, [], {})
        self.assertEqual(result["requests"][0]["status"], "entity_changed_or_missing")

    def test_duplicate_triples_and_reordered_sources_follow_seed(self):
        scene = {
            "seed": 100,
            "commands": [
                "spawn 9.0.0 230 200 5 2",
                "spawn 9.0.0 410 205 -5 2",
            ],
        }
        observations = {
            "seed": 100,
            "spawned": [_spawned(103, (9, 0, 0)), _spawned(104, (9, 0, 0))],
            "entities": [
                _entity(1, 104, (9, 0, 0), "RegularTear6"),
                _entity(2, 103, (9, 0, 0), "RegularTear6"),
            ],
        }
        draws = [
            {"id": "zero", "source": 2},
            {"id": "live", "source": 1},
        ]
        groups = {"zero": {"changed_rgb": 0}, "live": {"changed_rgb": 7}}
        result = inspect_realization(scene, observations, draws, groups)
        self.assertEqual([r["triple"] for r in result["requests"]], [[9, 0, 0], [9, 0, 0]])
        self.assertEqual([r["status"] for r in result["requests"]],
                         ["zero_contribution", "contributing_candidate"])
        self.assertEqual([r["candidate_group_ids"] for r in result["requests"]],
                         [["zero"], ["live"]])

    def test_controls_do_not_consume_spawn_index_and_no_requests_is_valid(self):
        scene = {"seed": 100, "commands": ["render 1", "spawn 9.0.0 230 200 5 2"]}
        observations = {
            "seed": 100,
            "tick": 4,
            "spawned": [_spawned(103, (9, 0, 0))],
            "entities": [_entity(1, 103, (9, 0, 0), "RegularTear6")],
        }
        result = inspect_realization(
            scene, observations, [{"id": "g", "source": 1}], {"g": {"changed_rgb": 3}},
        )
        self.assertEqual(result["requests"][0]["index"], 0)
        self.assertEqual(result["requests"][0]["status"], "contributing_candidate")

        scene = {"seed": 100, "commands": ["render 2"]}
        observations = {"seed": 100, "spawned": [], "entities": []}
        result = inspect_realization(scene, observations, [], {})
        self.assertEqual(result["requests"], [])
        self.assertEqual(result["counts"], {status: 0 for status in _STATUSES})

    def test_multiple_groups_for_one_source_are_listed(self):
        scene, observations, _, _ = _case()
        draws = [{"id": "a", "source": 1}, {"id": "b", "source": 1}]
        result = inspect_realization(
            scene, observations, draws,
            {"a": {"changed_rgb": 0}, "b": {"changed_rgb": 4}},
        )
        self.assertEqual(result["requests"][0]["candidate_group_ids"], ["a", "b"])
        self.assertEqual(result["requests"][0]["status"], "contributing_candidate")

    def test_malformed_and_conflicting_inputs_are_rejected(self):
        mutations = []

        def add(mutator):
            args = deepcopy(_case())
            mutator(*args)
            mutations.append(args)

        add(lambda s, o, d, g: s.pop("seed"))
        add(lambda s, o, d, g: s.update(seed=True))
        add(lambda s, o, d, g: s.update(commands=["spawn 1.2.3 4 5"]))
        add(lambda s, o, d, g: s.update(commands=["render 1", "render 2"]))
        add(lambda s, o, d, g: s.update(commands=["spawn 5.100.1 5000 230"]))
        add(lambda s, o, d, g: s.update(tick=2))
        add(lambda s, o, d, g: o.update(seed=101))
        add(lambda s, o, d, g: (s.update(tick=2), o.update(tick=1)))
        add(lambda s, o, d, g: o.pop("spawned"))
        add(lambda s, o, d, g: o["spawned"].clear())
        add(lambda s, o, d, g: o["spawned"][0].pop("init_seed"))
        add(lambda s, o, d, g: o["entities"][0].pop("source"))
        add(lambda s, o, d, g: o["entities"][0].update(source=2))
        add(lambda s, o, d, g: o["entities"][0].update(animation=7))
        add(lambda s, o, d, g: o["entities"].append(_entity(1, 999)))
        add(lambda s, o, d, g: d.append({"id": "group-a", "source": 2}))
        add(lambda s, o, d, g: d[0].update(source=0))
        add(lambda s, o, d, g: d[0].pop("source"))
        add(lambda s, o, d, g: g["group-a"].pop("changed_rgb"))
        add(lambda s, o, d, g: g["group-a"].update(changed_rgb=-1))
        add(lambda s, o, d, g: g["group-a"].update(changed_rgb=True))
        add(lambda s, o, d, g: g.update({"extra": {"changed_rgb": 1}}))
        add(lambda s, o, d, g: g.pop("group-a"))

        for args in mutations:
            with self.subTest(args=args), self.assertRaises(ValueError):
                inspect_realization(*args)
