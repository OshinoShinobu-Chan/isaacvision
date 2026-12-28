"""Deduplicate full frames and crops without breaking same-domain three-view reuse."""

from collections import Counter
from contextlib import closing
from itertools import product
from unittest import TestCase

from isaacvision.dataset import coverage, index, reuse


def _record(i, crops, *, rgb=None, room="frame", origin="controlled", split="train",
            scope="test", conditions=()):
    uid = f"{origin}:{i}"
    rgb = i if rgb is None else rgb
    frame = {
        "origin": origin, "split": split, "layout": None, "session_id": uid, "run_id": uid,
        "source_sha256": f"{i:064x}", "backend_id": "test", "backend_version": "1",
        "environment_sha256": scope, "row": {
            "frame_uid": uid, "frame_id": 0, "bind_token": uid, "timestamp_ns": 1,
            "present_seq": 1, "width": 854, "height": 480,
        },
    }

    def item(view, subject, key, proof=()):
        return {"view": view, "subject": subject, "route": view, "conditions": list(proof),
                "input": index.sha256_digest(index.canonical_json([view, key])), "supervision": {"value": key}}

    items = [dict(item("B", "frame", rgb, conditions), route="world")]
    items[0]["supervision"] = {"labels": {"world": {lane: [] for lane in coverage.WORLD_LANES}}}
    if room is not None:
        items.append(dict(item("E", room, rgb), route="room"))
    items.extend(item(key[0], f"crop-{n}", key) for n, key in enumerate(crops))
    return {"frame": frame, "items": items}


def _choose(records):
    with closing(index._connect()) as db:
        for record in records:
            index._add(db, record)
        index._partition(db)
        return {(uid, n): (view, key, subset) for uid, n, view, key, subset in db.execute(
            "SELECT uid,n,view,input,subset FROM samples WHERE selected=1")}


def _parents(selected, views):
    return {uid for (uid, _), (view, _, _) in selected.items() if view in views}


class _ReuseTests(TestCase):
    def test_seven_full_frames_share_eight_identical_slots(self):
        records = [_record(i, [f"A{n}" for n in range(8)]) for i in range(7)]
        selected = _choose(records)
        self.assertEqual(len(selected), 22)
        self.assertEqual(len({x[1] for x in selected.values()}), 22)
        self.assertEqual(_parents(selected, "B"), _parents(selected, "A"))
        self.assertEqual(selected, _choose(reversed(records)))
        self.assertEqual(Counter(s for v, _, s in selected.values() if v == "A"),
                         {25: 2, 50: 2, 100: 4})

    def test_full_frame_duplicates_and_separate_local_references(self):
        records = [_record(i, ["D0", "A1", "A1"], rgb=i % 2) for i in range(12)]
        selected = _choose(records)
        self.assertEqual(len(selected), 6)
        self.assertEqual(_parents(selected, "B"), _parents(selected, "E"))
        self.assertEqual(_parents(selected, "B"), _parents(selected, "AD"))
        self.assertEqual(selected, _choose(records[::2] + records[1::2]))

    def test_human_duplicates_align_to_the_fixed_room_within_one_domain(self):
        records = [_record(i, ["A0"], rgb=0, origin="human") for i in (0, 1)]
        # Independent ranks put B and E on different parents for these UIDs.
        chosen = _choose(records)
        self.assertEqual(_parents(chosen, "E"), {"human:0"})
        self.assertEqual(_parents(chosen, "B"), _parents(chosen, "E"))
        self.assertEqual(_parents(chosen, "A"), _parents(chosen, "E"))
        self.assertEqual(chosen, _choose(reversed(records)))
        for different in ({"scope": "other"}, {"conditions": ("natural",)}):
            with self.subTest(different=different):
                rows = [_record(0, ["A0"], rgb=0, origin="human", **different), records[1]]
                selected = _choose(rows)
                self.assertEqual(_parents(selected, "E"), {"human:0"})
                self.assertEqual(_parents(selected, "B"), {"human:1"})

    def test_human_matching_uses_distinct_crops_without_taking_controlled_winners(self):
        records = [_record(i, ["A0", "D1", "D2"], origin="human") for i in (0, 1)]
        records.append(_record(2, ["D2"], room=None))
        selected = _choose(records)
        self.assertEqual(_parents(selected, "AD"), {"human:0", "human:1", "controlled:2"})
        self.assertIn(("controlled:2", 1), selected)
        self.assertEqual(selected, _choose(reversed(records)))

    def test_matching_uses_alternate_crops_and_prefers_full_rooms_on_ties(self):
        # Every permutation requires the same three parents to win. Giving the
        # first available input to the first frame can strand a later parent.
        edges = (["A0", "D1"], ["D1", "A2"], ["A0"])
        for shift in range(8):
            records = [_record(shift + i, crops) for i, crops in enumerate(edges)]
            records += [_record(40, ["A0"], room=None),
                        _record(41, ["D1", "A2"], room="room_geometry")]
            selected = _choose(records)
            self.assertEqual(_parents(selected, "AD"), {f"controlled:{shift+i}" for i in range(3)})

    def test_auxiliary_geometry_joins_matching_but_a_missing_room_does_not(self):
        records = [_record(i, ["A0", "D1"], room="room_geometry") for i in range(2)]
        records.extend(_record(i, ["A0", "D1"], room=None) for i in range(2, 12))
        selected = _choose(records)
        self.assertEqual(_parents(selected, "AD"), {"controlled:0", "controlled:1"})
        self.assertEqual(_choose(reversed(records)), selected)

    def test_full_room_can_take_an_alternate_crop_to_cover_auxiliary_geometry(self):
        records = [_record(0, ["A0", "D1"]), _record(1, ["A0"], room="room_geometry")]
        self.assertEqual(_parents(_choose(records), "AD"), {"controlled:0", "controlled:1"})

    def test_does_not_change_winning_origin_scope_or_condition(self):
        for different in ({"origin": "human"}, {"scope": "other"}, {"conditions": ("measured",)}):
            records = [_record(0, ["A0"], **different), _record(1, ["A0"])]
            if "conditions" in different:
                records[0]["items"][-1]["conditions"] = ["measured"]
            first = _choose(records)
            for record in records:
                record["items"].pop(1)
            independent = _choose(records)
            self.assertEqual(_parents(first, "A"), _parents(independent, "A"))

    def test_door_transition_belongs_to_b_only_and_must_survive_alignment(self):
        # B carries the transition condition. Only the evidence of the two B
        # references must agree. If different, leave the original winners.
        records = [_record(i, ["A0"], rgb=0, conditions=("door_transition",)) for i in range(8)]
        selected = _choose(records)
        self.assertEqual(_parents(selected, "B"), _parents(selected, "E"))
        self.assertEqual(_parents(selected, "B"), _parents(selected, "A"))
        for record in records:
            if record["frame"]["row"]["frame_uid"] in _parents(selected, "E"):
                record["items"][0]["conditions"] = []
        independent = _choose([{**r, "items": r["items"][:1]} for r in records])
        self.assertNotEqual(_parents(independent, "B"), _parents(selected, "E"))
        self.assertEqual(_parents(_choose(records), "B"), _parents(independent, "B"))

    def test_deep_augmenting_path_does_not_depend_on_python_recursion_limit(self):
        n = 2048
        rooms = range(n)

        def neighbors(r):
            return [(r, r), (r + 1, r)] if r < n - 1 else [(0, r)]

        self.assertEqual(set(reuse._matching(rooms, neighbors)), {((r + 1) % n, r) for r in rooms})

    def test_cross_split_isolation_precedes_matching_and_conflict_is_fatal(self):
        train = _record(0, ["A0", "D1"])
        test = _record(1, ["A0", "D1"], split="test")
        self.assertEqual(len(_choose([test, train])), 4)
        test["items"][-1]["supervision"] = {"value": "conflict"}
        with self.assertRaisesRegex(ValueError, "AL-EQ-01"):
            _choose([test, train])

    def test_cardinality_matches_brute_force_for_every_three_by_three_graph(self):
        choices = ("A0", "D1", "D2")
        for mask in range(512):
            edges = [[v for j, v in enumerate(choices) if mask & (1 << (3 * i + j))]
                     for i in range(3)]
            optimum = max(len(set(row) - {None}) for row in product(*[[None, *e] for e in edges]))
            selected = _choose([_record(i, e) for i, e in enumerate(edges)])
            self.assertEqual(len(_parents(selected, "AD")), optimum, edges)
