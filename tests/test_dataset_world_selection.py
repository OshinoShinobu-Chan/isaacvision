"""Select only the controlled detector view by its measured 21-lane load."""

import unittest
from collections import Counter
from contextlib import closing
from unittest.mock import patch

from isaacvision.controlled.world import basic_world
from isaacvision.dataset import coverage, index
from tests.test_dataset_reuse import _record


def _candidate(i, count=1, *, lane="player", small=False, **kwargs):
    record = _record(i, kwargs.pop("crops", ()), **kwargs)
    width = 8 if small else 10
    boxes = [(x % 64 * 12, x // 64 * 12, x % 64 * 12 + width, x // 64 * 12 + 10)
             for x in range(count)]
    world = {name: [] for name in coverage.WORLD_LANES}
    world[lane] = boxes
    record["items"][0]["supervision"] = index._labels(basic_world._detector(world))
    return record


def _select(records, quotas):
    with closing(index._connect()) as db, patch.object(coverage, "WORLD_BIN_QUOTAS", quotas):
        for record in records:
            index._add(db, record)
        index._partition(db)
        return {r["frame"]["row"]["frame_uid"]: [(r["items"][n]["view"], subset)
                                                for n, subset in selection]
                for r, _, selection in index._rows(db)}


def _parents(chosen, view):
    return {uid for uid, entries in chosen.items() if any(v == view for v, _ in entries)}


class _WorldSelectionTests(unittest.TestCase):
    def test_exact_caps_per_split_and_actual_load_including_small_boxes(self):
        counts = (1, 6, 12, 20, 32, 50, 80)
        records, expected = [], {}
        for j, split in enumerate(coverage.SPLITS):
            for level, count in enumerate(counts):
                for _ in range(5):
                    # Four 8px-wide targets contribute L=6, not L=4.
                    r = _candidate(len(records), 4 if level == 1 else count,
                                   small=level == 1, split=split)
                    records.append(r)
                    expected[r["frame"]["row"]["frame_uid"]] = split, level
        records.extend(_candidate(i, origin="human") for i in range(105, 109))
        quotas = ((4, 2, 1),) * 7
        result = _select(records, quotas)
        self.assertEqual(result, _select(reversed(records), quotas))
        selected = _parents(result, "B")
        self.assertEqual(len(selected), 53)
        self.assertEqual(len(_parents(result, "E")), len(records))
        self.assertEqual(Counter(expected[uid] for uid in selected if uid in expected), {
            (split, level): quotas[level][j] for j, split in enumerate(coverage.SPLITS) for level in range(7)})
        for level in range(7):
            self.assertEqual(Counter(s for u in selected if expected.get(u) == ("train", level)
                                     for v, s in result[u] if v == "B"), {25: 1, 50: 1, 100: 2})

    def test_rare_positives_dense_and_reusable_survive_excess(self):
        records = [_candidate(i, 8, lane="projectile", room=None) for i in range(12)]
        records.extend((_candidate(12, 8, lane="indicator"),
                        _candidate(13, 8, lane="landing_shadows"),
                        _candidate(14, 8, lane="projectile", room="room_geometry", crops=["A0"])))
        # L>=80 can be achieved without N>=80, so keep the one truly dense image.
        records.extend(_candidate(i, 54, small=True) for i in range(15, 21))
        records.append(_candidate(21, 80))
        quotas = ((1, 1, 1), (3, 1, 1), *((1, 1, 1),) * 5)
        result = _select(records, quotas)
        self.assertEqual(_parents(result, "B"), {f"controlled:{i}" for i in (12, 13, 14, 21)})
        self.assertEqual(_parents(result, "A"), {"controlled:14"})
        self.assertEqual(_select(records[1::2] + records[::2], quotas), result)

    def test_door_transition_and_legacy_dynamic_condition_do_not_improve_b_ranking(self):
        records = [_candidate(i) for i in (1, 2)]
        quotas = ((1, 1, 1),) * 7
        baseline = _select(records, quotas)
        loser, = (record for record in records
                  if record["frame"]["row"]["frame_uid"] not in _parents(baseline, "B"))
        for condition in ("door_transition", "dynamic_intermediate"):
            with self.subTest(condition=condition):
                loser["items"][0]["conditions"] = [condition]
                self.assertEqual(_select(records, quotas), baseline)
                self.assertEqual(_select(reversed(records), quotas), baseline)

    def test_oversubscribed_cell_cannot_hide_duplicates_conflicts_or_cross_split_leakage(self):
        records = [_candidate(i, 6, rgb=0) for i in range(6)]
        quotas = ((1, 1, 1),) * 7
        self.assertEqual(len(_parents(_select(records, quotas), "B")), 1)
        with self.assertRaisesRegex(ValueError, "AL-EQ-01"):
            _select([*records, _candidate(6, 7, rgb=0)], quotas)
        with self.assertRaisesRegex(ValueError, "crosses partitions"):
            _select([*records, _candidate(6, 6, rgb=0, split="test")], quotas)

    def test_controlled_precedence_and_human_fallback_keep_one_reference_per_input(self):
        rows = [_candidate(1, rgb=0, crops=["A0", "D1"]),
                _candidate(2, rgb=0, crops=["A0", "D1"], origin="human")]
        chosen = _select(rows, coverage.WORLD_BIN_QUOTAS)
        self.assertEqual(chosen["human:2"], [])
        self.assertEqual([v for v, _ in chosen["controlled:1"]], list("BEAD"))
        # Each controlled parent has one duplicate player input, with its
        # own evidence. Only the controlled B that loses its slot falls back.
        rows.extend([_candidate(3, rgb=1, crops=["A2", "D3"]),
                     _candidate(4, rgb=1, crops=["A2", "D3"], origin="human")])
        quotas = ((1, 1, 1),) * 7
        chosen = _select(rows, quotas)
        self.assertEqual(chosen, _select(reversed(rows), quotas))
        self.assertIn(_parents(chosen, "B"), ({"controlled:1", "human:4"}, {"controlled:3", "human:2"}))
        for view in "EAD":
            self.assertEqual(_parents(chosen, view), {"controlled:1", "controlled:3"})
        self.assertEqual(sum(map(len, chosen.values())), 8)

    def test_cross_origin_conflicts_and_leaks_still_fail_before_the_cap(self):
        selected = _candidate(1, rgb=0)
        with self.assertRaisesRegex(ValueError, "crosses partitions"):
            _select([selected, _candidate(2, rgb=0, origin="human", split="test")], coverage.WORLD_BIN_QUOTAS)
        with self.assertRaisesRegex(ValueError, "AL-EQ-01"):
            _select([selected, _candidate(2, rgb=0, origin="human", lane="indicator")], coverage.WORLD_BIN_QUOTAS)

    def test_restored_player_input_can_rejoin_its_own_room_without_a_lost_controlled_triple(self):
        rows = [_candidate(1, rgb=0, lane="prop", room=None),
                 _candidate(2, lane="indicator", room=None)]
        rows.extend(_candidate(i, rgb=0, lane="prop", origin="human", crops=["A0"]) for i in (0, 1))
        chosen = _select(rows, ((1, 1, 1),) * 7)
        self.assertEqual(_parents(chosen, "B"), {"controlled:2", "human:0"})
        self.assertEqual(_parents(chosen, "E"), {"human:0"})
        self.assertEqual(_parents(chosen, "A"), {"human:0"})
        self.assertEqual(chosen, _select(reversed(rows), ((1, 1, 1),) * 7))

    def test_withheld_parent_releases_its_crop_and_fallback_keeps_its_own_proof(self):
        # The parent initially holding the only crop loses its B slot to
        # a clear frame with a player positive. Only the latter can reuse A.
        rows = [_candidate(1, crops=["A0"]),
                _candidate(2, crops=["A0"], lane="prop"),
                _candidate(3, rgb=2, crops=["A0"], lane="prop", origin="human", conditions=("natural",)),
                _candidate(4, rgb=2, crops=["A0"], lane="prop", origin="human", conditions=("natural",))]
        self.assertEqual(_parents(_select(rows, coverage.WORLD_BIN_QUOTAS), "A"), {"controlled:2"})
        with closing(index._connect()) as db, patch.object(coverage, "WORLD_BIN_QUOTAS", ((1, 1, 1),) * 7):
            for record in rows:
                index._add(db, record)
            index._partition(db)
            self.assertEqual(db.execute("SELECT uid FROM samples WHERE selected=1 AND view='A'").fetchall(),
                             [("controlled:1",)])
            human, = db.execute("""SELECT s.uid,proof FROM samples s JOIN frames USING(uid)
                                   WHERE selected=1 AND origin='human'""")
            self.assertEqual(human[1], index.canonical_json(["natural"]))
            self.assertEqual(human[0], db.execute("""SELECT uid FROM samples JOIN frames USING(uid)
                                                     WHERE origin='human' AND view='B' ORDER BY rank""").fetchone()[0])

    def test_incomplete_or_off_grid_supervision_cannot_choose_a_bin(self):
        for edit in (lambda w: w.pop("creeps"), lambda w: w.update(player=None),
                     lambda w: w["player"][0]["box"].update(x_max=0.123),
                     lambda w: w["player"][0]["box"].update(x_min=False),
                     lambda w: w["player"][0]["box"].update(x_max=0.0)):
            record = _candidate(0)
            edit(record["items"][0]["supervision"]["labels"]["world"])
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                _select([record], coverage.WORLD_BIN_QUOTAS)
