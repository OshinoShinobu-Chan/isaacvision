"""End-to-end controlled-B quota vectors through publish, merge and preflight."""

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import zstandard as zstd

from isaacvision.capture import archive
from isaacvision.controlled.world import basic_world
from isaacvision.dataset import coverage, index, replay
from tests.test_dataset_index import _Fixture, _policy

_PLAYER_BOXES = ((87, 188, 143, 254), (399, 308, 455, 374), (100, 100, 160, 160))
_SELECTION = "views/selection-00000.jsonl.zst"


def _world_rule(boxes=_PLAYER_BOXES):
    def expected(evidence):
        lanes = {lane: [] for lane in coverage.WORLD_LANES}
        lanes["player"] = [boxes[evidence.row["frame_id"] % len(boxes)]]
        return basic_world._detector(lanes)

    def validate(evidence, replay_pass, result):
        wanted = expected(evidence)
        if (type(result) is not replay.TaskLabels or result.labels != wanted.labels
                or result.leaves != wanted.leaves):
            raise replay.ReplayError("AL-ENU-01", "world labels differ from detector")
        return frozenset(wanted.leaves)

    return replay.TaskRule(lambda: lambda evidence, replay_pass: expected(evidence), validate)


def _source(root, *, color, origin="human", split="train", tag=None):
    fixture = _Fixture(root, origin=origin, frames=1, color=color)
    block, = root.glob("*.ivc")
    record, = archive.read_block(block)
    env_sha = fixture.manifest["environment_sha256"]
    plan = episode = None
    if tag is not None:
        fixture.session = hashlib.sha256(f"{tag}:session".encode()).hexdigest()[:32]
        fixture.run = hashlib.sha256(f"{tag}:run".encode()).hexdigest()[:32]
        fixture.segment = hashlib.sha256(f"{tag}:segment".encode()).hexdigest()[:32]
        fixture.manifest.update(session_id=fixture.session, run_id=fixture.run,
                                segment_id=fixture.segment)
        environment = fixture.get("environment.json")
        environment["capture"] = {"id": f"synthetic-{tag}"}
        fixture.put("environment.json", environment)
        env_sha = fixture.ref("environment.json")["sha256"]
        fixture.manifest["environment_sha256"] = env_sha
        summary = fixture.get("summary.json")
        summary.update(session_id=fixture.session, run_id=fixture.run)
        fixture.put("summary.json", summary)
        plan = hashlib.sha256(f"{tag}:plan".encode()).hexdigest()
        episode = hashlib.sha256(f"{tag}:episode".encode()).hexdigest()
    for position, row in enumerate(fixture.rows):
        if origin == "controlled":
            old = row["frame_uid"].split(":")
            plan = old[1] if plan is None else plan
            episode = old[2] if episode is None else episode
            step = f"step-{position}"
            uid = f"c:{plan}:{episode}:{step}"
            scene_path = row["scene_ref"]["path"]
            scene = fixture.get(scene_path)
            scene.update(plan_id=plan, episode_id=episode, step_id=step, split=split,
                         template={"layout_sha256": "a" * 64})
            fixture.put(scene_path, scene)
            row["scene_ref"] = fixture.ref(scene_path)
        else:
            uid = row["frame_uid"] if tag is None else f"h:{fixture.session}:{position}"
        row["frame_uid"] = uid
        for name in ("observation_ref", "snapshot_ref"):
            path = row[name]["path"]
            document = fixture.get(path)
            document["frame_uid"] = uid
            if tag is not None:
                document["environment_sha256"] = env_sha
            fixture.put(path, document)
            row[name] = fixture.ref(path)
    block.unlink()
    writer = archive.Archive(root, "lossless", lambda _: True)
    try:
        for row, (meta, pixels, trace) in zip(fixture.rows, [record], strict=True):
            writer.write({**meta, "session_id": fixture.session, "frame_uid": row["frame_uid"]},
                         pixels, trace)
    finally:
        writer.close()
    new_block, = root.glob("*.ivc")
    digest = hashlib.sha256(new_block.read_bytes()).hexdigest()
    for row in fixture.rows:
        row["block_sha256"] = digest
    fixture.seal()
    return fixture


def _make_policy(*fixtures, boxes=_PLAYER_BOXES):
    return _policy(*fixtures, override={"TG-B-WORLD": _world_rule(boxes)})


def _quota(bin_index, split, value):
    rows = [list(row) for row in coverage.WORLD_BIN_QUOTAS]
    rows[bin_index][coverage.SPLITS.index(split)] = value
    return patch.object(coverage, "WORLD_BIN_QUOTAS", tuple(tuple(row) for row in rows))


def _samples(folder, pin, sources, split, view, policy):
    return [sample for batch in index.iter_batches(
        folder, pin, sources, split=split, view=view, policy=policy, batch_size=3)
        for sample in batch]


def _resign(folder, *, edit_rows=None, edit_manifest=None):
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    if edit_rows is not None:
        shard = folder / _SELECTION
        rows = [json.loads(line) for line in zstd.ZstdDecompressor().decompress(
            shard.read_bytes()).splitlines()]
        edit_rows(rows)
        data = zstd.ZstdCompressor().compress(b"".join(index.canonical_json(row) + b"\n" for row in rows))
        shard.write_bytes(data)
        manifest["files"][_SELECTION] = {
            "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
        }
    if edit_manifest is not None:
        edit_manifest(manifest)
    raw = index.canonical_json(manifest)
    manifest_path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


class _WorldSelectionIOTests(unittest.TestCase):
    """Check controlled-B quota accounting across pinned releases."""

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_publish_limits_controlled_b_but_keeps_all_frames_views_and_human(self):
        human = [_source(self.root / f"h{i}", tag=f"h{i}", color=color)
                 for i, color in enumerate((
                     (2, 3, 4, 255), (5, 6, 7, 255), (8, 9, 10, 255)))]
        game = [_source(self.root / f"g{i}", origin="controlled", tag=f"g{i}", color=color)
                for i, color in enumerate((
                    (11, 12, 13, 255), (14, 15, 16, 255), (17, 18, 19, 255)))]
        sources = [*human, *game]
        roots = [source.root for source in sources]
        policy = _make_policy(*sources)
        out = self.root / "out"
        with _quota(0, "train", 2):
            pin = index.publish(out, roots, policy)
            counts = json.loads((out / "manifest.json").read_bytes())["counts"]
            self.assertEqual(counts["frames"], 6)
            self.assertEqual(counts.get("duplicates", 0), 0)
            self.assertEqual(counts["withheld_B"], 1)
            self.assertEqual(counts["controlled/train/withheld_B"], 1)
            self.assertFalse(any(key.startswith("human/") and key.endswith("withheld_B")
                                 for key in counts))
            self.assertEqual([counts[f"controlled/train/{view}"] for view in "BEAD"],
                             [2, 3, 3, 24])
            records = list(index._read(out, pin))
            self.assertEqual(len(records), 6)
            human_splits = {split for record, split, _ in records
                            if record["frame"]["origin"] == "human"}
            for view, expected in zip("BEAD", (3, 3, 3, 24), strict=True):
                self.assertEqual(sum(counts.get(f"human/{split}/{view}", 0)
                                     for split in human_splits), expected)
            controlled_b = []
            human_b = 0
            for record, split, selected in records:
                self.assertEqual(len(record["items"]), 11)
                views = [record["items"][position]["view"] for position, _ in selected]
                if record["frame"]["origin"] == "controlled":
                    self.assertEqual(split, "train")
                    controlled_b.append("B" in views)
                else:
                    self.assertIn(split, human_splits)
                    human_b += "B" in views
                self.assertEqual([views.count(view) for view in "EAD"], [1, 1, 8])
            self.assertEqual((controlled_b.count(True), controlled_b.count(False)), (2, 1))
            self.assertEqual(human_b, 3)
            for view, expected in (("B", 2), ("E", 3), ("A", 3), ("D", 24)):
                samples = _samples(out, pin, roots, "train", view, policy)
                selected = [s for s in samples if s["trace"]["origin"] == "controlled"]
                self.assertEqual(len(selected), expected)
            for split in coverage.SPLITS:
                samples = _samples(out, pin, roots, split, "B", policy)
                self.assertEqual(sum(s["trace"]["origin"] == "human" for s in samples),
                                 counts.get(f"human/{split}/B", 0))

    def test_merge_reuses_only_the_withheld_input_from_the_human_release(self):
        colors = ((2, 3, 4, 255), (5, 6, 7, 255))
        games = [_source(self.root / f"g{i}", origin="controlled", tag=f"g{i}", color=color)
                 for i, color in enumerate(colors)]
        roots = [s.root for s in games]
        controlled, human, combined = (self.root / name for name in ("ctrl", "h", "both"))
        with _quota(0, "train", 1):
            first = index.publish(controlled, roots, _make_policy(*games))
            kept, = _samples(controlled, first, roots, "train", "B", _make_policy(*games))
            other, = [color for game, color in zip(games, colors, strict=True)
                      if game.rows[0]["frame_uid"] != kept["trace"]["frame_uid"]]
            player = _source(self.root / "player", color=other)
            policy = _make_policy(*games, player)
            second = index.publish(human, [player.root], policy)
            roots.append(player.root)
            pin = index.merge(combined, [(human, second), (controlled, first)], roots, policy)
            self.assertEqual(index.publish(self.root / "direct", roots[::-1], policy), pin)
            counts = json.loads((combined / "manifest.json").read_bytes())["counts"]
            self.assertEqual(counts, {
                "frames": 3, "duplicates": 10, "withheld_B": 1, "controlled/train/withheld_B": 1,
                "controlled/train/B": 1, "human/train/B": 1, "controlled/train/E": 2,
                "controlled/train/A": 2, "controlled/train/D": 16,
            })
            winners = _samples(combined, pin, roots, "train", "B", policy)
            self.assertEqual({s["trace"]["frame_uid"] for s in winners},
                             {kept["trace"]["frame_uid"], player.rows[0]["frame_uid"]})
            self.assertEqual(len({s["rgb"] for s in winners}), 2)
            # With no withheld input, the player scope consists entirely
            # of duplicate views. A separate domain proof is still required.
        with self.assertRaisesRegex(ValueError, "empty synthetic domain"):
            index.publish(self.root / "empty", roots, policy)

    def test_under_quota_does_not_backfill_duplicate_b_inputs(self):
        game = [_source(self.root / f"g{i}", origin="controlled", tag=f"g{i}", color=color)
                for i, color in enumerate((
                    (2, 3, 4, 255), (2, 3, 4, 255), (5, 6, 7, 255)))]
        roots = [source.root for source in game]
        policy = _make_policy(*game)
        out = self.root / "out"
        with _quota(0, "train", 4):
            pin = index.publish(out, roots, policy)
            counts = json.loads((out / "manifest.json").read_bytes())["counts"]
            self.assertEqual(counts["frames"], 3)
            self.assertEqual(counts["controlled/train/B"], 2)
            self.assertEqual(counts.get("duplicates", 0), 11)
            self.assertNotIn("withheld_B", counts)
            self.assertNotIn("controlled/train/withheld_B", counts)
            samples = _samples(out, pin, roots, "train", "B", policy)
            self.assertEqual(len(samples), 2)

    def test_merge_reselects_by_source_order_and_retains_extra_b_frames_views(self):
        sources = [_source(self.root / f"g{i}", origin="controlled", tag=f"g{i}", color=color)
                   for i, color in enumerate((
                       (2, 3, 4, 255), (5, 6, 7, 255), (8, 9, 10, 255)))]
        roots = [source.root for source in sources]
        policy = _make_policy(*sources)
        out_ab, out_c = self.root / "rel-ab", self.root / "rel-c"
        with _quota(0, "train", 2):
            pin_ab = index.publish(out_ab, roots[:2], policy)
            pin_c = index.publish(out_c, roots[2:], policy)
            for folder, pin, source_roots, expected in (
                (out_ab, pin_ab, roots[:2], 2), (out_c, pin_c, roots[2:], 1),
            ):
                counts = json.loads((folder / "manifest.json").read_bytes())["counts"]
                self.assertNotIn("withheld_B", counts)
                self.assertEqual(counts["controlled/train/B"], expected)
                self.assertEqual(len(_samples(folder, pin, source_roots, "train", "B", policy)),
                                 expected)
            merged, reversed_order = self.root / "merged", self.root / "reversed"
            pin = index.merge(merged, [(out_ab, pin_ab), (out_c, pin_c)], roots, policy)
            self.assertEqual(index.merge(reversed_order, [(out_c, pin_c), (out_ab, pin_ab)],
                                         roots[::-1], policy), pin)
            self.assertEqual(index.merge(self.root / "again", [(merged, pin)],
                                         roots[::-1], policy), pin)
            counts = json.loads((merged / "manifest.json").read_bytes())["counts"]
            self.assertEqual(counts["frames"], 3)
            self.assertEqual(counts["withheld_B"], 1)
            self.assertEqual(counts["controlled/train/withheld_B"], 1)
            self.assertEqual(counts.get("duplicates", 0), 0)
            self.assertEqual([counts[f"controlled/train/{view}"] for view in "BEAD"],
                             [2, 3, 3, 24])
            for view, expected in (("B", 2), ("E", 3), ("A", 3), ("D", 24)):
                samples = _samples(merged, pin, roots[::-1], "train", view, policy)
                self.assertEqual(len(samples), expected)

    def test_resigned_accounting_swap_and_subset_tampering_block_read_and_merge(self):
        game = [_source(self.root / f"g{i}", origin="controlled", tag=f"g{i}", color=color)
                for i, color in enumerate((
                    (2, 3, 4, 255), (5, 6, 7, 255), (8, 9, 10, 255)))]
        roots = [source.root for source in game]
        policy = _make_policy(*game)
        out = self.root / "out"
        with _quota(0, "train", 2):
            index.publish(out, roots, policy)
            counts = json.loads((out / "manifest.json").read_bytes())["counts"]
            self.assertEqual(counts["withheld_B"], 1)
            original_manifest = (out / "manifest.json").read_bytes()
            original_selection = (out / _SELECTION).read_bytes()

            def move_b(rows):
                index_b = next(n for n, item in enumerate(rows[0]["items"])
                               if item["view"] == "B")
                winner_row = next(row for row in rows
                                  if any(entry[0] == index_b for entry in row["selected"]))
                loser_row = next(row for row in rows
                                 if not any(entry[0] == index_b for entry in row["selected"]))
                entry = next(entry for entry in winner_row["selected"] if entry[0] == index_b)
                winner_row["selected"].remove(entry)
                loser_row["selected"].append(entry)
                loser_row["selected"].sort()

            def move_subset(rows):
                index_b = next(n for n, item in enumerate(rows[0]["items"])
                               if item["view"] == "B")
                for row in rows:
                    for entry in row["selected"]:
                        if entry[0] == index_b:
                            entry[1] = 25 if entry[1] != 25 else 50
                            return
                self.fail("no selected B sample")

            def move_accounting(manifest):
                withheld = manifest["counts"].pop("withheld_B")
                manifest["counts"].pop("controlled/train/withheld_B")
                manifest["counts"]["duplicates"] = (
                    manifest["counts"].get("duplicates", 0) + withheld)

            for case, edit_rows, edit_manifest in (
                ("accounting", None, move_accounting),
                ("swap", move_b, None),
                ("subset", move_subset, None),
            ):
                (out / "manifest.json").write_bytes(original_manifest)
                (out / _SELECTION).write_bytes(original_selection)
                bad_pin = _resign(out, edit_rows=edit_rows, edit_manifest=edit_manifest)
                with self.subTest(case=case):
                    with self.assertRaises(ValueError):
                        next(index.iter_batches(out, bad_pin, roots, split="train",
                                                view="B", batch_size=1, policy=policy))
                    target = self.root / f"merged-{case}"
                    with self.assertRaises(ValueError):
                        index.merge(target, [(out, bad_pin)], roots, policy)
                    self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
