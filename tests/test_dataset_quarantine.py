"""Cross-partition crop duplicates must not enter any training or evaluation view."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import zstandard as zstd

from isaacvision.dataset import index
from tests.test_dataset_index import _certify, _Fixture, _policy, _project, _target


class _CrossPartitionCrops(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        # The two train frames duplicate one another. A corner outside all
        # nine crops distinguishes their full inputs from the held-out frame.
        human = _Fixture(self.root / "human")
        game = _Fixture(self.root / "game", origin="controlled", frames=1,
                        pixels=human.pixels[:-4] + bytes((60, 80, 100, 255)))
        row, = game.rows
        path = row["scene_ref"]["path"]
        game.put(path, {**game.get(path), "split": "test", "template": {"layout_sha256": "b" * 64}})
        row["scene_ref"] = game.ref(path)
        game.seal()
        self.policy = _policy(human, game)
        self.sources = [human.root, game.root]
        self.out = self.root / "result"

    def _read(self, pin, split, view):
        return [s for batch in index.iter_batches(self.out, pin, self.sources, split=split,
                                                  view=view, policy=self.policy) for s in batch]

    def test_entire_group_including_within_split_duplicates_is_excluded_before_certification(self):
        seen = []

        def certify(scope, rows):
            rows = list(rows)
            seen.extend((r["split"], r["view"]) for r in rows)
            return _certify(scope, rows)

        policy = replace(self.policy, certify=certify)
        pin = index.publish(self.out, self.sources, policy)
        expected = [(s, v) for s in ("train", "test") for v in ("B", "E")]
        self.assertCountEqual(seen, expected)
        self.assertEqual(json.loads((self.out / "manifest.json").read_bytes())["counts"], {
            "frames": 3, "duplicates": 2, "quarantined_inputs": 9, "quarantined_crops": 27,
            "controlled/test/B": 1, "controlled/test/E": 1, "human/train/B": 1, "human/train/E": 1,
            "controlled/test/quarantined_A": 1, "controlled/test/quarantined_D": 8,
            "human/train/quarantined_A": 2, "human/train/quarantined_D": 16,
        })
        records = list(index._read(self.out, pin))
        self.assertEqual(len(records), 3)
        self.assertTrue(all(len(record["items"]) == 11 for record, _, _ in records))
        for split in ("train", "test"):
            for view in "BEAD":
                self.assertEqual(len(self._read(pin, split, view)), int(view in "BE"))

        releases = [(self.root / f"source-{i}", index.publish(self.root / f"source-{i}", [p], self.policy))
                    for i, p in enumerate(self.sources)]
        seen.clear()
        self.assertEqual(index.merge(self.root / "merged", releases[::-1] + releases,
                                     self.sources, policy), pin)
        self.assertCountEqual(seen, expected)
        self.assertEqual(index.merge(self.root / "again", [(self.out, pin)], self.sources, self.policy), pin)

    def test_cross_split_crop_with_conflicting_target_still_blocks_everything(self):
        for view in "AD":
            def conflict(uid, tasks, view=view):
                for value in _project(uid, tasks):
                    if value.view == view and uid.startswith("c:"):
                        value = replace(value, supervision=_target(999))
                    yield value

            with self.subTest(view=view), self.assertRaisesRegex(ValueError, "AL-EQ-01"):
                index.publish(self.out, self.sources, replace(self.policy, project=conflict))
            self.assertFalse(self.out.exists())

    def test_quarantined_only_scope_cannot_supply_missing_coverage(self):
        def crops(uid, tasks):
            return (v for v in _project(uid, tasks) if v.view in ("A", "D"))

        with self.assertRaisesRegex(ValueError, "empty synthetic domain"):
            index.publish(self.out, self.sources, replace(self.policy, project=crops))
        self.assertFalse(self.out.exists())

    def test_import_and_read_reject_a_domain_left_with_no_selected_views(self):
        # Simulate a release by an older producer whose human scope has a
        # complete proof, but whose test scope now loses every crop.
        def only_test_crops(uid, tasks):
            return (item for item in _project(uid, tasks)
                    if not uid.startswith("c:") or item.view in ("A", "D"))

        def unchecked_proof(scope, rows):
            return _certify(scope, list(rows) or [{}])

        policy = replace(self.policy, project=only_test_crops, certify=unchecked_proof)
        with self.assertRaisesRegex(ValueError, "no selected views for domain"):
            index.publish(self.out, self.sources, policy)
        self.assertFalse(self.out.exists())
        with patch.object(index, "_require_selected", return_value=None):
            pin = index.publish(self.out, self.sources, policy)
        with self.subTest(path="reader"), self.assertRaisesRegex(ValueError, "no selected views for domain"):
            next(index.iter_batches(self.out, pin, self.sources, split="train",
                                    view="B", policy=policy, batch_size=1))
        with self.subTest(path="import"), self.assertRaisesRegex(ValueError, "no selected views for domain"):
            list(index._read(self.out, pin))
        with self.subTest(path="merge"), self.assertRaisesRegex(ValueError, "no selected views for domain"):
            index.merge(self.root / "merged", [(self.out, pin)], self.sources, policy)

    def test_rewritten_held_out_pixels_cannot_release_the_matching_train_crop(self):
        original = index.publish(self.out, self.sources, self.policy)
        # Forge a self-consistent selection around a wrong test input. Both
        # A rows now look unique across partitions on paper. Train RGB and the
        # requested B view are untouched.
        records = list(index._read(self.out, original))
        test, = [r for r, split, _ in records if split == "test"]
        a = test["items"][2]
        a["input"] = "d" * 64
        a["projection_sha256"] = index.projection_digest(test["frame"]["row"]["frame_uid"], a, test["tasks"])
        path = self.out / "manifest.json"
        manifest = json.loads(path.read_bytes())
        counts = manifest["counts"]
        counts["quarantined_inputs"] -= 1
        counts["quarantined_crops"] -= 3
        counts["duplicates"] += 1
        for key in ("human/train/", "controlled/test/"):
            counts.pop(key + "quarantined_A")
            counts[key + "A"] = 1
        name = "views/selection-00000.jsonl.zst"
        shard = self.out / name
        selections = [json.loads(line) for line in zstd.ZstdDecompressor().decompress(
            shard.read_bytes()).splitlines()]
        winner = min((r for r, split, _ in records if split == "train"),
                     key=lambda r: index.sha256_digest(index.canonical_json([
                         r["frame"]["row"]["frame_uid"], "A", a["subject"], a["route"]])))
        for (record, split, _), selection in zip(records, selections, strict=True):
            if record is winner:
                selection["selected"].append([2, 25])
            elif split == "test":
                selection["items"][2] = {k: v for k, v in a.items() if k != "crop"}
                selection["selected"].append([2, 100])
        raw = zstd.ZstdCompressor().compress(b"".join(index.canonical_json(r) + b"\n" for r in selections))
        shard.write_bytes(raw)
        manifest["files"][name] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        path.write_bytes(index.canonical_json(manifest))
        pin = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assertEqual(len(list(index._read(self.out, pin))), 3)
        for view in "BA":
            with self.subTest(view=view), self.assertRaisesRegex(ValueError, "actual training input"):
                next(index.iter_batches(self.out, pin, reversed(self.sources), split="train",
                                        view=view, batch_size=1, policy=self.policy))
        with self.assertRaisesRegex(ValueError, "exported views"):
            index.merge(self.root / "bad", [(self.out, pin)], self.sources, self.policy)

    def test_repinning_cannot_hide_quarantine_or_reselect_even_one_crop(self):
        index.publish(self.out, self.sources, self.policy)
        path = self.out / "manifest.json"
        original = path.read_bytes()
        for mutation in ("groups", "accounting", "reselect"):
            manifest = json.loads(original)
            counts = manifest["counts"]
            if mutation == "groups":
                counts["quarantined_inputs"] -= 1
            elif mutation == "accounting":
                counts["duplicates"] += 1
                counts["quarantined_crops"] -= 1
                counts["human/train/quarantined_D"] -= 1
            else:
                name = "views/selection-00000.jsonl.zst"
                shard = self.out / name
                records = [json.loads(line) for line in zstd.ZstdDecompressor().decompress(
                    shard.read_bytes()).splitlines()]
                held_out, = [r for r in records if r["split"] == "test"]
                self.assertEqual(held_out["items"][2]["view"], "A")
                held_out["selected"].append([2, 100])
                raw = zstd.ZstdCompressor().compress(b"".join(index.canonical_json(r) + b"\n" for r in records))
                shard.write_bytes(raw)
                manifest["files"][name] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
                counts["controlled/test/A"] = counts.pop("controlled/test/quarantined_A")
                counts["quarantined_crops"] -= 1
            path.write_bytes(index.canonical_json(manifest))
            pin = hashlib.sha256(path.read_bytes()).hexdigest()
            with self.subTest(case=mutation), self.assertRaises(ValueError):
                next(index.iter_batches(self.out, pin, self.sources, split="train", view="B",
                                        batch_size=1, policy=self.policy))
            merged = self.root / mutation
            with self.subTest(case=mutation), self.assertRaises(ValueError):
                index.merge(merged, [(self.out, pin)], self.sources, self.policy)
            self.assertFalse(merged.exists())
