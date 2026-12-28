"""Regression vectors for pinned index preflight and bounded shard reads."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import zstandard as zstd

from isaacvision.dataset import index, replay
from tests.test_dataset_index import _Fixture, _policy

_FRAMES = "index/frames-00000.jsonl.zst"
_TASKS = "index/tasks-00000.jsonl.zst"
_SELECTION = "views/selection-00000.jsonl.zst"


class DatasetPreflightTests(unittest.TestCase):
    """Exercise reader preflight, malformed shards and partition conflicts.

    Notes:
        Every fixture is a synthetic local source or a published release whose
        own manifest and shard digests are re-pinned after mutation. No real
        capture, game installation or network resource is used.

    Attributes:
        None.
    """

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.human = _Fixture(self.root / "human", frames=2)
        self.game = _Fixture(
            self.root / "controlled", origin="controlled", frames=1, color=(2, 3, 4, 255),
        )
        self._layout(self.game, "train")
        self.policy = _policy(self.human, self.game)

    @staticmethod
    def _layout(fixture, split):
        for row in fixture.rows:
            scene = row["scene_ref"]["path"]
            fixture.put(scene, {
                **fixture.get(scene), "split": split,
                "template": {"layout_sha256": "a" * 64},
            })
            row["scene_ref"] = fixture.ref(scene)
        fixture.seal()

    def _publish(self, name, roots, policy=None):
        out = self.root / name
        pin = index.publish(out, roots, policy or self.policy)
        return out, pin

    @staticmethod
    def _write_manifest(out, manifest):
        raw = json.dumps(manifest, ensure_ascii=False).encode("utf-8")
        (out / "manifest.json").write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    def _replace(self, out, relative, data):
        (out / relative).write_bytes(data)
        manifest = json.loads((out / "manifest.json").read_bytes())
        manifest["files"][relative] = {
            "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
        }
        return self._write_manifest(out, manifest)

    @staticmethod
    def _decode(path):
        raw = zstd.ZstdDecompressor().decompress(path.read_bytes())
        return [json.loads(line) for line in raw.splitlines()]

    @staticmethod
    def _encode(rows):
        return b"".join(
            json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"
            for row in rows
        )

    def _rewrite(self, out, relative, edit, *, compressor=None, transform=None):
        path = out / relative
        rows = self._decode(path)
        edit(rows)
        raw = self._encode(rows)
        data = (compressor or zstd.ZstdCompressor(write_checksum=True)).compress(raw)
        if transform is not None:
            data = transform(data)
        return self._replace(out, relative, data)

    @staticmethod
    def _forge_header(data, *, content_size, window_descriptor=None):
        flags = data[4]
        fcs_flag = flags >> 6
        single_segment = bool(flags & 0x20)
        dict_flag = flags & 0x03
        if dict_flag:
            raise AssertionError("test frame unexpectedly uses a dictionary")
        fcs_size = int(single_segment) if fcs_flag == 0 else {1: 2, 2: 4, 3: 8}[fcs_flag]
        header_size = 4 + 1 + (0 if single_segment else 1) + fcs_size
        flags_out = (2 << 6) | (flags & 0x04)
        if window_descriptor is None:
            flags_out |= flags & 0x20
            header = data[:4] + bytes([flags_out]) + int(content_size).to_bytes(4, "little")
        else:
            header = (
                data[:4] + bytes([flags_out]) + bytes([window_descriptor])
                + int(content_size).to_bytes(4, "little")
            )
        return header + data[header_size:]

    def _next_batch(self, out, pin, roots, *, split="train", view="B"):
        return next(index.iter_batches(out, pin, roots, split=split, view=view,
                                       policy=self.policy, batch_size=1))

    def test_reuse_recomputed_before_read_and_merge_even_with_unchanged_counts(self):
        game = _Fixture(self.root / "same", origin="controlled", frames=5, color=(2, 3, 4, 255))
        self._layout(game, "train")
        roots = [game.root]
        out, pin = self._publish("reuse", roots)
        records = list(index._read(out, pin))
        self.assertEqual(len(records), 5)
        chosen = [{r["items"][n]["view"] for n, _ in positions} for r, _, positions in records]
        self.assertEqual(sum("B" in x or "E" in x for x in chosen), 1)
        self.assertEqual(sum({"B", "E"} <= x and bool(x & {"A", "D"}) for x in chosen), 1)
        self.assertEqual(index.merge(self.root / "unchanged", [(out, pin)], roots, self.policy), pin)

        def move_detector(rows):
            # Same split, domain, pixels, targets, subset, total and parent
            # tasks. Only the representative of a single input is wrong.
            winner, = [r for r in rows if any(n == 0 for n, _ in r["selected"])]
            replacement = next(r for r in rows if r is not winner)
            self.assertEqual(winner["items"][0]["view"], "B")
            replacement["selected"].insert(0, winner["selected"].pop(0))

        forged = self._rewrite(out, _SELECTION, move_detector)
        with self.assertRaisesRegex(ValueError, "deduplication"):
            self._next_batch(out, forged, roots, view="A")
        with self.assertRaisesRegex(ValueError, "deduplication"):
            index.merge(self.root / "moved", [(out, forged)], roots, self.policy)

    def _mixed_splits(self, name):
        human = _Fixture(self.root / f"{name}-human", frames=2)
        game = _Fixture(
            self.root / f"{name}-game", origin="controlled", frames=1,
            color=(2, 3, 4, 255),
        )
        self._layout(game, "test")
        policy = _policy(human, game)
        out, pin = self._publish(name, [human.root, game.root], policy)
        return out, pin, [human.root, game.root], policy

    def _log_pixels(self, out, pin, roots, policy, **kwargs):
        calls = []
        original = index._pixels

        @contextmanager
        def record(root, digest):
            calls.append((Path(root), digest))
            with original(root, digest) as opened:
                yield opened

        with patch.object(index, "_pixels", new=record):
            samples = [
                sample
                for batch in index.iter_batches(
                    out, pin, roots, policy=policy, **kwargs,
                )
                for sample in batch
            ]
        return calls, samples

    def test_reader_opens_only_matching_source_groups_once(self):
        out, pin, roots, policy = self._mixed_splits("lazy-sources")
        calls, samples = self._log_pixels(
            out, pin, roots, policy, split="train", view="B",
        )
        self.assertEqual([root for root, _ in calls], [roots[0]])
        self.assertTrue(samples)
        self.assertEqual({sample["trace"]["origin"] for sample in samples}, {"human"})

        calls, samples = self._log_pixels(
            out, pin, roots, policy, split="train", view="D", batch_size=1,
        )
        self.assertEqual([root for root, _ in calls], [roots[0]])
        expected = [
            record["items"][n]["subject"]
            for record, actual_split, selected in index._read(out, pin)
            if actual_split == "train"
            for n, minimum in selected
            if minimum <= 100 and record["items"][n]["view"] == "D"
        ]
        self.assertEqual([sample["trace"]["subject"] for sample in samples], expected)

        calls, samples = self._log_pixels(
            out, pin, roots, policy, split="validation", view="B",
        )
        self.assertEqual(calls, [])
        self.assertEqual(samples, [])

    def test_publish_releases_staging_database_before_independent_readback(self):
        opened = []
        connect = index._connect

        def start():
            if opened:
                with self.assertRaises(sqlite3.ProgrammingError):
                    opened[-1].execute("SELECT 1")
            opened.append(connect())
            return opened[-1]

        with patch.object(index, "_connect", new=start):
            self._publish("sequential-verify", [self.human.root])
        self.assertEqual(len(opened), 2)

    def test_preflight_still_checks_sources_without_matching_samples(self):
        out, pin, roots, policy = self._mixed_splits("preflight-all-sources")
        extra = _Fixture(self.root / "preflight-extra", frames=1)
        (extra.root / "frames.jsonl.zst").write_bytes(b"changed unrelated source")
        with self.assertRaises(ValueError):
            next(index.iter_batches(
                out, pin, [*roots, extra.root], policy=policy,
                split="train", view="B", batch_size=1,
            ))

        block = next(roots[1].glob("*.ivc"))
        with block.open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaises(ValueError):
            next(index.iter_batches(
                out, pin, roots, policy=policy,
                split="train", view="B", batch_size=1,
            ))

    def test_second_pass_rechecks_matching_source_before_reading(self):
        out, pin = self._publish("changed-second-pass", [self.human.root])
        original = index._reader_preflight

        def preflight(folder, pin, policy, *, sources):
            paths = original(folder, pin, policy, sources=sources)
            with (self.human.root / "frames.jsonl.zst").open("ab") as stream:
                stream.write(b"changed after preflight")
            return paths

        with patch.object(index, "_reader_preflight", new=preflight), \
                self.assertRaises(ValueError):
            next(index.iter_batches(
                out, pin, [self.human.root], policy=self.policy,
                split="train", view="B", batch_size=1,
            ))

    def test_stream_closes_pixel_context_on_partial_iteration(self):
        out, pin = self._publish("partial-close", [self.human.root])
        original = index._pixels
        state = {"open": 0, "closed": 0}

        @contextmanager
        def tracked(root, digest):
            state["open"] += 1
            try:
                with original(root, digest) as opened:
                    yield opened
            finally:
                state["closed"] += 1

        with patch.object(index, "_pixels", new=tracked):
            batches = index.iter_batches(
                out, pin, [self.human.root], policy=self.policy,
                split="train", view="D", batch_size=1,
            )
            self.assertEqual(state, {"open": 0, "closed": 0})
            next(batches)
            self.assertEqual(state, {"open": 1, "closed": 0})
            batches.close()
            self.assertEqual(state, {"open": 1, "closed": 1})

    def test_reader_rejects_unknown_content_size_without_large_output(self):
        out, pin = self._publish("unknown-size", [self.human.root])
        pin = self._rewrite(
            out, _FRAMES, lambda rows: None,
            compressor=zstd.ZstdCompressor(write_content_size=False, write_checksum=True),
        )
        data = (out / _FRAMES).read_bytes()
        self.assertLess(len(data), 64 * 1024)
        parameters = zstd.get_frame_parameters(data)
        self.assertEqual(parameters.content_size, zstd.CONTENTSIZE_UNKNOWN)
        self.assertGreater(parameters.content_size, index._MAX_SHARD)
        with self.assertRaisesRegex(ValueError, "excessive index shard"):
            self._next_batch(out, pin, [self.human.root])

    def test_reader_rejects_oversized_content_window_declared_bytes_and_shards(self):
        cases = ("content-size", "window-size", "declared-bytes", "shard-count")
        for case in cases:
            with self.subTest(case=case):
                out, pin = self._publish(f"oversized-{case}", [self.human.root])
                manifest = json.loads((out / "manifest.json").read_bytes())
                if case == "content-size":
                    pin = self._rewrite(
                        out, _FRAMES, lambda rows: None,
                        transform=lambda data: self._forge_header(
                            data, content_size=index._MAX_SHARD + 1,
                        ),
                    )
                    parameters = zstd.get_frame_parameters((out / _FRAMES).read_bytes())
                    self.assertGreater(parameters.content_size, index._MAX_SHARD)
                elif case == "window-size":
                    def forge_window(data):
                        actual = zstd.get_frame_parameters(data).content_size
                        return self._forge_header(
                            data, content_size=actual, window_descriptor=0x79,
                        )
                    pin = self._rewrite(out, _FRAMES, lambda rows: None, transform=forge_window)
                    parameters = zstd.get_frame_parameters((out / _FRAMES).read_bytes())
                    self.assertLessEqual(parameters.content_size, index._MAX_SHARD)
                    self.assertGreater(parameters.window_size, index._MAX_SHARD)
                elif case == "declared-bytes":
                    manifest["files"][_FRAMES]["bytes"] = index._MAX_SHARD + 65537
                    pin = self._write_manifest(out, manifest)
                else:
                    manifest["shards"] = 20001
                    pin = self._write_manifest(out, manifest)
                with self.assertRaises(ValueError):
                    self._next_batch(out, pin, [self.human.root])

    def test_reader_rejects_truncated_or_trailing_shard_stream(self):
        out, pin = self._publish("malformed-stream", [self.human.root])
        original = (out / _FRAMES).read_bytes()
        for case, data in (
            ("truncated", original[:-1]),
            ("trailing", original + b"trailing"),
        ):
            with self.subTest(case=case):
                pin = self._replace(out, _FRAMES, data)
                with self.assertRaises(ValueError):
                    self._next_batch(out, pin, [self.human.root])

    def test_reader_rejects_wrong_task_label_digest(self):
        for case in ("wrong-digest", "stale-digest"):
            with self.subTest(case=case):
                out, pin = self._publish(f"label-digest-{case}", [self.human.root])

                def edit_tasks(rows, case=case):
                    result = rows[0]["TG-B-WORLD"]
                    if case == "wrong-digest":
                        result["label_sha256"] = "0" * 64
                    else:
                        self.assertNotEqual(result["label_sha256"], "0" * 64)
                        result["labels"]["world"]["player"][0]["box"]["x_min"] = 0.0

                pin = self._rewrite(out, _TASKS, edit_tasks)
                with self.assertRaisesRegex(ValueError, "AL-LBL-01"):
                    self._next_batch(out, pin, [self.human.root])

    def _task_digest(self, result):
        leaves = {
            pointer: replay.LeafConclusion(**leaf)
            for pointer, leaf in result["leaves"].items()
        }
        return replay.validate_labels(
            replay.TaskLabels(result["labels"], leaves), frozenset(leaves),
        )

    def test_reader_rejects_basis_or_parent_label_mismatch(self):
        for case in ("basis-digest", "parent-label", "sibling-label"):
            with self.subTest(case=case):
                out, pin = self._publish(f"basis-{case}", [self.human.root])
                if case == "basis-digest":
                    def edit_basis(rows):
                        item = next(entry for entry in rows[0]["items"] if entry["view"] == "A")
                        item["basis"]["parent"] = "0" * 64
                    pin = self._rewrite(out, _SELECTION, edit_basis)
                else:
                    def edit_parent(rows, case=case):
                        result = rows[0]["TG-D-PLAYER" if case == "sibling-label" else "TG-2D-TRINKET"]
                        result["labels"]["value"] = int(result["labels"]["value"]) + 1
                        result["label_sha256"] = self._task_digest(result)
                    pin = self._rewrite(out, _TASKS, edit_parent)
                with self.assertRaisesRegex(
                    ValueError, "stored crop differs from its authoritative parent or geometry",
                ):
                    self._next_batch(out, pin, [self.human.root])

    def test_preflight_requires_exact_scopes_proofs_and_semantic_fingerprint(self):
        roots = [self.game.root]
        for case in ("semantics", "missing", "extra", "incomplete", "invalid"):
            with self.subTest(case=case):
                out, _ = self._publish(f"domains-{case}", roots)
                path = "reports/domains.json"
                proofs = json.loads((out / path).read_bytes())
                scope, = proofs
                if case == "semantics":
                    manifest = json.loads((out / "manifest.json").read_bytes())
                    manifest.pop("semantics_sha256")
                    pin = self._write_manifest(out, manifest)
                else:
                    if case == "missing":
                        proofs.clear()
                    elif case == "extra":
                        proofs[scope.replace("controlled", "human")] = proofs[scope]
                    elif case == "incomplete":
                        proofs[scope].pop("dictionary")
                    else:
                        proofs[scope]["rules"] = "not-certified"
                    pin = self._replace(out, path, json.dumps(proofs).encode())
                with self.assertRaises(ValueError):
                    self._next_batch(out, pin, roots)

    def test_preflight_rejects_disconnected_targets_or_conditions_in_any_view(self):
        for field in ("supervision", "conditions", "conditions_duplicate"):
            with self.subTest(field=field):
                roots = [self.game.root]
                out, _ = self._publish(f"target-{field}", roots)

                def edit(rows, field=field):
                    item = rows[-1]["items"][-1]
                    if field == "supervision":
                        item["supervision"]["labels"]["value"] += 1
                    else:
                        item["conditions"] = ["changed"] * (1 if field == "conditions" else 2)

                pin = self._rewrite(out, _SELECTION, edit)
                with self.assertRaises(ValueError):
                    self._next_batch(out, pin, roots, view="B")

    def test_preflight_rejects_repeated_uid_even_with_identical_selected_positions(self):
        roots = [self.game.root]
        out, _ = self._publish("duplicate-uid", roots)
        for relative in (_FRAMES, _TASKS, "index/crops-00000.jsonl.zst", _SELECTION):
            pin = self._rewrite(out, relative, lambda rows: rows.append(rows[0]))
        with self.assertRaisesRegex(ValueError, "same frame key"):
            self._next_batch(out, pin, roots)

    def test_malformed_sqlite_keys_fail_as_invalid_rows_before_read_or_merge(self):
        roots = [self.game.root]
        for i, (column, corrupt) in enumerate((
            (_FRAMES, lambda r: r["row"].update(frame_uid=[])),
            (_FRAMES, lambda r: r["row"].update(bind_token={})),
            (_FRAMES, lambda r: r["row"].update(timestamp_ns=None)),
            (_SELECTION, lambda r: r["items"][-1].update(input={})),
            (_SELECTION, lambda r: r["items"][-1].update(conditions=[[]])),
        )):
            with self.subTest(i=i):
                out, _ = self._publish(f"keys-{i}", roots)
                pin = self._rewrite(out, column, lambda rows, corrupt=corrupt: corrupt(rows[0]))
                with self.assertRaises(ValueError):
                    self._next_batch(out, pin, roots)
                with self.assertRaises(ValueError):
                    index.merge(self.root / f"bad-{i}", [(out, pin)], roots, self.policy)

    def test_reader_rejects_program_filled_training_supervision(self):
        for rule in ("AL-PRG-01", "AL-HUD-08"):
            with self.subTest(rule=rule):
                out, pin = self._publish(f"program-{rule}", [self.human.root])

                def edit_supervision(rows, rule=rule):
                    leaves = rows[0]["items"][0]["supervision"]["leaves"]
                    pointer = next(iter(leaves))
                    leaves[pointer]["rule_id"] = rule

                pin = self._rewrite(out, _SELECTION, edit_supervision)
                with self.assertRaisesRegex(
                    ValueError, "program-filled field in training supervision",
                ):
                    self._next_batch(out, pin, [self.human.root])

    def test_reader_rejects_controlled_scene_frame_mismatch(self):
        out, pin = self._publish("scene-mismatch", [self.game.root])
        pin = self._rewrite(
            out, _FRAMES, lambda rows: rows[0].__setitem__("layout", "b" * 64),
        )
        with self.assertRaisesRegex(ValueError, "source index mismatch"):
            self._next_batch(out, pin, [self.game.root])

    def test_reader_rejects_cross_partition_conflicts(self):
        controlled = _Fixture(
            self.root / "controlled-pair", origin="controlled", frames=2,
            color=(2, 3, 4, 255),
        )
        for position, row in enumerate(controlled.rows):
            scene = row["scene_ref"]["path"]
            controlled.put(scene, {
                **controlled.get(scene), "split": "train",
                "template": {"layout_sha256": ("a" if position == 0 else "b") * 64},
            })
            row["scene_ref"] = controlled.ref(scene)
        controlled.seal()
        policy = _policy(controlled)
        for case, expected in (
            ("shared-group", "cross-partition"),
            ("identical-input", "identical model input crosses partitions"),
        ):
            with self.subTest(case=case):
                out, pin = self._publish(f"partition-{case}", [controlled.root], policy)

                def edit_frames(rows, case=case):
                    rows[1]["split"] = "test"
                    if case == "identical-input":
                        rows[1]["session_id"] = "4" * 32
                        rows[1]["run_id"] = "5" * 32

                def edit_selection(rows):
                    rows[1]["split"] = "test"
                    for selected in rows[1]["selected"]:
                        selected[1] = 100

                self._rewrite(out, _FRAMES, edit_frames)
                self._rewrite(out, _SELECTION, edit_selection)
                # Make the forged shard and manifest internally consistent so
                # this still exercises grouping and cross-split RGB checks.
                manifest = json.loads((out / "manifest.json").read_bytes())
                counts = manifest["counts"]
                moved = self._decode(out / _SELECTION)[1]
                for n, _ in moved["selected"]:
                    view = moved["items"][n]["view"]
                    previous = f"controlled/train/{view}"
                    counts[previous] -= 1
                    if not counts[previous]:
                        del counts[previous]
                    key = f"controlled/test/{view}"
                    counts[key] = counts.get(key, 0) + 1
                pin = self._write_manifest(out, manifest)
                with self.assertRaisesRegex(ValueError, expected):
                    self._next_batch(out, pin, [controlled.root], split="test")


if __name__ == "__main__":
    unittest.main()
