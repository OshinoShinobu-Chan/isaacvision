"""Synthetic CLI vectors for shared iv-dataset/1 commands; no game or backend."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path

from isaacvision.dataset import __main__ as cli
from isaacvision.dataset import index
from isaacvision.dataset.capacity import estimate_capacity
from tests.test_dataset_index import _Fixture, _policy
from tests.test_dataset_source import _link_limitation

ROOT = Path(__file__).resolve().parents[1]
_PARAMS = {
    "attempted": [1000] * 7,
    "accepted": [100, 200, 300, 400, 300, 200, 100],
    "stored_bytes": [10000, 20000, 30000, 40000, 30000, 20000, 10000],
    "extra_frames": 16000,
    "extra_bytes_per_frame": 50,
    "shared_bytes": 1000000,
    "temporary_peak": 10000000000,
    "elapsed_seconds": 700.0,
    "room_b_overlap": 20000,
    "rejected_bytes": [9000, 8000, 7000, 6000, 7000, 8000, 9000],
}


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class _CliCase(unittest.TestCase):
    def run_cli(self, argv, *, policy=None):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = cli.main(argv, policy=policy)
        return code, stdout.getvalue(), stderr.getvalue()

    def run_module(self, *argv):
        return subprocess.run(
            [sys.executable, "-m", "isaacvision.dataset", *map(str, argv)],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )


class _CapacityCliTests(_CliCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_capacity_success_and_special_results_via_main_and_module(self):
        params = {
            **_PARAMS,
            "special_attempted": [200, 250, 300],
            "special_accepted": [20, 50, 60],
        }
        path = self.root / "params.json"
        _write_json(path, params)
        expected = estimate_capacity(
            params["attempted"], params["accepted"], params["stored_bytes"],
            extra_frames=params["extra_frames"],
            extra_bytes_per_frame=params["extra_bytes_per_frame"],
            shared_bytes=params["shared_bytes"],
            temporary_peak=params["temporary_peak"],
            elapsed_seconds=params["elapsed_seconds"],
            room_b_overlap=params["room_b_overlap"],
            rejected_bytes=params["rejected_bytes"],
            special_attempted=params["special_attempted"],
            special_accepted=params["special_accepted"],
        )
        code, stdout, stderr = self.run_cli(["capacity", str(path)])
        self.assertEqual((code, stderr), (0, ""))
        self.assertEqual(json.loads(stdout), expected)
        self.assertFalse(json.loads(stdout)["training_certified"])

        result = self.run_module("capacity", path)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), expected)

    def test_capacity_rejects_duplicate_unknown_missing_and_oversized_inputs(self):
        good = self.root / "good.json"
        _write_json(good, _PARAMS)
        raw = good.read_text(encoding="utf-8")
        duplicate = self.root / "duplicate.json"
        duplicate.write_text(raw[:-1] + ', "elapsed_seconds": 700.0}', encoding="utf-8")
        unknown = self.root / "unknown.json"
        _write_json(unknown, {**_PARAMS, "unexpected": 1})
        missing = self.root / "missing.json"
        _write_json(missing, {k: v for k, v in _PARAMS.items() if k != "elapsed_seconds"})
        bad_value = self.root / "bad-value.json"
        _write_json(bad_value, {**_PARAMS, "extra_frames": True})
        oversized = self.root / "oversized.json"
        oversized.write_bytes(b" " * (cli.MAX_JSON_BYTES + 1))

        for path, fragment in (
            (duplicate, "duplicate JSON key"),
            (unknown, "unknown fields"),
            (missing, "missing fields"),
            (bad_value, "non-negative integer"),
            (oversized, "exceeds"),
        ):
            with self.subTest(path=path.name):
                code, stdout, stderr = self.run_cli(["capacity", str(path)])
                self.assertEqual(code, 2)
                self.assertEqual(stdout, "")
                self.assertIn(fragment, stderr)

    def test_capacity_rejects_symlinked_parameter_file(self):
        good = self.root / "good.json"
        _write_json(good, _PARAMS)
        link = self.root / "link.json"
        try:
            os.symlink(good, link)
        except (OSError, NotImplementedError) as exc:
            if not _link_limitation(exc):
                raise
            self.skipTest(f"symbolic links unavailable: {exc}")
        code, stdout, stderr = self.run_cli(["capacity", str(link)])
        self.assertEqual(code, 2)
        self.assertEqual(stdout, "")
        self.assertIn("regular file", stderr)

    def test_capacity_enforces_strict_json_forms_and_exact_size_boundaries(self):
        cases = [
            ("nan", b'{"bad": NaN}', "invalid JSON constant"),
            ("positive-overflow", b'{"bad": 1e999}', "non-finite"),
            ("lone-surrogate", b'{"bad": "\\ud800"}', "invalid strict JSON"),
            ("non-utf8", b'{"bad": "\xff"}', "invalid strict JSON"),
            ("deep-structure", b'{"bad": ' + b"[" * 10000 + b"]" * 10000 + b"}",
             "invalid strict JSON"),
        ]
        for name, content, fragment in cases:
            path = self.root / f"{name}.json"
            path.write_bytes(content)
            with self.subTest(name=name):
                code, stdout, stderr = self.run_cli(["capacity", str(path)])
                self.assertEqual(code, 2)
                self.assertEqual(stdout, "")
                self.assertIn("invalid strict JSON", stderr)
                self.assertIn(fragment, stderr)

        encoded = json.dumps(_PARAMS).encode("utf-8")
        exact = self.root / "exact.json"
        exact.write_bytes(encoded + b" " * (cli.MAX_JSON_BYTES - len(encoded)))
        code, stdout, stderr = self.run_cli(["capacity", str(exact)])
        self.assertEqual((code, stderr), (0, ""))
        self.assertFalse(json.loads(stdout)["training_certified"])

        too_large = self.root / "too-large.json"
        too_large.write_bytes(exact.read_bytes() + b" ")
        code, stdout, stderr = self.run_cli(["capacity", str(too_large)])
        self.assertEqual(code, 2)
        self.assertEqual(stdout, "")
        self.assertIn("exceeds", stderr)

    def test_capacity_handles_required_room_overlap_and_rejected_byte_fields(self):
        base = {
            key: value for key, value in _PARAMS.items()
            if key not in ("room_b_overlap", "rejected_bytes")
        }
        path = self.root / "missing-rejected.json"
        _write_json(path, base)
        code, stdout, stderr = self.run_cli(["capacity", str(path)])
        self.assertEqual((code, stderr), (0, ""))
        report = json.loads(stdout)
        self.assertFalse(report["capacity_within_limits"])
        self.assertEqual(report["gaps"]["estimate.rejected_bytes"],
                         {"actual": 0, "minimum": 1})
        self.assertIsNone(report["totals"]["estimated_rejected_bytes"])
        self.assertIsNone(report["totals"]["predicted_sealed_bytes"])
        self.assertIsNone(report["totals"]["predicted_sealed_bytes_with_margin"])
        self.assertEqual(report["totals"]["room_b_overlap"], 20000)
        self.assertEqual(report["totals"]["required_extra_frames"], 4000)
        self.assertEqual(report["totals"]["b_union_e_frames"], 84000)

        valid = {
            **base,
            "room_b_overlap": 24000,
            "rejected_bytes": _PARAMS["rejected_bytes"],
            "extra_frames": 0,
            "extra_bytes_per_frame": 0,
        }
        path = self.root / "explicit-overlap.json"
        _write_json(path, valid)
        code, stdout, stderr = self.run_cli(["capacity", str(path)])
        self.assertEqual((code, stderr), (0, ""))
        report = json.loads(stdout)
        self.assertTrue(report["capacity_within_limits"])
        self.assertEqual(report["totals"]["required_extra_frames"], 0)

        extended = {**valid, "room_frames": 82_721, "room_b_overlap": 80_000,
                    "extra_frames": 2_721, "extra_bytes_per_frame": 50}
        _write_json(path, extended)
        code, stdout, stderr = self.run_cli(["capacity", str(path)])
        self.assertEqual((code, stderr), (0, ""))
        totals = json.loads(stdout)["totals"]
        self.assertEqual((totals["room_frames"], totals["room_b_overlap"],
                          totals["required_reused_frames"],
                          totals["required_extra_frames"]), (82_721, 80_000, 68_935, 2_721))

        invalid = [
            ("rooms-too-few", {**base, "room_frames": 23_999}, "room_frames"),
            ("overlap-infeasible", {**extended, "room_b_overlap": 68_934}, "room_b_overlap"),
            ("overlap-low", {**base, "room_b_overlap": 19999}, "room_b_overlap"),
            ("overlap-high", {**base, "room_b_overlap": 24001}, "room_b_overlap"),
            ("overlap-bool", {**base, "room_b_overlap": True}, "room_b_overlap"),
            ("rejected-length", {**base, "rejected_bytes": [0] * 6}, "rejected_bytes"),
            ("rejected-zero", {**base, "rejected_bytes": [0] * 7}, "rejected_bytes"),
            ("rejected-missing",
             {**_PARAMS, "attempted": [100] * 7, "accepted": [100] * 7,
              "stored_bytes": [10000] * 7, "rejected_bytes": [1] * 7},
             "rejected_bytes"),
        ]
        for name, params, fragment in invalid:
            path = self.root / f"{name}.json"
            _write_json(path, params)
            with self.subTest(name=name):
                code, stdout, stderr = self.run_cli(["capacity", str(path)])
                self.assertEqual(code, 2)
                self.assertEqual(stdout, "")
                self.assertIn(fragment, stderr)

    def test_capacity_accepts_optional_retained_history_pair_and_rejects_bad_pairs(self):
        params = {
            **_PARAMS, "retained_frames": 2_000, "retained_bytes": 3_000_000,
        }
        path = self.root / "retained.json"
        _write_json(path, params)
        expected = estimate_capacity(
            params["attempted"], params["accepted"], params["stored_bytes"],
            extra_frames=params["extra_frames"],
            extra_bytes_per_frame=params["extra_bytes_per_frame"],
            shared_bytes=params["shared_bytes"],
            temporary_peak=params["temporary_peak"],
            elapsed_seconds=params["elapsed_seconds"],
            room_b_overlap=params["room_b_overlap"],
            rejected_bytes=params["rejected_bytes"],
            retained_frames=params["retained_frames"],
            retained_bytes=params["retained_bytes"],
        )
        code, stdout, stderr = self.run_cli(["capacity", str(path)])
        self.assertEqual((code, stderr), (0, ""))
        report = json.loads(stdout)
        self.assertEqual(report, expected)
        self.assertEqual(report["totals"]["retained_frames"], 2_000)
        self.assertEqual(report["totals"]["retained_bytes"], 3_000_000)
        self.assertEqual(report["totals"]["combined_parent_frames"], 98_000)
        self.assertEqual(
            report["totals"]["combined_sealed_bytes_with_margin"],
            report["totals"]["predicted_sealed_bytes_with_margin"] + 3_000_000,
        )

        omitted = self.root / "omitted.json"
        _write_json(omitted, _PARAMS)
        code, stdout, stderr = self.run_cli(["capacity", str(omitted)])
        self.assertEqual((code, stderr), (0, ""))
        legacy = json.loads(stdout)
        for key in (
            "retained_frames", "retained_bytes",
            "combined_parent_frames", "combined_sealed_bytes_with_margin",
        ):
            self.assertNotIn(key, legacy["totals"])

        invalid = [
            ("retained-only-frames", {**_PARAMS, "retained_frames": 1}, "provided together"),
            ("retained-null-frames",
             {**_PARAMS, "retained_frames": None}, "provided together"),
            ("retained-negative-frames",
             {**_PARAMS, "retained_frames": -1, "retained_bytes": 0}, "retained_frames"),
            ("retained-bool-frames",
             {**_PARAMS, "retained_frames": True, "retained_bytes": 0}, "retained_frames"),
        ]
        for name, bad_params, fragment in invalid:
            path = self.root / f"{name}.json"
            _write_json(path, bad_params)
            with self.subTest(name=name):
                code, stdout, stderr = self.run_cli(["capacity", str(path)])
                self.assertEqual(code, 2)
                self.assertEqual(stdout, "")
                self.assertIn(fragment, stderr)

class _ReadCliTests(_CliCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.configs = self.root / "configs"
        self.configs.mkdir()
        self.human = _Fixture(self.configs / "human", frames=2)
        self.policy = _policy(self.human)
        self.release = self.root / "release"
        self.pin = index.publish(self.release, [self.human.root], self.policy)
        self.sources = self.configs / "sources.json"
        self.write_sources(["human"])

    def write_sources(self, entries):
        _write_json(self.sources, {"sources": entries})

    def test_read_streams_batches_and_image_statistics_without_writing_pixels(self):
        before = {
            str(path.relative_to(self.root)): path.read_bytes()
            for base in (self.release, self.human.root)
            for path in base.rglob("*") if path.is_file()
        }
        code, stdout, stderr = self.run_cli([
            "read", str(self.release), "--pin", self.pin, "--split", "train",
            "--view", "D", "--sources", str(self.sources), "--batch-size", "3",
        ])
        self.assertEqual((code, stderr), (0, ""))
        report = json.loads(stdout)
        self.assertNotIn("rgb", stdout)
        self.assertEqual(report["count"], 8)
        self.assertFalse(report["local_projection_checked"])
        self.assertEqual(report["batches"], 3)
        self.assertEqual(report["image_bytes"], {
            "total": 8 * 12 * 12 * 3,
            "min": 12 * 12 * 3,
            "max": 12 * 12 * 3,
            "sizes": [{"width": 12, "height": 12, "count": 8, "bytes": 8 * 12 * 12 * 3}],
        })
        after = {
            str(path.relative_to(self.root)): path.read_bytes()
            for base in (self.release, self.human.root)
            for path in base.rglob("*") if path.is_file()
        }
        self.assertEqual(after, before)

        code, stdout, stderr = self.run_cli([
            "read", str(self.release), "--pin", self.pin, "--split", "train",
            "--view", "B", "--sources", str(self.sources), "--batch-size", "1",
        ])
        self.assertEqual((code, stderr), (0, ""))
        full = json.loads(stdout)
        self.assertEqual(full["count"], 1)
        self.assertEqual(full["batches"], 1)
        self.assertEqual(full["image_bytes"]["total"], 854 * 480 * 3)

        result = self.run_module(
            "read", self.release, "--pin", self.pin, "--split", "train",
            "--view", "B", "--sources", self.sources,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["count"], 1)

    def test_read_policy_controls_local_projection_check_and_never_exports_training_samples(self):

        args = ["read", str(self.release), "--pin", self.pin, "--split", "train",
                "--view", "D", "--sources", str(self.sources)]
        code, stdout, stderr = self.run_cli(args, policy=self.policy)
        self.assertEqual((code, stderr), (0, ""))
        report = json.loads(stdout)
        self.assertTrue(report["local_projection_checked"])
        self.assertFalse({"labels", "rgb", "leaves", "context"} & report.keys())
        code, stdout, stderr = self.run_cli(args, policy=replace(self.policy, project=lambda *args: []))
        self.assertEqual((code, stdout), (2, ""))
        self.assertIn("local projection", stderr)

    def test_read_requires_explicit_pin_and_rejects_selection_or_tamper(self):
        base = [
            "read", str(self.release), "--split", "train", "--view", "B",
            "--sources", str(self.sources),
        ]
        with self.assertRaises(SystemExit) as raised:
            self.run_cli(base)
        self.assertEqual(raised.exception.code, 2)

        for pin, fragment in (
            ("0" * 64, "untrusted"),
            ("A" * 64, "SHA-256 pin"),
        ):
            with self.subTest(pin=pin[:3]):
                code, stdout, stderr = self.run_cli([*base, "--pin", pin])
                self.assertEqual(code, 2)
                self.assertEqual(stdout, "")
                self.assertIn(fragment, stderr)

        invalid_selections = [
            [*base, "--pin", self.pin, "--batch-size", "0"],
            [*base, "--pin", self.pin, "--batch-size", "129"],
            ["read", str(self.release), "--pin", self.pin, "--split", "validation",
             "--view", "B", "--sources", str(self.sources), "--subset", "50"],
        ]
        for argv in invalid_selections:
            with self.subTest(argv=argv):
                code, stdout, stderr = self.run_cli(argv)
                self.assertEqual(code, 2)
                self.assertEqual(stdout, "")
                self.assertIn("invalid training batch", stderr)

        damaged = self.root / "damaged"
        shutil.copytree(self.release, damaged)
        shard = damaged / "index/tasks-00000.jsonl.zst"
        shard.write_bytes(shard.read_bytes()[:-1])
        code, stdout, stderr = self.run_cli([
            "read", str(damaged), "--pin", self.pin, "--split", "train",
            "--view", "B", "--sources", str(self.sources),
        ])
        self.assertEqual(code, 2)
        self.assertEqual(stdout, "")
        self.assertIn("changed dataset", stderr)

    def test_read_rejects_incomplete_unsafe_and_oversized_source_manifests(self):
        self.write_sources(["human"])
        raw = self.sources.read_text(encoding="utf-8")
        cases = [
            ("missing-field", "{}", "sources"),
            ("unknown-field", json.dumps({"sources": ["human"], "extra": 1}), "exactly"),
            ("empty", json.dumps({"sources": []}), "sources"),
            ("absolute", json.dumps({"sources": [str(self.human.root)]}), "relative"),
            ("parent-traversal", json.dumps({"sources": ["../human"]}), "relative"),
            ("windows-traversal", json.dumps({"sources": ["..\\outside"]}), "relative"),
            ("self-directory", json.dumps({"sources": ["."]}), "relative"),
            ("duplicate-path", json.dumps({"sources": ["human", "./human"]}),
             "duplicate source path"),
            ("missing-source", json.dumps({"sources": ["absent"]}), "absent"),
            ("duplicate-key", raw[:-1] + ', "sources": ["human"]}', "duplicate JSON key"),
        ]
        for name, content, fragment in cases:
            with self.subTest(name=name):
                self.sources.write_text(content, encoding="utf-8")
                code, stdout, stderr = self.run_cli([
                    "read", str(self.release), "--pin", self.pin, "--split", "train",
                    "--view", "B", "--sources", str(self.sources),
                ])
                self.assertEqual(code, 2)
                self.assertEqual(stdout, "")
                self.assertIn(fragment, stderr)
        self.sources.write_bytes(b" " * (cli.MAX_SOURCES_BYTES + 1))
        code, stdout, stderr = self.run_cli([
            "read", str(self.release), "--pin", self.pin, "--split", "train",
            "--view", "B", "--sources", str(self.sources),
        ])
        self.assertEqual(code, 2)
        self.assertEqual(stdout, "")
        self.assertIn("exceeds", stderr)

        missing = self.root / "absent-sources.json"
        code, _, stderr = self.run_cli([
            "read", str(self.release), "--pin", self.pin, "--split", "train",
            "--view", "B", "--sources", str(missing),
        ])
        self.assertEqual(code, 2)
        self.assertIn("cannot inspect", stderr)

    def test_read_rejects_symlinked_sources_manifest(self):
        link = self.configs / "linked-sources.json"
        try:
            os.symlink(self.sources, link)
        except (OSError, NotImplementedError) as exc:
            if not _link_limitation(exc):
                raise
            self.skipTest(f"symbolic links unavailable: {exc}")
        with self.assertRaisesRegex(ValueError, "regular file"):
            cli._load_sources(link)

    def test_sources_manifest_uses_dedicated_size_and_count_limits(self):
        self.assertGreater(cli.MAX_SOURCES_BYTES, cli.MAX_JSON_BYTES)
        self.assertGreater(cli.MAX_SOURCES_ITEMS, cli.MAX_MANIFEST_ITEMS)
        original_bytes, original_items = cli.MAX_SOURCES_BYTES, cli.MAX_SOURCES_ITEMS
        try:
            cli.MAX_SOURCES_BYTES = 128
            exact = self.configs / "source-bytes-exact.json"
            _write_json(exact, {"sources": ["a"]})
            exact.write_bytes(
                exact.read_bytes() + b" " * (cli.MAX_SOURCES_BYTES - exact.stat().st_size)
            )
            self.assertEqual(len(cli._load_sources(exact)), 1)
            over = self.configs / "source-bytes-over.json"
            over.write_bytes(exact.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "exceeds 128 bytes"):
                cli._load_sources(over)

            cli.MAX_SOURCES_ITEMS = 2
            items_exact = self.configs / "source-items-exact.json"
            _write_json(items_exact, {"sources": ["a", "b"]})
            self.assertEqual(len(cli._load_sources(items_exact)), 2)
            items_over = self.configs / "source-items-over.json"
            _write_json(items_over, {"sources": ["a", "b", "c"]})
            with self.assertRaisesRegex(ValueError, r"1\.\.2 relative paths"):
                cli._load_sources(items_over)
        finally:
            cli.MAX_SOURCES_BYTES = original_bytes
            cli.MAX_SOURCES_ITEMS = original_items

    def test_read_rejects_rooted_ambiguous_and_out_of_bounds_relative_paths(self):
        base = self.release
        for good, relative in (
            ("human", "human"),
            ("a/./b", "a/b"),
            (r"a\b", "a/b"),
            ("a" * 4096, "a" * 4096),
        ):
            with self.subTest(path=good):
                self.assertEqual(
                    cli._relative_path(base, good, "path"),
                    Path(os.path.normpath(os.path.abspath(base / relative))),
                )
        for bad in (
            "", ".", "..", "../human", "..\\human",
            "a/../b", "a\\..\\b", "a\0b", "a" * 4097, "a.", "a/ ",
            "/human", "\\human", "a/b:stream", "a/NUL.txt", "a/COM1",
            "C:human", "C:/human", "\\\\server\\share\\human",
            "\\\\?\\C:\\human", None, 1,
        ):
            with self.subTest(path=bad), self.assertRaisesRegex(ValueError, "relative"):
                cli._relative_path(base, bad, "path")

        for entry in (
            "\\human", "C:\\human", "C:human", "\\\\server\\share\\human",
            "../human", "..\\human", ".",
        ):
            with self.subTest(manifest=entry):
                self.write_sources([entry])
                code, stdout, stderr = self.run_cli([
                    "read", str(self.release), "--pin", self.pin, "--split", "train",
                    "--view", "B", "--sources", str(self.sources),
                ])
                self.assertEqual(code, 2)
                self.assertEqual(stdout, "")
                self.assertIn("relative", stderr)

    def test_manifests_resolve_windows_and_posix_separators_identically(self):
        for load, name, entries in (
            (cli._load_sources, "sources", ["a/b", r"a\b"]),
            (cli._load_releases, "releases", [
                {"path": "a/b", "pin": "a" * 64}, {"path": r"a\b", "pin": "b" * 64}]),
        ):
            path = self.configs / f"alias-{name}.json"
            _write_json(path, {name: entries})
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "duplicate"):
                load(path)

    def test_relative_paths_reject_existing_links_that_escape_manifest_directory(self):
        base = self.root / "link-base"
        base.mkdir()
        outside = self.root / "link-outside"
        outside.mkdir()
        (base / "real").mkdir()
        escaping = base / "escape"
        inside = base / "inside"
        try:
            os.symlink(outside, escaping, target_is_directory=True)
            os.symlink(base / "real", inside, target_is_directory=True)
        except (OSError, NotImplementedError) as exc:
            if not _link_limitation(exc):
                raise
            self.skipTest(f"symbolic links unavailable: {exc}")
        with self.assertRaisesRegex(ValueError, "escapes|relative"):
            cli._relative_path(base, "escape/child", "path")
        with self.assertRaisesRegex(ValueError, "escapes|relative"):
            cli._relative_path(base, "escape", "path")
        self.assertEqual(
            cli._relative_path(base, "inside/child", "path"),
            Path(os.path.normpath(os.path.abspath(base / "inside/child"))),
        )

        manifest = base / "sources.json"
        _write_json(manifest, {"sources": ["escape/child"]})
        with self.assertRaisesRegex(ValueError, "escapes|relative"):
            cli._load_sources(manifest)
        _write_json(manifest, {"sources": ["inside/child", "real/child"]})
        with self.assertRaisesRegex(ValueError, "duplicate source path"):
            cli._load_sources(manifest)

        releases = base / "releases.json"
        _write_json(releases, {"releases": [
            {"path": "escape/child", "pin": "a" * 64},
        ]})
        with self.assertRaisesRegex(ValueError, "escapes|relative"):
            cli._load_releases(releases)

    @unittest.skipUnless(os.name == "nt", "Windows junctions are Windows-only")
    def test_relative_paths_reject_windows_junction_escaping_manifest_directory(self):
        import _winapi

        base = self.root / "junction-base"
        base.mkdir()
        outside = self.root / "junction-outside"
        outside.mkdir()
        junction = base / "escape"
        try:
            _winapi.CreateJunction(str(outside), str(junction))
        except (OSError, NotImplementedError) as exc:
            if not _link_limitation(exc):
                raise
            self.skipTest(f"junctions unavailable: {exc}")
        try:
            with self.assertRaisesRegex(ValueError, "escapes|relative"):
                cli._relative_path(base, "escape/child", "path")
        finally:
            try:
                os.rmdir(junction)
            except FileNotFoundError:
                pass


class _ReleaseCliTests(_CliCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.human = _Fixture(self.root / "human", frames=2)
        self.game = _Fixture(
            self.root / "controlled", origin="controlled", frames=1, color=(2, 3, 4, 255),
        )
        self.layout("train")
        self.policy = _policy(self.human, self.game)
        self.configs = self.root

    def layout(self, split):
        game = self.game
        scene = game.rows[0]["scene_ref"]["path"]
        game.put(scene, {**game.get(scene), "split": split, "template": {"layout_sha256": "a" * 64}})
        game.rows[0]["scene_ref"] = game.ref(scene)
        game.seal()

    def sources(self, name, entries):
        path = self.configs / name
        _write_json(path, {"sources": entries})
        return path

    def test_publish_and_merge_reject_missing_or_invalid_policy_and_explain(self):
        for command, extra in (
            ("publish", ["--sources", str(self.configs / "sources.json")]),
            ("merge", ["--releases", str(self.configs / "releases.json"),
                       "--sources", str(self.configs / "sources.json")]),
        ):
            output = self.root / f"refused-{command}"
            code, stdout, stderr = self.run_cli([command, str(output), *extra])
            self.assertEqual(code, 2)
            self.assertEqual(stdout, "")
            self.assertIn("explicit local ReleasePolicy", stderr)
            self.assertIn("local Python", stderr)
            self.assertFalse(output.exists())

            code, _, stderr = self.run_cli(
                [command, str(output), *extra], policy=object(),
            )
            self.assertEqual(code, 2)
            self.assertIn("ReleasePolicy instance", stderr)
            self.assertFalse(output.exists())

        result = self.run_module(
            "publish", self.root / "module-refused", "--sources",
            self.configs / "sources.json",
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("explicit local ReleasePolicy", result.stderr)
        self.assertFalse((self.root / "module-refused").exists())

    def test_publish_requires_local_policy_and_outputs_its_new_manifest_pin(self):
        sources = self.sources("human.json", ["human"])
        output = self.root / "published"
        code, stdout, stderr = self.run_cli(
            ["publish", str(output), "--sources", str(sources)], policy=self.policy,
        )
        self.assertEqual((code, stderr), (0, ""))
        pin = json.loads(stdout)["pin"]
        manifest = (output / "manifest.json").read_bytes()
        self.assertEqual(pin, hashlib.sha256(manifest).hexdigest())
        self.assertEqual(json.loads(manifest)["format"], "iv-dataset/1")

        code, stdout, stderr = self.run_cli(
            ["publish", str(output), "--sources", str(sources)], policy=self.policy,
        )
        self.assertEqual(code, 2)
        self.assertEqual(stdout, "")
        self.assertIn("FileExistsError", stderr)
        self.assertEqual((output / "manifest.json").read_bytes(), manifest)

        unknown = self.configs / "unknown.json"
        _write_json(unknown, {"sources": ["human"], "unexpected": []})
        duplicate = self.configs / "duplicate.json"
        duplicate.write_text(
            '{"sources": ["human"], "sources": ["human"]}', encoding="utf-8",
        )
        oversized = self.configs / "oversized.json"
        oversized.write_bytes(b" " * (cli.MAX_JSON_BYTES + 1))
        for name, manifest in (
            ("missing", self.configs / "missing.json"),
            ("empty", self.sources("empty.json", [])),
            ("unknown", unknown),
            ("duplicate", duplicate),
            ("oversized", oversized),
            ("missing-source", self.sources("missing-source.json", ["absent"])),
        ):
            target = self.root / f"failed-{name}"
            with self.subTest(name=name):
                code, stdout, stderr = self.run_cli(
                    ["publish", str(target), "--sources", str(manifest)], policy=self.policy,
                )
                self.assertEqual(code, 2)
                self.assertEqual(stdout, "")
                self.assertTrue(stderr)
                self.assertFalse(target.exists())

    def test_explicit_scoped_cli_checks_the_combined_domain_set(self):
        fixtures = (self.game, self.human)
        specs = [((f.origin, f.manifest["environment_sha256"], f.backend, f.version,
                   f.width, f.height), _policy(f)) for f in fixtures]
        policy = index.ScopedPolicies(specs)
        specs.clear()
        sources = self.sources("all.json", ["controlled", "human"])
        release = self.root / "released"
        code, output, error = self.run_cli(
            ["publish", str(release), "--sources", str(sources)], policy=policy)
        self.assertEqual((code, error), (0, ""))
        pin = json.loads(output)["pin"]
        paths = self.root / "releases.json"
        _write_json(paths, {"releases": [{"path": release.name, "pin": pin}]})
        merged = self.root / "mixed"
        code, output, error = self.run_cli([
            "merge", str(merged), "--releases", str(paths), "--sources", str(sources),
        ], policy=policy)
        self.assertEqual((code, error, json.loads(output)["pin"]), (0, "", pin))
        code, output, error = self.run_cli([
            "read", str(merged), "--pin", pin, "--split", "train", "--view", "B", "--sources", str(sources),
        ], policy=policy)
        self.assertEqual((code, error), (0, ""))
        self.assertTrue(json.loads(output)["local_projection_checked"])
        self.assertEqual(json.loads(output)["count"], 2)
        target = self.root / "missing"
        code, _, error = self.run_cli(
            ["publish", str(target), "--sources", str(self.sources("part.json", ["human"]))], policy=policy)
        self.assertEqual(code, 2)
        self.assertIn("scope", error)
        self.assertFalse(target.exists())

    def test_merge_consumes_explicit_pins_and_outputs_new_pin(self):
        human_sources = self.sources("human.json", ["human"])
        game_sources = self.sources("controlled.json", ["controlled"])
        outputs = []
        for name, sources in (("human-release", human_sources),
                              ("controlled-release", game_sources)):
            target = self.root / name
            code, stdout, stderr = self.run_cli(
                ["publish", str(target), "--sources", str(sources)], policy=self.policy,
            )
            self.assertEqual((code, stderr), (0, ""))
            outputs.append((target, json.loads(stdout)["pin"]))
        (_human_release, human_pin), (_game_release, game_pin) = outputs

        releases = self.configs / "releases.json"
        _write_json(releases, {"releases": [
            {"path": "human-release", "pin": human_pin},
            {"path": "controlled-release", "pin": game_pin},
        ]})
        all_sources = self.sources("all-sources.json", ["human", "controlled"])
        merged = self.root / "merged"
        code, stdout, stderr = self.run_cli([
            "merge", str(merged), "--releases", str(releases),
            "--sources", str(all_sources),
        ], policy=self.policy)
        self.assertEqual((code, stderr), (0, ""))
        merged_pin = json.loads(stdout)["pin"]
        self.assertNotIn(merged_pin, {human_pin, game_pin})
        self.assertEqual(
            merged_pin, hashlib.sha256((merged / "manifest.json").read_bytes()).hexdigest(),
        )

        code, stdout, stderr = self.run_cli([
            "read", str(merged), "--pin", merged_pin, "--split", "train",
            "--view", "B", "--sources", str(all_sources), "--batch-size", "1",
        ])
        self.assertEqual((code, stderr), (0, ""))
        self.assertEqual(json.loads(stdout)["count"], 2)

    def test_merge_rejects_bad_release_manifests_pins_and_missing_inputs(self):
        sources = self.sources("human.json", ["human"])
        release = self.root / "release"
        code, stdout, stderr = self.run_cli(
            ["publish", str(release), "--sources", str(sources)], policy=self.policy,
        )
        self.assertEqual((code, stderr), (0, ""))
        pin = json.loads(stdout)["pin"]
        all_sources = self.sources("all-sources.json", ["human", "controlled"])
        releases = self.configs / "releases.json"

        cases = [
            ("unknown-field", json.dumps({"releases": [], "extra": 1}), "exactly"),
            ("entry-fields", json.dumps({"releases": [
                {"path": "release", "pin": pin, "extra": 1},
            ]}), "exactly"),
            ("short-pin", json.dumps({"releases": [
                {"path": "release", "pin": "a" * 63},
            ]}), "SHA-256 pin"),
            ("absolute", json.dumps({"releases": [
                {"path": str(release), "pin": pin},
            ]}), "relative"),
            ("parent-traversal", json.dumps({"releases": [
                {"path": "../release", "pin": pin},
            ]}), "relative"),
            ("windows-traversal", json.dumps({"releases": [
                {"path": "..\\release", "pin": pin},
            ]}), "relative"),
            ("duplicate-path", json.dumps({"releases": [
                {"path": "release", "pin": pin},
                {"path": "./release", "pin": pin},
            ]}), "duplicate release path"),
            ("duplicate-pin", json.dumps({"releases": [
                {"path": "release", "pin": pin},
                {"path": "other", "pin": pin},
            ]}), "duplicate release pin"),
            ("wrong-pin", json.dumps({"releases": [
                {"path": "release", "pin": "0" * 64},
            ]}), "untrusted"),
            ("missing-release", json.dumps({"releases": [
                {"path": "absent", "pin": "0" * 64},
            ]}), "absent"),
            ("duplicate-key", json.dumps({"releases": [
                {"path": "release", "pin": pin},
            ]})[:-1] + ', "releases": []}', "duplicate JSON key"),
        ]
        for name, content, fragment in cases:
            releases.write_text(content, encoding="utf-8")
            target = self.root / f"merge-failed-{name}"
            with self.subTest(name=name):
                code, stdout, stderr = self.run_cli([
                    "merge", str(target), "--releases", str(releases),
                    "--sources", str(all_sources if name != "missing-release" else sources),
                ], policy=self.policy)
                self.assertEqual(code, 2)
                self.assertEqual(stdout, "")
                self.assertIn(fragment, stderr)
                self.assertFalse(target.exists())

        _write_json(releases, {"releases": [
            {"path": "release", "pin": pin},
        ]})
        releases.write_bytes(b" " * (cli.MAX_JSON_BYTES + 1))
        target = self.root / "merge-failed-oversized"
        code, stdout, stderr = self.run_cli([
            "merge", str(target), "--releases", str(releases),
            "--sources", str(all_sources),
        ], policy=self.policy)
        self.assertEqual(code, 2)
        self.assertEqual(stdout, "")
        self.assertIn("exceeds", stderr)
        self.assertFalse(target.exists())

        too_many = self.configs / "too-many-releases.json"
        _write_json(too_many, {"releases": [
            {"path": "release", "pin": pin}
        ] * (cli.MAX_MANIFEST_ITEMS + 1)})
        self.assertLess(too_many.stat().st_size, cli.MAX_JSON_BYTES)
        self.assertGreater(too_many.stat().st_size, 0)
        target = self.root / "merge-failed-old-item-limit"
        code, stdout, stderr = self.run_cli([
            "merge", str(target), "--releases", str(too_many),
            "--sources", str(all_sources),
        ], policy=self.policy)
        self.assertEqual(code, 2)
        self.assertEqual(stdout, "")
        self.assertIn(f"1..{cli.MAX_MANIFEST_ITEMS} entries", stderr)
        self.assertFalse(target.exists())

        _write_json(releases, {"releases": [
            {"path": "release", "pin": pin},
        ]})
        missing_sources = self.sources("missing-sources.json", ["absent"])
        target = self.root / "merge-failed-missing-source"
        code, stdout, stderr = self.run_cli([
            "merge", str(target), "--releases", str(releases),
            "--sources", str(missing_sources),
        ], policy=self.policy)
        self.assertEqual(code, 2)
        self.assertEqual(stdout, "")
        self.assertIn("absent", stderr)
        self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
