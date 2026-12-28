"""Synthetic interchange vectors with no game assets or private data."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

import zstandard as zstd

from isaacvision.capture import archive
from isaacvision.capture.archive import Archive
from isaacvision.capture.trace import trace_summary
from isaacvision.dataset import iter_source, verify_source
from isaacvision.dataset.source import SourceError, _not_diagnostic

_LINK_ERRNOS = frozenset(
    value for name in ("EACCES", "EMLINK", "ENOSYS", "EOPNOTSUPP",
                       "ENOTSUP", "EPERM", "EROFS", "EXDEV")
    if (value := getattr(errno, name, None)) is not None
)
_LINK_WINERRORS = frozenset({
    1,    # ERROR_INVALID_FUNCTION: filesystem does not support links
    5,    # ERROR_ACCESS_DENIED: link creation is not permitted
    17,   # ERROR_NOT_SAME_DEVICE: hard links cannot cross volumes
    50,   # ERROR_NOT_SUPPORTED: filesystem does not support links
    1314, # ERROR_PRIVILEGE_NOT_HELD: Windows symlink privilege is absent
})


def _link_limitation(exc: BaseException) -> bool:
    """Return whether a failed link creation reflects a known platform limit."""
    if isinstance(exc, NotImplementedError):
        return True
    if not isinstance(exc, OSError):
        return False
    return (exc.errno in _LINK_ERRNOS
            or getattr(exc, "winerror", None) in _LINK_WINERRORS)


def _remove_junction(path: Path) -> None:
    """Remove a directory junction itself without touching its target."""
    try:
        os.rmdir(path)
    except FileNotFoundError:
        pass


def _sha(data):
    return hashlib.sha256(data).hexdigest()


class _Fixture:
    def __init__(self, root: Path, *, origin="human", frames=2, split=False, meta_edit=None,
                 trace=b"", color=(5, 10, 20, 255), pixels=None, size=(16, 9)):
        self.root = root
        self.origin = origin
        self.width, self.height = size
        self.pixels = bytes(color) * (self.width * self.height) if pixels is None else pixels
        self.session, self.run, self.segment = "1" * 32, "2" * 32, "3" * 32
        self.backend, self.version = "synthetic", "1.0"
        self.manifest = {
            "format": "iv-source/1", "origin": origin, "schema_version": "2.0",
            "view_profile": "iv480-area-v1", "session_id": self.session, "run_id": self.run,
            "segment_id": self.segment, "backend_id": self.backend, "backend_version": self.version,
            "frames": frames, "state": "pending",
        }
        self.put("environment.json", {
            "game": {"fixture": "not-game-environment"}, "config": {"hud_offset": "1.0000"},
            "mods": [], "resources": {"fixture": "square"}, "fonts": {"fixture": "none"},
            "shaders": {"fixture": "solid"}, "capture": {"id": "synthetic"}, "os": "test",
            "gpu": "software-fixture", "render_pipeline": "fixture", "options": {"fixture": True},
        })
        self.manifest["environment_sha256"] = self.ref("environment.json")["sha256"]
        self.put("summary.json", {
            "format": "IVC1", "codec": "lossless", "frames": frames, "sealed_frames": frames,
            "partial_blocks": 0, "session_id": self.session, "run_id": self.run,
            "training_eligible": False, "replay_complete": False, "status": "closed",
        })
        self.put("evidence/solid.bin", b"synthetic draw data")
        self.rows = []
        archive = Archive(root, "lossless", lambda _: True)
        for i in range(frames):
            step = f"step-{i}"
            plan, episode = "a" * 64, "b" * 64
            uid = f"h:{self.session}:{i}" if origin == "human" else f"c:{plan}:{episode}:{step}"
            binding = {
                "frame_uid": uid, "bind_token": f"token-{i}", "present_seq": i * 2,
                "environment_sha256": self.manifest["environment_sha256"],
            }
            snapshot = {
                **binding, "backend_id": self.backend, "backend_version": self.version,
                "resources": [self.ref("evidence/solid.bin")], "draw_groups": [{"id": "g0"}],
                "commands_v1": {"clear": "black", "solid_ref": self.ref("evidence/solid.bin")},
            }
            observation = {
                **binding, "external_values": {"screen_playable": True},
                "direct_values": {"coins": 5}, "offline_candidates": {},
            }
            self.put(f"evidence/obs-{i}.json", observation)
            self.put(f"evidence/snapshot-{i}.json", snapshot)
            record_fields = {
                "frame_uid": uid, "bind_token": binding["bind_token"], "present_seq": i * 2,
                "frame_id": i, "timestamp_ns": i * (6_000_000_000 if split else 1),
                "width": self.width, "height": self.height,
            }
            meta = {
                **record_fields, "session_id": self.session, "training_eligible": False,
                "raw_crc32": zlib.crc32(self.pixels), **trace_summary(trace),
            }
            archive.write(meta_edit(meta) if meta_edit else meta, self.pixels, trace)
            row = {
                **record_fields, "record_index": 0 if split else i, "pixels_sha256": _sha(self.pixels),
                "observation_ref": self.ref(f"evidence/obs-{i}.json"),
                "snapshot_ref": self.ref(f"evidence/snapshot-{i}.json"), "scene_ref": None,
            }
            if origin == "controlled":
                self.put(f"evidence/scene-{i}.json", {
                    "plan_id": plan, "episode_id": episode, "step_id": step,
                })
                row["scene_ref"] = self.ref(f"evidence/scene-{i}.json")
            self.rows.append(row)
        archive.close()
        blocks = sorted(root.glob("*.ivc"))
        for i, row in enumerate(self.rows):
            row["block_sha256"] = _sha(blocks[i if split else 0].read_bytes())
        self.seal()

    def put(self, path, data):
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data if isinstance(data, bytes) else json.dumps(data).encode("utf-8"))

    def get(self, path):
        return json.loads((self.root / path).read_text(encoding="utf-8"))

    def ref(self, path):
        return {"path": path, "sha256": _sha((self.root / path).read_bytes())}

    def seal(self, *, index_data=None):
        if index_data is None:
            rows = "".join(json.dumps(row) + "\n" for row in self.rows).encode()
            index_data = zstd.ZstdCompressor(write_checksum=True).compress(rows)
        self.put("frames.jsonl.zst", index_data)
        self.manifest["files"] = [
            {**self.ref(path.relative_to(self.root).as_posix()), "bytes": path.stat().st_size}
            for path in sorted(self.root.rglob("*"))
            if path.is_file() and path.name != "source.json"
        ]
        self.put("source.json", self.manifest)


class TestSource(unittest.TestCase):
    """Exercise the normal reader, strict package boundaries, and late damage.

    Notes:
        Each source is built and sealed within its own temporary directory.

    Attributes:
        None.
    """

    def fixture(self, **kwargs):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        return _Fixture(Path(temporary.name), **kwargs)

    def test_round_trip_for_both_origins_with_optional_ivt1(self):
        trace = struct.pack("<4sIIII", b"IVT1", 0, 20, 0, 0)
        for origin in ("human", "controlled"):
            with self.subTest(origin=origin):
                fixture = self.fixture(origin=origin, split=True, trace=trace if origin == "human" else b"")
                manifest = verify_source(fixture.root)
                self.assertEqual(manifest, fixture.manifest)
                self.assertEqual(manifest["state"], "pending")
                records = list(iter_source(fixture.root))
                self.assertEqual([row for row, *_ in records], fixture.rows)
                for row, pixels, observation, snapshot in records:
                    self.assertEqual(pixels, fixture.pixels)
                    self.assertEqual(observation["bind_token"], row["bind_token"])
                    self.assertEqual(snapshot["present_seq"], row["present_seq"])
                self.assertEqual(fixture.get("source.json"), fixture.manifest)

    def test_second_block_footer_damage_cannot_yield_first_frame(self):
        for damage in ("truncate", "digest", "trailing"):
            with self.subTest(damage=damage):
                fixture = self.fixture(split=True)
                block = max(fixture.root.glob("*.ivc"))
                data = block.read_bytes()
                if damage == "truncate":
                    data = data[:-1]
                elif damage == "digest":
                    data = data[:-1] + bytes([data[-1] ^ 1])
                else:
                    data += b"unexpected"
                block.write_bytes(data)
                fixture.rows[-1]["block_sha256"] = _sha(data)
                fixture.seal()
                with self.assertRaises(SourceError):
                    next(iter_source(fixture.root))

    def test_index_checks_trailer_and_supports_unknown_content_size(self):
        fixture = self.fixture()
        # Multi-block compressible space with one logical index line per record.
        raw = b"\n".join(b" " * 180_000 + json.dumps(row).encode() for row in fixture.rows)
        compressed = zstd.ZstdCompressor(write_content_size=False, write_checksum=True).compress(raw)
        fixture.seal(index_data=compressed)
        self.assertEqual(len(list(iter_source(fixture.root))), len(fixture.rows))
        for value in (compressed[:-1], compressed + b"garbage", compressed + compressed):
            fixture.seal(index_data=value)
            with self.assertRaises(SourceError):
                next(iter_source(fixture.root))

    def test_plain_and_compressed_json_fail_closed(self):
        for bad in (b'{"key": 1, "key": 2}', b'{"key": 1e999}', b'{"key": NaN}',
                    b'{"key": "\\ud800"}', b'\xff{"key": 0}'):
            with self.subTest(bad=bad):
                fixture = self.fixture()
                fixture.put("evidence/obs-1.json", bad)
                fixture.rows[1]["observation_ref"] = fixture.ref("evidence/obs-1.json")
                fixture.seal()
                with self.assertRaises(SourceError):
                    next(iter_source(fixture.root))
                fixture.seal(index_data=zstd.ZstdCompressor().compress(bad + b"\n"))
                with self.assertRaises(SourceError):
                    next(iter_source(fixture.root))

    def test_ivc_metadata_duplicate_key_is_rejected_even_after_fully_resealing(self):
        fixture = self.fixture(frames=1)
        block = next(fixture.root.glob("*.ivc"))
        raw = block.read_bytes()
        offset = archive.BLOCK_HEADER.size
        header = raw[:offset]
        magic, meta_size, pixel_size, trace_size, _ = archive.RECORD_HEADER.unpack_from(raw, offset)
        start = offset + archive.RECORD_HEADER.size
        meta = zstd.ZstdDecompressor().decompress(raw[start:start + meta_size])
        ambiguous = b'{"extra":1,"extra":2,' + meta[1:]
        compressed = zstd.ZstdCompressor().compress(ambiguous)
        record_body = compressed + raw[start + meta_size:start + meta_size + pixel_size + trace_size]
        prefix = struct.pack(">4sIII", magic, len(compressed), pixel_size, trace_size)
        record = prefix + struct.pack(">I", zlib.crc32(record_body, zlib.crc32(prefix))) + record_body
        footer = archive.BLOCK_FOOTER.pack(b"IVE1", 1, len(header) + len(record) + archive.BLOCK_FOOTER.size,
                                   hashlib.sha256(record).digest())
        block.write_bytes(header + record + footer)
        fixture.rows[0]["block_sha256"] = _sha(block.read_bytes())
        fixture.seal()
        with self.assertRaisesRegex(SourceError, "duplicate JSON key"):
            next(iter_source(fixture.root))

    def test_ancillary_json_must_also_be_strict_utf8_json(self):
        fixture = self.fixture()
        fixture.put("evidence/extra.json", b'{"one":0,"one":1}')
        fixture.seal()
        with self.assertRaisesRegex(SourceError, "duplicate JSON key"):
            verify_source(fixture.root)

    def test_bad_path_forms_and_case_collisions(self):
        for path in ("../file", "/file", "C:/file", "evidence\\solid.bin",
                     "evidence//solid.bin", "evidence/./solid.bin", "evidence/CON.txt",
                     "evidence/capture.tmp", "evidence/file.txt:stream", "EVIDENCE/SOLID.BIN"):
            with self.subTest(path=path):
                fixture = self.fixture()
                fixture.manifest["files"].append({"path": path, "bytes": 0, "sha256": _sha(b"")})
                fixture.put("source.json", fixture.manifest)
                with self.assertRaises(SourceError):
                    verify_source(fixture.root)

    def _assert_link_refused(self, create_link):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name)
        fixture = _Fixture(base / "package")
        path = fixture.root / "evidence/solid.bin"
        outside = base / "same.bin"
        outside.write_bytes(path.read_bytes())
        path.unlink()
        try:
            create_link(outside, path)
        except (OSError, NotImplementedError) as exc:
            if not _link_limitation(exc):
                raise
            self.skipTest(f"{create_link.__name__} unavailable: {exc}")
        with self.assertRaises(SourceError):
            verify_source(fixture.root)

    def test_refuses_symlinks_even_when_bytes_match(self):
        self._assert_link_refused(os.symlink)

    def test_refuses_hardlinks_even_when_bytes_match(self):
        self._assert_link_refused(os.link)

    @unittest.skipUnless(os.name == "nt", "Windows junction reparse points are Windows-only")
    def test_refuses_windows_junction_even_when_tree_matches(self):
        try:
            import _winapi
            create_junction = _winapi.CreateJunction
        except (ImportError, AttributeError) as exc:
            self.skipTest(f"Windows junction API unavailable: {exc}")
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name)
        fixture = _Fixture(base / "package")
        junction = fixture.root / "evidence"
        outside = base / "junction-target"
        junction.rename(outside)
        try:
            create_junction(str(outside), str(junction))
        except OSError as exc:
            if not _link_limitation(exc):
                raise
            self.skipTest(f"Windows junction creation unsupported: {exc}")
        self.addCleanup(_remove_junction, junction)
        with self.assertRaises(SourceError):
            verify_source(fixture.root)
        self.assertTrue((outside / "solid.bin").is_file())

    def test_not_diagnostic_rejects_flags_legacy_association_and_log_fields(self):
        self.assertIsNone(_not_diagnostic(
            {"replay_complete": False, "training_eligible": False,
             "association": "not_legacy", "note": "ordinary field"},
            "baseline",
        ))
        forged = {
            "replay_complete": True,
            "training_eligible": True,
            "association": "log_byte_interval_unverified",
            "log_begin": 0,
            "log_end": 1,
            "observation": {"fixture": "forged"},
            "raw_xxh3_64": "0" * 16,
        }
        cases = [({key: value}, f"{key} alone") for key, value in forged.items()]
        cases.extend((
            ({"replay_complete": 1}, "truthy non-boolean replay_complete"),
            ({"training_eligible": 0}, "non-boolean training_eligible"),
            (forged, "all fields forged together"),
        ))
        for data, label in cases:
            with self.subTest(label=label), self.assertRaises(SourceError):
                _not_diagnostic(data, label)

    def test_forged_diagnostics_are_rejected_from_every_source_surface(self):
        forged = {
            "replay_complete": True,
            "training_eligible": True,
            "association": "log_byte_interval_unverified",
            "log_begin": 0,
            "log_end": 1,
            "observation": {"fixture": "forged"},
            "raw_xxh3_64": "0" * 16,
        }
        for surface in ("source", "summary", "index", "observation", "block"):
            with self.subTest(surface=surface):
                if surface == "block":
                    fixture = self.fixture(
                        frames=1, meta_edit=lambda meta: {**meta, **forged},
                    )
                else:
                    fixture = self.fixture(frames=1)
                    if surface == "source":
                        fixture.manifest.update(forged)
                    elif surface == "summary":
                        fixture.put("summary.json", {**fixture.get("summary.json"), **forged})
                    elif surface == "index":
                        fixture.rows[0].update(forged)
                    else:
                        path = fixture.rows[0]["observation_ref"]["path"]
                        fixture.put(path, {**fixture.get(path), **forged})
                        fixture.rows[0]["observation_ref"] = fixture.ref(path)
                    fixture.seal()
                with self.assertRaises(SourceError):
                    verify_source(fixture.root)

    def test_not_all_matching_bytes_make_a_valid_package(self):
        for filename, data, reseal in (
            ("evidence/backend.py", b"def replay(): pass", True),
            ("evidence/payload.bin", b"#!/bin/sh\n", True),
            ("evidence/extra.bin", b"unlisted", False),
            ("evidence/solid.bin", b"changed but not resealed", False),
            ("block-staging.ivc.part", b"IVC1", True),
        ):
            with self.subTest(filename=filename):
                fixture = self.fixture()
                fixture.put(filename, data)
                if reseal:
                    fixture.seal()
                with self.assertRaises(SourceError):
                    verify_source(fixture.root)

    def test_bad_archive_metadata_and_attempts_to_upgrade_diagnostics(self):
        for edit in (
            lambda meta: {**meta, "training_eligible": True},
            lambda meta: {**meta, "raw_crc32": True},
            lambda meta: {**meta, "trace_events": 0},
            lambda meta: {**meta, "log_begin": 0},
            lambda meta: {**meta, "session_id": "9" * 32},
        ):
            fixture = self.fixture(meta_edit=edit)
            with self.assertRaises(SourceError):
                verify_source(fixture.root)
        fixture = self.fixture()
        fixture.manifest["state"] = "certified"
        fixture.put("source.json", fixture.manifest)
        with self.assertRaises(SourceError):
            verify_source(fixture.root)
        fixture = self.fixture()
        block = next(fixture.root.glob("*.ivc"))
        payload = bytearray(block.read_bytes())
        payload[4] = 1  # HEVC, with fresh outer hashes.
        block.write_bytes(payload)
        for row in fixture.rows:
            row["block_sha256"] = _sha(payload)
        fixture.seal()
        with self.assertRaisesRegex(SourceError, "requires lossless"):
            verify_source(fixture.root)

    def test_index_record_mapping_and_cross_block_sequence_are_strict(self):
        for key, invalid in (("record_index", False), ("record_index", 1), ("frame_id", 0),
                             ("present_seq", 0), ("timestamp_ns", 0),
                             ("bind_token", "token-0"), ("frame_uid", "c:x:y:z"),
                             ("pixels_sha256", "a" * 64), ("width", True)):
            with self.subTest(key=key, invalid=invalid):
                fixture = self.fixture(split=True)
                fixture.rows[1][key] = invalid
                fixture.seal()
                with self.assertRaises(SourceError):
                    next(iter_source(fixture.root))
        fixture = self.fixture()
        fixture.rows.pop()
        fixture.manifest["frames"] = 1
        fixture.put("summary.json", {**fixture.get("summary.json"), "frames": 1, "sealed_frames": 1})
        fixture.seal()
        with self.assertRaisesRegex(SourceError, "unindexed record"):
            next(iter_source(fixture.root))

    def test_missing_and_misbound_evidence(self):
        for edits in (
            {"bind_token": "other"}, {"present_seq": True}, {"backend_version": "2"},
            {"resources": []}, {"draw_groups": []}, {"environment_sha256": "1" * 64},
            {"resources": [{"path": "evidence/missing.bin", "sha256": _sha(b"")}]},
            {"commands_v1": {"state_ref": {"path": "evidence/solid.bin"}}},
            {"draw_groups": [{"id": "g0"}, {"id": "g0"}]},
        ):
            with self.subTest(edits=edits):
                fixture = self.fixture()
                path = "evidence/snapshot-1.json"
                fixture.put(path, {**fixture.get(path), **edits})
                fixture.rows[1]["snapshot_ref"] = fixture.ref(path)
                fixture.seal()
                with self.assertRaises(SourceError):
                    next(iter_source(fixture.root))
        fixture = self.fixture()
        fixture.rows[1]["observation_ref"] = fixture.rows[0]["observation_ref"]
        fixture.seal()
        with self.assertRaisesRegex(SourceError, "reused frame evidence"):
            next(iter_source(fixture.root))

    def test_no_hidden_field_can_become_external_or_direct(self):
        fixture = self.fixture()
        path = "evidence/obs-0.json"
        baseline = fixture.get(path)
        for edits in ({"external_values": {"player_character_id": True}},
                      {"external_values": {"room_type_id": 2}},
                      {"direct_values": {"stone": 1}}, {"direct_values": {"price.coins": 1}}):
            fixture.put(path, {**baseline, **edits})
            fixture.rows[0]["observation_ref"] = fixture.ref(path)
            fixture.seal()
            with self.assertRaises(SourceError):
                verify_source(fixture.root)

    def test_sealed_bytes_cannot_be_swapped_between_streamed_frames(self):
        fixture = self.fixture(split=True)
        with_source = iter_source(fixture.root)
        self.addCleanup(with_source.close)
        next(with_source)
        fixture.put("evidence/snapshot-1.json", b'{"changed":true}')
        with self.assertRaises(SourceError):
            next(with_source)
