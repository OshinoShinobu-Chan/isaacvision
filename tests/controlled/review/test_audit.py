"""Checked ablation and icon comparisons, with no private textures or game files."""

import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import zstandard

from isaacvision.controlled.io import digest
from isaacvision.controlled.planning import recipe
from isaacvision.controlled.replay import backend
from isaacvision.controlled.review import audit
from isaacvision.controlled.room import floor
from isaacvision.controlled.visual import icon_layers
from isaacvision.dataset.replay import (
    ReplayError,
    ReplayRegistration,
    ReplayRegistry,
    audit_presentations,
)
from tests.controlled.review.test_diagnostics import _diag
from tests.test_dataset_replay import _Backend, _Context
from tests.test_dataset_source import _Fixture


class _AuditTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.fixture = _Fixture(Path(directory.name), frames=1)

    def audit(self, inspect):
        f = self.fixture
        registry = ReplayRegistry([ReplayRegistration(
            f.backend, f.version, f.manifest["environment_sha256"], f.origin, f.width, f.height,
            _Backend(), {})])
        return list(audit_presentations(self.fixture.root, registry, inspect))

    def test_task_checks_require_the_layout_pinned_by_the_plan(self):
        env = {key: {} for key in ("game", "resources", "shaders", "gpu", "options", "render_pipeline")}
        selection = ({"missing": 0, "plan_id": "id"}, [])
        policy = recipe._plan_policy("custom", 1234567, 4, 1, "a" * 64, [])
        paths = (Path("plan"), Path("run"), Path("game"), Path("wine"), None)
        with (patch.object(audit, "verified_selection", return_value=selection),
              patch.object(audit, "load_plan", return_value=("id", env, policy, [])),
              patch.object(audit, "environment", return_value=env),
              patch.object(audit, "visual_inventory", return_value={}),
              patch.object(audit, "load_catalog", return_value={"visual": {}})):
            audit.verified_inputs(*paths, tasks=True, include=None)
            policy["layout_sha256"] = "0" * 64
            audit.verified_inputs(*paths, tasks=False, include=None)
            with self.assertRaisesRegex(ValueError, "protocol fingerprints"):
                audit.verified_inputs(*paths, tasks=True, include=None)

    def test_diagnostic_is_compared_but_never_promoted(self):
        def inspect(evidence, replay):
            return {"candidates": replay.matching_candidates("p0", "crop", lambda rgb: rgb)}

        result, = self.audit(inspect)
        self.assertFalse(result["training_eligible"])
        self.assertEqual(result["diagnostics"], {"candidates": ["original"]})
        with self.assertRaisesRegex(ReplayError, "AL-REP-01"):
            self.audit(Mock(side_effect=[{"value": 1}, {"value": 2}]))

    def test_audit_detects_unreported_edits_and_mutated_evidence(self):
        def edit(evidence, replay):
            evidence.observation["external_values"].clear()
            return {}

        with self.assertRaisesRegex(ReplayError, "AL-FRM-01"):
            self.audit(edit)
        calls = iter([True, False])

        def extra(evidence, replay):
            if next(calls):
                replay.ablate("g0")
            return {}

        with self.assertRaisesRegex(ReplayError, "AL-REP-01"):
            self.audit(extra)

    def test_partial_ablation_needs_declared_primitives_and_backend_support(self):
        with self.assertRaisesRegex(ReplayError, "unsupported"):
            self.audit(lambda _, p: {"bad": p.ablate_primitives("p0")})
        for args in ((), ("g0",), ("p0", "p0")):
            with self.subTest(args=args), self.assertRaisesRegex(ReplayError, "primitive"):
                self.audit(lambda _, p, args=args: {"bad": p.ablate_primitives(*args)})

        def omit(ctx, ids):
            self.assertEqual(ids, ("p0",))
            return ctx.render(ablate=("g0",))

        def inspect(evidence, replay):
            raw, _ = replay.ablate_primitives("p0")
            return {"changed": int(raw.sum())}

        with patch.object(_Context, "render_without_primitives", omit, create=True):
            result, = self.audit(inspect)
        self.assertEqual(result["diagnostics"], {"changed": 16 * 9})


class _LinuxEdits(unittest.TestCase):
    def restore(self, hashes, *, triangles=2, tagged=True, water=None,
                flip=True, shift=0, separate=False, wrong_shader=False):
        from isaacvision.controlled.room.doors import _WATER_PROJECTION, DOOR_PROJECTION
        from tests.controlled.replay.test_materials import _arrays, _program, _texcoord
        entity = {"source": 1, "type": 5, "variant": 100, "subtype": 1,
                  "screen_x": 139, "screen_y": 87.5}
        spans = [{"draw": i, "first": 0, "count": triangles} for i in range(len(hashes))]
        groups = [{"source": 1 if tagged else None, "id": "g", "ranges": spans}]
        draws = [{"samplers": {"0": {"texture": i if separate else hashes.index(sha), "rgba_sha256": sha}},
                  "triangles": triangles, "target": 7 if water and not i else 9}
                 for i, sha in enumerate(hashes)]
        evidence = SimpleNamespace(snapshot={"draw_groups": groups, "draws": draws},
                                   observation={"offline_candidates": {"entities": [entity]}})
        textures = [("texture", (i, 32, 32, 6408, 9728, 9728, 33071, 33071, b""))
                    for i in range(len(hashes))]
        events = [*textures, _program(1)]
        for i, draw in enumerate(draws):
            off = bool(water and not i)
            vp = (780, 468) if off else (854, 480)
            data = _arrays([(262+shift, 240, 326+shift, 306) if off else (246, 91, 310, 156)],
                           [(0.5,) * 4 if off else (1,) * 4])
            if off and flip:
                data[1] = _texcoord([(0, 32, 32, 0)])
            events.extend([
                ("state", (draw["target"], 1, 0, 0, *vp, 1, 771, 1, 771, 1028, 516, 516, 1, 1, 1, 1, 0)),
                ("uniform", (1, 0x8B5C, b"Transform", struct.pack(
                    "<16f", *(_WATER_PROJECTION if off else DOOR_PROJECTION)[:14], -0.0, 1))),
                ("uniform", (1, 0x8B5E, b"Texture0", struct.pack("<II", 0, draw["samplers"]["0"]["texture"]))),
                ("draw", (1, triangles*3, data)),
            ])
        self.render = Mock()
        with (patch.object(icon_layers, "records", side_effect=lambda _: iter(events)),
              patch.object(icon_layers, "SPRITE_SHADER", () if wrong_shader else (digest(b"vs"), digest(b"fs"))),
              patch.object(floor, "inspect_floor",
                           return_value={"status": "matched", "water_transfer": water})):
            return backend._Restore(self.render, evidence, b"", {"item-1": bytes(4096)})

    def test_question_mark_or_duplicate_reflection_is_not_an_isolated_collectible(self):
        icon = digest(bytes(4096))
        for hashes in ([digest(b"question mark")], [icon, icon]):
            with self.subTest(hashes=hashes):
                ctx = self.restore(hashes)
                self.assertFalse(any(p.replacements for g in ctx.inventory() for p in g.primitives))
        ctx = self.restore([icon])
        primitive, = ctx.inventory()[0].primitives
        self.assertEqual(primitive.replacements, ("item-1",))
        ctx.render(replace=(primitive.id, "item-1"))
        self.render.assert_called_once_with((), 0, bytes(4096))

    def test_water_icons_are_replaced_together_only_after_transfer_and_mirror_match(self):
        icon = digest(bytes(4096))
        def render_pair(**kw):
            return self.restore([icon, digest(b"not an icon"), icon], **kw)
        water = {"source": 7, "target": 9, "draw": 1, "offset": [-7.5, -23]}
        ctx = render_pair(water=water)
        primitives = [p for p in ctx.inventory()[0].primitives if p.replacements]
        self.assertEqual([p.id for p in primitives], ["d2-t0-n2"])
        ctx.render(replace=(primitives[0].id, "item-1"))
        self.render.assert_called_once_with((), (0, 2), bytes(4096))
        for args in ({"flip": False}, {"separate": True}, {"shift": 2}, {"wrong_shader": True},
                     {"water": None}, {"water": water | {"draw": 2}},
                     {"water": water | {"target": 8}}, {"water": water | {"source": 6}}):
            with self.subTest(args=args):
                ctx = render_pair(**({"water": water} | args))
                self.assertFalse(any(p.replacements for p in ctx.inventory()[0].primitives))
        ctx = self.restore([icon], water=water)
        self.assertFalse(ctx.inventory()[0].primitives[0].replacements)

    def test_two_doors_in_one_draw_can_be_omitted_independently(self):
        ctx = self.restore([digest(b"door")], tagged=False, triangles=8)
        first, second, third, fourth = ctx.inventory()[0].primitives
        ctx.render_without_primitives((first.id, second.id))
        self.render.assert_called_once_with(((0, 0, 2), (0, 2, 2)), None, b"")
        ctx.render_without_primitives((third.id, fourth.id))
        self.render.assert_called_with(((0, 4, 2), (0, 6, 2)), None, b"")
        ctx.render(ablate=("g",))
        self.render.assert_called_with(((0, 0, 8),), None, b"")
        for args in (("d0-t1-n2",), (second.id, second.id), ()):
            with self.subTest(args=args), self.assertRaises(ReplayError):
                ctx.render_without_primitives(args)


class _CompressedReportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.folder = Path(self.tmp)
        self.metadata = {
            "summary": {
                "format": "iv-attribution/1", "plan_id": "plan-a", "passes": 2,
                "fields_pending": 277, "training_eligible": False,
            },
            "details": {"versions": {"diagnostics": "a" * 64}, "visual_sha256": "b" * 64},
        }

    def check(self):
        return {"frame_uid": "c:plan-a:episode:step", "training_eligible": False,
                "diagnostics": _diag()}

    def assert_clean(self, names=()):
        self.assertEqual(sorted(p.name for p in self.folder.iterdir()), sorted(names))

    def decompress(self, data):
        decoder = zstandard.ZstdDecompressor().decompressobj()
        result = decoder.decompress(data) + decoder.flush()
        self.assertTrue(decoder.eof)
        self.assertEqual(decoder.unused_data, b"")
        return result

    def test_compressed_report_matches_plain_json_with_one_checksummed_frame(self):
        plain, packed = self.folder / "report.json", self.folder / "report.json.zst"
        plain_summary = audit._write_report(plain, [self.check()], self.metadata)
        packed_summary = audit._write_report(packed, [self.check()], self.metadata)
        self.assertEqual(packed_summary, plain_summary)
        data = packed.read_bytes()
        parameters = zstandard.get_frame_parameters(data)
        self.assertTrue(parameters.has_checksum)
        self.assertEqual(self.decompress(data), plain.read_bytes())

    def test_compressed_report_enforces_raw_and_compressed_limits(self):
        plain, reference = self.folder / "plain.json", self.folder / "reference.json.zst"
        audit._write_report(plain, [self.check()], self.metadata)
        audit._write_report(reference, [self.check()], self.metadata)
        raw, packed = plain.read_bytes(), reference.read_bytes()
        limit = "audit exceeds report limit or short write"
        for name, setting, expected in (
                ("raw-short.json.zst", {"_MAX_REPORT_RAW": len(raw) - 1}, False),
                ("raw-exact.json.zst", {"_MAX_REPORT_RAW": len(raw)}, True),
                ("packed-short.json.zst",
                 {"_MAX_REPORT_RAW": len(raw), "_MAX_REPORT": len(packed) - 1}, False),
                ("packed-exact.json.zst",
                 {"_MAX_REPORT_RAW": len(raw), "_MAX_REPORT": len(packed)}, True)):
            path = self.folder / name
            with self.subTest(name=name), patch.multiple(audit, **setting):
                if expected:
                    audit._write_report(path, [self.check()], self.metadata)
                    self.assertEqual(self.decompress(path.read_bytes()), raw)
                else:
                    with self.assertRaisesRegex(OSError, limit):
                        audit._write_report(path, [self.check()], self.metadata)
                    self.assertFalse(path.exists())
        self.assert_clean(["plain.json", "reference.json.zst",
                           "raw-exact.json.zst", "packed-exact.json.zst"])

    def test_streaming_publication_obeys_remaining_output_space(self):
        for name in ("audit.json", "audit.json.zst"):
            with self.subTest(name=name):
                path = self.folder / name
                audit._write_report(path, [self.check()], self.metadata)
                exact = path.read_bytes()
                path.unlink()
                with self.assertRaisesRegex(OSError, "audit exceeds report limit"):
                    audit._write_report(path, [self.check()], self.metadata, available=len(exact)-1)
                self.assert_clean()
                audit._write_report(path, [self.check()], self.metadata, available=len(exact))
                self.assertEqual(path.read_bytes(), exact)
                path.unlink()

    def test_compressed_report_rejects_flush_that_exceeds_limit(self):
        class Stream:
            def __init__(self):
                self.writes = 0

            def compress(self, raw):
                self.writes += 1
                return b"x" if self.writes == 1 else b""

            def flush(self):
                return b"y" * 5

        class Compressor:
            def __init__(self, **kwargs):
                self.stream = Stream()

            def compressobj(self):
                return self.stream

        path = self.folder / "report.json.zst"
        fake = SimpleNamespace(ZstdCompressor=Compressor)
        with (patch.object(audit, "zstd", fake), patch.object(audit, "_MAX_REPORT", 5),
              patch.object(audit, "_MAX_REPORT_RAW", 1 << 30),
              self.assertRaisesRegex(OSError, "audit exceeds report limit or short write")):
            audit._write_report(path, [self.check()], self.metadata)
        self.assertFalse(path.exists())
        self.assert_clean()

    def test_compressed_report_fsync_failure_publishes_nothing(self):
        path = self.folder / "report.json.zst"
        with (patch.object(audit.os, "fsync", side_effect=OSError("fsync failed")),
              self.assertRaisesRegex(OSError, "fsync failed")):
            audit._write_report(path, [self.check()], self.metadata)
        self.assertFalse(path.exists())
        self.assert_clean()

    def test_compressed_report_does_not_replace_existing_report(self):
        path = self.folder / "report.json.zst"
        path.write_bytes(b"sentinel")
        with self.assertRaises(FileExistsError):
            audit._write_report(path, [self.check()], self.metadata)
        self.assertEqual(path.read_bytes(), b"sentinel")
        self.assert_clean(["report.json.zst"])

    def test_compressed_report_iterator_failure_cleans_temp(self):
        def failing():
            yield self.check()
            raise RuntimeError("iteration fault")

        path = self.folder / "report.json.zst"
        with self.assertRaisesRegex(RuntimeError, "iteration fault"):
            audit._write_report(path, failing(), self.metadata)
        self.assertFalse(path.exists())
        self.assert_clean()

    def test_compressed_report_short_write_is_rejected_and_cleans_temp(self):
        real = tempfile.NamedTemporaryFile

        class Short:
            def __init__(self, wrapper):
                self.wrapper = wrapper

            def __enter__(self):
                self.wrapper.__enter__()
                return self

            def __exit__(self, *args):
                return self.wrapper.__exit__(*args)

            def write(self, data):
                count = max(0, len(data) - 1)
                if count:
                    self.wrapper.write(data[:count])
                return count

            def __getattr__(self, name):
                return getattr(self.wrapper, name)

        def named(*args, **kwargs):
            return Short(real(*args, **kwargs))

        path = self.folder / "report.json.zst"
        with (patch.object(audit.tempfile, "NamedTemporaryFile", named),
              self.assertRaisesRegex(OSError, "audit exceeds report limit or short write")):
            audit._write_report(path, [self.check()], self.metadata)
        self.assertFalse(path.exists())
        self.assert_clean()
