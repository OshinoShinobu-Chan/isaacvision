import json
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, call, patch

from PIL import Image

from isaacvision.controlled import io
from isaacvision.controlled.effects import (
    effect_volleys,
    target_inputs,
    target_templates,
)
from isaacvision.controlled.replay import backend
from isaacvision.controlled.review import projection
from isaacvision.controlled.visual import assets
from isaacvision.controlled.world import basic_world
from isaacvision.dataset import index as dataset_index
from isaacvision.dataset import views
from isaacvision.dataset.coverage import WORLD_LANES
from isaacvision.dataset.replay import (
    DrawGroup,
    DrawPrimitive,
    LeafConclusion,
    ReplayError,
)

_BOX = (557, 339, 611, 375)
_BOX_OTHER = (245, 339, 299, 375)
_PLAYER_BOX = (399, 308, 455, 374)
_EMPTY = object()


def _png(color=(255, 0, 0, 255), size=(32, 32)):
    buffer = BytesIO()
    Image.new("RGBA", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def _texture(path, data, *, size=None, upload_sha256=None):
    with Image.open(BytesIO(data), formats=["PNG"]) as image:
        rgba = assets.padded_texture(image.convert("RGBA").convert("RGBa")).tobytes()
        actual_size = list(image.size)
    return {
        "path": path,
        "sha256": io.digest(data),
        "size": list(size if size is not None else actual_size),
        "rgba_sha256": io.digest(rgba),
        "upload_size": [32, 32],
        "upload_sha256": upload_sha256 if upload_sha256 is not None else io.digest(rgba),
    }


def _draws(upload, *, triangles=2, width=32, height=32, samplers=None):
    draws = [{"triangles": 0, "samplers": {}} for _ in range(27)]
    draws[12] = {
        "id": "draw-12",
        "triangles": triangles,
        "samplers": samplers if samplers is not None else
        {"0": {"width": width, "height": height, "rgba_sha256": upload}},
    }
    return draws


def _draws28(upload, *, triangles=2, width=32, height=32, samplers=None,
             shot_upload="9" * 64):
    draws = [{"triangles": 0, "samplers": {}} for _ in range(28)]
    draws[12] = {
        "id": "draw-12",
        "triangles": 4,
        "samplers": {"0": {"width": 1024, "height": 512, "rgba_sha256": shot_upload}},
    }
    draws[13] = {
        "id": "draw-13",
        "triangles": triangles,
        "samplers": samplers if samplers is not None else
        {"0": {"width": width, "height": height, "rgba_sha256": upload}},
    }
    return draws


def _group(group_id="entity-2", source=2, ranges=((12, 0, 2),)):
    return {
        "id": group_id,
        "source": source,
        "ranges": [{"draw": draw, "first": first, "count": count}
                   for draw, first, count in ranges],
    }


def _proof(*boxes):
    lanes = {lane: [] for lane in WORLD_LANES}
    lanes["player"] = [_PLAYER_BOX]
    lanes["indicator"] = list(boxes)
    return {"world": lanes}


def _make_pool():
    pool = {}
    for index in range(983):
        value = f"{index:04d}".encode() + bytes(4096 - 4)
        pool[io.digest(value)] = value
    pool = dict(sorted(pool.items()))
    return pool, tuple(pool)


class _UploadCatalogTests(TestCase):
    """Exercise load_uploads against a compact synthetic 988-entry catalog."""

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        folder = self.root / "resources/gfx"
        folder.mkdir(parents=True)
        data_a, data_b = _png((255, 0, 0, 255)), _png((0, 0, 255, 128))
        (folder / "a.png").write_bytes(data_a)
        (folder / "b.png").write_bytes(data_b)
        entry_a = _texture("resources/gfx/a.png", data_a)
        entry_b = _texture("resources/gfx/b.png", data_b)
        self.textures = {
            f"gfx/test_{index:03d}.png": dict(entry_a if index % 2 == 0 else entry_b)
            for index in range(988)
        }
        self.visual = {"textures": self.textures}

    def load(self, visual=None):
        visual = self.visual if visual is None else visual
        with (
            patch.object(target_inputs, "_CATALOG",
                         io.digest(io.canonical(visual["textures"]))),
            patch.object(target_inputs.assets, "supplements", return_value={}),
        ):
            return target_inputs.load_uploads(self.root, visual)

    def test_rebuilds_988_catalog_and_collapses_aliases(self):
        with patch.object(target_inputs, "read", wraps=target_inputs.read) as reading:
            pool = self.load()
        self.assertEqual(len(self.textures), 988)
        self.assertEqual(len(pool), 2)
        self.assertEqual(reading.call_count, 988)
        for key, value in pool.items():
            self.assertIs(type(value), bytes)
            self.assertEqual(len(value), 4096)
            self.assertEqual(io.digest(value), key)

    def test_rejects_missing_catalog_entry_and_missing_file(self):
        broken = {"textures": dict(self.textures)}
        broken["textures"].pop("gfx/test_000.png")
        with self.assertRaisesRegex(ValueError, "incomplete reticle upload catalog"):
            self.load(broken)
        (self.root / "resources/gfx/b.png").unlink()
        with self.assertRaises(OSError):
            self.load()

    def test_rejects_changed_file_changed_upload_and_changed_dimensions(self):
        (self.root / "resources/gfx/b.png").write_bytes(b"not a PNG")
        with self.assertRaisesRegex(ValueError, "changed reticle comparison file"):
            self.load()

        altered = deepcopy(self.textures)
        altered["gfx/test_000.png"]["upload_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "changed reticle comparison upload"):
            self.load({"textures": altered})

        altered = deepcopy(self.textures)
        altered["gfx/test_000.png"]["size"] = [16, 16]
        with self.assertRaisesRegex(ValueError, "unexpected reticle comparison dimensions"):
            self.load({"textures": altered})


class _SyntheticInputTests(TestCase):
    """Exercise edits, compare and task rules with a complete 983-key pool."""

    @classmethod
    def setUpClass(cls):
        cls.pool, cls.keys = _make_pool()
        cls.body_key = cls.keys[0]
        cls.uploads = io.digest(io.canonical(cls.keys))

    def setUp(self):
        patches = (
            patch.object(target_inputs, "_UPLOADS", self.uploads),
            patch.object(target_templates, "_TRACKS",
                         {30: ("sprite.png", self.body_key, "upload")}),
        )
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        self.draws = _draws(self.body_key)
        self.draws28 = _draws28(self.body_key)
        self.groups = [_group()]
        self.groups28 = [_group(ranges=((13, 0, 2),))]
        self.volley = SimpleNamespace(lane="indicator")
        self.trace = b"mixed-trace"

    def _edits(self, *, draws=None, groups=None, pool=_EMPTY, trace=None):
        if pool is _EMPTY:
            pool = self.pool
        return target_inputs.edits(
            self.draws if draws is None else draws,
            self.groups if groups is None else groups,
            pool,
            trace=trace,
        )

    def _evidence(self, *, draws=None, uid="frame-a"):
        return SimpleNamespace(
            snapshot={"draws": self.draws if draws is None else draws},
            row={"frame_uid": uid},
        )

    def _inventory(self, *, group_id="entity-2", source_id="entity-2",
                   primitive_id=None, replacements=None, extra=()):
        primitive = DrawPrimitive(
            target_templates.BODY if primitive_id is None else primitive_id,
            source_id,
            self.keys if replacements is None else replacements,
        )
        group = DrawGroup(group_id, (primitive, *extra))
        return (group,)

    def _replay(self, *, inventory=None, matches=_EMPTY, side_effect=None):
        if matches is _EMPTY:
            matches = (self.body_key,)
        matching = Mock(return_value=matches) if side_effect is None else Mock(side_effect=side_effect)
        return SimpleNamespace(
            inventory=self._inventory() if inventory is None else inventory,
            matching_candidates=matching,
        )

    def test_edits_returns_complete_pool_only_for_exact_target_owner(self):
        self.assertEqual(
            self._edits(),
            {12: {"keys": self.keys, "draws": (12,)}},
        )
        self.assertEqual(self._edits(pool=None), {})
        self.assertEqual(
            self._edits(groups=[_group(), _group("entity-1", 1, ((13, 0, 2),))]),
            {12: {"keys": self.keys, "draws": (12,)}},
        )

    def test_edits_ignores_missing_body_and_changed_address_or_source(self):
        draw_cases = (
            lambda d: d.pop(),
            lambda d: d[12].update(triangles=4),
            lambda d: d[12].update(triangles=2.0),
            lambda d: d[12].update(id="draw-13"),
            lambda d: d[12].update(samplers=None),
            lambda d: d[12]["samplers"].update({"0": None}),
            lambda d: d[12]["samplers"]["0"].update(height=32.0),
            lambda d: d[12]["samplers"]["0"].update(width=16),
            lambda d: d[12]["samplers"]["0"].update(rgba_sha256="0" * 64),
            lambda d: d[12]["samplers"].update(second={}),
            lambda d: (d.__setitem__(11, d[12]),
                       d.__setitem__(12, {"triangles": 0, "samplers": {}})),
        )
        for mutate in draw_cases:
            draws = _draws(self.body_key)
            mutate(draws)
            with self.subTest(draws=draws[12]):
                self.assertEqual(self._edits(draws=draws), {})

        group_cases = (
            [],
            [_group("entity-1")],
            [_group("entity-2", 1)],
            [_group("entity-2", 2.0)],
            [_group(ranges=((12, False, 2),))],
            [_group(), _group("entity-3", 2, ((13, 0, 2),))],
            [_group(), _group("entity-2", 3, ((13, 0, 2),))],
            [_group(ranges=((13, 0, 2),))],
            [_group(ranges=((12, 2, 2),))],
            [_group(ranges=((12, 0, 4),))],
            [_group(ranges=((12, 0, 2), (13, 0, 2)))],
            [_group(), _group("entity-3", 3)],
            [_group("entity-2"), _group("entity-2")],
        )
        for groups in group_cases:
            with self.subTest(groups=groups):
                self.assertEqual(self._edits(groups=groups), {})

    def test_edits_rejects_changed_candidate_set_or_bytes(self):
        missing = dict(list(self.pool.items())[:-1])
        extra = {**self.pool, "f" * 64: bytes(4096)}
        changed = dict(self.pool)
        changed[self.keys[1]] = b"x" * 4096
        short = dict(self.pool)
        short[self.keys[1]] = b"x" * 4095
        wrong_type = dict(self.pool)
        wrong_type[self.keys[1]] = bytearray(self.pool[self.keys[1]])
        reordered = {key: self.pool[key] for key in reversed(self.keys)}
        for name, pool in (
            ("missing", missing), ("extra", extra), ("changed bytes", changed),
            ("wrong length", short), ("wrong type", wrong_type),
            ("reordered", reordered),
        ):
            with self.subTest(name=name), self.assertRaisesRegex(ReplayError, "AL-RPL-04"):
                self._edits(pool=pool)

        new_value = b"replacement".ljust(4096, b"\0")
        new_key = io.digest(new_value)
        without_body = {key: value for key, value in self.pool.items() if key != self.body_key}
        without_body[new_key] = new_value
        without_body = dict(sorted(without_body.items()))
        alt_keys = tuple(without_body)
        with (
            patch.object(target_inputs, "_UPLOADS", io.digest(io.canonical(alt_keys))),
            self.assertRaisesRegex(ReplayError, "AL-RPL-04"),
        ):
            self._edits(pool=without_body)

    def test_compare_requires_one_complete_body_primitive(self):
        evidence = self._evidence()
        replay = self._replay()
        self.assertIsNone(target_inputs.compare(evidence, replay, _BOX))
        replay.matching_candidates.assert_called_once()
        args = replay.matching_candidates.call_args.args
        self.assertEqual(args[:2], (target_templates.BODY, target_inputs.SUBJECT))

        extra_primitive = DrawPrimitive("d12-t0-n1", "entity-2", ())
        duplicate_owner = (
            DrawGroup("entity-2", (DrawPrimitive(
                target_templates.BODY, "entity-2", self.keys),)),
            DrawGroup("entity-1", (DrawPrimitive(
                target_templates.BODY, "entity-1", self.keys),)),
        )
        bad_inventories = (
            ("empty", ()),
            ("wrong group id", self._inventory(group_id="entity-1")),
            ("wrong source id", self._inventory(source_id="entity-1")),
            ("wrong primitive id", self._inventory(primitive_id="d12-t0-n1")),
            ("extra entity-2 primitive", self._inventory(extra=(extra_primitive,))),
            ("duplicate body primitive", duplicate_owner),
            ("reused body source", (*self._inventory(), DrawGroup(
                "entity-1", (DrawPrimitive("d13-t0-n2", "entity-2", ()),)))),
            ("missing replacement", self._inventory(replacements=self.keys[:-1])),
            ("altered replacements", self._inventory(
                replacements=(*self.keys[:-1], "0" * 64))),
            ("empty replacements", self._inventory(replacements=())),
        )
        for name, inventory in bad_inventories:
            replay = self._replay(inventory=inventory)
            with (self.subTest(name=name), self.assertRaisesRegex(ReplayError, "AL-RPL-04")):
                target_inputs.compare(evidence, replay, _BOX)
            replay.matching_candidates.assert_not_called()

        bad_draws = _draws(self.body_key, triangles=4)
        replay = self._replay()
        with self.assertRaisesRegex(ReplayError, "AL-RPL-04"):
            target_inputs.compare(self._evidence(draws=bad_draws), replay, _BOX)
        replay.matching_candidates.assert_not_called()

    def test_compare_requires_unique_exact_candidate_match(self):
        other = "a" * 64
        for name, matches in (
            ("multiple", (self.body_key, other)),
            ("duplicate", (self.body_key, self.body_key)),
            ("wrong single", (other,)),
            ("swapped", (other, self.body_key)),
            ("empty", ()),
        ):
            replay = self._replay(matches=matches)
            with (self.subTest(name=name), self.assertRaisesRegex(ReplayError, "AL-IND-01")):
                target_inputs.compare(self._evidence(), replay, _BOX)
            replay.matching_candidates.assert_called_once()

        replay = self._replay(side_effect=ReplayError("AL-RPL-04", "no replacement match"))
        with self.assertRaisesRegex(ReplayError, "AL-RPL-04"):
            target_inputs.compare(self._evidence(), replay, _BOX)

    def test_edits_28_requires_calibrated_indicator_volley_and_trace(self):
        trace = self.trace
        with patch.object(effect_volleys, "find", return_value=self.volley) as find:
            self.assertEqual(
                self._edits(draws=self.draws28, groups=self.groups28, trace=trace),
                {13: {"keys": self.keys, "draws": (13,)}},
            )
            find.assert_called_once_with(trace, self.draws28)

        with patch.object(effect_volleys, "find") as find:
            self.assertEqual(
                target_inputs.edits(self.draws28, self.groups28, self.pool), {},
            )
            self.assertEqual(
                target_inputs.edits(self.draws28, self.groups28, self.pool, trace=None), {},
            )
            self.assertEqual(
                target_inputs.edits(self.draws28, self.groups28, self.pool, trace=b""), {},
            )
            find.assert_not_called()

            with patch.object(effect_volleys, "find") as old:
                self.assertEqual(
                    self._edits(),
                    {12: {"keys": self.keys, "draws": (12,)}},
                )
                old.assert_not_called()

        bad_results = (
            None,
            {},
            [],
            SimpleNamespace(lane="creeps"),
            SimpleNamespace(lane="landing_shadows"),
            SimpleNamespace(lane=None),
            {"lane": "creeps"},
            {"lane": "indicator"},
        )
        for result in bad_results:
            with self.subTest(result=result), patch.object(
                    effect_volleys, "find", return_value=result):
                self.assertEqual(
                    self._edits(draws=self.draws28, groups=self.groups28, trace=trace), {},
                )

        for failure in (
            ReplayError("AL-SCR-01", "bad stack"),
            ValueError("bad calibration"),
            OSError("missing calibration"),
        ):
            with self.subTest(failure=type(failure).__name__), patch.object(
                    effect_volleys, "find", side_effect=failure):
                self.assertEqual(
                    self._edits(draws=self.draws28, groups=self.groups28, trace=trace), {},
                )

        missing = dict(list(self.pool.items())[:-1])
        self.assertEqual(
            self._edits(draws=self.draws28, groups=self.groups28, pool=missing), {},
        )

    def test_edits_28_rejects_changed_draw13_address_or_upload(self):
        trace = self.trace
        with patch.object(effect_volleys, "find", return_value=self.volley):
            unchanged = _draws28(self.body_key)
            self.assertEqual(
                self._edits(draws=unchanged, groups=self.groups28, trace=trace),
                {13: {"keys": self.keys, "draws": (13,)}},
            )
            draw_cases = (
                lambda d: d.pop(),
                lambda d: d[13].update(triangles=4),
                lambda d: d[13].update(triangles=2.0),
                lambda d: d[13].update(triangles=True),
                lambda d: d[13].update(id="draw-12"),
                lambda d: d[13].update(samplers=None),
                lambda d: d[13]["samplers"].update({"0": None}),
                lambda d: d[13]["samplers"]["0"].update(height=32.0),
                lambda d: d[13]["samplers"]["0"].update(width=16),
                lambda d: d[13]["samplers"]["0"].update(rgba_sha256="0" * 64),
                lambda d: d[13]["samplers"].update(second={}),
                lambda d: (d.__setitem__(12, d[13]),
                           d.__setitem__(13, {"triangles": 0, "samplers": {}})),
            )
            for mutate in draw_cases:
                draws = _draws28(self.body_key)
                mutate(draws)
                with self.subTest(draws=draws[13]):
                    self.assertEqual(
                        self._edits(draws=draws, groups=self.groups28, trace=trace), {},
                    )

            without_body = dict(self.pool)
            without_body.pop(self.body_key)
            with (
                patch.object(target_inputs, "_UPLOADS",
                             io.digest(io.canonical(tuple(without_body)))),
                self.assertRaisesRegex(ReplayError, "AL-RPL-04"),
            ):
                self._edits(draws=self.draws28, groups=self.groups28, trace=trace)

    def test_edits_28_requires_exclusive_entity2_and_complete_source(self):
        trace = self.trace
        group_cases = (
            [],
            [_group("entity-1", 2, ((13, 0, 2),))],
            [_group("entity-2", 1, ((13, 0, 2),))],
            [_group("entity-2", 2.0, ((13, 0, 2),))],
            [_group("entity-2", True, ((13, 0, 2),))],
            [_group(ranges=((13, False, 2),))],
            [_group("entity-2", 2, ((12, 0, 2),))],
            [_group("entity-2", 2, ((13, 2, 2),))],
            [_group("entity-2", 2, ((13, 0, 4),))],
            [_group("entity-2", 2, ((12, 0, 2), (13, 0, 2)))],
            [_group("entity-2", 2, ((13, 0, 2),)), _group("entity-3", 2, ((12, 0, 2),))],
            [_group("entity-2", 2, ((13, 0, 2),)), _group("entity-1", 1, ((13, 0, 2),))],
            [_group("entity-2", 2, ((13, 0, 2),)), _group("entity-2", 2, ((12, 0, 2),))],
            [_group("entity-2", 1, ((13, 0, 2),)), _group("entity-3", 2, ((12, 0, 2),))],
        )
        with patch.object(effect_volleys, "find", return_value=self.volley):
            for groups in group_cases:
                with self.subTest(groups=groups):
                    self.assertEqual(
                        self._edits(draws=self.draws28, groups=groups, trace=trace), {},
                    )
            self.assertEqual(
                self._edits(
                    draws=self.draws28,
                    groups=[*self.groups28, _group("entity-1", 1, ((14, 0, 4),))],
                    trace=trace,
                ),
                {13: {"keys": self.keys, "draws": (13,)}},
            )

    def test_compare_28_uses_draw13_and_revalidates_stack(self):
        evidence = self._evidence(draws=self.draws28)
        replay = self._replay(inventory=self._inventory(primitive_id="d13-t0-n2"))
        with (
            patch.object(backend, "replay_stream", return_value=self.trace) as stream,
            patch.object(effect_volleys, "find", return_value=self.volley) as find,
        ):
            self.assertIsNone(target_inputs.compare(evidence, replay, _BOX))
        stream.assert_called_once_with(evidence)
        find.assert_called_once_with(self.trace, self.draws28)
        replay.matching_candidates.assert_called_once()
        args = replay.matching_candidates.call_args.args
        self.assertEqual(args[:2], ("d13-t0-n2", target_inputs.SUBJECT))

    def test_compare_27_does_not_read_stream_or_volley(self):
        replay = self._replay()
        with (
            patch.object(backend, "replay_stream", side_effect=AssertionError("stream read")),
            patch.object(effect_volleys, "find", side_effect=AssertionError("volley read")) as find,
        ):
            self.assertIsNone(target_inputs.compare(self._evidence(), replay, _BOX))
        find.assert_not_called()
        replay.matching_candidates.assert_called_once()

    def test_compare_28_rejects_unverified_trace_stack_and_upload(self):
        evidence = self._evidence(draws=self.draws28)
        for name, result, failure in (
            ("missing volley", None, None),
            ("wrong lane", SimpleNamespace(lane="creeps"), None),
            ("invalid stack", None, ReplayError("AL-SCR-01", "bad stack")),
            ("bad calibration", None, ValueError("bad calibration")),
        ):
            replay = self._replay(inventory=self._inventory(primitive_id="d13-t0-n2"))
            with (
                patch.object(backend, "replay_stream", return_value=self.trace) as stream,
                patch.object(effect_volleys, "find", return_value=result, side_effect=failure) as find,
                self.subTest(name=name),
                self.assertRaisesRegex(ReplayError, "AL-RPL-04"),
            ):
                target_inputs.compare(evidence, replay, _BOX)
            stream.assert_called_once_with(evidence)
            find.assert_called_once_with(self.trace, self.draws28)
            replay.matching_candidates.assert_not_called()

        replay = self._replay(inventory=self._inventory(primitive_id="d13-t0-n2"))
        with (
            patch.object(backend, "replay_stream", side_effect=ReplayError("AL-FRM-01", "bad stream")) as stream,
            patch.object(effect_volleys, "find") as find,
            self.assertRaisesRegex(ReplayError, "AL-FRM-01"),
        ):
            target_inputs.compare(evidence, replay, _BOX)
        stream.assert_called_once_with(evidence)
        find.assert_not_called()
        replay.matching_candidates.assert_not_called()

        bad_draws = _draws28(self.body_key, triangles=4)
        replay = self._replay(inventory=self._inventory(primitive_id="d13-t0-n2"))
        with (
            patch.object(backend, "replay_stream", return_value=self.trace),
            patch.object(effect_volleys, "find", return_value=self.volley),
            self.assertRaisesRegex(ReplayError, "AL-RPL-04"),
        ):
            target_inputs.compare(self._evidence(draws=bad_draws), replay, _BOX)
        replay.matching_candidates.assert_not_called()

    def test_compare_28_requires_one_complete_draw13_body_primitive(self):
        evidence = self._evidence(draws=self.draws28)
        extra_primitive = DrawPrimitive("d13-t0-n1", "entity-2", ())
        duplicate_owner = (
            DrawGroup("entity-2", (DrawPrimitive("d13-t0-n2", "entity-2", self.keys),)),
            DrawGroup("entity-1", (DrawPrimitive("d13-t0-n2", "entity-1", self.keys),)),
        )
        bad_inventories = (
            ("old draw12 primitive", self._inventory(primitive_id="d12-t0-n2")),
            ("empty", ()),
            ("wrong group id", self._inventory(
                group_id="entity-1", primitive_id="d13-t0-n2")),
            ("wrong source id", self._inventory(
                source_id="entity-1", primitive_id="d13-t0-n2")),
            ("wrong primitive id", self._inventory(primitive_id="d13-t0-n1")),
            ("extra entity-2 primitive", self._inventory(
                primitive_id="d13-t0-n2", extra=(extra_primitive,))),
            ("duplicate body primitive", duplicate_owner),
            ("reused body source", (*self._inventory(primitive_id="d13-t0-n2"), DrawGroup(
                "entity-1", (DrawPrimitive("d12-t0-n1", "entity-2", ()),)))),
            ("missing replacement", self._inventory(
                primitive_id="d13-t0-n2", replacements=self.keys[:-1])),
            ("altered replacements", self._inventory(
                primitive_id="d13-t0-n2", replacements=(*self.keys[:-1], "0" * 64))),
            ("empty replacements", self._inventory(
                primitive_id="d13-t0-n2", replacements=())),
        )
        for name, inventory in bad_inventories:
            replay = self._replay(inventory=inventory)
            with (
                patch.object(backend, "replay_stream", return_value=self.trace),
                patch.object(effect_volleys, "find", return_value=self.volley),
                self.subTest(name=name),
                self.assertRaisesRegex(ReplayError, "AL-RPL-04"),
            ):
                target_inputs.compare(evidence, replay, _BOX)
            replay.matching_candidates.assert_not_called()

    def test_compare_28_requires_unique_exact_candidate_match(self):
        evidence = self._evidence(draws=self.draws28)
        other = "a" * 64
        for name, matches in (
            ("multiple", (self.body_key, other)),
            ("duplicate", (self.body_key, self.body_key)),
            ("wrong single", (other,)),
            ("swapped", (other, self.body_key)),
            ("empty", ()),
        ):
            replay = self._replay(
                inventory=self._inventory(primitive_id="d13-t0-n2"), matches=matches,
            )
            with (
                patch.object(backend, "replay_stream", return_value=self.trace),
                patch.object(effect_volleys, "find", return_value=self.volley),
                self.subTest(name=name),
                self.assertRaisesRegex(ReplayError, "AL-IND-01"),
            ):
                target_inputs.compare(evidence, replay, _BOX)
            replay.matching_candidates.assert_called_once()

        replay = self._replay(
            inventory=self._inventory(primitive_id="d13-t0-n2"),
            side_effect=ReplayError("AL-RPL-04", "no replacement match"),
        )
        with (
            patch.object(backend, "replay_stream", return_value=self.trace),
            patch.object(effect_volleys, "find", return_value=self.volley),
            self.assertRaisesRegex(ReplayError, "AL-RPL-04"),
        ):
            target_inputs.compare(evidence, replay, _BOX)

    def test_model_input_is_actual_crop_input_bytes_with_visible_context(self):
        replay = self._replay()
        target_inputs.compare(self._evidence(), replay, _BOX)
        callback = replay.matching_candidates.call_args.args[2]
        spec = target_inputs.crop("frame-a", _BOX)
        self.assertEqual(
            spec,
            views.world_crop_index("frame-a", target_inputs.SUBJECT, "indicator",
                                   _BOX, target_inputs.POLICY),
        )

        rgb = bytes(854 * 480 * 3)
        payload = dataset_index.crop_input_bytes(rgb, spec, expected=spec)
        self.assertEqual(callback(rgb), payload)
        header, pixels = payload.split(b"\0", 1)
        self.assertEqual(
            json.loads(header),
            ["D", [128, 128], {
                "route": "indicator",
                "source_px": list(_BOX),
                "source_on_canvas_px": spec["source_on_canvas_px"],
            }],
        )
        self.assertEqual(pixels, views.restore_crop(rgb, spec, expected=spec))

        for name, (x, y), differs in (
            ("body pixel", (580, 350), True),
            ("margin outside body", (552, 350), True),
            ("outside crop", (548, 331), False),
        ):
            changed = bytearray(rgb)
            changed[((y * 854 + x) * 3) + 1] = 255
            with self.subTest(region=name):
                if differs:
                    self.assertNotEqual(callback(bytes(changed)), payload)
                else:
                    self.assertEqual(callback(bytes(changed)), payload)

        shifted = target_inputs.crop("frame-a", (551, 337, 615, 377))
        shifted_payload = dataset_index.crop_input_bytes(rgb, shifted, expected=shifted)
        self.assertNotEqual(shifted_payload, payload)
        self.assertEqual(
            json.loads(shifted_payload.split(b"\0", 1)[0])[2]["source_px"],
            [551, 337, 615, 377],
        )

    def test_empty_indicator_lane_skips_replacement_and_validator_recomputes(self):
        evidence, replay = object(), object()
        prove = Mock(return_value=_proof())
        with patch.object(target_inputs, "compare") as compare:
            rule = basic_world.indicator_rule(prove)
            result = rule.new_labeler()(evidence, replay)
            self.assertEqual(result.labels, {"combat_effects": {"indicators": []}})
            self.assertEqual(
                result.leaves,
                {"/combat_effects/indicators": LeafConclusion("VALUE", "AL-IND-01")},
            )
            compare.assert_not_called()
            self.assertEqual(prove.call_count, 1)

            validated = rule.validator(evidence, replay, deepcopy(result))
            self.assertEqual(validated, frozenset(result.leaves))
            self.assertEqual(prove.call_count, 2)
            compare.assert_not_called()

            forged = deepcopy(result)
            forged.labels["combat_effects"]["indicators"] = [{
                "kind": "target", "box": {}, "start": None, "end": None,
            }]
            with self.assertRaisesRegex(ReplayError, "AL-IND-01"):
                rule.validator(evidence, replay, forged)
            self.assertEqual(prove.call_count, 3)
            compare.assert_not_called()

    def test_validator_independently_remeasures_visible_reticle(self):
        evidence, replay = object(), object()
        prove = Mock(side_effect=[_proof(_BOX), _proof(_BOX_OTHER)])
        compare = Mock(return_value=None)
        with patch.object(target_inputs, "compare", compare):
            rule = basic_world.indicator_rule(prove)
            result = rule.new_labeler()(evidence, replay)
            self.assertEqual(compare.call_args_list, [call(evidence, replay, _BOX)])
            self.assertEqual(
                result.labels["combat_effects"]["indicators"][0]["kind"], "target",
            )
            self.assertEqual(
                result.leaves["/combat_effects/indicators/0/start"].state, "NA",
            )
            with self.assertRaisesRegex(ReplayError, "AL-IND-01"):
                rule.validator(evidence, replay, deepcopy(result))
            self.assertEqual(
                compare.call_args_list,
                [call(evidence, replay, _BOX), call(evidence, replay, _BOX_OTHER)],
            )

        prove = Mock(return_value=_proof(_BOX))
        compare = Mock(side_effect=[None, ReplayError("AL-IND-01", "second crop changed")])
        with patch.object(target_inputs, "compare", compare):
            rule = basic_world.indicator_rule(prove)
            result = rule.new_labeler()(evidence, replay)
            with self.assertRaisesRegex(ReplayError, "AL-IND-01"):
                rule.validator(evidence, replay, deepcopy(result))
            self.assertEqual(compare.call_count, 2)

    def test_validator_rejects_forged_visible_result_and_recomputes_crop(self):
        evidence, replay = object(), object()
        prove = Mock(return_value=_proof(_BOX))
        with patch.object(target_inputs, "compare") as compare:
            rule = basic_world.indicator_rule(prove)
            result = rule.new_labeler()(evidence, replay)
            compare.reset_mock()

            def tamper_kind(value):
                value.labels["combat_effects"]["indicators"][0]["kind"] = "line"

            def tamper_start(value):
                value.labels["combat_effects"]["indicators"][0]["start"] = {"x": 0.1, "y": 0.2}

            def tamper_leaf(value):
                value.leaves["/combat_effects/indicators/0/kind"] = LeafConclusion(
                    "VALUE", "AL-XXX-01",
                )

            def drop_leaf(value):
                value.leaves.pop("/combat_effects/indicators/0/box/x_min")

            for mutate in (tamper_kind, tamper_start, tamper_leaf, drop_leaf):
                bad = deepcopy(result)
                mutate(bad)
                compare.reset_mock()
                with self.subTest(mutation=mutate.__name__), self.assertRaisesRegex(ReplayError, "AL-IND-01"):
                    rule.validator(evidence, replay, bad)
                self.assertEqual(compare.call_count, 1)

            compare.reset_mock()
            with self.assertRaisesRegex(ReplayError, "AL-IND-01"):
                rule.validator(evidence, replay, "not-task-labels")
            self.assertEqual(compare.call_count, 1)

    def test_projection_checked_indicator_skips_empty_lane_without_crop(self):
        world = basic_world.world_labels(projection.WORLD, _proof())
        expert = basic_world.world_labels(target_inputs.EXPERT, _proof())
        tasks = {
            projection.WORLD: world,
            target_inputs.EXPERT: expert,
            target_inputs.TASK: expert,
        }
        with patch.object(target_inputs, "crop") as crop:
            self.assertIsNone(projection.checked_indicator("frame-a", world, tasks))
        crop.assert_not_called()

    def _restore(self, render, *, draws=None, groups=None, targets=_EMPTY,
                 icons=None, pickup=None):
        evidence = SimpleNamespace(
            snapshot={
                "draws": self.draws if draws is None else draws,
                "draw_groups": self.groups if groups is None else groups,
            },
            observation={"offline_candidates": {}},
        )
        with (
            patch.object(backend, "hud_replacements", return_value=({}, {})),
            patch.object(backend, "pickup_edits", return_value=dict(pickup or {})),
            patch.object(backend, "resource_edits", return_value={}),
            patch.object(backend, "heart_edits", return_value={}),
            patch.object(backend, "door_edits", return_value={}),
            patch.object(backend, "pool_edits", return_value={}),
            patch.object(backend, "player_edits", return_value={}),
        ):
            return backend._Restore(
                render, evidence, b"", dict(icons or {}),
                targets=self.pool if targets is _EMPTY else targets,
            )

    def test_backend_restore_exposes_only_declared_target_candidates(self):
        render = Mock(return_value=b"pixels")
        restore = self._restore(render)
        group, = restore.inventory()
        self.assertEqual(group.id, "entity-2")
        primitive, = group.primitives
        self.assertEqual(
            (primitive.id, primitive.source_id, primitive.replacements),
            (target_templates.BODY, "entity-2", self.keys),
        )
        restore.render(replace=(target_templates.BODY, self.body_key))
        render.assert_called_once_with((), 12, self.pool[self.body_key])

        render.reset_mock()
        unknown = "f" * 64
        self.assertNotIn(unknown, self.pool)
        with self.assertRaisesRegex(ReplayError, "AL-RPL-04"):
            restore.render(replace=(target_templates.BODY, unknown))
        render.assert_not_called()

        restore = self._restore(render, icons={unknown: b"icon"})
        with self.assertRaisesRegex(ReplayError, "AL-RPL-04"):
            restore.render(replace=(target_templates.BODY, unknown))

    def test_backend_restore_requires_targets_and_empty_route_skips_replacement(self):
        render = Mock(return_value=b"pixels")
        for name, options in (
            ("no target pool", {"targets": None}),
            ("no body upload", {"draws": _draws("0" * 64)}),
        ):
            restore = self._restore(render, **options)
            primitive, = restore.inventory()[0].primitives
            self.assertEqual(primitive.replacements, ())
            with self.subTest(name=name), self.assertRaisesRegex(ReplayError, "AL-RPL-04"):
                restore.render(replace=(target_templates.BODY, self.body_key))
            render.assert_not_called()

    def test_backend_restore_rejects_overlapping_reticle_edits(self):
        render = Mock(return_value=b"pixels")
        pickup = {12: {"keys": ("candidate",), "draws": (12,)}}
        with self.assertRaisesRegex(ReplayError, "AL-RPL-04"):
            self._restore(render, pickup=pickup)
        with self.assertRaisesRegex(ReplayError, "AL-RPL-04"):
            self._restore(render, icons={self.body_key: b"icon"})
