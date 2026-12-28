"""Synthetic tests for static ANM2 layer lookup and upload/crop inspection."""

import json
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from isaacvision.controlled.io import digest
from isaacvision.controlled.visual import animation_layers
from isaacvision.controlled.visual.animation_layers import inspect_layers, layer_index


def _frame(crop=(0, 0, 8, 8), *, delay=1, visible=True, interpolated=False):
    return (
        '<Frame XPosition="0" YPosition="0" XPivot="0" YPivot="0" '
        f'XCrop="{crop[0]}" YCrop="{crop[1]}" '
        f'Width="{crop[2] - crop[0]}" Height="{crop[3] - crop[1]}" '
        'XScale="100" YScale="100" Rotation="0" '
        f'Delay="{delay}" Visible="{str(visible).lower()}" '
        f'Interpolated="{str(interpolated).lower()}"/>'
    )


def _actor(*, animation="Idle", frame_num=2, root=None, tracks=None,
           sheets=None, layers=None, extra=""):
    if root is None:
        root = [_frame(delay=frame_num)]
    if tracks is None:
        tracks = [
            f'<LayerAnimation LayerId="0">{_frame((0, 0, 8, 8), delay=frame_num)}</LayerAnimation>',
            f'<LayerAnimation LayerId="1">{_frame((8, 0, 16, 8), delay=frame_num)}</LayerAnimation>',
        ]
    if sheets is None:
        sheets = '<Spritesheets><Spritesheet Id="0" Path="test.png"/></Spritesheets>'
    if layers is None:
        layers = ('<Layers><Layer Id="0" SpritesheetId="0"/>'
                  '<Layer Id="1" SpritesheetId="0"/></Layers>')
    return (
        '<AnimatedActor>'
        f'<Content>{sheets}{layers}</Content>'
        f'<Animations><Animation Name="{animation}" FrameNum="{frame_num}">'
        f'<RootAnimation>{"".join(root)}</RootAnimation>'
        f'<LayerAnimations>{"".join(tracks)}</LayerAnimations>'
        f'</Animation>{extra}</Animations>'
        '</AnimatedActor>'
    )


def _words(*values):
    return struct.pack(f"<{len(values)}I", *values)


def _symbol(name):
    return _words(len(name)) + name


def _quad_vertices(crop=(0, 0, 8, 8), *, anchor=(10, 20), width=32, height=32):
    left, top, right, bottom = crop
    x0, y0 = anchor
    x1, y1 = x0 + right - left, y0 + bottom - top
    points = {
        (0, 0): (x0, y0, -1.0),
        (0, 1): (x0, y1, -1.0),
        (1, 0): (x1, y0, -1.0),
        (1, 1): (x1, y1, -1.0),
    }
    vertices = []
    for u, v in ((0, 0), (0, 1), (1, 0), (1, 0), (0, 1), (1, 1)):
        px = right if u else left
        py = bottom if v else top
        vertices.append((points[(u, v)], (px / width, py / height)))
    return vertices


def _draw_trace(batches, *, token=b"a" * 64):
    """Build a minimal IVG1 stream and matching draw inventory entries."""
    trace = bytearray(b"IVG1" + token + struct.pack("<Q", 1))
    trace.extend(_words(ord("P"), 5))
    for stage, source in ((0x8B31, b"vs"), (0x8B30, b"fs")):
        trace.extend(_words(stage, len(source)) + source)
    trace.extend(_words(2, 0) + _symbol(b"Position")
                 + _words(1) + _symbol(b"TexCoord"))
    draws = []
    for target, sampler, vertices in batches:
        trace.extend(_words(ord("S"), target, *([0] * 17)))
        trace.extend(_words(ord("D"), 5, len(vertices)))
        trace.extend(_words(0, 3, 0x1406, 0))
        trace.extend(b"".join(struct.pack("<3f", *pos) for pos, _ in vertices))
        trace.extend(_words(1, 2, 0x1406, 0))
        trace.extend(b"".join(struct.pack("<2f", *uv) for _, uv in vertices))
        trace.extend(_words(0xFFFFFFFF))
        width, height, sha = sampler
        draws.append({
            "id": f"draw-{len(draws)}", "program": 5, "target": target,
            "triangles": len(vertices) // 3,
            "samplers": {"0": {"texture": 17, "width": width,
                               "height": height, "rgba_sha256": sha}},
        })
    return bytes(trace), draws


def _flatten(*quad_lists):
    return [vertex for quad in quad_lists for vertex in quad]


def _group(group_id, source, *ranges):
    return {
        "id": group_id, "source": source,
        "ranges": [{"draw": draw, "first": first, "count": count}
                   for draw, first, count in ranges],
    }


def _entity(source=1, sprite="gfx/test.anm2", animation="Idle", frame=0, **extra):
    return {"source": source, "sprite": sprite, "animation": animation,
            "animation_frame": frame, "visible": True, **extra}


def _fixed(layers):
    def lookup(sprite, animation, frame):
        return {
            "status": "candidate", "reason": "static_layer_candidates",
            "layers": [{"sheet": sheet, "crop": list(crop)} for sheet, crop in layers],
        }
    return lookup


_SHA = "a" * 64
_SAMPLER = (32, 32, _SHA)


class _LayerIndexTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        self.game = Path(tmp)
        folder = self.game / "resources/gfx"
        folder.mkdir(parents=True)
        self.path = folder / "test.anm2"
        self.visual = {"animations": {
            "GFX\\Test.ANM2": {"sha256": "", "textures": [], "phases": []},
        }}

    def install(self, xml, *, key="GFX\\Test.ANM2"):
        self.path.write_text(xml, encoding="utf-8")
        self.visual = {"animations": {
            key: {"sha256": digest(xml.encode("utf-8")),
                  "textures": ["gfx/test.png"], "phases": [["Idle", 2]]},
        }}

    def lookup(self, xml=None):
        if xml is not None:
            self.install(xml)
        return layer_index(self.game, self.visual)

    def test_normalized_static_layers_and_bounded_cache(self):
        lookup = self.lookup(_actor())
        first = lookup("GFX\\TEST.ANM2", "Idle", 0)
        self.assertEqual(first["status"], "candidate")
        self.assertEqual(first["reason"], "static_layer_candidates")
        self.assertEqual(first["layers"], [
            {"sheet": "gfx/test.png", "crop": [0, 0, 8, 8]},
            {"sheet": "gfx/test.png", "crop": [8, 0, 16, 8]},
        ])
        self.assertEqual(json.loads(json.dumps(first, allow_nan=False)), first)
        first["layers"].clear()
        self.assertEqual(lookup("gfx/test.anm2", "Idle", 0)["layers"],
                         self.lookup(_actor())("gfx/test.anm2", "Idle", 0)["layers"])

        with patch.object(animation_layers, "_CACHE_LIMIT", 2), \
                patch.object(animation_layers, "read",
                             wraps=animation_layers.read) as read:
            cached = layer_index(self.game, self.visual)
            for frame in (0, 0, 1, 0, 2, 1):
                cached("gfx/test.anm2", "Idle", frame)
            self.assertEqual(read.call_count, 4)

    def test_current_keyframe_visibility_and_selection(self):
        tracks = [
            '<LayerAnimation LayerId="0">'
            + _frame((0, 0, 8, 8), delay=2)
            + _frame((8, 0, 16, 8), delay=2)
            + '</LayerAnimation>',
            '<LayerAnimation LayerId="1" Visible="false">'
            + _frame((16, 0, 24, 8), delay=4) + '</LayerAnimation>',
        ]
        lookup = self.lookup(_actor(frame_num=4, tracks=tracks))
        self.assertEqual(lookup("gfx/test.anm2", "Idle", 0)["layers"],
                         [{"sheet": "gfx/test.png", "crop": [0, 0, 8, 8]}])
        self.assertEqual(lookup("gfx/test.anm2", "Idle", 2)["layers"],
                         [{"sheet": "gfx/test.png", "crop": [8, 0, 16, 8]}])
        hidden = self.lookup(_actor(frame_num=4, tracks=[
            f'<LayerAnimation LayerId="0">{_frame(visible=False, delay=4)}</LayerAnimation>',
        ]))
        self.assertEqual(hidden("gfx/test.anm2", "Idle", 0)["status"], "unresolved")
        self.assertEqual(hidden("gfx/test.anm2", "Idle", 0)["reason"], "no_visible_layers")

    def test_source_hash_and_input_validation(self):
        lookup = self.lookup(_actor())
        self.assertEqual(lookup("../bad.anm2", "Idle", 0)["reason"], "invalid_path")
        self.assertEqual(lookup("gfx/unknown.anm2", "Idle", 0)["reason"], "missing_sprite")
        self.assertEqual(lookup("gfx/test.anm2", "", 0)["reason"], "empty_animation")
        self.assertEqual(lookup("gfx/test.anm2", "Walk", 0)["reason"], "missing_animation")
        for frame in ("0", True, None):
            self.assertEqual(lookup("gfx/test.anm2", "Idle", frame)["reason"],
                             "invalid_frame")
        self.assertEqual(lookup("gfx/test.anm2", "Idle", -1)["reason"], "negative_frame")
        self.assertEqual(lookup("gfx/test.anm2", "Idle", 2)["reason"],
                         "frame_out_of_range")
        self.path.write_text(_actor(frame_num=3), encoding="utf-8")
        self.assertEqual(layer_index(self.game, self.visual)(
            "gfx/test.anm2", "Idle", 0)["reason"], "source_mismatch")

    def test_duplicate_normalized_visual_entries_are_unresolved(self):
        xml = _actor()
        self.path.write_text(xml, encoding="utf-8")
        sha = digest(xml.encode("utf-8"))
        visual = {"animations": {
            "gfx/test.anm2": {"sha256": sha},
            "GFX\\TEST.ANM2": {"sha256": sha},
        }}
        lookup = layer_index(self.game, visual)
        self.assertEqual(lookup("gfx/test.anm2", "Idle", 0)["reason"],
                         "duplicate_sprite")

    def test_ambiguous_ids_tracks_interpolation_and_crops_are_unresolved(self):
        first_crop = _frame((0, 0, 8, 8), delay=2)
        cases = {
            "invalid_interpolation": _actor(
                root=[_frame(delay=2).replace('Interpolated="false"', 'Interpolated="bad"')]),
            "invalid_crop": _actor(tracks=[
                '<LayerAnimation LayerId="0">'
                + first_crop.replace('Width="8"', 'Width="0"')
                + '</LayerAnimation>',
            ]),
            "duplicate_id": _actor(sheets=(
                '<Spritesheets><Spritesheet Id="0" Path="test.png"/>'
                '<Spritesheet Id="0" Path="other.png"/></Spritesheets>')),
            "ambiguous_track": _actor(tracks=[
                f'<LayerAnimation LayerId="0">{first_crop}</LayerAnimation>',
                f'<LayerAnimation LayerId="0">{first_crop}</LayerAnimation>',
            ]),
            "missing_root": _actor(root=[]),
            "invalid_sheet": _actor(sheets=(
                '<Spritesheets><Spritesheet Id="0" Path="../test.png"/></Spritesheets>')),
            "duplicate_animation": _actor(extra=(
                '<Animation Name="Idle" FrameNum="2">'
                f'<RootAnimation>{_frame(delay=2)}</RootAnimation>'
                '<LayerAnimations></LayerAnimations></Animation>')),
        }
        for expected, xml in cases.items():
            with self.subTest(expected=expected):
                result = self.lookup(xml)("gfx/test.anm2", "Idle", 0)
                self.assertEqual((result["status"], result["reason"]),
                                 ("unresolved", expected))
                self.assertEqual(result["layers"], [])

        unknown_track = self.lookup(_actor(tracks=[
            f'<LayerAnimation LayerId="9">{_frame(delay=2)}</LayerAnimation>',
        ]))
        self.assertEqual(unknown_track("gfx/test.anm2", "Idle", 0)["reason"],
                         "ambiguous_track")

    def test_interpolated_transform_retains_current_keyframe_crop_until_delay(self):
        current = _frame((0, 0, 8, 8), delay=3, interpolated=True)
        following = _frame((12, 1, 30, 16)).replace('XPosition="0"', 'XPosition="17"')
        lookup = self.lookup(_actor(frame_num=4, root=[current, following], tracks=[
            f'<LayerAnimation LayerId="0">{current}{following}</LayerAnimation>',
        ]))
        for t in range(4):
            result = lookup("gfx/test.anm2", "Idle", t)
            self.assertEqual(result["status"], "candidate")
            self.assertEqual(result["layers"][0]["crop"], [0, 0, 8, 8] if t < 3 else [12, 1, 30, 16])


class _InspectLayersTests(unittest.TestCase):
    def inspect(self, trace, draws, groups, obs, uploads=None):
        if uploads is None:
            uploads = {_SAMPLER: ["gfx/test.png"]}
        result = inspect_layers(_fixed([("gfx/test.png", (0, 0, 8, 8))]),
                                trace, draws, groups, obs, uploads)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        for entry in result.values():
            self.assertEqual(set(entry), {"status", "reason"})
            self.assertIn(entry["status"], ("candidate", "unresolved"))
            self.assertTrue(isinstance(entry["reason"], str) and entry["reason"])
        return result

    def test_overlay_root_clock_is_independent_and_must_match_all_quads(self):
        body, head = (0, 0, 8, 8), (8, 0, 16, 8)
        trace, draws = _draw_trace([(10, _SAMPLER, _flatten(
            _quad_vertices(body), _quad_vertices(head)))])
        groups = [_group("p", 1, (0, 0, 4))]

        def lookup(sprite, animation, frame):
            crop = head if (animation, frame) == ("HeadDown", 3) else body
            return _fixed([("gfx/test.png", crop)])(sprite, animation, frame)

        def inspect(**fields):
            return inspect_layers(lookup, trace, draws, groups, {"entities": [_entity(**fields)]},
                                  {_SAMPLER: ["gfx/test.png"]})["p"]

        self.assertEqual(inspect(overlay_animation="HeadDown", overlay_frame=3)["status"], "candidate")
        self.assertEqual(inspect()["reason"], "unmatched_quad")
        self.assertEqual(inspect(overlay_animation="", overlay_frame=-1)["reason"], "unmatched_quad")
        for name, frame in (("HeadDown", 0), ("HeadDown", -1), ("", 0), ("", False), (None, -1)):
            with self.subTest(name=name, frame=frame):
                self.assertEqual(inspect(overlay_animation=name, overlay_frame=frame)["status"], "unresolved")
        self.assertEqual(inspect(overlay_animation="HeadDown")["reason"], "invalid_overlay")

    def test_same_target_draws_combine_and_shared_draw_sources_stay_separate(self):
        crop_a, crop_b, crop_c = (0, 0, 8, 8), (8, 0, 16, 8), (16, 0, 24, 8)
        trace, draws = _draw_trace([
            (10, _SAMPLER, _flatten(
                _quad_vertices(crop_a), _quad_vertices(crop_b))),
            (10, _SAMPLER, _quad_vertices(crop_c)),
        ])
        groups = [
            _group("source-1", 1, (0, 0, 2), (1, 0, 2)),
            _group("source-2", 2, (0, 2, 2)),
            _group("unowned", None, (1, 0, 2)),
        ]
        lookup = _fixed([
            ("gfx/test.png", crop_a),
            ("gfx/test.png", crop_c),
        ])
        obs = {"entities": [_entity(1), _entity(2)]}
        uploads = {_SAMPLER: ["gfx/test.png"]}
        result = inspect_layers(lookup, trace, draws, groups, obs, uploads)
        self.assertEqual(set(result), {"source-1", "source-2"})
        self.assertEqual(result["source-1"]["status"], "candidate")
        self.assertEqual(result["source-2"]["status"], "unresolved")
        result = inspect_layers(
            lookup, trace, draws,
            [_group("source-1", 1, (0, 0, 2), (1, 0, 2))],
            obs, uploads)
        self.assertEqual(result["source-1"],
                         {"status": "candidate",
                          "reason": "static_layer_crop_upload_match"})

    def test_different_targets_are_never_merged(self):
        crop_a, crop_b = (0, 0, 8, 8), (8, 0, 16, 8)
        trace, draws = _draw_trace([
            (10, _SAMPLER, _quad_vertices(crop_a)),
            (20, _SAMPLER, _quad_vertices(crop_b)),
        ])
        groups = [_group("g", 1, (0, 0, 2), (1, 0, 2))]
        obs = {"entities": [_entity(1)]}
        split = inspect_layers(
            _fixed([("gfx/test.png", crop_a), ("gfx/test.png", crop_b)]),
            trace, draws, groups, obs, {_SAMPLER: ["gfx/test.png"]})
        self.assertEqual((split["g"]["status"], split["g"]["reason"]),
                         ("unresolved", "unmatched_layer"))

        both = _flatten(_quad_vertices(crop_a), _quad_vertices(crop_b))
        trace, draws = _draw_trace([
            (10, _SAMPLER, both), (20, _SAMPLER, both)])
        combined = inspect_layers(
            _fixed([("gfx/test.png", crop_a), ("gfx/test.png", crop_b)]),
            trace, draws, [_group("g", 1, (0, 0, 4), (1, 0, 4))],
            obs, {_SAMPLER: ["gfx/test.png"]})
        self.assertEqual(combined["g"]["status"], "candidate")

    def test_substitution_unmatched_ambiguity_and_bounds_are_only_unresolved(self):
        crop = (0, 0, 8, 8)
        trace, draws = _draw_trace([(10, _SAMPLER, _quad_vertices(crop))])
        groups = [_group("g", 1, (0, 0, 2))]
        obs = {"entities": [_entity(1)]}
        substitution = inspect_layers(
            _fixed([("gfx/test.png", crop)]), trace, draws, groups, obs,
            {_SAMPLER: ["gfx/other.png"]})
        self.assertEqual(substitution["g"],
                         {"status": "unresolved", "reason": "texture_substitution"})
        missing = inspect_layers(
            _fixed([("gfx/test.png", crop), ("gfx/test.png", (8, 0, 16, 8))]),
            trace, draws, groups, obs, {_SAMPLER: ["gfx/test.png"]})
        self.assertEqual(missing["g"]["reason"], "unmatched_layer")

        extra_trace, extra_draws = _draw_trace([
            (10, _SAMPLER, _flatten(_quad_vertices(crop), _quad_vertices(crop)))])
        extra = inspect_layers(
            _fixed([("gfx/test.png", crop)]), extra_trace, extra_draws,
            [_group("g", 1, (0, 0, 4))], obs, {_SAMPLER: ["gfx/test.png"]})
        self.assertEqual(extra["g"]["reason"], "unmatched_quad")

        ambiguous_uploads = {_SAMPLER: ["gfx/a.png", "gfx/b.png"]}
        ambiguous = inspect_layers(
            _fixed([("gfx/a.png", crop), ("gfx/b.png", crop)]),
            extra_trace, extra_draws, [_group("g", 1, (0, 0, 4))],
            obs, ambiguous_uploads)
        self.assertEqual(ambiguous["g"]["reason"], "ambiguous_match")

        outside_trace, outside_draws = _draw_trace([
            (10, _SAMPLER, _quad_vertices((0, 0, 40, 8)))])
        outside = inspect_layers(
            _fixed([("gfx/test.png", crop)]), outside_trace, outside_draws,
            groups, obs, {_SAMPLER: ["gfx/test.png"]})
        self.assertEqual(outside["g"]["reason"], "invalid_quad")

    def test_aliases_normalization_and_duplicate_layers(self):
        crop = (0, 0, 8, 8)
        trace, draws = _draw_trace([
            (10, _SAMPLER, _flatten(_quad_vertices(crop), _quad_vertices(crop)))])
        obs = {"entities": [_entity(1)]}
        result = inspect_layers(
            _fixed([("gfx/test.png", crop), ("gfx/test.png", crop)]),
            trace, draws, [_group("g", 1, (0, 0, 4))], obs,
            {_SAMPLER: ["GFX\\Test.PNG", "gfx/alias.png"]})
        self.assertEqual(result["g"]["status"], "candidate")

    def test_observations_grid_binding_and_inventory_failures(self):
        crop = (0, 0, 8, 8)
        trace, draws = _draw_trace([(10, _SAMPLER, _quad_vertices(crop))])
        groups = [_group("g", 4097, (0, 0, 2))]
        grid = [{"source": 4097, "sprite": "gfx/test.anm2",
                 "animation": "Idle", "animation_frame": 0}]
        lookup = _fixed([("gfx/test.png", crop)])
        uploads = {_SAMPLER: ["gfx/test.png"]}
        grid_result = inspect_layers(
            lookup, trace, draws, groups, {"grid": grid}, uploads)
        self.assertEqual(grid_result["g"]["status"], "candidate")

        missing = inspect_layers(
            lookup, trace, draws, groups, {"entities": []}, uploads)
        self.assertEqual(missing["g"]["reason"], "missing_observation")
        duplicate = inspect_layers(
            lookup, trace, draws, groups,
            {"entities": [_entity(4097), _entity(4097)]}, uploads)
        self.assertEqual(duplicate["g"]["reason"], "ambiguous_observation")
        invisible = inspect_layers(
            lookup, trace, draws, [_group("g", 1, (0, 0, 2))],
            {"entities": [_entity(1, visible=False)]}, uploads)
        self.assertEqual(invisible["g"]["reason"], "observation_invisible")
        bad_token = inspect_layers(
            lookup, trace, draws, [_group("g", 1, (0, 0, 2))],
            {"entities": [_entity(1)], "bind_token": "b" * 64}, uploads)
        self.assertEqual(bad_token["g"]["reason"], "bind_mismatch")
        unresolved = inspect_layers(
            lambda *args: {"status": "unresolved", "reason": "interpolated",
                           "layers": []},
            trace, draws, [_group("g", 1, (0, 0, 2))],
            {"entities": [_entity(1)]}, uploads)
        self.assertEqual(unresolved["g"]["reason"], "interpolated")
        wrong_draws = [dict(draws[0], target=99)]
        mismatch = inspect_layers(
            lookup, trace, wrong_draws, [_group("g", 1, (0, 0, 2))],
            {"entities": [_entity(1)]}, uploads)
        self.assertEqual(mismatch["g"]["reason"], "draw_inventory_mismatch")
        odd = inspect_layers(
            lookup, trace, draws, [_group("g", 1, (0, 0, 1))],
            {"entities": [_entity(1)]}, uploads)
        self.assertEqual(odd["g"]["reason"], "invalid_range")

    def test_integration_with_layer_index(self):
        tmp = self.enterContext(TemporaryDirectory())
        game = Path(tmp)
        folder = game / "resources/gfx"
        folder.mkdir(parents=True)
        xml = _actor(tracks=[
            f'<LayerAnimation LayerId="0">{_frame((0, 0, 8, 8), delay=2)}</LayerAnimation>',
            f'<LayerAnimation LayerId="1">{_frame((8, 0, 16, 8), delay=2)}</LayerAnimation>',
        ])
        path = folder / "test.anm2"
        path.write_text(xml, encoding="utf-8")
        visual = {"animations": {"gfx/test.anm2": {
            "sha256": digest(xml.encode("utf-8")), "textures": ["gfx/test.png"],
            "phases": [["Idle", 2]],
        }}}
        lookup = layer_index(game, visual)
        crop_a, crop_b = (0, 0, 8, 8), (8, 0, 16, 8)
        trace, draws = _draw_trace([
            (10, _SAMPLER, _flatten(
                _quad_vertices(crop_a), _quad_vertices(crop_b))),
        ])
        obs = {
            "bind_token": "a" * 64,
            "entities": [_entity(1, sprite="GFX\\TEST.ANM2")],
        }
        result = inspect_layers(
            lookup, trace, draws, [_group("g", 1, (0, 0, 4))], obs,
            {_SAMPLER: ["gfx/test.png"]})
        self.assertEqual(result, {"g": {
            "status": "candidate",
            "reason": "static_layer_crop_upload_match",
        }})
