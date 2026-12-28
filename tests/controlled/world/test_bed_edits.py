from __future__ import annotations

import os
import struct
import unittest
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

from isaacvision.controlled import io
from isaacvision.controlled.capture import graphics, segment
from isaacvision.controlled.replay.atlas_edits import atlas_quad
from isaacvision.controlled.room import door_poses, doors
from isaacvision.controlled.visual import assets
from isaacvision.controlled.world import bed_edits

_GAME = Path(os.getenv("IV_TEST_GAME", "."))
_ANCHOR = (242, 188)
_FMT = (6408, 9728, 9728, 33071, 33071)
_PLAYER_PNG = "resources/gfx/characters/costumes/character_001_isaac.png"
_CORNERS = (0, 1, 2, 2, 1, 3)


def _words(*values):
    return struct.pack(f"<{len(values)}I", *values)


def _identifier(name):
    return _words(len(name)) + name


def _encode(events):
    out = bytearray(b"IVG1" + b"a" * 64 + struct.pack("<Q", 1))
    for event in events:
        kind = event[0]
        if kind == "texture":
            _, uid, fields, payload = event
            out += _words(ord("T"), uid, *fields)
            if fields[-1]:
                out += payload
        elif kind == "state":
            out += _words(ord("S"), *event[1])
        elif kind == "uniform":
            _, program, datatype, name, value = event
            out += _words(ord("U"), program, datatype) + _identifier(name) + value
        elif kind == "draw":
            _, program, vertices, arrays = event
            out += _words(ord("D"), program, vertices)
            for slot, (dim, value_kind, norm, data) in sorted(arrays.items()):
                out += _words(slot, dim, value_kind, norm) + data
            out += _words(0xFFFFFFFF)
        else:
            raise ValueError(kind)
    return bytes(out)


def _sampler(uid):
    return struct.pack("<II", 0, uid) + bytes(56)


@lru_cache(maxsize=1)
def _player_payload():
    with Image.open(_GAME / _PLAYER_PNG, formats=["PNG"]) as image:
        rgba = image.convert("RGBA").convert("RGBa")
        return assets.padded_texture(rgba).tobytes()


def _arrays(frame, anchor, size):
    crop, corners = doors.door_layer(frame, (anchor[0] / 2, anchor[1] / 2), 1)
    points = b"".join(struct.pack("<3f", *corners[v], door_poses.DEPTHS[13])
                      for v in _CORNERS)
    return {
        0: (3, 0x1406, 0, points),
        1: (4, 0x1406, 0, struct.pack("<4f", 1.0, 1.0, 1.0, 1.0) * 6),
        2: (2, 0x1406, 0, atlas_quad(size, crop)),
        3: (4, 0x1406, 0, struct.pack("<4f", 137.125, 2.0, 0.625, 0.0) * 6),
        4: (3, 0x1406, 0, struct.pack("<3f", 0.0, 0.0, 0.0) * 6),
        5: (2, 0x1406, 0, struct.pack("<2f", *size) * 6),
        6: (1, 0x1406, 0, struct.pack("<f", 0.0) * 6),
        7: (3, 0x1406, 0, struct.pack("<3f", 0.0, 0.0, 0.0) * 6),
    }


def _events(original="bed-isaac", anchor=_ANCHOR, *, arrays=None, payload=None,
            texture_format=_FMT, player_payload=None, player_vertices=12,
            player_uid=2007, bed_uid=2057):
    forms = bed_edits._forms(_GAME)
    frame, size, upload = forms[original]
    arrays = _arrays(frame, anchor, size) if arrays is None else arrays
    payload = upload if payload is None else payload
    player_payload = _player_payload() if player_payload is None else player_payload
    events = []
    for index in range(26):
        events.append(("state", (1315, *(0,) * 17)))
        if index == 11:
            events.append(("texture", bed_uid,
                           (size[0], size[1], *texture_format, 1), payload))
            events.append(("uniform", 12, 0x8B5E, b"Texture0", _sampler(bed_uid)))
            events.append(("draw", 12, 6, arrays))
        elif index == 12:
            events.append(("texture", player_uid,
                           (512, 512, *_FMT, 1), player_payload))
            events.append(("uniform", 12, 0x8B5E, b"Texture0", _sampler(player_uid)))
            events.append(("draw", 12, player_vertices,
                           {0: (3, 0x1406, 0, bytes(player_vertices * 12))}))
        else:
            events.append(("draw", 1, 6, {0: (3, 0x1406, 0, bytes(72))}))
    return events


def _fixture(original="bed-isaac", anchor=_ANCHOR, **kwargs):
    events = _events(original, anchor, **kwargs)
    trace = _encode(events)
    return trace, segment.draw_groups(trace), events


def _draw_at(trace, wanted):
    index = 0
    for kind, args in graphics.records(trace):
        if kind == "draw":
            if index == wanted:
                return args
            index += 1
    raise ValueError("missing draw")


def _tampered_arrays(arrays, slot, change):
    changed = dict(arrays)
    dim, kind, norm, data = arrays[slot]
    changed[slot] = (dim, kind, norm, change(data))
    return changed


@unittest.skipUnless(os.getenv("IV_TEST_GAME"), "set IV_TEST_GAME for the reference textures")
class _SyntheticBedEditTests(unittest.TestCase):
    def test_rejects_two_draws_inheriting_one_bed_sampler_binding(self):
        events = _events()
        upload = next(i for i, event in enumerate(events) if event[0] == "texture")
        earlier = events.pop(upload - 2)
        self.assertEqual(events.pop(upload - 2)[0], "state")
        events.insert(upload, (earlier[0], 12, *earlier[2:]))
        trace = _encode(events)
        draws = segment.draw_groups(trace)
        self.assertEqual(draws[10]["samplers"], draws[11]["samplers"])
        with self.assertRaisesRegex(ValueError, "reused for sampling"):
            bed_edits.build(_GAME, trace, draws, _ANCHOR, "bed-isaac")

    def test_all_forms_reconstruct_and_preserve_other_records(self):
        forms = bed_edits._forms(_GAME)
        for original in ("bed-isaac", "bed-mom"):
            trace, draws, _ = _fixture(original)
            replace = bed_edits.build(_GAME, trace, draws, _ANCHOR, original)
            self.assertEqual(replace(original), trace)
            self.assertEqual(replace("bed-barren"), replace("bed-barren"))
            self.assertEqual(replace(original), trace)
            outputs = {}
            original_records = list(graphics.records(trace))
            draw_ordinal = [i for i, (kind, _) in enumerate(original_records)
                            if kind == "draw"][11]
            sampler_uid = draws[11]["samplers"]["0"]["texture"]
            tex_ordinal = next(
                index for index, (kind, args) in enumerate(original_records)
                if kind == "texture" and args[0] == sampler_uid)
            old_draw = _draw_at(trace, 11)
            for key in bed_edits.KEYS:
                with self.subTest(original=original, key=key):
                    output = replace(key)
                    self.assertIsInstance(output, bytes)
                    self.assertEqual(output[:76], trace[:76])
                    if key == original:
                        self.assertEqual(output, trace)
                    else:
                        self.assertNotEqual(output, trace)
                    outputs[key] = output
                    new_records = list(graphics.records(output))
                    differences = [i for i, pair in enumerate(
                        zip(original_records, new_records, strict=True))
                        if pair[0] != pair[1]]
                    expected = sorted(
                        index for index in (tex_ordinal, draw_ordinal)
                        if original_records[index] != new_records[index])
                    self.assertEqual(differences, expected)
                    frame, size, payload = forms[key]
                    crop, corners = doors.door_layer(
                        frame, (_ANCHOR[0] / 2, _ANCHOR[1] / 2), 1)
                    new_pid, new_vertices, new_arrays = _draw_at(output, 11)
                    self.assertEqual((new_pid, new_vertices),
                                     (old_draw[0], old_draw[1]))
                    self.assertEqual(new_arrays[0][3], b"".join(
                        struct.pack("<3f", *corners[v], door_poses.DEPTHS[13])
                        for v in _CORNERS))
                    self.assertEqual(new_arrays[2][3], atlas_quad(size, crop))
                    self.assertEqual(new_arrays[5][3],
                                     struct.pack("<2f", *size) * 6)
                    for slot in (1, 3, 4, 6, 7):
                        self.assertEqual(new_arrays[slot], old_draw[2][slot])
                    new_texture = next(args for kind, args in new_records
                                       if kind == "texture" and args[0] == sampler_uid)
                    self.assertEqual(tuple(new_texture[1:3]), size)
                    self.assertEqual(tuple(new_texture[3:8]), _FMT)
                    self.assertEqual(new_texture[8], payload)
            self.assertEqual(len(set(outputs.values())), len(bed_edits.KEYS))

    def test_same_size_barren_and_mom_idle2_are_distinct(self):
        trace, draws, _ = _fixture("bed-isaac")
        replace = bed_edits.build(_GAME, trace, draws, _ANCHOR, "bed-isaac")
        isaac = replace("bed-isaac")
        barren = replace("bed-barren")
        old_pid, old_vertices, old_arrays = _draw_at(trace, 11)
        new_pid, new_vertices, new_arrays = _draw_at(barren, 11)
        self.assertEqual((new_pid, new_vertices), (old_pid, old_vertices))
        self.assertEqual(new_arrays[0][3], old_arrays[0][3])
        self.assertEqual(new_arrays[2][3], old_arrays[2][3])
        self.assertEqual(new_arrays[5][3], old_arrays[5][3])
        self.assertNotEqual(barren, isaac)
        texture = next(args for kind, args in graphics.records(barren)
                       if kind == "texture" and args[0] == draws[11]["samplers"]["0"]["texture"])
        self.assertEqual(tuple(texture[1:3]), (64, 128))
        self.assertEqual(io.digest(texture[8]),
                         bed_edits._PNGS["gfx/items/pick ups/isaacbed_barren.png"][4])

        mom_trace, mom_draws, _ = _fixture("bed-mom")
        mom_replace = bed_edits.build(_GAME, mom_trace, mom_draws, _ANCHOR, "bed-mom")
        mom_idle = _draw_at(mom_replace("bed-mom"), 11)[2][2][3]
        mom_alt = _draw_at(mom_replace("bed-mom-alt"), 11)[2][2][3]
        self.assertNotEqual(mom_idle, mom_alt)
        self.assertEqual(_draw_at(mom_replace("bed-mom-alt"), 11)[2][0][3],
                         _draw_at(mom_replace("bed-mom"), 11)[2][0][3])

    def test_projection_outside_screen_is_accepted(self):
        anchor = (846, 470)
        trace, draws, _ = _fixture("bed-isaac", anchor)
        replace = bed_edits.build(_GAME, trace, draws, anchor, "bed-isaac")
        self.assertEqual(replace("bed-isaac"), trace)
        for key in bed_edits.KEYS:
            with self.subTest(key=key):
                self.assertIsInstance(replace(key), bytes)

    def test_invalid_keys_anchor_and_layout_are_rejected(self):
        trace, draws, _ = _fixture("bed-isaac")
        for original in ("bed-barren", "bed-mom-alt", "dresser", "", None, 3):
            with self.subTest(original=original), self.assertRaises(ValueError):
                bed_edits.build(_GAME, trace, draws, _ANCHOR, original)
        replace = bed_edits.build(_GAME, trace, draws, _ANCHOR, "bed-isaac")
        for key in ("", "bed", "tv-alt", "carpet0", None, 1):
            with self.subTest(key=key), self.assertRaises(ValueError):
                replace(key)
        for anchor in (None, [_ANCHOR[0], _ANCHOR[1]], (121.0, 94.0),
                       (-1, 0), (855, 0), (0, 481), (True, 188), (1, 2, 3)):
            with self.subTest(anchor=anchor), self.assertRaises(ValueError):
                bed_edits.build(_GAME, trace, draws, anchor, "bed-isaac")
        for bad_trace in (bytearray(trace), b"", b"IVG1" + bytes(100)):
            with (self.subTest(bad_trace=type(bad_trace).__name__),
                  self.assertRaises(ValueError)):
                bed_edits.build(_GAME, bad_trace, draws, _ANCHOR, "bed-isaac")
        with self.assertRaises(ValueError):
            bed_edits.build(_GAME, trace, draws[:-1], _ANCHOR, "bed-isaac")
        with self.assertRaises(ValueError):
            bed_edits.build(_GAME, trace, deepcopy(draws) + [deepcopy(draws[-1])],
                            _ANCHOR, "bed-isaac")
        tampered_draws = deepcopy(draws)
        tampered_draws[11]["triangles"] = 4
        with self.assertRaises(ValueError):
            bed_edits.build(_GAME, trace, tampered_draws, _ANCHOR, "bed-isaac")
        tampered_draws = deepcopy(draws)
        tampered_draws[12]["samplers"]["0"]["rgba_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            bed_edits.build(_GAME, trace, tampered_draws, _ANCHOR, "bed-isaac")
        # Removing one draw record leaves an unsupported 25-draw stream.
        removed = list(_events())
        for index, event in enumerate(removed):
            if event[0] == "draw":
                del removed[index]
                break
        short_trace = _encode(removed)
        with self.assertRaises(ValueError):
            bed_edits.build(_GAME, short_trace, segment.draw_groups(short_trace),
                            _ANCHOR, "bed-isaac")

    def test_wrong_original_and_tampered_evidence_are_rejected(self):
        isaac_trace, isaac_draws, isaac_events = _fixture("bed-isaac")
        with self.assertRaises(ValueError):
            bed_edits.build(_GAME, isaac_trace, isaac_draws, _ANCHOR, "bed-mom")
        mom_trace, mom_draws, _ = _fixture("bed-mom")
        with self.assertRaises(ValueError):
            bed_edits.build(_GAME, mom_trace, mom_draws, _ANCHOR, "bed-isaac")

        frame = bed_edits._forms(_GAME)["bed-isaac"][0]
        arrays = _arrays(frame, _ANCHOR, (64, 128))

        def patched(slot, offset, fmt, change):
            _dim, _kind, _norm, data = arrays[slot]
            raw = bytearray(data)
            struct.pack_into(fmt, raw, offset, change(struct.unpack_from(
                fmt, raw, offset)[0]))
            return _tampered_arrays(arrays, slot, lambda _: bytes(raw))

        cases = (
            ("xy", patched(0, 0, "<f", lambda value: value + 1.0)),
            ("depth", patched(0, 8, "<f", lambda value: door_poses.DEPTHS[14])),
            ("uv", patched(2, 0, "<f", lambda value: value + 0.01)),
            ("color", patched(1, 0, "<f", lambda value: 0.5)),
            ("marker source", patched(3, 16, "<f", lambda value: 3.0)),
            ("marker tint", patched(3, 0, "<f", lambda value: 136.0)),
            ("texture size", patched(5, 0, "<f", lambda value: 96.0)),
            ("pixelation", patched(6, 0, "<f", lambda value: 1.0)),
            ("clip", patched(7, 0, "<f", lambda value: 1.0)),
            ("missing array", {key: value for key, value in arrays.items() if key != 7}),
            ("extra array", {**arrays, 8: arrays[0]}),
        )
        for name, changed in cases:
            with self.subTest(name=name):
                trace = _encode(_events(arrays=changed))
                with self.assertRaises(ValueError):
                    bed_edits.build(_GAME, trace, segment.draw_groups(trace),
                                    _ANCHOR, "bed-isaac")

        bad_payload = bytearray(bed_edits._forms(_GAME)["bed-isaac"][2])
        bad_payload[0] ^= 1
        for name, kwargs in (
            ("payload", {"payload": bytes(bad_payload)}),
            ("format", {"texture_format": (6409, 9728, 9728, 33071, 33071)}),
            ("player", {"player_payload": bytes(512 * 512 * 4)}),
            ("player vertices", {"player_vertices": 6}),
        ):
            with self.subTest(name=name):
                trace = _encode(_events(**kwargs))
                with self.assertRaises(ValueError):
                    bed_edits.build(_GAME, trace, segment.draw_groups(trace),
                                    _ANCHOR, "bed-isaac")

        # Duplicate texture record: the raw record and texture UID are not unique.
        events = list(isaac_events)
        for index, event in enumerate(events):
            if event[0] == "texture":
                events.insert(index, deepcopy(event))
                break
        trace = _encode(events)
        with self.assertRaises(ValueError):
            bed_edits.build(_GAME, trace, segment.draw_groups(trace),
                            _ANCHOR, "bed-isaac")

        # Reused for another sampling reference.
        events = list(_events())
        texture_index = next(i for i, event in enumerate(events)
                             if event[0] == "texture")
        texture_event = events.pop(texture_index)
        seen = 0
        for index, event in enumerate(events):
            if event[0] == "draw":
                if seen == 10:
                    events.insert(index, ("uniform", 12, 0x8B5E, b"Texture0",
                                          _sampler(texture_event[1])))
                    events.insert(index, texture_event)
                    break
                seen += 1
        trace = _encode(events)
        draws = segment.draw_groups(trace)
        self.assertEqual(len(draws), 26)
        with self.assertRaises(ValueError):
            bed_edits.build(_GAME, trace, draws, _ANCHOR, "bed-isaac")

        # Reused as a write target by another state record.
        events = list(_events())
        state_count = 0
        for index, event in enumerate(events):
            if event[0] == "state":
                if state_count == 10:
                    events[index] = ("state", (2057, *(0,) * 17))
                    break
                state_count += 1
        trace = _encode(events)
        with self.assertRaises(ValueError):
            bed_edits.build(_GAME, trace, segment.draw_groups(trace),
                            _ANCHOR, "bed-isaac")

    def test_resource_integrity_and_tv_layer_validation(self):
        trace, draws, _ = _fixture("bed-isaac")
        tmp = self.enterContext(TemporaryDirectory())
        game = Path(tmp)
        for spec in bed_edits._ANM2.values():
            target = game / spec["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((_GAME / spec["path"]).read_bytes())
        for path in (value[0] for value in bed_edits._PNGS.values()):
            target = game / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((_GAME / path).read_bytes())
        replace = bed_edits.build(game, trace, draws, _ANCHOR, "bed-isaac")
        self.assertEqual(replace("bed-isaac"), trace)
        self.assertIsInstance(replace("carpet"), bytes)

        png_rel = bed_edits._PNGS["gfx/items/pick ups/isaacbed.png"][0]
        saved = (game / png_rel).read_bytes()
        (game / png_rel).write_bytes(saved + b"x")
        with self.assertRaises(ValueError):
            bed_edits.build(game, trace, draws, _ANCHOR, "bed-isaac")
        (game / png_rel).unlink()
        with self.assertRaises(ValueError):
            bed_edits.build(game, trace, draws, _ANCHOR, "bed-isaac")
        (game / png_rel).write_bytes(saved)

        anm2_rel = bed_edits._ANM2["isaac"]["path"]
        raw = (game / anm2_rel).read_bytes()
        corrupted = raw.replace(b'<Animation Name="Idle"', b'<Animation Name="Other"', 1)
        (game / anm2_rel).write_bytes(corrupted)
        with self.assertRaises(ValueError):
            bed_edits.build(game, trace, draws, _ANCHOR, "bed-isaac")
        with (patch.dict(bed_edits._ANM2_SHA, {anm2_rel: io.digest(corrupted)}),
              self.assertRaisesRegex(ValueError, "animations")):
            bed_edits.build(game, trace, draws, _ANCHOR, "bed-isaac")
        (game / anm2_rel).write_bytes(raw)

        tv_rel = bed_edits._ANM2["tv"]["path"]
        tv_raw = (game / tv_rel).read_bytes()
        tv_corrupt = tv_raw.replace(
            b'<LayerAnimation LayerId="1" Visible="true" />',
            b'<LayerAnimation LayerId="1" Visible="true">'
            b'<Frame XPosition="0" YPosition="0" XPivot="128" YPivot="48" '
            b'XCrop="0" YCrop="0" Width="256" Height="256" XScale="100" '
            b'YScale="100" Delay="1" Visible="true" RedTint="255" '
            b'GreenTint="255" BlueTint="255" AlphaTint="255" RedOffset="0" '
            b'GreenOffset="0" BlueOffset="0" Rotation="0" Interpolated="false"/>'
            b'</LayerAnimation>', 1)
        self.assertNotEqual(tv_corrupt, tv_raw)
        (game / tv_rel).write_bytes(tv_corrupt)
        with (patch.dict(bed_edits._ANM2_SHA, {tv_rel: io.digest(tv_corrupt)}),
              self.assertRaisesRegex(ValueError, "layers")):
            bed_edits.build(game, trace, draws, _ANCHOR, "bed-isaac")
