from __future__ import annotations

import struct
import unittest
from unittest.mock import patch

import numpy as np

from isaacvision.controlled.hud import charge_bars as bars
from isaacvision.controlled.io import digest
from isaacvision.controlled.replay.backend import primitive_id
from isaacvision.dataset.replay import ReplayError

_RULE = "AL-HUD-02"
_UID = "c:plan:episode::step"
_WIDTH, _HEIGHT = 854, 480
_PID = 12
_TEXTURE = 2145
_TARGET = 1113
_UPLOAD = (128, 64)
_PAYLOAD = bytes((index * 37 + 11) % 256 for index in range(128 * 64 * 4))
_VS = b"synthetic-vertex-shader"
_FS = b"synthetic-fragment-shader"
_STATE = (1, 0, 0, 854, 480, 1, 771, 1, 771, 1028, 516, 516, 1, 1, 1, 1)
_ATTRIBUTES = (
    (0, b"Position"), (1, b"Color"), (2, b"TexCoord"), (3, b"ColorizeIn"),
    (4, b"ColorOffsetIn"), (5, b"TextureSize"), (6, b"PixelationAmount"),
    (7, b"ClipPlane"),
)
_SPECS = {
    "primary": {
        "draw": 31, "bar": (100, 26, 132, 90), "full_top": 26,
        "overlay": (0, 32, 16, 64), "max_charge": 4,
        "crop": ("active_items_top_left", "active_primary"),
    },
    "secondary": {
        "draw": 29, "bar": (20, 25, 36, 57), "full_top": 26,
        "overlay": (32, 32, 48, 64), "max_charge": 2,
        "crop": ("active_items_top_left", "active_secondary"),
    },
    "pocket_slot_0": {
        "draw": 33, "bar": (802, 410, 834, 474), "full_top": 3,
        "overlay": (0, 32, 16, 64), "max_charge": 4,
        "crop": ("pocket", "pocket_slot_0"),
    },
}
_BY_DRAW = {spec["draw"]: (name, spec) for name, spec in _SPECS.items()}

def _mask(box):
    result = np.zeros((_HEIGHT, _WIDTH), dtype=bool)
    left, top, right, bottom = box
    result[top:bottom, left:right] = True
    return result

def _valid_masks():
    masks = {}
    for name, spec in _SPECS.items():
        draw = spec["draw"]
        if name == "primary":
            empty, full, overlay = (110, 32, 124, 88), None, (110, 42, 118, 68)
        elif name == "secondary":
            empty, full, overlay = (25, 28, 32, 56), None, (25, 39, 29, 41)
        else:
            empty, full, overlay = (814, 418, 826, 472), (812, 416, 820, 462), (
                812, 426, 820, 452)
        masks[primitive_id(draw, 0, 2)] = _mask(empty)
        masks[primitive_id(draw, 2, 2)] = (
            np.zeros((_HEIGHT, _WIDTH), dtype=bool) if full is None else _mask(full))
        masks[primitive_id(draw, 4, 2)] = _mask(overlay)
    return masks

class _Replay:
    def __init__(self, masks=None, *, error=None, raw=None):
        self.masks = _valid_masks() if masks is None else masks
        self.error = error
        self.raw = raw
        self.calls = []

    def ablate_primitives(self, *keys):
        self.calls.append(keys)
        if self.error is not None:
            raise self.error
        key, = keys
        if self.raw is not None:
            return self.raw(key, self.masks[key])
        mask = self.masks[key]
        return mask, mask

def _draws(primary_sha=None):
    sha = digest(_PAYLOAD) if primary_sha is None else primary_sha
    draws = [{} for _ in range(34)]
    for spec in _SPECS.values():
        draw = spec["draw"]
        draws[draw] = {
            "id": f"draw-{draw}",
            "program": _PID,
            "target": _TARGET,
            "triangles": 6,
            "samplers": {"0": {
                "texture": _TEXTURE, "width": _UPLOAD[0], "height": _UPLOAD[1],
                "rgba_sha256": sha,
            }},
        }
    return draws

def _quad_vertices(rect):
    left, top, right, bottom = rect
    return ((left, top), (left, bottom), (right, top),
            (right, top), (left, bottom), (right, bottom))

def _bar_arrays(rects, uvs, vertices=18):
    xy = []
    uv = []
    for rect in rects:
        for x, y in _quad_vertices(rect):
            xy.append((x / 2.0, y / 2.0, 0.0))
    for rect in uvs:
        for u, v in _quad_vertices(rect):
            uv.append((u / 128.0, v / 64.0))
    arrays = {
        0: (3, 0x1406, 0, b"".join(struct.pack("<3f", *v) for v in xy)),
        1: (4, 0x1406, 0, struct.pack("<4f", 1., 1., 1., 1.) * vertices),
        2: (2, 0x1406, 0, b"".join(struct.pack("<2f", *v) for v in uv)),
        3: (4, 0x1406, 0, struct.pack("<4f", 0., 0., 0., 0.) * vertices),
        4: (3, 0x1406, 0, struct.pack("<3f", 0., 0., 0.) * vertices),
        5: (2, 0x1406, 0, struct.pack("<2f", 128., 64.) * vertices),
        6: (1, 0x1406, 0, struct.pack("<1f", 0.) * vertices),
        7: (3, 0x1406, 0, struct.pack("<3f", 0., 0., 0.) * vertices),
    }
    return arrays

def _full_rect(spec):
    bar = spec["bar"]
    scale = (bar[2] - bar[0]) // 16
    height = (32 - spec["full_top"]) * scale
    return (bar[0], bar[3] - height, bar[2], bar[3])

def _target_arrays(name, spec):
    return _bar_arrays(
        [spec["bar"], _full_rect(spec), spec["bar"]],
        [(0, 0, 16, 32), (16, spec["full_top"], 32, 32), spec["overlay"]],
    )

def _events():
    events = [
        ("program", _PID, ((0x8B31, _VS), (0x8B30, _FS)), list(_ATTRIBUTES)),
        ("texture", _TEXTURE,
         (128, 64, 6408, 9728, 9728, 33071, 33071, 1), _PAYLOAD),
    ]
    transform = struct.pack("<16f", *bars.FLOOR_ROOM_TRANSFORM)
    sampler = struct.pack("<II", 0, _TEXTURE) + bytes(56)
    for draw in range(34):
        events.append(("state", (_TARGET, *_STATE, 1)))
        if draw in _BY_DRAW:
            name, spec = _BY_DRAW[draw]
            events.append(("uniform", _PID, 0x8B5C, b"Transform", transform))
            events.append(("uniform", _PID, 0x8B5E, b"Texture0", sampler))
            events.append(("draw", _PID, 18, _target_arrays(name, spec)))
        else:
            events.append(("draw", _PID, 3, {
                0: (3, 0x1406, 0, bytes(3 * 3 * 4)),
            }))
    return events

def _word(value):
    return struct.pack("<I", value)

def _identifier(name):
    return _word(len(name)) + name

def _encode(events):
    out = bytearray(b"IVG1" + b"a" * 64 + struct.pack("<Q", 1))
    for event in events:
        kind = event[0]
        if kind == "program":
            _, pid, shaders, attrs = event
            out += _word(ord("P")) + _word(pid)
            for stage, raw in shaders:
                out += _word(stage) + _word(len(raw)) + raw
            out += _word(len(attrs))
            for slot, name in attrs:
                out += _word(slot) + _identifier(name)
        elif kind == "texture":
            _, uid, fields, payload = event
            out += _word(ord("T")) + _word(uid) + b"".join(_word(value) for value in fields)
            if fields[-1]:
                out += payload
        elif kind == "state":
            out += _word(ord("S")) + b"".join(_word(value) for value in event[1])
        elif kind == "uniform":
            _, pid, datatype, name, value = event
            out += (_word(ord("U")) + _word(pid) + _word(datatype)
                    + _identifier(name) + value)
        elif kind == "draw":
            _, pid, vertices, arrays = event
            out += _word(ord("D")) + _word(pid) + _word(vertices)
            for slot in sorted(arrays):
                dim, kind_value, norm, data = arrays[slot]
                out += (_word(slot) + _word(dim) + _word(kind_value)
                        + _word(norm) + data)
            out += _word(0xFFFFFFFF)
        else:
            raise ValueError(kind)
    return bytes(out)

def _draw_event_index(events, number):
    seen = -1
    for index, event in enumerate(events):
        if event[0] == "draw":
            seen += 1
            if seen == number:
                return index
    raise AssertionError(number)

def _preceding_state_index(events, draw_index):
    for index in range(draw_index - 1, -1, -1):
        if events[index][0] == "state":
            return index
    raise AssertionError("no state")

def _preceding_uniform_index(events, draw_index, name):
    state_index = _preceding_state_index(events, draw_index)
    for index in range(state_index + 1, draw_index):
        event = events[index]
        if event[0] == "uniform" and event[3] == name:
            return index
    raise AssertionError(name)

def _mixed_spec(name, draw, max_charge, full_top, overlay):
    base = _SPECS[name]
    return {
        "draw": draw, "bar": base["bar"], "full_top": full_top,
        "overlay": overlay, "max_charge": max_charge, "crop": base["crop"],
    }

_MIXED_41_32 = {
    "primary": _mixed_spec("primary", 35, 2, 26, (32, 32, 48, 64)),
    "pocket_slot_0": _mixed_spec(
        "pocket_slot_0", 38, 3, 3, (16, 32, 32, 64)),
}
_MIXED_39_29_A = {
    "primary": _mixed_spec("primary", 33, 2, 26, (32, 32, 48, 64)),
    "secondary": _mixed_spec("secondary", 31, 6, 26, (48, 0, 64, 32)),
    "pocket_slot_0": _mixed_spec(
        "pocket_slot_0", 36, 4, 3, (0, 32, 16, 64)),
}
_MIXED_40_29 = {
    "primary": _mixed_spec("primary", 33, 4, 26, (0, 32, 16, 64)),
    "secondary": _mixed_spec("secondary", 31, 4, 26, (0, 32, 16, 64)),
    "pocket_slot_0": _mixed_spec(
        "pocket_slot_0", 37, 1, 3, (48, 32, 64, 64)),
}
_MIXED_42_32 = {
    "primary": _mixed_spec("primary", 36, 3, 26, (16, 32, 32, 64)),
    "secondary": _mixed_spec("secondary", 34, 4, 26, (0, 32, 16, 64)),
}
_MIXED_BOXES = {
    "primary": ((110, 32, 124, 88), (110, 70, 124, 88), (110, 42, 118, 68)),
    "secondary": ((25, 28, 32, 56), (25, 44, 32, 55), (25, 39, 29, 41)),
    "pocket_slot_0": ((814, 418, 826, 472), (812, 416, 820, 462),
                      (812, 426, 820, 452)),
}

def _outline_coords():
    coords = []
    for row in range(1, 28):
        if row in (1, 27):
            columns = range(5, 9)
        elif row in (2, 26):
            columns = range(4, 10)
        elif row in (3, 25):
            columns = (4, 5, 8, 9)
        else:
            columns = (4, 9)
        coords.extend((row, column) for column in columns)
    return coords

def _mixed_payload():
    pixels = np.zeros((64, 128, 4), dtype=np.uint8)
    outline = (8, 0, 0, 255)
    for row, column in _outline_coords():
        pixels[row, column] = outline
        pixels[32 + row, 48 + column] = outline
        if row >= 3:
            pixels[row, 16 + column] = outline
    return pixels.tobytes()

_MIXED_PAYLOAD = _mixed_payload()

def _mixed_draws(specs, count, payload=_MIXED_PAYLOAD):
    sha = digest(payload)
    draws = [{} for _ in range(count)]
    for spec in specs.values():
        draw = spec["draw"]
        draws[draw] = {
            "id": f"draw-{draw}",
            "program": _PID,
            "target": _TARGET,
            "triangles": 6,
            "samplers": {"0": {
                "texture": _TEXTURE, "width": _UPLOAD[0], "height": _UPLOAD[1],
                "rgba_sha256": sha,
            }},
        }
    return draws

def _mixed_events(specs, count, payload=_MIXED_PAYLOAD):
    events = [
        ("program", _PID, ((0x8B31, _VS), (0x8B30, _FS)), list(_ATTRIBUTES)),
        ("texture", _TEXTURE,
         (128, 64, 6408, 9728, 9728, 33071, 33071, 1), payload),
    ]
    transform = struct.pack("<16f", *bars.FLOOR_ROOM_TRANSFORM)
    sampler = struct.pack("<II", 0, _TEXTURE) + bytes(56)
    by_draw = {spec["draw"]: (name, spec) for name, spec in specs.items()}
    for draw in range(count):
        events.append(("state", (_TARGET, *_STATE, 1)))
        if draw in by_draw:
            name, spec = by_draw[draw]
            events.append(("uniform", _PID, 0x8B5C, b"Transform", transform))
            events.append(("uniform", _PID, 0x8B5E, b"Texture0", sampler))
            events.append(("draw", _PID, 18, _target_arrays(name, spec)))
        else:
            events.append(("draw", _PID, 3, {
                0: (3, 0x1406, 0, bytes(3 * 3 * 4)),
            }))
    return events

def _mixed_masks(specs):
    masks = {}
    for name, spec in specs.items():
        draw = spec["draw"]
        empty_box, full_box, overlay_box = _MIXED_BOXES[name]
        masks[primitive_id(draw, 0, 2)] = _mask(empty_box)
        masks[primitive_id(draw, 2, 2)] = (
            _mask(full_box) if spec["full_top"] == 3
            else np.zeros((_HEIGHT, _WIDTH), dtype=bool))
        masks[primitive_id(draw, 4, 2)] = (
            np.zeros((_HEIGHT, _WIDTH), dtype=bool)
            if spec["max_charge"] == 1 else _mask(overlay_box))
    return masks

def _expected_mixed(specs):
    return {
        name: {
            "charge": 0 if spec["full_top"] == 26 else spec["max_charge"],
            "max_charge": spec["max_charge"],
            "overcharge": 0,
        }
        for name, spec in specs.items()
    }

def _mixed_fixture(specs, count, payload=_MIXED_PAYLOAD):
    return (
        _encode(_mixed_events(specs, count, payload)),
        _mixed_draws(specs, count, payload),
    )

class _BarTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(bars, "_UPLOAD_SHA256", digest(_PAYLOAD)))
        self.enterContext(patch.object(
            bars, "SPRITE_SHADER", (digest(_VS), digest(_FS))))

    def _fixture(self):
        return _encode(_events()), _draws()

    def _assert_reject(self, trace, draws, replay=None, pattern="", uid=_UID):
        replay = _Replay() if replay is None else replay
        with self.assertRaisesRegex(ReplayError, pattern) as caught:
            bars.inspect_bars(trace, draws, replay, uid)
        self.assertEqual(caught.exception.rule_id, _RULE)
        return caught.exception

    def test_valid_fixed_composition_returns_measured_charge_fields(self):
        trace, draws = self._fixture()
        replay = _Replay()
        result = bars.inspect_bars(trace, draws, replay, _UID)
        self.assertEqual(result, {
            "primary": {"charge": 0, "max_charge": 4, "overcharge": 0},
            "secondary": {"charge": 0, "max_charge": 2, "overcharge": 0},
            "pocket_slot_0": {"charge": 4, "max_charge": 4, "overcharge": 0},
        })
        self.assertEqual(replay.calls, [
            (primitive_id(31, 0, 2),), (primitive_id(31, 2, 2),),
            (primitive_id(31, 4, 2),), (primitive_id(29, 0, 2),),
            (primitive_id(29, 2, 2),), (primitive_id(29, 4, 2),),
            (primitive_id(33, 0, 2),), (primitive_id(33, 2, 2),),
            (primitive_id(33, 4, 2),),
        ])

    def test_zero_contribution_is_never_used_as_the_charge_value(self):
        trace, draws = self._fixture()
        masks = _valid_masks()
        masks[primitive_id(31, 2, 2)][40, 110] = True
        self._assert_reject(trace, draws, _Replay(masks),
                            "unexpected contribution from zero charge fill")
        masks = _valid_masks()
        masks[primitive_id(33, 2, 2)][:] = False
        self._assert_reject(trace, draws, _Replay(masks),
                            "zero contribution cannot prove a non-zero charge")

    def test_missing_extra_displaced_or_reordered_quads_reject(self):
        trace, _ = self._fixture()
        for triangles in (4, 8):
            draws = _draws()
            draws[31]["triangles"] = triangles
            self._assert_reject(trace, draws, pattern="incomplete or extra")

        events = _events()
        draw_index = _draw_event_index(events, 29)
        events[draw_index] = ("draw", _PID, 18, _bar_arrays(
            [_SPECS["secondary"]["bar"], _full_rect(_SPECS["secondary"]),
             _SPECS["secondary"]["bar"]],
            [(32, 32, 48, 64), (16, 26, 32, 32), (0, 0, 16, 32)],
        ))
        self._assert_reject(_encode(events), _draws(), pattern="unexpected BarEmpty")

        for name, spec in list(_SPECS.items())[:2]:
            for mutation, message in (
                ("full_rect", "displaced BarFull projection"),
                ("full_uv", "unexpected BarFull UV"),
                ("overlay", "unexpected BarOverlay quad"),
            ):
                events = _events()
                index = _draw_event_index(events, spec["draw"])
                rects = [spec["bar"], _full_rect(spec), spec["bar"]]
                uvs = [(0, 0, 16, 32), (16, spec["full_top"], 32, 32),
                       spec["overlay"]]
                if mutation == "full_rect":
                    rects[1] = (rects[1][0], rects[1][1] + 2,
                                rects[1][2], rects[1][3])
                elif mutation == "full_uv":
                    uvs[1] = (16, 3 if spec["full_top"] == 26 else 26, 32, 32)
                elif mutation == "overlay":
                    uvs[2] = ((32, 32, 48, 64)
                              if spec["overlay"] != (32, 32, 48, 64)
                              else (0, 32, 16, 64))
                else:
                    rects[0] = (rects[0][0], rects[0][1] + 1,
                                rects[0][2], rects[0][3])
                events[index] = ("draw", _PID, 18, _bar_arrays(rects, uvs))
                with self.subTest(target=name, mutation=mutation):
                    self._assert_reject(_encode(events), _draws(), pattern=message)

    def test_upload_shader_projection_state_and_sampler_conflicts_reject(self):
        events = _events()
        texture_index = next(i for i, event in enumerate(events)
                             if event[0] == "texture")
        _, uid, fields, payload = events[texture_index]
        events[texture_index] = ("texture", uid, fields, bytes([payload[0] ^ 1]) + payload[1:])
        self._assert_reject(_encode(events), _draws(),
                            pattern="unverified charge-bar texture upload")

        draws = _draws()
        draws[31]["samplers"]["0"]["width"] = 64
        trace, _ = self._fixture()
        self._assert_reject(trace, draws, pattern="sampler differs from upload")

        with patch.object(bars, "SPRITE_SHADER", (digest(b"other"), digest(_FS))):
            trace, draws = self._fixture()
            self._assert_reject(trace, draws, pattern="unverified charge-bar shader")

        events = _events()
        draw_index = _draw_event_index(events, 31)
        uniform_index = _preceding_uniform_index(events, draw_index, b"Transform")
        _, pid, datatype, name, _value = events[uniform_index]
        events[uniform_index] = ("uniform", pid, datatype, name, bytes(64))
        self._assert_reject(_encode(events), _draws(),
                            pattern="unverified charge-bar projection")

        events = _events()
        draw_index = _draw_event_index(events, 31)
        state_index = _preceding_state_index(events, draw_index)
        state = list(events[state_index][1])
        state[0] = 2222
        events[state_index] = ("state", tuple(state))
        draws = _draws()
        draws[31]["target"] = 2222
        self._assert_reject(_encode(events), draws, pattern="conflicting render")

    def test_authoritative_crop_mask_and_replay_failures_reject(self):
        trace, draws = self._fixture()
        masks = _valid_masks()
        masks[primitive_id(31, 0, 2)][50, 130] = True
        self._assert_reject(trace, draws, _Replay(masks),
                            "BarEmpty does not reach authoritative crop")
        masks = _valid_masks()
        masks[primitive_id(31, 0, 2)][10, 10] = True
        self._assert_reject(trace, draws, _Replay(masks),
                            "displaced BarEmpty contribution")
        masks = _valid_masks()
        masks[primitive_id(29, 0, 2)][:] = False
        self._assert_reject(trace, draws, _Replay(masks),
                            "missing BarEmpty contribution")
        masks = _valid_masks()
        masks[primitive_id(33, 2, 2)][420, 830] = True
        self._assert_reject(trace, draws, _Replay(masks),
                            "BarFull does not reach authoritative crop")
        masks = _valid_masks()
        masks[primitive_id(33, 2, 2)][10, 10] = True
        self._assert_reject(trace, draws, _Replay(masks),
                            "displaced BarFull contribution")

        for mask in (np.zeros((_HEIGHT, _WIDTH), dtype=np.uint8), []):
            masks = _valid_masks()
            masks[primitive_id(31, 0, 2)] = mask
            self._assert_reject(trace, draws, _Replay(masks),
                                "invalid charge-bar ablation mask")

        self._assert_reject(
            trace, draws,
            _Replay(raw=lambda key, mask: mask),
            "invalid charge-bar ablation",
        )
        for code in ("AL-RPL-01", "AL-RPL-02", "AL-FRM-01", "AL-REP-01", "AL-SYS-02"):
            lost = ReplayError(code, "lost restore")
            with self.subTest(code=code), self.assertRaises(ReplayError) as caught:
                bars.inspect_bars(trace, draws, _Replay(error=lost), _UID)
            self.assertIs(caught.exception, lost)
        self._assert_reject(
            trace, draws,
            _Replay(error=KeyError("missing primitive")),
            "invalid charge-bar ablation",
        )

    def test_invalid_inputs_and_authoritative_crop_errors_reject(self):
        trace, draws = self._fixture()
        replay = _Replay()
        with self.assertRaisesRegex(ReplayError, "invalid trace bytes"):
            bars.inspect_bars(bytearray(trace), draws, replay, _UID)
        with self.assertRaisesRegex(ReplayError, "invalid draw inventory"):
            bars.inspect_bars(trace, {}, replay, _UID)
        self._assert_reject(trace, draws[:33], replay, "incomplete draw inventory")
        self._assert_reject(b"not-a-trace", draws, replay, "invalid charge-bar trace")
        with patch.object(bars, "hud_crop_index", side_effect=ValueError("bad crop")):
            self._assert_reject(trace, draws, replay, "invalid authoritative HUD crop")
        with patch.object(bars, "hud_crop_index",
                          return_value={"roi_px": [0.0, 0, 10, 10]}):
            self._assert_reject(trace, draws, replay, "invalid authoritative HUD crop")
        self._assert_reject(trace, draws, replay, "invalid authoritative HUD crop",
                            uid=None)

class _MixedBarTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(
            bars, "_UPLOAD_SHA256", digest(_MIXED_PAYLOAD)))
        self.enterContext(patch.object(
            bars, "SPRITE_SHADER", (digest(_VS), digest(_FS))))

    def _assert_mixed_reject(self, trace, draws, heart, *, replay=None,
                             specs=None, pattern="", uid=_UID, rule=_RULE):
        if replay is None:
            replay = _Replay(_mixed_masks(_MIXED_41_32 if specs is None else specs))
        with self.assertRaisesRegex(ReplayError, pattern) as caught:
            bars.inspect_mixed_bars(trace, draws, replay, uid, heart)
        self.assertEqual(caught.exception.rule_id, rule)
        return caught.exception

    def test_mixed_layouts_return_only_present_measured_bars(self):
        cases = (
            ((41, 32), _MIXED_41_32, 41),
            ((39, 29), _MIXED_39_29_A, 39),
            ((40, 29), _MIXED_40_29, 40),
            ((42, 32), _MIXED_42_32, 42),
        )
        for (count, heart), specs, expected_count in cases:
            trace, draws = _mixed_fixture(specs, count)
            self.assertEqual(len(draws), expected_count)
            replay = _Replay(_mixed_masks(specs))
            with self.subTest(count=count, heart=heart, slots=tuple(specs)):
                result = bars.inspect_mixed_bars(
                    trace, draws, replay, _UID, heart)
                self.assertEqual(result, _expected_mixed(specs))
                self.assertEqual(set(result), set(specs))
                self.assertEqual(replay.calls, [
                    (primitive_id(spec["draw"], first, 2),)
                    for spec in specs.values() for first in (0, 2, 4)
                ])
        self.assertNotIn("secondary", _expected_mixed(_MIXED_41_32))
        self.assertNotIn("pocket_slot_0", _expected_mixed(_MIXED_42_32))
        self.assertEqual(_MIXED_40_29["pocket_slot_0"]["max_charge"], 1)
        self.assertEqual(
            _expected_mixed(_MIXED_40_29)["pocket_slot_0"]["charge"], 1)

    def test_mixed_rejects_key_heart_and_inventory_mismatches(self):
        trace, draws = _mixed_fixture(_MIXED_41_32, 41)
        self._assert_mixed_reject(
            trace, draws, 31, specs=_MIXED_41_32,
            pattern="unverified mixed charge-bar layout")
        self._assert_mixed_reject(
            trace, [*draws, {}], 31, specs=_MIXED_41_32,
            pattern="unverified mixed charge-bar layout")
        for heart in (True, 32.0, "32"):
            with self.subTest(heart=heart):
                self._assert_mixed_reject(
                    trace, draws, heart, specs=_MIXED_41_32,
                    pattern="invalid heart draw")
        self._assert_mixed_reject(
            trace, tuple(draws), 32, specs=_MIXED_41_32,
            pattern="invalid draw inventory")
        self._assert_mixed_reject(
            bytearray(trace), draws, 32, specs=_MIXED_41_32,
            pattern="invalid trace bytes")

        events = _mixed_events(_MIXED_41_32, 41)
        draw_index = _draw_event_index(events, 38)
        state_index = _preceding_state_index(events, draw_index)
        del events[state_index:]
        self._assert_mixed_reject(
            _encode(events), draws, 32,
            replay=_Replay(_mixed_masks(_MIXED_41_32)),
            pattern="missing charge-bar")

        events = _mixed_events(_MIXED_41_32, 41)
        transform = struct.pack("<16f", *bars.FLOOR_ROOM_TRANSFORM)
        sampler = struct.pack("<II", 0, _TEXTURE) + bytes(56)
        events.extend([
            ("state", (_TARGET, *_STATE, 1)),
            ("uniform", _PID, 0x8B5C, b"Transform", transform),
            ("uniform", _PID, 0x8B5E, b"Texture0", sampler),
            ("draw", _PID, 3, {0: (3, 0x1406, 0, bytes(36))}),
        ])
        self._assert_mixed_reject(
            _encode(events), draws, 32, specs=_MIXED_41_32,
            pattern="unexpected extra charge-bar draw")

    def test_mixed_rejects_unpaired_or_disallowed_overlays_and_fills(self):
        cross = {
            "primary": _mixed_spec("primary", 33, 4, 26, (0, 32, 16, 64)),
            "secondary": _mixed_spec("secondary", 31, 6, 26, (48, 0, 64, 32)),
            "pocket_slot_0": _mixed_spec(
                "pocket_slot_0", 36, 4, 3, (0, 32, 16, 64)),
        }
        trace, draws = _mixed_fixture(cross, 39)
        self._assert_mixed_reject(
            trace, draws, 29, replay=_Replay(_mixed_masks(cross)),
            pattern="unverified maximum-charge pairing")

        wrong = {name: dict(spec) for name, spec in _MIXED_41_32.items()}
        wrong["primary"] = _mixed_spec("primary", 35, 4, 26, (0, 32, 16, 64))
        trace, draws = _mixed_fixture(wrong, 41)
        self._assert_mixed_reject(
            trace, draws, 32, replay=_Replay(_mixed_masks(wrong)),
            pattern="unexpected BarOverlay quad")

        wrong = {name: dict(spec) for name, spec in _MIXED_41_32.items()}
        wrong["primary"] = _mixed_spec("primary", 35, 2, 3, (32, 32, 48, 64))
        trace, draws = _mixed_fixture(wrong, 41)
        self._assert_mixed_reject(
            trace, draws, 32, replay=_Replay(_mixed_masks(wrong)),
            pattern="unexpected BarFull UV")

    def test_mixed_maximum_charge_one_overlay_requires_empty_mask_and_visible_bar(self):
        trace, draws = _mixed_fixture(_MIXED_40_29, 40)
        masks = _mixed_masks(_MIXED_40_29)
        masks[primitive_id(37, 4, 2)] = _mask((812, 426, 820, 452))
        self._assert_mixed_reject(
            trace, draws, 29, replay=_Replay(masks),
            pattern="maximum-charge-one overlay")

        masks = _mixed_masks(_MIXED_40_29)
        masks[primitive_id(37, 0, 2)] = np.zeros((_HEIGHT, _WIDTH), dtype=bool)
        self._assert_mixed_reject(
            trace, draws, 29, replay=_Replay(masks),
            pattern="missing BarEmpty contribution")

        masks = _mixed_masks(_MIXED_40_29)
        masks[primitive_id(37, 2, 2)] = np.zeros((_HEIGHT, _WIDTH), dtype=bool)
        self._assert_mixed_reject(
            trace, draws, 29, replay=_Replay(masks),
            pattern="zero contribution cannot prove a non-zero charge")

        trace, draws = _mixed_fixture(_MIXED_41_32, 41)
        masks = _mixed_masks(_MIXED_41_32)
        masks[primitive_id(35, 4, 2)] = np.zeros((_HEIGHT, _WIDTH), dtype=bool)
        self._assert_mixed_reject(
            trace, draws, 32, replay=_Replay(masks),
            pattern="missing BarOverlay contribution")

    def test_mixed_crop_binding_and_restore_error_propagation(self):
        trace, draws = _mixed_fixture(_MIXED_42_32, 42)
        real = bars.hud_crop_index

        def crop(uid, region, slot):
            if region == "pocket":
                raise ValueError("pocket crop must not be requested")
            return real(uid, region, slot)

        with patch.object(bars, "hud_crop_index", side_effect=crop):
            result = bars.inspect_mixed_bars(
                trace, draws, _Replay(_mixed_masks(_MIXED_42_32)), _UID, 32)
        self.assertEqual(result, _expected_mixed(_MIXED_42_32))

        trace, draws = _mixed_fixture(_MIXED_41_32, 41)
        masks = _mixed_masks(_MIXED_41_32)
        masks[primitive_id(35, 0, 2)] = _mask((125, 30, 131, 40))
        self._assert_mixed_reject(
            trace, draws, 32, replay=_Replay(masks),
            pattern="BarEmpty does not reach authoritative crop")
        with patch.object(bars, "hud_crop_index",
                          return_value={"roi_px": [1, 2, 3]}):
            self._assert_mixed_reject(
                trace, draws, 32, specs=_MIXED_41_32,
                pattern="invalid authoritative HUD crop")
        lost = ReplayError("AL-RPL-01", "lost restore")
        caught = self._assert_mixed_reject(
            trace, draws, 32, replay=_Replay(error=lost), pattern="lost restore",
            rule="AL-RPL-01")
        self.assertIs(caught, lost)
