"""Offline synthetic IVG1 regression tests for the controlled screen rule."""

from __future__ import annotations

import struct
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from isaacvision.controlled.io import digest
from isaacvision.controlled.visual import screen
from isaacvision.dataset.replay import LeafConclusion, ReplayError, TaskLabels

_BIND = "a" * 64
_SEQ = 7
_RGB = bytes(854 * 480 * 3)
_POINTER = "/screen/playable"
_RULE = "AL-SCR-01"

_PLAYER = "gfx/characters/costumes/character_001_isaac.png"
_RESOURCE = "gfx/ui/hudpickups.png"
_FONT = "font/pftempestasevencondensed_0.png"
_HEALTH = "gfx/ui/ui_hearts.png"
_HUD_SEQ = (
    "gfx/ui/minimap1.png", "minimap_surface_candidate",
    _RESOURCE, _FONT, _RESOURCE, _FONT, _RESOURCE, _FONT, _RESOURCE, _HEALTH,
)
_GRADE, _SHADOW, _PLAYER_DRAW = 11, 8, 9
_SHADOWS, _LIGHTS, _WORLD, _HUD_TARGET = 11, 12, 13, 14
_WHITE = (1.0,) * 4

_BASELINE_NAMES = (
    "gfx/shadow.png",
    "solid",
    "gfx/overlays/basement/1x1_overlay_4.png",
    "gfx/backdrop/light_gradient.png",
    "floor_surface",
    "wall_surface_candidate",
    "gfx/grid/door_01_normaldoor.png",
    "gfx/backdrop/shading.png",
    "render_target",
    _PLAYER,
    "render_target",
    "render_target",
    *_HUD_SEQ,
    "render_target",
)

_HUD_BOXES = {
    0: [(694, 32, 822, 160)],
    1: [(698, 36, 796, 122)],
    2: [(40, 88, 72, 120)],
    4: [(40, 112, 72, 144)],
    6: [(40, 136, 72, 168)],
    8: [(48, 168, 80, 200)],
}
_PLAYER_BOXES = [(100, 100, 164, 164), (100, 80, 164, 144)]
_PLAYER_UV = [(0, 32, 32, 64), (0, 0, 32, 32)]

_SHADERS = {
    "solid": (b"solid-vs", b"solid-fs"),
    "sprite": (b"sprite-vs", b"sprite-fs"),
    "surface": (b"surface-vs", b"surface-fs"),
    "grade": (b"grade-vs", b"grade-fs"),
    "gamma": (b"gamma-vs", b"gamma-fs"),
}
_PROGRAMS = {"solid": 1, "sprite": 2, "surface": 3, "grade": 4, "gamma": 5}
_ATTRS = (
    (0, b"Position"), (1, b"Color"), (2, b"TexCoord"),
    (3, b"ColorizeIn"), (4, b"ColorOffsetIn"), (5, b"PixelationAmount"),
    (6, b"ClipPlane"), (7, b"Amount"), (8, b"Brightness"),
    (9, b"Contrast"), (10, b"Exposure"), (11, b"Gamma"),
)
_SLOTS = {name: slot for slot, name in _ATTRS}


def _words(*values):
    return struct.pack(f"<{len(values)}I", *values)


def _symbol(name):
    return _words(len(name)) + name


def _floats(values):
    return struct.pack(f"<{len(values)}f", *values)


def _constant(values, vertices):
    return (len(values), 0x1406, 0, _floats(tuple(values) * vertices))


def _rectangles_array(rects, dimensions, scale):
    values = []
    for left, top, right, bottom in rects:
        points = (
            (left / scale[0], top / scale[1]),
            (left / scale[0], bottom / scale[1]),
            (right / scale[0], top / scale[1]),
            (right / scale[0], top / scale[1]),
            (left / scale[0], bottom / scale[1]),
            (right / scale[0], bottom / scale[1]),
        )
        for x, y in points:
            values.extend((x, y, -1.0) if dimensions == 3 else (x, y))
    return (dimensions, 0x1406, 0, _floats(values))


def _counter_boxes(slot):
    top = 92 + (slot - 3) * 12
    return [(66, top, 80, top + 30), (90, top, 118, top + 30)]


def _program_records():
    out = bytearray()
    for name, program in _PROGRAMS.items():
        vertex, fragment = _SHADERS[name]
        out.extend(_words(ord("P"), program, 0x8B31) + _symbol(vertex))
        out.extend(_words(0x8B30, len(fragment)) + fragment)
        out.extend(_words(len(_ATTRS)))
        for slot, attr in _ATTRS:
            out.extend(_words(slot) + _symbol(attr))
    return bytes(out)


def _state_record(number):
    target = _target(number)
    size = (427, 240) if target in (_SHADOWS, _LIGHTS) else (854, 480)
    blend = (1, 771, 1, 771)
    if number in (1, 4, _GRADE, _GRADE + 11):
        blend = (1, 0, 1, 0)
    elif number == 2:
        blend = (1, 1, 1, 1)
    elif number == _GRADE - 1:
        blend = (774, 771, 772, 771)
    values = (target, int(bool(target)), 0, 0, *size, *blend,
              1028 if target else 1029, 516, 516, 1, 1, 1, 1, 1)
    return _words(ord("S"), *values)


def _transform_record(program, transform):
    return (_words(ord("U"), program, 0x8B5C) + _symbol(b"Transform")
            + struct.pack("<16f", *transform))


def _draw_record(program, vertices, arrays):
    out = bytearray(_words(ord("D"), program, vertices))
    for slot in sorted(arrays):
        dimensions, kind, normalized, data = arrays[slot]
        out.extend(_words(slot, dimensions, kind, normalized))
        out.extend(data)
    out.extend(_words(0xFFFFFFFF))
    return bytes(out)


def _shader_key(number):
    if number == 1:
        return "solid"
    if number in (2, _SHADOW - 1):
        return "surface"
    if number == _GRADE:
        return "grade"
    if number == _GRADE + 11:
        return "gamma"
    slot = number - _GRADE - 1
    if slot in (1, 3, 5, 7):
        return "surface"
    return "sprite"


def _target(number):
    if number == 0:
        return _SHADOWS
    if number < 4:
        return _LIGHTS
    if number < _GRADE:
        return _WORLD
    if number <= _GRADE + 10:
        return _HUD_TARGET
    return 0


def _build_baseline(*, transform=None, hud_overrides=None, counter_overrides=None,
                    player_boxes=None, player_uv=None, mutate_arrays=None):
    if transform is None:
        transform = screen.FLOOR_ROOM_TRANSFORM
    hud_overrides = hud_overrides or {}
    counter_overrides = counter_overrides or {}

    def rects_for(number):
        if number == _PLAYER_DRAW:
            return list(_PLAYER_BOXES if player_boxes is None else player_boxes)
        slot = number - _GRADE - 1
        if slot in _HUD_BOXES:
            return list(hud_overrides.get(slot, _HUD_BOXES[slot]))
        if slot in (3, 5, 7):
            return list(counter_overrides.get(slot, _counter_boxes(slot)))
        if slot == 9:
            return [(136, 48, 152, 64)]
        return None

    trace = bytearray(b"IVG1" + _BIND.encode("ascii") + struct.pack("<Q", _SEQ))
    trace.extend(_program_records())
    draws = []
    for number in range(_GRADE + 12):
        shader_key = _shader_key(number)
        program = _PROGRAMS[shader_key]
        target = _target(number)
        rects = rects_for(number) if number >= _GRADE else None
        if number == _PLAYER_DRAW:
            rects = list(_PLAYER_BOXES if player_boxes is None else player_boxes)
        triangles = (len(rects) * 2 if rects is not None
                     and (number == _PLAYER_DRAW or number >= _GRADE) else 2)
        vertices = triangles * 3
        arrays = {}
        if number < _GRADE and number != _PLAYER_DRAW:
            arrays[_SLOTS[b"Color"]] = _constant(_WHITE, vertices)
            arrays[_SLOTS[b"Position"]] = _rectangles_array([(10, 20, 30, 50)], 3, (2, 2))
            if shader_key == "sprite":
                arrays[_SLOTS[b"ColorizeIn"]] = _constant((0.,) * 4, vertices)
                arrays[_SLOTS[b"ColorOffsetIn"]] = _constant((0.,) * 3, vertices)
                arrays[_SLOTS[b"ClipPlane"]] = _constant((0.,) * 3, vertices)
                arrays[_SLOTS[b"PixelationAmount"]] = _constant((0.,), vertices)
        elif number == _PLAYER_DRAW:
            arrays[_SLOTS[b"Color"]] = _constant(_WHITE, vertices)
            arrays[_SLOTS[b"ColorizeIn"]] = _constant((137.125, 1., .625, 0.), vertices)
            arrays[_SLOTS[b"PixelationAmount"]] = _constant((0.0,), vertices)
            arrays[_SLOTS[b"ColorOffsetIn"]] = _constant((0.0, 0.0, 0.0), vertices)
            arrays[_SLOTS[b"ClipPlane"]] = _constant((0.0, 0.0, 0.0), vertices)
            arrays[_SLOTS[b"Position"]] = _rectangles_array(
                _PLAYER_BOXES if player_boxes is None else player_boxes, 3, (2, 2))
            arrays[_SLOTS[b"TexCoord"]] = _rectangles_array(
                _PLAYER_UV if player_uv is None else player_uv, 2, (512, 512))
        elif number == _GRADE:
            arrays[_SLOTS[b"Color"]] = _constant(_WHITE, vertices)
            arrays[_SLOTS[b"Amount"]] = _constant((0.0,), vertices)
            arrays[_SLOTS[b"Brightness"]] = _constant((0.0,), vertices)
            arrays[_SLOTS[b"Contrast"]] = _constant((1.0,), vertices)
        elif number == _GRADE + 11:
            arrays[_SLOTS[b"Color"]] = _constant(_WHITE, vertices)
            arrays[_SLOTS[b"Exposure"]] = _constant((1.0,), vertices)
            arrays[_SLOTS[b"Gamma"]] = _constant((1.0,), vertices)
        else:
            arrays[_SLOTS[b"Color"]] = _constant(_WHITE, vertices)
            if shader_key == "sprite":
                arrays[_SLOTS[b"PixelationAmount"]] = _constant((0.0,), vertices)
                arrays[_SLOTS[b"ColorOffsetIn"]] = _constant((0.0, 0.0, 0.0), vertices)
                arrays[_SLOTS[b"ClipPlane"]] = _constant((0.0, 0.0, 0.0), vertices)
                arrays[_SLOTS[b"ColorizeIn"]] = _constant(
                    (0.0, 0.0, 0.0, 0.0), vertices)
            arrays[_SLOTS[b"Position"]] = _rectangles_array(rects, 3, (2, 2))
        if mutate_arrays is not None:
            mutate_arrays(number, arrays, vertices)
        trace.extend(_state_record(number))
        trace.extend(_transform_record(program, transform if target else screen.FLOOR_SWAP_TRANSFORM))
        trace.extend(_draw_record(program, vertices, arrays))

        sampler_texture = None
        if number == _SHADOW:
            sampler_texture = _SHADOWS
        elif number == _GRADE - 1:
            sampler_texture = _LIGHTS
        elif number == _GRADE:
            sampler_texture = _WORLD
        elif number == _GRADE + 11:
            sampler_texture = _HUD_TARGET
        samplers = ({} if sampler_texture is None else {
            "0": {"texture": sampler_texture, "width": 1024, "height": 512,
                  "rgba_sha256": None},
        })
        draws.append({
            "id": f"draw-{number}", "program": program, "target": target,
            "triangles": triangles, "samplers": samplers,
        })
    return bytes(trace), draws


def _materials_from_names(names):
    non_uploads = {
        "solid", "floor_surface", "wall_surface_candidate", "render_target",
        "minimap_surface_candidate",
    }
    return {"draws": [
        [{"kind": name, "paths": []}] if name in non_uploads
        else [{"kind": "upload", "paths": [name]}]
        for name in names
    ]}


def _evidence(draws):
    preflight = {
        "format": "iv-x11-input/1",
        "window": 123,
        "focus": [123, 123],
        "bind_token": _BIND,
        "present_seq": _SEQ,
        "viewport": [0, 0, 854, 480],
        "rgb_sha256": digest(_RGB),
    }
    observation = {
        "input_preflight": preflight,
        "external_values": {"player_character_id": 0},
        "offline_candidates": {
            "hud": {"character": 0},
            "paused": False,
            "player_dead": False,
            "hud_visible": True,
            "controls_enabled": True,
            "accepts_controls": True,
        },
    }
    row = {
        "frame_uid": "frame-1", "bind_token": _BIND, "present_seq": _SEQ,
        "width": 854, "height": 480,
    }
    environment = {"input_preflight": "iv-x11-input/1"}
    snapshot = {"draws": draws, "resources": []}
    return SimpleNamespace(
        row=row, environment=environment, observation=observation, snapshot=snapshot)


def _baseline():
    trace, draws = _build_baseline()
    return {
        "trace": trace,
        "draws": draws,
        "evidence": _evidence(draws),
        "materials": _materials_from_names(_BASELINE_NAMES),
        "floor": {"status": "matched", "draw": 4},
        "numbers": {name: {"status": "matched"} for name in ("coins", "bombs", "keys")},
        "hearts": {"status": "candidate", "tiles": [{"draw": _GRADE + 10}]},
    }


class _Replay:
    def __init__(self, *, rgb=_RGB, zero=(), errors=None):
        self.model_rgb = rgb
        self.calls = []
        self.zero = set(zero)
        self.errors = dict(errors or {})

    def ablate_primitives(self, key):
        self.calls.append(key)
        if key in self.errors:
            raise self.errors[key]
        mask = (np.zeros(1, dtype=np.uint8) if key in self.zero
                else np.ones(1, dtype=np.uint8))
        return np.zeros(1, dtype=bool), mask


class _ScreenTests(unittest.TestCase):
    def setUp(self):
        for name, attribute in (("solid", "SOLID_SHADER"), ("sprite", "SPRITE_SHADER"),
                                ("surface", "SURFACE_SHADER"), ("grade", "FLOOR_COLORGRADE"),
                                ("gamma", "FLOOR_GAMMA")):
            vertex, fragment = _SHADERS[name]
            self.enterContext(mock.patch.object(
                screen, attribute, (digest(vertex), digest(fragment))))

    def _reject(self, action, detail):
        with self.assertRaises(ReplayError) as caught:
            action()
        error = caught.exception
        self.assertEqual((error.rule_id, error.detail), (_RULE, detail))
        return error

    def _inspect(self, base, replay=None):
        return screen.inspect_screen(
            base["evidence"], replay or _Replay(), base["trace"], base["floor"],
            base["materials"], base["numbers"], base["hearts"])

    def _unresolved(self, base, detail, replay=None):
        self.assertEqual(
            self._inspect(base, replay),
            {"status": "unresolved", "rule": _RULE, "reason": detail},
        )

    def _install_rule_mocks(self, base):
        targets = {
            "upload_index": base["numbers"],  # any deterministic marker object
            "load_digits": {"templates": {}},
            "heart_index": {"atlas": True},
            "replay_stream": base["trace"],
            "inspect_floor": base["floor"],
            "material_report": base["materials"],
            "inspect_digits": base["numbers"],
            "inspect_hearts": base["hearts"],
        }
        mocks = {}
        for name, value in targets.items():
            mocks[name] = self.enterContext(
                mock.patch.object(screen, name, return_value=value))
        return mocks

    def test_baseline_positive_geometry_inputs_and_inspection(self):
        base = _baseline()
        screen.check_input_frame(base["evidence"], _RGB)
        self.assertEqual(screen.check_layout(base["materials"], base["floor"]),
                         (_GRADE, _SHADOW, _PLAYER_DRAW))
        screen.check_geometry(base["trace"], base["draws"], _GRADE, _SHADOW, _PLAYER_DRAW)
        replay = _Replay()
        expected_keys = {
            "d4-t0-n2", "d9-t0-n2", "d9-t2-n2", "d14-t0-n2",
            "d16-t0-n2", "d18-t0-n2", "d21-t0-n2",
        }
        result = self._inspect(base, replay)
        self.assertEqual(result["status"], "candidate")
        self.assertEqual(result["rule"], _RULE)
        self.assertEqual(result["reason"], "focused_plain_hud")
        self.assertEqual(result["pixels"], {key: 1 for key in expected_keys})
        self.assertEqual(set(replay.calls), expected_keys)
        self.assertEqual(len(replay.calls), len(expected_keys))

    def test_input_preflight_focus_binding_and_environment(self):
        for version in (None, "iv-x11-input/2"):
            with self.subTest(environment=version):
                base = _baseline()
                base["evidence"].environment["input_preflight"] = version
                self._reject(lambda base=base: screen.check_input_frame(base["evidence"], _RGB),
                             "unsupported input preflight")
                self._unresolved(base, "unsupported input preflight")

        def remove_preflight(evidence):
            evidence.observation["input_preflight"] = None

        def bad_focus(evidence):
            evidence.observation["input_preflight"]["focus"] = [123, 124]

        def bad_window(evidence):
            evidence.observation["input_preflight"]["window"] = True

        def bad_token(evidence):
            evidence.observation["input_preflight"]["bind_token"] = "b" * 64

        def bad_seq(evidence):
            evidence.observation["input_preflight"]["present_seq"] = _SEQ + 1

        def bad_viewport(evidence):
            evidence.observation["input_preflight"]["viewport"] = [0, 0, 853, 480]

        def bad_rgb(evidence):
            evidence.observation["input_preflight"]["rgb_sha256"] = digest(b"other")

        def extra_key(evidence):
            evidence.observation["input_preflight"]["extra"] = 1

        def missing_key(evidence):
            del evidence.observation["input_preflight"]["focus"]

        for name, mutate in (
            ("missing", remove_preflight), ("focus", bad_focus), ("window", bad_window),
            ("token", bad_token), ("sequence", bad_seq), ("viewport", bad_viewport),
            ("rgb", bad_rgb), ("extra", extra_key), ("missing_focus", missing_key),
        ):
            with self.subTest(defect=name):
                base = _baseline()
                mutate(base["evidence"])
                error = self._reject(lambda base=base: screen.check_input_frame(base["evidence"], _RGB),
                                     "missing or inconsistent X11 preflight")
                self.assertIsInstance(error.__cause__, ValueError)
                self._unresolved(base, "missing or inconsistent X11 preflight")

    def test_external_conflict_and_character_layout(self):
        base = _baseline()
        base["evidence"].observation["external_values"]["screen_playable"] = True
        screen.check_input_frame(base["evidence"], _RGB)
        for value in (False, 0, 1, "true", None):
            with self.subTest(external=value):
                base = _baseline()
                base["evidence"].observation["external_values"]["screen_playable"] = value
                self._unresolved(base, "conflicting or unknown external screen")

        mutations = {
            "external_missing": lambda ev: ev.observation["external_values"].pop(
                "player_character_id"),
            "external_true": lambda ev: ev.observation["external_values"].__setitem__(
                "player_character_id", True),
            "external_one": lambda ev: ev.observation["external_values"].__setitem__(
                "player_character_id", 1),
            "external_text": lambda ev: ev.observation["external_values"].__setitem__(
                "player_character_id", "0"),
            "hud_missing": lambda ev: ev.observation["offline_candidates"].pop("hud"),
            "hud_missing_character": lambda ev: ev.observation["offline_candidates"][
                "hud"].pop("character"),
            "hud_true": lambda ev: ev.observation["offline_candidates"]["hud"].__setitem__(
                "character", True),
            "hud_other": lambda ev: ev.observation["offline_candidates"]["hud"].__setitem__(
                "character", 1),
        }
        for name, mutate in mutations.items():
            with self.subTest(defect=name):
                base = _baseline()
                mutate(base["evidence"])
                self._reject(lambda base=base: screen.check_input_frame(base["evidence"], _RGB),
                             "unverified character layout")
                self._unresolved(base, "unverified character layout")

    def test_observation_vetoes_and_missing_flags(self):
        flags = (("paused", False), ("player_dead", False), ("hud_visible", True),
                 ("controls_enabled", True), ("accepts_controls", True))
        for key, expected in flags:
            base = _baseline()
            original = base["evidence"].observation["offline_candidates"]
            for label, mutate in (
                ("opposite", lambda value: not value),
                ("integer", lambda value: int(value)),
                ("missing", None),
            ):
                with self.subTest(key=key, defect=label):
                    doc = deepcopy(original)
                    if mutate is None:
                        del doc[key]
                    else:
                        doc[key] = mutate(expected)
                    base["evidence"].observation["offline_candidates"] = doc
                    detail = f"input veto or missing observation: {key}"
                    self._reject(
                        lambda base=base: screen.check_input_frame(base["evidence"], _RGB), detail)
                    self._unresolved(base, detail)

    def test_source_rejects_mixed_and_ambiguous_uploads(self):
        for name, entry in (
            ("empty", []),
            ("mixed", [[{"kind": "solid"}], [{"kind": "solid"}]]),
            ("two_paths", [{"kind": "upload", "paths": ["a", "b"]}]),
            ("no_paths", [{"kind": "upload", "paths": []}]),
        ):
            with self.subTest(defect=name):
                detail = "mixed material" if name in ("empty", "mixed") else "ambiguous upload"
                self._reject(lambda entry=entry: screen.screen_source(entry), detail)
        self.assertEqual(screen.screen_source([{"kind": "solid"}]), "solid")
        self.assertEqual(screen.screen_source([{"kind": "upload", "paths": ["a"]}]), "a")

    def test_layout_rejects_floor_hud_and_additional_overlay(self):
        base = _baseline()
        self.assertEqual(screen.check_layout(base["materials"], base["floor"]),
                         (_GRADE, _SHADOW, _PLAYER_DRAW))
        for name, floor in (
            ("status", {"status": "unresolved", "draw": 4}),
            ("draw", {"status": "matched", "draw": 3}),
            ("water", {"status": "matched", "draw": 4, "water_transfer": {
                "source": 1, "target": 2, "draw": 3}}),
        ):
            with self.subTest(floor=name):
                self._reject(lambda floor=floor: screen.check_layout(base["materials"], floor),
                             "unverified floor, HUD sequence or additional overlay")

        names = list(_BASELINE_NAMES)
        names[_GRADE + 4] = _RESOURCE
        self._reject(lambda: screen.check_layout(_materials_from_names(names), base["floor"]),
                     "unverified floor, HUD sequence or additional overlay")
        extra = list(_BASELINE_NAMES) + ["gfx/ui/extra_overlay.png"]
        self._reject(lambda: screen.check_layout(_materials_from_names(extra), base["floor"]),
                     "unverified floor, HUD sequence or additional overlay")
        base["materials"]["draws"].append(
            [{"kind": "upload", "paths": ["gfx/ui/extra_overlay.png"]}])
        self._reject(lambda: screen.check_layout(base["materials"], base["floor"]),
                     "unverified floor, HUD sequence or additional overlay")

    def test_layout_rejects_bad_composition_unknown_material_and_order(self):
        base = _baseline()
        floor = base["floor"]
        for name, mutate in (
            ("shadow_prefix", lambda n: n.__setitem__(0, "gfx/grid/door_01_normaldoor.png")),
            ("overlay_name", lambda n: n.__setitem__(
                2, "gfx/overlays/basement/1x3_overlay_4.png")),
            ("backdrop", lambda n: n.__setitem__(3, "gfx/backdrop/other.png")),
            ("multiple_targets", lambda n: n.__setitem__(
                6, "render_target")),
            ("missing_wall", lambda n: n.__setitem__(
                5, "gfx/grid/door_01_normaldoor.png")),
            ("duplicate_player", lambda n: n.__setitem__(6, _PLAYER)),
        ):
            with self.subTest(defect=name):
                names = list(_BASELINE_NAMES)
                mutate(names)
                self._reject(
                    lambda names=names: screen.check_layout(_materials_from_names(names), floor),
                    "unsupported world composition")

        for name, mutate in (
            ("unknown_upload", lambda n: n.__setitem__(
                6, "gfx/monsters/classic/monster_999_unknown.png")),
            ("malformed_collectible", lambda n: n.__setitem__(
                6, "gfx/items/collectibles/collectibles_01_bad.png")),
        ):
            with self.subTest(material=name):
                names = list(_BASELINE_NAMES)
                mutate(names)
                self._reject(
                    lambda names=names: screen.check_layout(_materials_from_names(names), floor),
                    "unverified world material")
        names = list(_BASELINE_NAMES)
        names[6] = "gfx/items/collectibles/collectibles_001_thesadonion.png"
        self.assertEqual(screen.check_layout(_materials_from_names(names), floor),
                         (_GRADE, _SHADOW, _PLAYER_DRAW))
        materials = _materials_from_names(_BASELINE_NAMES)
        materials["draws"][6] = [{"kind": "mystery", "paths": []}]
        self._reject(lambda: screen.check_layout(materials, floor),
                     "unverified world material")

        for name, mutate in (
            ("shadow_after_player", lambda n: (
                n.__setitem__(_SHADOW, _PLAYER),
                n.__setitem__(_SHADOW + 1, "render_target"))),
            ("wrong_shading", lambda n: n.__setitem__(
                _SHADOW - 1, "gfx/grid/door_01_normaldoor.png")),
        ):
            with self.subTest(order=name):
                names = list(_BASELINE_NAMES)
                mutate(names)
                self._reject(
                    lambda names=names: screen.check_layout(_materials_from_names(names), floor),
                    "unsupported world layer order")

    def test_geometry_rejects_tampered_layers_projection_attributes_and_pose(self):
        base = _baseline()
        draws = deepcopy(base["draws"])
        draws[4]["target"] = draws[0]["target"]
        self._reject(lambda: screen.check_geometry(
            base["trace"], draws, _GRADE, _SHADOW, _PLAYER_DRAW),
            "overlapping render targets")

        draws = deepcopy(base["draws"])
        draws[_SHADOW]["samplers"]["0"]["texture"] = 999
        self._reject(lambda: screen.check_geometry(
            base["trace"], draws, _GRADE, _SHADOW, _PLAYER_DRAW),
            "unexpected screen transfer")

        draws = deepcopy(base["draws"])
        draws[_GRADE + 1]["target"] = _WORLD
        self._reject(lambda: screen.check_geometry(
            base["trace"], draws, _GRADE, _SHADOW, _PLAYER_DRAW),
            "unverified screen shader or destination")

        trace, draws = _build_baseline(transform=(0.0,) * 16)
        self._reject(lambda: screen.check_geometry(
            trace, draws, _GRADE, _SHADOW, _PLAYER_DRAW),
            "unverified screen projection")

        def wrong_color(number, arrays, vertices):
            if number == _GRADE + 1:
                arrays[_SLOTS[b"Color"]] = _constant((0.0, 0.0, 0.0, 0.0), vertices)

        trace, draws = _build_baseline(mutate_arrays=wrong_color)
        self._reject(lambda: screen.check_geometry(
            trace, draws, _GRADE, _SHADOW, _PLAYER_DRAW),
            "nonstandard screen attribute: Color")

        trace, draws = _build_baseline(
            hud_overrides={0: [(694, 33, 822, 160)]})
        self._reject(lambda: screen.check_geometry(
            trace, draws, _GRADE, _SHADOW, _PLAYER_DRAW),
            "displaced HUD layer")

        trace, draws = _build_baseline(
            counter_overrides={3: [(60, 92, 80, 122), (90, 92, 118, 122)]})
        self._reject(lambda: screen.check_geometry(
            trace, draws, _GRADE, _SHADOW, _PLAYER_DRAW),
            "unexpected counter geometry")

        trace, draws = _build_baseline(
            player_uv=[(0, 32, 32, 64), (0, 0, 32, 31)])
        self._reject(lambda: screen.check_geometry(
            trace, draws, _GRADE, _SHADOW, _PLAYER_DRAW),
            "unsupported player layers")

        trace, draws = _build_baseline(
            player_boxes=[(100, 100, 160, 164), (100, 80, 160, 144)])
        self._reject(lambda: screen.check_geometry(
            trace, draws, _GRADE, _SHADOW, _PLAYER_DRAW),
            "unsupported player pose")

    def test_plain_screen_rechecks_world_color_depth_transform_and_dithering(self):
        for number in (4, 5, _PLAYER_DRAW):
            def change(n, arrays, count, number=number):
                if n == number:
                    arrays[_SLOTS[b"ColorizeIn"]] = _constant((1., .9, .8, .5), count)

            with self.subTest(tinted=number):
                trace, _ = _build_baseline(mutate_arrays=change)
                self.assertEqual(self._inspect(_baseline() | {"trace": trace})["status"], "unresolved")

        def clipped(n, arrays, count):
            if n == 5:
                arrays[_SLOTS[b"Position"]] = _constant((0., 0., 1e38), count)

        trace, _ = _build_baseline(mutate_arrays=clipped)
        self.assertEqual(self._inspect(_baseline() | {"trace": trace})["status"], "unresolved")
        for number in (0, 5, _PLAYER_DRAW, _GRADE, _GRADE + 2, _GRADE + 11):
            state = _state_record(number)
            original = _baseline()
            program = _PROGRAMS[_shader_key(number)]
            offset = -1
            for _ in range(1 + sum(_state_record(i) == state for i in range(number))):
                offset = original["trace"].index(state, offset + 1)
            for shift, replacement in (
                    (len(state)-4, _words(0)),
                    (8 * 4, _words(770)),
                    (len(state), _transform_record(program, (0.,) * 16))):
                changed = bytearray(original["trace"])
                changed[offset+shift:offset+shift+len(replacement)] = replacement
                with self.subTest(number=number, shift=shift):
                    self._unresolved(original | {"trace": bytes(changed)}, "unverified screen projection")

    def test_required_layers_must_pairs_and_contribute(self):
        for key in ("d4-t0-n2", "d9-t0-n2", "d9-t2-n2", "d14-t0-n2",
                    "d16-t0-n2", "d18-t0-n2", "d21-t0-n2"):
            with self.subTest(layer=key):
                base = _baseline()
                replay = _Replay(zero={key})
                self._reject(lambda base=base, replay=replay: screen._prove(
                    base["evidence"], replay, base["trace"], base["floor"],
                    base["materials"], base["numbers"], base["hearts"]),
                    "required world or HUD layer did not reach the screen")
                self.assertIn(key, replay.calls)

        base = _baseline()
        base["evidence"].snapshot["draws"][_GRADE + 3]["triangles"] = 3
        self._reject(lambda: screen._prove(
            base["evidence"], _Replay(), base["trace"], base["floor"],
            base["materials"], base["numbers"], base["hearts"]),
            "unpaired screen primitives")

    def test_counters_hearts_and_health_layer_rejections(self):
        base = _baseline()
        for name, numbers in (
            ("missing", {k: v for k, v in base["numbers"].items() if k != "coins"}),
            ("extra", base["numbers"] | {"extra": {"status": "matched"}}),
            ("unmatched", base["numbers"] | {"coins": {"status": "conflict"}}),
        ):
            with self.subTest(counters=name):
                self._reject(lambda numbers=numbers: screen._prove(
                    base["evidence"], _Replay(), base["trace"], base["floor"],
                    base["materials"], numbers, base["hearts"]),
                    "unverified visible counters")
        for name, hearts in (
            ("unresolved", {"status": "unresolved", "tiles": []}),
            ("empty", {"status": "candidate", "tiles": []}),
        ):
            with self.subTest(hearts=name):
                self._reject(lambda hearts=hearts: screen._prove(
                    base["evidence"], _Replay(), base["trace"], base["floor"],
                    base["materials"], base["numbers"], hearts),
                    "unverified heart atlas")
        wrong = {"status": "candidate", "tiles": [{"draw": _GRADE + 9}]}
        self._reject(lambda: screen._prove(
            base["evidence"], _Replay(), base["trace"], base["floor"],
            base["materials"], base["numbers"], wrong),
            "unexpected health layer")

    def test_other_rule_errors_propagate_through_inspect_and_validator(self):
        base = _baseline()
        failure = ReplayError("AL-RPL-02", "backend ablation failed")
        replay = _Replay(errors={"d4-t0-n2": failure})
        with self.assertRaises(ReplayError) as caught:
            self._inspect(base, replay)
        self.assertIs(caught.exception, failure)
        self.assertEqual((caught.exception.rule_id, caught.exception.detail),
                         ("AL-RPL-02", "backend ablation failed"))

        self._install_rule_mocks(base)
        rule = screen.screen_rule(Path("/offline-game"), {"marker": True})
        result = TaskLabels({"screen": {"playable": True}},
                            {_POINTER: LeafConclusion("VALUE", _RULE)})
        with self.assertRaises(ReplayError) as caught:
            rule.validator(base["evidence"], _Replay(
                errors={"d4-t0-n2": failure}), result)
        self.assertIs(caught.exception, failure)

    def test_screen_rule_labeler_and_validator_tamper(self):
        base = _baseline()
        mocks = self._install_rule_mocks(base)
        game = Path("/offline-game")
        visual = {"marker": True}
        rule = screen.screen_rule(game, visual)
        mocks["upload_index"].assert_called_once_with(visual)
        mocks["load_digits"].assert_called_once_with(game)
        mocks["heart_index"].assert_called_once_with(game, visual)

        labeler = rule.new_labeler()
        self.assertIsNot(labeler, rule.new_labeler())
        labels = labeler(base["evidence"], _Replay())
        self.assertEqual(labels.labels, {"screen": {"playable": True}})
        self.assertEqual(labels.leaves, {
            _POINTER: LeafConclusion("VALUE", _RULE),
        })
        mocks["replay_stream"].assert_called_with(base["evidence"])
        mocks["inspect_floor"].assert_called_once_with(
            base["trace"], base["draws"],
            base["evidence"].observation["offline_candidates"])
        mocks["material_report"].assert_called_once_with(
            base["trace"], base["draws"], base["numbers"], base["floor"])
        mocks["inspect_digits"].assert_called_once()
        digit_args = mocks["inspect_digits"].call_args.args
        self.assertEqual(digit_args[0], {"templates": {}})
        self.assertIs(digit_args[1], _RGB)
        self.assertEqual(digit_args[2],
                         base["evidence"].observation["offline_candidates"])
        mocks["inspect_hearts"].assert_called_once_with(
            {"atlas": True}, base["trace"], base["draws"], base["numbers"])

        self.assertEqual(
            rule.validator(base["evidence"], _Replay(), labels),
            frozenset({_POINTER}))

        tampered = (
            TaskLabels({"screen": {"playable": False}},
                       {_POINTER: LeafConclusion("VALUE", _RULE)}),
            TaskLabels({"screen": {"playable": 1}},
                       {_POINTER: LeafConclusion("VALUE", _RULE)}),
            TaskLabels({"screen": {"playable": True, "extra": True}},
                       {_POINTER: LeafConclusion("VALUE", _RULE)}),
            TaskLabels({"screen": True},
                       {_POINTER: LeafConclusion("VALUE", _RULE)}),
            TaskLabels({"screen": {"playable": True}, "other": {}},
                       {_POINTER: LeafConclusion("VALUE", _RULE)}),
            TaskLabels({"screen": {"playable": True}},
                       {_POINTER: LeafConclusion("UNK", _RULE, "reason")}),
            TaskLabels({"screen": {"playable": True}},
                       {_POINTER: LeafConclusion("VALUE", "AL-RPL-02")}),
            TaskLabels({"screen": {"playable": True}},
                       {"/screen/other": LeafConclusion("VALUE", _RULE)}),
            TaskLabels({"screen": {"playable": True}},
                       {_POINTER: LeafConclusion("VALUE", _RULE),
                        "/screen/extra": LeafConclusion("VALUE", _RULE)}),
        )
        for index, candidate in enumerate(tampered):
            with self.subTest(label=index):
                self._reject(
                    lambda candidate=candidate: rule.validator(
                        base["evidence"], _Replay(), candidate),
                    "screen label differs from visual proof")

        bad_evidence = deepcopy(base["evidence"])
        bad_evidence.observation["offline_candidates"]["paused"] = True
        self._reject(lambda: labeler(bad_evidence, _Replay()),
                     "input veto or missing observation: paused")
        self._reject(
            lambda: rule.validator(bad_evidence, _Replay(), labels),
            "input veto or missing observation: paused")
