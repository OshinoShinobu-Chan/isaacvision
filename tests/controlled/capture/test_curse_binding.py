from __future__ import annotations

import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from isaacvision.controlled import io
from isaacvision.controlled.capture import segment
from isaacvision.controlled.capture.game import (
    _confirm_controls,
    check_room_controls,
    parse_controls,
    validate_scene,
)
from isaacvision.controlled.planning import room_binding
from tests.controlled.capture.segment_helpers import rewrite_observation

_CURSES = (0, 1, 4, 8, 32, 64)
_MISSING = object()
_PLAN_ID = "a" * 64
_SESSION = "3" * 32
_PIXELS = bytes(854 * 480 * 4)
_TOKEN = "0" * 64
_TRACE = b"IVG1" + _TOKEN.encode() + struct.pack("<Q", 1) + b"\0" * 16
_DRAW = [{"id": "draw-0"}]
_ENV = {
    "game": {"version": "test"},
    "config": {"egl_layer_sha256": "b" * 64},
    "mods": {"ivcontrol": "c" * 64},
    "template_readback": room_binding.VERSION,
    "resources": {"sha256": "d" * 64},
    "fonts": {"resource_sets_sha256": "e" * 64},
    "shaders": {"resources": "f" * 64},
    "capture": {"segment.py": "1" * 64, "room_seeds.py": "2" * 64},
    "os": "linux-x86_64",
    "gpu": "llvmpipe",
    "render_pipeline": "test",
    "options": {"width": 854, "height": 480},
    "input_preflight": "iv-x11-input/1",
    "resource_counts": "iv-hud-counts/1",
}


def _scene(**changes):
    return {"seed": 12345, "stage": None, "room": None, "expected": None,
            "commands": [], "tick": 0} | changes


def _room_scene(commands):
    return _scene(seed=1, stage="1", room="d.2", commands=commands)


def _episode(scene, *, name):
    template = None
    if scene["room"] is not None:
        template = {"config_sha256": io.digest(io.canonical(_ROOM_CONFIG))}
    return {
        "episode_id": io.digest(f"episode-{name}".encode()),
        "number": 0,
        "step_id": "s0",
        "split": "targeted",
        "scene": scene,
        "template": template,
    }


_ROOM_CONFIG = [1, 2, 0, 1, 0, 0, 0, 0, 0, []]


def _observation(scene, curses):
    seed = scene["seed"]
    room = scene["room"] is not None
    room_frame = (15 if room else 75) + scene["tick"]
    obs = {
        "type": 1,
        "variant": 2,
        "subtype": 0,
        "original_variant": 2,
        "shape": 1,
        "config_type": 1,
        "config_shape": 1,
        "config_stage_id": 1 if room else 0,
        "room_config": list(_ROOM_CONFIG),
        "stage": 1,
        "stage_type": 0,
        "seed": seed,
        "spawn_seed": seed,
        "decoration_seed": seed + 1,
        "award_seed": seed + 2,
        "room_index": -3 if room else 0x54,
        "frame": 75 + scene["tick"],
        "room_frame": room_frame,
        "tick": scene["tick"],
        "difficulty": 0,
        "greedy": False,
        "players": 1,
        "render_ordinal": 2,
        "doors": [],
        "grid": [],
        "entities": [],
        "spawned": [],
        "hud": {"character": 0, "coins": 0, "keys": 0, "bombs": 0},
        "bind_token": _TOKEN,
        "binding": "egl-swap-mailbox-v1",
        "untagged_sha256": io.digest(_PIXELS),
    }
    if curses is not _MISSING:
        obs["curses"] = curses
    return obs


def _seal(root, name, scene, curses, **readback):
    validate_scene(scene)
    folder = root / name
    obs = _observation(scene, curses) | readback
    rgb = segment.iv480(_PIXELS, 854, 480)
    preflight = {
        "format": "iv-x11-input/1",
        "bind_token": _TOKEN,
        "window": 123,
        "focus": [123, 123],
        "viewport": [0, 0, 854, 480],
        "rgb_sha256": io.digest(rgb),
        "present_seq": 1,
    }
    capture = (_PIXELS, _TRACE, 1, 2, preflight, obs)
    episode = _episode(scene, name=name)
    summary = segment.write_segment(
        folder, _PLAN_ID, _ENV, episode, _SESSION, 1, capture,
        root / "game", max_bytes=64 << 20,
    )
    return folder, episode, summary


def _load(folder, episode):
    return segment.load_segment(folder, _PLAN_ID, episode, _ENV)


class _CurseValidationTests(unittest.TestCase):
    def test_request_and_readback_use_the_shape_specific_view_count(self):
        for shape, count in enumerate((1, 1, 1, 2, 2, 2, 2, 4, 3, 3, 3, 3), start=1):
            expected = {"type": 1, "shape": shape, "variant": 2, "subtype": 0}
            scene = dict(_room_scene([]), expected=expected, tick=30)
            for index in range(count):
                commands = ["curse 0", f"view {index}"]
                with self.subTest(shape=shape, view=index):
                    validate_scene(dict(scene, commands=commands))
                    obs = {"shape": shape, "view_index": index, "view_count": count, "curses": 0}
                    check_room_controls(obs, parse_controls(commands), commands=commands)
                    with self.assertRaisesRegex(ValueError, "view"):
                        check_room_controls(dict(obs, view_count=count + 1), parse_controls(commands))
            if count < 4:
                with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "view"):
                    validate_scene(dict(scene, commands=[f"view {count}"]))

    def test_out_of_range_or_noninteger_view_readback(self):
        obs = {"shape": 8, "view_index": 3, "view_count": 4, "curses": 32}
        for value in (0, 1, 9, 13, -1, True, 8., None):
            with self.subTest(shape=value), self.assertRaisesRegex(ValueError, "view"):
                check_room_controls(dict(obs, shape=value), {"view": 3})
        for value in (-1, 4, 3.0, True, None):
            with self.subTest(view=value), self.assertRaisesRegex(ValueError, "view"):
                check_room_controls(dict(obs, view_index=value), {"view": value})

    def test_validate_accepts_supported_curse_values(self):
        for value in _CURSES:
            with self.subTest(value=value):
                scene = _scene(commands=[f"curse {value}"])
                validate_scene(scene)
                self.assertEqual(parse_controls(scene["commands"]), {"curse": value})

    def test_validate_rejects_unsupported_curse_values(self):
        for value in (2, 3, 5, 9, 16, 31, 33, 65, 96, 128):
            with self.subTest(value=value), self.assertRaisesRegex(
                    ValueError, "curse"):
                validate_scene(_scene(commands=[f"curse {value}"]))

    def test_validate_rejects_duplicate_curse_requests(self):
        for commands in (
            ["curse 0", "curse 0"],
            ["curse 1", "curse 4"],
            ["curse 8", "render 1", "curse 8"],
        ):
            with self.subTest(commands=commands), self.assertRaises(ValueError):
                validate_scene(_scene(commands=commands, tick=1))


class _SealedCurseBindingTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(segment, "draw_groups", return_value=_DRAW))
        self.enterContext(patch.object(segment, "recorded_groups", return_value=_DRAW))
        report = {"passes": 2, "sha256": [io.digest(_PIXELS)] * 2, "training_eligible": False}
        self.enterContext(patch.object(segment, "double_replay", return_value=report))

    def test_view_bound_at_write_and_again_after_rehashing_observation(self):
        scene = dict(_room_scene(["curse 4", "view 0"]), tick=30,
                     expected={"type": 1, "shape": 1, "variant": 2, "subtype": 0})
        correct = {"view_index": 0, "view_count": 1}
        for name, controls, readback, edits in (
            ("requested", scene, correct, (
                {}, {"view_count": 1}, {"view_index": 0},
                dict(correct, view_index=False), dict(correct, view_index=0.),
                dict(correct, view_index=1), dict(correct, view_count=True),
                dict(correct, view_count=1.), dict(correct, view_count=0),
                dict(correct, view_count=3),
            )),
            ("absent", _room_scene(["curse 4"]), {},
             (correct, {"view_index": None}, {"view_count": None})),
        ):
            base, episode, summary = _seal(self.root, name, controls, 4, **readback)
            self.assertEqual(_load(base, episode)[0], summary)
            for index, changed in enumerate(edits):
                bad = f"{name}-{index}"
                with self.subTest(case=bad, stage="write"):
                    with self.assertRaisesRegex(ValueError, "view"):
                        _seal(self.root, bad, controls, 4, **changed)
                    self.assertFalse((self.root / bad).exists())

                def alter(obs, change=changed):
                    obs.pop("view_count", None)
                    obs.pop("view_index", None)
                    obs.update(change)

                other = self.root / f"tampered-{bad}"
                rewrite_observation(base, other, alter)
                with self.subTest(case=bad, stage="load"), self.assertRaisesRegex(ValueError, "view"):
                    _load(other, episode)

    def test_write_and_load_accept_explicit_curse_binding(self):
        for value in _CURSES:
            with self.subTest(value=value):
                scene = _scene(commands=[f"curse {value}"])
                folder, episode, summary = _seal(
                    self.root, f"legal-{value}", scene, value)
                loaded, pixels, trace = _load(folder, episode)
                self.assertEqual(loaded, summary)
                self.assertEqual(pixels, _PIXELS)
                self.assertEqual(trace, _TRACE)
                observation = io.decode(io.read(
                    folder / "evidence/observation.json", 32 << 20))
                observed = observation["offline_candidates"]["curses"]
                self.assertIs(type(observed), int)
                self.assertEqual(observed, value)

    def test_write_rejects_invalid_or_missing_curse_before_creating_directory(self):
        cases = (
            ("missing", 4, _MISSING),
            ("bool-true", 1, True),
            ("bool-false", 0, False),
            ("float", 8, 8.0),
            ("mismatch", 4, 0),
            ("mismatch-other", 64, 32),
        )
        for name, requested, observed in cases:
            with self.subTest(case=name):
                folder = self.root / f"write-{name}"
                scene = _scene(commands=[f"curse {requested}"])
                with self.assertRaisesRegex(ValueError, "curse"):
                    _seal(self.root, f"write-{name}", scene, observed)
                self.assertFalse(folder.exists())
                self.assertEqual(list(self.root.glob(f"write-{name}*")), [])

    def test_missing_curse_is_not_filled_from_room_or_seed(self):
        folder = self.root / "write-room-missing"
        scene = _room_scene(["curse 4"])
        with self.assertRaisesRegex(ValueError, "curse"):
            _seal(self.root, "write-room-missing", scene, _MISSING)
        self.assertFalse(folder.exists())
        self.assertEqual(list(self.root.glob("write-room-missing*")), [])

        base, episode, _ = _seal(self.root, "load-room-base", scene, 4)
        tampered = self.root / "load-room-missing"
        rewrite_observation(base, tampered, lambda obs: obs.pop("curses"))
        with self.assertRaisesRegex(ValueError, "curse"):
            _load(tampered, episode)

    def test_load_rejects_tampered_curse_readback(self):
        cases = (
            ("missing", 4, lambda obs: obs.pop("curses")),
            ("bool-true", 1, lambda obs: obs.update(curses=True)),
            ("bool-false", 0, lambda obs: obs.update(curses=False)),
            ("float", 8, lambda obs: obs.update(curses=8.0)),
            ("mismatch", 4, lambda obs: obs.update(curses=0)),
            ("mismatch-other", 64, lambda obs: obs.update(curses=32)),
        )
        for name, requested, mutate in cases:
            with self.subTest(case=name):
                base, episode, _ = _seal(
                    self.root, f"load-base-{name}",
                    _scene(commands=[f"curse {requested}"]), requested)
                tampered = self.root / f"load-tampered-{name}"
                rewrite_observation(base, tampered, mutate)
                with self.assertRaisesRegex(ValueError, "curse"):
                    _load(tampered, episode)

    def test_no_curse_request_preserves_native_curse(self):
        cases = (
            ("start", _scene(seed=12345), 8),
            ("room-seed", _room_scene([]), 32),
            ("labyrinth", _room_scene([]), 2),
        )
        for name, scene, native in cases:
            with self.subTest(case=name):
                folder, episode, summary = _seal(
                    self.root, f"native-{name}", scene, native)
                loaded, pixels, trace = _load(folder, episode)
                self.assertEqual(loaded, summary)
                self.assertEqual(pixels, _PIXELS)
                self.assertEqual(trace, _TRACE)
                observation = io.decode(io.read(
                    folder / "evidence/observation.json", 32 << 20))
                observed = observation["offline_candidates"]["curses"]
                self.assertIs(type(observed), int)
                self.assertEqual(observed, native)

    def test_native_curse_requires_a_readback_even_without_an_override(self):
        scene = _scene()
        base, episode, _ = _seal(self.root, "native", scene, 0)
        for name, invalid in (("missing", _MISSING), ("bool", False), ("float", 0.0), ("null", None)):
            obs = _observation(scene, invalid)
            obs["hud"].update(active=[{"item": 0}] * 4, trinkets=[0, 0],
                              pockets=[{"card": 0, "pill": 0}] * 2)
            with self.subTest(name=name, stage="capture"), self.assertRaisesRegex(ValueError, "curse"):
                _confirm_controls(obs, {})
            with self.subTest(name=name, stage="write"):
                with self.assertRaisesRegex(ValueError, "curse"):
                    _seal(self.root, name, scene, invalid)
                self.assertFalse((self.root / name).exists())
            tampered = self.root / f"tampered-{name}"
            rewrite_observation(base, tampered, lambda record, value=invalid: record.pop("curses")
                                if value is _MISSING else record.update(curses=value))
            with self.subTest(name=name, stage="load"), self.assertRaisesRegex(ValueError, "curse"):
                _load(tampered, episode)
