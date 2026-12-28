"""Controlled capture boundary tests, including opt-in Wine regressions."""

import os
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from isaacvision.controlled.capture.game import Game
from isaacvision.controlled.capture.graphics import PIXELS, build_layer, receive
from isaacvision.controlled.capture.segment import (
    check_input,
    grab,
    resource_counts,
    scene_signature,
)
from isaacvision.controlled.io import canonical, digest
from isaacvision.controlled.planning.recipe import _probe_rows
from isaacvision.dataset.views import iv480


def _ivg1(token, source, seq):
    header = b"IVG1" + token.encode("ascii") + struct.pack("<Q", seq)
    program = (struct.pack("<I", ord("P")) + struct.pack("<I", 1)
               + struct.pack("<II", 1, 1) + b"v"
               + struct.pack("<II", 2, 1) + b"f"
               + struct.pack("<I", 1)
               + struct.pack("<II", 0, len(b"ColorizeIn")) + b"ColorizeIn")
    vertex = (struct.pack("<4f", 0.0, 0.0, 0.625, 0.0) if source is None else
              struct.pack("<4f", 137.125, float(source), 0.625, 0.0))
    draw = (struct.pack("<I", ord("D")) + struct.pack("<II", 1, 3)
            + struct.pack("<IIII", 0, 4, 0x1406, 0) + vertex * 3
            + struct.pack("<I", 0xffffffff))
    return header + program + draw


def _frame(token, pixels, *, source, protected=(), rgb=None, seq=1, ns=10):
    entity = {"type": 9, "variant": 0}
    if source is not None:
        entity["source"] = source
    obs = {"bind_token": token, "frame": 100, "tick": 25, "render_ordinal": 2,
           "players": 1, "greedy": False, "entities": [entity]}
    if protected:
        obs["protected_sources"] = list(protected)
    trace = _ivg1(token, source, seq)
    return (iv480(pixels, 854, 480) if rgb is None else rgb), obs, trace, ns


class _FakeCapture:
    def __init__(self, folder, frames, pixels):
        self.folder = folder
        self.frames = iter(frames)
        self.pixels = pixels
        self.calls = []

    def capture(self, scene, *, track_entities=False, protected=()):
        self.calls.append((scene, track_entities, protected))
        rgb, obs, trace, ns = next(self.frames)
        token = obs["bind_token"]
        body = canonical({k: v for k, v in obs.items() if k != "bind_token"})
        data = (trace + body + struct.pack("<I", len(body)) + b"F\0\0\0"
                + struct.pack("<Q", ns) + self.pixels)
        (self.folder / token).write_bytes(data)
        return rgb, obs | {"input_preflight": {
            "format": "iv-x11-input/1", "window": 7, "focus": [7, 7],
            "bind_token": token, "viewport": [0, 0, 854, 480],
            "rgb_sha256": digest(rgb)}}


class _SwapTests(unittest.TestCase):
    def test_impact_recapture_checks_selection_scene_and_displayed_rgb_before_tracking(self):
        pixels = bytes(PIXELS)
        rgb = iv480(pixels, 854, 480)
        scene = {"commands": ["impact 1"]}
        instance = Mock()
        instance.capture.return_value = rgb, {"bind_token": "scan"}
        clean = {"bind_token": "clean", "frame": 87}
        frame = (pixels, b"trace", 2, 2, {"bind_token": "clean", "window": 7}, clean)
        choice = {"selected": True, "scene_sha256": scene_signature(clean), "rgb_sha256": digest(rgb)}
        module = "isaacvision.controlled.capture.segment"
        for change in ({"selected": False}, {"scene_sha256": "0"*64}, {"rgb_sha256": "0"*64}):
            with (self.subTest(change=change), patch(module + "._present", return_value=frame) as present,
                  patch(module + ".presentations", return_value=[choice | change]),
                  self.assertRaisesRegex(ValueError, "screened presentation")):
                grab(instance, Path("."), {"scene": scene})
            instance.capture.assert_called_with(scene, scan=True)
            present.assert_called_once_with(instance, Path("."), {"scene": scene}, False)

    def test_tint_control_must_be_recaptured_and_verified_again(self):
        frames = []
        for n, (pixel, trace) in enumerate(((b"clean", b"a"), (b"wrong", b"b"), (b"clean", b"c")), 1):
            obs = {"bind_token": str(n), "frame": 105, "entities": [{"type": 9, "variant": 0}]}
            if n == 3:
                obs["protected_sources"] = [1]
            frames.append((pixel, trace, n, n, {"window": 7, "bind_token": str(n)}, obs))
        episode = {"scene": {"commands": []}}
        module = "isaacvision.controlled.capture.segment"
        with (patch(module + "._present", side_effect=frames) as capture,
              patch(module + ".tint_conflicts", side_effect=[(1,), ()])):
            out = grab(Mock(), Path("."), episode)
            self.assertEqual(out[1], b"c")
            self.assertEqual(out[-1]["untagged_sha256"], digest(b"clean"))
            self.assertEqual(capture.call_args.kwargs["protected"], (1,))
        for events, conflicts in (
            (frames[:2], [()]), (frames, [(1,), (1,)]),
            (frames[:2] + [(b"wrong", *frames[2][1:])], [(1,), ()]),
            (frames[:2] + [(*frames[2][:-1], {**frames[2][-1], "frame": 106})], [(1,), ()]),
            (frames[:2] + [(*frames[2][:-1], {**frames[2][-1], "protected_sources": [2]})], [(1,), ()]),
        ):
            with (patch(module + "._present", side_effect=events),
                  patch(module + ".tint_conflicts", side_effect=conflicts), self.assertRaises(ValueError)):
                grab(Mock(), Path("."), episode)

    def test_counter_evidence_excludes_private_flags_and_hidden_bomb_row(self):
        hud = {"coins": 8, "bombs": 2, "keys": 1, "trinkets": [0, 0],
               "goldenbomb": 1, "gigabombs": 1}
        shared = {"coins": 8, "keys": 1}
        self.assertEqual(resource_counts(hud | {"character": 0}), shared | {"bombs": 2})
        for character, name in ((18, "soul_charges"), (36, "blood_charges"), (25, "poop_mana")):
            wanted = shared if character == 25 else shared | {"bombs": 2}
            self.assertEqual(resource_counts(hud | {"character": character, name: 4}),
                             wanted | {name: 4})
        for bad in ({"character": 25}, {"character": False}, {"character": 0, "coins": True}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                resource_counts(hud | bad)

    def test_input_preflight_requires_the_same_window_and_displayed_frame(self):
        row = {"present_seq": 3, "bind_token": "a" * 64}
        rgb = bytes(854 * 480 * 3)
        good = {**row, "format": "iv-x11-input/1", "window": 7, "focus": [7, 7],
                "viewport": [0, 0, 854, 480], "rgb_sha256": digest(rgb)}
        check_input(good, row, rgb)
        for change in ({"present_seq": 4}, {"bind_token": "b" * 64}, {"format": "old"},
                       {"window": 1, "focus": [1, 1]}, {"focus": [7, 8]}, {"focus": [8, 7]},
                       {"viewport": [1, 0, 854, 480]}, {"rgb_sha256": digest(b"other")}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "not bound"):
                check_input(good | change, row, rgb)

    def test_x11_focus_must_belong_to_the_game_not_the_pointer_root(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "game"
            source.mkdir()
            game = Game(source, Path(__file__), Path(tmp))
            game._window = 42
            geometry = "WINDOW=42\nX=0\nY=0\nWIDTH=854\nHEIGHT=480\nSCREEN=0\n"
            with patch.object(game, "_xdo", return_value=geometry) as xdo:
                self.assertEqual(game._focus(), 42)
                for old, new in (("=42", "=1"), ("X=0", "X=1"), ("854", "852")):
                    xdo.return_value = geometry.replace(old, new)
                    with self.assertRaisesRegex(RuntimeError, "focus"):
                        game._focus()

    def test_swap_has_to_contain_the_same_observation_and_token(self):
        token = "a" * 64
        obs = {"bind_token": token, "tick": 4}
        data = (b"IVG1" + token.encode() + struct.pack("<Q", 2) + b"draw" +
                canonical({"tick": 4}) + struct.pack("<IIQ", len(canonical({"tick": 4})), 70, 42)
                + bytes(PIXELS))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / token
            for change in ({"tick": 5}, {"extra": 0}):
                path.write_bytes(data)
                with self.assertRaisesRegex(ValueError, "observation differs"):
                    receive(Path(tmp), obs | change)
            path.write_bytes(data.replace(b"a"*64, b"b"*64, 1))
            with self.assertRaisesRegex(ValueError, "mismatched"):
                receive(Path(tmp), obs)
            path.write_bytes(data)
            self.assertEqual(receive(Path(tmp), obs)[1:], (data[:80], 2, 42))

    def test_scene_signature_preserves_effects_entrance_and_camera(self):
        scene = {"enter_door": 1, "scroll_y": 0, "entities": [{"animation": "Blood01"}]}
        for change in ({"enter_door": 3}, {"scroll_y": -182},
                       {"entities": [{"animation": "Blood05"}]}, {"entities": []}):
            self.assertNotEqual(scene_signature(scene), scene_signature(scene | change))

    def test_grab_stops_at_first_front_buffer_mismatch_including_protected_retry(self):
        pixels = bytes((10, 20, 30, 255)) * (854 * 480)
        expected = iv480(pixels, 854, 480)
        episode = {"scene": {"seed": 1234567, "stage": None, "room": None,
                             "expected": None, "commands": [], "tick": 25}}
        calls = [(False, ()), (True, ()), (True, (1,))]
        for fail_at in range(3):
            with self.subTest(step=fail_at), TemporaryDirectory() as tmp:
                wrong = bytearray(expected)
                wrong[0 if fail_at == 0 else -1] ^= 1
                frames = [
                    _frame(str(i + 1) * 64, pixels, source=1 if tracked else None,
                           protected=protected, rgb=bytes(wrong) if i == fail_at else None,
                           seq=i + 1, ns=10 * (i + 1))
                    for i, (tracked, protected) in enumerate(calls)
                ]
                folder = Path(tmp)
                capture = _FakeCapture(folder, frames, pixels)
                with (patch("isaacvision.controlled.capture.segment.tint_conflicts", side_effect=[(1,), ()]),
                      self.assertRaisesRegex(ValueError, "front-buffer pixels differ from the captured swap")):
                    grab(capture, folder, episode)
                self.assertEqual([call[1:] for call in capture.calls], calls[:fail_at + 1])
                self.assertEqual(list(folder.iterdir()), [])

    def test_grab_accepts_matching_front_buffer_for_control_and_instrumented_capture(self):
        pixels = bytes((10, 20, 30, 255)) * (854 * 480)
        episode = {"scene": {"seed": 1234567, "stage": None, "room": None,
                             "expected": None, "commands": [], "tick": 25}}
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            control = _frame("1" * 64, pixels, source=None, seq=1, ns=10)
            tracked = _frame("2" * 64, pixels, source=1, seq=2, ns=20)
            capture = _FakeCapture(folder, [control, tracked], pixels)
            out = grab(capture, folder, episode)
            self.assertEqual(out[0], pixels)
            self.assertEqual(out[1], tracked[2])
            self.assertEqual(out[2:4], (2, 20))
            self.assertEqual(out[-1]["untagged_sha256"], digest(pixels))
            self.assertEqual(out[-1]["binding"], "egl-swap-mailbox-v1")
            self.assertEqual([(call[1], call[2]) for call in capture.calls],
                             [(False, ()), (True, ())])


_START_ROOM = {"config_stage_id": 0, "shape": 1, "subtype": 0, "type": 1, "variant": 2}


@unittest.skipUnless(os.environ.get("IV_TEST_WINE"), "requires local game and Wine")
class _LiveTests(unittest.TestCase):
    def test_late_stomp_and_next_start_share_an_identical_tutorial_floor(self):
        start = {"seed": 1234567, "stage": None, "room": None, "expected": _START_ROOM,
                 "commands": [], "tick": 0}
        game = Path(os.environ.get("IV_TEST_GAME", "runs/game"))
        wine = Path(os.environ["IV_TEST_WINE"])
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "engine").mkdir()
            build_layer(base, Path(os.environ.get("IV_TEST_GL_INCLUDE", "runs/controlled-tools/gl-headers")))
            env = {"IV_GL_DIR": tmp, "LD_LIBRARY_PATH": tmp}
            with Game(game, wine, base / "engine", extra_env=env) as instance:
                from isaacvision.controlled.capture.segment import draw_groups

                initial, trace, *_ = grab(instance, base, {"scene": start})
                floor = draw_groups(trace)[4]["samplers"]["0"]["rgba_sha256"]
                for x, tick in ((440, 25), (440, 26), (440, 32), (200, 25), (None, 0)):
                    with self.subTest(x=x, tick=tick):
                        commands = [f"spawn 1000.29.0 {x} 370"] if x is not None else []
                        scene = start | {"tick": tick, "commands": commands}
                        pixels, trace, *_, obs = grab(instance, base, {"scene": scene})
                        self.assertEqual(draw_groups(trace)[4]["samplers"]["0"]["rgba_sha256"], floor)
                        self.assertEqual(obs["tick"], tick)
                        self.assertEqual(obs["frame"], 75 + obs["tick"])
                        if x is None:
                            self.assertEqual(pixels, initial)

    def test_compiled_layer_fingerprint_survives_a_different_build_directory(self):
        include = Path(os.environ.get("IV_TEST_GL_INCLUDE", "runs/controlled-tools/gl-headers"))
        with TemporaryDirectory() as a, TemporaryDirectory() as b:
            first = build_layer(Path(a), include)
            self.assertEqual(first, digest((Path(a) / "libEGL.so.1").read_bytes()))
            self.assertEqual(first, build_layer(Path(b), include))

    def test_room_entrance_camera_and_particles_survive_reordering(self):
        probes = list(_probe_rows(1234567))
        room = {"stage": "1", "room": "s.default.2", "expected": _START_ROOM, "tick": 30}
        cases = [
            {"scene": room | {"seed": 3234569, "commands": ["curse 0", "character 25"]}},
            *probes[4:7],
            {"scene": room | {"seed": 3234573, "commands": [
                "curse 0", "pill 1", "backpill 2062", "spawn 5.57.1 250 250"]}},
        ]
        game = Path(os.environ.get("IV_TEST_GAME", "runs/game"))
        wine = Path(os.environ["IV_TEST_WINE"])
        include = Path(os.environ.get("IV_TEST_GL_INCLUDE", "runs/controlled-tools/gl-headers"))
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "engine").mkdir()
            build_layer(base, include)
            env = {"IV_GL_DIR": tmp, "LD_LIBRARY_PATH": tmp}
            results = {}
            for order in ((0, 1, 2, 3, 4), (4, 3, 1, 2, 0)):
                with Game(game, wine, base / "engine", extra_env=env) as instance:
                    for i in order:
                        *_, obs = grab(instance, base, cases[i])
                        signature = scene_signature(obs)
                        with self.subTest(scene=cases[i]["scene"]):
                            self.assertEqual(results.setdefault(i, signature), signature)
