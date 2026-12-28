"""Replay selection tests using a fake GL backend and no graphics environment."""

import io
import struct
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from isaacvision.controlled.io import canonical
from isaacvision.controlled.replay import render

BASE = render.gl
SAMPLER = BASE.GL_SAMPLER_2D
FLOAT = BASE.GL_FLOAT


class _GL:
    def __init__(self):
        self.active, self.bound, self.uniforms, self.draws, self.tex = 0, {}, [], [], 100
        self.draw_textures = []
        for name in ("glUseProgram", "glEnableVertexAttribArray", "glVertexAttribPointer",
                     "glDisableVertexAttribArray", "glBindFramebuffer", "glTexImage2D",
                     "glTexSubImage2D", "glTexParameteri"):
            setattr(self, name, lambda *_args: None)

    def __getattr__(self, name):
        return getattr(BASE, name)

    def glGetUniformLocation(self, *_):
        return 0

    def glGetIntegerv(self, *_):
        return 0

    def glActiveTexture(self, unit):
        self.active = unit - BASE.GL_TEXTURE0

    def glBindTexture(self, target, texture):
        self.bound[self.active] = texture

    def glUniform1i(self, index, value):
        self.uniforms.append((self.active, self.bound.get(self.active)))

    def glDrawArrays(self, mode, first, count):
        self.draws.append((first, count))
        self.draw_textures.append(self.bound.get(0))

    def glReadPixels(self, *_):
        return b"pixels"

    def glGenTextures(self, count):
        self.tex += 1
        return self.tex


def _prepared(icon_width=32, samplers=(0, 1)):
    commands = []
    for _ in range(3):
        for unit in samplers:
            raw = struct.pack("<II", unit, 5 if unit == 0 else 6) + bytes(56)
            commands.append(("uniform", (1, SAMPLER, f"s{unit}".encode(), raw)))
        commands.append(("draw", (1, 3, {0: (3, FLOAT, 0, bytes(36))})))
    textures = {0: (0, 0, 0), 5: (50, icon_width, icon_width), 6: (60, 64, 64)}
    return commands, {1: 1}, textures, {}, 1


def _serve(prepared, request, icon=b""):
    fake, outgoing = _GL(), io.BytesIO()
    stream = SimpleNamespace(
        stdin=SimpleNamespace(buffer=io.BytesIO(canonical(request) + icon)),
        stdout=SimpleNamespace(buffer=outgoing))
    with patch.object(render, "gl", fake), patch.object(render, "sys", stream):
        render._serve(prepared)
    return fake, outgoing.getvalue()


class _RenderTests(unittest.TestCase):
    def test_dice_edit_accepts_only_a_single_local_track(self):
        for command in ({"dice": 0}, {"dice": 7}, {"dice": True}, {"dice": 2.0},
                        {"dice": [6, 1]}, {"dice": 1, "xy": []}, {"dice": 1, "door": [6, 0, 0]}):
            with self.subTest(command=command), self.assertRaises(ValueError):
                _serve(_prepared(), [[], command])
        with self.assertRaisesRegex(ValueError, "dice floor assets"):
            _serve(_prepared(), [[], {"dice": 1}])
        with self.assertRaisesRegex(ValueError, "ablate"):
            _serve(_prepared(), [[[0, 0, 2]], {"dice": 1}])

    def test_player_edit_never_accepts_vertex_data_or_partial_joint_edits(self):
        for command in ({"pose": [11, 247]}, {"pose": [11, -1]}, {"pose": [11, False]},
                        {"pose": [19, 0]}, {"pose": [11]}, {"pose": "11"},
                        {"pose": [11, 1], "uv": [0, 0, 0]}):
            with self.subTest(command=command), self.assertRaises(ValueError):
                _serve(_prepared(), [[], command])
        with self.assertRaisesRegex(ValueError, "player assets"):
            _serve(_prepared(), [[], {"pose": [11, 0]}])
        with self.assertRaisesRegex(ValueError, "ablate"):
            _serve(_prepared(), [[[1, 0, 2]], {"pose": [11, 0]}])

    def test_icon_edits_cannot_also_ablate_a_different_draw(self):
        for draw in ({"hourglass": 1}, {"strip": [1, 0]}, {"pair": [1, 0]}, 1, [1, 2]):
            with self.subTest(draw=draw), self.assertRaisesRegex(ValueError, "invalid replacement"):
                _serve(_prepared(), [[[0, 0, 1]], draw], bytes(4096))

    def test_door_edit_accepts_only_a_single_measured_pose_index(self):
        prepared = _prepared()
        for command in ({"door": -1}, {"door": 70}, {"door": True}, {"door": "1"},
                        {"door": [1]}, {"door": [7, 3, 1], "uv": []}, {"door": [7, 3, 1], "pool": []},
                        {"door": [6, 0, 62]}, {"door": [7, 2, 69]}, {"door": [7, 3, 70]},
                        {"door": [6, False, 0]}, {"door": [8, 0, 0]}, {"door": [7, 3, -1]}):
            with self.subTest(command=command), self.assertRaises(ValueError):
                _serve(prepared, [[], command])
        with self.assertRaises(ValueError):
            _serve(prepared, [[[1, 0, 1]], {"door": [7, 3, 1]}])
        with self.assertRaisesRegex(ValueError, "door assets"):
            _serve(prepared, [[], {"door": [7, 3, 1]}])

    def test_pool_edit_is_scoped_to_one_quad_and_verifies_its_original(self):
        prepared = _prepared(samplers=(0,))
        color = bytes.fromhex("650f3a3f650f3a3f650f3a3fcdcc4c3f")
        arrays = {1: (4, FLOAT, 0, color * 12), 4: (3, FLOAT, 0, bytes(144))}
        prepared[0].extend([("draw", (1, 12, arrays))] * 4)
        request = {"pool": [5, 2, "pool-0", "pool-1"]}
        with patch.object(render, "_draw") as draw:
            _serve(prepared, [[], request])
            calls = [c.args[2] for c in draw.call_args_list]
            self.assertIs(calls[4], arrays)
            self.assertIs(calls[6], arrays)
            self.assertEqual(calls[5][1][3], color * 6 + (bytes(4) + color[4:]) * 6)
            self.assertEqual(calls[5][4][3], bytes(72) + bytes.fromhex("00000000dddcdc3e00000000") * 6)
        self.assertEqual(arrays[1][3], color * 12)
        self.assertEqual(arrays[4][3], bytes(144))
        for pair in ([5, True], [5, 1], [5, 4], [4, 2], [5.0, 2]):
            with self.subTest(pair=pair), self.assertRaises(ValueError):
                _serve(prepared, [[], {"pool": [*pair, "pool-0", "pool-1"]}])
        for invalid in ({"pool": [5, 2, "pool-1", "pool-0"]}, {"pool": [5, 0, "pool-0", "other"]},
                        {"pool": [5, 0, [], "pool-0"]}, {"pool": [5]}, request | {"other": True}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                _serve(prepared, [[], invalid])
        with self.assertRaises(ValueError):
            _serve(prepared, [[[1, 0, 2]], request])
        arrays[1] = (4, FLOAT, 0, color * 11 + bytes(16))
        with self.assertRaises(ValueError):
            _serve(prepared, [[], request])

    def test_two_trinkets_in_one_batch_are_separately_editable_in_recorded_order(self):
        prepared = _prepared(samplers=(0,))
        full = struct.pack("<12f", 0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 1)
        arrays = {2: (2, FLOAT, 0, full * 4),
                  5: (2, FLOAT, 0, struct.pack("<2f", 32, 32) * 24)}
        prepared[0][3] = ("draw", (1, 24, arrays))
        for first in (0, 4):
            fake, image = _serve(prepared, [[], {"pair": [1, first]}], bytes(4096))
            self.assertEqual(image, b"pixels")
            icon = prepared[2][-1][0]
            self.assertEqual(fake.draws, [(0, 3), (0, 12), (12, 12), (0, 3)])
            self.assertEqual(fake.draw_textures,
                             [50, icon, 50, 50] if first == 0 else [50, 50, icon, 50])
        fake, _ = _serve(prepared, [[], None])
        self.assertEqual(fake.draw_textures, [50, 50, 50])
        self.assertEqual(fake.draws, [(0, 3), (0, 24), (0, 3)])
        for request in ([0, 0], [1, 2], [1, False], [1, 8], [1, -4], [1], [1, 0, 4]):
            with self.subTest(request=request), self.assertRaises(ValueError):
                _serve(prepared, [[], {"pair": request}], bytes(4096))
        with self.assertRaises(ValueError):
            _serve(prepared, [[[1, 2, 2]], {"pair": [1, 0]}], bytes(4096))
        arrays[2] = (2, FLOAT, 0, full * 3 + bytes(48))
        with self.assertRaises(ValueError):
            _serve(prepared, [[], {"pair": [1, 0]}], bytes(4096))

    def test_tile_replacement_rebinds_only_the_matched_shadow_and_foreground(self):
        prepared = _prepared(samplers=(0,))
        prepared[2][5] = (50, 128, 32)
        original = struct.pack("<12f", .5, 0, .5, 1, .75, 0, .75, 0, .5, 1, .75, 1)
        full = struct.pack("<12f", 0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 1)
        arrays = {2: (2, FLOAT, 0, original * 2),
                  5: (2, FLOAT, 0, struct.pack("<2f", 128, 32) * 12)}
        prepared[0][3] = ("draw", (1, 12, arrays))
        with patch.object(render, "_draw") as draw:
            fake, image = _serve(prepared, [[], {"strip": [1, 2]}], bytes(4096))
        self.assertEqual(image, b"pixels")
        self.assertEqual(fake.uniforms, [(0, 50), (0, prepared[2][-1][0]), (0, 50)])
        changed = draw.call_args_list[1].args[2]
        self.assertEqual(changed[2][3], full * 2)
        self.assertEqual(changed[5][3], struct.pack("<2f", 32, 32) * 12)
        self.assertEqual(arrays[2][3], original * 2)
        for request in ([1, 1], [1, 4], [1, True], [0, 2], [True, 2], [1, 2, 2]):
            with self.subTest(request=request), self.assertRaises(ValueError):
                _serve(prepared, [[], {"strip": request}], bytes(4096))
        with self.assertRaises(ValueError):
            _serve(prepared, [[], 1], bytes(4096))
        prepared[2][5] = (50, 32, 32)
        with self.assertRaises(ValueError):
            _serve(prepared, [[], {"strip": [1, 2]}], bytes(4096))

    def test_secondary_state_icon_replaces_both_quads_and_checks_original_uv_and_size(self):
        prepared = _prepared(samplers=(0,))
        prepared[2][5] = (50, 256, 64)
        original = render.atlas_quad((256, 64), (96, 0, 128, 32))
        arrays = {2: (2, FLOAT, 0, original * 2),
                  5: (2, FLOAT, 0, struct.pack("<2f", 256, 64) * 12)}
        prepared[0][3] = ("draw", (1, 12, arrays))
        with patch.object(render, "_draw") as draw:
            fake, _ = _serve(prepared, [[], {"hourglass": 1}], bytes(4096))
        self.assertEqual(fake.uniforms, [(0, 50), (0, prepared[2][-1][0]), (0, 50)])
        changed = draw.call_args_list[1].args[2]
        self.assertEqual(changed[2][3], render.atlas_quad((32, 32), (0, 0, 32, 32)) * 2)
        self.assertEqual(changed[5][3], struct.pack("<2f", 32, 32) * 12)
        self.assertEqual(arrays[2][3], original * 2)
        for invalid in (True, [1], [1, 2], 0, {"pair": [1, 0]}, -1):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                _serve(prepared, [[], {"hourglass": invalid}], bytes(4096))
        for data in (original + bytes(48), bytes(48) + original):
            arrays[2] = (2, FLOAT, 0, data)
            with self.assertRaises(ValueError):
                _serve(prepared, [[], {"hourglass": 1}], bytes(4096))
        arrays[2] = (2, FLOAT, 0, original * 2)
        prepared[2][5] = (50, 128, 32)
        with self.assertRaises(ValueError):
            _serve(prepared, [[], {"hourglass": 1}], bytes(4096))

    def test_atlas_replacement_affects_only_the_addressed_pair_and_never_mutates_base(self):
        prepared = _prepared()
        uv = struct.pack("<12f", 0, 0, 0, .125, .125, 0, .125, 0, 0, .125, .125, .125)
        moved = struct.pack("<12f", .125, 0, .125, .125, .25, 0, .25, 0, .125, .125, .25, .125)
        arrays = {0: (3, FLOAT, 0, bytes(144)), 2: (2, FLOAT, 0, uv * 2)}
        for i in (2, 5, 8):
            prepared[0][i] = ("draw", (1, 12, arrays))
        edit = {"uv": [1, 2, 2], "size": [128, 128],
                "original": [0, 0, 16, 16], "replacement": [16, 0, 32, 16]}
        with patch.object(render, "_draw") as draw:
            _serve(prepared, [[], edit])
            self.assertEqual([c.args[2][2][3] for c in draw.call_args_list], [uv * 2, uv + moved, uv * 2])
        self.assertEqual(arrays[2][3], uv * 2)
        for changes in ({"uv": [1, 1, 2]}, {"uv": [3, 2, 2]}, {"uv": [1, 4, 2]},
                        {"uv": [1, 2, 0]}, {"uv": [True, 2, 2]}, {"extra": 1},
                        {"original": [4, 0, 20, 16]}, {"replacement": [120, 0, 136, 16]},
                        {"replacement": [16, 0, 32, 17]}, {"size": [32, 32]}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                _serve(prepared, [[], edit | changes])
        with self.assertRaises(ValueError):
            _serve(prepared, [[[0, 0, 1]], edit])

    def test_single_draw_replaces_only_target_unit_zero(self):
        prepared = _prepared()
        fake, image = _serve(prepared, [[], 0], bytes(4096))
        icon = prepared[2][-1][0]
        self.assertEqual(fake.uniforms, [(0, icon), (1, 60), (0, 50), (1, 60), (0, 50), (1, 60)])
        self.assertEqual(fake.draws, [(0, 3)] * 3)
        self.assertEqual(image, b"pixels")

    def test_two_draws_replace_both_targets_only(self):
        prepared = _prepared()
        fake, image = _serve(prepared, [[], [0, 1]], bytes(4096))
        icon = prepared[2][-1][0]
        self.assertEqual(fake.uniforms, [(0, icon), (1, 60), (0, icon), (1, 60), (0, 50), (1, 60)])
        self.assertEqual(fake.draws, [(0, 3)] * 3)
        self.assertEqual(image, b"pixels")

    def test_invalid_selections_are_rejected(self):
        cases = (
            ("duplicate draw", _prepared(), [[], [0, 0]], bytes(4096), "invalid replacement operation"),
            ("out of range", _prepared(), [[], [8192]], bytes(4096), "invalid replacement operation"),
            ("negative draw", _prepared(), [[], [-1]], bytes(4096), "invalid replacement operation"),
            ("missing sampler", _prepared(samplers=(1,)), [[], 0], bytes(4096), "unmatched"),
            ("duplicate sampler", _prepared(samplers=(0, 0)), [[], 0], bytes(4096), "ambiguous"),
            ("icon size", _prepared(icon_width=64), [[], 0], bytes(4096), "32x32"),
            ("omitted draw", _prepared(), [[[99, 0, 3]], None], b"", "unmatched"),
        )
        for name, prepared, request, icon, message in cases:
            with self.subTest(name), self.assertRaisesRegex(ValueError, message):
                _serve(prepared, request, icon)
