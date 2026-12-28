"""Synthetic tests for impact effect proofs and replay event validation."""

from __future__ import annotations

import struct
import unittest
from contextlib import nullcontext
from copy import deepcopy
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import patch

import zstandard

from isaacvision.controlled import io
from isaacvision.controlled.capture import impact, segment
from isaacvision.controlled.replay import backend, materials
from isaacvision.controlled.replay.backend import _Backend
from isaacvision.dataset.replay import ReplayError
from tests.controlled.capture.test_impact_controls import _obs

_TOKEN = "a" * 64
_CARD_UPLOAD = "8746326109ba911fb5fb8859219af9848f0a893a5465619a19e008e248396abc"
_PLAYER_UPLOAD = "ac4a71ddc8128bebf915d365e480632f57a8c6a4032d585ea92434de12b15eec"
_UV_DIGEST = "ef1df69194171f16243af09b6820069dff38c166796fff1c496a0cfda8c468da"
_UV = struct.pack("<12f", *range(12))
_ONE = b"\x00\x00\x80\x3f"
_SHADERS = (b"vs", b"fs")
_DEFAULT = object()
_ABSENT = object()


def _selected_digest(data):
    """Isolate only the pinned shader, UV and upload digest inputs."""
    pinned = {
        b"vs": materials.SPRITE_SHADER[0],
        b"fs": materials.SPRITE_SHADER[1],
        _UV: _UV_DIGEST,
        b"card": _CARD_UPLOAD,
        b"play": _PLAYER_UPLOAD,
    }
    return pinned.get(data) or io.digest(data)


def _words(*values):
    return struct.pack(f"<{len(values)}I", *values)


def _identifier(name):
    return _words(len(name)) + name


def _program(pid, shaders, attrs):
    out = bytearray(_words(ord("P"), pid))
    for stage, source in zip((0x8B31, 0x8B30), shaders, strict=True):
        out += _words(stage, len(source)) + source
    out += _words(len(attrs))
    for slot, name in attrs:
        out += _words(slot) + _identifier(name)
    return bytes(out)


def _texture(uid, raw):
    return _words(ord("T"), uid, 1, 1, 0, 0, 0, 0, 0, 1) + raw


def _state():
    return _words(ord("S"), 0, *([0] * 17))


def _bind(unit, texture):
    return (_words(ord("U"), 0, 0x8B5E) + _identifier(b"Tex")
            + struct.pack("<II", unit, texture) + b"\0" * 56)


def _draw(pid, vertices, arrays):
    out = bytearray(_words(ord("D"), pid, vertices))
    for slot in sorted(arrays):
        dim, kind, norm, data = arrays[slot]
        out += _words(slot, dim, kind, norm) + data
    out += _words(0xFFFFFFFF)
    return bytes(out)


def _trace(*, programs=(), textures=(), draws=(), token=_TOKEN, seq=1):
    out = bytearray(b"IVG1" + token.encode() + struct.pack("<Q", seq))
    for pid, shaders, attrs in programs:
        out += _program(pid, shaders, attrs)
    for uid, raw in textures:
        out += _texture(uid, raw)
    for draw in draws:
        out += _state()
        if draw.get("sampler") is not None:
            out += _bind(*draw["sampler"])
        out += _draw(draw["pid"], draw["vertices"], draw["arrays"])
    return bytes(out)


def _effect_trace(*, shaders=_SHADERS, attrs=((0, b"Position"), (2, b"TexCoord")),
                  draws=(), textures=(), samplers=None):
    specs = []
    for index, (vertices, arrays) in enumerate(draws):
        spec = {"pid": 1, "vertices": vertices, "arrays": arrays}
        if samplers is not None and samplers[index] is not None:
            spec["sampler"] = samplers[index]
        specs.append(spec)
    return _trace(programs=[(1, shaders, attrs)], textures=textures, draws=specs)


def _sample(upload):
    return {"samplers": {"0": {"rgba_sha256": upload}}}


class _CheckEffectTests(unittest.TestCase):
    """Validate native card, pixelation and frozen-composite effect proofs."""

    def setUp(self):
        self.enterContext(patch.object(impact, "digest", new=_selected_digest))

    def test_frozen_events_require_the_known_final_rgb_and_others_skip(self):
        for event in (8, 9):
            with self.subTest(event=event):
                impact.check_effect(_obs(event), b"", [],
                                    impact.CUTSCENE_RGB[event])
                for wrong in (io.digest(b"other"), None,
                              impact.CUTSCENE_RGB[17 - event]):
                    with self.subTest(event=event, wrong=wrong), \
                            self.assertRaisesRegex(ValueError, "wrong frozen"):
                        impact.check_effect(_obs(event), b"", [], wrong)
        for event in (1, 2, 3, 6, 7):
            with self.subTest(event=event):
                impact.check_effect(_obs(event), b"", [], None)

    def test_card_52_effect_uses_the_card_front_uv_draw(self):
        draw = (6, {2: (2, 0x1406, 0, _UV)})
        trace = _effect_trace(draws=[draw, draw])
        draws = [_sample("0" * 64), _sample(_CARD_UPLOAD)]
        impact.check_effect(_obs(4), trace, draws, io.digest(b"frame"))

        cases = [
            ("missing upload", trace, [_sample("0" * 64)]),
            ("ambiguous upload", trace, [_sample(_CARD_UPLOAD)] * 2),
            ("wrong shader source", _effect_trace(
                shaders=(b"vs", b"other"), draws=[draw]), [_sample(_CARD_UPLOAD)]),
            ("missing texcoord", _effect_trace(
                attrs=((0, b"Position"),), draws=[draw]), [_sample(_CARD_UPLOAD)]),
            ("altered uv", _effect_trace(
                draws=[(6, {2: (2, 0x1406, 0, _UV[:-4] + struct.pack("<f", 99.0))})]),
             [_sample(_CARD_UPLOAD)]),
            ("wrong vertex count", _effect_trace(
                draws=[(12, {2: (2, 0x1406, 0, _UV + _UV)})]), [_sample(_CARD_UPLOAD)]),
            ("wrong uv layout", _effect_trace(
                draws=[(6, {2: (2, 0x1406, 1, _UV)})]), [_sample(_CARD_UPLOAD)]),
        ]
        for name, trace, draws in cases:
            with self.subTest(case=name), \
                    self.assertRaisesRegex(ValueError, "impact|card or pixelation"):
                impact.check_effect(_obs(4), trace, draws, None)

    def test_pixelation_effect_uses_the_player_texture_and_shader_input(self):
        attrs = ((0, b"Position"), (5, b"PixelationAmount"))
        draw = (12, {5: (1, 0x1406, 0, _ONE * 12)})
        trace = _effect_trace(attrs=attrs, draws=[draw])
        draws = [_sample(_PLAYER_UPLOAD)]
        impact.check_effect(_obs(5), trace, draws, None)

        cases = [
            ("missing player upload", trace, [_sample(_CARD_UPLOAD)]),
            ("ambiguous player upload", trace, [_sample(_PLAYER_UPLOAD)] * 2),
            ("wrong shader source", _effect_trace(
                shaders=(b"other", b"fs"), attrs=attrs, draws=[draw]),
             [_sample(_PLAYER_UPLOAD)]),
            ("missing parameter", _effect_trace(
                attrs=((0, b"Position"),), draws=[draw]), [_sample(_PLAYER_UPLOAD)]),
            ("half parameter", _effect_trace(
                attrs=attrs, draws=[(12, {5: (
                    1, 0x1406, 0, struct.pack("<f", 0.5) * 12)})]),
             [_sample(_PLAYER_UPLOAD)]),
            ("wrong vertex count", _effect_trace(
                attrs=attrs, draws=[(6, {5: (1, 0x1406, 0, _ONE * 6)})]),
             [_sample(_PLAYER_UPLOAD)]),
            ("wrong array type", _effect_trace(
                attrs=attrs, draws=[(12, {5: (1, 0x1401, 0, b"\x01" * 12)})]),
             [_sample(_PLAYER_UPLOAD)]),
        ]
        for name, trace, draws in cases:
            with self.subTest(case=name), \
                    self.assertRaisesRegex(ValueError, "impact|card or pixelation"):
                impact.check_effect(_obs(5), trace, draws, None)


class _ValidateEvidenceTests(unittest.TestCase):
    """Exercise the backend impact event branch with synthetic sealed evidence."""

    def setUp(self):
        self.enterContext(patch.object(impact, "digest", new=_selected_digest))
        self.enterContext(patch.object(segment, "digest", new=_selected_digest))
        self.backend = _Backend(None, {})
        self.pixels = io.digest(b"pixels")

    def _card_trace(self, uv=_UV):
        return _trace(
            programs=[(1, _SHADERS, ((0, b"Position"), (2, b"TexCoord")))],
            textures=[(7, b"card")],
            draws=[{"pid": 1, "vertices": 6, "arrays": {
                2: (2, 0x1406, 0, uv)}, "sampler": (0, 7)}],
        )

    def _pixel_trace(self, value=_ONE):
        return _trace(
            programs=[(1, _SHADERS, (
                (0, b"Position"), (5, b"PixelationAmount")))],
            textures=[(8, b"play")],
            draws=[{"pid": 1, "vertices": 12, "arrays": {
                5: (1, 0x1406, 0, value * 12)}, "sampler": (0, 8)}],
        )

    def _cutscene_trace(self):
        return _trace(
            programs=[(1, _SHADERS, ((0, b"Position"),))],
            draws=[{"pid": 1, "vertices": 3, "arrays": {
                0: (3, 0x1406, 0, b"\0" * 36)}}],
        )

    def _preflight(self, event):
        return {
            "format": "iv-x11-input/1", "window": 42, "focus": [42, 42],
            "bind_token": _TOKEN, "present_seq": 1,
            "viewport": [0, 0, 854, 480],
            "rgb_sha256": impact.CUTSCENE_RGB.get(event, io.digest(b"frame")),
        }

    def _evidence(self, event, trace, *, preflight=_DEFAULT):
        obs = deepcopy(_obs(event))
        for source, entity in enumerate(obs["entities"], 1):
            entity["source"] = source
        obs["grid"] = []
        obs.update(binding="egl-swap-mailbox-v1", bind_token=_TOKEN,
                   untagged_sha256=self.pixels)
        compressed = zstandard.ZstdCompressor().compress(trace)
        snapshot = {
            "resources": [{"path": "trace.zst", "sha256": io.digest(compressed)}],
            "stream_sha256": io.digest(trace),
            "source_channels": 1,
            "draws": backend.draw_groups(trace),
        }
        snapshot["draw_groups"] = backend.recorded_groups(trace, obs, snapshot)
        observation = {"offline_candidates": obs}
        if preflight is _DEFAULT:
            observation["input_preflight"] = self._preflight(event)
        elif preflight is not _ABSENT:
            observation["input_preflight"] = preflight
        row = {"bind_token": _TOKEN, "present_seq": 1,
               "pixels_sha256": self.pixels}
        return SimpleNamespace(
            row=row, environment={}, observation=observation, snapshot=snapshot,
            open_resource=lambda ref: nullcontext(BytesIO(compressed)),
        )

    def _reject(self, evidence):
        with self.assertRaisesRegex(
                ReplayError, "unconfirmed impact presentation") as caught:
            self.backend.validate_evidence(evidence)
        self.assertEqual(caught.exception.rule_id, "AL-FRM-01")

    def test_accepts_valid_card_pixelation_and_cutscene_evidence(self):
        for event, trace in (
            (4, self._card_trace()),
            (5, self._pixel_trace()),
            (8, self._cutscene_trace()),
            (9, self._cutscene_trace()),
        ):
            with self.subTest(event=event):
                self.assertIsNone(self.backend.validate_evidence(
                    self._evidence(event, trace)))

    def test_rejects_missing_or_mixed_controls_and_wrong_pose(self):
        for key, value in (
            ("controls_enabled", False), ("accepts_controls", False),
            ("hud_visible", False), ("overlay", 1), ("door_setup", 0),
            ("volley_tick", 3), ("spawned", [{"type": 9}]),
        ):
            with self.subTest(change=(key, value)):
                evidence = self._evidence(4, self._card_trace())
                evidence.observation["offline_candidates"][key] = value
                self._reject(evidence)
        for key in ("controls_enabled", "accepts_controls", "hud_visible"):
            with self.subTest(missing=key):
                evidence = self._evidence(4, self._card_trace())
                del evidence.observation["offline_candidates"][key]
                self._reject(evidence)
        evidence = self._evidence(4, self._card_trace())
        evidence.observation["offline_candidates"]["entities"][0]["animation"] = (
            "WalkDown")
        self._reject(evidence)

    def test_rejects_wrong_source_parameters_missing_or_forged_preflight(self):
        evidence = self._evidence(4, self._card_trace())
        evidence.snapshot["draws"][0]["samplers"]["0"]["rgba_sha256"] = "0" * 64
        with self.assertRaisesRegex(ReplayError, "AL-RPL-02"):
            self.backend.validate_evidence(evidence)

        bad_uv = _UV[:-4] + struct.pack("<f", 99.0)
        self._reject(self._evidence(4, self._card_trace(uv=bad_uv)))
        self._reject(self._evidence(
            5, self._pixel_trace(value=struct.pack("<f", 0.5))))

        for preflight in (_ABSENT, None, [], {}, self._preflight(4) | {"present_seq": 2},
                          self._preflight(4) | {"bind_token": "b" * 64}):
            with self.subTest(preflight=preflight):
                self._reject(self._evidence(
                    4, self._card_trace(), preflight=preflight))
        for event in (8, 9):
            with self.subTest(event=event, forged="rgb"):
                evidence = self._evidence(event, self._cutscene_trace())
                evidence.observation["input_preflight"]["rgb_sha256"] = (
                    io.digest(b"forged"))
                self._reject(evidence)

    def test_damaged_draw_metadata_cannot_bypass_the_recorded_inventory(self):
        evidence = self._evidence(4, self._card_trace())
        del evidence.snapshot["draws"][0]["samplers"]
        with self.assertRaises(ReplayError):
            self.backend.validate_evidence(evidence)


if __name__ == "__main__":
    unittest.main()
