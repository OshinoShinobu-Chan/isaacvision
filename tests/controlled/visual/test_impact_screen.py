"""Offline synthetic regressions for the frozen cutscene screen branch."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from isaacvision.controlled import io
from isaacvision.controlled.capture import impact
from isaacvision.controlled.replay.backend import primitive_id
from isaacvision.controlled.visual import screen
from isaacvision.dataset.replay import ReplayError
from tests.controlled.capture.test_impact_controls import _obs

_COUNTS = {8: 8, 9: 14}
_BIND = "a" * 64
_RULE = "AL-SCR-01"
_PATH = "gfx/ui/giantbook/giantbook_superbum.png"


def _synthetic_mask(event):
    mask = np.zeros((480, 854), dtype=np.bool_)
    if event == 8:
        mask[40:48, 60:75] = True
    else:
        mask[300:310, 400:420] = True
    return mask


def _profile(event):
    rgb = bytes([0x11 + event]) * (854 * 480 * 3)
    mask = _synthetic_mask(event)
    signatures = [f"cutscene/{event}/draw-{n}" for n in range(27)]
    return SimpleNamespace(
        count=_COUNTS[event], rgb=rgb, mask=mask, signatures=signatures,
        signature=io.digest(io.canonical(signatures[25:])),
        mask_sha=io.digest(mask.tobytes()),
        rgb_sha=io.digest(rgb),
    )


class _Replay:
    def __init__(self, rgb, mask):
        self.model_rgb = rgb
        self.mask = mask
        self.pair = (mask, mask)
        self.calls = []

    def ablate_primitives(self, *keys):
        self.calls.append(keys)
        return self.pair


class _ImpactScreenTests(TestCase):
    def setUp(self):
        self.profiles = {event: _profile(event) for event in (8, 9)}
        self.enterContext(patch.object(screen, "_CUTSCENE", {
            event: (p.count, p.signature, p.mask_sha)
            for event, p in self.profiles.items()
        }))
        self.enterContext(patch.object(impact, "CUTSCENE_RGB", {
            event: p.rgb_sha for event, p in self.profiles.items()
        }))

    def _state(self, event):
        profile = self.profiles[event]
        preflight = {
            "format": "iv-x11-input/1", "window": 42, "focus": [42, 42],
            "bind_token": _BIND, "present_seq": 1,
            "viewport": [0, 0, 854, 480],
            "rgb_sha256": io.digest(profile.rgb),
        }
        observation = _obs(event) | {
            "hud_visible": True, "controls_enabled": True,
            "accepts_controls": True,
        }
        draws = [{"triangles": 0} for _ in range(27)]
        draws[25]["triangles"] = profile.count
        layers = [[{"kind": "upload", "paths": [f"unused-{n}"]}]
                  for n in range(27)]
        layers[25] = [{"kind": "upload", "paths": [_PATH]}]
        layers[26] = [{"kind": "upload", "paths": ["render_target"]}]
        evidence = SimpleNamespace(
            environment={"input_preflight": "iv-x11-input/1"},
            row={"bind_token": _BIND, "present_seq": 1},
            observation={
                "input_preflight": preflight,
                "offline_candidates": observation,
                "external_values": {"player_character_id": 0},
            },
            snapshot={"draws": draws},
        )
        replay = _Replay(profile.rgb, profile.mask.copy())
        replay.pair = (replay.mask, replay.mask)
        return SimpleNamespace(
            evidence=evidence, replay=replay, layers=layers,
            materials={"draws": layers}, signatures=list(profile.signatures),
            trace=b"", floor={},
        )

    def _inspect(self, state, *, signatures=None, error=None):
        if error is not None:
            patcher = patch.object(screen, "draw_signatures", side_effect=error)
        else:
            patcher = patch.object(
                screen, "draw_signatures",
                return_value=state.signatures if signatures is None else signatures)
        with patcher:
            return screen.inspect_screen(
                state.evidence, state.replay, state.trace, state.floor,
                state.materials, {}, {})

    def _unresolved(self, state, detail, *, signatures=None, error=None):
        result = self._inspect(state, signatures=signatures, error=error)
        self.assertEqual(result, {
            "status": "unresolved", "rule": _RULE, "reason": detail,
        })
        return result

    def test_both_synthetic_cutscenes_pass_full_screen_proof(self):
        for event in (8, 9):
            with self.subTest(event=event):
                state = self._state(event)
                profile = self.profiles[event]
                self.assertEqual(self._inspect(state), {
                    "status": "candidate", "rule": _RULE,
                    "reason": "full_screen_cutscene", "playable": False,
                    "pixels": {"draw-25": int(profile.mask.sum())},
                })
                expected = tuple(
                    primitive_id(25, first, 2)
                    for first in range(0, profile.count, 2))
                self.assertEqual(state.replay.calls, [expected])

    def test_forged_pause_or_event_is_rejected(self):
        for paused in (False, 1, None):
            with self.subTest(paused=paused):
                state = self._state(8)
                state.evidence.observation["offline_candidates"]["paused"] = paused
                self._unresolved(state, "input veto or missing observation: paused")
        for event in (8, 9):
            with self.subTest(event=event, case="swapped event"):
                state = self._state(event)
                other = 17 - event
                obs = state.evidence.observation["offline_candidates"]
                obs["impact"] = other
                self._unresolved(state, "unconfirmed cutscene presentation")
            with self.subTest(event=event, case="matching ordinal swapped event"):
                state = self._state(event)
                other = 17 - event
                obs = state.evidence.observation["offline_candidates"]
                obs["impact"] = other
                obs["render_ordinal"] = impact.FROZEN[other]
                self._unresolved(state, "unknown cutscene composition")

    def test_wrong_materials_geometry_and_signatures_reject(self):
        for event in (8, 9):
            with self.subTest(event=event, case="material path"):
                state = self._state(event)
                state.layers[25][0]["paths"] = ["gfx/ui/giantbook/other.png"]
                self._unresolved(state, "unknown cutscene composition")
            with self.subTest(event=event, case="material kind"):
                state = self._state(event)
                state.layers[25] = [{"kind": "solid"}]
                self._unresolved(state, "unknown cutscene composition")
            with self.subTest(event=event, case="mixed material"):
                state = self._state(event)
                state.layers[25] = [
                    {"kind": "upload", "paths": [_PATH]},
                    {"kind": "upload", "paths": [_PATH]},
                ]
                self._unresolved(state, "mixed material")
            with self.subTest(event=event, case="ambiguous upload"):
                state = self._state(event)
                state.layers[25] = [
                    {"kind": "upload", "paths": [_PATH, "gfx/ui/other.png"]},
                ]
                self._unresolved(state, "ambiguous upload")
            with self.subTest(event=event, case="final target"):
                state = self._state(event)
                state.layers[26] = [{"kind": "upload", "paths": ["solid"]}]
                self._unresolved(state, "unknown cutscene composition")
            with self.subTest(event=event, case="triangle count"):
                state = self._state(event)
                state.evidence.snapshot["draws"][25]["triangles"] += 2
                self._unresolved(state, "unknown cutscene composition")
            with self.subTest(event=event, case="extra draw and layer"):
                state = self._state(event)
                state.evidence.snapshot["draws"].append({"triangles": 0})
                state.layers.append([{"kind": "upload", "paths": ["extra"]}])
                self._unresolved(state, "unknown cutscene composition")
            with self.subTest(event=event, case="missing layer"):
                state = self._state(event)
                state.layers.pop()
                self._unresolved(state, "unknown cutscene composition")
            with self.subTest(event=event, case="draw signature"):
                state = self._state(event)
                state.signatures[25] = "changed"
                self._unresolved(state, "unverified visible cutscene")
            with self.subTest(event=event, case="invalid draw signature"):
                state = self._state(event)
                self._unresolved(state, "unverified cutscene draws",
                                 error=ValueError("invalid draw"))

    def test_wrong_image_focus_sequence_and_ordinal_reject(self):
        for event in (8, 9):
            with self.subTest(event=event, case="wrong image"):
                state = self._state(event)
                rgb = state.replay.model_rgb
                changed = bytes([rgb[0] ^ 1]) + rgb[1:]
                state.replay.model_rgb = changed
                state.evidence.observation["input_preflight"]["rgb_sha256"] = (
                    io.digest(changed))
                self._unresolved(state, "unverified visible cutscene")
            with self.subTest(event=event, case="focus"):
                state = self._state(event)
                state.evidence.observation["input_preflight"]["focus"] = [42, 43]
                self._unresolved(state, "missing or inconsistent X11 preflight")
            with self.subTest(event=event, case="present sequence"):
                state = self._state(event)
                state.evidence.row["present_seq"] = 2
                self._unresolved(state, "missing or inconsistent X11 preflight")
            with self.subTest(event=event, case="bind token"):
                state = self._state(event)
                state.evidence.row["bind_token"] = "b" * 64
                self._unresolved(state, "missing or inconsistent X11 preflight")
            with self.subTest(event=event, case="ordinal"):
                state = self._state(event)
                other = 17 - event
                state.evidence.observation["offline_candidates"][
                    "render_ordinal"] = impact.FROZEN[other]
                self._unresolved(state, "unconfirmed cutscene presentation")

    def test_wrong_or_failed_cutscene_ablation_rejects(self):
        for event in (8, 9):
            with self.subTest(event=event, case="wrong mask"):
                state = self._state(event)
                wrong = np.zeros_like(state.replay.mask)
                state.replay.pair = (wrong, wrong)
                self._unresolved(state, "unverified cutscene contribution")
            with self.subTest(event=event, case="mismatched masks"):
                state = self._state(event)
                native = state.replay.mask
                model = native.copy()
                model[0, 0] ^= True
                state.replay.pair = (native, model)
                with self.assertRaisesRegex(
                        ReplayError, "inconsistent cutscene masks") as caught:
                    self._inspect(state)
                self.assertEqual(caught.exception.rule_id, "AL-RPL-03")
        with self.subTest(case="malformed mask"):
            state = self._state(8)
            malformed = state.replay.mask.astype(np.uint8)
            state.replay.pair = (malformed, malformed)
            with self.assertRaisesRegex(
                    ReplayError, "inconsistent cutscene masks") as caught:
                self._inspect(state)
            self.assertEqual(caught.exception.rule_id, "AL-RPL-03")
        with self.subTest(case="ablation error"):
            state = self._state(8)
            with patch.object(
                    state.replay, "ablate_primitives",
                    side_effect=ReplayError("AL-RPL-02", "lost restore")), \
                    self.assertRaisesRegex(ReplayError, "lost restore") as caught:
                self._inspect(state)
            self.assertEqual(caught.exception.rule_id, "AL-RPL-02")
