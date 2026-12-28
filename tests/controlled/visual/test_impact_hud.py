"""Screen evidence must survive shake without authorizing labels for other tasks."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from isaacvision.controlled import io
from isaacvision.controlled.replay.backend import primitive_id
from isaacvision.controlled.replay.materials import SPRITE_SHADER
from isaacvision.controlled.visual import impact_screen as proof
from isaacvision.controlled.visual import screen
from isaacvision.dataset.replay import ReplayError
from tests.controlled.capture.test_impact_controls import _obs

_BOOK = "gfx/items/collectibles/collectibles_033_thebible.png"
_BLAST = "gfx/items/collectibles/collectibles_483_mamamega.png"
_HEART = 18
_DX, _DY = -3, 4


def _box(x, y, w, h):
    return [x + _DX, y + _DY, x + w + _DX, y + h + _DY]


def _fixture(event=1):
    rgb = np.zeros((480, 854, 3), np.uint8)
    masks = {}

    def fill(key, box, color):
        x, y, r, b = box
        rgb[y:b, x:r] = color
        mask = np.zeros((480, 854), np.bool_)
        mask[y:b, x:r] = True
        masks[key] = mask, mask

    fill("entity-1", [400, 230, 450, 280], [180, 160, 160])
    fill(primitive_id(6, 0, 2), [410, 190, 450, 230], [90, 80, 0])
    fill(primitive_id(_HEART, 0, 2), _box(120, 32, 80, 16), [255, 0, 0])
    for i in range(3):
        fill(primitive_id(_HEART-6+2*i, 0, 2), _box(66, 92+24*i, 6+i%2, 24), 255)
    digits = {"templates": [np.ones((24, width), np.bool_) for width in (6, 7)]}
    hearts = {"status": "candidate", "tiles": [
        {"draw": _HEART, "first": 2*i, "box_px": _box(168-24*i, 32, 32, 32),
         "animations": ["RedHeartFull"]} for i in range(3)]}
    draws = [{"target": 10, "triangles": 2} for _ in range(22)]
    draws[5]["triangles"] = 6
    layers = [[{"kind": "solid", "paths": []}] for _ in draws]
    layers[4] = [{"kind": "floor_surface", "paths": []}]
    layers[5] = [{"kind": "upload", "paths": [screen.PLAYER]}]
    layers[6] = [{"kind": "upload", "paths": [_BOOK if event == 1 else _BLAST]}]
    if event == 3:
        layers[-2] = [{"kind": "render_target", "paths": []}]
    groups = [{"source": source, "id": name, "ranges": [
        {"draw": n, "first": 0, "count": draws[n]["triangles"], "shaders": list(SPRITE_SHADER)}]}
        for n, source, name in ((5, 1, "entity-1"), (6, None, "unresolved-6-0"))]
    token = "b" * 64
    row = {"bind_token": token, "present_seq": 24}
    obs = _obs(event)
    obs["entities"][0]["source"] = 1
    evidence = SimpleNamespace(
        environment={"input_preflight": "iv-x11-input/1"}, row=row,
        snapshot={"draws": draws, "draw_groups": groups}, observation={
            "offline_candidates": obs, "external_values": {"player_character_id": 0},
            "input_preflight": {**row, "format": "iv-x11-input/1", "window": 20,
                                "focus": [20, 20], "viewport": [0, 0, 854, 480]}})
    replay = SimpleNamespace(ablate=lambda key: masks[key],
                             ablate_primitives=lambda key, *rest: masks[key])
    return SimpleNamespace(evidence=evidence, replay=replay, layers=layers, groups=groups, rgb=rgb,
                           masks=masks, hearts=hearts, digits=digits)


class _ImpactHUDTests(TestCase):
    def _inspect(self, f, layout="book"):
        f.replay.model_rgb = f.rgb.tobytes()
        f.evidence.observation["input_preflight"]["rgb_sha256"] = io.digest(f.replay.model_rgb)
        with (patch.object(proof, "_translated_hud", return_value=layout),
              patch.object(proof, "_transfers")):
            return screen.inspect_screen(f.evidence, f.replay, b"", {}, {"draws": f.layers},
                                         {}, f.hearts, digits=f.digits)

    def test_shaken_hud_requires_player_hearts_glyphs_and_raised_item(self):
        f = _fixture()
        result = self._inspect(f)
        self.assertIs(result["playable"], True)
        self.assertEqual(result["pixels"]["entity-1"], 2500)
        self.assertEqual(result["pixels"]["impact"], 1600)
        for key in f.masks:
            with self.subTest(missing=key):
                bad = _fixture()
                bad.masks[key][0].fill(False)
                self.assertEqual(self._inspect(bad)["status"], "unresolved")
        f.masks["entity-1"] = (f.masks["entity-1"][0], np.zeros((480, 854), np.bool_))
        with self.assertRaisesRegex(ReplayError, "inconsistent impact player masks"):
            self._inspect(f)

    def test_wrong_layout_displaced_heart_or_extra_overlay_is_rejected(self):
        self.assertEqual(self._inspect(_fixture(), layout="plain")["status"], "unresolved")
        for mutate in (
            lambda f: f.hearts["tiles"][1]["box_px"].__setitem__(0, 144),
            lambda f: f.groups[0]["ranges"][0].update(first=1),
            lambda f: f.groups[1]["ranges"][0].update(count=1),
            lambda f: f.layers[6][0].update(paths=[_BLAST]),
            lambda f: f.layers[2][0].update(kind="upload", paths=["gfx/ui/pause.png"]),
            lambda f: f.layers[2][0].update(kind="unmapped"),
            lambda f: f.evidence.observation["external_values"].update(screen_playable=False),
            lambda f: f.evidence.observation["offline_candidates"].update(impact=3),
            lambda f: f.evidence.observation["input_preflight"].update(focus=[21, 21]),
        ):
            with self.subTest(line=mutate.__code__.co_firstlineno):
                f = _fixture()
                mutate(f)
                self.assertEqual(self._inspect(f)["status"], "unresolved")

    def test_player_and_raised_item_must_be_the_measured_pair(self):
        for mutate in (
            lambda f: f.evidence.observation["offline_candidates"]["entities"][0].update(source=2),
            lambda f: f.layers[7][0].update(kind="upload", paths=[screen.PLAYER]),
            lambda f: f.layers[7][0].update(kind="upload", paths=["gfx/effects/effect_018_giantlaser.png"]),
            lambda f: f.groups[1]["ranges"][0].update(draw=7),
            lambda f: f.groups[1].update(source=5),
        ):
            with self.subTest(line=mutate.__code__.co_firstlineno):
                f = _fixture()
                mutate(f)
                self.assertEqual(self._inspect(f)["status"], "unresolved")
        f = _fixture()
        f.evidence.snapshot["draws"][5]["triangles"] = 2
        f.groups[0]["ranges"][0]["count"] = 2
        self.assertEqual(self._inspect(f)["status"], "unresolved")

    def test_only_bloom_can_add_white_pixels_and_never_remove_glyph_contributions(self):
        for event, layout in ((1, "book"), (3, "blast")):
            with self.subTest(event=event):
                f = _fixture(event)
                f.rgb[92+_DY, 85+_DX] = 255
                status = self._inspect(f, layout)["status"]
                self.assertEqual(status, "candidate" if event == 3 else "unresolved")
                f.rgb[92+_DY, 66+_DX] = 0
                self.assertEqual(self._inspect(f, layout)["status"], "unresolved")

    def test_only_the_measured_small_map_layer_can_vary_independently(self):
        key = io.digest(io.canonical(["frame", proof._MAP, "counters"]))
        with patch.dict(proof._HUD, {key: "beam"}):
            for layers, expected in (
                (["frame", proof._MAP, "counters"], "beam"),
                (["frame", proof._ALT_MAP, "counters"], "beam"),
                (["frame", "unknown", "counters"], None),
                (["frame", proof._ALT_MAP, "changed"], None),
            ):
                with self.subTest(layers=layers), patch.object(proof, "draw_signatures", return_value=layers):
                    self.assertEqual(proof._translated_hud(b"", [], 0, 3, 0, 0), expected)

    def test_early_cached_surface_must_use_the_measured_crop_and_camera_shift(self):
        def quad(x, y, r, b, width, height, z):
            vs = [(x, y), (x, b), (r, y), (r, y), (x, b), (r, b)]
            return 2 + len(z), 0x1406, 0, np.array([(a/width, b/height, *z) for a, b in vs], "<f4").tobytes()

        arrays = {0: quad(*_box(89, 58, 676, 416), 2, 2, [0]), 2: quad(52, 52, 390, 260, 1024, 512, [])}
        shader = ([(0, "Position"), (2, "TexCoord")], list(enumerate(SPRITE_SHADER)))
        proof._cached_floor(shader, arrays, _DX, _DY)
        for program, geometry, dx in (
            (shader, arrays, _DX + 1),
            (shader, {**arrays, 2: quad(53, 52, 391, 260, 1024, 512, [])}, _DX),
            ((shader[0], []), arrays, _DX),
        ):
            with self.assertRaisesRegex(ReplayError, "impact surface"):
                proof._cached_floor(program, geometry, dx, _DY)

    def test_translation_applies_to_hud_only_and_does_not_hide_local_drift(self):
        vertices = np.array([[1., 5., 0.]] * 6, "<f4")

        def signatures(trace, draws, *, normalize):
            arrays = {0: (3, 0x1406, 0, vertices.tobytes())}
            self.assertIs(normalize(0, 6, arrays)[1], arrays)
            positions = normalize(1, 6, arrays)[1][0][3]
            self.assertIs(normalize(3, 6, arrays)[1], arrays)
            return ["outside", io.digest(positions), "map", "after"]

        fixed = (vertices - np.array([_DX/2, _DY/2, 0], "<f4")).tobytes()
        key = io.digest(io.canonical([io.digest(fixed), "map"]))
        with patch.object(proof, "draw_signatures", signatures), patch.dict(proof._HUD, {key: "plain"}):
            self.assertEqual(proof._translated_hud(b"", [], 1, 3, _DX, _DY), "plain")
            vertices[2, 1] += 0.25
            self.assertIsNone(proof._translated_hud(b"", [], 1, 3, _DX, _DY))

    def test_unbound_or_absent_surface_copy_fails(self):
        with patch.object(proof, "records", return_value=[]), self.assertRaisesRegex(
                ReplayError, "missing impact transfer"):
            proof._transfers(b"", [None]*3, [], 1, 2)
        stream = [("draw", (1, 6, {})), ("draw", (2, 6, {}))]
        draws = [{"target": 1}, {"samplers": {"0": {"texture": 2}}}, {}]
        with patch.object(proof, "records", Mock(return_value=stream)), self.assertRaisesRegex(
                ReplayError, "unbound impact surface"):
            proof._transfers(b"", draws, [], 1, 2)
