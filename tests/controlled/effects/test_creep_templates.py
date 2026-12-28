from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from isaacvision.controlled import io
from isaacvision.controlled.effects import creep_edits, creep_templates
from isaacvision.controlled.replay import backend
from isaacvision.dataset.replay import (
    DrawGroup,
    DrawPrimitive,
    ReplayError,
)


def _overlap():
    a, b = np.zeros((2, 480, 854), bool)
    a[200:239, 300:340] = True
    b[200:239, 319:359] = True
    rgb = np.zeros((480, 854, 3), np.uint8)
    rgb[a], rgb[b], rgb[a & b] = (131, 19, 19), (21, 101, 19), (26, 93, 13)
    groups = []
    masks, matches = {}, {}
    entities = [{"source": 1}]
    for i, mask in enumerate((a, b)):
        source = i + 2
        name = f"entity-{source}"
        address = backend.primitive_id(5, i * 2, 2)
        masks[name] = masks[address] = mask
        matches[address] = (f"pool-{i}",)
        groups.append(DrawGroup(name, (DrawPrimitive(address, name, creep_edits.POOL_KEYS),)))
        entities.append({"type": 1000, "variant": 22 + i, "subtype": 0, "source": source,
                         "animation": "Blood04" if not i else "Blood02", "animation_frame": 17,
                         "layers": 1, "overlay_frame": -1, "overlay_animation": "", "visible": True,
                         "screen_x": 165 + 6.5 * i, "screen_y": 113.5})

    def ablate(*ids):
        mask = np.logical_or.reduce([masks[key] for key in ids])
        return mask, mask

    replay = SimpleNamespace(inventory=tuple(groups), ablate=ablate, ablate_primitives=ablate,
                             model_rgb=rgb.tobytes(),
                             matching_candidates=Mock(side_effect=lambda k, *_: matches[k]))
    return replay, {"entities": entities}, ((54, "pool-0"), (54, "pool-1")), masks


class _PoolChecks(TestCase):
    def setUp(self):
        self.replay, self.obs, self.batch, self.masks = _overlap()
        support = {(54, i): io.digest(self.masks[f"entity-{i + 2}"].tobytes()) for i in (0, 1)}
        self.enterContext(patch.object(creep_templates, "_SUPPORT", support))

    def measure(self):
        return creep_templates.measure_pools(self.replay, self.obs, self.batch)

    def test_color_only_from_exclusive_pixels_corroborated_by_full_frame_replay(self):
        self.assertEqual([c["kind"] for c in self.measure()], ["red", "green"])
        for call in self.replay.matching_candidates.call_args_list:
            self.assertEqual(call.args[1], "world")
            self.assertIs(call.args[2](self.replay.model_rgb), self.replay.model_rgb)
        for x in (301, 330, 350):
            with self.subTest(x=x):
                rgb = np.frombuffer(self.replay.model_rgb, np.uint8).reshape(480, 854, 3).copy()
                rgb[201, x] = 0
                with patch.object(self.replay, "model_rgb", rgb.tobytes()), self.assertRaises(ReplayError):
                    self.measure()
        self.replay.matching_candidates.side_effect = lambda *_: ("pool-0", "pool-1")
        with self.assertRaisesRegex(ReplayError, "rendered input"):
            self.measure()
        self.replay.matching_candidates.side_effect = ReplayError("AL-REP-01", "unstable")
        with self.assertRaisesRegex(ReplayError, "AL-REP-01"):
            self.measure()

    def test_vetoes_incomplete_palette_or_disagreeing_attribution(self):
        with patch.object(self.replay, "inventory", self.replay.inventory[1:]), self.assertRaisesRegex(
                ReplayError, "palette"):
            self.measure()
        original = self.replay.ablate

        def lost(*ids):
            a, _ = original(*ids)
            a[202, 301] ^= True
            return a, a

        with patch.object(self.replay, "ablate", lost), self.assertRaisesRegex(ReplayError, "AL-RPL-02"):
            self.measure()
        with (patch.object(self.replay, "ablate", lost),
              patch.object(self.replay, "ablate_primitives", lost),
              self.assertRaisesRegex(ReplayError, "visible support")):
            self.measure()
        for change in ({"screen_x": 166}, {"screen_y": float("nan")}, {"type": 9}, {"visible": False},
                       {"layers": True}, {"animation_frame": -1}, {"overlay_animation": "Second"}):
            with self.subTest(change=change), patch.dict(self.obs["entities"][1], change), self.assertRaises(ReplayError):
                self.measure()
        with patch.dict(self.obs["entities"][1]), self.assertRaisesRegex(ReplayError, "animation"):
            del self.obs["entities"][1]["animation"]
            self.measure()
        self.assertEqual(len(self.measure()), 2)

    def test_identical_geometry_admits_the_observed_alternate_animation_phases(self):
        for variant, frame, size in ((56, 0, 54), (45, 2, 64), (195, 7, 64)):
            with self.subTest(variant=variant):
                creep_templates._owner(self.obs["entities"][1] | {"variant": variant, "animation_frame": frame},
                                       0, size)

    def test_pool_batch_and_sources_are_typed_and_unique(self):
        for batch in (None, list(self.batch), (list(self.batch[0]), self.batch[1]),
                      ((54., "pool-0"), self.batch[1]), ((54, []), self.batch[1]), ((),)):
            with self.subTest(batch=batch), self.assertRaisesRegex(ReplayError, "AL-FX-04"):
                creep_templates.measure_pools(self.replay, self.obs, batch)
        for field, value in (("source", 2.), ("type", 1000.), ("variant", 22.), ("subtype", False),
                             ("animation_frame", 17.), ("overlay_frame", -1.)):
            with (self.subTest(field=field), patch.dict(self.obs["entities"][1], {field: value}),
                  self.assertRaisesRegex(ReplayError, "AL-FX-04")):
                self.measure()
        entities = self.obs["entities"]
        for records in ([*entities, entities[-1]], [entities[0], {}, entities[-1]],
                        [{"source": True}, *entities[1:]], None):
            with (self.subTest(records=records), patch.dict(self.obs, entities=records),
                  self.assertRaisesRegex(ReplayError, "AL-FX-04")):
                self.measure()
        self.replay.matching_candidates.assert_not_called()
        self.assertEqual([c["kind"] for c in self.measure()], ["red", "green"])

    def test_pool_primitive_cannot_be_rebound_or_duplicated(self):
        first, second = self.replay.inventory
        primitive, = first.primitives
        other = DrawPrimitive(primitive.id, second.id, primitive.replacements)
        for groups in ((DrawGroup(first.id, (other,)), second), (first, first, second)):
            with (self.subTest(groups=groups), patch.object(self.replay, "inventory", groups),
                  self.assertRaisesRegex(ReplayError, "palette")):
                self.measure()
