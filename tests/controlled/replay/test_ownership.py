import struct
import unittest
from unittest.mock import patch

from PIL import Image

from isaacvision.controlled.io import digest
from isaacvision.controlled.replay import ownership
from isaacvision.controlled.replay.materials import SPRITE_SHADER
from isaacvision.controlled.replay.ownership import (
    primitive_groups,
    recorded_groups,
    tint_conflicts,
)
from isaacvision.controlled.visual.assets import padded_texture, upload_index


def _program(*, shaders=(b"vertex", b"fragment")):
    return (struct.pack("<I", ord("P")) + struct.pack("<I", 1)
            + struct.pack("<II", 1, len(shaders[0])) + shaders[0]
            + struct.pack("<II", 2, len(shaders[1])) + shaders[1]
            + struct.pack("<I", 1) + struct.pack("<II", 0, len(b"ColorizeIn")) + b"ColorizeIn")


def _draw(owners, weights=None):
    weights = weights if weights is not None else [0.0] * len(owners)
    vertices = b"".join(struct.pack("<4f", 0.0 if owner == 0 else 137.125,
                                    float(owner), 0.625, weight)
                        for owner, weight in zip(owners, weights, strict=True)
                        for _ in range(3))
    return (struct.pack("<I", ord("D")) + struct.pack("<II", 1, len(owners) * 3)
            + struct.pack("<IIII", 0, 4, 0x1406, 0) + vertices + struct.pack("<I", 0xffffffff))


def _trace(*draws, shaders=(b"vertex", b"fragment")):
    return (b"IVG1" + b"0" * 64 + struct.pack("<Q", 1) + _program(shaders=shaders)
            + b"".join(draws))


class _OwnershipTests(unittest.TestCase):
    @staticmethod
    def _entities(count=2):
        return [{"source": i} for i in range(1, count + 1)]

    def test_primitive_groups_partition_draws_and_keep_unmarked_ranges(self):
        trace = _trace(_draw([1, 2]), _draw([0, 0]))
        groups = primitive_groups(trace, self._entities())
        self.assertEqual([(g["id"], g["source"], [
            (r["draw"], r["first"], r["count"]) for r in g["ranges"]]) for g in groups],
            [("entity-1", 1, [(0, 0, 1)]), ("entity-2", 2, [(0, 1, 1)]),
             ("unresolved-1-0", None, [(1, 0, 2)])])

    def test_recorded_groups_v1_and_v2_grid_contract(self):
        trace = _trace(_draw([0]))
        obs = {"entities": self._entities(1), "grid": [{"index": 0}]}
        self.assertEqual(recorded_groups(trace, obs, {"source_channels": 1})[0]["id"],
                         "unresolved-0-0")
        grid_trace = _trace(_draw([4097]))
        self.assertEqual(recorded_groups(grid_trace, obs | {"grid": [{"index": 0, "source": 4097}]},
                                         {"source_channels": 2})[0]["id"], "grid-0")
        with self.assertRaisesRegex(ValueError, "unexpected grid sources"):
            recorded_groups(trace, obs | {"grid": [{"index": 0, "source": 4097}]},
                            {"source_channels": 1})
        with self.assertRaisesRegex(ValueError, "ambiguous grid"):
            recorded_groups(grid_trace, obs | {"grid": [{"index": 0, "source": 4098}]},
                            {"source_channels": 2})
        with self.assertRaisesRegex(ValueError, "unsupported"):
            recorded_groups(trace, obs, {"source_channels": 3})

    def test_mixed_identity_inside_one_triangle_is_rejected(self):
        vertices = b"".join(struct.pack("<4f", 137.125, owner, 0.625, 0.0)
                            for owner in (1, 1, 2))
        trace = (b"IVG1" + b"0" * 64 + struct.pack("<Q", 1) + _program()
                 + struct.pack("<I", ord("D")) + struct.pack("<II", 1, 3)
                 + struct.pack("<IIII", 0, 4, 0x1406, 0) + vertices
                 + struct.pack("<I", 0xffffffff))
        with self.assertRaisesRegex(ValueError, "one triangle"):
            primitive_groups(trace, self._entities())
        with self.assertRaisesRegex(ValueError, "one triangle"):
            tint_conflicts(_trace(_draw([0], [1.])), trace)

    def test_reserved_marker_in_control_or_wrong_glint_phase_is_never_a_source(self):
        marked = _trace(_draw([1]))
        with self.assertRaises(ValueError):
            tint_conflicts(marked, marked)
        shaders = (b"gold vertex", b"gold fragment")
        with patch("isaacvision.controlled.replay.ownership.GOLD_SHADERS", tuple(map(digest, shaders))):
            clean = _trace(_draw([0], [.5]), shaders=shaders)
            self.assertEqual(tint_conflicts(clean, _trace(_draw([1], [.5]), shaders=shaders)), ())
            with self.assertRaises(ValueError):
                tint_conflicts(clean, _trace(_draw([1], [.25]), shaders=shaders))

    def test_golden_shader_ignores_rgb_weight_but_only_for_exact_program(self):
        shaders = (b"gold vertex", b"gold fragment")
        gold = tuple(digest(source) for source in shaders)
        trace = _trace(_draw([1], [0.5]), shaders=shaders)
        with patch("isaacvision.controlled.replay.ownership.GOLD_SHADERS", gold):
            self.assertEqual(primitive_groups(trace, self._entities(1))[0]["id"], "entity-1")
        with patch("isaacvision.controlled.replay.ownership.GOLD_SHADERS", gold), \
                self.assertRaisesRegex(ValueError, "active source tint"):
            primitive_groups(_trace(_draw([1], [0.5])), self._entities(1))

    def test_grid_source_boundaries_and_inventory_validation(self):
        self.assertEqual(primitive_groups(_trace(_draw([4097])), self._entities(1),
                                          [{"index": 0, "source": 4097}])[0]["id"], "grid-0")
        self.assertEqual(primitive_groups(_trace(_draw([5120])), self._entities(1),
                                          [{"index": 1023, "source": 5120}])[0]["id"],
                         "grid-1023")
        for grid in ([{"index": -1, "source": 4096},],
                     [{"index": 1024, "source": 5121},],
                     [{"index": 0, "source": 4098},],
                     [{"index": 0, "source": True},]):
            with self.subTest(grid=grid), self.assertRaisesRegex(ValueError, "grid source"):
                primitive_groups(_trace(_draw([1])), self._entities(1), grid)
        with self.assertRaisesRegex(ValueError, "frame-local"):
            primitive_groups(_trace(_draw([1])), [{"source": 2}])

    def test_active_original_colorization_is_preserved_even_in_a_batch(self):
        purple = struct.pack("<4f", .8, .15, 1., 1.)
        neutral = struct.pack("<4f", 0., 0., .625, 0.)
        clean = _trace(_draw([0, 0, 0, 0])).replace(neutral, purple, 6)
        tagged = _trace(_draw([25, 25, 23, 23]))
        self.assertEqual(tint_conflicts(clean, tagged), (25,))
        protected = _trace(_draw([0, 0, 23, 23])).replace(neutral, purple, 6)
        self.assertEqual(tint_conflicts(clean, protected), ())
        with self.assertRaises(ValueError):
            tint_conflicts(clean, protected.replace(purple, neutral, 1))
        with self.assertRaises(ValueError):
            tint_conflicts(clean, _trace(_draw([25, 25])))
        with self.assertRaises(ValueError):
            tint_conflicts(clean, _trace(_draw([1, 1, 1, 1], [.75] * 4)))

    def test_protected_source_never_claims_a_draw(self):
        obs = {"entities": self._entities(), "grid": [], "protected_sources": [1]}
        snap = {"source_channels": 2}
        trace = _trace(_draw([0, 2]))
        self.assertEqual([g["source"] for g in recorded_groups(trace, obs, snap)], [None, 2])
        for bad in ([2], [0], [1, 1], [True], [3], [], "1"):
            with self.subTest(protected=bad), self.assertRaises(ValueError):
                recorded_groups(trace, obs | {"protected_sources": bad}, snap)

    def test_discard_blended_grid_tags_and_recapture_without_ownership(self):
        # s.supersecret.20: four tinted rocks, two triangles per grid cell.
        sources = (4114, 4124, 4204, 4214)
        original = struct.pack("<4f", 1., .9, .8, .4)
        mixed = [struct.pack("<4f", 69.0625, (source + .9) / 2, .7125, .2) for source in sources]
        neutral = struct.pack("<4f", 0., 0., .625, 0.)
        base = _trace(_draw([0] * 8), _draw([0]))
        clean = base.replace(neutral * 24, original * 24)
        retry = clean.replace(neutral, struct.pack("<4f", 137.125, 1, .625, 0.))
        tagged = retry.replace(original * 24, b"".join(value * 6 for value in mixed))
        obs = {"entities": self._entities(1), "protected_sources": list(sources),
               "grid": [{"index": source - 4097, "source": source} for source in sources]}
        with self.assertRaisesRegex(ValueError, "unexplained color"):
            tint_conflicts(clean, tagged)
        sprite = tuple(map(digest, (b"vertex", b"fragment")))
        with patch("isaacvision.controlled.replay.ownership._GRID_SHADER", sprite):
            self.assertEqual(tint_conflicts(clean, tagged), sources)
            self.assertEqual(tint_conflicts(clean, retry), ())
            groups = recorded_groups(retry, obs, {"source_channels": 2})
            self.assertEqual([g["source"] for g in groups], [None, 1])
            self.assertEqual(groups[0]["ranges"][0]["count"], 8)
            for bad in (original, mixed[1], bytes(16)):
                with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "unexplained color"):
                    tint_conflicts(clean, tagged.replace(mixed[0], bad, 1))
            for offset in (0, 4, 8, 12):
                bad = bytearray(mixed[0])
                bad[offset] ^= 1
                with self.subTest(offset=offset), self.assertRaisesRegex(ValueError, "unexplained color"):
                    tint_conflicts(clean, tagged.replace(mixed[0], bytes(bad)))
            for owner in (0, 1, 4096, 5121, float("inf"), float("nan")):
                bad = struct.pack("<4f", 69.0625, (owner + .9) / 2, .7125, .2)
                with self.subTest(owner=owner), self.assertRaisesRegex(ValueError, "unexplained color|nonfinite"):
                    tint_conflicts(clean, tagged.replace(mixed[0], bad))
            with self.assertRaisesRegex(ValueError, "unexplained color"):
                tint_conflicts(clean.replace(original, neutral, 1), tagged)
        self.assertEqual(ownership._GRID_SHADER, SPRITE_SHADER)

    def test_nonfinite_tints_cannot_match_even_when_payloads_are_identical(self):
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                trace = _trace(_draw([0], [value]))
                tint_conflicts(trace, trace)

    def test_retained_active_weight_requires_clean_recapture_and_never_grants_ownership(self):
        # coloroffset_dogma, frame 8: the engine retains alpha while applying the marker RGB.
        weight = 83 / 256
        original = _trace(_draw([0, 0, 0], [weight, weight, 0]))
        tagged = _trace(_draw([2, 2, 1], [weight, weight, 0]))
        self.assertEqual(tint_conflicts(original, tagged), (2,))
        with self.assertRaisesRegex(ValueError, "active source tint"):
            primitive_groups(tagged, self._entities())
        protected = _trace(_draw([0, 0, 1], [weight, weight, 0]))
        self.assertEqual(tint_conflicts(original, protected), ())
        groups = recorded_groups(protected, {"entities": self._entities(), "grid": [],
                                             "protected_sources": [2]}, {"source_channels": 2})
        self.assertEqual([g["source"] for g in groups], [None, 1])
        for invalid in (weight + 1 / 256, -1., 1.1, float("nan")):
            with self.subTest(weight=invalid), self.assertRaises(ValueError):
                tint_conflicts(original, _trace(_draw([2, 2, 1], [invalid, invalid, 0])))


class _AssetUploadTests(unittest.TestCase):
    def test_padded_texture_uses_minimum_eight_and_power_of_two(self):
        image = Image.new("RGBa", (8, 16), (10, 20, 30, 255))
        self.assertIs(padded_texture(image), image)
        padded = padded_texture(Image.new("RGBa", (9, 17), (1, 2, 3, 255)))
        self.assertEqual(padded.size, (16, 32))
        self.assertEqual(padded.getpixel((0, 0)), (1, 2, 3, 255))
        self.assertEqual(padded.getpixel((15, 31)), (0, 0, 0, 0))

    def test_upload_index_retains_equal_upload_aliases_in_sorted_order(self):
        visual = {"textures": {
            "z.png": {"upload_size": [8, 8], "upload_sha256": "a" * 64},
            "b.png": {"upload_size": [8, 8], "upload_sha256": "a" * 64},
            "other.png": {"upload_size": [16, 8], "upload_sha256": "a" * 64},
        }}
        self.assertEqual(upload_index(visual), {
            (8, 8, "a" * 64): ["b.png", "z.png"],
            (16, 8, "a" * 64): ["other.png"],
        })
