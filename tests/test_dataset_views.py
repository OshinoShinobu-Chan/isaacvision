"""Cross-platform pixel and crop geometry vectors; no game or replay backend needed."""

import json
import unittest
from fractions import Fraction

import numpy as np

from isaacvision.dataset.views import (
    FRAME_HEIGHT,
    FRAME_WIDTH,
    WorldCropPolicy,
    ablation_masks,
    creep_components,
    decode_creep_mask,
    hud_crop_index,
    iv480,
    restore_crop,
    rgb_ablation,
    tight_box,
    world_crop_index,
)


def _bgra(rgb: np.ndarray, alpha: int = 255) -> bytes:
    return np.dstack((rgb[..., ::-1], np.full(rgb.shape[:2], alpha, dtype=np.uint8)))[::-1].tobytes()


def _rgb_view(bgra: bytes, width: int, height: int) -> np.ndarray:
    return np.frombuffer(iv480(bgra, width, height), dtype=np.uint8).reshape(FRAME_HEIGHT, FRAME_WIDTH, 3)


def _reference_pixel(rgb: np.ndarray, x: int, y: int) -> tuple[int, int, int]:
    height, width = rgb.shape[:2]
    l, r = Fraction(x * width, FRAME_WIDTH), Fraction((x + 1) * width, FRAME_WIDTH)
    t, b = Fraction(y * height, FRAME_HEIGHT), Fraction((y + 1) * height, FRAME_HEIGHT)
    total = [Fraction(0)] * 3
    for row in range(int(t), b.__ceil__()):
        for col in range(int(l), r.__ceil__()):
            area = (min(r, col + 1) - max(l, col)) * (min(b, row + 1) - max(t, row))
            for chan in range(3):
                total[chan] += area * int(rgb[row, col, chan])
    return tuple(int(value / ((r - l) * (b - t)) + Fraction(1, 2)) for value in total)


class _DatasetViewTests(unittest.TestCase):
    """Verify full-frame resampling, actual RGB attribution and creep RLE."""

    def test_native_orientation_channel_order_and_alpha_ignored(self):
        rgb = np.zeros((480, 854, 3), dtype=np.uint8)
        rgb[0, 0] = (10, 20, 30)
        rgb[-1, -1] = (40, 50, 60)
        self.assertEqual(iv480(_bgra(rgb, alpha=9), 854, 480), rgb.tobytes())
        self.assertEqual(iv480(bytes((63, 11, 70, 0)), 1, 1), bytes((70, 11, 63)) * (854 * 480))

    def test_round_only_after_both_axes_and_round_half_up(self):
        rgb = np.zeros((960, 1708, 3), dtype=np.uint8)
        rgb[:2, :2, 0] = [[0, 1], [0, 0]]
        rgb[:2, :2, 1] = [[0, 0], [0, 2]]
        rgb[:2, :2, 2] = [[0, 1], [1, 1]]
        observed = _rgb_view(_bgra(rgb), 1708, 960)
        self.assertEqual(observed[0, 0].tolist(), [0, 1, 1])
        self.assertEqual(observed[0, 1].tolist(), [0, 0, 0])

    def test_fractional_area_at_odd_size_including_borders(self):
        y, x = np.indices((481, 855))
        rgb = np.stack(((x + y * 47) % 256, (y + x * 31) % 256, (x * y) % 256), axis=-1).astype(np.uint8)
        observed = _rgb_view(_bgra(rgb), 855, 481)
        for x, y in ((0, 0), (1, 1), (300, 79), (426, 239), (801, 373), (853, 479)):
            with self.subTest(x=x, y=y):
                self.assertEqual(tuple(observed[y, x]), _reference_pixel(rgb, x, y))

    def test_invalid_raw_geometry_rejected(self):
        for bgra, width, height in (
            (bytes(4), True, 1), (bytes(4), 1, -1), (bytes(4), 16384, 16384),
            (bytes(4), 854, 480), (bytearray(4), 1, 1), (bytes(5), 1, 1),
        ):
            with self.subTest(width=width, height=height, raw_type=type(bgra)), self.assertRaises(ValueError):
                iv480(bgra, width, height)

    def test_ablation_ignores_alpha_and_compares_model_rgb_after_area(self):
        rgb = np.zeros((960, 1708, 3), dtype=np.uint8)
        rgb[0, 0, 1] = 1
        rgb[0, 2, 2] = 2
        rgb[0, 4, 0] = 20
        ablated = np.zeros_like(rgb)
        ablated[0, 5, 0] = 20  # Same low-resolution input despite native differences.
        native, model = ablation_masks(_bgra(rgb, 0), _bgra(ablated, 255), 1708, 960)
        self.assertEqual(np.argwhere(native).tolist(), [[0, 0], [0, 2], [0, 4], [0, 5]])
        self.assertEqual(np.argwhere(model).tolist(), [[0, 1]])
        self.assertEqual(tight_box(model), (1, 0, 2, 1))
        self.assertIsNone(tight_box(np.zeros_like(model)))
        self.assertTrue(rgb_ablation(b"\xff\x00\x00", b"\x00\x00\x00", 1, 1)[0, 0])
        with self.assertRaises(ValueError):
            rgb_ablation(bytes(4), bytes(4), 1, 1)

    def test_creep_components_diagonal_hole_color_overlap_and_full_grid_runs(self):
        red = np.zeros((5, 6), dtype=np.bool_)
        red[:3, :3] = True
        red[1, 1] = False
        red[3, 3] = True  # Diagonal neighbor of the ring.
        red[4, 5] = True  # Separate component.
        blue = np.zeros_like(red)
        blue[0, 0] = True
        unknown = np.zeros_like(red)
        unknown[0, 5] = unknown[1, 0] = True  # Flat neighbors, not grid neighbors.
        rows = creep_components({None: unknown, "blue": blue, "red": red}, 6, 5)
        self.assertEqual([row["kind"] for row in rows], ["red", "red", "blue", None, None])
        ring = rows[0]
        self.assertEqual(ring["box_px"], (0, 0, 4, 4))
        self.assertEqual(ring["box"], {"x_min": 0, "y_min": 0, "x_max": 4 / 6, "y_max": 4 / 5})
        self.assertEqual(ring["mask"], {"width": 6, "height": 5, "counts": [0, 3, 3, 1, 1, 1, 3, 3, 6, 1, 8]})
        red[4, 5] = False
        np.testing.assert_array_equal(decode_creep_mask(ring["mask"], ring["box_px"]), red)
        self.assertEqual(rows[1]["mask"]["counts"], [29, 1])
        self.assertEqual(rows[2]["mask"]["counts"], [0, 1, 29])
        full = creep_components({"green": np.ones((2, 3), dtype=np.bool_)}, 3, 2)[0]
        self.assertEqual(full["mask"]["counts"], [0, 6])

    def test_creep_rle_rejects_fragmented_wrong_box_and_noncanonical_inputs(self):
        for counts, box in (
            ([0, 1, 4, 1], (0, 0, 3, 2)),  # Disconnected.
            ([0, 1, 5], (0, 0, 2, 1)),     # Wrong tight box.
            ([0, 1, 0, 5], (0, 0, 3, 2)),  # Noncanonical zero run.
            ([0, True, 5], (0, 0, 1, 1)),  # bool is invalid.
            ([0, 1, 6], (0, 0, 1, 1)),     # Wrong total.
        ):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                decode_creep_mask({"width": 3, "height": 2, "counts": counts}, box)
        with self.assertRaises(ValueError):
            creep_components({"not-a-kind": np.ones((2, 3), dtype=np.bool_)}, 3, 2)
        with self.assertRaises(ValueError):
            creep_components({"red": np.ones((2, 3), dtype=np.uint8)}, 3, 2)

    def test_creeps_recompute_components_and_tight_box_in_model_grid(self):
        background = np.zeros((960, 1708, 3), dtype=np.uint8)
        final = background.copy()
        final[0, [0, 3], 0] = 4
        native, model = ablation_masks(_bgra(final), _bgra(background), 1708, 960)
        raw_creeps = creep_components({"red": native}, 1708, 960)
        model_creeps = creep_components({"red": model}, 854, 480)
        self.assertEqual([row["box_px"] for row in raw_creeps], [(0, 0, 1, 1), (3, 0, 4, 1)])
        self.assertEqual([row["box_px"] for row in model_creeps], [(0, 0, 2, 1)])
        self.assertEqual(model_creeps[0]["mask"], {"width": 854, "height": 480, "counts": [0, 2, 854 * 480 - 2]})


class _DatasetCropTests(unittest.TestCase):
    """Reconstruct index rows from separately bound parent geometry."""

    @classmethod
    def setUpClass(cls):
        y, x = np.indices((480, 854))
        cls.frame = np.stack((x % 256, y % 256, (x + y * 4) % 256), axis=-1).astype(np.uint8)
        cls.rgb = cls.frame.tobytes()

    def test_hud_crops_exact_existing_layout_and_passive_remapping(self):
        expected = hud_crop_index("frame-a", "pocket", "pocket_slot_3")
        persisted = json.loads(json.dumps(expected))
        self.assertEqual(expected["subject"], "480p-v1/pocket/pocket_slot_3")
        self.assertEqual(expected["parent_task"], "TG-2C-POCKET")
        self.assertEqual(expected["selectors"]["display_slot"], 3)
        self.assertEqual(restore_crop(self.rgb, persisted, expected=expected), self.frame[350:392, 781:826].tobytes())
        narrow = hud_crop_index(
            "frame-a", "passive_items", "passive_item_6", player_character_id=21, visible_grid="grid_2x4",
        )
        wide = hud_crop_index(
            "frame-a", "passive_items", "passive_item_6", player_character_id=21, visible_grid="grid_2x6",
        )
        self.assertEqual(narrow["source_px"], [116, 114, 148, 146])
        self.assertEqual(narrow["selectors"]["display_slot"], 4)
        self.assertEqual(wide["selectors"]["display_slot"], 6)
        self.assertEqual(hud_crop_index("frame-a", "boss_health_bar", boss_hp_on_bottom=False)["source_px"],
                         [285, 26, 547, 66])
        for arguments in (
            {"player_character_id": 21},
            {"player_character_id": 25, "visible_grid": "grid_2x4"},
            {"player_character_id": 21, "visible_grid": "grid_2x5"},
        ):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                hud_crop_index("frame-a", "passive_items", **arguments)
        with self.assertRaises(ValueError):
            hud_crop_index("frame-a", "passive_items", "passive_item_4",
                           player_character_id=21, visible_grid="grid_2x4")
        with self.assertRaises(ValueError):
            hud_crop_index("frame-a", "boss_health_bar", boss_hp_on_bottom=0)

    def test_world_letterbox_exact_fractional_edges_and_invertible_affine(self):
        frame = np.full_like(self.frame, 20)
        policy = WorldCropPolicy("expert-v1", (0, 0, 0, 0), (3, 3), (100, 100, 100))
        index = world_crop_index("frame-a", "target-1", "pedestal_item", (5, 7, 7, 8), policy)
        result = np.frombuffer(restore_crop(frame.tobytes(), index, expected=index), dtype=np.uint8).reshape(3, 3, 3)
        self.assertEqual(result[:, 1, 0].tolist(), [80, 20, 80])
        self.assertEqual(index["parent_task"], "TG-B-WORLD")
        self.assertEqual(index["source_on_canvas_px"], [[0, 1], [3, 4], [3, 1], [9, 4]])
        forward, inverse = index["frame_to_crop"], index["crop_to_frame"]
        for axis, value in enumerate((Fraction(51, 10), Fraction(77, 10))):
            local = value * Fraction(*forward["scale"]) + Fraction(*forward["offset"][axis])
            restored = local * Fraction(*inverse["scale"]) + Fraction(*inverse["offset"][axis])
            self.assertEqual(restored, value)

    def test_world_margin_outside_frame_and_geometry_tampering(self):
        policy = WorldCropPolicy("expert-v1", (1, 1, 0, 0), (2, 2), (11, 12, 13))
        expected = world_crop_index("frame-a", "target-1", "enemy", (0, 0, 1, 1), policy)
        restored = restore_crop(self.rgb, expected, expected=expected)
        self.assertEqual(restored, bytes((11, 12, 13)) * 3 + self.frame[0, 0].tobytes())
        self.assertEqual(expected["source_on_canvas_px"], [[1, 1], [1, 1], [2, 1], [2, 1]])
        for field, value in (
            ("frame_uid", "frame-b"), ("subject", "target-2"), ("route", "boss"),
            ("crop_version", "invented"), ("source_px", [0, 0, 2, 1]),
            ("source_px", [0, 0, True, 1]), ("roi_px", [0, 0, 1, 1]),
            ("crop_to_frame", {"scale": [1, 1], "offset": [[0, 1], [0, 1]]}),
        ):
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, "authoritative"):
                restore_crop(self.rgb, expected | {field: value}, expected=expected)
        with self.assertRaises(ValueError):
            world_crop_index("frame-a", "target-1", "creeps", (0, 0, 1, 1), policy)
        with self.assertRaises(ValueError):
            world_crop_index("frame-a", "target-1", "enemy", (0, 0, 855, 1), policy)
        with self.assertRaises(ValueError):
            WorldCropPolicy("expert-v1", (0, 0, 0, 0), (True, 2))
