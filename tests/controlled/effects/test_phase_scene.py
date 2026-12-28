import unittest
from unittest.mock import patch

import numpy as np

from isaacvision.controlled import io
from isaacvision.controlled.effects import bomb_absence, bomb_floor, bomb_phases
from isaacvision.controlled.replay import validation
from isaacvision.dataset.replay import ReplayError


class _AbsenceEvidence(unittest.TestCase):
    def test_clear_controls_are_pinned_and_do_not_alias_any_obscured_box(self):
        raw = io.read(bomb_floor._TABLE, 8192)
        self.assertEqual(io.digest(raw), "fc9ca20ed71429b38e07dc0e73a2ee732ec5e4a32109f6d5a0439b0196ecda73")
        stacks = list(bomb_phases.body_stacks())
        self.assertEqual(len(stacks), 115)
        allowed = {entry["stack"]: tuple(entry["box"]) for entry in map(io.decode, raw.splitlines())}
        self.assertEqual(len(allowed), 12)
        for key, pose in stacks:
            self.assertEqual(bomb_floor.expected_stack(pose.body.box), key if key in allowed else None)
        with (patch.object(bomb_floor, "read", return_value=raw + b"\n"),
              self.assertRaisesRegex(ReplayError, "AL-SYS-02")):
            bomb_floor._controls.__wrapped__()
        duplicate = next(p for k, p in stacks if k in allowed)
        with (patch.object(bomb_phases, "body_stacks", return_value=[*stacks, ("0" * 64, duplicate)]),
              self.assertRaisesRegex(ReplayError, "ambiguous")):
            bomb_floor._controls.__wrapped__()

    def test_calibration_is_complete_and_pinned_to_audited_bytes(self):
        raw = io.read(bomb_absence._TABLE, 16 << 10)
        self.assertEqual(io.digest(raw), "880b73555656503de5047499d1a0437e49f0614258d737d96a823b0254357634")
        stacks, shadows_by_origin = bomb_absence._calibration(raw)
        self.assertEqual(len(stacks), 19)
        self.assertEqual(len(shadows_by_origin), 19)
        for pose in stacks.values():
            variant = pose.origin[0]
            self.assertEqual(bool(pose.body), variant in (3, 4))
            self.assertEqual(bool(pose.halo), variant == 8)
            self.assertEqual(shadows_by_origin[pose.origin], pose.shadow)
        with self.assertRaisesRegex(ReplayError, "AL-SYS-02"):
            bomb_absence._calibration(raw + b"\n")

    def test_broken_or_inconsistent_effect_masks_cannot_prove_absence(self):
        empty = np.zeros((480, 854), bool)
        self.assertIs(validation.effect_mask((empty, empty), "effect"), empty)
        for bad in (None, empty, (empty,), [empty, empty], (empty.T, empty.T), (empty, ~empty),
                    (empty, empty.astype(np.uint8))):
            with self.assertRaisesRegex(ReplayError, "AL-RPL-03"):
                validation.effect_mask(bad, "effect")
