"""Exercise the diagnostic recorder with the real Lua pause/resume callbacks."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from isaacvision.gym.bridge.actions import ESC
from isaacvision.gym.diagnostics.replay import Recorder, frames
from tests.gym.env.test_core import _EnvironmentTestCase


class ReplayEnvironmentTests(_EnvironmentTestCase):
    def test_pause_is_recorded_without_its_menu_image(self):
        path = Path(self.enterContext(TemporaryDirectory())) / "trace"
        metadata = {"training_eligible": False}
        with Recorder(path, metadata, max_bytes=2**20) as recorder:
            self.env._recorder = recorder
            self.window.image.fill(1)
            reset_frame, reset = self.env.reset(seed=123)

            self.window.image.fill(2)
            menu_frame, _, ended, truncated, pause = self.env.step(ESC)
            self.assertFalse(ended or truncated, pause)
            self.assertTrue(pause["valid"], pause)
            self.assertIs(pause["paused"], True)
            self.assertEqual(pause["transition"], "pause")
            self.assertEqual(pause["state"]["tick"], reset["state"]["tick"])
            np.testing.assert_array_equal(menu_frame, self.window.image)

            self.window.image.fill(3)
            resume_frame, _, ended, truncated, resume = self.env.step(ESC)
            self.assertFalse(ended or truncated, resume)
            self.assertTrue(resume["valid"], resume)
            self.assertEqual(resume["transition"], "resume")
            self.assertIs(resume["paused"], False)

            self.window.image.fill(4)
            gameplay_frame, _, ended, truncated, gameplay = self.env.step(0)
            self.assertFalse(ended or truncated, gameplay)
            self.assertTrue(gameplay["valid"], gameplay)
            self.env.close()

        rows = list(frames(path))
        self.assertEqual([row for row, _ in rows[:4]], [reset, pause, resume, gameplay])
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows[4][0]["kind"], "close")
        self.assertIsNone(rows[4][1])
        self.assertIsNone(rows[1][1])
        for index, expected in ((0, reset_frame), (2, resume_frame), (3, gameplay_frame)):
            np.testing.assert_array_equal(rows[index][1], expected)
        self.assertEqual(
            sorted(image.name for image in (path / "rgb").iterdir()),
            ["000000.png", "000002.png", "000003.png"],
        )
