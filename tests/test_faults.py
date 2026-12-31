"""Focused safety checks for local fault acceptance orchestration."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from isaacvision import faults


class FaultAcceptanceTests(unittest.TestCase):
    def test_existing_output_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "existing"
            output.mkdir()
            with self.assertRaises(FileExistsError):
                faults.run("wine", output)
            self.assertEqual(list(output.iterdir()), [])

    def test_short_timeout_requires_post_dispatch_truncation(self):
        class Fake:
            def __init__(self):
                self._timeout = 15
                self._closed = False
                self.dispatched = None

            def _read(self):
                self.timeout_seen = self._timeout
                raise TimeoutError("injected")

            def step(self, action):
                self.dispatched = action
                try:
                    self._read()
                except TimeoutError as exc:
                    self._closed = True
                    return None, 0, False, True, {
                        "kind": "fault", "reason": str(exc), "dispatched": self.dispatched,
                    }
                raise AssertionError("read unexpectedly succeeded")

        env = Fake()
        outcome, reason = faults._inject(env, "short_timeout")
        self.assertEqual(outcome, "dispatched_then_timed_out")
        self.assertEqual(reason, "injected")
        self.assertEqual(env.dispatched, 24)
        self.assertEqual(env.timeout_seen, 1e-6)
        self.assertTrue(env._closed)

    def test_short_timeout_rejects_missing_dispatch(self):
        class Fake:
            _timeout = 15
            _closed = True

            def _read(self):
                return None

            def step(self, action):
                self._read()
                return None, 0, False, True, {"kind": "fault", "reason": "timeout"}

        with self.assertRaises(AssertionError):
            faults._inject(Fake(), "short_timeout")

    def test_takeover_rejects_followup_control(self):
        class Fake:
            def takeover(self):
                self.closed = True

            def step(self, action):
                raise RuntimeError("closed")

        env = Fake()
        self.assertEqual(faults._inject(env, "takeover")[0], "rejected_after_takeover")
        self.assertTrue(env.closed)

    def test_cli_requires_explicit_authorization(self):
        with patch.object(faults, "run") as run:
            with self.assertRaises(SystemExit) as raised:
                faults.main(["--wine", "/usr/bin/wine", "--output", "/tmp/no"])
            self.assertEqual(raised.exception.code, 2)
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
