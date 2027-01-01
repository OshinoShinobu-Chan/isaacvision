"""Synthetic terminal-packet regressions for the Gymnasium adapter."""

import unittest
from unittest.mock import patch

import numpy as np

from tests.gym.env.test_core import _EnvironmentTestCase


class _TerminalTests(_EnvironmentTestCase):
    """Exercise terminal packets without relying on game death behavior."""

    control = "keyboard"

    def _assert_invalid_end(self, *, run_delta=0, step_delta=0, reason="death", extra_field=False):
        self.env.reset(seed=7)
        state = self.env.get_state()
        old_frame = self.env.observe()
        read = self.env._read
        packet = [
            "END",
            str(state["run"] + run_delta),
            str(state["step"] + 1 + step_delta),
            reason,
        ]
        if extra_field:
            packet.append("unexpected")

        def substitute_once():
            read()  # Keep the real fake peer in lockstep and drain its response.
            return packet

        with patch.object(self.env, "_read", side_effect=substitute_once):
            frame, _, terminated, truncated, info = self.env.step(1)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertFalse(info["valid"])
        np.testing.assert_array_equal(frame, old_frame)
        self.assertTrue(self.window.closed)

    def _assert_natural_end(self, reason):
        self.env.reset(seed=7)
        run = self.env.get_state()["run"]
        step = self.env.get_state()["step"] + 1
        old_frame = self.env.observe()
        rows = []

        class Sink:
            def append(self, row, rgb):
                rows.append((row, rgb))

        self.env._recorder = Sink()
        read = self.env._read

        def substitute_once():
            read()
            return ["END", str(run), str(step), reason]

        with patch.object(self.env, "_read", side_effect=substitute_once):
            frame, reward, terminated, truncated, info = self.env.step(1)

        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(reward, 0.0)
        self.assertEqual(info["reason"], reason)
        self.assertFalse(info["valid"])
        self.assertFalse(info["paired"])
        np.testing.assert_array_equal(frame, old_frame)
        np.testing.assert_array_equal(self.env.observe(), old_frame)
        self.assertEqual([row["kind"] for row, _ in rows], ["close"])
        self.assertIsNone(rows[0][1])
        self.assertEqual(self.window.mask, 0)

        _, reset = self.env.reset(seed=8)
        self.assertEqual(reset["state"]["run"], run + 1)
        self.assertEqual(reset["state"]["step"], 0)
        self.assertEqual(self.window.mask, 0)
        self.assertTrue(self.env.step(0)[4]["valid"])

    def test_matching_death_terminates_and_reset_works(self):
        self._assert_natural_end("death")

    def test_matching_ending_terminates_and_reset_works(self):
        self._assert_natural_end("ending")

    def test_wrong_run_is_not_natural_termination(self):
        self._assert_invalid_end(run_delta=1)

    def test_wrong_step_is_not_natural_termination(self):
        self._assert_invalid_end(step_delta=1)

    def test_wrong_reason_is_not_natural_termination(self):
        self._assert_invalid_end(reason="unknown")

    def test_unexpected_end_shape_is_not_natural_termination(self):
        self._assert_invalid_end(extra_field=True)

    def _assert_interrupted(self, response):
        self.env.reset(seed=7)
        old_frame = self.env.observe()
        read = self.env._read

        def substitute_once():
            read()
            if isinstance(response, OSError):
                raise response
            return response

        with patch.object(self.env, "_read", side_effect=substitute_once):
            frame, _, terminated, truncated, info = self.env.step(1)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertFalse(info["valid"])
        np.testing.assert_array_equal(frame, old_frame)
        self.assertTrue(self.window.closed)

    def test_stop_is_not_natural_termination(self):
        self._assert_interrupted(["STOP"])

    def test_disconnect_is_not_natural_termination(self):
        self._assert_interrupted(OSError("synthetic disconnect"))

    def test_death_animation_releases_keys_and_waits_for_the_native_end(self):
        _, start = self.env.reset(seed=7)
        old_frame = self.env.observe()
        invoke = self.peer.invoke
        held = []

        def simulate_death(event, *args):
            if event != 1 or self.peer.frame != start["state"]["tick"] + 1 or held:
                return invoke(event, *args)
            self.peer.dead = True
            invoke(1, None)
            held.append(self.window.mask)
            for _ in range(3):
                invoke(2, None)
                invoke(2, None)
                self.peer.frame += 1
                invoke(1, None)
            invoke(16, None, True)
            self.peer.dead = False

        self.peer.invoke = simulate_death
        frame, _, terminated, truncated, info = self.env.step(24)
        self.assertTrue(terminated, info)
        self.assertFalse(truncated)
        self.assertEqual(info["reason"], "death")
        self.assertFalse(info["valid"])
        self.assertEqual(held, [0])
        self.assertEqual(self.window.draws, [start["state"]["present"]])
        np.testing.assert_array_equal(frame, old_frame)
        with self.assertRaisesRegex(RuntimeError, "reset"):
            self.env.step(0)
        _, reset = self.env.reset(seed=8)
        self.assertEqual(reset["state"]["run"], start["state"]["run"] + 1)
        self.assertTrue(self.env.step(24)[4]["valid"])

    def test_revival_without_a_verified_end_is_never_labelled_a_death(self):
        self.env.reset(seed=7)
        invoke = self.peer.invoke

        def resume_without_end(event, *args):
            if event != 1:
                return invoke(event, *args)
            self.peer.dead = True
            invoke(1, None)
            self.peer.dead = False
            invoke(1, None)

        self.peer.invoke = resume_without_end
        _, _, terminated, truncated, info = self.env.step(24)
        self.assertFalse(terminated)
        self.assertTrue(truncated, info)
        self.assertIn("revival", info["reason"])
        self.assertEqual(self.window.mask, 0)

    def test_foreign_death_notice_does_not_release_an_acknowledgement(self):
        self.env.reset(seed=7)
        read = self.env._read

        def substitute_once():
            read()
            return ["DYING", "1", "1", "31"]

        with (
            patch.object(self.env, "_read", side_effect=substitute_once),
            patch.object(self.env, "_send", wraps=self.env._send) as send,
        ):
            _, _, terminated, truncated, info = self.env.step(1)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertIn("death notice", info["reason"])
        self.assertEqual(send.call_count, 1)
        self.assertEqual(self.window.mask, 0)


if __name__ == "__main__":
    unittest.main()
