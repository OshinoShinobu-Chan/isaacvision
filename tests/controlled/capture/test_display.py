"""X11 isolation and cleanup for concurrent Mesa restores and Wine games."""

import os
import subprocess
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

from isaacvision.controlled.capture import display, graphics
from isaacvision.controlled.replay import backend


class _DisplayTests(unittest.TestCase):
    def test_display_number_and_terminator_can_arrive_in_separate_writes(self):
        # This Xvfb writes the decimal display number and newline separately.
        with (patch.object(display, "_authorize") as auth, patch("subprocess.Popen") as launch,
              patch("select.select", return_value=([1], [], [])) as wait,
              patch("os.read", side_effect=[b"1", b"2", b"\n"])):
            launch.return_value.poll.return_value = None
            with display.server({}) as (proc, env):
                self.assertEqual(env["DISPLAY"], ":12")
                self.assertEqual(auth.call_args.args[1], ":12")
                self.assertEqual(wait.call_count, 3)
            proc.terminate.assert_called_once()
            proc.stdout.close.assert_called_once()

    def test_display_partial_line_cannot_extend_startup_or_authorize_a_client(self):
        for chunks, error in (([b"123", b""], RuntimeError), ([b"123"], TimeoutError),
                              ([b"012\n"], RuntimeError), ([b"5\n4"], RuntimeError),
                              ([b"123456"], RuntimeError)):
            ready = [([1], [], [])] * len(chunks)
            with (self.subTest(chunks=chunks), patch.object(display, "_authorize") as auth,
                  patch("subprocess.Popen") as launch,
                  patch("select.select", side_effect=[*ready, ([], [], [])]),
                  patch("os.read", side_effect=chunks)):
                launch.return_value.poll.return_value = None
                with self.assertRaisesRegex(error, "Xvfb"), display.server({}):
                    self.fail("missing or invalid display line was accepted")
                auth.assert_called_once()
                launch.return_value.terminate.assert_called_once()

    def test_server_startup_failure_blocks_both_render_paths(self):
        for render in (lambda: graphics.replay(b"test", Path(".")),
                       lambda: self.enterContext(backend._worker(Path("."), b"test"))):
            with (self.subTest(render=render), patch("subprocess.run") as run,
                  patch("subprocess.Popen") as launch, patch("select.select", return_value=([], [], []))):
                proc = launch.return_value
                proc.poll.return_value = None
                with self.assertRaisesRegex(TimeoutError, "Xvfb"):
                    render()
                self.assertEqual(launch.call_count, 1)
                self.assertIn("-displayfd", launch.call_args.args[0])
                self.assertTrue(all(c.args[0][0] == "xauth" for c in run.call_args_list))
                proc.terminate.assert_called_once()
                proc.wait.assert_called_once()
                proc.stdout.close.assert_called_once()

    @unittest.skipUnless(os.environ.get("IV_TEST_WINE"), "requires local Xvfb and xdotool")
    def test_sixteen_simultaneous_restores_receive_independent_live_displays(self):
        barrier = Barrier(16, timeout=20)

        def use_display(i):
            with display.server(display.mesa_environment()) as (server, env):
                barrier.wait()
                status = subprocess.check_output(["xdotool", "getdisplaygeometry"], env=env, timeout=10)
                self.assertEqual(status.strip(), b"854 480")
                self.assertIsNone(server.poll())
                auth = Path(env["XAUTHORITY"])
                self.assertTrue(auth.is_file())
                self.assertEqual(auth.stat().st_mode & 0o077, 0)
                barrier.wait()
            self.assertIsNotNone(server.returncode)
            self.assertFalse(auth.exists())
            return env["DISPLAY"], auth

        with ThreadPoolExecutor(16) as pool:
            servers = list(pool.map(use_display, range(16)))
        self.assertEqual(len({s for s, _ in servers}), 16)
        self.assertEqual(len({a for _, a in servers}), 16)
