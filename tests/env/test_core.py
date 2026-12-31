"""Lockstep regression tests with Lua 5.3 callbacks and a fake game/window.

These tests exercise the bridge protocol only; they do not launch Isaac or infer
game behavior. The Lua side receives explicitly controlled callback events.
"""

import socket
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from lupa.lua53 import LuaRuntime

from isaacvision.bridge.protocol import game_seed
from isaacvision.env import IsaacEnv

INSTANCE = "0123456789abcdef0123456789abcdef"


class _FakeWindow:
    def __init__(self):
        self.closed = False
        self.focused = True
        self.width, self.height = 613, 347
        self.image = np.zeros((self.height, self.width, 3), dtype=np.uint8)

    def release(self):
        pass

    def check(self):
        if self.closed or not self.focused:
            raise OSError("fake window unavailable")

    def read_rgb(self):
        return self.image.copy()

    def apply(self, mask):
        pass

    def close(self):
        self.closed = True


class _LuaPeer:
    """Run the actual mod with an in-memory LuaSocket facade over a socketpair."""

    def __init__(self):
        self.client, self.peer = socket.socketpair()
        self.lua = LuaRuntime(unpack_returned_tuples=True)
        self.client.settimeout(3)
        self.restart = False
        self.buttons = range(8)
        self.errors = []
        self.delta = 1
        self.interpolated = []
        self.frame = 30
        self.stopped = False
        self.game = self.lua.eval("""{
          GetNumPlayers=function() return 1 end, IsPaused=function() return false end,
          GetFrameCount=function() return 30 end,
          GetSeeds=function() return {GetStartSeedString=function() return SEED end} end,
          GetLevel=function() return {GetStage=function() return 1 end,
            GetCurrentRoomIndex=function() return 0 end} end,
          GetRoom=function() return {IsClear=function() return false end} end
        }""")
        self.lua.globals().SEED = game_seed(1)
        self.game.GetFrameCount = lambda _: self.frame
        player = self.lua.eval("""{
          Position={X=1,Y=2}, Velocity={X=0,Y=0}, ControllerIndex=0,
          AreControlsEnabled=function() return true end, GetPlayerType=function() return 0 end,
          GetHearts=function() return 6 end, GetSoulHearts=function() return 0 end,
          GetFireDirection=function() return -1 end
        }""")
        self.player = player
        self.lua.globals().Game = self.lua.table()
        self.lua.globals().Game_0 = lambda: self.game
        self.lua.globals().Isaac = self.lua.table()
        self.lua.globals().Isaac.GetPlayer = lambda _: player
        self.lua.globals().Isaac.ExecuteCommand = self.execute
        self.lua.globals().Isaac.DebugString = self.errors.append
        self.lua.globals().Isaac.SetBuiltInCallbackState = lambda *_: None
        self.lua.globals().GetPtrHash = lambda _: 7
        self.lua.globals().RegisterMod = None

        class _Tcp:
            def settimeout(_, *args):
                pass

            def connect(_, *args):
                return True

            def setoption(_, *args):
                pass

            def send(_, data):
                self.client.sendall(data.encode("ascii"))
                return len(data)

            def receive(_, count):
                data = self.client.recv(count)
                return data.decode("ascii") if data else None

            def close(_):
                self.stopped = True
                self.client.close()

        sockmod = self.lua.table()
        sockmod.tcp = _Tcp
        self.lua.globals().SOCKET_MODULE = sockmod
        self.lua.execute("package.preload['socket.core'] = function() return SOCKET_MODULE end")
        self.lua.globals().os.getenv = lambda key: {
            "ISAAC_RL_PORT": "4321",
            "IV_INSTANCE": INSTANCE,
            "IV_CONTROL": "mod",
            "IV_ISOLATED_BOOTSTRAP": "1",
            "IV_CONNECT_TIMEOUT": "2",
            "IV_IDLE_TIMEOUT": "12.5",
        }.get(key)
        mod = Path(__file__).resolve().parents[2] / "mod/main.lua"
        self.lua.execute(mod.read_text(encoding="utf-8"))
        if self.errors == ["[IV1] LuaSocket ready"]:
            self.errors.clear()
        self.invoke = self.lua.globals()._RunCallback

    def execute(self, command):
        self.lua.globals().SEED = command[5:]
        self.restart = True

    def run(self):
        try:
            self.invoke(15, None, False)
            while not self.stopped:
                self.invoke(1, None)
                self.invoke(2, None)
                if self.restart:
                    self.restart = False
                    self.frame = 30
                    self.invoke(15, None, False)
                    continue
                for button in self.buttons:
                    value = self.invoke(13, None, self.player, 2, button)
                    if button == 1:
                        self.interpolated.append(value)
                self.invoke(2, None)
                self.frame += self.delta
                for button in self.buttons:
                    self.invoke(13, None, self.player, 0, button)
                    self.invoke(13, None, self.player, 2, button)
        except (OSError, RuntimeError) as exc:
            self.errors.append(str(exc))
        finally:
            self.client.close()

    def close(self):
        self.peer.close()
        self.client.close()


class _EnvironmentIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.peer = _LuaPeer()
        self.window = _FakeWindow()
        self.env = IsaacEnv(
            self.window, self.peer.peer, INSTANCE, control="mod", allowed=(0, 1, 16, 24), timeout=2
        )
        self.worker = threading.Thread(target=self.peer.run)
        self.worker.start()
        self.addCleanup(self.finish)

    def finish(self):
        self.env.close()
        self.worker.join(timeout=4)
        self.peer.close()
        self.assertFalse(self.worker.is_alive())
        self.assertEqual(self.peer.errors, [])

    def test_two_seed_resets_and_lua_eight_direction_queries(self):
        rgb, first = self.env.reset(seed=123)
        self.assertEqual(self.env.observation_space.shape, (347, 613, 3))
        self.assertTrue(self.env.observation_space.contains(rgb))
        self.assertEqual(first["seed"], game_seed(123))
        self.assertEqual(self.env.get_state()["queried"], 0)
        self.assertEqual(self.peer.frame, 30)
        self.env.observe()[:] = 42
        self.assertFalse(self.env.observe().any())
        for tick, code in enumerate([24, 24, 0, 1, 16], 31):
            image, _, ended, truncated, info = self.env.step(code)
            self.assertTrue(self.env.observation_space.contains(image))
            self.assertFalse(ended or truncated)
            self.assertTrue(info["valid"], info)
            self.assertEqual(self.peer.frame, tick)
            self.assertEqual(info["received"], code)
            self.assertEqual(info["state"]["queried"], 255)
            self.assertEqual(info["state"]["input_tick"], tick)
            self.assertEqual(info["state"]["pressed_queried"], 255)
            self.assertEqual(info["state"]["pressed_received"], code)
            times = [
                info[k]
                for k in (
                    "source_ready_ns",
                    "selected_ns",
                    "dispatched_ns",
                    "response_ns",
                    "ready_ns",
                )
            ]
            self.assertEqual(times, sorted(times))
        self.assertEqual(self.peer.interpolated[:5], [0, 1, 1, 0, 0])
        _, second = self.env.reset(seed=456)
        self.assertEqual(second["seed"], game_seed(456))
        self.assertEqual(self.peer.frame, 30)
        self.assertEqual(self.env.get_state()["queried"], 0)

    def test_unverified_and_malformed_actions_do_not_advance(self):
        self.env.reset(seed=123)
        for code in (2, 5, 512):
            with self.assertRaises(ValueError):
                self.env.step(code)
        self.assertEqual(self.env.step(0)[4]["state"]["tick"], 31)

    def test_wrong_client_size_is_never_resampled_into_an_observation(self):
        first, _ = self.env.reset(seed=1)
        self.window.image = self.window.image[:-1]
        frame, _, terminated, truncated, info = self.env.step(0)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertFalse(info["valid"])
        self.assertTrue(self.window.closed)
        np.testing.assert_array_equal(frame, first)

    def test_incomplete_queries_and_dropped_tick_quarantined(self):
        self.peer.buttons = range(6)
        self.peer.delta = 2
        self.env.reset(seed=1)
        info = self.env.step(0)[4]
        self.assertFalse(info["paired"])
        self.assertFalse(info["valid"])
        self.assertEqual(info["dropped"], 1)
        self.assertEqual(info["state"]["queried"], 0xAF)  # WASD + left/right arrow
        self.assertTrue(info["truncated"])
        with self.assertRaises(RuntimeError):
            self.env.step(0)

    def test_lost_foreground_invalidates_the_session(self):
        self.env.reset(seed=1)
        self.window.focused = False
        self.assertTrue(self.env.step(1)[3])
        self.assertTrue(self.window.closed)
        with self.assertRaises(RuntimeError):
            self.env.reset(seed=1)

    def test_invalid_frame_keeps_truncation_if_window_close_fails(self):
        self.peer.delta = 2
        self.env.reset(seed=1)
        with patch.object(self.window, "close", side_effect=OSError("X connection lost")):
            _, _, _, truncated, info = self.env.step(0)
        self.assertTrue(truncated)
        self.assertEqual(info["reason"], "unpaired")
        self.assertEqual(info["close_error"], "X connection lost")
        with self.assertRaises(RuntimeError):
            self.env.step(0)

    def test_takeover_ends_control_until_a_new_session(self):
        self.env.reset(seed=1)
        self.env.step(24)
        self.env.takeover()
        self.assertTrue(self.window.closed)
        with self.assertRaises(RuntimeError):
            self.env.step(0)
        with self.assertRaises(RuntimeError):
            self.env.reset(seed=1)

    def test_trace_keeps_last_frame_and_closes_each_segment(self):
        rows = []
        self.env._recorder = type("Sink", (), {"append": lambda _, row, rgb: rows.append(row)})()
        self.env.reset(seed=1)
        self.env.step(24)
        self.env.reset(seed=1)
        self.env.close()
        self.env.close()
        self.assertEqual([r["kind"] for r in rows], ["reset", "step", "close", "reset", "close"])
        self.assertEqual([r["reason"] for r in rows if r["kind"] == "close"], ["reset", "closed"])
        self.assertEqual(rows[2]["source_ready_ns"], rows[1]["ready_ns"])
        self.assertNotEqual(rows[0]["segment"], rows[3]["segment"])
        self.assertEqual(rows[-1]["segment"], rows[3]["segment"])

    def test_timed_out_read_is_identified_and_is_the_final_event(self):
        rows = []
        self.env._recorder = type("Sink", (), {"append": lambda _, row, rgb: rows.append(row)})()
        self.env.reset(seed=1)
        read = self.env._read

        def timeout():
            read()  # Simulate a result reaching the adapter after its deadline.
            raise TimeoutError("injected after dispatch")

        self.env._read = timeout
        self.assertTrue(self.env.step(24)[3])
        self.assertEqual([r["kind"] for r in rows], ["reset", "fault"])
        self.assertEqual(rows[-1]["error_type"], "TimeoutError")
        self.assertEqual(rows[-1]["segment"], rows[0]["segment"])
        self.assertTrue(self.window.closed)

    def test_disconnect_during_reset_closes_the_window_and_records_a_fault(self):
        rows = []
        self.env._recorder = type("Sink", (), {"append": lambda _, row, rgb: rows.append(row)})()
        self.env.reset(seed=1)
        self.peer.peer.shutdown(socket.SHUT_RDWR)
        with self.assertRaises(OSError):
            self.env.reset(seed=1)
        self.assertTrue(self.window.closed)
        self.assertEqual(rows[-1]["kind"], "fault")
        self.assertEqual(rows[-1]["phase"], "reset")


if __name__ == "__main__":
    unittest.main()
