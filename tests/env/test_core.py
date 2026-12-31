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

from isaacvision.bridge.actions import CTRL, ESC, FUNCTION_MASK, SPACE, E, Q
from isaacvision.bridge.protocol import game_seed
from isaacvision.env import IsaacEnv

INSTANCE = "0123456789abcdef0123456789abcdef"
PAUSE_RENDERS = 3
COMBINATION = 24 | FUNCTION_MASK
# J835 function actions are bomb (E), active (Space), pocket (Q), drop (Ctrl).
BUTTON_BITS = dict(enumerate((2, 8, 1, 4, 32, 128, 16, 64, E, SPACE, Q, CTRL)))
BUTTON_BITS[15] = ESC
FUNCTION_QUERIES = ((8, 1), (9, 0), (9, 1), (10, 1), (11, 1), (11, 0))


class _FakeWindow:
    def __init__(self):
        self.closed = False
        self.focused = True
        self.mask = 0
        self.escape_events = []
        self.width, self.height = 613, 347
        self.image = np.zeros((self.height, self.width, 3), dtype=np.uint8)

    def release(self):
        if self.mask == ESC:
            self.escape_events.append(("release", ESC))
        self.mask = 0

    def check(self):
        if self.closed or not self.focused:
            raise OSError("fake window unavailable")

    def read_rgb(self):
        return self.image.copy()

    def apply(self, mask):
        if mask == ESC:
            self.escape_events.append(("apply", ESC))
        self.mask = mask

    def close(self):
        self.release()
        self.closed = True


class _LuaPeer:
    """Run the actual mod with an in-memory LuaSocket facade over a socketpair."""

    def __init__(self, window, control):
        self.client, self.peer = socket.socketpair()
        self.lua = LuaRuntime(unpack_returned_tuples=True)
        self.client.settimeout(3)
        self.window = window
        self.restart = False
        self.buttons = range(8)
        self.animation = False
        self.item_frames = set()
        self.frozen = {}
        self.query_menu = True
        self.bomb_ready = True
        self.errors = []
        self.delta = 1
        self.interpolated = []
        self.interpolated_triggers = []
        self.logical_triggers = []
        self.map_queries = []
        self.frame = 30
        self.stopped = False
        self.paused = False
        self.previous_input = self.sampled_input = 0
        self.game = self.lua.eval("""{
          GetNumPlayers=function() return 1 end,
          GetSeeds=function() return {GetStartSeedString=function() return SEED end} end,
          GetLevel=function() return {GetStage=function() return 1 end,
            GetCurrentRoomIndex=function() return 0 end} end,
          GetRoom=function() return {IsClear=function() return false end} end
        }""")
        self.lua.globals().SEED = game_seed(1)
        self.game.GetFrameCount = lambda _: self.frame
        self.game.IsPaused = lambda _: self.paused
        player = self.lua.eval("""{
          Position={X=1,Y=2}, Velocity={X=0,Y=0}, ControllerIndex=0,
          AreControlsEnabled=function() return true end, GetPlayerType=function() return 0 end,
          GetHearts=function() return 6 end, GetSoulHearts=function() return 0 end,
          GetFireDirection=function() return -1 end, GetNumBombs=function() return 3 end,
          GetActiveItem=function(_, slot) if slot == 0 then return 33 end end,
          GetActiveCharge=function(_, slot) if slot == 0 then return 4 end end,
          GetCard=function(_, slot) if slot == 0 then return 2 end end,
          GetPill=function(_, slot) if slot == 0 then return 0 end end
        }""")
        self.player = player
        player.IsExtraAnimationFinished = lambda _: not self.animation
        self.lua.globals().Game = self.lua.table()
        self.lua.globals().Game_0 = lambda: self.game
        self.lua.globals().Isaac = self.lua.table()
        self.lua.globals().Isaac.GetPlayer = lambda _: player
        self.lua.globals().Isaac.ExecuteCommand = self.execute
        self.lua.globals().Isaac.DebugString = self.errors.append
        self.lua.globals().Isaac.SetBuiltInCallbackState = lambda *_: None
        self.lua.globals().GetPtrHash = lambda _: 7
        self.lua.globals().RegisterMod = None
        input_api = self.lua.table()
        input_api.IsActionPressed = self.is_pressed
        input_api.IsActionTriggered = self.is_triggered
        input_api.GetActionValue = lambda button, controller: int(
            self.is_pressed(button, controller)
        )
        self.lua.globals().Input = input_api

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
            "IV_CONTROL": control,
            "IV_ISOLATED_BOOTSTRAP": "1",
            "IV_CONNECT_TIMEOUT": "2",
            "IV_IDLE_TIMEOUT": "12.5",
            "IV_PAUSE_RENDERS": str(PAUSE_RENDERS),
        }.get(key)
        mod = Path(__file__).resolve().parents[2] / "mod/main.lua"
        self.lua.execute(mod.read_text(encoding="utf-8"))
        if self.errors == ["[IV2] LuaSocket ready"]:
            self.errors.clear()
        self.invoke = self.lua.globals()._RunCallback

    def execute(self, command):
        self.lua.globals().SEED = command[5:]
        self.restart = True

    def sample_input(self):
        self.previous_input, self.sampled_input = self.sampled_input, self.window.mask

    def is_pressed(self, button, controller):
        return controller == 0 and bool(self.sampled_input & BUTTON_BITS.get(button, 0))

    def is_triggered(self, button, controller):
        bit = BUTTON_BITS.get(button, 0)
        return self.is_pressed(button, controller) and (self.previous_input & bit) == 0

    def query_functions(self):
        # J835 FUN_008e55f0 checks action 13 for short and sustained map presses.
        self.map_queries.append(self.invoke(13, None, self.player, 0, 13))
        triggered = 0
        for button, hook in FUNCTION_QUERIES:
            if button == 8 and not self.bomb_ready:
                continue
            value = self.invoke(13, None, self.player, hook, button)
            if hook == 1 and value is True:
                triggered |= BUTTON_BITS[button]
        return triggered

    def interpolate(self):
        for button in range(4) if self.animation else self.buttons:
            value = self.invoke(13, None, self.player, 2, button)
            if button == 1:
                self.interpolated.append(value)
        self.interpolated_triggers.append(self.query_functions())
        self.invoke(2, None)

    def render_paused(self):
        self.paused = True
        resuming = False
        while not self.stopped and not self.restart:
            self.invoke(2, None)
            if self.stopped or self.restart:
                return
            self.sample_input()
            if self.is_triggered(15, 0):
                resuming = True
            if resuming and not self.is_pressed(15, 0):
                self.paused = False
                return

    def run(self):
        try:
            self.invoke(15, None, False)
            while not self.stopped:
                if self.restart:
                    self.restart = False
                    self.frame = 30
                    self.animation = False
                    self.paused = False
                    self.previous_input = self.sampled_input = 0
                    self.invoke(15, None, False)
                self.invoke(1, None)
                self.invoke(2, None)
                if self.restart or self.stopped:
                    continue
                self.sample_input()
                # STEP arrives in the first interpolation query. The remaining
                # queries and that render still see the old physical sample.
                self.interpolate()
                if self.restart or self.stopped:
                    continue
                self.sample_input()
                if self.is_triggered(15, 0):
                    if self.query_menu:
                        self.invoke(13, None, None, 1, 12)
                        self.invoke(13, None, None, 1, 15)
                    self.render_paused()
                    if self.restart or self.stopped:
                        continue
                    self.interpolate()
                    self.sample_input()
                for _ in range(self.frozen.get(self.frame, 0)):
                    self.paused = True
                    self.invoke(2, None)
                    self.sample_input()
                    self.paused = False
                self.frame += self.delta
                self.animation = self.frame in self.item_frames
                for button in range(4) if self.animation else self.buttons:
                    self.invoke(13, None, self.player, 0, button)
                    self.invoke(13, None, self.player, 2, button)
                self.logical_triggers.append(self.query_functions())
        except (OSError, RuntimeError) as exc:
            self.errors.append(str(exc))
        finally:
            self.client.close()

    def close(self):
        self.peer.close()
        self.client.close()


class _EnvironmentTestCase(unittest.TestCase):
    control = "mod"

    def setUp(self):
        self.window = _FakeWindow()
        self.peer = _LuaPeer(self.window, self.control)
        self.addCleanup(self.peer.close)
        self.env = IsaacEnv(
            self.window,
            self.peer.peer,
            INSTANCE,
            control=self.control,
            allowed=(0, 1, 16, 24, Q | 24, COMBINATION, ESC),
            timeout=2,
            pause_renders=PAUSE_RENDERS,
        )
        self.worker = threading.Thread(target=self.peer.run)
        self.worker.start()
        self.addCleanup(self.finish)

    def finish(self):
        self.env.close()
        self.worker.join(timeout=4)
        if self.worker.is_alive():
            self.peer.stopped = True
            self.peer.close()
            self.worker.join(timeout=4)
            self.fail("fake game did not exit after the environment closed")
        self.assertEqual(self.peer.errors, [])


class _EnvironmentIntegrationTests(_EnvironmentTestCase):
    def test_two_seed_resets_and_lua_eight_direction_queries(self):
        rgb, first = self.env.reset(seed=123)
        self.assertEqual(self.env.action_space.n, 8192)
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
            self.assertIs(info["paused"], False)
            self.assertEqual(info["state"]["paused"], 0)
            self.assertEqual(info["state"]["input_tick"], tick)
            self.assertEqual(info["state"]["pressed_queried"], 255 | SPACE | CTRL)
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

    def test_function_button_receipts_and_edges(self):
        _, reset = self.env.reset(seed=1)
        self.assertEqual(
            {key: reset["state"][key] for key in ("bombs", "active", "charge", "card", "pill")},
            {"bombs": 3, "active": 33, "charge": 4, "card": 2, "pill": 0},
        )
        steps = (
            (COMBINATION, True, FUNCTION_MASK),
            (COMBINATION, False, 0),
            (0, False, 0),
            (COMBINATION, False, SPACE | Q | CTRL),
            (0, True, 0),
            (COMBINATION, True, FUNCTION_MASK),
        )
        for code, bomb_ready, triggered in steps:
            with self.subTest(code=code, bomb_ready=bomb_ready, triggered=triggered):
                self.peer.bomb_ready = bomb_ready
                _, _, ended, truncated, info = self.env.step(code)
                self.assertFalse(ended or truncated, info)
                self.assertTrue(info["valid"], info)
                self.assertEqual(info["received"], code)
                state = info["state"]
                self.assertEqual(state["received"], code & 255)
                self.assertEqual(state["buttons"], code & FUNCTION_MASK)
                self.assertEqual(
                    state["triggered_queried"], FUNCTION_MASK if bomb_ready else SPACE | Q | CTRL
                )
                self.assertEqual(state["triggered_received"], triggered)
                self.assertEqual(state["pressed_queried"], 255 | SPACE | CTRL)
                self.assertEqual(state["pressed_received"], code & (255 | SPACE | CTRL))
        self.assertEqual(self.peer.interpolated_triggers, [0] * len(steps))
        self.assertEqual(self.peer.logical_triggers, [step[2] for step in steps])
        self.assertEqual(len(self.peer.map_queries), 2 * len(steps))
        self.assertFalse(any(self.peer.map_queries))

    def test_unverified_and_malformed_actions_do_not_advance(self):
        self.env.reset(seed=123)
        with self.assertRaises(ValueError):
            self.env.reset(seed=123, options={"comparison_items": True})
        for code in (2, 5, SPACE, ESC | 1):
            with self.assertRaises(ValueError):
                self.env.step(code)
        self.assertEqual(self.env.step(0)[4]["state"]["tick"], 31)

    def test_ordinary_mod_rejects_a_comparison_reset_even_over_the_socket(self):
        self.env.reset(seed=123)
        self.env._send("RESET_ITEMS " + game_seed(123))
        with self.assertRaisesRegex(ConnectionAbortedError, "command"):
            self.env._read()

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


class _ModPauseIntegrationTests(_EnvironmentTestCase):
    def test_animation_freeze_does_not_retrigger_a_button_on_the_next_tick(self):
        self.peer.item_frames = {31, 32}
        self.peer.frozen[31] = 66
        self.env.reset(seed=1)
        self.assertTrue(self.env.step(0)[4]["valid"])
        _, _, _, truncated, info = self.env.step(COMBINATION)
        self.assertFalse(truncated, info)
        self.assertEqual(info["state"]["tick"], 32)
        self.assertEqual(info["state"]["frozen_renders"], 66)
        self.assertEqual(info["intervening_renders"], 67)
        self.assertEqual(info["state"]["triggered_received"], 0)
        self.assertEqual(info["received"], COMBINATION)
        self.assertTrue(self.env.step(0)[4]["valid"])

    def test_unrelated_freeze_cannot_acknowledge_an_escape_press(self):
        self.peer.query_menu = False
        self.env.reset(seed=1)
        _, _, _, truncated, info = self.env.step(ESC)
        self.assertTrue(truncated)
        self.assertFalse(info["valid"])
        self.assertIn("unexpected_escape", info["reason"])
        self.assertEqual(self.window.mask, 0)

    def test_missed_escape_poll_never_returns_an_advanced_tick_as_paused(self):
        original, _ = self.env.reset(seed=1)
        with patch.object(self.peer, "is_triggered", return_value=False):
            frame, _, ended, truncated, info = self.env.step(ESC)
        self.assertFalse(ended)
        self.assertTrue(truncated)
        self.assertFalse(info["valid"])
        self.assertIn("escape_not_confirmed", info["reason"])
        self.assertNotIn("transition", info)
        self.assertEqual(self.window.mask, 0)
        self.assertTrue(self.window.closed)
        np.testing.assert_array_equal(frame, original)

    def test_stale_escape_acknowledgement_cannot_advance_and_releases_keys(self):
        _, reset = self.env.reset(seed=1)
        read = self.env._read

        def stale():
            packet = read()
            packet[-1] = str(reset["state"]["present"])
            return packet

        with patch.object(self.env, "_read", side_effect=stale):
            _, _, _, truncated, info = self.env.step(ESC)
        self.assertTrue(truncated)
        self.assertIn("invalid Esc render", info["reason"])
        self.assertEqual(self.window.mask, 0)
        self.assertTrue(self.window.closed)

    def test_card_use_skips_only_shooting_queries_during_the_extra_animation(self):
        self.peer.item_frames = {31, 32, 33}
        self.env.reset(seed=1)
        for code, current, interim in (
            (Q | 24, 15, 255),
            (16, 15, 15),
            (16, 15, 15),
            (16, 255, 15),
            (0, 255, 255),
        ):
            _, _, ended, truncated, info = self.env.step(code)
            self.assertFalse(ended or truncated, info)
            self.assertEqual(info["received"], code)
            state = info["state"]
            self.assertEqual(state["queried"], current)
            self.assertEqual(state["received"], code & current)
            self.assertEqual(state["interim_queried"], interim)
            self.assertEqual(state["held_shoot"], code & 240)
            self.assertEqual(state["extra_animation"], int(current == 15))

    def test_missing_shooting_queries_without_animation_truncate(self):
        self.peer.buttons = range(4)
        self.env.reset(seed=1)
        _, _, _, truncated, info = self.env.step(Q | 24)
        self.assertTrue(truncated)
        self.assertFalse(info["paired"])

    def assert_escape_step(self, transition, tick):
        frame, _, ended, truncated, info = self.env.step(ESC)
        self.assertFalse(ended or truncated, info)
        self.assertTrue(info["paired"], info)
        self.assertTrue(info["valid"], info)
        self.assertEqual(info["received"], ESC)
        self.assertEqual(info["state"]["received"], 0)
        self.assertEqual(info["transition"], transition)
        self.assertIs(info["paused"], transition == "pause")
        self.assertEqual(info["state"]["paused"], int(transition == "pause"))
        self.assertEqual(info["state"]["tick"], tick)
        if transition == "pause":
            self.assertEqual(info["state"]["present"] - info["escape_present"], PAUSE_RENDERS)
        self.assertEqual(self.peer.frame, tick)
        self.assertEqual(self.window.mask, 0)
        self.assertEqual(self.window.escape_events[-2:], [("apply", ESC), ("release", ESC)])
        return frame, info["state"]

    def test_pause_rejects_ordinary_steps_and_resumes_one_tick_at_a_time(self):
        self.env.reset(seed=1)
        running = self.env.step(COMBINATION)[4]
        self.assertTrue(running["valid"], running)
        tick = running["state"]["tick"]
        self.window.image[0, 0] = 42
        frame, paused = self.assert_escape_step("pause", tick)
        self.assertTrue(self.env.observation_space.contains(frame))
        np.testing.assert_array_equal(frame, self.window.image)
        self.window.image[0, 0] = 0
        for code in (0, 1, COMBINATION):
            with self.subTest(code=code), self.assertRaises(ValueError):
                self.env.step(code)
        self.assertEqual(self.env.get_state(), paused)
        np.testing.assert_array_equal(self.env.observe(), frame)
        self.assertEqual(self.window.escape_events, [("apply", ESC), ("release", ESC)])
        self.assert_escape_step("resume", tick + 1)
        self.assert_escape_step("pause", tick + 1)
        self.assert_escape_step("resume", tick + 2)
        self.assertEqual(self.window.escape_events, [("apply", ESC), ("release", ESC)] * 4)
        info = self.env.step(1)[4]
        self.assertTrue(info["valid"], info)
        self.assertIs(info["paused"], False)
        self.assertEqual(info["state"]["tick"], tick + 3)

    def test_reset_and_close_work_while_paused(self):
        _, first = self.env.reset(seed=1)
        self.assert_escape_step("pause", first["state"]["tick"])
        _, reset = self.env.reset(seed=123)
        self.assertEqual(reset["seed"], game_seed(123))
        self.assertEqual(reset["state"]["run"], first["state"]["run"] + 1)
        self.assertEqual(reset["state"]["paused"], 0)
        info = self.env.step(0)[4]
        self.assertTrue(info["valid"], info)
        self.assertEqual(info["state"]["tick"], reset["state"]["tick"] + 1)
        self.assert_escape_step("pause", info["state"]["tick"])
        self.env.close()
        self.assertTrue(self.window.closed)
        self.assertEqual(self.window.mask, 0)
        self.assertEqual(self.window.escape_events, [("apply", ESC), ("release", ESC)] * 2)


class _KeyboardPauseIntegrationTests(_ModPauseIntegrationTests):
    control = "keyboard"


if __name__ == "__main__":
    unittest.main()
