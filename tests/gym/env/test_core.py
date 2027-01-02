"""Lockstep regression tests with Lua 5.3 callbacks and a fake game/window.

These tests exercise the bridge protocol only; they do not launch Isaac or infer
game behavior. The Lua side receives explicitly controlled callback events.
"""

import socket
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from lupa.lua53 import LuaRuntime

from isaacvision.gym.bridge.actions import CTRL, ESC, FUNCTION_MASK, SPACE, E, Q
from isaacvision.gym.bridge.protocol import FRAME_FIELDS, game_seed
from isaacvision.gym.env import IsaacEnv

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
        self.draw_error = False
        self.armed = None
        self.draws = []
        self.width, self.height = 613, 347
        self.image = np.zeros((self.height, self.width, 3), dtype=np.uint8)

    def release(self):
        if self.mask == ESC:
            self.escape_events.append(("release", ESC))
        self.mask = 0

    def check(self):
        if self.closed or not self.focused:
            raise OSError("fake window unavailable")

    def arm_draw(self, present):
        if self.armed is not None:
            raise OSError("duplicate draw")
        self.armed = present

    def read_rgb(self, *, present=None):
        if self.draw_error:
            raise OSError("incomplete draw")
        if not present or (not self.draws and not self.armed):
            raise OSError("unarmed draw")
        if self.armed is not None and self.armed != present:
            raise OSError("wrong first draw")
        if self.draws and present <= self.draws[-1]:
            raise OSError("stale draw")
        self.armed = None
        self.draws.append(present)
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

    def __init__(self, window, control, *, admitted=False, bootstrap=False, public_hud=False):
        self.client, self.peer = socket.socketpair()
        self.lua = LuaRuntime(unpack_returned_tuples=True)
        self.client.settimeout(3)
        self.window = window
        self.restart = False
        self.buttons = range(8)
        self.animation = False
        self.dead = False
        self.item_frames = set()
        self.frozen = {}
        self.query_menu = True
        self.bomb_ready = True
        self.errors = []
        self.markers = []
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
          Difficulty=1, Challenge=0, IsGreedMode=function() return false end,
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
        if public_hud:
            self.game.GetHUD = self.lua.eval(
                "function() return {IsVisible=function() return true end} end"
            )
            self.game.GetSeeds = self.lua.eval("""function() return {
                GetStartSeedString=function() return SEED end,
                HasSeedEffect=function() return false end} end""")
            player.GetNumGigaBombs = lambda _: 0
            player.GetNumKeys = lambda _: int(self.frame == 30)
            player.GetNumCoins = lambda _: 0
        player.IsDead = lambda _: self.dead
        player.IsExtraAnimationFinished = lambda _: not self.animation
        self.bootstrap = bootstrap
        self.accessor_calls = 0
        if bootstrap:

            def game_accessor():
                self.accessor_calls += 1
                return self.game

            self.lua.globals().GAME_ACCESSOR = game_accessor
            self.lua.globals().Game_0 = self.lua.eval("function() return GAME_ACCESSOR() end")
            self.lua.globals()._RunCallback = None
            self.lua.globals()._UnloadMod = None
        else:
            self.lua.globals().Game = lambda: self.game
        self.lua.globals().Isaac = self.lua.table()
        self.lua.globals().Isaac.GetPlayer = lambda _: player
        self.lua.globals().Isaac.ExecuteCommand = self.execute

        def debug(message):
            if message.startswith("[IV2] run "):
                self.markers.append(message)
            else:
                self.errors.append(message)

        self.lua.globals().Isaac.DebugString = debug
        self.callback_states = []
        if bootstrap:
            self.lua.globals().CALLBACK_STATE = lambda callback_id, state: (
                self.callback_states.append((callback_id, state))
            )
            self.lua.globals().Isaac.SetBuiltInCallbackState = self.lua.eval(
                "function(id, state) return CALLBACK_STATE(id, state) end"
            )
        self.lua.globals().GetPtrHash = lambda _: 7
        callbacks = self.lua.table()
        self.lua.globals().CALLBACKS = callbacks
        if not bootstrap:
            self.lua.globals().RegisterMod = self.lua.eval("""function(name, api)
              assert(name == 'isaac_rl_bridge' and api == 1)
              return {AddCallback=function(_, id, callback) CALLBACKS[id] = callback end}
            end""")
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
            "IV_ADMISSION": "1" if admitted else "0",
            "IV_PUBLIC_HUD": "1" if public_hud else "0",
            "IV_SAVE_ID": "a" * 64 if admitted else None,
            "IV_ISOLATED_BOOTSTRAP": "1" if bootstrap else "0",
            "IV_CONNECT_TIMEOUT": "2",
            "IV_IDLE_TIMEOUT": "12.5",
            "IV_PAUSE_RENDERS": str(PAUSE_RENDERS),
        }.get(key)
        mod = Path(__file__).resolve().parents[3] / "isaacvision/gym/mod/main.lua"
        self.lua.execute(mod.read_text(encoding="utf-8"))
        if self.errors == ["[IV2] LuaSocket ready"]:
            self.errors.clear()
        self.bridge = self.lua.eval("{ }")
        self.invoke = (
            (
                lambda callback_id, _filter, *args: self.lua.globals()._RunCallback(
                    callback_id, _filter, *args
                )
            )
            if bootstrap
            else (lambda callback_id, _filter, *args: callbacks[callback_id](self.bridge, *args))
        )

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
    admitted = False
    bootstrap = False
    public_hud = False

    def setUp(self):
        self.window = _FakeWindow()
        if self.public_hud:
            self.window.width, self.window.height = 854, 480
            self.window.image = np.zeros((480, 854, 3), dtype=np.uint8)
            self.window.image[:12, :12] = 240
        self.peer = _LuaPeer(
            self.window,
            self.control,
            admitted=self.admitted,
            bootstrap=self.bootstrap,
            public_hud=self.public_hud,
        )
        self.addCleanup(self.peer.close)
        self.verifier = Mock() if self.admitted else None
        if self.verifier is not None:
            self.verifier.confirm.side_effect = lambda run, scope: {**scope, "run": run}
        self.env = IsaacEnv(
            self.window,
            self.peer.peer,
            INSTANCE,
            control=self.control,
            allowed=(0, 1, 16, 24, Q | 24, COMBINATION, ESC),
            timeout=2,
            pause_renders=PAUSE_RENDERS,
            verifier=self.verifier,
            public_hud=self.public_hud,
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

    def late_packet(self, packet_type, error):
        """Consume the packet before simulating a late result, so the peer can finish cleanly."""
        read = self.env._read

        def delayed():
            packet = read()
            if packet_type in packet:
                raise error
            return packet

        return patch.object(self.env, "_read", side_effect=delayed)


class PublicHudTests(_EnvironmentTestCase):
    admitted = bootstrap = public_hud = True

    def test_blank_draw_cannot_release_public_hud_or_allow_another_action(self):
        self.env.reset(seed=2)
        self.window.image.fill(0)
        _, _, _, cut, info = self.env.step(0)
        self.assertTrue(cut)
        self.assertIn("blank", info["reason"])
        self.assertTrue(self.window.closed)
        with self.assertRaises(RuntimeError):
            self.env.observe_public()

    def test_hud_matches_only_the_active_draw_and_segment(self):
        with self.assertRaises(RuntimeError):
            self.env.observe_public()
        _, first = self.env.reset(seed=1)
        view = self.env.observe_public()
        self.assertEqual(view.counts, (0, 3, 1))
        self.assertEqual(view.ready_ns, first["ready_ns"])
        self.assertEqual(view.segment, first["segment"])
        self.assertEqual(view.present, self.window.draws[-1])
        with self.assertRaises(RuntimeError):
            self.env.scene_evidence()
        row = self.env.step(0)[-1]
        self.assertEqual(self.env.observe_public().counts, (0, 3, 0))
        self.assertEqual(row["source_ready_ns"], view.ready_ns)
        self.assertEqual(row["ready_ns"], self.env.observe_public().ready_ns)
        self.assertTrue(self.env.step(ESC)[-1]["valid"])
        with self.assertRaises(RuntimeError):
            self.env.observe_public()
        self.assertTrue(self.env.step(ESC)[-1]["valid"])
        self.env.reset(seed=1)
        self.assertNotEqual(view.segment, self.env.observe_public().segment)
        self.assertEqual(view.counts, self.env.observe_public().counts)
        self.env.close()
        with self.assertRaises(RuntimeError):
            self.env.observe_public()

    def test_foreign_present_fails_closed_and_never_reuses_the_old_reading(self):
        self.env.reset(seed=2)
        read = self.env._read

        def stale():
            packet = read()
            packet[4] = "1"
            return packet

        with patch.object(self.env, "_read", side_effect=stale):
            _, _, _, cut, row = self.env.step(0)
        self.assertTrue(cut)
        self.assertIn("stamp", row["reason"])
        self.assertTrue(self.window.closed)
        with self.assertRaises(RuntimeError):
            self.env.observe_public()

    def test_drop_view_does_not_become_ordinary_frame(self):
        self.env.reset(seed=2)
        read = self.env._read
        with patch.object(self.env, "_read", side_effect=lambda: read()[7:]):
            _, _, _, cut, row = self.env.step(0)
        self.assertTrue(cut)
        self.assertIn("missing VIEW1", row["reason"])

    def test_inactive_view_is_rejected_before_reading_scene_data(self):
        self.env.reset(seed=2)
        read = self.env._read

        def paused():
            packet = read()
            self.assertEqual((packet[0], packet[7]), ("VIEW1", "SCOPE"))
            packet[7 + 8] = "1"
            packet[packet.index("FRAME") + 1 + FRAME_FIELDS.index("paused")] = "1"
            packet[6] = "SCENE2:unreadable"
            return packet

        with patch.object(self.env, "_read", side_effect=paused):
            _, _, _, cut, row = self.env.step(0)
        self.assertTrue(cut)
        self.assertIn("inactive VIEW1", row["reason"])

    def test_only_integer_actions_from_this_session_reach_the_game(self):
        self.env.reset(seed=2)
        for key in (True, 1.0, 5, 8, ESC | 1):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.env.step(key)
        row = self.env.step(np.int64(1))[-1]
        self.assertEqual(row["state"]["step"], 1)
        self.assertIs(type(row["received"]), int)
        self.assertEqual(row["received"], 1)


class _VerifiedSaveTests(_EnvironmentTestCase):
    admitted = True

    def test_cold_start_two_distinct_seeds_and_paired_press_release(self):
        for run, seed in enumerate((12345, 67890), 2):
            rgb, start = self.env.reset(seed=seed)
            self.assertEqual("cold_start" in start, run == 2)
            self.assertEqual(start["seed"], game_seed(seed))
            self.assertEqual(start["admission"]["run"], run)
            self.assertEqual(start["admission"]["seed"], start["seed"])
            self.assertEqual(start["state"]["tick"], start["admission"]["tick"])
            self.assertTrue(self.env.observation_space.contains(rgb))
            previous = start
            for step, mask in enumerate((24, 0), 1):
                _, reward, ended, cut, row = self.env.step(mask)
                self.assertEqual((reward, ended, cut), (0.0, False, False))
                self.assertTrue(row["valid"] and row["paired"])
                self.assertEqual(row["source_ready_ns"], previous["ready_ns"])
                self.assertEqual(row["source_tick"] + 1, row["state"]["input_tick"])
                self.assertEqual(row["state"]["run"], run)
                self.assertEqual(row["state"]["step"], step)
                self.assertEqual(row["segment"], start["segment"])
                for key in ("proposed", "selected", "dispatched", "received"):
                    self.assertEqual(row[key], mask)
                previous = row
        self.assertEqual([c.args[0] for c in self.verifier.confirm.call_args_list], [1, 2, 3])

    def test_verify_cold_start_and_each_reset_without_changing_rgb_or_esc(self):
        rgb, first = self.env.reset(seed=123)
        self.assertEqual(first["cold_start"]["seed"], game_seed(1))
        self.assertEqual(first["admission"]["seed"], game_seed(123))
        self.assertEqual(first["admission"]["difficulty"], 1)
        self.assertEqual(self.window.draws, [first["state"]["present"]])
        self.assertTrue(self.env.observation_space.contains(rgb))
        for mask in (24, ESC, ESC, 0):
            info = self.env.step(mask)[4]
            self.assertTrue(info["valid"], info)
            self.assertNotIn("admission", info["state"])
        _, second = self.env.reset(seed=123)
        self.assertNotIn("cold_start", second)
        self.assertEqual(second["admission"]["run"], 3)
        self.assertEqual([c.args[0] for c in self.verifier.confirm.call_args_list], [1, 2, 3])
        self.assertEqual(
            self.peer.markers, [f"[IV2] run {n} {INSTANCE} {'a' * 64}" for n in (1, 2, 3)]
        )

    def test_no_pixels_or_actions_for_a_rejected_slot(self):
        self.verifier.confirm.side_effect = ValueError("save changed")
        with patch.object(self.window, "read_rgb") as read:
            with self.assertRaisesRegex(ValueError, "save changed"):
                self.env.reset(seed=1)
            read.assert_not_called()
        self.assertTrue(self.window.closed)

    def test_controller_change_after_reset_cannot_supply_a_valid_frame(self):
        self.env.reset(seed=2)
        read = self.env._read

        def changed_controller():
            packet = read()
            packet[6] = "2"
            return packet

        with patch.object(self.env, "_read", side_effect=changed_controller):
            _, _, _, truncated, info = self.env.step(0)
        self.assertTrue(truncated)
        self.assertIn("admission", info["reason"])

    def test_wrong_difficulty_on_reset_is_fatal(self):
        self.env.reset(seed=1)
        read = self.env._read

        def changed_difficulty():
            packet = read()
            if packet[0] == "SCOPE":
                packet[3] = "0"
            return packet

        with patch.object(self.env, "_read", side_effect=changed_difficulty):
            with self.assertRaisesRegex(ValueError, "difficulty"):
                self.env.reset(seed=2)
        self.assertTrue(self.window.closed)

    def test_missing_scope_never_downgrades_to_a_plain_handshake(self):
        read = self.env._read
        with patch.object(self.env, "_read", side_effect=lambda: read()[11:]):
            with self.assertRaisesRegex(ValueError, "admission"):
                self.env.reset(seed=1)
        self.verifier.confirm.assert_not_called()

    def test_changed_draw_stamp_after_arming_closes_without_first_image(self):
        read = self.env._read

        def stale_draw():
            packet = read()
            if packet[0] == "SCOPE" and "FRAME" in packet:
                packet[-1] = str(int(packet[-1]) + 1)
            return packet

        with patch.object(self.env, "_read", side_effect=stale_draw):
            with self.assertRaisesRegex(ValueError, "draw"):
                self.env.reset(seed=321)
        self.assertTrue(self.window.closed)
        self.assertEqual(self.window.draws, [])

    def _check_reset_timeout(self, packet_type):
        self.env.reset(seed=1)
        draws = self.window.draws.copy()
        error = TimeoutError("timed out")
        with (
            self.late_packet(packet_type, error),
            self.assertRaises(TimeoutError) as caught,
        ):
            self.env.reset(seed=2)
        self.assertIs(caught.exception, error)
        self.assertIn(f"control=mod run=3 step=0 waiting_for={packet_type}", error.__notes__)
        self.assertEqual(self.window.draws, draws)
        self.assertTrue(self.window.closed)
        self.assertEqual(self.window.mask, 0)
        with self.assertRaisesRegex(RuntimeError, "fresh session"):
            self.env.reset(seed=2)

    def test_reset_timeout_identifies_missing_draw_before_arming(self):
        self._check_reset_timeout("DRAW")
        self.assertIsNone(self.window.armed)

    def test_reset_timeout_identifies_missing_frame_after_arming(self):
        self._check_reset_timeout("FRAME")
        self.assertIsNotNone(self.window.armed)


class _EnvironmentIntegrationTests(_EnvironmentTestCase):
    def test_reset_rejects_another_run_after_arming_the_expected_draw(self):
        read = self.env._read

        def stale_run():
            packet = read()
            if packet[0] == "FRAME":
                packet[1 + FRAME_FIELDS.index("run")] = "3"
            return packet

        with patch.object(self.env, "_read", side_effect=stale_run):
            with self.assertRaisesRegex(ValueError, "draw barrier"):
                self.env.reset(seed=1)
        self.assertTrue(self.window.closed)
        self.assertEqual(self.window.draws, [])

    def test_valid_but_nonidle_first_frame_cannot_start_an_episode(self):
        read = self.env._read

        def residual_input():
            packet = read()
            if packet[0] == "FRAME":
                packet[1 + FRAME_FIELDS.index("pressed_queried")] = str(SPACE)
            return packet

        with patch.object(self.env, "_read", side_effect=residual_input):
            with self.assertRaisesRegex(ValueError, "clean new run"):
                self.env.reset(seed=1)
        self.assertTrue(self.window.closed)
        self.assertEqual(self.window.draws, [])

    def test_failed_capture_closes_before_publishing_the_reset(self):
        with patch.object(self.window, "read_rgb", side_effect=OSError("X11 image read failed")):
            with self.assertRaisesRegex(OSError, "X11 image read failed"):
                self.env.reset(seed=1)
        self.assertTrue(self.window.closed)
        with self.assertRaises(RuntimeError):
            self.env.observe()

    def test_unsupported_x11_image_layout_truncates_and_preserves_the_previous_observation(self):
        first, _ = self.env.reset(seed=1)
        with patch.object(
            self.window, "read_rgb", side_effect=OSError("unsupported X11 image layout")
        ):
            rgb, _, terminated, truncated, info = self.env.step(0)
        self.assertFalse(terminated)
        self.assertTrue(truncated and self.window.closed)
        self.assertFalse(info["valid"])
        np.testing.assert_array_equal(rgb, first)

    def test_first_ready_timeout_identifies_initial_handshake(self):
        error = TimeoutError("cold start timed out")
        with (
            self.late_packet("READY", error),
            self.assertRaises(TimeoutError) as caught,
        ):
            self.env.reset(seed=1)
        self.assertIs(caught.exception, error)
        self.assertIn("control=mod run=1 step=0 waiting_for=READY", error.__notes__)

    def test_step_frame_timeout_keeps_message_and_adds_known_phase(self):
        self.env.reset(seed=1)
        error = TimeoutError("late frame")
        error.add_note("private detail")
        with self.late_packet("FRAME", error):
            _, _, _, truncated, info = self.env.step(0)
        self.assertTrue(truncated)
        self.assertEqual(info["reason"], "late frame (waiting_for=FRAME)")
        self.assertEqual(info["error_type"], "TimeoutError")

    def test_escape_timeout_identifies_missing_acknowledgement_and_releases_input(self):
        self.env.reset(seed=1)
        with self.late_packet("ESC", TimeoutError("late acknowledgement")):
            _, _, _, truncated, info = self.env.step(ESC)
        self.assertTrue(truncated)
        self.assertEqual(info["reason"], "late acknowledgement (waiting_for=ESC)")
        self.assertEqual(self.window.mask, 0)

    def test_empty_non_mapping_reset_options_are_rejected_before_dispatch(self):
        for options in (False, 0, "", (), []):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "reset options"):
                self.env.reset(seed=123, options=options)
        _, info = self.env.reset(seed=123, options={})
        self.assertEqual(info["state"]["run"], 2)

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


class _IsolatedBootstrapIntegrationTests(_EnvironmentTestCase):
    admitted = True
    bootstrap = True

    def test_bootstrap_lua_session_preserves_ready_frame_scope_and_actions(self):
        self.assertEqual(
            {callback_id for callback_id, enabled in self.peer.callback_states if enabled},
            {1, 2, 13, 15, 16, 17, 18, 19},
        )
        rgb, reset = self.env.reset(seed=42)
        self.assertGreater(self.peer.accessor_calls, 0)
        self.assertTrue(self.env.observation_space.contains(rgb))
        self.assertEqual(reset["admission"]["seed"], game_seed(42))
        _, _, terminated, truncated, info = self.env.step(COMBINATION)
        self.assertFalse(terminated or truncated, info)
        self.assertTrue(info["valid"], info)
        self.assertEqual(info["received"], COMBINATION)
        self.assertEqual(info["state"]["queried"], 255)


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
