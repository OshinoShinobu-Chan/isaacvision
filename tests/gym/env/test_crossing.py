"""Cross-room integration against the production Lua callbacks over a socketpair."""

import threading
import unittest
from unittest.mock import Mock

from isaacvision.gym.bridge.actions import CTRL, SPACE, E, Q
from isaacvision.gym.env import IsaacEnv
from tests.gym.env.test_core import (
    INSTANCE,
    PAUSE_RENDERS,
    _EnvironmentTestCase,
    _FakeWindow,
    _LuaPeer,
)


class _CrossingPeer(_LuaPeer):
    """Drive real callbacks while injecting deterministic room/level events."""

    def __init__(self, window, control, *, admitted=False, bootstrap=False):
        super().__init__(window, control, admitted=admitted, bootstrap=bootstrap)
        self._line_buffer = bytearray()
        self._received_line = ""
        self.crossing = None
        self.crossing_kind = "room"
        self.crossing_fault = None
        self.crossing_events = []
        self.challenge, self.difficulty = 0, 1
        self.room_index, self.stage, self.room_frame = 0, 1, 1
        self.leave_door, self.enter_door = -1, -1
        self.controls = True
        self.level = self.lua.eval("""{
          GetStage=function() return STAGE end,
          GetCurrentRoomIndex=function() return ROOM_INDEX end
        }""")
        self.room = self.lua.eval("""{
          IsClear=function() return false end,
          GetFrameCount=function() return ROOM_FRAME end
        }""")
        self.lua.globals().LEVEL = self.level
        self.lua.globals().ROOM = self.room
        self.lua.globals().STAGE = self.stage
        self.lua.globals().ROOM_INDEX = self.room_index
        self.lua.globals().ROOM_FRAME = self.room_frame
        self.level.LeaveDoor = -1
        self.level.EnterDoor = -1
        self.game.GetLevel = lambda _: self.level
        self.game.GetRoom = lambda _: self.room
        self.lua.globals().CONTROLS = True
        self.player.AreControlsEnabled = lambda _: self.controls

        # _LuaPeer's LuaSocket facade resolves self.client on every recv; the
        # proxy observes only complete host command lines without altering bytes.
        original_client = self.client
        owner = self

        class _CommandSocket:
            def __getattr__(self, name):
                return getattr(original_client, name)

            def recv(self, count):
                data = original_client.recv(count)
                if data == b"\n":
                    owner._received_line = owner._line_buffer.decode("ascii")
                    owner._line_buffer.clear()
                    owner._after_command_line(owner._received_line)
                else:
                    owner._line_buffer.extend(data)
                return data

        self.client = _CommandSocket()

    def arm_crossing(self, kind="room", fault=None):
        self.crossing = {}
        self.crossing_kind = kind
        self.crossing_fault = fault

    def _sync_game(self):
        self.lua.globals().STAGE = self.stage
        self.lua.globals().ROOM_INDEX = self.room_index
        self.lua.globals().ROOM_FRAME = self.room_frame
        self.lua.globals().CONTROLS = self.controls
        self.level.LeaveDoor = self.leave_door
        self.level.EnterDoor = self.enter_door

    def _after_command_line(self, raw):
        if raw.startswith("STEP ") and self.crossing is not None:
            if not self.crossing.get("triggered"):
                self.crossing["armed"] = True
                if self.crossing_kind == "level":
                    # The current interpolation iterator is already active;
                    # suppress only the upcoming logical direction queries.
                    self.buttons = range(0)
            return
        if raw.startswith("NEUTRAL ") and self.crossing and not self.crossing.get("acknowledged"):
            self.crossing["acknowledged"] = True
            self.crossing_events.append("neutral")

    def execute(self, command):
        self.lua.globals().SEED = command[5:]
        self.restart = True
        self.stage, self.room_index, self.room_frame = 1, 0, 1
        self.leave_door = self.enter_door = -1
        self.controls = True
        self.crossing = None
        self._sync_game()

    def _crossing_events(self):
        if (
            not self.crossing
            or not self.crossing.get("acknowledged")
            or self.crossing.get("events")
        ):
            return
        self.paused = True
        self.controls = False
        self.room_frame = 0
        self._sync_game()
        fault = self.crossing_fault
        if fault == "ending":
            self.invoke(16, None, False)
            self.invoke(2, None)
            return
        if fault == "level_order":
            self.invoke(18, None)
            self.crossing_events.append(18)
        if fault != "no_event":
            self.invoke(19, None)
            self.crossing_events.append(19)
            if fault == "duplicate_room":
                self.invoke(19, None)
        if self.crossing_kind == "level":
            self.stage += 1
            self._sync_game()
            if fault != "level_order":
                self.invoke(18, None)
                self.crossing_events.append(18)
        if self.crossing_kind == "room":
            self.room_index = 1 - self.room_index
        self.enter_door = 1 if self.crossing_kind == "room" else -1
        self.crossing["events"] = True
        self.paused = False
        self.controls = True
        self.buttons = range(8)
        self._sync_game()
        self.sample_input()  # sample the keyboard release after NEUTRAL
        if fault == "interim_edge":
            self.previous_input, self.sampled_input = 0, E
        self.interpolate()
        self.frame += 1
        self.room_frame = 1
        self._sync_game()
        self.sample_input()
        buttons = range(6) if fault == "non_neutral" else self.buttons
        for button in buttons:
            self.invoke(13, None, self.player, 0, button)
            self.invoke(13, None, self.player, 2, button)
        self.query_functions()
        self.invoke(1, None)
        self.invoke(2, None)
        # The ordinary interpolation at the bottom of run() will hand the
        # post-swap receipt to the host and block for the next STEP.

    def run(self):
        try:
            self.invoke(15, None, False)
            while not self.stopped:
                if self.restart:
                    self.restart = False
                    self.frame = 30
                    self.animation = self.paused = False
                    self.previous_input = self.sampled_input = 0
                    self.invoke(15, None, False)
                self.game.Challenge, self.game.Difficulty = self.challenge, self.difficulty
                if (
                    self.crossing
                    and self.crossing.get("armed")
                    and not self.crossing.get("triggered")
                ):
                    self.crossing["triggered"] = True
                    self.paused, self.controls = True, False
                    self.leave_door = (
                        -1
                        if self.crossing_kind == "level" and self.crossing_fault != "old_slot"
                        else 3
                    )
                    self._sync_game()
                self.invoke(1, None)
                self.invoke(2, None)
                self._crossing_events()
                if self.restart or self.stopped:
                    continue
                self.sample_input()
                self.interpolate()
                if self.restart or self.stopped:
                    continue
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


class CrossingTests(_EnvironmentTestCase):
    admitted = False
    bootstrap = False

    def setUp(self):
        self.window = _FakeWindow()
        self.peer = _CrossingPeer(
            self.window,
            self.control,
            admitted=self.admitted,
            bootstrap=self.bootstrap,
        )
        self.verifier = Mock() if self.admitted else None
        if self.verifier:
            self.verifier.confirm.side_effect = lambda run, scope: dict(run=run, **scope)
        self.addCleanup(self.peer.close)
        self.env = IsaacEnv(
            self.window,
            self.peer.peer,
            INSTANCE,
            control=self.control,
            allowed=(0, 1, 4, 16, 24, E, SPACE, Q, CTRL),
            timeout=2,
            pause_renders=PAUSE_RENDERS,
            verifier=self.verifier,
        )
        self.worker = threading.Thread(target=self.peer.run)
        self.worker.start()
        self.addCleanup(self.finish)

    def assert_crossing(self, kind):
        self.env.reset(seed=1)
        before = self.env.step(0)[4]["state"]
        self.peer.arm_crossing(kind)
        frame, _, terminated, truncated, info = self.env.step(4)
        self.assertFalse(terminated or truncated, (info, self.peer.errors))
        self.assertEqual(info["transition"], kind)
        self.assertEqual(info["departure"]["step"], before["step"] + 1)
        self.assertEqual(info["departure"]["tick"], before["tick"] + 1)
        self.assertEqual(info["state"]["step"], before["step"] + 1)
        self.assertEqual(info["state"]["tick"], before["tick"] + 2)
        self.assertEqual(info["departure"]["queried"], 0 if kind == "level" else 255)
        self.assertEqual(info["state"]["interim_received"], 0)
        self.assertFalse(info["valid"])
        self.assertFalse(info["paired"])
        self.assertFalse(info["training_eligible"])
        self.assertIn("next_segment", info)
        self.assertTrue(self.env.observation_space.contains(frame))
        after = self.env.step(0)[4]
        self.assertTrue(after["valid"], after)
        self.assertEqual(after["segment"], info["next_segment"])

    def test_room_crossing_mod(self):
        self.assert_crossing("room")

    def test_level_crossing(self):
        self.assert_crossing("level")

    def test_previous_door_slot_does_not_override_a_confirmed_level_change(self):
        self.env.reset(seed=1)
        self.peer.arm_crossing("level", "old_slot")
        info = self.env.step(4)[4]
        self.assertFalse(info["truncated"], info)
        self.assertEqual(info["transition"], "level")
        self.assertIsNone(info["received"])

    def test_ending_after_neutralization_does_not_publish_an_arrival(self):
        self.env.reset(seed=1)
        self.peer.arm_crossing("room", "ending")
        _, _, terminated, truncated, info = self.env.step(4)
        self.assertTrue(terminated, info)
        self.assertFalse(truncated)
        self.assertEqual(info["reason"], "ending")
        self.assertNotIn("next_segment", info)
        self.assertEqual(len(self.window.draws), 1)
        self.assertEqual(self.window.mask, 0)
        self.env.reset(seed=2)
        self.assertTrue(self.env.step(0)[4]["valid"])

    def test_crossing_releases_buttons_and_next_step_continues(self):
        self.env.reset(seed=1)
        self.peer.arm_crossing("room")
        crossing = self.env.step(24)[4]
        self.assertFalse(crossing["truncated"], crossing)
        self.assertEqual(crossing["state"]["received"], 0)
        self.assertEqual(crossing["state"]["controls"], 1)
        following = self.env.step(1)[4]
        self.assertTrue(following["valid"], following)
        self.assertEqual(following["received"], 1)

    def test_arrival_draw_capture_failure_truncates_without_publishing_frame(self):
        self.env.reset(seed=1)
        self.peer.arm_crossing("level")
        self.window.draw_error = True
        _, _, terminated, truncated, info = self.env.step(0)
        self.assertFalse(terminated)
        self.assertTrue(truncated, info)
        self.assertNotIn("next_segment", info)

    def test_crossing_barrier_timeout_records_draw_or_end_phase(self):
        self.env.reset(seed=1)
        self.peer.arm_crossing("room")
        with self.late_packet("DRAW", TimeoutError("barrier delay")):
            _, _, _, truncated, info = self.env.step(0)
        self.assertTrue(truncated, info)
        self.assertEqual(info["reason"], "barrier delay (waiting_for=DRAW/END)")
        self.assertNotIn("next_segment", info)

    def test_arrival_timeout_records_arrive_phase(self):
        self.env.reset(seed=1)
        self.peer.arm_crossing("room")
        with self.late_packet("ARRIVE", TimeoutError("arrival delay")):
            _, _, _, truncated, info = self.env.step(0)
        self.assertTrue(truncated, info)
        self.assertEqual(info["reason"], "arrival delay (waiting_for=ARRIVE)")
        self.assertNotIn("next_segment", info)

    def test_crossing_back_to_visited_room_has_new_segment(self):
        self.env.reset(seed=1)
        self.peer.arm_crossing("room")
        first = self.env.step(0)[4]
        self.peer.arm_crossing("room")
        second = self.env.step(0)[4]
        self.assertNotEqual(first["next_segment"], second["next_segment"])
        self.assertEqual(first["state"]["room"], second["departure"]["room"])


class KeyboardCrossingTests(CrossingTests):
    control = "keyboard"

    def test_room_crossing_keyboard(self):
        self.assert_crossing("room")

    def test_interpolation_with_a_physical_bomb_edge_is_not_neutral(self):
        self.env.reset(seed=1)
        self.peer.arm_crossing("room", "interim_edge")
        _, _, terminated, truncated, info = self.env.step(4)
        self.assertFalse(terminated)
        self.assertTrue(truncated, info)
        self.assertNotIn("next_segment", info)
        self.assertIn("non_neutral_input", info["reason"])


class ScopedCrossingTests(CrossingTests):
    admitted = True
    bootstrap = True

    def test_scoped_crossing(self):
        self.env.reset(seed=1)
        self.peer.arm_crossing("room")
        info = self.env.step(0)[4]
        self.assertEqual(info["transition"], "room")
        self.assertEqual(info["scope"]["seed"], info["state"]["seed"])


class InvalidCrossingTests(CrossingTests):
    def assert_fault(self, fault):
        self.env.reset(seed=1)
        self.peer.arm_crossing("room", fault)
        _, _, terminated, truncated, info = self.env.step(0)
        self.assertFalse(terminated)
        self.assertTrue(truncated, info)
        self.assertFalse(info["valid"])
        self.assertNotIn("next_segment", info)

    def test_missing_room_event_truncates(self):
        self.assert_fault("no_event")

    def test_duplicate_room_event_truncates(self):
        self.assert_fault("duplicate_room")

    def test_level_event_before_room_event_truncates(self):
        self.assert_fault("level_order")

    def test_non_neutral_arrival_truncates(self):
        self.assert_fault("non_neutral")


if __name__ == "__main__":
    unittest.main()
