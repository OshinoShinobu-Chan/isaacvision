"""Run the actual observer in Lua 5.3 with synthetic, read-only callback inputs."""

from pathlib import Path
import tempfile
import unittest

from isaacvision.capture.observer import Observer

try:
    from lupa.lua53 import LuaRuntime
except ImportError:
    LuaRuntime = None

SCRIPT = Path(__file__).resolve().parents[1] / "capture/mod/isaacvision_observer/main.lua"


@unittest.skipUnless(LuaRuntime, "optional test dependency: lupa with Lua 5.3")
class LuaObservationTests(unittest.TestCase):
    def setUp(self):
        self.lua = LuaRuntime()
        self.lines = []
        self.lua.globals().debug_line = self.lines.append
        self.lua.execute("""
            callbacks = {}
            ModCallbacks = {MC_POST_GAME_STARTED=1, MC_POST_RENDER=2,
                            MC_POST_GAME_END=3, MC_PRE_GAME_EXIT=4}
            function RegisterMod(name, version)
                assert(version == 1)
                return { AddCallback = function(_, id, fn)
                    assert(not callbacks[id])
                    callbacks[id] = fn
                end }
            end
            Isaac = {DebugString = function(line) debug_line(line) end}
            count, ticks, paused, controls = 1, 42, false, true
            player = {
                GetPlayerType=function() return 7 end, GetNumCoins=function() return 12 end,
                GetNumBombs=function() return 0 end, GetNumKeys=function() return 5 end,
                AreControlsEnabled=function() return controls end
            }
            function Game()
                return {
                    GetNumPlayers=function() return count end,
                    GetPlayer=function(_, index) assert(index == 0); return player end,
                    GetFrameCount=function() return ticks end, IsPaused=function() return paused end
                }
            end
        """)
        self.lua.execute(SCRIPT.read_text("utf-8"))

    def records(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "log.txt"
            path.write_bytes("".join(f"[INFO] - Lua Debug: {s}\r\n" for s in self.lines).encode())
            reader = Observer(path)
            try:
                return reader.read_until(path.stat().st_size)
            finally:
                reader.close()

    def test_two_runs_and_disabled_callbacks(self):
        self.lua.execute("""
            callbacks[2](); callbacks[1](nil, false); callbacks[2]()
            ticks, paused, controls = 43, true, false
            callbacks[2](); callbacks[3](); callbacks[4](); callbacks[2]()
            callbacks[1](nil, true); callbacks[2](); callbacks[4]()
        """)
        events = self.records()
        self.assertEqual([e["kind"] for e in events],
                         ["start", "frame", "frame", "end", "start", "frame", "end"])
        self.assertEqual([e["seq"] for e in events], list(range(1, 8)))
        self.assertEqual((events[0]["continued"], events[4]["continued"]), (False, True))
        self.assertEqual((events[1]["coins"], events[1]["bombs"], events[1]["keys"]), (12, 0, 5))
        self.assertEqual(events[2]["game_frame"], 43)
        self.assertTrue(events[2]["paused"])
        self.assertFalse(events[2]["controls_enabled"])

    def test_callback_failures_do_not_abort_following_frames(self):
        self.lua.execute("""
            callbacks[1](nil, false)
            local debug = Isaac.DebugString
            Isaac.DebugString = function() error('write failed') end
            callbacks[2]()
            Isaac.DebugString = debug
            player.GetNumBombs = function() return 0/0 end
            player.GetNumKeys = function() error('read failed') end
            callbacks[2](); callbacks[4](); callbacks[3]()
        """)
        events = self.records()
        self.assertEqual([e["seq"] for e in events], [1, 3, 4])
        self.assertIsNone(events[1]["bombs"])
        self.assertIsNone(events[1]["keys"])
        self.assertEqual(events[1]["coins"], 12)

    def test_multiplayer_suppression_and_missing_values(self):
        self.lua.execute("""
            count = 2; callbacks[1](nil, false); callbacks[2](); callbacks[4]()
            count = 1; callbacks[1](nil, false)
            player.GetNumCoins = function() error('missing') end
            callbacks[2](); count = 2; callbacks[2](); callbacks[4]()
        """)
        events = self.records()
        self.assertEqual([e["kind"] for e in events], ["start", "frame", "end"])
        self.assertIsNone(events[1]["coins"])
        self.assertIsNone(events[1]["boss_hp_on_bottom"])
