"""Offline regressions for the game's local Lua callback entry points."""

import unittest
from pathlib import Path

from lupa.lua53 import LuaRuntime

MAIN_LUA = Path(__file__).resolve().parents[3] / "isaacvision/gym/mod/main.lua"


class LocalLuaEntryTests(unittest.TestCase):
    def _runtime(self):
        lua = LuaRuntime(unpack_returned_tuples=True)
        lua.globals().os.getenv = lambda key: {
            "ISAAC_RL_PORT": "4321",
            "IV_INSTANCE": "0123456789abcdef0123456789abcdef",
            "IV_CONTROL": "mod",
            "IV_CONNECT_TIMEOUT": "2",
            "IV_IDLE_TIMEOUT": "12.5",
            "IV_PAUSE_RENDERS": "3",
        }.get(key)
        lua.execute("package.preload['socket.core'] = function() return {} end")
        lua.globals().Isaac = lua.table()
        lua.globals().Isaac.DebugString = lambda *_: None
        return lua

    def test_missing_official_entry_fails_without_fallback(self):
        lua = self._runtime()
        with self.assertRaisesRegex(Exception, "Isaac Mod API unavailable"):
            lua.execute(MAIN_LUA.read_text(encoding="utf-8"))

    def test_official_registration_receives_native_callback_self(self):
        lua = self._runtime()
        callbacks = lua.table()
        lua.globals().CALLBACKS = callbacks
        lua.globals().RegisterMod = lua.eval("""function(name, api)
          assert(name == 'isaac_rl_bridge' and api == 1)
          local bridge = {}
          function bridge:AddCallback(id, callback)
            CALLBACKS[id] = callback
          end
          return bridge
        end""")
        accessor_calls = []
        lua.globals().GAME_ACCESSOR = lambda: (accessor_calls.append("official"), lua.table())[1]
        lua.globals().Game = lua.eval("function() return GAME_ACCESSOR() end")
        lua.execute(MAIN_LUA.read_text(encoding="utf-8"))
        self.assertIsNotNone(callbacks[1])
        self.assertIsNotNone(callbacks[15])
        native_self = lua.eval("{native=true}")
        # Official callbacks receive the mod instance before their event args.
        self.assertIsNone(callbacks[15](native_self, False))
        self.assertEqual(accessor_calls, ["official"])

    def test_bootstrap_declares_dispatcher_and_unload_and_calls_game_accessor(self):
        lua = self._runtime()
        enabled = []
        accessor_calls = []
        game = lua.table()
        lua.globals().GAME_OBJECT = game
        lua.globals().GAME_ACCESSOR = lambda: (accessor_calls.append("called"), game)[1]
        lua.globals().Game_0 = lua.eval("function() return GAME_ACCESSOR() end")
        # These globals are absent because the package's original placeholders
        # are replaced, not loaded, before this private main.lua runs.
        lua.globals()._RunCallback = None
        lua.globals()._UnloadMod = None
        lua.globals().SET_CALLBACK_STATE = lambda callback_id, state: enabled.append(
            (callback_id, state)
        )
        lua.globals().Isaac.SetBuiltInCallbackState = lua.eval(
            "function(id, state) return SET_CALLBACK_STATE(id, state) end"
        )
        lua.globals().os.getenv = lambda key: {
            "ISAAC_RL_PORT": "4321",
            "IV_INSTANCE": "0123456789abcdef0123456789abcdef",
            "IV_CONTROL": "mod",
            "IV_ISOLATED_BOOTSTRAP": "1",
            "IV_CONNECT_TIMEOUT": "2",
            "IV_IDLE_TIMEOUT": "12.5",
            "IV_PAUSE_RENDERS": "3",
        }.get(key)
        lua.execute(MAIN_LUA.read_text(encoding="utf-8"))
        self.assertEqual(
            {callback_id for callback_id, state in enabled if state}, {1, 2, 13, 15, 16, 17, 18, 19}
        )
        self.assertIsNone(lua.globals()._RunCallback(15, None, False))
        self.assertEqual(accessor_calls, ["called"])
        self.assertTrue(callable(lua.globals()._UnloadMod))
        lua.globals()._UnloadMod()
        self.assertIsNone(lua.globals()._RunCallback(15, None, False))
        self.assertEqual(accessor_calls, ["called"], "unload must stop future callbacks")

    def _connected(self, command):
        lua = self._runtime()
        closed, sent = [], []
        response = iter(command + "\n")
        lua.globals().RECEIVE_CHAR = lambda: next(response, None)
        lua.globals().CLOSE_TRANSPORT = lambda: closed.append(True)
        lua.globals().SEND = sent.append
        lua.execute("""
          GAME = {
            GetNumPlayers=function() return 1 end,
            IsPaused=function() return false end,
            GetFrameCount=function() return 30 end
          }
          PLAYER = {AreControlsEnabled=function() return true end}
          Game_0 = function() return GAME end
          Isaac.GetPlayer = function() return PLAYER end
          TCP = {
            settimeout=function() end,
            connect=function() return true end,
            setoption=function() end,
            send=function(_, data) SEND(data); return #data end,
            receive=function() return RECEIVE_CHAR() end,
            close=function() CLOSE_TRANSPORT() end
          }
          package.preload['socket.core'] = function() return {tcp=function() return TCP end} end
        """)
        lua.globals()._RunCallback = None
        lua.globals()._UnloadMod = None
        lua.globals().Isaac.SetBuiltInCallbackState = lua.eval("function(...) end")
        lua.globals().os.getenv = lambda key: {
            "ISAAC_RL_PORT": "4321",
            "IV_INSTANCE": "0123456789abcdef0123456789abcdef",
            "IV_CONTROL": "mod",
            "IV_ISOLATED_BOOTSTRAP": "1",
            "IV_CONNECT_TIMEOUT": "2",
            "IV_IDLE_TIMEOUT": "12.5",
            "IV_PAUSE_RENDERS": "3",
        }.get(key)
        lua.execute(MAIN_LUA.read_text(encoding="utf-8"))
        self.assertIsNone(lua.globals()._RunCallback(15, None, False))
        self.assertIsNone(lua.globals()._RunCallback(1, None))
        self.assertEqual(closed, [])
        return lua, closed, sent

    def test_bootstrap_unload_closes_an_open_local_transport(self):
        lua, closed, _ = self._connected("RESET")
        lua.globals()._UnloadMod()
        self.assertEqual(closed, [True])

    def test_native_seed_rejection_stops_before_the_host_timeout(self):
        for result in ("Invalid seed.\n", "Invalid seed.", "Invalid seed.\r\n"):
            with self.subTest(result=result):
                lua, closed, sent = self._connected("RESET B91Y 9THH")
                lua.globals().Isaac.ExecuteCommand = lambda _cmd, response=result: response
                lua.globals()._RunCallback(2, None)
                self.assertTrue(sent[-1].endswith("|STOP|invalid_seed\n"))
                self.assertEqual(closed, [True])

    def test_command_output_alone_cannot_confirm_a_reset(self):
        for result in ("", None, "Seed accepted."):
            with self.subTest(result=result):
                lua, closed, sent = self._connected("RESET B91Y 9THH")
                lua.globals().Isaac.ExecuteCommand = lambda _cmd, response=result: response
                lua.globals()._RunCallback(2, None)
                lua.globals()._RunCallback(1, None)
                self.assertEqual(len(sent), 1)
                self.assertTrue(sent[0].endswith("|READY|1|mod\n"))
                self.assertEqual(closed, [])
                lua.globals()._UnloadMod()

    def test_bootstrap_is_not_selected_without_explicit_flag(self):
        lua = self._runtime()
        lua.globals().Game_0 = lua.eval("function() return {} end")
        lua.globals()._RunCallback = None
        lua.globals()._UnloadMod = None
        lua.globals().Isaac.SetBuiltInCallbackState = lua.eval("function(...) end")
        with self.assertRaisesRegex(Exception, "Isaac Mod API unavailable"):
            lua.execute(MAIN_LUA.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
