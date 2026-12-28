from __future__ import annotations

import ctypes.util
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from functools import lru_cache
from pathlib import Path

_MOD = Path(__file__).resolve().parents[3] / "isaacvision/controlled/capture/mod"
_BOOTSTRAP = _MOD / "bootstrap.lua"
_MAIN = _MOD / "main.lua"
_OLD_TOKEN = "a" * 64
_NEW_TOKEN = "b" * 64
_IMPACT_TICKS = {
    1: (12,), 2: (6, 18), 3: (3, 4), 4: (10, 12), 5: (28,),
    6: (43, 50, 56), 7: (56, 58, 60), 8: (0,), 9: (0,),
}

_LIB_RUNNER = r"""
import ctypes, sys

library, script = sys.argv[1], sys.argv[2]
lib = ctypes.CDLL(library)
lib.luaL_newstate.restype = ctypes.c_void_p
lib.lua_close.argtypes = [ctypes.c_void_p]
lib.luaL_openlibs.argtypes = [ctypes.c_void_p]
lib.luaL_loadfilex.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
lib.luaL_loadfilex.restype = ctypes.c_int
lib.lua_pcallk.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_void_p,
]
lib.lua_pcallk.restype = ctypes.c_int
lib.lua_tolstring.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_size_t),
]
lib.lua_tolstring.restype = ctypes.c_char_p

state = lib.luaL_newstate()
if not state:
    sys.stderr.write("luaL_newstate failed\n")
    raise SystemExit(1)
try:
    lib.luaL_openlibs(state)
    status = lib.luaL_loadfilex(state, script.encode(), None)
    if status == 0:
        status = lib.lua_pcallk(state, 0, 0, 0, None, None)
    if status != 0:
        length = ctypes.c_size_t()
        message = lib.lua_tolstring(state, -1, ctypes.byref(length))
        if message:
            sys.stderr.buffer.write(message[:length.value] + b"\n")
        raise SystemExit(status if status else 1)
finally:
    lib.lua_close(state)
"""


def _probe_executable(path: str) -> bool:
    """Return True when *path* runs as a Lua 5.3 interpreter."""
    try:
        completed = subprocess.run(
            [
                path,
                "-E",
                "-e",
                'if _VERSION ~= "Lua 5.3" or not string.pack then os.exit(1) end',
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return completed.returncode == 0


def _lib_command(library: str, script: Path) -> list[str]:
    """Build an isolated Python child command that runs *script* via liblua."""
    return [
        sys.executable,
        "-I",
        "-B",
        "-c",
        _LIB_RUNNER,
        library,
        str(script),
    ]


def _probe_library(library: str) -> bool:
    """Return True when *library* loads and executes as Lua 5.3."""
    with tempfile.TemporaryDirectory(prefix="iv-lua-probe-") as tmp:
        script = Path(tmp) / "probe.lua"
        script.write_text(
            'if _VERSION ~= "Lua 5.3" or not string.pack then os.exit(1) end\n',
            encoding="ascii",
        )
        try:
            completed = subprocess.run(
                _lib_command(library, script),
                cwd=tmp,
                env={"PATH": os.defpath, "HOME": tmp, "TMPDIR": tmp, "LANG": "C"},
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return False
    return completed.returncode == 0


@lru_cache(maxsize=1)
def _discover_runtime() -> tuple[str, str] | None:
    """Locate one usable local Lua 5.3 executable or shared library."""
    executables: list[str] = []
    configured = os.environ.get("IV_TEST_LUA")
    if configured:
        executables.append(configured)
    for name in ("lua5.3", "lua53", "lua"):
        found = shutil.which(name)
        if found and found not in executables:
            executables.append(found)
    for path in executables:
        if _probe_executable(path):
            return ("exe", path)

    libraries: list[str] = []
    configured = os.environ.get("IV_TEST_LUA_LIB")
    if configured:
        libraries.append(configured)
    for name in ("lua5.3", "lua53"):
        found = ctypes.util.find_library(name)
        if found and found not in libraries:
            libraries.append(found)
    for library in libraries:
        if _probe_library(library):
            return ("lib", library)
    return None


def _lua_literal(value: bytes) -> str:
    """Quote bytes as a Lua string literal containing only safe escapes."""
    pieces = ['"']
    for byte in value:
        if 32 <= byte < 127 and byte not in (34, 92):
            pieces.append(chr(byte))
        else:
            pieces.append(f"\\{byte:03d}")
    pieces.append('"')
    return "".join(pieces)


def _request(token: str) -> bytes:
    """Build one syntactically valid request header for *token*."""
    return f"Q {token} 1234567 - - 0 0\n".encode("ascii")


def _packet(token: str, *, seed: int = 1234567, stage: str = "-", room: str = "-",
            tick: int = 0, gl: int = 1, commands: tuple[str, ...] = ("impact 8",)) -> bytes:
    """Build one request packet with explicit commands for the Lua parser."""
    header = f"Q {token} {seed} {stage} {room} {tick} {gl}\n"
    return (header + "".join(f"{command}\n" for command in commands)).encode("ascii")


def _load_step(step: dict) -> str:
    """Serialise one scripted LoadModData outcome for the Lua harness."""
    if "raise" in step:
        fields = [f"raise = {_lua_literal(step['raise'].encode('utf-8'))}"]
    else:
        value = step.get("data")
        fields = ["data = " + ("nil" if value is None else _lua_literal(value))]
    fields.append("fail_seed = " + ("true" if step.get("fail_seed") else "false"))
    return "{" + ", ".join(fields) + "}"


def _build_harness(loads: list[dict]) -> str:
    """Generate a Lua harness with minimal Isaac stubs around the real Mod."""
    table = ",\n        ".join(_load_step(step) for step in loads)
    bootstrap = _lua_literal(str(_BOOTSTRAP).encode("utf-8"))
    main = _lua_literal(str(_MAIN).encode("utf-8"))
    return f"""-- Generated isolated harness: no game process or real mod data files.
if _VERSION ~= "Lua 5.3" or not string.pack then error("expected Lua 5.3", 0) end

local function hex(value)
    local bytes = {{}}
    for index = 1, #value do
        bytes[index] = string.format("%02X", value:byte(index))
    end
    return table.concat(bytes)
end

local function emit(tag, value)
    io.write(tag, " ", hex(tostring(value)), "\\n")
end

local loads = {{
        {table}
}}
local load_index, active = 0, nil

Isaac = {{
    RegisterMod = function(_, name, version)
        emit("REGISTER", tostring(name) .. ":" .. tostring(version))
    end,
    SetBuiltInCallbackState = function(id, enabled)
        emit("CALLBACK", tostring(id) .. ":" .. tostring(enabled))
    end,
    LoadModData = function(_)
        load_index = load_index + 1
        local step = loads[load_index]
        if not step then error("unexpected LoadModData call #" .. load_index, 0) end
        active = step
        if step.raise then
            emit("LOAD", "raise:" .. step.raise)
            error(step.raise, 0)
        end
        emit("LOAD", "value:" .. tostring(step.data))
        return step.data
    end,
    SaveModData = function(_, data)
        emit("SAVE", data)
    end,
    DebugString = function(message)
        emit("DEBUG", message)
    end,
    ExecuteCommand = function(command)
        emit("COMMAND", command)
        if active and active.fail_seed and command:match("^seed ") then
            return "controlled seed rejection"
        end
        return ""
    end,
}}

Seeds = {{
    Seed2String = function(seed) return tostring(seed) .. " " end,
    String2Seed = function(text) return tonumber(text:match("^(%d+)")) end,
}}

function Game_0() return {{}} end

dofile({bootstrap})
dofile({main})
_RunCallback(1)
for _ = 1, #loads do
    _RunCallback(1)
end
emit("DONE", "")
"""


def _error_token(payload: bytes) -> bytes | None:
    """Extract the token field of an ``E <token>\\n...\\nEND`` packet."""
    if not payload.endswith(b"\nEND"):
        return None
    head, separator, _body = payload[:-4].partition(b"\n")
    if not separator or not head.startswith(b"E "):
        return None
    return head[2:]


@unittest.skipUnless(
    _discover_runtime(),
    "Lua 5.3 runtime unavailable (set IV_TEST_LUA or IV_TEST_LUA_LIB)",
)
class _LuaMailboxTests(unittest.TestCase):
    """Exercise real Mod mailbox error binding in isolated Lua 5.3 children."""

    def _run_loads(self, loads: list[dict]) -> list[tuple[str, bytes]]:
        """Run one fresh Lua subprocess and decode its framed records."""
        runtime = _discover_runtime()
        if runtime is None:
            raise AssertionError("Lua 5.3 runtime disappeared during the test")
        kind, path = runtime
        with tempfile.TemporaryDirectory(prefix="iv-lua-mailbox-") as tmp:
            script = Path(tmp) / "harness.lua"
            script.write_text(_build_harness(loads), encoding="utf-8")
            if kind == "exe":
                command = [path, "-E", str(script)]
            else:
                command = _lib_command(path, script)
            try:
                completed = subprocess.run(
                    command,
                    cwd=tmp,
                    env={"PATH": os.defpath, "HOME": tmp, "TMPDIR": tmp, "LANG": "C"},
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=15,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise AssertionError(
                    f"Lua mailbox harness timed out after 15s: {command!r}"
                ) from exc
            except OSError as exc:
                raise AssertionError(
                    f"could not start Lua runtime {kind} {path}: {exc}"
                ) from exc

        diagnostics = (
            f"runtime={kind} {path}, returncode={completed.returncode}\n"
            f"stdout={completed.stdout!r}\nstderr={completed.stderr!r}"
        )
        records: list[tuple[str, bytes]] = []
        for line in completed.stdout.splitlines():
            tag, separator, encoded = line.partition(b" ")
            if not separator:
                raise AssertionError(
                    f"malformed Lua harness record {line!r}\n{diagnostics}"
                )
            try:
                value = bytes.fromhex(encoded.decode("ascii"))
                records.append((tag.decode("ascii"), value))
            except (UnicodeDecodeError, ValueError) as exc:
                raise AssertionError(
                    f"invalid Lua harness record {line!r}\n{diagnostics}"
                ) from exc
        if completed.returncode != 0 or ("DONE", b"") not in records:
            raise AssertionError(f"Lua mailbox harness failed\n{diagnostics}")
        self.assertEqual(records[-1], ("DONE", b""), diagnostics)
        return records

    def test_failure_before_read_or_invalid_header_reports_dash(self) -> None:
        old = _OLD_TOKEN.encode("ascii")
        cases = (
            ("load raises", {"raise": "controlled load failure"}),
            ("load returns nil", {"data": None}),
            ("duplicate request", {"data": _request(_OLD_TOKEN)}),
            ("incomplete header", {"data": b"Q " + old}),
            ("invalid header fields", {"data": b"Q bad\n"}),
            (
                "short header token",
                {
                    "data": (b"Q " + b"a" * 63 + b" 1234567 - - 0 0\n"),
                },
            ),
        )
        for name, step in cases:
            with self.subTest(case=name):
                records = self._run_loads(
                    [
                        {"data": _request(_OLD_TOKEN), "fail_seed": True},
                        step,
                    ]
                )
                saves = [data for tag, data in records if tag == "SAVE"]
                self.assertEqual(
                    len(saves),
                    3,
                    f"{name}: expected READY, old error and new error; records={records!r}",
                )
                self.assertEqual(saves[0], b"READY", name)
                self.assertEqual(
                    _error_token(saves[1]),
                    old,
                    f"{name}: previous valid job must bind its own token: {saves[1]!r}",
                )
                self.assertNotEqual(
                    _error_token(saves[2]),
                    old,
                    f"{name}: invalid request reused previous token: {saves[2]!r}",
                )
                self.assertEqual(
                    _error_token(saves[2]),
                    b"-",
                    f"{name}: invalid request must report E -: {saves[2]!r}",
                )

    def test_mixed_door_grid_is_verified_before_starting_the_run(self):
        from isaacvision.controlled.planning import pilot_start

        grids = [pilot_start.request(n)[0]["commands"] for n in pilot_start.POSITIONS]
        shots = grids[1]
        valid = [["closedoor 3", *grid, *tail] for grid in grids for tail in ([], ["render 1"], ["render 2"])]
        invalid = [
            ["closedoor 3", "spawn 9.0.0 111 175 0 0"],
            ["closedoor 3", *reversed(shots)],
            ["closedoor 3", *shots[:-1]],
            ["closedoor 3", *shots, "render 3"],
            ["closedoor 3", "render 1", *shots],
            [*shots, "closedoor 3"],
        ]
        for commands in valid + invalid:
            with self.subTest(count=len(commands), start=commands[0], last=commands[-1]):
                packet = _request(_NEW_TOKEN) + ("\n".join(commands) + "\n").encode("ascii")
                records = self._run_loads([{"data": packet, "fail_seed": True}])
                save, = [data for tag, data in records if tag == "SAVE" and data != b"READY"]
                self.assertEqual(_error_token(save), _NEW_TOKEN.encode("ascii"))
                self.assertEqual(any(tag == "COMMAND" for tag, _ in records), commands in valid)

    def test_impact_parser_accepts_supported_requests(self) -> None:
        token = _NEW_TOKEN
        cases = []
        for event, ticks in _IMPACT_TICKS.items():
            for tick in ticks:
                cases.append((
                    f"event={event} tick={tick}",
                    _packet(token, tick=tick, commands=(f"impact {event}",)),
                    1234567,
                ))
        cases.extend([
            ("destination", _packet(
                token, seed=437362467, stage="10a", room="d.87", tick=50,
                commands=("impact 6",),
            ), 437362467),
            ("maximum seed", _packet(
                token, seed=2147483516, stage="1", room="d.36", tick=12,
                commands=("impact 1",),
            ), 2147483516),
        ])
        for name, packet, seed in cases:
            with self.subTest(case=name):
                records = self._run_loads([{"data": packet}])
                errors = [
                    data for tag, data in records
                    if tag == "SAVE" and data != b"READY"
                ]
                self.assertEqual(errors, [], f"{name}: {records!r}")
                self.assertEqual(
                    [data for tag, data in records if tag == "COMMAND"],
                    [f"seed {seed} ".encode("ascii")],
                    name,
                )

    def test_impact_parser_rejects_invalid_requests(self) -> None:
        token = _NEW_TOKEN
        cases = (
            ("wrong tick", _packet(token, tick=11, commands=("impact 1",))),
            ("wrong delayed tick", _packet(token, tick=7, commands=("impact 2",))),
            ("frozen nonzero tick", _packet(token, tick=1, commands=("impact 8",))),
            ("unknown event zero", _packet(token, tick=0, commands=("impact 0",))),
            ("unknown event", _packet(token, tick=0, commands=("impact 10",))),
            ("padded event", _packet(token, tick=12, commands=("impact 01",))),
            ("truncated event", _packet(token, tick=12, commands=("impact",))),
            ("curse control", _packet(
                token, tick=12, commands=("impact 1", "curse 0"),
            )),
            ("overlay control", _packet(
                token, tick=12, commands=("impact 1", "overlay 1"),
            )),
            ("render control", _packet(
                token, tick=12, commands=("impact 1", "render 1"),
            )),
            ("spawn command", _packet(
                token, tick=12, commands=("impact 1", "spawn 9.0.0 100 100 0 0"),
            )),
            ("duplicate impact", _packet(
                token, tick=12, commands=("impact 1", "impact 1"),
            )),
            ("no EGL layer", _packet(token, tick=12, gl=0, commands=("impact 1",))),
            ("frozen destination 8", _packet(
                token, stage="1", room="d.36", tick=0, commands=("impact 8",),
            )),
            ("frozen destination 9", _packet(
                token, stage="1", room="d.36", tick=0, commands=("impact 9",),
            )),
            ("destination missing stage", _packet(
                token, room="d.36", tick=12, commands=("impact 1",),
            )),
            ("fresh start wrong seed", _packet(
                token, seed=1234568, tick=12, commands=("impact 1",),
            )),
            ("fresh start with stage", _packet(
                token, stage="1", tick=12, commands=("impact 1",),
            )),
            ("seed above bound", _packet(
                token, seed=2147483517, stage="1", room="d.36", tick=12,
                commands=("impact 1",),
            )),
        )
        for name, packet in cases:
            with self.subTest(case=name):
                records = self._run_loads([{"data": packet}])
                saves = [data for tag, data in records if tag == "SAVE"]
                self.assertEqual(
                    len(saves),
                    2,
                    f"{name}: expected READY and bound error; records={records!r}",
                )
                self.assertEqual(saves[0], b"READY", name)
                self.assertEqual(_error_token(saves[1]), token.encode("ascii"), name)
                self.assertEqual(records[-1], ("DONE", b""), name)
                self.assertEqual(
                    [data for tag, data in records if tag == "COMMAND"], [], name,
                )

    def test_failure_after_header_binding_reports_current_token(self) -> None:
        old = _OLD_TOKEN.encode("ascii")
        new = _NEW_TOKEN.encode("ascii")
        records = self._run_loads(
            [
                {"data": _request(_OLD_TOKEN), "fail_seed": True},
                {"data": _request(_NEW_TOKEN), "fail_seed": True},
            ]
        )
        saves = [data for tag, data in records if tag == "SAVE"]
        self.assertEqual(
            len(saves),
            3,
            f"expected READY, old error and current error; records={records!r}",
        )
        self.assertEqual(saves[0], b"READY")
        self.assertEqual(_error_token(saves[1]), old)
        self.assertNotEqual(
            _error_token(saves[2]),
            old,
            f"new request reused previous token: {saves[2]!r}",
        )
        self.assertEqual(
            _error_token(saves[2]),
            new,
            f"bound request error must use current token: {saves[2]!r}",
        )
