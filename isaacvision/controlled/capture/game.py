"""Linux driver for diagnostic captures of the local v1.7.9b extraction."""

from __future__ import annotations

import os
import re
import secrets
import shutil
import subprocess
import tempfile
import time
from contextlib import ExitStack
from hashlib import file_digest, sha256
from pathlib import Path
from typing import Self

from ..io import decode
from ..planning import pilot_start
from ..planning.room_binding import CONTENT, check_stage, mapped_content
from ..planning.rooms import VIEWPORTS
from ..visual.assets import item_sheets, link_resources, read_xml, supplements
from . import display, impact
from .room_seeds import check_goto_seed, check_room_seeds

EXE_HASH = "cf8826406d1dd7e191c7ce7934c28c277d5ddedea285be5fa9c79df00c7fe7d0"
_MOD = Path(__file__).with_name("mod")
OPTIONS = """[Options]
EnableMods=1
EnableDebugConsole=1
SteamCloud=0
TryImportSave=0
Language=0
WindowWidth=854
WindowHeight=480
Fullscreen=1
HudOffset=1.0000
"""
_ROOM_FIELDS = ("type", "variant", "subtype", "shape")
_STAGE = re.compile(r"(?:[1-9]|1[0-3])[abcd]?")
_ROOM = re.compile(r"(?:d|[sx]\.[a-z]{1,32})\.(0|[1-9][0-9]{0,8})")
SPAWN = re.compile(
    r"spawn (2|4|5|9|1000)\.([0-9]{1,4})\.([0-9]{1,5}) ([0-9]{1,4}) ([0-9]{1,4})"
    r"(?: (-?[0-9]{1,2}) (-?[0-9]{1,2}))?"
)
_LIMITS = {"view": (0, 3), "volley": (1, 108), "active": (1, 732), "trinket": (1, 189), "card": (1, 97),
           "pill": (1, 14), "coins": (0, 99), "keys": (0, 99), "bombs": (0, 99),
           "goldenkey": (1, 1), "goldenbomb": (1, 1), "gigabombs": (1, 99),
           "render": (1, 2), "birthright": (1, 1), "passive": (1, 732), "mana": (0, 9)}
_ALIASES = {"secondary": "active", "pocketactive": "active", "backcard": "card",
            "backpill": "pill", "backtrinket": "trinket",
            **{f"passive{i}": "passive" for i in range(4)}}
_OVERLAY_KEYS = {1: "Escape", 2: "grave"}
_ALLOWED = {"curse": (0, 1, 4, 8, 32, 64), "character": (18, 21, 25, 36), "closedoor": (0, 2, 3),
            "overlay": tuple(_OVERLAY_KEYS), "impact": tuple(impact.NAMES)}
_SCENE_CONTROL = re.compile(
    "(" + "|".join(sorted((_LIMITS.keys() - {"passive"}) | _ALIASES.keys() | _ALLOWED.keys()))
    + r") (0|[1-9][0-9]{0,4})"
)


def _identity(name, value):
    # 0073bd30/0073b9d0 and 00768fe0/00796bf0: validate the base identity
    # separately from the display flag. Never discard the flag on readback.
    return value & ~{"trinket": 0x8000, "pill": 0x800}.get(name, 0)


def parse_controls(commands):
    result = {}
    for command in commands:
        if type(command) is not str:
            raise ValueError("unexpected non-text command")
        if match := _SCENE_CONTROL.fullmatch(command):
            name, value = match[1], int(match[2])
            if name in result or ({name, *result} >= {"card", "pill"}):
                raise ValueError("conflicting scene controls")
            domain = _ALIASES.get(name, name)
            if domain in _ALLOWED:
                if value not in _ALLOWED[domain]:
                    raise ValueError(f"unsupported {domain} request")
            else:
                lo, hi = _LIMITS[domain]
                if not lo <= _identity(domain, value) <= hi:
                    raise ValueError(f"{name} outside allowed range")
            result[name] = value
    if "secondary" in result and ("active" not in result or result["secondary"] == result["active"]):
        raise ValueError("secondary requires a distinct primary")
    if "backtrinket" in result and "trinket" not in result:
        raise ValueError("second trinket requires an occupied first slot")
    if (("backcard" in result and "card" not in result)
            or ("backpill" in result and "pill" not in result)
            or ("pocketactive" in result and result.keys() & {"card", "pill"})):
        raise ValueError("invalid pocket arrangement")
    if "character" in result and result.keys() & {
            "active", "secondary", "pocketactive", "card", "pill", "trinket", "coins", "keys", "bombs",
            "goldenkey", "goldenbomb", "gigabombs"}:
        raise ValueError("unsupported character loadout")
    if result.get("gigabombs", 0) > result.get("bombs", 0):
        raise ValueError("Giga count requires an explicit sufficient bomb total")
    if "mana" in result and result.get("character") != 25:
        raise ValueError("mana requires character 25")
    slots = sorted(k for k in result if k.startswith("passive"))
    if slots or "birthright" in result:
        values = {result[k] for k in slots}
        if (result.get("character") != 21 or values & {619, 656}
                or len(values) != len(slots) or slots != [f"passive{i}" for i in range(len(slots))]):
            raise ValueError("invalid passive grid requests")
    return result


def validate_scene(scene: dict) -> None:
    if type(scene) is not dict or scene.keys() != {
        "seed", "stage", "room", "expected", "commands", "tick"
    }:
        raise ValueError("invalid scene fields")
    for field, lo, hi in (("seed", 1, 2**31 - 1), ("tick", 0, 600)):
        if type(scene[field]) is not int or not lo <= scene[field] <= hi:
            raise ValueError(f"invalid {field}")
    for name, pattern in (("stage", _STAGE), ("room", _ROOM)):
        value = scene[name]
        if value is not None and (type(value) is not str or not pattern.fullmatch(value)):
            raise ValueError(f"invalid {name}")
    if scene["room"] is not None:
        check_goto_seed(scene["seed"])
    expected = scene["expected"]
    if expected is not None:
        if (type(expected) is not dict or not set(_ROOM_FIELDS) <= expected.keys()
                or expected.keys() - {*_ROOM_FIELDS, "config_stage_id"}
                or any(type(v) is not int or v < 0 for v in expected.values())
                or not 1 <= expected["shape"] <= 12 or not 1 <= expected["type"] <= 29):
            raise ValueError("invalid expected template")
        if scene["room"] and expected["variant"] != int(scene["room"].split(".")[-1]):
            raise ValueError("inconsistent room variant")
    commands = scene["commands"]
    if type(commands) is not list or len(commands) > 128:
        raise ValueError("invalid commands")
    controls = parse_controls(commands)
    if "impact" in controls:
        impact.check_request(scene, controls["impact"])
    if "volley" in controls:
        count = controls["volley"]
        if (not 9 <= scene["tick"] <= 40 or not scene["stage"] or not scene["room"]
                or not expected or expected["type"] != 1 or expected["shape"] != 1
                or "view" in controls or len(commands) <= count or commands[-count - 1] != f"volley {count}"
                or any(not command.startswith("spawn 9.0.0 ") for command in commands[-count:])):
            raise ValueError("volley requires a final batch of ordinary projectiles in a fixed room")
    if "closedoor" in controls and (
            scene["seed"] != 1234567 or scene["tick"] > 12 or expected is not None
            or scene["stage"] is not None or scene["room"] is not None
            or controls.keys() - {"closedoor", "render"}
            or (len(commands) != len(controls) and not _door_batch(commands, controls))):
        raise ValueError("door events require a single door in the measured fresh room")
    if "overlay" in controls and (len(commands) != 1 or scene["tick"] != 0 or expected is not None
                                  or scene["room"] is not None or scene["stage"] is not None):
        raise ValueError("overlay probes require an unmodified initial room at tick 0")
    if "character" in controls and scene["tick"] < 1:
        raise ValueError("character change requires a settling update")
    if "view" in controls:
        if not scene["room"] or not expected or scene["tick"] < 1:
            raise ValueError("view control requires a confirmed template and settling time")
        if controls["view"] >= VIEWPORTS[expected["shape"]]:
            raise ValueError("view outside requested room shape")
    for command in commands:
        if _SCENE_CONTROL.fullmatch(command):
            continue
        if type(command) is not str or not (match := SPAWN.fullmatch(command)):
            raise ValueError("unsupported scene command")
        kind, variant, subtype, x, y, vx, vy = map(int, match.groups("0"))
        if (x > 1200 or y > 800 or abs(vx) > 50 or abs(vy) > 50
                or subtype > 65535 or (kind == 5 and variant == 100 and not 1 <= subtype <= 732)):
            raise ValueError("spawn parameters out of bounds")
        if kind == 9 and variant == 10:
            raise ValueError("excluded projectile variant")


def render_ordinal(commands):
    """Count presentations of the same update, including frozen UI probes."""
    controls = parse_controls(commands)
    if "impact" in controls:
        return impact.FROZEN.get(controls["impact"], 2)
    return 41 if "overlay" in controls else controls.get("render", 2)


def identity_domains(source: Path) -> dict:
    identities = {"active": set(), "collectible": set(), "trinket": set(), "card": set()}
    for kind, n, _ in item_sheets(source):
        if kind != "trinket":
            identities["collectible"].add(n)
        if kind in ("trinket", "active"):
            identities[kind].add(n)
    for entry in read_xml(source / "resources-dlc3/pocketitems.xml"):
        if entry.tag in ("card", "rune"):
            identities["card"].add(int(entry.attrib["id"]))
    identities["passive"] = identities["collectible"] - identities["active"] - {619, 656}
    return identities


def _door_batch(commands, controls):
    """Only the original seven grids, with any recapture selector last."""
    if type(commands) is not list or not commands or commands[0] != f"closedoor {controls['closedoor']}":
        return False
    end = len(commands)
    if "render" in controls:
        if commands[-1] != f"render {controls['render']}":
            return False
        end -= 1
    return any(commands[1:end] == pilot_start.request(n)[0]["commands"] for n in pilot_start.POSITIONS)


def check_door_event(obs: dict, controls: dict, *, commands=None) -> None:
    """Confirm placement only; the requested door and clock cannot label a pose."""
    if "closedoor" not in controls:
        if "door_setup" in obs:
            raise ValueError("unexpected door event")
        return
    slot = controls["closedoor"]
    doors = obs.get("doors")
    if (type(obs.get("door_setup")) is not int or obs["door_setup"] != slot
            or type(doors) is not list or len(doors) != 3
            or any(type(d) is not dict or type(d.get("slot")) is not int for d in doors)
            or {d["slot"] for d in doors} != {0, 2, 3}):
        raise ValueError("unconfirmed door event")
    if (commands is not None and len(commands) != len(controls)) or obs.get("spawned", []) != []:
        if (not _door_batch(commands, controls) or type(obs.get("seed")) is not int or obs["seed"] != 1234567
                or type(obs.get("tick")) is not int or not 0 <= obs["tick"] <= 12):
            raise ValueError("unconfirmed door projectile setup")
        _check_spawns(obs["seed"], obs.get("spawned"), commands, controls, "door")


def check_volley(obs, controls, commands):
    """Bind both batches to their spawn-time identity, position, velocity and order."""
    if "volley" not in controls:
        if "volley_tick" in obs or "volley_count" in obs:
            raise ValueError("unexpected volley")
        return
    count = controls["volley"]
    spawned, seed, tick = obs.get("spawned"), obs.get("seed"), obs.get("tick")
    if (type(count) is not int or not 1 <= count <= 108 or type(seed) is not int or not 1 <= seed < 2**31
            or type(tick) is not int or not 9 <= tick <= 40
            or type(obs.get("volley_tick")) is not int or obs["volley_tick"] != tick - 4
            or type(obs.get("volley_count")) is not int or obs["volley_count"] != count
            or type(spawned) is not list or not count <= len(spawned) <= 128
            or type(commands) is not list or not count < len(commands) <= 128
            or commands[-count - 1] != f"volley {count}"):
        raise ValueError("unconfirmed volley timing or size")
    if any(not cmd.startswith("spawn 9.0.0 ") for cmd in commands[-count:]):
        raise ValueError("unconfirmed volley spawn order")
    _check_spawns(seed, spawned, commands, controls, "volley")


def _check_spawns(seed, spawned, commands, controls, event):
    requests = [m for cmd in commands if (m := SPAWN.fullmatch(cmd))]
    if (type(seed) is not int or not 1 <= seed < 2**31 or type(spawned) is not list or len(requests) != len(spawned)
            or len(requests) + len(controls) != len(commands)):
        raise ValueError(f"unconfirmed {event} spawn order")
    for index, (item, request) in enumerate(zip(spawned, requests, strict=True)):
        kind, variant, subtype, x, y, vx, vy = map(int, request.groups("0"))
        identity = {"type": kind, "variant": variant, "subtype": subtype, "init_seed": seed + 3 + index}
        pose = {"x": x, "y": y, "vx": vx, "vy": vy}
        if (type(item) is not dict
                or any(type(item.get(k)) is not int or item[k] != v for k, v in identity.items())
                or any(type(item.get(k)) not in (int, float) or item[k] != v for k, v in pose.items())):
            raise ValueError(f"unconfirmed {event} spawn identity or pose")


def check_room_controls(obs: dict, controls: dict, *, commands=None) -> None:
    """Require a native curse readback and bind any requested room controls."""
    check_door_event(obs, controls, commands=commands)
    impact.check_observation(obs, controls.get("impact"))
    check_volley(obs, controls, commands)
    if (commands is not None and not controls.keys() & {"volley", "closedoor"}
            and (len(commands) != len(controls) or obs.get("spawned", []) != [])):
        _check_spawns(obs.get("seed"), obs.get("spawned"), commands, controls, "scene")
    if "view" in controls:
        shape, index, count = obs.get("shape"), obs.get("view_index"), obs.get("view_count")
        if (type(shape) is not int or not 1 <= shape < len(VIEWPORTS)
                or type(count) is not int or count != VIEWPORTS[shape]
                or type(index) is not int or not 0 <= index < count
                or type(controls["view"]) is not int or index != controls["view"]):
            raise ValueError("unconfirmed room viewport")
    elif "view_index" in obs or "view_count" in obs:
        raise ValueError("unexpected room viewport")
    actual = obs.get("curses")
    if type(actual) is not int or ("curse" in controls and actual != controls["curse"]):
        raise ValueError(f"requested curse={controls.get('curse', 'native')}, observed {actual}")


def _confirm_controls(obs, controls, *, commands=None):
    check_room_controls(obs, controls, commands=commands)
    hud = obs["hud"]
    trinkets = hud.get("trinkets")
    if type(trinkets) is not list or len(trinkets) != 2 or any(type(t) is not int for t in trinkets):
        raise ValueError("invalid physical trinket slots")
    if hud["character"] == 25:
        mana, maximum, spells = (hud.get(k) for k in ("poop_mana", "max_poop_mana", "poop_spells"))
        if (type(maximum) is not int or maximum != 9 or type(mana) is not int or not 0 <= mana <= maximum
                or type(spells) is not list or len(spells) != 6
                or any(type(value) is not int or not 1 <= value <= 11 for value in spells)):
            raise ValueError("unconfirmed mana or spell queue")
    actual = {"active": hud["active"][0]["item"], "trinket": trinkets[0], "backtrinket": trinkets[1],
              "card": hud["pockets"][0]["card"], "pill": hud["pockets"][0]["pill"],
              "secondary": hud["active"][1]["item"], "pocketactive": hud["active"][2]["item"],
              "backcard": hud["pockets"][1]["card"], "backpill": hud["pockets"][1]["pill"],
              "character": hud["character"], "mana": hud.get("poop_mana"),
              "render": obs["render_ordinal"],
              **{k: hud[k] for k in ("coins", "keys", "bombs")}}
    for name, value in controls.items():
        if name in ("closedoor", "curse", "volley", "view", "impact"):
            continue
        if name == "overlay":
            if (type(obs.get("overlay")) is not int or obs["overlay"] != value
                    or obs.get("paused") is not True or obs.get("render_ordinal") != 41
                    or obs.get("frame") != 75 or obs.get("room_frame") != 75):
                raise ValueError("overlay setup or frozen presentation not confirmed")
        elif name in ("goldenkey", "goldenbomb", "gigabombs"):
            # The Mod checks setup at observation time. Do not export the
            # hidden flags as icon identities, including the covered gold flag.
            if obs.get("resource_setup_checked") is not True:
                raise ValueError("resource setup was not confirmed")
        elif name.startswith("passive") or name == "birthright":
            if (619 if name == "birthright" else value) not in hud.get("confirmed_inventory", ()):
                raise ValueError(f"unconfirmed {name}={value}")
        elif type(actual[name]) is not int or actual[name] != value:
            raise ValueError(f"requested {name}={value}, observed {actual[name]}")


def _install(source: Path, game: Path) -> None:
    game.mkdir()
    exe = game / "isaac-ng.exe"
    shutil.copyfile(source / exe.name, exe)
    with exe.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != EXE_HASH:
            raise ValueError("unsupported Linux game executable (expected v1.7.9b.J835)")
    (game / "steam_settings").mkdir()
    for name in (
        "Lua5.3.3r.dll", "msvcp140.dll", "OpenAL32.dll", "steam_api.dll", "vcruntime140.dll",
        "steam_settings/configs.app.ini", "steam_settings/steam_appid.txt",
    ):
        shutil.copyfile(source / name, game / name)
    # Never import the installation's mods, save paths, data or Lua startup
    # scripts. The local extraction includes scripts from earlier experiments.
    link_resources(source, game, supplements(source))
    for name in ("resources.jp", "resources.kr"):
        (game / name).symlink_to((source / name).resolve(strict=True))
    scripts = game / "resources/scripts"
    scripts.mkdir(parents=True)
    (scripts / "enums.lua").touch()
    shutil.copyfile(_MOD / "bootstrap.lua", scripts / "main.lua")
    (game / "data").mkdir()
    mod = game / "mods/ivcontrol"
    mod.mkdir(parents=True)
    shutil.copyfile(_MOD / "main.lua", mod / "main.lua")


class Game:
    """Run one isolated Linux game and return diagnostic X11 pixels with Lua observations.

    Notes:
        Use a context manager, one caller and an empty, private scratch directory.
        Each scene starts a fresh seeded run within the same game process.
        Source resources must be trusted and read-only. The caller owns any GL
        output directory. A callback token alone does not certify a presentation.

    Attributes:
        display (str): Private X11 display name while the context is active.
        log_path (Path): Absolute host path of this game's log.txt, valid until exit.
    """

    def __init__(
        self, game_dir: Path, wine: Path, scratch: Path, *, render_threads: int = 2,
        extra_env: dict[str, str] | None = None, mapped_sha256: str | None = None,
    ):
        if type(render_threads) is not int or not 1 <= render_threads <= 64:
            raise ValueError("invalid render_threads")
        self._source = game_dir.resolve(strict=True)
        self._mapped = mapped_sha256
        self._wine = wine.resolve(strict=True)
        self._scratch = scratch.resolve(strict=True)
        if scratch.is_symlink() or self._scratch.is_relative_to(self._source):
            raise ValueError("scratch must be separate from game_dir")
        self._threads = render_threads
        self._extra = dict(extra_env or {})
        for key, value in self._extra.items():
            if (type(key) is not str or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", key)
                    or type(value) is not str or "\0" in value
                    or key.upper().startswith(("WINE", "XDG_"))
                    or key.upper() in {"HOME", "DISPLAY", "XAUTHORITY", "TMPDIR", "TEMP", "TMP",
                                      "PATH", "LP_NUM_THREADS", "LIBGL_ALWAYS_SOFTWARE"}):
                raise ValueError("invalid or reserved game environment override")
        if "IV_GL_LOG" in self._extra and "IV_GL_DIR" not in self._extra:
            raise ValueError("IV_GL_LOG requires IV_GL_DIR")
        if "IV_GL_DIR" in self._extra and not Path(self._extra["IV_GL_DIR"]).is_absolute():
            raise ValueError("IV_GL_DIR must be an absolute host path")
        self._stack: ExitStack | None = None

    def __enter__(self) -> Self:
        import pwd

        if self._stack or any(self._scratch.iterdir()):
            raise ValueError("expected empty private scratch directory")
        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=self._scratch)))
            game = root / "game"
            _install(self._source, game)
            if self._mapped is not None:
                data = mapped_content(self._source)
                if sha256(data).hexdigest() != self._mapped:
                    raise ValueError("private room pack does not match the recipe")
                target = game / "mods/ivcontrol" / CONTENT
                target.parent.mkdir(parents=True)
                with target.open("xb") as stream:
                    if stream.write(data) != len(data):
                        raise OSError("short private room pack write")
            self._mailbox = game / "data/ivcontrol/save1.dat"
            prefix = root / "prefix"
            home = root / "home"
            home.mkdir()
            self._env = {
                "PATH": os.defpath, "HOME": str(home), "TMPDIR": str(root),
                "XDG_CACHE_HOME": str(home / ".cache"), "WINEPREFIX": str(prefix),
                "WINEDEBUG": "-all", "LIBGL_ALWAYS_SOFTWARE": "1",
                "LP_NUM_THREADS": str(self._threads), "ALSOFT_DRIVERS": "null",
                "WINEDLLOVERRIDES": "winemenubuilder.exe=d;winegstreamer=;mscoree=;mshtml=",
            }
            self._x, self._env = stack.enter_context(display.server(self._env))
            self.display = self._env["DISPLAY"]
            stack.callback(self._stop_wine)
            subprocess.run([self._wine, "wineboot", "-u"], env=self._env, cwd=root,
                           stdin=subprocess.DEVNULL, timeout=60, check=True)
            user = pwd.getpwuid(os.getuid()).pw_name
            save = prefix / "drive_c/users" / user / "Documents/My Games/Binding of Isaac Repentance"
            if not save.resolve().is_relative_to(root):
                raise RuntimeError("Wine Documents directory escaped scratch")
            save.mkdir(parents=True)
            (save / "options.ini").write_text(OPTIONS, encoding="ascii")
            self.log_path = save.resolve() / "log.txt"
            env = self._env | self._extra
            if "IV_GL_DIR" in env:
                env["IV_GAME_EXE"] = str(game / "isaac-ng.exe")
                env["IV_GL_MAILBOX"] = str(self._mailbox)
            self._proc = subprocess.Popen(
                [self._wine, "isaac-ng.exe"], cwd=game, env=env,
                stdin=subprocess.DEVNULL, start_new_session=True,
            )
            stack.callback(display.stop, self._proc)
            self._start()
            self._stack = stack.pop_all()
        return self

    def _stop_wine(self) -> None:
        if Path(self._env["WINEPREFIX"]).is_dir():
            for arg in ("-k", "-w"):
                subprocess.run([self._wine.with_name("wineserver"), arg], env=self._env,
                               cwd=self._scratch, timeout=10, check=False)

    def __exit__(self, *_exc) -> None:
        if self._stack:
            stack, self._stack = self._stack, None
            stack.close()

    def _alive(self) -> None:
        for process in (self._x, self._proc):
            if process.poll() is not None:
                raise RuntimeError(f"{process.args[0]} exited: {process.returncode}")

    def _xdo(self, *args: str, check: bool = True) -> str:
        return subprocess.run(["xdotool", *args], env=self._env, cwd=self._scratch,
                              text=True, capture_output=True, check=check, timeout=3).stdout

    def _start(self) -> None:
        deadline = time.monotonic() + 75
        next_key = 0.0
        window = ""
        log = ""
        while time.monotonic() < deadline:
            self._alive()
            if self.log_path.exists():
                with self.log_path.open("rb") as stream:
                    log = stream.read(2**20).decode(errors="replace")
                if "ERR:" in log or 'Error in "Post' in log:
                    raise RuntimeError(f"Lua startup failed: {log[-600:]}")
            if "Lua Debug: IV_READY" in log:
                if "Repentance v1.7.9b.J835" not in log or "HQX4 size: 854x480" not in log:
                    raise RuntimeError("game version or viewport mismatch")
                geometry = self._xdo("getwindowgeometry", "--shell", window).splitlines()
                if not {"WIDTH=854", "HEIGHT=480", "X=0", "Y=0"}.issubset(geometry):
                    raise RuntimeError(f"unexpected game window: {geometry}")
                if self._mailbox.read_bytes() != b"READY":
                    raise RuntimeError("Mod data path mismatch")
                # Without a window manager Xvfb defaults to PointerRoot. Bind
                # this private input stream to the exact window we just checked.
                self._xdo("windowfocus", "--sync", window)
                self._window = int(window)
                self._focus()
                return
            if time.monotonic() >= next_key and "RNG Start Seed:" not in log:
                if not window:
                    window = self._xdo("search", "--onlyvisible", "--name",
                                       "^Binding of Isaac: Repentance$", check=False).strip()
                if window.isdigit():
                    self._xdo("key", "--window", window, "--delay", "120", "Return")
                next_key = time.monotonic() + 0.55
            time.sleep(0.05)
        raise TimeoutError(f"game startup: {log[-500:]}")

    def _focus(self):
        fields = self._xdo("getwindowfocus", "-f", "getwindowgeometry", "--shell").splitlines()
        if fields != [f"WINDOW={self._window}", "X=0", "Y=0", "WIDTH=854", "HEIGHT=480", "SCREEN=0"]:
            raise RuntimeError("game input focus or viewport changed")
        return self._window

    def _send(self, data: bytes) -> None:
        temp = self._mailbox.with_suffix(".tmp")
        with temp.open("xb") as stream:
            stream.write(data)
        temp.replace(self._mailbox)

    def _edge(self, token, marker, deadline):
        wanted = f"{marker} {token}".encode()
        while time.monotonic() < deadline:
            self._alive()
            with self._mailbox.open("rb") as stream:
                data = stream.read(2**20)
            if data == wanted:
                return
            if data.endswith(b"\nEND") or len(data) >= 2**20:
                raise RuntimeError(f"unexpected overlay response: {data[:240]!r}")
            time.sleep(.005)
        raise TimeoutError(f"overlay handshake timed out at {marker}")

    def _overlay_key(self, token, key, *, close=False):
        # The key is held for four presentations. Only the private, focused
        # Xvfb display can receive it. A failed handshake discards the game.
        down, up = ("C", "D") if close else ("P", "U")
        deadline = time.monotonic() + (8 if close else 30)
        self._edge(token, down, deadline)
        self._focus()
        self._xdo("keydown", key)
        try:
            self._send(f"DOWN {token}".encode())
            self._edge(token, up, deadline)
            self._focus()
        finally:
            self._xdo("keyup", key)
        self._send(f"UP {token}".encode())
        if close:
            self._edge(token, "V", deadline)

    def _receive(self, token: str, deadline: float) -> dict:
        while time.monotonic() < deadline:
            self._alive()
            with self._mailbox.open("rb") as stream:
                data = stream.read(2**20)
            if len(data) >= 2**20:
                raise RuntimeError("oversized Lua response")
            if data.endswith(b"\nEND"):
                head, _, body = data[:-4].partition(b"\n")
                if head == f"E {token}".encode():
                    raise RuntimeError(body.decode(errors="replace"))
                if head != f"R {token}".encode():
                    raise RuntimeError("mismatched Lua response")
                response = decode(body)
                if type(response) is not dict:
                    raise ValueError("expected a Lua observation object")
                return response
            time.sleep(0.005)
        raise TimeoutError("Lua capture did not complete; discard this instance")

    def capture(self, scene: dict, *, track_entities: bool = False, scan: bool = False,
                protected: tuple[int, ...] = ()) -> tuple[bytes, dict]:
        """Capture tick updates after placement, from a seeded new run.

        Commands use ``spawn T.V.S X Y [VX VY]`` in game coordinates. ``volley N``
        places the final N ordinary projectiles four updates before capture. The
        diagnostic screenshot is top-left RGB8 and always marked unbound.
        With IV_GL_DIR, IV_ARM and IV_BIND identify successive post-render
        callbacks in the target update; check the GL evidence independently.
        """
        if not self._stack:
            raise RuntimeError("game is not running")
        validate_scene(scene)
        controls = parse_controls(scene["commands"])
        if not hasattr(self, "_identities"):
            self._identities = identity_domains(self._source)
        for name, value in controls.items():
            domain = _ALIASES.get(name, name)
            if domain in self._identities and _identity(domain, value) not in self._identities[domain]:
                raise ValueError(f"unknown {name} identity")
        token = secrets.token_hex(32)
        gl = "IV_GL_DIR" in self._extra
        overlay = controls.get("overlay")
        if (track_entities or scan or "render" in controls or "impact" in controls or overlay) and not gl:
            raise ValueError("tracking and presentation selection require a private EGL layer")
        if scan and (track_entities or "render" in controls or "volley" in controls or overlay or scene["tick"] > 60):
            raise ValueError("scan requires an untracked window of at most 61 updates")
        if (type(protected) is not tuple or len(protected) > 5120
                or any(type(n) is not int or not 1 <= n <= 5120 for n in protected)
                or protected != tuple(sorted(set(protected))) or (protected and not track_entities)):
            raise ValueError("invalid protected source inventory")
        mode = 3 if scan else 2 if track_entities else int(gl)
        lines = [(f"Q {token} {scene['seed']} {scene['stage'] or '-'} {scene['room'] or '-'}"
                  f" {scene['tick']} {mode}")]
        lines.extend(f"!{n}" for n in protected)
        for command in scene["commands"]:
            if match := SPAWN.fullmatch(command):
                kind, variant, subtype = map(int, match.groups()[:3])
                if (kind, variant) == (5, 100) and subtype not in self._identities["collectible"]:
                    raise ValueError("unknown collectible identity")
                if (kind, variant) == (5, 350) and _identity("trinket", subtype) not in self._identities["trinket"]:
                    raise ValueError("unknown trinket identity")
                if (kind, variant) == (5, 300) and subtype not in self._identities["card"]:
                    raise ValueError("unknown card identity")
                if (kind, variant) == (5, 70) and not 1 <= _identity("pill", subtype) <= 14:
                    raise ValueError("unknown pill appearance")
                if match[6] is None:
                    command += " 0 0"
            lines.append(command)
        self._alive()
        log_start = self.log_path.stat().st_size
        self._send(("\n".join(lines) + "\n").encode("ascii"))
        try:
            if overlay:
                self._overlay_key(token, _OVERLAY_KEYS[overlay])
            obs = self._receive(token, time.monotonic() + 30 + scene["tick"] * 0.2)
        except TimeoutError:
            # No cancellation primitive on the game side. A later request
            # must never overwrite an outstanding scene.
            self.__exit__()
            raise
        try:
            before = self._focus()
            pixels = subprocess.run(
                ["import", "-window", "root", "-depth", "8", "rgb:-"],
                cwd=self._scratch, env=self._env, stdout=subprocess.PIPE,
                timeout=3, check=True,
            ).stdout
            if len(pixels) != 854 * 480 * 3:
                raise RuntimeError("wrong X11 pixel count")
            after = self._focus()
            if gl and not scan:
                obs["input_preflight"] = {
                    "format": "iv-x11-input/1", "bind_token": token, "window": self._window,
                    "focus": [before, after], "viewport": [0, 0, 854, 480],
                    "rgb_sha256": sha256(pixels).hexdigest(),
                }
        finally:
            self._send(b"ACK")
        if overlay:
            self._overlay_key(token, "Escape", close=True)
        if (obs["seed"] != scene["seed"] or obs["tick"] != scene["tick"]
                or obs["players"] != 1 or obs["greedy"] is not False or obs["hud_offset"] != 1
                or len(obs["spawned"]) != len(scene["commands"]) - len(controls)):
            raise RuntimeError("unexpected game state")
        _confirm_controls(obs, controls, commands=scene["commands"])
        check_room_seeds(scene, obs)
        check_stage(scene, obs)
        if scene["expected"] is not None:
            for key, value in scene["expected"].items():
                if type(obs.get(key)) is not int or obs[key] != value:
                    raise RuntimeError(f"template {key} mismatch: observed {obs[key]}")
        obs["binding"] = "unbound"
        if gl:
            obs["bind_token"] = token
            with self.log_path.open("rb") as stream:
                stream.seek(log_start)
                log = stream.read(2**20)
            arm, bind = (f"IV_{marker} {token}".encode() for marker in ("ARM", "BIND"))
            obs["gl_markers_logged"] = (
                log.count(arm) == log.count(bind) == 1 and log.index(arm) < log.index(bind)
            )
        return pixels, obs
