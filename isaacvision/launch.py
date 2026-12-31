"""One local game, Wine prefix, display, input stream and loopback port per process."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
import hashlib
import os
from pathlib import Path
import secrets
import select
import shutil
import signal
import socket
import struct
import subprocess
import tempfile
import threading
from time import monotonic

from Xlib import X, XK, display, error
from Xlib.ext import xtest

from .env import IsaacEnv
from .x11 import GameWindow, find_game


ROOT = Path(__file__).resolve().parents[1]
GAME = ROOT / "runs/game"
CORE = ROOT / "runs/m0-deps/socket/core.dll"
GAME_SHA = "cf8826406d1dd7e191c7ce7934c28c277d5ddedea285be5fa9c79df00c7fe7d0"
_TEST_MAIN = "b863abc846b6e9d591a1386a0621acefa867a5669b01cb76e62d1021fe2fbc33"
_OPTIONS = """[Options]
EnableMods=1
EnableDebugConsole=0
FadedConsoleDisplay=0
SaveCommandHistory=0
SteamCloud=0
TryImportSave=0
PauseOnFocusLost=1
MouseControl=0
WindowWidth=854
WindowHeight=480
MaxRenderScale=1
Fullscreen=0
VSync=0
MusicVolume=0
MusicEnabled=0
SFXVolume=0
"""


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _stage(root: Path) -> bool:
    """Prepare a disposable install. Link only static game resources."""
    if _digest(GAME / "isaac-ng.exe") != GAME_SHA:
        raise ValueError("this build requires the verified local J835 executable")
    if not CORE.is_file():
        raise FileNotFoundError(f"build LuaSocket first: {CORE}")
    game = root / "game"
    game.mkdir()
    for path in GAME.iterdir():
        if path.is_symlink():
            raise ValueError(f"unexpected symlink: {path.name}")
        target = game / path.name
        if path.name == "resources":
            target.mkdir()
            for item in path.iterdir():
                if item.name != "scripts":
                    (target / item.name).symlink_to(item)
        elif path.name.startswith(("resources.", "resources-")):
            target.symlink_to(path)
        elif path.name == "steam_settings":
            shutil.copytree(path, target)
        elif path.suffix.lower() in (".exe", ".dll"):
            shutil.copyfile(path, target)
    for directory in ("data", "mods"):
        (game / directory).mkdir()
    scripts = game / "resources/scripts"
    source = GAME / "resources/scripts"
    bootstrap = _digest(source / "main.lua") == _TEST_MAIN
    if bootstrap:
        # Never execute the previous experiment's hard-coded game commands.
        scripts.mkdir()
        (scripts / "enums.lua").write_text("-- local M0 bootstrap\n")
        shutil.copyfile(ROOT / "mod/main.lua", scripts / "main.lua")
    else:
        shutil.copytree(source, scripts)
        shutil.copytree(ROOT / "mod", game / "mods/isaac_rl_bridge")
    (scripts / "socket").mkdir(exist_ok=True)
    shutil.copyfile(CORE, scripts / "socket/core.dll")
    saves = root / "home/Documents/My Games/Binding of Isaac Repentance"
    saves.mkdir(parents=True)
    (saves / "options.ini").write_text(_OPTIONS, newline="\r\n")
    return bootstrap


def _stop(proc):
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=3)
        except ProcessLookupError:
            proc.wait(timeout=3)


def _shutdown(server, env):
    for flag in ("-k", "-w"):
        subprocess.run([*server, flag], env=env, timeout=10, check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _configure(binary, root, env, log):
    # Wine may still decorate the window under Xvfb; discovery also checks
    # the GL client of the titled top-level.
    subprocess.run([binary, "reg", "add", r"HKCU\Software\Wine\X11 Driver",
                    "/v", "Decorated", "/d", "N", "/f"],
                   cwd=root / "game", env=env, stdout=log, stderr=subprocess.STDOUT,
                   stdin=subprocess.DEVNULL, timeout=80, check=True)
    for user in (root / "prefix/drive_c/users").iterdir():
        if user.name == "Public":
            continue
        folder = (user / "Documents/My Games/Binding of Isaac Repentance").resolve()
        if not folder.is_relative_to(root):
            raise ValueError("Wine documents path escaped the sandbox")
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "options.ini").write_text(_OPTIONS, newline="\r\n")


@contextmanager
def _display(root: Path, startup_timeout):
    """Use an authenticated private X server, never the caller's desktop."""
    auth = root / "auth"
    # FamilyLocal, any display number. Xvfb assigns the number atomically.
    fields = (socket.gethostname().encode(), b"", b"MIT-MAGIC-COOKIE-1", secrets.token_bytes(16))
    auth.write_bytes(struct.pack(">H", 256) +
                     b"".join(struct.pack(">H", len(f)) + f for f in fields))
    auth.chmod(0o600)
    with ExitStack() as stack:
        reader, writer = os.pipe()
        stack.callback(os.close, reader)
        try:
            proc = subprocess.Popen(
                ["Xvfb", "-displayfd", str(writer), "-auth", str(auth), "-nolisten", "tcp",
                 "-noreset", "-screen", "0", "1024x768x24"],
                pass_fds=(writer,), start_new_session=True, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            stack.callback(_stop, proc)
        finally:
            os.close(writer)
        if not select.select([reader], [], [], 10)[0]:
            raise TimeoutError("Xvfb startup timed out")
        number = os.read(reader, 32).strip()
        if not number.isdigit():
            raise OSError("Xvfb failed to reserve a display")
        old = os.environ.get("XAUTHORITY")
        os.environ["XAUTHORITY"] = str(auth)
        # python-xlib has no reply deadline. Terminating only our private
        # server unblocks all clients, including a stalled keyboard guard.
        stop = threading.Event()
        deadline = monotonic() + startup_timeout

        def set_limit(seconds):
            nonlocal deadline
            deadline = monotonic() + seconds

        def watchdog():
            while not stop.wait(0.25):
                if monotonic() >= deadline:
                    proc.kill()
                    return

        watch = threading.Thread(target=watchdog, name="iv-xvfb", daemon=True)
        watch.start()
        try:
            yield ":" + number.decode(), set_limit
        finally:
            stop.set()
            watch.join(timeout=1)
            if old is None:
                del os.environ["XAUTHORITY"]
            else:
                os.environ["XAUTHORITY"] = old


def _start_run(name, xid, listener, deadline):
    # Only bootstrap Enter in the isolated game before the first connection.
    # No window pixels are read while navigating menus.
    conn = display.Display(name)
    try:
        window = conn.create_resource_object("window", xid)
        parent = window.query_tree().parent
        target = window if parent.id == conn.screen().root.id else parent
        conn.set_input_focus(target, X.RevertToParent, X.CurrentTime)
        conn.sync()
        code = conn.keysym_to_keycode(XK.XK_Return)
        while monotonic() < deadline:
            if select.select([listener], [], [], 0.45)[0]:
                return
            if getattr(conn.get_input_focus().focus, "id", None) not in (xid, target.id):
                raise OSError("lost foreground during game startup")
            xtest.fake_input(conn, X.KeyPress, code)
            conn.sync()
            try:
                select.select([listener], [], [], 0.12)
            finally:
                xtest.fake_input(conn, X.KeyRelease, code)
                conn.sync()
        raise TimeoutError("game started but the local Mod did not connect")
    finally:
        conn.close()


@contextmanager
def open_game(*, wine: str, control="mod", verified=(), probe=False, recorder=None,
              startup_timeout=150, timeout=15, scratch: Path | None = None):
    """Launch one single-player diagnostic game; never share a process across displays."""
    if control not in ("mod", "keyboard") or not 0 < startup_timeout <= 600:
        raise ValueError("invalid controller or startup deadline")
    binary = shutil.which(wine)
    if binary is None:
        raise FileNotFoundError(f"missing Wine launcher: {wine}")
    with ExitStack() as stack:
        root = Path(stack.enter_context(tempfile.TemporaryDirectory(
            prefix="iv-m0-", dir=scratch or "/tmp/opencode"))).resolve()
        bootstrap = _stage(root)
        name, display_limit = stack.enter_context(_display(root, startup_timeout))
        instance = secrets.token_hex(16)
        listener = stack.enter_context(socket.socket())
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(2)
        env = dict(os.environ, DISPLAY=name, HOME=str(root / "home"), WINEPREFIX=str(root / "prefix"),
                   IV_INSTANCE=instance, ISAAC_RL_PORT=str(listener.getsockname()[1]),
                   IV_CONTROL=control, IV_ISOLATED_BOOTSTRAP="1" if bootstrap else "0",
                   ALSOFT_DRIVERS="null", WINEDLLOVERRIDES="mscoree,mshtml=",
                   LP_NUM_THREADS=os.getenv("LP_NUM_THREADS", "6"))
        log = stack.enter_context((root / "wine.log").open("wb"))
        deadline = monotonic() + startup_timeout
        binary = str(Path(binary).absolute())
        server = Path(binary).with_name("wineserver")
        stack.callback(_shutdown, [str(server)] if server.is_file() else [binary, "--wineserver"], env)
        _configure(binary, root, env, log)
        proc = subprocess.Popen([binary, "isaac-ng.exe", "--luadebug"],
                                cwd=root / "game", env=env, start_new_session=True,
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        stack.callback(_stop, proc)
        try:
            xid = None
            while monotonic() < deadline:
                if proc.poll() is not None:
                    raise OSError(f"Wine exited during initialization ({proc.returncode})")
                xid = find_game(name)
                if xid is not None:
                    break
                if select.select([listener], [], [], 0.25)[0]:
                    raise OSError("unexpected connection before window ready")
            if not xid:
                raise TimeoutError("no 854x480 game client")
            _start_run(name, xid, listener, deadline)
            conn, _ = listener.accept()
            stack.enter_context(conn)
            listener.close()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            window = GameWindow(name, xid, deadline=display_limit)
            stack.callback(window.close)
            if control == "keyboard":
                window.watch(conn)
            session = IsaacEnv(window, conn, instance, control=control, verified=verified,
                               probe=probe, recorder=recorder, timeout=timeout, stop_game=lambda: _stop(proc))
            session.isolation = dict(display=name, port=conn.getsockname()[1], prefix=root.name)
            stack.callback(session.close)
            yield session
        except (OSError, ValueError, error.XError) as exc:
            # Surface bounded context before removing our disposable prefix.
            for path in [root / "wine.log", *root.glob("prefix/drive_c/users/*/Documents/My Games/*/log.txt")]:
                with path.open("rb") as f:
                    f.seek(max(0, path.stat().st_size - 1500))
                    exc.add_note(path.name + ": " + f.read().decode(errors="replace"))
            raise
