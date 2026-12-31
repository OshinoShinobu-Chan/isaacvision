"""One local game, Wine prefix, display, input stream and loopback port per process."""

from __future__ import annotations

import hashlib
import os
import secrets
import select
import shutil
import signal
import socket
import struct
import subprocess
import tempfile
import threading
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path
from time import monotonic

from Xlib import XK, X, display, error
from Xlib.ext import xtest

from ..bridge.actions import CANDIDATES
from ..bridge.x11 import GameWindow, find_game
from ..config import Config, Timeouts, load_config
from .core import IsaacEnv

ROOT = Path(__file__).resolve().parents[2]
GAME_SHA = "cf8826406d1dd7e191c7ce7934c28c277d5ddedea285be5fa9c79df00c7fe7d0"
_TEST_MAIN = "b863abc846b6e9d591a1386a0621acefa867a5669b01cb76e62d1021fe2fbc33"
# python-xlib reads XAUTHORITY from the process, including in the keyboard guard.
_SESSION_LOCK = threading.Lock()


def _options(config: Config) -> str:
    # Keep the private session windowed, muted and isolated from existing saves.
    view = config.display
    return f"""[Options]
EnableMods=1
EnableDebugConsole=0
FadedConsoleDisplay=0
SaveCommandHistory=0
SteamCloud=0
TryImportSave=0
PauseOnFocusLost=1
MouseControl=0
WindowWidth={view.width}
WindowHeight={view.height}
MaxRenderScale={view.max_render_scale}
Fullscreen=0
VSync={int(view.vsync)}
MusicVolume=0
MusicEnabled=0
SFXVolume=0
"""


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _stage(root: Path, config: Config) -> bool:
    """Prepare a disposable install. Link only static game resources."""
    install = config.paths.game_dir
    core = config.paths.luasocket
    if _digest(install / "isaac-ng.exe") != GAME_SHA:
        raise ValueError("this build requires the verified local J835 executable")
    if not core.is_file():
        raise FileNotFoundError(f"build LuaSocket first: {core}")
    game = root / "game"
    game.mkdir()
    for path in install.iterdir():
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
    source = install / "resources/scripts"
    bootstrap = _digest(source / "main.lua") == _TEST_MAIN
    if bootstrap:
        # Never execute the previous experiment's hard-coded game commands.
        scripts.mkdir()
        (scripts / "enums.lua").write_text("-- local IsaacVision bootstrap\n")
        shutil.copyfile(ROOT / "mod/main.lua", scripts / "main.lua")
    else:
        shutil.copytree(source, scripts)
        shutil.copytree(ROOT / "mod", game / "mods/isaac_rl_bridge")
    (scripts / "socket").mkdir(exist_ok=True)
    shutil.copyfile(core, scripts / "socket/core.dll")
    saves = root / "home/Documents/My Games/Binding of Isaac Repentance"
    saves.mkdir(parents=True)
    (saves / "options.ini").write_text(_options(config), newline="\r\n")
    return bootstrap


def _stop(proc, timeout):
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=timeout)
        except ProcessLookupError:
            proc.wait(timeout=timeout)


def _shutdown(server, env, timeout):
    for flag in ("-k", "-w"):
        subprocess.run(
            [*server, flag],
            env=env,
            timeout=timeout,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def _configure(binary, root, env, log, config):
    # Wine may still decorate the window under Xvfb; discovery also checks
    # the GL client of the titled top-level.
    subprocess.run(
        [
            binary,
            "reg",
            "add",
            r"HKCU\Software\Wine\X11 Driver",
            "/v",
            "Decorated",
            "/d",
            "N",
            "/f",
        ],
        cwd=root / "game",
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        timeout=config.timeouts.wine_setup,
        check=True,
    )
    for user in (root / "prefix/drive_c/users").iterdir():
        if user.name == "Public":
            continue
        folder = (user / "Documents/My Games/Binding of Isaac Repentance").resolve()
        if not folder.is_relative_to(root):
            raise ValueError("Wine documents path escaped the sandbox")
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "options.ini").write_text(_options(config), newline="\r\n")


@contextmanager
def _display(root: Path, config: Config):
    """Use an authenticated private X server, never the caller's desktop."""
    times = config.timeouts
    auth = root / "auth"
    # FamilyLocal, any display number. Xvfb assigns the number atomically.
    fields = (socket.gethostname().encode(), b"", b"MIT-MAGIC-COOKIE-1", secrets.token_bytes(16))
    auth.write_bytes(
        struct.pack(">H", 256) + b"".join(struct.pack(">H", len(f)) + f for f in fields)
    )
    auth.chmod(0o600)
    with ExitStack() as stack:
        reader, writer = os.pipe()
        stack.callback(os.close, reader)
        try:
            proc = subprocess.Popen(
                [
                    config.paths.xvfb,
                    "-displayfd",
                    str(writer),
                    "-auth",
                    str(auth),
                    "-nolisten",
                    "tcp",
                    "-noreset",
                    "-screen",
                    "0",
                    config.display.screen,
                ],
                pass_fds=(writer,),
                start_new_session=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            stack.callback(_stop, proc, times.stop)
        finally:
            os.close(writer)
        if not select.select([reader], [], [], times.display_start)[0]:
            raise TimeoutError("Xvfb startup timed out")
        number = os.read(reader, 32).strip()
        if not number.isdigit():
            raise OSError("Xvfb failed to reserve a display")
        old = os.environ.get("XAUTHORITY")
        os.environ["XAUTHORITY"] = str(auth)
        # python-xlib has no reply deadline. Terminating only our private
        # server unblocks all clients, including a stalled keyboard guard.
        stop = threading.Event()
        deadline = monotonic() + times.startup

        def set_limit(seconds):
            nonlocal deadline
            deadline = monotonic() + seconds

        def watchdog():
            while not stop.wait(times.poll):
                if monotonic() >= deadline:
                    proc.kill()
                    return

        watch = threading.Thread(target=watchdog, name="iv-xvfb", daemon=True)
        watch.start()
        try:
            yield ":" + number.decode(), set_limit
        finally:
            stop.set()
            watch.join(timeout=times.stop)
            if old is None:
                os.environ.pop("XAUTHORITY", None)
            else:
                os.environ["XAUTHORITY"] = old


def _start_run(name, xid, listener, deadline, times: Timeouts):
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
            if select.select([listener], [], [], times.menu_interval)[0]:
                return
            if getattr(conn.get_input_focus().focus, "id", None) not in (xid, target.id):
                raise OSError("lost foreground during game startup")
            xtest.fake_input(conn, X.KeyPress, code)
            conn.sync()
            try:
                select.select([listener], [], [], times.menu_hold)
            finally:
                xtest.fake_input(conn, X.KeyRelease, code)
                conn.sync()
        raise TimeoutError("game started but the local Mod did not connect")
    finally:
        conn.close()


def open_game(
    *,
    config: Config | str | Path | None = None,
    wine: str | None = None,
    action_report: str | Path | None = None,
    control: str | None = None,
    recorder=None,
    startup_timeout=None,
    timeout=None,
):
    """Validate an action report, then return an isolated game context manager.

    Explicit arguments override the selected TOML. The configuration is read once
    per call, before starting any processes.
    """
    from ..diagnostics import verified_actions

    cfg = load_config(config)
    if wine is not None:
        cfg = replace(cfg, paths=replace(cfg.paths, wine=wine))
    if control is not None:
        cfg = replace(cfg, runtime=replace(cfg.runtime, control=control))
    overrides = {"startup": startup_timeout, "step": timeout}
    times = replace(cfg.timeouts, **{k: v for k, v in overrides.items() if v is not None})
    cfg = replace(cfg, timeouts=times)
    allowed = verified_actions(action_report, config=cfg)
    if recorder is not None:
        recorder.bind_size(cfg.display.size)
    return _session(cfg, allowed, recorder)


def open_comparison(*, config: Config, control: str, authorized: bool):
    """Allow the two explicitly authorized diagnostic clients to test candidate masks."""
    if authorized is not True:
        raise PermissionError("action comparison requires local authorization")
    cfg = replace(config, runtime=replace(config.runtime, control=control))
    return _session(cfg, CANDIDATES, comparison=True)


def _environment(config: Config, root: Path, name: str, instance: str, port: int, bootstrap: bool):
    paths, runtime = config.paths, config.runtime
    env = dict(
        os.environ,
        DISPLAY=name,
        HOME=str(root / "home"),
        WINEPREFIX=str(root / "prefix"),
        IV_INSTANCE=instance,
        ISAAC_RL_PORT=str(port),
        IV_CONTROL=runtime.control,
        IV_COMPARISON="0",
        IV_ISOLATED_BOOTSTRAP="1" if bootstrap else "0",
        IV_CONNECT_TIMEOUT=str(config.timeouts.connect),
        IV_IDLE_TIMEOUT=str(config.timeouts.idle),
        IV_PAUSE_RENDERS=str(config.display.pause_renders),
        ALSOFT_DRIVERS="null",
        WINEDLLOVERRIDES="mscoree,mshtml=",
        LIBGL_ALWAYS_SOFTWARE=str(int(runtime.software_rendering)),
        LP_NUM_THREADS=str(runtime.lp_num_threads),
    )
    for var, path in (
        ("IV_BOX64", paths.box64),
        ("IV_WINE_HOME", paths.wine_home),
        ("IV_X86_LIB_DIR", paths.x86_lib_dir),
    ):
        if path is None:
            env.pop(var, None)
        else:
            env[var] = str(path)
    return env


def _wine_commands(config: Config):
    paths = config.paths
    binary = shutil.which(paths.wine)
    if binary is None:
        raise FileNotFoundError(f"missing Wine launcher: {paths.wine}")
    binary = str(Path(binary).absolute())
    if paths.wineserver is not None:
        server = shutil.which(paths.wineserver)
        if server is None:
            raise FileNotFoundError(f"missing wineserver: {paths.wineserver}")
        return binary, [str(Path(server).absolute())]
    server = Path(binary).with_name("wineserver")
    return binary, [str(server)] if server.is_file() else [binary, "--wineserver"]


@contextmanager
def _session(config: Config, allowed, recorder=None, *, comparison=False):
    binary, server = _wine_commands(config)
    paths, times = config.paths, config.timeouts
    control, size = config.runtime.control, config.display.size
    if paths.temp_dir.resolve().is_relative_to(paths.game_dir.resolve()):
        raise ValueError("paths.temp_dir must be outside the game installation")
    with ExitStack() as stack:
        if not _SESSION_LOCK.acquire(blocking=False):
            raise RuntimeError(
                "only one active game per process; use a separate process for each instance"
            )
        stack.callback(_SESSION_LOCK.release)
        paths.temp_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        root = Path(
            stack.enter_context(
                tempfile.TemporaryDirectory(prefix="isaacvision-", dir=paths.temp_dir)
            )
        ).resolve()
        bootstrap = _stage(root, config)
        name, display_limit = stack.enter_context(_display(root, config))
        instance = secrets.token_hex(16)
        listener = stack.enter_context(socket.socket())
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(times.connect)
        env = _environment(config, root, name, instance, listener.getsockname()[1], bootstrap)
        if comparison:
            env["IV_COMPARISON"] = "1"
        log = stack.enter_context((root / "wine.log").open("wb"))
        deadline = monotonic() + times.startup
        stack.callback(_shutdown, server, env, times.wineserver)
        _configure(binary, root, env, log, config)
        proc = subprocess.Popen(
            [binary, "isaac-ng.exe", "--luadebug"],
            cwd=root / "game",
            env=env,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        stack.callback(_stop, proc, times.stop)
        try:
            xid = None
            while monotonic() < deadline:
                if proc.poll() is not None:
                    raise OSError(f"Wine exited during initialization ({proc.returncode})")
                xid = find_game(name, size=size)
                if xid is not None:
                    break
                if select.select([listener], [], [], times.poll)[0]:
                    raise OSError("unexpected connection before window ready")
            if not xid:
                raise TimeoutError(
                    f"no {size[0]}x{size[1]} game client; check display.width and height"
                )
            _start_run(name, xid, listener, deadline, times)
            conn, _ = listener.accept()
            stack.enter_context(conn)
            listener.close()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            window = GameWindow(name, xid, size=size, timeouts=times, deadline=display_limit)
            stack.callback(window.close)
            # J835 reads the device directly to dismiss the pause menu in both modes.
            window.watch(conn)
            session = IsaacEnv(
                window,
                conn,
                instance,
                control=control,
                allowed=allowed,
                recorder=recorder,
                timeout=times.step,
                pause_renders=config.display.pause_renders,
                comparison=comparison,
            )
            session.isolation = dict(display=name, port=conn.getsockname()[1], prefix=root.name)
            stack.callback(session.close)
            yield session
        except (OSError, ValueError, error.XError) as exc:
            # Surface bounded context before removing our disposable prefix.
            for path in [
                root / "wine.log",
                *root.glob("prefix/drive_c/users/*/Documents/My Games/*/log.txt"),
            ]:
                with path.open("rb") as f:
                    f.seek(max(0, path.stat().st_size - 1500))
                    exc.add_note(path.name + ": " + f.read().decode(errors="replace"))
            raise
