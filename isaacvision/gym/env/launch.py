"""One local game, Wine prefix, display, input stream and loopback port per process."""

from __future__ import annotations

import errno
import hashlib
import os
import re
import secrets
import select
import shutil
import signal
import socket
import stat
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

from ..admission.evidence import selected_slot
from ..admission.save import menu_difficulty, read_baseline, read_log, read_replica, stage_baseline
from ..admission.session import RunVerifier
from ..bridge.actions import CANDIDATES
from ..bridge.x11 import GameWindow, find_game
from ..config import Config, Timeouts, load_config
from ..config.settings import check_private_path
from ..minimap.build import build_mod
from .core import IsaacEnv
from .install import stage_game
from .sandbox import guarded_wine, require_support

# python-xlib reads XAUTHORITY from the process, including in the keyboard guard.
_SESSION_LOCK = threading.Lock()


def _options(config: Config) -> str:
    # Keep the private session windowed, muted and isolated from existing saves.
    view = config.display
    options = f"""[Options]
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
    if view.hide_minimap:
        # The compact map still draws at zero opacity on J835. Use the resource
        # pack for its sprites and keep this HUD profile fixed for hidden runs.
        options += "HudOffset=1.0000\nMapOpacity=0.0000\n"
    return options


def _stage(root: Path, config: Config) -> None:
    """Create disposable game and desktop data, with no links to the originals."""
    game = root / "game"
    stage_game(game, config.paths)
    if config.display.hide_minimap:
        build_mod(game / "mods/isaacvision_hidden_minimap")
    for sub in ("home/Documents", "runtime", "tmp"):
        (root / sub).mkdir(mode=0o700, parents=True)


@contextmanager
def _pinned_save(config: Config):
    """Pin a verified read-only source through teardown, including failed starts."""
    source = config.admission.baseline_file
    expected = config.admission.baseline_sha256
    if expected is None:
        raise ValueError("set admission.baseline_sha256 to the digest printed by import_save")
    check_private_path(source)
    original = source.lstat()
    data = read_baseline(source, expected)
    initial = menu_difficulty(data)
    try:
        yield data, initial
    finally:
        read_baseline(source, expected)
        current = source.lstat()
        if not os.path.samestat(current, original) or original.st_ctime_ns != current.st_ctime_ns:
            raise ValueError("the admission baseline changed during this session")


def _stop(proc, timeout):
    # Both callers create a new session. The leader may have exited before
    # its helpers, so clean the process group even in that case.
    def signal_group(sig):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            pass

    signal_group(signal.SIGTERM)
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        signal_group(signal.SIGKILL)
        proc.wait(timeout=timeout)
    else:
        signal_group(signal.SIGKILL)


def _shutdown(server, env, timeout):
    # -k may find the private daemon already gone. Always follow it with
    # -w, including after timeout, and require a confirmed shutdown.
    errors = []
    for flag in ("-k", "-w"):
        try:
            result = subprocess.run(
                [*server, flag],
                env=env,
                cwd=env["HOME"],
                timeout=timeout,
                check=False,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                umask=0o077,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            errors.append(f"{flag}: {type(exc).__name__}")
        else:
            if not result.returncode and flag == "-w":
                return
            if result.returncode:
                errors.append(f"{flag}: exit {result.returncode}")
    raise OSError("private wineserver shutdown unconfirmed: " + ", ".join(errors))


def _configure(binary, root, env, log, config):
    # Wine may still decorate the window under Xvfb; discovery also checks
    # the GL client of the titled top-level.
    subprocess.run(
        [
            *binary,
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
        umask=0o077,
    )
    profiles = root / "prefix/drive_c/users"
    if profiles.resolve() != profiles:
        raise ValueError("Wine profile directory redirected")
    users = [user for user in profiles.iterdir() if user.name != "Public"]
    if len(users) != 1 or not stat.S_ISDIR(users[0].lstat().st_mode):
        raise ValueError("expected a single private Wine profile")
    user = users[0]
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,63}", user.name) or user.name.endswith("."):
        raise ValueError("unsupported Wine user name")
    documents = user / "Documents"
    folder = documents.resolve()
    if folder not in (documents, root / "home/Documents"):
        raise ValueError("Wine documents path escaped the sandbox")
    destination = folder / "My Games/Binding of Isaac Repentance"
    if destination.resolve() != destination:
        raise ValueError("Wine documents path redirected")
    destination.mkdir(mode=0o700, parents=True)
    with (destination / "options.ini").open("x", newline="\r\n") as stream:
        stream.write(_options(config))
    return user.name, destination


def _desktop_environment(root: Path):
    """Build a minimal child environment; never inherit a desktop or Steam session."""
    return dict(
        PATH=os.defpath,
        LANG="C.UTF-8",
        HOME=str(root / "home"),
        TMPDIR=str(root / "tmp"),
        XDG_CONFIG_HOME=str(root / "home/.config"),
        XDG_CACHE_HOME=str(root / "home/.cache"),
        XDG_DATA_HOME=str(root / "home/.local/share"),
        XDG_STATE_HOME=str(root / "home/.local/state"),
        XDG_RUNTIME_DIR=str(root / "runtime"),
        XAUTHORITY=str(root / "auth"),
        LIBGL_ALWAYS_SOFTWARE="1",
    )


@contextmanager
def _private_authority(root: Path):
    """Expose the cookie to python-xlib only while establishing a connection."""
    old = os.environ.get("XAUTHORITY")
    os.environ["XAUTHORITY"] = str(root / "auth")
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("XAUTHORITY", None)
        else:
            os.environ["XAUTHORITY"] = old


@contextmanager
def _display_number():
    """Reserve a Linux X number until the corresponding private server exits."""
    # With only pathname sockets, Xvfb -displayfd may unlink another server's
    # socket and return its number. Reserve the corresponding abstract name
    # without listening on it, so this works across processes and workspaces.
    for _ in range(32):
        number = 10000 + secrets.randbelow(20000)
        path = f"/tmp/.X11-unix/X{number}"
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as reservation:
            try:
                reservation.bind("\0" + path)
            except OSError as exc:
                if exc.errno == errno.EADDRINUSE:
                    continue
                raise
            if os.path.lexists(path) or os.path.lexists(f"/tmp/.X{number}-lock"):
                continue
            yield str(number)
            return
    raise OSError("cannot reserve a private X11 display number")


@contextmanager
def _display(root: Path, config: Config):
    """Use an authenticated private X server, never the caller's desktop."""
    times = config.timeouts
    auth = root / "auth"
    with ExitStack() as stack:
        number = stack.enter_context(_display_number())
        # FamilyLocal, restricted to the reserved number and a fresh cookie.
        fields = (
            socket.gethostname().encode(),
            number.encode(),
            b"MIT-MAGIC-COOKIE-1",
            secrets.token_bytes(16),
        )
        auth.write_bytes(
            struct.pack(">H", 256) + b"".join(struct.pack(">H", len(f)) + f for f in fields)
        )
        auth.chmod(0o600)
        reader, writer = os.pipe()
        stack.callback(os.close, reader)
        try:
            proc = subprocess.Popen(
                [
                    shutil.which(config.paths.xvfb) or config.paths.xvfb,
                    ":" + number,
                    "-displayfd",
                    str(writer),
                    "-auth",
                    str(auth),
                    "-nolisten",
                    "tcp",
                    # libxcb tries abstract sockets first and will not fall
                    # back on EPERM. Offer only the authenticated pathname.
                    "-nolisten",
                    "local",
                    "-listen",
                    "unix",
                    "-noreset",
                    "-screen",
                    "0",
                    config.display.screen,
                ],
                pass_fds=(writer,),
                env=_desktop_environment(root),
                stdin=subprocess.DEVNULL,
                cwd=root,
                start_new_session=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            stack.callback(_stop, proc, times.stop)
        finally:
            os.close(writer)
        if not select.select([reader], [], [], times.display_start)[0]:
            raise TimeoutError("Xvfb startup timed out")
        if os.read(reader, 32) != number.encode() + b"\n":
            raise OSError("Xvfb did not confirm the reserved display")
        with socket.socket(socket.AF_UNIX) as peer:
            peer.settimeout(times.x11)
            peer.connect(f"/tmp/.X11-unix/X{number}")
            creds = peer.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
            if struct.unpack("3i", creds)[:2] != (proc.pid, os.geteuid()):
                raise OSError("unexpected X11 server identity")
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
            yield ":" + number, set_limit
        finally:
            stop.set()
            watch.join(timeout=times.stop)


def _start_run(
    name, xid, listener, deadline, times: Timeouts, *, root, log_path, user, difficulty, proc
):
    """Navigate only the private foreground window; never capture menu pixels."""
    with _private_authority(root):
        conn = display.Display(name)
    try:
        window = conn.create_resource_object("window", xid)
        parent = window.query_tree().parent
        target = window if parent.id == conn.screen().root.id else parent
        conn.set_input_focus(target, X.RevertToParent, X.CurrentTime)
        conn.sync()

        def ready(interval):
            left = deadline - monotonic()
            if proc.poll() is not None:
                raise OSError(f"Wine exited before the first handshake ({proc.returncode})")
            if left <= 0:
                raise TimeoutError("no J835 handshake before startup deadline")
            return bool(select.select([listener], [], [], min(interval, left))[0])

        def tap(symbol):
            code = conn.keysym_to_keycode(symbol)
            if not code or monotonic() >= deadline:
                raise OSError("cannot dispatch a startup key")
            if getattr(conn.get_input_focus().focus, "id", None) not in (xid, target.id):
                raise OSError("lost foreground during game startup")
            xtest.fake_input(conn, X.KeyPress, code)
            try:
                conn.sync()
                ready(times.menu_hold)
            finally:
                xtest.fake_input(conn, X.KeyRelease, code)
                conn.sync()

        while not ready(times.menu_interval):
            try:
                log = read_log(log_path, stable=False)
            except FileNotFoundError:
                log = b""
            if selected_slot(log, user):
                # The save supplies the initial page. Never cycle blindly.
                keys = [XK.XK_Return]
                if difficulty == 0:
                    keys.append(XK.XK_Down)
                keys.append(XK.XK_Return)
                for symbol in keys:
                    if ready(times.menu_transition):
                        raise ValueError("game connected before completing the startup menu")
                    tap(symbol)
                while not ready(times.poll):
                    pass
                return
            tap(XK.XK_Return)
        raise ValueError("game connected before selecting the verified local slot")
    finally:
        conn.close()


def open_game(
    *,
    config: Config | str | Path | None = None,
    wine: str | None = None,
    action_report: str | Path | None = None,
    control: str | None = None,
    hide_minimap: bool | None = None,
    recorder=None,
    startup_timeout=None,
    timeout=None,
):
    """Validate an action report, then return an isolated game context manager.

    Explicit arguments override the selected TOML. The configuration is read once
    per call, before starting any processes. Set hide_minimap to True to install
    the display-only Mod for this session, or leave it unset to follow the TOML.
    """
    from ..diagnostics import verified_actions

    cfg = load_config(config, hide_minimap=hide_minimap, action_report=action_report)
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
        recorder.bind_minimap(cfg.display.hide_minimap)
    return _session(cfg, allowed, recorder)


def open_comparison(*, config: Config, control: str):
    """Open an isolated diagnostic session limited to candidate action masks."""
    cfg = replace(config, runtime=replace(config.runtime, control=control))
    return _session(cfg, CANDIDATES, comparison=True)


def _environment(config: Config, root: Path, name: str, instance: str, port: int):
    paths, runtime = config.paths, config.runtime
    env = dict(
        _desktop_environment(root),
        DISPLAY=name,
        WINEPREFIX=str(root / "prefix"),
        IV_INSTANCE=instance,
        ISAAC_RL_PORT=str(port),
        IV_CONTROL=runtime.control,
        IV_COMPARISON="0",
        IV_ISOLATED_BOOTSTRAP="1",
        IV_ADMISSION="1",
        IV_CONNECT_TIMEOUT=str(config.timeouts.connect),
        IV_IDLE_TIMEOUT=str(config.timeouts.idle),
        IV_PAUSE_RENDERS=str(config.display.pause_renders),
        ALSOFT_DRIVERS="null",
        # Wine 11 adapter enumeration can stall on repeated queries without
        # netlink. Keep that driver off in the disposable prefix; the bridge
        # connects directly to the numeric loopback address through Winsock.
        WINEDLLOVERRIDES="winemenubuilder.exe=d;winegstreamer=;mscoree=;mshtml=;nsiproxy.sys=",
        WINEDEBUG="-all,err+all",
        LIBGL_ALWAYS_SOFTWARE=str(int(runtime.software_rendering)),
        LP_NUM_THREADS=str(runtime.lp_num_threads),
    )
    for var, path in (
        ("IV_BOX64", paths.box64),
        ("IV_WINE_HOME", paths.wine_home),
        ("IV_X86_LIB_DIR", paths.x86_lib_dir),
    ):
        if path is not None:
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
        require_support()
        data, difficulty = stack.enter_context(_pinned_save(config))
        check_private_path(paths.temp_dir)
        paths.temp_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        if paths.temp_dir.resolve() != paths.temp_dir:
            raise ValueError("use a real directory as the instance root")
        root = Path(
            stack.enter_context(
                tempfile.TemporaryDirectory(prefix="isaacvision-", dir=paths.temp_dir)
            )
        ).resolve()
        _stage(root, config)
        instance = secrets.token_hex(16)
        listener = stack.enter_context(socket.socket())
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(times.connect)
        port = listener.getsockname()[1]
        command, shutdown = stack.enter_context(
            guarded_wine(root, paths, binary, server, port, baseline=config.admission.baseline_file)
        )
        name, display_limit = stack.enter_context(_display(root, config))
        env = _environment(config, root, name, instance, port)
        # python-xlib otherwise falls back to TCP when the local server goes away.
        local_display = "unix/" + name
        if comparison:
            env["IV_COMPARISON"] = "1"
        log = stack.enter_context((root / "wine.log").open("x+b"))
        deadline = monotonic() + times.startup
        stack.callback(_shutdown, shutdown, env, times.wineserver)
        native = None
        try:
            user, directory = _configure(command, root, env, log, config)
            native = directory / "log.txt"
            replica = stage_baseline(data, directory)
            if read_replica(replica) != data:
                raise ValueError("the isolated slot does not match its admission baseline")
            identity = replica.lstat()
            save_id = hashlib.sha256(f"{identity.st_dev}:{identity.st_ino}".encode()).hexdigest()
            verifier = RunVerifier(
                replica, user, config.admission.baseline_sha256, instance, save_id
            )
            env["IV_SAVE_ID"] = save_id
            proc = subprocess.Popen(
                [*command, "isaac-ng.exe", "--luadebug"],
                cwd=root / "game",
                env=env,
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                umask=0o077,
            )
            stack.callback(_stop, proc, times.stop)
            xid = None
            while monotonic() < deadline:
                if proc.poll() is not None:
                    raise OSError(f"Wine exited during initialization ({proc.returncode})")
                with _private_authority(root):
                    xid = find_game(local_display, size=size)
                if xid is not None:
                    break
                if select.select([listener], [], [], times.poll)[0]:
                    raise OSError("unexpected connection before window ready")
            if not xid:
                raise TimeoutError(
                    f"no {size[0]}x{size[1]} game client; check display.width and height"
                )
            _start_run(
                local_display,
                xid,
                listener,
                deadline,
                times,
                root=root,
                log_path=native,
                user=user,
                difficulty=difficulty,
                proc=proc,
            )
            conn, peer = listener.accept()
            stack.enter_context(conn)
            listener.close()
            if peer[0] != "127.0.0.1":
                raise OSError("unexpected bridge peer")
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with _private_authority(root):
                window = GameWindow(
                    local_display, xid, size=size, timeouts=times, deadline=display_limit
                )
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
                verifier=verifier,
            )
            session.isolation = dict(display=name, port=port, prefix=root.name, save_id=save_id)
            stack.callback(session.close)
            yield session
            verifier.recheck()
        except (OSError, ValueError, subprocess.SubprocessError, error.XError) as exc:
            # Capture only bounded context from the pinned Wine log and verified local path.
            try:
                end = os.fstat(log.fileno()).st_size
                recent = os.pread(log.fileno(), 1500, max(0, end - 1500))
                exc.add_note("wine.log: " + recent.decode(errors="replace"))
                if native is not None:
                    recent = read_log(native, stable=False)[-1500:]
                    exc.add_note("log.txt: " + recent.decode(errors="replace"))
            except (OSError, ValueError) as log_error:
                exc.add_note(f"private log unavailable: {type(log_error).__name__}")
            raise
