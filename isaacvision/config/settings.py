"""Read one immutable runtime configuration, resolving paths at their source."""

import math
import os
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "isaacvision.toml"
_LOCAL_CONFIG = DEFAULT_CONFIG.with_name("isaacvision.local.toml")
MAX_PIXELS = 4096 * 2160


def _integer(key, value, maximum, minimum=1):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{key} must be an integer in [{minimum}, {maximum}]")


def validate_size(width: int, height: int) -> tuple[int, int]:
    """Bound X11 buffers and decoded replay images before allocating memory."""
    _integer("display.width", width, 4096)
    _integer("display.height", height, 4096)
    if width * height > MAX_PIXELS:
        raise ValueError(f"resolution exceeds {MAX_PIXELS} pixels")
    return width, height


@dataclass(frozen=True, slots=True)
class Paths:
    """Locations used by the launcher, diagnostics and LuaSocket builder.

    Notes:
        File paths are absolute. Commands may also be bare names for PATH lookup.
        Optional paths are None when left empty in the configuration.

    Attributes:
        game_dir (Path): Complete local J835 installation.
        luasocket (Path): Compiled socket.core DLL, both build output and runtime input.
        wine (str): Wine launcher path or command.
        wineserver (str | None): Server command, or None for automatic discovery.
        xvfb (str): Private X server command.
        temp_dir (Path): Parent of disposable instance directories.
        action_report (Path): Local action comparison JSON file for this resolution.
        build_dir (Path): Dedicated LuaSocket build cache.
        toolchain_bin (Path | None): Existing llvm-mingw bin, or None for the pinned build.
        box64 (Path | None): Box64 executable, or None for the wrapper's installation.
        wine_home (Path | None): Wine distribution, or None for the wrapper's installation.
        x86_lib_dir (Path | None): Library directory, or None for the wrapper's installation.
    """

    game_dir: Path
    luasocket: Path
    wine: str
    wineserver: str | None
    xvfb: str
    temp_dir: Path
    action_report: Path
    build_dir: Path
    toolchain_bin: Path | None
    box64: Path | None
    wine_home: Path | None
    x86_lib_dir: Path | None


@dataclass(frozen=True, slots=True)
class Display:
    """Describe the native game client and the surrounding private display.

    Notes:
        Client dimensions are fixed for the session and jointly limited to MAX_PIXELS.
        Virtual-screen margins are outside the captured RGB area.

    Attributes:
        width (int): Client width, 1–4096 pixels.
        height (int): Client height, 1–4096 pixels.
        max_render_scale (int): Game rendering scale limit, 1–99.
        vsync (bool): Enable game vertical sync.
        xvfb_min_width (int): Minimum display width, 1–4096 pixels.
        xvfb_min_height (int): Minimum display height, 1–4096 pixels.
        xvfb_margin (int): Extra space for window borders, 0–1024 pixels per dimension.
        pause_renders (int): Render callbacks after native pause confirmation, 2–120.
    """

    width: int
    height: int
    max_render_scale: int
    vsync: bool
    xvfb_min_width: int
    xvfb_min_height: int
    xvfb_margin: int
    pause_renders: int

    def __post_init__(self):
        validate_size(self.width, self.height)
        _integer("display.max_render_scale", self.max_render_scale, 99)
        _integer("display.xvfb_min_width", self.xvfb_min_width, 4096)
        _integer("display.xvfb_min_height", self.xvfb_min_height, 4096)
        _integer("display.xvfb_margin", self.xvfb_margin, 1024, 0)
        _integer("display.pause_renders", self.pause_renders, 120, 2)
        if type(self.vsync) is not bool:
            raise ValueError("display.vsync must be a boolean")

    @property
    def size(self) -> tuple[int, int]:
        return self.width, self.height

    @property
    def screen(self) -> str:
        width = max(self.xvfb_min_width, self.width + self.xvfb_margin)
        height = max(self.xvfb_min_height, self.height + self.xvfb_margin)
        return f"{width}x{height}x24"


@dataclass(frozen=True, slots=True)
class Runtime:
    """Select the controller and rendering environment.

    Notes:
        Action comparisons always test both controllers with the same seed.

    Attributes:
        control (str): Either mod or keyboard.
        software_rendering (bool): Request Mesa software rendering.
        lp_num_threads (int): Mesa worker count, 1–256.
        comparison_seed (int): Diagnostic J835 seed, 1–4294967295.
    """

    control: str
    software_rendering: bool
    lp_num_threads: int
    comparison_seed: int

    def __post_init__(self):
        if self.control not in ("mod", "keyboard"):
            raise ValueError("runtime.control must be mod or keyboard")
        if type(self.software_rendering) is not bool:
            raise ValueError("runtime.software_rendering must be a boolean")
        _integer("runtime.lp_num_threads", self.lp_num_threads, 256)
        _integer("runtime.comparison_seed", self.comparison_seed, 0xFFFFFFFF)


@dataclass(frozen=True, slots=True)
class Timeouts:
    """Time budgets shared by Python, the Lua bridge and external commands.

    Notes:
        All values are finite seconds, at least 0.001 and at most 600 unless
        a narrower or wider upper bound is given below.

    Attributes:
        startup (float): Wait for a game window and bridge connection.
        step (float): Wait for a game reply, at most 30 seconds.
        connect (float): Local connection and accept timeout.
        idle (float): Time between commands, longer than step and up to 3600 seconds.
        display_start (float): Wait for Xvfb to allocate a display.
        wine_setup (float): Wait for Wine registry initialization.
        x11 (float): Deadline for one X11 operation, at most 30 seconds.
        guard_poll (float): Idle keyboard guard polling interval, at most 1 second.
        poll (float): Display watchdog and window discovery interval, at most 1 second.
        menu_interval (float): Wait between startup key presses, at most 10 seconds.
        menu_hold (float): Startup key hold time, at most 1 second.
        stop (float): Cleanup time per process or thread, longer than guard_poll, up to 30 seconds.
        wineserver (float): Wait per Wine server shutdown command.
        build (float): LuaSocket download and subprocess timeout, up to 3600 seconds.
    """

    startup: float
    step: float
    connect: float
    idle: float
    display_start: float
    wine_setup: float
    x11: float
    guard_poll: float
    poll: float
    menu_interval: float
    menu_hold: float
    stop: float
    wineserver: float
    build: float

    def __post_init__(self):
        caps = {
            "step": 30,
            "x11": 30,
            "guard_poll": 1,
            "poll": 1,
            "menu_interval": 10,
            "menu_hold": 1,
            "stop": 30,
            "idle": 3600,
            "build": 3600,
        }
        for field in fields(self):
            value = getattr(self, field.name)
            cap = caps.get(field.name, 600)
            if (
                type(value) not in (int, float)
                or not 0.001 <= value <= cap
                or not math.isfinite(value)
            ):
                raise ValueError(f"timeouts.{field.name} must be in [0.001, {cap}] seconds")
        if self.idle <= self.step:
            raise ValueError("timeouts.idle must exceed timeouts.step")
        if self.stop <= self.guard_poll:
            raise ValueError("timeouts.stop must exceed timeouts.guard_poll")


@dataclass(frozen=True, slots=True)
class Config:
    """A snapshot of the settings for one launch or comparison.

    Notes:
        Load once before dispatching work; workers use the same immutable snapshot.

    Attributes:
        paths (Paths): Commands and absolute locations.
        display (Display): Native client dimensions and rendering settings.
        runtime (Runtime): Controller, worker count and diagnostic seed.
        timeouts (Timeouts): Bounded operation and polling times in seconds.
    """

    paths: Paths
    display: Display
    runtime: Runtime
    timeouts: Timeouts


def _path(key, value, base):
    if not isinstance(value, str) or any(c in value for c in "\0\r\n"):
        raise ValueError(f"paths.{key} must be a path string")
    if value == "" and key in {"wineserver", "toolchain_bin", "box64", "wine_home", "x86_lib_dir"}:
        return None
    if not value.strip():
        raise ValueError(f"paths.{key} cannot be empty")
    command = key in {"wine", "wineserver", "xvfb"}
    if command and "/" not in value:
        return value
    path = Path(os.path.abspath(base / Path(value).expanduser()))
    return str(path) if command else path


def _read(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"expected a TOML file: {path}")
    with path.open("rb") as stream:
        raw = stream.read(65537)
    if len(raw) > 65536:
        raise ValueError(f"configuration exceeds 64 KiB: {path}")
    try:
        return tomllib.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"{path}: invalid TOML: {exc}") from exc


def load_config(path: str | Path | Config | None = None) -> Config:
    """Reuse a snapshot or overlay an explicit TOML or local file on repository defaults."""
    if isinstance(path, Config):
        return path
    files = [DEFAULT_CONFIG]
    if path is not None:
        override = Path(path).expanduser().absolute()
        if override != DEFAULT_CONFIG:
            files.append(override)
    elif _LOCAL_CONFIG.exists() or _LOCAL_CONFIG.is_symlink():
        files.append(_LOCAL_CONFIG)

    sections = {"paths": Paths, "display": Display, "runtime": Runtime, "timeouts": Timeouts}
    values = {key: {} for key in sections}
    for source in files:
        for key, table in _read(source).items():
            if key not in sections or not isinstance(table, dict):
                raise ValueError(f"{source}: invalid configuration section {key}")
            keys = {field.name for field in fields(sections[key])}
            for name, value in table.items():
                if name not in keys:
                    raise ValueError(f"{source}: unknown setting {key}.{name}")
                values[key][name] = _path(name, value, source.parent) if key == "paths" else value
    for key, cls in sections.items():
        missing = {field.name for field in fields(cls)} - values[key].keys()
        if missing:
            raise ValueError(f"missing {key} settings: {sorted(missing)}")
    display = Display(**values["display"])
    paths = values["paths"]
    report = paths["action_report"]
    name = report.name.replace("{width}", str(display.width)).replace(
        "{height}", str(display.height)
    )
    if not name or "{" in name or "}" in name:
        raise ValueError(
            "paths.action_report expects a filename with optional {width} and {height}"
        )
    paths["action_report"] = report.with_name(name)
    return Config(
        Paths(**paths), display, Runtime(**values["runtime"]), Timeouts(**values["timeouts"])
    )
