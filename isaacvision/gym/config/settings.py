"""Read one immutable runtime configuration, resolving paths at their source."""

import math
import os
import re
import tomllib
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

from .._paths import PROJECT_ROOT

DEFAULT_CONFIG = PROJECT_ROOT / "isaacvision.toml"
_LOCAL_CONFIG = DEFAULT_CONFIG.with_name("isaacvision.local.toml")
MAX_PIXELS = 4096 * 2160
_PROTECTED_OUTPUTS = ("temp_dir", "action_report", "build_dir", "luasocket")
_PRIVATE_DIRECTORIES = {
    "compatdata",
    "dropbox",
    "google drive",
    "googledrive",
    "icloud drive",
    "iclouddrive",
    "megasync",
    "nextcloud",
    "onedrive",
    "pclouddrive",
    "remote",
    "steam cloud",
    "steamcloud",
    "userdata",
}
_STEAM_DIRECTORIES = {".steam", "com.valvesoftware.steam", "steam", "steamapps"}
_ISAAC_SAVE_DIRECTORIES = {
    "binding of isaac afterbirth",
    "binding of isaac afterbirth+",
    "binding of isaac rebirth",
    "binding of isaac repentance",
    "binding of isaac repentance+",
}
_SAVE_PARENTS = {"application support", "documents", "my documents", "my games", "saved games"}


def _is_private_path(path: Path) -> bool:
    parts = tuple(part.casefold() for part in path.parts)
    for index, (parent, part) in enumerate(zip(parts, parts[1:], strict=False), 1):
        if (
            part in _PRIVATE_DIRECTORIES
            or part.startswith(("dropbox (", "onedrive - "))
            or (parent in _STEAM_DIRECTORIES and part == "cloud")
            or (parent == "library" and part == "cloudstorage")
        ):
            return True
        # The game title is common in install paths too; identify the save layout.
        title = part.removeprefix("the ")
        if title in _ISAAC_SAVE_DIRECTORIES and (
            parent in _SAVE_PARENTS
            or parts[index - 2 : index] == (".local", "share")
            or "appdata" in parts[:index]
        ):
            return True
    return False


def _resolve_nonprivate_path(path: Path) -> Path:
    absolute = path.absolute()
    if _is_private_path(absolute):
        raise ValueError(f"path must be outside personal cloud data directories: {path}")
    resolved = Path(os.path.realpath(absolute))
    if resolved != absolute and _is_private_path(resolved):
        raise ValueError(f"path must be outside personal cloud data directories: {path}")
    return resolved


def check_private_path(path: Path) -> None:
    """Reject personal or cloud-data locations, including aliases; leave the path unchanged."""
    _resolve_nonprivate_path(path)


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
        luasocket (Path): External socket.core build output and runtime input.
        wine (str): Wine launcher path or command.
        wineserver (str | None): Server command, or None for automatic discovery.
        xvfb (str): Private X server command.
        temp_dir (Path): Parent of disposable instance directories.
        action_report (Path): Local comparison for this resolution and minimap mode.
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
        hide_minimap (bool): Use transparent minimap textures and the fixed J835 HUD inset.
    """

    width: int
    height: int
    max_render_scale: int
    vsync: bool
    xvfb_min_width: int
    xvfb_min_height: int
    xvfb_margin: int
    pause_renders: int
    hide_minimap: bool

    def __post_init__(self):
        validate_size(self.width, self.height)
        _integer("display.max_render_scale", self.max_render_scale, 99)
        _integer("display.xvfb_min_width", self.xvfb_min_width, 4096)
        _integer("display.xvfb_min_height", self.xvfb_min_height, 4096)
        _integer("display.xvfb_margin", self.xvfb_margin, 1024, 0)
        _integer("display.pause_renders", self.pause_renders, 120, 2)
        if type(self.vsync) is not bool:
            raise ValueError("display.vsync must be a boolean")
        if type(self.hide_minimap) is not bool:
            raise ValueError("display.hide_minimap must be a boolean")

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
        menu_transition (float): Wait at each verified menu transition, at most 10 seconds.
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
    menu_transition: float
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
            "menu_transition": 10,
            "menu_hold": 1,
            "stop": 30,
            "idle": 3600,
            "build": 3600,
        }
        for setting in fields(self):
            value = getattr(self, setting.name)
            cap = caps.get(setting.name, 600)
            if (
                type(value) not in (int, float)
                or not 0.001 <= value <= cap
                or not math.isfinite(value)
            ):
                raise ValueError(f"timeouts.{setting.name} must be in [0.001, {cap}] seconds")
        if self.idle <= self.step:
            raise ValueError("timeouts.idle must exceed timeouts.step")
        if self.stop <= self.guard_poll:
            raise ValueError("timeouts.stop must exceed timeouts.guard_poll")


@dataclass(frozen=True, slots=True)
class Admission:
    """Identify the fully unlocked baseline to verify before making each private copy.

    Notes:
        The read-only source must be outside the game installation, personal saves
        and cloud storage. Loading also checks the owner, contents and every unlock.

    Attributes:
        baseline_file (Path): Absolute Repentance slot 1 path without parent traversal.
        baseline_sha256 (str | None): Expected digest, exactly 64 lowercase hex digits.
            Leave unset for the first import. A launch always requires a pinned digest.
    """

    baseline_file: Path
    baseline_sha256: str | None = None

    def __post_init__(self):
        path = self.baseline_file
        if (
            not isinstance(path, Path)
            or path.anchor != "/"
            or not path.name
            or ".." in path.parts
            or any(part.strip() != part for part in path.parts)
            or re.search(r"[\x00-\x1f\x7f\\]", str(path))
        ):
            raise ValueError("admission.baseline_file must be an unambiguous absolute file path")
        if self.baseline_sha256 is not None and (
            not isinstance(self.baseline_sha256, str)
            or not re.fullmatch("[0-9a-f]{64}", self.baseline_sha256)
        ):
            raise ValueError("admission.baseline_sha256 must be 64 lowercase hexadecimal digits")


def _report_path(template: Path, display: Display) -> Path:
    name = template.name.replace("{width}", str(display.width)).replace(
        "{height}", str(display.height)
    )
    name = name.replace("{minimap}", "hidden" if display.hide_minimap else "native")
    if not name or "{" in name or "}" in name:
        raise ValueError(
            "paths.action_report expects a filename with optional {width}, {height} and {minimap}"
        )
    return template.with_name(name)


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
        admission (Admission): Shared read-only source for per-instance save copies.
        _report_template (Path | None): Unexpanded report path, if supplied by the loader.
    """

    paths: Paths
    display: Display
    runtime: Runtime
    timeouts: Timeouts
    admission: Admission
    _report_template: Path | None = field(default=None, repr=False)

    def __post_init__(self):
        locations = [("admission.baseline_file", self.admission.baseline_file)]
        locations.extend((f"paths.{key}", getattr(self.paths, key)) for key in _PROTECTED_OUTPUTS)
        checked = [(key, path, _resolve_nonprivate_path(path)) for key, path in locations]
        game_dir = self.paths.game_dir
        resolved_game_dir = game_dir.resolve()
        for key, path, resolved in checked:
            if path.is_relative_to(game_dir) or resolved.is_relative_to(resolved_game_dir):
                raise ValueError(f"{key} must be outside the game installation")

    def with_minimap(self, hide_minimap: bool | None) -> "Config":
        """Select the display and matching report without rereading the configuration."""
        if hide_minimap is None or hide_minimap is self.display.hide_minimap:
            return self
        display = replace(self.display, hide_minimap=hide_minimap)
        paths = self.paths
        template = self._report_template
        # Preserve explicit paths, including per-case regression reports.
        if template is not None and paths.action_report == _report_path(template, self.display):
            paths = replace(paths, action_report=_report_path(template, display))
        return replace(self, display=display, paths=paths)


def _baseline_file(value, base: Path) -> Path:
    if (
        not isinstance(value, str)
        or value.rsplit("/", 1)[-1] in {"", ".", ".."}
        or "//" in value
        or (value.startswith("~") and not value.startswith("~/"))
    ):
        raise ValueError("admission.baseline_file must specify a file path")
    return base / Path(value).expanduser()


def _path(key, value, base):
    if not isinstance(value, str) or any(c in value for c in "\0\r\n"):
        raise ValueError(f"paths.{key} must be a path string")
    if value == "" and key in {
        "wineserver",
        "toolchain_bin",
        "box64",
        "wine_home",
        "x86_lib_dir",
    }:
        return None
    if not value.strip():
        raise ValueError(f"paths.{key} cannot be empty")
    command = key in {"wine", "wineserver", "xvfb"}
    if command and "/" not in value:
        return value
    path = base / Path(value).expanduser()
    # Do not let normalization hide a private component followed by "..".
    if key in _PROTECTED_OUTPUTS and ".." in path.parts and _is_private_path(path):
        raise ValueError(f"paths.{key} must be outside personal cloud data directories: {path}")
    path = Path(os.path.abspath(path))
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


def load_config(
    path: str | Path | Config | None = None,
    *,
    hide_minimap: bool | None = None,
    action_report: str | Path | None = None,
) -> Config:
    """Overlay a profile on the defaults or reuse a snapshot, then select one display.

    An explicit report is a literal path relative to the caller. Validate that
    selected path instead of following aliases in an unused report template.
    """
    explicit = Path(action_report).absolute() if action_report is not None else None
    if isinstance(path, Config):
        if explicit is not None:
            path = replace(
                path, paths=replace(path.paths, action_report=explicit), _report_template=None
            )
        return path.with_minimap(hide_minimap)
    files = [DEFAULT_CONFIG]
    if path is not None:
        override = Path(path).expanduser().absolute()
        if override != DEFAULT_CONFIG:
            files.append(override)
    elif _LOCAL_CONFIG.exists() or _LOCAL_CONFIG.is_symlink():
        files.append(_LOCAL_CONFIG)

    sections = {
        "paths": Paths,
        "display": Display,
        "runtime": Runtime,
        "timeouts": Timeouts,
        "admission": Admission,
    }
    values = {key: {} for key in sections}
    for source in files:
        for key, table in _read(source).items():
            if key not in sections or not isinstance(table, dict):
                raise ValueError(f"{source}: invalid configuration section {key}")
            keys = {field.name for field in fields(sections[key])}
            for name, value in table.items():
                if name not in keys:
                    raise ValueError(f"{source}: unknown setting {key}.{name}")
                if key == "paths":
                    value = _path(name, value, source.parent)
                elif key == "admission" and name == "baseline_file":
                    value = _baseline_file(value, source.parent)
                values[key][name] = value
    values["admission"].setdefault("baseline_sha256", None)
    for key, cls in sections.items():
        missing = {field.name for field in fields(cls)} - values[key].keys()
        if missing:
            raise ValueError(f"missing {key} settings: {sorted(missing)}")
    display = Display(**values["display"])
    if hide_minimap is not None:
        display = replace(display, hide_minimap=hide_minimap)
    paths = values["paths"]
    report = paths["action_report"]
    rendered = _report_path(report, display)
    paths["action_report"] = explicit if explicit is not None else rendered
    return Config(
        Paths(**paths),
        display,
        Runtime(**values["runtime"]),
        Timeouts(**values["timeouts"]),
        Admission(**values["admission"]),
        _report_template=report if explicit is None else None,
    )
