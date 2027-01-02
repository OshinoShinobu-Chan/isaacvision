"""Read one immutable runtime configuration, resolving paths at their source."""

import os
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal, Self

from isaacvision.config.loader import Section, load_sections, path_text

MAX_PIXELS = 4096 * 2160
Control = Literal["mod", "keyboard"]


def _integer(key: str, value: int, maximum: int, minimum: int = 1) -> None:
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

    control: Control
    software_rendering: bool
    lp_num_threads: int
    comparison_seed: int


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


@dataclass(frozen=True, slots=True)
class Admission:
    """Identify the fully unlocked baseline to verify before making each private copy.

    Notes:
        The read-only source must be outside the game installation, personal saves
        and cloud storage. Loading also checks the owner, contents and every unlock.

    Attributes:
        baseline_file (Path): Absolute Repentance slot 1 path. Save access rejects parent traversal.
        baseline_sha256 (str | None): Expected digest, exactly 64 lowercase hex digits.
            Leave unset for the first import. A launch always requires a pinned digest.
    """

    baseline_file: Path
    baseline_sha256: str | None = None


def _minimap(value: bool) -> bool:
    if type(value) is not bool:
        raise ValueError("display.hide_minimap must be a boolean")
    return value


def parse_control(value: Control) -> Control:
    if value not in ("mod", "keyboard"):
        raise ValueError("runtime.control must be mod or keyboard")
    return value


_TIMEOUT_CAPS = {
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


def parse_timeout(key: str, value: float) -> float:
    cap = _TIMEOUT_CAPS.get(key, 600)
    if type(value) not in (int, float) or not 0.001 <= value <= cap:
        raise ValueError(f"timeouts.{key} must be in [0.001, {cap}] seconds")
    return value


def _display(values: dict) -> Display:
    display = Display(**values)
    validate_size(*display.size)
    _integer("display.max_render_scale", display.max_render_scale, 99)
    _integer("display.xvfb_min_width", display.xvfb_min_width, 4096)
    _integer("display.xvfb_min_height", display.xvfb_min_height, 4096)
    _integer("display.xvfb_margin", display.xvfb_margin, 1024, 0)
    _integer("display.pause_renders", display.pause_renders, 120, 2)
    if type(display.vsync) is not bool:
        raise ValueError("display.vsync must be a boolean")
    _minimap(display.hide_minimap)
    return display


def _runtime(values: dict) -> Runtime:
    runtime = Runtime(**values)
    parse_control(runtime.control)
    if type(runtime.software_rendering) is not bool:
        raise ValueError("runtime.software_rendering must be a boolean")
    _integer("runtime.lp_num_threads", runtime.lp_num_threads, 256)
    _integer("runtime.comparison_seed", runtime.comparison_seed, 0xFFFFFFFF)
    return runtime


def _timeouts(values: dict) -> Timeouts:
    times = Timeouts(**{key: parse_timeout(key, value) for key, value in values.items()})
    if times.idle <= times.step:
        raise ValueError("timeouts.idle must exceed timeouts.step")
    if times.stop <= times.guard_poll:
        raise ValueError("timeouts.stop must exceed timeouts.guard_poll")
    return times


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

    def isolated_baseline(self) -> Path:
        """Select the baseline for a no-follow read against the current installation."""
        path = self.admission.baseline_file
        if path.anchor != "/" or path.is_relative_to(self.paths.game_dir.resolve()):
            raise ValueError("admission.baseline_file must be outside the game installation")
        return path

    def check_outputs(self, *destinations: Path) -> None:
        """Keep resolved or no-follow destinations separate from the two originals."""
        for original, label in (
            (self.paths.game_dir, "game installation"),
            (self.admission.baseline_file, "save baseline"),
        ):
            root = original.resolve()
            if any(path.is_relative_to(root) for path in destinations):
                raise ValueError(f"output must be outside the {label}")

    def select(self, hide_minimap: bool | None, action_report: str | Path | None) -> Self:
        """An explicit report always wins, even if the unused display template is unsafe."""
        display = self.display
        if hide_minimap is not None and hide_minimap is not display.hide_minimap:
            display = replace(display, hide_minimap=_minimap(hide_minimap))
        paths = self.paths
        template = self._report_template
        if action_report is not None:
            paths = replace(paths, action_report=Path(action_report).absolute())
            template = None
        elif display is self.display:
            return self
        # Preserve explicit paths, including per-case regression reports.
        elif template is not None and paths.action_report == _report_path(template, self.display):
            paths = replace(paths, action_report=_report_path(template, display))
        return replace(self, display=display, paths=paths, _report_template=template)

    def with_minimap(self, hide_minimap: bool | None) -> Self:
        """Select the display and matching report without rereading the configuration."""
        return self.select(hide_minimap, None)


def _admission(key: str, value: object, base: Path) -> Path | str:
    if key == "baseline_sha256":
        if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
            raise ValueError("admission.baseline_sha256 must be 64 lowercase hexadecimal digits")
        return value
    if (
        not isinstance(value, str)
        or value.rsplit("/", 1)[-1] in {"", ".", ".."}
        or "//" in value
        or (value.startswith("~") and not value.startswith("~/"))
    ):
        raise ValueError("admission.baseline_file must specify a file path")
    path = base / Path(value).expanduser()
    if any(part.strip() != part for part in path.parts) or re.search(
        r"[\x00-\x1f\x7f\\]", str(path)
    ):
        raise ValueError("admission.baseline_file must be an unambiguous absolute file path")
    return path


def _path(key: str, value: object, base: Path) -> Path | str | None:
    if value == "" and key in {
        "wineserver",
        "toolchain_bin",
        "box64",
        "wine_home",
        "x86_lib_dir",
    }:
        return None
    text = path_text(f"paths.{key}", value)
    if key in {"wine", "wineserver", "xvfb"}:
        return os.path.abspath(base / Path(text).expanduser()) if "/" in text else text
    # Keep every component for the reader or writer choosing an external resource.
    path = base / Path(text).expanduser()
    return Path(os.path.abspath(path)) if key == "game_dir" else path


SECTIONS: dict[str, Section] = {
    "paths": (Paths, _path),
    "display": (Display, None),
    "runtime": (Runtime, None),
    "timeouts": (Timeouts, None),
    "admission": (Admission, _admission),
}


def environment(values: dict, hide_minimap: bool | None, action_report: str | Path | None) -> dict:
    """Select the display and expand the report template only when it is used."""
    display = _display(values["display"])
    if hide_minimap is not None and hide_minimap is not display.hide_minimap:
        display = replace(display, hide_minimap=_minimap(hide_minimap))
    paths = values["paths"].copy()
    if action_report is None:
        template = paths["action_report"]
        paths["action_report"] = _report_path(template, display)
    else:
        paths["action_report"] = Path(action_report).absolute()
        template = None
    return dict(
        paths=Paths(**paths),
        display=display,
        runtime=_runtime(values["runtime"]),
        timeouts=_timeouts(values["timeouts"]),
        admission=Admission(**values["admission"]),
        _report_template=template,
    )


def load_config(
    path: str | Path | Config | None = None,
    *,
    hide_minimap: bool | None = None,
    action_report: str | Path | None = None,
) -> Config:
    """Load only the environment or reuse a caller's already validated snapshot."""
    if isinstance(path, Config):
        return path.select(hide_minimap, action_report)
    values = load_sections(path, SECTIONS, scoped=True)
    return Config(**environment(values, hide_minimap, action_report))
