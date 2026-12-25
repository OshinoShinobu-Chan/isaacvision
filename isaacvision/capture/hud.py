"""Compact display state shared with capture/native/hud.hpp, outside the archive."""

from collections import deque
from pathlib import Path

from .bridge import CONSOLE_OPEN, CONSOLE_UNAVAILABLE, WRONG_ASPECT
from .recorder import Recorder

# Low byte: state. Next byte: recent accepted frames per second, 0 if starting.
WAIT, RECORD, REVIEW, PAUSE, STALLED, STORAGE, ERROR, STOP, SLOW = range(9)
MOD_DISABLED, MODS_OFF, MOD_SILENT, MOD_MISSING = range(9, 13)
ASPECT = 13
CONSOLE, CONSOLE_ERROR = 14, 15
MOD_WARNINGS = {
    MOD_DISABLED: "观察 Mod 已禁用。请在游戏的 Mods 菜单启用 IsaacVision Observer，再进入单人局。",
    MODS_OFF: "游戏的 Mods 总开关已关闭。请开启 Mods 并启用 IsaacVision Observer。",
    MOD_SILENT: "已检测到开局，但未收到单人观测。请检查 IsaacVision Observer 是否运行，并确认是单人局。",
    MOD_MISSING: "观察 Mod 脚本缺失或版本不匹配。请退出游戏并修复安装。",
}


class ModMonitor:
    """Report missing or silent observation scripts for one game session.

    Notes:
        Checks use monotonic seconds and never authorize capture. A game
        directory of None disables filesystem checks for synthetic runs.

    Attributes:
        None.
    """

    def __init__(self, game: Path | None):
        self._folder = game / "mods/isaacvision_observer" if game else None
        self._next = 0.0
        self._warning = 0
        self._since = None

    def _settings(self, options: Path) -> int:
        if self._folder is None:
            return 0
        try:
            for line in options.read_text("utf-8-sig", errors="replace").splitlines():
                key, _, value = line.partition("=")
                if key.strip() == "EnableMods" and value.strip() == "0":
                    return MODS_OFF
        except OSError:
            pass
        # The game toggles this single file in the Mods menu (FUN_00869d40).
        if (self._folder / "disable.it").is_file():
            return MOD_DISABLED
        if not (self._folder / "main.lua").is_file():
            return MOD_MISSING
        return 0

    def check(self, recorder: Recorder, now: float, *, console_paused: bool = False) -> int:
        # Real valid frame observations take precedence over options.ini,
        # which may not yet reflect a change made in the game's menu.
        if console_paused or recorder.rate() or recorder.reason:
            self._since = None
            return 0
        if now >= self._next:
            self._next = now + 1
            self._warning = self._settings(recorder.observer.log_path.with_name("options.ini"))
        if self._warning or not recorder.observer.in_level:
            self._since = None
            return self._warning
        if self._since is None:
            self._since = now
        return MOD_SILENT if now - self._since >= 3 else 0


class Meter:
    """Encode recording state and the recent frame rate for the native HUD.

    Notes:
        Pass monotonic seconds for one recorder. Pauses and segment changes
        reset the rate estimate; only accepted frames count.

    Attributes:
        None.
    """

    def __init__(self):
        self._folder = None
        self._times = deque()
        self._last = 0.0

    def update(self, recorder: Recorder, native: dict, paused: bool, now: float, accepted: bool) -> int:
        if native.get("overlay_pending") or (native["status"] == 2 and not native.get("overlay_approved")):
            state = REVIEW
        elif native["status"] == CONSOLE_OPEN:
            state = CONSOLE
        elif native["status"] == CONSOLE_UNAVAILABLE:
            state = CONSOLE_ERROR
        elif native["status"] in (0, 2):
            state = WAIT
        elif recorder.reason:
            state = STORAGE
        elif native["status"] == WRONG_ASPECT:
            state = PAUSE if paused or not native["foreground"] else ASPECT
        elif native["status"] > 2:
            state = ERROR
        elif paused or not native["foreground"]:
            state = PAUSE
        elif not recorder.rate():
            state = STALLED if recorder.folder else WAIT
        else:
            state = RECORD
        if state != RECORD or recorder.folder != self._folder:
            self._times.clear()
            self._folder = recorder.folder if state == RECORD else None
            self._last = now
        if state != RECORD:
            return state
        if accepted:
            self._last = now
            self._times.append(now)
        if now - self._last >= 1:
            return STALLED
        while self._times and now - self._times[0] > 1.5:
            self._times.popleft()
        if not self._times:
            return WAIT
        duration = self._times[-1] - self._times[0]
        if duration < 0.5:
            return RECORD
        hz = min(255, round((len(self._times) - 1) / duration))
        return (SLOW if hz < 27 else RECORD) | (hz << 8)
