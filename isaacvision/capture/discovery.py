"""Read-only Steam discovery, game version and log location checks."""

import os
from pathlib import Path
import re
import subprocess
import winreg

from .validation import sha256

GAME_EXE = "isaac-ng.exe"
GAME_SHA256 = "04469D0C3D3581936FCF85BEA5F9F4F3A65B2CCF96B36310456C9626BAC36DC6"


def _steam_roots() -> list[Path]:
    roots: list[Path] = []
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as key:
            for name in ("SteamPath", "InstallPath"):
                try:
                    value, _ = winreg.QueryValueEx(key, name)
                    roots.append(Path(os.path.expandvars(value)).resolve())
                except OSError:
                    pass
    except OSError:
        return []
    libraries = dict.fromkeys(roots)
    for root in dict.fromkeys(roots):
        try:
            text = (root / "steamapps/libraryfolders.vdf").read_text("utf-8", errors="replace")
        except OSError:
            continue
        for match in re.finditer(r'"(?:path|[0-9]+)"\s*"((?:[^"\\]|\\.)+)"', text, re.I):
            raw = match.group(1).replace("\\\\", "\\").replace(r"\"", '"')
            if re.match(r"^[A-Za-z]:\\", raw) or raw.startswith("\\\\"):
                libraries[Path(raw).resolve()] = None
    return list(libraries)


def is_supported_game(game_dir: Path) -> bool:
    try:
        exe = game_dir.resolve(strict=True) / GAME_EXE
        return exe.is_file() and sha256(exe) == GAME_SHA256
    except (OSError, ValueError):
        return False


def find_game() -> Path | None:
    """Find a supported local game installation without changing any files."""
    for library in _steam_roots():
        candidate = library / "steamapps/common/The Binding of Isaac Rebirth"
        if is_supported_game(candidate):
            return candidate.resolve()
    return None


def log_path(game_dir: Path) -> Path:
    """Read the configured absolute log location without guessing a fallback."""
    text = (game_dir / "savedatapath.txt").read_text(encoding="utf-8-sig")
    match = re.search(r"^\s*Save Data Path\s*:\s*(.+?)\s*$", text, re.I | re.M)
    if not match:
        raise ValueError("savedatapath.txt 中没有可识别的 Save Data Path。")
    data_dir = Path(os.path.expandvars(match.group(1).strip().strip('"')))
    if not data_dir.is_absolute():
        raise ValueError("游戏 Save Data Path 不是绝对路径，拒绝猜测日志位置。")
    data_dir = data_dir.resolve(strict=False)
    if not data_dir.is_dir():
        raise ValueError("游戏 Save Data Path 当前不可用。")
    return data_dir / "log.txt"


def game_running() -> bool:
    """Block changes if the process list is unavailable."""
    try:
        result = subprocess.run(
            [str(Path(os.environ["SystemRoot"]) / "System32/tasklist.exe"),
             "/FI", f"IMAGENAME eq {GAME_EXE}", "/NH"],
            capture_output=True, text=True, encoding="mbcs", errors="replace",
            timeout=5, check=False, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        return result.returncode != 0 or GAME_EXE.lower() in result.stdout.lower()
    except (OSError, subprocess.SubprocessError):
        return True
