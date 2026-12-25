"""Read-only inspection of existing ReShade files before capture setup."""

from __future__ import annotations

from collections.abc import Callable
import os
from pathlib import Path
import re
import stat


_OTHER_PROXIES = (
    "dxgi.dll", "d3d9.dll", "d3d10.dll", "d3d11.dll", "d3d12.dll", "ddraw.dll",
    "ReShade32.dll", "ReShade64.dll", "GShade.ini",
)
_SIDECARS = ("ReShade.ini", "ReShade.log", "ReShadePreset.ini", "reshade-shaders")


def _lstat(path: Path) -> os.stat_result | None:
    try:
        return path.lstat()
    except FileNotFoundError:
        return None


def _require_regular(name: str, info: os.stat_result) -> None:
    directory = name == "reshade-shaders"
    valid = stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)
    if not valid or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        kind = "普通目录" if directory else "普通文件"
        raise RuntimeError(f"{name} 不是{kind}，可能是链接或重解析点。未改动任何文件，请检查该路径。")


def _addon_settings(ini: Path) -> dict[str, str]:
    """Inspect only the add-on section; user presets and other sections are opaque."""
    raw = ini.read_bytes()
    encoding = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    try:
        text = raw.decode(encoding)
        if "\0" in text:
            raise ValueError("NUL")
    except ValueError as exc:
        raise RuntimeError("无法解析 ReShade.ini。请检查文件编码，建议使用 UTF-8。") from exc
    settings = {}
    active = found = False
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith((";", "#", "//")):
            continue
        problem = f"请检查 ReShade.ini 第 {number} 行：[ADDON] 配置不完整或重复。"
        if line.startswith("["):
            section = re.fullmatch(r"\[([^]]+)\]\s*(?:[;#].*)?", line)
            if not section:
                raise RuntimeError(problem)
            active = section[1].strip().casefold() == "addon"
            if active and found:
                raise RuntimeError(problem)
            found |= active
        elif active:
            key, equals, value = line.partition("=")
            key = key.strip().casefold()
            if not key or not equals or key in settings:
                raise RuntimeError(problem)
            settings[key] = value.strip()
    return settings


def _check_addon_config(game: Path) -> None:
    settings = _addon_settings(game / "ReShade.ini")
    # ReShade 6.9.1 addon_manager.cpp iterates one directory, non-recursively.
    # Our add-on is always installed in the game's root, never a custom folder.
    path = settings.get("addonpath", "")
    if path:
        root = game.resolve()
        if re.search(r"%[^%]+%", path):
            raise RuntimeError("ReShade.ini 的 AddonPath 含环境变量。请确认加载目录为游戏根目录（.）。")
        if Path(os.path.abspath(root / path)) != root:
            raise RuntimeError(
                f"ReShade.ini 的 AddonPath={path} 指向游戏目录之外或子目录，无法加载游戏根目录中的采集插件。"
                "请在 ReShade 中核对加载项目录，需要使用游戏根目录（.）。原设置已保留。"
            )
    # The native loader also checks the file part of 'display name@file'
    # before attempting to load the DLL. Display names may contain spaces.
    for entry in settings.get("disabledaddons", "").split(","):
        entry = entry.strip().casefold()
        if "*" in entry or "?" in entry:
            raise RuntimeError("ReShade.ini 的 DisabledAddons 含通配符，请核对禁用列表。")
        if entry == "isaacvision" or entry.rpartition("@")[2] == "isaacvision.addon32":
            raise RuntimeError("ReShade.ini 的 DisabledAddons 包含 IsaacVision。请在 ReShade 加载项中启用它。")


def inspect_reshade(game: Path, expected_sha256: str, sha256: Callable[[Path], str],
                    *, check_config: bool = True, allow_missing_runtime: bool = False) -> str:
    """Return 'install' or 'reuse'; refuse ambiguous ownership without changing files."""
    try:
        conflicts = [n for n in _OTHER_PROXIES if _lstat(game / n) is not None]
        if conflicts:
            raise RuntimeError("发现可能冲突的代理或配置：" + "、".join(conflicts)
                               + "。请核对来源和用途；未改动任何文件。")
        names = list(_SIDECARS)
        names.extend(p.name for p in game.iterdir() if p.suffix.lower() in (".addon", ".addon32")
                     and p.name.casefold() != "isaacvision.addon32")
        sidecars = {name: info for name in names if (info := _lstat(game / name)) is not None}
        dll = game / "opengl32.dll"
        info = _lstat(dll)
        if info is None:
            if sidecars and not allow_missing_runtime:
                raise RuntimeError("未找到 opengl32.dll，发现可能的 ReShade 残留：" + "、".join(sidecars)
                                   + "。未改动任何文件。请核对并备份，或恢复兼容的官方 ReShade 后再试。")
            for name, item in sidecars.items():
                _require_regular(name, item)
            return "install"
        _require_regular(dll.name, info)
        try:
            digest = sha256(dll)
        except OSError as exc:
            raise RuntimeError("无法读取 opengl32.dll 并核对 SHA256；未改动任何文件，请检查读取权限。") from exc
        if digest.upper() != expected_sha256.upper():
            raise RuntimeError(
                "opengl32.dll 的 SHA256 与官方 ReShade 6.9.1 x86 OpenGL 完整加载项版不匹配。"
                "它可能是其他版本或第三方 DLL。未改动任何文件。请先确认来源，只有兼容版本才能复用。"
            )
        for name, info in sidecars.items():
            _require_regular(name, info)
        if check_config and "ReShade.ini" in sidecars:
            _check_addon_config(game)
        return "reuse"
    except OSError as exc:
        raise RuntimeError(f"无法检查 ReShade：{exc}。请检查游戏目录及文件权限，未改动任何文件。") from exc
