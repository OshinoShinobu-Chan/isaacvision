"""Confirmed replacement of a recognized capture installation, without backups."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import tempfile
import zipfile

from . import setup
from .installation import enable_capture, read_records
from .validation import file_id


_MOD = Path("mods/isaacvision_observer")
_ADDON = Path("IsaacVision.addon32")
_DLL = Path("opengl32.dll")
_INI = Path("ReShade.ini")
_LOG = Path("ReShade.log")
_RECORDS = ("worker.txt", "logpath.txt", "install.json")


def _signature(path: Path) -> tuple[str, str]:
    identity = file_id(path)
    if not identity or not os.access(path, os.W_OK):
        raise RuntimeError(f"文件不可写、存在链接或不是普通文件，已停止：{path}")
    return identity, setup.sha256(path)


def _check_removable(path: Path) -> None:
    """Test DELETE access without deleting, truncating or marking a file for deletion."""
    if os.name != "nt":
        return
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    open_file = kernel.CreateFileW
    open_file.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                          wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    open_file.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    # DELETE, share read/write/delete, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT.
    handle = open_file(str(path), 0x10000, 7, None, 3, 0x00200000, None)
    if handle == wintypes.HANDLE(-1).value:
        raise RuntimeError(f"文件被占用或没有删除权限，请关闭占用程序后重试：{path}") from ctypes.WinError(
            ctypes.get_last_error())
    kernel.CloseHandle(handle)


def _snapshot(base: Path, game: Path, root: Path) -> dict[Path, tuple[str, str]]:
    """Identify exactly what the confirmation dialog permits removing."""
    if not setup.is_supported_game(game) or setup.install_mode(game) != "reinstall":
        raise RuntimeError("游戏版本或采集组件已改变，请刷新后重试。")
    records = [root / name for name in _RECORDS if os.path.lexists(root / name)]
    files = {path: _signature(path) for path in records}
    bound = False
    if records:
        try:
            config = read_records(root, allow_partial=True)
            if Path(config["game_dir"]) != game:
                raise ValueError
            bound = (config.get("single_player_consent") is True
                     and config.get("codec") in ("hevc", "lossless")
                     and Path(config["bundle"]).is_absolute())
        except (ValueError, RuntimeError) as exc:
            raise RuntimeError(f"安装记录不完整或绑定了其他游戏目录，未删除任何组件：\n{root / 'install.json'}") from exc

    allowed = {
        _DLL: {setup.RESHADE_OPENGL_SHA256},
        _ADDON: setup.PREVIOUS_ADDONS | setup.COMPATIBLE_ADDONS | {setup.sha256(base / "payload" / _ADDON)},
        _MOD / "main.lua": {setup.sha256(base / "payload/isaacvision_observer/main.lua")},
        _MOD / "metadata.xml": {setup.sha256(base / "payload/isaacvision_observer/metadata.xml")},
    }
    for relative in (*allowed, _INI, _LOG):
        path = game / relative
        if not os.path.lexists(path):
            continue
        signature = _signature(path)
        if relative in allowed and signature[1] not in allowed[relative]:
            raise RuntimeError(f"文件与已知版本不匹配，无法确认归属，不会删除：{path}")
        files[path] = signature
    # A missing DLL, plug-in or Lua file is common after a partial uninstall.
    # Only a verified capture file or a matching activation can authorize repair.
    if not bound and not any(game / item in files for item in allowed if item != _DLL):
        raise RuntimeError(f"未找到可确认归属的采集组件或有效安装记录，请核对：\n{game}\n{root}")
    for path in files:
        _check_removable(path)
    return files


@dataclass(frozen=True)
class _Plan:
    """Files shown to the user and the new package contents, never a copy of old data."""

    base: Path
    game: Path
    root: Path
    log: Path
    codec: str
    old: dict[Path, tuple[str, str]]
    new: dict[Path, bytes]

    def prompt(self) -> str:
        names = "\n".join(f"  • {p.relative_to(self.game)}" for p in self.old if p.parent != self.root)
        runtime = ("旧 ReShade 将被移除，包括原先自行安装或复用的版本。"
                   if self.game / _DLL in self.old else "未找到 opengl32.dll，将从官方安装器补装 ReShade。")
        targets = f"将永久删除以下文件：\n{names}" if names else "游戏目录内没有需要删除的旧文件。"
        return (
            f"检测到已有采集组件或安装记录。\n游戏目录：{self.game}\n{targets}\n\n"
            f"{runtime}重装使用采集配置，不备份，无法恢复旧设置。"
            "其他 Mod、预设、滤镜和采集数据将保留。\n\n"
            f"安装记录将重新绑定到：{self.base}\n"
            "重装成功后会通过 Steam 启动游戏。确定继续？"
        )


def check_targets(bundle: Path, game: Path, codec: str) -> tuple[Path, Path, Path, dict[Path, tuple[str, str]]]:
    """Identify a conflicting file before asking the user for an installer."""
    if setup.game_running() or codec not in ("hevc", "lossless"):
        raise RuntimeError("请退出游戏并检查采集格式。")
    base, _ = setup.valid_bundle(bundle, require_installer=False)
    game = game.resolve(strict=True)
    root, log = setup.check_install_paths(base, game)
    return base, root, log, _snapshot(base, game, root)


def prepare(bundle: Path, game: Path, codec: str, installer: Path) -> _Plan:
    """Recheck all destinations after the picker and verify the replacement sources."""
    game = game.resolve(strict=True)
    base, root, log, old = check_targets(bundle, game, codec)
    # Use the same pinned x86 OpenGL runtime as a clean install. Reading the
    # official package first avoids invoking an uninstaller on user presets.
    try:
        with zipfile.ZipFile(setup.verify_installer(installer)) as package:
            dll = package.read("ReShade32.dll")
    except (zipfile.BadZipFile, KeyError) as exc:
        raise RuntimeError("无法从官方安装器读取 ReShade32.dll，原安装已保留。") from exc
    if hashlib.sha256(dll).hexdigest().upper() != setup.RESHADE_OPENGL_SHA256:
        raise RuntimeError("官方安装器内的 ReShade32.dll 校验失败，原安装已保留。")
    payload = base / "payload"
    if setup.sha256(payload / _ADDON) in setup.PREVIOUS_ADDONS:
        raise RuntimeError("采集包中仍是旧插件，请完整解压新包。")
    new = {
        game / _DLL: dll,
        game / _INI: (payload / _INI).read_bytes(),
        game / _ADDON: (payload / _ADDON).read_bytes(),
        game / _MOD / "main.lua": (payload / _MOD.name / "main.lua").read_bytes(),
        game / _MOD / "metadata.xml": (payload / _MOD.name / "metadata.xml").read_bytes(),
    }
    if not all(new.values()):
        raise RuntimeError("新采集组件不完整，请重新解压测试包。")
    setup.check_storage(base, game)
    root.mkdir(parents=True, exist_ok=True)
    for folder in (root, game, game / "mods", game / _MOD):
        if folder.exists():
            with tempfile.NamedTemporaryFile(dir=folder, prefix=".iv-check-"):
                pass
    return _Plan(base, game, root, log, codec, old, new)


def replace_confirmed(plan: _Plan) -> None:
    """Revalidate the approved list, then replace only those files. Never start Steam here."""
    base, game, root = plan.base, plan.game, plan.root

    def recheck() -> None:
        if (setup.game_running() or game.resolve() != game
                or setup.check_install_paths(base, game) != (root, plan.log)
                or _snapshot(base, game, root) != plan.old):
            raise RuntimeError("游戏已运行或安装文件发生变化，已停止重装。请重新确认。")

    recheck()
    setup.check_storage(base, game)
    staged: dict[Path, Path] = {}
    started = False
    try:
        # Stage only *new* bytes on the target volume. A full disk or missing
        # write permissions must be detected before the first unlink.
        (game / _MOD).mkdir(exist_ok=True, parents=True)
        for target, data in plan.new.items():
            with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".iv-new-", delete=False) as f:
                staged[target] = Path(f.name)
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            if staged[target].read_bytes() != data:
                raise RuntimeError(f"新文件写入校验失败，原安装已保留：{target.name}")
        recheck()
        for target, signature in plan.old.items():
            if target.parent == game / _MOD:
                setup.check_mod_directories(game)
            if _signature(target) != signature:
                raise RuntimeError(f"文件发生变化，已停止：{target}")
            target.unlink()
            started = True
        for target, temp in staged.items():
            # Windows rename fails if another file appeared in the meantime.
            if target.parent == game / _MOD:
                setup.check_mod_directories(game)
            temp.rename(target)
        if any(p.read_bytes() != data for p, data in plan.new.items()):
            raise RuntimeError("重装后的组件校验失败。")
        sidecars = {"ReShade.ini": file_id(game / _INI), "ReShade.log": None}
        if not (game / "ReShadePreset.ini").exists():
            sidecars["ReShadePreset.ini"] = None
        enable_capture(root, base, game, plan.log, plan.codec, "install", sidecars)
    except Exception as exc:
        if started:
            raise RuntimeError(f"已开始删除旧文件，重装未完成，未启动游戏。旧文件未备份。\n{exc}") from exc
        raise
    finally:
        for temp in staged.values():
            temp.unlink(missing_ok=True)
