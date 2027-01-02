"""Stage an independent private copy of the user-supplied game files."""

import ctypes
import errno
import fcntl
import os
import stat
import struct
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO

from isaacvision.config.paths import nonprivate_path

from .._paths import MOD_DIR
from ..config.settings import Paths

_ROOT_FILES = (
    "isaac-ng.exe",
    "Lua5.3.3r.dll",
    "OpenAL32.dll",
    "msvcp140.dll",
    "steam_api.dll",
    "vcruntime140.dll",
)
_PLATFORM_FILES = ("configs.app.ini", "steam_appid.txt")
_RESOURCE_DIRS = ("resources", "resources-dlc3", "resources.jp", "resources.kr")
_MAIN = "resources/scripts/main.lua"
_SOCKET = "resources/scripts/socket/core.dll"
_PROJECT_MAIN = MOD_DIR / "main.lua"
_RUNTIME_FILE_LIMIT = 16 << 20
_RESOURCE_FILE_LIMIT = 32 << 20
_BOOTSTRAP_LIMIT = 1 << 20
_SOCKET_LIMIT = 2 << 20
_RUNTIME_BYTES_LIMIT = 1_200_000_000
_RUNTIME_ENTRY_LIMIT = 14_000
_RESOURCE_DEPTH_LIMIT = 12
_DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_FICLONERANGE = 0x4020940D
_NO_REFLINK = {errno.EINVAL, errno.ENOSYS, errno.ENOTTY, errno.EOPNOTSUPP, errno.EXDEV}
_RENAME_NOREPLACE = 1


def _open_directory(parent: int, name: str, display: Path | str) -> int:
    try:
        return os.open(name, _DIRECTORY_FLAGS, dir_fd=parent)
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
            raise ValueError(f"invalid game staging directory: {display}") from exc
        raise


@contextmanager
def _source_directory(parent: int, name: str, display: str):
    fd = _open_directory(parent, name, display)
    try:
        before = os.fstat(fd)
        yield fd
        after = os.stat(name, dir_fd=parent, follow_symlinks=False)
        if _file_version(after) != _file_version(before):
            raise ValueError(f"game input directory changed while staging: {display}")
    finally:
        os.close(fd)


@contextmanager
def _directory(path: Path, *, outside: os.stat_result | None = None):
    """Pin an absolute directory without following symlinks in its ancestry."""
    fd = os.open(path.anchor, _DIRECTORY_FLAGS)
    try:
        for part in path.parts[1:]:
            opened = _open_directory(fd, part, path)
            os.close(fd)
            fd = opened
            if outside is not None and os.path.samestat(os.fstat(fd), outside):
                raise ValueError(f"game staging paths must be outside the original: {path}")
        yield fd
    finally:
        os.close(fd)


def _verify_directory(path: Path, fd: int) -> None:
    with _directory(path) as current:
        if not os.path.samestat(os.fstat(fd), os.fstat(current)):
            raise ValueError(f"game staging directory was replaced: {path}")


def _file_version(meta: os.stat_result) -> tuple[int, ...]:
    return (
        meta.st_dev,
        meta.st_ino,
        meta.st_mode,
        meta.st_nlink,
        meta.st_size,
        meta.st_mtime_ns,
        meta.st_ctime_ns,
    )


def _copy_data(original: BinaryIO, staged: BinaryIO, size: int, name: str) -> None:
    # Clone only the validated range, even if another process grows the source.
    request = struct.pack("=qQQQ", original.fileno(), 0, size, 0)
    try:
        fcntl.ioctl(staged.fileno(), _FICLONERANGE, request)
        return
    except OSError as exc:
        if exc.errno not in _NO_REFLINK:
            raise
    remaining = size
    while remaining:
        block = original.read(min(remaining, 1 << 20))
        if not block:
            raise ValueError(f"game input changed size while staging: {name}")
        staged.write(block)
        remaining -= len(block)


class _CopyBudget:
    """Bound the number of files and directories and the total bytes copied."""

    def __init__(self):
        self.entries = 0
        self.total = 0

    def reserve(self, size: int = 0) -> None:
        if self.entries >= _RUNTIME_ENTRY_LIMIT:
            raise ValueError("too many entries in the game package")
        if self.total + size > _RUNTIME_BYTES_LIMIT:
            raise ValueError("game package exceeds its total byte limit")
        self.entries += 1
        self.total += size


def _stage_file(
    parent: int,
    name: str,
    target: Path,
    limit: int,
    *,
    budget: _CopyBudget | None = None,
    relative: str | None = None,
) -> None:
    label = relative if relative is not None else name
    # O_PATH pins the inode without opening a possible FIFO or device for I/O.
    pinned = os.open(name, os.O_PATH | os.O_NOFOLLOW, dir_fd=parent)
    try:
        meta = os.fstat(pinned)
        if not stat.S_ISREG(meta.st_mode) or meta.st_nlink != 1 or not 0 < meta.st_size <= limit:
            raise ValueError(f"invalid game staging file: {label}")
        if budget is not None:
            budget.reserve(meta.st_size)
        with open(f"/proc/self/fd/{pinned}", "rb") as original, target.open("xb") as staged:
            _copy_data(original, staged, meta.st_size, label)
            staged.flush()
            if os.fstat(staged.fileno()).st_size != meta.st_size:
                raise ValueError(f"game input changed size while staging: {label}")
        current = os.stat(name, dir_fd=parent, follow_symlinks=False)
        if _file_version(current) != _file_version(meta):
            raise ValueError(f"game input changed while staging: {label}")
    finally:
        os.close(pinned)


def _stage_resources(
    parent: int, name: str, staged: Path, relative: str, budget: _CopyBudget, depth: int = 0
) -> None:
    if depth > _RESOURCE_DEPTH_LIMIT:
        raise ValueError(f"game resource directory is too deep: {relative}")
    with _source_directory(parent, name, relative) as fd:
        budget.reserve()
        (staged / relative).mkdir()
        with os.scandir(fd) as entries:
            for entry in entries:
                if not entry.name.isascii() or not entry.name.isprintable() or "\\" in entry.name:
                    raise ValueError(f"invalid name in game resource directory: {relative}")
                path = f"{relative}/{entry.name}"
                if entry.is_dir(follow_symlinks=False):
                    _stage_resources(fd, entry.name, staged, path, budget, depth + 1)
                else:
                    _stage_file(
                        fd,
                        entry.name,
                        staged / path,
                        _RESOURCE_FILE_LIMIT,
                        budget=budget,
                        relative=path,
                    )


def _stage_runtime(source: int, staged: Path) -> None:
    budget = _CopyBudget()
    for name in _ROOT_FILES:
        _stage_file(source, name, staged / name, _RUNTIME_FILE_LIMIT, budget=budget)
    platform = "steam_settings"
    with _source_directory(source, platform, platform) as fd:
        budget.reserve()
        (staged / platform).mkdir()
        for name in _PLATFORM_FILES:
            relative = f"{platform}/{name}"
            _stage_file(
                fd,
                name,
                staged / relative,
                _RUNTIME_FILE_LIMIT,
                budget=budget,
                relative=relative,
            )
    for name in _RESOURCE_DIRS:
        _stage_resources(source, name, staged, name, budget)


def _publish(parent: int, staged: Path, name: str) -> None:
    # Atomically publish without overwriting another caller's directory.
    renameat2 = ctypes.CDLL(None, use_errno=True).renameat2
    if renameat2(parent, os.fsencode(staged), parent, os.fsencode(name), _RENAME_NOREPLACE):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), name)


def stage_game(game: Path, paths: Paths, *, scenario: bool = False) -> None:
    """Copy the game to a new path under the caller's private directory.

    ``paths.game_dir`` is the read-only original. ``paths.luasocket`` selects a
    single external DLL; no file in the original can serve as that input.
    """
    game = Path(os.path.abspath(game))
    source = Path(os.path.abspath(paths.game_dir))
    core = nonprivate_path(paths.luasocket)
    if game.is_relative_to(source) or core.is_relative_to(source):
        raise ValueError("game staging paths must be outside the original")
    if not game.name:
        raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), game)
    if core in (
        _PROJECT_MAIN,
        _PROJECT_MAIN.with_name("iv_scene.lua"),
    ):
        raise ValueError("LuaSocket and the project bootstrap must be different files")

    with _directory(source) as original:
        outside = os.fstat(original)
        with (
            _directory(game.parent, outside=outside) as parent,
            _directory(core.parent, outside=outside) as socket_dir,
            _directory(_PROJECT_MAIN.parent, outside=outside) as project_dir,
        ):
            try:
                os.stat(game.name, dir_fd=parent, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), game)
            # Use the pinned parent for creation and cleanup even if it is renamed.
            parent_path = Path(f"/proc/self/fd/{parent}")
            with TemporaryDirectory(prefix=".isaacvision-game-", dir=parent_path) as temporary:
                work = Path(temporary)
                bootstrap = work / "main.lua"
                socket = work / "core.dll"
                _stage_file(project_dir, _PROJECT_MAIN.name, bootstrap, _BOOTSTRAP_LIMIT)
                if scenario:
                    _stage_file(
                        project_dir, "iv_scene.lua", work / "iv_scene.lua", _BOOTSTRAP_LIMIT
                    )
                _stage_file(socket_dir, core.name, socket, _SOCKET_LIMIT)
                _verify_directory(_PROJECT_MAIN.parent, project_dir)
                _verify_directory(core.parent, socket_dir)
                staged = work / "game"
                staged.mkdir(mode=0o700)
                _stage_runtime(original, staged)
                bootstrap.replace(staged / _MAIN)
                if scenario:
                    (work / "iv_scene.lua").replace(staged / "resources/scripts/iv_scene.lua")
                (staged / _SOCKET).parent.mkdir(exist_ok=True)
                socket.replace(staged / _SOCKET)
                for name in ("mods", "data"):
                    (staged / name).mkdir(mode=0o700)
                _verify_directory(source, original)
                _verify_directory(game.parent, parent)
                _publish(parent, staged.relative_to(parent_path), game.name)
