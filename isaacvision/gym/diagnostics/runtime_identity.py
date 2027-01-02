"""Bind comparison receipts to the selected Linux Wine commands."""

import hashlib
import os
import platform
import stat
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from itertools import islice
from pathlib import Path

from isaacvision.config.paths import resolve_nonprivate_path

from .._paths import WINE_WRAPPER
from ..config import Config
from ..config.commands import wine_commands

_MAX_LIBRARY_ENTRIES = 4096
_MAX_LIBRARY_BYTES = 512 << 20
_MAX_LIBRARY_DEPTH = 16
_PIN = os.O_PATH | os.O_NOFOLLOW


def _executable_sha256(path: Path, label: str) -> str:
    if not path.is_file() or not os.access(path, os.X_OK):
        raise FileNotFoundError(f"missing executable for runtime identity: {label}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def _pin_path(path: Path, dir_fd: int | None = None) -> Generator[int]:
    """Open a resolved path component by component without following new symlinks."""
    with ExitStack() as stack:
        for part in path.parts[:-1]:
            dir_fd = os.open(part, _PIN | os.O_DIRECTORY, dir_fd=dir_fd)
            stack.callback(os.close, dir_fd)
        fd = os.open(path.name, _PIN, dir_fd=dir_fd)
        stack.callback(os.close, fd)
        yield fd


def _library_file(fd: int, remaining: int) -> tuple[bytes, int]:
    meta = os.fstat(fd)
    if not stat.S_ISREG(meta.st_mode) or meta.st_nlink != 1:
        raise ValueError("expected a regular, unshared x86 runtime library file")
    if meta.st_size > remaining:
        raise ValueError("x86 runtime libraries exceed their byte limit")
    digest = hashlib.sha256()
    with open(f"/proc/self/fd/{fd}", "rb") as stream:
        unread = meta.st_size
        while unread:
            length = min(unread, 1 << 20)
            block = stream.read(length)
            if len(block) != length:
                raise ValueError("x86 runtime library changed while hashing")
            digest.update(block)
            unread -= length
        after = os.fstat(fd)
        if stream.read(1) or (meta.st_mtime_ns, meta.st_ctime_ns) != (
            after.st_mtime_ns,
            after.st_ctime_ns,
        ):
            raise ValueError("x86 runtime library changed while hashing")
    return digest.digest(), meta.st_size


def _library_tree_sha256(directory: Path) -> str:
    root = resolve_nonprivate_path(directory, strict=True)
    if Path.home().resolve().is_relative_to(root):
        raise ValueError("overly broad x86 runtime library directory")
    digest = hashlib.sha256()
    entries, size = 0, 0

    def walk(fd: int, path: Path) -> None:
        nonlocal entries, size
        if len(path.parts) > _MAX_LIBRARY_DEPTH:
            raise ValueError("x86 runtime library directory is too deep")
        directory_fd = os.open(f"/proc/self/fd/{fd}", os.O_RDONLY | os.O_DIRECTORY)
        try:
            with os.scandir(directory_fd) as children:
                names = [
                    entry.name for entry in islice(children, _MAX_LIBRARY_ENTRIES - entries + 1)
                ]
            entries += len(names)
            if entries > _MAX_LIBRARY_ENTRIES:
                raise ValueError("too many entries in the x86 runtime library directory")
            for name in sorted(names, key=os.fsencode):
                relative = path / name
                with _pin_path(Path(name), directory_fd) as child:
                    mode = os.fstat(child).st_mode
                    if stat.S_ISDIR(mode):
                        walk(child, relative)
                        continue
                    if stat.S_ISLNK(mode):
                        target = (root / relative).resolve()
                        if target == root or not target.is_relative_to(root):
                            raise ValueError("x86 runtime library symlink would escape its tree")
                        with _pin_path(target.relative_to(root), root_fd) as resolved:
                            checksum, length = _library_file(resolved, _MAX_LIBRARY_BYTES - size)
                    else:
                        checksum, length = _library_file(child, _MAX_LIBRARY_BYTES - size)
                    size += length
                    digest.update(os.fsencode(relative) + b"\0" + checksum)
        finally:
            os.close(directory_fd)

    with _pin_path(root) as root_fd:
        walk(root_fd, Path())
    return digest.hexdigest()


def runtime_identity(config: Config) -> dict[str, str]:
    """Return the host architecture and selected Wine runtime hashes, without local paths."""
    binary, server_command = wine_commands(config)
    launcher = Path(binary)
    identity = {
        "machine": platform.machine(),
        "wine_sha256": _executable_sha256(launcher, "Wine launcher"),
    }
    if launcher.resolve() == WINE_WRAPPER.resolve():
        # The wrapper takes defaults from the path used to invoke it, even via a symlink.
        wine_home = config.paths.wine_home or launcher.parent / "wine-dist"
        box64 = config.paths.box64 or launcher.parent / "box64-build/box64"
        libraries = config.paths.x86_lib_dir or launcher.parent / "x86-libs/lib/x86_64-linux-gnu"
        identity.update(
            box64_sha256=_executable_sha256(box64, "Box64"),
            wine_home_wine_sha256=_executable_sha256(wine_home / "bin/wine", "Wine distribution"),
            wine_home_wineserver_sha256=_executable_sha256(
                wine_home / "bin/wineserver", "Wine distribution wineserver"
            ),
            x86_libs_sha256=_library_tree_sha256(libraries),
        )
    if len(server_command) == 1:
        identity["wineserver_sha256"] = _executable_sha256(Path(server_command[0]), "wineserver")
    elif "wine_home_wineserver_sha256" in identity:
        identity["wineserver_sha256"] = identity["wine_home_wineserver_sha256"]
    else:
        raise FileNotFoundError("cannot identify the wineserver; configure paths.wineserver")
    return identity
