"""Constrain the native Wine process tree without touching the caller's sandbox.

This module is also executed as a separate, isolated Python program. Landlock
restricts file content access and TCP ports. The trusted bridge fixes the peer
address to 127.0.0.1; Landlock does not filter IP addresses or pathname sockets.
"""

from __future__ import annotations

import ctypes as c
import errno
import os
import platform
import shutil
import socket
import stat
import struct
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..config.settings import Paths

# Linux x86-64 and AArch64 share the Landlock UAPI numbers.
_CREATE, _ADD, _RESTRICT = 444, 445, 446
_LIBC = c.CDLL(None, use_errno=True)
_EXEC, _WRITE, _READ, _LIST = 1, 2, 4, 8
_READ_ONLY = _EXEC | _READ | _LIST
_ALL_FILES = (1 << 15) - 1  # ABI 3 through TRUNCATE, including REFER.
_TCP_BIND, _TCP_CONNECT = 1, 2
_NO_NEW_PRIVS = 38
_SERVER_ROOT = Path(f"/tmp/.wine-{os.getuid()}")


def _syscall(number, *args):
    result = _LIBC.syscall(number, *args)
    if result < 0:
        code = c.get_errno()
        raise OSError(code, f"Landlock {number}: {os.strerror(code)}")
    return result


def _abi() -> int:
    if sys.platform != "linux" or platform.machine() not in ("aarch64", "x86_64"):
        raise OSError("the Wine guard requires Linux AArch64 or x86-64 and Landlock")
    return _syscall(_CREATE, 0, 0, 1)


def require_support() -> None:
    """Fail before allocating a display if access controls cannot be enforced."""
    if _abi() < 4:
        raise OSError("Linux Landlock ABI 4 or newer is required for TCP isolation")
    c.CDLL("libseccomp.so.2")


@contextmanager
def _server_directory(prefix: Path, parent: Path = _SERVER_ROOT):
    """Reserve only the directory Wine selects for this prefix device and inode."""
    parent.mkdir(mode=0o700, exist_ok=True)
    info = parent.lstat()
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.geteuid()
        or stat.S_IMODE(info.st_mode) != 0o700
    ):
        raise ValueError("unsafe Wine server root")
    key = prefix.lstat()
    if not stat.S_ISDIR(key.st_mode) or key.st_uid != os.geteuid():
        raise ValueError("unsafe Wine prefix")
    path = parent / f"server-{key.st_dev:x}-{key.st_ino:x}"
    path.mkdir(mode=0o700)
    original = path.lstat()
    try:
        yield path
    finally:
        try:
            actual = path.lstat()
        except FileNotFoundError:
            pass  # Normal if Wine removed the empty server directory.
        else:
            if not os.path.samestat(original, actual):
                raise ValueError("Wine server directory was replaced")
            shutil.rmtree(path)


def _allow_path(fd: int, path: Path, rights: int):
    handle = os.open(path, os.O_PATH)
    try:
        if not stat.S_ISDIR(os.fstat(handle).st_mode):
            rights &= _EXEC | _READ | _WRITE
        # struct landlock_path_beneath_attr is packed, including on 64-bit hosts.
        _syscall(_ADD, fd, 1, struct.pack("=Qi", rights, handle), 0)
    finally:
        os.close(handle)


def _restrict_files(root: Path, server: Path, port: int, runtime: list[Path]):
    version = _abi()
    if version < 4 or not 1 <= port <= 65535:
        raise ValueError("invalid guard parameters or Landlock ABI")
    rules = struct.pack("=QQ", _ALL_FILES, _TCP_BIND | _TCP_CONNECT)
    if version >= 6:
        # Use pathname sockets for X11; keep abstract sockets inside this domain.
        rules += struct.pack("=Q", 1)
    fd = _syscall(_CREATE, rules, len(rules), 0)
    try:
        _allow_path(fd, root, _ALL_FILES)
        _allow_path(fd, server, _ALL_FILES)
        _allow_path(fd, Path("/dev/null"), _READ | _WRITE)
        for name in (
            "/dev/zero",
            "/dev/urandom",
            "/dev/random",
            "/bin",
            "/lib",
            "/lib64",
            "/usr/bin",
            "/usr/lib",
            "/usr/lib64",
            "/usr/libexec",
            "/usr/share",
            "/etc/ld.so.cache",
            "/etc/localtime",
            "/etc/fonts",
            "/etc/hosts",
            "/etc/nsswitch.conf",
            "/etc/passwd",
            "/etc/group",
            "/var/cache/fontconfig",
            "/sys/devices/system/cpu",
            "/sys/devices/system/node",
            "/proc/self",
            "/proc/cpuinfo",
            "/proc/meminfo",
            "/proc/stat",
            "/proc/uptime",
            "/proc/sys/kernel",
            "/proc/sys/vm",
        ):
            try:
                _allow_path(fd, Path(name), _READ_ONLY)
            except FileNotFoundError:
                pass  # Distribution-specific optional system paths.
        for path in runtime:
            _allow_path(fd, path, _READ_ONLY)
        _syscall(_ADD, fd, 2, struct.pack("=QQ", _TCP_CONNECT, port), 0)
        if _LIBC.prctl(_NO_NEW_PRIVS, 1, 0, 0, 0):
            code = c.get_errno()
            raise OSError(code, f"PR_SET_NO_NEW_PRIVS: {os.strerror(code)}")
        _syscall(_RESTRICT, fd, 0)
    finally:
        os.close(fd)


class _Arg(c.Structure):
    _fields_ = [("arg", c.c_uint), ("op", c.c_int), ("a", c.c_uint64), ("b", c.c_uint64)]


def _restrict_sockets(lib):
    # The Wine server and X11 require AF_UNIX, including datagram sockets.
    # Only TCP is needed for the LuaSocket client. Reject alternate transports.
    allow, deny = 0x7FFF0000, 0x00050000 | errno.EACCES
    lib.seccomp_init.argtypes = [c.c_uint32]
    lib.seccomp_init.restype = c.c_void_p
    lib.seccomp_rule_add_array.argtypes = [
        c.c_void_p,
        c.c_uint32,
        c.c_int,
        c.c_uint,
        c.POINTER(_Arg),
    ]
    lib.seccomp_load.argtypes = lib.seccomp_release.argtypes = [c.c_void_p]
    lib.seccomp_release.restype = None
    policy = lib.seccomp_init(allow)
    if not policy:
        raise OSError("seccomp_init failed")

    def check(status):
        if status:
            raise OSError(-status, f"libseccomp: {os.strerror(-status)}")

    def reject(name, *conditions):
        number = lib.seccomp_syscall_resolve_name(name)
        if number < 0:
            raise OSError(f"libseccomp does not recognize {name!r}")
        arguments = (_Arg * len(conditions))(*conditions)
        check(lib.seccomp_rule_add_array(policy, deny, number, len(conditions), arguments))

    try:
        lt, eq, gt, masked_eq = 2, 4, 6, 7
        reject(b"socket", _Arg(0, lt, socket.AF_UNIX))
        reject(b"socket", _Arg(0, gt, socket.AF_INET))
        for bit in (1, 2, 4, 8):
            # SOCK_STREAM == 1. Ignore the NONBLOCK/CLOEXEC flags.
            reject(
                b"socket",
                _Arg(0, eq, socket.AF_INET),
                _Arg(1, masked_eq, bit, 0 if bit == 1 else bit),
            )
        reject(b"io_uring_setup")
        check(lib.seccomp_load(policy))
    finally:
        lib.seccomp_release(policy)


def _runtime_files(paths: Paths, launcher: Path, server: Path) -> list[Path]:
    # The isolated child runs this file without the project on sys.path.
    # Only the parent resolves and checks user-configured runtime locations.
    from isaacvision.config.paths import resolve_nonprivate_path

    from .._paths import WINE_WRAPPER

    binary = resolve_nonprivate_path(launcher, strict=True)
    files = {binary}
    if server != launcher:
        files.add(resolve_nonprivate_path(server, strict=True))
    if binary == WINE_WRAPPER:
        base = launcher.parent
        files.add(resolve_nonprivate_path(paths.box64 or base / "box64-build/box64", strict=True))
        libraries = paths.x86_lib_dir or base / "x86-libs/lib/x86_64-linux-gnu"
        files.add(resolve_nonprivate_path(libraries, strict=True))
        wine = paths.wine_home or base / "wine-dist"
    else:
        wine = binary.parent.parent if launcher.parent.name == "bin" else None
    if wine is not None:
        home = resolve_nonprivate_path(wine, strict=True)
        for sub in ("bin", "lib", "share"):
            directory = wine / sub
            if directory.is_dir():
                target = resolve_nonprivate_path(directory, strict=True)
                if target == home or not target.is_relative_to(home):
                    raise ValueError("Wine runtime directory escaped its installation")
                files.add(target)
    return sorted(files)


@contextmanager
def guarded_wine(
    root: Path,
    paths: Paths,
    binary: str,
    server: list[str],
    port: int,
    *,
    baseline: Path | None = None,
):
    """Build guarded commands after the launcher's preflight has called require_support()."""
    info = root.stat()
    if root.resolve() != root or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise ValueError("Wine guard requires a private, owned instance directory")
    files = _runtime_files(paths, Path(binary), Path(server[0]))
    source = baseline.resolve(strict=True) if baseline is not None else None
    for path in files:
        if source is not None and source.is_relative_to(path):
            raise ValueError("Wine runtime must not include the save baseline")
        if path.is_dir() and (
            root.is_relative_to(path)
            or paths.game_dir.is_relative_to(path)
            or Path.home().is_relative_to(path)
        ):
            raise ValueError("overly broad Wine runtime directory")
    prefix = root / "prefix"
    prefix.mkdir(mode=0o700)
    with _server_directory(prefix) as directory:
        guard = [
            sys.executable,
            "-ISB",
            str(Path(__file__).resolve()),
            str(root),
            str(directory),
            str(port),
            str(len(files)),
            *map(str, files),
        ]
        yield [*guard, binary], [*guard, *server]


if __name__ == "__main__":
    private, directory, port, n, *args = sys.argv[1:]
    paths, command = args[: int(n)], args[int(n) :]
    policy = c.CDLL("libseccomp.so.2")
    _restrict_files(Path(private), Path(directory), int(port), list(map(Path, paths)))
    _restrict_sockets(policy)
    os.execv(command[0], command)
