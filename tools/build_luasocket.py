#!/usr/bin/env python3
"""Build LuaSocket 3.1.0's Windows x86 socket.core against the game's Lua DLL."""

from __future__ import annotations

import argparse
import hashlib
import os
import platform
import re
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

SOURCES = (
    (
        "luasocket.tar.gz",
        "https://github.com/lunarmodules/luasocket/archive/refs/tags/v3.1.0.tar.gz",
        "bf033aeb9e62bcaa8d007df68c119c966418e8c9ef7e4f2d7e96bddeca9cca6e",
    ),
    (
        "lua.tar.gz",
        "https://www.lua.org/ftp/lua-5.3.3.tar.gz",
        "5113c06884f7de453ce57702abaac1d618307f33f6789fa870e87a59d772aca2",
    ),
    (
        "llvm-mingw.tar.xz",
        "https://github.com/mstorsjo/llvm-mingw/releases/download/20261215/"
        "llvm-mingw-20261215-ucrt-ubuntu-22.04-aarch64.tar.xz",
        "8285046ceb5fb848bcdb8db2bdaef075725453b128ab339f8d4498140dd62eb5",
    ),
)


def checked_run(command: list[str], *, cwd: Path | None = None, timeout: float) -> str:
    """Run a build command with a bounded wait and return its text output."""
    result = subprocess.run(
        command, cwd=cwd, check=True, text=True, capture_output=True, timeout=timeout
    )
    return result.stdout + result.stderr


def fetch(name: str, url: str, expected: str, *, work: Path, timeout: float) -> Path:
    path = work / name
    if path.exists():
        with path.open("rb") as cached:
            digest = hashlib.file_digest(cached, "sha256").hexdigest()
        if digest == expected:
            return path
        raise RuntimeError(f"existing download has wrong SHA-256: {path}")
    request = urllib.request.Request(url, headers={"User-Agent": "isaacvision-build"})
    fd, temporary_name = tempfile.mkstemp(prefix=f".{name}.", dir=work)
    temporary = Path(temporary_name)
    try:
        with (
            os.fdopen(fd, "wb") as out,
            urllib.request.urlopen(request, timeout=timeout) as response,
        ):
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
        with temporary.open("rb") as downloaded:
            digest = hashlib.file_digest(downloaded, "sha256").hexdigest()
        if digest != expected:
            raise RuntimeError(f"SHA-256 mismatch for {name}: {digest}")
        os.link(temporary, path)
        return path
    finally:
        temporary.unlink(missing_ok=True)


def extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:*") as tar:
        root = destination.resolve()
        for member in tar.getmembers():
            target = (destination / member.name).resolve()
            if root not in target.parents and target != root:
                raise RuntimeError(f"unsafe archive path: {member.name}")
            if member.issym():
                link_target = (target.parent / member.linkname).resolve()
                if root not in link_target.parents and link_target != root:
                    raise RuntimeError(f"unsafe archive link: {member.name}")
            elif member.islnk() or member.isdev():
                raise RuntimeError(f"unsupported archive entry: {member.name}")
        tar.extractall(destination)


def publish(source: Path, destination: Path) -> None:
    """Publish by a same-filesystem hard link, refusing any existing destination."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=".luasocket-", dir=destination.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as stream, source.open("rb") as content:
            shutil_copy(content, stream)
        os.link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def shutil_copy(source, destination) -> None:
    """Copy a binary stream without relying on an additional package."""
    while chunk := source.read(1024 * 1024):
        destination.write(chunk)


def _load_project_config(path: Path | None):
    """Load the project config without requiring installation or optional dependencies."""
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from isaacvision.config import load_config

    return load_config(path)


def _toolchain_paths(toolchain: Path) -> tuple[Path, Path, Path]:
    compiler = toolchain / "i686-w64-mingw32-clang"
    readobj = toolchain / "llvm-readobj"
    dlltool = toolchain / "i686-w64-mingw32-dlltool"
    tools = (compiler, readobj, dlltool)
    missing = [path.name for path in tools if not path.is_file()]
    not_executable = [
        path.name for path in tools if path.is_file() and not os.access(path, os.X_OK)
    ]
    if missing or not_executable:
        detail = []
        if missing:
            detail.append(f"missing: {', '.join(missing)}")
        if not_executable:
            detail.append(f"not executable: {', '.join(not_executable)}")
        raise RuntimeError(f"invalid llvm-mingw bin directory {toolchain} ({'; '.join(detail)})")
    return compiler, readobj, dlltool


def main(argv: list[str] | None = None) -> int:
    if sys.version_info < (3, 11):
        raise RuntimeError("Python 3.11 or later is required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="path to the project configuration")
    args = parser.parse_args(argv)
    cfg = _load_project_config(args.config)
    output = cfg.paths.luasocket
    lua_dll = cfg.paths.game_dir / "Lua5.3.3r.dll"
    work = cfg.paths.build_dir
    timeout = float(cfg.timeouts.build)
    install = cfg.paths.game_dir.resolve()
    if work.resolve().is_relative_to(install) or output.resolve().is_relative_to(install):
        raise ValueError("build directory and DLL output must be outside the game installation")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"refusing to overwrite {output}")
    license_path = output.parent / "LICENSE.luasocket"
    if license_path.exists() or license_path.is_symlink():
        raise FileExistsError(f"refusing to overwrite {license_path}")
    if not lua_dll.is_file():
        raise FileNotFoundError(f"required game Lua runtime missing: {lua_dll}")

    configured_toolchain = cfg.paths.toolchain_bin
    if configured_toolchain is not None:
        _toolchain_paths(configured_toolchain)
    else:
        machine = platform.machine().lower()
        if machine not in {"aarch64", "arm64"}:
            raise RuntimeError(
                "the pinned llvm-mingw toolchain is aarch64-only; set "
                "paths.toolchain_bin to an existing llvm-mingw bin directory "
                "for this machine"
            )

    work.mkdir(parents=True, exist_ok=True)
    sources = SOURCES if configured_toolchain is None else SOURCES[:-1]
    archives = {
        name: fetch(name, url, digest, work=work, timeout=timeout) for name, url, digest in sources
    }
    # Share only verified archives. Extracted sources and import libraries belong
    # to one build, since separate game installations can have different exports.
    with tempfile.TemporaryDirectory(prefix="build-", dir=work) as scratch:
        _compile(
            Path(scratch), archives, configured_toolchain, lua_dll, output, license_path, timeout
        )
    print(f"Built {output}")
    return 0


def _compile(work, archives, toolchain, lua_dll, output, license_path, timeout):
    source_root, lua_root = work / "src", work / "lua"
    extract(archives["luasocket.tar.gz"], source_root)
    extract(archives["lua.tar.gz"], lua_root)
    if toolchain is None:
        tool_root = work / "toolchain"
        extract(archives["llvm-mingw.tar.xz"], tool_root)
        toolchain = next(tool_root.glob("llvm-mingw-*/bin"), None)
        if toolchain is None:
            raise RuntimeError("pinned llvm-mingw archive lacks its bin directory")
    compiler, readobj, dlltool = _toolchain_paths(toolchain)
    socket_src = source_root / "luasocket-3.1.0/src"
    lua_include = lua_root / "lua-5.3.3/src"

    exports = checked_run([str(readobj), "--coff-exports", str(lua_dll)], timeout=timeout)
    names = re.findall(r"^\s+Name: ([^\s]+)\s*$", exports, re.MULTILINE)
    if not names or "luaL_checklstring" not in names or "lua_pcallk" not in names:
        raise RuntimeError("game Lua DLL exports do not match Lua 5.3")
    definition = work / "game-lua.def"
    definition.write_text(
        "LIBRARY Lua5.3.3r.dll\nEXPORTS\n" + "".join(f"  {name}\n" for name in names),
        encoding="ascii",
    )
    import_library = work / "game-lua.a"
    checked_run([str(dlltool), "-d", str(definition), "-l", str(import_library)], timeout=timeout)

    objects = [
        "luasocket.c",
        "timeout.c",
        "buffer.c",
        "io.c",
        "auxiliar.c",
        "compat.c",
        "options.c",
        "inet.c",
        "wsocket.c",
        "except.c",
        "select.c",
        "tcp.c",
        "udp.c",
    ]
    with tempfile.TemporaryDirectory(prefix="iv-luasocket-", dir=work) as temp:
        staging = Path(temp)
        for source in objects:
            checked_run(
                [
                    str(compiler),
                    "-std=c99",
                    "-O2",
                    "-DLUASOCKET_NODEBUG",
                    f"-I{lua_include}",
                    "-c",
                    str(socket_src / source),
                    "-o",
                    str(staging / (Path(source).stem + ".o")),
                ],
                timeout=timeout,
            )
        candidate = staging / "core.dll"
        checked_run(
            [
                str(compiler),
                "-shared",
                "-o",
                str(candidate),
                *(str(staging / (Path(source).stem + ".o")) for source in objects),
                f"-L{work}",
                "-l:game-lua.a",
                "-lws2_32",
            ],
            timeout=timeout,
        )
        report = checked_run(
            [str(readobj), "--file-headers", "--coff-imports", "--coff-exports", str(candidate)],
            timeout=timeout,
        )
        if "Format: COFF-i386" not in report or "luaopen_socket_core" not in report:
            raise RuntimeError("built module is not an x86 DLL exporting luaopen_socket_core")
        if "Name: Lua5.3.3r.dll" not in report or "Name: WS2_32.dll" not in report:
            raise RuntimeError("module is not bound to the supplied Lua DLL and Winsock")
        license_path.parent.mkdir(parents=True, exist_ok=True)
        license_candidate = staging / "LICENSE.luasocket"
        license_candidate.write_bytes((source_root / "luasocket-3.1.0/LICENSE").read_bytes())
        publish(license_candidate, license_path)
        try:
            publish(candidate, output)
        except BaseException:
            license_path.unlink(missing_ok=True)
            raise


if __name__ == "__main__":
    raise SystemExit(main())
