#!/usr/bin/env python3
"""Build LuaSocket 3.1.0's Windows x86 socket.core against the game's Lua DLL."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "runs/m0-deps/socket/core.dll"
LUA_DLL = ROOT / "runs/game/Lua5.3.3r.dll"
WORK = Path("/tmp/opencode/iv-m0/socket-build")
TIMEOUT = 120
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


def checked_run(command: list[str], *, cwd: Path | None = None) -> str:
    """Run a build command with a bounded wait and return its text output."""
    result = subprocess.run(
        command, cwd=cwd, check=True, text=True, capture_output=True, timeout=TIMEOUT
    )
    return result.stdout + result.stderr


def fetch(name: str, url: str, expected: str) -> Path:
    path = WORK / name
    if path.exists():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest == expected:
            return path
        raise RuntimeError(f"existing download has wrong SHA-256: {path}")
    request = urllib.request.Request(url, headers={"User-Agent": "isaacvision-build"})
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response, path.open("xb") as out:
        h = hashlib.sha256()
        while chunk := response.read(1024 * 1024):
            h.update(chunk)
            out.write(chunk)
    if h.hexdigest() != expected:
        path.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 mismatch for {name}: {h.hexdigest()}")
    return path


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


def main() -> int:
    if sys.version_info < (3, 11):
        raise RuntimeError("Python 3.11 or later is required")
    if OUTPUT.exists():
        raise FileExistsError(f"refusing to overwrite {OUTPUT}")
    if not LUA_DLL.is_file():
        raise FileNotFoundError(f"required game Lua runtime missing: {LUA_DLL}")
    WORK.mkdir(parents=True, exist_ok=True)
    archives = {name: fetch(name, url, digest) for name, url, digest in SOURCES}
    source_root, lua_root, tool_root = (WORK / "src", WORK / "lua", WORK / "toolchain")
    extract(archives["luasocket.tar.gz"], source_root)
    extract(archives["lua.tar.gz"], lua_root)
    extract(archives["llvm-mingw.tar.xz"], tool_root)
    socket_src = source_root / "luasocket-3.1.0/src"
    lua_include = lua_root / "lua-5.3.3/src"
    toolchain = next(tool_root.glob("llvm-mingw-*/bin"))
    compiler = toolchain / "i686-w64-mingw32-clang"
    readobj = toolchain / "llvm-readobj"
    dlltool = toolchain / "i686-w64-mingw32-dlltool"
    if not all(p.is_file() for p in (compiler, readobj, dlltool)):
        raise RuntimeError("pinned llvm-mingw archive lacks required tools")

    exports = checked_run([str(readobj), "--coff-exports", str(LUA_DLL)])
    names = re.findall(r"^\s+Name: ([^\s]+)\s*$", exports, re.MULTILINE)
    if not names or "luaL_checklstring" not in names or "lua_pcallk" not in names:
        raise RuntimeError("game Lua DLL exports do not match Lua 5.3")
    definition = WORK / "game-lua.def"
    definition.write_text(
        "LIBRARY Lua5.3.3r.dll\nEXPORTS\n" + "".join(f"  {name}\n" for name in names),
        encoding="ascii",
    )
    import_library = WORK / "game-lua.a"
    checked_run([str(dlltool), "-d", str(definition), "-l", str(import_library)])

    objects = [
        "luasocket.c", "timeout.c", "buffer.c", "io.c", "auxiliar.c", "compat.c",
        "options.c", "inet.c", "wsocket.c", "except.c", "select.c", "tcp.c", "udp.c",
    ]
    with tempfile.TemporaryDirectory(prefix="iv-luasocket-", dir=WORK) as temp:
        staging = Path(temp)
        for source in objects:
            checked_run(
                [
                    str(compiler), "-std=c99", "-O2", "-DLUASOCKET_NODEBUG",
                    f"-I{lua_include}", "-c", str(socket_src / source),
                    "-o", str(staging / (Path(source).stem + ".o")),
                ]
            )
        candidate = staging / "core.dll"
        checked_run(
            [
                str(compiler), "-shared", "-o", str(candidate),
                *(str(staging / (Path(source).stem + ".o")) for source in objects),
                f"-L{WORK}", "-l:game-lua.a", "-lws2_32",
            ]
        )
        report = checked_run(
            [str(readobj), "--file-headers", "--coff-imports", "--coff-exports", str(candidate)]
        )
        if "Format: COFF-i386" not in report or "luaopen_socket_core" not in report:
            raise RuntimeError("built module is not an x86 DLL exporting luaopen_socket_core")
        if "Name: Lua5.3.3r.dll" not in report or "Name: WS2_32.dll" not in report:
            raise RuntimeError("module is not bound to the supplied Lua DLL and Winsock")
        license_path = OUTPUT.parents[1] / "LICENSE.luasocket"
        if license_path.exists():
            raise FileExistsError(f"refusing to overwrite {license_path}")
        license_path.parent.mkdir(parents=True, exist_ok=True)
        license_candidate = staging / "LICENSE.luasocket"
        license_candidate.write_bytes((source_root / "luasocket-3.1.0/LICENSE").read_bytes())
        publish(license_candidate, license_path)
        publish(candidate, OUTPUT)
    print(f"Built {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
