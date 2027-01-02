#!/usr/bin/env python3
"""Build LuaSocket 3.1.0's Windows x86 socket.core against the game's Lua DLL."""

from __future__ import annotations

import argparse
import hashlib
import os
import platform
import re
import stat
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
)
# Asset digests from the upstream llvm-mingw 20261215 GitHub release.
LLVM_MINGW_RELEASE = "https://github.com/mstorsjo/llvm-mingw/releases/download/20261215/"
LINUX_TOOLCHAINS = {
    "aarch64": (
        # Keep the original cache key for existing ARM64 installations.
        "llvm-mingw.tar.xz",
        LLVM_MINGW_RELEASE + "llvm-mingw-20261215-ucrt-ubuntu-22.04-aarch64.tar.xz",
        "8285046ceb5fb848bcdb8db2bdaef075725453b128ab339f8d4498140dd62eb5",
    ),
    "x86_64": (
        "llvm-mingw-20261215-ucrt-ubuntu-22.04-x86_64.tar.xz",
        LLVM_MINGW_RELEASE + "llvm-mingw-20261215-ucrt-ubuntu-22.04-x86_64.tar.xz",
        "7f4e94c4c3a22644d55d161c15c3c0cb4aae2373a83af87e460bb8c0af7058be",
    ),
}
MAX_ARCHIVE_BYTES = 128 * 1024 * 1024
PE_EXPORT = re.compile(r"^Export \{[^}]*\n  Name: ([A-Za-z_][A-Za-z0-9_]*)\n", re.MULTILINE)


def checked_run(command: list[str], *, cwd: Path | None = None, timeout: float) -> str:
    """Run a build command with a bounded wait and return its text output."""
    try:
        result = subprocess.run(
            command, cwd=cwd, check=True, text=True, capture_output=True, timeout=timeout
        )
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip()
        raise RuntimeError(f"{command!r} exited with status {exc.returncode}: {detail}") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"{command!r} timed out after {timeout:g} seconds") from exc
    except OSError as exc:
        raise RuntimeError(f"could not run {command[0]}: {exc}") from exc
    return result.stdout + result.stderr


def _verify_archive(path: Path, expected: str) -> Path:
    # Refuse symlinks and special files rather than reading through the shared cache.
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        meta = os.fstat(stream.fileno())
        if not stat.S_ISREG(meta.st_mode) or not 0 < meta.st_size <= MAX_ARCHIVE_BYTES:
            raise RuntimeError(f"invalid archive size or file type: {path}")
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise RuntimeError(f"SHA-256 mismatch for {path}: expected {expected}, got {digest}")
    return path


def fetch(name: str, url: str, expected: str, *, work: Path, timeout: float) -> Path:
    path = work / name
    try:
        return _verify_archive(path, expected)
    except FileNotFoundError:
        pass

    request = urllib.request.Request(url, headers={"User-Agent": "isaacvision-build"})
    fd, temporary_name = tempfile.mkstemp(prefix=f".{name}.", dir=work)
    temporary = Path(temporary_name)
    try:
        try:
            with (
                os.fdopen(fd, "wb") as out,
                urllib.request.urlopen(request, timeout=timeout) as response,
            ):
                while chunk := response.read(1024 * 1024):
                    if out.tell() + len(chunk) > MAX_ARCHIVE_BYTES:
                        raise RuntimeError(f"{name} exceeds the download size limit")
                    out.write(chunk)
        except OSError as exc:
            raise RuntimeError(f"could not download {name} from {url}: {exc}") from exc
        _verify_archive(temporary, expected)
        try:
            os.link(temporary, path)
        except FileExistsError:
            return _verify_archive(path, expected)
        return path
    finally:
        temporary.unlink(missing_ok=True)


def extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:*") as tar:
        tar.extractall(destination, filter="data")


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
    from isaacvision.gym.config import load_config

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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="path to the project configuration")
    args = parser.parse_args(argv)
    if sys.version_info < (3, 11) or not hasattr(tarfile, "data_filter"):
        raise RuntimeError(
            "an up-to-date Python 3.11 or later with tarfile data filters is required"
        )
    cfg = _load_project_config(args.config)
    from isaacvision.config.paths import resolve_nonprivate_path

    output = resolve_nonprivate_path(cfg.paths.luasocket)
    lua_dll = cfg.paths.game_dir / "Lua5.3.3r.dll"
    work = resolve_nonprivate_path(cfg.paths.build_dir)
    timeout = float(cfg.timeouts.build)
    for original, label in (
        (cfg.paths.game_dir.resolve(), "game installation"),
        (cfg.admission.baseline_file.parent.resolve(), "baseline save directory"),
    ):
        if work.is_relative_to(original) or output.is_relative_to(original):
            raise ValueError(f"build directory and DLL output must be outside the {label}")
    if output.exists() or cfg.paths.luasocket.is_symlink():
        raise FileExistsError(f"refusing to overwrite {output}")
    license_path = output.parent / "LICENSE.luasocket"
    if output == license_path or work.is_relative_to(output) or work.is_relative_to(license_path):
        raise ValueError("build directory, DLL output and license must not conflict")
    if license_path.exists() or license_path.is_symlink():
        raise FileExistsError(f"refusing to overwrite {license_path}")
    if not lua_dll.is_file():
        raise FileNotFoundError(f"required game Lua runtime missing: {lua_dll}")

    configured_toolchain = cfg.paths.toolchain_bin
    toolchain_source = None
    if configured_toolchain is not None:
        _toolchain_paths(configured_toolchain)
    else:
        machine = platform.machine().lower()
        machine = {"arm64": "aarch64", "amd64": "x86_64"}.get(machine, machine)
        if sys.platform == "linux":
            toolchain_source = LINUX_TOOLCHAINS.get(machine)
        if toolchain_source is None:
            raise RuntimeError(
                f"no pinned llvm-mingw toolchain for {sys.platform}/{machine}; "
                "set paths.toolchain_bin to an existing llvm-mingw bin directory for this machine"
            )

    sources = SOURCES + (toolchain_source,) if toolchain_source else SOURCES
    if any(output.is_relative_to(work / name) for name, _, _ in sources):
        raise ValueError("DLL output must not coincide with a cached archive")
    work.mkdir(parents=True, exist_ok=True)
    archives = {
        name: fetch(name, url, digest, work=work, timeout=timeout) for name, url, digest in SOURCES
    }
    if toolchain_source is not None:
        archives["llvm-mingw.tar.xz"] = fetch(*toolchain_source, work=work, timeout=timeout)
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

    exports = checked_run(
        [str(readobj), "--file-headers", "--coff-exports", str(lua_dll)],
        cwd=work,
        timeout=timeout,
    )
    names = PE_EXPORT.findall(exports)
    if (
        "Format: COFF-i386" not in exports
        or "IMAGE_FILE_DLL" not in exports
        or not {"luaL_checklstring", "lua_pcallk"}.issubset(names)
    ):
        raise RuntimeError(f"expected an x86 DLL with Lua 5.3 exports: {lua_dll}")
    definition = work / "game-lua.def"
    definition.write_text(
        "LIBRARY Lua5.3.3r.dll\nEXPORTS\n" + "".join(f"  {name}\n" for name in names),
        encoding="ascii",
    )
    import_library = work / "game-lua.a"
    checked_run(
        [str(dlltool), "-d", str(definition), "-l", str(import_library)],
        cwd=work,
        timeout=timeout,
    )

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
                cwd=work,
                timeout=timeout,
            )
        candidate = staging / "core.dll"
        checked_run(
            [
                str(compiler),
                "-shared",
                # Keep the generated LuaSocket DLL reproducible across builds.
                "-Wl,--no-insert-timestamp",
                "-o",
                str(candidate),
                *(str(staging / (Path(source).stem + ".o")) for source in objects),
                f"-L{work}",
                "-l:game-lua.a",
                "-lws2_32",
            ],
            cwd=work,
            timeout=timeout,
        )
        report = checked_run(
            [str(readobj), "--file-headers", "--coff-imports", "--coff-exports", str(candidate)],
            cwd=work,
            timeout=timeout,
        )
        if (
            "Format: COFF-i386" not in report
            or "IMAGE_FILE_DLL" not in report
            or "luaopen_socket_core" not in PE_EXPORT.findall(report)
        ):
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
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, tarfile.TarError) as error:
        sys.exit(f"LuaSocket build failed: {error}")
