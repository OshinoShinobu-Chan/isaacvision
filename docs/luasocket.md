# LuaSocket `socket.core` dependency

`runs/m0-deps/socket/core.dll` is LuaSocket 3.1.0's TCP-capable `socket.core`
module built as a 32-bit Windows DLL. It imports the Lua C API from the supplied
`runs/game/Lua5.3.3r.dll`; it does not bundle or link a second Lua runtime.
The build includes TCP/UDP core support, with Winsock as the network provider.
The loader entry point is `luaopen_socket_core` (used by
`require("socket.core")`).

The generated file is ignored with the rest of `runs/`; it is not a game file
and is not installed into or copied over the game directory. The LuaSocket
license is retained at `runs/m0-deps/LICENSE.luasocket`.

## Rebuild (Ubuntu 22.04, Python 3.11+)

From the repository root, with `uv` available for the temporary cross compiler:

```sh
python3 tools/build_luasocket.py
```

The build script uses the pinned llvm-mingw release (no system package install,
`uv` environment, or project lockfile changes). Its downloads and extracted build
inputs are cached only in `/tmp/opencode/iv-m0/socket-build/`. Build and
download subprocesses have a 120-second timeout. It refuses to overwrite the
DLL or license if either already exists. To rebuild, first move or remove only
the specific generated output(s) after confirming they are disposable.

## Pinned inputs

| Input | Source | SHA-256 |
|---|---|---|
| LuaSocket 3.1.0 source | <https://github.com/lunarmodules/luasocket/archive/refs/tags/v3.1.0.tar.gz> | `bf033aeb9e62bcaa8d007df68c119c966418e8c9ef7e4f2d7e96bddeca9cca6e` |
| Lua 5.3.3 headers | <https://www.lua.org/ftp/lua-5.3.3.tar.gz> | `5113c06884f7de453ce57702abaac1d618307f33f6789fa870e87a59d772aca2` |
| llvm-mingw 20261215, Ubuntu 22.04 aarch64/UCRT | <https://github.com/mstorsjo/llvm-mingw/releases/download/20261215/llvm-mingw-20261215-ucrt-ubuntu-22.04-aarch64.tar.xz> | `8285046ceb5fb848bcdb8db2bdaef075725453b128ab339f8d4498140dd62eb5` |

Lua header files are used only for compilation. The import library is generated
from the exports of the user's game Lua DLL, ensuring the resulting module
binds to that DLL's exact filename and API exports.

## Verification performed

`llvm-readobj --file-headers --coff-imports --coff-exports` reported:

- `COFF-i386` / `IMAGE_FILE_MACHINE_I386`, DLL image.
- Export `luaopen_socket_core`.
- Imports from `Lua5.3.3r.dll` and `WS2_32.dll`; the remaining imports are
  Windows `KERNEL32.dll` and UCRT API-set DLLs.
- No Lua runtime was statically linked into the module.

Artifact SHA-256: `1e41b08934d63e5b0e893675f912c30d578d844328ac301c65d370d18e23c2b9`.

To inspect it again, use the `llvm-readobj` binary unpacked in the temporary
build directory:

```sh
/tmp/opencode/iv-m0/socket-build/toolchain/llvm-mingw-20261215-ucrt-ubuntu-22.04-aarch64/bin/llvm-readobj \
  --file-headers --coff-imports --coff-exports runs/m0-deps/socket/core.dll
```
