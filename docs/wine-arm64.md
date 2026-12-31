# ARM64 上的 Box64 + Wine 11.0

以下步骤复现已实测的 Ubuntu 22.04 ARM64 (`aarch64`) 运行时；只配置
Box64 与 Wine，不涉及游戏。

## 版本与来源

- Box64：官方仓库 <https://github.com/ptitSeb/box64>，tag `v0.4.2`，
  commit `7eeb5016493dab4e143d53da50dd47bfb44a9509`。
- Wine：Kron4ek Wine-Builds 的 Wine 11.0 amd64 新 WoW64 构建：
  <https://github.com/Kron4ek/Wine-Builds/releases/download/11.0/wine-11.0-amd64-wow64.tar.xz>
  SHA-256：`39574efa1132c3ca0d5c77dd2eddbe4a49cca0d6cc2c290ff4924493a1c40314`。
- x86-64 `libgcc_s.so.1`：
  <https://archive.ubuntu.com/ubuntu/pool/main/g/gcc-12/libgcc-s1_12.3.0-1ubuntu1~22.04.5_amd64.deb>
  SHA-256：`16e4a9793366f7167d7ffcb48045a65e976b4107a6393900d5a9bcdee97509b6`。

WineHQ `.deb` 不是本运行时使用的 Wine 来源。

## ARM64 依赖

在 Ubuntu 22.04 ARM64 上安装运行和构建所需包。Box64 构建需要系统中已有
Git、CMake、GCC 和 make；不需要安装 WineHQ 包。

```sh
sudo apt-get --no-upgrade --no-install-recommends install \
  xvfb xauth libgl1-mesa-dri xdotool x11-utils libgl1 mesa-utils \
  libfreetype6 libxrender1 libxrandr2 libxi6 libxcursor1 \
  libxinerama1 libasound2 xfonts-base
```

## 下载、解包与构建

在可写的运行时目录操作。以下以 `/tmp/opencode/iv-m0/runtime` 为例：

```sh
cd /tmp/opencode/iv-m0/runtime

git clone https://github.com/ptitSeb/box64.git box64-src
git -C box64-src checkout --detach 7eeb5016493dab4e143d53da50dd47bfb44a9509

curl -fL \
  https://github.com/Kron4ek/Wine-Builds/releases/download/11.0/wine-11.0-amd64-wow64.tar.xz \
  -o wine-wow64.tar.xz
echo '39574efa1132c3ca0d5c77dd2eddbe4a49cca0d6cc2c290ff4924493a1c40314  wine-wow64.tar.xz' \
  | sha256sum -c -
python3 -m tarfile -e wine-wow64.tar.xz .
ln -s wine-11.0-amd64-wow64 wine-dist

curl -fL \
  https://archive.ubuntu.com/ubuntu/pool/main/g/gcc-12/libgcc-s1_12.3.0-1ubuntu1~22.04.5_amd64.deb \
  -o x86-libgcc.deb
echo '16e4a9793366f7167d7ffcb48045a65e976b4107a6393900d5a9bcdee97509b6  x86-libgcc.deb' \
  | sha256sum -c -
dpkg-deb -x x86-libgcc.deb x86-libs

cmake -S box64-src -B box64-build \
  -DARM_DYNAREC=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DBOX32=ON
cmake --build box64-build -j 16
```

GCC 构建可能耗时较久。本机曾用 Bisheng `-O0` 单独编译
`src/tools/gtkclass.c` 对象以缩短等待，其余仍由 GCC 编译；这是可选提速，
完整复现可直接等待上述 GCC 构建。未启用 binfmt，也不需要安装 Box64 到系统。

## 安装并使用 wrapper

把仓库内 `tools/wine-arm64` 复制到上面运行时目录并赋予执行权限：

```sh
cp /path/to/isaacvision/tools/wine-arm64 /tmp/opencode/iv-m0/runtime/wine
chmod +x /tmp/opencode/iv-m0/runtime/wine
```

在该目录运行 Wine 命令：

```sh
cd /tmp/opencode/iv-m0/runtime
./wine wineboot -u
./wine --wineserver -w
```

首次使用会在 `runtime/prefix` 初始化独立 Wine prefix。wrapper 支持通过
`IV_WINE_HOME`、`IV_BOX64` 覆盖默认 Wine 目录和 Box64 可执行文件路径，
并尊重已设置的 `WINEPREFIX`。

## 32 位 PE 自检

确认 32 位 PE 文件头并执行 Wine 自带的 32 位 `cmd.exe`：

```sh
cd /tmp/opencode/iv-m0/runtime
export WINEPREFIX="${WINEPREFIX:-$PWD/prefix}"
python3 - "$WINEPREFIX/drive_c/windows/syswow64/notepad.exe" <<'PY'
import struct
import sys
from pathlib import Path

image = Path(sys.argv[1]).read_bytes()
offset = struct.unpack_from("<I", image, 0x3C)[0]
assert image[offset:offset + 4] == b"PE\0\0"
assert struct.unpack_from("<H", image, offset + 4)[0] == 0x14C
assert struct.unpack_from("<H", image, offset + 24)[0] == 0x10B
print("SysWOW64 notepad.exe is PE32/i386")
PY

set +e
./wine 'C:\windows\syswow64\cmd.exe' /c 'echo PE32_OK & exit /b 7'
status=$?
set -e
test "$status" -eq 7
./wine --wineserver -w
```

预期打印 `PE32_OK` 且 shell 中的 `status` 为 `7`。图形程序需要可用的 X
显示；无桌面时可在已有 Xvfb 环境中测试。

## 许可

Box64、Kron4ek Wine 构建及 Ubuntu 包各有各自的许可和再分发条件。使用、
打包或分发前，请分别审阅各上游项目、Wine 构建及所有依赖包附带的许可文本；
本步骤不授予任何额外再分发权。
