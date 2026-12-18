# 数据集生成环境迁移与搭建指南

本文档用于把 `isaacvision` 的数据集生成环境迁移到另一台 Linux x86_64 机器。
代码、schema 与文档通过 git 克隆获得；`runs/` 下的游戏运行环境与全解锁模板不进入 git，需要通过离线运行环境包复制。

## 1. 需要准备的文件

在源机器上准备：

1. Git 仓库：`git@github.com:OshinoShinobu-Chan/isaacvision.git`
2. 不可提交的运行环境包（源机器路径：`scratch/isaacvision_dataset_runtime.tar.xz`）：
   - `runs/env/wine/`：便携 Wine 11.23（amd64-wow64）
   - `runs/env/xvfb/`：便携 Xvfb 1.20
   - `runs/env/xdotool`、`runs/env/lib/libxdo.so.3`：键盘输入工具
   - `runs/env/prefix_template/`：Wine 前缀模板（已配置 480p、Found HUD、`EnableMods=1`、`EnableDebugConsole=1`、`SteamCloud=0`、`PauseOnFocusLost=0`）
   - `runs/game/`：可运行的《以撒的结合：忏悔》v1.7.9b 游戏目录（已用 Steamless 去除 SteamStub，并用 Goldberg 替换 `steam_api.dll`，`steam_settings/` 已配置 AppID 250900 与全 DLC）
   - `runs/templates/full_unlock/`：全解锁存档模板（`rep_persistentgamedata{1,2,3}.dat` 与 `manifest.json`）
3. 离线包校验文件：`scratch/isaacvision_dataset_runtime.tar.xz.sha256`
   - 本次生成的压缩包大小约 1.3 GB，sha256：
     `9786cbbd78b39c59cbc4e8eb6e16fa2c5739be3e663b23ef574b75a7a7cdfb03`
   - 压缩包内同时包含 `scratch/dataset_design_draft.md`、`scratch/dataset_implementation_plan.md`、`scratch/extract_game_prompt.md`，解压到仓库根目录后即可恢复这些设计草稿与计划。

说明：`runs/decompiled/`、`runs/env/ghidra/`、`runs/env/jdk21/`、`runs/env/original_bins/`、`runs/screenshots/`、`runs/isaac_transfer/` 不属于数据集生成运行所需，未放入迁移包。
`scratch/vendor/` 下的第三方参考仓库片段不随包复制；`scratch/` 本身仍被 git 忽略，不进入版本管理。

## 2. 目标机器要求

- **系统架构**：Linux x86_64（当前便携环境在 Ubuntu 20.04 上验证；其它发行版需确认 glibc/基础动态库兼容）。
- **不需要 GPU**：游戏使用 Mesa llvmpipe 软件渲染，480p 输出为 `854×480` PNG；不需要 X 显示器或桌面环境（每个实例自动启动独立 Xvfb）。
- **磁盘空间**：解压后的运行环境约 2.7 GB；全量数据集主数据（PNG + 标签等）预计数十 GB，建议至少预留 100 GB 以上空间。
- **内存/CPU**：单实例约 0.7~0.75 GB 内存、约 2.5~3 个逻辑核；并行实例数按机器 CPU/内存调整，建议留出系统和其他任务余量。
- **基础命令**：`git`、`tar`、`xz`、`sha256sum`；`uv`（Python 3.11 由 uv 管理，首次安装可能需要网络）；`ImageMagick`（提供 `import` 命令用于截图）。
- **系统库（Ubuntu/Debian 示例）**：

```bash
sudo apt-get update
sudo apt-get install -y \
  git tar xz-utils curl ca-certificates \
  imagemagick \
  libgl1 libx11-6 libxext6 libxinerama1 libxtst6 libxkbcommon0 \
  libpixman-1-0 libxfont2 libxau6 libxdmcp6 libbsd0 \
  libselinux1 libgcrypt20 libunwind8 libsystemd0 \
  libfreetype6 libfontenc1 liblzma5
```

## 3. 迁移步骤

### 3.1 复制离线运行环境包到目标机器

在源机器上（或通过 scp/rsync）：

```bash
scp scratch/isaacvision_dataset_runtime.tar.xz \
    scratch/isaacvision_dataset_runtime.tar.xz.sha256 \
    <user>@<target-host>:/path/to/
```

目标机器校验压缩包：

```bash
cd /path/to
sha256sum -c isaacvision_dataset_runtime.tar.xz.sha256
```

### 3.2 克隆仓库并安装 uv 环境

```bash
git clone git@github.com:OshinoShinobu-Chan/isaacvision.git
cd isaacvision

# 若目标机器尚未安装 uv：
curl -LsSf https://astral.sh/uv/install.sh | sh
# 确保 ~/.local/bin 在 PATH 中，然后：
uv sync
uv run python --version
```

预期 `uv run python --version` 为 Python 3.11.x；`uv.lock` 会安装项目依赖。

### 3.3 在仓库根目录解压运行环境

```bash
cd /path/to/isaacvision
tar -xJf /path/to/isaacvision_dataset_runtime.tar.xz
```

解压后应新增/存在：

```text
runs/
  env/
    wine/  xvfb/  xdotool  lib/  prefix_template/
  game/
  templates/
    full_unlock/
      rep_persistentgamedata1.dat
      rep_persistentgamedata2.dat
      rep_persistentgamedata3.dat
      manifest.json
```

确认可执行权限并校验模板：

```bash
ls -l runs/env/wine/bin/wine runs/env/xvfb/Xvfb runs/env/xdotool
uv run python scripts/isaac_save.py verify-template --dir runs/templates/full_unlock
```

预期三个槽位均输出 `achievements=637/637 items=717/717 checksum=True`。

### 3.4 检查基础工具

```bash
import -version | head -1       # ImageMagick import，截图脚本依赖
runs/env/xvfb/Xvfb -help >/dev/null 2>&1 || true
```

若 `import` 不存在，安装 ImageMagick；若 Xvfb/Wine/xdotool 报动态库缺失，按报错使用 `ldd <binary>` 查找并安装对应系统库。

### 3.5 游戏启动冒烟测试

```bash
# 启动一个实例（自动复制独立 Wine 前缀、全解锁存档模板，开启控制台/mod）
uv run python scripts/isaac_instance.py start smoke

# 等约 15~20 秒片头结束/按空格跳过，再截图
uv run python scripts/isaac_instance.py key smoke space
uv run python scripts/isaac_instance.py shot smoke runs/screenshots/smoke.png
# 或用图片查看工具确认 854×480 截图产生

# 查看/停止
uv run python scripts/isaac_instance.py list
uv run python scripts/isaac_instance.py stop smoke
```

如需进入游戏内验证，可参考 `docs/runtime_env.md` 的按键导航步骤；启动时实例会把全解锁模板复制到独立前缀的 `Documents/My Games/Binding of Isaac Repentance/`，并自动把 `options.ini` 中 `EnableMods=1`、`EnableDebugConsole=1`、`SteamCloud=0` 写好。

数据采集使用的只读 observer mod 与白名单 controller mod 见 `docs/observer_export.md`、`docs/controller_bridge.md`；两者安装到 `runs/game/mods/` 后，新实例会自动通过硬链接克隆加载。

## 4. 多实例与并行采集注意事项

- 每个实例独占一个 Xvfb display 和独立 Wine 前缀/存档副本，并通过硬链接共享只读的 Wine 系统文件与游戏资源；不要手动让多个实例共用同一个前缀或存档目录。
- 可显式指定 display 避免冲突：
  ```bash
  uv run python scripts/isaac_instance.py start worker1 --display 100
  uv run python scripts/isaac_instance.py start worker2 --display 101
  ```
- 根据目标机器 CPU/内存设置并行 worker 数量；采集脚本、observer/controller mod 的路径与运行产物均在仓库 `runs/` 下，迁移后保持整个仓库目录结构一致即可。
- 所有截图输出统一保存为 480p（854×480）PNG；`runs/` 默认已被 git 忽略，不要把游戏文件、存档、运行产物提交进 git。

## 5. 常见问题排查

| 现象 | 排查方向 |
|---|---|
| `scripts/isaac_instance.py start` 报缺少全解锁模板 | 确认已解压 `runs/templates/full_unlock/`，运行 `uv run python scripts/isaac_save.py verify-template --dir runs/templates/full_unlock` |
| 游戏窗口找不到/启动即退出 | 查看实例目录下 `wine.log`、`xvfb.log`；确认 `runs/game/isaac-ng.exe` 与 `runs/env/wine/bin/wine` 有执行权限；确认无残留旧 display 占用 |
| Xvfb/xdotool 报缺库 | 用 `ldd runs/env/xvfb/Xvfb`、`LD_LIBRARY_PATH=$PWD/runs/env/lib ldd runs/env/xdotool` 查缺失库并安装系统包 |
| 截图命令失败 | 确认系统已安装 ImageMagick 且 `import` 在 PATH 中；确认实例仍在运行 |
| 存档未生效/进度被禁用 | 确认使用模板目录中的存档文件；确认实例 `options.ini` 的 `SteamCloud=0`、`EnableDebugConsole=1`、`EnableMods=1`，不要手动覆盖实例独立存档目录 |
| 游戏运行慢 | 本环境为 llvmpipe 软件渲染，属 CPU 密集型；减少并行实例数或关闭其它占 CPU 任务，不建议尝试 GPU 直通除非自行改造环境 |

## 6. 目录与版本说明

- 游戏版本：The Binding of Isaac: Repentance `v1.7.9b`（AppID 250900）。
- 模型输出 schema：`schema_version = 0.9`（见 `docs/model_output.md`、`schema/model_output.schema.json`）。
- 本指南对应的 Git 仓库内容以当前分支最新提交为准；运行环境包与全解锁模板的校验信息见 `runs/templates/full_unlock/manifest.json`。
- 迁移完成后，后续实现/采集步骤按仓库内设计计划继续进行。
