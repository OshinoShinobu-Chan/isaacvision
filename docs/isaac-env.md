# IsaacEnv：Gymnasium 环境指南

用 Python 在 Linux 上控制《以撒的结合：忏悔》v1.7.9b.J835。调用 `reset(seed=...)` 指定种子开局，再用 `step(action)` 发送按键组合、读取下一张游戏画面。

![IsaacEnv 架构：Python 策略通过 Gymnasium 接口发送动作，环境用 Mod 或前台键盘控制隔离实例。原生 RGB 返回策略，画面和动作回执可供诊断。每个实例从只读基准复制存档。](images/isaac-env-architecture.png)

## 1. 环境介绍

环境采用**锁步控制**：游戏等待 Python 给出动作，执行后再返回画面。一次普通 `step()` 推进一次游戏逻辑更新。

实际步速取决于策略计算、渲染和读图耗时。例如，选动作和执行 `step()` 合计平均耗时 50 毫秒，单个实例每秒就能完成约 20 步。

### 快速开始

请自备完整的 J835 游戏文件和一份全成就存档副本。首次使用按以下顺序操作：

1. [安装与配置](#2-安装与配置)：准备 Python、Wine 和系统依赖，填写本地路径。
2. [准备游戏和存档](#3-准备游戏和存档)：指定游戏目录，构建 LuaSocket，导入只读存档基准。
3. [运行第一个游戏](#4-运行第一个游戏)：完成首次动作验证，运行一个移动并射击的例子。

| 接下来想做什么 | 阅读 |
|---|---|
| 编写策略循环 | [Gymnasium 环境接口](#5-gymnasium-环境接口) · [动作空间与观测空间](#6-动作空间与观测空间) |
| 同时运行多局 | [多实例并行运行](#7-多实例并行运行) · [存档隔离与安全说明](#8-存档隔离与安全说明) |
| 检查动作、回放交互或测量速度 | [高级功能](#9-高级功能) |

### 模型训练范围

- **开局条件**：单人、普通以撒（`character=0`）、全成就解锁、困难模式。排除其他角色、普通难度、挑战和贪婪模式。
- **策略输入**：原生 RGB、[同帧公开计数](#读取同帧的公开计数)、已经就绪的公开目标及此前自身按键和按住时长。`info`、`get_state()`、场景审计记录和游戏日志仅供核验。
- **奖励和判定**：环境奖励固定为 `0.0`。任务的成败由环境外的评价器按回执和游戏反馈判定。动作验证、录制和开发复现产生的记录不能直接用作训练示范。

## 2. 安装与配置

解压源码包或克隆仓库。以下命令都从含 `pyproject.toml` 的源码根目录执行。请将示例中的 `/path/to/...` 换成自己的路径。

### 检查系统要求

| 项目 | 要求 |
|---|---|
| 系统 | Linux x86_64 或 ARM64。内核支持 Landlock ABI ≥ 4，系统提供 `libseccomp.so.2` |
| Python | 已更新安全补丁的 Python 3.11 或更高版本，以及 [uv](https://docs.astral.sh/uv/) |
| 游戏运行时 | 能运行 32 位 Windows 程序的 Wine WoW64。ARM64 还需要 Box64 和 x86_64 运行库 |
| 显示与音频 | Xvfb、X11/XDamage、Mesa/OpenGL 和音频兼容库 |
| 本地存储 | 私有目录，基准存档所在文件系统支持 `O_TMPFILE`。首次验证需容纳两份游戏副本和两个 Wine 前缀 |

**请把项目和实验文件放在个人存档、Steam 数据及云同步目录之外。** 实例只写入各自的临时副本，详见[存档隔离与安全说明](#8-存档隔离与安全说明)。

<details>
<summary>Debian / Ubuntu 依赖参考</summary>

包名以发行版为准。若在容器中运行，宿主内核需启用 Landlock，容器也需允许相应系统调用。

```sh
sudo apt-get update
sudo apt-get install -y ca-certificates curl xz-utils xvfb x11-utils \
  libx11-6 libxext6 libxdamage1 libxtst6 libxrender1 libxrandr2 \
  libxi6 libxcursor1 libxinerama1 libgl1 libgl1-mesa-dri libegl1 \
  libopenal1 libpulse0 libfreetype6 libfontconfig1 fonts-dejavu-core libseccomp2
```

</details>

### 安装 Python 依赖

```sh
cd /path/to/isaacvision
mkdir -p -m 700 runs
uv sync --locked
uv run --locked python -c 'from isaacvision.gym.env.sandbox import require_support; require_support()'
```

最后一条命令检查 Landlock 和 libseccomp。成功时没有输出。如果报错，请先补齐系统依赖或检查容器限制。

### 创建本地配置

在源码根目录新建 `isaacvision.local.toml`。`game_dir` 指向直接包含 `isaac-ng.exe` 的目录。首次导入存档前无需填写摘要。

```toml
[paths]
game_dir = "/path/to/your/j835-game"
wine = "wine"
luasocket = "runs/deps/socket/core.dll"
```

配置按以下顺序生效，后面的值覆盖前面的同名键：

1. [默认配置](../isaacvision.toml)。
2. `isaacvision.local.toml`。若指定 `--config FILE` 或 `open_game(config=...)`，改用指定文件作为覆盖层。
3. 命令行或 `open_game()` 显式传入的参数。

TOML 中的相对路径以**声明该键的文件所在目录**为起点。只写命令名（如 `wine`）时，启动器会在 `PATH` 中查找。

在 Python 中，可以用 `from isaacvision.gym.config import load_config` 读取环境设置。调用 `cfg = load_config()` 后，将 `cfg` 传给 `open_game(config=cfg)` 可复用同一份配置，运行中修改 TOML 不会改变这份快照。如需同时读取 `[pretrain]`，使用 `isaacvision.config.load_config()`。

### 安装 Wine 和 Box64

| 平台 | 配置方法 |
|---|---|
| x86_64 | 已安装兼容的 Wine 时，可以直接使用。`wine` 和 `wineserver` 应在同一 `bin/` 下，也可分别配置 `paths.wine` 和 `paths.wineserver` |
| ARM64 | 准备 x86_64 版 Wine，再编译 Box64、配置来宾库，使用项目提供的 `tools/wine-arm64` 启动器 |

<details>
<summary>x86_64 与 ARM64：获取 Wine 11 WoW64</summary>

以下示例下载 [Kron4ek 的 Wine 11.0 社区构建](https://github.com/Kron4ek/Wine-Builds/releases/tag/11.0)。请使用尚未创建的 `runs/runtime` 目录。脚本先校验归档摘要，校验成功后才解包。

```sh
(
  set -eu
  umask 077
  runtime="$PWD/runs/runtime"
  mkdir -p "$PWD/runs"
  mkdir "$runtime"
  cd "$runtime"
  curl -fL https://github.com/Kron4ek/Wine-Builds/releases/download/11.0/wine-11.0-amd64-wow64.tar.xz -o wine.tar.xz
  echo '39574efa1132c3ca0d5c77dd2eddbe4a49cca0d6cc2c290ff4924493a1c40314  wine.tar.xz' | sha256sum -c -
  tar -xJf wine.tar.xz
)
```

x86_64 用户把本地配置 `[paths]` 下的 `wine` 改成 `"runs/runtime/wine-11.0-amd64-wow64/bin/wine"`。ARM64 用户继续下面的步骤。

</details>

<details>
<summary>ARM64：编译 Box64 并准备来宾库</summary>

以下示例在 Ubuntu ARM64 上编译 [Box64](https://github.com/ptitSeb/box64/tree/v0.4.2)，并从 Ubuntu Jammy 的 amd64 `libgcc-s1` 提取 `libgcc_s.so.1`。该包只解压到来宾目录。其他依赖取决于发行版与 Wine 构建。

```sh
sudo apt-get install -y build-essential cmake ninja-build git python3
(
  set -eu
  umask 077
  cd runs/runtime
  git clone --depth 1 --branch v0.4.2 https://github.com/ptitSeb/box64.git box64-src
  test "$(git -C box64-src rev-parse HEAD)" = 7eeb5016493dab4e143d53da50dd47bfb44a9509
  cmake -S box64-src -B box64-build -G Ninja -DCMAKE_BUILD_TYPE=Release -DARM_DYNAREC=ON
  cmake --build box64-build --parallel 4
  curl -fL 'https://security.ubuntu.com/ubuntu/pool/main/g/gcc-12/libgcc-s1_12.3.0-1ubuntu1~22.04.5_amd64.deb' -o libgcc.deb
  echo '16e4a9793366f7167d7ffcb48045a65e976b4107a6393900d5a9bcdee97509b6  libgcc.deb' | sha256sum -c -
  dpkg-deb -x libgcc.deb x86-libs
  test -f x86-libs/lib/x86_64-linux-gnu/libgcc_s.so.1
)
```

把以下键合并到 `isaacvision.local.toml` 的 `[paths]`，替换已有的 `wine` 键。若使用其他运行时目录，相应修改路径：

```toml
wine = "tools/wine-arm64"
box64 = "runs/runtime/box64-build/box64"
wine_home = "runs/runtime/wine-11.0-amd64-wow64"
x86_lib_dir = "runs/runtime/x86-libs/lib/x86_64-linux-gnu"
```

- `wine_home` 应包含 `bin/wine`、`bin/wineserver` 和 `lib/`。
- `x86_lib_dir` 只存放必要的 x86_64 库。不要指向宿主系统库或个人目录。
- 环境会为子进程设置 `IV_BOX64`、`IV_WINE_HOME`、`IV_X86_LIB_DIR` 和私有 Wine 前缀。请通过 `open_game()` 启动游戏，避免在日常 Wine 前缀中直接运行 `tools/wine-arm64`。

</details>

## 3. 准备游戏和存档

### 准备游戏目录

请自行确认游戏文件可用且使用合规。将 `paths.game_dir` 指向完整的 J835 安装目录。启动器从中复制以下内容：

| 位置 | 所需内容 |
|---|---|
| 安装目录 | `isaac-ng.exe`、`Lua5.3.3r.dll`、`OpenAL32.dll`、`msvcp140.dll`、`steam_api.dll`、`vcruntime140.dll` |
| `steam_settings/` | `configs.app.ini`、`steam_appid.txt` |
| 资源目录 | `resources/`（含 `scripts/`）、`resources-dlc3/`、`resources.jp/`、`resources.kr/` |

启动器不校验游戏文件的哈希值。项目的 Lua 脚本和 LuaSocket 只安装在实例副本中。游戏启动后，环境会从原生日志[核对运行版本和开局条件](#用只读基准核验开局)。

### 构建 LuaSocket

游戏内的 Lua 脚本通过 LuaSocket 与 Python 通信。若 `paths.luasocket` 指向的 DLL 尚不存在，运行：

```sh
uv run --locked python tools/build_luasocket.py
```

首次构建需要联网下载并校验固定版本的 LuaSocket、Lua 和 llvm-mingw。成功后显示 `Built ...`，默认输出为 `runs/deps/socket/core.dll`。启动器会把它复制到游戏副本中。

### 导入全成就存档

**只读基准**是一份供所有实例复制的存档模板。请先将存档复制到个人存档、游戏安装和同步目录之外，再将这份副本交给导入工具。

| 输入 | 要求 |
|---|---|
| 通用 | 文件归当前用户所有。使用普通文件，不接受符号链接和硬链接 |
| `.dat` | J835 全成就存档，最多 4 MiB。菜单停在普通角色页，上次选择的难度可为普通或困难 |
| `.zip` | 不加密的单卷 ZIP，最多 8 MiB。包内恰有一份符合上述要求的一号槽文件，名为 `persistentgamedata1.dat` 或 `rep_persistentgamedata1.dat` |

```sh
SAVE=/path/to/your/detached-save.dat
uv run --locked python -m isaacvision.gym.admission.import_save "$SAVE"
```

1. 看到 `Baseline ready: ...` 后，确认基准路径。默认是 `runs/baselines/j835/persistentgamedata1.dat`。
2. 把命令输出的**最后两行**复制到 `isaacvision.local.toml`。格式如下，请使用命令打印的实际摘要：

   ```toml
   [admission]
   baseline_sha256 = "<64 位小写十六进制摘要>"
   ```

3. 如果文件中已有 `[admission]`，只填写 `baseline_sha256`，不要重复声明该配置段。

导入工具不会改写配置，也不会覆盖内容不同的基准。启动前必须配置匹配的摘要。更换存档的方法见[存档隔离与安全说明](#8-存档隔离与安全说明)。

## 4. 运行第一个游戏

### 首次启动前验证动作

**首次启动需要一份匹配当前配置的动作对照报告。** `compare` 同时启动两个隔离实例，分别用 Mod 和前台键盘执行相同动作。即使只打算使用一种控制方式，也需要这份报告。`compare` 和 `open_game()` 默认都[隐藏小地图](#隐藏小地图)。

> **已通过[自动回归检查](#自动回归检查)？** 可以跳过 `compare`，选用相同[小地图模式](#隐藏小地图)和分辨率的报告。例如，将下方的 `open_game()` 改为 `open_game(action_report="回归目录/actions-854x480.json")`，把 `回归目录` 换成终端 `Local regression evidence:` 后的目录。

默认文件名会随分辨率和小地图模式变化。若在 `isaacvision.local.toml` 中把 `paths.action_report` 固定到了旧报告，先移除这项覆盖，或为新模式[另选报告路径](#动作验证)。`compare` 不会覆盖已有文件。

```sh
uv run --locked python -m isaacvision.gym.diagnostics.compare
```

这一步可能需要几分钟。看到 `721 verified actions:` 和报告路径后即可继续。后续启动会复用匹配的报告。更换存档或调整配置后，请查看[何时需要重新验证](#动作验证)。

### 指定种子，移动并射击

在源码根目录保存为 `first_game.py`。`8 | 16` 将向右移动和向上射击合并成一次操作。

```python
from isaacvision.gym import open_game

with open_game() as env:
    rgb, info = env.reset(seed=12345)
    print(rgb.shape, rgb.dtype, info["seed"])
    rgb, reward, terminated, truncated, info = env.step(8 | 16)
    print(reward, terminated, truncated, info["valid"])
```

```sh
uv run --locked python first_game.py
```

默认配置下，预期输出为：

```text
(480, 854, 3) uint8 B91Y 9THH
0.0 False False True
```

- 第一行：图像形状、像素类型和游戏显示的种子。
- 第二行：奖励为零，本局未结束、未截断，动作核验通过。

游戏运行在独立的虚拟显示器中，桌面上无需出现游戏窗口。退出 `with` 时，启动器关闭游戏、Wine 和虚拟显示器，并清理临时副本。想查看实际画面，可用[交互录制与回放](#交互录制与回放)导出 PNG。

### 启动失败时先检查什么

| 提示或现象 | 处理方法 |
|---|---|
| 缺少 `baseline_sha256` 或摘要不符 | 检查本次加载的配置文件，并核对[导入命令](#导入全成就存档)打印的摘要 |
| 缺少动作报告或报告不匹配 | 检查 `paths.action_report`、分辨率和小地图模式。环境变更后用新文件名[重新验证](#动作验证) |
| 找不到 Wine 或 `wineserver` | 核对平台和[运行时路径](#安装-wine-和-box64)，ARM64 还需检查 Box64 和来宾库 |
| 复制游戏时提示缺少文件或目录 | 检查 `paths.game_dir` 是否直接指向[游戏安装目录](#准备游戏目录)，以及所需文件是否齐全 |

## 5. Gymnasium 环境接口

### 创建和关闭环境

使用 `from isaacvision.gym import IsaacEnv, open_game`，通过 `with open_game(...) as env:` 管理一次游戏会话。同一会话可以多次 `reset()`，所有调用应按顺序执行。

| `open_game()` 参数 | 用途 |
|---|---|
| `control` | 默认 `"mod"`。传入 `"keyboard"` 时向实例的前台窗口发送按键 |
| `hide_minimap` | 省略或传 `None` 时沿用配置。默认 `True` [隐藏小地图](#隐藏小地图)，传 `False` 恢复原版显示 |
| `config`、`wine` | 指定 TOML 配置或覆盖 Wine 启动命令 |
| `action_report` | 指定本地动作报告。启动前会重新核对原始回执和配置 |
| `startup_timeout`、`timeout` | 启动和单步超时，单位为秒，默认分别为 150 和 15 |
| `recorder` | 传入由调用方管理的 [Recorder](#交互录制与回放) |
| `public_hud` | 默认 `False`。设为 `True` 时可在 854×480 下读取[公开计数](#读取同帧的公开计数)，不改变 RGB 返回值 |

| 方法 | 返回值或行为 |
|---|---|
| `env.reset(seed=12345)` | 开新局，返回 `(rgb, info)`。省略种子时随机选择 |
| `env.step(action)` | 返回 `(rgb, reward, terminated, truncated, info)`。`reward` 固定为 `0.0` |
| `env.observe()` | 返回最近完整画面的副本，不推进游戏 |
| `env.observe_public()` | 启用 `public_hud` 后返回当前画面的 `PublicView`，没有有效观测时抛出 `RuntimeError` |
| `env.get_state()` | 返回最近诊断状态的副本，不推进游戏 |
| `env.close()` | 松开按键，关闭连接和窗口。仍须退出外层 `with` 释放实例资源 |
| `env.takeover()` | 停止程序控制并关闭环境 |

`seed` 接受 `1` 到 `2**32 - 1` 的整数。游戏拒绝种子时，重置会失败。相同种子可用于复现开局，战斗中的弹道和碰撞仍可能不同。

### 如何处理一步的结果

先检查 `terminated` 和 `truncated`，再看 `info.get("transition")`。**`valid=False` 不能单独用来判断本局是否结束。**

| 情况 | 识别方式 | 下一步 |
|---|---|---|
| 自然结束 | `terminated=True`，`reason` 为 `death` 或 `ending` | 调用 `reset()` 开新局，或退出会话 |
| 失焦、断线、超时或核验失败 | `truncated=True`，`reason` 给出原因 | 停止发送动作，退出 `with` 后重新创建环境 |
| 换房或换层 | `transition` 为 `room` 或 `level`，两个结束标志均为 `False` | 用到达画面继续决策。`next_segment` 标明新片段 |
| 暂停或恢复 | `transition` 为 `pause` 或 `resume` | 按[暂停与恢复](#暂停与恢复)处理 |
| 普通游戏步 | `paired=True` 且 `valid=True`，无上述事件 | 用新 RGB 选择下一步动作 |

- 终止或故障时，如果没有新画面，环境返回最近一帧并标记 `valid=False`。不要把旧帧当作新观测。
- 换房或换层时，环境返回**新的到达画面**，但这一步跨越了场景边界，标记为 `paired=False`、`valid=False`。不要把它当作普通动作样本。
- 暂停、恢复和无效动作的回执也不能作为普通游戏步的训练标签。

### 读取 `info`

| 来源 | 字段 | 含义 |
|---|---|---|
| 重置 | `seed`、`admission` | 游戏种子和本局的[开局核验结果](#用只读基准核验开局) |
| 首次重置 | `cold_start` | 实例冷启动时首次进入游戏的核验结果 |
| 重置和单步 | `instance`、`segment` | 游戏实例和当前连续片段的标识 |
| 普通步 | `proposed` → `selected` → `dispatched` → `received` | 依次记录建议、选定、派发和确认的按键掩码 |
| 普通步 | `paired`、`valid` | 动作与更新能否配对，以及输入核验是否通过 |
| 普通步 | `state["input_tick"]` | 游戏取样该动作时的逻辑更新编号 |
| 普通步 | `response_ns`、`ready_ns` | 主机收到回执、完成 RGB 读取的时刻，使用单调时钟，单位为纳秒 |

## 6. 动作空间与观测空间

### 动作编码

`env.step()` 接收 **13 位整数掩码**。`env.action_space` 声明为 `Discrete(8192)`，实际可用的 **721 个值**列在 `env.allowed` 中。

随机选动作时，请从 `env.allowed` 中选择。直接调用 `env.action_space.sample()` 可能得到非法组合。

| 类别 | 按键与十进制位值 | 组合规则 |
|---|---|---|
| 移动 | W `1`、A `2`、S `4`、D `8` | 静止、一个方向，或相邻两方向。共 9 种 |
| 射击 | 上 `16`、左 `32`、下 `64`、右 `128` | 不射击或选一个方向。共 5 种 |
| 功能 | 左 Ctrl `256`、Space `512`、Q `1024`、E `2048` | 每个键独立开关。共 16 种组合 |
| 暂停与恢复 | Esc `4096` | 只能单独发送 |

合计 `9 × 5 × 16 = 720` 种局内组合，再加独立的 Esc。用按位或运算符 `|` 合并按键：

- `0`：松开全部按键。
- `8 | 16` 得到 `24`：向右移动，同时向上射击。
- `2 | 32` 得到 `34`：向左移动，同时向左射击。
- `1 | 4` 同时按下 W 和 S，方向相反，环境会拒绝这次调用。

### 点按、长按和道具

连续发送相同掩码表示一直按住。需要再按一次时，先发至少一步不含该键的掩码。例如 `24 → 0 → 24` 会松开全部键后再按下。

| 按键 | 作用 | 使用条件 |
|---|---|---|
| 左 Ctrl | 短按切换口袋卡牌，长按丢弃 | 效果取决于持有物品和按住时长 |
| Space | 使用主动道具 | 需满足充能等条件 |
| Q | 使用口袋物品 | 需要可用物品 |
| E | 放置炸弹 | 需要库存且冷却已结束 |

`info["received"]` 确认按键状态。要判断物品是否消耗，还需检查游戏有没有查询该键，以及库存或充能是否变化。按住 Space、Q 或 E 不会让物品每步都触发。

### 暂停与恢复

两种控制方式都通过私有窗口的前台键盘发送 Esc。

1. 调用 `env.step(4096)` 进入暂停菜单。`transition` 为 `pause`，游戏逻辑不推进。
2. 暂停中可以调用 `observe()`、`get_state()`、`reset()` 或 `close()`。此时 `step()` 只接受 Esc。
3. 再次调用 `env.step(4096)` 恢复。`transition` 为 `resume`，游戏完成一次空输入更新。本局继续。

### 观测空间

| 属性 | 值 |
|---|---|
| 类型 | `gymnasium.spaces.Box`，像素为 `uint8`，范围 0–255 |
| 形状 | `(height, width, 3)`，默认 `(480, 854, 3)` |
| 内容 | 游戏窗口原生 RGB，含 HUD，默认隐藏小地图，不做缩放 |

如需调整尺寸，在 `[display]` 中修改 `width` 和 `height`。实际窗口必须与设置一致。每个尺寸都需要对应的[动作报告](#动作验证)。

### 读取同帧的公开计数

按[首次启动步骤](#首次启动前验证动作)准备好 854×480 的动作报告。在源码根目录的 Python 环境中运行：

```python
from isaacvision.gym import open_game

with open_game(public_hud=True) as env:
    rgb, info = env.reset(seed=12345)
    view = env.observe_public()
    print(rgb.shape, view.counts, view.valid)
```

`counts` 依次为金币、炸弹和普通钥匙数；`valid` 按相同顺序标出每项是否已知。未知项为 `None`。计数和对应的有效位可以交给策略。`identity`、`observed_ns`、`ready_ns` 用于核对实例、片段、逻辑步、呈现号和就绪时间，只留在采集端。

异步使用时，从 `isaacvision.gym.observation` 导入 `PublicView` 和 `counts_at`。调用 `counts_at(view, identity, deadline_ns)`，传入决策前的目标帧标识和单调时钟截止时间；错帧或迟到时三项均为 `None`。不要沿用旧值或用下一帧补齐。

应在成功重置或取得新画面后、发出下一步之前读取。暂停、结束或切换片段时丢弃旧的 `view`。受控场景另有准备和审计接口，普通 `reset()` 仍按游戏原生开局。

### 隐藏小地图

**Gym 默认隐藏原版小地图。** 按[首次启动步骤](#首次启动前验证动作)运行 `compare` 和 `open_game()` 即可，无需手动安装 Mod。游戏用透明贴图绘制小地图的边框、房格、标记和问号，露出下方场景。其他 HUD、独立的诅咒与导航状态图标继续使用原版贴图。

Gym 直接读取游戏窗口的 RGB，不遮盖或裁切截图。显示 Mod 不读取地图状态，Gym 不发送 `Tab`，也不展开地图。

#### 在 Gym 中恢复原版小地图

如果还没有原版显示的动作报告，先在源码根目录运行下面的命令，再用 `hide_minimap=False` 启动实例。若使用[固定报告路径](#动作验证)，请为原版另选文件名。Mod 控制和前台键盘均可使用：

```sh
uv run --locked python -m isaacvision.gym.diagnostics.compare --no-hide-minimap
```

```python
from isaacvision.gym import open_game

with open_game(hide_minimap=False) as env:
    rgb, info = env.reset(seed=12345)
```

若希望本机的新实例都显示原版小地图，在 `isaacvision.local.toml` 中加入以下配置；已有 `[display]` 时只添加键值：

```toml
[display]
hide_minimap = false
```

此后 `compare` 和 `open_game()` 会沿用本地设置。若只想在某次运行中隐藏小地图，使用 `compare --hide-minimap` 和 `open_game(hide_minimap=True)`。删除本地的 `hide_minimap` 设置即可恢复项目默认值。

每个实例只在启动时选择一次显示模式。隐藏模式在实例副本里安装显示 Mod，并在私有 `options.ini` 写入 `HudOffset=1.0000`、`MapOpacity=0.0000`。HUD 位置可能随偏移设置变化。退出后副本自动清理。建议在 854×480 或更高分辨率核对 HUD；640×360 仅用于兼容性诊断。

两种模式的[动作报告](#动作验证)分开保存。切换回已验证的模式可以复用匹配的报告。自动回归每次按配置验证一种模式，报告目录中的 `summary.json` 会记录 `hide_minimap`。

#### 不使用 Gym：构建并安装到自备游戏副本

在装有 [uv 和项目依赖](#2-安装与配置) 的 Linux 上，从源码根目录执行下列命令。构建不需要游戏文件、存档、Wine 或动作报告。父目录须已存在，目标目录须是新路径，不能经过符号链接：

```sh
uv run --locked python -m isaacvision.gym.minimap.build --output isaacvision_hidden_minimap
```

生成的目录适用于普通《忏悔》v1.7.9b.J835，仅含 `metadata.xml` 和四张透明 PNG。运行时不需要 Python、LuaSocket 或控制桥接，没有 Lua 脚本。独立安装不会自动隔离存档，请使用与日常游玩分开的游戏和存档副本。

1. **安装**：退出游戏，将整个目录复制到副本的 `mods/` 下，确认存在 `mods/isaacvision_hidden_minimap/metadata.xml`。不要覆盖同名目录或把 PNG 写进原始 `resources/`。
2. **启用**：在游戏的 Mod 菜单启用 `IsaacVision Hidden Minimap`，重启游戏。若要与 Gym 的显示设置一致，先记下该副本的原设置，退出游戏后在其 `options.ini` 的 `[Options]` 下设置 `HudOffset=1.0000` 和 `MapOpacity=0.0000`。仅降低不透明度仍可能看见紧凑小地图。
3. **停用或卸载**：在 Mod 菜单禁用，退出游戏。若曾调整 `options.ini`，先恢复原设置；如需卸载，再移走 Mod 目录。重启游戏，确认小地图重新显示。若效果不符，检查其他 Mod 是否也替换了相同贴图。

## 7. 多实例并行运行

**每个 Python 进程最多打开一个活动环境。** 用 `spawn` 创建工作进程，在各自的进程中调用 `open_game()`。所有实例可以共用只读存档基准。分辨率、小地图模式等验证条件相同的实例可以共用同一份动作报告。

先完成[单实例示例](#4-运行第一个游戏)，再把下面的脚本保存为 `parallel_games.py`：

```python
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from isaacvision.gym import open_game


def play(case):
    seed, mask = case
    with open_game() as env:
        rgb, start = env.reset(seed=seed)
        rgb, _, ended, cut, row = env.step(mask)
        if ended or cut or not row["valid"]:
            raise RuntimeError(row.get("reason", "invalid step"))
        return env.instance, start["seed"], row["received"]


if __name__ == "__main__":
    with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as pool:
        print(list(pool.map(play, [(12345, 24), (12346, 34)])))
```

```sh
uv run --locked python parallel_games.py
```

输出是两个 `(实例标识, 游戏种子, 确认的动作掩码)` 元组。两个标识应不同，其余字段应为：

| 输入种子 | 游戏种子 | 确认的动作 |
|---:|---|---|
| `12345` | `B91Y 9THH` | `24`，向右移动、向上射击 |
| `12346` | `B91Y 9T9R` | `34`，向左移动、向左射击 |

实例标识用来区分会话。要确认两个实例的动作处理时间是否重叠，请运行[性能测试](#性能测试)，查看 `strict_dispatch_overlap`。

扩展到多局时：

- 保留 `if __name__ == "__main__":`，避免子进程重复创建进程池。
- 在工作进程内复用 `env`，就地处理 RGB 和动作，减少跨进程图像复制。
- 每增加一个实例，都要预留一份游戏副本和 Wine 前缀的空间。

## 8. 存档隔离与安全说明

### 哪些文件会被写入

| 对象 | 如何使用 | 退出会话后 |
|---|---|---|
| 游戏原件和导入用存档 | 只读输入。导入用存档仅在导入时读取 | 保持原样 |
| 只读存档基准 | `import_save` 创建一份只读模板，权限为 `0400` | 保留，供后续实例复制 |
| 实例目录 | 启动时创建游戏和一号槽存档的可写副本。同一实例的多次 `reset()` 共用该副本 | 退出 `with` 时清理 |
| 动作报告、诊断 JSON 和录制目录 | 按命令或配置写入新路径 | 保留，供本地检查 |

运行器不启动 Steam。每个实例在自己的 `options.ini` 中设置 `SteamCloud=0` 和 `TryImportSave=0`。实验进度只写入临时存档，退出时不会同步到个人存档或 Steam 成就系统。

**选择目录时，请确认实际位置。** 程序隔离配置中的游戏安装目录和只读基准，还会识别主目录下的标准存档、Steam 用户数据和 `Library/CloudStorage`。如果设置了绝对路径，也会按 `XDG_DATA_HOME`、`WINEPREFIX`、`STEAM_COMPAT_CLIENT_INSTALL_PATH`、`STEAM_COMPAT_DATA_PATH` 和 `OneDrive`、`OneDriveConsumer`、`OneDriveCommercial` 定位相应数据。

普通工作目录可以叫 `remote`、`userdata`、`compatdata` 或 `OneDrive`。程序无法识别所有自定义存档位置和同步客户端。请自行避开未识别的个人目录，包括挂载点和链接指向的位置。存档导入和新建输出仍受各自的链接、归属和禁止覆盖规则约束。

**更换存档基准时：**

1. 创建另一份本地配置，为 `admission.baseline_file` 选择新路径。基准目录应归当前用户所有，且只有本人可写。
2. 在新配置中先省略 `baseline_sha256`。按[导入步骤](#导入全成就存档)运行命令，并加上 `--config 新配置文件`。将输出摘要写回这份配置。
3. 用同一配置和新的 `paths.action_report` 路径完成[动作验证](#动作验证)。启动时通过 `open_game(config=...)` 选择这份配置。

### 用只读基准核验开局

以下检查自动执行，无需手动选槽或切换难度。

| 时机 | 核验内容 |
|---|---|
| 启动前 | 基准只读，SHA-256 匹配，J835 存档的 11 个数据块结构正确，637 项成就均已解锁 |
| 冷启动 | 游戏版本为 v1.7.9b.J835。日志中本地一号槽 `persistentgamedata1.dat` 有两次加载记录，分别对应预览和选中。选槽后才开始新局 |
| 每次开局 | 单人普通以撒、困难模式、非挑战、非贪婪、未暂停且可控制。若菜单记住的是普通难度，启动器会先切到困难 |
| 每次重置 | 核对实例、存档副本、种子、局号和原生日志，确认记录连续且属于本局 |

如果游戏加载失败、改用回退存档、槽位不符或日志不连续，环境会拒绝该局。可通过 `reset()` 返回的 `info["admission"]` 查看成功开局的核验结果。

### 离线与隔离边界

- **文件与进程**
  - 每个实例独享游戏进程、`HOME`、Wine 前缀、Xvfb 显示器和本地 TCP 端口。
  - Wine 的 `bin/`、`lib/`、`share/` 必须保留在安装目录内。将基准目录放在 Wine 和兼容库的读取范围之外。
  - 不要复用日常游戏的 Wine 前缀。日志、异常消息、报告和录制可能包含私有信息，请留在本地。
- **网络**
  - 桥接使用 `127.0.0.1`。Landlock 按端口限制 TCP 连接，不按 IP 地址过滤。
  - 需要完全断开外网时，请在禁用外部网络、保留回环接口的独立系统环境中运行。

<details>
<summary>查看系统隔离机制和限制</summary>

- 缺少 Landlock ABI 4 或 libseccomp 时，启动器拒绝运行。Wine 子进程受 seccomp 套接字规则和环境变量白名单约束。
- Landlock ABI ≥ 6 时还会限制抽象 Unix 套接字的作用域。路径型 Unix 套接字连接不受这项规则限制。
- 临时 Wine 前缀禁用 `nsiproxy.sys`，避免 Wine 11 在受限网络下反复枚举网卡。桥接直接使用数字回环地址。
- 隔离依赖可信的系统内核和用户账户，无法防御恶意内核或同一用户的恶意进程。

</details>

## 9. 高级功能

| 目的 | 使用工具 | 是否启动游戏 |
|---|---|---|
| 修改代码后自动验证环境 | [自动回归检查](#自动回归检查) `tools.check` | 完整检查最多同时两个实例，离线检查无需游戏 |
| 确认两种控制方式的输入和效果一致 | [动作验证](#动作验证) `compare` | 两个实例 |
| 检查动作、逻辑更新、画面能否一一对应 | [时序检查](#时序检查) `timing` | 一个实例 |
| 保存交互、查看某一步或导出画面 | [交互录制与回放](#交互录制与回放) `Recorder` / `replay` | 录制时启动，回放时无需启动 |
| 比较不同并发数的有效步速 | [性能测试](#性能测试) `throughput` | 1、2 或 4 个实例 |

报告和录制目录使用新路径，已有目标不会被覆盖。诊断数据标记为 `training_eligible=false`，不要用作训练样本。各命令可加 `--help` 查看参数。

### 自动回归检查

完成[安装与配置](#2-安装与配置)和[准备游戏和存档](#3-准备游戏和存档)后，在源码根目录运行：

```sh
uv run --locked python -m tools.check
```

默认读取本地配置，也可用 `--config FILE` 指定覆盖文件。脚本按下表顺序执行一轮，每项通过后才继续。实机检查每次都生成新报告。

| 检查 | 通过条件 |
|---|---|
| 代码和文档 | Ruff 代码与格式检查、ty 静态类型检查、Wine 启动脚本语法、文档链接和示例语法通过 |
| 自动测试 | pytest 测试全部通过，包括本机的 Landlock 隔离检查 |
| [动作对照](#动作验证) | 在 640×360、854×480、1280×720 下，Mod 和前台键盘各覆盖 721 个动作，回执和游戏效果一致 |
| [时序](#时序检查)与[回放](#交互录制与回放) | 在 854×480 下核验 112 个普通步和 4 个暂停恢复测试步，从磁盘重读 6 张 RGB 画面 |
| [双实例并行](#性能测试) | 每个实例执行 20 步，40 步全部有效，两个实例的动作处理时间有重叠 |

**如何判断结果：** 以命令退出码为准。完整检查通过时退出码为 `0`，末行显示 `PASS: Full local checks passed.`。必测项失败、跳过、缺少运行条件或测试期间项目输入发生变化，都返回非零。脚本不会自动重试。请清除 `PYTEST_ADDOPTS` 中的筛选参数，只可保留 `--junitxml=路径`。

- **运行条件**：实机检查前，至少留出 32 GiB 可用内存和实例目录所在磁盘的 24 GiB 可用空间。若系统有 `nvidia-smi`，检查时不能有其他 GPU 计算进程。使用同一实例目录时，每次只启动一轮。
- **报告位置**：脚本在 `paths.action_report` 的父目录中创建私有的 `regression-…/`，并打印路径。`summary.json` 记录实机检查的结果，失败时注明阶段和错误类型。动作对照启动失败时，终端可能显示 Wine 和游戏日志片段，分享前请移除个人路径等信息。旧报告和配置保持原样。需要在普通会话中使用新报告时，将相应的 `actions-854x480.json` 等路径传给 `open_game(action_report=...)`。
- **离线检查**：仅需 Linux、Python、uv 和 Xvfb。运行 `uv run --locked python -m tools.check --offline` 检查代码、文档和不依赖本机内核隔离能力的测试。GitHub Actions 与提交前检查只运行此模式，不读取本地游戏配置或启动游戏。`--offline` 与 `--config` 不能同时使用。
- **单独检查类型**：在源码根目录运行 `uv run --locked ty check`，检查 `isaacvision/` 和 `tools/`。基础环境允许缺少可选的 PyTorch。已[安装训练依赖](pretraining.md#准备训练环境)时，运行 `uv run --locked --python 3.12 --extra training ty check` 可同时检查 PyTorch 调用。

<details>
<summary>在后台运行完整检查并获取退出码</summary>

以下示例在当前 Shell 中启动一次检查，将输出写入新的本地日志。`wait` 返回该次检查的退出码。

```sh
mkdir -p -m 700 runs
log=$(mktemp runs/check-XXXXXXXX.log)
uv run --locked python -m tools.check >"$log" 2>&1 &
pid=$!
printf 'PID: %s  Log: %s\n' "$pid" "$log"
wait "$pid"
```

</details>

### 动作验证

`open_game()` 会读取[首次验证](#首次启动前验证动作)生成的 `paths.action_report`。默认路径为 `runs/diagnostics/gym/actions-local-j835-{width}x{height}-{minimap}.json`。文件名中的 `{minimap}` 会替换为 `native`（原版）或 `hidden`（隐藏）。若自行指定固定文件名，请为两种模式分别指定新路径。仅切换 `control` 时可以复用同一份报告。

以下情况请保留旧报告，用新文件名重新验证：

- **更换游戏目录或修改游戏文件**：环境不会自动识别这些内容变化，请主动重新运行动作对照。
- **更换存档基准、Wine 运行时、渲染参数、LuaSocket 或相关桥接代码**：这些信息与动作报告绑定，旧报告可能无法通过校验。

```sh
uv run --locked python -m isaacvision.gym.diagnostics.compare \
  --output runs/diagnostics/gym/actions-new.json
```

- `--output` 的父目录可自动创建。成功后，把新路径写入 `[paths]` 下的 `action_report`，或直接传入 `open_game(action_report="runs/diagnostics/gym/actions-new.json")`。
- 还可用 `--config FILE`、`--wine COMMAND` 和 `--seed N` 指定配置、Wine 启动命令和对照种子。
- 两路结果不一致时，查看报错中的段号、步号、动作码和具体字段，先定位差异再重新验证。

<details>
<summary>721 个动作怎样验证？如何区分按下按键和道具生效？</summary>

Mod 和前台键盘各执行 78 段、1,465 步。每路都覆盖 721 个合法码，逐步比较按键查询、位置、速度和物品变化。

| 检查项目 | 做法 |
|---|---|
| 功能键组合 | 分 23 批。每批先检查刚按下的瞬间，再检查连续按住时的状态 |
| 主动道具 | 用初始满充能 D6（ID 105）检查 Space 的充能消耗、动画和射击恢复。含 Space 的组合在使用 D6 并等待恢复后检查 |
| 放弹 | 含 E 的每组组合分两批，每批只消耗一枚炸弹。持续按住时沿不同方向移动，避免折返撞上刚放的炸弹 |
| 专项道具 | 最后三段设置道具 251、三格充能的主动道具 34 和卡牌 2、8。检查切换与使用卡牌、主动道具演出、恢复后无额外 Q 触发或卡牌消耗，以及长按 Ctrl 丢弃 |

普通 `open_game()` 的 `reset()` 不添加上述专项测试道具。例如，要构造向右移动、向上射击并按 E 的动作，可以写：

```python
from isaacvision.gym.bridge.actions import E

action = 8 | 16 | E
```

将 `action` 传给 `env.step()` 后，可以从普通步的回执中分三步核对：

1. **按键是否按住？** 检查 `info["received"] & E` 是否非零。
2. **游戏是否查询了放弹操作？** 检查 `info["state"]["triggered_queried"] & E` 是否非零。
3. **炸弹是否消耗？** 比较操作前后 `info["state"]["bombs"]` 的值。

</details>

### 时序检查

普通步通常对应一次逻辑更新和两次画面呈现。道具演出可能增加呈现次数。若怀疑漏步、收到旧画面或延迟过高，可运行以下检查：

```sh
mkdir -p runs/diagnostics/gym
uv run --locked python -m isaacvision.gym.diagnostics.timing \
  --config isaacvision.local.toml --steps 116 \
  --output runs/diagnostics/gym/timing.json
```

- `--config` 必填。`--steps` 是总调用数，范围为 116–12,000，包含暂停和恢复测试。
- `--output` 指向新 JSON 文件，父目录必须存在。可加 `--replay runs/diagnostics/gym/timing-replay`，在新目录中保存 6 张游戏画面及相应记录。
- 报告可能记录失败。先看 `passed` 和 `failures`，再查看下面的 `gameplay` 字段。暂停测试单列在 `by_group.escape`。

| `gameplay` 字段 | 如何解读 |
|---|---|
| `attempted`、`unique_pairs` | 比较普通步尝试数和唯一配对数 |
| `unavailable_frame_evidence` | 缺少可核验画面的步数。大于零时，无法判断这些步是否漏掉更新 |
| `missing_logical_updates` | 在能够核验的步中，共漏掉多少次逻辑更新 |
| `repeated_rgb` | 相邻画面像素完全相同的次数。静止时也可能出现，需结合逻辑更新判断 |
| `dispatch_to_response`、`response_to_rgb_ready` | 分别查看派发到回执、收到回执到画面就绪的耗时 |

### 交互录制与回放

**录制。** 把以下脚本保存为 `record.py`。它先移动射击，再松开按键。`Recorder` 放在 `open_game()` 外层，这样环境关闭时的最后一条记录也会写入。

```python
from pathlib import Path

from isaacvision.gym import open_game
from isaacvision.gym.diagnostics.replay import Recorder

path = Path("runs/diagnostics/gym/first-trace")
meta = {"training_eligible": False, "purpose": "input check"}
with Recorder(path, meta, max_bytes=32 << 20) as recorder:
    with open_game(recorder=recorder) as env:
        env.reset(seed=12345)
        for action in (24, 0):
            _, _, ended, cut, info = env.step(action)
            if ended or cut or not info["valid"]:
                break
```

```sh
uv run --locked python record.py
```

示例将大小限制为 32 MiB。正常退出录制器时，工具校验记录并创建 `runs/diagnostics/gym/first-trace`。若有 Python 异常传出录制器上下文，工具会放弃本次录制。`open_game()` 会把实际的小地图模式绑定到 `manifest.json` 的 `hide_minimap` 字段。两种模式请分别录制；旧录制缺少此字段时，显示模式未知。

**回放。** `replay` 离线校验整个录制目录，打印元数据和选中记录。以下命令还会导出第一次动作后的画面：

```sh
TRACE=runs/diagnostics/gym/first-trace
uv run --locked python -m isaacvision.gym.diagnostics.replay "$TRACE" \
  --index 1 --output runs/diagnostics/gym/first-step.png
```

- `--index` 从 0 开始，默认值为 0。两步都成功时，第 0 条是重置，第 1 条是移动射击，第 2 条是松键。
- 只看回执时可省略 `--output`。导出 PNG 时，父目录必须存在，目标文件必须是新文件。
- 重置和普通步保存 RGB。暂停成功时只保存回执，故障和关闭记录也没有画面。选择这些无图记录时，请省略 `--output`。

### 性能测试

用 `throughput` 测量多个游戏实例合计每秒完成多少个有效步。下例同时启动两个实例，每个执行 20 步，成功时报告应包含 40 个已验证步：

```sh
mkdir -p runs/diagnostics/gym
uv run --locked python -m isaacvision.gym.diagnostics.throughput \
  --instances 2 --steps 20 --output runs/diagnostics/gym/throughput.json
```

- `--instances` 可选 `1`、`2` 或 `4`。`--steps` 为**每个实例**的步数，范围为 1–240。
- `--config` 可选。`--output` 指向新 JSON 文件，父目录须已存在。比较不同并发数时，每次测量使用不同的文件名。
- 多实例测试会检查每个实例从派发动作到收到回执的时间段。所有实例必须有一段共同的处理时间，报告用 `strict_dispatch_overlap` 记录它的起止时刻。

三项吞吐指标都用 `metrics.validated_steps` 除以实际经过的秒数，区别在于计时范围：

| `metrics` 字段 | 从何时开始 | 到何时结束 |
|---|---|---|
| `effective_steps_per_s` | 最早一次重置开始，包含重置和等待 | 最后一步画面就绪 |
| `cold_steps_per_s` | 启动工作进程之前，包含冷启动 | 最后一步画面就绪 |
| `full_lifecycle_steps_per_s` | 启动工作进程之前 | 全部实例清理完成 |

比较并发效率时，优先看 `effective_steps_per_s`，并保持分辨率、控制方式和每实例步数相同。总吞吐量不能直接代表单个策略的实时游玩速度。

时序和吞吐报告还记录动作报告摘要、运行时、源码摘要、渲染参数和超时配置。资源统计来自 `getrusage`，其中子进程内存表示已回收子进程中最大的单进程峰值。整机并发内存峰值需单独测量。
