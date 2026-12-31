# IsaacEnv：用 Gymnasium 控制《以撒的结合》

`IsaacEnv` 在 Linux 上运行《以撒的结合：忏悔》v1.7.9b.J835 单人局。普通的 `step(action)` 推进一次逻辑更新，返回带 HUD 的 RGB 画面。游戏在两次调用之间等待输入，支持用 Esc 打开和关闭原生暂停菜单。

| 项目 | 约定 |
|---|---|
| 观测空间 | `Box(0, 255, (高, 宽, 3), uint8)`，默认 `(480, 854, 3)`，RGB |
| 动作空间 | `Discrete(8192)`，`env.allowed` 包含 720 种游戏动作和单独的 Esc |
| 奖励 | 固定返回 `0.0` |
| 隔离 | 每个进程一个游戏实例，独立 Wine 存档、Xvfb 显示和本地 TCP 连接 |

## 运行时结构

`open_game()` 启动一个隔离实例。默认由 Mod 执行游戏动作，也可使用前台键盘。两种模式都通过本机 TCP 同步步进，从游戏窗口读取 RGB。暂停菜单直接读取设备输入，因此两种模式都向私有 Xvfb 窗口发送 Esc。

```mermaid
flowchart LR
    P["Python 调用者"] <-->|动作与观测| E["IsaacEnv"]
    E <-->|TCP 指令与回执| G["Wine 游戏 + Lua Mod"]
    G -->|渲染| X["私有 Xvfb"]
    X -->|X11 读取 RGB| E
    E -.->|Esc 或键盘控制| X
    X -.->|前台输入| G
```

## 快速开始

在仓库根目录执行。需要 Python 3.12、[uv](https://docs.astral.sh/uv/)、Xvfb、Wine、LuaSocket 和自行准备的完整 J835 游戏。

### 1. 配置本机路径

```sh
uv sync --frozen
```

查看[默认配置](../isaacvision.toml)。如需修改，在仓库根目录的 `isaacvision.local.toml` 中只写有差异的项。该文件已被 Git 忽略。以下示例使用下方 ARM64 安装目录；系统已有 Wine 时可直接写 `wine = "wine"`。

```toml
[paths]
game_dir = "runs/game"                  # 包含 isaac-ng.exe 的目录
wine = "~/.local/opt/isaac-wine/wine"
luasocket = "runs/deps/socket/core.dll" # 构建输出和运行时输入
```

相对路径以**声明该项的 TOML 所在目录**为准。支持 `~`，不带斜杠的命令名从 `PATH` 查找。

<details>
<summary>首次在 Ubuntu 24.04 ARM64 安装 Box64、Wine 11 和 LuaSocket</summary>

需要 Git、CMake、GCC、Make、curl，以及 `xvfb`、`libgl1-mesa-dri`、`libgl1`、`libasound2t64`。下列命令用于全新目录；已有 Wine 和 Box64 时，只需执行最后一行构建 LuaSocket。

```sh
(
  set -e
  runtime="$HOME/.local/opt/isaac-wine"
  mkdir -p "$runtime"
  install -m 755 tools/wine-arm64 "$runtime/wine"
  cd "$runtime"
  git clone --depth 1 --branch v0.4.2 https://github.com/ptitSeb/box64.git box64-src
  cmake -S box64-src -B box64-build -DARM_DYNAREC=ON -DBOX32=ON -DCMAKE_BUILD_TYPE=Release
  cmake --build box64-build -j 4
  curl -fL https://github.com/Kron4ek/Wine-Builds/releases/download/11.0/wine-11.0-amd64-wow64.tar.xz -o wine-wow64.tar.xz
  curl -fL https://archive.ubuntu.com/ubuntu/pool/main/g/gcc-12/libgcc-s1_12.3.0-1ubuntu1~22.04.5_amd64.deb -o x86-libgcc.deb
  echo '39574efa1132c3ca0d5c77dd2eddbe4a49cca0d6cc2c290ff4924493a1c40314  wine-wow64.tar.xz' | sha256sum -c -
  echo '16e4a9793366f7167d7ffcb48045a65e976b4107a6393900d5a9bcdee97509b6  x86-libgcc.deb' | sha256sum -c -
  python3 -c 'import tarfile; tarfile.open("wine-wow64.tar.xz").extractall(filter="data")'
  ln -s wine-11.0-amd64-wow64 wine-dist
  dpkg-deb -x x86-libgcc.deb x86-libs
  ./wine --version
)
python3 tools/build_luasocket.py
```

预期显示 `wine-11.0`。[构建脚本](../tools/build_luasocket.py) 使用游戏自带的 `Lua5.3.3r.dll` 生成 `paths.luasocket`，拒绝覆盖已有文件。其他架构需将 `paths.toolchain_bin` 设为适配本机的 llvm-mingw `bin` 目录。

</details>

### 2. 验证动作

首次使用时，确认 `paths.action_report` 指向获准写入的本地 JSON 文件路径，再运行以下命令。它在两个独立实例中对照 Mod 和键盘动作，检查按键回执、移动射击、炸弹消耗和暂停切换。含 E 的组合分局验证，避免爆炸击退方向的变化影响速度对照。另有三局使用固定的测试道具，验证切换、用卡、主动道具充能和长按丢弃。`open_game()` 的正常开局不添加测试道具。

```sh
uv run --frozen python -m isaacvision.diagnostics.compare --authorize-local
```

成功时输出 `721 verified actions` 和报告路径。报告仅供本地诊断，不保存截图。已有匹配报告时可跳过这一步。旧版 45 动作报告无法授权新动作；环境代码、Lua 桥接、依赖或渲染参数变动后也需重新验证。命令拒绝覆盖旧报告，同一尺寸复验时请在本机配置中更换报告文件名。

### 3. 运行一局

`open_game()` 在启动前校验动作报告。下面的脚本向右移动并向上射击，同时放置炸弹，随后松键、暂停、恢复：

```sh
uv run --frozen python - <<'PY'
from isaacvision.bridge.actions import E, ESC
from isaacvision.env import open_game

with open_game() as env:
    rgb, info = env.reset(seed=12345)
    print(rgb.shape, rgb.dtype)
    for action in (8 | 16 | E, 0, ESC, ESC):
        rgb, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            print(info["reason"])
            break
        print(info.get("transition", "step"), info["received"], info["state"]["tick"])
PY
```

默认尺寸下首行是 `(480, 854, 3) uint8`。随后四行的键码依次为 `2072`、`0`、`4096`、`4096`；`pause` 行和前一行的更新号相同，`resume` 行加 1。退出 `with` 会松开按键并关闭游戏。

## 调整原生分辨率

在 `isaacvision.local.toml` 中添加或修改以下两项，首次使用该尺寸时运行一次动作验证，再新建环境：

```toml
[display]
width = 1280
height = 720
```

游戏窗口的客户区决定 RGB 尺寸，采集后不再缩放。上例中 `env.observation_space.shape` 为 `(720, 1280, 3)`，`reset()`、`step()` 和回放中的画面形状与之相同。默认报告文件名中的 `{width}`、`{height}` 会自动替换，切换回已验证的尺寸可复用对应报告。

已在 J835 上验证 640×360、854×480 和 1280×720。其他尺寸要求每边为 1～4096 的整数，总像素数不超过 8,847,360，且游戏和 Wine 能创建对应窗口。尺寸不符会导致启动超时，运行中窗口改变会截断当前回合。

## 选择配置

- `[paths]` 指定游戏、依赖、启动器和工作目录；`[display]` 控制窗口、内部渲染倍率、垂直同步和虚拟屏幕。`pause_renders` 是确认 Esc 后等待菜单展开的渲染次数（默认 24，范围 2～120），过小可能截到过渡画面。
- `[runtime]` 选择 `control`（`"mod"` 或 `"keyboard"`）、软件渲染、线程数和对照种子。`[timeouts]` 以秒为单位，`idle` 必须大于 `step`，`stop` 必须大于 `guard_poll`。
- 默认读取 `isaacvision.toml`，再合并 `isaacvision.local.toml`。要切换整套本机配置，给构建和验证命令传 `--config 文件路径`，并使用 `open_game(config="文件路径")`。指定文件会替代本机覆盖文件。
- 显式参数优先，例如 `open_game(control="keyboard")`。对照命令的 `--wine`、`--seed`、`--output` 只影响本次执行；改用 `--output` 后，启动时也要用 `action_report` 指向该报告。

## 动作编码

键码是 13 位整数，原有 45 种移动和射击组合的值保持不变。移动选静止、四个方向或四个斜向之一；射击选不射击或一个方向。`0` 表示松开全部按键。

所有隔离实例都关闭鼠标控制（`MouseControl=0`）。Mod 和键盘模式都保留默认小地图，不发送 Tab，也不展开地图。

| 按键 | W | A | S | D | ↑ | ← | ↓ | → |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 键码 | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |

| 按键 | `isaacvision.bridge.actions` 常量 | 键码 | 操作 |
|---|---|---:|---|
| 左 Ctrl | `CTRL` | 256 | 短按轮换口袋物品或可切换的主动道具；长按可能丢弃物品和饰品 |
| 空格 | `SPACE` | 512 | 使用主动道具，受槽位和充能限制 |
| Q | `Q` | 1024 | 使用当前口袋物品，例如卡牌、胶囊或口袋主动道具 |
| E | `E` | 2048 | 放置炸弹，受库存和冷却限制 |
| Esc | `ESC` | 4096 | 单独发送，切换原生暂停菜单 |

前四个功能键可任意组合，也可与移动和射击同时按下，共 `9 × 5 × 16 = 720` 种。用按位或 `|` 组合，例如 `8 | 16 | E` 表示 `D + ↑ + E`。连续发送同一位表示按住；再次点按前先用一步松开该位。例如 `CTRL | 8`、`8`、`Q | 8` 表示持续右移，先切换再使用口袋物品。只想切换时要及时松开 Ctrl，固定道具测试局中连续按住到第 61 步会丢弃卡牌。

从 `env.allowed` 选择动作。直接调用 `env.action_space.sample()` 可能得到非法组合。对向移动、多方向射击、Esc 与其他键组合、布尔值或未验证的键码会在派发前触发 `ValueError`。

### 暂停与恢复

`env.step(ESC)` 返回菜单画面，`info["transition"] == "pause"`、`info["paused"] == True`，逻辑更新号保持不变。暂停时可用 `observe()`、`get_state()`、`reset()` 或 `close()`；发送普通动作（包括 `0`）会抛出 `ValueError`，状态不变。再次 `step(ESC)` 会关闭菜单，松开全部按键并完成一次空输入更新，返回 `"resume"` 和 `paused=False`。两次切换都不会结束回合。两条指令之间仍受 `timeouts.idle` 限制。

## 观测与回合边界

- `reset(seed=...)` 返回 `(rgb, info)`。种子范围为 `1`～`2**32 - 1`，省略时随机选择。用同一种子重新开局可复现起点。
- `step(action)` 返回 `(rgb, reward, terminated, truncated, info)`。有效步的 `info["received"]` 表示桥接端确认的按键状态或 Esc 脉冲。`info["state"]["tick"]` 是游戏逻辑更新号。
- `state` 中的 `received` 只含游戏实际查询的移动和射击方向，`held_shoot` 和 `buttons` 分别记录按住的射击键和功能键。`triggered_queried`、`triggered_received` 分别记录游戏检查了哪些功能键的按下事件、其中哪些触发。效果可对照 `bombs`、`active`、`charge`、`card`、`pill`（炸弹数、当前主动道具 ID、充能、首槽卡牌和胶囊 ID）。
- 例如炸弹冷却时按 E，`buttons` 仍包含 E，游戏可能跳过该键的触发检查。使用道具时，`extra_animation=1` 表示角色正在播放额外动画，射击查询可能暂时停止。普通步的 `frozen_renders` 记录道具演出期间逻辑帧停留的渲染次数；演出期间按下的键可能只保留按住状态。
- `observe()` 返回最近一帧的副本，`get_state()` 返回对应的诊断状态。两者都不会推进游戏。策略只使用 RGB。
- `terminated=True` 表示自然终局，可调用 `reset()`。`truncated=True` 表示失焦、断线、超时或时序校验失败，需退出 `with` 并在授权范围内新建实例。两种情况都可查看 `info["reason"]`。若 `info["valid"]` 为假，返回的画面不能当作新的有效观测。
- `env.takeover()` 立即结束程序控制。默认不保存画面，训练采集关闭。已授权的本地回放可用 [`frames(path)`](../isaacvision/diagnostics/replay.py) 逐条读取。
