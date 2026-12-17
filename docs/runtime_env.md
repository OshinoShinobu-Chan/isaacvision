# 游戏运行环境（Wine + Xvfb + 离线 Steam 模拟）

目标：在无显示器的 Linux 服务器上以 **480p（854×480）** 运行《以撒的结合：忏悔》v1.7.9b，并支持轻量化地并行运行多个游戏实例，用于截图与后续数据采集。

## 目录布局（均在 `runs/` 下，已被 git 忽略）

| 路径 | 说明 |
|---|---|
| `runs/isaac_transfer/game_install/` | 原始（未修改）游戏文件，来自迁移包，保留作备份 |
| `runs/game/` | 可运行的游戏目录：`isaac-ng.exe` 已用 Steamless 移除 SteamStub；`steam_api.dll` 替换为 Goldberg（gbe_fork）离线模拟 DLL；`steam_settings/` 中配置 `steam_appid.txt=250900`、`configs.app.ini`（`unlock_all=1` 启用全部 DLC，包括 Repentance） |
| `runs/env/wine/` | 便携 Wine 11.23 Staging（amd64-wow64，无需 32 位宿主库） |
| `runs/env/xvfb/` | 独立提取的 Xvfb 1.20（从 Ubuntu focal 的 `xvfb` deb 中取出） |
| `runs/env/xdotool`、`runs/env/lib/` | 用于向游戏窗口发送键盘输入的 xdotool |
| `runs/env/prefix_template/` | 干净的 Wine 前缀模板（已配置 `options.ini`：全屏 854×480、Found HUD 开启、EnableMods=1、EnableDebugConsole=1、SteamCloud=0、PauseOnFocusLost=0） |
| `runs/templates/full_unlock/` | v1.7.9b 全解锁存档模板（三个槽位 `rep_persistentgamedata{1,2,3}.dat` + `manifest.json`，已被 git 忽略） |
| `runs/env/original_bins/` | 原始 `isaac-ng.exe` 与 `steam_api.dll` 的备份 |
| `runs/instances/<name>/` | 运行实例（脚本创建）：独立 Wine 前缀 + 游戏目录 + Xvfb 日志；自动复制全解锁模板 |
| `runs/screenshots/` | 480p 截图输出 |

Wine 前缀没有安装 mono；Steamless（.NET）解包时临时使用过 wine-mono，解包完成后已清理以保持运行环境轻量。

## 使用方式（`scripts/isaac_instance.py`）

```bash
# 启动一个实例（自动分配 X display，如 :100；自动写入全解锁存档并启用控制台/mod）
python3 scripts/isaac_instance.py start demo

# 等待 15~20 秒过完片头/跳过片头后，用键盘导航到游戏内：
python3 scripts/isaac_instance.py key demo space      # 片头 -> 标题画面 PRESS START（需要时可多按一次）
python3 scripts/isaac_instance.py key demo Return     # 标题 -> 存档选择
python3 scripts/isaac_instance.py key demo Return     # 选择 FILE 1 -> 主菜单
python3 scripts/isaac_instance.py key demo space      # NEW RUN -> 角色选择
python3 scripts/isaac_instance.py key demo space      # 选择 ISAAC 开始游戏
python3 scripts/isaac_instance.py hold demo 1.0 d     # 按住方向键移动（示例：向右走）

# 截图（854×480 PNG）
python3 scripts/isaac_instance.py shot demo runs/screenshots/demo.png

# 查看/停止实例
python3 scripts/isaac_instance.py list
python3 scripts/isaac_instance.py stop demo
```

- 每次 `start` 会用 `cp -al` 硬链接克隆 `runs/env/prefix_template` 和 `runs/game`：Wine 系统 DLL 与游戏资源只占一份磁盘空间，实例自身只额外复制少量会被写入的文件（注册表、用户目录、`savedatapath.txt` 等）。
- 每个实例独占一个 Xvfb 显示（854×480×24）和一个 Wine 前缀，因此可以并行启动多个实例；并行时建议用 `--display N` 显式避开已用显示号，或直接让脚本自动分配。
- 实测单实例约 600 MB 内存、约 2~4 个 CPU 核心（Mesa llvmpipe 软件渲染，主进程 ~220%~430% CPU）；Xvfb 约 70 MB 内存。40 核 / 125 GB 内存下可同时运行多个实例。
- 截图使用宿主机的 ImageMagick `import -display :N -window root <png>`，输出分辨率即 Xvfb 屏幕分辨率 854×480。

## 已生成的 480p 截图

`runs/screenshots/`：

1. `01_title_press_start.png` — 标题画面 PRESS START
2. `02_file_select.png` — 存档选择
3. `03_main_menu.png` — 主菜单
4. `04_character_select.png` — 角色选择
5. `05_in_game_start_room.png` — 游戏内初始房间（含 Found HUD 数值）
6. `06_in_game_room_obstacles_enemies.png` — 含火堆、岩石、瓮、敌人等的房间
7. `07_parallel_instance_a.png` — 并行实例 A（游戏内初始房间）
8. `08_parallel_instance_b.png` — 并行实例 B（标题画面，同一时间运行）

## 全解锁存档模板（步骤 0）

- 模板来源：以社区全解锁 Repentance 存档（`Zamiell/isaac-save-installer` commit `3a3f073c443138cca3ae24344176d3d2f0b1b601` 的 `saves/Repentance/persistentgamedata.dat`）作为基线，用 `scripts/isaac_save.py` 按 v1.7.9b 存档布局离线强制写入全部成就/道具标志并重算校验和生成；三个槽位文件内容一致。
- 生成结果：头部 `ISAACNGSAVE09R`，长度 17924 字节，CRC 校验通过；成就位 `637/637`、有效收集品位 `717/717` 全部为 1；sha256 为 `2f6610faf6542640b5ec442a634474acbdb8b7cfcc4e1d26946e4b1c195f7c0a`（`runs/templates/full_unlock/manifest.json` 有记录）。
- 校验口径：存档级自动校验覆盖全部 637 项成就位（角色/卡牌/符文/药丸/挑战等由对应成就/秘密解锁）与 717 个有效收集品位；分类别的实机解锁状态将在步骤 1 的只读 observer mod 中进一步探测确认。
- 常用命令（无需启动游戏）：

```bash
uv run python scripts/isaac_save.py inspect <save.dat>
uv run python scripts/isaac_save.py verify --full <save.dat>
uv run python scripts/isaac_save.py build-template \
  --base <valid_repentance_save.dat> --out-dir runs/templates/full_unlock
uv run python scripts/isaac_save.py verify-template --dir runs/templates/full_unlock
```

- `scripts/isaac_instance.py start <name>` 会在克隆独立 Wine 前缀后，自动把三个模板槽位复制到该实例的 `Documents/My Games/Binding of Isaac Repentance/`，并确保 `options.ini` 中 `EnableMods=1`、`EnableDebugConsole=1`、`SteamCloud=0`；模板文件每次复制为独立副本，不使用硬链接。
- Wine 的用户目录按当前 Unix 用户名创建（例如容器内以 `root` 运行时为 `drive_c/users/root/`，而不是打包模板中的 `pzj/`）；`isaac_instance.py` 会用模板中 `pzj` 的目录初始化当前 Wine 用户配置，并把全解锁模板写入实际使用的用户目录。可用 `ISAACVISION_WINE_USER` 覆盖。
- 只读状态导出 observer mod 见 `docs/observer_export.md`；可用 `uv run python -m dataset.observer install --mods-dir runs/game/mods` 安装到运行时游戏模板。

## 说明与限制

- 游戏 `isaac-ng.exe` 原本带有 SteamStub（`.bind` 段），无 Steam 客户端时直接退出（退出码 53）。当前方案使用 Steamless 3.1.0.5 解包，并用 Goldberg（gbe_fork release-2026_09_27）的 `steam_api.dll` 替代官方 Steam API；仅用于本机离线运行已购游戏副本，不包含 Steam 云存档、创意工坊、成就同步。
- Wine 使用 Mesa 软件 OpenGL（llvmpipe），未使用 NVIDIA GPU 直通；如果后续需要提升单实例性能，可再研究为 Xvfb 配置 GPU GLX/EGL。
- `runs/` 位于 `.gitignore` 中；运行环境产物和截图不会被 git 跟踪。
