# IsaacVision

IsaacVision 将《以撒的结合：忏悔》v1.7.9b.J835 接入 Linux 上的 Gymnasium。用 Python 指定种子开局、读取原生 RGB 画面、逐步控制角色。每个实例有独立的游戏目录、存档副本、Wine 前缀和虚拟显示器。

环境运行单人普通以撒的困难模式，无须登录 Steam。请自备完整的 J835 游戏文件和全成就存档副本。游戏文件的可用性和使用合规性由用户自行负责。

## [IsaacEnv 环境指南](docs/isaac-env.md)

| 目标 | 从这里开始 |
|---|---|
| 第一次运行 | [安装与配置](docs/isaac-env.md#2-安装与配置) → [准备游戏和存档](docs/isaac-env.md#3-准备游戏和存档) → [运行第一个游戏](docs/isaac-env.md#4-运行第一个游戏) |
| 编写策略 | [Gymnasium 环境接口](docs/isaac-env.md#5-gymnasium-环境接口) · [动作空间与观测空间](docs/isaac-env.md#6-动作空间与观测空间) |
| 切换小地图显示 | [Gym 默认隐藏小地图：恢复原版显示或独立安装 Mod](docs/isaac-env.md#隐藏小地图) |
| 并行运行 | [多实例示例](docs/isaac-env.md#7-多实例并行运行) · [存档隔离与安全说明](docs/isaac-env.md#8-存档隔离与安全说明) |
| 场景与训练 | [检查场景配方](docs/pretraining.md) · [选择程序教师](docs/pretraining.md#选择程序教师) · [训练与恢复](docs/pretraining.md#运行一次有限训练) · [查看直播](docs/pretraining.md#查看训练网页) |
| 验证和排查 | [动作验证](docs/isaac-env.md#动作验证) · [时序检查](docs/isaac-env.md#时序检查) · [录制与回放](docs/isaac-env.md#交互录制与回放) · [性能测试](docs/isaac-env.md#性能测试) |

[默认配置](isaacvision.toml) · [模型训练范围](docs/isaac-env.md#模型训练范围) · [第三方代码与分发边界](THIRD_PARTY.md)

用 `from isaacvision.gym import IsaacEnv, open_game` 导入环境接口。预训练从 `python -m isaacvision.pretrain` 启动。

| 组件 | 源码 | 测试 |
|---|---|---|
| 配置加载与路径校验 | [config](isaacvision/config/) | [tests/config](tests/config/) |
| 游戏环境与公开观测 | [gym](isaacvision/gym/) | [tests/gym](tests/gym/) |
| WorldToken N1 与推理接口 | [models/worldtoken](isaacvision/models/worldtoken/) | [tests/models/worldtoken](tests/models/worldtoken/) |
| 预训练、评测与训练网页 | [pretrain](isaacvision/pretrain/) | [tests/pretrain](tests/pretrain/) |

## 开发者检查

[构建和检查脚本](tools/)在源码根目录运行。开发中按改动范围运行相关测试。涉及实机行为、动作报告绑定或实例隔离时，合并同一批改动，运行一次完整检查。先按指南[安装依赖](docs/isaac-env.md#2-安装与配置)并[准备游戏和存档](docs/isaac-env.md#3-准备游戏和存档)。脚本会自行生成动作对照报告，无需提前运行 `compare`。

```sh
uv run --locked python -m tools.check
```

退出码为 `0` 且末行显示 `PASS: Full local checks passed.` 表示全部通过。详见[检查范围、后台运行和报告](docs/isaac-env.md#自动回归检查)。

只做离线检查时，在安装了 Python、uv 和 Xvfb 的 Linux 上运行 `uv run --locked python -m tools.check --offline`。GitHub Actions 和可选的提交前检查（`uv run --locked pre-commit install`）都使用此模式，无需游戏、存档或 Wine。
