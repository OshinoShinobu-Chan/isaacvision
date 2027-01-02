# WorldToken N1：行为克隆预训练指南

用 [IsaacEnv](isaac-env.md) 在《以撒的结合：忏悔》v1.7.9b.J835 中采集操作示范，训练 WorldToken N1 根据画面和目标选择按键，再检查模型能否独立完成任务。

![预训练流程：场景配方提供训练起点，程序教师在游戏中示范，WorldToken N1 用通过核验的示范学习按键组合。初始模型和短训后的模型在同一批独立起点上配对评测。](images/pretraining-architecture.png)

## 1. 预训练介绍

预训练采用**行为克隆**：先让程序按规则操作游戏，再让模型学习它在每一步选择的按键组合。负责示范的程序称为**程序教师**。

例如，房间里同时有一枚金币和一把钥匙。把目标从“捡金币”换成“捡钥匙”，教师就要从相同的起点走向不同的物品。评测时，模型自己选择按键，评分器根据游戏反馈检查它拿到了什么。

### 快速开始

只想查看有哪些任务时，完成第 1 步即可。要训练模型，请按以下顺序操作：

1. [检查场景配方](#2-场景配方与任务清单)：用 `inspect --profile smoke` 生成后续命令需要的任务清单。
2. [安装与配置](#3-安装与配置)：准备游戏、全成就存档副本和训练依赖，检查 GPU、内存和磁盘空间。
3. [核对实机起点](#核对实机起点)并[选择程序教师](#选择程序教师)：让两名候选教师从相同的起点出发，比较表现。
4. [训练与评测](#5-训练与评测)：采集 24 段示范，完成 12 次参数更新，比较训练前后的任务完成情况。

| 接下来想做什么 | 阅读 |
|---|---|
| 查看全部 32 项能力 | [检查完整配方](#检查完整配方) |
| 完成前两次更新后暂停 | [暂停与恢复](#暂停与恢复) |
| 看教师和模型如何操作 | [查看训练网页](#查看训练网页) · [保留原始画面](#保留原始画面) |
| 找到权重或检查训练速度 | [查找运行记录和模型权重](#查找运行记录和模型权重) · [计算训练速度](#计算训练速度) |
| 查明一次任务为什么失败 | [按反馈复算结果](#按反馈复算结果) · [核对结果和排错](#核对结果和排错) |

### 模型训练范围

- **开局条件**：单人、普通以撒（`character=0`）、全成就解锁、困难模式。请自备完整的 J835 游戏文件和独立的存档副本。
- **实机任务**：定向拾取与绕行、金箱子、用 Ctrl 切换主动道具或丢弃卡牌、单目标移动射击。
- **模型输入**：原生 RGB 画面（`uint8`，形状为 `(480, 854, 3)`）、[同帧的金币、炸弹和钥匙计数](isaac-env.md#读取同帧的公开计数)、已就绪的公开目标及此前自身的按键和按住时长。
- **模型输出**：从 [720 种局内按键组合](isaac-env.md#动作编码)中选择当前任务允许的动作。Esc 只用于暂停和恢复游戏。

模型从头开始训练。程序会在本地生成示范，无需下载模型权重或外部数据集。

## 2. 场景配方与任务清单

按环境指南[安装 Python 依赖](isaac-env.md#安装-python-依赖)后，在含 `pyproject.toml` 的源码根目录执行以下命令。离线检查无需游戏、存档或 PyTorch。

### 先检查配方

```sh
uv run --locked python -m isaacvision.pretrain inspect --profile smoke
```

成功时，终端打印一行 JSON。`directory` 是本次检查新建的目录，`sha256` 是该目录下 `manifest.json` 的摘要。

将下面的 `/path/to/inspection` 换成 `directory` 的值。请在同一个终端中运行后续示例，并把其他 `/path/to/...` 换成相应的路径。

```sh
INSPECTION="/path/to/inspection"
SOURCES="$INSPECTION/sources.json"
```

| 文件 | 用途 |
|---|---|
| `manifest.json` | 查看每项任务的公开目标、合法按键、合成起点和评分规则 |
| `sources.json` | 记录教师比较、训练和评测各自使用的起点，以及排除的诊断布局。后续命令通过 `--sources "$SOURCES"` 读取并核对这份清单 |
| `development.json` | 查看可单独复现的开发任务。文件中的键可传给 `rebuild --trial` |

默认配方将 160 个任务条件分为 82 个**来源组**。同一房间里只换目标，或只改变是否有钥匙，仍算同一组。每组只用于一个环节，避免模型在评测时遇到训练用过的起点。

普通 `--sources` 清单按 Python `json.loads()` 解析，同一对象中重复的键以最后一个值为准。解析结果仍须与配方和种子重算出的计划一致。恢复已登记的运行时，程序还核对清单的规范 JSON 字节和登记摘要；请保留原文件。

### 检查完整配方

要查看[场景配方](../recipes/pretraining.toml)中的全部六类任务，运行：

```sh
uv run --locked python -m isaacvision.pretrain inspect --profile full
```

默认配方下，两条命令的预期结果如下：

| 检查项 | `smoke` | `full` |
|---|---|---|
| 能力 `skills` | 4 | 32 |
| 条件分支 `cases` | 10 | 97 |
| 分支与布局组合 `combinations` | 24 | 266 |
| 对照组 `contrasts` | 2 | 22 |
| 合成起点 `synthetic_starts` | 72 | 798 |

**`full` 仅用于离线检查。** 它会另建目录，只写入 `manifest.json`。继续实机操作时，请沿用 `smoke` 生成的 `SOURCES`。

<details>
<summary>如何阅读完整配方的检查结果？</summary>

| `manifest.json` 字段 | 检查内容 |
|---|---|
| `entries` | 每个组合的构造参数、公开目标、合法按键、来源组及两名候选教师在合成起点上的动作 |
| `evaluator_checks` | 评分器能否识别正例、反例和混入其他来源的记录 |
| `allocation` | 按 19,200 个有效监督步演练分配、拒收、恢复和调权。`finite_supply` 展示示范不足时各项任务的缺口 |

合成网格上的路径和评分样例只能用于检查规则。要把新分支用于实机训练，还需在游戏中核对画面、起点、动作效果和教师资格。

</details>

## 3. 安装与配置

### 准备游戏和存档

先按环境指南完成[安装与配置](isaac-env.md#2-安装与配置)和[准备游戏和存档](isaac-env.md#3-准备游戏和存档)。实机预训练使用以下[默认配置](../isaacvision.toml)：

| 配置节 | 要求 |
|---|---|
| `[display]` | `width = 854`、`height = 480`、`max_render_scale = 1`、`hide_minimap = true` |
| `[runtime]` | `control = "mod"` |
| `[pretrain]` | `mode = "smoke"`。`recipe` 和 `seed` 与生成任务清单时一致 |

首次使用请先[验证动作](isaac-env.md#首次启动前验证动作)。已有匹配当前环境、显示设置和存档基准的 854×480 动作报告时，可以直接复用。

教师交接时需要同时运行三个[隔离实例](isaac-env.md#7-多实例并行运行)。请为三份游戏副本和三个 Wine 前缀预留磁盘空间。

<details>
<summary>环境升级后，如何保留旧报告并指定新报告？</summary>

动作报告会核对环境代码、公开观测、渲染设置和存档基准。原报告不再匹配时，用一个未占用的文件名[重新验证](isaac-env.md#动作验证)：

```sh
REPORT="$PWD/runs/actions-pretraining-854x480.json"
uv run --locked python -m isaacvision.gym.diagnostics.compare --output "$REPORT"
```

看到 `721 verified actions:` 和报告路径后，在源码根目录的 `isaacvision.local.toml` 中更新 `[paths]` 下的 `action_report`：

```toml
[paths]
action_report = "runs/actions-pretraining-854x480.json"
```

如果已有 `[paths]`，只需合并这个键。也可以在后续命令中用 `--action-report "$REPORT"` 指定报告。例如，[核对实机起点](#核对实机起点)时运行：

```sh
uv run --locked python -m isaacvision.pretrain --action-report "$REPORT" \
  rebuild --sources "$SOURCES"
```

</details>

### 准备训练环境

已有可用的 IsaacEnv 时，可以直接[核对实机起点](#核对实机起点)和[选择程序教师](#选择程序教师)。从 `check` 开始才需要 PyTorch 和 GPU。计划训练时，建议先检查以下条件：

| 项目 | 默认配置下的要求 |
|---|---|
| 系统 | Linux ARM64（`aarch64`），glibc ≥ 2.28。能读取 Linux 内存压力统计（PSI），可使用本机回环网络 |
| Python 与 PyTorch | Python 3.12，`torch==2.14.0+cu130` |
| GPU | 空闲的 NVIDIA GPU，支持 CUDA 13.0 和原生 BF16 |
| 内存 | 运行前至少 48 GiB 可用，允许的占用增量为 40 GiB |
| 共享内存 | `/dev/shm` 要容纳帧池、预览和 256 MiB 余量，合计约 4.94 GiB，建议至少留 5 GiB |
| 磁盘 | 除游戏实例所需空间外，运行记录和模型共用 6 GiB 配额。两个目录所在的文件系统各需至少 7 GiB 可用空间 |

```sh
uname -m
getconf GNU_LIBC_VERSION
free -h
cat /proc/pressure/memory
df -h /dev/shm .
nvidia-smi
```

如果模型和运行记录存放在其他磁盘，请用 `df -h` 分别检查相应目录。确认资源可用后，安装训练依赖。已有项目虚拟环境使用其他 Python 版本时，`uv sync` 会重建它。

```sh
uv sync --locked --python 3.12 --extra training
```

<details>
<summary>检查 PyTorch 版本和 GPU 的 BF16 支持</summary>

```sh
uv run --locked --python 3.12 --extra training python -c '
import torch
print(torch.__version__, torch.version.cuda)
assert torch.__version__ == "2.14.0+cu130"
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
print(torch.cuda.get_device_name())
'
```

第一行应显示 `2.14.0+cu130 13.0`，第二行是 GPU 名称。若检查失败，请先核对平台、Python 版本和驱动。

</details>

### 设置运行目录和模型目录

运行记录默认写入 `runs/pretraining`（`output_dir`），权重默认写入 `runs/checkpoints`（`model_dir`）。

使用共享模型存储时，请在 `isaacvision.local.toml` 的 `[pretrain]` 中指定自己可写的私有目录，例如：

```toml
[pretrain]
model_dir = "/path/to/your/model-directory"
```

两个目录不能互相包含。请避开游戏安装目录、存档目录、云同步目录、临时实例目录和符号链接。可自动识别的个人数据位置见[存档隔离与安全说明](isaac-env.md#8-存档隔离与安全说明)。

- **配置文件**：TOML 中的相对路径以声明该键的文件所在目录为起点。用 `--config "$CONFIG"` 指定其他覆盖文件时，它会替代 `isaacvision.local.toml`。
- **命令行**：`--config` 和 `--action-report` 都放在 `isaacvision.pretrain` 之后、子命令之前。命令行中的相对路径从当前工作目录解析。
- **Python 接口**：用 `from isaacvision.config import load_config` 导入配置入口。调用 `cfg = load_config()` 后，通过 `cfg.pretrain` 读取预训练设置。创建环境时可用 [`open_game(config=cfg)`](isaac-env.md#创建和关闭环境) 复用这份配置。

<details>
<summary>其他常用的预训练设置</summary>

以下键均位于 `[pretrain]`。请在开始运行前完成调整。

| 设置 | 默认值和用途 |
|---|---|
| `producers`、`pool_frames`、`queue_timeout` | 2 个教师实例，帧池可存放 4,096 张原图，队列等待上限为 120 秒。预览模型另用 1 个实例 |
| `microbatch`、`history`、`auxiliary_slots` | 每个微批 2 个窗口，累积 8 个窗口更新一次。每个目标最多看最近 16 步，不足时在左侧补齐。辅助记录有 4 个位置 |
| `learning_rate`、`warmup`、`end_fraction`、`clip_norm` | 峰值学习率为 0.0003，预热比例为 0.05，随后按余弦曲线衰减至峰值的 10%。梯度范数上限为 1。末步学习率必须为正，参数没有变化的更新不会提交 |
| `memory_gib`、`disk_gib` | 内存和磁盘配额分别为 40 GiB 和 6 GiB。启动时还需额外留出 8 GiB 内存和 1 GiB 磁盘空间 |
| `port`、`preview_fps`、`preview_width`、`stale_seconds` | 自动分配本机端口。网页每路最多 6 帧/秒，宽 427 像素，超过 2 秒的画面失效。缩图只用于网页预览 |

</details>

## 4. 实机起点与程序教师

以下命令使用同一份 `smoke` 来源清单、只读存档基准、动作报告和代码。每条命令成功退出后再执行下一条。需要查看原图时，请在采集前选择[保留原始画面](#保留原始画面)。

### 核对实机起点

`rebuild` 在两个独立实例中构造相同的任务，检查双方看到的起点是否一致。使用[检查配方](#先检查配方)时设置的 `SOURCES`：

```sh
uv run --locked python -m isaacvision.pretrain rebuild --sources "$SOURCES"
```

默认检查四组任务，每组取前两对开发起点。成功时显示 `通过 8 对起点核验：` 和 `starts/reconstruction.json` 的路径。

- **只复现一项**：将 `TRIAL` 设为 `development.json` 中的任务标识，在命令末尾加 `--trial "$TRIAL"`。
- **起点不一致**：查看 `reconstruction.json` 中的 `failure` 和该对起点两侧的 `summary`。请保留失败记录和原来的起点。

场景布置只在受控的准备阶段开放，准备结束后即锁定。准备动作和起点核验记录不参与训练。

### 选择程序教师

**选拔。** 使用[检查配方](#先检查配方)时设置的 `SOURCES`，让两名候选教师在 16 个来源组上完成 36 对比较。程序按目标和画面中可见的条件分组，同组内每比较一对就交换一次出场顺序。

```sh
uv run --locked python -m isaacvision.pretrain compare selection \
  --sources "$SOURCES"
```

**确认。** 把终端 `教师比较：` 后的完整目录填入 `TEACHERS`。在另外 16 个来源组上完成 36 对比较，检查原来的选择是否仍然合格。

```sh
TEACHERS="/path/to/comparison"
uv run --locked python -m isaacvision.pretrain compare confirmation \
  --directory "$TEACHERS" --sources "$SOURCES"
```

**交接。** 两名教师在另外 8 个来源组上再次操作。第三个实例为每类任务各做一次成功对照和一次超时对照。

```sh
uv run --locked python -m isaacvision.pretrain compare handoff \
  --directory "$TEACHERS" --sources "$SOURCES"
```

**复算。** 从前三轮的本地记录逐步核对教师建议、动作回执、得分和教师表。这一步无需启动游戏。

```sh
uv run --locked python -m isaacvision.pretrain compare audit \
  --directory "$TEACHERS" --sources "$SOURCES"
```

`audit` 成功时，最后一行 JSON 给出教师表的 `sha256` 和各分组的主选教师 `selected`。**比较记录只用于选择教师和排错。** 训练时，教师会在新的起点上重新示范。

<details>
<summary>如何查看每一对的成绩和教师选择依据？</summary>

打开 `$TEACHERS` 下的 `selection`、`confirmation` 或 `handoff` 目录。`matches.json` 按出场顺序保存每对成绩。例如，第一对的 `pairs[0].sides` 对应 `00-0.json` 和 `00-1.json`。

`attempts` 汇总出场次数、成功次数和结果未知的次数，交接轮还计入第三路对照。中断时，`pending` 列出当前任务和已出场的候选。未完成整对复核的尝试计为未知，失败和未知都保留在完成率的分母中。

| `table.json` 中的 `report` 字段 | 如何解读 |
|---|---|
| `groups`、`starts` | 查看 16 个可见条件分组及各起点的胜平负、完成率、误触、恢复和耗时 |
| `scenarios`、`confirmation` | 逐个留出完整来源组，比较固定教师和按可见条件选人的表现。确认轮还给出独立来源上的配对差值 |
| `selected`、`backups`、`gaps` | 查看主选、合格备选和缺口。每组主选都要在该组全部起点上成功并通过核验。结果只适用于已核验的局面 |

</details>

## 5. 训练与评测

### 运行一次有限训练

请先[准备训练环境](#准备训练环境)，沿用[教师比较](#选择程序教师)中的 `TEACHERS` 和 `SOURCES`。每条命令只运行一个阶段，成功退出后再执行下一条。运行期间可以[查看训练网页](#查看训练网页)。

> **整次运行限时 30 分钟。** 从 `check` 创建运行记录到 `evaluate` 结束，命令之间的等待和暂停也计入时限。期间请勿重启系统或更改依赖、源码、路径和配置。

**第一步：检查训练和恢复。** `check` 复算教师交接记录，用合成画面检查帧池读写、参数更新、断点恢复以及模型是否只使用决策时已知的信息。检查结束后恢复初始参数、优化器和随机状态。

```sh
uv run --locked --python 3.12 --extra training python -m isaacvision.pretrain check \
  --teachers "$TEACHERS" --sources "$SOURCES"
```

**第二步：筛查教师。** `check` 成功后，把 `Run:` 后的完整目录填入 `RUN`。后续命令都使用这个目录。

```sh
RUN="/path/to/run"
uv run --locked --python 3.12 --extra training python -m isaacvision.pretrain screen \
  --run "$RUN"
```

`screen` 在新起点上做 32 对比较，复核各组主选教师的资格。结果写入 `$RUN/screen/teachers.json` 和 `$RUN/screen/result.json`。筛查记录不参与训练。

**第三步：训练模型。** 下面的命令一次完成训练。如需验证断点恢复，请跳过这条命令，直接按[暂停与恢复](#暂停与恢复)操作。**同一次运行只能选择一种方式。**

```sh
uv run --locked --python 3.12 --extra training python -m isaacvision.pretrain train \
  --run "$RUN"
```

两种方式都为四组任务各采集 6 段示范。每段的来源、目标、按键回执和完成情况全部通过核验后，才会用于训练。第 12 次更新完成后，程序用另外 4 段示范检查模型，再退出。接下来可以[比较训练前后的表现](#比较训练前后的表现)。

### 暂停与恢复

完成 `check` 和 `screen` 后，在源码根目录运行：

```sh
uv run --locked --python 3.12 --extra training python -m isaacvision.pretrain train \
  --run "$RUN" --pause
```

程序采集首批 4 段示范，完成 2 次更新，保存断点并退出。确认 `$RUN/pause/result.json` 中的 `passed` 为 `true` 后，运行：

```sh
uv run --locked --python 3.12 --extra training python -m isaacvision.pretrain train \
  --run "$RUN" --resume
```

程序核对暂停记录，重建帧池，从第 3 次更新继续到第 12 次。可在 `$RUN/resume/restored.json` 中核对恢复的步号。

`--resume` 只接受同一次运行中由 `--pause` 完整保存的暂停点。一次完成训练时也会写入第 2 步检查点，供程序核验用。异常中止的阶段无法从中途继续。

### 比较训练前后的表现

```sh
uv run --locked --python 3.12 --extra training python -m isaacvision.pretrain evaluate \
  --run "$RUN"
```

`evaluate` 使用 16 个新的起点条件。每对先让初始模型操作，再让短训后的模型从相同起点独立操作。模型根据自己上一步操作后的新画面继续决策，这就是**闭环评测**。

1. 打开 `$RUN/evaluate/result.json`，在 `data.scenes` 中按任务查看 `pairs` 和独立来源数 `sources`。
2. 分别用 `initial.successes` 和 `short_train.successes` 除以该任务的 `pairs`，比较完成率。
3. 查看各模型的 `mistakes`、`failures`、`stops` 和 `released_segments`，检查误触、失败原因、停止原因和松键情况。

要看某一对，打开 `$RUN/evaluate/pair-*.json`。`outcome` 为 `tie` 时，两边可能都成功，也可能都失败。请同时查看两边的 `score.success`。

### 训练数据与运行上限

| 用途 | 段数 | 如何使用 |
|---|---|---|
| 教师筛查 | 64 | 32 对，每对两名教师 |
| 训练示范 | 24 | 每组 6 段，用于更新模型 |
| 独立排错和网页预览 | 各 4 | 分别检查示范上的损失和模型实际操作，均不计入训练或闭环成绩 |
| 配对评测 | 32 | 16 对，每对分别使用初始和短训权重 |

整次运行最多 **128 段、12,288 个任务步、64 次优化器调用**，每段最多 96 步。正常完成时调用优化器 17 次：合成检查 4 次、首批真实示范的参考更新 1 次、实际训练 12 次。参考更新后立即还原参数和优化器。

[预训练程序](../isaacvision/pretrain/)用 AdamW 更新 [WorldToken N1](../isaacvision/models/worldtoken/)，采用 BF16 混合精度和 FP32 主参数。交叉熵按有效目标步数归一化，同一原始时刻最多参与 4 次损失计算。

派发任务时先预留整段容量。筛查、示范、预览和评测都依据核实过的动作回执结算。准备动作单列为 `setup`。任务失败、评分未通过或示范未被采用，已确认的交互仍计入预算；动作记录损坏或计数相互矛盾时，保留预约，按[中断记录](#运行中断后如何核对已经执行的步数)核对。

每段的末帧只用于检查最后一步的效果。发生换房或游戏自然结束的那一步有独立回执，计入交互次数，不能作为普通按键标签。

## 6. 训练进度与结果

### 查看训练网页

运行 `check`、`screen`、`train` 或 `evaluate` 时，终端会显示 `Dashboard: http://127.0.0.1:端口`。

在同一台机器的浏览器中打开这个地址。网页只读，命令退出时服务关闭。下一条命令的端口可能不同。

| 页面区域 | 查看什么 |
|---|---|
| 训练总览 | 当前阶段、心跳、累计用量、训练速度、等待时间和告警。优化器调用次数包含合成检查和参考更新 |
| 实时画面 | 点击放大，核对目标、动作、回执、快照步号和帧龄。动作 `0` 表示松开全部按键，开场时还没有回执 |
| 已提交训练更新 | 在优化步和墙钟时间之间切换横轴，查看真实训练更新的损失和按下、松开按键的 F1 分数 |
| 目标分布与独立评测 | 按场景比较有效步数、去重步数和目标占比。另查看独立闭环评测的完成次数、误触和停止情况 |

`--pause` 采集首批示范时只有教师画面。`--resume` 或一次完成训练的混合阶段，默认可以同时看到两名教师和一个独立的预览模型。模型在每个新任务开始时加载已发布的快照，依次使用第 2、4、6、8 步的权重。

网页按需传送画面。浏览器接收较慢时可能跳过预览帧。看不到画面时，请先查看该路是否正在等待任务、画面已过期、连接已断开或任务已结束。

### 查找运行记录和模型权重

每个阶段成功结束后，终端最后一行 JSON 给出阶段、运行号、摘要、耗时、本阶段用量 `counts` 和累计用量 `totals`。

| 位置 | 内容 |
|---|---|
| `$RUN` | `check`、`screen`、`train` 和 `evaluate` 各有一个子目录。分两次训练时，`train` 换成 `pause` 和 `resume` |
| 各阶段的 `result.json` | 本阶段结果、文件摘要和前一阶段的摘要。`passed` 表示该阶段通过核验，任务完成率见[配对评测](#比较训练前后的表现) |
| 各阶段的 `progress.json` | 阶段结束时的网页状态 |
| `model_dir` 下与 `$RUN` 同名的目录 | `actors/00.pt` 和 `actors/12.pt` 分别是初始和短训后的推理权重。`train-02.pt` 和 `train-12.pt` 还保存优化器、随机状态、配额和训练进度 |

请成对保留运行目录和模型目录。不要编辑记录或从其他运行复制检查点。

### 计算训练速度

下面的示例读取恢复阶段新增的监督步数和提交的更新数，再按这个阶段的总耗时计算速度。一次完成训练时，把路径中的 `resume` 换成 `train`。

```sh
uv run --locked python - "$RUN/resume/result.json" <<'PY'
import json
import sys
from pathlib import Path

from isaacvision.pretrain.runtime.measurements import rates

result = json.loads(Path(sys.argv[1]).read_bytes())
assert result["passed"] and result["data"]["cursor"]["step"] == 12
measurements = result["data"]["measurements"]
print(
    "去重步、总目标步、提交更新：",
    measurements["unique"], measurements["targets"], measurements["updates"],
)
print("每秒：", rates(measurements, result["seconds"]))
print("训练、至少两名教师和预览模型同时运行的秒数：", measurements["live_overlap_seconds"])
PY
```

恢复阶段应新增 10 次更新，一次完成训练时为 12 次。`unique` 对同一时刻只计一次，`targets` 包含重复用于训练的目标步。

<details>
<summary>如何从一次更新找到对应的示范？</summary>

1. 打开 `commit-*.json`，在 `windows` 中找到任务 `key` 和目标步范围 `[start, stop)`。
2. 在 `episodes` 中查看该任务所属阶段、轨迹和审批摘要，对照相应目录下的 `<key>.json`、`<key>.approval.json` 和 `<key>.worker.json`。
3. 打开同一步的 `update-*.json`，查看损失、梯度、参数变化和耗时。

训练使用共享内存中的原图。帧池在读取结束后回收对应位置，正常训练不会把整套 RGB 画面写入磁盘。

</details>

## 7. 复算与排错

### 保留原始画面

想从原图检查起点或教师决策时，在 `rebuild`、`compare selection`、`compare confirmation` 或 `compare handoff` 命令末尾加 `--retain-frames`。例如：

```sh
uv run --locked python -m isaacvision.pretrain rebuild \
  --sources "$SOURCES" --retain-frames
```

该选项只对本次命令生效。程序保存原生 PNG，重新读取画面，核对 HUD 和需要定位的物体。每轮各实例均分 `pretrain.disk_gib` 指定的 PNG 配额。请另外为回执和临时目录留出空间。

默认只保留记录和必要的故障现场。`compare audit` 只读已有文件，筛查、训练和评测也不接受 `--retain-frames`。

### 按反馈复算结果

`rescore` 是开发者排查评分问题的只读工具。它用当前评分代码复算一段本地轨迹，不启动游戏、不改写证据，也不会改变训练资格。请沿用采集时的配置和 `SOURCES`，包括与记录一致的[存档基准摘要](isaac-env.md#导入全成就存档)。

下面以选拔轮第一对中先出场的教师为例，从 `matches.json` 读取对应的 SHA-256，再复算该段得分：

```sh
TRACE="$TEACHERS/selection/00-0.json"
CHECKSUM=$(uv run --locked python -c '
import json
import sys
from pathlib import Path

ledger = json.loads(Path(sys.argv[1]).read_bytes())
print(ledger["pairs"][0]["sides"][0]["sha256"])
' "$TEACHERS/selection/matches.json")
uv run --locked python -m isaacvision.pretrain rescore "$TRACE" \
  --sources "$SOURCES" --sha256 "$CHECKSUM"
```

命令先核对指定的摘要、起点、动作字典、目标就绪时间、决策画面、建议按键、实际发送的按键和游戏回执。轨迹须有原评分和至少一步带后继画面的普通回执。只有换房或自然终止回执的轨迹无法单独复算。

- **评分一致**：退出码为 `0`，标准输出是评分 JSON。任务本身失败也可能复算一致。
- **评分不同**：退出码为 `1`，标准输出为空。标准错误中的 JSON 报告包含原评分 `stored`、复算评分 `recomputed` 和逐字段差异 `differences`。
- **输入错误**：摘要不符、回执损坏或缺少原评分时，命令报错退出，不生成评分差异报告。

例如，`differences` 中的 `"/events/1/step": {"stored": 15, "recomputed": 16}` 表示第二个事件的步号从原记录的 15 变成了复算的 16。路径采用 JSON Pointer，数组下标从 0 开始。字段只在一侧存在时只显示该侧，显式的 `null` 会保留。

**如何读评分？**

- `success`、`reason`、`timeout`：任务是否成功、判定原因、是否超时。
- `completed`：从准备结束后的第一个任务步开始计数，表示完成任务的步号。未完成时为 `null`。
- `mistakes`、`recovery`、`events`：误触次数、恢复情况和逐步事件。

| 任务 | 如何核对游戏反馈 |
|---|---|
| 定向拾取与绕行 | 查看 `events` 中的接触、拾取事件和同帧计数变化。`reason` 为 `wrong_pickup` 表示拿错物品 |
| 金箱子 | 是否接触箱子，钥匙状态和开箱结果是否一致。`open` 事件可包含原箱变成的 `pedestal`，重复通知只计一次。没有开箱手段时检查无效尝试和主动撤离 |
| Ctrl 操作 | 按下、持续按住、切换主动道具或卡牌落地、松开和恢复。长按效果以游戏反馈为准 |
| 单目标移动射击 | 是否同时移动和射击、发生位移、生成泪弹、命中并降低目标生命值。另查受伤和恢复情况 |

**例如，如何排查绕行失败？**

1. 在 `matches.json` 中找到 `score.reason` 为 `no_pickup` 或 `no_contact` 的一侧，按起点和出场顺序打开对应文件。
2. 查看 `snapshots[0]` 中的物品和障碍，对照 `decisions` 中的建议与 `records` 中的回执。
3. 用 `info.received` 核对完整按键组合。`info.state.queried` 表示游戏查询了哪些方向，`info.state.received` 只包含其中处于按下状态的方向。

### 核对结果和排错

| 提示或现象 | 处理方法 |
|---|---|
| 提示 `full mode supports offline inspection only` | 将 `[pretrain]` 的 `mode` 设为 `"smoke"`，使用[实机任务清单](#先检查配方) |
| 启动时拒绝动作报告 | 核对控制方式、分辨率、小地图模式和存档基准。环境变更后用新文件名[重新验证动作](isaac-env.md#动作验证) |
| 来源清单与配置不符 | 核对 `recipe`、`seed` 和场景设置。更换配方或种子后，用 `inspect --profile smoke` 生成新清单 |
| `rescore` 提示 `foreign recipe or source` | 核对配方和来源清单是否与采集时一致 |
| `rescore` 提示 `foreign action table, baseline or goal` | 核对动作字典、`[admission]` 中的 `baseline_sha256` 和公开目标是否与采集时一致 |
| 教师表缺失或过期 | 用原来的来源清单运行 `compare audit`，查看首个错误。动作报告、配方、来源、教师或评分实现改变后，从 `compare selection` 新建比较目录 |
| 实例启动超时或断开 | 查看终端中的首个错误，再查教师比较的 `matches.json` 或训练阶段的 `failure.json`。必要时查看对应的 `*.fault.json` |
| 资源不足或队列超时 | 查看 `resources-*.json` 和 `failure.json`。确认实例已经退出、共享内存和 GPU 已释放，再[检查可用资源](#准备训练环境) |
| 需要停止训练 | 计划暂停时使用 [`--pause`](#暂停与恢复)。紧急停止前台命令时按一次 `Ctrl+C`，等待清理结束 |
| 恢复被拒绝 | 检查是否从完整的暂停点恢复、是否已尝试过该阶段、是否超时或重启过系统。程序还会核对模型、配置、依赖、预训练代码和网页资源。保留失败目录，勿删改记录或混用不同版本的结果 |

**多个实例共用启动时限。** 同一阶段的实例逐个冷启动，共用 `[timeouts]` 的 `startup`，默认 150 秒。训练时还包括独立预览实例和模型的初始化。全部实例就绪并通过隔离检查后，才开始处理任务和计算队列空闲时间。某个实例启动失败，整组停止，不会自动补开。

### 运行中断后，如何核对已经执行的步数？

查看发生中断的阶段目录中的 `failure.json`：

| 字段 | 含义 |
|---|---|
| `totals.steps` | 已结算的任务步数 |
| `interactions.unsettled_confirmed_steps` | 尚未结算、但已有原生回执的步数 |
| `interactions.known_steps_lower_bound` | 上述两项之和，即累计已知步数的下界 |
| `interactions.pending_reserved_steps` | 为待结算任务预留的容量，不能计作已执行的步数或成功成绩 |
| `interactions.unconfirmed_steps_upper_bound` | 已知下界之外，仍可能执行过的任务步数上限 |

逐项查看 `interactions.pending`。`unverified_result: true` 表示工作进程返回了结果，但主管未完成核验或已拒绝该结果。此时不会脱离回执摘要去采信同名轨迹文件，仍可依据独立的故障日志核对步数。

同一任务既有可核实的完整轨迹，又有故障日志时，程序分别核对两份证据。若日志只记录了开头几步且与完整轨迹一致，采用完整轨迹。若回执、对应画面相互矛盾，或日志确认了更多动作，`evidence_conflict` 会保留两份证据的文件名、摘要和各自确认的步数，只有从开头连续一致的回执计入下界。

例如，一段最多 96 步，完整轨迹有 2 步，故障日志有 3 步且前 2 步一致：该段保留预约，已知下界增加 2 步，未确认步数上限为 94。核对结果只用于排查，不会自动补跑、结算或授予训练资格。
