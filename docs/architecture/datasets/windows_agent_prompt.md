# Windows 玩家采集任务书

在 Windows、Steam 和真实游戏上完成玩家端训练采集、单帧重放适配与实机验收。目标是让玩家帧通过同一套离线标注和认证后，与 Linux 受控帧合库。**目前 Windows 原生采集与重放、逐尺寸认证和真实合库均未验收。** 交接包为 `iv-tools-v79.zip`；Linux 受控配方 `iv-plans-v45-candidates.tar.zst`（`*-v45`）仅用于 Linux 端核对。

## 1. 范围与授权

- 只改 `capture/`、`isaacvision/capture/`、`tests/test_capture_*` 和 Windows 使用说明。共用数据集、协议、schema、诊断任务和标签体系保持不变。接口有冲突先列出差异协商。不提交、不推送、不改个人存档、不覆盖已有安装。
- 仅支持已核验的 Steam Repentance v1.7.9b.J835 单人、非贪婪模式。多人、联机或无法确认单人时停止采集。机制只查对应版本百科或本地反编译源码。
- 保留安装、卸载、更新、实时查看、回看、HEVC 和无损诊断。现有本地存储与玩家协议边界不变。训练模式须先说明采集内容、用途、存储与性能成本，取得明确同意。叠加层确认仅供诊断，无法证明画面干净时禁止训练。
- 不录桌面、按键、音频、个人路径、无关日志和存档内容，不转储无关内存，不分发游戏文件。未经单独授权不得上传原包、录像或个人数据。

## 2. 一次呈现要保存什么

| 内容 | 实现要求 |
|---|---|
| 原图 | 保留玩家原生窗口和完整交换缓冲，含原生 HUD 与文字。保存实际宽高、无损自下而上 BGRA8、`HudOffset`、Boss 条位置及配置证据。初始校准用 `HudOffset=1.0000` 和现有 16:9 容差。 |
| 模型输入 | 离线按 `iv480-area-v1` 将完整帧转为 854×480（模型整帧），不改变玩家窗口，不在包内重复存图。用缩放前的实际客户区宽高计算 [HUD 区域与槽位](../hud/layout.md)。每种原生尺寸单独认证，未认证尺寸仅供诊断。 |
| 同帧绑定 | 在同一渲染提交处用私有唯一令牌关联最终像素、同刻观测、指令和资源。令牌不进画面。允许丢帧留空洞；禁止跨进程、跨局、复用令牌或凭时间戳、回调次数、更新号及日志区间配对。 |
| 重放快照 | 保存帧初态、缓冲与纹理、帧缓冲初值、着色器与参数、视口、混合、模板、深度状态、绘制顺序、图元归属、后处理和最终目标。静态资源本地按内容去重，动态增量须可隔离还原。 |

外部上下文仅允许 `screen_playable`、`boss_hp_on_bottom`、`player_character_id`。直显文字回填和离线候选遵循 [source.py](../../../isaacvision/dataset/source.py) 的白名单与类型，缺失值保持未知。角色与子体归属、状态、飞行、护盾、蓄力条、触点、朝向、动作阶段和门、入口、交互状态只凭单帧可见像素与已认证模板判定。不得以隐藏身份、价格内部码、历史、计时器、速度、输入、隐藏动画名或帧号、内部标志、相邻帧补标。

## 3. 原包和重放

1. 每片段交付 `iv-source/1`，保持 `pending`、`training_eligible=false`。用 `verify_source` 和 `iter_source` 核验封装、字段、路径、摘要与禁用字段。IVT1 仅兼容诊断，旧诊断包不能改标志、转码或补标签升级。
2. 按 [replay.py](../../../isaacvision/dataset/replay.py) 显式注册本地后端。从快照创建干净上下文，不推进游戏逻辑。支持原样重放、对象组透明消融和图元候选替换，保持层序与其余状态，返回原生 BGRA8 和稳定的图元、来源映射。无法隔离或证明时抛出 `ReplayError`，保留最小复现，禁止用截图代替重放。
3. 独立恢复并标注两次。原样重放逐字节等于捕获像素；两次清单、操作记录、标签、叶结论和拒收三元组须一致。消融要求最终 RGB 至少相差 1 LSB。候选缺失、不完整、歧义或零匹配须拒绝，不得改用 `UNK`。禁止人工改标、伪标签和包内自证。

## 4. 认证与合库

v79 工具包早于动态裁剪。两端须使用相同的 `hud-anchors-v1` 实现及 [`configs/hud/layout.json`](../../../configs/hud/layout.json)（`hud-logical-v1`），核实游戏客户区、帧缓冲、缩放设置与视口。`480p-v1` 仅为 `subject` 的稳定前缀。原生消融用 `native_hud_box(width, height, ...)`，模型像素校验用 `hud_crop_index(..., native_size=(width, height))`。`ReleasePolicy.project(uid, tasks)` 先经父任务确认物理槽位和选择器；发布、合库与读取由共享索引按封存父帧尺寸重新定位。缺少原生尺寸与原生框的旧 A 索引须重新生成。

先在本机独立核验游戏和资源哈希、渲染管线、模板、候选、消融、观察、语义与覆盖。使用 [views.py](../../../isaacvision/dataset/views.py)、[room_supervision.py](../../../isaacvision/dataset/room_supervision.py) 和 [index.py](../../../isaacvision/dataset/index.py) 的共用规则。共用覆盖不设动态中间态下限，`door_transition` 只作审计计数。Linux 正式试采 `pilot` 为 1,820 个位置；其地址、阈值、候选数、校准、构图范围、定向控制（如 `--profile impact-check`）、场景序号和像素指纹均不可直接移用，也不构成 Windows 规则。

| 绑定对象 | 字段顺序 |
|---|---|
| `ScopedPolicies` 的认证域 | `origin, environment_sha256, backend_id, backend_version, width, height` |
| `ReplayRegistry` 注册键 | `backend_id, backend_version, environment_sha256, origin, width, height` |
| 接收端独立批准的 `trusted_exports` | `release_pin, origin, backend_id, backend_version, environment_sha256, width, height` |

- 每域单独绑定 `ReleasePolicy`、注册表、拒收审批、必需父帧、校验、投影与认证。禁止按来源、UID、后端或分辨率回退。拒绝重复、缺失、多余或跨域授权。
- 两端 `semantics_sha256` 和有序 `tasks` 须一致；`TG-1-SCREEN` 单独注册，不放入任务元组，禁止空标签占位。排除房型 23、25、26 和 `greed_exit` 门。定向样本不进入训练或合库。每个 E 须同帧通过独立几何、门与入口、世界校验并带 `loss_mask`。
- [发布与合库入口](../../../isaacvision/dataset/__main__.py) 仅由可信本机 Python 调用者显式传入策略。核对发布 pin、原包、重投影、分区隔离和冲突。包内 JSON、生产者自批、合成测试、诊断报告和占位 `certify` 均不能授权。

## 5. 验收和交付

在仓库根目录、独立 Windows Python 3.13 虚拟环境中运行：

```powershell
python -m pip install -r capture/requirements.txt pillow==13.0.0 lupa==2.9
python -m unittest discover -s tests -p "test_dataset_*.py"
python -m unittest discover -s tests -p "test_capture_*.py"
```

| 验收项 | 必测内容 |
|---|---|
| 平台和兼容性 | 普通权限下的硬链接、目录联接、策略隔离、合库；旧诊断、安装与恢复、前台暂停、控制台、叠加层、配额和旧版回看。 |
| 实机与硬件 | 原生 854×480、正常大窗口（优先 1920×1080）、奇数宽度。换局、续局、换房、HUD、遮挡、多身体边界、门稳定与过渡、沙漏副槽、头身联合消融、D 裁剪及原生 `foot_point` 证明。 |
| 显著视觉变化 | 核验举物遮脸、光束、爆破、玩家巨化、像素化和敌人轮廓变化。超级乞丐合成时须区分同一逻辑更新的不同呈现；已证实不可操作时仅输出 `screen.playable=false`，不将插画或不可见跟班标为房间实体。 |
| 视觉拒收 | 区分已认证的不可分 `UNK` 与候选不足 `FAIL`。缺资源或占位资源不得证明空场。活动炸弹 B/D 只框可见本体，保留贴图内引信；独立火花、粒子、光晕和阴影不入框，不产生落点影、身份或 D。另测无可见本体的空场。 |
| 故障恢复 | 注入错帧、错误观测、缺失资源、损坏块与快照、重复 ID、尺寸变化和写盘中断，确认拒收或安全恢复。 |
| 训练隔离 | 分别篡改 A 选择器、原生尺寸、原生框和模型框、D 裁剪参数，以及伪造 test/A 输入摘要并恢复同图 train/A。即使重算索引，也须在首批读取前及合库时阻断。 |

交付可复核的测试清单、兼容版本、跳过原因和无个人数据或游戏素材的合成故障样例。经授权后回传完整待审原包、环境与后端说明、语义和规则摘要、双重放、标注与拒收报告。只有独立认证通过后，才交付 `iv-dataset/1`、`manifest.json` 原始字节 SHA-256 和待接收端批准的七元组。未通过时保留原包、列明阻塞项，暂停发布和合库。
