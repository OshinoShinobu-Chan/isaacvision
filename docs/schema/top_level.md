# 多模型输出协议顶层设计

- 协议版本：`schema_version = "2.0"`。
- 机器定义：[schema/model_output.schema.json](../../schema/model_output.schema.json)。
- 目标游戏：《以撒的结合：忏悔》（Repentance）**v1.7.9b**，仅单人游戏；不包含《忏悔+》及其他版本。
- 独立契约版本（如 `ExternalContext.contract_version`、`TaskRequest.contract_version`）与 `schema_version` 相互独立，不写入最终输出。

## 目标与范围

- 最终输出是单帧自包含的可见信息，用于完整单人局内决策；后端负责时序、运动、轨迹、阵营风险、历史、药丸功能与地图。
- 覆盖完整单人局内可见范围不等于透视未知：被遮挡、出画、未显示或无法判断的内容不猜测，未知统一 `null`；保留已确认可见实例及其可靠几何。
- 第 2~8 类分别对应顶层字段，第 1 类仅做二元画面 gate。入口与模块职责不变。
- 只输出最终识别结果，不包含模型名称、裁剪区域、置信度、中间框选等运行过程信息或内部字段。
- `combat_effects.creeps[].mask` 是协议定义的可见像素输出，不是内部 mask 引用。
- 每帧完整输出当前状态，不使用 `*_change` 或跨帧缓存回填，对象消失即不再出现。
- 不输出未纳入识别范围的内容，如纯外观换装、房间背景主题、纯视觉粒子/临时特效、世界空间展示文字、游戏时间/记分/提示通知等。
- 根对象始终包含全部顶层字段。

## 核心约定

- 非游戏内画面或无法判断画面类型时，`screen.playable` 分别为 `false` 或 `null`，第 2~8 类统一为 `null`。
- 输入链路可前置拦截非游戏/不可操作画面，不送感知；若画面进入输出链路，仍须遵守上述 gate 与全 `null` 规则（见 [第 1 类](categories/01_global_screen.md)）。
- 除 `schema_version` 等协议元信息外，识别字段均可为 `null`，表示识别失败、不可见、无法判断或当前不适用。
- 不使用 `"unknown"` 字符串枚举；检测到实例但类型无法细分时保留实例并将类型字段置 `null`。
- `null` 与具体值严格区分：`false`=已确认否定，`0`=已确认数值 0，`[]`=已确认无该类实例，`{}`=结构存在且已识别。
- 根对象及每一类子对象使用 `additionalProperties: false`，列出的字段必须存在。
- 同一可见实例不得在多个大类或子类中重复输出。
- 除显式槽位/顺序字段外，数组顺序不承载语义。
- `screen.playable = true` 时为游戏内可操作画面，第 2~8 类按对应结构输出；某大类整体失败可为 `null`。

## 顶层字段

- 顶层字段：`schema_version`（固定 `"2.0"`）、`screen`、`hud`、`friendly_units`、`enemy_units`、`neutral_units`、`room`、`scene_objects`、`combat_effects`。
- 必填子结构、枚举与约束见机器 schema；各分类语义见对应分类文档，入口见 [文档索引](README.md)。
- 可见态与操作相关新增信息（如玩家/普通敌人/Boss/部件的 `foot_point`、`facing`、`action_phase`，`room.entrances[].state`、`interactables[].state`、`price.three_soul_icon`、粗类 `indicator` 与活动炸弹 `flashing` 等）仅描述单帧可见内容，其字段约束以对应分类文档与机器 schema 为准。

## 坐标与几何

- 所有坐标相对整张输入画面归一化到 `[0,1]`，原点左上角，x 向右、y 向下。
- `box` 为轴对齐可见范围 `{x_min,y_min,x_max,y_max}`，存在时四边为 `[0,1]` 内有限数值且满足 `x_min < x_max`、`y_min < y_max`（严格正面积）；`point` 为 `{x,y}`，存在时 `x`、`y` 为 `[0,1]` 内有限数值。
- 字段存在时必须给出完整具体数值，无法确定时整体为 `null`。

## 程序回填与视觉识别边界

运行时只保留既有直读白名单与 `ExternalValues` 三字段（`screen_playable`、`boss_hp_on_bottom`、`player_character_id`），不新增隐藏身份、内存、状态或跨帧历史直读；游戏实测中的 `IsPaused()`、`AreControlsEnabled()` 仅作离线筛选辅助，不是线上直读字段。

- **直读/程序回填白名单：** 直接显示文字不进行视觉识别，包括商店商品硬币钱数（`scene_objects.pedestal_items[].price.coins`）、基础资源数量（`hud.resources` 的 `coins`/`bombs`/`keys`）、角色专属计数数字（`soul_charges`/`blood_charges`/`poop_mana`）及额外生命计数文本（`hud.health.extra_lives`）；上述字段允许既有游戏直读或程序回填，未提供时为 `null`。`charge_mode` 由程序按 `item_id` 查本地 `ItemConfig`/`items.xml` 回填。主角色 ID 仅允许沿用既有白名单：`ExternalValues.player_character_id` 由 mod 直读主角色 `PlayerType`（0~40）；`player_units[].character_id` 的主身体值可由该外部字段或既有游戏直读回填，不得据此推断子身体、主副归属或其他隐藏身份。`player_units[].role`（`main`/`sub`）与子身体归属按可见证据确认，未知为 `null`。
- **仍须视觉识别（不得因文字/查表规则排除）：** 钥匙/炸弹金色状态与 Giga Bomb 图标，Tainted ??? 6 格粪便队列图标/高亮/括号，Tainted Isaac 被动槽图标/空槽灰点/选中括号与显示顺序，全部卡牌/符文/魂石/口袋主动道具类别与身份，药丸外观（`pill.color_id`/`pill.giant`），以及红心/魂心资源交易图标与数量。
- **HUD 血量与口袋：** `hud.health` 主血条按显示顺序输出最多 24 个心槽，双身体角色另以 `hud.health.secondary` 输出另一组有序心槽；暗显心槽不等于空，不将内部半心值或上限直接当图标数。`hud.pocket.slots` 固定 4 格（按显示顺序 `slot=0~3`），所有口袋物品类别与外观以可见内容识别。
- **额外 HUD 与主动道具：** `active_items[].extra_hud` 的条目与 `kind` 以可见图案及组合外观确认为准，不再仅凭 `item_id` 查表；组合状态（如美德之书叠层、彼列变体、当前骰子/储存物可见图案与合成袋计数）须按实际可见组合区分，未知为 `null`。主槽、副槽（`selected=false`）与口袋主动的充能字段均按当帧可见充能条：有刻度 `charge` 及同一充能条上的橙黄 `overcharge`（不是独立第二根），无刻度 `full`，无条/出画不可判三项 `null`；不得因副槽或复核帧偏移 0 左边缘无独立条而强制副槽 `null`，不由内部充能值补全。
- **Boss 石质血条：** `style=stone` 时 `fill=null`，当前/总波次 `wave_current`/`wave_total` 通过确定性可见数字图像模板识别，不新增游戏直读。
- **饰品身份与 Modeling Clay：** 饰品身份按可见证据确认，未知为 `null`；Modeling Clay 等外观变化只输出可见 `display_collectible_id` 与有证据支持的身份，真实饰品 ID 不变时不凭内部效果状态推断或回填隐藏身份。
- **角色专属与药丸/地图：** 角色专属 HUD 由 `player_character_id` 选择：18=Bethany `soul_charges`，36=Tainted Bethany `blood_charges`，25=Tainted ??? `poop`（便便计数 + 6 格效果队列），21=Tainted Isaac `passive_items`；其他角色或未知时不输出角色专属结构。前端药丸字段仅输出外观，不输出实际功能/效果及识别状态；药丸外观与功能的映射由后端维护；小地图/完整楼层地图亦由后端维护，前端不识别、不输出。
- **价格与交易：** 价格按可见图标输出，`price.three_soul_icon` 表示是否可见三魂心簇；不读取支付条件或交易历史。仅当已确认同帧视觉事实与既有主身份经认证规则能唯一推导出 `free_heart` 或付费 `soul_hearts=3` 时，才由程序填入对应 `kind`/数值；不得直接从角色身份或三魂心图标推断；未认证或无法唯一推导时保留 `price` 对象且 `kind`、`coins`/`hearts`/`soul_hearts` 为 `null`、`three_soul_icon=true`，不默认回退为付费三魂心。实际交易决策与历史归后端，未知为 `null`。
- **场景与可见状态：** `room.entrances`、可交互对象 `state`、玩家/普通敌人/Boss/部件的可见态及 `foot_point`/`facing`/`action_phase`、`bombs.flashing` 与 `combat_effects.indicators` 均为单帧可见信息；其中 `indicators` 只描述当前可见瞄准/追踪线或靶标，不推断前摇、阵营、危险，也不由此推断隐藏 AI、未来动作或来源；风险、时序与阵营判断由后端负责。
- 默认 HUD 开启，默认不显示游戏时间与记分；未识别内容不设字段。

## 自动标注与数据完整性

- 数据集按任务全量 100% 自动生成并校验；标签必须覆盖该任务声明的全部字段。
- 校验不完整（缺字段、校验失败或标注不通过）的样本整样本拒绝，不以部分标签、人工补标或跳字段方式进入训练。
- `null` 是经校验的合法输出值，不等于缺少标注；完整标签仍须显式给出并校验。
- 标注规范见 [自动标注](../architecture/automatic_labeling.md)，来源定义见 [label_sources.json](../architecture/label_sources.json)；完整单人局内决策覆盖与歧义降级见 [架构顶层设计](../architecture/top_level.md)。
