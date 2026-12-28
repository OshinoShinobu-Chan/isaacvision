# 识别项目与路由清单

配套[模型选型与训练计划](README.md)，阶段 `[A]`～`[F]` 见[架构总览](../top_level.md)。按[协议 2.0](../../../schema/model_output.schema.json)和[标签来源清单](../label_sources.json)归并 **277 条字段路径**，含坐标分量和程序回填项，不含固定版本号。下表为各类字段数，取值见[分类说明](../../schema/README.md)。

| 画面 | HUD | 友方 | 敌方 | 中立 | 房间 | 场景物件 | 战斗效果 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 66 | 22 | 39 | 5 | 31 | 57 | 56 |

## 1. 入口与固定 HUD

入口用 `screen_playable` 与同帧游戏画面、菜单、暂停等模板核对 `screen.playable`。仅确认 `true` 放行；`false` 或 `null` 时第 2～8 类全为 `null`，缺失信号不默认放行。

`[A]` 按[原生分辨率和区域锚点](../hud/layout.md)定位。下表的**图标头**与世界拾取物、商品共用；**模板**由程序匹配。`slot` 按显示位置编号。

| 输出位置 | 识别项目 | 处理方式 |
|---|---|---|
| `hud.health` | `visible`、`hearts[]` 的 `type` / `fill`、`eternal_heart`、`gold_heart`、`secondary`、`extra_lives` | 模板逐槽读心型和叠层。单条最多 24 槽；双条各最多 6 槽，暗显副条也读心槽和叠层。额外生命由程序回填。 |
| `hud.active_items[]` | `slot`、`selected`、`item_id`、主动道具共用项 | 图标头读已占用的主、副槽；`selected` 由主、副槽分别推导为真、假。 |
| `hud.pocket.slots[]` | `slot`、`present`、`kind`、`item_id`、`card_id`、`card_back`、`rune_back`、`pill` 的 `color_id` / `giant`、主动道具共用项 | 图标头逐格读固定 4 槽，保留空槽。后位卡牌和符文只报牌背；魂石和特殊口袋物品仍读具体 ID。药丸只报外观。 |
| `hud.held_items.trinkets[]` | `slot`、`trinket_id`、`golden`、`display_collectible_id` | 图标头分别认饰品和可见替换图标。无法确认真实饰品时不反推身份。 |
| `hud.resources` | `coins`、`bombs`、`keys`、`golden_key`、`golden_bomb`、`giga_bomb` | 数量回填，特殊图标用模板。Giga 覆盖金炸弹图标；角色 25 的炸弹三项全为 `null`。 |
| `hud.resources.character_specific` | `kind`、`soul_charges`、`blood_charges`、`poop_mana` | 由 `player_character_id` 选择 18 / 36 / 25 对应分支并回填计数，其他角色无此结构。 |
| `hud.resources.character_specific.poop_spell_slots[]` | `slot`、`spell`、`active`、`selected` | 角色 25：图标头读 6 格效果、高亮和选中括号。 |
| `hud.passive_items.slots[]` | `slot`、`present`、`collectible_id`、`selected` | 角色 21：程序按可见网格选 8 或 12 槽；图标头读图案、灰点和括号。空槽也可选中。 |
| `hud.boss_health_bar` | `visible`、`style`、`position`、`fill`、`wave_current`、`wave_total` | 按 `boss_hp_on_bottom` 选区，模板核对位置、样式，测填充长度。石条 `fill=null`，两项波次分别匹配同帧字形。 |

**主动道具共用项**（主、副槽及口袋主动）：

- 模板读可见充能条：有刻度时数已填充的格数 `charge` 和同条橙黄额外格数 `overcharge`，连续条判 `full`，无条或看不清时三项为 `null`。`charge_mode` 按 `item_id` 查静态表。
- 图标头按可见组合读 `extra_hud[]` 的 `kind`，再按类别填写 `count`、`active`、`icon_index` 中至多一项。图案索引仅用于 `d_infinity` 和 `hold`。

## 2. 世界目标与战斗效果

`[B]` 负责 19 类目标的可见 `box`。`[C]` 按下表送 `[D]` 局部网络的对应输出头。最后两行由 `[B]` 直达 `[F]`，不占粗类。

- **姿态**：落脚点 `foot_point`、八向 `facing`、动作相位 `action_phase`。悬浮或触点不可见时不猜落脚点。
- **敌人身份与状态**：`entity_type`、`variant`、`subtype`、`status_effects`。头顶互斥图标只读显示者，独立身体状态可共存。
- **拾取身份**：`kind`、`subtype`、`card_id`、`pill`（`color_id`、`giant`）、`trinket`（`trinket_id`、`golden`）。

| 输出头 | 粗类 | 输出位置 | 识别项目 |
|---|---|---|---|
| 图标与交易 | `pickup` | `scene_objects.pickups[]` | 拾取身份，包括地面可拾取炸弹。 |
| 图标与交易 | `pedestal_item` | `scene_objects.pedestal_items[]` | `item_id` 或 `pickup`（拾取身份），另读 `price`。裁剪保留可见底座和价签。 |
| 单位 | `player` | `friendly_units.player_units[]` | `character_id`、`role`、`state`、`flying`、`shielded`、`charge_bars[]`（`kind`、`state`）、姿态。多身体逐条输出。 |
| 单位 | `familiar` | `friendly_units.familiars[]` | `familiar_id`、`subtype`、`charge_state`；无姿态。 |
| 单位 | `enemy` | `enemy_units.normal_enemies[]` | 敌人身份与状态、`champion`、姿态。冰雕原身份不明时仍保留冻结状态。 |
| 单位 | `boss` | `enemy_units.bosses[]` | 敌人身份与状态、`boss_variant`、姿态；部件归入 `parts[]`。 |
| 单位 | `boss_part` | `enemy_units.bosses[].parts[]` | `part_type`、敌人身份与状态、姿态。`body_segment` 身份三项为 `null`。 |
| 单位 | `neutral` | `neutral_units[]` | `variant_id`；普通店主与 Dummy 同归 0。 |
| 场景物件 | `obstacle` | `scene_objects.obstacles[]` | `type`、`state`；只判适用的伸缩态。TNT 归此。 |
| 场景物件 | `mechanism` | `scene_objects.mechanisms[]` | `type`、`state`；读按压或激活外观。 |
| 场景物件 | `prop` | `scene_objects.props[]` | `type`；家具、摆件和矿车。 |
| 场景物件 | `interactable` | `scene_objects.interactables[]` | `variant_id`、`state`；静置、运行、停用或过渡。 |
| 场景物件 | `chest` | `scene_objects.chests[]` | `type`、`state`；已打开仍保留。 |
| 战斗效果 | `projectile` | `combat_effects.projectiles[]` | `kind`、`variant`；外观不可辨仍逐个保留框。 |
| 战斗效果 | `beam_or_melee` | `combat_effects.beams_and_melee[]` | `kind`、`variant`、`subtype`、`start`、`end`；只取可见段，无长轴时端点为空。 |
| 战斗效果 | `bomb` | `combat_effects.bombs[]` | `kind`、`flashing`；仅判当前加色亮帧。`box` 取最终可见本体紧框（含本体贴图中的引信，排除独立火花、粒子、背景光晕与常驻阴影）；火花不单标、不补全被遮挡本体、不得据火花推断 `flashing`。专家按实际输入的完整候选证明 `kind` 与当帧加色高亮，候选缺失拒收，不凭隐藏 ID 或计时器标注。 |
| 战斗效果 | `area_effect` | `combat_effects.area_effects[]` | `kind`、`center`；仅中心型效果读中心。 |
| 战斗效果 | `environmental_effect` | `combat_effects.environmental_effects[]` | `kind`；仅可引爆气云。 |
| 战斗效果 | `indicator` | `combat_effects.indicators[]` | `kind`、`start`、`end`；线段端点按可见方向排列，无向时按 `(x,y)` 字典序排列；靶标无端点。 |
| 直达 | — | `combat_effects.landing_shadows[]` | `box`；仅落点预警投影，不绑定本体。 |
| 直达 | — | `combat_effects.creeps[]` | `kind`、`box`、`mask`（`width`、`height`、`counts`）；原帧行优先 RLE。 |

**身份**：`role` 及子体身份只看可见证据。仅在确认 `role=main` 后，程序才可用既有主角色 ID 回填 `character_id`。

**价格**：图标头读普通 `kind`、`hearts`、`soul_hearts` 和独立的 `three_soul_icon`；`coins` 由程序回填。三魂心图标出现时，只有同帧证据与既有主身份经认证规则唯一确定支付方式，才由程序填 `free_heart` 或付费三魂心。否则保留 `three_soul_icon=true`，类别和数值全为 `null`。

## 3. 房间解析

`[E]` 使用完整原帧，独立输出第 6 类。训练走同一 `room` 路由，整帧输入、不裁剪。协议 2.0、6A/6B 和模型输出头不变。两类 E 都要求同帧独立 `TG-6A-GEOMETRY`、完整 `TG-6B-DOORS-ENTR` 与 `TG-B-WORLD` 通过。

- 完整 E（`subject=frame`）另须 `TG-6A-ROOM` 通过且几何一致，保留全部房间字段，`loss_mask` 中 `/room/room_type_id` 为 `true`。
- 辅助 E（`subject=room_geometry`）仅限 6A 命中两条已批准的 `AL-ROOM-04` 精确拒因之一且通过构图核验。省略房型字段与叶，掩码为 `false`。完整 6A 已通过时不生成辅助 E。
- 已入选的两类 E 都计房间结构和三路复用，分别报告；辅助 E 不计房型或房门过渡。训练域排除 `23`、`25/26` 和 `greed_exit` 门。详见[训练侧房型监督拆分](../automatic_labeling.md#31-训练侧房型监督拆分)。

| 输出位置 | 识别项目 | 处理方式 |
|---|---|---|
| `room` 全景 | `shape`、`room_type_id`、`water_current_direction` | 全图分类。水流只判无、上、下、左、右，无法判断为 `null`。 |
| `room` 地板 | `floor_box`、`floor_outline` | 分割地板与视口的交集，取紧框及顺时针轮廓。 |
| `room.doors[]` | `slot`、`type`、`state`、`box` | 中心点预测头定位已显现门；结合可见墙边布局定槽位。 |
| `room.entrances[]` | `type`、`shape`、`state`、`box`、`center` | 中心点预测头定位、回归入口中心并读可见属性。 |
| `room.functional_decorations[]` | `kind`、`box`、`dice_pips` | 中心点预测头识别地毯和骰子地面；仅后者读点数。 |

## 4. 裁剪与融合

- `[B]` 给出的候选框是权威框，专家只补属性。同一目标的任务通过帧内 `target_ref` 关联。粗类未知时走局部网络的粗类复核分支，仍不可判时仅内部保留，相关范围按缺失处理。
- `boss_part` 只关联同帧可确认的父 `boss`，无法确认归属时不按距离猜测。
- 玩家死亡或复活期间，仅当其他同帧证据确认身体存在时，才保留对应的 `box=null` 条目。无框不生成裁剪候选。
- 框含 `x_min`、`y_min`、`x_max`、`y_max`，点含 `x`、`y`。均按完整帧归一化为 `frame_norm`，水迹掩码保留原像素网格。
- `[F]` 负责去重、[白名单回填](../../schema/top_level.md)和协议校验，是唯一写入者。在线推理失败、超时或缺失时，按协议在允许为空的字段填 `null`，保留已确认实例与可靠几何。`[]`、`false`、`0` 只表达已确认结果。
- 离线[自动标注](../automatic_labeling.md)要求实例完整。`FAIL` 拒收整个任务样本，只有已证 `NA` / `UNK` 可写为 `null`。辅助 E 省略房型字段及其叶，训练时按掩码跳过该项损失。
