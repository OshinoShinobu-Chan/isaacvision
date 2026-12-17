# 模型输出结构（Model Output）

- 版本：`schema_version = 0.2`
- 对应 JSON Schema：`schema/model_output.schema.json`
- 目标游戏版本：《以撒的结合：忏悔》（The Binding of Isaac: Repentance）
- 用途：视觉模型根据游戏画面输出的结构化局面信息，供后端决策模型推理使用。

## 一、公共约定

- **坐标系**：所有 `x`、`y` 都是 `[0, 1]` 的浮点数，相对**整张输入画面**，左上角为原点，`x` 向右、`y` 向下，与分辨率无关。
- **坐标含义**：物体在画面中的**中心点**（门取门洞中心；敌人、障碍物、掉落物、宝箱取可见实体中心）。子弹/弹幕同时给出中心点 `x`/`y` 和**归一化包围盒** `x_min`/`y_min`/`x_max`/`y_max`（左上角、右下角，轴对齐矩形）。
- **缺省值**：
  - 识别不到的标量/子类型填 `null`；
  - 无内容填 `[]`；
  - 必须给枚举时识别不了用 `"unknown"`（若该枚举定义了 `unknown`）。
- **身份变化检测（v0.2）**：对种类繁多、识别困难但在游戏中变化不快的身份类字段，主视觉模型不直接识别具体身份，而是输出对应的 `*_change` 状态：
  - `unchanged`：与缓存/上一帧相比身份未变，上层复用缓存；
  - `changed`：同一槽位/对象的身份变为另一项；
  - `appeared`：新出现；
  - `unknown`：无法判断变化与否。
  - 对应关系：`active_items[].item_change` → `item_id`；`pickups[].detail_change`（仅 `card`/`rune`/`pill`/`trinket`）→ `detail`；`obstacles[].type_change` → `type`；`room.doors[].type_change` → `type`；`chests[].type_change` → `type`；`pedestal_items[].item_change` → `item_id`；`held_items[].detail_change` → `detail`。
  - 主视觉模型输出时，对应的身份值字段（`item_id` / `type` / `detail`）置 `null`；`unchanged` 时由上层用缓存回填；`changed`/`appeared`/`unknown` 时再调用专门识别模型识别具体身份并回填。最终交给决策模型的局面应使用回填后的身份值。
  - 对象/槽位消失（被拾取、破坏、切房、使用/丢弃等）不单独输出 `removed`：不再出现在对应数组中即可，由上层使缓存失效。
  - 坐标、`slot`、`selected`、`charge`、`charge_mode`、`state` 等非身份信息仍由主视觉模型每帧正常输出。
- **模型只输出结构，不输出解释文本**。主动道具只给编号，不给名称、效果、最大充能。

## 二、总体结构（JSON 示例）

```json
{
  "schema_version": "0.2",
  "game_state": "in_game",

  "active_items": [
    {"slot": "primary", "selected": true, "item_change": "unchanged", "item_id": null, "charge": 3, "charge_mode": "rooms"}
  ],

  "health": {
    "visible": true,
    "hearts": [
      {"type": "red", "fill": "full"},
      {"type": "red", "fill": "empty"},
      {"type": "soul", "fill": "full"}
    ],
    "eternal_heart": false,
    "gold_heart": false
  },

  "resources": {"coins": 12, "bombs": 1, "keys": 3},

  "stats": {
    "speed": 1.00,
    "tears": 2.73,
    "damage": 3.50,
    "range": 6.50,
    "shot_speed": 1.00,
    "luck": 0.00
  },

  "deal_chance": {"devil": 33.8, "angel": 0.0, "duality": false},

  "enemies": [
    {"x": 0.52, "y": 0.41, "hitbox_size": null}
  ],

  "bullets": [
    {"x": 0.46, "y": 0.38, "x_min": 0.452, "y_min": 0.365, "x_max": 0.468, "y_max": 0.395, "pierce": "none"},
    {"x": 0.64, "y": 0.33, "x_min": 0.52, "y_min": 0.325, "x_max": 0.76, "y_max": 0.335, "pierce": "unknown"}
  ],

  "obstacles": [
    {"type_change": "unchanged", "type": null, "x": 0.18, "y": 0.22}
  ],

  "pickups": [
    {"category": "coin", "subtype": "penny", "detail": null, "detail_change": null, "x": 0.44, "y": 0.61},
    {"category": "card", "subtype": null, "detail": null, "detail_change": "unchanged", "x": 0.55, "y": 0.62}
  ],

  "pedestal_items": [
    {"x": 0.64, "y": 0.34, "item_change": "appeared", "item_id": null}
  ],

  "held_items": [
    {"category": "trinket", "detail_change": "unchanged", "detail": null}
  ],

  "chests": [
    {"type_change": "unchanged", "type": null, "x": 0.70, "y": 0.30}
  ],

  "room": {
    "shape": "normal",
    "doors": [
      {"x": 0.50, "y": 0.11, "side": "up", "type_change": "unchanged", "type": null, "state": "open"}
    ]
  }
}
```

## 三、字段详细说明

### 1. `game_state` 当前游戏状态

| 枚举值 | 含义 | 依据 |
|---|---|---|
| `in_game` | 正常游戏进行中（房间内可操作状态） | — |
| `cutscene` | 过场动画（含剧情、Boss 演出、结局动画） | wiki「Endings」：结局以过场动画形式播放 |
| `game_over` | 死亡结算界面 | wiki「Isaac's Last Will」：确定死亡后显示的 Game Over 界面 |
| `title_menu` | 标题画面 / 主菜单 | — |
| `transition` | 楼层/场景切换转场（黑屏、加载、淡入淡出） | — |
| `unknown` | 无法判断 | — |

### 2. `active_items` 主动道具与充能

数组，每个元素：

| 字段 | 类型 | 说明 |
|---|---|---|
| `slot` | enum | `primary` 主主动槽；`secondary` 副槽（持有 Schoolbag 时的第二个主动道具，Ctrl 切换）；`pocket` 消耗品槽里的口袋主动道具（Repentance 中部分主动道具可放入消耗品槽，用消耗品键使用，仍算一个主动道具） |
| `selected` | bool | 当前是否选中/正在显示该主动道具 |
| `item_change` | enum | 主视觉模型输出的道具身份变化状态（`unchanged` / `changed` / `appeared` / `unknown`） |
| `item_id` | int \| null | 道具编号（Collectible ID），决策模型自行查表；主视觉模型置 `null`，变化时由专门识别模型回填、`unchanged` 时由上层缓存回填；空槽为 `null` 或不输出该项 |
| `charge` | number \| null | `rooms` 模式下为已填充的格数（整数，0 表示空）；`timed` 模式下为 `0~1` 的连续比例；`none`/`unknown` 时为 `null` |
| `charge_mode` | enum | `rooms` 清理房间累加/扣除的格状充能（wiki：绿色条范围 1~12 格）；`timed` 使用后随时间连续回充；`none` 没有绿色充能条（一次性或消耗资源的道具）；`unknown` |

说明：主动道具图标种类多、HUD 图标小，容易误识别，但道具身份跨房间长期不变。因此主视觉模型只判断槽位 `item_change`，身份由缓存/专门识别模型提供。主动道具被替换、丢弃、消耗或空槽出现/消失时，按槽位判断 `changed`/`appeared` 或从数组移除并以缓存失效处理。

依据 wiki「HUD」「Active item」：默认只能带一个主动道具，Schoolbag 可带两个；部分主动道具没有充能条；部分道具使用后按时间回充。

### 3. `health` 血量

- `visible`: bool。血条不可见时（如受到 Curse of the Unknown 影响）填 `false`，`hearts` 为 `null`，`eternal_heart` / `gold_heart` 为 `null`。
- `hearts`: 按血条**显示顺序**排列：从左到右、从上到下（每排最多 6 格，上排填满后填下排，最多 18 格），每项 `{"type": ..., "fill": ...}`。
  - wiki「Health」：心从左到右的顺序为：红心（含空的红心容器）→ 腐心 → 永恒之心 → 魂心 / 黑心 / 骨心（按拾取顺序）→ 碎裂之心；上排先填满；通常最多 12 颗（抹大拉拿到 Birthright 可到 18 颗）。
  - `fill` 取值：`full` 满、`half` 半颗、`empty` 空心容器。
- `eternal_heart`: bool \| null。永恒之心始终显示为半颗且**不占 12 颗上限**，机制上是叠放在最后红心/骨心（或第一颗魂心/黑心）的右半格，所以用独立标志位表示，不塞进 `hearts` 槽位。
- `gold_heart`: bool \| null。金心是包围最右侧心的描边，被包围的心耗尽时触发效果，不单独占槽。

**`hearts[].type` 枚举：**

| 枚举值 | 中文名 | 可用 fill | 说明 |
|---|---|---|---|
| `red` | 红心 | full / half / empty | 红心容器；空容器也占位 |
| `rotten` | 腐心（Repentance） | full | 占一个红心位置，无半颗形态；每颗承受半心伤害 |
| `soul` | 魂心 | full / half | 加在血条末尾 |
| `black` | 黑心 | full / half | 耗尽时触发死灵之书效果 |
| `bone` | 骨心（AB+） | full / half / empty | 需 3 次伤害清空，清空后永久消失 |
| `broken` | 碎裂之心（Repentance） | empty | 无法被恢复的空容器 |
| `coin` | 硬币心（Keeper / Tainted Keeper） | full / empty | 仅这两个角色使用，靠硬币恢复 |

> 说明：wiki 排列顺序里写了「永恒之心」位于腐心之后，但机制上它是半颗且与红心/骨心/魂心/黑心叠放，所以设计为 `eternal_heart` 独立布尔字段；`gold_heart` 同理。

### 4. `resources` 物资数量

| 字段 | 类型 | 说明 |
|---|---|---|
| `coins` | int | 硬币数，正常上限 99；Deep Pockets 时上限 999 |
| `bombs` | int | 炸弹数，上限 99 |
| `keys` | int | 钥匙数，上限 99 |

可选扩展字段（HUD 上还有显示，按需保留/删除；不填可省略）：

| 字段 | 类型 | 说明 |
|---|---|---|
| `golden_key` | bool | HUD 钥匙图标为金色（持有金钥匙） |
| `golden_bomb` | bool | HUD 炸弹图标为金色（持有金炸弹） |
| `giga_bomb` | bool | 持有 Giga Bomb（炸弹图标变大，覆盖金炸弹图标） |
| `soul_charges` | int \| null | Bethany 的灵魂充能数 |
| `blood_charges` | int \| null | Tainted Bethany 的血充能数 |
| `poop_count` | int \| null | Tainted??? 的便便计数（替代炸弹数） |

### 5. `stats` 角色当前属性

对应 Found HUD 上显示在钥匙数下方的数值（wiki「Attributes」「HUD」）。Found HUD 关闭或隐藏时，`stats` 整体为 `null`。

| 字段 | 类型 | 说明 |
|---|---|---|
| `speed` | float \| null | 移速 |
| `tears` | float \| null | 射速。Repentance 显示为每秒发射的眼泪数（越大越快） |
| `damage` | float \| null | 伤害 |
| `range` | float \| null | 射程 |
| `shot_speed` | float \| null | 弹速 |
| `luck` | float \| null | 幸运（可为负） |

注意：
- Found HUD 可在设置中关闭，且与 The Beast 战斗时不显示（wiki「HUD」）。
- 这些数值是 Found HUD 显示值；wiki 指出部分属性在 Found HUD 上的计算/显示口径与内部数值不同，后端直接按显示值使用。

### 6. `deal_chance` 天使房 / 恶魔房开启率

Found HUD 不显示时整体为 `null`。

| 字段 | 类型 | 说明 |
|---|---|---|
| `devil` | float \| null | 恶魔房开启率，0~100（百分点，按 HUD 显示值） |
| `angel` | float \| null | 天使房开启率，0~100 |
| `duality` | bool | 是否拥有二元性（Duality）。此时两房同时开启，HUD 概率提示变为一个符号，`devil`/`angel` 填 `null` |

说明：Repentance 起，HUD 显示的是「对应房间实际出现的概率」（不再是天使房替换恶魔房的概率）——wiki「The Binding of Isaac: Repentance」。

### 7. `enemies` 敌人

数组，每项：

| 字段 | 类型 | 说明 |
|---|---|---|
| `x` | float | 敌人中心点归一化 x |
| `y` | float | 敌人中心点归一化 y |
| `hitbox_size` | string \| null | **枚举待游戏本体确认**，目前字段先保留为字符串占位（模型暂输出 `null`） |

Wiki 搜索结果：
- 灰机 wiki 和英文 wiki 都**没有**敌人碰撞箱离散分类表。
- wiki「Champions」：小体型精英（Small）视觉和碰撞箱都缩小 50%；大体型精英（Large）只是视觉放大 50%，碰撞箱不变。
- mod 文档（entities2.xml 字段说明）：`collisionRadius` 决定 `Entity.Size`，并可用 `collisionRadiusXMulti/YMulti` 做椭圆碰撞箱；没有给出固定分类枚举。
- 分类枚举等拿到游戏本体（反编译/数据）后按实际 `collisionRadius`/`Size` 分布再定。

### 8. `bullets` 子弹 / 弹幕

数组，包含当前游戏界面上**所有子弹和弹幕**（玩家与敌方均包含，不区分来源和形态、不设类别字段），每项：

| 字段 | 类型 | 说明 |
|---|---|---|
| `x` | float | 子弹可见范围的中心点归一化 x |
| `y` | float | 子弹可见范围的中心点归一化 y |
| `x_min` | float | 包围盒左边界归一化 x |
| `y_min` | float | 包围盒上边界归一化 y |
| `x_max` | float | 包围盒右边界归一化 x |
| `y_max` | float | 包围盒下边界归一化 y |
| `pierce` | enum | 该子弹能否穿透障碍物和其他敌人，见下表 |

- 坐标均为相对整张输入画面的 `[0, 1]` 归一化坐标，轴对齐包围盒 `x_min ≤ x ≤ x_max`、`y_min ≤ y ≤ y_max`（文档约定；schema 不校验跨字段大小关系）。
- 普通小型子弹也输出紧凑包围盒；激光、刀、硫磺火光束等拉长/持续型攻击按画面中可见范围输出包围盒。
- 画面中没有子弹/弹幕时输出 `[]`。

**`bullets[].pierce` 枚举：**

| 枚举值 | 含义 |
|---|---|
| `none` | 障碍物和其他敌人均不能穿透 |
| `obstacles` | 仅能穿透障碍物，不能穿透其他敌人 |
| `enemies` | 仅能穿透其他敌人，不能穿透障碍物 |
| `both` | 障碍物和其他敌人均能穿透 |
| `unknown` | 无法判断 |

### 9. `obstacles` 障碍物（实体障碍 + 地形）

数组，每项 `{"type_change": 变化状态, "type": 枚举|null, "x": float, "y": float}`（中心坐标）。`type_change` 由主视觉模型判断；`type` 在主视觉模型输出时为 `null`，`changed`/`appeared`/`unknown` 时由专门识别模型回填，`unchanged` 时由上层缓存回填。

障碍物类型种类多且变体外观相近，但房间生成后类型固定、不快速变化；仅在新房间、被破坏/熄灭/解锁、或新生成时变化。单个障碍物消失（被炸毁、熄灭等）表现为不再出现在数组中；可伸缩地刺、可移动 TNT、传送点等的位置/状态变化由坐标和上层逻辑处理，类型通常保持 `unchanged`。

**`obstacles[].type` 详细列表（Repentance）：**

| 分组 | 枚举值 | 中文名 | 说明 |
|---|---|---|---|
| 岩石类（阻挡移动/子弹） | `rock` | 普通岩石 | 可被爆炸破坏 |
| | `rock_tinted` | 标记岩石（染色岩石） | 带 X 标记，破坏有奖励 |
| | `rock_super_special` | 超级特殊岩石（AB+） | 需两颗炸弹，给两份标记岩石奖励 |
| | `rock_bomb` | 炸弹岩石 | 被破坏时爆炸 |
| | `rock_spiked` | 尖刺岩石（Repentance） | 接触受伤，飞行也受伤 |
| | `rock_fools_gold` | 愚人金岩石（Repentance） | 外观似金，破坏后生成愚人金 |
| | `rock_urn` | 瓮 | 行为同岩石 |
| | `rock_mushroom` | 蘑菇 | 行为同岩石 |
| | `rock_skull` | 骷髅 | 行为同岩石 |
| | `rock_marked_skull` | 标记骷髅（Repentance） | 带小 x 标记的骷髅 |
| | `rock_polyp` | 息肉 | 行为同岩石 |
| | `rock_bucket` | 水桶（Repentance） | 行为同岩石（Downpour） |
| 方块类 | `metal_block` | 金属方块 | 不可破坏，阻挡移动/子弹/爆炸范围扩展，不能飞越 |
| | `key_block` | 钥匙方块 | 需钥匙解锁，不能飞越 |
| | `pillar` | 柱子（Repentance） | 阻挡移动/子弹，飞行也不能越过 |
| 大便类 | `poop` | 棕色大便（普通） | 可被眼泪/爆炸破坏 |
| | `poop_corny` | 玉米大便 | 周围环绕永恒苍蝇 |
| | `poop_red` | 红色大便 | 接触伤害，破坏后约 3 秒重生 |
| | `poop_golden` | 金色大便 | 更硬，掉落 5~7 硬币或饰品 |
| | `poop_rainbow` | 彩虹大便 | 破坏时恢复红心容器 |
| | `poop_black` | 黑色大便 | 破坏时致盲并混乱敌人 |
| | `poop_white` | 白色大便 | 带光环增益效果 |
| | `poop_giant` | 巨型大便 | 仅少数房间布局出现，需大量眼泪破坏 |
| | `poop_charming` | 魅惑大便 | 行为像普通大便，但受伤/破坏时生成跟班 Dip |
| 火堆类 | `fire_place` | 普通火堆 | 接触半心伤害，可被眼泪/爆炸熄灭 |
| | `fire_place_red` | 红色火堆 | 会向角色射弹 |
| | `fire_place_blue` | 蓝色火堆 | 熄灭概率掉魂心，只能用爆炸等扑灭 |
| | `fire_place_purple` | 紫色火堆 | 发射追踪弹 |
| | `fire_place_white` | 白色火堆 | 仅特定房间，触碰后变成幽灵状态 |
| 爆炸物 | `tnt` | TNT | 阻挡移动，被破坏时爆炸 |
| | `tnt_movable` | 可移动 TNT | 可被推动，推进火堆/尖刺岩石等会爆炸 |
| 地刺 | `spikes` | 地刺 | 踩上受伤（约 1 心） |
| | `spikes_retractable` | 可伸缩地刺 | 按时间伸缩 |
| 其他地形/障碍 | `cobweb` | 蛛网 | 无飞行时移速 -25%，可被爆炸清除 |
| | `pressure_plate` | 压力板 | 需全部踩下才清房/解除陷阱 |
| | `kill_plate` | 击杀按钮（Killswitch） | 踩下消灭房间敌人/弹幕 |
| | `rail_plate` | 铁轨按钮（Mines/Ashpit） | 按下三个可修矿车轨道 |
| | `event_plate` | 事件板 | 触发房间事件（填坑、生成敌人/掉落等） |
| | `reward_plate` | 奖励板 | 触发奖励（出现于隐藏房、诅咒房等） |
| | `dirt_patch` | 碎土块 / 土堆（AB+） | 墓地房中可用铲子挖出宝箱 |
| | `teleporter` | 传送点（Repentance） | 踩上传送到同符号传送点，有激活/未激活状态 |
| | `rail` | 铁轨（Mines/Ashpit） | 矿车轨道，属于地形 |
| | `pit` | 沟壑 / 深渊（坑） | 不可步行通过，可飞越；可被推入岩石/大便填平 |
| | `trapdoor` | 活板门 | 通往下层 |
| | `crawlspace_hatch` | 通往夹层的暗门 | 夹层入口（活板门带梯子） |
| | `angel_statue` | 天使雕像 | 常见于天使房 |
| | `demon_statue` | 恶魔雕像 | 常见于恶魔房 |
| | `unknown` | 其他/未知 | 兜底 |

依据：灰机 wiki「障碍物」列出的主要类别（石头、大便、火堆、蛛网、炸药桶、地刺、方块、按钮、碎土块、铁轨、传送点，以及活板门/暗门、恶魔/天使雕像、沟壑等）；wiki.gg 的 Rocks、Poops、Fire Places、Cobwebs、TNT、Spikes、Blocks、Buttons、Dirt Patch、Teleporter 各页面。

### 10. 掉落物 `pickups`、收藏品 `pedestal_items`、持有物品 `held_items` 与宝箱 `chests`

#### 10.1 `pickups`（非宝箱拾取物）

每项：`{"category": 大类, "subtype": 子类型或 null, "detail": 具体名称/编号或 null, "detail_change": 变化状态或 null, "x": float, "y": float}`。

按「分级：大类 + 细化」：

| `category` | `subtype` 可用值（中文名） |
|---|---|
| `heart` 心 | `red_heart` 红心；`half_red_heart` 半红心；`soul_heart` 魂心；`half_soul_heart` 半魂心；`black_heart` 黑心；`eternal_heart` 永恒之心；`gold_heart` 金心；`bone_heart` 骨心；`rotten_heart` 腐心；`double_heart` 双心；`scared_heart` 受惊红心；`blended_heart` 混合心 |
| `coin` 硬币 | `penny` 1 分硬币；`nickel` 5 分镍币；`dime` 10 分角币；`double_penny` 双倍硬币（2 分）；`lucky_penny` 幸运硬币（Afterbirth）；`sticky_nickel` 黏性镍币（Afterbirth）；`golden_penny` 金硬币（Repentance） |
| `bomb` 炸弹 | `bomb` 炸弹；`double_bomb` 双炸弹；`troll_bomb` 炸弹乞丐/巨魔炸弹（不可拾取，倒计时爆炸）；`golden_bomb` 金炸弹（Afterbirth）；`mega_troll_bomb` 超级巨魔炸弹；`golden_troll_bomb` 黄金巨魔炸弹（Repentance）；`giga_bomb` 超级炸弹/Giga Bomb（Repentance）；`throwable_bomb` 可投掷炸弹（Repentance） |
| `key` 钥匙 | `key` 钥匙；`golden_key` 金钥匙；`key_ring` 钥匙环（给 2 把钥匙）；`charged_key` 充能钥匙（Afterbirth+） |
| `battery` 电池 | `lil_battery` 小电池（普通）；`micro_battery` 微型电池（Repentance）；`mega_battery` 巨型电池（Repentance）；`golden_battery` 金电池（Repentance） |
| `bag` 福袋 | `grab_bag` 福袋（Afterbirth）；`black_sack` 黑色福袋（Repentance） |
| `card` 卡牌 | `subtype: null`；`detail` 具体卡牌名或编号；使用 `detail_change` |
| `rune` 符文/魂石 | `subtype: null`；`detail` 具体符文/魂石名或编号；使用 `detail_change` |
| `pill` 药丸 | `subtype: null`；`detail` 具体药丸名称/编号（未鉴定时可为空，或后续约定颜色外观编码）；使用 `detail_change` |
| `trinket` 饰品 | `subtype: null`；`detail` 具体饰品名或编号；使用 `detail_change` |
| `other` / `unknown` | 兜底（`subtype` 可为具体字符串或 `null`；`detail_change` 为 `null`） |

- `detail_change`：仅 `card`/`rune`/`pill`/`trinket` 使用，主视觉模型输出 `unchanged`/`changed`/`appeared`/`unknown`；其他类别固定为 `null`。
- `detail`：具体身份名称或编号。主视觉模型置 `null`；`changed`/`appeared`/`unknown` 时由专门识别模型回填，`unchanged` 时由上层缓存回填。
- 四类物品具体种类繁多、480p 下图标小且相似；主模型只需定位并判断是否出现/变化。掉落物被拾取后从数组移除，上层清理对应缓存。

#### 10.2 `chests`

每项 `{"type_change": 变化状态, "type": 枚举|null, "x": float, "y": float}`。`type_change` 由主视觉模型输出；`type` 在主视觉模型输出时为 `null`，变化时由专门识别模型回填，未变化时由上层缓存回填。wiki「Chests」列出的箱子类型：

| 枚举值 | 中文名 | 说明 |
|---|---|---|
| `chest` | 普通箱子 | 无需条件即可打开 |
| `locked_chest` | 金箱子 / 锁住的箱子（Golden Chest） | 需要钥匙 |
| `red_chest` | 红箱子 | 常见于恶魔房/诅咒房，可能传送、给道具/药丸/蓝苍蝇等 |
| `bomb_chest` | 炸弹箱子 / 石头箱子（Stone Chest） | 只能被爆炸打开，奖励同金箱子 |
| `eternal_chest` | 永恒箱子 | 蓝色发光，打开后可能重新关上 |
| `spiked_chest` | 尖刺箱子 | 打开时受半心伤害（除非有免疫） |
| `mimic_chest` | 拟态箱子（AB+） | 靠近后变成敌人（Mimic） |
| `old_chest` | 旧箱子 | 需钥匙，奖励为饰品/掉落等 |
| `wooden_chest` | 木箱子 | 奖励为卡牌/符文或药丸，或木箱子道具 |
| `mega_chest` | 巨型箱子 | 需 1~7 把钥匙，奖励大量物品/掉落 |
| `haunted_chest` | 幽灵箱子 | 被 Polty 附身，靠近会扔箱子并造成碰撞伤害 |
| `moms_chest` | 妈妈的箱子 | 出现在家（Home），首次给饰品，之后给妈妈的箱子道具池 |

> 注：wiki 页面正文说“十一种箱子”，但页面实际列出以上 12 个标题（含 `Mom's Chest`），这里按页面标题全部保留。

#### 10.3 `pedestal_items`（底座/地面收藏品道具）

数组，每项 `{"x": float, "y": float, "item_change": 变化状态, "item_id": int|null}`。表示场景中尚未拾取的 Collectible 道具（底座道具等），与普通掉落物 `pickups` 区分。

- `item_change`：由主视觉模型输出，判断道具身份是否发生变化（如新房间/新生成道具为 `appeared`）。
- `item_id`：道具编号（Collectible ID）。主视觉模型置 `null`；`changed`/`appeared`/`unknown` 时由专门识别模型回填，`unchanged` 时由上层缓存回填。
- 道具被拾取/消失后从数组移除，由上层清理缓存。

#### 10.4 `held_items`（角色持有的饰品/卡牌/药丸/符文）

数组，每项 `{"category": 类别, "detail_change": 变化状态, "detail": string|null}`。表示 HUD 上角色当前持有的饰品、卡牌、符文/魂石、药丸（区别于 `pickups` 中的地面掉落物，也区别于 `active_items` 的口袋主动道具）。

- `category`：`trinket` / `card` / `rune` / `pill`。
- `detail_change`：由主视觉模型输出身份变化状态。
- `detail`：具体名称或编号。主视觉模型置 `null`；变化时由专门识别模型回填，未变化时由上层缓存回填。
- 同一类别有多件时按画面显示顺序排列；被使用/丢弃后从数组移除。

### 11. `room` 当前房间

```json
"room": {
  "shape": "normal",
  "doors": [
    {"x": 0.50, "y": 0.11, "side": "up", "type_change": "unchanged", "type": null, "state": "open"}
  ]
}
```

#### 11.1 `shape` 房间形状

灰机 wiki「房间」的「房间尺寸」表（Repentance）：

| 枚举值 | 中文名 | 比例 | 尺寸（格） |
|---|---|---|---|
| `normal` | 标准房间 | 1×1 | 13×7 |
| `closet_wide` | 横向贮藏室 | 1×0.5 | 13×3 |
| `closet_tall` | 纵向贮藏室 | 0.5×1 | 5×7 |
| `tall` | 两倍高 | 1×2 | 13×14 |
| `tall_tight` | 竖长走廊 | 0.5×2 | 5×14 |
| `wide` | 两倍宽 | 2×1 | 26×7 |
| `wide_tight` | 横长走廊 | 2×0.5 | 26×3 |
| `large` | 大房间 | 2×2 | 26×14 |
| `L1` ~ `L4` | L 型房间（共 4 种朝向/缺角） | 2×2 − 1×1 | 26×14 − 13×7 |
| `closet_tiny` | 特殊 0.5×0.5 贮藏室（Repentance 新增，仅家层两间 + 死亡证明楼层初始房） | 0.5×0.5 | 7×3 |

> 注：灰机 wiki 房间页正文另写了一处“普通大小 15 格长×9 格宽”，与表格 13×7 不一致（可能一个含墙体一个不含）；形状枚举本身不受影响。`L1`~`L4` 对应哪种朝向需要拿到游戏本体或对照四张示意图确认。

#### 11.2 `doors[]`

| 字段 | 类型 | 说明 |
|---|---|---|
| `x`, `y` | float | 门（门洞中心）在整张画面中的归一化坐标 |
| `side` | enum | `up` / `down` / `left` / `right`（门所在墙面/朝向） |
| `type_change` | enum | 门类型变化状态（`unchanged` / `changed` / `appeared` / `unknown`），由主视觉模型输出 |
| `type` | enum \| null | 门的具体类型，见下表；主视觉模型置 `null`，变化时由专门识别模型回填，未变化时由上层缓存回填 |
| `state` | enum | `open` 已开启可通行；`closed` 关闭（如战斗中关上的普通门）；`locked` 上锁（需钥匙/条件）；`blocked` 封死/不可打开；`unknown` |

> 门类型种类多且在房间内固定不变，适合变化检测：主视觉模型随房间输出 `type_change`，仅在新房间/门变化时调用专门识别模型。`state` 仍由主视觉模型每帧输出。

**`doors[].type` 枚举（根据灰机 wiki「房间」页列出的门类型/门图片整理）：**

| 分组 | 枚举值 | 说明 |
|---|---|---|
| 普通/通用 | `normal` | 普通门 |
| | `locked` | 上锁的门（需 1 把钥匙） |
| | `double_locked` | 双锁门（需 2 把钥匙，如宝库/骰子房） |
| | `boarded` | 木板封住的门（需炸弹炸开，如卧室/秘密出口） |
| 房间功能门 | `treasure` | 宝箱房门（金门） |
| | `boss` | 头目房门（骷髅门；小头目房同用头目门外观） |
| | `challenge` | 挑战房门 |
| | `boss_challenge` | 头目挑战房门 |
| | `curse` | 诅咒房门（带刺） |
| | `sacrifice` | 献祭房门（血色/尖刺） |
| | `shop` | 商店门 |
| | `library` | 图书馆门 |
| | `vault` | 宝库门 |
| | `dice` | 骰子房门 |
| | `planetarium` | 星象房门 |
| | `devil` | 恶魔房门 |
| | `angel` | 天使房门 |
| | `secret` | 隐藏房入口（炸开的墙洞） |
| | `red` | 红色房间门（Red Room） |
| | `mirror` | 镜子门（Mirror Door，下水道/污水井） |
| 特殊/剧情 | `strange` | 奇怪的门（A Strange Door） |
| | `moms_heart` | 妈妈的心脏房门 |
| | `boss_rush` | 头目车轮战房门 |
| | `mega_satan` | 超级撒但房门 |
| | `downpour_entrance` | 下水道/污水井入口门 |
| | `mines_entrance` | 矿洞/灰坑入口门 |
| | `mausoleum_entrance` | 陵墓/炼狱入口门 |
| | `mineshaft` | 矿车门（Mineshaft） |
| | `blue_womb` | 蓝色子宫门（??? 入口） |
| | `greed_exit` | 贪婪模式出口门 |
| | `unknown` | 其他/未知 |

> 说明：wiki 没有独立的「门」机制页面，上表是从房间页各类房间的门图示和说明整理的；门类型/状态的部分视觉区分（如普通门 vs 锁门、不同楼层的门外观差异）之后可结合游戏本体校准。

## 四、待游戏本体确认的点

1. **敌人碰撞箱大小枚举**：`hitbox_size` 暂为字符串占位，模型暂输出 `null`，拿到反编译/数据后按 `collisionRadius`/`Entity.Size` 的实际分布定档（同时确认小体型精英 50% 缩小等修正如何归类）。
2. **门类型清单与状态语义**：目前基于 wiki 页面图示整理，需对照游戏实体数据确认最终枚举和各状态判定。
3. **`L1`~`L4` 朝向映射**及房间正文 13×7 / 15×9 的口径差异，可对照房间数据确认。
4. **Found HUD 显示细节**：HUD 上恶魔/天使概率的具体小数位、Duality 符号形态、Found HUD 关闭/隐藏时的处理，已按“不可见则 `null`”设计，可再用截图/源码确认。

## 五、游戏机制信息来源

- 灰机 wiki「以撒的结合中文维基」：房间、障碍物、掉落物、属性、恶魔房、天使房等页面（直连受 Cloudflare 限制，使用 Wayback Machine 快照，含 2026 年快照）。
- 官方英文 wiki（bindingofisaacrebirth.wiki.gg）：Attributes、Health、HUD、Active item、Hearts、Chests、Coins、Bombs、Keys、Batteries、Grab Bag、Obstacles 子页面（Rocks、Poops、Fire Places、Cobwebs、TNT、Spikes、Blocks、Buttons、Dirt Patch、Teleporter）、Champions、Death、Isaac's Last Will、Endings 等页面（当前 Repentance 内容）。
