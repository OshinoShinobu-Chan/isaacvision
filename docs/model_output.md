# 模型输出结构（Model Output）

- 版本：`schema_version = 0.9`
- 对应 JSON Schema：`schema/model_output.schema.json`
- 目标游戏版本：《以撒的结合：忏悔》v1.7.9b（The Binding of Isaac: Repentance）
- 用途：视觉模型根据游戏画面输出的结构化局面信息，供后端决策模型推理使用。
- 机制依据：v1.7.9b 本地反编译产物 `runs/decompiled/` 与游戏随附 Lua 枚举/脚本。

## 一、公共约定

- **坐标系**：所有 `x`、`y` 都是 `[0, 1]` 的浮点数，相对**整张输入画面**，左上角为原点，`x` 向右、`y` 向下，与分辨率无关。
- **坐标含义**：物体在画面中的**中心点**（门取门洞中心；入口、可交互实体、敌人、障碍物、掉落物、宝箱取可见实体中心）。子弹/弹幕与地面水迹 `creeps` 给出可见范围中心点 `x`/`y` 和**归一化包围盒** `x_min`/`y_min`/`x_max`/`y_max`（左上角、右下角，轴对齐矩形）；敌人给出中心点 `x`/`y` 和归一化碰撞箱矩形 `hitbox`（包含 `x_min`/`y_min`/`x_max`/`y_max`，轴对齐矩形）。
- **缺省值**：
  - 识别不到的标量/子类型填 `null`；
  - 无内容填 `[]`；
  - 必须给枚举时识别不了用 `"unknown"`（若该枚举定义了 `unknown`）。
- **身份变化检测（v0.2 起）**：对种类繁多、识别困难但在游戏中变化不快的身份类字段，主视觉模型不直接识别具体身份，而是输出对应的 `*_change` 状态：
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
  "schema_version": "0.9",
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
    {"x": 0.52, "y": 0.41, "hitbox": {"x_min": 0.50, "y_min": 0.38, "x_max": 0.54, "y_max": 0.44}, "charmed": false}
  ],

  "familiars": [
    {"x": 0.45, "y": 0.55}
  ],

  "bullets": [
    {"x": 0.46, "y": 0.38, "x_min": 0.452, "y_min": 0.365, "x_max": 0.468, "y_max": 0.395, "pierce": "none"},
    {"x": 0.64, "y": 0.33, "x_min": 0.52, "y_min": 0.325, "x_max": 0.76, "y_max": 0.335, "pierce": "unknown"}
  ],

  "obstacles": [
    {"type_change": "unchanged", "type": null, "x": 0.18, "y": 0.22}
  ],

  "interactables": [
    {"type": "blood_donation_machine", "x": 0.80, "y": 0.52},
    {"type": "beggar", "x": 0.14, "y": 0.62}
  ],

  "creeps": [
    {"x": 0.32, "y": 0.55, "x_min": 0.26, "y_min": 0.50, "x_max": 0.38, "y_max": 0.60}
  ],

  "pickups": [
    {"category": "coin", "subtype": "penny", "detail": null, "detail_change": null, "x": 0.44, "y": 0.61},
    {"category": "card", "subtype": null, "detail": null, "detail_change": "unchanged", "x": 0.55, "y": 0.62}
  ],

  "pedestal_items": [
    {"x": 0.64, "y": 0.34, "item_change": "appeared", "item_id": null}
  ],

  "held_items": [
    {"category": "trinket", "slot": 0, "detail_change": "unchanged", "detail": null}
  ],

  "chests": [
    {"type_change": "unchanged", "type": null, "x": 0.70, "y": 0.30}
  ],

  "room": {
    "shape": "normal",
    "doors": [
      {"x": 0.50, "y": 0.11, "side": "up", "type_change": "unchanged", "type": null, "state": "open"}
    ],
    "entrances": [
      {"type": "downstairs", "shape": "wombhole", "x": 0.52, "y": 0.35},
      {"type": "crawlspace", "shape": "ladder", "x": 0.24, "y": 0.42}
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
| `slot` | enum | 对应引擎 `ActiveSlot`：`primary` = `SLOT_PRIMARY` 主主动槽；`secondary` = `SLOT_SECONDARY` 副槽（持有 Schoolbag 时的第二个主动道具，Ctrl 切换）；`pocket` = `SLOT_POCKET` 常驻口袋主动槽（Tainted 角色的口袋主动道具，使用消耗品键）；`pocket_single_use` = `SLOT_POCKET2` 单次使用口袋主动槽（如 Dice Bag 的骰子，使用后移除） |
| `selected` | bool | 主/副主动槽当前是否处于选中/主显示状态；`pocket` / `pocket_single_use` 固定由口袋槽显示、不参与 Ctrl 切换，通常填 `false` |
| `item_change` | enum | 主视觉模型输出的道具身份变化状态（`unchanged` / `changed` / `appeared` / `unknown`） |
| `item_id` | int \| null | 道具编号（Collectible ID），决策模型自行查表；主视觉模型置 `null`，变化时由专门识别模型回填、`unchanged` 时由上层缓存回填；空槽为 `null` 或不输出该项 |
| `charge` | number \| null | `rooms` 模式下为已填充的格数（整数，0 表示空）；`timed` 模式下为 `0~1` 的连续比例；`special`/`unknown` 时为 `null` |
| `charge_mode` | enum | 对应引擎 `ItemConfig` 充能类型：`rooms` = `CHARGE_NORMAL`（按清理房间/电池累加的格状充能，绿色条范围 1~12 格）；`timed` = `CHARGE_TIMED`（按时间/帧回充的连续充能）；`special` = `CHARGE_SPECIAL`（特殊/无普通充能条，如一次性、资源消耗或自定义充能规则）；`unknown` |

说明：主动道具图标种类多、HUD 图标小，容易误识别，但道具身份跨房间长期不变。因此主视觉模型只判断槽位 `item_change`，身份由缓存/专门识别模型提供。主动道具被替换、丢弃、消耗或空槽出现/消失时，按槽位判断 `changed`/`appeared` 或从数组移除并以缓存失效处理。

机制依据：引擎 `ActiveSlot` 有 4 个槽位（含 `SLOT_POCKET2=3`）；`ItemConfig` 定义 `CHARGE_NORMAL` / `CHARGE_TIMED` / `CHARGE_SPECIAL` 三类充能（`items.xml` 的 `chargetype=normal/timed/special`）；`NeedsCharge` 对 `chargetype=special` 恒为 false。Schoolbag 对应`SLOT_SECONDARY`。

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
| `rotten_bone` | 腐心填充的骨心（Repentance） | full | HUD 贴图 `RottenBoneHeartFull`：骨心容器内为腐心填充（如 The Forgotten 相关状态） |
| `broken` | 碎裂之心（Repentance） | empty | 无法被恢复的空容器 |
| `coin` | 硬币心（Keeper / Tainted Keeper） | full / half / empty | 仅这两个角色使用，靠硬币恢复；HUD 存在 `CoinHeartHalf`（如 Clicker / Guppy's Collar 等可造成半硬币心） |

> 说明：wiki 排列顺序里写了「永恒之心」位于腐心之后，但机制上它是半颗且与红心/骨心/魂心/黑心叠放，所以设计为 `eternal_heart` 独立布尔字段；`gold_heart` 同理。反编译 HUD 绘制函数 `FUN_008f98b0` 确认了 `CoinEmpty` / `CoinHeartFull` / `CoinHeartHalf`、`BoneHeartFull/Half/Empty`、`RottenBoneHeartFull`、`BrokenHeart` / `BrokenCoinHeart` 等贴图分支。心槽排列上限仍为 12 颗（抹大拉 Birthright 18 颗）。

### 4. `resources` 物资数量

| 字段 | 类型 | 说明 |
|---|---|---|
| `coins` | int | 硬币数，正常上限 99；Deep Pockets 时上限 999 |
| `bombs` | int | 炸弹数，上限 99 |
| `keys` | int | 钥匙数，上限 99 |

可选扩展字段（HUD 上还有显示，按需保留/删除；不填可省略）：

| 字段 | 类型 | 说明 |
|---|---|---|
| `golden_key` | bool \| null | HUD 钥匙图标为金色（引擎 `HasGoldenKey`） |
| `golden_bomb` | bool \| null | HUD 炸弹图标为金色（引擎 `HasGoldenBomb`） |
| `giga_bombs` | int \| null | 持有 Giga Bomb 数量（引擎 `GetNumGigaBombs`/`AddGigaBombs` 计数） |
| `soul_charges` | int \| null | Bethany 的灵魂充能数（引擎 `GetSoulCharge`） |
| `blood_charges` | int \| null | Tainted Bethany 的血充能数（引擎 `GetBloodCharge`） |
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
- 这些数值是 Found HUD 显示值；反编译 HUD 更新函数 `FUN_00908710` 确认属性以 `%.2f` 两位小数格式显示；wiki 指出部分属性在 Found HUD 上的计算/显示口径与内部数值不同，后端直接按显示值使用。

### 6. `deal_chance` 天使房 / 恶魔房开启率

Found HUD 不显示时整体为 `null`。

| 字段 | 类型 | 说明 |
|---|---|---|
| `devil` | float \| null | 恶魔房开启率，0~100（百分点，按 HUD 显示值；HUD 以 `%.1f%%` 一位小数百分比显示） |
| `angel` | float \| null | 天使房开启率，0~100（同上，一位小数百分比） |
| `duality` | bool | 是否拥有二元性（Duality，道具 ID 498）。此时两房同时开启，HUD 概率提示变为一个符号，`devil`/`angel` 填 `null` |

说明：Repentance 起，HUD 显示的是「对应房间实际出现的概率」（不再是天使房替换恶魔房的概率）——wiki「The Binding of Isaac: Repentance」；反编译 HUD 更新函数中概率值乘以 100 后按 `%.1f%%` 显示，并有 `+%.1f%%` 增量动画格式。

### 7. `enemies` 敌人

数组，每项：

| 字段 | 类型 | 说明 |
|---|---|---|
| `x` | float | 敌人中心点归一化 x |
| `y` | float | 敌人中心点归一化 y |
| `hitbox` | object | 敌人碰撞箱归一化轴对齐矩形 |
| `charmed` | bool | 敌人是否处于被魅惑（Charmed）状态；`true` = 被魅惑，`false` = 未被魅惑 |

`hitbox` 对象字段：

| 字段 | 类型 | 说明 |
|---|---|---|
| `x_min` | float | 碰撞箱左边界归一化 x |
| `y_min` | float | 碰撞箱上边界归一化 y |
| `x_max` | float | 碰撞箱右边界归一化 x |
| `y_max` | float | 碰撞箱下边界归一化 y |

- 坐标均为相对整张输入画面的 `[0, 1]` 归一化坐标，轴对齐矩形 `x_min ≤ x ≤ x_max`、`y_min ≤ y ≤ y_max`；中心点 `x`/`y` 与碰撞箱中心一致。
- 碰撞箱矩形由实际碰撞范围给出（非固定大小档位枚举）；小体型精英（Small）视觉和碰撞箱都缩小 50%；大体型精英（Large）只是视觉放大 50%，碰撞箱不变。
- 被魅惑的敌人不会造成伤害，但仍属于 `enemies` 数组，正常输出位置、碰撞箱和 `charmed=true`。
- 机器、乞丐、猜壳/抓娃娃小游戏等非敌方可交互实体不放入 `enemies`，统一由 `interactables` 输出（见第 11 节）。
- 无敌人时输出 `[]`。

### 8. `familiars` 角色跟班

数组，每项 `{"x": float, "y": float}`，表示当前画面中可见的角色跟班位置（引擎 `EntityFamiliar`，`EntityType.ENTITY_FAMILIAR = 3`）。包含普通跟随跟班、延迟跟班、环绕物、Wisp、Dip 等所有 `EntityFamiliar` 实体；不包含敌人/被魅惑敌人/NPC 和特效。

| 字段 | 类型 | 说明 |
|---|---|---|
| `x` | float | 跟班可见实体中心点归一化 x |
| `y` | float | 跟班可见实体中心点归一化 y |

- 坐标均为相对整张输入画面的 `[0, 1]` 归一化坐标。
- **只识别跟班位置，不识别类型、身份、槽位、半径等其它内容**；画面中无跟班时输出 `[]`。

### 9. `bullets` 子弹 / 弹幕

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

说明：`obstacles`（障碍物穿透）与 `enemies`（敌人穿透）对应玩家眼泪标志 `TearFlags.TEAR_SPECTRAL` 与 `TearFlags.TEAR_PIERCING`；敌方子弹、激光、刀等非玩家眼泪类弹幕不套用这两个标志时 `pierce` 填 `unknown`。

### 10. `obstacles` 障碍物（实体障碍 + 地形）

数组，每项 `{"type_change": 变化状态, "type": 枚举|null, "x": float, "y": float}`（中心坐标）。`type_change` 由主视觉模型判断；`type` 在主视觉模型输出时为 `null`，`changed`/`appeared`/`unknown` 时由专门识别模型回填，`unchanged` 时由上层缓存回填。

障碍物类型种类多且变体外观相近，但房间生成后类型固定、不快速变化；仅在新房间、被破坏/熄灭/解锁、或新生成时变化。单个障碍物消失（被炸毁、熄灭等）表现为不再出现在数组中；可伸缩地刺、可移动 TNT、传送点等的位置变化由坐标处理，类型通常保持 `unchanged`。

> 引擎机制说明：`obstacles[].type` 是**视觉/语义分类**，不是单一引擎枚举。游戏中障碍物分散在 `GridEntityType`（如岩石 `GRID_ROCK*`、坑 `GRID_PIT`、地刺 `GRID_SPIKES*`、TNT、大便、锁、压力板、雕像、传送点 `GRID_TELEPORTER`、柱子等）、`EntityType`（如火堆 `ENTITY_FIREPLACE=33`、可移动 TNT `ENTITY_MOVABLE_TNT=292`）和 `EffectVariant`（如碎土块 `DIRT_PATCH=116`）中；需维护 `(实体/网格类型 + Variant/SubType) -> schema type` 映射表。下层入口与地下室入口不放在 `obstacles` 中，由 `room.entrances` 单独直接识别输出；机器、乞丐、猜壳/抓娃娃小游戏等非障碍可交互实体（引擎 `EntityType.ENTITY_SLOT=6`）也不放在 `obstacles` 中，由 `interactables` 输出（见第 11 节）。当前结构只输出类型与位置，未单独建模地刺伸缩、传送点激活、钥匙方块上锁等内部状态。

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
| | `angel_statue` | 天使雕像 | 常见于天使房 |
| | `demon_statue` | 恶魔雕像 | 常见于恶魔房 |
| | `unknown` | 其他/未知 | 兜底 |

依据：灰机 wiki「障碍物」列出的主要类别（石头、大便、火堆、蛛网、炸药桶、地刺、方块、按钮、碎土块、铁轨、传送点，以及恶魔/天使雕像、沟壑等）；wiki.gg 的 Rocks、Poops、Fire Places、Cobwebs、TNT、Spikes、Blocks、Buttons、Dirt Patch、Teleporter 各页面。

### 10.1 `room.entrances[]` 下层入口与地下室入口

数组，每项 `{"type": 枚举, "shape": 枚举, "x": float, "y": float}`，表示当前房间可见的各种下层入口/地下室入口；无入口时输出 `[]`。入口类型、形状与坐标由**主视觉模型每帧直接识别输出**，不使用 `*_change` 延迟识别字段，也不重复出现在 `obstacles` 中。

`type` 枚举：

| 枚举值 | 中文名 | 画面/功能 | 引擎依据 |
|---|---|---|---|
| `downstairs` | 下层入口 | 图像上没有梯子的下层入口，通常进入下一楼层；包含不同楼层最终 Boss 后出现的不同形状活板门、Void 入口传送门、天堂光束；例外：`shape=corpse_big` 是 Corpse II Mother Boss 房中央下落口（进入 Mother 战场而非下一楼层） | `GridEntityType.GRID_TRAPDOOR=17`（`GridEntity_TrapDoor`，多数形状）；`shape=light_beam` 为 `EntityType.ENTITY_EFFECT=1000` + `EffectVariant.HEAVEN_LIGHT_DOOR=39` |
| `crawlspace` | 地下室入口 | 图像上带楼梯/梯子的入口，进入后前往 Crawl Space 特殊夹层；`shape` 固定为 `ladder` | `GridEntityType.GRID_STAIRS=18`（`GridEntity_Stairs`）；实机进入后 `RoomType.ROOM_DUNGEON=16`、`room_index=ROOM_DUNGEON_IDX=-4`、`backdrop=DUNGEON=29` |

`shape` 枚举（`type=downstairs` 可用前 10 项；`type=crawlspace` 固定 `ladder`）：

| 枚举值 | 下层入口形状 | 画面/触发楼层与最终 Boss | 引擎/资源依据 |
|---|---|---|---|
| `standard` | 普通活板门 | 默认下层入口；未被特殊形状规则覆盖的多数普通楼层/Boss 房入口（如 Basement、Caves、Depths I、Sheol/Cathedral 系普通活板门等） | `GRID_TRAPDOOR=17` 默认变体；`gfx/grid/Door_11_TrapDoor.anm2` |
| `wombhole` | 红色血肉子宫洞 | 通往 Womb 的第一/第二层入口活板门；如 Depths II 的 Mom 后与 Womb I 后下层入口（`LevelStage` 6/7 非特殊房间上下文） | `GRID_TRAPDOOR=17` + `gfx/grid/Door_11_Wombhole.anm2` + 默认贴图 `gfx/grid/door_11_wombhole.png`（实机确认红色带刺圆洞） |
| `wombhole_blue` | 蓝色子宫洞 | `ROOM_BLUE_WOOM_IDX=-8` 的 Entrance Room（背景 `BLUE_WOMB_PASS=27`）内、通往 ???（Blue Womb）楼层的蓝色活板门；Mom's Heart / It Lives 在 30:00 内并满足解锁条件时可达 | `GRID_TRAPDOOR=17` + `Door_11_Wombhole.anm2` + `gfx/grid/door_11_wombhole_blue.png`（实机确认蓝色圆洞） |
| `corpsehole` | 腐尸洞 | Corpse I（`LevelStage=7` 且 `StageType∈{4,5}`）普通活板门（通往 Corpse II）；以及 Mausoleum/Gehenna II 击败 Mom's Heart 后原 Womb II 入口转变而成的 Corpse 入口 | `GRID_TRAPDOOR=17` + `Door_11_Wombhole.anm2` + `gfx/grid/door_11_corpsehole.png`（实机确认 Corpse I 为暗绿/黑圆洞） |
| `downpour` | 下水道活板门 | `RoomType.ROOM_SECRET_EXIT=27` 且 `RoomConfig.Subtype=1`（Secret Exit (downpour)，布局 variants=2..6，背景 36）的 Secret Exit 房间内；Basement/Cellar/Burning Basement I/II 最终 Boss 后出现，通往 Downpour/Dross | `GRID_TRAPDOOR=17` + `gfx/grid/trapdoor_downpour.anm2` |
| `mines` | 矿洞活板门 | `ROOM_SECRET_EXIT=27` 且 `Subtype=2`（Secret Exit (mines)，variants=7..13，背景 23）；Caves/Catacombs/Flooded Caves I/II 或 Downpour/Dross II 最终 Boss 后出现，通往 Mines/Ashpit；源码还会生成 `Trap Door Cover`（Entity 1000.139） | `GRID_TRAPDOOR=17` + `gfx/grid/trapdoor_mines.anm2` |
| `mausoleum` | 陵墓活板门 | `ROOM_SECRET_EXIT=27` 且 `Subtype=3`（Secret Exit (mausoleum)，variants=14..18，背景 38）；Mines/Ashpit II 或 Depths/Necropolis/Dank Depths I 最终 Boss 后出现（Depths II 的 Mom 后不出现），通往 Mausoleum/Gehenna | `GRID_TRAPDOOR=17` + `gfx/grid/trapdoor_mausoleum.anm2` |
| `void_portal` | 虚空入口传送门 | `Stage=9`（???）的 `ROOM_THE_VOID_IDX=-9` Entrance Room 内固定入口传送门（Hush 后可开启）；以及 Mom/Mom's Heart/It Lives/Isaac/Satan/???/The Lamb/Mega Satan/Mother 等主要 Boss 后按概率/解锁条件生成、通往 The Void 的 Gateway to The Void | `GRID_TRAPDOOR=17`，`save_state.variant=1`、`var_data=0`；`gfx/grid/VoidTrapdoor.anm2`（实机确认紫色漩涡） |
| `light_beam` | 天堂光束 | 通往 Cathedral 的光束入口；Mom's Heart / It Lives（Womb II 等）及 Hush 等最终 Boss 后出现 | `EntityType.ENTITY_EFFECT=1000`，`EffectVariant.HEAVEN_LIGHT_DOOR=39`，`subtype=0`；`gfx/1000.039_Heaven Door.anm2` |
| `corpse_big` | Corpse II Mother 大洞 | Corpse II Mother Boss 房中央大洞；进入后落入 Mother 战场，**不是下一楼层入口**，作为唯一例外形状单独覆盖 | `GRID_TRAPDOOR=17`；`gfx/grid/trapdoor_corpse_big.anm2`；`RoomType.ROOM_BOSS=5` + `RoomConfig.Subtype=88`（Mother，布局 variant=6000），实机 Boss 房内默认存在 |
| `ladder` | 地下室梯子/楼梯入口 | `type=crawlspace` 专用；带楼梯/梯子的地下室入口，进入 Crawl Space 特殊夹层 | `GRID_STAIRS=18`；进入 `RoomType.ROOM_DUNGEON=16`、`room_index=ROOM_DUNGEON_IDX=-4` |

- `x`/`y` 为入口可见中心点归一化坐标（相对整张输入画面）。
- 一个房间可以同时出现多种入口，因此使用数组；不要使用 `obstacles` 的 `trapdoor` / `stairs` / `crawlspace_hatch` 旧口径。
- 楼层/背景主题不是本字段内容：本字段只识别当前房间内的入口对象，不输出所在楼层；但不同形状下层入口是必须覆盖的 case（见 catalog 与数据集计划）。
- 类型兼容：`type=downstairs` 时 `shape` 取前 10 项（不能是 `ladder`）；`type=crawlspace` 时 `shape` 必须为 `ladder`。

### 11. `interactables` 可交互实体（机器 / 乞丐 / 小游戏等）

数组，每项 `{"type": 枚举, "x": float, "y": float}`，表示当前房间可见的、非障碍、非拾取物/宝箱/门/入口的可交互实体（机器、乞丐、猜壳/抓娃娃小游戏及隐藏变体）。`type` 与可见中心坐标由**主视觉模型每帧直接识别输出**，不使用 `type_change` 缓存；无此类实体时输出 `[]`。

| 字段 | 类型 | 说明 |
|---|---|---|
| `type` | enum | 可交互实体类型，对应引擎 `EntityType.ENTITY_SLOT=6` 的 18 个 Variant（见下表） |
| `x` | float | 可交互实体可见中心点归一化 x（相对整张输入画面） |
| `y` | float | 可交互实体可见中心点归一化 y（相对整张输入画面） |

**`interactables[].type` 枚举（v1.7.9b 全 18 个 `EntityType.ENTITY_SLOT=6` Variant）：**

| 枚举值 | 中文名 | 引擎依据（EntityType 6 Variant / 动画） | 交互机制（wiki 与本地源码核对） |
|---|---|---|---|
| `slot_machine` | 老虎机 | 6.1 / `006.001_Slot Machine.anm2` | 碰撞消耗 1 硬币转动老虎机，概率给出炸弹/钥匙/心/药丸/硬币/苍蝇等奖励（也可能无奖励或自毁）；被爆炸破坏时掉落奖励；常见于 Arcade、Secret Room 等，可由 X-Wheel of Fortune 生成。 |
| `blood_donation_machine` | 献血机 | 6.2 / `006.002_Blood Donation Machine.anm2` | 碰撞扣除半颗心（Womb 及之后楼层扣除一整颗心），概率给出 1~2 枚硬币（Hard 模式 1 枚）或稀有 Child's Heart；每次捐献有概率爆炸并给出 Blood Bag/IV Bag；可用炸弹炸毁。 |
| `fortune_telling_machine` | 算命机 | 6.3 / `006.003_Fortune Telling Machine.anm2` | 碰撞消耗 1 硬币，显示占卜文本/特殊种子，或概率掉落饰品、魂心、卡牌/符文、Crystal Ball；有概率自毁或被炸毁。 |
| `beggar` | 普通乞丐 | 6.4 / `006.004_Beggar.anm2` | 碰撞消耗 1 硬币，概率掉落心、炸弹、钥匙、卡牌、食物类道具或 Beggar 物品池道具；给出道具后消失；可被炸毁。 |
| `devil_beggar` | 恶魔乞丐 | 6.5 / `006.005_Devil Beggar.anm2` | 碰撞消耗半颗心（Chapter 4 及之后消耗一整颗心），概率掉落药丸、卡牌、饰品或 Devil Beggar 物品池道具；给出道具后消失；可被炸毁并生成蜘蛛。 |
| `shell_game` | 壳牌游戏 | 6.6 / `006.006_Shell Game.anm2` | 碰撞消耗 1 硬币开始三选一猜壳小游戏：猜中获得对应拾取物（含 Skatole），失败生成 Attack Fly；Skatole 给出后消失。 |
| `key_master` | 钥匙大师 | 6.7 / `006.007_Key Master.anm2` | 碰撞消耗 1 钥匙，概率掉落随机宝箱、Paper Clip 或 Key Master 物品池道具；给出道具或 Paper Clip 后消失；可被炸毁。 |
| `donation_machine` | 捐款机 / 存款机 | 6.8 / `006.008_DonationMachine.anm2` | 碰撞消耗 1 硬币并持久累计商店捐款，可能卡机（本局后续捐款机也会卡住）并推动商店升级/解锁；累计达到 1000 时爆炸重置；可被炸毁并掉落硬币、减少累计。 |
| `bomb_bum` | 炸弹乞丐 | 6.9 / `006.009_Bomb Bum.anm2` | 碰撞消耗 1 炸弹，概率掉落 1~3 硬币、心或 Bomb Bum 物品池道具；给出道具后消失；免疫普通炸弹，被炸时会生成若干 Troll Bomb（特殊处决伤害除外）。 |
| `shop_restock_machine` | 商店补货机 | 6.10 / `006.010_RestockMachine.anm2` | 碰撞消耗 1 硬币：在商店/Black Market 中重抽在售物品与拾取物并补满空货架，其他房间重抽房内物品；连续触发后可能损坏，可被炸毁。 |
| `greed_donation_machine` | Greed 捐款机 | 6.11 / `006.011_GreedDonationMachine.anm2` | 碰撞消耗 1 硬币并持久累计 Greed/Greedier 捐款（卡机概率按角色累计）；累计达到 1000 时爆炸；出现在 Greed/Greedier 的 Ultra Greed 战后。 |
| `moms_dressing_table` | 妈妈的梳妆台 | 6.12 / `006.012_MomDressingTable.anm2` | 碰撞随机改变角色外观（仅显示少量道具外观）；被爆炸破坏后掉落 1~4 药丸，1% 概率给出 Mom's 系列道具。 |
| `battery_bum` | 电池乞丐 | 6.13 / `006.013_Battery Bum.anm2` | 碰撞消耗 1 硬币，概率给主动道具充能 1~3 格，或掉落电池、Battery Bum 物品池道具、饰品；给出道具或饰品后消失；可被炸毁。 |
| `isaac_secret` | 隐藏以撒（Isaac (secret)） | 6.14 / `006.014_Isaac.anm2` | 本地 `entities2.xml` 的 EntityType 6 Variant 14 隐藏特殊变体；wiki 机器/乞丐页面无独立玩法条目。实机 probe 中可见，玩家触碰后实体消失；为覆盖 EntityType 6 全部 Variant 保留。 |
| `hell_game` | 地狱游戏 | 6.15 / `006.015_Hell Game.anm2` | 碰撞按 Devil Beggar 规则消耗生命开始三选一猜壳小游戏：猜中获得黑心、蓝蜘蛛、炸弹、钥匙、硬币、卡牌或 Devil 物品池道具；失败生成蜘蛛；可被炸毁并生成蜘蛛。 |
| `crane_game` | 抓娃娃机 | 6.16 / `006.016_Crane Game.anm2` | 碰撞消耗 5 硬币启动抓取，机器中央展示一个物品；有 25% 概率成功并在底座生成该物品，给出 3 次奖品后爆炸；可被炸毁掉落拾取物。 |
| `confessional` | 告解室 | 6.17 / `006.017_Confessional.anm2` | 碰撞按 Blood Donation Machine 规则扣血，概率获得魂心/永恒心、移除碎心或诅咒、提升本层天使房概率，或爆炸给出 Angel 物品/Redemption；可被炸毁。 |
| `rotten_beggar` | 腐烂乞丐 | 6.18 / `006.018_Rotten Beggar.anm2` | 碰撞消耗 1 硬币，概率生成蓝苍蝇/蓝蜘蛛，或掉落腐心、骨心、相关饰品、Rotten Beggar 物品池道具；给出道具后消失；可被炸毁并生成小蛆虫。 |

- 引擎对应：全部为 `EntityType.ENTITY_SLOT = 6` 的 Variant 1~18（`EntityType` 枚举、`entities2.xml` 及反编译 `FUN_00639870` 的 slot 分支）。当前目标版本 v1.7.9b 本地数据不存在 Repentance+ 的 Revive Machine（variant 19）；`isaac_secret` 为本地资源保留的隐藏特殊变体，不属于常规机器/乞丐玩法，但为保证 `EntityType=6` 全部 Variant 不遗漏一并纳入。
- **不重不漏边界**：`interactables` 不重复写入 `enemies`、`obstacles`、`pickups`、`pedestal_items`、`chests` 或 `room.entrances`；被破坏/消耗/消失后从数组移除。Crane Game 内部展示的奖品在仍位于机器内时不单独输出为 `pedestal_items`；支付成功并生成独立底座物品后再按 `pedestal_items` 输出。
- 当前仅输出类型与位置，不建模卡机、损坏、已使用次数、支付进度等内部状态；状态变化体现为实体外观仍存在时类型不变，或消失/被替换后数组项移除/类型变化。

### 12. 掉落物 `pickups`、收藏品 `pedestal_items`、持有物品 `held_items` 与宝箱 `chests`

#### 12.1 `pickups`（非宝箱拾取物）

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
| `pill` 药丸 | `subtype: null`；`detail` 具体药丸名称/编号（未鉴定时可为空，或约定颜色外观 `PillColor` 编码）；使用 `detail_change` |
| `trinket` 饰品 | `subtype: null`；`detail` 具体饰品名或编号；使用 `detail_change` |
| `poop` 便便拾取物 | `small_poop` 小屎块；`big_poop` 大屎块（Tainted??? 专属，替代炸弹掉落；引擎 `PickupVariant.PICKUP_POOP=42`，`PoopPickupSubType` 0/1）；`detail_change` 为 `null` |
| `other` / `unknown` | 兜底（`subtype` 可为具体字符串或 `null`；`detail_change` 为 `null`） |

- `detail_change`：仅 `card`/`rune`/`pill`/`trinket` 使用，主视觉模型输出 `unchanged`/`changed`/`appeared`/`unknown`；其他类别固定为 `null`。
- `detail`：具体身份名称或编号。主视觉模型置 `null`；`changed`/`appeared`/`unknown` 时由专门识别模型回填，`unchanged` 时由上层缓存回填。
- 四类物品具体种类繁多、480p 下图标小且相似；主模型只需定位并判断是否出现/变化。掉落物被拾取后从数组移除，上层清理对应缓存。
- 引擎枚举映射：`heart` = `HeartSubType` 12 项；`coin` = `CoinSubType` 7 项；`key` = `KeySubType` 4 项（`key_ring` 对应 `KEY_DOUBLEPACK`）；`battery` = `BatterySubType` 4 项（`lil_battery` 对应 `BATTERY_NORMAL`）；`bag` = `SackSubType` 2 项（`grab_bag` 对应 `SACK_NORMAL`）；`bomb` 的 7 个常规子类型对应 `BombSubType` 1~7，`throwable_bomb` 实际为独立 `PickupVariant.PICKUP_THROWABLEBOMB=41`；`poop` 为 `PickupVariant.PICKUP_POOP=42`。

#### 12.2 `chests`

每项 `{"type_change": 变化状态, "type": 枚举|null, "x": float, "y": float}`。`type_change` 由主视觉模型输出；`type` 在主视觉模型输出时为 `null`，变化时由专门识别模型回填，未变化时由上层缓存回填。仅输出当前可见的**未打开**宝箱；引擎 `ChestSubType` 的 `OPENED=0` / `CLOSED=1` 状态不进入本数组（已打开箱子不输出）。wiki「Chests」列出的箱子类型：

| 枚举值 | 中文名 | 引擎 PickupVariant | 说明 |
|---|---|---|---|
| `chest` | 普通箱子 | 50 | 无需条件即可打开 |
| `locked_chest` | 金箱子 / 锁住的箱子（Golden Chest） | 60 | 需要钥匙 |
| `red_chest` | 红箱子 | 360 | 常见于恶魔房/诅咒房，可能传送、给道具/药丸/蓝苍蝇等 |
| `bomb_chest` | 炸弹箱子 / 石头箱子（Stone Chest） | 51 | 只能被爆炸打开，奖励同金箱子 |
| `eternal_chest` | 永恒箱子 | 53 | 蓝色发光，打开后可能重新关上 |
| `spiked_chest` | 尖刺箱子 | 52 | 打开时受半心伤害（除非有免疫） |
| `mimic_chest` | 拟态箱子（AB+） | 54 | 靠近后变成敌人（Mimic） |
| `old_chest` | 旧箱子 | 55 | 需钥匙，奖励为饰品/掉落等 |
| `wooden_chest` | 木箱子 | 56 | 奖励为卡牌/符文或药丸，或木箱子道具 |
| `mega_chest` | 巨型箱子 | 57 | 需 1~7 把钥匙，奖励大量物品/掉落 |
| `big_chest` | 大箱子（Big Chest） | 340 | 引擎独立变体（代码独立处理；具体外观/出现条件以游戏数据为准） |
| `haunted_chest` | 幽灵箱子 | 58 | 被 Polty 附身，靠近会扔箱子并造成碰撞伤害 |
| `moms_chest` | 妈妈的箱子 | 390 | 出现在家（Home），首次给饰品，之后给妈妈的箱子道具池 |

> 注：wiki 页面正文说“十一种箱子”，但页面实际列出以上 12 个标题（含 `Mom's Chest`），这里按页面标题保留并额外补入引擎 `PICKUP_BIGCHEST=340`。

#### 12.3 `pedestal_items`（底座/地面收藏品道具）

数组，每项 `{"x": float, "y": float, "item_change": 变化状态, "item_id": int|null}`。表示场景中可见的、尚未拾取的收藏品道具展示（引擎 `PickupVariant.PICKUP_COLLECTIBLE=100`，含底座道具、商店/恶魔/天使交易展示等），与普通掉落物 `pickups` 区分。

- `item_change`：由主视觉模型输出，判断道具身份是否发生变化（如新房间/新生成道具为 `appeared`）。
- `item_id`：道具编号（Collectible ID）。主视觉模型置 `null`；`changed`/`appeared`/`unknown` 时由专门识别模型回填，`unchanged` 时由上层缓存回填。
- 道具被拾取/消失后从数组移除，由上层清理缓存。

#### 12.4 `held_items`（角色持有的饰品/卡牌/药丸/符文）

数组，每项 `{"category": 类别, "slot": int, "detail_change": 变化状态, "detail": string|null}`。表示 HUD 上角色当前持有的饰品、卡牌、符文/魂石、药丸（区别于 `pickups` 中的地面掉落物，也区别于 `active_items` 的口袋主动道具）。

- `category`：`trinket` / `card` / `rune` / `pill`。
- `slot`：同类别中的槽位序号（从 0 开始，按引擎口袋物品槽/饰品索引或画面显示顺序排列），用于稳定追踪同一槽位的身份变化。
- `detail_change`：由主视觉模型输出身份变化状态。
- `detail`：具体身份。`card`/`rune` 记录 `Card` 枚举 ID 或名称；`pill` 记录 `PillColor`（颜色外观）编号/描述或已鉴定名称（引擎效果为 `PillEffect`，外观识别通常只能先拿 `PillColor`）；`trinket` 记录 `TrinketType` 枚举 ID 或名称。主视觉模型置 `null`；变化时由专门识别模型回填，未变化时由上层缓存回填。
- 被使用/丢弃后从数组移除；同一类别有多件时由 `slot` 区分。

### 13. `room` 当前房间

```json
"room": {
  "shape": "normal",
  "doors": [
    {"x": 0.50, "y": 0.11, "side": "up", "type_change": "unchanged", "type": null, "state": "open"}
  ]
}
```

#### 13.1 `shape` 房间形状

灰机 wiki「房间」的「房间尺寸」表（Repentance）：

| 枚举值 | 引擎 `RoomShape` | 中文名 | 比例 | 尺寸（格） |
|---|---|---|---|---|
| `normal` | `ROOMSHAPE_1x1` (1) | 标准房间 | 1×1 | 13×7 |
| `closet_wide` | `ROOMSHAPE_IH` (2) | 横向贮藏室 | 1×0.5 | 13×3 |
| `closet_tall` | `ROOMSHAPE_IV` (3) | 纵向贮藏室 | 0.5×1 | 5×7 |
| `tall` | `ROOMSHAPE_1x2` (4) | 两倍高 | 1×2 | 13×14 |
| `tall_tight` | `ROOMSHAPE_IIV` (5) | 竖长走廊 | 0.5×2 | 5×14 |
| `wide` | `ROOMSHAPE_2x1` (6) | 两倍宽 | 2×1 | 26×7 |
| `wide_tight` | `ROOMSHAPE_IIH` (7) | 横长走廊 | 2×0.5 | 26×3 |
| `large` | `ROOMSHAPE_2x2` (8) | 大房间 | 2×2 | 26×14 |
| `L1` | `ROOMSHAPE_LTL` (9) | L 型房间（缺左上角） | 2×2 − 1×1 | 26×14 − 13×7 |
| `L2` | `ROOMSHAPE_LTR` (10) | L 型房间（缺右上角） | 2×2 − 1×1 | 26×14 − 13×7 |
| `L3` | `ROOMSHAPE_LBL` (11) | L 型房间（缺左下角） | 2×2 − 1×1 | 26×14 − 13×7 |
| `L4` | `ROOMSHAPE_LBR` (12) | L 型房间（缺右下角） | 2×2 − 1×1 | 26×14 − 13×7 |
| `closet_tiny` | 特殊横向贮藏室布局（非独立 `RoomShape`，布局空间一半不可见） | 特殊 0.5×0.5 贮藏室（Repentance 新增，仅家层两间 + 死亡证明楼层初始房） | 0.5×0.5 | 7×3 |

> 注：引擎 `RoomShape` 只有 12 个值（上表前 12 行）；`closet_tiny` 是特殊布局的视觉分类，不是独立 `RoomShape` 枚举。灰机 wiki 房间页正文另写的“普通大小 15 格长×9 格宽”与表格 13×7 口径不一致（可能一个含墙体一个不含）。

#### 13.2 `doors[]`

| 字段 | 类型 | 说明 |
|---|---|---|
| `x`, `y` | float | 门（门洞中心）在整张画面中的归一化坐标 |
| `side` | enum | `up` / `down` / `left` / `right`（门所在墙面/朝向） |
| `type_change` | enum | 门类型变化状态（`unchanged` / `changed` / `appeared` / `unknown`），由主视觉模型输出 |
| `type` | enum \| null | 门的具体类型，见下表；主视觉模型置 `null`，变化时由专门识别模型回填，未变化时由上层缓存回填 |
| `state` | enum | 门状态：`open` = 引擎 `DoorState.STATE_OPEN`（已开启可通行）；`closed` = `STATE_CLOSED`（关闭，如战斗中关上的普通门；`STATE_INIT` 按未知/关闭处理）；`chained` = `STATE_ONE_CHAIN`；`cracked` = `STATE_HALF_CRACKED`；`locked` = 处于上锁需钥匙/条件状态（`IsLocked` 等）；`blocked` = 封死/不可正常开启（如 `IsBusted` 或特殊阻挡）；`unknown` |

> 门类型种类多且在房间内固定不变，适合变化检测：主视觉模型随房间输出 `type_change`，仅在新房间/门变化时调用专门识别模型。`state` 仍由主视觉模型每帧输出。
>
> 引擎机制说明：游戏没有单一「门类型枚举」。反编译门渲染函数 `FUN_006dda40` 根据 `CurrentRoomType`/`TargetRoomType`、门槽位、特殊道具/事件标记选择门动画，再叠加双锁/裂纹/栅栏等额外贴图（如 `door_16_doublelock`、`door_18_crackeddoor`、`door_17_bardoor`）；`locked` / `double_locked` / `boarded` 等属于视觉叠加或状态判定，`state` 需要结合 `GridEntityDoor.State` 与 `IsLocked` / `IsBusted` 判定。数据导出时需维护 `(CurrentRoomType/TargetRoomType + 特殊标志/贴图) -> schema type` 映射表。

**`doors[].type` 枚举（v0.3 按反编译门动画贴图补充整理）：**

| 分组 | 枚举值 | 说明 |
|---|---|---|
| 普通/通用 | `normal` | 普通门（`Door_01_NormalDoor`） |
| | `locked` | 上锁的门（需 1 把钥匙；视觉叠加/锁定状态） |
| | `double_locked` | 双锁门（需 2 把钥匙，如宝库/骰子房；叠加 `door_16_doublelock`） |
| | `boarded` | 木板/栅栏封住的门（需炸弹炸开；叠加 `door_17_bardoor` 等） |
| 房间功能门 | `treasure` | 宝箱房门（`Door_02_TreasureRoomDoor` 系列） |
| | `boss` | 头目房门（`Door_10_BossRoomDoor`；小头目房同用头目门外观） |
| | `challenge` | 挑战/伏击房门（`Door_03_AmbushRoomDoor`） |
| | `boss_challenge` | 头目挑战房门（`Door_09_BossAmbushRoomDoor`） |
| | `curse` | 诅咒房门（带刺） |
| | `sacrifice` | 献祭房门（`Door_04_SelfSacrificeRoomDoor`） |
| | `shop` | 商店门（`door_00_shopdoor`） |
| | `library` | 图书馆门（`door_13_librarydoor`） |
| | `vault` | 宝库门（`door_02b_chestroomdoor`，引擎房间类型 `ROOM_CHEST=20`） |
| | `dice` | 骰子房门（`door_00_diceroomdoor`，引擎 `ROOM_DICE=21`） |
| | `planetarium` | 星象房门（`Door_00x_PlanetariumDoor`，`ROOM_PLANETARIUM=24`） |
| | `devil` | 恶魔房门（`Door_07_DevilRoomDoor`） |
| | `angel` | 天使房门（`Door_07_HolyRoomDoor`） |
| | `secret` | 隐藏房入口（`Door_08_HoleInWall` 及暗室变体） |
| | `red` | 红色房间门（`door_00_reddoor` / `door_closet_red` 等） |
| | `mirror` | 镜子门（`door_downpour_mirror`，下水道/污水井） |
| | `arcade` | 街机/赌博房门（`Door_05_ArcadeRoomDoor`，`ROOM_ARCADE=9`） |
| 特殊/剧情 | `house` | 房屋门（`Door_House` / `door_house_cracked`） |
| | `strange` | 奇怪的门（A Strange Door） |
| | `hush` | Hush 门（`door_30_HushDoor`） |
| | `moms_heart` | 妈妈的心脏房门（`Door_MomsHeart`） |
| | `boss_rush` | 头目车轮战房门（`Door_15_BossRushDoor`，`ROOM_BOSSRUSH=17`） |
| | `mega_satan` | 超级撒但房门（`Door_24_MegaSatanDoor`） |
| | `downpour_entrance` | 下水道/污水井入口门（`Door_Downpour`） |
| | `mines_entrance` | 矿洞/灰坑入口门（`Door_Mines`） |
| | `mausoleum_entrance` | 陵墓/炼狱入口门（`Door_Mausoleum` / `Door_Mausoleum_Alt`） |
| | `mineshaft` | 矿车门（`door_mines_mineshaft_light/dark`） |
| | `blue_womb` | 蓝色子宫门（`door_29_doortobluewomb` / 蓝色子宫入口洞变体） |
| | `greed_exit` | 贪婪模式出口门（`Door_32_ExitDoor`，`ROOM_GREED_EXIT=23`） |
| | `unknown` | 其他/未知 |

> 说明：表中引擎房间类型/贴图名为反编译与游戏资源核对结果；最终渲染仍可能受楼层主题、事件状态和叠加贴图影响，数据标注阶段需按实际游戏状态做映射。

#### 13.3 `entrances[]`

| 字段 | 类型 | 说明 |
|---|---|---|
| `type` | enum | `downstairs` = 下层入口（无梯子的下层入口；通常进入下一楼层，`corpse_big` 为 Corpse II Mother Boss 房下落口例外）；`crawlspace` = 地下室入口（带楼梯/梯子，进入 Crawl Space 特殊夹层，`shape` 固定 `ladder`） |
| `shape` | enum | 入口视觉形状：`standard`、`wombhole`、`wombhole_blue`、`corpsehole`、`downpour`、`mines`、`mausoleum`、`void_portal`、`light_beam`、`corpse_big`（以上仅 `downstairs`）、`ladder`（仅 `crawlspace`） |
| `x`, `y` | float | 入口可见中心点归一化坐标 |

`room.entrances` 是主视觉模型直接识别的逐帧输出（不走 `type_change` 缓存），与 `obstacles[].type` 中的障碍物身份分类分离。引擎对应关系：多数 `downstairs` 形状对应 `GridEntityType.GRID_TRAPDOOR=17`（具体动画/贴图见 10.1 表），`light_beam` 对应 `EntityEffect 1000.39`（`HEAVEN_LIGHT_DOOR`），`crawlspace` 对应 `GridEntityType.GRID_STAIRS=18`；实机验证从 `GRID_STAIRS` 入口进入后当前房间变为 `ROOM_DUNGEON=16`（`ROOM_DUNGEON_IDX=-4`）的 Crawl Space 夹层。

### 14. `creeps` 地面水迹（Creep）

数组，每项 `{"x": float, "y": float, "x_min": float, "y_min": float, "x_max": float, "y_max": float}`。表示当前画面中地面上的各种水迹/液体水迹（Creep）。不区分颜色、类型或来源，每片视觉上连续的水迹输出一条，`x`/`y` 为其可见范围中心点，`x_min`/`y_min`/`x_max`/`y_max` 为其可见范围轴对齐包围盒（相对整张画面归一化 `[0,1]`）；无 水迹时输出 `[]`。水迹为动态地面效果，不参与 `*_change` 身份变化检测，由主视觉模型每帧直接输出。

- 合并约定：彼此相接/重叠的水迹按视觉连续区域视为一片；被障碍物/角色等遮挡导致不连续时按可见部分或实际视觉连续区域判断。

## 四、待游戏本体确认的点

1. **门类型/状态映射表**：v0.3 已按反编译门渲染逻辑与贴图补齐 `arcade` / `house` / `hush` 等类型及 `chained` / `cracked` 状态；仍需在数据生成阶段建立 `(RoomType + 贴图/标志) -> schema type/state` 的完整校验表。
2. **障碍物视觉分类与引擎变体映射表**：`obstacles[].type` 为跨 `GridEntityType` / `EntityType` / `EffectVariant` 的视觉语义分类，需维护 `(Type/Variant/SubType) -> schema type` 映射并校验覆盖。
3. **`big_chest`、`giga_bombs` 与 `poop_count` 的画面口径**：引擎中均存在对应变体/计数（`PICKUP_BIGCHEST=340`、`GetNumGigaBombs`、Tainted??? 便便计数），需在实机/截图中确认其 HUD/场景外观与模型输出取值。
4. **Duality 概率符号形态**：`duality=true` 时 `devil`/`angel` 统一约定为 `null`，符号外观细节可在数据采集时再校准。

## 五、游戏机制信息来源

- 本地反编译产物：`runs/decompiled/`（基于 v1.7.9b `runs/game/isaac-ng.exe`，含伪代码、字符串表；重点核对 `FUN_006dda40` 门渲染、`FUN_006eea50` 下层活板门形状/贴图选择（`FUN_0071b600`、`FUN_00718ae0`）、`FUN_00639870` Entity_Slot（EntityType 6）全部 Variant 分支、`FUN_008f98b0` 血量 HUD、`FUN_00908710` Found HUD 数值格式、`FUN_005ed040` 水迹归属判定等）以及游戏随附 Lua 枚举/脚本 `runs/game/resources/scripts/enums.lua`。
- 灰机 wiki「以撒的结合中文维基」：房间、障碍物、掉落物、属性、恶魔房、天使房、水迹等页面（直连受 Cloudflare 限制，使用 Wayback Machine 快照，含 2026 年快照）。
- 官方英文 wiki（bindingofisaacrebirth.wiki.gg）：Attributes、Health、HUD、Active item、Hearts、Chests、Coins、Bombs、Keys、Batteries、Grab Bag、Obstacles 子页面（Rocks、Poops、Fire Places、Cobwebs、TNT、Spikes、Blocks、Buttons、Dirt Patch、Teleporter）、Machines（Slot Machine、Fortune Telling Machine、Blood Donation Machine、Shop Restock Machine、Mom's Dressing Table、Crane Game、Confessional、Donation Machine、Greed Donation Machine）、Beggar（Beggar、Devil Beggar、Key Master、Bomb Bum、Battery Bum、Rotten Beggar、Shell Game、Hell Game）、Donation Machine、Greed Donation Machine、Champions、Death、Isaac's Last Will、Endings 等页面（当前 Repentance 内容；Revive Machine 标注为 Repentance+，不在 v1.7.9b 目标范围）。
