# 第 2 类：固定 HUD 与叠加信息

对应顶层字段：`hud`（`object | null`）。

## 前提与边界

- 仅单人游戏，不考虑多人/合作模式 HUD。
- 默认 HUD 开启；默认不显示游戏时间与记分。
- 小地图默认处于小地图状态；当前是否打开大地图由外部信息提供（`big_map_open`）。
- 不识别最近获得道具、拾取短时提示、游戏内提示/通知、游戏指示器、计时、记分与模式状态。
- 小地图属于 HUD 抽象信息，不是第 6 类真实房间结构；主动道具/饰品/卡牌药丸的 HUD 图标属于第 2 类；Boss 血条属于第 2 类，Boss 本体属于第 4 类；暂停界面中的属性/物品页面属于非游戏内画面，不归入第 2 类。
- **所有字段均允许 `null`** 表示识别失败/未知/不适用；`[]` 表示已确认无内容。

```json
"hud": {
  "health": {},
  "active_items": [],
  "held_items": {},
  "resources": {},
  "found_hud": {},
  "map": {},
  "boss_health_bar": {}
}
```

`hud` 整体识别失败时为 `null`。

## 2.1 `hud.health` 血量与生存状态

类型：`object | null`。

| 字段 | 类型 | 说明 |
|---|---|---|
| `visible` | bool \| null | 血条整体是否可见；`false` 表示被未知诅咒等隐藏，此时后续字段为 `null`；`null` 表示无法判断 |
| `hearts` | array \| null | 按 HUD 显示顺序（从左到右、从上到下）排列的心槽列表；每项 `{"type": ..., "fill": ...}` |
| `hearts[].type` | enum \| null | `red`、`rotten`、`soul`、`black`、`bone`、`rotten_bone`、`broken`、`coin` |
| `hearts[].fill` | enum \| null | `full`、`half`、`empty`；具体 `type×fill` 合法组合在 schema/校验中按引擎 HUD 分支约束 |
| `eternal_heart` | bool \| null | 是否存在永恒之心叠层标记 |
| `gold_heart` | bool \| null | 是否存在金心描边标记 |

## 2.2 `hud.active_items` 主动道具栏与充能

类型：`array | null`。仅输出当前可见的已占用槽位；无任何可见主动槽位时为 `[]`。

每项：

```json
{
  "slot": "primary",
  "selected": true,
  "item_id": 105,
  "charge_mode": "rooms",
  "charge": 3,
  "full": null,
  "overcharge": 0,
  "extra_hud": []
}
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `slot` | enum \| null | `primary`（`SLOT_PRIMARY`）、`secondary`（`SLOT_SECONDARY`/书包）、`pocket`（`SLOT_POCKET`）、`pocket_single_use`（`SLOT_POCKET2`） |
| `selected` | bool \| null | 主/副主动槽当前是否选中；`pocket`/`pocket_single_use` 不参与切换，不适用时为 `null` |
| `item_id` | int \| null | 收藏品 ID；空槽不输出条目；已显示但无法识别时保留条目并置 `null` |
| `charge_mode` | enum \| null | `rooms`、`timed`、`special`、`none`、`null`；**不由视觉模型判断**，由程序根据 `item_id` 查本地 `ItemConfig`/`items.xml` 回填：`chargetype=normal` → `rooms`；`timed` → `timed`；`special` → `special`；无充能条/`maxcharges=0` → `none`；`item_id` 未知时为 `null` |
| `charge` | int \| null | 当画面中充能条**有分隔刻度**时，当前已填充的刻度数（非负整数）；充能条无刻度或无充能条时为 `null` |
| `full` | bool \| null | 当画面中充能条**没有分隔刻度**时，只判断是否充满：`true` = 充满/可用，`false` = 未充满；有刻度、无充能条或不适用时为 `null` |
| `overcharge` | int \| null | 黄色过充能层（The Battery/Mega Battery 等造成的额外充能）已填充的刻度数；`0` = 确认无过充能；不适用或无法判断为 `null` |
| `extra_hud` | array \| null | 道具专属 HUD 图标/状态列表；**有无及条目 `kind` 由程序根据 `item_id` 查表确定**，模型只负责识别各条目的 `count`/`active`；`[]` 表示程序查表确认无专属 HUD；无法确定时为 `null`；每项见下 |

充能规则：

- **有刻度充能条**：只输出当前刻度数 `charge`。
- **无刻度充能条**：只输出是否充满 `full`，不判断比例。
- `timed` 道具充能条通常无刻度（`maxcharges` 大于 12 的连续条），输出 `full`；`special` 道具既可能有刻度（如 Isaac's Tears 6 格、Alabaster Box 12 格）也可能无刻度（如 Notched Axe、Berserk），按**画面实际刻度有无**选择 `charge` 或 `full`。
- 单帧外观不足以可靠区分 `timed` 与 `special`；`charge_mode` 由程序依据 `item_id` 查表回填。
- `overcharge` 对应 The Battery/Mega Battery 的额外充能层，显示为普通充能条上方的黄色层，与主充能分开记录。The Battery 不影响时间充能（`timed`）道具。
- `extra_hud` 的**有无**及每个条目的 `kind` 由程序根据 `item_id` 查表回填；视觉模型不判断 `kind`，只识别程序给出的各条目的 `count` 与 `active`。`item_id` 未知或查表失败时，`extra_hud` 为 `null`。

`extra_hud[]` 每项：

| 字段 | 类型 | 说明 |
|---|---|---|
| `kind` | enum \| null | **由程序根据 `item_id` 查表回填**，以下固定 20 项之一；`item_id` 未知或查表失败时为 `null` |
| `count` | int \| null | **由视觉模型识别**：专属图标/计数对应数值；不适用时为 `null` |
| `active` | bool \| null | **由视觉模型识别**：二态高亮/特殊外观状态；不适用时为 `null` |

**`extra_hud[].kind` 固定枚举（20 项，由程序查表回填）：**

| kind | 对应道具/条件 | 说明 |
|---|---|---|
| `smelter` | Smelter（479） | 专属 HUD 图标状态 |
| `glowing_hour_glass` | Glowing Hour Glass（422） | 专属图标状态帧 |
| `glass_cannon` | Glass Cannon（352） | 专属图标状态 |
| `broken_glass_cannon` | Broken Glass Cannon（474） | 专属图标状态 |
| `book_of_virtues` | Book of Virtues（584） | 美德之书额外 HUD 图标 |
| `book_of_belial` | Book of Belial（34/59） | 彼列之书额外 HUD 图标 |
| `book_of_virtues_with_belial` | Book of Virtues + Book of Belial | 组合额外 HUD 图标 |
| `mama_mega` | Mama Mega!（483） | 专属图标状态（含金炸弹金色变体） |
| `breath_of_life` | Breath of Life（326） | 专属图标状态 |
| `jar_of_wisps` | Jar of Wisps（685） | 罐内填充/计数（0~12） |
| `urn_of_souls` | Urn of Souls（640） | 灵魂数量图标状态（0~20） |
| `urn_of_souls_belial` | Urn of Souls + Book of Belial/Birthright 联动 | 红色外观变体 + 灵魂数量 |
| `flip` | Flip（711） | 双帧图标状态 |
| `everything_jar` | Everything Jar（720） | 充能/填充图标状态（0~12） |
| `bag_of_crafting` | Bag of Crafting（710） | 背包内容数量/图标状态（0~8） |
| `the_jar` | The Jar（290） | 存储红心数量对应图标帧 |
| `jar_of_flies` | Jar of Flies（434） | 苍蝇数量图标帧（0~20） |
| `d_infinity` | D Infinity（489） | 当前骰子外观帧 |
| `moving_box` | Moving Box（523） | 箱子内容状态的两帧图标 |
| `hold` | Hold（715） | 存储物/小图标显示 |

## 2.3 `hud.held_items` 持有物槽位

类型：`object | null`。

```json
"held_items": {
  "trinkets": [
    {"slot": 0, "trinket_id": 154, "golden": false}
  ],
  "cards_pills": [
    {
      "slot": 0,
      "kind": "pill",
      "card_id": null,
      "pill": {
        "color_id": 3,
        "effect_id": 9,
        "identified": false
      }
    }
  ]
}
```

`trinkets[]`：

| 字段 | 类型 | 说明 |
|---|---|---|
| `slot` | int \| null | 同组槽位序号（从 0 开始，按显示顺序） |
| `trinket_id` | int \| null | 基础 `TrinketType` ID（不含金饰品标志位） |
| `golden` | bool \| null | 是否金饰品外观 |

`cards_pills[]`：

| 字段 | 类型 | 说明 |
|---|---|---|
| `slot` | int \| null | 同组槽位序号（从 0 开始，按显示顺序） |
| `kind` | enum \| null | `card`、`rune`、`soul_stone`、`pill`、`pocket_item`；`pocket_item` 用于 Dice Shard、Cracked Key、Emergency Contact 等特殊口袋物品图标 |
| `card_id` | int \| null | `card`/`rune`/`soul_stone`/`pocket_item` 对应的 `Card` 枚举 ID；`pill` 时为 `null` |
| `pill` | object \| null | 仅 `kind=pill` 时使用，其他类别为 `null` |
| `pill.color_id` | int \| null | 药丸外观 `PillColor` ID，视觉识别 |
| `pill.effect_id` | int \| null | 实际 `PillEffect` ID，由程序按本局（种子相关）外观→实际映射回填 |
| `pill.identified` | bool \| null | `false` 表示 HUD 显示“???”未识别状态；`true` 表示已识别显示 |

## 2.4 `hud.resources` 资源与角色专属计数

类型：`object | null`。

```json
"resources": {
  "coins": 12,
  "bombs": 1,
  "keys": 3,
  "golden_key": false,
  "golden_bomb": false,
  "character_specific": {
    "giga_bombs": null,
    "soul_charges": null,
    "blood_charges": null,
    "poop_count": null,
    "poop_mana": null,
    "poop_spell_slots": null
  }
}
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `coins` | int \| null | 硬币数 |
| `bombs` | int \| null | 炸弹数 |
| `keys` | int \| null | 钥匙数 |
| `golden_key` | bool \| null | HUD 钥匙图标为金色 |
| `golden_bomb` | bool \| null | HUD 炸弹图标为金色 |
| `character_specific` | object \| null | 角色专属计数；未适用或未显示时各字段填 `null` |
| `character_specific.giga_bombs` | int \| null | Giga Bomb 数量 |
| `character_specific.soul_charges` | int \| null | Bethany 灵魂充能数 |
| `character_specific.blood_charges` | int \| null | Tainted Bethany 血充能数 |
| `character_specific.poop_count` | int \| null | Tainted ??? 便便计数 |
| `character_specific.poop_mana` | int \| null | Tainted ??? 法力值（源码 `GetPoopMana` / `GetMaxPoopMana`） |
| `character_specific.poop_spell_slots` | array \| null | Tainted ??? 法术槽列表；每项 `{"slot": int\|null, "spell": enum\|null}` |

`poop_spell_slots[].spell` 取值：`poop`、`corny`、`burning`、`stone`、`stinky`、`black`、`holy`、`liquid`、`fart`、`bomb`、`diarrhea`（均可为 `null`）。

## 2.5 `hud.found_hud` 属性与概率

类型：`object | null`。Found HUD 总是开启，**不设置 `visible` 字段**；单个数值无法识别时填 `null`。

```json
"found_hud": {
  "stats": {
    "speed": 1.0,
    "tears": 2.73,
    "damage": 3.5,
    "range": 6.5,
    "shot_speed": 1.0,
    "luck": 0.0
  },
  "deal_chance": {
    "devil": 33.8,
    "angel": 12.5,
    "duality": false
  }
}
```

- `stats`（`object | null`）：`speed`、`tears`、`damage`、`range`、`shot_speed`、`luck`，均为 number \| null；按 HUD 显示值（`%.2f` 口径）。
- `deal_chance`（`object | null`）：
  - `devil` / `angel`：number \| null，0~100 百分比，按 HUD 显示值（`%.1f%%` 口径）；
  - `duality`：bool \| null；
  - **二元性规则**：当 `duality = true` 时，`devil` 与 `angel` 均正常输出且数值相同，不得因二元性将两者置为 `null`。

## 2.6 `hud.map` 小地图与楼层地图

类型：`object | null`。采用**房间级结构**，支持一个房间占据多格地图。

```json
"map": {
  "visible": true,
  "big_map_open": false,
  "rooms": [
    {
      "cells": [
        {"x": 0, "y": 0},
        {"x": 1, "y": 0}
      ],
      "state": "current",
      "room_icon": null,
      "collectible_icon": false,
      "trinket_icon": false,
      "pickup_icons": ["coin"]
    }
  ]
}
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `visible` | bool \| null | 地图是否可见；隐藏时为 `false`，此时后续字段为 `null` |
| `big_map_open` | bool \| null | 外部信息提供的大地图开关；`false` = 小地图，`true` = 完整地图；无信息或无法判断为 `null` |
| `rooms` | array \| null | 可见地图房间列表；`[]` 表示已确认无可见房间 |

`rooms[]`：

| 字段 | 类型 | 说明 |
|---|---|---|
| `cells` | array \| null | 该房间占据的所有地图格坐标，每项 `{"x": int\|null, "y": int\|null}`；坐标以当前房间格集合（包围盒）左上角为 `(0,0)`，x 向右、y 向下；支持 1×N、N×1、2×2、L 形等多格房间 |
| `state` | enum \| null | 房间级状态：`current`、`visited`、`unvisited` |
| `room_icon` | enum \| null | 特殊房间图标类别；**具体枚举待第 6.4 类房间类型设计确认后固定**（当前 schema 暂为 nullable string） |
| `collectible_icon` | bool \| null | 是否显示未拾取收藏品金色星标 |
| `trinket_icon` | bool \| null | 是否显示未拾取饰品银色星标 |
| `pickup_icons` | array \| null | 可见掉落物迷你图标类别列表：`heart`、`coin`、`bomb`、`key`、`battery`、`card`、`pill`、`rune`、`other` |

说明：多格房间只输出一个 `rooms[]` 实例，所有占据格在 `cells` 中列出；`room_icon` 及掉落物/道具图标挂在房间级别，不重复挂到每个格子；特殊房间图标优先于掉落物/道具图标，被隐藏图标不输出。

## 2.7 `hud.boss_health_bar` Boss 血条

类型：`object | null`。

```json
"boss_health_bar": {
  "visible": true,
  "style": "normal",
  "position": "bottom",
  "fill": 0.64
}
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `visible` | bool \| null | Boss 血条是否显示；`false` 时其余字段为 `null` |
| `style` | enum \| null | `normal` = 普通 Boss 血条；`mini` = 小 Boss/mini-boss 血条（小号骷髅）；`static` = Dogma 专属静态/蓝色血条样式；`stone` = Great Gideon 专属石质血条样式 |
| `position` | enum \| null | 实际位置：`top` / `bottom`（对应设置 `BossHpOnBottom` 的画面表现） |
| `fill` | number \| null | 血条当前填充比例，`0~1` |

说明：

- 血条只显示当前这一条 Boss 血条的连续填充值；**不输出 `phase`/阶段字段**。HUD 本身没有阶段分段显示；Boss 多阶段、形态切换或血条重置只体现为当前 `fill` 变化/重置。
- Dogma 与 Great Gideon 是源码/wiki 中仅有的两个拥有专属血条样式的 Boss；Mother、Mega Satan、The Beast 等无可见血条的 Boss 输出 `visible: false`。
