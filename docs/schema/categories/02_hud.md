# 第 2 类：固定 HUD 与叠加信息

对应顶层字段：`hud`（`object | null`）。

## 前提与边界

- 仅单人游戏，不考虑多人/合作模式 HUD。
- 默认 HUD 开启；默认不显示游戏时间与记分。
- Boss 血条显示在顶部还是底部由外部信息提供（`boss_hp_on_bottom`，对应游戏设置 `BossHpOnBottom`，默认位于底部）。
- **当前玩家角色由外部信息提供**：`ExternalValues.player_character_id` 由 mod 直接从游戏读取当前主角色身体 `PlayerType`（0~40），**不由视觉模型识别**。角色专属 HUD 的输出形态据此选择：18（Bethany）→ 灵魂充能；36（Tainted Bethany）→ 血液充能；25（Tainted ???）→ 便便计数与 6 格粪便效果队列；21（Tainted Isaac）→ 被动道具槽位列表；其他角色或未知 → 不输出角色专属结构（对应字段 `null`）。
- 不识别最近获得道具、拾取短时提示、游戏内提示/通知、游戏指示器、计时、记分与模式状态。
- **直接显示文字的信息不进行视觉识别**：基础资源数量（`resources` 的 `coins`/`bombs`/`keys`）、角色专属资源计数数字（`resources.character_specific` 的 `soul_charges`/`blood_charges`/`poop_mana`）以及额外生命计数文本（`health.extra_lives`）不由视觉模型识别，允许直接从游戏读取或由程序回填；未提供时对应字段为 `null`。
- **药丸仅输出外观**：前端只输出药丸外观（`PillColor`）；不输出实际药丸功能/效果及识别状态，外观→功能映射由后端程序自行维护。
- **仍属视觉识别范围的例外**：`resources` 的 `golden_key`/`golden_bomb` 金色图标状态与 `giga_bomb` 放大图标状态；Tainted ??? 的 6 格粪便效果队列图标、高亮/变暗及括号标记；Tainted Isaac 被动道具槽位图标、空槽位灰点及选中括号；`pocket` 中全部卡牌/符文/魂石/口袋主动道具的类别与身份；药丸外观（`pill.color_id`）；商店价格中红心/魂心资源交易情况（见第 7 类）。不得因名称/数字文字的直接显示而排除这些内容。
- 主动道具/饰品/卡牌药丸的 HUD 图标属于第 2 类；Boss 血条属于第 2 类，Boss 本体属于第 4 类；暂停界面中的属性/物品页面属于非游戏内画面，不归入第 2 类。
- **所有字段均允许 `null`** 表示识别失败/未知/不适用；`[]` 表示已确认无内容。

```json
"hud": {
  "health": {},
  "active_items": [],
  "pocket": {},
  "held_items": {},
  "resources": {},
  "passive_items": null,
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
| `extra_lives` | int \| null | 血量网格右侧显示的额外生命数量（如嗝屁猫/Dead Cat 等触发的 `x%d` 计数的数字部分，仅取数字）；该计数为直接显示文本，**不由视觉模型识别**，允许程序直接从游戏读取回填；`0` = 确认未显示额外生命计数；非负整数 = 数量；`null` = 无法判断、`visible=false` 或未提供直接读取值；`?` 等后缀不单独建模 |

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
| `slot` | enum \| null | `primary`（`SLOT_PRIMARY`）、`secondary`（`SLOT_SECONDARY`/书包） |
| `selected` | bool \| null | 主/副主动槽当前是否选中；不适用时为 `null` |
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
- `hud.active_items` 仅覆盖左上角主/副主动槽；右下角口袋主动道具、卡牌、药丸、符文、魂石及特殊口袋物品统一在 `hud.pocket` 输出，不在本字段重复输出。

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

## 2.3 `hud.pocket` 右下角口袋区域（前/中/后三位）

类型：`object | null`。固定包含 `front`（最前方，当前选中/可读牌面）、`middle`（中位）、`back`（最后方）三个位置对象；三个位置均可出现口袋主动道具、卡牌、药丸、符文、魂石或特殊口袋物品。

```json
"pocket": {
  "front": {
    "present": true,
    "kind": "card",
    "item_id": null,
    "card_id": 2,
    "card_back": null,
    "rune_back": null,
    "pill": null,
    "charge_mode": null,
    "charge": null,
    "full": null,
    "overcharge": null,
    "extra_hud": null
  },
  "middle": {
    "present": true,
    "kind": "card",
    "item_id": null,
    "card_id": null,
    "card_back": "playing_card",
    "rune_back": null,
    "pill": null,
    "charge_mode": null,
    "charge": null,
    "full": null,
    "overcharge": null,
    "extra_hud": null
  },
  "back": {
    "present": true,
    "kind": "active_item",
    "item_id": 711,
    "card_id": null,
    "card_back": null,
    "rune_back": null,
    "pill": null,
    "charge_mode": "rooms",
    "charge": 6,
    "full": null,
    "overcharge": 0,
    "extra_hud": []
  }
}
```

位置对象字段：

| 字段 | 类型 | 说明 |
|---|---|---|
| `present` | bool \| null | `true` = 该位置有物品；`false` = 确认该位置为空（`kind` 及其余字段全部为 `null`）；`null` = 无法判断该位置是否有物品（其余字段全部为 `null`） |
| `kind` | enum \| null | `active_item`（口袋主动道具）、`card`（牌类）、`pill`（药丸）、`rune`（符文）、`soul_stone`（魂石）、`pocket_item`（Dice Shard / Emergency Contact / Cracked Key） |
| `item_id` | int \| null | 仅 `kind=active_item`：口袋主动道具 Collectible ID；其他 `kind` 固定 `null` |
| `card_id` | int \| null | `card`/`rune`/`soul_stone`/`pocket_item` 的 Card 枚举 ID（1~97）；其他 `kind` 固定 `null` |
| `card_back` | enum \| null | 仅 `kind=card` 且位置为 `middle`/`back`：可见牌背类别；`front` 固定 `null` |
| `rune_back` | enum \| null | 仅 `kind=rune` 且位置为 `middle`/`back`：小符文贴图类别；`front` 固定 `null` |
| `pill` | object \| null | 仅 `kind=pill`：`{color_id}`；其他 `kind` 固定 `null`。`color_id` 为视觉识别外观；前端不输出实际药丸功能/效果及识别状态，外观→功能映射由后端程序维护 |
| `charge_mode`、`charge`、`full`、`overcharge`、`extra_hud` | 沿用 2.2 语义 | 仅 `kind=active_item` 使用；其他 `kind` 固定 `null`（`extra_hud` 的 `kind` 仍由程序按 `item_id` 回填） |

`kind` 字段规则：

- `present=false` 或 `present=null` 时，`kind` 与所有种类字段必须为 `null`。
- `kind=null`（有物品但无法判断类别）时，所有种类字段必须为 `null`。
- `pill` 对象字段：仅 `color_id` 为药丸外观 `PillColor` ID（视觉识别，仍属必须识别范围）；前端不输出实际药丸功能/效果及识别状态字段，药丸外观与功能的映射关系由后端程序自行维护。

### 2.3.1 非最前方（middle/back）贴图可区分性硬约束

训练目标必须与真实贴图差异一致：

- **贴图/文字存在差异**：模型必须能区分并输出对应具体值；不得以“可能识别失败”为由把该字段视为固定不可识别，也不得要求它从相同贴图猜具体 ID。
- **多个 ID 共用完全相同的贴图且没有其他可见差异**：这些 ID 无法从画面区分，精确 ID 字段在 `middle`/`back` 必须固定 `null`，只要求模型输出共享的可见类别。

#### 卡牌（`kind=card`）

- `front`：显示完整牌面（含名称文字）；按例外规则，卡牌类别/身份仍属视觉识别范围，`card_id` 输出具体 Card 枚举 ID（不因名称文字直接显示而排除），`card_back` 固定 `null`。
- `middle`/`back`：只显示缩小牌背，`card_id` **必须固定 `null`**；`card_back` 按实际牌背区分以下 9 类：

| `card_back` | 对应 `card_id` | 可见差异与识别要求 |
|---|---|---|
| `tarot` | 1~22（22 张普通塔罗） | 全部共用同一棕色塔罗牌背；只能输出 `tarot`，不得要求区分具体塔罗牌 |
| `reversed_tarot` | 56~77（22 张倒塔罗） | 全部共用同一暗红倒塔罗牌背；只能输出 `reversed_tarot` |
| `playing_card` | 23~31、79（扑克牌），以及特殊牌 44 Rules Card、46 Suicide King、48 ? Card | 共用同一红白棋盘牌背；不能区分普通扑克牌与这 3 张特殊牌，只能输出 `playing_card` |
| `magic_card` | 42 Chaos Card、52 Huge Growth、53 Ancient Recall、54 Era Walk | 4 张共用同一 Magic Card 牌背；只能输出 `magic_card` |
| `credit_card` | 43 Credit Card | 唯一牌背；必须识别为 `credit_card`（`card_id` 仍按规则固定 `null`，程序可据唯一牌背回填 43） |
| `card_against_humanity` | 45 A Card Against Humanity | 唯一牌背；必须识别为 `card_against_humanity` |
| `holy_card` | 51 Holy Card | 唯一牌背；必须识别为 `holy_card` |
| `get_out_of_jail_free` | 47 Get Out of Jail Free Card | 唯一牌背（资源内部名 Chance Card）；必须识别为 `get_out_of_jail_free` |
| `wild_card` | 80 Wild Card | 唯一牌背（资源内部名 Unus Card）；必须识别为 `wild_card` |

#### 符文（`kind=rune`）

- `front`：显示大符文图标与名称文字；按例外规则，符文类别/身份仍属视觉识别范围，`card_id` 输出具体 ID（不因名称文字直接显示而排除），`rune_back` 固定 `null`。
- `middle`/`back`：`card_id` **必须固定 `null`**；`rune_back` 按实际小贴图区分以下 4 类：

| `rune_back` | 对应 `card_id` | 可见差异与识别要求 |
|---|---|---|
| `rune1` | 32~35（Hagalaz、Jera、Ehwaz、Dagaz） | 4 张共用 `Rune#1` 同一小水晶贴图；只能输出 `rune1`，不得要求区分具体符文 |
| `rune2` | 36~40（Ansuz、Perthro、Berkano、Algiz、Blank Rune） | 5 张共用 `Rune#2` 同一小水晶贴图；只能输出 `rune2` |
| `black_rune` | 41 Black Rune | 独立黑色小水晶贴图；必须识别为 `black_rune` |
| `rune_shard` | 55 Rune Shard | 独立碎片贴图；必须识别为 `rune_shard` |

#### 魂石（`kind=soul_stone`）

- `front`：显示大图标与名称文字；按例外规则，魂石类别/身份仍属视觉识别范围，`card_id` 输出 81~97 具体 ID（不因名称文字直接显示而排除）。
- `middle`/`back`：17 种魂石（81~97）各自拥有独立的 16×16 小图标贴图，纹理两两不同；**不设共享牌背兜底，`card_id` 同样应输出具体 81~97 ID**。

#### 特殊口袋物品（`kind=pocket_item`）

- 49 Dice Shard、50 Emergency Contact、78 Cracked Key 三种物品在 `front`/`middle`/`back` 均各有独立贴图；`card_id` 在三个位置均应输出具体 49/50/78 ID。

#### 药丸（`kind=pill`）

- `front`：显示大药丸图标与名称/“???”文字；**药丸外观** `pill.color_id` 必须由视觉模型按 `PillColor` 颜色等外观特征识别；前端只输出外观，不输出实际药丸功能/效果及识别状态，外观→功能映射由后端程序维护。
- `middle`/`back`：小药丸图标按 `PillColor` 外观着色/区分，因此 `pill.color_id` 仍须视觉识别；前端同样只输出外观，不输出实际药丸功能/效果及识别状态。

#### 口袋主动道具（`kind=active_item`）

- `front`/`middle`/`back` 均显示对应 Collectible 自身的图标（`middle`/`back` 为缩小版）及其充能条；不同 `item_id` 图标不同，三个位置均须输出具体 `item_id`。
- 充能条在三个位置均可见并随充能状态变化，`charge`/`full`/`overcharge` 按 2.2 相同规则输出；`charge_mode` 继续由程序按 `item_id` 查表回填。
- `extra_hud` 的有无与条目 `kind` 仍由程序按 `item_id` 回填；模型只识别各条目 `count`/`active`。

## 2.4 `hud.held_items` 持有饰品槽

类型：`object | null`。仅包含左下角饰品槽；卡牌、药丸等右下角口袋物品已迁至 `hud.pocket`。

```json
"held_items": {
  "trinkets": [
    {"slot": 0, "trinket_id": 154, "golden": false}
  ]
}
```

`trinkets[]`：

| 字段 | 类型 | 说明 |
|---|---|---|
| `slot` | int \| null | 同组槽位序号（从 0 开始，按显示顺序） |
| `trinket_id` | int \| null | 基础 `TrinketType` ID（不含金饰品标志位） |
| `golden` | bool \| null | 是否金饰品外观 |

## 2.5 `hud.resources` 资源与角色专属计数

类型：`object | null`。基础资源数量（`coins`/`bombs`/`keys`）及角色专属计数的数字属于画面直接显示文字，**不由视觉模型识别**，允许程序直接从游戏读取回填；`golden_key`/`golden_bomb`/`giga_bomb` 图标外观状态不是文字，**仍须由视觉模型识别**，不得因数量文字规则排除。

```json
"resources": {
  "coins": 12,
  "bombs": 3,
  "keys": 5,
  "golden_key": false,
  "golden_bomb": false,
  "giga_bomb": false,
  "character_specific": null
}
```

通用字段：

| 字段 | 类型 | 说明 |
|---|---|---|
| `coins` | int \| null | 硬币数；直接显示文字，不由视觉模型识别，允许程序直接从游戏读取回填，未提供时为 `null` |
| `bombs` | int \| null | 炸弹数；直接显示文字，不由视觉模型识别，允许程序直接从游戏读取回填，未提供时为 `null`；Tainted ??? 的炸弹行被便便计数替代，不显示炸弹数量 |
| `keys` | int \| null | 钥匙数；直接显示文字，不由视觉模型识别，允许程序直接从游戏读取回填，未提供时为 `null` |
| `golden_key` | bool \| null | HUD 钥匙图标为金色；仍须由视觉模型识别（非文字状态）；与 Giga Bomb 等其它字段独立 |
| `golden_bomb` | bool \| null | HUD 炸弹图标为金色；仍须由视觉模型识别（非文字状态）。`giga_bomb=true` 时 Giga 图标覆盖金色炸弹图标，无法从画面判断金色状态，**必须为 `null`**；`golden_bomb=true` 时 `giga_bomb` 必须为 `false` |
| `giga_bomb` | bool \| null | HUD 炸弹图标是否为 Giga Bomb 放大图标（持有至少 1 个 Giga Bomb 时显示；无独立数量行，`bombs` 仍为炸弹总数）；属于视觉识别状态，**不输出 Giga Bomb 具体数量**；`true` 时 `golden_bomb` 必须为 `null`；无法判断或炸弹行被替代时为 `null` |
| `character_specific` | object \| null | 角色专属资源 HUD；具体变体由外部上下文 `player_character_id` 选择（见下表）；其他角色、外部未知或未提供时为 `null` |

角色专属资源形态选择（`ExternalValues.player_character_id`）：

| PlayerType | 角色 | `character_specific` 形态 | 其他相关 HUD |
|---|---|---|---|
| `18` | Bethany | `{"kind": "soul_charges", "soul_charges": int\|null}` | 钥匙行下方独立灵魂充能行；`passive_items` 为 `null` |
| `36` | Tainted Bethany | `{"kind": "blood_charges", "blood_charges": int\|null}` | 钥匙行下方独立血液充能行；`passive_items` 为 `null` |
| `25` | Tainted ??? | `{"kind": "poop", "poop_mana": int\|null, "poop_spell_slots": [...]}` | 炸弹行被便便计数替代；右侧 6 格粪便效果队列；`passive_items` 为 `null` |
| `21` | Tainted Isaac | `null` | `hud.passive_items` 输出被动道具槽位列表（见 2.6） |
| 其他 / `null` | 其他角色或未知 | `null` | `hud.passive_items` 为 `null` |

> `kind` 与上述形态由外部上下文/程序按已提供角色选择，不由视觉模型识别；角色未知时不要从画面猜测角色专属结构。

### 2.5.1 `character_specific.kind = "soul_charges"`（Bethany）

| 字段 | 类型 | 说明 |
|---|---|---|
| `kind` | const `"soul_charges"` | 由外部上下文 `player_character_id=18` 选择的变体标识 |
| `soul_charges` | int \| null | Bethany 灵魂充能数（钥匙行下方独立行显示的数字，`GetSoulCharge`）；直接显示文字，不由视觉模型识别，允许程序直接从游戏读取回填；未提供或无法判断时为 `null` |

### 2.5.2 `character_specific.kind = "blood_charges"`（Tainted Bethany）

| 字段 | 类型 | 说明 |
|---|---|---|
| `kind` | const `"blood_charges"` | 由外部上下文 `player_character_id=36` 选择的变体标识 |
| `blood_charges` | int \| null | Tainted Bethany 血液充能数（钥匙行下方独立行显示的数字，`GetBloodCharge`）；直接显示文字，不由视觉模型识别，允许程序直接从游戏读取回填；未提供或无法判断时为 `null` |

### 2.5.3 `character_specific.kind = "poop"`（Tainted ???）

```json
"character_specific": {
  "kind": "poop",
  "poop_mana": 4,
  "poop_spell_slots": [
    {"slot": 0, "spell": "stone", "active": true, "selected": true},
    {"slot": 1, "spell": "corny", "active": true, "selected": false},
    {"slot": 2, "spell": "stinky", "active": true, "selected": false},
    {"slot": 3, "spell": "bomb", "active": true, "selected": false},
    {"slot": 4, "spell": "stone", "active": false, "selected": false},
    {"slot": 5, "spell": "bomb", "active": false, "selected": false}
  ]
}
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `kind` | const `"poop"` | 由外部上下文 `player_character_id=25` 选择的变体标识 |
| `poop_mana` | int \| null | Tainted ??? 便便计数器数字（替代炸弹行的便便图标+数字，对应 `GetPoopMana`）；直接显示文字，不由视觉模型识别，允许程序直接从游戏读取回填；**不输出未显示的 `GetMaxPoopMana` 上限**；未提供或无法判断时为 `null` |
| `poop_spell_slots` | array \| null | 资源行右侧 **6 格粪便效果队列**（`SPELL_QUEUE_SIZE=6`）；按槽位顺序输出 6 项（`slot` 0~5）；整体无法判断时为 `null` |

`poop_spell_slots[]` 每项（6 项）：

| 字段 | 类型 | 说明 |
|---|---|---|
| `slot` | int \| null | 队列槽位序号 0~5（从左到右）；无法判断时为 `null` |
| `spell` | enum \| null | 粪便效果图标类别：`poop`、`corny`、`burning`、`stone`、`stinky`、`black`、`holy`、`liquid`、`fart`、`bomb`、`diarrhea`；无法判断时为 `null` |
| `active` | bool \| null | **由视觉模型识别**：该槽位图标是否处于高亮/可用状态（前 `GetPoopMana` 个槽位高亮，其余变暗）；`false` 表示变暗；无法判断时为 `null` |
| `selected` | bool \| null | **由视觉模型识别**：该槽位是否带白色四角括号标记（当前最左/待使用槽位）；无法判断时为 `null` |

说明：Tainted ??? 的 `bombs` 数量不由 HUD 炸弹行显示（该行由便便计数替代）；`golden_bomb`/`giga_bomb` 在该状态下不显示，为 `null`。`poop_mana` 为直接显示数字，允许程序直读；6 格效果图标、明暗高亮与白色括号状态仍属视觉识别范围。

## 2.6 `hud.passive_items` Tainted Isaac 被动道具槽位列表

类型：`object | null`。仅 **Tainted Isaac（PlayerType 21）** 显示，由外部上下文 `player_character_id=21` 选择输出；其他角色或角色未知时为 `null`。列表位于左上角 HUD 资源行右侧，固定 2 行网格：

- 默认容量 **8 槽**（2 行 × 4 列）；
- 持有 Birthright（Collectible 619）时扩展为 **12 槽**（2 行 × 6 列）；Birthright 自身不占槽、不显示图标；
- 占用的槽位显示被动道具图标，空槽位显示小灰点；
- 当前选中槽位由**白色四角括号**标记（初始为槽位 0；空槽位也可被选中）；
- 仅包含被动道具；主动道具、饰品、卡牌/药丸/口袋主动道具等不属于该列表（主动道具在 `hud.active_items`/`hud.pocket` 等字段输出）。

```json
"passive_items": {
  "slots": [
    {"slot": 0, "present": true, "collectible_id": 1, "selected": true},
    {"slot": 1, "present": true, "collectible_id": 2, "selected": false},
    {"slot": 2, "present": true, "collectible_id": 3, "selected": false},
    {"slot": 3, "present": true, "collectible_id": 4, "selected": false},
    {"slot": 4, "present": false, "collectible_id": null, "selected": false},
    {"slot": 5, "present": false, "collectible_id": null, "selected": false},
    {"slot": 6, "present": false, "collectible_id": null, "selected": false},
    {"slot": 7, "present": false, "collectible_id": null, "selected": false}
  ]
}
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `slots` | array \| null | 按槽位序号 0..7（默认 8 项）或 0..11（Birthright 12 项）顺序排列的全部可见槽位（含空槽位）；不是 8 项或 12 项的数组非法；整体无法判断为 `null` |

`slots[]` 每项：

| 字段 | 类型 | 说明 |
|---|---|---|
| `slot` | int \| null | 槽位序号 0~11（默认 0~7，Birthright 0~11）；无法判断时为 `null` |
| `present` | bool \| null | `true` = 该槽位显示被动道具图标；`false` = 确认空槽位（小灰点）；`null` = 无法判断 |
| `collectible_id` | int \| null | 被动道具 `CollectibleType` ID；仅 `present=true` 时可非 `null`；`present=true` 但图标存在无法识别 ID 时为 `null`；`present!=true` 时必须为 `null` |
| `selected` | bool \| null | 是否被白色四角括号标为当前选中槽位（空槽位也可为 `true`）；无法判断时为 `null` |

说明：`slots` 长度 8 或 12 对应普通/Birthright 两种固定布局；所有槽位都输出（空槽以 `present=false` 条目表示），以完整表达槽位容量、空槽灰点位置与选中槽位。`hud.passive_items` 与 `hud.resources.character_specific` 为角色互斥输出：Tainted Isaac 的 `character_specific` 为 `null`，其他角色 `passive_items` 为 `null`。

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
