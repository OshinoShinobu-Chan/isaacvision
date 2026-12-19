# 第 4 类：敌方单位

对应顶层字段：`enemy_units`（`object | null`）。

## 范围与边界

- 仅针对《以撒的结合：忏悔》（Repentance）v1.7.9b 单人游戏；不包含《忏悔+》及其他版本。
- 4.1 **普通敌人与敌方小怪**：所有非 Boss 的敌人及其可见变体（地面、飞行、固定、多节等形态）、普通/精英/冠军变体、敌方召唤或分裂出的独立小怪。
- 4.2 **Boss、小头目与 Boss 部件/多节身体**：所有 Boss、小头目（含七宗罪及其强化形态）、Boss 的固定部件/伴生体、多节 Boss 的各身体分节。
- 每个可见实例单独输出、不合并；同一身份多个实例重复输出多条；数组顺序不承载语义。
- `bosses[]` 的结构为嵌套 `parts[]`：归属关系由嵌套直接表达；固定部件/伴生体以及多节 Boss 的非头部身体分节都放在所属 Boss 的 `parts[]` 中。
- **Boss 发射/生成的投射物、弹幕、激光、炸弹、爆炸、冲击波、水迹等功能性战斗对象归第 8 类**；被 Boss 召唤/分裂出来的独立普通敌人本体归 4.1 `normal_enemies[]`，不放入 `parts[]`。
- Boss 血条属于第 2 类 `hud.boss_health_bar`；Boss 房门/特殊门属于第 6 类；机器、乞丐、小游戏等可交互实体属于第 7 类。
- 被魅惑/友方化的敌人仍归第 4 类并输出 `charm` 状态，不转入第 3 类或第 5 类。
- 所有字段允许 `null` 表示识别失败/未知/不适用；`[]` 表示确认没有该类实例，`null` 表示该类整体识别失败或无法判断。

```json
"enemy_units": {
  "normal_enemies": [
    {
      "entity_type": 10,
      "variant": 2,
      "subtype": null,
      "champion": "dark_blue",
      "box": {
        "x_min": 0.18,
        "y_min": 0.42,
        "x_max": 0.24,
        "y_max": 0.51
      },
      "status_effects": ["burn"]
    },
    {
      "entity_type": 244,
      "variant": 2,
      "subtype": 1,
      "champion": "none",
      "box": {
        "x_min": 0.56,
        "y_min": 0.58,
        "x_max": 0.62,
        "y_max": 0.64
      },
      "status_effects": []
    }
  ],
  "bosses": [
    {
      "entity_type": 19,
      "variant": 0,
      "subtype": null,
      "boss_variant": "blue",
      "box": {
        "x_min": 0.40,
        "y_min": 0.30,
        "x_max": 0.48,
        "y_max": 0.39
      },
      "status_effects": [],
      "parts": [
        {
          "part_type": "body_segment",
          "entity_type": null,
          "variant": null,
          "subtype": null,
          "box": {
            "x_min": 0.46,
            "y_min": 0.32,
            "x_max": 0.53,
            "y_max": 0.41
          },
          "status_effects": []
        }
      ]
    },
    {
      "entity_type": 274,
      "variant": 0,
      "subtype": null,
      "boss_variant": "none",
      "box": {
        "x_min": 0.44,
        "y_min": 0.14,
        "x_max": 0.56,
        "y_max": 0.30
      },
      "status_effects": ["charm"],
      "parts": [
        {
          "part_type": "attached_part",
          "entity_type": 274,
          "variant": 1,
          "subtype": null,
          "box": {
            "x_min": 0.34,
            "y_min": 0.24,
            "x_max": 0.43,
            "y_max": 0.38
          },
          "status_effects": []
        }
      ]
    }
  ]
}
```

`enemy_units` 整体识别失败时为 `null`；`normal_enemies` 与 `bosses` 各自整体识别失败或无法判断时为 `null`。

## 4.1 `enemy_units.normal_enemies` 普通敌人与敌方小怪

对应分类 4.1，类型：`array | null`。每个可见普通敌人/小怪实例输出一个对象；无可见实例为 `[]`，整体无法判断为 `null`。

| 字段 | 类型 | 说明 |
|---|---|---|
| `entity_type` | int \| null | `EntityType` ID（本地 `entities2.xml`）；普通敌人种类，如 `10`=Gaper 系、`15`=Clotty 系、`244`=Round Worm 系；无法识别时为 `null` |
| `variant` | int \| null | 引擎 `Variant` ID；与 `entity_type` 共同确定形态/外观，如 `10.1`=Gaper、`10.2`=Flaming Gaper、`244.2`=Tainted Round Worm；无法判断时为 `null` |
| `subtype` | int \| null | 引擎 `SubType` ID；存在子类型分化时输出（如 Rotten Gaper `10.3` 的 `0~5`、Charger `23.0` 的 My Shadow `1`、Tainted Round Worm Butt `244.2` 的 `1`）；无子类型区分或无法判断时为 `null` |
| `champion` | enum \| null | 精英/冠军外观类型（`ChampionColor` 0~25 的视觉分类）；`none`=确认普通非冠军；无法判断时为 `null`。取值见下 |
| `box` | box \| null | 该实例的可见范围归一化包围盒；无法确定时为 `null` |
| `status_effects` | array \| null | 当前可见特殊状态列表；`[]`=确认无特殊状态，`null`=整体无法判断；每个状态 token 见下 |

说明：

- 普通敌人包含飞行的、固定的、多节形态的普通敌人；例如 Tainted Round Worm 的头部（`244.2.0`）与各 Butt 身体节段（`244.2.1`）都是独立可见实例，分别放在 `normal_enemies[]` 中，不放入 Boss `parts[]`。
- 被 Boss 召唤或由敌人分裂产生的独立小怪仍按普通敌人输出；`normal_enemies[]` 不记录其来源。
- 冻死后的冰雕实例（引擎 `Frozen Enemy=963`）不再按 `entity_type=963` 输出；若可从冰雕外观辨认原普通敌人/冠军，则输出原身份并在 `status_effects` 中包含 `frozen`，否则身份字段为 `null`；仍输出 `box` 与 `frozen`。
- 面向方向、普通动作/动画帧、血量、伤害、归属关系等不输出。

## 4.2 `enemy_units.bosses` Boss、小头目与部件

对应分类 4.2，类型：`array | null`。每个可见 Boss/小头目主实体输出一个对象；无可见实例为 `[]`，整体无法判断为 `null`。

| 字段 | 类型 | 说明 |
|---|---|---|
| `entity_type` | int \| null | `EntityType` ID（本地 `entities2.xml`）；Boss/小头目种类，如 `19`=Larry Jr. 系、`20`=Monstro、`45`=Mom、`274`=Mega Satan；无法识别时为 `null` |
| `variant` | int \| null | 引擎 `Variant` ID；如 `19.0`=Larry Jr.、`19.1`=The Hollow、`43.1`=Gish、`406.1`=Ultra Greedier；无法判断时为 `null` |
| `subtype` | int \| null | 引擎 `SubType` ID；存在 Boss 子类型/形态分化时输出，无子类型区分或无法判断时为 `null` |
| `boss_variant` | enum \| null | Boss 精英/冠军配色：`none`=确认普通非精英配色，其余为对应视觉配色；具体可用颜色因 Boss 而异；无法判断时为 `null`。取值见下 |
| `box` | box \| null | Boss 主实体的可见范围归一化包围盒；无法确定时为 `null` |
| `status_effects` | array \| null | 当前可见特殊状态列表；规则同 4.1 |
| `parts` | array \| null | 归属于该 Boss 的固定部件/伴生体与多节身体分节；每个可见部件实例单独一条；`[]`=确认无可见部件，`null`=无法判断 |

### 4.2.1 `bosses[].parts[]` Boss 固定部件、伴生体与多节身体分节

每项结构：

| 字段 | 类型 | 说明 |
|---|---|---|
| `part_type` | enum \| null | `attached_part`=固定部件/伴生体（如 Mom's Hand、Mega Satan 的左右手、Headless Horseman 的头、Gemini 的伴生宝宝/脐带等，具有独立实体身份）；`body_segment`=多节 Boss 除头部外的身体分节（所有这类分节统一视为同一种身体部件类型）；无法判断时为 `null` |
| `entity_type` | int \| null | 部件自身的 `EntityType` ID；`attached_part` 填对应身份（如 `213`=Mom's Hand、`274` variant 1/2=Mega Satan 左右手）；`body_segment` 无独立实体身份，固定为 `null`；无法判断时为 `null` |
| `variant` | int \| null | 部件自身的 `Variant` ID；`attached_part` 填对应变体；`body_segment` 固定为 `null`；无法判断时为 `null` |
| `subtype` | int \| null | 部件自身的 `SubType` ID；有子类型分化时输出；无子类型区分、`body_segment` 或无法判断时为 `null` |
| `box` | box \| null | 该部件/分节的可见范围归一化包围盒；无法确定时为 `null` |
| `status_effects` | array \| null | 该部件当前可见特殊状态列表；规则同 4.1 |

说明：

- **归属关系**：`parts[]` 嵌套在所属 Boss 条目内；同一 Boss 的不同部件/多节身体分别输出独立条目，不合并。
- **固定部件/伴生体**：使用其自身的实体身份三元组（`entity_type`/`variant`/`subtype`）区分左右手等不同部件；同一部件的多个可见实例分别输出。
- **多节 Boss 身体分节**：头部/主实体保留在 `bosses[]` 主条目中；除头部外的所有身体分节统一放入 `parts[]` 并令 `part_type="body_segment"`，不尝试赋予不同节段独立实体身份（身份字段固定为 `null`），归属由父级 Boss 条目表达。各可见分节分别输出自己的 `box`。
- **普通多节敌人**不按 Boss 分节处理：其头部与身体节段按 `normal_enemies[]` 的实际身份三元组输出。
- Boss 的精英/冠军配色只输出在 Boss 主条目的 `boss_variant`；部件不重复输出 Boss 配色。
- 冻结的 Boss/部件如仍可辨认原身份则在其 `status_effects` 中包含 `frozen`；否则身份字段可为 `null`。

## 身份编码核对

### 统一编码形式

- 游戏调试控制台的 `spawn` 支持以小数点分隔的 `Type.Variant.SubType.ChampionColor` 四段式编码；例如 `10.2.0.4` = `EntityType=10`、`Variant=2`（Flaming Gaper）、`SubType=0`、`ChampionColor=4`（Blue）。未给出的末段按 `0` 解释。
- 内部实体定义按 `(EntityType, Variant, SubType)` 在 `entities2.xml` 中唯一确定；Lua API 对应 `Isaac.Spawn(Type, Variant, SubType, ...)`、`EntityNPC:GetChampionColorIdx()`、`EntityNPC:Morph(..., ChampionColorIdx)` 等。
- 本协议采用**结构化引擎字段**输出：`entity_type`、`variant`、`subtype`；普通敌人另出 `champion`；Boss 另出 `boss_variant`。不输出单一拼接字符串。
- 普通敌人冠军配色由 `ChampionColor`（`ChampionColorIdx`）表示；Boss 精英/冠军配色由独立的 `BossColorIdx` 表示，按 `(EntityType, Variant)` 在 `bosscolors.xml` 中查表，不能把 `boss_variant` 当作普通 `ChampionColor`。

### `champion` 枚举（普通敌人，对应 `ChampionColor` 0~25）

| token | `ChampionColor` ID / 本地枚举名 | 视觉/机制摘要 |
|---|---|---|
| `none` | 非冠军 | 确认普通敌人（不对应 0~25 的任何冠军） |
| `red` | 0 / `RED` | 红色外观；生命倍率提高 |
| `yellow` | 1 / `YELLOW` | 黄色外观；移速与生命提高 |
| `green` | 2 / `GREEN` | 绿色外观；移动留下绿色水迹 |
| `orange` | 3 / `ORANGE` | 橙色外观；攻击可令角色掉落硬币 |
| `dark_blue` | 4 / `BLUE` | 深蓝外观；移速降低 |
| `dark_cyan` | 5 / `BLACK` | 深青外观；死亡爆炸 |
| `white` | 6 / `WHITE` | 白色外观；其他敌人未清空时无敌 |
| `grey` | 7 / `GREY` | 灰色外观；生命降低、移速降低 |
| `translucent` | 8 / `TRANSPARENT` | 半透明外观；可穿越障碍/坑，弹幕具穿透特性 |
| `black` | 9 / `FLICKER` | 黑色/闪烁外观；间歇隐现 |
| `magenta` | 10 / `PINK` | 洋红/粉色外观；周期性发射短程血弹 |
| `violet` | 11 / `PURPLE` | 紫罗兰外观；吸引角色/弹幕 |
| `dark_red` | 12 / `DARK_RED` | 暗红外观；死亡后化为肉堆并可再生 |
| `light_blue` | 13 / `LIGHT_BLUE` | 浅蓝外观；死亡向八方向发射血弹 |
| `camouflage` | 14 / `CAMO` | 迷彩外观；与背景融合，受伤时短暂显形 |
| `pulsing_green` | 15 / `PULSE_GREEN` | 脉冲绿色；死亡分裂为两个自身 |
| `pulsing_grey` | 16 / `PULSE_GREY` | 脉冲灰色；脉冲时反射/排斥眼泪 |
| `light_white` | 17 / `FLY_PROTECTED` | 浅白外观；环绕永恒苍蝇，死亡生成攻击苍蝇 |
| `small` | 18 / `TINY` | 小型化（视觉与碰撞缩小）；生命降低、移速提高 |
| `large` | 19 / `GIANT` | 大型化（视觉放大、碰撞不变）；生命提高、伤害提高 |
| `pulsing_red` | 20 / `PULSE_RED` | 脉冲红色；存活时治疗其他敌人 |
| `pulsating` | 21 / `SIZE_PULSE` | 脉动外观；受伤时生成攻击苍蝇（上限 5） |
| `crown` | 22 / `KING` | 王冠外观；生命提高并令非冠军敌人变黄 |
| `skull` | 23 / `DEATH` | 骷髅外观；死亡触发死灵之书效果，接触伤害提高 |
| `brown` | 24 / `BROWN` | 棕色外观；移动留下便便 |
| `rainbow` | 25 / `RAINBOW` | 彩虹外观；组合多种冠军效果 |

说明：以上 token 使用 wiki/画面可见外观命名；引擎 `ChampionColor` 枚举名与部分视觉名称不同（如 `BLACK=5` 对应深青外观、`FLICKER=9` 对应黑色/闪烁外观），本地 `enums.lua` 的枚举名与注释、wiki 冠军表均已核对。`crown`/`skull` 的图标是冠军类型，不属于状态效果。`champion=null` 表示无法判断是否为冠军或冠军类型；不能把未识别写成 `none`。

### `boss_variant` 枚举（Boss 精英/冠军配色）

| token | 本地 `bosscolors.xml` 配色后缀/说明 |
|---|---|
| `none` | 确认普通非精英配色 |
| `red` | `_red` |
| `yellow` | `_yellow` |
| `green` | `_green` |
| `orange` | `_orange`（含 Little Horn 等自定义橙色 anm2path） |
| `blue` | `_blue` |
| `cyan` | `_cyan` |
| `pink` | `_pink` |
| `grey` | `_grey` |
| `black` | `_black`（含 Brownie 等自定义黑色 anm2path） |
| `brown` | `_brown` |

说明：每个 Boss 可用的精英配色由 `bosscolors.xml` 中对应 `(EntityType, Variant)` 的 `<color>` 项决定，并非所有 Boss 都支持全部颜色；`boss_variant` 只表达可见配色结果，不推断数值属性倍率。无法判断时为 `null`。

## 状态效果 `status_effects`

类型：`array | null`；每个元素为下列 enum token 之一；数组顺序不承载语义，不允许重复。`[]` 表示确认无可见状态，`null` 表示整体无法判断。`petrified` 与 `golden_petrified` 互斥（金色石化不再重复输出普通石化）。

| token | 中文/含义 | 可见线索与边界 |
|---|---|---|
| `burn` | 燃烧 | 橙色染色 + `Burning`/火焰图标 |
| `charm` | 魅惑（含永久友好魅惑） | 心形 `Charm` 图标；普通魅惑为粉色染色，永久友好魅惑为略灰染色/持续心形标记。因两者共用同一 `Charm` 图标且单帧无法可靠判断是否永久，统一合并为 `charm`，不输出独立 `friendly` token |
| `confusion` | 混乱 | 浅灰染色 + `Confuse`/星星图标，减速并随机移动 |
| `fear` | 恐惧 | 紫色染色 + `Fear`/骷髅图标 |
| `petrified` | 石化（棕灰） | 棕灰色石像外观，停止行动；无状态图标 |
| `golden_petrified` | 金色石化 | 金色石像外观；与 `petrified` 互斥，不重复输出 `petrified` |
| `poison` | 中毒 | 绿色染色 + `Poison` 图标/泡泡效果 |
| `slow` | 减速 | 黑色或白色染色 + `Slow`/蜗牛图标；不区分黑/白来源 |
| `bleed` | 流血 | `BleedingOut` 图标；移动留下红色水迹并持续受伤 |
| `chained` | 束缚 | 锁链固定、无法行动（Anima Sola 链锁效果）；无状态图标 |
| `frozen` | 冻结 | 死亡后变为冰雕实体 `Frozen Enemy (963)`，可阻挡/被推动；不按 `entity_type=963` 输出；原身份可辨则保留原身份字段 |
| `baited` | 标记/诱饵（Bait） | 红色染色 + `Bait` 图标，会被其他敌人攻击；不是 `BrimstoneCurse` |
| `magnetized` | 磁化 | `Magnetize` 图标，吸引附近敌人、泪弹/弹幕与掉落物 |

未纳入状态的说明：

- `friendly`（永久魅惑/友好）已合并到 `charm`，不单独输出。
- `Weakness`、`BrimstoneCurse` 不在当前第 4 类确认的可见状态范围内；`Shrink` 不单独建模（由实例范围/大小体现）。
- `Crown`、`Skull` 是冠军外观（`champion` 的 `crown`/`skull`），不作为 `status_effects`。
- 纯视觉粒子/拖尾、残留血迹、攻击水迹本身不放入 `status_effects`；地面水迹归第 8 类。

## Schema 约束

- `enemy_units` 为 `object | null`，`additionalProperties: false`，必须包含 `normal_enemies` 与 `bosses`，两者均为 `array | null`。
- `normal_enemies[]` 必须包含 `entity_type`、`variant`、`subtype`、`champion`、`box`、`status_effects`；`champion` 枚举为 `none` + 26 种冠军 token + `null`。
- `bosses[]` 必须包含 `entity_type`、`variant`、`subtype`、`boss_variant`、`box`、`status_effects`、`parts`；`boss_variant` 枚举为 `none` + 10 种配色 token + `null`。
- `bosses[].parts[]` 必须包含 `part_type`、`entity_type`、`variant`、`subtype`、`box`、`status_effects`；`part_type` 枚举为 `attached_part`、`body_segment`、`null`。
- `status_effects` 为数组或 `null`；数组元素限定为 `burn`、`charm`、`confusion`、`fear`、`petrified`、`golden_petrified`、`poison`、`slow`、`bleed`、`chained`、`frozen`、`baited`、`magnetized`，且 `petrified` 与 `golden_petrified` 不能同时出现。
- `box` 复用顶层通用定义：存在时必须同时包含四个归一化边界；无法确定时为 `null`。
- 所有由识别得到的字段均允许 `null`；不能以默认值替代识别失败。
