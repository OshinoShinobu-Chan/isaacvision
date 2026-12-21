# 第 3 类：玩家与友方单位

对应顶层字段：`friendly_units`（`object | null`）。

## 范围与边界

- 仅单人游戏；覆盖 3.1 玩家角色及可操作伴生身体、3.2 跟班与友方召唤单位。
- 3.1 只保留直接影响操作的可见状态（飞行、多蓄力条状态、护盾/无敌、可操作状态）与位置/可见范围；**不识别面向方向、普通动作姿态/动画帧、纯外观换装、套装/变身外观**。若某外观对应飞行等操作状态，只输出该操作状态本身，不输出外观来源。
- 角色/跟班身上的世界空间蓄力条归本类；HUD 上的血量、道具、主动道具充能条等属于第 2 类。
- 玩家发射的眼泪、弹幕、激光、刀、放置的炸弹以及跟班产生的投射物归第 8 类。
- 被魅惑/友方化的敌人仍归第 4 类，不转入第 3 类；`FamiliarVariant.FORGOTTEN_BODY (900)` 属于玩家身体表现，不列入 3.2 跟班。
- 3.2 每个可见跟班/友方召唤单位作为独立实例分别输出，不合并；输出身份、可见范围以及自身蓄力条状态，不输出动作、其他状态、归属关系等属性。
- 所有字段允许 `null` 表示识别失败/未知/不适用；`[]` 表示确认没有该类实例，`null` 表示该类整体识别失败或无法判断。

```json
"friendly_units": {
  "player_units": [
    {
      "character_id": 0,
      "role": "main",
      "box": {
        "x_min": 0.41,
        "y_min": 0.52,
        "x_max": 0.47,
        "y_max": 0.61
      },
      "state": "controllable",
      "flying": false,
      "shielded": false,
      "charge_bars": [
        {"kind": "generic", "state": "charging"},
        {"kind": "maw_of_the_void", "state": "full"}
      ]
    }
  ],
  "familiars": [
    {
      "familiar_id": 43,
      "subtype": null,
      "box": {
        "x_min": 0.35,
        "y_min": 0.48,
        "x_max": 0.38,
        "y_max": 0.52
      },
      "charge_state": "none"
    }
  ]
}
```

`friendly_units` 整体识别失败时为 `null`；`player_units`/`familiars` 各自整体识别失败时为 `null`。

## 3.1 `friendly_units.player_units` 玩家角色及可操作伴生身体

类型：`array | null`。每个当前玩家主/子身体输出一个实例；数组顺序不承载语义，从属关系由 `role` 表达。

每项结构：

| 字段 | 类型 | 说明 |
|---|---|---|
| `character_id` | int \| null | 角色身份，`PlayerType` 枚举整型 ID（0~40）；包含普通角色、堕化角色及特殊/复活形态。当前主角色身体（`role=main`）的值由外部上下文 `player_character_id`（mod 从游戏直接读取）或程序回填，**不由视觉模型识别**；子身体未提供时为 `null` |
| `role` | enum \| null | `main` = 主角色身体；`sub` = 同局从属的子角色/伴生身体（如 Esau、The Soul 等）；无法判断时为 `null` |
| `box` | box \| null | 该身体的可见范围归一化包围盒；暂时不可见或无法确定时为 `null` |
| `state` | enum \| null | 可操作状态：`controllable` = 存活且可操作；`reviving` = 复活过程中/等待复活；`dead` = 死亡/不可操作；无法判断时为 `null` |
| `flying` | bool \| null | 当前是否处于飞行/悬浮状态；不输出飞行来源 |
| `shielded` | bool \| null | 当前是否存在可见的护盾/无敌保护状态指示；不区分护盾/无敌来源 |
| `charge_bars` | array \| null | 角色自身世界空间可见蓄力条列表；同一角色可同时存在多条；`[]` = 确认无可见蓄力条，`null` = 整体无法判断；每项见下。不包含 HUD 主动道具充能条（属 2.2） |

`charge_bars[]` 每项：

| 字段 | 类型 | 说明 |
|---|---|---|
| `kind` | enum \| null | 蓄力条外观/类型：`generic`、`maw_of_the_void`、`revelation`、`montezumas_revenge`、`berserk`、`sumptorium`；无法判断时为 `null` |
| `state` | enum \| null | `charging` = 蓄力中或蓄力条未满；`full` = 蓄力完成/蓄力条已满；无法判断时为 `null`；无可见蓄力条时不输出条目 |

说明：

- `character_id` 取值对应本地 `PlayerType`（`runs/game/resources/scripts/enums.lua`）；`PLAYER_POSSESSOR (-1)` 为内部占位值，不作为可见角色输出。当前主角色身体（`role=main`）的 `character_id` 由外部上下文 `ExternalValues.player_character_id`（mod 读取 `EntityPlayer:GetPlayerType()`）或程序直接从游戏读取回填，不由视觉模型负责识别；角色专属 HUD 形态也按该字段选择（见第 2 类）。
- 多身体组合（Jacob 与 Esau、The Forgotten 与 The Soul 等）每帧各输出一个 `player_units` 实例，并以 `role = main/sub` 表示从属关系；需要同时操控的身体不归入 `familiars`。
- 若角色因死亡/复活过程暂时不可见，仍保留其条目并将 `box` 置为 `null`，用 `state` 表示当前状态。
- **多蓄力条机制**：玩家世界空间蓄力条由 7 个独立内部槽位维护，可同时显示多条（例如通用武器蓄力条 + 虚空之喉蓄力条；特殊道具蓄力条之间也可并行）；因此 `charge_bars` 为数组，每个可见外观类型最多一条，数组顺序不承载语义。所有蓄力条均受游戏设置 `ChargeBars` 开关控制；关闭时画面不显示这些蓄力条。
- **`kind` 对应**：
  - `generic`：通用蓄力条（`gfx/chargebar.anm2`），由玩家蓄力武器攻击等使用通用图标的蓄力条驱动（如硫磺火等蓄力攻击武器）。
  - `maw_of_the_void`：道具 399“虚空之喉”（`gfx/chargebar_maw.anm2`）。
  - `revelation`：道具 643“终末天启”（`gfx/chargebar_revelation.anm2`）。
  - `montezumas_revenge`：道具 680“水土不服症”（`gfx/chargebar_poop.anm2`）。
  - `berserk`：堕化参孙（`PlayerType 27`）的狂暴充能条（`gfx/chargebar_berserk.anm2`）。
  - `sumptorium`：堕化伯大尼（`PlayerType 26`）持有道具 713“圣血吸管”时的血量充能条（`gfx/chargebar_sumptorium.anm2`）。
- 每条只输出类型与状态，不输出连续填充比例、武器/道具来源身份或蓄力条坐标；蓄力条附着于角色，位置由角色 `box` 表达。

## 3.2 `friendly_units.familiars` 跟班与友方召唤单位

类型：`array | null`。每个可见跟班/友方召唤单位单独输出一条，不合并；没有任何可见实例时为 `[]`，整体识别失败时为 `null`。

每项结构：

| 字段 | 类型 | 说明 |
|---|---|---|
| `familiar_id` | int \| null | 跟班/友方单位身份，`FamiliarVariant`/`entities2.xml` 的引擎变体 ID；覆盖各类跟班、环绕物、蓝苍蝇、蓝蜘蛛、蝗虫、魂火、粪滴等；检测到实例但身份无法识别时为 `null` |
| `subtype` | int \| null | 该身份的外观子类型 ID（引擎 `SubType`）；存在外观子类型分化的变体输出对应 ID，无子类型区分时为 `null`；无法判断时为 `null` |
| `box` | box \| null | 该实例的可见范围归一化包围盒；无法确定时为 `null` |
| `charge_state` | enum \| null | 该跟班自身可见蓄力条状态（统一为通用蓄力条样式）：`none` = 确认无可见蓄力条；`charging` = 蓄力中或蓄力条未满；`full` = 蓄力完成/蓄力条已满；无法判断时为 `null` |

说明：

- `familiar_id` 枚举依据本地 `entities2.xml` 中 `EntityType = 3`（Familiar）的可见变体 ID 固定；`900`（Forgotten Body）属于玩家身体表现，不纳入 3.2。
- 有外观子类型分化的变体（如 `Dip (201)`：`0` 普通、`1` 红、`2` 玉米、`3` 金、`4` 彩虹、`5` 黑、`6` 白、`12` 石、`13` 火焰、`14` 臭、`20` Brownie；`Twisted Baby (235)`：`0`/`1`）在 `subtype` 中输出对应 ID；其他无子类型区分的变体 `subtype` 固定为 `null`。
- **跟班蓄力条机制**：跟班蓄力条统一使用通用蓄力条外观（`gfx/chargebar.anm2`），显示在跟班下方，同样受游戏设置 `ChargeBars` 开关控制；每个跟班最多一条，因此只使用 `charge_state` 枚举，不需要 `kind`。
- **仅以下 7 种跟班变体可显示蓄力条**（以本地反编译逻辑为准）：
  - `Incubus (80)`：按自身攻击蓄力状态显示；
  - `Lil Brimstone (61)`、`Lil Monstro (108)`、`Lil Abaddon (230)`：自身蓄力周期 30 帧，持有饰品 141“失落摇篮曲”时为 15 帧；按蓄力状态显示；
  - `Lil Gurdy (87)`：自身 90 帧蓄力计时显示；
  - `Lil Spewer (125)`：按自身蓄力/冷却计时显示；
  - `Isaac's Heart (62)`：按自身 30 帧蓄力计时显示。
- 其他所有跟班变体不显示蓄力条，`charge_state` 固定为 `none`。
- 3.2 仍不输出动作、除蓄力条外的状态、归属关系、血量或来源；同一身份多个实例重复输出多条，不合并。

## Schema 约束

- `friendly_units` 为 `object | null`，`additionalProperties: false`，必须包含 `player_units` 与 `familiars`。
- `player_units[]` 必须包含 `character_id`、`role`、`box`、`state`、`flying`、`shielded`、`charge_bars`；`character_id` 枚举为 `PlayerType` ID `0~40` 及 `null`；`role=main` 的 `character_id` 允许由外部上下文 `player_character_id` 或游戏直读回填，不作为视觉识别必达目标。
- `charge_bars[]` 必须包含 `kind`、`state`；`kind` 枚举为 `generic`、`maw_of_the_void`、`revelation`、`montezumas_revenge`、`berserk`、`sumptorium` 及 `null`。
- `familiars[]` 必须包含 `familiar_id`、`subtype`、`box`、`charge_state`；`familiar_id` 枚举为本地 `EntityType = 3` 可见变体 ID（不含 `900`）及 `null`。
- `box` 复用顶层通用定义：存在时必须同时包含四个归一化边界；无法确定时为 `null`。
