# 多模型输出协议顶层设计

- 协议版本：`schema_version = 1.7`
- 对应 JSON Schema：`schema/model_output.schema.json`
- 目标游戏：《以撒的结合：忏悔》（The Binding of Isaac: Repentance）**v1.7.9b**
- 范围：**仅单人游戏**；不包含《忏悔+》及其他版本内容。

## 核心目标

最终输出是单帧自包含的完整结构化结果，用于后端决策模型推理：

- **顶层按内容分类体系分组**：第 2~8 类分别对应顶层字段；第 1 类仅做二元画面判定。
- **只输出最终识别结果**：不包含模型名称、裁剪区域、置信度、中间框选结果等运行过程信息（这些属于后续中间结果格式）。
- **单帧自包含**：每帧完整输出所有当前帧状态；不再使用 `*_change` 身份变化状态或跨帧缓存回填；对象消失即不再出现在对应数组中。
- **不输出未纳入识别范围的内容**：如面向方向、纯外观换装、房间背景主题、纯视觉粒子/临时特效、世界空间展示文字、游戏时间/记分/提示通知等。
- **直接显示文字的信息不进行视觉识别**：商店商品硬币钱数、基础资源数量、额外生命计数文本等，允许直接从游戏读取或由程序回填，不要求视觉模型 OCR；但钥匙/炸弹金色状态、全部卡牌/符文/魂石/口袋主动道具类别、药丸外观与红心/魂心资源交易情况仍属视觉识别范围（对应字段即使含文字展示，也不得据此排除）。
- **药丸仅输出外观**：前端只输出药丸外观（`pill.color_id`、`pill.giant` 等），不输出实际药丸功能/效果及识别状态；药丸外观与功能的映射关系由后端程序自行维护。
- **当前玩家角色可由外部上下文提供**：`ExternalValues.player_character_id` 由 mod 从游戏直接读取当前主角色身体 `PlayerType`（0~40），不由视觉模型识别；角色专属 HUD 输出形态据此选择（18=Bethany 灵魂充能、36=Tainted Bethany 血液充能、25=Tainted ??? 便便计数与 6 格效果队列、21=Tainted Isaac 被动道具槽位列表；其他角色或未知时不输出角色专属结构）。
- **顶层字段固定**：根对象始终包含全部顶层字段；非游戏内画面或无法判断画面类型时，第 2~8 类字段统一为 `null`。
- **所有识别字段可空**：除 `schema_version` 等协议元信息外，凡由模型识别得到的字段均允许 `null`，表示识别失败、被遮挡/不可见、无法判断或当前不适用。

## 根结构

```json
{
  "schema_version": "1.7",
  "screen": {
    "playable": true
  },
  "hud": {},
  "friendly_units": {
    "player_units": [],
    "familiars": []
  },
  "enemy_units": {
    "normal_enemies": [],
    "bosses": []
  },
  "neutral_units": [],
  "room": {
    "shape": null,
    "floor_box": null,
    "floor_outline": null,
    "doors": null,
    "entrances": null,
    "room_type_id": null,
    "functional_decorations": null,
    "water_current_direction": null
  },
  "scene_objects": {
    "obstacles": null,
    "mechanisms": null,
    "pickups": null,
    "chests": null,
    "pedestal_items": null,
    "interactables": null,
    "props": null
  },
  "combat_effects": {
    "projectiles": null,
    "beams_and_melee": null,
    "bombs": null,
    "area_effects": null,
    "creeps": null,
    "environmental_effects": null
  }
}
```

`schema_version` 固定为字符串 `"1.7"`。

## 顶层字段与分类对应关系

| 顶层字段 | 对应分类 | 类型 | 当前状态 |
|---|---|---|---|
| `schema_version` | 协议元信息 | string | 固定 `"1.7"` |
| `screen` | 第 1 类 全局画面与界面 | object / null | 已确认并写入 schema |
| `hud` | 第 2 类 固定 HUD 与叠加信息 | object / null | 已确认并写入 schema |
| `friendly_units` | 第 3 类 玩家与友方单位 | object / null | 已确认并写入 schema |
| `enemy_units` | 第 4 类 敌方单位 | object / null | 已确认并写入 schema |
| `neutral_units` | 第 5 类 中立单位 | array / null | 已确认并写入 schema |
| `room` | 第 6 类 房间结构与环境 | object / null | 已确认并写入 schema |
| `scene_objects` | 第 7 类 场景物件与可交互对象 | object / null | 已确认并写入 schema |
| `combat_effects` | 第 8 类 动态战斗与临时效果 | object / null | 已确认并写入 schema |

要求：

- 根对象及每一类子对象均使用 `additionalProperties: false`；顶层与各分类文档中列出的字段必须存在，未知值填 `null`。
- 第 8 类包含 `projectiles`、`beams_and_melee`、`bombs`、`area_effects`、`creeps`、`environmental_effects` 六个必填子字段，完整约束见 `schema/model_output.schema.json`。
- 同一可见实例不得在多个大类/子类中重复输出；除显式槽位/顺序字段外，数组顺序不承载语义。

## 通用约定

### 1. 坐标与几何

- 所有坐标均为相对**整张输入画面**的归一化数值 `[0, 1]`，原点左上角，x 向右、y 向下。
- 默认空间范围统一使用可见范围轴对齐包围盒 `box`：

```json
"box": {
  "x_min": 0.0,
  "y_min": 0.0,
  "x_max": 0.0,
  "y_max": 0.0
}
```

- `box` 无法确定时为 `null`；存在时必须同时包含四个具体边界。特殊类别如需方向、路径等额外几何信息，在该类内部增加专用字段。
- 需要单独表达点位置时使用 `point`（如出入口中心）：

```json
"point": {
  "x": 0.5,
  "y": 0.5
}
```

- `point` 无法确定时为 `null`；存在时必须同时包含 `x`、`y` 两个具体数值。

### 2. 空值、未知与失败

- 所有由识别得到的字段均为可空类型（`T | null`），包括对象、数组、枚举/身份、数值、布尔、几何字段等；嵌套对象中除特别说明（如 `box` 存在时四边不可缺失）外同样适用。
- `null` 表示识别失败、被遮挡/不可见、无法判断或当前不适用，不能用默认值替代。
- `null` 与具体值的区别：
  - `false` = 已确认否定；`null` = 未知/失败；
  - `0` = 已确认数值为 0；`null` = 数量未知/失败；
  - `[]` = 已确认没有该类实例；`null` = 该类整体识别失败或无法判断；
  - `{}` = 已确认存在该结构且字段已识别；`null` = 结构不可用/无法判断。
- 不使用 `"unknown"` 字符串枚举值；若检测到实例但类型无法细分，保留实例并将类型字段置为 `null`。

### 3. 画面状态与各分类关系

- `screen.playable = true`：游戏内可操作画面，第 2~8 类按对应结构输出（某大类整体识别失败时可为 `null`）。
- `screen.playable = false`：非游戏内画面，第 2~8 类统一为 `null`。
- `screen.playable = null`：无法判断画面类型，第 2~8 类统一为 `null`。

### 4. 程序回填与直接读取字段

- **直接显示文字的信息不进行视觉识别**：画面中直接显示文字/数字的部分——商店中显示的物品硬币钱数（`pedestal_items[].price.coins`）、基础资源数量（`hud.resources` 的 `coins`/`bombs`/`keys`）及角色专属计数数字（`resources.character_specific` 的 `soul_charges`/`blood_charges`/`poop_mana`）以及额外生命计数文本（`hud.health.extra_lives`）——不由视觉模型识别，允许直接从游戏中读取值或由程序回填；直接值缺失时字段为 `null`。该规则不改变对应字段在最终输出中的存在与可空语义。
- **仍必须由视觉识别的非文本/例外内容**：钥匙和炸弹是否为金色状态及 Giga Bomb 图标状态（`hud.resources.golden_key`/`golden_bomb`/`giga_bomb`）；Tainted ??? 的 6 格粪便效果队列图标/高亮与括号状态（`resources.character_specific.poop_spell_slots`）；Tainted Isaac 被动道具槽位列表图标、空槽灰点与选中括号（`hud.passive_items`）；全部卡牌/符文/魂石/口袋主动道具的类别与身份（`hud.pocket` 中 `kind`、`card_id`、`card_back`、`rune_back`、`item_id` 等）；药丸外观（`pill.color_id`、`pill.giant` 等颜色/大小外观）；使用红心或魂心资源交易的情况（`price.kind` 的 `hearts`/`soul_hearts`/`hearts_and_soul_hearts`/`free_heart` 及对应 `hearts`/`soul_hearts` 数量）。不得因相关位置出现名称/数字文字而将上述字段排除出识别范围。
- 前端药丸字段仅输出**外观**（`pill.color_id`/`pill.giant` 等，由视觉模型识别）；不输出实际药丸功能/效果及识别状态字段，药丸外观与功能的映射关系由后端程序自行维护。
- 主动道具 `charge_mode` 由程序根据 `item_id` 查询本地 `ItemConfig`/`items.xml` 回填，不由视觉模型凭外观猜测。
- 主动道具 `extra_hud` 的**有无**及每个条目的 `kind` 由程序根据 `item_id` 查表回填；视觉模型只识别各条目的 `count` 与 `active`。
- **当前玩家角色与角色专属 HUD 形态**：`ExternalValues.player_character_id` 由 mod 从游戏直接读取主角色 `PlayerType`，不由视觉模型识别；`hud.resources.character_specific` 的变体（`soul_charges`/`blood_charges`/`poop`）和 `hud.passive_items` 的有无据此选择，未提供或未知时保持 `null`，不凭画面猜测。`player_units[].character_id` 中主角色身体的值同样允许由该外部字段或游戏直读回填，不要求视觉模型识别。
- 默认 HUD 开启，默认不显示游戏时间和记分；未识别内容不设字段。
