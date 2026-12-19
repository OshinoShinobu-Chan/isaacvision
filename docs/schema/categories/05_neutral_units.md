# 第 5 类：中立单位

对应顶层字段：`neutral_units`（`array | null`）。

## 范围与边界

- 仅针对《以撒的结合：忏悔》（Repentance）v1.7.9b 单人游戏；不包含《忏悔+》及其他版本。
- 5.1 **店主类非敌对单位**：所有以店主外观出现的非敌对单位，包括普通店主、隐藏房店主、错误房店主、特殊店主、特殊隐藏房店主，以及外观无法与普通店主区分的 `Dummy` 等非敌对目标实体；全部合并为同一子类。
- 每个可见实例单独输出一条、不合并；数组顺序不承载语义。无可见实例为 `[]`，整体识别失败或无法判断为 `null`。
- 只输出可见外观/变体身份与可见范围；不输出动作、血量、面向方向、攻击/交互状态、来源或场景上下文。
- **普通店主与 `Dummy` 不强行区分**：`Dummy`（引擎 `EntityType=964`、`Variant=0`）使用与普通店主相同的动画资源 `017.001_Shopkeeper.anm2`，视觉完全一致，两者均输出 `variant_id = 0`。
- **特殊店主与普通店主**、**特殊隐藏房店主与隐藏房店主**分别按 5 种可见变体区分；若画面过小或被遮挡导致无法可靠区分具体变体，保留该实例并将 `variant_id` 置为 `null`，不得用 `0` 猜测。
- 店主被攻击或破坏后的残留状态暂不单独建模。
- 机器、乞丐、猜壳/抓娃娃小游戏等可交互实体归第 7 类；场景家具与固定道具归第 7 类；Boss、普通敌人、Boss 部件归第 4 类；被魅惑/友方化的敌人仍归第 4 类。

```json
"neutral_units": [
  {
    "variant_id": 0,
    "box": {
      "x_min": 0.42,
      "y_min": 0.36,
      "x_max": 0.49,
      "y_max": 0.48
    }
  },
  {
    "variant_id": 4,
    "box": {
      "x_min": 0.68,
      "y_min": 0.20,
      "x_max": 0.73,
      "y_max": 0.44
    }
  }
]
```

`neutral_units` 整体识别失败时为 `null`。

## 5.1 `neutral_units[]` 店主类非敌对单位

类型：`array | null`。每个可见实例输出一个对象。

| 字段 | 类型 | 说明 |
|---|---|---|
| `variant_id` | int \| null | 店主外观的引擎 `Variant` ID（`EntityType=17` 的 `variant 0~4`；外观相同的 `Dummy 964.0` 按 `0` 输出）；取值见下表；检测到实例但无法细分时为 `null` |
| `box` | box \| null | 该实例的可见范围归一化包围盒（相对整张输入画面 `[0,1]`，原点左上角）；无法确定时为 `null` |

### `variant_id` 枚举

| `variant_id` | 名称 | 本地实体/资源依据 | 外观说明 |
|---|---|---|---|
| `0` | 普通店主（Shopkeeper） | `17.0` `Shopkeeper`，`gfx/017.001_Shopkeeper.anm2`；`964.0` `Dummy` 复用同一 `anm2path` 与动画 | 蹲坐的灰色店主；`Dummy` 外观与其完全一致，统一输出 `0` |
| `1` | 隐藏房店主（Secret Room Keeper） | `17.1` `Secret Room Keeper`，`gfx/017.002_Secret Room Keeper.anm2` | 从上方绳索/杆悬挂的店主形象（`effects/hangingguys.png`） |
| `2` | 错误房店主（Error Room Keeper） | `17.2` `Error Room Keeper`，`gfx/017.003_ErrorKeeper.anm2` | 更深蓝灰配色、头顶深色块的店主，带 “I AM ERROR” 气泡（气泡为外观一部分，不单独输出） |
| `3` | 特殊店主（Special Shopkeeper） | `17.3` `Special Shopkeeper`，`gfx/017.004_Special Shopkeeper.anm2` | 基础蹲坐店主造型，但眼部为醒目的白色大眼（`effects/shopkeepers` 特殊图集） |
| `4` | 特殊隐藏房店主（Special Secret Room Keeper） | `17.4` `Special Secret Room Keeper`，`gfx/017.005_Special Secret Room Keeper.anm2` | 悬挂造型 + 特殊店主白色大眼（`effects/special_hangingguys.png`） |
| `null` | 无法判断 | — | 检测到店主类实例但无法可靠判断具体外观变体（如普通/特殊差异被遮挡或分辨率不足） |

说明：

- 本地 `entities2.xml` 中 `EntityType=17` 仅有以上 `variant 0~4` 五种可见变体；`Dummy` 是独立的 `EntityType=964`、`Variant=0`，但复用普通店主动画且无法从单帧外观区分，故不为其设置独立 API 枚举。
- 反编译初始化逻辑（`FUN_00698fb0`）也按 `variant` 区分表现：`0`/`3` 使用 `Shopkeeper %u` 动画，`1`/`4` 使用 `Guy%u` 悬挂动画，`2` 使用错误房店主专用动画；初始化时随机选择的动画序号 `1~9` 只是普通动作/姿态变化，不构成额外变体，不输出。
- 特殊店主与普通店主仅在眼部等细节上有差异；特殊隐藏房店主与隐藏房店主同理。变体识别不确定时使用 `null`。
- 本类不输出 `entity_type`、`subtype`、状态效果、动作、血量或交易/攻击信息。

## Schema 约束

- `neutral_units` 为 `array | null`；数组元素为 `neutralUnit` 对象，整体识别失败时为 `null`，确认无实例时为 `[]`。
- 每个元素 `additionalProperties: false`，必须包含 `variant_id` 与 `box`。
- `variant_id` 为整数或 `null`，且仅允许 `0`、`1`、`2`、`3`、`4`、`null`。
- `box` 复用顶层通用定义：存在时必须同时包含四个归一化边界；无法确定时为 `null`。
- 所有由识别得到的字段均允许 `null`；不能以默认值（如 `0`）替代识别失败或无法判断。
