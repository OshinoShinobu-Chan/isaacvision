# 第 1 类：全局画面与界面

对应根字段：`screen`。

## 设计定义

仅做二元判定，区分：

- **游戏内可操作画面**：可以正常操控角色/进行游戏的世界画面。
- **非游戏内画面**：标题/存档/角色选择/设置/挑战等菜单、加载/转场、过场/结局、死亡/结算、暂停、说明页、系统弹窗等。

不进一步细分菜单、过场或弹窗的具体类型，也不识别非游戏内画面的界面内容；菜单/过场中的角色、怪物、物品插画不作为世界层实体输出。

## 输出字段

| 字段 | 类型 | 说明 |
|---|---|---|
| `screen.playable` | `boolean \| null` | `true` = 游戏内可操作画面；`false` = 非游戏内画面；`null` = 无法判断画面类型 |

## 与其他顶层字段的关系

- `screen.playable = false`：`hud`、`friendly_units`、`enemy_units`、`neutral_units`、`room`、`scene_objects`、`combat_effects` 全部必须为 `null`。
- `screen.playable = null`：上述第 2~8 类字段同样全部必须为 `null`。
- `screen.playable = true`：第 2~8 类字段通常为对象/数组；若某一大类整体识别失败，可为 `null`。

## Schema 约束

- `screen` 为 `object`，`additionalProperties: false`，必须包含 `playable` 字段。
- 根 schema 通过条件约束保证 `screen.playable` 不为 `true` 时第 2~8 类字段全部为 `null`。
