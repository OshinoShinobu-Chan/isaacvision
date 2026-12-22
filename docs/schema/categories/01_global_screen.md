# 第 1 类：全局画面与界面

对应根字段：`screen`；机器定义见 [schema](../../../schema/model_output.schema.json)。

- 仅做二元 gate 判定：`screen.playable` 为 `true`=游戏内可操作画面，`false`=确认非游戏内/不可操作画面，`null`=无法判断画面类型。
- 非游戏内画面包括标题/存档/角色选择/设置/挑战等菜单、加载/转场、过场/结局、死亡/结算、暂停、说明页、控制台、系统弹窗等；不进一步细分类型，也不识别其中的界面内容；菜单/过场中的角色、怪物、物品插画不作为世界层实体输出。
- `screen.playable` 为 `false` 或 `null` 时，第 2~8 类统一为 `null`；根对象字段仍齐全。
- `screen.playable = true` 时第 2~8 类按各类结构输出，某大类整体识别失败可为 `null`（详见 [顶层设计](../top_level.md)）。

## 输入前置与 gate 边界

- 输入链路可前置拦截非游戏/不可操作画面，不送入感知；若帧仍进入输出链路，必须按上述 gate 输出 `false` 或 `null` 且第 2~8 类全为 `null`。
- 实测中的 `IsPaused()` 与 `AreControlsEnabled()` 仅作**离线筛选辅助**，联合条件只覆盖已测样本，不单独证明可操作；未测加载转场/菜单仍需画面复核，不得据此新增线上直读字段或扩展 `ExternalValues`。
- 运行时维持 `ExternalValues` 三字段（`screen_playable`、`boss_hp_on_bottom`、`player_character_id`）与既有直读白名单不变；`screen_playable` 可为 `true`/`false`/`null`，对应上述输出规则。
