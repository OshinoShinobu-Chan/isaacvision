# 模型输出 Schema 设计文档

本目录维护新版模型输出协议（`schema_version = 1.0`）的设计文档，对应 JSON Schema：

- `schema/model_output.schema.json`

## 文档结构

- [顶层设计](top_level.md)：范围、顶层字段结构、通用约定与当前实现状态。
- [第 1 类：全局画面与界面](categories/01_global_screen.md)
- [第 2 类：固定 HUD 与叠加信息](categories/02_hud.md)
- [第 3 类：玩家与友方单位](categories/03_friendly_units.md)
- [第 4 类：敌方单位](categories/04_enemy_units.md)
- [第 5 类：中立单位](categories/05_neutral_units.md)
- [第 6 类：房间结构与环境](categories/06_room.md)
- [第 7 类：场景物件与可交互对象](categories/07_scene_objects.md)
- [第 8 类：动态战斗与临时效果](categories/08_combat_effects.md)

## 当前状态

- 已确认并写入 schema：顶层设计、第 1 类、第 2 类、第 3 类、第 4 类、第 5 类、第 6 类、第 7 类、第 8 类。

## 通用说明

- 目标游戏版本：**《以撒的结合：忏悔》（Repentance）v1.7.9b**，仅单人游戏。
- 所有由识别得到的字段均允许 `null` 表示识别失败/未知/不适用；`null` 与 `false`、`0`、`[]`、`{}` 等具体值严格区分。
- 协议不使用 `"unknown"` 字符串枚举值；无法判断时使用 `null`。
