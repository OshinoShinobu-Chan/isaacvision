# 模型输出 Schema 设计文档

本目录维护新版模型输出协议（`schema_version = 1.7`）的设计文档，对应 JSON Schema：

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
- 所有由识别得到或直接读取的字段均允许 `null` 表示识别失败/未知/不适用；`null` 与 `false`、`0`、`[]`、`{}` 等具体值严格区分。
- **画面直接显示文字的信息不进行视觉识别**：商店商品硬币钱数、基础资源数量以及额外生命计数文本等允许直接从游戏读取或由程序回填；钥匙/炸弹金色状态、全部卡牌/符文/魂石/口袋主动道具类别、药丸外观与红心/魂心资源交易情况仍属于视觉识别范围，不得因文字规则排除。
- **药丸仅输出外观**：前端只输出药丸外观（`PillColor` 颜色、`giant` 大小等），不输出实际药丸功能/效果及识别状态；药丸外观与功能的映射关系由后端程序自行维护。详见 [顶层设计](top_level.md)、第 2 类与第 7 类文档。
- **当前玩家角色由外部上下文提供**：`ExternalValues.player_character_id` 由 mod 从游戏直接读取，不由视觉模型识别；角色专属资源 HUD（Bethany/Tainted Bethany/Tainted ???）与 Tainted Isaac 被动道具槽位列表按该角色类型选择输出形态。
- 协议不使用 `"unknown"` 字符串枚举值；无法判断时使用 `null`。
