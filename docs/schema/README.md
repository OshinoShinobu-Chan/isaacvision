# 模型输出 Schema 设计文档

本目录维护模型输出协议（`schema_version = 2.0`）设计文档，机器定义见 [schema/model_output.schema.json](../../schema/model_output.schema.json)。版本、空值、坐标、程序回填与可见性边界等共通规则见 [顶层设计](top_level.md)。

## 文档结构

- [顶层设计](top_level.md)：范围、顶层字段、通用约定与程序回填/视觉识别边界。
- [第 1 类：全局画面与界面](categories/01_global_screen.md)
- [第 2 类：固定 HUD 与叠加信息](categories/02_hud.md)
- [第 3 类：玩家与友方单位](categories/03_friendly_units.md)
- [第 4 类：敌方单位](categories/04_enemy_units.md)
- [第 5 类：中立单位](categories/05_neutral_units.md)
- [第 6 类：房间结构与环境](categories/06_room.md)
- [第 7 类：场景物件与可交互对象](categories/07_scene_objects.md)
- [第 8 类：动态战斗与临时效果](categories/08_combat_effects.md)

## 当前状态

- 第 1~8 类均已写入 schema。协议统一为 2.0；独立契约版本（如 `ExternalContext.contract_version`、`TaskRequest.contract_version`）与 `schema_version` 相互独立。
- 第 8 类含 8.4 `combat_effects.creeps[].mask`（可见水迹像素 RLE）、8.6 `combat_effects.landing_shadows`（所有来源统一检测的落点预警投影）及新增 `combat_effects.indicators`（粗类 `indicator` 经专家识别；仅描述当前可见瞄准/追踪线或靶标，不推断前摇、阵营、危险）等，协议语义见 [第 8 类：动态战斗与临时效果](categories/08_combat_effects.md)。
- 完整输出示例：[world_output.json](../architecture/world_detection/world_output.json)。
- 自动标注按任务全量 100% 自动生成 + 校验，不完整样本整样本拒绝，无人工或跳字段；规范见 [自动标注](../architecture/automatic_labeling.md)，来源清单见 [label_sources.json](../architecture/label_sources.json)。
- 单帧可见信息用于完整单人局内决策，不承诺透视未知；前端→后端覆盖与歧义降级见 [架构顶层设计](../architecture/top_level.md)。
