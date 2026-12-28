# 项目架构设计文档

IsaacVision 视觉前端架构文档，配套输出协议 [`schema/model_output.schema.json`](../../schema/model_output.schema.json)（`schema_version = 2.0`）。

## 文档导航

- [顶层设计](top_level.md)：范围、DAG、约束与决策覆盖表。
- [前端专家模型选型与训练计划](models/README.md) · [识别项目与路由清单](models/routes.md)：三套权重、确定性算法及验收目标。
- 数据集：[采集方案](datasets/controlled_capture.md) · [复现与监控](datasets/operations.md) · [验收与缺口](datasets/acceptance.md) · [Windows 玩家端任务书](datasets/windows_agent_prompt.md)。
- [自动标注](automatic_labeling.md)：按任务全量 100% 自动生成与校验规范。
- [标签来源清单](label_sources.json)：字段级标注来源定义与覆盖矩阵（已建立）。
- [输入帧契约](contracts/input.md)：`FrameInput`。
- [外部上下文契约](contracts/external.md)：`ExternalContext` / `ExternalValues`。
- [几何与坐标契约](contracts/geometry.md)：坐标空间与几何类型。
- [任务契约](contracts/tasks.md)：状态、路由、片段与世界检测。
- [世界目标检测](world_detection/README.md)：阶段 B 边界、粗类与验收。
- [HUD 信息处理](hud/README.md) / [动态裁剪与逻辑锚点](hud/layout.md)。

## 当前状态

- 目标 Repentance **v1.7.9b**（单人），输出协议 `schema_version = 2.0`；独立契约版本与 `schema_version` 分离。
- 运行时维持既有直读白名单与 `ExternalValues` 三字段，不新增隐藏身份、内存或状态直读；非游戏/不可操作输入可由链路前置拦截，不送入感知。
- 契约已实现；前端选型与训练计划已设计，尚未实现或实测模型。自动标注要求按任务全量 100% 自动生成 + 校验，不完整整样本拒绝，无人工或跳字段。
