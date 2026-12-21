# 项目架构设计文档

本目录维护 IsaacVision 视觉前端的整体架构设计文档，与输出协议 `schema/model_output.schema.json` 配套。

## 文档结构

- [顶层设计](top_level.md)：范围、总体流程、模块边界与接口原则、运行时约束与设计原则。
- [输入帧契约](contracts/input.md)：`FrameInput` 的用途、注意事项与字段语义。
- [外部上下文契约](contracts/external.md)：`ExternalContext` / `ExternalValues` 的用途、注意事项与字段语义（含当前玩家角色 `player_character_id`）。
- [几何与坐标契约](contracts/geometry.md)：`CoordinateSpace` / `Box` / `Point` / `CropSpec` 的坐标约定与字段语义。
- [任务契约](contracts/tasks.md)：`TaskStatus` / `TargetRef` / `TargetCandidate` / `TaskRoute` / `TaskRequest` / `RecognizedFragment` / `ModuleIssue` / `TaskResult` 的执行状态、关联、路由请求、识别结果与字段语义。
- [HUD 信息处理](hud/README.md)：HUD 布局、裁剪、mask 与识别相关文档的入口。
  - [HUD 480p 布局配置说明](hud/layout_480p.md)：`configs/hud/layout_480p.json` 的坐标基准、各区域/槽位/掩码的来源依据与待校准边界。

## 当前状态

- 已确认：顶层设计。
- 已实现：输入帧契约 `FrameInput`；外部上下文契约 `ExternalContext` / `ExternalValues`；几何与坐标契约 `CoordinateSpace` / `Box` / `Point` / `CropSpec`；任务契约 `TaskStatus` / `TargetRef` / `TargetCandidate` / `TaskRoute` / `TaskRequest` / `RecognizedFragment` / `ModuleIssue` / `TaskResult`。
- 后续补充：模块通用数据约定及各阶段接口细化文档。

## 通用说明

- 目标游戏：《以撒的结合：忏悔》（Repentance）**v1.7.9b**，仅单人游戏。
- 最终输出遵循 `schema/model_output.schema.json`（`schema_version = 1.7`）。
- 当前阶段只设计架构与模块接口，不指定具体模型结构、训练方法和部署技术选型。
