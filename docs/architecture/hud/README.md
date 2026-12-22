# HUD 信息处理

本目录维护 HUD 固定区域布局、槽位裁剪、识别任务与结果回填说明，对应模型输出协议 `schema_version = 2.0`。

## 文档

- [480p 布局说明](layout_480p.md)：坐标基准、区域/变体语义、识别边界与校准状态。
- [识别项目与路由清单](../models/routes.md)：各区域的模板、图标识别与程序回填分工。
- [示例截图](../../../examples/hud_regions/README.md)：实机帧标注示例；坐标以 [`configs/hud/layout_480p.json`](../../../configs/hud/layout_480p.json) 为准。

## 相关文档

- [外部上下文契约](../contracts/external.md) · [任务契约](../contracts/tasks.md) · [第 2 类：固定 HUD 与叠加信息](../../schema/categories/02_hud.md)
