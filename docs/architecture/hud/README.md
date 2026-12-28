# HUD 信息处理

本目录维护 HUD 区域锚点、按原生分辨率裁剪槽位、识别任务与结果回填说明，对应模型输出协议 `schema_version = 2.0`。

## 文档

- [动态裁剪与逻辑锚点](layout.md)：原生和模型坐标换算、区域与变体语义、识别边界。
- [识别项目与路由清单](../models/routes.md)：各区域的模板、图标识别与程序回填分工。
- [示例截图](../../../examples/hud_regions/README.md)：[`configs/hud/layout.json`](../../../configs/hud/layout.json) 在 854×480 实机画面上的区域和槽位。

## 相关文档

- [外部上下文契约](../contracts/external.md) · [任务契约](../contracts/tasks.md) · [第 2 类：固定 HUD 与叠加信息](../../schema/categories/02_hud.md)
