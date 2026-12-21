# HUD 信息处理

本目录维护 HUD 信息处理相关的架构与实现说明，涵盖 HUD 固定区域布局配置、布局/变体解析、固定槽位裁剪、HUD mask 生成、HUD 识别任务组织与结果回填等主题。

## 文档结构

- [HUD 480p 布局配置说明](layout_480p.md)：`configs/hud/layout_480p.json` 的坐标基准、各区域/槽位/掩码的来源依据、示例截图与待校准边界。
- 示例截图目录：`examples/hud_regions/`，包含各 HUD 区域的完整游戏帧实线框示例。

## 相关文档

- [外部上下文契约](../contracts/external.md)：`boss_hp_on_bottom`、`player_character_id` 等外部信息字段。
- [任务契约](../contracts/tasks.md)：HUD 识别任务使用的统一任务请求与结果契约。
- [第 2 类：固定 HUD 与叠加信息](../../schema/categories/02_hud.md)：最终输出中 `hud` 字段的协议语义。
