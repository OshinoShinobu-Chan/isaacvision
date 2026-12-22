# HUD 480p 布局配置说明

坐标以 [`configs/hud/layout_480p.json`](../../../configs/hud/layout_480p.json) 为权威，字段语义对应模型输出协议 `schema_version = 2.0`（见 [第 2 类：固定 HUD 与叠加信息](../../schema/categories/02_hud.md)）；实机场景与标注说明见 [`examples/hud_regions/README.md`](../../../examples/hud_regions/README.md)。

- 基准：854×480（480p 16:9），左上原点；逻辑画面 427×240 按 `point_scale = 2` 映射；标定固定使用默认 `HudOffset=1.0000`（不运行时切换，`0.0000` 会裁切 HUD）。
- 校准状态：本次按 `scratch/model_output_review/` 的 854×480 实机复核帧补充校准 `pocket` 固定 4 槽、`health` 4 行心槽与 `active_primary` 叠层范围；其余区域沿用默认偏移实机示例并交叉核对。复核帧临时环境为 `HudOffset=0.0000`，已按 `FUN_00904610` 的 `(1.0 - HudOffset)` 偏移换算回本配置固定的默认偏移（左上 HUD x+40/y+24、右下口袋 x-32/y-12、左下饰品 x+44/y-32、底部 Boss 血条 y-24），并与默认偏移旧示例逐项对照。

## 区域与槽位

| 区域 / 槽位 | 语义、变体与识别边界 | 示例 |
|---|---|---|
| `health` | 血量网格与右侧额外生命数字，区域框 `(112,24)-(328,132)`。单血条 `hud.health.hearts` 最多 24 槽，按 6 列×最多 4 行排列（列起点 480p `x=126/150/174/198/222/246`，行起点 `y=38/58/78/98`，步距 24/20）；双血条时主条（高亮）占上行、`health.secondary` 暗显第二组占下一行，主/副各最多 6 槽，暗显不是空槽。右侧额外生命计数文本由程序直读回填 `health.extra_lives`，不属视觉识别目标；框右侧按两位数/后缀留量，底部覆盖第 4 行。 | [health.png](../../../examples/hud_regions/health.png) |
| `active_items_top_left`（`active_primary` / `active_secondary`） | 左上主/副主动道具槽（副槽为 Schoolbag，允许空槽）。`active_primary` `(55,16)-(124,98)` 覆盖主图标、右侧主槽充能条（含 The Battery 同条橙黄额外刻度）及 Book of Virtues 等可见叠层（叠层换算后约 `x=56..104, y=28..91`），左边界由 `57` 扩至 `55` 以完整覆盖叠层；`active_secondary` `(12,16)-(60,66)` 覆盖副图标与左侧可见充能条（默认 `HudOffset=1.0000` 的 `active_secondary_slot.png` 左侧可见绿色三格条；`scratch/model_output_review/charge/06`、`09` 偏移 0 左边缘无独立可见条不代表副槽恒无条）。两框允许边缘重叠，均可能带入邻槽边缘像素；`selected` 按槽位（`primary→true`、`secondary→false`），主/副槽与口袋主动充能字段均仅按当帧可见条输出：有刻度 `charge` 及同条橙黄 `overcharge`、无刻度 `full`、无条/出画不可判三项 `null`，不由内部数值补全；`extra_hud` 的 `kind` 需按画面图标与组合判断。 | [active_primary_slot.png](../../../examples/hud_regions/active_primary_slot.png) · [active_secondary_slot.png](../../../examples/hud_regions/active_secondary_slot.png) |
| `pocket`（`pocket_slot_0` ~ `pocket_slot_3`） | 右下角口袋区域，输出范围 `/hud/pocket/slots`，固定 4 项有序槽位 `slot=0,1,2,3`（空槽仍保留条目）。`slot 0` 为最前方大图标与名称/充能条，`(758,406)-(826,474)`；`slot 1~3` 为后位缩小图标或牌背，自前向后依次向上排列：`slot 1` `(781,390)-(826,432)`、`slot 2` `(781,370)-(826,412)`、`slot 3` `(781,350)-(826,392)`；父区域取四槽并集 `(758,350)-(826,474)`。后位口袋主动道具在右侧带小充能条，已包含在各槽框内；三后位框彼此及与前位框允许重叠，可能含邻层边缘像素。前位左界 `x=758` 兼顾主动道具左缘与旧示例文字避让，较长名称文字末尾可能少量落入前位框左侧。 | [pocket_front.png](../../../examples/hud_regions/pocket_front.png)（slot 0） · [pocket_middle.png](../../../examples/hud_regions/pocket_middle.png)（slot 1） · [pocket_back.png](../../../examples/hud_regions/pocket_back.png)（slot 2） |
| `held_trinkets`（`trinket_0` / `trinket_1`） | 左下饰品槽，最多 2 槽（Mom's Purse / Belly Button），框含右下阴影，两框可重叠并可能带入邻位边缘像素。Modeling Clay（166）在当前槽位内改变模拟显示的收藏品外观，`display_collectible_id` 仅凭画面识别；槽位范围不变。 | [trinket_0.png](../../../examples/hud_regions/trinket_0.png) · [trinket_1.png](../../../examples/hud_regions/trinket_1.png) |
| `resources`（`resources_bomb_icon` / `resources_key_icon`） | 左侧炸弹/钥匙图标槽，金币无特殊外观不设槽，数量与角色专属计数由程序直读；金色/Giga 图标状态与粪便队列仍须视觉识别，两槽排除右侧数字（炸弹槽另排除钥匙主体）。Tainted ??? 炸弹行由固定便便图标替代，不输出 `bombs`/`golden_bomb`/`giga_bomb`；其 6 格队列见 `poop_spell_slots`。 | [resources_bomb_icon.png](../../../examples/hud_regions/resources_bomb_icon.png) · [resources_key_icon.png](../../../examples/hud_regions/resources_key_icon.png) |
| `passive_items` | Tainted Isaac 左上被动道具列表（`player_character_id=21` 选 `tainted_isaac`，否则 `default` 不识别）。固定共用 2×6 共 12 个物理格（`passive_item_0..11`，父区域 `(116,90)-(268,146)`，格 32×32、步距 24/24），由程序先看父区**同帧可见网格**（图标、灰点与完整可见布局）判别 2×4 或 2×6，再按 `grid_rule.layouts` 映射到显示 `slot`：2×4 取物理格 `[0,1,2,3,6,7,8,9]` 两行按 4 列重排为显示 slot `0..7`（可见范围 `(116,90)-(220,146)`），2×6 物理格 `0..11` 恒等映射为显示 slot `0..11`（可见范围 `(116,90)-(268,146)`）；无法明确判别时 `passive_items=null`，不读取外部 Birthright 或道具状态直读。相邻框重叠可含邻位边缘像素。 | [passive_items.png](../../../examples/hud_regions/passive_items.png) |
| `poop_spell_slots` | Tainted ??? 资源行右侧 6 格粪便队列（`player_character_id=25` 选 `tainted_blue_baby`，否则 `default` 不识别），slot 0 恒为最左放大项并在 Hold 后循环、slot 1~5 为小图，slot 0/1 可重叠，炸弹行便便图标不设槽。 | [poop_spell_slots.png](../../../examples/hud_regions/poop_spell_slots.png) |
| `boss_health_bar` | Boss 血条背景/图标/填充条，normal/mini/static/stone 四种样式共用居中区域，`boss_hp_on_bottom=false` 选 `top`、默认底部，框紧贴含透明阴影的可见并集不留边。石质血条 `%d/%d` 波次数字（如 `1/6`、`3/6`）位于同一框内，按协议 2.0 由画面字形识别 `wave_current`/`wave_total`，此时 `fill=null`。 | [boss_health_bar_bottom.png](../../../examples/hud_regions/boss_health_bar_bottom.png) · [boss_health_bar_top.png](../../../examples/hud_regions/boss_health_bar_top.png) |

## Tainted Isaac 被动道具网格映射

- 实图依据：默认 `HudOffset=1.0000` 的 Birthright 12 槽示例 `examples/hud_regions/passive_items.png` 为 2×6 网格，物理格原点 `(116,90)`、格 32×32、列/行步距 24，父区域 `(116,90)-(268,146)`；`scratch/model_output_review/hud/10~12` 的 2×4 状态换算回默认偏移后同样位于左上原点与 24 px 步距，实际可见列为 `x=116/140/164/188`，灰点落在第二行后两列，可见范围 `(116,90)-(220,146)`，右侧 `x=220..268` 无格子。
- 映射规则：配置中的 12 个 `slots` 是物理格（`slot_value` 0~11 为 2×6 物理索引），不是最终输出 `slot`；`grid_rule.layouts` 给出两套 `display_physical_indices` 与反向 `physical_to_display`。2×4 时显示 slot `0..7` 对应物理索引 `[0,1,2,3,6,7,8,9]`（上行物理 0~3、下行物理 6~9，按 4 列行优先重排）；2×6 时显示 slot `0..11` 对应物理索引 `0..11`。
- 判别与歧义：程序先检查父区域同帧可见网格是 2×4 还是 2×6（图标、灰点与完整可见布局均计入），再选择映射；不引入外部 Birthright 选择器，也不按外部道具直读。网格被遮挡、裁切或无法明确判别时按 `grid_rule.ambiguity` 输出 `passive_items=null`。

## 边界约定

- 画面直接显示的文字与数字由程序直读，不属视觉识别目标；协议 2.0 明确石质 Boss 血条波次数字由同帧画面字形读取，Modeling Clay 显示收藏品与 `extra_hud` 条目也按画面识别。
- 小地图/完整楼层地图由后端维护，不设视觉识别区域或输出字段。
- 识别框可能含少量相邻 HUD/背景余量及槽位重叠像素，裁剪预处理与归一化由后续适配器实现。
