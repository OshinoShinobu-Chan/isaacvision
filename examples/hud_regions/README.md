# HUD 区域示例截图

本目录存放 HUD 480p 布局配置的区域示例截图。每张图均为一张完整的 854×480 实机游戏帧画面（实际运行《以撒的结合：忏悔》v1.7.9b 截取），并用红色实线框标出对应区域的裁剪范围；所有示例的框内均包含该区域对应的实际 HUD 内容。

- 框选来源：`configs/hud/layout_480p.json`
- 标注框：`(255, 32, 32)` 实线边框，按配置的 480p 坐标以内缩 3 px 方式绘制，不改变框外/框内的游戏画面内容。
- 默认 HUD 偏移固定为 `HudOffset=1.0000`（`options.ini`）。`health.png`、`active_primary_slot.png`、`active_secondary_slot.png`、`pocket_front.png`/`pocket_middle.png`/`pocket_back.png`、`trinket_0.png`/`trinket_1.png`、`resources_bomb_icon.png`/`resources_key_icon.png`、角色专属识别变体示例 `passive_items.png`/`poop_spell_slots.png` 与 `boss_health_bar_bottom.png`/`boss_health_bar_top.png` 已按该默认偏移重新截取并校准；其余区域示例与坐标待后续逐项重新校准。
- `health.png`：默认 `HudOffset=1.0000` 下实际运行游戏内场景（抹大拉 + 长子名分 + 嗝屁猫，填满 3 排×6 列共 18 颗满红心，并显示额外生命数量 `x9`；`x9` 为直接显示文字，现由程序直接从游戏读取，不作为视觉识别目标）；红框为 `regions[health]` 的 480p 框 `(112,24)-(328,112)`。
- `active_primary_slot.png` / `active_secondary_slot.png`：来自同一默认 `HudOffset=1.0000` 实机场景；主主动道具 The D6（充能 3/6，带刻度充能条）与 Schoolbag 副主动道具 The Book of Belial（满充能白色描边及左侧充能条）。红框分别为 `slots[active_primary]` `(57,16)-(124,98)`（左边界收窄避开副槽位）和 `slots[active_secondary]` `(12,16)-(60,66)`（覆盖副图标与左侧充能条，右边界收至主图标前避开主槽位）。
- 其余常规 HUD 示例底图（待按默认偏移逐项重截）：此前运行游戏内场景（普通角色），包含主主动道具 The D6、副主动道具 The Book of Belial（Schoolbag）、卡牌 The Fool、饰品 Swallowed Penny、多种心型血量。
- `resources_bomb_icon.png` / `resources_key_icon.png`：基础资源视觉图标槽示例（默认 `HudOffset=1.0000`，来自基础资源实机调查帧）。金币无特殊外观形态直接忽略；`resources_bomb_icon.png`（Giga Bomb 最大图标范围，源帧状态 `giga=1`）红框为 `slots[resources_bomb_icon]` `(40,114)-(70,142)`，覆盖普通/金炸弹完整图标及 Giga Bomb 最大可见图标范围，右边界 `x=70` 排除右侧炸弹数量数字；`resources_key_icon.png`（Golden Key 状态，源帧状态 `goldkey=true`）红框为 `slots[resources_key_icon]` `(48,140)-(66,164)`，紧贴普通/金钥匙图标可见范围，右边界 `x=66` 排除右侧钥匙数量数字（数字自 `x=70` 起）。数量文字仍由程序直接读取，不属视觉识别目标；钥匙/炸弹金色状态及 Giga Bomb 图标状态仍须视觉识别。
- `passive_items.png` / `poop_spell_slots.png`：角色专属识别变体示例（默认 `HudOffset=1.0000`；同一角色的全部槽位框绘制在同一张图上，槽位框按配置允许重叠）。
  - `passive_items.png`：Tainted Isaac（`player_character_id=21`）Birthright 12 槽状态（源帧 12 个被动道具全满）。红框为 `passive_items` 变体的 `passive_item_0..11` 共 12 个 32×32 槽位框，按 2 行×6 列排列；槽位原点 x=`116/140/164/188/212/236`，y=`90/114`，相邻框重叠 8 px；父区域 `(116,90)-(268,146)`。无 Birthright/空槽位置同样按 12 槽固定切分，由模型识别为空结果。
  - `poop_spell_slots.png`：Tainted ???（`player_character_id=25`）6 格粪便效果队列（源帧状态 `poop=4/9`，队列 `stone,corny,stinky,bomb,stone,bomb`）。红框为 `poop_spell_slots` 变体的 `poop_spell_slot_0..5`：slot 0 为当前最左侧放大图标 48×48 框 `(108,82)-(156,130)`；slot 1~5 为 32×32 小图标框，起点 x=`140/164/188/212/236`、y=`90`；slot 0 与 slot 1 框允许重叠；父区域 `(108,82)-(268,130)`。
- `boss_health_bar_bottom.png` / `boss_health_bar_top.png`：默认 `HudOffset=1.0000` 下实际运行游戏生成 Monstro 后截取（分别对应 `BossHpOnBottom=1` 底部与 `BossHpOnBottom=0` 顶部）；红框为 `regions[boss_health_bar]` 紧贴所有血条样式（normal/mini/static/stone）及透明阴影并集的 480p 裁剪框，底部 `(285,410)-(547,450)`、顶部 `(285,26)-(547,66)`（均为 262×40）。
- `pocket_front.png` / `pocket_middle.png` / `pocket_back.png`：来自同一默认 `HudOffset=1.0000` 实机场景的三个左 Ctrl 切换状态（Tainted Lazarus + Starter Deck + 口袋主动道具 Flip + The Magician/The Fool；三帧均前/中/后三个位置有物品）。三张图每次都把带充能条、可见范围最大的口袋主动道具 Flip 置于对应展示槽位：`pocket_front.png` 中 Flip 在前排（前=Flip 大图标及充能条，中=The Magician 塔罗牌背，后=The Fool 塔罗牌背）；`pocket_middle.png` 中 Flip 在中位（前=The Fool 牌面，中=Flip 小图标及充能条，后=The Magician 塔罗牌背）；`pocket_back.png` 中 Flip 在末位（前=The Magician 牌面，中=The Fool 塔罗牌背，后=Flip 小图标及充能条）。红框分别为 `slots[pocket_front]` `(758,406)-(826,474)`（左边界位于 Flip 名称文字黑边之后，排除文字部分）、`slots[pocket_middle]` `(781,390)-(826,432)`、`slots[pocket_back]` `(781,370)-(826,412)`；三框允许重叠。
- `trinket_0.png` / `trinket_1.png`：来自同一默认 `HudOffset=1.0000` 实机场景的两种饰品组合状态（Mom's Purse 解锁第二饰品槽，两帧均两个饰品槽有物品，两图均包含两个饰品图标及其右下 30% 透明黑色阴影）。`trinket_0.png` 中 `trinket_0` 为 Bloody Penny（可见像素触及右、下极值且宽度 30 px 最大）、`trinket_1` 为 Chewed Pen（触及左极值且宽度 30 px 最大）；`trinket_1.png` 中 `trinket_1` 为 AAA Battery（触及上极值且高度 28 px 最大）、`trinket_0` 为 Bloody Penny。两图合起来覆盖左/上/右/下四侧可见像素极值；红框分别为 `slots[trinket_0]` `(86,388)-(160,464)` 和 `slots[trinket_1]` `(38,340)-(112,416)`，两框按槽位允许重叠。

## 文件列表

| 文件 | 对应配置 | 框中内容 |
|---|---|---|
| `health.png` | `regions[health]` | 默认 `HudOffset=1.0000`；抹大拉 + 长子名分 3 排×6 列共 18 颗满红心，含嗝屁猫（Dead Cat）额外生命 `x9`（文本计数由程序直接从游戏读取，非视觉识别目标） |
| `active_primary_slot.png` | `slots[active_primary]` | 默认 `HudOffset=1.0000`；主主动道具槽裁剪范围（The D6 充能 3/6 及刻度充能条），左侧收窄至 `x=57` 避免带入 Schoolbag 副主动 The Book of Belial |
| `active_secondary_slot.png` | `slots[active_secondary]` | 默认 `HudOffset=1.0000`；副主动道具槽裁剪范围（The Book of Belial 满充能白色描边、左侧充能条，右边界收至主图标前） |
| `pocket_front.png` | `slots[pocket_front]` | 默认 `HudOffset=1.0000`；右下口袋前排口袋主动道具 Flip 大图标及充能条（左边界 `x=758` 排除名称文字并完整覆盖主动道具极值）；同帧中位为 The Magician 塔罗牌背、末位为 The Fool 塔罗牌背 |
| `pocket_middle.png` | `slots[pocket_middle]` | 默认 `HudOffset=1.0000`；右下口袋中位口袋主动道具 Flip 小图标及充能条（同帧前排 The Fool 牌面、末位 The Magician 塔罗牌背） |
| `pocket_back.png` | `slots[pocket_back]` | 默认 `HudOffset=1.0000`；右下口袋末位口袋主动道具 Flip 小图标及充能条（同帧前排 The Magician 牌面、中位 The Fool 塔罗牌背） |
| `trinket_0.png` | `slots[trinket_0]` | 默认 `HudOffset=1.0000`；左下主饰品槽裁剪范围（Bloody Penny 触及右/下极值、宽度 30 px 最大 + 右下阴影；同帧 `trinket_1` 有 Chewed Pen 触及左极值，两个槽位均有物品） |
| `trinket_1.png` | `slots[trinket_1]` | 默认 `HudOffset=1.0000`；左下第二饰品槽裁剪范围（AAA Battery 触及上极值、高度 28 px 最大 + 右下阴影；同帧 `trinket_0` 有 Bloody Penny，两个槽位均有物品） |
| `resources_bomb_icon.png` | `slots[resources_bomb_icon]` | 默认 `HudOffset=1.0000`；炸弹图标槽 `(40,114)-(70,142)`，Giga Bomb 最大图标范围示例（覆盖普通/金炸弹与 Giga 图标，排除右侧炸弹数量数字；数量文字程序直读，金色/Giga 状态视觉识别） |
| `resources_key_icon.png` | `slots[resources_key_icon]` | 默认 `HudOffset=1.0000`；钥匙图标槽 `(48,140)-(66,164)`，Golden Key 示例（覆盖普通/金钥匙图标，排除右侧钥匙数量数字；数量文字程序直读，金色状态视觉识别） |
| `passive_items.png` | `variants[tainted_isaac].slots[passive_item_0..11]` | 默认 `HudOffset=1.0000`；Tainted Isaac 被动道具列表 12 槽固定切分（2×6 个 32×32 槽位框同图展示，允许重叠；Birthright 12 槽状态） |
| `poop_spell_slots.png` | `variants[tainted_blue_baby].slots[poop_spell_slot_0..5]` | 默认 `HudOffset=1.0000`；Tainted ??? 6 格粪便效果队列（slot 0 放大 48×48 + slot 1~5 小图标 32×32，全部槽位框同图展示，允许重叠） |
| `boss_health_bar_bottom.png` | `regions[boss_health_bar]` 默认/底部变体 | 默认 `HudOffset=1.0000`；底部 Boss 血条与骷髅图标（Monstro），紧贴框 `(285,410)-(547,450)` |
| `boss_health_bar_top.png` | `regions[boss_health_bar]` `boss_hp_on_bottom=false` 变体 | 默认 `HudOffset=1.0000`；顶部 Boss 血条与骷髅图标（Monstro），紧贴框 `(285,26)-(547,66)` |
