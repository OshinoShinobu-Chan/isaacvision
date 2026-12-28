# HUD 区域示例截图

本目录展示模型输出协议 `schema_version = 2.0` 对应的 HUD 裁剪范围。示例均为《以撒的结合：忏悔》v1.7.9b 的 854×480 完整实机画面，红色实线框标出各区域。

- 框选来源：[`configs/hud/layout.json`](../../configs/hud/layout.json)（`hud-logical-v1`）。配置以游戏逻辑点记录相对锚点的偏移，本文坐标均为样例截图上的像素。其他分辨率按[游戏视口和 HUD 锚点](../../docs/architecture/hud/layout.md)换算。
- 标注框：`(255, 32, 32)` 实线边框，按上述 854×480 样例像素框以内缩 3 px 方式绘制，不改变框外/框内的游戏画面内容。
- 默认 HUD 偏移固定为 `HudOffset=1.0000`（`options.ini`）。`health.png`、`active_primary_slot.png`、`active_secondary_slot.png`、`pocket_front.png`/`pocket_middle.png`/`pocket_back.png`、`trinket_0.png`/`trinket_1.png`、`resources_bomb_icon.png`/`resources_key_icon.png`、角色专属识别变体示例 `passive_items.png`/`poop_spell_slots.png` 与 `boss_health_bar_bottom.png`/`boss_health_bar_top.png` 均已按该默认偏移校准；其中 `health.png` 与 `active_primary_slot.png` 的红框已同步到本次更新后的配置范围。新增的 `pocket_slot_3` 与 4 行心槽由 `scratch/model_output_review/` 的 854×480 实机复核帧换算回默认偏移后核对，本次不新增示例资产。
- `health.png`：默认 `HudOffset=1.0000` 下实际运行游戏内场景（抹大拉 + 长子名分 + 嗝屁猫，填满 3 排×6 列共 18 颗满红心，并显示额外生命数量 `x9`；`x9` 为直接显示文字，现由程序直接从游戏读取，不作为视觉识别目标）；红框为 `regions[health]` 在 854×480 样例上的像素框 `(112,24)-(328,132)`，覆盖单血条最多 24 槽（6 列×最多 4 行）及右侧额外生命文本范围；双血条时上方高亮主条与下方暗显 `health.secondary` 各最多 6 槽也位于该框内。本图本身为 3 排旧示例场景，第 4 排为配置预留范围。
- `active_primary_slot.png` / `active_secondary_slot.png`：来自同一默认 `HudOffset=1.0000` 实机场景；主主动道具 The D6（充能 3/6，带刻度充能条）与 Schoolbag 副主动道具 The Book of Belial（满充能白色描边，左侧明见绿色三格刻度条）。红框分别为 `slots[active_primary]` `(55,16)-(124,98)`（左边界由 `x=57` 扩至 `x=55`，完整覆盖 Book of Virtues 等主动道具叠层，同时包含主图标与主槽充能条；与副槽框允许边缘重叠）和 `slots[active_secondary]` `(12,16)-(60,66)`（覆盖副图标与左侧绿色三格条，右边界收至主图标前避开主槽位）。`selected=false`，主槽、副槽与口袋主动充能字段均按当帧可见条输出：本图副槽可见条按可见刻度识别 `charge`（同条橙黄额外刻度计入 `overcharge`，无则 0）；`scratch/model_output_review/charge/06`、`09` 偏移 0 左边缘无独立可见条仅说明该帧出画/不可见时三项可为 `null`，不得据此将副槽一律强制 `null`，也不由内部数值补全。
- 其余常规 HUD 示例底图（待按默认偏移逐项重截）：此前运行游戏内场景（普通角色），包含主主动道具 The D6、副主动道具 The Book of Belial（Schoolbag）、卡牌 The Fool、饰品 Swallowed Penny、多种心型血量。
- `resources_bomb_icon.png` / `resources_key_icon.png`：基础资源视觉图标槽示例（默认 `HudOffset=1.0000`，来自基础资源实机调查帧）。金币无特殊外观形态直接忽略；`resources_bomb_icon.png`（Giga Bomb 最大图标范围，源帧状态 `giga=1`）红框为 `slots[resources_bomb_icon]` `(40,114)-(70,142)`，覆盖普通/金炸弹完整图标及 Giga Bomb 最大可见图标范围，右边界 `x=70` 排除右侧炸弹数量数字；`resources_key_icon.png`（Golden Key 状态，源帧状态 `goldkey=true`）红框为 `slots[resources_key_icon]` `(48,140)-(66,164)`，紧贴普通/金钥匙图标可见范围，右边界 `x=66` 排除右侧钥匙数量数字（数字自 `x=70` 起）。数量文字仍由程序直接读取，不属视觉识别目标；钥匙/炸弹金色状态及 Giga Bomb 图标状态仍须视觉识别。Tainted ??? 炸弹行由固定便便图标替代，不输出炸弹相关字段；其资源行右侧 6 格队列见 `poop_spell_slots`。
- `passive_items.png` / `poop_spell_slots.png`：角色专属识别变体示例（默认 `HudOffset=1.0000`；同一角色的全部槽位框绘制在同一张图上，槽位框按配置允许重叠）。
  - `passive_items.png`：Tainted Isaac（`player_character_id=21`）Birthright 12 槽状态（源帧 12 个被动道具全满）。红框为 `passive_items` 变体的 `passive_item_0..11` 共 12 个 32×32 物理格框，按 2 行×6 列排列；槽位原点 x=`116/140/164/188/212/236`，y=`90/114`，相邻框重叠 8 px；父区域 `(116,90)-(268,146)`。程序按同帧可见网格判别 2×4（取物理格 `0,1,2,3,6,7,8,9` 重排为显示 slot 0~7，可见范围 `(116,90)-(220,146)`）或 2×6（恒等映射显示 slot 0~11）；无法明确判别时 `passive_items=null`，不使用外部 Birthright 选择器。
  - `poop_spell_slots.png`：Tainted ???（`player_character_id=25`）6 格粪便效果队列（源帧状态 `poop=4/9`，队列 `stone,corny,stinky,bomb,stone,bomb`）。红框为 `poop_spell_slots` 变体的 `poop_spell_slot_0..5`：slot 0 为当前最左侧放大图标 48×48 框 `(108,82)-(156,130)`；slot 1~5 为 32×32 小图标框，起点 x=`140/164/188/212/236`、y=`90`；slot 0 与 slot 1 框允许重叠；父区域 `(108,82)-(268,130)`。
- `boss_health_bar_bottom.png` / `boss_health_bar_top.png`：默认 `HudOffset=1.0000` 下实际运行游戏生成 Monstro 后截取（分别对应 `BossHpOnBottom=1` 底部与 `BossHpOnBottom=0` 顶部）；红框为 `regions[boss_health_bar]` 紧贴所有血条样式（normal/mini/static/stone）及透明阴影并集在 854×480 样例上的裁剪框，底部 `(285,410)-(547,450)`、顶部 `(285,26)-(547,66)`（均为 262×40）。Great Gideon 石质血条 `%d/%d` 波次数字（如 `1/6`、`3/6`）也在同一框内，按协议 2.0 由画面字形识别 `wave_current`/`wave_total`（`fill=null`）。
- `pocket_front.png` / `pocket_middle.png` / `pocket_back.png`：来自同一默认 `HudOffset=1.0000` 实机场景的三个左 Ctrl 切换状态（Tainted Lazarus + Starter Deck + 口袋主动道具 Flip + The Magician/The Fool；三帧均前/中/后三个位置有物品，对应新协议固定 4 槽中的 slot 0/1/2，slot 3 为空）。三张图每次都把带充能条、可见范围最大的口袋主动道具 Flip 置于对应展示槽位：
  - `pocket_front.png` 中 Flip 在前位大图标（slot 0），中位 The Magician 牌背、后位 The Fool 牌背；红框为 `slots[pocket_slot_0]` `(758,406)-(826,474)`（左边界位于 Flip 名称文字黑边之后，排除文字部分；较长名称末尾可能少量落入左侧余量）。
  - `pocket_middle.png` 中 Flip 在紧邻前位的后位小图标（slot 1），前位 The Fool 牌面、后位 The Magician 牌背；红框为 `slots[pocket_slot_1]` `(781,390)-(826,432)`。
  - `pocket_back.png` 中 Flip 在末位小图标（slot 2），前位 The Magician 牌面、中位 The Fool 牌背；红框为 `slots[pocket_slot_2]` `(781,370)-(826,412)`。
  - 新增最上方后位 `pocket_slot_3` `(781,350)-(826,392)` 用于 Dice Bag 等触发的 4 格口袋（slot 0 大图 + slot 1~3 三个后位小图），四槽父区域 `(758,350)-(826,474)`；后位口袋主动道具可带小充能条，已包含在对应槽框内；三后位框彼此及与前位框允许重叠。本目录旧三槽示例未包含 slot 3 画面。
- `trinket_0.png` / `trinket_1.png`：来自同一默认 `HudOffset=1.0000` 实机场景的两种饰品组合状态（Mom's Purse 解锁第二饰品槽，两帧均两个饰品槽有物品，两图均包含两个饰品图标及其右下 30% 透明黑色阴影）。`trinket_0.png` 中 `trinket_0` 为 Bloody Penny（可见像素触及右、下极值且宽度 30 px 最大）、`trinket_1` 为 Chewed Pen（触及左极值且宽度 30 px 最大）；`trinket_1.png` 中 `trinket_1` 为 AAA Battery（触及上极值且高度 28 px 最大）、`trinket_0` 为 Bloody Penny。两图合起来覆盖左/上/右/下四侧可见像素极值；红框分别为 `slots[trinket_0]` `(86,388)-(160,464)` 和 `slots[trinket_1]` `(38,340)-(112,416)`，两框按槽位允许重叠。Modeling Clay（166）在当前槽位内改变模拟显示的收藏品外观（`display_collectible_id` 仅凭画面识别），槽位范围不变。

## 文件列表

| 文件 | 对应配置 | 框中内容 |
|---|---|---|
| `health.png` | `regions[health]` | 默认 `HudOffset=1.0000`；抹大拉 + 长子名分 3 排×6 列共 18 颗满红心，含嗝屁猫（Dead Cat）额外生命 `x9`（文本计数由程序直接从游戏读取，非视觉识别目标）；红框 `(112,24)-(328,132)` 为更新后的最大 4 行心槽/额外生命范围，本图示例为其中 3 行 |
| `active_primary_slot.png` | `slots[active_primary]` | 默认 `HudOffset=1.0000`；主主动道具槽裁剪范围 `(55,16)-(124,98)`（The D6 充能 3/6 及刻度充能条，左边界扩至 `x=55` 以覆盖 Book of Virtues 等叠层） |
| `active_secondary_slot.png` | `slots[active_secondary]` | 默认 `HudOffset=1.0000`；副主动道具槽裁剪范围 `(12,16)-(60,66)`（The Book of Belial 满充能白色描边、左侧绿色三格条，右边界收至主图标前；`selected=false`，充能字段按当帧可见条识别，不得强制 `null`） |
| `pocket_front.png` | `slots[pocket_slot_0]` | 默认 `HudOffset=1.0000`；右下口袋前位大图标槽 `(758,406)-(826,474)`，口袋主动道具 Flip 大图标及充能条（左边界 `x=758` 排除名称文字并完整覆盖主动道具极值）；同帧后位为 The Magician 牌背与 The Fool 牌背 |
| `pocket_middle.png` | `slots[pocket_slot_1]` | 默认 `HudOffset=1.0000`；右下口袋后位第一格 `(781,390)-(826,432)`，口袋主动道具 Flip 小图标及充能条（同帧前位 The Fool 牌面、后位 The Magician 牌背） |
| `pocket_back.png` | `slots[pocket_slot_2]` | 默认 `HudOffset=1.0000`；右下口袋后位第二格 `(781,370)-(826,412)`，口袋主动道具 Flip 小图标及充能条（同帧前位 The Magician 牌面、中位 The Fool 牌背） |
| `trinket_0.png` | `slots[trinket_0]` | 默认 `HudOffset=1.0000`；左下主饰品槽裁剪范围（Bloody Penny 触及右/下极值、宽度 30 px 最大 + 右下阴影；同帧 `trinket_1` 有 Chewed Pen 触及左极值，两个槽位均有物品） |
| `trinket_1.png` | `slots[trinket_1]` | 默认 `HudOffset=1.0000`；左下第二饰品槽裁剪范围（AAA Battery 触及上极值、高度 28 px 最大 + 右下阴影；同帧 `trinket_0` 有 Bloody Penny，两个槽位均有物品） |
| `resources_bomb_icon.png` | `slots[resources_bomb_icon]` | 默认 `HudOffset=1.0000`；炸弹图标槽 `(40,114)-(70,142)`，Giga Bomb 最大图标范围示例（覆盖普通/金炸弹与 Giga 图标，排除右侧炸弹数量数字；数量文字程序直读，金色/Giga 状态视觉识别） |
| `resources_key_icon.png` | `slots[resources_key_icon]` | 默认 `HudOffset=1.0000`；钥匙图标槽 `(48,140)-(66,164)`，Golden Key 示例（覆盖普通/金钥匙图标，排除右侧钥匙数量数字；数量文字程序直读，金色状态视觉识别） |
| `passive_items.png` | `variants[tainted_isaac].slots[passive_item_0..11]` | 默认 `HudOffset=1.0000`；Tainted Isaac 被动道具列表固定 2×6 物理格切分（12 个 32×32 槽位框同图展示，允许重叠；Birthright 12 槽状态；2×4 映射见配置网格规则） |
| `poop_spell_slots.png` | `variants[tainted_blue_baby].slots[poop_spell_slot_0..5]` | 默认 `HudOffset=1.0000`；Tainted ??? 6 格粪便效果队列（slot 0 放大 48×48 + slot 1~5 小图标 32×32，全部槽位框同图展示，允许重叠） |
| `boss_health_bar_bottom.png` | `regions[boss_health_bar]` 默认/底部变体 | 默认 `HudOffset=1.0000`；底部 Boss 血条与骷髅图标（Monstro），紧贴框 `(285,410)-(547,450)`；石质血条波次数字亦在同一框内 |
| `boss_health_bar_top.png` | `regions[boss_health_bar]` `boss_hp_on_bottom=false` 变体 | 默认 `HudOffset=1.0000`；顶部 Boss 血条与骷髅图标（Monstro），紧贴框 `(285,26)-(547,66)`；石质血条波次数字亦在同一框内 |
