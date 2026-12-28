# HUD 动态裁剪与逻辑锚点

[`configs/hud/layout.json`](../../../configs/hud/layout.json) 用游戏逻辑点描述区域、槽位和变体。[`hud_layout.py`](../../../isaacvision/dataset/hud_layout.py) 从**缩放前的游戏画面宽高**求出视口与原生裁剪框，[`views.py`](../../../isaacvision/dataset/views.py) 再将框映射到共享模型帧。字段语义见[协议 2.0 第 2 类](../../schema/categories/02_hud.md)，画面标注见[实机示例](../../../examples/hud_regions/README.md)。

## 调用与坐标

```python
from isaacvision.dataset.views import hud_crop_index, native_hud_box

size = (1920, 1080)
box = native_hud_box(*size, "pocket", "pocket_slot_0")  # (1728, 932, 1864, 1068)
crop = hud_crop_index("frame-1", "pocket", "pocket_slot_0", native_size=size)
# crop["roi_px"] == [768, 414, 830, 475]，在整帧 iv480 转换后切片。
```

- 两套坐标均为左上原点、右下开区间。`native_size_px`、`native_roi_px` 记录原生尺寸和框；`source_px`、`roi_px`、`crop_spec`、正逆变换使用整帧 `iv480-area-v1` 的 854×480 坐标。原包的 BGRA8 行顺序自下而上，`iv480` 已翻转为自上而下的 RGB8。
- `native_size` 省略时仅适用于原生 854×480。原生尺寸、锚点与角色选择器只用于定位和校验，不进入模型输入。
- 适用范围：Repentance v1.7.9b 单人、完整游戏客户区与帧缓冲等大、默认缩放（`MaxScale=99`、`MaxRenderScale=2`）、`HudOffset=1.0000`、常规 HUD 锚点。宽度不足 400、高度不足 240 或超出原帧资源上限时拒绝生成 HUD 框。仅凭画面尺寸无法确定额外黑边、非默认设置、HUD 临时整体平移或角色 `0x13` 的特殊布局（资源行、口袋等）。此类画面需独立证据。采集的 16:9 容差和训练逐尺寸认证仍单独执行。

## 配置与版本

- `layout_version=hud-logical-v1`、`units=logical_points`。区域 `anchor` 选取逻辑画布上的原点，`offsets=[x_min,y_min,x_max,y_max]` 是相对此原点的四条边，向右、向下为正，允许整数和半整数。槽位沿用区域锚点，**不再加父框左上角**。`player_character_id` 变体继承父框；`visible_offsets` 指定同帧确认的网格范围。顶部 Boss 条有独立锚点和偏移。
- 例如 `pocket_slot_0` 的锚点是 `bottom_right`，偏移 `[-48,-37,-14,-3]`。在 480×270 的逻辑画布上，逻辑框为 `(432,233)-(466,267)`，4 倍视口下得到上例的原生框。
- 裁剪索引中的 `subject` 保留 `480p-v1/区域[/物理槽位]`，前缀只用于稳定标识。裁剪版本仍为 `hud-anchors-v1`。本次配置迁移保持该版本的索引内容一致；更早缺少原生尺寸和原生框的索引须从封存原帧重新生成。
- 配方锁定布局文件的 SHA-256，审计和发布还核对实现代码。布局加载后应保持文件不变；改动布局后重启进程并[重编配方](../datasets/operations.md#2-取得配方)。旧任务保留原配方与工具版本。

## 渲染与换算

1. **游戏视口**。设原生画面为 `W × H`。`FUN_008af6d0` 的倍率计算可写为：先取 `s = min(W // 400, H // 240)`，若 `s ≥ 5` 且 `min(W / 400, H / 240)` 恰好为整数，再将 `s` 减一。这与该版本在取整前对倍率加减 `0.00001` 等价。逻辑画布 `Lw = W // s`、`Lh = H // s`；`MaxRenderScale=2` 只限制中间渲染倍率。`0x00961cb0` 的视口原点在左下，右边剩余 `W − sLw`，顶部剩余 `t = H − sLh`。
2. **区域锚点**。按 `FUN_00904610` 的定位方式，在每个逻辑画布上取下表的锚点。给每条边加上相应轴的锚点坐标，保留半个逻辑点，尤其是奇数逻辑宽度下的 Boss 条中心。

   | 区域 | `anchor` | 逻辑坐标 |
   |---|---|---|
   | 血量、主副主动道具、资源、被动网格、粪便队列 | `top_left` | `(0, 0)` |
   | `held_trinkets` | `bottom_left` | `(0, Lh)` |
   | `pocket` | `bottom_right` | `(Lw, Lh)` |
   | `boss_health_bar`，显式传 `boss_hp_on_bottom=false` | `top_center` | `(Lw/2, 0)` |
   | `boss_health_bar`，显式传 `boss_hp_on_bottom=true` | `bottom_center` | `(Lw/2, Lh)` |

3. **像素边界**。逻辑点 `(x,y)` 对应原生像素边界 `(s·x, t+s·y)`。左上向下取整，右下向上取整。原生框再分别乘 `854/W` 和 `480/H`，同样向外取整，覆盖与原生框有交集的模型像素。所有模型共用一次完整帧变换。

例如 1280×720 的视口为 1278×720，1281×720 则为 1281×720；前位口袋左边界分别为 1134 和 1137。1919×1079 的视口为 1916×1076，顶部和右边各余 3 像素。下表展示前位口袋 `pocket_slot_0` 的变化，包含仅差一行就会切换倍率的两种尺寸：

| 原生尺寸 | 最终倍率 | 逻辑画布 | 原生框 | 模型框 |
|---|---:|---|---|---|
| 854×480 | 2 | 427×240 | `(758,406)-(826,474)` | `(758,406)-(826,474)` |
| 1920×1080 | 4 | 480×270 | `(1728,932)-(1864,1068)` | `(768,414)-(830,475)` |
| 2135×1200 | 4 | 533×300 | `(1940,1052)-(2076,1188)` | `(776,420)-(831,476)` |
| 2135×1201 | 5 | 427×240 | `(1895,1016)-(2065,1186)` | `(758,406)-(826,475)` |
| 3840×2160 | 8 | 480×270 | `(3456,1864)-(3728,2136)` | `(768,414)-(830,475)` |

## 迁移与实机核验

**配置迁移对照。** 在 2,048 种合法原生尺寸上，用迁移前后的实现分别生成所有区域、变体和可见槽位的裁剪索引。每个尺寸 46 种组合，共 94,208 份索引逐字段一致，包括原生框、模型框、选择器、显示编号和正逆变换。另有 5,354 组不适用的选择器被两版同时拒绝。这是几何回归，实机验证范围如下。

在 Linux/Wine 的独立 Repentance v1.7.9b.J835 副本上，用相同种子 `1234567`、场景和时刻（`tick=30`）分别显示、隐藏 HUD。对照游戏报告的逻辑画布和视口，再检查原生框及整帧转换后的模型框。覆盖 400×240 至 3840×2160 的 21 种尺寸，包括 1024×768、3440×1440、奇数宽高和倍率切换点；另在 1281×720、1366×768、1920×1080 复测顶部 Boss 条。

- 24 组各含常规 HUD、角色 21 的两种网格、角色 25 的队列，共 96 对画面。984 次区域或槽位检查均在两套坐标内观察到显隐差异。分开测量的饰品、口袋图标与 Boss 条共 72 处可见边界也都落在对应区域内。
- 854×480 与 1708×960、1920×1080 与 3840×2160 两对尺寸中，各自的四种场景显示 HUD 时，转换后的完整模型帧逐像素一致。
- 上述检查只验证这些场景的定位和裁剪。实机对照没有逐一覆盖所有图标、叠层和后位口袋内容。配置中的全部区域与物理槽位另有[几何及发布回归测试](../../../tests/test_dataset_hud_resolution.py)。

## 受控样例与识别边界

- **以下所有像素坐标仅描述 854×480 的受控样例**。左上原点，逻辑画面 427×240，倍率 2，使用默认 `HudOffset=1.0000`。其他尺寸按上面的逻辑锚点换算。
- 标定来源：`scratch/model_output_review/` 的 854×480 实机复核帧用于校准 `pocket` 固定 4 槽、`health` 4 行心槽与 `active_primary` 叠层范围；其余区域沿用默认偏移实机示例并交叉核对。复核帧临时环境为 `HudOffset=0.0000`，已按 `FUN_00904610` 的 `(1.0 - HudOffset)` 偏移换算回本配置固定的默认偏移（左上 HUD x+40/y+24、右下口袋 x-32/y-12、左下饰品 x+44/y-32、底部 Boss 血条 y-24），并与默认偏移旧示例逐项对照。

### 区域与槽位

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

### Tainted Isaac 被动道具网格映射

- 配置中的 `physical_grid.cell_size` 为 16×16 逻辑点，`step` 为 12×12 逻辑点。物理格相对左上锚点的起点为 `(58,45)`。`grid_2x4` 的 `visible_offsets` 为 `[58,45,110,73]`，`grid_2x6` 为 `[58,45,134,73]`。
- 实图依据：默认 `HudOffset=1.0000` 的 Birthright 12 槽示例 `examples/hud_regions/passive_items.png` 为 2×6 网格，物理格原点 `(116,90)`、格 32×32、列/行步距 24，父区域 `(116,90)-(268,146)`；`scratch/model_output_review/hud/10~12` 的 2×4 状态换算回默认偏移后同样位于左上原点与 24 px 步距，实际可见列为 `x=116/140/164/188`，灰点落在第二行后两列，可见范围 `(116,90)-(220,146)`，右侧 `x=220..268` 无格子。
- 映射规则：配置中的 12 个 `slots` 是物理格（`slot_value` 0~11 为 2×6 物理索引），不是最终输出 `slot`；`grid_rule.layouts` 给出两套 `display_physical_indices` 与反向 `physical_to_display`。2×4 时显示 slot `0..7` 对应物理索引 `[0,1,2,3,6,7,8,9]`（上行物理 0~3、下行物理 6~9，按 4 列行优先重排）；2×6 时显示 slot `0..11` 对应物理索引 `0..11`。
- 判别与歧义：程序先检查父区域同帧可见网格是 2×4 还是 2×6（图标、灰点与完整可见布局均计入），再选择映射；不引入外部 Birthright 选择器，也不按外部道具直读。网格被遮挡、裁切或无法明确判别时按 `grid_rule.ambiguity` 输出 `passive_items=null`。

## 边界约定

- 画面直接显示的文字与数字由程序直读，不属视觉识别目标；协议 2.0 明确石质 Boss 血条波次数字由同帧画面字形读取，Modeling Clay 显示收藏品与 `extra_hud` 条目也按画面识别。
- 小地图/完整楼层地图由后端维护，不设视觉识别区域或输出字段。
- 识别框可能含少量相邻 HUD、背景及重叠槽位像素。模板、图元与消融证据仅在对应认证域内有效；Linux 受控采集继续使用原生 854×480。
