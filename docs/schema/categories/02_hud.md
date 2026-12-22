# 第 2 类：固定 HUD 与叠加信息

顶层 `hud`（`object | null`）；类型、枚举与条件约束见 [model_output.schema.json](../../../schema/model_output.schema.json)（协议 2.0，严格 Draft-07）。本类按单帧画面定义可见事实；未注明时未知/不适用 `null`，`[]` 确认无，整体失败 `hud=null`。必填字段缺失、额外字段或违反类型/条件约束的样本由数据集校验 100% 自动拒收，不用缺省值或推断值补全。

## 前提与边界

- 仅单人；默认 HUD 开启、不显示时间/记分；不识别最近道具、拾取提示、通知、指示器与模式状态；Boss 血条位置由外部 `boss_hp_on_bottom` 提供，默认底部。
- 角色由外部 `ExternalValues.player_character_id`（`PlayerType` 0~40）提供，不由视觉识别；未知不猜，专属结构据此选择。
- 运行时直读白名单：仅画面上直接显示文字的信息允许从游戏读取/回填，即 `resources.coins/bombs/keys`、`resources.character_specific` 的 `soul_charges`/`blood_charges`/`poop_mana`、`health.extra_lives`；不新增游戏读取。
- 药丸仅输出外观 `{color_id, giant}`，不输出功能/效果/识别状态；映射由后端维护。
- 须视觉识别（不新增游戏直读）：`golden_key`/`golden_bomb`/`giga_bomb` 图标；Tainted ??? 6 格队列图标/高亮/括号；Tainted Isaac 槽位图标/灰点/括号；`pocket` 各类别与身份及药丸外观；`extra_hud` 各条目的 `kind`（图标与可见组合）/`count`/`active`/`icon_index`；`held_items.trinkets` 的 `trinket_id`/`golden`/`display_collectible_id`（含 Modeling Clay 可见收藏品，饰品身份与显示收藏品均仅凭画面识别）；石质 Boss 血条波次数字字形；商店红心/魂心交易（第 7 类）。
- 本类含 HUD 图标与 Boss 血条；Boss 本体属第 4 类；暂停界面属性/物品页属非游戏内。

## 2.1 `hud.health` 血量与生存状态

- `visible`：`false` 为被诅咒等隐藏，其余字段（`hearts`/`eternal_heart`/`gold_heart`/`extra_lives`/`secondary`）全部 `null`。
- `hearts`/`eternal_heart`/`gold_heart` 表示主血条（单条或双条中高亮/当前操控身体的上方主条）；`hearts` 按显示顺序的 `{type, fill}`（左→右、上→下），合法 `type×fill` 按引擎 HUD 分支约束，非 schema 自动校验。
- `secondary`：单血条固定 `null`；双血条（如 The Forgotten/The Soul 按操控身体切换的两组）为 `{hearts, eternal_heart, gold_heart}`，表示暗显的第二组有序心槽，暗显不是空槽。双条时主/副各最多 **6** 槽；单条主 `hearts` 最多 **24** 槽（受控构造可见 22~24 金币心，内部半心值或 `GetHeartLimit` 不能直接当图标数）。
- `gold_heart`/`eternal_heart`：主条金心描边/永恒之心叠层（副条同理在 `secondary` 内）；未知 `null`。
- `extra_lives`：右侧额外生命计数（仅数字），程序直读/回填；`0` 确认未显示，`?` 等后缀不建模。

## 2.2 `hud.active_items` 主动道具栏与充能

`array | null`，仅左上角已占用可见主/副槽，至多 **2** 项且同一 `slot` 不重复；空槽不输出，已显示但无法识别 `item_id` 保留条目置 `null`；口袋主动道具见 `pocket`。

- `slot`（`primary`/`secondary` 书包）、`selected`、`item_id`（收藏品 ID `1~732 | null`，未知 `null`）。
- `selected`：由已知主/副槽分别推导，`primary→true`，`secondary→false`；无证据或 `slot` 未知时 `null`。
- `charge_mode`：由程序按 `item_id` 静态查表回填，不能凭外观区分 `timed`/`special`；`normal→rooms`、`timed→timed`、`special→special`、无条或最大充能 0→`none`；`item_id` 未知为 `null`。
- `charge`/`full`：主槽、副槽与口袋主动道具的当帧可见充能条二选一：有分隔刻度只报 `charge`（已填充刻度数），无刻度连续条只报 `full`（是否充满/可用），两者互斥；`timed` 通常为无刻度连续条（最大充能>12）报 `full`，`special` 按实际刻度。无充能条、条出画或不可判时两者均 `null`，不由内部充能值补全。
- 副槽（`slot=secondary`）`selected=false`，与主槽/口袋主动同样按当帧可见充能条输出：`active_secondary_slot.png` 默认偏移可见左侧绿色三格条，不能因 `scratch/model_output_review/charge/06`、`09` 偏移 0 左边缘无独立可见条而将副槽强制 `null`；仅当帧确实无条、出画或不可判时三项均 `null`。
- `overcharge`：**同一根充能条**中的橙黄色额外刻度已填充数（不是独立第二根条），不是“额外生命”或新条；仅在有刻度的可见充能条（`charge` 非 `null`）时可非 `null`，`0` 确认无橙黄刻度；无条/无刻度/条出画不可判/不适用时为 `null`（The Battery/Mega Battery 场景；The Battery 不影响 `timed`，未测充能方式不外推）。
- `extra_hud`：道具专属 HUD 图标/状态列表；`[]` 确认无、整体无法判断 `null`。每条必填 `kind`、`count`、`active`、`icon_index`：
  - `kind` 由视觉图标与可见组合（道具、角色、画面状态）判断，不由 `item_id` 单独决定；`kind=null` 时其余三项均 `null`。
  - `count`/`active`/`icon_index` 三者至多一个非 `null`，并按下列 kind 约束；不适用或无法判断为 `null`。
  - `icon_index` 仅用于 `d_infinity`（`0..9 | null`）与 `hold`（`1..11 | null`）：为可辨图案的 HUD 资源帧索引，是画面可见图案索引而非内部状态或游戏直读值；其他 kind 强制 `null`。`d_infinity` 对应 Costume_489_DInfinity 的非空图案帧 `0~9`（本地 `FUN_00769480` 高 16 位 `+1` 取模 10）；`hold` 对应 Hold(715) 在非 0 VarData 时绘制 `ui_poops.anm2` 的 `IdleSmall` 非空图案帧 `1~11`（本地 `FUN_008fc950` 0x2cb）。
  - 无可见充能条、条出画或不可判时不得猜测充能值。

`extra_hud[].kind` 20 项及逐 kind 约束（`count`/`active`/`icon_index` 不适用时均为 `null`）：

| `kind` | 说明 | `count` | `active` | `icon_index` |
|---|---|---|---|---|
| `smelter` | 479 | `null` | `bool \| null`（高亮/特殊外观） | `null` |
| `glowing_hour_glass` | 422 状态帧 | `null` | `bool \| null`（高亮/特殊外观） | `null` |
| `glass_cannon` | 352 | `null` | `bool \| null`（高亮/特殊外观） | `null` |
| `broken_glass_cannon` | 474 | `null` | `bool \| null`（高亮/特殊外观） | `null` |
| `book_of_virtues` | 584 | `null` | `null` | `null` |
| `book_of_belial` | 34/59 | `null` | `null` | `null` |
| `book_of_virtues_with_belial` | 美德+彼列组合图标 | `null` | `null` | `null` |
| `mama_mega` | 483 含金炸弹变体 | `null` | `bool \| null`（特殊外观/激活） | `null` |
| `breath_of_life` | 326 | `null` | `bool \| null`（高亮/特殊外观） | `null` |
| `jar_of_wisps` | 685 计数 | `0..12 \| null` | `null` | `null` |
| `urn_of_souls` | 640 计数 | `0..20 \| null` | `null` | `null` |
| `urn_of_souls_belial` | Belial/Birthright 红变体+灵魂数 | `0..20 \| null` | `null` | `null` |
| `flip` | 711 双帧 | `null` | `bool \| null`（两帧状态） | `null` |
| `everything_jar` | 720 计数 | `0..12 \| null` | `null` | `null` |
| `bag_of_crafting` | 710 计数 | `0..8 \| null` | `null` | `null` |
| `the_jar` | 290 红心数帧 | `0..4 \| null` | `null` | `null` |
| `jar_of_flies` | 434 计数 | `0..20 \| null` | `null` | `null` |
| `d_infinity` | 489 当前骰子图案（Costume_489_DInfinity 非空帧 0~9） | `null` | `null` | `0..9 \| null`（HUD 资源帧索引） |
| `moving_box` | 523 双帧 | `null` | `bool \| null`（两帧状态） | `null` |
| `hold` | 715 存储物图案（ui_poops.anm2 IdleSmall 非空帧 1~11） | `null` | `null` | `1..11 \| null`（HUD 资源帧索引） |

## 2.3 `hud.pocket` 右下角口袋区域

`object | null`，唯一结构 `{slots}`；`slots` 为 `array | null`，非 `null` 时是固定 **4** 项有序元组，每项为 `pocketSlot` 加结构常量 `slot`（强制按 `0,1,2,3` 顺序）：`0` 为最前方（当前选中/可读牌面），`1~3` 为后位（缩小图标或牌背）。四槽均可放任意口袋物品类别；空槽保留条目，`present=false`，其余语义字段全 `null`（`slot` 保留）。

- `present`：`true` 有物品、`false` 空、`null` 未知；非 `true` 时 `kind` 及种类字段全 `null`，`kind=null` 时种类字段全 `null`。`kind`：`active_item`/`card`/`pill`/`rune`/`soul_stone`/`pocket_item`。
- `item_id` 仅 `active_item`（收藏品 ID `1~732 | null`，未知 `null`）；`card_id` 仅 `card`/`rune`/`soul_stone`/`pocket_item`（`Card` ID `1~97`），四类 ID 子集与 [07_scene_objects.md](07_scene_objects.md) 7.3 一致：`card`=`1~31`、`42~48`、`51~54`、`56~77`、`79~80`；`rune`=`32~41`、`55`；`pocket_item`=`49`、`50`、`78`；`soul_stone`=`81~97`；`card_back`/`rune_back` 仅对应种类且位于后位（`slot=1~3`）；其余字段 `null`。
- `pill` 仅 `pill` 为 `{color_id, giant}` 外观：`color_id` 为 `1~14`（`1~13` 常规双色、`14` 金色）或 `null`；`giant` 为 Horse Pill 更大外观的布尔值/未知 `null`；四位置均仅输出外观。
- 充能字段与 `extra_hud` 仅 `active_item`；四个位置均可显示口袋主动道具图标，是否存在可见充能条按同帧画面判断（不保证总有条）；有可见条时沿用 2.2 的 `charge`/`full` 互斥、`overcharge` 同条橙黄额外刻度规则，无条时 `charge`/`full`/`overcharge` 均为 `null`；`charge_mode` 静态查表、`extra_hud` 按 2.2 视觉+组合识别，非 `active_item` 全 `null`。

### 2.3.1 非最前方（后位 `slot=1~3`）贴图可区分性

- 有可见差异须区分具体值；共用相同贴图且无其它差异的多 ID，后位（`slot=1~3`）精确 ID 固定 `null`，仅输出共享类别。`card`/`rune` 的前位（`slot=0`）为完整牌面/大图标与名称，识别具体 `card_id`；后位的 `card_id=null`，只输出下表类别。
- **卡牌 `card_back`**：唯一牌背须识别（`credit_card` 的 43 仅作内部静态核对，实际 `card_id` 仍为 `null`）。

| `card_back` | `card_id`/贴图 | `card_back` | `card_id`/贴图 |
|---|---|---|---|
| `tarot` | 1~22 棕色背 | `reversed_tarot` | 56~77 暗红背 |
| `playing_card` | 23~31、79、44/46/48 棋盘背，特殊牌不可区分 | `magic_card` | 42、52~54 共用背 |
| 唯一牌背 | `credit_card` 43、`card_against_humanity` 45、`holy_card` 51、`get_out_of_jail_free` 47、`wild_card` 80 | | |

- **符文 `rune_back`**：`rune1` 32~35、`rune2` 36~40 共用小水晶；`black_rune` 41 独立黑色水晶、`rune_shard` 55 独立碎片；后两唯一贴图须识别。
- **魂石**：前位大图标与名称，识别具体 `card_id` 81~97；17 种各独立 16×16 图标，后位无兜底、同样输出具体 ID。
- **特殊口袋物品**：49/50/78 四位置独立贴图，均输出具体 `card_id`。
- **药丸**：四位置均识别 `{color_id, giant}` 外观，仅输出外观。
- **口袋主动道具**：四位置均可显示口袋主动道具图标、输出对应 `item_id`（`1~732 | null`，未知 `null`）；是否存在可见充能条按画面判断，不保证总有条；有可见条时充能按 2.2，无条时 `charge`/`full`/`overcharge` 均为 `null`；`charge_mode`/`extra_hud` 按 2.2（程序静态查表回填 `charge_mode`，视觉+组合识别 `extra_hud`）。

## 2.4 `hud.held_items` 持有饰品槽

`object | null`，仅左下角饰品槽；口袋物品在 `hud.pocket`。`trinkets[]` 至多 **2** 项，每项必填：

- `slot`（显示槽位索引，仅 `0`/`1`/`null`；已知 `slot` 不得在 `trinkets[]` 内重复）、`trinket_id`（基础 `TrinketType` ID `1~189 | null`，不含金标志位 `0x8000`，未知 `null`）、`golden`（金饰品外观）。
- `display_collectible_id`（`1~732 | null`）：仅用于 Modeling Clay（饰品 166）当前模拟显示的可见收藏品外观；真实 `trinket_id` 为 166。饰品身份（含 `trinket_id`/`golden`）与 `display_collectible_id` 均仅凭画面识别，**不新增游戏直读**；非 Modeling Clay、不适用或未知为 `null`；若已知 `trinket_id` 非 166 则必须为 `null`。

## 2.5 `hud.resources` 资源与角色专属计数

`object | null`；基础数量与角色计数按运行时直读白名单程序直读/回填（不新增读取），`golden_key`/`golden_bomb`/`giga_bomb` 图标视觉识别。

- `coins`/`bombs`/`keys`：数量文本；Tainted ??? 炸弹行被便便计数替代，`bombs`、`golden_bomb`、`giga_bomb` **强制 `null`**（不得用内部炸弹数填充）。
- `golden_key`/`golden_bomb`：钥匙/炸弹图标金色；`giga_bomb=true` 时覆盖金色图标、`golden_bomb=null`。`giga_bomb`：Giga Bomb 放大图标（≥1 个显示，无独立数量行，`bombs` 为炸弹总数、不输出数量）；`golden_bomb=true` 时 `giga_bomb=false`；未知或行被替代 `null`。
- `character_specific` 按外部 `player_character_id` 选择，与 `passive_items` 互斥：`18`→`kind=soul_charges`+`soul_charges`；`36`→`kind=blood_charges`+`blood_charges`；`25`→`kind=poop`+`poop_mana`/`poop_spell_slots`，且 `bombs`/`golden_bomb`/`giga_bomb=null`；三者 `passive_items=null`。
- `21`→本字段 `null`、输出 `passive_items`（2.6）；其他/未知/未提供→两字段均 `null`。

### 2.5.1 `soul_charges`（Bethany）

钥匙行下方独立灵魂充能数，直接显示文字，程序直读/回填。

### 2.5.2 `blood_charges`（Tainted Bethany）

钥匙行下方独立血液充能数，直接显示文字，程序直读/回填。

### 2.5.3 `poop`（Tainted ???）

- `poop_mana`：替代炸弹行的便便计数数字，直接显示文字，程序直读/回填；不输出未显示上限。
- `poop_spell_slots`：资源行右侧固定 6 格；`slot` 为结构常量，按显示位置固定 `0..5`（左→右），不由游戏读取（不新增直读）；整体无法判断为 `null`，否则按显示位置输出 6 项。每项 `slot`、`spell`（枚举见 schema）、`active`（视觉：前 `poop_mana` 个高亮、其余暗显）、`selected`（视觉：按显示槽位顺序定位的白色四角括号，当前待使用/选中；不由内部队列或拥有顺序推导）。
- 炸弹行不显示，`bombs`/`golden_bomb`/`giga_bomb=null`。

## 2.6 `hud.passive_items` Tainted Isaac 被动道具槽位列表

`object | null`，仅 Tainted Isaac（`player_character_id=21`）；左上角资源行右侧固定 2 行网格。

- 可见网格为 **8 槽**（2×4）或 **12 槽**（2×6，Birthright 619 场景）；8/12 是否显示按同帧可见图标/灰点布局判别，不新增游戏直读；无法确认 8/12 布局时整体 `passive_items=null`。占用槽显示图标，空槽灰点；仅含被动道具。
- `slot` 为结构常量，按显示位置固定 `0..7`（8 槽）或 `0..11`（12 槽），按左→右、上→下编号，不由游戏读取；按 `Ctrl` 可循环顺移已占用图标，不能用拥有清单代替显示顺序。
- 选中槽白括号按显示槽位顺序定位（空槽可选）；`selected` 仅表示白框所在显示槽位，不等同拥有顺序或内部槽位；图标/灰点/括号未知均 `null`。
- `slots`：8 项（0~7）或 12 项（0~11）全部可见槽含空槽；每项 `slot`（结构常量）、`present`（`false` 灰点）、`collectible_id`（`1~732 | null`，仅 `present=true` 可非 `null`，未知图标为 `null`）、`selected`（空槽可 `true`）。

## 2.7 `hud.boss_health_bar` Boss 血条

- `visible`：`false` 时其余全部字段（`style`/`position`/`fill`/`wave_current`/`wave_total`）为 `null`；仅当前血条连续填充值，不输出 `phase`/阶段；多阶段/形态切换/重置仅体现 `fill` 变化/重置；无可见血条 Boss（Mother/Mega Satan/The Beast 等）`visible=false`。
- `style`：`normal` 普通；`mini` 小 Boss/mini-boss（小号骷髅）；`static` Dogma 静态/蓝色；`stone` Great Gideon 石质；后两为仅有专属样式。
- `position`：`top`/`bottom` 实际位置，随外部 `boss_hp_on_bottom`，默认底部。
- `fill`：普通/小/静态样式的当前填充比例 `0~1`；`style=stone` 时**强制 `null`**。
- `wave_current`/`wave_total`：仅 `style=stone` 使用，正整数或 `null`；由**同帧画面**中石条数字字形确定性读取（不新增/不额外读取游戏），其它样式（含 `style=null`）均强制 `null`；两者非 `null` 时须满足 `wave_current <= wave_total`（语义校验，不额外读取游戏）；波次进度与清敌/换波可有时差，不外推精确时序。
