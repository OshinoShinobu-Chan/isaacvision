# 第 7 类：场景物件与可交互对象

对应顶层 `scene_objects`（`object | null`）；完整字段/枚举与约束见 [schema](../../../schema/model_output.schema.json)，通用 `null`、`box`、坐标约定见 [顶层设计](../top_level.md)。以下子字段均为 `array | null`：`[]` 确认无，`null` 整体未知；每个可见实例单独一条、不合并、顺序无义；字段未知用 `null`，不猜默认值；对象被拾取/购买/摧毁/消失后移除。

只输出单帧可见信息；运动、风险、历史与地图由后端负责；除既有允许的程序回填外不扩大运行时直读；未知用 `null`。

跨类与可见性：门/入口/房间结构/功能装饰归第 6 类；已放置/飞行炸弹、投射物、爆炸、弹幕、水迹归第 8 类；地面可拾取炸弹归 7.3；纯装饰、粒子、临时特效不输出；机器/乞丐内部未取出的奖品不输出 7.5。商店价格数字不单独成物件，写入对应 7.5 `price`；硬币金额可程序直读回填，红心/魂心资源交易图标与数量必须视觉识别；不读取支付条件或交易历史，实际交易决策归后端；其他世界文字/数字不识别。

## 7.1 `obstacles[]` 障碍物与可破坏地形

| 字段 | 作用与独有约束 |
|---|---|
| `type` | 40 种视觉语义类型见 schema；按可见外观细分（含主题 `alt` 岩石），不输出楼层主题。 |
| `state` | 仅 `rock_spiked`/`spikes_retractable` 可使用 `extended`/`retracted`，其他类型固定 `null`。 |
| `box` | 可见范围。 |

- 可移动火堆归对应颜色 `fire_place*`，不输出可移动属性；`pit` 含水面坑外观；`rail` 按可见连续轨道段一条输出。
- 不输出纯装饰/空/引力逻辑网格、墙/门/活板门/楼梯；`tnt`/`tnt_movable` 属本类，已放置/引爆中的活动炸弹归第 8 类；摧毁/熄灭/清开后不再输出。

## 7.2 `mechanisms[]` 功能机关与触发地形

| 字段 | 作用与独有约束 |
|---|---|
| `type` | 7 种机关/触发地形（含传送点）见 schema。 |
| `state` | 板/按钮用 `released`/`pressed`；传送点用 `inactive`/`active`；不适用或未知 `null`。 |
| `box` | 可见范围。 |

- `Switched*` 等过渡帧无法判定当前状态时 `state=null`；传送点不输出符号编号或传送目标。
- 机关不放入 7.1 障碍物或 7.6 可交互实体。

## 7.3 `pickups[]` 掉落物与拾取物

| 字段 | 作用与独有约束 |
|---|---|
| `kind` | 15 类掉落物见 schema。 |
| `subtype` | 仅简单类别可用；受惊红心与红心同外观，统一输出 `red_heart`，不设 `scared_heart`。 |
| `card_id` | 仅 `card`/`rune`/`soul_stone`/`pocket_item` 为 `Card` ID `1~97`（不含 0/-1）。归类：`card`=`1~31`、`42~48`、`51~54`、`56~77`、`79~80`；`rune`=`32~41`、`55`；`pocket_item`=`49`、`50`、`78`；`soul_stone`=`81~97`。 |
| `pill` | 仅 `kind=pill`：`{color_id, giant}`；`color_id` 1~13 常规双色、14 金色（不含 0）；`giant` 为 Horse Pill 更大外观（`0x800`）；仅外观，不输出功能/效果映射（映射后端维护）。 |
| `trinket` | 仅 `kind=trinket`：`{trinket_id, golden}`；`trinket_id` 1~189（不含 0 及金饰品标志位 `0x8000`）。 |
| `box` | 可见范围。 |

- 巨魔炸弹拾取物（`troll_bomb`/`golden_troll_bomb`）归本类 `bomb` subtype，不归第 8 类活动炸弹；`5.40.6` 拾取物出现时可能为空动画 `frame=-1`、下一逻辑 tick 转 `4.18.0`，画面未见独立可辨的 `5.40.6` 时按实际渲染形态归类、避免重复标注，不断言其永不可见。
- 宝箱转 7.4；收藏品及带底座/价格标识的展示非收藏品转 7.5；床转 7.7；叠加拾取物按可见实例分别输出。

## 7.4 `chests[]` 宝箱与容器

| 字段 | 作用与独有约束 |
|---|---|
| `type` | 13 种宝箱见 schema；无法识别类型但确认是宝箱时为 `null`。 |
| `state` | `closed`=未打开，`opened`=已打开，未知 `null`。 |
| `box` | 可见范围。 |

- 已打开宝箱保留并输出 `opened`；`mimic_chest` 仅未触发/未变形态归本类，触发变成敌人（Mimic）归第 4 类。
- 幽灵箱即使被 Polty 附身/移动仍归本类，被摧毁后不再输出；`type=null` 时保留可识别的 `state`/`box`。

## 7.5 `pedestal_items[]` 底座/展示位商品与收藏品

当前可见、尚未拾取/购买的收藏品及展示位非收藏品（含价格标识）。

| 字段 | 作用与独有约束 |
|---|---|
| `item_id` | 收藏品 Collectible ID（`1~732`）；非收藏品、未显示收藏品或未知 `null`。 |
| `pickup` | 非收藏品身份 `{kind, subtype, card_id, pill, trinket}`，规则同 7.3 身份字段；与 `item_id` 至多一个非 `null`。 |
| `price` | 价格对象；无价格显示或无法判断 `null`；确认有价格但类别不明时为 `kind=null` 且各数值 `null`、`three_soul_icon` 按可见图标填写；若仅见三魂心簇图标而未认证或无法由认证规则唯一推导支付条件，保留对象、`kind` 与各数值全 `null`、`three_soul_icon=true`。 |
| `box` | 必须覆盖可见的底座或价格标识（至少覆盖二者之一，不能只框物品图标本身）；若底座与价签二者皆不可见但能判断是展示物，允许只框可见物品图标；未知 `null`。 |

- 收藏品输出 `item_id`、`pickup=null`；非收藏品输出 `pickup`、`item_id=null`；两者均 `null` 表示身份未知，仍可输出 `price`/`box`。
- `pickup` 可表达 7.3 全部 kind（含商店展示的基础掉落物）；卡牌/药丸/饰品规则同 7.3。
- 普通免费地面拾取物归 7.3；展示台材质、商店等展示上下文不单独设字段；机器内奖品未取出不输出。
- 底座/价签二者皆不可见但能判断为展示物时，允许只框可见图标；不得因此把普通地面拾取物误归本类。

### `price` 价格规则

| 字段 | 作用与独有约束 |
|---|---|
| `kind` | 8 类见下表；未知 `null`。 |
| `coins` | ≥0，仅 `kind=coins`；数字程序回填，不视觉识别，未提供 `null`。 |
| `hearts` | 1 或 2，仅 `hearts`/`hearts_and_soul_hearts` 非 `null`；视觉识别。 |
| `soul_hearts` | 1、2、3（混合价 1/2），仅 `soul_hearts`/`hearts_and_soul_hearts` 非 `null`；视觉识别。`3` 仅在经认证规则唯一推导为付费三魂心时输出；无法推导时不得默认回退 `soul_hearts=3`。 |
| `three_soul_icon` | 必填 `bool \| null`；`true`=可见价格图标为三魂心簇（免心免费与付费三魂心同图）；`false`=确认不是三魂心簇（其他可辨价格图标）；`null`=无法判断/图标不可辨。`kind=free_heart` 或 `kind=soul_hearts, soul_hearts=3` 时必须为 `true`；其他已知 `kind` 不得为 `true`。 |

| `kind` | 数值/含义与特殊规则 |
|---|---|
| `coins` | `coins=N`；硬币图标+数字。 |
| `hearts` | `hearts=1/2`；1/2 颗红心。 |
| `soul_hearts` | `soul_hearts=1/2/3`；3 为经认证规则唯一推导的付费三魂心价格；未认证或无法唯一推导时保留 `price` 对象、`kind` 及数值全 `null`、`three_soul_icon=true`。 |
| `hearts_and_soul_hearts` | `hearts=1, soul_hearts=1/2`；1 红+1/2 魂。 |
| `spikes` | 全数值 `null`；尖刺/付费刺价格。 |
| `soul` | 全数值 `null`；白色灵魂/幽灵图标，饰品 173 `Your Soul` 等触发的一次免费交易，拿取时消耗该饰品；不同于游魂常规心价图标。 |
| `free` | 全数值 `null`；红色 `0¢` 普通免费图标（如 Store Credit 等）。 |
| `free_heart` | 全数值 `null`；游魂/免心角色心价免费的三魂心簇图标（同 `-3`，不扣生命；拿取一件后其余心价商品消失）；仅当已确认同帧视觉事实与既有主身份经认证规则能唯一推导为免心交易时才由程序填入；与付费三魂心同图，未认证或无法唯一推导时保留 `price` 对象、`kind` 及数值全 `null`、`three_soul_icon=true`；勿输出为 `soul_hearts=3`/`free`/`soul`。 |

- 判定：免心免费与付费三魂心同图，均显示三魂心簇（`three_soul_icon=true`）。仅当已确认的同帧视觉事实与既有主身份（`player_character_id`）在经过认证的规则下能唯一推导出 `free_heart` 或付费 `soul_hearts=3` 时，才由程序填入对应 `kind` 与数值；不得直接从角色身份或三魂心图标推断，不读取任何支付条件或局内状态；未认证或无法唯一推导时一律保留 `price` 对象并仅设 `three_soul_icon=true`，`kind` 及 `coins`/`hearts`/`soul_hearts` 全为 `null`，实际交易决策与历史归后端。
- 价格数字/图标仅写入对应条目 `price`，不独立成物件或世界文字。

## 7.6 `interactables[]` 可交互机器/乞丐/小游戏实体

| 字段 | 作用与独有约束 |
|---|---|
| `variant_id` | `EntityType=6` 全部 18 个可见 Variant（`1~18`）见 schema；未知 `null`。 |
| `state` | `idle`/`active`/`inactive`/`transition`/`null`：视觉静置/可见运行/明显停用/切换过渡；仅按单帧可见外观，不暗示可用、可购买或交互结果。 |
| `box` | 可见范围。 |

- 目标版本无《忏悔+》Revive Machine（variant 19）；不输出卡机/损坏/次数/支付进度等内部状态，被破坏/消耗后移除。
- `state` 仅描述可见外观，不代表可用或可购买；明显停用按 `inactive`，切换/动画过渡按 `transition`，无法判断 `null`。
- 抓娃娃机内部奖品未取出不输出 7.5，取出后作为独立展示物输出；`variant_id=12` 妈妈可交互梳妆台（`EntityType=6`）≠ 7.7 `moms_dresser`（家具，`EntityType=960 variant 1`）。

## 7.7 `props[]` 其他场景物件与家具

| 字段 | 作用与独有约束 |
|---|---|
| `type` | 8 种家具/摆件/矿车见 schema。 |
| `box` | 可见范围。 |

- `EntityType=960 variant 0` `Generic Prop` 为通用占位/不可见基类，不输出；床只输出类型/范围，不输出睡眠恢复状态；矿车不输出轨迹/速度。
- 上述物件不重复进 7.1/7.3/7.6；其他纯背景装饰/挂画/污渍不输出。
