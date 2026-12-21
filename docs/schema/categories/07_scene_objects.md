# 第 7 类：场景物件与可交互对象

对应顶层字段：`scene_objects`（`object | null`）。

## 范围与边界

- 仅针对《以撒的结合：忏悔》（Repentance）v1.7.9b 单人游戏；不包含《忏悔+》及其他版本。
- 7.1 **障碍物与可破坏地形**：岩石类、方块类、大便类、火堆类、固定/可移动 TNT、地刺、蛛网、坑、铁轨、碎土块、天使/恶魔雕像等。
- 7.2 **功能机关与触发地形**：压力板、奖励板、计时板、铁轨按钮、消灭按钮、输出按钮、传送点。
- 7.3 **掉落物与拾取物**：心类、硬币、钥匙、炸弹、电池、福袋、卡牌/符文/魂石/口袋物品、药丸、饰品、便便拾取物、损坏的铲子、挑战奖杯。
- 7.4 **宝箱与容器**：普通宝箱、金/锁箱、红箱子、炸弹/石头箱子、永恒箱子、尖刺箱子、拟态箱子、旧箱子、木箱子、巨型箱子、大箱子、幽灵箱子、妈妈的箱子。
- 7.5 **底座/展示位商品与收藏品展示物**：场景中可见、尚未拾取且尚未被购买/拾取的收藏品及商店/展示位商品（含基础掉落物、药丸、卡牌、饰品、电池、福袋等）及其价格标识。
- 7.6 **可交互机器/乞丐/小游戏实体**：引擎 `EntityType=6`（`ENTITY_SLOT`）全部 18 个可见变体。
- 7.7 **其他场景物件与家具**：Generic Prop 家具变体、床、矿车。
- 每个可见实例单独输出、不合并；数组顺序不承载语义；`[]` 表示确认无该类实例，`null` 表示该类整体识别失败或无法判断。
- 所有字段允许 `null` 表示识别失败/未知/不适用；`null` 严格区别于 `false`、`0`、`[]`、`{}`。
- 下层入口/地下室入口归第 6 类 `room.entrances`；门、房间形状与功能性固定环境地毯/骰子房地面归第 6 类；机器、乞丐等内部未取出的奖品不单独输出为 7.5 底座收藏品。
- 已放置/飞行中的炸弹、投射物、爆炸、弹幕、水迹归第 8 类；地面可拾取的炸弹拾取物归 7.3；纯视觉装饰、粒子和临时特效不输出。
- 商店价格数字不单独作为场景物件输出（引擎 `PickupVariant=150` `Shop Item` 为价格标签），而是作为对应 7.5 商品/收藏品条目的 `price` 字段输出。**商店价格中的硬币数字金额不由视觉模型识别**，允许程序直接从游戏读取回填；但使用红心或魂心资源交易的情况（含数量/混合/游魂免心特殊图标）仍属于必须由视觉模型识别的范围。
- 7.5 不仅包含收藏品：本地 `FUN_007d04a0` 显示商店槽位还会生成红心/魂心/永恒心等心类、炸弹、钥匙、电池、福袋、药丸、卡牌、饰品等基础掉落物；这些带底座/价格标识的展示物统一输出在 7.5，使用收藏品外的 `pickup` 身份对象，不重复放入 7.3。
- 游魂（The Lost）/堕化游魂/其他免心角色在恶魔房或黑市中以生命支付的心价交易实际免费（`FUN_006be940` 跳过生命扣除；忏悔中拿取一件后其余心价商品消失），但画面价格仍显示**特殊的三魂心簇图标**（`PRICE_THREE_SOULHEARTS=-3`，不是红色 `0¢` 或白色灵魂图标）；该情况在 7.5 中输出 `price.kind = "free_heart"`。其他无红心容器角色显示同一三魂心簇图标且实际需支付 3 颗魂心时输出 `soul_hearts` 且 `soul_hearts=3`。
- 世界空间其他展示文字/数字不识别。

```json
"scene_objects": {
  "obstacles": [
    {
      "type": "rock_bomb",
      "state": null,
      "box": {
        "x_min": 0.24,
        "y_min": 0.30,
        "x_max": 0.29,
        "y_max": 0.36
      }
    }
  ],
  "mechanisms": [
    {
      "type": "pressure_plate",
      "state": "released",
      "box": {
        "x_min": 0.46,
        "y_min": 0.62,
        "x_max": 0.54,
        "y_max": 0.70
      }
    }
  ],
  "pickups": [
    {
      "kind": "coin",
      "subtype": "penny",
      "card_id": null,
      "pill": null,
      "trinket": null,
      "box": {
        "x_min": 0.52,
        "y_min": 0.48,
        "x_max": 0.56,
        "y_max": 0.54
      }
    }
  ],
  "chests": [],
  "pedestal_items": [
    {
      "item_id": 118,
      "pickup": null,
      "price": {
        "kind": "coins",
        "coins": 15,
        "hearts": null,
        "soul_hearts": null
      },
      "box": {
        "x_min": 0.60,
        "y_min": 0.38,
        "x_max": 0.68,
        "y_max": 0.52
      }
    }
  ],
  "interactables": [],
  "props": []
}
```

`scene_objects` 整体识别失败时为 `null`；七个子字段各自整体识别失败或无法判断时也可为 `null`。

## 7.1 `obstacles[]` 障碍物与可破坏地形

类型：`array | null`。每个可见障碍物/可破坏地形实例单独一条；无则为 `[]`，整体无法判断为 `null`。

每项：

```json
{
  "type": "spikes_retractable",
  "state": "extended",
  "box": null
}
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `type` | enum \| null | 视觉语义类型，见下表；无法判断时为 `null` |
| `state` | enum \| null | 可辨识伸缩状态：`extended`、`retracted` 或 `null`；仅 `rock_spiked` 与 `spikes_retractable` 可使用非空值，其他类型固定为 `null` |
| `box` | box \| null | 可见范围归一化包围盒；无法确定时为 `null` |

### `type` 枚举与来源

| 分组 | token | 中文/说明 | 引擎/资源依据 |
|---|---|---|---|
| 岩石类 | `rock` | 普通岩石 | `GRID_ROCK=2`；`gfx/grid/grid_rock.anm2` `normal` 动画（`rocks_*.png`） |
| | `rock_tinted` | 标记/染色岩石（带 X 标记） | `GRID_ROCKT=4`；`grid_rock.anm2` `tinted` 动画 |
| | `rock_super_special` | 超级特殊岩石 | `GRID_ROCK_SS=22`；`grid_rock.anm2` `superspecial` / `ss_broken` |
| | `rock_bomb` | 炸弹岩石 | `GRID_ROCK_BOMB=5`；`grid_rock.anm2` `bombrock` |
| | `rock_spiked` | 尖刺岩石（可伸出/收回，接触受伤） | `GRID_ROCK_SPIKED=25`；`grid_rock.anm2` `spiked` / `spiked_retracted` |
| | `rock_fools_gold` | 愚人金岩石 | `GRID_ROCK_GOLD=27`；`grid_rock.anm2` `foolsgold` |
| | `rock_urn` | 瓮/罐形 alt 岩石 | `GRID_ROCK_ALT=6`；`rocks_basement` / `rocks_burningbasement` / `rocks_cellar` / `rocks_cathedral` 的 `alt` 帧（3 种变体） |
| | `rock_mushroom` | 蘑菇形 alt 岩石 | 同上 `GRID_ROCK_ALT=6`；`rocks_caves` / `rocks_catacombs` / `rocks_drownedcaves` / `rocks_secretroom` 的 `alt` 帧 |
| | `rock_skull` | 骷髅形 alt 岩石 | 同上 `GRID_ROCK_ALT=6`；`rocks_depths` / `rocks_corpseentrance` / `rocks_gehenna` / `rocks_mausoleum` / `rocks_sheol` 的 `alt` 帧 |
| | `rock_marked_skull` | 标记/特殊骷髅（带深色标记） | `GRID_ROCK_ALT2=26`；`grid_rock.anm2` `alt2` 动画（枚举注释为 Depths 2 特殊骷髅） |
| | `rock_polyp` | 息肉/肉瘤形 alt 岩石 | 同上 `GRID_ROCK_ALT=6`；`rocks_womb` / `rocks_utero` / `rocks_scarredwomb` / `rocks_bluewomb` / `rocks_corpse` / `rocks_corpse2` / `rocks_corpse3` 的 `alt` 帧 |
| | `rock_bucket` | 水桶形 alt 岩石 | 同上 `GRID_ROCK_ALT=6`；`rocks_downpour` / `rocks_dross` 的 `alt` 帧 |
| | `rock_coal` | 煤炭/灰烬形 alt 岩石 | 同上 `GRID_ROCK_ALT=6`；`rocks_ashpit` 的 `alt` 帧 |
| 方块类 | `metal_block` | 不可破坏金属方块 | `GRID_ROCKB=3`；`grid_rock.anm2` `black` 动画（不可摧毁分支） |
| | `key_block` | 钥匙方块（需钥匙解开） | `GRID_LOCK=11`；`gfx/grid/grid_locks.anm2`、`grid_locks.png` |
| | `pillar` | 柱子（阻挡移动/子弹，不可飞越） | `GRID_PILLAR=24`；`grid_rock.anm2` `pillar` 动画 |
| 大便类 | `poop` | 普通棕色大便 | `GRID_POOP=14` variant 0；`grid_poop.anm2` + `grid_poop_1~3.png` |
| | `poop_corny` | 玉米大便 | variant 2；`grid_poop_corn.png` |
| | `poop_red` | 红色大便 | variant 1；`grid_poop_red_1~3.png` |
| | `poop_golden` | 金色大便 | variant 3；`grid_poop_gold.png` |
| | `poop_rainbow` | 彩虹大便 | variant 4；`grid_poop_rainbow.png` |
| | `poop_black` | 黑色大便 | variant 5；`grid_poop_black.png` |
| | `poop_white` | 白色大便 | variant 6；`grid_poop_white_1~3.png` |
| | `poop_giant` | 巨型大便 | 巨型分支 variant 7~10；`gfx/grid/grid_poop_giant.anm2` |
| | `poop_charming` | 魅惑大便 | variant 11；`grid_poop_charming.png` |
| 火堆类 | `fire_place` | 普通火堆 | `EntityType=33` variant 0；`033.000_Fireplace.anm2` |
| | `fire_place_red` | 红色火堆 | variant 1；`033.001_Red Fireplace.anm2` |
| | `fire_place_blue` | 蓝色火堆 | variant 2；`033.002_Blue Fireplace.anm2` |
| | `fire_place_purple` | 紫色火堆 | variant 3；`033.003_Purple Fireplace.anm2` |
| | `fire_place_white` | 白色火堆 | variant 4；`033.004_White Fireplace.anm2` |
| 爆炸物 | `tnt` | 固定 TNT | `GRID_TNT=12`；`gfx/grid/grid_tnt.anm2` |
| | `tnt_movable` | 可移动 TNT（含 Mine Crafter 外观） | `EntityType=292` variant 0/1；`grid_tnt_pushable.anm2`、`grid_tnt_minecrafter.anm2` |
| 地刺 | `spikes` | 固定地刺 | `GRID_SPIKES=8`；`gfx/grid/grid_spikes.anm2` |
| | `spikes_retractable` | 可伸缩地刺 | `GRID_SPIKES_ONOFF=9`；`grid_spikes.anm2`（伸出/收回切换） |
| 其他 | `cobweb` | 蛛网 | `GRID_SPIDERWEB=10`；`gfx/grid/grid_web.anm2` |
| | `pit` | 沟壑/坑（含主题水面坑外观） | `GRID_PIT=7`；`grid_pit.anm2`、`grid_pit_water.anm2` 及主题贴图 |
| | `rail` | 矿车铁轨 | 铁轨绘制资源 `gfx/grid/grid_rail.anm2`、`grid_rails*.png` |
| | `dirt_patch` | 碎土块/土堆（可用铲子挖掘） | `Effect 1000` variant `116`（`DIRT_PATCH`） |
| | `angel_statue` | 天使雕像（常见于天使房） | `Effect 1000` variant `9` `AngelStatue`；`gfx/effects/angelstatue.png` |
| | `demon_statue` | 恶魔雕像（常见于恶魔房） | `Effect 1000` variant `6` `Devil`；`084.000_Satan.anm2` |

说明：

- `GRID_ROCK_ALT=6` 的同一动画在不同楼层贴图集中表现为不同物体（瓮、蘑菇、骷髅、息肉、水桶、煤炭），因此按**可见外观**细分为 `rock_urn` / `rock_mushroom` / `rock_skull` / `rock_polyp` / `rock_bucket` / `rock_coal`，不输出楼层主题。`GRID_ROCK_ALT2=26` 的标记骷髅单独输出 `rock_marked_skull`。
- 火堆可移动变体（`EntityType=33` variant 10/12/13）外观与对应颜色火堆一致，统一归入相应 `fire_place*` 类型；不单独输出可移动属性。
- `state` 仅用于可见伸缩/伸缩间隙：`rock_spiked` 与 `spikes_retractable` 输出 `extended`（尖刺伸出/危险）或 `retracted`（尖刺收回/安全）；其他障碍物类型 `state` 必须为 `null`。
- `rail` 可按可见铁轨段输出（同一连续轨道段一条，箱体覆盖其可见范围）；`pits`、火堆、岩石等不按背景主题细分。
- 纯装饰网格（`GRID_DECORATION=1`）、空网格（`GRID_NULL=0`）、墙/门/活板门/楼梯（第 6 类）、引力/逻辑网格（`GRID_GRAVITY=19`，不可见）不输出为障碍物。
- 已放置/引爆中的活动炸弹归第 8 类；此处 `tnt`/`tnt_movable` 是场景障碍物。可被拾取的地面炸弹拾取物归 7.3。
- 障碍物被摧毁/熄灭/清开后不再出现在数组中；单帧自包含，不保留历史记录。

## 7.2 `mechanisms[]` 功能机关与触发地形

类型：`array | null`。每个可见机关/触发地形实例单独一条；无则为 `[]`，整体无法判断为 `null`。

每项：

```json
{
  "type": "teleporter",
  "state": "inactive",
  "box": null
}
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `type` | enum \| null | 机关/触发地形类型，见下表；无法判断时为 `null` |
| `state` | enum \| null | 状态：板/按钮使用 `released`、`pressed`；传送点使用 `inactive`、`active`；不适用或无法判断为 `null` |
| `box` | box \| null | 可见范围归一化包围盒；无法确定时为 `null` |

### `type` 枚举与状态

| token | 中文/机制 | 引擎/资源依据 | `state` 可用值 |
|---|---|---|---|
| `pressure_plate` | 压力板（银色；全部踩下可清房/解除陷阱等） | `GridEntityPressurePlate` variant 0；`grid_pressureplate_silver.png`；调试名 `4500:Pressure Plate` | `released` / `pressed` / `null` |
| `reward_plate` | 奖励板（触发奖励；外观随房间可能呈红/骷髅/五芒星等样式） | variant 1；`grid_pressureplate.anm2` + `grid_pressureplate.png`；调试名 `4500.1:Reward Plate`、动画 `Off/On/Switched/OffRed/OffSkull/OffPentagram/...` | `released` / `pressed` / `null` |
| `timer_plate` | 计时板 | variant 2；`gfx/grid/TimerPlate.anm2` | `released` / `pressed` / `null` |
| `rail_button` | 铁轨按钮（Mines/Ashpit 矿车轨道机关） | variant 3；`gfx/grid/grid_button_rail.png` | `released` / `pressed` / `null` |
| `kill_button` | 消灭按钮 / Killswitch | variant 9；`gfx/grid/grid_button_kill.png`（红/暗红骷髅按钮） | `released` / `pressed` / `null` |
| `output_button` | 输出/事件按钮（触发连接输出） | variant 10~13；`gfx/grid/grid_button_output.png` | `released` / `pressed` / `null` |
| `teleporter` | 传送点（踩上传送到同符号传送点） | `GRID_TELEPORTER=23`；`grid_teleporter.anm2`（variant 0）及 `grid_teleporter2..7.anm2`（variant 1~6），Gehenna 主题使用 `*_gehenna.anm2`；状态动画 `IdleOff/IdleOn/TurnOn/TurnOff` | `inactive` / `active` / `null` |

说明：

- 压力板/奖励板/按钮的按下状态对应 `On`/`Off`（或动画过渡中的按下形态）识别为 `pressed`/`released`；`Switched*` 过渡帧若无法明确判定当前状态时输出 `state=null`。
- 传送点激活状态由 `IdleOn`/`IdleOff` 外观区分；不输出符号编号或传送目标。
- 机关不是障碍物：不放入 7.1 `obstacles[]`，也不放入 7.6 `interactables[]`。

## 7.3 `pickups[]` 掉落物与拾取物

类型：`array | null`。每个可见地面掉落物/拾取物实例单独一条；无则为 `[]`，整体无法判断为 `null`。宝箱转 7.4；收藏品（含底座/地面展示）以及带价格标识的商店基础掉落物/药丸/卡牌/饰品/电池/福袋等转 7.5；床转 7.7。

每项：

```json
{
  "kind": "pill",
  "subtype": null,
  "card_id": null,
  "pill": {
    "color_id": 3,
    "giant": false
  },
  "trinket": null,
  "box": {
    "x_min": 0.44,
    "y_min": 0.56,
    "x_max": 0.48,
    "y_max": 0.61
  }
}
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `kind` | enum \| null | 大类，取值见下；无法判断为 `null` |
| `subtype` | enum \| null | 简单类别子类型；仅 `heart`、`coin`、`bomb`、`key`、`battery`、`bag`、`poop` 使用；其他 `kind` 或无法判断时为 `null` |
| `card_id` | int \| null | `kind` 为 `card`/`rune`/`soul_stone`/`pocket_item` 时的 `Card` 枚举 ID（`1~97`）；其他类别为 `null` |
| `pill` | object \| null | 仅 `kind=pill` 时的药丸外观信息对象 `{color_id, giant}`；其他类别为 `null`；前端仅输出外观，不输出功能/效果映射 |
| `trinket` | object \| null | 仅 `kind=trinket` 时的饰品信息对象；其他类别为 `null` |
| `box` | box \| null | 可见范围归一化包围盒；无法确定时为 `null` |

### `kind` 与 `subtype` 对照

| `kind` | 中文 | `subtype` 可用值 | 引擎变体/子类型 |
|---|---|---|---|
| `heart` | 心类 | `red_heart`、`half_red_heart`、`soul_heart`、`half_soul_heart`、`black_heart`、`eternal_heart`、`gold_heart`、`bone_heart`、`rotten_heart`、`double_heart`、`blended_heart` | `PickupVariant=10`；`HeartSubType` 1~12（full→`red_heart`、half→`half_red_heart`、soul→`soul_heart`、eternal→`eternal_heart`、doublepack→`double_heart`、black→`black_heart`、golden→`gold_heart`、half soul→`half_soul_heart`、scared→**并入**`red_heart`、blended→`blended_heart`、bone→`bone_heart`、rotten→`rotten_heart`） |
| `coin` | 硬币 | `penny`、`nickel`、`dime`、`double_penny`、`lucky_penny`、`sticky_nickel`、`golden_penny` | `PickupVariant=20`；`CoinSubType` 1~7 |
| `bomb` | 炸弹 | `bomb`、`double_bomb`、`troll_bomb`、`golden_bomb`、`mega_troll_bomb`、`golden_troll_bomb`、`giga_bomb`、`throwable_bomb` | `PickupVariant=40` + `BombSubType` 1~7（含 6=`golden_troll_bomb`）；`throwable_bomb` 为 `PickupVariant=41` `PICKUP_THROWABLEBOMB` |
| `key` | 钥匙 | `key`、`golden_key`、`key_ring`、`charged_key` | `PickupVariant=30`；`KeySubType` 1~4（`KEY_DOUBLEPACK=3` → `key_ring`） |
| `battery` | 电池 | `lil_battery`、`micro_battery`、`mega_battery`、`golden_battery` | `PickupVariant=90`；`BatterySubType` 1~4（`BATTERY_NORMAL` → `lil_battery`） |
| `bag` | 福袋类 | `grab_bag`、`black_sack` | `PickupVariant=69`；`SackSubType` 1/2（`SACK_NORMAL` → `grab_bag`） |
| `poop` | 便便拾取物 | `small_poop`、`big_poop` | `PickupVariant=42`；`PoopPickupSubType` 0/1 |
| `card` / `rune` / `soul_stone` / `pocket_item` | 卡牌/符文/魂石/口袋物品 | `null` | `PickupVariant=300`；用 `card_id` 输出 `Card` 枚举 ID |
| `pill` | 药丸 | `null` | `PickupVariant=70`；用 `pill` 对象输出外观（颜色/大小）；实际功能映射由后端维护 |
| `trinket` | 饰品 | `null` | `PickupVariant=350`；用 `trinket` 对象输出 ID/金色 |
| `broken_shovel` | 损坏的铲子 | `null` | `PickupVariant=110` |
| `trophy` | 挑战奖杯 | `null` | `PickupVariant=370` |

补充规则：

- **红心与受惊红心不区分**：`HeartSubType.HEART_SCARED=9` 外观与普通红心相同，统一输出 `subtype="red_heart"`，不设 `scared_heart`。
- **卡牌身份 `card_id`**：`Card` 枚举 ID 1~97；`CARD_NULL=0`、`CARD_RANDOM=-1` 不允许输出。
- **卡牌类别 `kind` 归类**：
  - `card`：塔罗牌/花色牌/小丑牌及特殊卡牌（`1~31`、`42~48`、`51~54`、`56~77`、`79~80`）。
  - `rune`：符文（`32~41`）与符文碎片（`55`）。
  - `pocket_item`：Dice Shard（`49`）、Emergency Contact（`50`）、Cracked Key（`78`）。
  - `soul_stone`：魂石（`81~97`）。
- **药丸仅外观**：`pill.color_id` 为药丸外观 `PillColor` ID（1~13 常规双色，14 金色；不含 `PILL_NULL=0`），由视觉模型识别（药丸外观仍属必须识别范围）；`pill.giant` 对应 `PILL_GIANT_FLAG=0x800`（Horse Pill 更大外观），由视觉模型识别。前端不输出实际药丸功能/效果映射字段，外观与功能的映射关系由后端程序自行维护。
- **饰品**：`trinket.trinket_id` 为基础 `TrinketType` ID（1~189，不含金饰品标志位 `0x8000`）；`trinket.golden` 为是否金饰品外观。
- `item_id` 类收藏品不在此数组，统一在 7.5 `pedestal_items[]`；商店/展示位中带价格标识的非收藏品（心、炸弹、钥匙、电池、福袋、药丸、卡牌、饰品等）也转 7.5 的 `pickup` 字段输出，不放入 7.3；价格标签 `PickupVariant=150` 不单独输出，随 7.5 `price` 表达。
- 被拾取/消失后从数组移除；同一位置多个叠加拾取物按可见实例分别输出，不合并。

## 7.4 `chests[]` 宝箱与容器

类型：`array | null`。**输出当前画面所有可见宝箱，包括已打开与未打开宝箱**；每个实例单独一条；无则为 `[]`，整体无法判断为 `null`。

每项：

```json
{
  "type": "locked_chest",
  "state": "closed",
  "box": {
    "x_min": 0.40,
    "y_min": 0.32,
    "x_max": 0.50,
    "y_max": 0.46
  }
}
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `type` | enum \| null | 宝箱类型，见下表；无法判断为 `null` |
| `state` | enum \| null | `closed`=未打开（`ChestSubType.CHEST_CLOSED=1`）；`opened`=已打开（`CHEST_OPENED=0`）；无法判断为 `null` |
| `box` | box \| null | 可见范围归一化包围盒；无法确定时为 `null` |

### `type` 枚举

| token | 中文/说明 | 引擎 `PickupVariant` |
|---|---|---|
| `chest` | 普通宝箱 | `PICKUP_CHEST=50` |
| `locked_chest` | 金箱子/上锁宝箱 | `PICKUP_LOCKEDCHEST=60` |
| `red_chest` | 红箱子 | `PICKUP_REDCHEST=360` |
| `bomb_chest` | 炸弹箱/石头箱 | `PICKUP_BOMBCHEST=51` |
| `eternal_chest` | 永恒箱子 | `PICKUP_ETERNALCHEST=53` |
| `spiked_chest` | 尖刺箱子 | `PICKUP_SPIKEDCHEST=52` |
| `mimic_chest` | 拟态箱子（未触发形态） | `PICKUP_MIMICCHEST=54` |
| `old_chest` | 旧箱子 | `PICKUP_OLDCHEST=55` |
| `wooden_chest` | 木箱子 | `PICKUP_WOODENCHEST=56` |
| `mega_chest` | 巨型箱子 | `PICKUP_MEGACHEST=57` |
| `big_chest` | 大箱子 | `PICKUP_BIGCHEST=340` |
| `haunted_chest` | 幽灵箱子 | `PICKUP_HAUNTEDCHEST=58` |
| `moms_chest` | 妈妈的箱子 | `PICKUP_MOMSCHEST=390` |

说明：

- 已打开的宝箱保留在数组中，以 `state="opened"` 表示；未打开的宝箱输出 `state="closed"`。
- 拟态箱子未触发/未变形时归本类；触发后变成敌人（Mimic）归第 4 类，不再出现在 `chests[]`。
- 幽灵箱子（Haunted Chest）即使被 Polty 附身/移动，仍归本类；被摧毁后不再输出。
- 宝箱类型无法识别但确认存在宝箱时，`type=null`，保留 `state`/`box` 可识别部分。

## 7.5 `pedestal_items[]` 底座/展示位商品与收藏品

类型：`array | null`。当前场景可见、尚未拾取/购买的展示位商品与收藏品（含 `PickupVariant.PICKUP_COLLECTIBLE=100` 收藏品，以及商店/黑市等展示位上的基础掉落物、药丸、卡牌、饰品、电池、福袋等）；每个实例单独一条；无则为 `[]`，整体无法判断为 `null`。

### 商店商品机制确认

- 本地反编译 `FUN_007d04a0` 按商店槽位类型（`0~20`）生成不同 Pickup：
  - 收藏品 `PickupVariant=100`（多个槽位类型，按池/品质选择）
  - 心类 `10`：红心、半红心、魂心、半魂心、永恒心、黑心、骨心、腐心等（`HeartSubType`）
  - 炸弹 `40`、钥匙 `30`、电池 `90`、福袋 `69`
  - 药丸 `70`（`PillColor` 1~13/14，带 `PILL_GIANT_FLAG=0x800` 时为 Horse Pill）
  - 卡牌 `300`（`Card` 枚举，按卡池选取）
  - 饰品 `350`（`TrinketType`）
- `FUN_007d0950` / `FUN_007d16f0` 按 `PickupVariant/SubType`、房间类型、角色/道具及折扣状态计算价格；价格标签是独立的 `PickupVariant=150`（`005.150_Shop Item.anm2`，字体图集 `gfx/items/shop/shop_001_bitfont.png`），可显示硬币、红心、魂心、混合心、尖刺、特殊 `soul`、免费等价格。
- `FUN_007d0ea0` 商店补货时也会在重建商品的同时生成 `PickupVariant=150` 价格标签。
- 因此 7.5 泛化覆盖所有带底座/展示位/价格标识的商品：收藏品使用 `item_id`，非收藏品使用 `pickup` 身份对象；7.3 仅保留免费地面掉落物。

每项：

```json
{
  "item_id": 118,
  "pickup": null,
  "price": {
    "kind": "coins",
    "coins": 15,
    "hearts": null,
    "soul_hearts": null
  },
  "box": {
    "x_min": 0.60,
    "y_min": 0.38,
    "x_max": 0.68,
    "y_max": 0.52
  }
}
```

非收藏品商店商品示例（展示位上的卡牌）：

```json
{
  "item_id": null,
  "pickup": {
    "kind": "card",
    "subtype": null,
    "card_id": 7,
    "pill": null,
    "trinket": null
  },
  "price": {
    "kind": "coins",
    "coins": 5,
    "hearts": null,
    "soul_hearts": null
  },
  "box": {
    "x_min": 0.30,
    "y_min": 0.38,
    "x_max": 0.40,
    "y_max": 0.58
  }
}
```

游魂/免心角色恶魔房心价商品示例（三魂心簇特殊免费图标）：

```json
{
  "item_id": 118,
  "pickup": null,
  "price": {
    "kind": "free_heart",
    "coins": null,
    "hearts": null,
    "soul_hearts": null
  },
  "box": {
    "x_min": 0.22,
    "y_min": 0.34,
    "x_max": 0.32,
    "y_max": 0.56
  }
}
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `item_id` | int \| null | 收藏品 Collectible ID（本地 `items.xml` 1~732 范围）；非收藏品展示物、未显示收藏品或无法识别时为 `null` |
| `pickup` | object \| null | 非收藏品展示物身份对象 `{kind, subtype, card_id, pill, trinket}`，字段与约束与 7.3 `pickups[]` 的身份字段完全一致（不含 `box`）；仅用于非收藏品商店/展示位商品；收藏品、无身份或无法判断时为 `null` |
| `price` | object \| null | 价格标识；无价格显示或无法判断时为 `null`；确认有价格但类别不明时输出 `kind=null` 的对象（硬币金额数字可另行由游戏直接读取） |
| `box` | box \| null | 可见范围归一化包围盒；**必须包含底座或者价格标识**（至少覆盖二者之一，不能只框选收藏品/商品图标本身）；无法确定时为 `null` |

约束：

- `item_id` 与 `pickup` **至多一个非 `null`**：收藏品输出 `item_id` 且 `pickup=null`；非收藏品输出 `pickup` 对象且 `item_id=null`；两者均为 `null` 表示检测到展示物但身份无法识别（仍可输出 `price`/`box`）。
- `pickup` 内 `kind` 取值、各 kind 的 `subtype`/`card_id`/`pill`/`trinket` 合法性、药丸仅外观/饰品字段约定与 7.3 完全相同（见 7.3 说明），可表示心、硬币、炸弹、钥匙、电池、福袋、卡牌、符文、魂石、口袋物品、药丸、饰品、便便拾取物、损坏的铲子、挑战奖杯等。
- 非收藏品商店商品优先按可见物品类别识别（`kind`），无法判断时各身份字段填 `null`；价格类别按画面价格标识视觉识别（红心/魂心资源交易情况必须识别），硬币价格数字金额不进行视觉识别而由程序直接从游戏读取回填。
- 商店商品中若为卡牌/药丸/饰品，同样分别输出 `card_id` / `pill{color_id,giant}` / `trinket{trinket_id,golden}`；药丸前端仅输出外观，不输出实际功能/效果映射，外观与功能的映射关系由后端程序自行维护。

### `price` 价格对象

价格类别由画面价格标识视觉判断；**红心/魂心资源交易情况仍属于必须识别的范围**（`hearts`、`soul_hearts`、`hearts_and_soul_hearts`、`free_heart` 及对应 `hearts`/`soul_hearts` 数量，按可见心类图标识别）。**硬币价格数字金额 `coins` 属于商店直接显示文字，不由视觉模型识别**，允许程序直接从游戏读取回填，未提供时为 `null`。

| 字段 | 类型 | 说明 |
|---|---|---|
| `kind` | enum \| null | 价格类别，见下表；无法判断为 `null`。类别本身按画面价格图标/标识视觉判断，红心与魂心交易类别必须识别 |
| `coins` | int \| null | 硬币价格数量（≥0）；仅 `kind=coins` 时可非 `null`，其他类别固定 `null`。商店直接显示的文字数字，不由视觉模型识别，允许程序直接从游戏读取回填 |
| `hearts` | int \| null | 红心价格数量（1 或 2）；仅 `kind=hearts` 或 `hearts_and_soul_hearts` 时可非 `null`。红心资源交易情况，仍由视觉模型识别 |
| `soul_hearts` | int \| null | 魂心价格数量（1、2 或 3；混合价格中为 1 或 2）；仅 `kind=soul_hearts` 或 `hearts_and_soul_hearts` 时可非 `null`。`kind=soul_hearts` 且 `soul_hearts=3` 表示非免心角色无红心容器时的真实 3 魂心簇价格；游魂/免心角色的同一三魂心簇免费特殊图标使用 `kind=free_heart`，本字段为 `null`。魂心资源交易情况，仍由视觉模型识别 |

### `price.kind` 与引擎 `PickupPrice` 对应

| `kind` | 数值字段 | 引擎 `PickupPrice` | 视觉/含义 |
|---|---|---|---|
| `coins` | `coins=N` | 正整数价格（如 3/5/7/10/15/...） | 硬币图标 + 数字；数字金额由程序直接读取，非视觉识别目标 |
| `hearts` | `hearts=1` | `PRICE_ONE_HEART=-1` | 1 颗红心 |
| `hearts` | `hearts=2` | `PRICE_TWO_HEARTS=-2` | 2 颗红心 |
| `soul_hearts` | `soul_hearts=3` | `PRICE_THREE_SOULHEARTS=-3` | 3 颗魂心簇（非免心角色无红心容器时的真实 3 魂心价格） |
| `free_heart` | 全部 null | `PRICE_THREE_SOULHEARTS=-3`（游魂/免心角色） | 3 颗魂心簇特殊图标；游魂/免心角色所有心价交易实际免费（不扣生命；拿取一件后其余心价商品消失）；不要把该图标当作真实 3 魂心花费 |
| `hearts_and_soul_hearts` | `hearts=1, soul_hearts=2` | `PRICE_ONE_HEART_AND_TWO_SOULHEARTS=-4` | 1 红心 + 2 魂心 |
| `spikes` | 全部 null | `PRICE_SPIKES=-5` | 尖刺/付费刺（对应尖刺提示层；实体 1000.174 Shop Spikes） |
| `soul` | 全部 null | `PRICE_SOUL=-6` | 特殊灵魂图标（白色灵魂/幽灵状图标）；由饰品 173 `Your Soul` 等触发的一次免费交易图标（拿取时消耗该饰品），不同于游魂常规心价图标 |
| `soul_hearts` | `soul_hearts=1` | `PRICE_ONE_SOUL_HEART=-7` | 1 颗魂心 |
| `soul_hearts` | `soul_hearts=2` | `PRICE_TWO_SOUL_HEARTS=-8` | 2 颗魂心 |
| `hearts_and_soul_hearts` | `hearts=1, soul_hearts=1` | `PRICE_ONE_HEART_AND_ONE_SOUL_HEART=-9` | 1 红心 + 1 魂心 |
| `free` | 全部 null | `PRICE_FREE=-1000` | 红色 `0¢` 免费图标（如商店 Store Credit 等免费效果） |

说明：

- **游魂/免心角色机制**：本地 `FUN_007d16f0` 在负价格（心价）分支中，对 `FUN_0078cdc0()==2`（The Lost、Tainted Lost、Tainted Soul）或 `FUN_0079c960()!=0`（如 Tainted Jacob 幽灵形态）的角色无红心容量时返回 `PRICE_THREE_SOULHEARTS=-3`，画面显示三颗魂心簇特殊图标；`FUN_006be940` 在交易时对这些角色跳过心价扣除（实际免费），忏悔中拿取一件后房间内其余心价交易消失。模型应结合 3.1 玩家角色识别结果：当玩家为上述免心角色且画面显示三魂心簇心价图标时输出 `kind=free_heart`（数值字段全部 `null`），不要输出 `soul_hearts=3`、`free` 或 `soul`。若无法确定玩家角色，则按可见图标保守输出 `kind=soul_hearts, soul_hearts=3`，不无依据推断为 `free_heart`。
- 非免心角色若在进入恶魔房/黑市时没有红心容器，也会显示同一三魂心簇图标（`PRICE_THREE_SOULHEARTS=-3`），但仍需支付 3 颗魂心，输出 `kind=soul_hearts, soul_hearts=3`。
- `PRICE_SOUL=-6` 的白色灵魂/幽灵图标由饰品 173 `Your Soul`（`TRINKET_YOUR_SOUL`）等触发（`FUN_007d16f0` 检测饰品后覆盖为 -6），并非游魂常规心价图标；拿取时消耗该饰品，输出 `kind=soul`。
- `PRICE_FREE=-1000` 的红色 `0¢` 图标表示普通免费效果（如商店中的 Store Credit 等），与游魂心价免费图标不同，输出 `kind=free`。
- **包围盒范围要求**：7.5 中模型给出的 `box` 必须包含底座或者价格标识（至少覆盖二者之一），不能只框选物品图标本身。
- 价格数字/图标只作为对应展示位商品的 `price` 输出，不另列为独立场景物件或世界文字；其中硬币价格数字金额不由视觉模型识别，红心/魂心资源交易情况仍须视觉识别。
- `item_id`、`pickup`、`price` 分别独立可空（`item_id` 与 `pickup` 互斥）；被拾取/购买/消失后从数组移除。
- 商店/恶魔/天使/黑市等展示上下文不单独设字段，只通过可见价格与商品身份表达；不输出展示台材质、贴图风格等纯外观信息。
- 机器/抓娃娃机内部奖品仍在机器内时不作为 7.5 输出；成功取出成为独立展示物/收藏品后再输出。
- 普通免费地面拾取物仍归 7.3；只有位于底座/展示位或带价格标识的商品归 7.5，避免重复输出。


## 7.6 `interactables[]` 可交互机器/乞丐/小游戏实体

类型：`array | null`。对应 `EntityType=6`（`ENTITY_SLOT`）全部 18 个可见 Variant；每个可见实例单独一条；无则为 `[]`，整体无法判断为 `null`。

每项：

```json
{
  "variant_id": 16,
  "box": {
    "x_min": 0.68,
    "y_min": 0.28,
    "x_max": 0.82,
    "y_max": 0.58
  }
}
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `variant_id` | int \| null | `EntityType=6` 的引擎 Variant ID（1~18），见下表；无法判断为 `null` |
| `box` | box \| null | 可见范围归一化包围盒；无法确定时为 `null` |

### `variant_id` 枚举

| `variant_id` | 英文名/中文名 | 本地实体/资源依据 | 交互机制摘要 |
|---|---|---|---|
| `1` | Slot Machine / 老虎机 | `6.1`；`006.001_Slot Machine.anm2` | 消耗 1 硬币转动，概率给奖励或自毁；可被炸毁 |
| `2` | Blood Donation Machine / 献血机 | `6.2`；`006.002_Blood Donation Machine.anm2` | 消耗半心/整心换硬币或 Child's Heart；可炸毁 |
| `3` | Fortune Telling Machine / 算命机 | `6.3`；`006.003_Fortune Telling Machine.anm2` | 消耗 1 硬币给占卜文本或饰品/魂心/卡牌等；可自毁/炸毁 |
| `4` | Beggar / 普通乞丐 | `6.4`；`006.004_Beggar.anm2` | 消耗 1 硬币，概率给拾取物或道具；给道具后消失 |
| `5` | Devil Beggar / 恶魔乞丐 | `6.5`；`006.005_Devil Beggar.anm2` | 消耗半心/整心，概率给药丸/卡牌/饰品/道具；可炸毁生成蜘蛛 |
| `6` | Shell Game / 猜壳游戏 | `6.6`；`006.006_Shell Game.anm2` | 消耗 1 硬币三选一猜壳；猜中获得对应拾取物 |
| `7` | Key Master / 钥匙大师 | `6.7`；`006.007_Key Master.anm2` | 消耗 1 钥匙，概率给宝箱/Paper Clip/道具；可炸毁 |
| `8` | Donation Machine / 捐款机 | `6.8`；`006.008_DonationMachine.anm2` | 消耗 1 硬币累计商店捐款；可卡机、达到阈值爆炸 |
| `9` | Bomb Bum / 炸弹乞丐 | `6.9`；`006.009_Bomb Bum.anm2` | 消耗 1 炸弹，概率给硬币/心/道具；被炸时生成 Troll Bomb |
| `10` | Shop Restock Machine / 商店补货机 | `6.10`；`006.010_RestockMachine.anm2` | 消耗 1 硬币重抽商店/房间物品；可损坏/炸毁 |
| `11` | Greed Donation Machine / Greed 捐款机 | `6.11`；`006.011_GreedDonationMachine.anm2` | 消耗 1 硬币累计 Greed 捐款；达到 1000 爆炸 |
| `12` | Mom's Dressing Table / 妈妈的可交互梳妆台 | `6.12`；`006.012_MomDressingTable.anm2` | 碰撞随机改变角色外观；被炸后掉药丸等 |
| `13` | Battery Bum / 电池乞丐 | `6.13`；`006.013_Battery Bum.anm2` | 消耗 1 硬币，概率充能或给电池/饰品/道具 |
| `14` | Isaac (secret) / 隐藏以撒 | `6.14`；`006.014_Isaac.anm2` | 本地 `entities2.xml` 隐藏特殊变体；保留以覆盖全部 18 个 Variant |
| `15` | Hell Game / 地狱游戏 | `6.15`；`006.015_Hell Game.anm2` | 消耗生命三选一猜壳；可炸毁生成蜘蛛 |
| `16` | Crane Game / 抓娃娃机 | `6.16`；`006.016_Crane Game.anm2` | 消耗 5 硬币抓取内部展示物品；可炸毁掉落拾取物 |
| `17` | Confessional / 告解室 | `6.17`；`006.017_Confessional.anm2` | 扣血换魂心/永恒心/提升天使房概率等 |
| `18` | Rotten Beggar / 腐烂乞丐 | `6.18`；`006.018_Rotten Beggar.anm2` | 消耗 1 硬币，概率给蓝苍蝇/蓝蜘蛛/腐心/骨心/道具 |

说明：

- 目标版本 v1.7.9b 共 18 个 `EntityType=6` Variant；不存在《忏悔+》的 Revive Machine（variant 19）。
- 不输出卡机、损坏、使用次数、支付进度等内部状态；实体被破坏/消耗后不再出现在数组中，残留变化通过单帧可见对象表达。
- 与 7.7 区分：`variant_id=12` 是 `EntityType=6` 的可交互妈妈梳妆台（`006.012`）；7.7 `props[].type="moms_dresser"` 是 `EntityType=960 variant 1` 的卧室家具 `Mom's Dresser`。
- 抓娃娃机内部奖品在机器内时不作为 7.5 收藏品输出；取出后生成独立底座道具再输出。

## 7.7 `props[]` 其他场景物件与家具

类型：`array | null`。每个可见家具/固定摆件/矿车实例单独一条；无则为 `[]`，整体无法判断为 `null`。

每项：

```json
{
  "type": "moms_dresser",
  "box": {
    "x_min": 0.12,
    "y_min": 0.20,
    "x_max": 0.28,
    "y_max": 0.38
  }
}
```

| 字段 | 类型 | 说明 |
|---|---|---|
| `type` | enum \| null | 场景物件/家具类型，见下表；无法判断为 `null` |
| `box` | box \| null | 可见范围归一化包围盒；无法确定时为 `null` |

### `type` 枚举

| token | 中文/说明 | 引擎/资源依据 |
|---|---|---|
| `moms_dresser` | Mom's Dresser 家具（卧室摆件） | `EntityType=960` variant 1；`960.001_Moms Dresser.anm2`、`grid/props_momsroom.png` |
| `moms_vanity` | Mom's Vanity 梳妆镜/梳妆台 | `EntityType=960` variant 2；`960.002_Moms Vanity.anm2` |
| `couch` | 沙发 | `EntityType=960` variant 3；`960.003_Couch.anm2`、`grid/props_livingroom.png` |
| `tv` | 电视 | `EntityType=960` variant 4；`960.004_TV.anm2`、`grid/tv_light.png` |
| `isaacs_bed` | Isaac's Bed（可睡觉恢复生命值） | `PickupVariant=380` subtype 0；`005.380_Bed.anm2`、`items/pick ups/IsaacBed.png` |
| `moms_bed` | Mom's Bed（可睡觉恢复生命值） | `PickupVariant=380` subtype 10；`005.380.10_Moms Bed.anm2`、`grid/props_momsroom.png` |
| `minecart` | 普通矿车 | `EntityType=965` variant 0；`965.000_minecart.anm2`、`characters/minecart.png` |
| `hornfel_minecart` | Hornfel 专属矿车 | `EntityType=965` 运行时 variant 1；`gfx/965.001_hornfel minecart.anm2` |

说明：

- `EntityType=960` variant 0 `Generic Prop` 为通用占位/不可见基类（`anm2path` 为 `grid/grid_poop.anm2`），不作为独立可见物件输出。
- 床的 `SleepFillHP` 交互用于睡眠恢复生命值；本协议只输出床的类型与可见范围，不输出睡眠/恢复状态。
- 矿车仅作为可见场景设施输出；其移动轨迹/速度等动态属性不输出。
- 家具、床、矿车不重复输出到 7.1 障碍物、7.3 拾取物或 7.6 可交互实体；除上述对象外的纯背景装饰、墙面挂画、地面污渍等不输出。

## Schema 约束

- `scene_objects` 为 `object | null`，`additionalProperties: false`，必须包含 `obstacles`、`mechanisms`、`pickups`、`chests`、`pedestal_items`、`interactables`、`props` 七个字段；每个数组字段类型为 `array | null`。
- `obstacles[]` 每项必须包含 `type`、`state`、`box`；`type` 枚举 40 项或 `null`；只有 `rock_spiked`/`spikes_retractable` 允许 `state` 为 `extended`/`retracted`，其他类型 `state` 必须为 `null`。
- `mechanisms[]` 每项必须包含 `type`、`state`、`box`；`type` 枚举 7 项或 `null`；板/按钮状态为 `released`/`pressed`（或 `null`），传送点状态为 `inactive`/`active`（或 `null`）。
- `pickups[]` 每项必须包含 `kind`、`subtype`、`card_id`、`pill`、`trinket`、`box`；`kind` 枚举 15 项或 `null`；`subtype` 仅简单类别可用；`card_id` 仅卡牌/符文/魂石/口袋物品为 1~97；`pill` 仅 `pill` 可用（仅外观字段 `color_id` 1~14、`giant` 布尔，不输出功能/效果映射）；`trinket` 仅 `trinket` 可用（`trinket_id` 1~189、`golden` 布尔）。
- `chests[]` 每项必须包含 `type`、`state`、`box`；`type` 枚举 13 种宝箱或 `null`；`state` 为 `closed`/`opened`/`null`。
- `pedestal_items[]` 每项必须包含 `item_id`、`pickup`、`price`、`box`；`item_id` 为 1~732 或 `null`；`pickup` 为 `null` 或非收藏品身份对象 `{kind, subtype, card_id, pill, trinket}`（与 7.3 身份字段约束一致）；`item_id` 与 `pickup` 至多一个非 `null`；`price` 为 `null` 或对象 `{kind, coins, hearts, soul_hearts}`，`kind` 为 8 种价格类别或 `null`（`coins`/`hearts`/`soul_hearts`/`hearts_and_soul_hearts`/`spikes`/`soul`/`free`/`free_heart`），各数值字段仅对应类别可非 `null`；`free_heart` 时 `coins`/`hearts`/`soul_hearts` 必须全部为 `null`；`box` 必须包含底座或者价格标识（至少覆盖二者之一），不能只框选物品图标本身。
- `interactables[]` 每项必须包含 `variant_id`、`box`；`variant_id` 枚举 1~18 或 `null`。
- `props[]` 每项必须包含 `type`、`box`；`type` 枚举 8 种道具/家具或 `null`。
- 所有 `box` 复用顶层通用定义；存在时必须同时包含四个归一化边界；无法确定时为 `null`。所有由识别得到的字段均允许 `null`，不得用默认值替代识别失败或无法判断。
