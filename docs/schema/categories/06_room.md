# 第 6 类：房间结构与环境

对应顶层字段：`room`（`object | null`）。

## 范围与边界

- 仅针对《以撒的结合：忏悔》（Repentance）v1.7.9b 单人游戏；不包含《忏悔+》及其他版本。
- 6.1 **房间形状与空间边界**：房间形状、可见地板范围、轮廓/墙体边界。
- 6.2 **门**：每扇可见门的位置、方向/槽位、基础类型与开关/锁定等状态。
- 6.3 **楼层与特殊出入口**：活板门、子宫洞、腐尸洞、秘密出口活板门、虚空传送门、天堂光束、Mother 大洞、Crawl Space 梯子等。
- 6.4 **房间类型**：当前房间的 `RoomType` 房间级标签，不输出背景主题、墙面/地板贴图风格、背景动画/视差或装饰。
- 6.5 **功能性固定环境装饰**：仅保留会触发游戏机制或被破坏后改变场景的固定装饰/地板标记（卧室地毯、骰子房地面）。
- 6.6 **房间级定向水流**：Dross 格栅房间持续推动玩家、实体与掉落物的房间级水流方向；作为房间属性输出，不在第 8 类重复。
- 房间结构是单帧自包含的完整输出；所有字段允许 `null` 表示识别失败/未知/不适用；数组 `[]` 表示确认没有该类实例，`null` 表示该类整体无法判断。
- 有碰撞/可破坏/可交互的网格物体、家具归第 7 类；投射物、爆炸、水迹、临时特效归第 8 类；小地图归第 2 类 HUD；非游戏内画面背景插画归第 1 类。
- 不可见的隐藏门不输出；纯外观装饰（涂鸦、草坪、骷髅、花纹、污渍、墙面绘画、妈妈卧室紫色地毯、客厅红色地毯等）不输出。

```json
"room": {
  "shape": "normal",
  "floor_box": {
    "x_min": 0.18,
    "y_min": 0.16,
    "x_max": 0.82,
    "y_max": 0.84
  },
  "floor_outline": [
    { "x": 0.18, "y": 0.16 },
    { "x": 0.82, "y": 0.16 },
    { "x": 0.82, "y": 0.84 },
    { "x": 0.18, "y": 0.84 }
  ],
  "doors": [
    {
      "slot": 1,
      "type": "normal",
      "state": "open",
      "box": {
        "x_min": 0.46,
        "y_min": 0.12,
        "x_max": 0.54,
        "y_max": 0.22
      }
    }
  ],
  "entrances": [],
  "room_type_id": 1,
  "functional_decorations": [],
  "water_current_direction": "none"
}
```

`room` 整体识别失败时为 `null`。

## 6.1 `shape`、`floor_box`、`floor_outline` 房间形状与空间边界

| 字段 | 类型 | 说明 |
|---|---|---|
| `shape` | enum \| null | 房间形状枚举，见下表；无法判断时为 `null` |
| `floor_box` | box \| null | 可见地板区域归一化轴对齐包围盒；无法确定时为 `null` |
| `floor_outline` | point[] \| null | 可见地板区域轮廓多边形顶点数组；顶点按边界顺序排列（顺时针，不重复首点），每个顶点为归一化 `{x,y}`；普通/矩形房间通常 4 点，L 形房间 6 点；地板区域外边界同时是墙体内边界；无法确定整体轮廓时为 `null`，存在时至少 3 个具体顶点 |

### `shape` 枚举

| token | 中文名 | 引擎 `RoomShape`（ID） | 尺寸（格） |
|---|---|---|---|
| `normal` | 标准房间 | `ROOMSHAPE_1x1`（1） | 13×7 |
| `closet_wide` | 横向贮藏室 | `ROOMSHAPE_IH`（2） | 13×3 |
| `closet_tall` | 纵向贮藏室 | `ROOMSHAPE_IV`（3） | 5×7 |
| `closet_tiny` | 特殊小贮藏室 | 非独立 `RoomShape` 枚举（特殊 0.5×0.5 布局） | 7×3 |
| `tall` | 两倍高房间 | `ROOMSHAPE_1x2`（4） | 13×14 |
| `tall_tight` | 竖长走廊 | `ROOMSHAPE_IIV`（5） | 5×14 |
| `wide` | 两倍宽房间 | `ROOMSHAPE_2x1`（6） | 26×7 |
| `wide_tight` | 横长走廊 | `ROOMSHAPE_IIH`（7） | 26×3 |
| `large` | 大房间 | `ROOMSHAPE_2x2`（8） | 26×14 |
| `l_tl` | L 形房间（缺左上角） | `ROOMSHAPE_LTL`（9） | 26×14 − 13×7 |
| `l_tr` | L 形房间（缺右上角） | `ROOMSHAPE_LTR`（10） | 26×14 − 13×7 |
| `l_bl` | L 形房间（缺左下角） | `ROOMSHAPE_LBL`（11） | 26×14 − 13×7 |
| `l_br` | L 形房间（缺右下角） | `ROOMSHAPE_LBR`（12） | 26×14 − 13×7 |

说明：

- 引擎 `RoomShape` 只有 12 个值（不含 `closet_tiny`）；`closet_tiny` 是特殊布局的视觉分类（如 Home 两间贮藏室与死亡证明楼层初始房等），不是独立引擎枚举值。
- `floor_outline` 仅描述可见地板区域本身；墙体位于地板轮廓外侧，地板外边界即墙体内边界。L 形房间的 `floor_outline` 为 6 个顶点，可明确表达缺角位置；`floor_box` 仍为整个地板区域的轴对齐包围盒。
- 墙面/地板贴图主题、背景动画、视差、装饰细节不输出。

## 6.2 `doors[]` 门

类型：`array | null`。每个可见门实例单独一条；数组顺序不承载语义；无可见门为 `[]`，整体无法判断为 `null`。

| 字段 | 类型 | 说明 |
|---|---|---|
| `slot` | int \| null | 引擎 `DoorSlot` 槽位 ID（0~7），见下表；无法判断时为 `null` |
| `type` | enum \| null | 基础门视觉/功能类型，见下表；无法判断时为 `null` |
| `state` | enum \| null | 门当前单一主状态，见下表；无法判断时为 `null` |
| `box` | box \| null | 门的可见范围归一化包围盒；无法确定时为 `null` |

### `slot` 枚举（`DoorSlot` 0~7）

| `slot` | 引擎名 | 方向 | 用途 |
|---|---|---|---|
| `0` | `LEFT0` | 左 | 左侧第一门槽 |
| `1` | `UP0` | 上 | 上侧第一门槽 |
| `2` | `RIGHT0` | 右 | 右侧第一门槽 |
| `3` | `DOWN0` | 下 | 下侧第一门槽 |
| `4` | `LEFT1` | 左 | 左侧第二门槽（宽/大/L 形等同侧多门） |
| `5` | `UP1` | 上 | 上侧第二门槽 |
| `6` | `RIGHT1` | 右 | 右侧第二门槽 |
| `7` | `DOWN1` | 下 | 下侧第二门槽 |

### `type` 枚举（基础门类型）

| token | 中文/说明 | 本地资源/引擎依据 |
|---|---|---|
| `normal` | 普通门（含各楼层主题门皮） | `Door_01_NormalDoor.anm2` 及 `backdrops.xml` 中主题普通门贴图 |
| `treasure` | 宝箱房门（含 Devil/Greed 主题变体门皮） | `Door_02_TreasureRoomDoor.anm2`、`Door_02_TreasureRoomDoor_Devil.anm2`、`Door_31_TreasureRoomDoorGreed.anm2` |
| `boss` | 头目房门（小头目房同外观） | `Door_10_BossRoomDoor.anm2` |
| `challenge` | 挑战/伏击房门 | `Door_03_AmbushRoomDoor.anm2`（`ROOM_CHALLENGE=11`） |
| `boss_challenge` | 头目挑战房门 | `Door_09_BossAmbushRoomDoor.anm2` |
| `curse` | 诅咒房门（带刺） | `Door_04_SelfSacrificeRoomDoor.anm2`（`ROOM_CURSE=10`） |
| `sacrifice` | 献祭房门 | `door_00_sacrificeroomdoor.png`（`ROOM_SACRIFICE=13`） |
| `shop` | 商店门 | `door_00_shopdoor.png`（`ROOM_SHOP=2`） |
| `library` | 图书馆门 | `door_13_librarydoor.png`（`ROOM_LIBRARY=12`） |
| `vault` | 宝库门 | `door_02b_chestroomdoor.png`（`ROOM_CHEST=20`） |
| `dice` | 骰子房门 | `door_00_diceroomdoor.png`（`ROOM_DICE=21`） |
| `planetarium` | 星象房门 | `Door_00x_PlanetariumDoor.anm2`（`ROOM_PLANETARIUM=24`） |
| `devil` | 恶魔房门 | `Door_07_DevilRoomDoor.anm2`（`ROOM_DEVIL=14`） |
| `angel` | 天使房门 | `Door_07_HolyRoomDoor.anm2`（`ROOM_ANGEL=15`） |
| `secret` | 隐藏房/超级隐藏房/究极隐藏房的墙洞门 | `Door_08_HoleInWall.anm2` 及主题洞贴图（`ROOM_SECRET=7`、`ROOM_SUPERSECRET=8`、`ROOM_ULTRASECRET=29`） |
| `red` | 红色房间门（含红色贮藏室门） | `door_00_reddoor.png`、`door_closet_red.png`（Red Key 红色房间标记） |
| `mirror` | 镜子世界门（下水道/污水井） | `door_downpour_mirror.anm2`（`ROOM_MIRROR_IDX=-100`） |
| `arcade` | 街机/赌博房门 | `Door_05_ArcadeRoomDoor.anm2`（`ROOM_ARCADE=9`） |
| `house` | 房屋门（含裂纹视觉） | `Door_House.anm2`、`door_house_cracked.png` |
| `hush` | Hush 门 | `door_30_HushDoor.anm2` |
| `moms_heart` | 妈妈的心脏特殊门 | `Door_MomsHeart.anm2` |
| `boss_rush` | 头目车轮战房门 | `Door_15_BossRushDoor.anm2`（`ROOM_BOSSRUSH=17`） |
| `mega_satan` | 超级撒但房门 | `Door_24_MegaSatanDoor.anm2` |
| `downpour_entrance` | 下水道/污水井入口门 | `Door_Downpour.anm2` |
| `mines_entrance` | 矿洞/灰坑入口门 | `Door_Mines.anm2`（另有 `Door_Mines_Planks.anm2` 叠加） |
| `mausoleum_entrance` | 陵墓/炼狱入口门 | `Door_Mausoleum.anm2`、`Door_Mausoleum_Alt.anm2` |
| `mineshaft` | 矿车门（明/暗） | `door_mines_mineshaft_light/dark.anm2`（`ROOM_MINESHAFT_IDX=-101`） |
| `blue_womb` | 蓝色子宫门 | `door_29_doortobluewomb.anm2`（含蓝色变体贴图；`ROOM_BLUE_WOOM_IDX=-8`） |
| `greed_exit` | 贪婪模式出口门 | `Door_32_ExitDoor.anm2`（`ROOM_GREED_EXIT=23`） |

### `state` 枚举（单一主状态）

| token | 说明 | 引擎/视觉依据 |
|---|---|---|
| `open` | 已开启可通行 | `DoorState.STATE_OPEN=2` / `IsOpen()` |
| `closed` | 关闭但未上锁/未被阻挡 | `DoorState.STATE_CLOSED=1` |
| `locked` | 上锁（单锁，需钥匙或对应条件） | `DoorVariant.LOCKED=1`、`LOCKED_KEYFAMILIAR=5` / `IsLocked()` |
| `double_locked` | 双锁门 | `DoorVariant.LOCKED_DOUBLE=2` + `door_16_doublelock.anm2` |
| `cracked` | 裂纹/半裂状态 | `DoorVariant.LOCKED_CRACKED=3`、`DoorState.STATE_HALF_CRACKED=4`、`door_18_crackeddoor.anm2`、房屋门裂纹贴图 |
| `barred` | 木板/栅栏封住 | `DoorVariant.LOCKED_BARRED=4`、`LOCKED_GREED=6` + `door_17_bardoor.anm2` |
| `chained` | 被铁链锁住（单链） | `DoorState.STATE_ONE_CHAIN=3` / 铁链视觉 |
| `blocked` | 封死/不可正常开启 | `IsBusted()` 或特殊阻挡 |
| `null` | 无法判断 | 状态不明或被遮挡/过渡帧 |

说明：

- 门类型多且同房间内通常稳定，但本协议为单帧自包含输出，所有门直接输出当前 `type` 与 `state`；不使用 `*_change` 变化状态或跨帧缓存。
- `type` 与 `state` 分离：锁定、双锁、裂纹、木栏、铁链属于 `state` 或叠加视觉，不再新增 `locked`、`double_locked`、`boarded` 等 type 值。
- 宽房间/大房间/L 形房间同侧可有多扇门时，用 `slot` 区分实例（如 `UP0`/`UP1`）；每扇可见门单独输出，不合并。
- `ROOM_SECRET` 等隐藏门未显现时不输出；已炸开显现为墙洞时按 `secret` 输出。
- `STATE_INIT` 等无法从画面确认开/关的情况输出 `state=null`，不凭默认值猜测。
- 楼层主题普通门（如 `door_01_burningbasement`、`door_01_corpsedoor`、`door_01_bluewombdoor` 等）统一归入 `normal`；不输出楼层主题。

## 6.3 `entrances[]` 楼层与特殊出入口

类型：`array | null`。每个可见入口实例单独一条；数组顺序不承载语义；无入口为 `[]`，整体无法判断为 `null`。

| 字段 | 类型 | 说明 |
|---|---|---|
| `type` | enum \| null | `downstairs`=无梯子的下层入口（通常进入下一楼层，`corpse_big` 为进入 Mother 战场的非下一楼层例外）；`crawlspace`=带楼梯/梯子的地下室入口（进入 Crawl Space 夹层，`shape` 固定 `ladder`）；无法判断时为 `null` |
| `shape` | enum \| null | 入口视觉形状，见下表；无法判断时为 `null` |
| `box` | box \| null | 入口的可见范围归一化包围盒（如天堂光束的纵向范围、活板门轮廓等）；无法确定时为 `null` |
| `center` | point \| null | 入口可见中心点/交互中心 `{x,y}`；无法确定时为 `null` |

### `shape` 枚举与类型兼容

| `shape` | 适用 `type` | 中文/用途 | 引擎/资源依据 |
|---|---|---|---|
| `standard` | `downstairs` | 普通活板门 | `GRID_TRAPDOOR=17`；`Door_11_TrapDoor.anm2` |
| `wombhole` | `downstairs` | 红色血肉子宫洞（通往 Womb） | `GRID_TRAPDOOR=17`；`Door_11_Wombhole.anm2` + `door_11_wombhole.png` |
| `wombhole_blue` | `downstairs` | 蓝色子宫洞（通往 ??? / Blue Womb） | `GRID_TRAPDOOR=17`；`Door_11_Wombhole.anm2` + `door_11_wombhole_blue.png`（`ROOM_BLUE_WOOM_IDX=-8` 入口室） |
| `corpsehole` | `downstairs` | 腐尸洞（Corpse I；Mausoleum/Gehenna II 后 Corpse 入口） | `GRID_TRAPDOOR=17`；`Door_11_Wombhole.anm2` + `door_11_corpsehole.png` |
| `downpour` | `downstairs` | Secret Exit 下水道活板门 | `GRID_TRAPDOOR=17`；`trapdoor_downpour.anm2`（`ROOM_SECRET_EXIT=27` subtype 1） |
| `mines` | `downstairs` | Secret Exit 矿洞活板门 | `GRID_TRAPDOOR=17`；`trapdoor_mines.anm2`（subtype 2，另生成 Trap Door Cover 1000.139） |
| `mausoleum` | `downstairs` | Secret Exit 陵墓活板门 | `GRID_TRAPDOOR=17`；`trapdoor_mausoleum.anm2`（subtype 3） |
| `void_portal` | `downstairs` | 虚空入口传送门（Gateway to The Void） | `GRID_TRAPDOOR=17` variant=1；`VoidTrapdoor.anm2`（`ROOM_THE_VOID_IDX=-9` 等） |
| `light_beam` | `downstairs` | 天堂光束（通往 Cathedral） | `EntityEffect 1000` variant `39`（`HEAVEN_LIGHT_DOOR`）；`1000.039_Heaven Door.anm2` |
| `corpse_big` | `downstairs` | Corpse II Mother Boss 房中央大洞（落入 Mother 战场，非下一楼层） | `GRID_TRAPDOOR=17`；`trapdoor_corpse_big.anm2`（RoomType 5 + subtype 88） |
| `ladder` | `crawlspace` | 地下室梯子/楼梯入口（进入 Crawl Space 夹层） | `GRID_STAIRS=18`；进入 `RoomType.ROOM_DUNGEON=16` / `ROOM_DUNGEON_IDX=-4` |

说明：

- 一个房间可同时出现多个入口，每个可见实例分别输出，不合并。
- `type=downstairs` 时 `shape` 只能是前 10 种（或 `null`）；`type=crawlspace` 时 `shape` 只能为 `ladder`（或 `null`）。
- 入口不放入第 7 类障碍物；`light_beam` 属于第 6 类入口而非第 8 类效果；入口只输出类型、形状、范围与中心点，不输出来源、楼层背景主题或目的地房间类型。

```json
{
  "type": "downstairs",
  "shape": "standard",
  "box": {
    "x_min": 0.43,
    "y_min": 0.52,
    "x_max": 0.57,
    "y_max": 0.68
  },
  "center": { "x": 0.50, "y": 0.60 }
}
```

## 6.4 `room_type_id` 房间类型

类型：`integer | null`。对应本地 `enums.lua` 的 `RoomType` 整型 ID；仅允许下表 27 个可用值或 `null`。`0=NULL` 以及未使用的 `25=ROOM_TELEPORTER`、`26=ROOM_TELEPORTER_EXIT` 不输出。

| `room_type_id` | 引擎枚举 | 中文/说明 |
|---|---|---|
| `1` | `ROOM_DEFAULT` | 普通房间 |
| `2` | `ROOM_SHOP` | 商店 |
| `3` | `ROOM_ERROR` | 错误房 |
| `4` | `ROOM_TREASURE` | 宝箱房 |
| `5` | `ROOM_BOSS` | 头目房 / Boss 房 |
| `6` | `ROOM_MINIBOSS` | 小头目房 |
| `7` | `ROOM_SECRET` | 隐藏房 |
| `8` | `ROOM_SUPERSECRET` | 超级隐藏房 |
| `9` | `ROOM_ARCADE` | 游戏厅 / 赌博房（Arcade） |
| `10` | `ROOM_CURSE` | 诅咒房 |
| `11` | `ROOM_CHALLENGE` | 挑战房（引擎/debug 名 Ambush） |
| `12` | `ROOM_LIBRARY` | 图书馆 |
| `13` | `ROOM_SACRIFICE` | 献祭房 |
| `14` | `ROOM_DEVIL` | 恶魔房 |
| `15` | `ROOM_ANGEL` | 天使房 |
| `16` | `ROOM_DUNGEON` | 夹层 / Crawl Space（Dungeon） |
| `17` | `ROOM_BOSSRUSH` | 头目车轮战房（Boss Rush） |
| `18` | `ROOM_ISAACS` | 以撒的房间（Isaac's Room；Home 卧室地毯相关上下文） |
| `19` | `ROOM_BARREN` | 荒芜房间（Barren Room；Home 脏/荒芜卧室地毯相关上下文） |
| `20` | `ROOM_CHEST` | 宝库（Vault / Chest，非 4 号宝箱房） |
| `21` | `ROOM_DICE` | 骰子房 |
| `22` | `ROOM_BLACK_MARKET` | 黑市 |
| `23` | `ROOM_GREED_EXIT` | 贪婪模式出口房 |
| `24` | `ROOM_PLANETARIUM` | 星象房 |
| `27` | `ROOM_SECRET_EXIT` | 秘密出口房（通往下水道/矿洞/陵墓的活板门房间） |
| `28` | `ROOM_BLUE` | 蓝色房间（Blue；Blue Key 相关特殊房间） |
| `29` | `ROOM_ULTRASECRET` | 究极隐藏房（Red secret rooms） |

说明：

- 房间类型是房间级标签，不替代门、入口、场景物件等实例识别；不输出背景主题/贴图风格。
- 视觉无法可靠确定的房间类型输出 `null`；不得以默认值 `1` 猜测。
- `ROOM_TREASURE=4`（宝箱房）与 `ROOM_CHEST=20`（宝库/Vault）是不同房间类型，分别对应不同门类型与内容。

## 6.5 `functional_decorations[]` 功能性固定环境装饰

类型：`array | null`。仅输出会影响游戏机制或被破坏后改变场景的固定装饰/地面标记；每个可见实例单独一条；数组顺序不承载语义；无此类装饰为 `[]`，整体无法判断为 `null`。

| 字段 | 类型 | 说明 |
|---|---|---|
| `kind` | enum \| null | 功能装饰类型，见下表；无法判断时为 `null` |
| `box` | box \| null | 该装饰/地面标记的可见范围归一化包围盒；无法确定时为 `null` |
| `dice_pips` | int \| null | 骰子房地面点数 `1~6`；仅 `kind=dice_floor` 时可非 `null`；其他类型固定为 `null`；无法判断为 `null` |

### `kind` 枚举

| token | 中文/机制 | 引擎/资源依据 |
|---|---|---|
| `clean_bedroom_carpet` | 干净卧室地毯；破坏后在下方生成通往夹层的梯子入口 | `Effect 1000` variant `74`（`ISAACS_CARPET`）subtype `0`，默认贴图 `gfx/Effects/IsaacCarpet.png`；RoomType `18`（`ROOM_ISAACS`）；炸开后生成 `GRID_STAIRS=18`（Crawl Space 梯子） |
| `dirty_bedroom_carpet` | 肮脏/荒芜卧室地毯；破坏后在下方生成活板门入口 | 同 `Effect 1000` variant `74` subtype `0`，RoomType `19`（`ROOM_BARREN`）时使用 `gfx/Effects/IsaacCarpet_Barren.png`；满足房间上下文条件时炸开生成 `GRID_TRAPDOOR=17` 活板门 |
| `dice_floor` | 骰子房地面点数/踩踏触发区域 | `Effect 1000` variant `76`（`DICE_FLOOR`）；subtype `0~5` 对应动画 `1~6`，即 `dice_pips` `1~6`；RoomType `21`（`ROOM_DICE`） |

说明：

- 卧室地毯的所在房间上下文由 `room_type_id`（18/19）表达，不在地毯条目中重复输出。
- 骰子房地面点数 `1~6` 对应六种骰子房效果；`dice_pips=null` 表示检测到骰子房地面但点数无法识别。
- **纯装饰地毯不输出**：`1000.074.001_moms carpet.anm2`（`carpet_momsroom.png`，subtype 1）与 `1000.074.002_living room carpet.anm2`（`carpet_livingroom.png`，subtype 2）在反编译炸弹交互逻辑中不参与炸开生成入口，属于纯视觉装饰，不纳入本类。涂鸦、草坪、骷髅、花纹、污渍、墙面绘画等纯装饰同样不输出。

```json
{
  "kind": "dice_floor",
  "box": {
    "x_min": 0.40,
    "y_min": 0.40,
    "x_max": 0.60,
    "y_max": 0.62
  },
  "dice_pips": 3
}
```

## 6.6 `water_current_direction` 房间级定向水流

类型：`enum | null`，作为房间整体属性输出一个值；不再作为第 8 类环境效果条目。

| `water_current_direction` | 中文/含义 |
|---|---|
| `none` | 确认房间无定向水流 |
| `up` | 确认有定向水流，推动方向向上 |
| `down` | 确认有定向水流，推动方向向下 |
| `left` | 确认有定向水流，推动方向向左 |
| `right` | 确认有定向水流，推动方向向右 |
| `up_left` | 确认有定向水流，推动方向向左上 |
| `up_right` | 确认有定向水流，推动方向向右上 |
| `down_left` | 确认有定向水流，推动方向向左下 |
| `down_right` | 确认有定向水流，推动方向向右下 |
| `null` | 无法判断是否存在定向水流，或存在但无法判断推动方向 |

说明：

- 主要出现于 **Dross**（污水层）部分房间：墙壁格栅持续喷出强水流，将 Isaac、敌人/实体及掉落物推向同一方向（通常朝向格栅对侧墙面）；逆流会降低移动速度、顺流会加快移动。方向 token 表示**推动方向**（水流由格栅流向对侧的方向）。
- 本地依据：`Room:GetWaterCurrent()` 返回当前房间的水流向量（无水流时为零向量）；说明见本地 Lua API 及 `Dross` wiki 描述。
- 普通房间水面/静态积水、倒影、雨滴、水花、涟漪不构成定向水流；不得据普通背景水流纹理判为存在定向水流。无法确认房间是否有定向水流或方向未知时输出 `null`，确认无水流输出 `none`。
- 每个房间只有一个房间级值，不按多股水柱拆成多条，也不设置空间 `box` 或来源；不在第 8 类 `combat_effects.environmental_effects` 中重复输出。

## Schema 约束

- `room` 为 `object | null`（顶层字段本身允许 `null`），`additionalProperties: false`，必须包含 `shape`、`floor_box`、`floor_outline`、`doors`、`entrances`、`room_type_id`、`functional_decorations`、`water_current_direction`。
- `shape` 仅允许 13 种形状 token 或 `null`；`floor_box` 复用顶层 `box` 定义；`floor_outline` 为 `null` 或至少 3 个具体归一化顶点的数组。
- `doors[]` 每项必须包含 `slot`、`type`、`state`、`box`；`slot` 枚举为 `0~7` 及 `null`；`type` 枚举为 29 种门类型及 `null`；`state` 枚举为 8 种状态及 `null`。
- `entrances[]` 每项必须包含 `type`、`shape`、`box`、`center`；`type` 为 `downstairs`/`crawlspace`/`null`；`downstairs` 不可配 `ladder`，`crawlspace` 只能配 `ladder` 或 `null`；`center` 复用顶层 `point` 定义。
- `room_type_id` 为 `1~24`、`27~29` 或 `null`。
- `functional_decorations[]` 每项必须包含 `kind`、`box`、`dice_pips`；`kind` 为 3 种功能性装饰或 `null`；只有 `kind=dice_floor` 时 `dice_pips` 可非 `null`（`1~6`），地毯类型固定为 `null`。
- `water_current_direction` 枚举为 `none`、8 个方向（`up`/`down`/`left`/`right`/`up_left`/`up_right`/`down_left`/`down_right`）或 `null`；`none` 与方向值互斥。 
- `box`、`point` 复用顶层通用定义：存在时边界/坐标必须为 `[0,1]` 内具体数值；无法确定时为 `null`。
- 所有由识别得到的字段均允许 `null`；不能以默认值替代识别失败或无法判断。
