# 单情况清单 catalog

从本地游戏数据自动生成 schema v0.9 的单情况清单 `cases.json`，并提供统计与覆盖校验。

- 实现：`dataset/catalog/`
  - `sources.py`：解析 `runs/game/resources/scripts/enums.lua`，并从本地游戏资源包提取/缓存 `items.xml`、`players.xml`、`pocketitems.xml`、`challenges.xml`、`entities2.xml`
  - `catalog_config.json`：固定元数据配置（分组、差异维度、前置条件、房间形状映射、敌人/子弹原型、HUD/血量状态定义、入口形状与触发上下文、可交互实体类型映射、待确认项）
  - `constraints.json`：合法配对表与非法组合约束配置；`constraints.py` 仅负责加载配置
  - `builder.py`：生成 `cases.json`
  - `coverage.py`：结构校验、schema 枚举覆盖、文档交叉核对
  - `cli.py`：`generate` / `validate` / `stats`
- 默认产物（`runs/` 已忽略）：
  - `runs/dataset/cases.json`
  - `runs/dataset/catalog_report.json`
  - `runs/dataset/_cache/game_data/`（提取缓存的 XML 源文件，只需生成一次）

## 命令

```bash
# 生成 cases.json 与覆盖报告
uv run python -m dataset.catalog generate

# 校验结构、枚举覆盖；--check-rebuild 重新生成并逐项比较
uv run python -m dataset.catalog validate --check-rebuild

# 查看统计
uv run python -m dataset.catalog stats
```

## 清单结构

`cases.json` 顶层字段：

- `schema_version = "0.9"`、`game_version = "1.7.9b"`、`protocol_version = "isaacvision.catalog/1"`
- `source_data_counts`、`source_manifest`：本地游戏数据计数与源文件 SHA-256（`enums.lua`、各 XML、schema、`docs/model_output.md`）
- `counts`：总数、按 `category`/`group`/`G` 统计
- `tier_descriptions`：`G=60/40/24` 三档说明
- `constraints`：全局约束字典（非法组合/合法配对规则/排除原因）
- `cases`：单情况列表（按 `case_id` 排序）
- `exclusions`：不作为真值 case 的 schema 枚举值及本地游戏数据占位定义，带明确原因
- `pending`：待实机/后续步骤确认的点

每个 case 字段：

- `case_id`：唯一标识（如 `pedestal_item:1`、`held_item:trinket:1`、`pickup:heart:red_heart`、`health_heart:red:full`）
- `category` / `group` / `G`：类别、分组、难度档位
- `target_value` / `target`：目标值及结构化目标信息（字段位置、枚举名、显示上下文相关信息）
- `display_context`：画面显示上下文
- `preconditions`：生成前置条件标签
- `variations`：合法差异维度（角色/楼层/房间模板/位置/HUD/复杂度等）
- `constraints`：引用的全局约束 ID
- `source`：权威本地数据或 schema/文档来源

## 当前 v1.7.9b 计数

- 总 cases：**1907**
  - 难身份类 `G=60`：**1483**
    - `pedestal_item`: 717 个有效收藏品
    - `active_item_hud`: 168 个有效主动道具
    - `held_item`: 299 个身份（188 饰品 + 69 卡牌 + 28 符文/魂石 + 14 药丸颜色）
    - `ground_pickup`: 299 个身份（同上，按地面拾取显示上下文独立）
  - 默认类 `G=40`：**398**
    - pickups 普通 `category×subtype` 39、chests 13、obstacles 45、doors type 33/state 6、health hearts 16/health states 4、active slots 5/charge modes 3、held multi-slot 4、HUD states 9、bullet geometry 4、enemy prototypes 7、enemy states 2、入口类型/形状 11（10 种 `downstairs` 形状 + 1 个 `crawlspace`/`ladder`）、可交互实体类型 18（`EntityType.ENTITY_SLOT=6` 全部 Variant 1~18）、角色跟班类型 179
  - 简单低方差类 `G=24`：**26**
    - room shapes 13、game states 5、door sides 4、bullet pierce 4
- schema 内联枚举值覆盖：**258/258**（入口从 `obstacles` 迁移为 `room.entrances` 直接类型并新增 `shape` 枚举；新增 `interactables[].type` 18 个可交互实体类型枚举；其他枚举全部覆盖）
- `docs/model_output.md` 交叉核对值：**254/254**
- pending：5 项（门/障碍物映射校准、big_chest/giga_bombs/poop_count 外观、Duality 符号、隐藏口袋主动道具 715）

## 排除与约束口径

- `unknown`、`other` 等兜底值不作为真值 case；`null` 身份占位不作为独立目标值。
- `*_change` 时序状态由步骤 6 变化对配置覆盖，不枚举为静态单帧 case。
- 隐藏定义：`items.xml` 中 4 个 `hidden="true"` 收藏品（59/656/714/715）与废弃饰品 47 列入排除；`PillEffect` 50 个效果不是画面外观身份，药丸身份使用 `PillColor` 1~14。
- 非法组合通过 `constraints` 约束，并在校验时检查：heart type×fill 合法矩阵、pickup category×subtype 合法矩阵、found HUD/duality 的 null 规则、active slot/charge_mode 规则、bullet pierce/bbox 规则、敌人 charmed 布尔状态规则、入口类型/形状映射规则（`downstairs` 仅取 10 种下层形状，`crawlspace` 固定 `ladder`）、可交互实体 type/变体映射与类别边界规则等。
- 下层入口按 `room.entrances[].type + shape` 的直接识别 case 计入 `G=40`，共 11 个：
  - `entrance:downstairs:standard`（普通活板门，`Door_11_TrapDoor`）
  - `entrance:downstairs:wombhole`（红色 Wombhole，通往 Womb）
  - `entrance:downstairs:wombhole_blue`（蓝色 Wombhole，ROOM_BLUE_WOOM_IDX=-8 入口室→???）
  - `entrance:downstairs:corpsehole`（Corpsehole，Corpse I / Mausoleum·Gehenna II 击败 Mom's Heart 后的 Corpse 入口）
  - `entrance:downstairs:downpour` / `mines` / `mausoleum`（ROOM_SECRET_EXIT 子类型 1/2/3 的 Secret Exit 活板门）
  - `entrance:downstairs:void_portal`（VoidTrapdoor，Void 入口传送门，`GRID_TRAPDOOR` variant=1）
  - `entrance:downstairs:light_beam`（天堂光束，EntityEffect 1000.39 `HEAVEN_LIGHT_DOOR`，通往 Cathedral）
  - `entrance:downstairs:corpse_big`（Corpse II Mother Boss 房中央大洞，`trapdoor_corpse_big`；唯一不进入下一楼层的例外形状）
  - `entrance:crawlspace:ladder`（带楼梯/梯子的地下室入口，`GRID_STAIRS=18`，进入 Crawl Space `ROOM_DUNGEON=16` / `ROOM_DUNGEON_IDX=-4`）
- 入口 case 不再属于 `obstacles[].type`（旧的 `trapdoor`/`stairs`/`crawlspace_hatch` 已移除），因此障碍物类型 case 从 48 个调整为 45 个；`corpse_big` 和 `light_beam` 已按用户要求纳入形状覆盖。
- 非障碍可交互实体（机器/乞丐/猜壳与抓娃娃小游戏等）按 `interactables[].type` 的直接识别 case 计入 `G=40`，共 18 个，对应本地 v1.7.9b `entities2.xml` 中 `EntityType.ENTITY_SLOT=6` 的全部 Variant 1~18：
  - `interactable:slot_machine`（老虎机，6.1）、`interactable:blood_donation_machine`（献血机，6.2）、`interactable:fortune_telling_machine`（算命机，6.3）、`interactable:beggar`（普通乞丐，6.4）、`interactable:devil_beggar`（恶魔乞丐，6.5）、`interactable:shell_game`（壳牌游戏，6.6）、`interactable:key_master`（钥匙大师，6.7）、`interactable:donation_machine`（捐款机/存款机，6.8）、`interactable:bomb_bum`（炸弹乞丐，6.9）、`interactable:shop_restock_machine`（商店补货机，6.10）、`interactable:greed_donation_machine`（Greed 捐款机，6.11）、`interactable:moms_dressing_table`（妈妈的梳妆台，6.12）、`interactable:battery_bum`（电池乞丐，6.13）、`interactable:isaac_secret`（隐藏以撒 Isaac (secret)，6.14）、`interactable:hell_game`（地狱游戏，6.15）、`interactable:crane_game`（抓娃娃机，6.16）、`interactable:confessional`（告解室，6.17）、`interactable:rotten_beggar`（腐烂乞丐，6.18）。
  - `interactable_types` 配置与 schema `interactables[].type` 枚举集合及 `entities2.xml` 本地 EntityType 6 变体/名称/动画逐一校验一致；每个 case 的 `target` 记录 `entity_type_enum=ENTITY_SLOT`、`variant`、`xml_name`、`anm2path`、机制说明、合法生成上下文与 wiki 页面引用。
  - 类别边界：`interactables` 不重复进入 `enemies`/`obstacles`/`pickups`/`pedestal_items`/`chests`/`room.entrances`；Crane Game 内部展示的奖品在仍位于机器内时不单独作为 `pedestal_items`；被破坏/消耗后从数组移除。`isaac_secret` 为本地 `entities2.xml` 保留的隐藏特殊变体（wiki 无独立玩法页），为覆盖 EntityType 6 全变体保留；Repentance+ 的 Revive Machine（variant 19）不在 v1.7.9b 目标范围。
- 敌人仅覆盖 7 个检测视觉原型，碰撞箱输出归一化轴对齐矩形 `hitbox`（`x_min/y_min/x_max/y_max`），不使用固定大小档位枚举；水迹不区分颜色/类型/来源，只输出可见范围中心点与归一化包围盒，不建类别 case；角色跟班按 `entities2.xml` 中 `id=3` 的 `EntityFamiliar` 定义枚举全部 179 个 Variant/SubType 类型（168 个不同 Variant），用于生成数据覆盖，但模型输出只给位置 `x/y`，不区分跟班类型。
- 房间形状的门数量/方向配置作为每种形状必须覆盖的结构条件，不单独编号 case。
