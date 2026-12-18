# 只读 observer mod 与状态导出格式

本文件描述 `dataset/observer_mod/` 的只读运行时状态导出器、日志传输协议、JSON 结构，以及截图与状态帧的对齐接口。

- 协议：`isaacvision.observer/1`
- 目标模型输出：`schema_version = 0.9`（`schema/model_output.schema.json`）
- 状态导出 JSON Schema：`schema/observer_state.schema.json`
- 实现：`dataset/observer_mod/main.lua`、`dataset/observer/`（CLI 与工具包：`transport.py`、`validation.py`、`align.py`、`replay.py`、`cli.py`）
- 导出样例：`docs/examples/observer/observer_state_sample.json`、`docs/examples/observer/observer_alignment_sample.json`

## 1. 日志分块传输协议

游戏沙箱移除了 Lua 的 `io`/`os` 库，mod 不能直接写文件，因此通过 `Isaac.DebugString` 把快照写入游戏 `log.txt`，由宿主侧 `dataset/observer/transport.py` 收集并重组。

每帧导出会拆成多条独立日志行（单行长度限制在 ~2 KB，避免引擎约 10 KB 的行截断）：

```text
[INFO] - Lua Debug: IVOBS|1|<session>|<seq>|<frame>|<chunk_index>|<chunk_count>|<total_len>|<checksum>|<chunk_data>
```

字段说明：

| 字段 | 说明 |
|---|---|
| `IVOBS` | 固定行标记，收集器忽略其它日志行 |
| `1` | 传输协议版本 |
| `session` | 游戏进程会话 ID（mod 加载时的 `Isaac.GetTime()`），用于区分同一日志里的多次启动 |
| `seq` | 快照序号，同一 session 内从 1 递增 |
| `frame` | 快照对应的 `Game():GetFrameCount()` |
| `chunk_index` / `chunk_count` | 当前块序号（从 1 开始）/ 总块数 |
| `total_len` | 完整 JSON 字节长度 |
| `checksum` | 对完整 JSON 做的 32 位滚动校验（`c = (c * 33 + byte) mod 2^32`） |
| `chunk_data` | JSON 子串（JSON 内所有非 ASCII 字符均转义为 `\u00XX`，不会出现换行） |

mod 在 `MC_POST_UPDATE` 中按 `export_interval_frames = 30`（约 0.5 秒 @60fps）导出周期快照；进入游戏、遇到 `MC_POST_NEW_ROOM` / `MC_POST_NEW_LEVEL` / `MC_POST_GAME_STARTED` 时会在下一次 update 立即导出一次。

收集示例：

```bash
# 从指定实例的 log.txt 持续收集，直到拿到 3 个快照或超时
uv run python -m dataset.observer collect \
  --instance demo --from-end --timeout 10 --min-snapshots 3 --out runs/observer_out

# 或手动指定 log.txt
uv run python -m dataset.observer collect \
  --log "runs/instances/demo/prefix/drive_c/users/root/Documents/My Games/Binding of Isaac Repentance/log.txt" \
  --out runs/observer_out
```

收集产物：`observer_session<session>_seq<seq>_frame<frame>.json` 单快照文件 + `index.json`（会话、快照列表、收集错误）。

## 2. 快照 JSON 结构

顶层字段（完整约束见 `schema/observer_state.schema.json`）：

| 字段 | 说明 |
|---|---|
| `proto` | 固定 `"isaacvision.observer/1"` |
| `mod_version` / `schema_target` | mod 版本 / 目标模型输出 schema `"0.9"` |
| `session`, `export_seq`, `export_reason` | 会话 ID、快照序号、导出原因（`game_started` / `new_room` / `new_level` / `periodic`） |
| `frame`, `isaac_frame`, `room_frame` | `Game():GetFrameCount()` / `Isaac.GetFrameCount()` / `Room:GetFrameCount()` |
| `time_ms` | `Isaac.GetTime()` 毫秒时间戳（单调时钟，用于时间对齐） |
| `config` | observer 当前导出间隔与分块配置 |
| `game` | 原始 `game_state` 相关运行时信息：暂停、楼层 `stage`/`stage_type`、`room_index`、`curses`、`greed_mode`、`victory_lap`、`devil_room_deals` 等 |
| `screen` | 投影参数与 HUD 配置：逻辑画面、点缩放（480p 实例为 `427×240`、`point_scale=2`、像素 `854×480`）、`found_hud`、`hud_offset`、渲染表面偏移等 |
| `room` | 房间形状/类型、网格尺寸、房间边界投影、房间描述符、`devil_chance`/`angel_chance`/`planetarium_chance`、`doors[]`、`grid_entities[]` |
| `players[]` | 玩家实体 + 血量/资源/原始属性/主动道具 4 槽/饰品/卡牌药丸槽位等 |
| `entities[]` | 房间内非玩家实体原始状态：敌人/NPC、拾取物、宝箱、眼泪、敌方弹幕、激光、刀、炸弹、跟班、特效（含地面水迹）等 |
| `warnings[]` | 单个对象导出失败时的错误信息（正常应为空） |

### 2.1 坐标与投影

每个带位置的对象都导出 `position` 几何对象：

```json
{
  "world_x": 320, "world_y": 380,
  "screen_x": 213.5, "screen_y": 185,
  "x": 0.5, "y": 0.7708, "on_screen": true
}
```

- `world_x/world_y`：引擎世界坐标。
- `screen_x/screen_y`：`Isaac.WorldToScreen(world)` 返回的逻辑屏幕坐标（本环境为 `427×240`）。
- `x/y`：`screen_x / logical_width`、`screen_y / logical_height`，即相对整张画面的归一化坐标。
- `on_screen`：位置投影是否落在逻辑画面内。
- 实测引擎实体 `Position` 是实体脚底/锚点（如玩家 `(320,380)` 投影到像素 `(427,370)`，与截图中角色底部一致）；因此同时导出 `size`、`size_multi`、`sprite_offset`、`sprite_scale`、`sprite_rotation`、`position_offset` 等几何信息，供后续标签映射计算可见中心/包围盒与遮挡过滤。
- `screen` 中同时给出 `render_surface_top_left`、`render_scroll_offset`、`hud_offset`、`point_scale`，便于校准不同房间形状/HUD 偏移的投影。

### 2.2 玩家（`players[]`）

`players[]` 中每项是实体字段（`position`、`velocity`、`ptr_hash`、`type/variant/subtype` 等）加 `player` 子对象：

- `health`：引擎原始半心计数与特殊心状态：`hearts`、`max_hearts`、`soul_hearts`、`black_hearts`、`eternal_hearts`、`golden_hearts`、`bone_hearts`、`rotten_hearts`、`broken_hearts`、`jar_hearts`、`effective_max_hearts`、`heart_limit`、`has_curse_mist_effect`。
- `resources`：`coins`、`bombs`、`keys`、`golden_key`、`golden_bomb`、`giga_bombs`、`soul_charges`、`blood_charges`、`effective_soul_charges`、`effective_blood_charges`、`poop_mana`、`max_poop_mana`、`poop_spell`。
- `stats_raw`：原始角色属性：`move_speed`、`fire_delay`、`max_fire_delay`、`damage`、`tear_range`、`shot_speed`、`luck`、`tear_height`、`tear_falling_speed`、`tear_falling_acceleration`、`tear_range_modifier`、`tear_poison_damage`、`can_fly`、`tear_color`、`laser_color`。Found HUD 显示口径转换在标签映射阶段处理；`screen.found_hud` 记录 Found HUD 开关。
- `active_items`：固定 4 个槽位（`primary` / `secondary` / `pocket` / `pocket_single_use`，对应 `ActiveSlot` 0~3），包含 `item_id`、`charge`、`sub_charge`、`battery_charge`、`needs_charge`，以及可用时从 `ItemConfig` 读取的 `max_charges`、`max_cooldown`、`special`、`charge_type`、`achievement_id`、`name`。
- `trinkets`：按饰品位 `slot` 导出 `trinket_type` 与 `multiplier`。
- `pocket_slots`：按口袋槽位导出 `card`（Card 枚举 ID）与 `pill_color`（PillColor 枚举 ID）、`pill_effect`、`pill_identified`。
- `has_duality`：`HasCollectible(498)`（Duality）布尔提示；`game.curses` 中保留诅咒位标记（含 Curse of the Unknown）。

### 2.3 房间、门与网格实体

`room` 包括：

- `shape`、`type`、`backdrop`、`config_stage`、`grid_width`/`grid_height`/`grid_size`；
- `top_left`、`bottom_right`、`center` 投影几何；
- `descriptor`：当前 `RoomDescriptor` 原始字段（`grid_index`、`display_flags`、`visited_count`、`clear`、`poop_count`、`pits_count`、种子、暗室距离等），并附带只读的 `RoomDescriptor.Data` 配置字段 `config_type`/`config_variant`/`config_subtype`/`config_name`（用于区分 Secret Exit 子类型 `1/2/3`、Corpse II Mother Boss 房 `subtype=88` 等入口形状上下文）；
- `doors[]`：遍历 `DoorSlot` 0~7 的 `room:GetDoor(slot)`，包含 `slot`、`slot_name`、`side`、`position`、`grid_index`、`variant`、`state`、`previous_state`/`previous_variant`、`target_room_index`、`target_room_type`、`current_room_type`、`locked`、`busted`、`is_open`、`extra_visible`、门动画名与 `save_state`。注意引擎会返回隐藏门（如未发现的隐藏房/暗门），标签阶段需按游戏可见性规则过滤；
- `grid_entities[]`：`room:GetGridEntity(idx)` 中除空项与墙（`GRID_WALL=15`，可用配置打开）外的网格实体，包含 `grid_index`、`type`、`variant`、`position`、`grid_collision`、`save_state`（`state`、`var_data`、种子等）以及只读动画路径提示 `sprite_file`（`GridEntity:GetSprite():GetFilename()`）。岩石/大便/地刺/坑/TNT/压力板/传送点/雕像/铁轨等障碍物由该原始字段在标签阶段映射；其中 `GRID_TRAPDOOR=17` 映射为 `room.entrances` 的不同形状下层入口，`GRID_STAIRS=18` 映射为 `type=crawlspace`、`shape=ladder` 的地下室入口（入口均不进入 `obstacles`）。

`room.devil_chance` / `room.angel_chance` / `room.planetarium_chance` 是引擎 API 原始返回值，标签阶段按 HUD 显示口径与 Duality 规则映射。

### 2.4 实体（`entities[]`）

导出除玩家外的全部 `Isaac.GetRoomEntities()` 结果。每个实体都有通用字段：

- 身份/类型：`ptr_hash`、`index`、`type`、`variant`、`subtype`、`kind`、`spawner_type`、`spawner_variant`、`spawn_grid_index`；
- 几何：`position` 投影、`velocity`、`size`、`size_multi`、`position_offset`、`sprite_offset`、`sprite_scale`、`sprite_rotation`、`flip_x`、`render_z_offset`、`depth_offset`；
- 可见/状态：`visible`、`is_visible`、`dead`、`exists`、`is_enemy`、`is_active_enemy`、`is_charmed`、`is_friendly`、`is_boss`、`is_invincible`、`is_flying`、`has_full_health`、`hit_points`、`max_hit_points`、`collision_damage`、`entity_flags`、`grid_collision_class`、`entity_collision_class`、种子、颜色等；
- `kind` 为原始分类提示（`pickup` / `tear` / `projectile` / `laser` / `knife` / `effect` / `enemy` / `npc` / `interactable` / `familiar` / `bomb` / `other`），用于快速索引；精确映射由标签阶段的类型/变体表决定。其中 `interactable` 专用于 `EntityType.ENTITY_SLOT=6` 的可交互机器/乞丐/小游戏实体。

按类型附加子对象：

| 类型 | 附加字段 |
|---|---|
| `pickup`（EntityType=5） | `pickup`: `is_shop_item`、`coin_value`、`price`、`shop_item_id`、`theres_options_pickup`、`charge`、`timeout`、`touched`、`wait`、`auto_update_price`、`state` |
| 敌人/NPC（EntityType 10~999） | `npc`: `boss_id`、`champion_color_idx`、`boss_color_idx`、`is_champion`、`scale`、`state`、`state_frame`、`group_idx`、`projectile_cooldown`、`projectile_delay`、`can_shut_doors`、`v1`/`v2`、`i1`/`i2` |
| `tear`（EntityType=2） | `tear`: `tear_flags`、`height`、`falling_speed`、`falling_acceleration`、`scale`、`rotation`、`homing_friction`、`base_scale`、`wait_frames`、`base_damage`、`knocked_back`、`bounced`、`stick_timer`、`tear_index`、`parent_offset` |
| `projectile`（EntityType=9） | `projectile`: `projectile_flags`、`change_flags`、`damage`、`scale`、`height`、`falling_speed`、`falling_acceleration`、`homing_strength`、`curving_strength`、`acceleration`、`change_velocity`、`change_timeout`、`wiggle_frame_offset` |
| `laser`（EntityType=7） | `laser`: `tear_flags`、`angle`、`angle_degrees`、`radius`、`laser_length`、`max_distance`、`timeout`、`first_update`、`sample_laser`、`shrink`、`one_hit`、`grid_hit`、`is_active_rotating`、`start_angle_degrees`、`last_angle_degrees`、`curve_strength`、`rotation_delay`、`rotation_degrees`、`rotation_spd`、`homing_type`、`parent_offset`、`endpoint` 投影、`is_circle_laser` |
| `knife`（EntityType=8） | `knife`: `tear_flags`、`rotation`、`rotation_offset`、`scale`、`max_distance`、`charge`、`is_flying`、`path_offset`、`path_follow_speed`、`knife_distance`、`knife_velocity` |
| `effect`（EntityType=1000） | `effect`: `state`、`lifespan`、`timeout`、`min_radius`、`max_radius`、`rotation`、`scale`、`falling_speed`、`falling_acceleration`、`damage_source`、`is_following`、`parent_offset`、`is_player_creep`（`EntityEffect.IsPlayerCreep(variant)`） |

因此：
- 敌人 = `npc` 子对象 + 游戏/房间实体类型（后续标签阶段生成归一化碰撞箱矩形 `hitbox` 与过滤规则）；被魅惑敌人 = `is_charmed==true`（`EntityFlag.FLAG_CHARM=1<<8`，由 `HasEntityFlags` 导出），标签阶段输出 `charmed=true` 且仍属于 `enemies`；
- 子弹/弹幕 = `tear` / `projectile` / `laser` / `knife` 原始实体字段；
- 拾取物/宝箱/底座道具 = `pickup` 实体（`variant` + `subtype` 与 `pickup` 字段）；
- 障碍物 = `grid_entities[]` 与实体（如 fireplace/movable TNT 等 `EntityType` 障碍物）；
- 可交互实体 = `entities[]` 中 `kind=="interactable"`（`type=6`，`EntityType.ENTITY_SLOT`）且 `variant=1..18` 的可见实体；标签阶段按 `variant -> interactables[].type` 直接映射并输出可见中心点 `x`/`y`，不放入 `enemies`/`obstacles`/`pickups`/`pedestal_items`/`chests`/`room.entrances`，也不重复输出其内部展示物品（Crane Game 仍位于机器内的奖品不作为独立 pedestal）。变体对应：`1 slot_machine`、`2 blood_donation_machine`、`3 fortune_telling_machine`、`4 beggar`、`5 devil_beggar`、`6 shell_game`、`7 key_master`、`8 donation_machine`、`9 bomb_bum`、`10 shop_restock_machine`、`11 greed_donation_machine`、`12 moms_dressing_table`、`13 battery_bum`、`14 isaac_secret`、`15 hell_game`、`16 crane_game`、`17 confessional`、`18 rotten_beggar`。被破坏/消耗后从数组移除；当前不建模卡机/损坏/使用次数等内部状态；
- 下层入口/地下室入口标签阶段映射到 `room.entrances[]`（`type`/`shape`/`x`/`y`），不放入 `obstacles[]`：
  - `grid_entities[]` 中 `type=17`（`GRID_TRAPDOOR`）：`sprite_file` 为 `gfx/grid/Door_11_TrapDoor.anm2` → `downstairs/standard`；为 `gfx/grid/Door_11_Wombhole.anm2` 时按上下文区分红色 `wombhole`（`LevelStage` 6/7 非特殊状态）、蓝色 `wombhole_blue`（`room_index=ROOM_BLUE_WOOM_IDX=-8`）与 `corpsehole`（`StageType` 4/5 的 Corpse I 或 Mausoleum/Gehenna II 击败 Mom's Heart 后）；为 `trapdoor_downpour.anm2`/`trapdoor_mines.anm2`/`trapdoor_mausoleum.anm2` 时按 `room.type=ROOM_SECRET_EXIT=27` 与 `descriptor.config_subtype=1/2/3` 映射 `downpour`/`mines`/`mausoleum`；为 `VoidTrapdoor.anm2`（`save_state.variant=1` 或 `Stage=9` + `ROOM_THE_VOID_IDX=-9`）→ `void_portal`；为 `trapdoor_corpse_big.anm2`（`RoomType.ROOM_BOSS=5` + `descriptor.config_subtype=88` Mother）→ `corpse_big`（非下一层例外形状）；
  - `type=18`（`GRID_STAIRS=18`，带楼梯/梯子入口）→ `crawlspace/ladder`（进入 `ROOM_DUNGEON=16` / `ROOM_DUNGEON_IDX=-4` 的 Crawl Space 夹层）；
  - `entities[]` 中 `kind=="effect"`、`type=1000`、`variant=39`、`subtype=0`（`EffectVariant.HEAVEN_LIGHT_DOOR`）→ `downstairs/light_beam`（通往 Cathedral 的天堂光束）；
- 水迹 = `effect` 实体（`variant` 属于 `EffectVariant` 水迹集合）及 `is_player_creep` 提示；标签阶段不区分颜色，只输出范围包围盒。
- 角色跟班 = `kind=="familiar"`（`Type=3`，`EntityFamiliar`）的可见实体；包含普通跟随、延迟跟班、环绕物、Wisp/Dip 等所有跟班，标签阶段只输出其位置 `x`/`y`。

## 3. 截图对齐接口

快照携带 `session`、`export_seq`、`frame`、`room_frame`、`time_ms`。宿主侧接口位于 `dataset/observer/` 包（可由 `dataset.observer` 直接导入）：

- `collect_log` / `ChunkAssembler`：从 `log.txt` 增量收集并重组快照；
- `load_snapshot_files`：按 session/seq 加载快照目录或文件；
- `align_snapshot(records, frame=..., time_ms=..., session=..., screenshot=...)`：按帧号或 `Isaac.GetTime()` 时间戳寻找最近快照，并记录截图路径、SHA-256、宽高；
- CLI `align` 输出对齐 sidecar JSON。

示例：

```bash
uv run python -m dataset.observer align \
  --snapshots runs/observer_out \
  --frame 91 \
  --screenshot runs/screenshots/step1_sample.png \
  --out runs/observer_out/alignment.json
```

输出示例见 `docs/examples/observer/observer_alignment_sample.json`：
- `match_rule`: `nearest_frame` / `nearest_isaac_time_ms` / `latest`
- `session`、`export_seq`、`frame`、`time_ms`、`delta`
- `snapshot_file`
- `screenshot`: `path`、`sha256`、`width`、`height`

在采集流程中约定：
1. 截图文件与对应对齐 sidecar 写入同一场景目录；
2. 快照在本帧 `MC_POST_UPDATE` 导出，反映本帧后续渲染的状态；
3. 后续 `capture` 阶段等待画面稳定后，记录截图时客机帧号/时间提示，再调用 `align_snapshot` 绑定最近的 observer 快照；若需精确到单帧，可把 observer 的 `export_interval_frames` 调小（例如 1）后重新采样。

## 4. 验证与回放

```bash
# 校验 JSON 结构与必要字段
uv run python -m dataset.observer validate runs/observer_out

# 回放时间线并检查 seq/frame 单调性、统计实体数量
uv run python -m dataset.observer replay runs/observer_out

# 或以 JSON 输出
uv run python -m dataset.observer replay --json runs/observer_out
```

## 5. 安装与运行示例

```bash
# 1) 安装 mod 到运行时游戏模板（新实例会硬链接克隆到自己的 game/mods）
uv run python -m dataset.observer install --mods-dir runs/game/mods

# 或安装到已创建实例（需要重启游戏）
# uv run python -m dataset.observer install --instance demo

# 2) 启动实例并进入游戏后收集
uv run python scripts/isaac_instance.py start demo --recreate
# ... 按 docs/runtime_env.md 的按键流程进入游戏 ...
uv run python -m dataset.observer collect --instance demo --from-end --timeout 10 --min-snapshots 3 --out runs/observer_out
```
