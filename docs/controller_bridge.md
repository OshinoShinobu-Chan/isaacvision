# Controller mod 与外部控制器

本文件描述 `dataset/controller_mod/` 的批量场景操纵能力、数据传输协议、状态交叉校验与 `dataset/controller/` 工具接口。

- 协议：`isaacvision.controller/1`
- 目标模型输出：`schema_version = 0.9`（`schema/model_output.schema.json`）
- 能力清单（权威配置）：`dataset/controller/capabilities.json`
- 实现：
  - 游戏内 mod：`dataset/controller_mod/main.lua`、`ivops.lua`、`ivjson.lua`、`metadata.xml`
  - 宿主侧工具：`dataset/controller/`（`capabilities.py`、`install.py`、`transport.py`、`validation.py`、`engine.py`、`cli.py`）
- 命令日志样例：`docs/examples/controller/command_log_example.json`（来自一次实机验收运行的节选）
- 只读真值来源仍为独立 observer mod：`docs/observer_export.md`

## 1. 边界与设计

- **独立 mod**：`observer_mod` 严格只读；`controller_mod` 只负责白名单内的场景搭建与状态触发，两者互不调用。
- **白名单高层操作**：仅支持 `capabilities.json` 中列出的操作（生成/移除/移动实体、网格障碍、设置玩家主动槽/背包/血量/资源/属性/持有物、设置房间与门状态、触发原生主动道具、清理重置场景等）。
- **拒绝任意 Lua / 渲染 / 内存修改**：mod 不暴露 `load`/`loadstring`/任意 Lua 执行、不调用任何渲染 API、不写游戏内存；操作名不在白名单中直接返回 `E_UNKNOWN_OP`，参数不合法返回 `E_INVALID_ARGS`。
- **数据通道**：宿主把请求写成实例游戏目录下的数据包装文件，mod 只解析返回的 JSON 字符串；响应通过 `Isaac.DebugString` 分块写回 `log.txt`，宿主收集重组。
- **真值交叉校验**：每条成功命令都等待操作后的下一份 observer 快照，并与操作前快照比较；校验不通过会标记 `observer_mismatch` 并抛出 `E_OBSERVER_MISMATCH`。
- **可追溯**：宿主把命令参数、响应、前后快照摘要/哈希、逐项校验结果与尝试次数写入命令日志。

## 2. 请求与响应传输协议

### 2.1 请求文件

mod 沙箱移除了 `io`/`os`/`package`，但提供了受限的 `require()`：它按 `resources/scripts/` 优先、随后是当前加载 mod 目录的顺序查找本地 `.lua` 文件。为了不依赖 mod 加载顺序，宿主把请求文件写到**实例游戏目录**：

```text
runs/instances/<instance>/game/resources/scripts/bridge/ivcmd_<mod_session>_<seq:06d>.lua
```

请求文件由宿主原子写入（临时文件 + rename），内容只包含一个返回 JSON 字符串的表达式：

```lua
return "{\"args\":{},\"op\":\"ping\",\"proto\":\"isaacvision.controller/1\",\"request_id\":\"req_...\"}"
```

请求 JSON 信封字段：

| 字段 | 类型 | 说明 |
|---|---|---|
| `proto` | string | 固定 `"isaacvision.controller/1"` |
| `request_id` | string | 1~128 个字符，`[A-Za-z0-9_.:-]`；重试时保持不变 |
| `op` | string | 白名单操作名 |
| `args` | object | 可选，默认 `{}`；按操作的 `capabilities.json` 定义校验 |

mod 在每个 `MC_POST_UPDATE` 按 `next_seq` 顺序轮询 `bridge/ivcmd_<session>_<seq>.lua`；文件名带 mod 会话 ID（`Isaac.GetTime()` 毫秒取整），旧会话/旧序列文件不会被误读。请求文件必须让 `require()` 返回字符串，非字符串或非法 JSON 返回 `E_BAD_REQUEST`。

> 安全说明：`require()` 本身只用于加载宿主生成的单字符串数据包装；controller 协议不执行请求文件中的任意 Lua 逻辑，也不向外部暴露任意 Lua 入口。所有操作参数经 JSON 解析后按白名单 handler 的类型/范围规则校验。

### 2.2 ready 心跳与响应分块

mod 在第一次 `MC_POST_UPDATE` 及此后每 60 个 update 回调（约 1 秒）输出一次 ready 心跳，内容为分块 JSON：

```text
[INFO] - Lua Debug: IVCMD|1|<session>|<seq>|<frame>|<chunk_index>|<chunk_count>|<total_len>|<checksum>|<chunk>
```

| 字段 | 说明 |
|---|---|
| `IVCMD` | 固定标记；`IVCMD_ERR|...` 为 mod 内部错误日志 |
| `1` | 传输协议版本 |
| `session` | controller mod 会话 ID |
| `seq` | 请求序号；ready 心跳固定为 `0`，响应为对应请求文件序号 |
| `frame` | 输出时的 `Game():GetFrameCount()` |
| `chunk_index` / `chunk_count` | 分块序号（1 开始）/ 总块数 |
| `total_len` | 完整 JSON 字节长度 |
| `checksum` | 完整 JSON 的 32 位滚动校验（`c = (c * 33 + byte) mod 2^32`） |
| `chunk` | 长度不超过 1800 字符的 JSON 片段（JSON 字符串内换行已转义） |

ready JSON：

```json
{
  "proto": "isaacvision.controller/1",
  "kind": "ready",
  "session": 2371999066,
  "mod_version": "0.1.0",
  "schema_target": "0.9",
  "frame": 60,
  "time_ms": 2371999166,
  "next_seq": 1,
  "operations": ["capabilities", "door.set_state", "..."]
}
```

响应 JSON：

```json
{
  "proto": "isaacvision.controller/1",
  "kind": "response",
  "session": 2371999066,
  "seq": 1,
  "request_id": "req_...",
  "op": "ping",
  "ok": true,
  "data": {"pong": true},
  "frame": 61,
  "time_ms": 2371999180,
  "cached": false
}
```

失败响应把 `data` 替换为 `error_code` 与 `message`，`ok=false`。宿主连接时自动核对 ready 中的 `operations`/`mod_version`/`schema_target` 与 `capabilities.json`，不一致抛出 `E_CAPABILITY_MISMATCH`。

### 2.3 重试与幂等约定

- 传输超时（`E_TIMEOUT`）对**同一** `request_id` 自动重试（默认最多 1 次，重试间隔 0.3s），每次写新的序号文件。
- mod 保留最近 64 个 `request_id` 的响应结果：重复请求不再执行原操作，直接返回缓存结果并标记 `"cached": true`，避免重试造成重复生成/修改。
- 同一个 `request_id` 若用于不同 `op` 返回 `E_BAD_REQUEST`。
- 确定性错误（参数错误、目标不存在、白名单拒绝、游戏状态不符、observer 校验不一致等）不自动重试；调用方需先读取命令日志/状态再决定是否补救。
- observer 快照等待超时（`E_OBSERVER_TIMEOUT`）标记为可重试错误；实际运行时当前命令可能已经生效，重试前应查看日志与最新状态。

## 3. 能力清单（21 个白名单操作）

完整参数范围、默认值与 `require_any_of` 约束见 `dataset/controller/capabilities.json`；可随时用 `uv run python -m dataset.controller capabilities` 查看。

| 操作 | 作用 | 关键参数 / 约束 | observer 交叉校验 |
|---|---|---|---|
| `ping` | 连通性检测 | 无 | 响应 `pong=true` |
| `capabilities` | 返回运行中 mod 的实际操作白名单 | 无 | 与 `capabilities.json` 操作集合一致 |
| `scene.clear` | 按类别清理房间实体/网格障碍，保留玩家与墙/门 | 可选 `categories` ∈ `enemies/pickups/bullets/effects/familiars/bombs/grid/other`；省略=清理全部 8 类；显式传入不能为空或重复 | 后快照中对应类别计数为 0（`grid` 仅允许墙/门） |
| `spawn_entity` | 原生 `Isaac.Spawn` 生成实体（含可交互实体 `EntityType 6`） | `type` 2~1000（禁玩家 1），`variant/subtype`，世界坐标 `x/y`（必须在房间内），可选 `velocity_x/y` | 通过 `ptr_hash` 找到实体；类型/变体/子类型一致；位置在容差内（瞬态实体过期时记录说明） |
| `remove_entity` | 按 `ptr_hash` 精确移除实体 | `ptr_hash` | 后快照中不存在或 `exists=false` |
| `spawn_grid_entity` | 在空格子生成网格实体（含下层入口 `GRID_TRAPDOOR=17` 与地下室入口 `GRID_STAIRS=18`） | `grid_index`、`type` 1~30、`variant`、`seed`（0 自动生成非零种子）、`var_data`；格子必须为空 | 后快照包含该 `grid_index`，类型与 mod 实际返回一致（引擎可能规范化变体） |
| `remove_grid_entity` | 移除指定格子的非墙/非门网格 | `grid_index`；墙(15)/门(16) 拒绝 | 后快照中该 `grid_index` 消失 |
| `move_entity` | 按 `ptr_hash` 移动到房间内坐标，可选设置速度 | `ptr_hash`、`x/y`、可选 `velocity_x/y` | 后快照位置匹配（静态物容差 20，动态物 120 世界单位） |
| `set_entity_charmed` | 设置敌人魅惑状态 | `ptr_hash`、`charmed`、`duration_frames` 1~3600（默认 600）；目标必须 `IsEnemy()` | 后快照 `is_charmed` 与 `entity_flags` 的 `FLAG_CHARM(256)` 位一致 |
| `player.set_active_items` | 整体设置 4 个主动槽；未提供槽位清空，可选设置原始充能值 | `primary/secondary/pocket/pocket_single_use`（0 为空，最大 800）；对应 `*_charge` 可选；设置 `secondary` 需先持有 Schoolbag（道具 534） | 后快照 4 槽 `item_id` 与目标一致；非限时道具充能与目标/响应一致 |
| `player.set_health` | 设置玩家原始血量计数器（与 observer `player.health` 字段同名）；未提供字段保持当前值 | `hearts/max_hearts/soul_hearts/black_hearts/bone_hearts/rotten_hearts/broken_hearts/golden_hearts/eternal_hearts/jar_hearts`；至少一项；满足 `hearts<=max_hearts`、`hearts>=2*rotten_hearts`、`black_hearts<=soul_hearts`，且重建后至少有一颗生命心 | 后快照请求字段与 mod 实际返回的 10 项血量一致 |
| `player.set_resources` | 设置资源，未提供字段保持不变 | `coins` 0~999、`bombs/keys` 0~99、`golden_key/golden_bomb`、`giga_bombs` 0~1、`soul_charges/blood_charges` 0~99、`poop_mana` 0~9；至少一项 | 后快照请求字段与 mod 返回的 9 项资源一致 |
| `player.set_stats` | 设置原始属性 | `move_speed/fire_delay/max_fire_delay/damage/tear_range/shot_speed/luck/tear_height/tear_falling_speed/tear_falling_acceleration`；至少一项 | 后快照 `stats_raw` 对应字段数值匹配（1e-4） |
| `player.set_card` | 设置口袋槽卡牌/符文（Card 枚举） | `slot` 0~3（需小于 `max_pocket_items`）、`card_id` 0~1000（0 清空） | 后快照 `pocket_slots[slot].card` 等于目标 |
| `player.set_pill` | 设置口袋槽药丸颜色（PillColor 枚举） | `slot`、`pill_color` 0~14（0 清空） | 后快照 `pocket_slots[slot].pill_color` 等于目标 |
| `player.set_trinkets` | 整体设置饰品槽列表 | `trinket_ids` 非零 ID 数组（最多 4 个，长度不超过当前 `max_trinkets`；`[]` 清空） | 后快照 `player.trinkets` 各槽位匹配目标（其余槽为 0） |
| `player.add_collectible` | 调用原生 `AddCollectible` 添加背包道具 | `item_id` 1~800、`charge`、`add_consumables` | 响应含 `has_collectible=true`；后快照 `collectible_count` 等于响应 `after_count` |
| `player.remove_collectible` | 移除已持有道具 | `item_id` 1~800；未持有时 `E_NOT_FOUND` | 后快照 `collectible_count` 等于响应 `after_count` |
| `player.use_active_item` | 触发指定主动槽的原生 `UseActiveItem` 效果 | `slot` 0~3（空槽 `E_NOT_FOUND`）、`show_anim`、`keep_active_item` | 后快照对应槽 `item_id` 等于响应 `item_after` |
| `room.set_state` | 设置房间可写状态 | `clear`、`ambush_done`、`sacrifice_done` 至少一项 | 后快照 `room.is_clear/is_ambush_done/is_sacrifice_done` 匹配 |
| `door.set_state` | 设置门槽开关/锁定/当前与目标房间类型 | `slot` 0~7；可选 `open/locked/current_room_type(0~29)/target_room_type(0~29)` 至少一项；`open=true` 与 `locked=true` 互斥；`locked=true` 省略 `open` 时同时关门 | 后快照对应门 `is_open/locked/current_room_type/target_room_type` 与请求及响应一致 |

补充说明：

- `player.set_health` 的实现通过原生 `AddHearts/AddMaxHearts/AddSoulHearts/AddBlackHearts/AddBoneHearts/AddRottenHearts/AddBrokenHearts/AddGoldenHearts/AddEternalHearts/AddJarHearts` 先清空再按目标重建，并在 handler 内读回校验 10 项计数器；如果引擎未能达到目标（例如参数组合与当前角色不兼容）返回 `E_OPERATION_FAILED` 且 message 列出差异。
- `player.set_active_items` 清除旧主动道具时调用 `RemoveCollectible` 并清理空槽充能，避免旧槽位移残留；`secondary` 非空要求持有 Schoolbag，否则返回 `E_OPERATION_FAILED`。
- `spawn_entity` 对极短寿命实体（眼泪/炸弹/激光/刀/弹幕/特效，`type ∈ {2,4,7,8,9,1000}`）若在下一份 observer 快照前已自然消失，会记录 `spawned_entity_observed` 为 `passed=true` 并附 `note`，其余持久实体严格要求出现在后快照中。
- `door.set_state` 只修改请求字段；`current_room_type/target_room_type` 是引擎原始 `RoomType` 数值，不是模型输出中的门视觉类型映射。

## 4. 错误码与重试

| 错误码 | 可重试 | 说明 |
|---|---|---|
| `E_BAD_REQUEST` | 否 | 请求文件返回值/JSON/信封非法，或 `request_id` 复用冲突 |
| `E_UNKNOWN_OP` | 否 | 操作不在白名单（包含任意 Lua/渲染/内存类操作） |
| `E_INVALID_ARGS` | 否 | 参数类型、范围、互斥或必填约束不满足 |
| `E_NOT_FOUND` | 否 | 目标实体/网格/门/收藏品/主动槽内容不存在 |
| `E_GAME_STATE` | 否 | 当前不在可操作的游戏内房间 |
| `E_OUT_OF_ROOM` | 否 | 坐标或网格索引超出当前房间 |
| `E_UNSUPPORTED_TARGET` | 否 | 目标不支持该操作（非敌人魅惑、移除墙/门网格等） |
| `E_OPERATION_FAILED` | 否 | 原生 API 执行失败或状态未达目标 |
| `E_INTERNAL` | 否 | mod 内部异常 |
| `E_TIMEOUT` | 是 | 宿主等待响应超时；重试沿用同一 `request_id` |
| `E_NO_READY` | 是 | 日志中未收到 controller mod ready 心跳 |
| `E_OBSERVER_TIMEOUT` | 是 | 未在超时内收到操作前/后 observer 快照 |
| `E_OBSERVER_MISMATCH` | 否 | 响应与 observer 快照交叉校验不一致 |
| `E_CAPABILITY_MISMATCH` | 否 | 运行中 mod 版本/白名单与本地配置不一致 |
| `E_MOD_NOT_INSTALLED` | 否 | 目标实例未安装 `controller_mod` |
| `E_LOG` | 否 | 日志路径解析或命令日志写入失败 |

mod 端还会把未预期异常包装为 `E_INTERNAL`；宿主在客户端先按 `capabilities.json` 校验参数并拒绝未知操作，mod 端再次做完整白名单校验，两层都保证白名单外操作不会执行。

## 5. Observer 交叉校验与命令日志

每条成功执行的命令流程：

1. 等待/获取操作前最新 observer 快照（`pre_snapshot`）；
2. 写请求文件并等待响应（超时按 2.3 重试）；
3. 记录响应到达时刻的 observer 快照计数，等待**响应之后**出现的新快照作为 `post_snapshot`；
4. 按操作对应的校验规则检查（`validation.py`），生成 `checks` 列表；
5. 全部通过写 `status="ok"`；不通过写 `status="observer_mismatch"` 并在日志中保存 `E_OBSERVER_MISMATCH` 错误。

快照引用（`pre_snapshot` / `post_snapshot`）包含：

- `session`、`export_seq`、`frame`、`time_ms`、`export_reason`
- 完整快照 JSON 的 `sha256`
- `summary`：房间/玩家摘要（`health` 10 项、`resources` 9 项、`collectible_count`、4 个 `active_items` 槽、`trinkets` 槽、`pocket_slots`、`entity_counts`、网格/门数量、房间三态）

命令日志顶层字段：

```json
{
  "log_version": 1,
  "protocol": "isaacvision.controller/1",
  "schema_target": "0.9",
  "instance": "controller_demo",
  "mod_version": "0.1.0",
  "mod_session": 2371999066,
  "created_at": "...",
  "updated_at": "...",
  "entries": []
}
```

每个 entry 字段：`request_id`、`transport_seq`、`op`、`args`、`attempts`、`started_at`、`finished_at`、`duration_ms`、`pre_snapshot`、`post_snapshot`、`response`、`validation`（`passed`、`checks`、失败时可带 `skipped_reason`）、`status`（`ok` / `mod_error` / `timeout` / `observer_timeout` / `observer_mismatch`）、失败时的 `error`。

CLI 可校验日志：

```bash
uv run python -m dataset.controller validate-log \
  docs/examples/controller/command_log_example.json
```

`docs/examples/controller/command_log_example.json` 是一次实机验收运行的节选（完整验收共 37 条命令全部 `status="ok"`，覆盖场景搭建、清理重置、单变化/多变化触发；节选保留 10 条代表性记录，时间戳/会话 ID 来自真实运行）。

## 6. 安装与使用

### 6.1 安装 mod

```bash
# 安装到共享运行时模板 runs/game/mods（新实例启动时会硬链接克隆）
uv run python -m dataset.controller install --mods-dir runs/game/mods

# 或安装到已创建实例（需要重启该实例游戏）
uv run python -m dataset.controller install --instance demo

# observer 仍需单独安装
uv run python -m dataset.observer install --mods-dir runs/game/mods
```

### 6.2 能力清单

```bash
uv run python -m dataset.controller capabilities
uv run python -m dataset.controller capabilities --json
# 与运行中实例的 ready 列表核对
uv run python -m dataset.controller capabilities --instance demo
```

### 6.3 执行单操作或计划

先启动实例并进入游戏内房间，再执行：

```bash
# 单操作
uv run python -m dataset.controller execute --instance demo \
  --op ping --args '{}'

# 生成底座收藏品
uv run python -m dataset.controller execute --instance demo \
  --op spawn_entity \
  --args '{"type":5,"variant":100,"subtype":1,"x":320,"y":280}'

# 执行计划（JSON 列表或 {"ops":[...]}）
uv run python -m dataset.controller execute --instance demo \
  --plan /path/to/plan.json --log runs/dataset/controller/demo_commands.json
```

默认命令日志写入 `runs/dataset/controller/<instance>_command_log.json`。`--json` 输出完整 entries；执行失败时 JSON 错误输出到 stderr 并返回非 0。

### 6.4 Python API 示例

```python
from pathlib import Path
from dataset.controller import Controller, ControllerError

ctl = Controller("demo", command_log_path=Path("runs/dataset/controller/demo_commands.json"))

entry = ctl.execute("scene.clear", {})
entry = ctl.execute("spawn_entity", {"type": 5, "variant": 20, "subtype": 1, "x": 360, "y": 280})
coin_ptr = entry["response"]["data"]["ptr_hash"]

entry = ctl.execute("set_entity_charmed", {"ptr_hash": coin_ptr, "charmed": True})
```

计划执行：

```python
ctl.execute_plan({
    "ops": [
        {"request_id": "change_active", "op": "player.set_active_items",
         "args": {"primary": 34, "primary_charge": 1}},
        {"request_id": "change_resources", "op": "player.set_resources",
         "args": {"coins": 7, "bombs": 3}},
    ]
})
```

`Controller` 的 `execute` 返回已写入日志的 entry；任何失败抛出 `ControllerError`（含 `.code`、`.message`、`.retryable`、`.details`）。跨命令动态引用实体时使用前一条响应返回的 `ptr_hash`/`grid_index`。清理重置可使用 `scene.clear` + `player.set_active_items {}`、`player.set_health`/`player.set_resources`/`player.set_stats` 基线值、`player.set_card`/`player.set_pill`/`player.set_trinkets`、`room.set_state` 与 `door.set_state` 恢复。

## 7. 实机验收记录（步骤 3）

在一次全新的 480p 实例（`observer_mod` + `controller_mod`）中通过 `Controller` 执行了 37 条操作并全部通过与 observer 的交叉校验，包含：

- 场景搭建：`scene.clear`、`spawn_entity`（收藏品底座/硬币/苍蝇）、`spawn_grid_entity`、`set_entity_charmed(true)`、`move_entity`；
- 玩家状态：`player.add_collectible`（含 Schoolbag）、`player.set_active_items`（4 槽）、`player.set_card`、`player.set_trinkets`、`player.set_resources`（含 golden/giga/charges/poop_mana）、`player.set_stats`、`player.set_health`（含 rotten/black/bone/broken/golden/eternal/jar）、`player.use_active_item`；
- 房间与门：`room.set_state`、`door.set_state`（锁定/关闭与恢复）；
- 单变化/多变化触发：单卡牌变化、门状态变化；一个包含主动道具替换、资源变化、魅惑关闭的 3 操作计划；
- 清理重置：移除实体/网格、`scene.clear`、清空主动/饰品/卡牌、恢复资源/属性/血量/房间/门基线、移除 Schoolbag；
- 越权拒绝：直接向 mod 发送 `eval_lua` 得到 `E_UNKNOWN_OP`，直接发送非法 `spawn_entity` 参数得到 `E_INVALID_ARGS`；客户端也会在发送前拒绝未知/非法操作；
- 缓存重试语义：重复使用同一 `request_id` 时第二次响应 `"cached": true` 且不会重复执行。

样例日志校验：`docs/examples/controller/command_log_example.json` 通过 `validate-log`（10/10 条 `ok`）。
