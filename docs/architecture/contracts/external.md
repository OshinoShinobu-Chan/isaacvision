# 外部上下文契约：`ExternalContext` / `ExternalValues`

对应实现：`isaacvision/contracts/external.py`

`ExternalContext` 绑定单帧外部契约版本与字段值；`ExternalValues` 保存游戏/宿主提供的帧级事实；均不可变、同帧并发只读共享。`ExternalValues` 固定且仅含三个可选字段，不扩展隐藏身份、内存或运行状态直读。

## 边界

- 外部字段均可选，`None` 表示未知/不可用且不等于 `False`；仅含游戏/宿主帧级事实，程序本地静态表与局内状态不属于外部上下文，也不携带 `run_id`。
- 运行时维持既有直读白名单与以下三字段；不新增 `IsPaused()`、`AreControlsEnabled()` 等线上直读（实测二者仅作离线筛选辅助）。
- 药丸外观→功能映射、小地图/完整楼层地图由后端维护，不做前端识别或输出；直显文字不由视觉模型识别，允许既有白名单直读，经本契约或程序回填进入。
- `player_character_id` 由 mod 直读（如 `EntityPlayer:GetPlayerType()`），非视觉字段，仅沿用既有白名单用于主角色身份与角色专属 HUD 形态，未知不猜；不得用于推断子身体、玩家主副 `role`（`main`/`sub`）或饰品身份，这些按可见证据确认。既有主身份仅可在经认证的规则下参与同帧确定性推导（如第 7 类价格规则），不得扩大白名单或增加外部字段；详见 [第 2 类](../../schema/categories/02_hud.md)。
- `screen_playable` 为非可操作/未知 gate：`False` 或 `None` 时最终输出第 2~8 类均为 `null`；输入链路可前置拦截非游戏画面、不送感知（见 [第 1 类](../../schema/categories/01_global_screen.md)）。
- `contract_version` 独立于 `schema_version`（当前输出协议 2.0），不写入最终 JSON；`frame_id` 须与 `FrameInput.frame_id` 一致，由适配层前置校验；构造不校验。

## 字段语义

### `ExternalValues`

| 字段 | 类型 | 语义 |
|---|---|---|
| `screen_playable` | `bool \| None` | 当前是否为游戏内可操作画面；`True` 可操作、`False` 确认非可操作、`None` 未知。`False`/`None` 时第 2~8 类全为 `null`；缺失时由输入链路按 gate/前置拦截规则处理，不由 `IsPaused`/`AreControlsEnabled` 推断。 |
| `boss_hp_on_bottom` | `bool \| None` | Boss 血条是否在屏幕底部，对应 `BossHpOnBottom`；`True` 底部、`False` 顶部、`None` 未知；用于选择血条布局变体。 |
| `player_character_id` | `int \| None` | 主角色身体 `PlayerType` ID（0~40），mod 直读：`18` Bethany（灵魂充能）、`36` Tainted Bethany（血液充能）、`25` Tainted ???（便便计数/6 格粪便效果队列）、`21` Tainted Isaac（被动道具槽位）；其他 ID 无角色专属 HUD，`None` 未知。选择 `hud.resources.character_specific` 变体与 `hud.passive_items` 有无；既有主身份仅可在经认证规则下参与同帧确定性推导，不扩大白名单。 |

### `ExternalContext`

| 字段 | 类型 | 语义 |
|---|---|---|
| `contract_version` | `str` | 外部上下文契约版本，独立于 `schema_version`，不进最终输出。 |
| `frame_id` | `int` | 所属帧标识，由 mod 分配，须与 `FrameInput.frame_id` 一致。 |
| `values` | `ExternalValues` | 当前帧外部字段值，默认空 `ExternalValues`（各字段 `None`）。 |
