# 外部上下文契约：`ExternalContext` / `ExternalValues`

对应实现：`isaacvision/contracts/external.py`

## 说明

`ExternalContext` 是绑定到单个输入帧的只读外部上下文，记录外部信息接口的契约版本以及与该帧关联的外部字段值。`ExternalValues` 保存由游戏或宿主侧提供、而非视觉识别或程序局内状态产生的帧级外部事实。两者均为不可变对象，设计上可在同一帧的多个并发任务之间只读共享。

## 注意事项

- `ExternalValues` 中每个字段都是可选的，`None` 表示未知或不可用，不等于 `False`。
- `ExternalValues` 只包含游戏/宿主提供的外部事实；程序本地静态查表和程序按局维护的运行状态不属于外部上下文；药丸外观与功能的映射关系由后端程序自行维护，前端只输出药丸外观，不承担该映射。
- 小地图/完整楼层地图由后端决策程序内部维护，不做前端视觉识别，不属于外部上下文或前端输出字段。
- 当前玩家角色身份（`player_character_id`）是 mod 直接从游戏读取的事实，不是视觉识别结果；前端据此选择角色专属 HUD 输出形态（详见第 2 类 schema 文档），未提供或未知时不猜测。
- 画面中直接显示文字的信息（如商店商品硬币钱数、基础资源数量、额外生命计数文本等）不由视觉模型识别，允许从游戏中直接读取；作为帧级外部事实进入流程时，应由本契约或程序回填通道提供，而不是由视觉任务输出。
- `ExternalContext.contract_version` 是外部信息接口契约的版本标识，独立于最终输出 `schema_version`；用于输入适配层检测接口契约不匹配，不写入最终输出 JSON。
- `frame_id` 必须与对应 `FrameInput.frame_id` 一致；绑定关系由输入适配层在创建对象前校验。
- 外部字段均为 `frame` 级，当前接口不携带局级标识（如 `run_id`）或局内运行状态。
- 本契约类在构造时不执行运行时校验；字段约束由调用方与输入适配层在创建对象前保证。

## 字段语义

### `ExternalValues`

- `screen_playable`（`bool | None`）：外部信息报告的当前画面是否为游戏内可操作画面。`None` 表示未知；缺少有效值时由输入适配层按项目前置条件处理。
- `boss_hp_on_bottom`（`bool | None`）：外部信息报告的 Boss 血条是否显示在屏幕底部，对应游戏设置 `BossHpOnBottom`。`True` 表示底部，`False` 表示顶部，`None` 表示未知或不可用；用于选择 Boss 血条 HUD 布局变体。
- `player_character_id`（`int | None`）：当前主角色身体的角色身份，`PlayerType` 枚举整型 ID（0~40），由 mod 从游戏直接读取（例如 `EntityPlayer:GetPlayerType()`），不是视觉识别字段。`18`=Bethany（灵魂充能）、`36`=Tainted Bethany（血液充能）、`25`=Tainted ???（便便计数与 6 格粪便效果队列）、`21`=Tainted Isaac（被动道具槽位列表）；其他 ID 无角色专属 HUD 结构，`None` 表示未知或不可用。用于选择 `hud.resources.character_specific` 变体与 `hud.passive_items` 的有无。

### `ExternalContext`

- `contract_version`（`str`）：该对象实现的外部上下文契约版本标识，独立于最终输出 `schema_version`，不进入最终输出。
- `frame_id`（`int`）：当前上下文所属帧的标识，由游戏内采集 mod 分配，必须与对应 `FrameInput.frame_id` 一致。
- `values`（`ExternalValues`）：当前帧的外部信息字段值；默认是空 `ExternalValues` 实例，即所有字段均为 `None`。
