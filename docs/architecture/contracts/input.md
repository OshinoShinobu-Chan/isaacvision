# 输入帧契约：`FrameInput`

对应实现：`isaacvision/contracts/input.py`

不可变单帧输入信封，同帧并发任务只读共享。`FrameInput` 只承载帧数据与可选外部上下文，不承载隐藏身份、内存或运行状态直读；入口与职责不变。

| 字段 | 类型 | 语义 |
|---|---|---|
| `frame_id` | `int` | 采集 mod 与图像原子绑定的非负整数（拒绝布尔）；同采集会话唯一严格递增、不可回退/复用，允许丢帧空洞；跨换局/层/房间持续递增，仅新进程/mod 会话新开（跨会话不保证全局唯一）；仅内部关联，不写入最终 JSON。 |
| `image` | `Any` | 完整帧不可变引用，不得为 `None`；裁剪、缩放、padding、mask 须生成派生对象。 |
| `width` / `height` | `int` | 缩放前完整帧的原生像素宽高，正整数，拒绝布尔。[HUD 定位](../hud/layout.md)使用该尺寸，生成模型输入时保留原值。 |
| `timestamp` | `float \| None` | 可选时间戳/帧时间提示，有限数值，单位由来源提供；`None` 不可用。 |
| `external_ctx` | `ExternalContext \| None` | 可选只读外部上下文，其 `frame_id` 须与 `frame_id` 一致；`None` 未提供。 |

- 输入须为完整单人游戏画面（含世界与原生 HUD），不预裁剪、不拼接多帧、不叠加图形；外部信息只读共享。
- 输入链路可前置拦截非游戏/不可操作画面，不送入感知；若帧进入输出链路，须遵守 `screen.playable` 布尔/`null` gate 及第 2~8 类全 `null` 规则（见 [第 1 类](../../schema/categories/01_global_screen.md)）。
- 外部上下文仅使用 `ExternalValues` 现有三字段（见 [外部上下文契约](external.md)）；线上不新增 `IsPaused`/`AreControlsEnabled` 等直读。主角色 ID 仅允许既有白名单回填主身体，并可在经认证规则下参与同帧确定性推导（如第 7 类价格）；禁止扩大白名单，也不得用于推断子身体、玩家 `role`（`main`/`sub`）/子身体归属或饰品身份（这些均按可见证据确认）。
- 构造不执行运行时校验，约束由调用方与输入适配层保证；`FrameInput` 不定义 `contract_version`（契约版本独立于输出 `schema_version`，由 `ExternalContext`/`TaskRequest` 各自携带；当前输出协议 2.0）。
