# 世界目标检测（阶段 B）

阶段 B 对完整原始游戏帧做世界目标检测，输出可见目标候选与两路直达数组，供后续专家识别与融合层生成最终 JSON。

## 输入与边界

- 目标版本 Repentance v1.7.9b（单人），协议 `schema_version = 2.0`；只覆盖第 3~5、7~8 类，不含第 6 类房间结构及第 1、2 类。
- 输入完整原始帧（首选 854×480），不裁剪、不遮盖、不套 HUD 或房间 mask；单帧自包含，不用历史或跨帧回填，不读内存、不做 OCR，不生成最终 JSON。
- 只提取单帧可见决策信息；运动、风险、历史与地图由后端负责，不扩大运行时直读；无法判断用 `null`，检测失败不得当作空结果。

## 粗类与直达

19 个 `WorldLabel` 粗类按操作需求分 5 组：

- 自身/友伴：`player`、`familiar`
- 战斗实体：`enemy`、`boss`、`boss_part`
- 中立与交互资源：`neutral`、`pickup`、`chest`、`pedestal_item`、`interactable`
- 通行/站位：`obstacle`、`mechanism`、`prop`
- 即时规避效果：`projectile`、`beam_or_melee`、`bomb`、`area_effect`、`environmental_effect`、`indicator`

`indicator` 为唯一新增粗类（第 19 类），对应可见瞄准/追踪线、靶标（第 8 类 8.7 `combat_effects.indicators[]`），送专家识别，不设直达数组。输出示例见 [world_output.json](world_output.json)（综合示例，非实机一帧），未知字段仍按 `null`。

| 来源 | 路由 | 最终字段 |
|---|---|---|
| 19 个 `WorldLabel` 粗类（含新增 `indicator`） | 全部经 `[C]` 裁剪路由送 `[D]` 专家识别；不直达 | 第 3~5、7~8 类对应字段；`indicator` → `combat_effects.indicators[]` |
| `landing_shadows` | 不设 `WorldLabel`、不路由专家；直达 `[F]` | `combat_effects.landing_shadows[]` |
| `creeps` | 不设 `WorldLabel`、不路由专家；直达 `[F]` | `combat_effects.creeps[]` |

两路直达数组不设 `WorldLabel`、不路由专家：

- `combat_effects.landing_shadows[]`：只要落点预警投影可辨，即使来源未知或本体不可见也输出 `{box}`；不绑定本体，不代表必然造成伤害。
- `combat_effects.creeps[]`：地面水迹的可见外观 `{kind, box, mask}`，`kind` 为 8 色或 `null`；`mask` 为原始帧像素的可见轮廓，同 `kind` 按 8 连通合并；非碰撞区，不推断来源、伤害或持续时间。

## 框、分数与未知

- 候选 `box` 是可见范围的 `frame_norm` 权威框，专家不得替换；遮挡或出画只框可见部分。
- `score` 仅用于候选排序，不进入最终输出。
- 粗类未知时保留候选走兜底路由；检测失败不得当作空结果。

来源取舍：投射物保留每个可见位置，水迹保留可见轮廓与孔洞；未知来源不丢弃、不推敌我，由后端结合运动与路径判断风险。可见瞄准/追踪线、靶标仅按可辨外观作为 `indicator` 粗类候选，独立可见标记可与本体共存；排除攻击环、纯装饰、已生效光束和落点预警阴影；不推断前摇、未来威胁、来源、伤害或触发时序。本地 v1.7.9b 反编译及资源候选仅证实 `1000.30` 靶标及虚线候选，`1000.153`、`1000.190`、`1000.198` 等仅作候选，均未实机实测，不由外观断言前摇、未来威胁或阵营。

## 模型与验收

- 协议 2.0 保留 RTMDet-s，增加轻量 P2 检测层，主检测、落点预警投影和多标签水迹分割共享骨干与颈部。Tiny 为同构备选。与游戏、决策、执行等共用 RTX 5050，保留 480p 输入与 FP16。见[选型与训练计划](../models/README.md)及[专家路由](../models/routes.md)。
- 核心验收（均未实测）：B 结果 p95 ≤ 20 ms；前端整体 ≥ 10 Hz；玩家、投射物、落点预警、`indicator` 召回 ≥ 98%；水迹前景召回 ≥ 97%。

## 相关文档

- [输出协议](../../../schema/model_output.schema.json) · [输入帧](../contracts/input.md) · [几何](../contracts/geometry.md) · [任务契约](../contracts/tasks.md) · [综合示例（非实机一帧）](world_output.json) · [输出字段说明](output.md)
