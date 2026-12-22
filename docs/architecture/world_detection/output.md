# 输出字段说明

内部结果与最终 JSON 字段；细节见 [世界目标检测](README.md)、[任务契约](../contracts/tasks.md)，坐标见 [几何契约](../contracts/geometry.md)，枚举与示例见 [第 8 类](../../schema/categories/08_combat_effects.md)、[输出示例](world_output.json)。

阶段 B 只提取单帧可见决策信息；运动、风险、历史与地图由后端负责，不扩大运行时直读，无法判断用 `null`。19 个 `WorldLabel` 粗类候选全部送专家识别，仅 `landing_shadows` 与 `creeps` 保持两路直达。

## 模块内部

| 字段 | 含义 |
|---|---|
| `WorldDetectionResult.frame_id` | 输入帧标识，仅内部关联。 |
| `candidate_status` / `candidates` | 候选检测状态与候选；`failed`/`timeout`/`skipped` 为未取得结果，非确认无。 |
| `landing_shadows` / `creeps` | 两路直达子任务 `TaskResult`，分别报告落点阴影与水迹的识别状态。 |
| `issues` | 内部诊断，不入最终输出。 |
| `TargetCandidate.target_ref` | 帧内引用：`target_id` 标识候选，`parent_target_id` 仅用于 `boss_part` 指向 `boss`。 |
| `TargetCandidate.box` | 候选可见范围的 `frame_norm` 包围盒。 |
| `detector_label` / `mask_ref` | `detector_label` 为可空粗类标签（19 类，含新增 `indicator`），未知 `null` 走兜底路由；`mask_ref` 为内部 mask 句柄。 |
| `TargetCandidate.score` | 仅用于排序，非危险分或校准概率。 |

## 最终 JSON 直达字段

| 字段 | 含义 |
|---|---|
| `combat_effects.landing_shadows[]` | 坠落、跳落或踩踏前，地面可见的落点预警阴影。每项 `box` 圈出阴影，普通常驻投影不计。 |
| `combat_effects.creeps[]` | 水迹的可见区域。`kind` 表示外观、`box` 表示紧外框、`mask` 保留实际可见形状和孔洞。 |

- `combat_effects.indicators[]` 不是直达数组：由 `WorldLabel.INDICATOR` 粗类候选经专家填充，字段为 `{kind, box, start, end}`（`kind=line`/`target`/`null`），定义见 [第 8 类](../../schema/categories/08_combat_effects.md) 8.7。
- `box` 四界 `x_min`/`y_min`/`x_max`/`y_max` 相对原帧归一化到 `[0,1]`，原点左上角、x 向右、y 向下；候选必有，直达条目个别范围未知时可为 `null`。
- `mask` 非空时为 `{width,height,counts}`：`width`/`height` 为原图像素尺寸，`counts` 自左上角行优先交替记录背景/前景游程，首段为背景。
- 数组 `[]` 表示确认无，`null` 表示整体无法判断；个别未知保留条目，`box`/`kind`/`mask` 可为 `null`（`mask=null` 仅表示形状不可靠，不用矩形代填，不表示无水迹）。来源未知不丢弃、不推断阵营或伤害。
- 投射物仅作粗类候选，最终由专家填充。
