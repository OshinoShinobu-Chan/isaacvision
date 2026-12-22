# 任务契约

对应实现：`isaacvision/contracts/tasks.py`、`isaacvision/contracts/world.py`

定义任务状态、关联、路由/请求、片段、诊断与世界检测结果类型；均不可变、同帧并发只读共享。世界检测边界见 [世界目标检测](../world_detection/README.md)。

## 关键约束

- `OK`/`PARTIAL` 可携带片段，`FAILED`/`TIMEOUT`/`SKIPPED` 必须无片段。失败、超时或跳过范围按缺失填 `None`（JSON `null`），不可转 `[]`、`False`、`0`。异常/超时隔离在任务边界内，由执行器转对应状态。
- `TaskRequest.contract_version` 独立于输出 `schema_version`（当前 2.0），不进最终输出。
- `TargetRef` 仅帧内关联，不跨帧、不进最终 JSON。同目标多任务共享 `target_ref`。
- `TargetCandidate` 无有效框时不生成候选（记内部问题），不得以 `box=None` 进入裁剪/路由。
- `mask_ref`、`route_id`、`request_id` 等内部句柄不进最终输出。水迹可见像素 mask 直接写入 schema 2.0 `creeps[]`。一目标可生成多个 `TaskRoute`。
- `WorldLabel` 固定 19 个粗类（含新增 `indicator`，经专家识别）；原落点预警投影与水迹两路子任务直达，不设 `WorldLabel`、不路由专家。
- `issues`/`ModuleIssue` 仅内部诊断，不进最终输出，也不改变字段 `None`/缺失语义。
- 构造不执行运行时校验，约束由调用方、检测阶段与适配层前置保证。

## 字段语义

`TaskStatus` 字符串枚举：`OK`（`"ok"`）完成并覆盖声明范围，字段取具体值或 `None`。`PARTIAL`（`"partial"`）仅部分范围有效，其余按缺失。`FAILED`（`"failed"`）不可用（输入无效/异常/内部错误）。`TIMEOUT`（`"timeout"`）超时。`SKIPPED`（`"skipped"`）未调用或因路由/前置跳过。

| 字段（类型） | 语义 |
|---|---|
| `TargetRef.target_id`（`str`） | 帧内唯一临时句柄。 |
| `TargetRef.parent_target_id`（`str \| None`） | 可选帧内父句柄，`None` 为顶层。世界检测中仅用于 `boss_part -> boss`。 |
| `TargetCandidate.target_ref`（`TargetRef`） | 候选帧内引用。 |
| `TargetCandidate.box`（`Box`） | 完整帧 `frame_norm` 可见范围包围盒，须有效。 |
| `TargetCandidate.detector_label`（`str \| None`） | 检测器粗类标签。世界检测取 `WorldLabel` 值，`None` 表示粗类未知。 |
| `TargetCandidate.mask_ref`（`str \| None`） | 可选可见 mask 内部句柄，`None` 表示未关联。 |
| `TargetCandidate.score`（`float \| None`） | 排序置信分（非校准概率），有限且位于 `[0,1]`。默认 `None` 仅兼容旧调用方。世界检测必须填入。`detector_label=None` 时为存在分。 |
| `TaskRoute.route_id`（`str`） | 帧内路由关联标识。 |
| `TaskRoute.task_type`（`str`） | 任务契约标识。 |
| `TaskRoute.target_ref`（`TargetRef \| None`） | 关联的帧内目标，HUD、房间等非目标任务为 `None`。 |
| `TaskRoute.crop_spec`（`CropSpec \| None`） | 可选裁剪描述，`None` 表示无需特定裁剪（如整帧任务）。 |
| `TaskRoute.context_refs`（`tuple[str, ...]`） | 允许使用的上下文或已识别引用，默认空元组。任务不得依赖未声明的全局状态。 |
| `TaskRequest.frame_id`（`int`） | 采集会话内帧标识，须与 `FrameInput.frame_id` 一致。 |
| `TaskRequest.request_id`（`str`） | 帧内单次任务调用请求标识。 |
| `TaskRequest.task_type`（`str`） | 执行的任务契约标识。 |
| `TaskRequest.inputs`（`Mapping[str, Any]`） | 允许使用的已声明输入引用（图像、裁剪、mask、`target_ref`、外部上下文等），只读。 |
| `TaskRequest.contract_version`（`str`） | 任务契约接口版本，独立于 `schema_version`。 |
| `RecognizedFragment.output_path`（`str`） | 最终 schema 字段或数组元素路径模板，须预先声明，不得返回未声明路径。 |
| `RecognizedFragment.payload`（`Any`） | 该路径下符合最终 schema 的完整 JSON 兼容子树/值。必填键齐全，未知用 `None` 而非缺失键。 |
| `RecognizedFragment.target_ref`（`TargetRef \| None`） | 对象级片段的帧内引用，HUD、房间等非对象字段为 `None`。一目标可产多个互补片段，由融合层按引用与路径组装。 |
| `ModuleIssue.code`（`str`） | 简短机器可读问题代码。 |
| `ModuleIssue.message`（`str`） | 可选人类可读描述，默认空串。 |
| `ModuleIssue.details`（`Mapping[str, Any] \| None`） | 可选结构化诊断信息，`None` 表示无附加信息。 |
| `TaskResult.request_id`（`str`） | 须与对应 `TaskRequest.request_id` 一致。 |
| `TaskResult.status`（`TaskStatus`） | 执行状态。 |
| `TaskResult.fragments`（`tuple[RecognizedFragment, ...]`） | 成功片段。`OK`/`PARTIAL` 可携带，其余状态必须为空元组，默认空元组。 |
| `TaskResult.issues`（`tuple[ModuleIssue, ...]`） | 可选内部诊断，默认空元组。 |

`WorldLabel` 为固定 19 个粗类的字符串枚举（第 19 类为 `indicator`，经专家识别；对应 `combat_effects.indicators`，仅描述当前可见瞄准/追踪线或靶标，不推断前摇、阵营、危险）；完整分组与取值见 [世界目标检测](../world_detection/README.md)。

| `WorldDetectionResult` 字段（类型） | 语义 |
|---|---|
| `frame_id`（`int`） | 采集会话内帧标识，须与 `FrameInput.frame_id` 一致。仅内部关联，不进入最终输出。 |
| `candidate_status`（`TaskStatus`） | 候选检测状态。`ok` 允许空候选，`partial` 须至少一个有效候选，其余状态候选须为空元组。 |
| `candidates`（`tuple[TargetCandidate, ...]`） | 世界目标候选。`target_id` 帧内唯一，父引用遵守 `TargetRef` 约束。标签为 `WorldLabel` 或 `None`，`score` 有限且在 `[0,1]` 内，`box` 始终有效非空。`indicator` 粗类候选按路由送专家，不直达。 |
| `landing_shadows` / `creeps`（`TaskResult`） | 落点预警投影 / 地面水迹两路直达。`output_path` 分别固定为 `combat_effects.landing_shadows` / `combat_effects.creeps`。 |
| `issues`（`tuple[ModuleIssue, ...]`） | 可选内部诊断，默认空元组，不进入最终输出。 |

- `WorldDetectionResult` 同前向读取完整不遮盖的原始帧。两路子任务 `request_id` 不同且非空，状态独立。
- 子任务 `ok`/`partial` 时恰好提交一个 `target_ref=None` 的完整数组 `RecognizedFragment`。`ok` 允许 `[]`，`partial` 必须非空。其余状态为零片段，映射为缺失或 `null`，不得推导为 `[]`。数组、几何与 `mask` 语义见 [第 8 类](../../schema/categories/08_combat_effects.md) 与 [几何契约](geometry.md)。
- 像素级连通性与前景紧外框由最终校验层负责。
