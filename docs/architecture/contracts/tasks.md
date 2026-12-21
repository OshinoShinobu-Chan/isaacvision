# 任务契约：`TaskStatus` / `TargetRef` / `TargetCandidate` / `TaskRoute` / `TaskRequest` / `RecognizedFragment` / `ModuleIssue` / `TaskResult`

对应实现：`isaacvision/contracts/tasks.py`

## 说明

本模块定义任务执行状态、目标候选关联、路由/请求契约以及识别结果契约：`TaskStatus` 描述中间识别任务的执行状态，`TargetRef` 是单帧内的目标关联句柄，`TargetCandidate` 是世界目标检测阶段产出的候选目标，`TaskRoute` 描述路由阶段产生的任务调用决策，`TaskRequest` 是传递给单个任务模块的输入信封，`RecognizedFragment` 是任务输出的识别字段片段，`ModuleIssue` 记录内部诊断，`TaskResult` 是任务返回的结果信封。这些对象将检测候选、路由、裁剪、识别片段与融合结果关联起来，均为不可变对象，可在同一帧的并发任务间只读共享。

## 注意事项

- `TaskStatus` 中 `OK` 与 `PARTIAL` 状态的结果可以携带字段片段；`FAILED`、`TIMEOUT`、`SKIPPED` 状态的结果不携带字段片段，融合阶段将其声明范围按缺失处理并填入 `None`（序列化后为 JSON `null`），不得自动转换为 `[]`、`False` 或 `0` 等其他具体值。
- 任务异常或超时被隔离在该任务边界内，由执行器转换为对应状态，不向其他并行分支传播。
- `TargetRef` 及其 `target_id`/`parent_target_id` 仅用于当前帧内部的关联，不是游戏对象身份，不得跨帧传递，也不得进入最终输出 JSON。
- `TargetCandidate.box` 必须是具体有效的 `frame_norm` 包围盒；检测器无法给出有效包围盒时不生成候选（记录内部问题），不能以 `box=None` 的候选进入裁剪/路由。
- 同一目标的多个任务共享同一个 `target_ref`；嵌套或从属目标通过 `TargetRef.parent_target_id` 关联父目标。
- `detector_label` 是检测器粗类别，检测到目标但粗类别未知时可为 `None`；精类别由后续专家任务识别。
- `mask_ref` 是可选内部 mask 句柄，不得进入最终输出。
- `TaskRoute.route_id` 与 `TaskRequest.request_id` 均为帧内内部关联句柄，不进入最终输出；一个目标可生成多个 `TaskRoute`，每个路由各自声明其任务输入与输出范围。
- `RecognizedFragment.output_path` 与字段所有权由识别任务契约预先声明，`payload` 必须提交声明范围内的完整子树；`TaskResult.fragments` 在非成功状态下必须为空，`issues`/`ModuleIssue` 仅用于内部诊断，均不进入最终输出。
- 本契约类在构造时不执行运行时校验；字段约束由调用方、检测阶段和输入适配层在创建对象前保证。

## 字段语义

### `TaskStatus`

`TaskStatus` 为字符串枚举，表示单个中间任务的执行状态：

- `OK`（`"ok"`）：任务执行完成，输出覆盖其声明范围；字段按协议语义取具体值或 `None`。
- `PARTIAL`（`"partial"`）：任务在部分声明范围产出了有效片段，其余范围未完成或不可用；融合阶段接受已有片段，未覆盖字段按缺失处理。
- `FAILED`（`"failed"`）：任务无法产出可用片段（例如输入无效、模型异常或内部错误）。
- `TIMEOUT`（`"timeout"`）：任务未在时限内完成。
- `SKIPPED`（`"skipped"`）：任务未被调用，或因路由/前置条件被跳过。

### `TargetRef`

- `target_id`（`str`）：当前帧内唯一的目标临时句柄，用于关联该目标的检测候选、路由、任务请求、识别片段和融合结果。
- `parent_target_id`（`str | None`）：可选的帧内父目标句柄，用于嵌套或从属目标；`None` 表示顶层目标、无父级关系。

### `TargetCandidate`

- `target_ref`（`TargetRef`）：标识该候选目标的帧内引用。
- `box`（`Box`）：候选目标在完整输入帧 `frame_norm` 空间中的可见范围包围盒；相对整张输入帧归一化到 `[0, 1]`，原点左上角，x 向右、y 向下，必须满足 `Box` 的有限数值与有效边界约束。
- `detector_label`（`str | None`）：检测器给出的粗类别标签；`None` 表示粗类别未知。
- `mask_ref`（`str | None`）：可选的候选可见 mask 内部句柄；`None` 表示未关联 mask。

### `TaskRoute`

任务路由阶段生成的路由决策，描述一次任务调用的任务类型及可选的裁剪/上下文配置：

- `route_id`（`str`）：当前帧内该路由决策的关联标识，用于关联任务执行过程；属于内部句柄，不进入最终输出。
- `task_type`（`str`）：要调用的任务契约标识。
- `target_ref`（`TargetRef | None`）：与该路由关联的帧内目标引用；HUD、房间等非目标任务为 `None`。
- `crop_spec`（`CropSpec | None`）：该任务输入准备使用的可选裁剪描述；`None` 表示不需要特定裁剪配置（如整帧任务）。
- `context_refs`（`tuple[str, ...]`）：可选的允许使用的上下文或已识别信息引用，默认空元组；任务不得依赖未声明的全局状态。

### `TaskRequest`

传递给单个任务模块的输入信封，将一次任务调用与帧标识、请求标识、任务契约及允许的输入引用绑定起来：

- `frame_id`（`int`）：当前处理帧的采集会话内帧标识，必须与对应 `FrameInput.frame_id` 一致并在任务执行期间保持不变。
- `request_id`（`str`）：当前帧内单次任务调用的请求标识，属于内部关联句柄，不进入最终输出。
- `task_type`（`str`）：执行的任务契约标识。
- `inputs`（`Mapping[str, Any]`）：该任务允许使用的已声明输入引用（如图像/裁剪/mask 引用、`target_ref`、外部上下文引用等）；任务不得依赖未声明全局状态，调用方应按只读方式使用该映射。
- `contract_version`（`str`）：任务契约接口的版本标识，独立于最终输出 `schema_version`，不进入最终输出。

### `RecognizedFragment`

任务模块提交的识别输出单元，将一个完整的最终 schema 子树/字段值与其声明的输出路径及可选目标引用关联起来：

- `output_path`（`str`）：该片段对应的最终 schema 字段路径或数组元素路径模板，必须由任务契约预先声明；不得返回未声明路径。
- `payload`（`Any`）：该路径下符合最终 schema 语义的完整 JSON 兼容子树或值；字段名、类型和 `None`/JSON `null` 语义必须与最终 schema 一致，必填键齐全，未知值用 `None` 而非缺失键表示。
- `target_ref`（`TargetRef | None`）：对象级片段的帧内目标引用；HUD、房间等非对象字段为 `None`；属于内部句柄，不进入最终输出。一个目标可产生多个互补片段，由融合层按 `target_ref` 与输出路径组装。

### `ModuleIssue`

模块产生的内部诊断问题记录：

- `code`（`str`）：简短的机器可读问题代码。
- `message`（`str`）：可选的人类可读描述，默认空字符串。
- `details`（`Mapping[str, Any] | None`）：可选的附加结构化诊断信息；`None` 表示无附加信息。
- 仅用于内部可观测性，不进入最终输出 JSON，也不改变最终字段的 `None`/缺失语义。

### `TaskResult`

单个任务模块返回的结果信封，报告一次任务调用的执行状态、产生的识别片段及可选内部诊断：

- `request_id`（`str`）：产生该结果的任务请求标识，必须与对应 `TaskRequest.request_id` 一致；属于内部关联句柄，不进入最终输出。
- `status`（`TaskStatus`）：任务执行状态。
- `fragments`（`tuple[RecognizedFragment, ...]`）：成功的识别字段片段；`OK`/`PARTIAL` 状态可携带，`FAILED`/`TIMEOUT`/`SKIPPED` 状态应保持空元组，默认空元组。
- `issues`（`tuple[ModuleIssue, ...]`）：可选的内部诊断问题，默认空元组；不进入最终输出。
