# 几何与坐标契约

对应实现：`isaacvision/contracts/geometry.py`

定义 `CoordinateSpace` / `Box` / `Point` / `CropSpec`；均不可变、同帧并发只读共享。

## 要点

- 最终协议与模块间语义几何统一用 `frame_norm`：相对完整原始输入帧归一化到 `[0,1]`，原点左上、x 向右、y 向下；内部缩放/裁剪/mask 后须可逆换算回该基准，不得以局部图坐标跨模块传递。`combat_effects.creeps[].box` 与 `combat_effects.landing_shadows[].box` 同为 `frame_norm`。
- `frame_px` 仅用于内部图像操作，不对应最终输出；显式例外是水迹 `combat_effects.creeps[].mask` 使用完整原始帧像素网格（见 [第 8 类 8.4](../../schema/categories/08_combat_effects.md)）。`crop_norm` 仅用于裁剪模块本地适配契约，由适配器双向换算。
- `creeps[].mask` 是最终协议表达可见水迹像素的必需可空字段，非输入遮盖或内部 `mask_ref`；`null` 为形状不可靠，不表示无水迹；`[B]` 输入保持完整原始帧不遮挡。
- 几何不可用（零面积、反转、非有限、越界、部分缺失）时，持有对象将字段整体置为 `None`，不得部分填充或默认零值代替；构造不校验，由调用方/适配层/裁剪适配器保证。
- [HUD 裁剪](../hud/layout.md)分别保存原生像素框 `native_roi_px` 和模型整帧像素框 `roi_px`。模型框向外取整，可能多包含边缘像素。`CropSpec.source_box` 对应实际裁剪的模型框归一化结果；核对原生范围时直接使用 `native_roi_px`。

### `CoordinateSpace`

- `FRAME_PX`（`str`）：完整原始帧像素连续坐标，原点左上，范围 `[0, width] × [0, height]`，允许浮点；仅内部裁剪/缩放/填充/mask（水迹 `mask` 网格为例外）。
- `FRAME_NORM`（`str`）：`FRAME_PX` 按宽高归一化（`x/width`、`y/height`），范围 `[0,1]`；用于最终协议与模块间全部语义几何。
- `CROP_NORM`（`str`）：相对识别输入裁剪画布（含适配器 padding）的归一化空间，`[0,1]`；仅裁剪识别本地契约，不得跨模块传递。

## 字段语义

| 类型 | 字段 | 语义 |
|---|---|---|
| `Box` | `x_min` / `y_min` / `x_max` / `y_max` | `frame_norm` 轴对齐可见范围包围盒，有限数值且 `0 <= x_min < x_max <= 1`、`0 <= y_min < y_max <= 1`；四界须同时有效，不确定时持有字段返回 `None`。 |
| `Point` | `x` / `y` | `frame_norm` 单点，有限且 `0 <= x,y <= 1`；不确定时返回 `None`，不用部分坐标或默认原点代替。 |
| `CropSpec` | `source_box` | `Box`，完整帧 `frame_norm` 选定源区域，须具体有效。 |
| `CropSpec` | `padding` | `tuple[float, float, float, float]`，顺序 `(left, top, right, bottom)`，单位同 `frame_norm`；四个非负有限值，padding 后可超整帧（适配器裁切/填充并换算），默认 `(0.0, 0.0, 0.0, 0.0)`。 |
| `CropSpec` | `mask_ref` | `str \| None`，可选内部 mask 引用句柄；`None` 未指定，不进最终输出。 |
