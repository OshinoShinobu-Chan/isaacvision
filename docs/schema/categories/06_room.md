# 第 6 类：房间结构与环境

对应顶层 `room`（`object | null`）；完整字段/枚举与约束见 [schema](../../../schema/model_output.schema.json)，通用 `null`、`box`、坐标约定见 [顶层设计](../top_level.md)。数组字段为 `array | null`：`[]` 确认无，`null` 整体未知；实例逐条、不合并、顺序无义；字段未知用 `null`。

碰撞/可破坏/可交互网格物与家具归 7，投射物/爆炸/水迹/临时特效归 8，背景插画归 1；隐藏门未显现不输出，纯装饰不输出。

## 6.1 `shape`、`floor_box`、`floor_outline`

| 字段 | 作用与独有约束 |
|---|---|
| `shape` | 13 种形状 token 见 schema；`closet_tiny` 为特殊布局视觉分类（非独立 `RoomShape`），未知 `null`。 |
| `floor_box` | 可见地板区域（完整地板与当前视口交集）的轴对齐包围盒；地板上的实体/遮挡不挖空、不扣除遮挡；视口裁剪后只包可见交集；未知 `null`。 |
| `floor_outline` | 可见地板区域（完整地板与当前视口交集）的轮廓，顺时针、不重复首点、归一化 `{x,y}`；普通/矩形通常 4 点；L 形被视口裁剪后按实际可见交集输出，不强制 6 点；地板上的实体不造成孔洞、不扣除遮挡；至少 3 点；未被视口截断处外边界即墙体内边界；未知整体 `null`。 |

- 不输出背景主题/动画/视差/装饰；不按默认布局猜形状。
- 滚动大房间只表达当前视口内可见地板；实测 L 形房间（`RoomShape=9`）右上/左下视口显示不同可见区域，按视口裁剪，不强制 6 个可见顶点。

## 6.2 `doors[]`

| 字段 | 作用与独有约束 |
|---|---|
| `slot` | `DoorSlot` 0~7：0/4 左、1/5 上、2/6 右、3/7 下；0~3 第一槽、4~7 第二槽，用于区分同侧多门。 |
| `type` | 29 种基础门类型 token 见 schema；主题普通门统一 `normal`，不输出楼层主题；锁定/双锁/裂纹/木栏/铁链属于 `state` 或叠加视觉，不另设 type。 |
| `state` | 单一主状态：`open`/`closed`/`locked`/`double_locked`/`cracked`/`barred`/`chained`/`blocked`；无法判断或过渡帧 `null`。`blocked` 仅用于确认封死/不可正常开启的特殊阻挡，不得将 `IsBusted=true` 直接等同 `blocked`。 |
| `box` | 可见范围。 |

- 隐藏门未显现不输出；已炸开的墙洞按 `secret`（炸开时可同时 `IsBusted=true` 且 `IsOpen=true`，呈黑色洞口，不称普通门也不等于 `blocked`）；单帧输出当前状态，不用 `*_change`/跨帧缓存；无法确认开关（如 `STATE_INIT`）时 `state=null`。

## 6.3 `entrances[]`

| 字段 | 作用与独有约束 |
|---|---|
| `type` | `downstairs`=无梯子的下层入口（通常去下一层，`corpse_big` 为例外：进入 Mother 战场而非下一楼层）；`crawlspace`=带梯子入口（进入 Crawl Space）。 |
| `shape` | 11 种视觉形状见 schema，含活板门、各色子宫/腐尸洞、Secret Exit、虚空传送门、`light_beam` 天堂光束、`corpse_big`、`ladder`。 |
| `state` | `idle`/`active`/`inactive`/`transition`/`null`：视觉静置/可见运行或激活/明显停用/切换过渡；仅描述单帧可见外观，不暗示可用、可进入或交互结果。 |
| `box` / `center` | 入口可见范围与可见/交互中心。 |

- `downstairs` 不能配 `ladder`，`crawlspace` 只能配 `ladder` 或 `null`；入口不放入 7.1；`light_beam` 属本类入口而非第 8 类效果；不输出来源/楼层主题/目的地。
- `state` 不推断是否可进入或目的地，未知为 `null`。

## 6.4 `room_type_id`

`RoomType` 整数 ID：仅 `1~29` 或 `null`；`0` 不输出，完整映射见 schema。`25`（TeleEntrance 传送入口）与 `26`（TeleExit 传送出口）允许输出：引擎有定义，实测可通过 `stage 5c` 的 `goto x.teleporter.0` / `x.teleporterexit.0` 强制加载且 `Room:GetType()` 分别为 25/26；仅证明可强制加载，常规自然生成仍待证，只纳入定向测试、不扩自然训练。房间级标签，不替代实例识别，不输出主题；视觉不可靠确定时 `null`，不得默认 `1`。`4`（宝箱房）与 `20`（宝库/Vault）不同。

## 6.5 `functional_decorations[]`

仅输出影响机制或被破坏后改变场景的固定装饰/地面标记。

| 字段 | 作用与独有约束 |
|---|---|
| `kind` | `clean_bedroom_carpet`（炸开生成 Crawl Space 梯子）、`dirty_bedroom_carpet`（满足条件炸开生成活板门）、`dice_floor`（骰子房触发区域）；未知 `null`。 |
| `box` | 可见范围。 |
| `dice_pips` | 点数 `1~6`；仅 `kind=dice_floor` 可非 `null`，地毯类型固定 `null`，无法识别 `null`。 |

- 卧室地毯房间上下文由 `room_type_id`（18/19）表达，不在地毯条重复；妈妈卧室/客厅地毯等纯装饰不输出。

## 6.6 `water_current_direction`

房间整体单值：`none`（确认无）、`up`/`down`/`left`/`right`（水流推动方向）或 `null`（未知/无法判断）；仅允许 `none`、四正向或 `null`，不输出斜向（当前生成路径仅发现四正向，斜向未证实）。实测已验证左向 `(-1,0)`，其余方向未逐向实测；未知为 `null`。

- Dross 格栅房间持续推动玩家、实体与掉落物（方向由格栅流向对侧）；普通水面/积水、倒影/雨滴/水花/涟漪或背景水流纹理不算定向水流。
- 不按多股水柱拆分，不设 `box`/来源；不在第 8 类 `environmental_effects` 重复。
