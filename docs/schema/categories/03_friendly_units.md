# 第 3 类：玩家与友方单位

对应顶层字段：`friendly_units`（`object | null`）。完整结构、枚举与范围见 [schema](../../../schema/model_output.schema.json)。

## 范围与边界

- 3.1 玩家角色及可操作伴生身体；3.2 跟班与友方召唤单位。
- 每个可见实例单独输出，不合并；数组顺序不承载语义。
- `[]` 表示确认无，`null` 表示整体无法判断。
- 只输出单帧可见、直接影响操作的可见状态与位置/范围；玩家主/子身体输出单帧可辨的 `foot_point`/`facing`/`action_phase`，不输出普通动画帧、纯外观换装或套装/变身外观；不跨帧推断运动、风险、历史或地图（由后端负责），无法判断用 `null`。
- 若外观对应飞行等操作状态，只输出状态本身，不输出来源。
- 角色/跟班世界空间蓄力条归本类。
- HUD 血量/道具/主动道具充能条归第 2 类。
- 玩家与跟班发射的泪弹、弹幕、激光、刀、炸弹及跟班投射物归第 8 类。
- 被魅惑/友方化的敌人仍归第 4 类。
- `FamiliarVariant.FORGOTTEN_BODY (900)` 属玩家身体表现，不列入 3.2。

## 3.1 `friendly_units.player_units`

- 每个当前帧可确认的玩家主/子身体输出一条。
- 字段：`character_id`、`role`、`box`、`foot_point`、`facing`、`action_phase`、`state`、`flying`、`shielded`、`charge_bars[]`。
- 先按当前帧可见证据判定 `role`，不得直接读取 `role`；`character_id` 为 `PlayerType` 0~40，仅在已确认 `role=main` 后，才可用既有外部上下文 `player_character_id` 获取/回填；子身体仅在单帧可辨证据充分时输出 `character_id`，无可辨证据为 `null`；不新增游戏直读或隐藏身份读取。
- `foot_point`：当前帧可见落脚/身体支承点，归一化到完整原始帧 `{x,y}`；取对象可见像素（排除阴影、粒子、挂件）中与可见地板接触的最低可见像素带，以其触点横坐标中点标注；悬浮/飞行/附着部件等无地面接触语义时 `null`，被遮挡、裁切或无稳定触点时 `null`；不得用隐藏坐标或推断不可见落脚位置。
- `facing`：仅按当前单帧可见轮廓/五官/武器/朝向性动画归类为 `up`/`up_right`/`right`/`down_right`/`down`/`down_left`/`left`/`up_left` 或 `null`；八向候选像素等价或该实体无方向外观时 `null`；不得用移动速度、瞄准目标、轨迹或隐藏角度推断。
- `action_phase`：仅按当前单帧可见姿态/特效/受击闪白等证据归类：`neutral`=中性/待机，`windup`=可辨前摇/蓄势，`attack`=可辨攻击动作/姿态，`recovery`=可辨收招/恢复，`hurt`=可辨受击/硬直（需独立可见受击特征，不能拿任意变色代替）；无相位语义或多相位不可辨时 `null`；不得用计时器、内部进度或冷却推断，不断言时序、持续时间或下一动作。
- `role` 取 `main`/`sub` 或 `null`，仅按单帧可见证据判断，不直接读取 `role`；`state` 取 `controllable`/`reviving`/`dead` 或 `null`。
- `state`：`controllable`=存活且可操作；`reviving`=复活过程中；`dead`=确认死亡/不可操作；因演出、过渡等暂时不可操作但未确认死亡时不得记为 `dead`，无法判断时用 `null`。
- 多身体组合（Jacob/Esau、The Forgotten/The Soul 等）仅在单帧可辨或同帧证据足以确认时各输出一条，以 `role` 表达从属关系，需要同时操控的身体不归入跟班；不得靠隐藏列表或跨帧记忆补出不可见子体。
- 因死亡/复活过程暂时不可见时，仅当其他同帧证据足以确认该身体存在时才保留条目（`box=null`，用 `state` 表示已确认状态）；禁止读取隐藏列表或跨帧记忆生成/补全子体；无法确认时不输出该条目，无法确认 `state=null`，不得仅因暂时不可操作判死。
- `shielded`：当前是否存在可见护盾指示（如可见光圈/护罩）；仅按单帧可见护盾外观判断，不以无敌状态、受击冷却、持有道具或受击闪光/破裂特效代替；不区分来源；无法判断为 `null`。本次实测仅见 Holy Mantle 蓝白圈，不外推至所有护盾来源；受击闪光不等同仍有盾。
- `charge_bars[]` 为世界空间可见蓄力条列表，每项含 `kind`/`state`（`charging`/`full` 或 `null`）。
- 同一角色可同时存在多条蓄力条，每种外观类型最多一条；`ChargeBars` 关闭时不显示，无可见条时 `[]`。
- `kind` 映射：`generic`=通用蓄力条，`maw_of_the_void`=道具 399，`revelation`=643，`montezumas_revenge`=680，`berserk`=Tainted Samson/PlayerType 27，`sumptorium`=圣血吸管（713；Tainted Eve/PlayerType 26 初始携带，非角色限定，其他角色持有 713 同样可能显示）；无法从可见外观判断时为 `null`。
- 蓄力条只按单帧可见外观判断：`charging`=可见未闭合圆弧/未满蓄力条，`full`=可见闭合整环/满蓄力标记，无法判断 `null`；不依据内部计时、帧数或输入状态推断。本次仅实测 Brimstone、Chocolate Milk 的可见弧/环及释放后消失，不外推其他蓄力类型。
- 每条只输出类型与状态，不输出填充比例、来源身份或坐标；位置由角色 `box` 表达；缺少可靠可见标签时不猜测。

## 3.2 `friendly_units.familiars`

- 每个可见跟班/友方召唤单位单独一条，仅输出 `familiar_id`、`subtype`、`box`、`charge_state`（`none`/`charging`/`full` 或 `null`）。
- `familiar_id` 为本地 `entities2.xml` 中 `EntityType=3`（Familiar）的可见变体 ID，不含 900，完整枚举见 schema。
- 有外观子类型分化的变体输出 `subtype`（如 Dip 201 的 0/1/2/3/4/5/6/12/13/14/20，Twisted Baby 235 的 0/1），无分化或无法判断时为 `null`。
- 蓄力条统一使用通用样式、位于跟班下方，受 `ChargeBars` 设置控制，每个跟班最多一条。
- `charge_state`：`none`=确认无可见蓄力条；`charging`=可见蓄力条未满/未闭合；`full`=可见蓄力条已满/闭合；无法判断 `null`。仅按单帧可见蓄力条外观判断，不依据内部计时或帧数推断。
- 仅 Incubus(80)、Lil Brimstone(61)、Lil Monstro(108)、Lil Abaddon(230)、Lil Gurdy(87)、Lil Spewer(125)、Isaac's Heart(62) 可显示蓄力条；其余变体 `charge_state` 固定为 `none`。
- 机制背景（本地反编译）：Lil Brimstone、Lil Monstro、Lil Abaddon 为 30 帧周期，持饰品 141 时为 15 帧；Lil Gurdy 为 90 帧计时，Lil Spewer 按蓄力/冷却计时，Isaac's Heart 为 30 帧计时；这些计时不作为单帧标签依据，只按可见条状态输出。
- 不输出动作、除蓄力条外的状态、归属关系、血量或来源。
