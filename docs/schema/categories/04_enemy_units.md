# 第 4 类：敌方单位

对应顶层字段：`enemy_units`（`object | null`）。字段结构、完整枚举与约束见 [schema](../../../schema/model_output.schema.json)。

## 范围与边界

- 4.1 普通敌人与敌方小怪，包括非 Boss 敌人及可见变体、冠军变体、敌方召唤或分裂小怪。
- 4.2 Boss、小头目（含七宗罪及强化形态）、固定部件/伴生体与多节身体分节。
- 每个可见实例单独输出，不合并；同一身份多个实例重复输出多条。
- `[]` 表示确认无该类实例，`null` 表示整体无法判断；数组顺序不承载语义。
- 敌人、Boss 与独立部件的落点预警投影统一归第 8 类 8.6 `combat_effects.landing_shadows`。
- Boss 投射物、弹幕、激光、炸弹、爆炸、冲击波、水迹归第 8 类。
- 被 Boss 召唤或分裂的独立普通敌人归 4.1，不放入 `parts[]`。
- 被魅惑/友方化敌人仍归本类并输出 `charm`。
- Boss 血条归第 2 类，房门归第 6 类，机器/乞丐等归第 7 类。
- 不输出普通动画帧、血量、伤害或归属关系；`normal_enemies`/`bosses`/`parts` 输出单帧可见的 `foot_point`/`facing`/`action_phase`；不跨帧推断运动、风险、历史或地图（由后端负责），无法判断用 `null`。

## 4.1 `enemy_units.normal_enemies`

- 字段：`entity_type`、`variant`、`subtype`、`champion`、`box`、`foot_point`、`facing`、`action_phase`、`status_effects`。
- `foot_point`：当前帧可见落脚/身体支承点，归一化到完整原始帧 `{x,y}`；取对象可见像素（排除阴影、粒子、挂件）中与可见地板接触的最低可见像素带，以其触点横坐标中点标注；悬浮/飞行/附着部件等无地面接触语义时 `null`，被遮挡、裁切或无稳定触点时 `null`；不得用隐藏坐标或推断不可见落脚位置。
- `facing`：仅按当前单帧可见轮廓/五官/武器/朝向性动画归类为 `up`/`up_right`/`right`/`down_right`/`down`/`down_left`/`left`/`up_left` 或 `null`；八向候选像素等价或该实体无方向外观时 `null`；不得用移动速度、瞄准目标、轨迹或隐藏角度推断。
- `action_phase`：仅按当前单帧可见姿态/特效/受击闪白等证据归类：`neutral`=中性/待机，`windup`=可辨前摇/蓄势，`attack`=可辨攻击动作/姿态，`recovery`=可辨收招/恢复，`hurt`=可辨受击/硬直（需独立可见受击特征，不能拿任意变色代替）；无相位语义或多相位不可辨时 `null`；不得用计时器、内部进度或冷却推断，不断言时序、持续时间或下一动作。
- `entity_type`/`variant`/`subtype` 为本地 `entities2.xml` 引擎三元组；存在子类型分化时输出 `subtype`。
- 多节普通敌人（如 Tainted Round Worm 244.2 的头与各 Butt 节段）按独立实例放入本数组，不放入 Boss `parts[]`。
- 冻结冰雕 `Frozen Enemy=963` 不输出 `entity_type=963`。
- 冰雕可辨原身份时输出原普通敌人或冠军，并在 `status_effects` 包含 `frozen`；否则身份字段为 `null`，仍输出 `box` 与 `frozen`。

## 4.2 `enemy_units.bosses` 与 `4.2.1 parts[]`

- 4.2 字段：`entity_type`、`variant`、`subtype`、`boss_variant`、`box`、`foot_point`、`facing`、`action_phase`、`status_effects`、`parts`。
- 4.2.1 `parts[]` 字段：`part_type`、`entity_type`、`variant`、`subtype`、`box`、`foot_point`、`facing`、`action_phase`、`status_effects`。
- `bosses[]` 与 `parts[]` 的 `foot_point`/`facing`/`action_phase` 语义同 4.1；部件无地面接触、无方向外观或无相位语义时均为 `null`，不推断隐藏位置或时序。
- `parts[]` 归属关系由嵌套表达，每个可见部件/分节单独输出，不合并。
- `attached_part` 为固定部件/伴生体，具有独立实体身份，填自身 `entity_type`/`variant`/`subtype`（如 Mom's Hand、Mega Satan 左右手、Headless Horseman 的头、Gemini 伴生宝宝/脐带）。
- `body_segment` 为多节 Boss 除头部外的身体分节，头部/主实体留在 `bosses[]`。
- 各分节分别输出 `box`，身份字段固定 `null`。
- Boss 精英/冠军配色只输出在主条目 `boss_variant`，部件不重复。
- 冻结 Boss 或部件可辨原身份时，`status_effects` 包含 `frozen`；否则身份字段可为 `null`。
- Boss 部件/伴生体不能仅凭 `IsBoss()` 判为独立 Boss；被 Boss 召唤或分裂的独立普通敌人归 4.1，不放入 `parts[]`。

## 身份编码与枚举

- 协议使用结构化引擎字段且不输出拼接字符串；内部实体由 `(EntityType, Variant, SubType)` 在 `entities2.xml` 唯一确定。
- 普通敌人 `champion` 对应 `ChampionColor` 0~25。
- Boss 的 `boss_variant` 对应独立 `BossColorIdx`，按 `(EntityType, Variant)` 查 `bosscolors.xml`。
- `champion` 与 `boss_variant` 不能混用；`champion=null` 表示无法判断，不得写成 `none`。
- 视觉命名与引擎枚举名可能不同，如 `dark_cyan` 对应 `ChampionColor.BLACK=5`。
- 完整枚举 token、引擎名映射及配色列表见机器 schema。

## 状态效果 `status_effects`

- 数组元素为 schema 枚举中的可见状态 token，顺序不承载语义且不可重复；`[]` 表示确认无可见状态，`null` 表示整体无法判断。
- 只输出当前帧可辨的可见状态：互斥的头顶状态图标按画面显示优先级过滤，同一实体只输出实际显示的最高优先级图标（已测仅 `Burn > Poison > Fear`，其余优先级待认证）；冰雕、石化、锁链等非图标但清晰可辨的状态外观不受头顶图标优先级覆盖，若其与其他独立可辨且不互斥的状态外观同时可见，可同时输出；禁止依据内部状态 flag 补全画面未显示的状态，也不得输出全部内部状态或外推完整优先级表；无可见状态 `[]`，无法判断 `null`。
- `charm` 合并普通魅惑与永久友好魅惑，不设 `friendly`。
- `petrified` 与 `golden_petrified` 互斥，金色石化不重复输出普通石化。
- `slow` 不区分黑色/白色来源，`baited` 指 Bait/标记而非 `BrimstoneCurse`。
- `frozen` 按冰雕规则处理；`crown`/`skull` 是冠军外观，不属状态效果。
- 不纳入 `Weakness`、`BrimstoneCurse`、`Shrink`、纯视觉粒子、残留血迹或地面水迹（归第 8 类）。
