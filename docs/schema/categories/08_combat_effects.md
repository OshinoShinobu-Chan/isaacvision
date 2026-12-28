# 第 8 类：动态战斗与临时效果

顶层字段 `combat_effects`（`object | null`），适用 Repentance v1.7.9b 单人。枚举、编号与约束见 [model_output.schema.json](../../../schema/model_output.schema.json)；示例见 [world_output.json](../../architecture/world_detection/world_output.json)、[输出说明](../../architecture/world_detection/output.md)。

## 通用规则

- 八个子字段 `projectiles`、`beams_and_melee`、`bombs`、`area_effects`、`creeps`、`environmental_effects`、`landing_shadows`、`indicators` 均为 `array | null`：整体失败为 `null`，确认无为 `[]`，单项未知用 `null`。数组无序，同一实例不得跨子类重复输出。
- 只输出单帧可见内容：8.1/8.2/8.3/8.6/8.7 不判断来源或阵营；8.1/8.4 来源未知仍输出；运动、风险、历史与地图由后端负责；未知用 `null`。

## 8.1 `combat_effects.projectiles` 泪弹与弹幕投射物

- 字段：`kind`（`tear`/`projectile`，只按可辨外观）、`variant`（对应 `kind` 的 Variant ID，`tear` 0~50、`projectile` 0~9/11~16，仅按外观判断）、`box`（可见框）。
- `projectile` 排除 `10`：常规可达性未证，强制创建组不作可见正例；仅按可辨外观编号，不因来源未知删除实例。
- 形态不可辨时 `kind`/`variant=null`，仍保留可见 `box`，不删实例或置整体 `null`；不预测来源/阵营、伤害、射速、穿透等不可见属性。瞬时水花/poof/火花/拖尾不输出；激光/刀剑归 8.2，炸弹/火箭归 8.3，水迹归 8.4。

## 8.2 `combat_effects.beams_and_melee` 激光、光束与刀/近战弹体

- 字段：`kind`、`variant`、`subtype`（仅 `laser` 在视觉可辨且符合协议专属子型时输出 `3`，否则 `null`）、`box`、`start`/`end`（可见长轴起/终点：光束起止、刀剑柄至尖端）。
- `subtype` 仅保留可辨专属 `3`，否则 `null`；schema 只允许 `3`/`null`，不强制新增 `2`，也不一律输出 `3`。实测 7.2.3 可达，但 7.2.2 与 7.2.3 均呈 Laser0 细环，单看细环无法区分 `2`/`3`，此时均填 `null`；不靠细环猜 `2`/`3`，也不将 `3` 限定为 7.1.3。
- 超出画面时 `box` 与 `start`/`end` 只取画面内可见段；圆环、非线状 slash 等无法确定长轴时 `start`/`end` 为 `null`，仅保留 `box`。不判断来源/阵营；固定门/楼梯/天堂光束入口归 6 类，商店价格尖刺归 7.5，爆炸/冲击波归 8.3；可见瞄准/追踪线、靶标归 8.7 `indicators`，不放入本类；已生效光束/近战本体归本类。

## 8.3 `combat_effects.bombs` 与 `combat_effects.area_effects` 活动炸弹、爆炸与功能性范围效果

### 8.3.1 `bombs[]` 活动炸弹

- 字段：`kind`（`EntityBomb` 可见类型，枚举见 schema）、`box`（最终可见本体紧框，含本体贴图中的引信，排除独立绘制的火花、粒子、背景光晕与常驻阴影）、`flashing`（`bool | null`）。
- 火花不单标；不得补全被遮挡或出画的本体，只取最终可见本体像素紧框；不得由火花推断 `flashing`，也不得凭隐藏 ID 或计时器标注 `kind`/`flashing`。
- `flashing` 仅描述单帧可判定的加色亮帧：`true`=当前帧可见加色亮帧；`false`=普通帧外观可辨且确认非亮帧；`null`=未提供该视觉态或无法判断。本地 v1.7.9b 资源核对显示 `004.000_bomb.anm2` 的 Pulse 有加色，`004.019`/`004.020` 无加色；不据此推断倒计时、爆炸时间、剩余时间、闪烁周期或是否即将爆炸。
- 活动炸弹含已放置/可移动/投掷中/倒计时中/飞行中的炸弹与火箭；地面可拾取炸弹归 7.3、场景 `tnt`/`tnt_movable` 归 7.1，不放入本类；火箭/巨型火箭归本类不归 8.1。不输出倒计时/伤害/半径/来源/阵营/可推动性；爆炸时在 `area_effects` 输出。

### 8.3.2 `area_effects[]` 爆炸与功能性范围效果

- 字段：`kind`（功能性效果枚举见 schema）、`box`、`center`（可见中心，非中心型为 `null`）。
- 只输出有实际碰撞/伤害/吸附/束缚/增益玩法的效果；落点预警投影统一归 8.6，可见瞄准/追踪线、靶标归 8.7 `indicators`，攻击环不归 `indicators`；其余纯预警标记/贴花/残影/碎屑/烟尘/粒子/闪屏/震动不输出，临时效果仅当前帧可见时输出。同一效果的多个视觉层合并为一条，同位置明显不同的独立功能效果分别输出。固定岩浆/地刺/火堆/障碍归 7.1，`shop_spikes` 归 7.5，`Heaven Door`/`Dice Floor` 归 6.3/6.5；敌人自身 `chained` 属 4.1。

## 8.4 `combat_effects.creeps` 地面水迹（Creep）

- 字段：`kind`（8 色外观枚举及 Effect 来源见 schema，只按可见颜色，不可辨为 `null` 且仍独立合并、保留可靠 `mask`）、`box`（可见框；`mask` 非空时必须等于前景紧外框的半开归一化）、`mask`（原图可见像素 RLE；`null` 仅表示形状不可靠，不代填矩形、不表示无水迹）。
- 合并与边界：每个 `kind`（含 `null`）独立输出；同 `kind` 按 8 邻域连通合并，不连通或不同 `kind` 分别输出；异色重叠分别输出各自可见像素与 `mask`，遮挡、孔洞不外推补全。不推断来源/阵营、伤害、持续时间或减速/治疗，非真实碰撞区；消失/被覆盖则下一帧不输出；静态积水、水花/涟漪/雨滴/飞溅粒子不输出；不放入 `environmental_effects`，Dross 定向水流归 6.6。

### 8.4.1 `mask` 可见像素游程编码

- 非空时仅含 `{width,height,counts}`，可完整还原该片水迹可见像素：`width`/`height` 为完整原始帧正整数尺寸；`counts` 自左上角行优先扫描（x 快变、跨行连续），首段为背景（可为 `0`），其后前景/背景严格交替且每段为正整数、至少 2 段，总和为 `width * height`；前景非空且按 8 邻域连通。
- `mask` 非空时 `box` 必须非空，且 `x_min=min_col/width`、`x_max=(max_col+1)/width`、`y_min=min_row/height`、`y_max=(max_row+1)/height`。`counts` 中背景只表示不属于该片水迹的像素（可含异色水迹或遮挡物），不能反推该处无水迹；`mask=null` 时保留可确定的可见 `box`，不得矩形代填。

## 8.5 `combat_effects.environmental_effects` 玩法相关环境视觉效果

- 字段：`kind`（仅 `explosive_gas_cloud`）、`box`（整团可见气云，不框选来源敌人）。
- 仅收录 Dross 可被爆炸连锁引爆的气体云；同一团一条、分散分别输出，消失不输出；不输出生成者/残留时间/倒计时。排除环境薄雾（`MIST`）、烟雾/蒸汽/灰尘、雨/闪电/水面倒影/涟漪/水花、粒子/闪光、光照/滤镜/震动等无交互效果；不放入 `area_effects`/`creeps` 或房间属性，Dross 定向水流归 6.6。

### 8.5.1 `explosive_gas_cloud` 边界

- 仅输出可见气云范围；普通雾气/水汽/烟尘不得误判。

## 8.6 `combat_effects.landing_shadows` 落点预警投影

- 字段：每项仅含 `box`（可见框）。
- 所有视觉可辨的坠落/跳落/踩踏落点预警投影统一为一类，包含敌人、Boss、独立部件及非敌人效果，不按来源/阵营拆分，来源或本体未知仍输出。投影与本体/8.3 实际效果分别表达，互不并入对方框；与 8.7 `indicators`、8.2 光束互斥，同一视觉元素只归一类，不放入 `indicators`。不推断来源/本体身份/落点/时间/伤害，也不据此生成或补全 `normal_enemies`/`bosses`/`parts`。排除常驻、装饰和非下落投影。

## 8.7 `combat_effects.indicators` 可见瞄准/追踪线与靶标

- `indicators` 为 `array | null`：整体无法判断为 `null`，确认无为 `[]`；每项所有字段必填，单项未知用 `null`。
- 每项字段：`kind`（`line`/`target`/`null`）、`box`（可见框或 `null`）、`start`/`end`（可见端点 `{x,y}` 或 `null`）。
- `kind=line` 表示可见瞄准/追踪线（如本地 v1.7.9b 反编译及资源候选中的 `1000.30` 虚线，未实机验证），`start`/`end` 取可见线段两端；线段有可见方向时按可见方向（起点→终点）输出，否则两端按 `(x,y)` 字典序输出（先比较 x，再比较 y）；无法确定时为 `null`。`kind=target` 表示可见靶标/瞄准标记（如 `1000.30` 靶标候选），与 `kind=null` 等非线形态固定 `start=end=null`。
- 只包含当前帧独立可见的瞄准/追踪线、靶标；独立可见标记可与本体/实体共存，不因本体已输出而丢弃。排除攻击环、纯装饰、已生效光束/近战（归 8.2）和落点预警阴影（归 8.6）；同一视觉元素不得跨类重复输出。
- 本地 v1.7.9b 反编译及资源候选仅证实 `1000.30` 可见靶标及虚线候选，均未实机验证；`1000.153`、`1000.190`、`1000.198` 等仅作候选，不得仅由外观断言前摇、未来威胁、阵营、伤害、触发时间或命中；后端结合运动、风险、历史与地图判断。
