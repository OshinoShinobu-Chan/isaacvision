# 第 8 类：动态战斗与临时效果

对应顶层字段：`combat_effects`（`object | null`）。

## 范围与边界

- 仅针对《以撒的结合：忏悔》（Repentance）v1.7.9b 单人游戏；不包含《忏悔+》及其他版本。
- 8.1 **泪弹与弹幕投射物**：玩家、跟班、友方、敌方等产生的各类可见泪弹与普通弹幕（`EntityTear`、`EntityProjectile`）。
- 8.2 **激光、光束与刀/近战弹体**：各类可见激光/光束（Brimstone、Tech 系列、敌方激光等）与刀、剑、斧、骨棒、镰刀等飞行/近战攻击体。
- 8.3 **活动炸弹、爆炸、冲击波与功能性范围效果**：已放置/可移动/投掷/倒计时中的各类活动炸弹；爆炸、冲击波、火焰波/火焰喷射、岩浆喷发、动态尖刺、连锁闪电、黑洞/吸附、束缚、神圣/炼狱等功能性范围效果。
- 8.4 **地面水迹（Creep）**：玩家、跟班、敌人、道具产生的各类动态地面液体/水迹；按视觉连续区域划分并合并。
- 8.5 **玩法相关环境视觉效果**：自身直接影响玩法的可见环境效果，当前仅纳入 Dross 中可被爆炸连锁引爆的气体云（定向水流作为房间属性归第 6 类 6.6 `room.water_current_direction`）。
- **不识别来源或阵营归属**：8.1/8.2/8.3 中玩家、跟班、友方、敌方产生的同类可见效果可能外观相同或相近，仅按可见形态、类型、位置与范围输出；不输出“玩家弹幕/敌方弹幕”等归属。
- **所有字段允许 `null`**：表示识别失败/未知/不适用；`[]` 表示确认没有该类实例，`null` 表示该类整体识别失败或无法判断。函数式字段（如 `variant`）不适用时按对应约束固定为 `null`。
- **数组顺序不承载语义**：每个可见实例单独一条，同一可见实例不得在多个子类中重复输出。

```json
"combat_effects": {
  "projectiles": [
    {
      "kind": "tear",
      "variant": 0,
      "box": {
        "x_min": 0.52,
        "y_min": 0.48,
        "x_max": 0.55,
        "y_max": 0.53
      }
    }
  ],
  "beams_and_melee": [
    {
      "kind": "laser",
      "variant": 1,
      "subtype": null,
      "box": {
        "x_min": 0.42,
        "y_min": 0.42,
        "x_max": 0.72,
        "y_max": 0.47
      },
      "start": {"x": 0.42, "y": 0.445},
      "end": {"x": 0.72, "y": 0.445}
    },
    {
      "kind": "knife",
      "variant": 0,
      "subtype": null,
      "box": {
        "x_min": 0.24,
        "y_min": 0.51,
        "x_max": 0.30,
        "y_max": 0.58
      },
      "start": {"x": 0.24, "y": 0.545},
      "end": {"x": 0.30, "y": 0.545}
    }
  ],
  "bombs": [
    {
      "kind": "bomb",
      "box": {
        "x_min": 0.47,
        "y_min": 0.39,
        "x_max": 0.53,
        "y_max": 0.48
      }
    }
  ],
  "area_effects": [
    {
      "kind": "explosion",
      "box": {
        "x_min": 0.42,
        "y_min": 0.35,
        "x_max": 0.58,
        "y_max": 0.52
      },
      "center": {"x": 0.50, "y": 0.435}
    },
    {
      "kind": "shockwave",
      "box": {
        "x_min": 0.35,
        "y_min": 0.30,
        "x_max": 0.65,
        "y_max": 0.58
      },
      "center": {"x": 0.50, "y": 0.44}
    }
  ],
  "creeps": [
    {
      "kind": "green",
      "box": {
        "x_min": 0.22,
        "y_min": 0.58,
        "x_max": 0.41,
        "y_max": 0.67
      }
    }
  ],
  "environmental_effects": [
    {
      "kind": "explosive_gas_cloud",
      "box": {
        "x_min": 0.58,
        "y_min": 0.34,
        "x_max": 0.68,
        "y_max": 0.46
      }
    }
  ]
}
```

`combat_effects` 整体识别失败时为 `null`；6 个子字段各自整体识别失败或无法判断时为 `null`，确认无可见实例时为 `[]`。

## 8.1 `combat_effects.projectiles` 泪弹与弹幕投射物

对应分类 8.1，类型：`array | null`。

| 字段 | 类型 | 说明 |
|---|---|---|
| `kind` | enum \| null | `tear`=`EntityTear`（`EntityType=2`）；`projectile`=`EntityProjectile`（`EntityType=9`）；无法判断时为 `null` |
| `variant` | int \| null | `kind` 命名空间下的引擎 `Variant` ID；`tear` 允许 `0~50`，`projectile` 允许 `0~16`；`kind=null` 或无法判断时为 `null` |
| `box` | box \| null | 该投射物的可见范围归一化包围盒；无法确定时为 `null` |

### `kind=tear` 的 `variant` 映射（`EntityType=2`，`0~50`）

| `variant` | 本地资源/英文名 | 中文译名 |
|---:|---|---|
| 0 | Tear | 普通泪弹 |
| 1 | Blood Tear | 血泪 |
| 2 | Tooth Tear | 牙齿泪弹 |
| 3 | Metallic Tear | 金属泪弹 |
| 4 | Bob's Head Tear | 鲍勃的头泪弹 |
| 5 | Fire Tear | 火焰泪弹 |
| 6 | Dark Matter Tear | 暗物质泪弹 |
| 7 | Mysterious Tear | 神秘泪弹 |
| 8 | Scythe Tear | 镰刀泪弹 |
| 9 | Chaos Card Tear | 混沌卡泪弹 |
| 10 | Lost Contact Tear | 失联泪弹 |
| 11 | Cupid Tear | 丘比特泪弹 |
| 12 | Cupid Blood Tear | 丘比特血泪 |
| 13 | Nail Tear | 钉子泪弹 |
| 14 | Pupula Tear | 瞳孔泪弹 |
| 15 | Pupula Blood Tear | 瞳孔血泪 |
| 16 | God's Flesh Tear | 神之血肉泪弹 |
| 17 | God's Flesh Blood Tear | 神之血肉血泪 |
| 18 | Diamond Tear | 钻石泪弹 |
| 19 | Explosivo Tear | 爆炸泪弹 |
| 20 | Coin Tear | 硬币泪弹 |
| 21 | Multidimensional Tear | 多维泪弹 |
| 22 | Stone Tear | 石头泪弹 |
| 23 | Nail Blood Tear | 钉子血泪 |
| 24 | Glaucoma Tear | 青光眼泪弹 |
| 25 | Glaucoma Blood Tear | 青光眼血泪 |
| 26 | Booger Tear | 鼻屎泪弹 |
| 27 | Egg Tear | 蛋泪弹 |
| 28 | Razor Tear | 剃刀泪弹 |
| 29 | Bone Tear | 骨头泪弹 |
| 30 | Black Tooth Tear | 黑牙泪弹 |
| 31 | Needle Tear | 针泪弹 |
| 32 | Belial Tear | 彼列泪弹 |
| 33 | Pop Tear | 爆裂泪弹 |
| 34 | Pop Blood Tear | 爆裂血泪 |
| 35 | Balloon Tear | 气球泪弹 |
| 36 | Hungry Tear | 饥饿泪弹 |
| 37 | Brimstone Balloon Tear | 硫磺火气球泪弹 |
| 38 | Bomb Balloon Tear | 炸弹气球泪弹 |
| 39 | Fist Tear | 拳头泪弹 |
| 40 | Grid Tear | 网格泪弹 |
| 41 | Ice Tear | 冰泪弹 |
| 42 | Rock Tear | 岩石泪弹 |
| 43 | Key Tear | 钥匙泪弹 |
| 44 | Bloody Key Tear | 血钥匙泪弹 |
| 45 | Eraser Tear | 橡皮擦泪弹 |
| 46 | Fire Tear | 火焰泪弹 |
| 47 | Sword Tear | 剑泪弹 |
| 48 | Spore Tear | 孢子泪弹 |
| 49 | Tech Sword Tear | 科技剑泪弹 |
| 50 | Fetus Tear | 胎儿泪弹 |

### `kind=projectile` 的 `variant` 映射（`EntityType=9`，`0~16`）

| `variant` | 本地资源/英文名 | 中文译名 |
|---:|---|---|
| 0 | Projectile | 普通弹幕 |
| 1 | Bone Projectile | 骨弹幕 |
| 2 | Purple Fire Projectile | 紫色火焰弹幕 |
| 3 | Puke Projectile | 呕吐弹幕 |
| 4 | Tear Projectile | 泪弹弹幕 |
| 5 | Corn Projectile | 玉米弹幕 |
| 6 | Hush Projectile | Hush 弹幕 |
| 7 | Coin Projectile | 硬币弹幕 |
| 8 | Grid Projectile | 网格弹幕 |
| 9 | Rock Projectile | 岩石弹幕 |
| 11 | Meat Projectile | 肉块弹幕 |
| 12 | Steven Projectile | 史蒂文弹幕 |
| 13 | Feather Projectile | 羽毛弹幕 |
| 14 | Lava Projectile | 岩浆弹幕 |
| 15 | Head Projectile | 头颅弹幕 |
| 16 | Eyeball Projectile | 眼球弹幕 |

说明：本地 `entities2.xml` 中 `EntityType=9` 不存在 `variant=10`，该编号无对应投射物；其余 `0~9`、`11~16` 为完整有效映射。

说明：

- 泪弹/弹幕只输出可见形态与范围；**不输出来源/阵营、伤害、射速、命中效果或穿透等属性**（穿透等无法从单帧可靠判断，不设字段）。
- 激光/光束与刀剑类攻击体归 8.2；活动炸弹与火箭类炸弹发射体归 8.3；地面液体水迹归 8.4。
- 纯泪弹消失/撞击的水花、poof、火花、拖尾等瞬间特效不输出。

## 8.2 `combat_effects.beams_and_melee` 激光、光束与刀/近战弹体

对应分类 8.2，类型：`array | null`。

| 字段 | 类型 | 说明 |
|---|---|---|
| `kind` | enum \| null | 攻击体类型，取值见下；无法判断时为 `null` |
| `variant` | int \| null | 对应 `kind` 命名空间的引擎 `Variant` ID；无法判断时为 `null` |
| `subtype` | int \| null | 引擎 `SubType`；仅 `laser` 的 `7.1.3 Dark Ring` 使用 `3`，其他无子类型区分时为 `null` |
| `box` | box \| null | 可见范围归一化包围盒；无法确定时为 `null` |
| `start` | point \| null | 可见长轴起点：光束为可见起点/发射端，刀剑类为柄端/后端；非线状或无法判断时为 `null` |
| `end` | point \| null | 可见长轴终点：光束为可见终点/末端，刀剑类为尖端/前端；非线状或无法判断时为 `null` |

### `kind` 与 `variant` 映射

| `kind` | `variant` 取值 | 引擎依据与说明 |
|---|---|---|
| `laser` | `1~15` | `EntityLaser`（`EntityType=7`）：1 Thick Red、2 Thin Red、3 Shoop da Whoop、4 Pride、5 Light Beam、6 Giant Red、7 Tractor Beam、8 Light Ring、9 Brimtech、10 Electric、11 Thicker Red、12 Thick Brown、13 Beast、14 Thicker Brimtech、15 Giant Brimtech；`variant=1, subtype=3` 为 Thick Dark/Dark Ring |
| `knife` | `0~11` | `EntityKnife`（`EntityType=8`）：0 Mom's Knife、1 Bone Club、2 Bone Scythe、3 Donkey Jawbone、4 Bag of Crafting、5 Sumptorium、9 Notched Axe、10 Spirit Sword、11 Tech Sword（未使用的 6~8 不输出） |
| `hush_laser` | `96` 或 `101` | `Effect 1000.096 Hush Laser` / `1000.101 Hush Laser Up` |
| `kineti_beam` | `175` | `Effect 1000.175 Kineti Beam` |
| `cleaver_slash` | `176` | `Effect 1000.176 Cleaver Slash` |
| `big_knife` | `182` | `Effect 1000.182 Big Knife Projectile` |
| `death_scythe` | `199` | `Effect 1000.199 Ultra Death Scythe` |

说明：

- 激光/光束只要可见即输出 `box` 与可见路径；若光柱/刀体超出画面，`start`/`end` 与 `box` 以**画面内可见部分**为准。
- 方向/朝向由 `start` → `end` 表达；对圆环、非线状 slash 等无法确定长轴的效果，`start`/`end` 为 `null`，仅输出 `box`。
- **不识别来源/阵营**；不使用 `source`、`faction` 或武器/道具来源字段。
- 门、活板门、楼梯、天堂光束入口等固定结构归第 6 类；商店价格尖刺叠层归 7.5；8.3 的范围爆炸/冲击波归 8.3，不放入本子类。

## 8.3 `combat_effects.bombs` 与 `combat_effects.area_effects` 活动炸弹、爆炸与功能性范围效果

### 8.3.1 `bombs[]` 活动炸弹

类型：`array | null`。每项必须包含 `kind`、`box`。

| 字段 | 类型 | 说明 |
|---|---|---|
| `kind` | enum \| null | `EntityBomb`（`EntityType=4`）的可见类型；映射见下；无法判断时为 `null` |
| `box` | box \| null | 可见范围归一化包围盒；无法确定时为 `null` |

`kind` 映射（`EntityBomb` Variant ID）：

| `kind` | Variant | 名称 |
|---|---:|---|
| `bomb` | 0 | Bomb |
| `big_bomb` | 1 | Big Bomb |
| `decoy` | 2 | Decoy |
| `troll_bomb` | 3 | Troll Bomb |
| `megatroll_bomb` | 4 | Megatroll Bomb |
| `poison_bomb` | 5 | Poison Bomb |
| `big_poison_bomb` | 6 | Big Poison Bomb |
| `sad_bomb` | 7 | Sad Bomb |
| `hot_troll_bomb` | 8 | Hot Troll Bomb |
| `butt_bomb` | 9 | Butt Bomb |
| `mr_mega_bomb` | 10 | Mr. Mega Bomb |
| `bobby_bomb` | 11 | Bobby Bomb |
| `glitter_bomb` | 12 | Glitter Bomb |
| `throwable_bomb` | 13 | Throwable Bomb（活动/被投掷状态） |
| `small_bomb` | 14 | Small Bomb |
| `brimstone_bomb` | 15 | Brimstone Bomb |
| `bloody_sad_bomb` | 16 | Bloody Sad Bomb |
| `giga_bomb` | 17 | Giga Bomb |
| `golden_troll_bomb` | 18 | Golden Troll Bomb |
| `rocket` | 19 | Rocket |
| `giga_rocket` | 20 | Giga Rocket |

说明：

- 活动炸弹包括已放置、可移动、投掷中、倒计时中、飞行中的炸弹/火箭类实体；地面可拾取炸弹（`PickupVariant=40/41`）归 7.3；场景 `tnt` / `tnt_movable` 归 7.1；两者都不放入 `bombs`。
- 火箭/巨型火箭属于 `EntityBomb`，归 `bombs`，不归 8.1。
- 不输出倒计时数值、伤害、爆炸半径、来源/阵营或是否可推动；爆炸发生时在 `area_effects` 中输出可见爆炸范围。
- `decoy` 为 `EntityBomb` Variant 2 的炸弹类外观实体，按可见实体输出。

### 8.3.2 `area_effects[]` 爆炸与功能性范围效果

类型：`array | null`。每项必须包含 `kind`、`box`、`center`。

| 字段 | 类型 | 说明 |
|---|---|---|
| `kind` | enum \| null | 功能性效果类型，取值见下；无法判断时为 `null` |
| `box` | box \| null | 效果当前可见范围归一化包围盒；无法确定时为 `null` |
| `center` | point \| null | 效果当前可见中心点；无法确定或非中心型效果时为 `null` |

`kind` 枚举与典型本地来源（Effect 1000 Variant / SubType）：

| `kind` | 含义 | 本地来源/说明 |
|---|---|---|
| `explosion` | 可见爆炸 | `1` Bomb Explosion、`2` Blood Explosion、`3` Fly Explosion、`43` Poop Explosion、`62` Rock Explosion、`77` Large Blood Explosion、`127` Mama Mega Explosion、`130` Leech Explosion、`131` Maggot Explosion、`149` Big Rock Explosion、`177` Reverse Explosion 等；输出可见爆发范围，不识别爆炸来源 |
| `shockwave` | 冲击波/裂纹波/爆炸波 | `61` Shockwave Radial、`67` Shockwave Directional、`72` Crackwave、`73` Shockwave Random、`150` Big Rock Wave、`151.10` Shockwave Ring、`151.11` Shockwave Trail、`183` Mother Shockwave、`187` Explosion Wave 等 |
| `fire_jet` | 火焰喷射 | `147.0` Fire Jet、`147.1` Fire Jet (purple) |
| `fire_wave` | 火焰波 | `148` Fire Wave |
| `lava_eruption` | 岩浆喷发/动态岩浆池生成 | `181` Lava Spawner（固定坑/背景岩浆不归本类） |
| `spike_field` | 动态尖刺伤害区 | `55` Spike Effect 等临时/动态尖刺效果；固定地刺 `GRID_SPIKES`/`GRID_SPIKES_ONOFF` 归 7.1 |
| `chain_lightning` | 连锁闪电 | `167` Chain Lightning |
| `attraction_field` | 黑洞/吸附/吸引场与旋涡 | `57` Pulling Effect、`107.0` BlackHole、`151.0/151.1` Gideon Attract Ring/Trail、`171` Dogma Blackhole 等 |
| `snare` | 独立束缚/锁链/陷阱效果 | `184` Worm Friend Snare、`193` Anima Chain、`194` Dark Snare 等；敌人自身状态 `chained` 仍归 4.1 的 `status_effects`，不重复输出 |
| `hallowed_ground` | 神圣地面区域 | `112` Hallowed Ground |
| `divine_intervention` | 神圣干预范围 | `188` Divine Intervention |
| `purgatory_rift` | 炼狱裂隙范围 | `189.0` Purgatory Rift |
| `hungry_soul` | 饥饿灵魂范围 | `186` Hungry Soul |
| `dead_bird` | 死鸟范围 | `197` Dead Bird |

说明：

- 只输出具有实际碰撞/伤害/吸附/束缚/区域增益等玩法的效果；纯预警标记、贴花、残影、碎屑、烟尘、纯粒子、闪屏、屏幕震动不输出。
- `explosion` 等临时效果只在其当前帧确实可见时输出；消失后下一帧不再出现。
- 同一范围效果的多个视觉层（如冲击波环与尾迹、爆炸主体与粒子）合并为一条；同一位置同时存在明显不同的多个独立功能效果（例如爆炸 + 独立冲击波）分别输出。
- `shop_spikes`（`Effect 174`，商店价格尖刺叠层）属于 7.5 价格表达，不放入 `area_effects`；`Heaven Door`（`39`）归 6.3；`Dice Floor`/地毯（`74`/`76`）归 6.5；固定障碍物/火堆/地刺归 7.1；都可引用同一边界规则避免重复。

## 8.4 `combat_effects.creeps` 地面水迹（Creep）

对应分类 8.4，类型：`array | null`。每项必须包含 `kind`、`box`。

| 字段 | 类型 | 说明 |
|---|---|---|
| `kind` | enum \| null | 地面水迹的可辨识外观类别/颜色：`red`、`green`、`yellow`、`white`、`black`、`brown`、`blue`、`static`；无法判断时为 `null` |
| `box` | box \| null | 该片连续水迹的可见范围归一化包围盒；无法确定时为 `null` |

`kind` 与本地 Effect 映射（外观类别合并，不区分来源）：

| `kind` | 典型 Effect 1000 Variant/SubType | 说明 |
|---|---|---|
| `red` | `22` Creep (Red)、`46` Player Creep (Red)、`54` Player Creep Holy Water Trail | 红色/红棕色液体水迹（含部分带红色动画贴图的玩家水迹） |
| `green` | `23` Creep (Green)、`53` Tear Creep (Green) | 绿色液体/毒液水迹 |
| `yellow` | `24` Creep (Yellow)、`32` Lemon Mishap、`78` Lemon Party | 黄色/柠檬色水迹 |
| `white` | `25` Creep (White)、`44` Player Creep (White)、`90` Milk Puddle | 白色/乳白色水迹 |
| `black` | `26` Creep (Black)、`45` Player Creep (Black)、`92` Player Creep (Black Powder) | 黑色水迹/黑色粉末区域 |
| `brown` | `56` Brown Creep、`94` Slippery Brown Creep、`155` Slippery Brown Creep (growing)、`168` Colostomia Puddle、`195` Liquid Poop Creep | 棕色/滑腻/恶臭水迹 |
| `blue` | `37` Player Creep (Holy Water) | 蓝色/圣水水迹 |
| `static` | `169` Creep (Static) | 静态电纹/静态血水迹 |

说明：

- **按视觉连续区域合并**：同一片连通的同色水迹输出一条，不拆成多个来源小块；不连通的多片分别输出多条；不同颜色且视觉上重叠但仍可区分的连续区域分别输出。
- 只表达可见范围与外观类别；不输出来源/阵营、伤害、持续时间、是否减速或是否治疗等不可直接判断的属性。
- 水迹若消失/被覆盖，下一帧不再输出；地面静态房间积水（非动态 Creep）、水花/涟漪/雨滴、水迹边缘的飞溅粒子不输出。
- 水迹本身不放入 `environmental_effects`；8.5 只放可被爆炸连锁引爆的气体云。Dross 定向水流作为房间属性归 6.6，不在本类输出。

## 8.5 `combat_effects.environmental_effects` 玩法相关环境视觉效果

对应新增分类 8.5，类型：`array | null`。每项必须包含 `kind`、`box`。

| 字段 | 类型 | 说明 |
|---|---|---|
| `kind` | enum \| null | `explosive_gas_cloud`；无法判断时为 `null` |
| `box` | box \| null | 可见气云团的范围归一化包围盒；无法确定时为 `null` |

### 8.5.1 `explosive_gas_cloud` 爆炸性气体云

- 主要出现于 **Dross**（污水层，以及相关挑战房）：敌人 **Gas Dwarf（`EntityType=874`）** 会周期性喷出气云，**Poot Mine（`EntityType=875`）** 受击/死亡相关行为会产生气云。
- 机制：这些气体云会残留一段时间，可被爆炸引爆并发生**连锁引爆**；Poot Mine 死亡爆炸会引爆其产生的气体云，Gas Dwarf 的爆炸弹也能引爆触碰到的气云。
- 视觉/引擎核对：本地 `entities2.xml` 存在 `Effect 1000.141 Smoke Cloud`（`EffectVariant.SMOKE_CLOUD=141`）；实机 Gas Dwarf 生成的气体云表现为 `1000.141` 的 `SubType=1` 运行时气云实例，而非普通烟雾。模型只输出可见气云团范围，不输出其生成者、剩余时间或即将爆炸的倒计时。
- 与普通环境雾区分：`EffectVariant.MIST=138` 的 `1000.138_mist.anm2` / Downpour 背景雾/雨幕属于**纯氛围视觉效果**，不参与战斗交互，**不输出**；不要把普通雾气、水汽、烟尘误判为 `explosive_gas_cloud`。
- 同一气云团输出一条；多个分散气云团分别输出；已消失的爆炸/烟雾不输出。`box` 框选整团可见气云，不框选来源敌人。

### 8.5 边界与不输出项

- 本子类只收**可被爆炸引爆并连锁引爆的气体云**；Dross 定向水流归第 6 类 `room.water_current_direction`。
- **不输出**：Downpour/Dross 的环境薄雾（如 `MIST 1000.138`）、雨/雨滴、闪电闪光、水面/倒影/涟漪/水花、普通烟雾/蒸汽/灰尘、纯粒子/拖尾/闪光、光照/滤镜/屏幕震动、无碰撞或触发逻辑的天气效果。
- 不重复：`explosive_gas_cloud` 不放入 `area_effects`/`creeps`，也不作为房间属性；定向水流不在 8.5 重复输出，普通水面/雨/水花不属于 6.6 定向水流。

## Schema 约束

- `combat_effects` 为 `object | null`，`additionalProperties: false`，必须包含 `projectiles`、`beams_and_melee`、`bombs`、`area_effects`、`creeps`、`environmental_effects` 六个字段，每个字段类型为 `array | null`。
- `projectiles[]` 每项必须包含 `kind`、`variant`、`box`；`kind` 枚举 `tear`/`projectile`/`null`；`variant` 为 `0~50` 整数或 `null`，`kind=projectile` 时不超过 `16`，`kind=null` 时固定为 `null`。
- `beams_and_melee[]` 每项必须包含 `kind`、`variant`、`subtype`、`box`、`start`、`end`；`kind` 枚举 `laser`/`knife`/`hush_laser`/`kineti_beam`/`cleaver_slash`/`big_knife`/`death_scythe`/`null`；`start`/`end` 复用顶层 `point` 定义。
- `bombs[]` 每项必须包含 `kind`、`box`；`kind` 枚举 21 种炸弹类型 + `null`；`area_effects[]` 每项必须包含 `kind`、`box`、`center`；`kind` 枚举 14 种功能效果类型 + `null`。
- `creeps[]` 每项必须包含 `kind`、`box`；`kind` 枚举 `red`/`green`/`yellow`/`white`/`black`/`brown`/`blue`/`static` + `null`。
- `environmental_effects[]` 每项必须包含 `kind`、`box`；`kind` 枚举 `explosive_gas_cloud` + `null`。
- `box` 与 `point` 复用顶层通用定义：存在时必须包含完整归一化边界/坐标；无法确定时为 `null`。
