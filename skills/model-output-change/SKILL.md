---
name: Model Output Change Workflow
description: 当需要修改 IsaacVision 的模型输出内容（schema/model_output.schema.json）——新增/调整输出字段、枚举、游戏对象语义或边界，并同步 catalog、observer、controller、示例与文档时使用。覆盖游戏机制核查、question 澄清、schema 设计、全链路代码/文档更新、实机验证与临时环境清理。
---

# 模型输出变更流程

## 何时使用

用户提出以下任一需求时使用本 skill：

- 修改模型输出字段、枚举、对象范围或语义（例如新增 `interactables`、调整 `room.entrances`、新增 `creeps` 规则等）。
- 把游戏里的新对象/状态/显示口径加入模型输出，或要求检查现有模型输出是否漏了某类游戏内容。
- 同步修改 `schema/model_output.schema.json` 后，需要更新 catalog、observer、controller、示例、文档和数据集计划。

如果用户只是提问“是否包含某内容”而不是要求修改，先做检查和事实回答，不要擅自扩大为代码修改。

## 项目硬约束

- 开始前读取仓库根目录 `AGENTS.md`。
- **游戏机制信息来源仅限**：
  1. 游戏百科（中文 wiki `https://isaac.huijiwiki.com` / 英文 wiki `https://bindingofisaacrebirth.wiki.gg`，注意核对版本）；
  2. 本地反编译与游戏资源（`runs/decompiled/`、`runs/game/resources/scripts/enums.lua`、缓存提取的 XML 等）。
- 不得擅自推断机制；查不到或机制边界不清时，用 `question` 工具向用户核实，而不是猜。
- 未经用户明确要求不要执行 git commit。
- 保留用户已有的手动文档修改和无关工作区改动；不要覆盖或回退不相关文件。
- 修改 schema 时同步更新相关文档、observer/controller 目标版本引用、示例、catalog 和数据集设计/实现计划。
- `runs/` 与 `scratch/` 通常不纳入 git，但仍按项目约定维护其中的运行时配置/设计文档；不要把临时探针文件留在仓库根目录。

## 标准流程

### 1. 需求澄清与事实核查

1. 复述用户需求，列出需要改变的输出语义、对象范围、位置/坐标口径、方向（新增字段 vs 扩展现有数组）。
2. 在用户描述不清、存在多个合理设计或需要权衡时，**先调用 `question` 工具**，例如确认：
   - 是新增顶层数组/字段，还是扩展现有字段；
   - 需要哪些字段（只要 `type + x/y`，还是要状态、变化缓存）；
   - 新类别与现有类别重叠时归入哪边、哪些明确排除；
   - 目标游戏版本、隐藏/特殊/旧版本内容是否纳入；
   - 是否属于“先检查”还是“直接实现”。
3. 若只是检查缺失，先阅读现有 schema、文档和 catalog，输出基于证据的事实结论，不要修改代码。

### 2. 游戏机制调研（保证不重不漏）

按“枚举空间 → 机制说明 → 版本确认 → 边界确认”的顺序做：

1. **查权威枚举/资源**
   - `runs/game/resources/scripts/enums.lua`：查 `EntityType`、`GridEntityType`、`PickupVariant`、`EffectVariant`、`RoomType` 等枚举和值。
   - 缓存 XML：`runs/dataset/_cache/game_data/resources-dlc3/entities2.xml`、`items.xml`、`players.xml`、`pocketitems.xml`、`challenges.xml`。XML 有 `id`、`variant`、`subtype`、`name`、`anm2path` 等权威字段；必要时用 `ResourceExtractor` 提取更多资源。
   - `runs/game/tools/LuaDocs/`：查 Lua API 文档的枚举含义。
2. **查反编译源码**
   - 先读 `runs/decompiled/README.md`，确认目标版本（当前仓库对应 v1.7.9b）。
   - 用 `runs/decompiled/pseudocode/function_index.tsv`、`ghidra_strings.tsv`、`strings/strings_ascii.txt` 定位相关函数。
   - 在 `runs/decompiled/pseudocode/all_pseudocode.c` 或 `pseudocode/functions/` 中核对具体分支、变体处理、触发条件和枚举值；记录关键函数地址/分支作为来源。
3. **查 wiki 并交叉核对版本**
   - 英文 wiki 可用 API 获取 wikitext，避免页面噪音，例如：
     `https://bindingofisaacrebirth.wiki.gg/api.php?action=parse&page=<Page>&prop=wikitext&format=json`
   - wiki 可能包含新版本（如 Repentance+）内容；必须和本地 v1.7.9b 的实体/枚举核对后再决定纳入或注明排除。
     - 例如曾实测：wiki 有 `Revive Machine`（EntityType 6 variant 19），但本地 v1.7.9b `entities2.xml` 不存在，因此目标版本不纳入并在文档中说明。
   - 中文 wiki/英文 wiki 的命名和机制描述不一致时，以本地目标版本源码/资源为准并注明来源。
4. **必要时实机 probe**
   - 用现有 `scripts/isaac_instance.py` 启动临时实例，配合 controller/observer mod 实际生成或进入目标对象。
   - 实机 probe 可确认：实体是否可见、`IsEnemy`/`kind`、坐标投影、特定房间/模式限制、存在的中文/英文名称视觉效果等。
   - 发现引擎限制（例如某些机器在起始房直接 spawn 被拒绝）要写入 catalog 场景上下文与计划，不能隐藏。
5. **全量枚举与边界审计**
   - 不要凭直觉贪心列举；按引擎类型/变体全集建立清单并与现有 schema 类别逐一对照：
     - 敌人 `enemies`、跟班 `familiars`、障碍物 `obstacles`、掉落物 `pickups`、底座 `pedestal_items`、宝箱 `chests`、门 `room.doors`、入口 `room.entrances`、水迹 `creeps` 等。
     - 对新增类别，逐项列出“包含什么”和“明确不包含什么/为什么”，避免重复输出或遗漏。
   - 记录特殊边界：容器内展示物（如 Crane Game 内的奖品是否单独输出）、隐藏/特殊变体、版本差异、`unknown`/`null` 兜底、被破坏/消耗后从数组移除的规则。
   - 把机制摘要、触发/合法上下文、来源引用写入 `dataset/catalog/catalog_config.json` 与 `constraints.json`，不要只留在对话里。

### 3. 设计 schema 变动

1. **决定字段形态**
   - 新增顶层数组还是扩展已有数组；每项最小必要字段（常见为 `type` + 归一化中心点 `x`/`y`）。
   - 判断是**逐帧直接识别**还是走 `*_change` 缓存：只有种类繁多/识别困难的长期身份字段才用 `*_change`；入口/简单直接枚举通常直接输出。
   - 如无必要不擅自加入用户未要求的状态字段（卡机、损坏、使用次数等）；当前不建模的状态要在文档说明边界。
2. **枚举与字段约束**
   - 枚举值使用仓库一致的 snake_case；与引擎类型/变体保持可追溯映射。
   - 字段 `type`、required、`additionalProperties: false`、坐标 `$ref: "#/definitions/unit"`、条件约束（如 `allOf`）按现有 schema 风格写。
   - 明确是否包含 `unknown`/`null`：直接识别类别可参考 `room.entrances` 风格；需要兜底时再纳入，并确保 catalog/文档处理一致。
   - 在 schema `description`、顶层 `required`、顶层 `properties` 中同时加入新字段；更新 schema 版本常量（如 `0.8` → `0.9`）和总描述。
3. **同步观察/标签边界**
   - 若新增对象的真值来自 observer 原始实体/网格字段，检查是否需要：
     - observer 原始字段/`kind` 新增；
     - `schema/observer_state.schema.json` 枚举/字段；
     - `docs/observer_export.md` 映射说明；
     - 标签阶段计划中的投影/可见性/过滤/不重复映射规则。
   - 当前 observer 示例数据不强制包含所有新字段，除非需要展示；但 `schema_target` 要随版本更新。

### 4. 全链路代码与文档检查清单

每次改动前先 `grep` 相关 schema 版本字符串（如 `0.8`、`schema_target`、`SCHEMA_VERSION`）和受影响字段/类别，再逐项确认。典型改动位置：

#### 核心 schema / 文档

- `schema/model_output.schema.json`
- `docs/model_output.md`
  - 版本行、总体 JSON 示例、坐标/公共约定、字段说明表、所有枚举值表、机制/引擎映射、边界说明、待确认点和来源章节。
  - **注意**：`coverage.py` 的 `docs_cross_check` 会检查 schema 所有非 `null` 枚举字符串是否出现在本文档中；新增/改名枚举必须写入表或说明。
- `schema/observer_state.schema.json`（若 observer 原始结构/kind/字段/目标版本变化）
- `docs/observer_export.md`
- `docs/catalog.md`
- `docs/controller_bridge.md`
- `docs/environment_setup.md`
- `docs/examples/observer/observer_state_sample.json`
- `docs/examples/controller/command_log_example.json`

#### Catalog

- `dataset/catalog/paths.py`：`SCHEMA_VERSION`。
- `dataset/catalog/catalog_config.json`：
  - 新 `*_types` / case 配置（`case_id`、字段目标值、`G`、引擎映射、机制、合法场景上下文、前置条件、约束、来源引用）；
  - 保持配置化，不要把大段元数据硬编码到 Python。
- `dataset/catalog/constraints.json`：
  - 合法配对/映射规则、边界/排除约束、版本差异说明；`constraints.py` 通常只加载配置，无需改。
- `dataset/catalog/builder.py`：
  - 从配置生成 case；
  - **同时校验 schema 枚举集合 == 配置集合，且与本地 XML/`GameSources` 的权威枚举/变体/名称/动画一致**，防止遗漏或拼写错误；
  - 把机制、上下文、输出字段等写入 `target` 元数据。
- `dataset/catalog/coverage.py`：
  - 为新增 schema enum 路径在 `_cases_for_path` 添加显式映射分支（否则会报“未处理的 schema enum 路径”）；
  - 更新 `schema_version` 校验。
- `dataset/catalog/sources.py`：只有确实要新增权威源解析/计数时才改；若只做 validate，可在 builder 用已有 `sources.entities` 等。

#### Observer / Controller

- `dataset/observer_mod/main.lua`：`SCHEMA_TARGET`、版本注释；若需要新的 `kind`/原始字段/类型分类，同步修改并注意只读约束。
- `dataset/observer/validation.py`：`schema_target` 及必要的字段/类型校验。
- `dataset/controller/capabilities.json`、`dataset/controller_mod/main.lua`：`schema_target`/版本注释；如涉及新白名单操作才改操作表。
- `dataset/controller/validation.py`：
  - 检查 `kind` 变更对 `summarize_snapshot`、`scene.clear` 的 categories/校验规则是否仍一致；
  - 若现有 `other` 等类别按类型号归类，确认新 kind/type 被正确覆盖。
- 检查 `dataset/controller_mod/ivops.lua` 是否有按分类清理/生成的逻辑受新类型影响。

#### 计划/草稿/示例

- `scratch/dataset_design_draft.md` 与 `scratch/dataset_implementation_plan.md`：
  - 同步 schema 版本、case 边界、G 计数口径、生成上下文、观察/标签映射、采集校验、pilot/full 审计要求和“已确定”总结。
- 同步更新所有 `schema_version = ...`、`schema_target`、示例 JSON 的版本字段。
- **不要做无上下文的全局数值替换**！曾发生把 JSON 中 `friction: 0.800000...`、坐标、时间戳、`0.5~0.8 万张` 一起替换成 `0.9` 的错误。应只替换明确的 `schema_target` / `schema_version` 字段或文档版本行，并用 `git diff` 检查。
- 不要修改或删除与本任务无关的用户文档内容；保持模块化、配置优先。

### 5. 验证

必须运行并检查：

```bash
# 重新生成 catalog 并检查重建一致性、schema 枚举覆盖、docs 交叉核对
uv run python -m dataset.catalog generate
uv run python -m dataset.catalog validate --check-rebuild

# 校验 observer / controller 示例
uv run python -m dataset.observer validate docs/examples/observer/observer_state_sample.json
uv run python -m dataset.controller validate-log docs/examples/controller/command_log_example.json
uv run python -m dataset.controller capabilities

# 校验 JSON Schema 本身与字段条件规则
python3 - <<'PY'
import json, jsonschema
for p in ['schema/model_output.schema.json', 'schema/observer_state.schema.json']:
    s = json.load(open(p))
    jsonschema.Draft7Validator.check_schema(s)
    print('schema valid', p)
PY
```

检查要点：

- `dataset.catalog generate`/`validate --check-rebuild` 的 `passed=true`、`errors=[]`。
- `schema_coverage_summary.missing_count == 0`（例如当前应为全部枚举覆盖）。
- `docs_cross_check.passed == true` 且 `missing_values=[]`。
- 根据实际生成的 `counts` 与 report 更新 `docs/catalog.md` 中的总 cases、`G=40` 数量、类别数量、schema 覆盖和文档核对数字，不要沿用旧数字。
- 手动构造合法/非法 item JSON 用 `jsonschema` 验证新增字段和条件约束（`allOf`/enum/required）。
- 检查 `docs/model_output.md` 的总体 JSON 示例包含新字段，字段表完整；文档中所有新枚举名称可见。

**涉及 Lua mod / 实机行为时做 live probe**：

```bash
uv run python -m dataset.observer install --mods-dir runs/game/mods
uv run python -m dataset.controller install --mods-dir runs/game/mods
# 启动临时实例并按 docs/runtime_env.md 进入游戏...
python3 scripts/isaac_instance.py start <probe_name> --recreate
# 用 controller 生成/操作目标，observer collect 后 validate；必要时 capabilities --instance 交叉校验
uv run python -m dataset.observer collect --instance <probe_name> --from-end --timeout 5 --min-snapshots 1 --out /tmp/opencode/<probe_out>
uv run python -m dataset.observer validate /tmp/opencode/<probe_out>
uv run python -m dataset.controller capabilities --instance <probe_name>
```

实机验证确认：

- observer 输出的 `schema_target` 为新版本；
- 新实体/字段的 `kind`、`type`、`variant`、存在性、可见性和投影坐标符合预期；
- controller 生成操作与 observer 后快照交叉校验通过；
- 引擎限制（如某些对象必须在商店/Greed 等合法上下文生成）被记录到配置/计划，而不是静默失败。

**清理与最终检查**：

```bash
python3 scripts/isaac_instance.py stop <probe_name>
rm -rf runs/instances/<probe_name>
rm -f ResourceExtractor_log.txt   # 若工具在仓库根目录生成
find dataset scripts -type d -name __pycache__ -prune -exec rm -rf {} +
git diff --check
git status --short
grep -RIn "0\.8" --exclude-dir=.git --exclude-dir=runs --exclude-dir=.venv --exclude='*.png' . | head
```

确认没有遗留临时实例、临时 mod 目录、根目录日志、临时脚本/截图；检查没有误改旧版本数字/无关文件。不要擅自 git commit。

### 6. 向用户汇报

简要说明：

1. 机制核查结论与权威来源（wiki 页面、反编译函数、枚举/XML、实机 probe 结果；说明版本差异和排除项）。
2. schema 设计与新增/修改字段、枚举和边界口径。
3. 所有已修改的代码、配置、文档与示例位置。
4. 验证命令和结果（catalog 计数/覆盖率/docs 核对、observer/controller 校验、实机 probe）。
5. 发现的引擎限制、待确认点或未完成项；明确是否已提交 git。

## 经验补充与常见坑

- **先查全集，再定枚举**：从 `entities2.xml` 的权威 `(id, variant, subtype)` 或枚举全集出发，不按记忆列举；用 builder 自动断言 schema 枚举、配置集合与本地源完全一致。
- **不要只改 schema**：新增枚举会触发 catalog 覆盖校验、文档交叉核对、observer/controller 版本引用、设计/实现计划和示例；每处都要查。
- **`unknown` / `null` 不是自动免费项**：schema 新增这些值会进入枚举覆盖审计，catalog 需有 case 或 exclusion，并明确不是真值目标。
- **谨慎使用 `docs/model_output.md` 的自动交叉核对**：它按字符串检查枚举是否出现，但无法检查机制描述是否正确；仍要人工核对 wiki/反编译内容与版本。
- **不要把缓存型身份字段和直接识别字段混用**：按对象变化频率、类别数量和已有设计选择 `type_change/type`；入口、简单直接对象可直接输出，复杂收藏品身份用缓存。
- **容器/组合对象的重复输出**：例如机器内部展示的奖品、可破坏物内部掉落、Boss 多部件等，先查源码/实机确认是否独立实体，再在 schema 约束和文档里写清边界。
- **版本差异先确认**：wiki 可能描述 Repentance+ 内容，本地目标是 v1.7.9b；对本地不存在的变体要写排除原因，不要直接加入 schema 或静默忽略。
- **实机 probe 的上下文限制**：`Isaac.Spawn`/grid API 可能受房间类型、模式或当前楼层限制；失败时先查源码/换合法上下文再记录约束，不要伪造结论。
- **全局字符串替换风险**：版本号更新必须精准定位字段/标题行；`grep` 后检查 diff，尤其注意 JSON 中的 `0.8` 数值、时间戳、坐标、比例和文档中的范围数字。
- **工作区保护**：用户可能有未提交的手动修改；只改与当前需求相关的文件，不清理/不覆盖无关改动；不提交 git。
