# 受控数据集运行手册

**当前只做定向验证。** 先看[验收与缺口](acceptance.md)。下面用七帧 `start-check` 演示从预检到复采的完整流程，所有写入使用新路径。1,820 个位置的正式试采、扩采和训练发布仍暂停。

## 1. 准备

在 Linux x86_64 的仓库根目录运行。需要 Python 3.12、uv、Wine 12.0-rc2、Xvfb、xauth、xdotool、ImageMagick `import`、gcc、Mesa llvmpipe、glxinfo 和 GL/EGL 开发头。用户自备 Repentance v1.7.9b.J835，程序和解包资源放在 `runs/game`。保持源码 LF 换行。

```bash
ivpy() {
  uv run --no-project --with-requirements isaacvision/controlled/requirements.txt python "$@"
}
iv() { ivpy -m isaacvision.controlled "$@"; }
export IV_OUTPUT="${IV_OUTPUT:-/mnt/nas/isaacvision-controlled}"
work=$(mktemp -d "$HOME/iv-check.XXXXXXXX")
iv preflight
```

可通过 `IV_WINE` 指定 Wine 可执行文件，旁边须有 `wineserver`。编译头默认取 `runs/controlled-tools/gl-headers`，也可传 `--gl-include`。先确认 NAS 已挂载；其他机器可把 `IV_OUTPUT` 指向私有空目录。输出、游戏、配方和 `--scratch` 暂存目录分开，目录由本人拥有，禁止组或其他人写入。已缓存依赖时可设置 `UV_OFFLINE=1`。

## 2. 取得配方

**当前工作区**：使用 `runs/controlled-plans/<名称>-v46/`。`policy.json` 的 `layout_sha256` 绑定[逻辑布局](../../../configs/hud/layout.json)的文件字节。v45 的锁对应旧配置，当前实现的任务审计和发布会拒绝该锁。只需验证七帧时：

```bash
plan=runs/controlled-plans/start-check-v46
```

**复现历史交接包**：使用 `iv-tools-v79.zip` 对应源码与校验清单，配合 `iv-plans-v45-candidates.tar.zst`。额外需要 GNU tar、zstd。先复制到私有目录，核验失败即停止。整包测试无需游戏；在当前工作区运行该测试只验证历史归档的完整性和请求内容。

```bash
set -e
export IV_TEST_PLAN_BUNDLE="$work/candidates.tar.zst"
cp "$IV_OUTPUT/iv-plans-v45-candidates.tar.zst" "$IV_TEST_PLAN_BUNDLE"
ivpy -m unittest tests.controlled.planning.test_plan_bundle
tar --zstd -xf "$IV_TEST_PLAN_BUNDLE" -C "$work" --no-same-owner
# 仅在 v79 工具包环境使用 "$work/plans/start-check-v45"。
```

**从零重编**：每次换一个空的工作目录。末两份 `window` 会启动游戏扫描窗口时点。`impact-check` 无需场景文件或预先编译 `pilot`，自动按相同的房间目录、主种子和位置生成 20 个专项请求，再追加 2 个超级乞丐过场。22 个定向位置只做验证，不抵覆盖。只需新局小样时执行 `custom` 循环中的 `start-check` 一项即可。

```bash
set -e
build="$work/rebuilt"
mkdir -m 700 "$build"
for name in rooms pilot world-{1..4} targeted mapped; do
  iv plan "$build/$name-v46" --profile "$name" --seed 1234567 --cap 4
done
iv plan "$build/impact-check-v46" --profile impact-check --seed 1234567 --cap 4
for name in start-check pilot-check blank-contrast large-check effect-goto effect-shot; do
  iv plan "$build/$name-v46" --profile custom --scenes "configs/controlled/$name.jsonl"
done
for name in door-window bomb-window; do
  iv plan "$build/$name-v46" --profile window --scenes "configs/controlled/$name.jsonl"
done
plan="$build/start-check-v46"
```

每份配方含环境、目录和策略三份锁、`episodes.jsonl` 与 `checksums.json`。场景编号在采集前固定，`plan_id` 绑定三份锁。读取 `pilot` 和 `impact-check` 时再从锁定目录重建专项顺序、场景、种子与时点，拒绝缺失或替换。环境不符时换路径重编，禁止改锁、替换失败场景或跨环境续写。`mapped` 使用独立 Mod 环境。世界分片已合并五类源请求，不再叠加 `packed` 或各源计划。

## 3. 并行采集与核验

下面的 `check-a`、`check-b` 必须是未占用的任务名。每个副本使用独立游戏目录、显示和 Wine 前缀。默认监控页为 <http://127.0.0.1:8765/>，可用 `--port`、`--refresh` 调整端口和刷新秒数。验证显著视觉变化时，将 `plan` 改为同目录的 `impact-check-v46`，第一批用 `--workers 3`，审计省略 `--icons`，两批均用新任务名。

```bash
iv capture "$plan" --name check-a --workers 2
iv verify "$plan" "$IV_OUTPUT/check-a" --replay
iv audit "$plan" "$IV_OUTPUT/check-a" --tasks --icons --workers 2 \
  --report "$IV_OUTPUT/check-a.json.zst"
iv capture "$plan" --name check-b --workers 1 --no-dashboard
iv verify "$plan" "$IV_OUTPUT/check-b" --replay
iv compare "$plan" "$IV_OUTPUT/check-a" "$IV_OUTPUT/check-b"
iv audit "$plan" "$IV_OUTPUT/check-b" --tasks --icons --workers 2 \
  --report "$IV_OUTPUT/check-b.json.zst"
```

- **续采**：Ctrl-C 或 `--max-new N` 可保留已完成片段。重复原采集命令并加 `--resume`，沿用同一任务名、配方和预算。每场景最多尝试 3 次。退出码 3 表示作业未完成或比对发现场景差异；退出码 2 查看错误输出。不要续写已封存任务。
- **临时盘繁忙**：若 `wineboot` 或 `xauth` 超时，检查作业的 `errors/` 和磁盘负载。可降低并发，或为新作业设置私有、可执行且容量充足的本地 `--scratch` 目录，并将 `TMPDIR` 指向该目录。已耗尽尝试次数时用新任务名重跑同一配方，保留原有校验和超时限制。
- **监控与预算**：`iv dashboard "$IV_OUTPUT/check-a"` 可单独打开只读监控。`--workers` 取 1–8，`--threads` 为每副本渲染线程数，默认 2。`--budget-bytes` 限制本次作业，同一输出根仍共用留存总额。同一输出根一次启动一个作业，作业内并行。
- **锁**：`capture`、`verify`、`compare`、`audit` 及报告写入按任务或输出根持有独占目录锁；`verify`、`compare`、`audit` 对同一任务须串行，不能与采集并发，锁冲突时先结束占用者。
- **核验**：`verify --replay` 对每帧再做两次独立恢复。`compare` 还要看 `pixel_differences`；即使场景一致，也要单独核查像素差异。`audit --tasks` 检验各任务，`--icons` 附加候选替换诊断。报告放在作业目录外，`.json.zst` 启用流式压缩。`checked`、`rejected`、`blocked` 分别表示通过、拒收、被前置任务阻断。覆盖不设动态中间态下限，`door_transition` 只作审计计数；定向位置不抵覆盖。
- **其他命令**：`iv catalog --diverse` 清点模板；`room-report` 汇总实际加载；`display-dictionary` 复核底座候选；`source` 校验单个原始包。参数见 `iv <命令> --help`。封存和审计均不授予训练资格。

## 4. 维护与回归

| 入口 | 职责 |
|---|---|
| [planning](../../../isaacvision/controlled/planning/) | 模板清点、场景组合、配方与划分 |
| [capture](../../../isaacvision/controlled/capture/) | 隔离副本、Lua 与 EGL、封存、预算和监控 |
| [replay](../../../isaacvision/controlled/replay/) · [visual](../../../isaacvision/controlled/visual/) | 单帧重放、归属、资源索引和屏幕校验 |
| [hud](../../../isaacvision/controlled/hud/) · [room](../../../isaacvision/controlled/room/) · [world](../../../isaacvision/controlled/world/) · [effects](../../../isaacvision/controlled/effects/) | 各类可见证据与拒收规则 |
| [review](../../../isaacvision/controlled/review/) · [release.py](../../../isaacvision/controlled/release.py) | 审计、训练视图投影与受控发布策略 |
| [dataset](../../../isaacvision/dataset/) | 两端共用的原始包、认证、容量、去重、合库和训练读取 |

```bash
ivpy -m unittest discover -s tests/controlled
ivpy -m unittest discover -s tests -p 'test_dataset*.py'
```

受控实机测试需显式设置 `IV_TEST_GAME`、`IV_TEST_WINE`、`IV_TEST_GL_INCLUDE`。`IV_TEST_VISUAL` 指向配方 `catalog.lock.json` 中 `visual` 对象单独保存的 JSON 文件。Lua 邮箱测试支持 `IV_TEST_LUA` 或 `IV_TEST_LUA_LIB`。省略实物变量时相应测试跳过。

容量估算用 `ivpy -m isaacvision.dataset capacity 参数.json`，输入定义见 [capacity.py](../../../isaacvision/dataset/capacity.py)。专项数组 `special_attempted`、`special_accepted` 按大房间、图标、显著视觉变化排列，试采目标为 `[200, 200, 20]`；缺测报告 `trial.special_420`。`read` 只返回校验统计；训练用 `index.iter_batches`。`publish`、`merge` 和训练读取都要由可信本机调用者传入逐域批准的 `ReleasePolicy` 或 `ScopedPolicies`。`release_policy(..., review=None)` 仅供验证，数据包不能自行授权。
