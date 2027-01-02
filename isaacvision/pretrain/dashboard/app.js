(() => {
  "use strict";

  const META_SCENES = new Set(["pickup", "chest", "switch_drop", "move_shoot"]);
  const META_GOALS = new Set(["coin", "key", "golden_chest", "switch", "drop", "strafe", "retreat", "empty"]);
  const META_STATUSES = new Set(["opening", "acting", "pending"]);
  const ALERT_SEVERITIES = { info: "提示", warning: "警告", fatal: "停工" };
  const ALERT_CODES = new Set(["idle", "starved", "late", "stale", "rejected", "empty", "skipped", "bad_label", "invalid", "nonfinite", "interrupted", "recovered", "resource", "preview", "timeout", "unknown"]);
  const ALERT_SOURCES = new Set(["scheduler", "producer", "teacher", "review", "pool", "training", "preview", "policy", "dashboard"]);
  const PIPELINE_NAMES = { scheduler: "场景生成", teacher: "教师示范", review: "独立验收", pool: "样本池", training: "训练更新", policy: "独立评测" };
  const PIPELINE_STATES = { idle: "空闲", warmup: "预热", running: "运行中", waiting: "等待", finished: "已完成", stopped: "已停止" };
  const STAGE_NAMES = { idle: "待启动", warmup: "预热", screen: "教师筛查", stream: "数据与训练", restore: "恢复中", policy: "独立评测", finished: "已结束", repair: "修复中", recheck: "待复验", decision: "待用户决定" };
  const SCENE_NAMES = { pickup: "定向拾取", chest: "金箱子", switch_drop: "切换 / 丢弃", move_shoot: "移动射击" };
  const GOAL_NAMES = { coin: "金币", key: "钥匙", golden_chest: "金箱子", switch: "切换", drop: "丢弃", strafe: "移动射击", retreat: "撤退", empty: "空目标" };
  const CONDITION_NAMES = { all: "全部", normal_key: "普通钥匙", gold_icon: "金钥匙", no_key: "无钥匙" };
  const LAYOUT_NAMES = { clear_path: "直路", detour: "绕行", stationary_start: "静止起点", moving_start: "移动起点", left_clear: "左侧通畅", right_clear: "右侧通畅", left_visible_threat: "左侧可见威胁", right_visible_threat: "右侧可见威胁", all: "全部布局" };
  const ALERT_CODE_NAMES = { idle: "空闲", starved: "供料不足", late: "迟到", stale: "过期", rejected: "已拒绝", empty: "空批次", skipped: "已跳过", bad_label: "标签无效", invalid: "数据无效", nonfinite: "非有限值", interrupted: "中断", recovered: "已恢复", resource: "资源告警", preview: "预览异常", timeout: "超时", unknown: "未知告警" };
  const ALERT_SOURCE_NAMES = { scheduler: "调度器", producer: "生产者", teacher: "教师", review: "验收器", pool: "样本池", training: "训练", preview: "预览", policy: "策略", dashboard: "网页" };
  const EVENT_NAMES = { checkpoint: "检查点", restore: "恢复", screen: "筛查", approved: "通过", rejected: "拒绝", update: "参数更新", preview: "预览", policy: "独立策略", stop: "停止" };
  const SCOPE_NAMES = { train: "训练", debug: "开发排错", preview: "只读预览", initial: "初始快照闭环", short_train: "短训快照闭环" };
  const SERIES = [
    ["loss", "交叉熵", "#65d7e8", 5], ["lr", "学习率", "#7ea7ff", 8], ["grad", "裁剪前梯度范数", "#f2bd67", 4],
    ["change", "参数变化", "#62d6a2", 8], ["targets", "有效目标数", "#c49bff", 0], ["accuracy", "合法组合匹配率", "#ff9f73", 4],
    ["press_f1", "按下 F1", "#ef7ab0", 4], ["release_f1", "松开 F1", "#91d1a0", 4]
  ];
  const RESOURCE_SERIES = [["cpu_percent", "CPU %", "#65d7e8"], ["gpu_percent", "GPU %", "#7ea7ff"], ["memory_gib", "内存 GiB", "#f2bd67"], ["disk_gib", "磁盘 GiB", "#62d6a2"]];
  const COUNTER_FIELDS = [["frames", "写入帧"], ["encoded", "缩图编码"], ["served", "发送帧"], ["dropped", "丢弃帧"], ["stale", "过期帧"], ["clients", "当前连接"], ["encode_ms", "编码耗时 ms"], ["send_ms", "发送耗时 ms"], ["bytes", "发送字节"], ["frame_bytes", "帧字节"], ["frame_ms", "原帧耗时 ms"]];
  const RESOURCE_FIELDS = [
    ["queue", "队列"], ["pool_used", "池占用"], ["pool_capacity", "池容量"], ["leases", "槽位租用"],
    ["backpressure_seconds", "背压秒"], ["copy_ms", "复制 ms"], ["transfer_ms", "传输 ms"], ["sync_ms", "同步 ms"],
    ["cpu_percent", "CPU %"], ["gpu_percent", "GPU %"], ["memory_gib", "内存 GiB"], ["disk_gib", "磁盘 GiB"], ["preview_ms", "预览 ms"]
  ];
  const statusEl = document.querySelector("#connection-state");
  const streamGrid = document.querySelector("#stream-grid");
  const dialog = document.querySelector("#stream-dialog");
  const dialogContent = document.querySelector("#dialog-content");
  let currentStatus = null;
  let statusSeenAt = 0;
  let pollTimer = null;
  let statusController = null;
  let destroyed = false;
  const streamStates = new Map();
  const frameControllers = new Map();
  const frameTimers = new Map();
  let activeDialogIndex = null;
  let heartbeatAgeAtReceiveMs = null;
  const renderSignatures = new Map();

  const finite = (v) => typeof v === "number" && Number.isFinite(v) && v >= 0;
  const validNumber = (v) => typeof v === "number" && Number.isFinite(v);
  const fmt = (v, digits = 1) => finite(v) ? Number(v).toLocaleString("zh-CN", { maximumFractionDigits: digits }) : "待测";
  const fmtMaybe = (v, unit = "", digits = 1) => finite(v) ? `${fmt(v, digits)}${unit}` : "待测";
  const label = (map, value) => map[value] || (typeof value === "string" && value ? value : "未知");
  const safeText = (el, value) => { el.textContent = value == null ? "" : String(value); };
  const make = (tag, className, text) => { const node = document.createElement(tag); if (className) node.className = className; if (text !== undefined) node.textContent = text; return node; };
  const setConnection = (text, tone) => {
    statusEl.dataset.tone = tone;
    const dot = make("i");
    statusEl.replaceChildren(dot, document.createTextNode(text));
  };
  const evidenceValid = (s) => typeof s === "string" && /^[a-f0-9]{8,64}$/.test(s);
  const compatibleFrameMeta = (statusMeta, frameMeta) => {
    if (!statusMeta || !frameMeta) return false;
    return ["instance", "generation", "segment", "scene", "goal", "snapshot"]
      .every((key) => statusMeta[key] === frameMeta[key]);
  };
  const frameExpired = (headerAgeMs, elapsedMs, staleMs) => headerAgeMs + elapsedMs >= staleMs;
  const previewDelayMs = (fps) => finite(fps) ? Math.max(50, Math.min(1000, 1000 / fps)) : 1000;
  const frameIsNewer = (meta, highwater) => {
    if (!highwater || highwater.instance !== meta.instance) return true;
    if (meta.generation < highwater.generation || meta.present <= highwater.present) return false;
    return meta.generation !== highwater.generation || meta.segment >= highwater.segment;
  };

  function validateMeta(meta, stream) {
    if (!meta || typeof meta !== "object" || Array.isArray(meta)) return false;
    const required = ["instance", "generation", "segment", "present", "step", "ready_ns", "scene", "goal", "action", "received", "snapshot", "status"];
    if (Object.keys(meta).length !== required.length || required.some((key) => !Object.hasOwn(meta, key))) return false;
    if (!/^[a-f0-9]{8}$/.test(meta.instance) || !Number.isSafeInteger(meta.generation) || meta.generation < 1) return false;
    if (!Number.isSafeInteger(meta.segment) || meta.segment < 2 ||
        ![meta.present, meta.ready_ns].every((n) => Number.isSafeInteger(n) && n > 0)) return false;
    if (!Number.isInteger(meta.step) || meta.step < 0 || meta.step > 96 || !META_SCENES.has(meta.scene) || !META_GOALS.has(meta.goal)) return false;
    if (![meta.action, meta.received].every((n) => n === null || (Number.isInteger(n) && n >= 0 && n <= 4095))) return false;
    if (!(meta.snapshot === null || (Number.isSafeInteger(meta.snapshot) && meta.snapshot >= 0)) || !META_STATUSES.has(meta.status)) return false;
    return stream.role === "teacher" ? meta.snapshot === null : stream.role === "model" && meta.snapshot !== null;
  }

  if (window.__IV_FRONTEND_TEST__) {
    window.__ivDashboardTest = { compatibleFrameMeta, validateMeta, frameExpired, previewDelayMs, frameIsNewer };
    return;
  }

  function displayStreamName(stream) {
    return stream.role === "model" ? "独立模型" : `教师实例 ${stream.index + 1}`;
  }
  function makeStreamCard(stream) {
    const card = make("article", "stream-card");
    card.dataset.index = String(stream.index);
    const head = make("div", "stream-head");
    const title = make("strong", "stream-name", displayStreamName(stream));
    title.classList.add("js-stream-name");
    const live = make("span", "live-indicator", "无实时画面"); live.classList.add("js-live-indicator");
    head.append(title, live);
    const frame = make("div", "frame-wrap"); frame.classList.add("js-frame-wrap");
    const img = document.createElement("img"); img.alt = `${displayStreamName(stream)}实时画面`; img.hidden = true; img.className = "js-frame-image";
    const empty = make("div", "frame-empty"); empty.classList.add("js-frame-empty");
    empty.append(make("strong", "", "等待已核验画面"), make("span", "", "未开始、断流或帧已过期"));
    const overlay = make("div", "stream-overlay"); overlay.classList.add("js-frame-overlay");
    frame.append(img, empty, overlay);
    const meta = make("div", "stream-meta"); meta.classList.add("js-stream-meta");
    const detail = make("span", "meta-main js-meta-main", "状态待更新");
    const age = make("span", "js-frame-age", "帧龄 —");
    const actions = make("div", "stream-actions");
    const zoom = make("button", "text-button", "放大"); zoom.type = "button"; zoom.dataset.action = "zoom"; zoom.setAttribute("aria-label", `${displayStreamName(stream)}放大画面`);
    actions.append(zoom); meta.append(detail, age, actions);
    card.append(head, frame, meta);
    return card;
  }

  function ensureStreamCards(streams) {
    const wanted = new Set(streams.map((s) => s.index));
    for (const [idx, st] of streamStates) {
      if (!wanted.has(idx)) { clearFrame(idx); st.card.remove(); streamStates.delete(idx); }
    }
    const empty = streamGrid.querySelector(":scope > .empty-state"); if (empty) empty.remove();
    let added = false;
    for (const stream of streams) {
      let st = streamStates.get(stream.index);
      if (!st) {
        const card = makeStreamCard(stream);
        st = { card, stream, epoch: 0, highwater: null, lastIdentity: null, objectUrl: null, lastReceivedAt: 0, receivedAgeMs: null, reason: "等待画面" };
        streamStates.set(stream.index, st);
        streamGrid.append(card);
        added = true;
      } else {
        st.stream = stream;
        safeText(st.card.querySelector(".js-stream-name"), displayStreamName(stream));
      }
    }
    if (added) {
      for (const [, st] of [...streamStates].sort((a, b) => a[0] - b[0])) streamGrid.append(st.card);
    }
  }

  function clearFrame(index, reason = "暂无新鲜画面") {
    const st = streamStates.get(index);
    const hadImage = Boolean(st && st.lastIdentity);
    const controller = frameControllers.get(index);
    if (controller) controller.abort();
    frameControllers.delete(index);
    const timer = frameTimers.get(index);
    if (timer) clearTimeout(timer);
    frameTimers.delete(index);
    if (st) {
      if (st.expiryTimer) clearTimeout(st.expiryTimer);
      st.expiryTimer = null;
      const img = st.card.querySelector(".js-frame-image");
      img.removeAttribute("src"); img.hidden = true;
      if (st.objectUrl) URL.revokeObjectURL(st.objectUrl);
      st.objectUrl = null; st.lastIdentity = null; st.lastReceivedAt = 0; st.receivedAgeMs = null; st.reason = reason;
      st.card.dataset.live = "false";
      const empty = st.card.querySelector(".js-frame-empty");
      empty.replaceChildren(make("strong", "", reason), make("span", "", "等待新的已核验画面")); empty.hidden = false;
      st.card.querySelector(".js-live-indicator").textContent = "无实时画面";
      st.card.querySelector(".js-frame-overlay").replaceChildren();
      safeText(st.card.querySelector(".js-frame-age"), "帧龄 —");
    }
    if (hadImage && activeDialogIndex === index) renderDialog();
  }

  function paintMeta(st, meta, age) {
    const line = `${label(SCENE_NAMES, meta.scene)} · ${label(GOAL_NAMES, meta.goal)} · ${meta.status === "pending" ? "待验" : meta.status === "acting" ? "执行中" : "开场"}`;
    safeText(st.card.querySelector(".js-meta-main"), line);
    safeText(st.card.querySelector(".js-frame-age"), `步 ${meta.step} · 帧龄 ${fmt(age, 0)} ms`);
    const overlay = st.card.querySelector(".js-frame-overlay");
    overlay.replaceChildren();
    const modelStep = currentStatus && currentStatus.state && currentStatus.state.model_step;
    const gap = meta.snapshot !== null && finite(modelStep) ? Math.max(0, modelStep - meta.snapshot) : null;
    const vals = [`目标 ${label(GOAL_NAMES, meta.goal)}`, `动作 ${meta.action === null ? "—" : meta.action}`, `回执 ${meta.received === null ? "—" : meta.received}`, `步 ${meta.step}`, meta.snapshot === null ? "教师" : `快照 ${meta.snapshot}`, gap === null ? null : `距训练 ${gap} 步`, meta.status === "pending" ? "待验" : meta.status === "acting" ? "执行中" : "开场"].filter(Boolean);
    for (const value of vals) overlay.append(make("span", "tag", value));
    st.card.dataset.live = "true";
    st.card.querySelector(".js-live-indicator").textContent = "实时";
    st.card.querySelector(".js-frame-empty").hidden = true;
  }

  async function fetchFrame(stream) {
    const index = stream.index;
    if (document.hidden || destroyed) return;
    const st = streamStates.get(index);
    if (!st) return;
    if (frameControllers.has(index)) return;
    const requestEpoch = st.epoch;
    const controller = new AbortController(); frameControllers.set(index, controller);
    let timedOut = false;
    const timeout = window.setTimeout(() => { timedOut = true; controller.abort(); }, 3500);
    try {
      const response = await fetch(`/live/${encodeURIComponent(index)}`, { method: "GET", cache: "no-store", credentials: "same-origin", signal: controller.signal });
      if (response.status === 204) return;
      if (!response.ok || response.type === "opaque") throw new Error(`HTTP ${response.status}`);
      const headersReceivedAt = Date.now();
      const header = response.headers.get("X-Frame");
      const ageHeader = response.headers.get("X-Age-Ms");
      let meta;
      try { meta = JSON.parse(header); } catch { throw new Error("帧元数据缺失或损坏"); }
      const age = Number(ageHeader);
      if (!validateMeta(meta, stream) || !finite(age)) throw new Error("帧元数据无效");
      if (!compatibleFrameMeta(stream.meta, meta)) return;
      if (frameExpired(age, Date.now() - headersReceivedAt, staleLimitMs())) return;
      const identity = `${meta.instance}:${meta.generation}:${meta.segment}:${meta.present}`;
      if (!frameIsNewer(meta, st.highwater)) return;
      const blob = await response.blob();
      if (controller.signal.aborted || requestEpoch !== st.epoch || !blob.size) return;
      if (frameExpired(age, Date.now() - headersReceivedAt, staleLimitMs())) return;
      const latest = currentStream(index);
      if (!latest || !streamIsFresh(latest) || !compatibleFrameMeta(latest.meta, meta)) return;
      if (!frameIsNewer(meta, st.highwater)) return;
      const url = URL.createObjectURL(blob);
      if (st.objectUrl) URL.revokeObjectURL(st.objectUrl);
      st.objectUrl = url; st.lastIdentity = identity; st.highwater = { instance: meta.instance, generation: meta.generation, segment: meta.segment, present: meta.present };
      st.lastReceivedAt = Date.now(); st.receivedAgeMs = age + (st.lastReceivedAt - headersReceivedAt);
      const img = st.card.querySelector(".js-frame-image"); img.src = url; img.hidden = false;
      paintMeta(st, meta, st.receivedAgeMs);
      if (activeDialogIndex === index) renderDialog();
      scheduleExpiry(index, identity);
    } catch (error) {
      if (requestEpoch === st.epoch && !controller.signal.aborted) clearFrame(index, "直播失败，画面已清除");
      else if (timedOut && requestEpoch === st.epoch && !document.hidden) clearFrame(index, "直播请求超时");
    } finally {
      clearTimeout(timeout);
      if (frameControllers.get(index) === controller) frameControllers.delete(index);
      if (requestEpoch === st.epoch && !destroyed && !document.hidden) scheduleFrame(index, previewDelayMs(currentStatus && currentStatus.preview_fps));
    }
  }

  function staleLimitMs() {
    const seconds = currentStatus && currentStatus.stale_seconds;
    return finite(seconds) ? Math.max(1, seconds * 1000) : 3000;
  }
  function currentStream(index) {
    return currentStatus && currentStatus.streams.find((stream) => stream.index === index);
  }
  function heartbeatFresh() {
    if (!currentStatus) return false;
    if (currentStatus.state && currentStatus.state.stage === "idle") return true;
    if (!finite(heartbeatAgeAtReceiveMs)) return false;
    return heartbeatAgeAtReceiveMs + (Date.now() - statusSeenAt) <= staleLimitMs();
  }
  function streamIsFresh(stream) {
    return Boolean(currentStatus && currentStatus.state && currentStatus.state.stage !== "idle" && currentStatus.state.stage !== "finished" &&
      stream && stream.live && stream.meta && stream.status !== "stale" &&
      heartbeatFresh() && (!finite(stream.age_ms) || stream.age_ms + (Date.now() - statusSeenAt) <= staleLimitMs()));
  }
  function scheduleFrame(index, delay = 0) {
    const st = streamStates.get(index);
    if (!st || destroyed || document.hidden || frameTimers.has(index) || frameControllers.has(index)) return;
    const timer = window.setTimeout(() => {
      frameTimers.delete(index);
      const stream = currentStream(index);
      if (stream && streamIsFresh(stream)) fetchFrame(stream);
    }, delay);
    frameTimers.set(index, timer);
  }
  function scheduleExpiry(index, identity) {
    const st = streamStates.get(index);
    if (!st) return;
    if (st.expiryTimer) clearTimeout(st.expiryTimer);
    const remaining = Math.max(0, staleLimitMs() - st.receivedAgeMs);
    st.expiryTimer = window.setTimeout(() => {
      if (st.lastIdentity === identity && st.receivedAgeMs + (Date.now() - st.lastReceivedAt) >= staleLimitMs()) {
        clearFrame(index, "原始帧已过期");
      }
    }, remaining);
  }
  function updateFrames() {
    if (!currentStatus) return;
    for (const stream of currentStatus.streams) {
      const st = streamStates.get(stream.index);
      if (!st) continue;
      const identity = stream.meta && `${stream.meta.instance}:${stream.meta.generation}:${stream.meta.segment}:${stream.meta.scene}:${stream.meta.goal}:${stream.meta.snapshot}`;
      if (st.currentIdentity !== identity) {
        st.epoch += 1;
        st.currentIdentity = identity;
        clearFrame(stream.index, stream.live ? "实例身份已切换，等待新帧" : "实例未运行");
      }
      if (!streamIsFresh(stream) || !validateMeta(stream.meta, stream)) {
        clearFrame(stream.index, heartbeatFresh() ? (stream.status === "stale" ? "画面已过期" : "实例未运行") : "心跳过期，实例离线");
        continue;
      }
      if (st.lastIdentity && st.receivedAgeMs + (Date.now() - st.lastReceivedAt) >= staleLimitMs()) clearFrame(stream.index, "原始帧已过期");
      scheduleFrame(stream.index);
    }
  }

  function stageText(state) {
    if (state && state.stage === "decision") {
      const fatal = (state.alerts || []).some((a) => a.severity === "fatal");
      return fatal ? "待用户决定 · 停工告警" : STAGE_NAMES.decision;
    }
    return state ? label(STAGE_NAMES, state.stage) : "等待数据";
  }
  function setMetric(id, value) { safeText(document.querySelector(`#${id}`), value); }
  function renderOverview(status) {
    const state = status.state || {};
    const stateExpired = !heartbeatFresh();
    safeText(document.querySelector("#run-label"), `运行 ${status.run || "—"}`);
    safeText(document.querySelector("#recipe-label"), `配方 ${typeof state.recipe === "string" ? state.recipe : "—"}`);
    setMetric("stage-label", stateExpired ? "状态过期" : stageText(state));
    setMetric("metric-seconds", stateExpired ? "过期" : fmtMaybe(state.seconds, " s", 1));
    setMetric("budget-seconds", `预算 ${stateExpired ? "—" : fmt(state.max_seconds, 0)} s`);
    setMetric("metric-segments", stateExpired ? "过期" : fmt(state.segments, 0)); setMetric("budget-segments", `预算 ${stateExpired ? "—" : fmt(state.max_segments, 0)}`);
    setMetric("metric-steps", stateExpired ? "过期" : fmt(state.steps, 0)); setMetric("budget-steps", `预算 ${stateExpired ? "—" : fmt(state.max_steps, 0)}`);
    setMetric("metric-updates", stateExpired ? "过期" : fmt(state.updates, 0)); setMetric("budget-updates", `预算 ${stateExpired ? "—" : fmt(state.max_updates, 0)}`);
    setMetric("metric-throughput", stateExpired ? "过期" : fmtMaybe(state.throughput, "", 2)); setMetric("metric-update-rate", stateExpired ? "过期" : fmtMaybe(state.update_rate, "", 2));
    setMetric("metric-wait", stateExpired ? "过期" : fmtMaybe(state.wait_seconds, " s")); setMetric("metric-backpressure", `背压 ${stateExpired ? "—" : fmtMaybe(state.backpressure_seconds, " s")}`);
    setMetric("metric-memory-free", stateExpired ? "过期" : fmtMaybe(state.memory_free_gib, " GiB")); setMetric("metric-memory-used", `已用 ${stateExpired ? "—" : fmtMaybe(state.memory_gib, " GiB")}`);
    const age = heartbeatAgeAtReceiveMs === null ? state.age_ms : heartbeatAgeAtReceiveMs + (Date.now() - statusSeenAt);
    setMetric("heartbeat-label", finite(age) ? `最后心跳 ${fmt(age / 1000, 1)} 秒前${stateExpired ? " · 已过期" : ""}` : "最后心跳待测");
    renderCached("alerts", state.alerts || [], () => renderAlerts(state.alerts || []));
    setMetric("initial-loss", validNumber(state.initial_loss) ? precise(state.initial_loss) : "待测");
    setMetric("debug-loss", validNumber(state.debug_loss) ? precise(state.debug_loss) : "待测");
    setMetric("preview-ms", fmtMaybe(state.preview_ms, " ms", 3));
    setMetric("model-step", fmt(state.model_step, 0));
    return stateExpired;
  }

  function renderCached(key, value, render) {
    let signature;
    try { signature = JSON.stringify(value); } catch { signature = String(Date.now()); }
    if (renderSignatures.get(key) === signature) return;
    renderSignatures.set(key, signature);
    render();
  }

  function renderAlerts(alerts) {
    const root = document.querySelector("#persistent-alerts"); root.replaceChildren();
    const severityRank = { fatal: 0, warning: 1, info: 2 };
    const valid = alerts.filter((a) => a && ALERT_SEVERITIES[a.severity] && ALERT_CODES.has(a.code) && ALERT_SOURCES.has(a.source) && evidenceValid(a.evidence) && Number.isInteger(a.count) && a.count > 0)
      .sort((a, b) => severityRank[a.severity] - severityRank[b.severity] || (finite(b.last) ? b.last : 0) - (finite(a.last) ? a.last : 0)).slice(0, 24);
    if (!valid.length) { root.append(make("div", "empty-inline", "暂无告警 · 等待状态快照")); return; }
    for (const a of valid) {
      const row = make("div", "alert-row"); row.dataset.severity = a.severity;
      const severity = make("strong", `severity ${a.severity}`, ALERT_SEVERITIES[a.severity]);
      const title = make("span", "", `${ALERT_CODE_NAMES[a.code]} · ${ALERT_SOURCE_NAMES[a.source]}${Number.isInteger(a.index) ? ` · 实例 ${a.index + 1}` : ""}`);
      const impact = make("span", "", `${fmt(a.first, 1)}s → ${fmt(a.last, 1)}s · ${a.count} 次${a.severity === "fatal" ? " · 停工原因常驻" : ""}`);
      const evidence = make("code", "alert-evidence", a.evidence);
      row.append(severity, title, impact, evidence); root.append(row);
    }
  }

  function renderPipeline(items) {
    const root = document.querySelector("#pipeline-list"); root.replaceChildren();
    const ordered = [...items].sort((a, b) => Object.keys(PIPELINE_NAMES).indexOf(a.name) - Object.keys(PIPELINE_NAMES).indexOf(b.name));
    if (!ordered.length) { root.append(make("div", "empty-state", "暂无流水线状态")); return; }
    for (const item of ordered) {
      if (!Object.hasOwn(PIPELINE_NAMES, item.name) || !Object.hasOwn(PIPELINE_STATES, item.status)) continue;
      const card = make("article", "pipeline-card");
      const top = make("div", "pipeline-top"); top.append(make("strong", "", PIPELINE_NAMES[item.name]));
      const state = make("span", "pipeline-status", PIPELINE_STATES[item.status]); state.dataset.state = item.status; top.append(state);
      const stats = make("div", "pipeline-stats"); stats.append(make("span", "", `数量 ${fmt(item.count, 0)}`), make("span", "", `速率 ${fmt(item.rate, 2)}/s`));
      const queue = make("div", "pipeline-stats"); queue.append(make("span", "", `队列 ${fmt(item.queue, 0)}`));
      card.append(top, stats, queue); root.append(card);
    }
    safeText(document.querySelector("#pipeline-summary"), `${ordered.length} 个组件 · 状态快照`);
  }

  function renderCurves(curves, modelStep) {
    const legend = document.querySelector("#curve-legend"); const chart = document.querySelector("#curve-chart");
    legend.replaceChildren(); chart.replaceChildren();
    const committed = Number.isInteger(modelStep) ? curves.filter((row) => Number.isInteger(row.step) && row.step > 0 && row.step <= modelStep) : [];
    if (!committed.length) { chart.append(make("div", "empty-state", "尚无可核验的已提交真实训练更新")); return; }
    const available = SERIES.filter(([key]) => committed.some((row) => validNumber(row[key])));
    if (!available.length) { chart.append(make("div", "empty-state", "已提交训练步暂无有效曲线值")); return; }
    for (const [key, name, color] of available) { const item = make("span", "legend-item"); item.style.setProperty("--legend", color); item.append(make("i"), document.createTextNode(name)); legend.append(item); }
    const width = 900, height = 235, left = 48, right = 14, top = 12, bottom = 29;
    const axis = document.querySelector("#curve-axis").value;
    const validRows = committed.filter((r) => finite(r[axis]));
    if (!validRows.length) { chart.append(make("div", "empty-state", "当前横轴没有有效数据")); return; }
    const xs = validRows.map((r) => r[axis]); const xMin = Math.min(...xs), xMax = Math.max(...xs);
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"); svg.setAttribute("viewBox", `0 0 ${width} ${height}`); svg.setAttribute("role", "img"); svg.setAttribute("aria-label", `按${axis === "step" ? "优化步" : "墙钟时间"}显示训练曲线`);
    for (let tick = 0; tick <= 4; tick++) {
      const y = top + (height - top - bottom) * tick / 4;
      const line = document.createElementNS(svg.namespaceURI, "line"); line.setAttribute("x1", left); line.setAttribute("x2", width - right); line.setAttribute("y1", y); line.setAttribute("y2", y); line.setAttribute("class", "chart-grid"); svg.append(line);
    }
    const seriesScale = new Map();
    for (const [key, name, color] of available) {
      const values = validRows.map((r) => r[key]).filter(validNumber); if (!values.length) continue;
      let min = Math.min(...values), max = Math.max(...values); if (min === max) { min -= Math.abs(min) * .05 + .001; max += Math.abs(max) * .05 + .001; }
      const group = document.createElementNS(svg.namespaceURI, "g"); group.style.setProperty("--series", color); group.setAttribute("aria-label", name);
      let d = ""; let started = false;
      validRows.forEach((r) => {
        if (!validNumber(r[key])) { started = false; return; }
        const x = left + (xMax === xMin ? .5 : (r[axis] - xMin) / (xMax - xMin)) * (width - left - right);
        const y = height - bottom - ((r[key] - min) / (max - min)) * (height - top - bottom);
        d += `${started ? " L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`; started = true;
        const dot = document.createElementNS(svg.namespaceURI, "circle"); dot.setAttribute("cx", x); dot.setAttribute("cy", y); dot.setAttribute("r", "2.4"); dot.setAttribute("class", "chart-dot");
        const title = document.createElementNS(svg.namespaceURI, "title"); title.textContent = `${name}: ${precise(r[key])} · ${axis} ${fmt(r[axis], 2)}`; dot.append(title); group.append(dot);
      });
      if (d) { const path = document.createElementNS(svg.namespaceURI, "path"); path.setAttribute("d", d); path.setAttribute("class", "chart-line"); group.prepend(path); }
      svg.append(group); seriesScale.set(key, [min, max]);
    }
    for (const [x, anchor] of [[left, "start"], [width - right, "end"]]) { const text = document.createElementNS(svg.namespaceURI, "text"); text.setAttribute("x", x); text.setAttribute("y", height - 7); text.setAttribute("text-anchor", anchor); text.setAttribute("class", "chart-label"); text.textContent = fmt(x === left ? xMin : xMax, 0); svg.append(text); }
    chart.append(svg);
    document.querySelector("#curve-footnote").textContent = `横轴：${axis === "step" ? "优化步" : "墙钟秒"} · ${committed.length} 个真实训练更新 · 各指标独立缩放；悬停可读完整精度`;
  }

  function renderQuality(rows) {
    const trainingBody = document.querySelector("#quality-body");
    const evalBody = document.querySelector("#evaluation-body");
    const training = rows.filter((row) => row.scope === "train" || row.scope === "debug" || row.scope === "preview");
    const evaluation = rows.filter((row) => row.scope === "initial" || row.scope === "short_train");
    fillTable(trainingBody, training, 11, (row) => [
      label(SCENE_NAMES, row.scene), label(GOAL_NAMES, row.goal), label(CONDITION_NAMES, row.condition),
      label(LAYOUT_NAMES, row.layout), label(SCOPE_NAMES, row.scope), percent(row.target), percent(row.actual),
      fmt(row.steps, 0), fmt(row.unique, 0), fmt(row.sources, 0), `${fmt(row.rejected, 0)} / ${fmt(row.gap, 0)}`,
    ], "暂无训练 / 覆盖数据");
    fillTable(evalBody, evaluation, 11, (row) => [
      label(SCENE_NAMES, row.scene), label(GOAL_NAMES, row.goal), label(CONDITION_NAMES, row.condition),
      label(LAYOUT_NAMES, row.layout), label(SCOPE_NAMES, row.scope), fmt(row.steps, 0), fmt(row.unique, 0),
      `${fmt(row.completed, 0)} / ${fmt(row.attempts, 0)}`, `${fmt(row.mistakes, 0)} / ${fmt(row.stops, 0)}`,
      fmt(row.recovery, 2), fmt(row.sources, 0),
    ], "暂无独立初始 / 短训闭环评测");
  }

  function fillTable(body, rows, columns, valuesFor, emptyText) {
    body.replaceChildren();
    if (!rows.length) { const tr = body.insertRow(); const td = tr.insertCell(); td.colSpan = columns; td.className = "table-empty"; td.textContent = emptyText; return; }
    for (const row of rows) {
      const tr = body.insertRow();
      for (const value of valuesFor(row)) tr.insertCell().textContent = value;
    }
  }

  function percent(value) { return finite(value) ? `${fmt(value * 100, 2)}%` : "待测"; }
  function precise(value) { return value === 0 ? "0" : Math.abs(value) < 0.001 ? value.toExponential(4) : value.toPrecision(7); }

  function renderResources(state) {
    const root = document.querySelector("#resource-grid"); root.replaceChildren();
    let count = 0;
    for (const [key, title] of RESOURCE_FIELDS) {
      if (!Object.hasOwn(state, key)) continue;
      const item = make("div", "resource-item"); item.append(make("span", "", title), make("strong", "", fmt(state[key], key.endsWith("_ms") ? 2 : 1))); root.append(item); count++;
    }
    if (!count) root.append(make("span", "empty-inline", "资源指标待测 · 无原因信息"));
  }

  function renderResourceTrend(curves, modelStep) {
    const root = document.querySelector("#resource-chart"); root.replaceChildren();
    const rows = Number.isInteger(modelStep) ? curves.filter((row) => Number.isInteger(row.step) && row.step > 0 && row.step <= modelStep) : [];
    const keys = RESOURCE_SERIES.filter(([key]) => rows.some((row) => validNumber(row[key])));
    if (!keys.length) { root.append(make("div", "empty-inline", "暂无已提交训练步内的资源趋势")); return; }
    const legend = make("div", "curve-legend");
    for (const [, name, color] of keys) { const item = make("span", "legend-item"); item.style.setProperty("--legend", color); item.append(make("i"), document.createTextNode(name)); legend.append(item); }
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 800 150"); svg.setAttribute("role", "img"); svg.setAttribute("aria-label", "训练期间 CPU、GPU、内存与磁盘趋势");
    for (let i = 0; i < 3; i++) { const line = document.createElementNS(svg.namespaceURI, "line"); const y = 12 + i * 54; line.setAttribute("x1", "8"); line.setAttribute("x2", "790"); line.setAttribute("y1", y); line.setAttribute("y2", y); line.setAttribute("class", "chart-grid"); svg.append(line); }
    const xMin = rows[0].step, xMax = rows[rows.length - 1].step;
    for (const [key, name, color] of keys) {
      const vals = rows.map((row) => row[key]).filter(validNumber);
      let min = Math.min(...vals), max = Math.max(...vals); if (min === max) { min -= Math.abs(min) * .05 + .001; max += Math.abs(max) * .05 + .001; }
      let d = "", started = false;
      for (const row of rows) {
        if (!validNumber(row[key])) { started = false; continue; }
        const x = 8 + (xMax === xMin ? .5 : (row.step - xMin) / (xMax - xMin)) * 782;
        const y = 138 - (row[key] - min) / (max - min) * 126;
        d += `${started ? " L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`; started = true;
      }
      const path = document.createElementNS(svg.namespaceURI, "path"); path.setAttribute("d", d); path.setAttribute("class", "chart-line"); path.style.setProperty("--series", color); path.setAttribute("aria-label", `${name} ${precise(min)} 到 ${precise(max)}`); svg.append(path);
    }
    root.append(legend, svg);
  }

  function renderCounters(counters) {
    const root = document.querySelector("#counter-grid"); root.replaceChildren();
    let count = 0;
    for (const [key, title] of COUNTER_FIELDS) {
      if (!Object.hasOwn(counters, key)) continue;
      const item = make("div", "resource-item"); item.append(make("span", "", title), make("strong", "", fmt(counters[key], key.endsWith("_ms") ? 2 : 0))); root.append(item); count++;
    }
    const clients = counters.clients;
    const note = make("div", "subscription-note", clients === 0
      ? "无订阅连接：服务端应停止编码与推送"
      : finite(clients) ? `${fmt(clients, 0)} 个当前 HTTP 连接；断开后释放预览`
        : "订阅状态待测：暂无可核查的连接计数");
    root.append(note);
    if (!count) root.prepend(make("span", "empty-inline", "预览计数器待测"));
  }

  function renderEvents(events) {
    const root = document.querySelector("#event-list"); root.replaceChildren();
    const allowed = new Set(["checkpoint", "restore", "screen", "approved", "rejected", "update", "preview", "policy", "stop"]);
    const rows = events.filter((e) => e && allowed.has(e.kind) && evidenceValid(e.evidence)).slice(-32).reverse();
    if (!rows.length) { root.append(make("div", "empty-inline", "暂无脱敏事件")); return; }
    for (const event of rows) {
      const row = make("div", "event-row"); row.append(make("time", "", `${fmt(event.seconds, 1)}s`), make("span", "", `${EVENT_NAMES[event.kind]}${Number.isInteger(event.step) ? ` · 步 ${event.step}` : ""}`), make("code", "", event.evidence)); root.append(row);
    }
  }

  function renderDialog() {
    if (activeDialogIndex === null) return;
    const st = streamStates.get(activeDialogIndex);
    if (!st) return;
    let copy = dialogContent.querySelector(".stream-card");
    if (!copy) {
      copy = make("div", "stream-card");
      const wrap = make("div", "frame-wrap");
      const img = document.createElement("img"); img.className = "js-dialog-image"; img.alt = `${displayStreamName(st.stream)}放大实时画面`; img.hidden = true;
      const empty = make("div", "frame-empty js-dialog-empty", "等待实时画面");
      wrap.append(img, empty);
      const info = make("div", "stream-meta");
      info.append(make("span", "meta-main js-dialog-meta", ""), make("span", "js-dialog-age", ""));
      copy.append(wrap, info); dialogContent.append(copy);
    }
    const image = copy.querySelector(".js-dialog-image");
    const empty = copy.querySelector(".js-dialog-empty");
    if (st.objectUrl && st.lastIdentity) {
      image.src = st.objectUrl; image.hidden = false; empty.hidden = true;
      safeText(copy.querySelector(".js-dialog-meta"), st.card.querySelector(".js-meta-main").textContent);
      safeText(copy.querySelector(".js-dialog-age"), st.card.querySelector(".js-frame-age").textContent);
    } else {
      image.removeAttribute("src"); image.hidden = true; empty.hidden = false; safeText(empty, st.reason || "暂无实时画面");
      safeText(copy.querySelector(".js-dialog-meta"), st.reason || "暂无实时画面");
      safeText(copy.querySelector(".js-dialog-age"), "等待新帧");
    }
    safeText(document.querySelector("#dialog-title"), `${displayStreamName(st.stream)} · 实时画面`);
  }

  function renderStatus(status, requestStartedAt) {
    currentStatus = status; statusSeenAt = Date.now();
    heartbeatAgeAtReceiveMs = finite(status.state && status.state.age_ms)
      ? status.state.age_ms + (statusSeenAt - requestStartedAt)
      : null;
    setConnection("API 已连接", "good");
    const state = status.state || {};
    const stateExpired = renderOverview(status);
    const curves = !stateExpired && Array.isArray(state.curves) ? state.curves : [];
    const quality = !stateExpired && Array.isArray(state.quality) ? state.quality : [];
    renderCached("pipeline", stateExpired ? [] : state.pipeline || [], () => renderPipeline(stateExpired ? [] : state.pipeline || []));
    renderCached("curves", [curves, state.model_step, document.querySelector("#curve-axis").value], () => renderCurves(curves, state.model_step));
    renderCached("quality", quality, () => renderQuality(quality));
    renderCached("resources", stateExpired ? {} : RESOURCE_FIELDS.map(([key]) => state[key]), () => renderResources(stateExpired ? {} : state));
    renderCached("resource-trend", [curves, state.model_step], () => renderResourceTrend(curves, state.model_step));
    renderCached("events", stateExpired ? [] : state.events || [], () => renderEvents(stateExpired ? [] : state.events || []));
    const counters = stateExpired ? {} : status.counters || {};
    renderCached("counters", counters, () => renderCounters(counters));
    const streams = Array.isArray(status.streams) ? status.streams.filter((s) => Number.isInteger(s.index) && (s.role === "teacher" || s.role === "model")).sort((a, b) => a.index - b.index) : [];
    ensureStreamCards(streams);
    safeText(document.querySelector("#stream-summary"), `${streams.filter((stream) => streamIsFresh(stream)).length} / ${streams.length} 路在线 · ${fmtMaybe(status.preview_fps, " fps", 1)} · 独立按需拉取`);
    updateFrames();
  }

  async function pollStatus() {
    if (destroyed) return;
    if (statusController) statusController.abort();
    const controller = new AbortController();
    statusController = controller;
    let timedOut = false;
    const timeout = window.setTimeout(() => { timedOut = true; controller.abort(); }, 4000);
    const requestStartedAt = Date.now();
    try {
      const response = await fetch("/api/status", { cache: "no-store", credentials: "same-origin", headers: { Accept: "application/json" }, signal: controller.signal });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const payload = await response.json();
      if (!payload || typeof payload !== "object" || !Array.isArray(payload.streams) || !payload.state || typeof payload.state !== "object") throw new Error("状态格式无效");
      renderStatus(payload, requestStartedAt);
    } catch (error) {
      if (!(error.name === "AbortError" && !timedOut)) setConnection("连接中断", "bad");
      if (currentStatus && (error.name !== "AbortError" || timedOut || Date.now() - statusSeenAt > staleLimitMs())) {
        for (const index of streamStates.keys()) clearFrame(index, "状态连接中断，画面已清除");
        currentStatus = null;
        heartbeatAgeAtReceiveMs = null;
        setMetric("stage-label", "状态过期");
        setMetric("heartbeat-label", "API 不可用 · 等待恢复");
        for (const id of ["metric-seconds", "metric-segments", "metric-steps", "metric-updates", "metric-throughput", "metric-update-rate", "metric-wait", "metric-memory-free"]) setMetric(id, "过期");
        setMetric("budget-seconds", "预算 —");
        for (const id of ["budget-segments", "budget-steps", "budget-updates", "metric-backpressure", "metric-memory-used"]) setMetric(id, "—");
        renderCached("pipeline", [], () => renderPipeline([]));
        renderCached("curves", [], () => renderCurves([], null));
        renderCached("quality", [], () => renderQuality([]));
        renderCached("resources", {}, () => renderResources({}));
        renderCached("resource-trend", [], () => renderResourceTrend([], null));
        renderCached("events", [], () => renderEvents([]));
        renderCached("counters", {}, () => renderCounters({}));
        safeText(document.querySelector("#stream-summary"), "状态连接中断 · 直播离线");
      }
    } finally {
      clearTimeout(timeout);
      if (statusController === controller) statusController = null;
      if (!destroyed) {
        if (pollTimer) clearTimeout(pollTimer);
        pollTimer = window.setTimeout(pollStatus, document.hidden ? 5000 : 1000);
      }
    }
  }

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      if (statusController) statusController.abort();
      for (const idx of streamStates.keys()) clearFrame(idx, "标签页隐藏，预览已暂停");
      if (pollTimer) clearTimeout(pollTimer);
      pollTimer = setTimeout(pollStatus, 5000);
    } else {
      if (pollTimer) clearTimeout(pollTimer);
      for (const idx of streamStates.keys()) clearFrame(idx, "标签页恢复，等待新帧");
      pollStatus();
    }
  });
  streamGrid.addEventListener("click", (event) => {
    const button = event.target.closest("button[data-action='zoom']");
    if (!button) return;
    const card = button.closest(".stream-card"); activeDialogIndex = Number(card.dataset.index); renderDialog();
    if (typeof dialog.showModal === "function") dialog.showModal(); else dialog.setAttribute("open", "");
  });
  document.querySelector("#dialog-close").addEventListener("click", () => dialog.close());
  dialog.addEventListener("close", () => { activeDialogIndex = null; dialogContent.replaceChildren(); });
  document.querySelector("#curve-axis").addEventListener("change", () => {
    if (!currentStatus || !heartbeatFresh()) return;
    const state = currentStatus.state || {};
    const curves = Array.isArray(state.curves) ? state.curves : [];
    renderCurves(curves, state.model_step);
    renderSignatures.set("curves", JSON.stringify([curves, state.model_step, document.querySelector("#curve-axis").value]));
  });
  window.addEventListener("pagehide", () => {
    destroyed = true; if (pollTimer) clearTimeout(pollTimer);
    if (statusController) statusController.abort();
    for (const idx of streamStates.keys()) clearFrame(idx, "页面已关闭");
    frameControllers.clear();
    frameTimers.clear();
  }, { once: true });
  pollStatus();
})();
