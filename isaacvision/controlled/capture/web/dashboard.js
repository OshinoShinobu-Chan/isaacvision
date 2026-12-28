"use strict";

const byId = (id) => document.getElementById(id);
const number = new Intl.NumberFormat("zh-CN");
const decimal = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 1 });
const date = new Intl.DateTimeFormat("zh-CN", {
  year: "numeric", month: "2-digit", day: "2-digit",
  hour: "2-digit", minute: "2-digit", second: "2-digit", hourCycle: "h23",
});
const previewPath = /^previews\/[0-9a-f]{64}\.png$/;
const runState = {
  ready: ["准备就绪", "neutral"],
  running: ["采集中", "ok"],
  interrupted: ["已中断", "warn"],
  completed: ["已完成", "ok"],
  blocked: ["已阻塞", "warn"],
  failed: ["任务失败", "error"],
};
const workerState = {
  starting: ["正在启动", "info"],
  idle: ["空闲", "neutral"],
  running: ["采集中", "ok"],
  stopped: ["已停止", "neutral"],
  failed: ["失败", "error"],
  retrying: ["重试中", "warn"],
};

let refreshSeconds = 60;
let lastSnapshot = null;
let snapshotAgeOrigin = 0;
let connection = "waiting";
let refreshTimer;
let refreshing = false;
let lastWorkers = "";
let lastRecent = "";
let recentCards = new Map();

function create(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function set(id, text) {
  const node = byId(id);
  if (node.textContent !== text) node.textContent = text;
}

function setPill(node, [label, tone]) {
  node.dataset.tone = tone;
  node.textContent = label;
}

function showTime(node, seconds) {
  const time = new Date(seconds * 1000);
  node.dateTime = time.toISOString();
  node.textContent = date.format(time);
}

function showBytes(size) {
  const units = ["B", "kB", "MB", "GB", "TB", "PB"];
  let unit = 0;
  while (size >= 1000 && unit < units.length - 1) {
    size /= 1000;
    unit += 1;
  }
  return `${decimal.format(size)} ${units[unit]}`;
}

function secondsAgo(ms) {
  const seconds = Math.max(0, Math.floor(ms / 1000));
  if (seconds < 60) return `${seconds} 秒前`;
  if (seconds < 3600) return `${Math.floor(seconds / 60)} 分钟前`;
  if (seconds < 86400) return `${Math.floor(seconds / 3600)} 小时前`;
  return `${Math.floor(seconds / 86400)} 天前`;
}

function showConnection() {
  const age = performance.now() - snapshotAgeOrigin;
  let label;
  let detail;
  let tone;
  if (connection === "waiting") {
    [label, tone, detail] = ["正在连接", "neutral", "等待来自采集任务的状态快照。"];
  } else if (connection === "missing") {
    [label, tone, detail] = ["等待快照", "info", "采集任务尚未发布状态。"];
  } else if (connection === "invalid") {
    [label, tone, detail] = ["快照暂不可读", "warn", "暂时无法读取任务状态。"];
  } else if (connection === "offline") {
    [label, tone, detail] = ["连接中断", "error", "无法连接本地监控服务，稍后自动重试。"];
  } else if (age >= Math.max(refreshSeconds * 2, 15) * 1000) {
    const active = ["ready", "running"].includes(lastSnapshot.state);
    [label, tone] = active ? ["快照已陈旧", "warn"] : ["历史快照", "neutral"];
    detail = `可连接服务 · 快照更新于 ${secondsAgo(age)}`;
  } else {
    [label, tone, detail] = ["已连接", "ok", `快照更新于 ${secondsAgo(age)}`];
  }
  if (connection !== "online" && lastSnapshot) {
    detail = `保留上次成功读取的快照，更新于 ${secondsAgo(age)}。`;
  }
  byId("connection").dataset.tone = tone;
  set("connection-label", label);
  set("connection-detail", detail);
}

function fillTags(node, values) {
  if (values.length === 0) {
    node.replaceChildren(create("span", "tag-empty", "无配方标签"));
  } else {
    node.replaceChildren(...values.map((tag) => create("bdi", "tag", tag)));
  }
}

function episodeLabel(episode, fallback) {
  const line = create("p", "episode", "场景 ");
  line.append(create("bdi", "", episode || fallback));
  return line;
}

function workerCard(worker) {
  const card = create("article", "panel worker");
  const heading = create("header", "worker-title");
  const pill = create("span", "pill");
  setPill(pill, workerState[worker.state]);
  heading.append(create("h3", "", `进程 #${number.format(worker.id)}`), pill);
  const tags = create("div", "tags");
  fillTags(tags, worker.tags);
  card.append(heading, episodeLabel(worker.episode_id, "暂无场景"), tags);
  if (worker.message) {
    const detail = create("p", "worker-detail", worker.message);
    detail.dir = "auto";
    card.append(detail);
  }
  const stats = create("div", "worker-stats");
  const success = create("span", "", "成功 ");
  success.append(create("strong", "", number.format(worker.captured)));
  const failed = create("span", "", "失败 ");
  failed.append(create("strong", "", number.format(worker.failed)));
  const updated = create("time", "");
  updated.title = "进程状态更新时间";
  showTime(updated, worker.updated_at);
  stats.append(success, failed, updated);
  card.append(stats);
  return card;
}

function showWorkers(workers) {
  const serialized = JSON.stringify(workers);
  if (lastWorkers === serialized) return;
  lastWorkers = serialized;
  set("worker-count", `${number.format(workers.length)} 个进程`);
  const cards = workers.length ? workers.map(workerCard) : [create("p", "empty", "暂无采集进程。")];
  byId("workers").replaceChildren(...cards);
}

function openPreview(entry) {
  const dialog = byId("preview-dialog");
  const image = byId("preview-image");
  image.hidden = false;
  byId("preview-error").hidden = true;
  set("preview-title", entry.episode_id || "截图预览");
  set("preview-meta", `进程 #${number.format(entry.worker)} · ${date.format(entry.captured_at * 1000)}`);
  fillTags(byId("preview-tags"), entry.tags);
  dialog.showModal();
  image.src = `/${entry.path}`;
}

function recentCard(entry) {
  const card = create("article", "panel recent-card");
  const button = create("button", "recent-button");
  button.type = "button";
  button.setAttribute("aria-haspopup", "dialog");
  button.setAttribute("aria-label", `查看截图：${entry.episode_id || "未记录场景"}`);
  const thumbnail = create("span", "thumbnail");
  const image = create("img", "");
  image.width = 854;
  image.height = 480;
  image.alt = "";
  image.loading = "lazy";
  image.decoding = "async";
  const error = create("span", "image-error", "截图暂不可用");
  error.hidden = true;
  image.addEventListener("error", () => {
    image.hidden = true;
    error.hidden = false;
  });
  image.addEventListener("load", () => {
    image.hidden = false;
    error.hidden = true;
  });
  const action = create("span", "image-action", "查看");
  thumbnail.append(image, error, action);
  const caption = create("div", "recent-caption");
  const details = create("p", "recent-details", `进程 #${number.format(entry.worker)} · `);
  const captured = create("time", "");
  showTime(captured, entry.captured_at);
  details.append(captured);
  const tags = create("div", "tags");
  fillTags(tags, entry.tags);
  caption.append(episodeLabel(entry.episode_id, "未记录"), details, tags);
  button.append(thumbnail);
  button.addEventListener("click", () => openPreview(entry));
  card.append(button, caption);
  return {
    card,
    load() {
      const source = `/${entry.path}`;
      if (image.hidden) {
        image.hidden = false;
        error.hidden = true;
        image.removeAttribute("src");
      }
      if (image.getAttribute("src") !== source) image.src = source;
    },
  };
}

function showRecent(entries) {
  const serialized = JSON.stringify(entries);
  if (lastRecent !== serialized) {
    lastRecent = serialized;
    const nextCards = new Map();
    const occurrences = new Map();
    for (const entry of entries) {
      if (!previewPath.test(entry.path)) continue;
      const identity = JSON.stringify(entry);
      const occurrence = (occurrences.get(identity) || 0) + 1;
      occurrences.set(identity, occurrence);
      const key = `${identity}:${occurrence}`;
      nextCards.set(key, recentCards.get(key) || recentCard(entry));
    }
    recentCards = nextCards;
    const cards = [...recentCards.values()].map(({ card }) => card);
    const focused = document.activeElement;
    byId("recent").replaceChildren(...(cards.length ? cards : [create("p", "empty", "暂无成功截图。")]));
    if (focused && byId("recent").contains(focused)) focused.focus({ preventScroll: true });
    set("recent-count", `${number.format(cards.length)} 张截图`);
  }
  for (const card of recentCards.values()) card.load();
}

function showTemporary(temporary) {
  const status = byId("temporary-status");
  const note = byId("temporary-note");
  if (!temporary) {
    setPill(status, ["旧状态未记录", "neutral"]);
    for (const id of ["temporary-sampled", "temporary-sampled-peak", "temporary-reserved-peak", "temporary-limit"]) {
      set(id, "—");
    }
    note.dataset.tone = "neutral";
    set("temporary-note", "该状态快照未包含暂存信息，无法追溯已有历史或峰值。");
    return;
  }
  set("temporary-sampled", showBytes(temporary.sampled_bytes));
  set("temporary-sampled-peak", showBytes(temporary.sampled_peak_bytes));
  set("temporary-reserved-peak", showBytes(temporary.reserved_peak_bytes));
  set("temporary-limit", showBytes(temporary.limit_bytes));
  if (temporary.history_complete) {
    setPill(status, ["历史完整", "ok"]);
    note.dataset.tone = "neutral";
    set("temporary-note", "暂存数值来自状态快照采样，不代表连续实测。");
  } else {
    setPill(status, ["历史缺失", "warn"]);
    note.dataset.tone = "warn";
    set("temporary-note", "无法追溯已有历史；已采样峰值仅反映已记录范围，不代表连续实测。");
  }
}

function showSnapshot(snapshot) {
  const percent = snapshot.total ? snapshot.captured / snapshot.total * 100 : null;
  const budgetPercent = snapshot.budget_bytes ? snapshot.bytes / snapshot.budget_bytes * 100 : null;
  setPill(byId("run-state"), runState[snapshot.state]);
  set("captured", number.format(snapshot.captured));
  set("total", `/ ${number.format(snapshot.total)}`);
  set("progress-value", percent === null ? "—" : `${decimal.format(percent)}%`);
  byId("capture-progress").value = Math.min(100, percent || 0);
  set("run-message", snapshot.message || "进度按成功采集数计算。");
  set("run-id", snapshot.run_id || "—");
  showTime(byId("started-at"), snapshot.started_at);
  showTime(byId("updated-at"), snapshot.updated_at);
  set("rate", decimal.format(snapshot.rate_per_min));
  set("failed", number.format(snapshot.failed));
  set("replayed", number.format(snapshot.replayed ?? 0));
  set("certified", number.format(snapshot.certified));
  set("disk-used", showBytes(snapshot.bytes));
  set("disk-budget", budgetPercent === null
    ? "预算 —" : `预算 ${showBytes(snapshot.budget_bytes)} · ${decimal.format(budgetPercent)}%`);
  const disk = byId("disk-progress");
  disk.value = Math.min(100, budgetPercent || 0);
  disk.dataset.tone = budgetPercent >= 90 ? "warn" : "ok";
  showTemporary(snapshot.temporary);
  showWorkers(snapshot.workers);
  showRecent(snapshot.recent);
}

async function refresh() {
  if (refreshing) return;
  refreshing = true;
  clearTimeout(refreshTimer);
  byId("refresh").disabled = true;
  set("refresh-label", "正在刷新");
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 7000);
  try {
    const response = await fetch("/status.json", { cache: "no-store", signal: controller.signal });
    const advertisedInterval = Number(response.headers.get("X-Dashboard-Refresh-Seconds"));
    if (Number.isInteger(advertisedInterval) && advertisedInterval >= 1 && advertisedInterval <= 2_147_483) {
      refreshSeconds = advertisedInterval;
      set("refresh-interval", String(refreshSeconds));
    }
    if (!response.ok) {
      connection = response.status === 404 ? "missing" : "invalid";
    } else {
      const snapshot = await response.json();
      if (snapshot.format !== "iv-monitor/1") throw new TypeError("invalid status format");
      showSnapshot(snapshot);
      lastSnapshot = snapshot;
      const serverDate = Date.parse(response.headers.get("Date"));
      const age = (Number.isFinite(serverDate) ? serverDate : Date.now()) - snapshot.updated_at * 1000;
      snapshotAgeOrigin = performance.now() - Math.max(0, age);
      connection = "online";
    }
  } catch {
    connection = "offline";
  } finally {
    clearTimeout(timeout);
    refreshing = false;
    byId("refresh").disabled = false;
    set("refresh-label", "立即刷新");
    showConnection();
    refreshTimer = setTimeout(refresh, refreshSeconds * 1000);
  }
}

const dialog = byId("preview-dialog");
byId("preview-close").addEventListener("click", () => dialog.close());
dialog.addEventListener("click", (event) => {
  if (event.target === dialog) dialog.close();
});
dialog.addEventListener("close", () => byId("preview-image").removeAttribute("src"));
byId("preview-image").addEventListener("error", () => {
  if (!dialog.open) return;
  byId("preview-image").hidden = true;
  byId("preview-error").hidden = false;
});
byId("refresh").addEventListener("click", refresh);
setInterval(showConnection, 1000);
refresh();
