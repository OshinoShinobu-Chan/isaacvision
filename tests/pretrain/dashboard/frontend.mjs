import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import vm from "node:vm";

const app = await readFile(new URL("../../../isaacvision/pretrain/dashboard/app.js", import.meta.url), "utf8");
const window = { __IV_FRONTEND_TEST__: true };
const document = { querySelector: () => ({}) };
vm.runInNewContext(app, { window, document, Object, Number, Set });
const {
  compatibleFrameMeta,
  frameExpired,
  frameIsNewer,
  previewDelayMs,
} = window.__ivDashboardTest;

const statusMeta = {
  instance: "abcdef12",
  generation: 4,
  segment: 7,
  present: 100,
  step: 20,
  ready_ns: 1000000,
  scene: "pickup",
  goal: "coin",
  action: 16,
  received: 16,
  snapshot: null,
  status: "acting",
};
const nextFrameMeta = {
  ...statusMeta,
  present: 104,
  step: 24,
  ready_ns: 1200000,
  action: 32,
  received: 32,
};

assert.equal(
  compatibleFrameMeta(statusMeta, nextFrameMeta),
  true,
  "a newer frame from the same verified segment must not be rejected just because progress advanced",
);
assert.equal(compatibleFrameMeta(statusMeta, { ...nextFrameMeta, goal: "key" }), false);
assert.equal(frameExpired(780, 230, 1000), true, "header age and local elapsed time must be accumulated");
assert.equal(previewDelayMs(6), 1000 / 6, "frame polling cadence must follow preview_fps");
assert.equal(previewDelayMs(0), 1000, "zero/invalid fps must not create a busy loop");
const highwater = { instance: "abcdef12", generation: 4, segment: 7, present: 104 };
assert.equal(frameIsNewer({ ...nextFrameMeta, present: 103 }, highwater), false);
assert.equal(frameIsNewer(nextFrameMeta, highwater), false, "the high-water mark rejects exact duplicate frames");
assert.equal(frameIsNewer({ ...nextFrameMeta, present: 106 }, highwater), true);
