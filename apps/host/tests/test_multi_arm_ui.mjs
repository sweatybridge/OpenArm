import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WEB_DIR = path.resolve(__dirname, "../web");

const So101Model = require(path.join(WEB_DIR, "so101-model.js"));
const ChatContext = require(path.join(WEB_DIR, "chat-context.js"));

test("so101-model.js transforms, FK, IK, and reach band", () => {
  const bp = [0.55, 0.0, 0.0, 0.0, 0.0, Math.PI];
  const worldPt = [0.35, 0.05, 0.04];
  const localPt = So101Model.transformWorldToArm(worldPt, bp);
  const backPt = So101Model.transformArmToWorld(localPt, bp);
  for (let i = 0; i < 3; i += 1) {
    assert.ok(Math.abs(backPt[i] - worldPt[i]) < 1e-12, "world<->arm roundtrip failed");
  }
  assert.ok(Math.abs(localPt[0] - 0.20) < 1e-9);
  assert.ok(Math.abs(localPt[1] + 0.05) < 1e-9);

  const ik = So101Model.solveIk([0.20, 0.0, 0.04]);
  assert.equal(ik.ok, true);
  assert.ok(ik.err < 0.008);

  const reachable = So101Model.checkWorldPoint([0.35, 0.0, 0.04], bp);
  assert.equal(reachable.inside_band, true);

  const unreachable = So101Model.checkWorldPoint([-0.20, 0.0, 0.04], bp);
  assert.equal(unreachable.inside_band, false);

  const band = So101Model.computeReachBand(0.04, bp);
  assert.ok(band && band.outer > band.inner && band.outer <= 0.39);
});

test("chat-context.js governs move_group under dry, confirm, and auto policies", () => {
  assert.equal(ChatContext.evaluateExecutionPolicy("move_group", { execute: false }, "dry").action, "allow");
  assert.equal(ChatContext.evaluateExecutionPolicy("move_group", { execute: true }, "dry").action, "dry_block");
  assert.equal(ChatContext.evaluateExecutionPolicy("move_group", { execute: true }, "confirm").action, "confirm");
  assert.equal(ChatContext.evaluateExecutionPolicy("move_group", { execute: true }, "auto").action, "allow");

  const dryOutcome = ChatContext.classifyToolOutcome("move_group", { ok: true, executed: false }, { execute: false });
  assert.equal(dryOutcome.isExecution, false);

  const physOutcome = ChatContext.classifyToolOutcome("move_group", { ok: false, error: "abort" }, { execute: true });
  assert.equal(physOutcome.isExecution, true);
  assert.equal(physOutcome.ok, false);
});

test("markers.js supports per-arm tagging, arm-scoped vias, and per-arm clearing", () => {
  // Minimal DOM mock for MarkerSequence
  const children = [];
  const fakeEl = () => ({
    className: "",
    style: {},
    textContent: "",
    title: "",
    hidden: false,
    classList: { toggle() {} },
    appendChild(child) { children.push(child); },
    set innerHTML(v) { if (v === "") children.length = 0; },
  });
  const container = fakeEl();
  globalThis.window = {
    addEventListener() {},
    setTimeout() { return 0; },
    RebotVideo: { screenPoint: (_v, _s, u, v) => ({ x: u, y: v }) },
  };
  globalThis.document = { createElement: () => fakeEl() };

  delete require.cache[require.resolve(path.join(WEB_DIR, "markers.js"))];
  const MarkerSequence = require(path.join(WEB_DIR, "markers.js"));

  const seq = MarkerSequence.create({
    video: { addEventListener() {} },
    stage: {},
    pins: container,
    isMultiArm: () => true,
    project: (tip) => [tip[0] * 1000, tip[1] * 1000],
  });

  const b1 = seq.addTip([0.30, -0.10, 0.05], { arm: "b601" });
  assert.equal(b1.ok, true);
  assert.equal(b1.label, "B1");

  const s1 = seq.addTip([0.35, 0.10, 0.03], { arm: "so101" });
  assert.equal(s1.ok, true);
  assert.equal(s1.label, "S1");

  const bVia = seq.addViaTip([0.30, -0.05, 0.16], null, "b601");
  assert.equal(bVia.ok, true);
  assert.equal(bVia.arm, "b601");
  assert.equal(bVia.label, "B1");

  assert.deepEqual(seq.armCounts(), { b601: 1, so101: 1 });
  assert.equal(seq.targetsForArm("b601").length, 1);
  assert.equal(seq.targetsForArm("b601")[0].via.length, 1);
  assert.equal(seq.targetsForArm("so101").length, 1);
  assert.equal(seq.targetsForArm("so101")[0].via, undefined);

  // Pins render with arm prefixes and distinct arm class
  const labels = children.map((c) => c.textContent);
  assert.deepEqual(labels, ["B1", "B1a", "S1"]);
  assert.ok(children[2].className.includes("arm-so101"));

  // Per-arm clear leaves B601 intact
  seq.clear("so101");
  assert.deepEqual(seq.armCounts(), { b601: 1 });
  seq.clear();
  assert.equal(seq.count, 0);

  delete globalThis.window;
  delete globalThis.document;
});

test("live.html contains multi-arm UI controls, valid inline JS, and move_group tool", () => {
  const html = fs.readFileSync(path.join(WEB_DIR, "live.html"), "utf8");
  assert.ok(html.includes('<script src="/so101-model.js"></script>'));
  assert.ok(html.includes('id="armSeg"'));
  assert.ok(html.includes('id="syncMode"'));
  assert.ok(html.includes('id="clearanceBadge"'));
  assert.ok(html.includes('id="stopAll"'));
  assert.ok(html.includes('name: "move_group"'));
  assert.ok(html.includes('case "move_group":'));

  const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)];
  assert.ok(scripts.length >= 1);
  for (const m of scripts) {
    new Function(m[1]);
  }
});
