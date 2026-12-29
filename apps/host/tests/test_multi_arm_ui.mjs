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
    replaceChildren(...nodes) {
      children.length = 0;
      for (const n of nodes) {
        if (n && Array.isArray(n._children)) children.push(...n._children);
        else children.push(n);
      }
    },
    set innerHTML(v) { if (v === "") children.length = 0; },
  });
  const container = fakeEl();
  globalThis.window = {
    addEventListener() {},
    setTimeout() { return 0; },
    RebotVideo: { screenPoint: (_v, _s, u, v) => ({ x: u, y: v }) },
  };
  globalThis.document = {
    createElement: () => fakeEl(),
    createDocumentFragment: () => {
      const frag = { _children: [], appendChild(c) { frag._children.push(c); } };
      return frag;
    },
  };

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

  const bTwist = seq.addTip([0.404, -0.073, 0.042], {
    arm: "b601",
    action: "twist",
    close_width_mm: 30,
    twist_deg: 540,
    twist_step_deg: 150,
    twist_lift_mm: 4,
    twist_release: false,
  });
  assert.equal(bTwist.ok, true);
  assert.equal(bTwist.marker.target.action, "twist");
  assert.equal(bTwist.marker.target.twist_deg, 540);
  assert.equal(bTwist.marker.target.twist_step_deg, 150);
  assert.equal(bTwist.marker.target.twist_lift_mm, 4);
  assert.equal(bTwist.marker.target.twist_release, false);
  seq.clear("b601");
  const b1Again = seq.addTip([0.30, -0.10, 0.05], { arm: "b601" });
  assert.equal(b1Again.ok, true);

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

test("cad-renderer.js SO-101 URDF link transforms match so101-model.js (even in raw reverse XML order)", () => {
  const geomPath = path.join(WEB_DIR, "geometry.js");
  const cadPath = path.join(WEB_DIR, "cad-renderer.js");
  globalThis.window = {};
  delete require.cache[require.resolve(geomPath)];
  require(geomPath);
  delete require.cache[require.resolve(cadPath)];
  const CadRenderer = require(cadPath);

  const urdfText = fs.readFileSync(path.resolve(__dirname, "../lib/cad/SO101_Arm.urdf"), "utf8");
  const parseVec = (s, def) => (s ? s.trim().split(/\s+/).map(Number) : def.slice());
  const joints = [];
  for (const m of urdfText.matchAll(/<joint\s+name="([^"]+)"\s+type="([^"]+)">([\s\S]*?)<\/joint>/g)) {
    const [, name, type, body] = m;
    const orig = body.match(/<origin\s+([^>]*)\/>/);
    const parent = body.match(/<parent\s+link="([^"]+)"\s*\/>/);
    const child = body.match(/<child\s+link="([^"]+)"\s*\/>/);
    const axis = body.match(/<axis\s+xyz="([^"]+)"\s*\/>/);
    const xyzM = orig && orig[1].match(/xyz="([^"]+)"/);
    const rpyM = orig && orig[1].match(/rpy="([^"]+)"/);
    joints.push({
      name,
      type,
      parent: parent ? parent[1] : "",
      child: child ? child[1] : "",
      xyz: parseVec(xyzM && xyzM[1], [0, 0, 0]),
      rpy: parseVec(rpyM && rpyM[1], [0, 0, 0]),
      axis: parseVec(axis && axis[1], [0, 0, 1]),
    });
  }
  assert.ok(joints.length >= 6);
  // Raw XML order starts at gripper_frame_joint (child of gripper_link), not shoulder_pan.
  assert.equal(joints[0].name, "gripper_frame_joint");

  const order = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"];
  const gripperCfg = { mode: "revolute", default_rad: 0.2 };
  const bp = [0.55, -0.1, 0.02, 0.0, 0.0, Math.PI];
  const q6 = [0.35, -0.45, 0.72, 0.55, -0.4, 0.6];

  const { frames } = CadRenderer.computeLinkTransforms(joints, q6, gripperCfg, bp, order);
  const expected = So101Model.forwardWorld(q6.slice(0, 5), bp).tool.t;
  assert.ok(frames.gripper_frame_link, "gripper_frame_link frame missing");
  for (let i = 0; i < 3; i += 1) {
    assert.ok(
      Math.abs(frames.gripper_frame_link.t[i] - expected[i]) < 1e-5,
      `axis ${i} mismatch: ${frames.gripper_frame_link.t[i]} vs ${expected[i]}`
    );
  }
  assert.ok(frames.moving_jaw_so101_v1_link, "moving_jaw_so101_v1_link frame missing");

  // Forward topological order must also resolve every distal wrist/gripper link.
  const fwdRes = CadRenderer.computeLinkTransforms(joints.slice().reverse(), q6, gripperCfg, bp, order);
  for (const link of [
    "base_link", "shoulder_link", "upper_arm_link", "lower_arm_link",
    "wrist_link", "gripper_link", "gripper_frame_link", "moving_jaw_so101_v1_link",
  ]) {
    assert.ok(fwdRes.frames[link] && fwdRes.matrices[link], `forward-order SO-101 missing ${link}`);
  }
  for (let i = 0; i < 3; i += 1) {
    assert.ok(Math.abs(fwdRes.frames.gripper_frame_link.t[i] - expected[i]) < 1e-5);
  }

  // B601-RS forward-ordered URDF must resolve link6, gripper_end, and both prismatic fingers.
  const b601Text = fs.readFileSync(path.resolve(__dirname, "../lib/cad/ReBot_Arm_RS.urdf"), "utf8");
  const b601Joints = [];
  for (const m of b601Text.matchAll(/<joint\s+name="([^"]+)"\s+type="([^"]+)">([\s\S]*?)<\/joint>/g)) {
    const [, name, type, body] = m;
    const orig = body.match(/<origin[\s\S]*?\/>/);
    const parent = body.match(/<parent[\s\S]*?link="([^"]+)"[\s\S]*?\/>/);
    const child = body.match(/<child[\s\S]*?link="([^"]+)"[\s\S]*?\/>/);
    const axis = body.match(/<axis[\s\S]*?xyz="([^"]+)"[\s\S]*?\/>/);
    const xyzM = orig && orig[0].match(/xyz="([^"]+)"/);
    const rpyM = orig && orig[0].match(/rpy="([^"]+)"/);
    b601Joints.push({
      name,
      type,
      parent: parent ? parent[1] : "",
      child: child ? child[1] : "",
      xyz: parseVec(xyzM && xyzM[1], [0, 0, 0]),
      rpy: parseVec(rpyM && rpyM[1], [0, 0, 0]),
      axis: parseVec(axis && axis[1], [0, 0, 1]),
    });
  }
  assert.equal(b601Joints.length, 9);
  const b601Res = CadRenderer.computeLinkTransforms(
    b601Joints, [0, 0, 0, 0, 0, 0, 2.0], { motor7_closed: 0.0, rad_per_mm: 0.0412 }
  );
  for (const link of [
    "base_link", "link1", "link2", "link3", "link4", "link5",
    "link6", "gripper_end", "gripper_left", "gripper_right",
  ]) {
    assert.ok(b601Res.frames[link] && b601Res.matrices[link], `forward-order B601 missing ${link}`);
  }

  const { frames: framesClosed } = CadRenderer.computeLinkTransforms(
    joints, [0.35, -0.45, 0.72, 0.55, -0.4, 0.0], gripperCfg, bp, order
  );
  const jawMoved = Math.hypot(
    frames.moving_jaw_so101_v1_link.R[0][0] - framesClosed.moving_jaw_so101_v1_link.R[0][0],
    frames.moving_jaw_so101_v1_link.R[1][0] - framesClosed.moving_jaw_so101_v1_link.R[1][0],
    frames.moving_jaw_so101_v1_link.R[2][0] - framesClosed.moving_jaw_so101_v1_link.R[2][0]
  );
  assert.ok(jawMoved > 0.1, "moving jaw did not rotate when gripper angle changed");

  delete globalThis.window;
});

test("live.html, phone.html, and viewer.js uphold P0-3, P1-6, P1-7, and P1-12 safety invariants", () => {
  const liveHtml = fs.readFileSync(path.join(WEB_DIR, "live.html"), "utf8");
  const phoneHtml = fs.readFileSync(path.join(WEB_DIR, "phone.html"), "utf8");
  const viewerJs = fs.readFileSync(path.join(WEB_DIR, "viewer.js"), "utf8");

  // P0-3: strict boolean execute check (never `execute !== false`)
  assert.ok(!liveHtml.includes("execute !== false"), "live.html must not use `execute !== false`");
  const strictExecMatches = liveHtml.match(/const willExecute = execute === true;/g) || [];
  assert.equal(strictExecMatches.length, 2, "runSequence and runSequenceGroup must both use `execute === true`");

  // P1-6: always-visible #stopAll above overlays, capture-phase Escape, unified stop, loud failure
  const stopAllTag = liveHtml.match(/<button[^>]*id="stopAll"[^>]*>/);
  assert.ok(stopAllTag, "live.html must include #stopAll button");
  assert.ok(!/\bhidden\b/.test(stopAllTag[0]), "#stopAll must not have hidden attribute");
  assert.ok(!liveHtml.includes("stopAllButton.hidden = !anyPlaying"), "#stopAll must never be hidden by stale state");
  assert.match(liveHtml, /#stopAll\s*\{[^}]*z-index:\s*(?:[7-9]\d|\d{3,})/, "#stopAll z-index must exceed .rp-overlay (60)");
  assert.ok(liveHtml.includes('triggerEmergencyStop("escape_hotkey")'));
  assert.ok(liveHtml.includes('triggerEmergencyStop("agent_stop")'));
  assert.ok(liveHtml.includes("LIB.runningAbort.abort()"));
  assert.ok(liveHtml.includes("E-STOP FAILED"));

  // P1-7: monotonic stopGen guard before /execute and /execute_group
  assert.ok(liveHtml.includes("let stopGen = 0;"));
  assert.ok(liveHtml.includes("myStopGen !== stopGen"));
  assert.ok(phoneHtml.includes("let stopGen = 0;"));
  assert.ok(phoneHtml.includes("myStopGen !== stopGen"));

  // P1-6 on phone.html and viewer.js (Rig modal)
  const phoneStopTag = phoneHtml.match(/<button[^>]*id="stopAll"[^>]*>/);
  assert.ok(phoneStopTag && !/\bhidden\b/.test(phoneStopTag[0]), "phone.html must have always-visible #stopAll");
  assert.ok(phoneHtml.includes('body: JSON.stringify({ arm: "all" })'));
  assert.ok(viewerJs.includes('RebotApi.postJson("/stop", { arm: "all" }'));
  assert.ok(viewerJs.includes('estopButton.dataset.action = "estop"'));
  assert.ok(viewerJs.includes('ev.key === "Escape" && (running || posting)'));
  assert.ok(!viewerJs.includes("onExecute"), "legacy TapPlanner.onExecute path should be removed");

  // Validate inline JS syntax in phone.html and viewer.js
  const phoneScripts = [...phoneHtml.matchAll(/<script>([\s\S]*?)<\/script>/g)];
  assert.ok(phoneScripts.length >= 1);
  for (const m of phoneScripts) {
    new Function(m[1]);
  }
  new Function(viewerJs);

  // P1-12: fail closed without RebotChatContext, exact plan_id/group_id execution in confirm mode,
  // and CHAT.execMode enforced on manual and library Run buttons
  assert.ok(liveHtml.includes("function evaluatePolicyFailClosed("));
  assert.ok(liveHtml.includes("executeApprovedPlan(dryRes.plan_id"));
  assert.ok(liveHtml.includes("executeApprovedGroup(dryRes.group_id"));
  assert.ok(liveHtml.includes("runManualMoveWithPolicy({ reverse: false })"));
  assert.ok(liveHtml.includes("runManualMoveWithPolicy({ reverse: true })"));
  assert.ok(liveHtml.includes('runLibraryWithPolicy("skill", sk)'));
  assert.ok(liveHtml.includes('runLibraryWithPolicy("task", tk)'));
});

