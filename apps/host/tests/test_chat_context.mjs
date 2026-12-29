#!/usr/bin/env node
/**
 * Unit tests for apps/host/web/chat-context.js (4-tier token-budget compaction
 * and failure-resetting progress digest).
 */
import assert from "node:assert/strict";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const ctx = require("../web/chat-context.js");

function makeFrameMsg(label) {
  return {
    role: "user",
    content: [
      { type: "text", text: "A fresh camera frame, taken just now." },
      { type: "image_url", image_url: { url: "data:image/jpeg;base64," + label } },
    ],
  };
}

function makeToolPair(id, name, resultObj, argsObj = {}) {
  return [
    {
      role: "assistant",
      content: "",
      tool_calls: [{ id, type: "function", function: { name, arguments: JSON.stringify(argsObj) } }],
    },
    {
      role: "tool",
      tool_call_id: id,
      content: JSON.stringify(resultObj),
    },
  ];
}

// 1. Tier 1 strips stale frames first while keeping the newest dual-camera views.
{
  const history = [
    { role: "user", content: "Pick up the red fish" },
    ...makeToolPair("c1", "capture_view", { ok: true }),
    makeFrameMsg("f1"),
    ...makeToolPair("c2", "capture_view", { ok: true }),
    makeFrameMsg("f2"),
    ...makeToolPair("c3", "capture_view", { ok: true }),
    makeFrameMsg("f3"),
    ...makeToolPair("c4", "capture_view", { ok: true }),
    makeFrameMsg("f4"),
  ];
  // 4 frames ~= 4800+ tokens; target 3000 should strip 2 oldest frames in Tier 1 alone
  const res = ctx.compactHistory(history, {
    targetTokens: 3000,
    overheadChars: 400,
    keepRecentFrames: 2,
  });
  assert.equal(res.tier, 1);
  assert.equal(res.droppedFrames, 2);
  assert.equal(res.droppedMessages, 0);
  assert.equal(ctx.countFrames(history), 2);
  assert.equal(history[0].content, "Pick up the red fish");
}

// 2. Tier 2 shrinks verbose older tool results without dropping messages.
{
  const bigPayload = { ok: true, plan_id: "p1", duration_s: 12.4, debug: "x".repeat(4000) };
  const history = [
    { role: "user", content: "Sort all objects" },
    ...makeToolPair("c1", "move_arm", bigPayload),
    ...makeToolPair("c2", "move_arm", bigPayload),
    ...makeToolPair("c3", "move_arm", { ok: true, small: 1 }),
    ...makeToolPair("c4", "move_arm", { ok: true, small: 2 }),
  ];
  const res = ctx.compactHistory(history, {
    targetTokens: 1200,
    overheadChars: 200,
    keepRecentToolTurns: 2,
  });
  assert.equal(res.tier, 2);
  assert.equal(res.shrunkTools, 2);
  assert.equal(res.droppedMessages, 0);
  const shrunk = JSON.parse(history[2].content);
  assert.equal(shrunk.compacted, true);
  assert.equal(shrunk.ok, true);
}

// 3. Tier 3 drops whole completed earlier user tasks without breaking synthetic frames.
{
  const history = [
    { role: "user", content: "First task: " + "a".repeat(3000) },
    ...makeToolPair("c1", "move_arm", { ok: true, executed: true, effect: { status: "supported" } }),
    makeFrameMsg("old_frame"),
    { role: "assistant", content: "Done with first task." },
    { role: "user", content: "Second task: move the green duck" },
    ...makeToolPair("c2", "pixel_to_arm", { ok: true }),
  ];
  const progress = ctx.createProgressState();
  const res = ctx.compactHistory(history, {
    targetTokens: 1024,
    overheadChars: 200,
    progressState: progress,
  });
  assert.equal(res.tier, 3);
  assert.equal(history[0].content, "Second task: move the green duck");
  assert.equal(progress.unresolvedFailures.length, 0);
  assert.ok(progress.completed.length >= 1, "completed task outcome should be recorded");
}

// 4a. Tier 4 pins the active user prompt AND clears folded failures when a later
//     turn still in live history already succeeded!
{
  const progress = ctx.createProgressState();
  const history = [
    { role: "user", content: "Pick up all 4 toys on the table" },
    ...makeToolPair("c1", "move_arm", { ok: false, grasp_missed: true, error: "air grasp #1 " + "e".repeat(900) }),
    ...makeToolPair("c2", "move_arm", { ok: false, grasp_missed: true, error: "air grasp #2 " + "e".repeat(900) }),
    ...makeToolPair("c3", "move_arm", { ok: true, executed: true, effect: { status: "supported" }, note: "s".repeat(900) }),
    ...makeToolPair("c4", "pixel_to_arm", { ok: true, note: "p".repeat(600) }),
    ...makeToolPair("c5", "add_marker", { ok: true, note: "m".repeat(600) }),
  ];
  const res = ctx.compactHistory(history, {
    targetTokens: 1024,
    overheadChars: 200,
    keepRecentToolTurns: 4,
    progressState: progress,
  });
  assert.equal(res.tier, 4);
  assert.equal(history[0].content, "Pick up all 4 toys on the table");
  assert.equal(progress.unresolvedFailures.length, 0);
  assert.ok(!res.contextNote.includes("unresolved failures"));
}

// 4b. Tier 4 folding BOTH failed attempts AND the subsequent winning execution
//     records the completed milestone and clears the prior failures.
{
  const progress = ctx.createProgressState();
  const history = [
    { role: "user", content: "Pick up all 4 toys on the table" },
    ...makeToolPair("c1", "move_arm", { ok: false, grasp_missed: true, error: "air grasp #1 " + "e".repeat(1200) }),
    ...makeToolPair("c2", "move_arm", { ok: true, executed: true, effect: { status: "supported" }, note: "s".repeat(1200) }),
    ...makeToolPair("c3", "pixel_to_arm", { ok: true, note: "p".repeat(1800) }),
    ...makeToolPair("c4", "add_marker", { ok: true, note: "m".repeat(1800) }),
  ];
  const res = ctx.compactHistory(history, {
    targetTokens: 1024,
    overheadChars: 200,
    keepRecentToolTurns: 4,
    progressState: progress,
  });
  assert.equal(res.tier, 4);
  assert.equal(history[0].content, "Pick up all 4 toys on the table");
  assert.equal(progress.unresolvedFailures.length, 0);
  assert.ok(!res.contextNote.includes("unresolved failures"));
  assert.ok(res.contextNote.includes("Completed earlier:"));
}

// 5. Unresolved physical failures ARE preserved across read-only/planning calls
//    (capture_view, pixel_to_arm, move_arm(false)), and cleared ONLY when a physical
//    move succeeds! Non-physical tool failures are ignored completely.
{
  // Classification checks
  assert.equal(ctx.classifyToolOutcome("pixel_to_arm", { ok: false, error: "out of reach" }).isExecution, false);
  assert.equal(ctx.classifyToolOutcome("move_arm", { ok: false, error: "IK refused" }, { execute: false }).isExecution, false);
  assert.equal(ctx.classifyToolOutcome("move_arm", { ok: false, adjusted: true }, { execute: true }).isExecution, false);
  assert.equal(ctx.classifyToolOutcome("run_library_item", { ok: false }, { kind: "skill", execute: false }).isExecution, false);
  assert.equal(ctx.classifyToolOutcome("run_library_item", { ok: false }, { kind: "skill", execute: true }).isExecution, true);
  const physFail = ctx.classifyToolOutcome("move_arm", { ok: false, error: "planner busy" }, { execute: true });
  assert.equal(physFail.isExecution, true);
  assert.equal(physFail.ok, false);

  // Folded non-physical failures do NOT populate unresolvedFailures, while a folded
  // physical failure is NOT prematurely cleared by capture_view() / add_marker() in live history.
  const progress = ctx.createProgressState();
  const history = [
    { role: "user", content: "Pick up the red fish" },
    ...makeToolPair("c0", "move_arm", { ok: false, error: "IK refused " + "r".repeat(1200) }, { execute: false }),
    ...makeToolPair("c1", "move_arm", { ok: false, grasp_missed: true, error: "air grasp " + "e".repeat(1200) }, { execute: true }),
    ...makeToolPair("c2", "capture_view", { ok: true, note: "v".repeat(1800) }, {}),
    ...makeToolPair("c3", "add_marker", { ok: true, note: "m".repeat(1800) }, { u: 500, v: 400 }),
  ];
  const res = ctx.compactHistory(history, {
    targetTokens: 1024,
    overheadChars: 200,
    keepRecentToolTurns: 4,
    progressState: progress,
  });
  assert.equal(res.tier, 4);
  // Only c1 (physical move_arm(true)) counted; c0 (dry-run plan) ignored; c2/c3 (read-only) did NOT clear c1!
  assert.equal(progress.unresolvedFailures.length, 1);
  assert.ok(res.contextNote.includes("unresolved physical move failures since last successful move (1)"));

  // Next physical move succeeds -> clears all prior unresolved physical failures!
  ctx.recordProgressStep(progress, { ok: true, milestone: "move_arm -> executed (effect: supported)" });
  assert.equal(progress.unresolvedFailures.length, 0);
  const note = ctx.formatProgressNote(progress, true);
  assert.ok(!note.includes("unresolved physical move failures"));
  assert.ok(note.includes("executed (effect: supported)"));
}

// 6. Persistence serialization strips base64 data frames, repairs dangling tool calls
//    from mid-turn page refresh, enforces byte caps, and preserves UI log metadata.
{
  const liveHistory = [
    {
      role: "user",
      content: [
        { type: "text", text: "Pick up the red fish" },
        { type: "image_url", image_url: { url: "data:image/jpeg;base64," + "A".repeat(20000) } },
      ],
    },
    ...makeToolPair("t1", "move_arm", { ok: true, executed: true }, { execute: true }),
    // Simulate mid-turn refresh where assistant emitted a tool call with no tool reply yet
    {
      role: "assistant",
      content: "",
      tool_calls: [{ id: "t2", type: "function", function: { name: "capture_view", arguments: "{}" } }],
    },
  ];
  const saved = ctx.serializeHistoryForStorage(liveHistory, { maxBytes: 50000 });
  // Original in-memory liveHistory frame must NOT be mutated
  assert.ok(liveHistory[0].content[1].image_url.url.startsWith("data:image/jpeg"));
  // Saved copy strips base64 data frame and repairs dangling tool call t2
  assert.equal(saved[0].content[1].type, "text");
  assert.equal(saved[saved.length - 1].role, "tool");
  assert.equal(saved[saved.length - 1].tool_call_id, "t2");
  assert.equal(JSON.parse(saved[saved.length - 1].content).ok, false);

  // Restore drops orphaned leading tool results and malformed entries
  const restored = ctx.restoreHistoryFromStorage([
    { role: "tool", tool_call_id: "orphan", content: "{}" },
    { role: "bogus", content: "nope" },
    ...saved,
  ]);
  assert.equal(restored[0].role, "user");
  assert.equal(restored[restored.length - 1].tool_call_id, "t2");

  // Byte-cap trimming drops oldest atomic units cleanly without stranding tool replies
  const bigHistory = [
    { role: "user", content: "Old task " + "z".repeat(6000) },
    ...makeToolPair("old1", "pixel_to_arm", { ok: true, pad: "p".repeat(6000) }),
    { role: "user", content: "Recent task" },
    { role: "assistant", content: "All done." },
  ];
  const trimmed = ctx.serializeHistoryForStorage(bigHistory, { maxBytes: 8192 });
  assert.equal(trimmed[0].role, "user");
  assert.equal(trimmed[trimmed.length - 1].content, "All done.");

  // UI log sanitization drops ephemeral thinking/invalid kinds & preserves feedback/save state
  const ui = ctx.sanitizeUiLog([
    { kind: "thinking", text: "thinking..." },
    { kind: "user", text: "Move duck", timeIso: "2026-12-10T05:00:00.000Z" },
    {
      kind: "agent",
      text: "Done.",
      timeIso: "2026-12-10T05:00:05.000Z",
      execId: "20261210T050004Z-abcdef",
      defaultSkillName: "Move duck",
      feedbackVerdict: "ok",
      skillSaved: true,
    },
    { kind: "reasoning", text: "step 1", turn: 2 },
  ]);
  assert.equal(ui.length, 3);
  assert.equal(ui[1].execId, "20261210T050004Z-abcdef");
  assert.equal(ui[1].feedbackVerdict, "ok");
  assert.equal(ui[1].skillSaved, true);
  assert.equal(ui[2].turn, 2);
}

// 7. Context usage indicator computation (empty, estimated, server-reported, thresholds).
{
  const empty = ctx.computeContextUsage([], {
    overheadChars: 3500,
    contextTokens: 32768,
    maxTokens: 4096,
  });
  assert.equal(empty.usedTokens, 0);
  assert.equal(empty.percent, 0);
  assert.equal(empty.level, "ok");
  assert.equal(empty.budgetTokens, 32768 - 4096 - 256);
  assert.equal(empty.isFallbackBudget, false);

  const hist = [
    { role: "user", content: "Move the toy" },
    makeFrameMsg("f1"),
    { role: "assistant", content: "Done." },
  ];
  const warn = ctx.computeContextUsage(hist, {
    overheadChars: 700,
    contextTokens: 10000,
    maxTokens: 2000,
    promptTokens: 5600,
    hasCompaction: true,
  });
  assert.equal(warn.budgetTokens, 7744);
  assert.equal(warn.usedTokens, 5600);
  assert.equal(warn.level, "warn");
  assert.equal(warn.frames, 1);
  assert.equal(warn.compacted, true);

  const high = ctx.computeContextUsage(hist, {
    overheadChars: 700,
    contextTokens: 10000,
    maxTokens: 2000,
    promptTokens: 7000,
  });
  assert.equal(high.level, "high");
  assert.ok(high.percent >= 85);

  // Anchored server usage tracks subsequent deltas and live streaming tokens!
  const estBase = ctx.estimateTokens(hist, 700);
  const anchored1 = ctx.computeContextUsage(hist, {
    overheadChars: 700,
    contextTokens: 131072,
    maxTokens: 4096,
    usageAnchor: { totalTokens: 6500, estimatedAtAnchor: estBase },
  });
  assert.equal(anchored1.usedTokens, 6500);
  const histPlus = hist.concat([{ role: "user", content: "x".repeat(700) }]);
  const anchored2 = ctx.computeContextUsage(histPlus, {
    overheadChars: 700,
    contextTokens: 131072,
    maxTokens: 4096,
    usageAnchor: { totalTokens: 6500, estimatedAtAnchor: estBase },
    streamingChars: 350,
  });
  assert.ok(anchored2.usedTokens > anchored1.usedTokens + 250);
  assert.ok(anchored2.percentExact > anchored1.percentExact);
}

// 8. Revert specific messages (rewind_before, rewind_after, drop_turn, and compacted offset).
{
  const history = [
    { role: "user", content: "First prompt" },
    ...makeToolPair("c0", "pixel_to_arm", { ok: true }),
    { role: "assistant", content: "First reply" },
    { role: "user", content: "Second prompt" },
    ...makeToolPair("c1", "move_arm", { ok: true, executed: true }, { execute: true }),
    { role: "assistant", content: "Second reply" },
    { role: "user", content: "Third prompt" },
    { role: "assistant", content: "Third reply" },
  ];
  const uiLog = [
    { kind: "user", text: "First prompt" },
    { kind: "tool", text: "pixel_to_arm -> ok" },
    { kind: "agent", text: "First reply" },
    { kind: "user", text: "Second prompt" },
    { kind: "tool", text: "move_arm -> executed" },
    { kind: "agent", text: "Second reply" },
    { kind: "error", text: "transient warning" },
    { kind: "user", text: "Third prompt" },
    { kind: "agent", text: "Third reply" },
  ];

  // Rewind before "Second prompt" -> keeps only First turn, restores prompt to input
  const rwBefore = ctx.revertConversation(history, uiLog, 3, "rewind_before");
  assert.equal(rwBefore.restoredPrompt, "Second prompt");
  assert.equal(rwBefore.uiLog.length, 3);
  assert.equal(rwBefore.history.length, 4);
  assert.equal(rwBefore.history[rwBefore.history.length - 1].content, "First reply");

  // Rewind after "First reply" -> keeps First turn, drops Second & Third
  const rwAfter = ctx.revertConversation(history, uiLog, 2, "rewind_after");
  assert.equal(rwAfter.uiLog.length, 3);
  assert.equal(rwAfter.history.length, 4);
  assert.equal(rwAfter.history[rwAfter.history.length - 1].content, "First reply");

  // Drop middle turn ("Second prompt") -> keeps First and Third cleanly with valid tool pairs!
  const dropped = ctx.revertConversation(history, uiLog, 3, "drop_turn");
  assert.equal(dropped.uiLog.map((e) => e.text).includes("Second prompt"), false);
  assert.equal(dropped.uiLog.map((e) => e.text).includes("Third prompt"), true);
  assert.equal(dropped.history.filter((m) => m.role === "user").length, 2);
  assert.equal(dropped.history[dropped.history.length - 1].content, "Third reply");

  // Dismiss error notice -> removes only UI error, leaves history intact
  const dismissed = ctx.revertConversation(history, uiLog, 6, "drop_turn");
  assert.equal(dismissed.uiLog.length, uiLog.length - 1);
  assert.equal(dismissed.history.length, history.length);

  // Compacted history (First turn already dropped from history, still in uiLog)
  const compactedHistory = history.slice(4); // starts at Second prompt
  const dropCompacted = ctx.revertConversation(compactedHistory, uiLog, 0, "drop_turn");
  assert.equal(dropCompacted.history.length, compactedHistory.length);
  assert.equal(dropCompacted.uiLog[0].text, "Second prompt");

  const rewindPastCompact = ctx.revertConversation(compactedHistory, uiLog, 3, "rewind_before");
  assert.equal(rewindPastCompact.history.length, 0);
  assert.equal(rewindPastCompact.resetCompaction, true);
  assert.equal(rewindPastCompact.restoredPrompt, "Second prompt");
}

// 9. Harness execution policy gate (auto / confirm / dry).
{
  assert.equal(ctx.evaluateExecutionPolicy("pixel_to_arm", {}, "confirm").action, "allow");
  assert.equal(ctx.evaluateExecutionPolicy("move_arm", { execute: false }, "dry").action, "allow");
  assert.equal(ctx.evaluateExecutionPolicy("move_arm", { execute: true }, "auto").action, "allow");
  assert.equal(ctx.evaluateExecutionPolicy("move_arm", { execute: true }, "confirm").action, "confirm");
  assert.equal(ctx.evaluateExecutionPolicy("move_arm", { execute: true }, "dry").action, "dry_block");
  assert.equal(ctx.evaluateExecutionPolicy("run_library_item", { kind: "task", execute: true }, "confirm").action, "confirm");
  assert.equal(ctx.evaluateExecutionPolicy("run_library_item", { kind: "skill", execute: true }, "dry").action, "dry_block");
  assert.equal(ctx.evaluateExecutionPolicy("move_arm", { execute: true }, undefined).action, "confirm");
  assert.equal(ctx.evaluateExecutionPolicy("move_arm", { execute: true }, "bogus").action, "confirm");
}

// 10. Retry last turn, toolDetail sanitization, multi-session index & export, slash/@ commands.
{
  const hist = [
    { role: "user", content: "First task" },
    { role: "assistant", content: "Done." },
    { role: "user", content: "Pick up the mug" },
    ...makeToolPair("c1", "pixel_to_arm", { ok: true }),
    { role: "assistant", content: "partial..." },
  ];
  const ui = [
    { kind: "user", text: "First task" },
    { kind: "agent", text: "Done." },
    { kind: "user", text: "Pick up the mug" },
    { kind: "tool", text: "pixel_to_arm -> ok", toolDetail: { name: "pixel_to_arm", args: { u: 10 }, result: { ok: true }, ms: 42 } },
    { kind: "error", text: "stream dropped", retryable: true },
  ];
  const retry = ctx.prepareRetryLastTurn(hist, ui);
  assert.equal(retry.ok, true);
  assert.equal(retry.promptText, "Pick up the mug");
  assert.equal(retry.history.length, 3);
  assert.equal(retry.uiLog.length, 3);
  assert.equal(retry.uiLog[2].text, "Pick up the mug");

  const sanitizedUi = ctx.sanitizeUiLog(ui);
  assert.equal(sanitizedUi[3].toolDetail.ms, 42);
  assert.equal(sanitizedUi[4].retryable, true);

  let idx = [];
  for (let i = 1; i <= 5; i += 1) {
    const r = ctx.upsertSessionIndex(idx, { sessionId: "s" + i, title: "Session " + i, turns: i }, 3);
    idx = r.index;
    if (i === 5) assert.deepEqual(r.evicted, ["s2"]);
  }
  assert.equal(idx.length, 3);
  assert.equal(idx[0].sessionId, "s5");

  const exp = ctx.buildSessionExport({ sessionId: "s5", history: hist, uiLog: ui });
  assert.equal(exp.format, "rebot-agent-session");
  assert.equal(exp.title, "First task");
  assert.equal(exp.history.length, hist.length);

  assert.equal(ctx.parseChatCommand("/compact").type, "compact");
  assert.equal(ctx.parseChatCommand("/dry").mode, "dry");
  assert.equal(ctx.parseChatCommand("/think off").enabled, false);
  assert.equal(ctx.parseChatCommand("/run Pick Red").query, "Pick Red");
  assert.equal(ctx.parseChatCommand("hello robot"), null);

  const skills = [{ skill_id: "pick-red-1", name: "Pick Red", marker_count: 2 }];
  const tasks = [{ task_id: "clear-1", name: "Clear Table", mode: "sequential" }];
  assert.ok(ctx.suggestChatCompletions("/co", skills, tasks).some((s) => s.label === "/compact"));
  assert.ok(ctx.suggestChatCompletions("/run pi", skills, tasks).some((s) => s.label === "/run Pick Red"));
  assert.ok(ctx.suggestChatCompletions("please @cl", skills, tasks).some((s) => s.label === "@Clear Table"));
}

console.log("chat-context tests OK (11/11)");
