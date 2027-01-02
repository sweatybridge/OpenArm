/* Budget-driven, 4-tier chat context compaction for live.html.
 *
 * Replaces arbitrary fixed message-count trimming with resource-aware
 * compaction that preserves task continuity across arbitrarily long
 * conversations and multi-object runs:
 *
 *   Tier 1: Strip stale camera frames (newest 1-2 views kept).
 *   Tier 2: Collapse verbose old tool-result JSON blobs into 1-line summaries.
 *   Tier 3: Drop completed earlier user tasks along real-user boundaries.
 *   Tier 4: Intra-task folding — pin the active user prompt, fold oldest middle
 *           tool turns into a deterministic progress digest.
 *
 * Resolved failures are NEVER carried forward as an active failure streak:
 * once a subsequent attempt succeeds, prior failures are cleared so past
 * retries never contribute to circuit breaking or confuse the model.
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.RebotChatContext = api;
  }
})(typeof window !== "undefined" ? window : globalThis, function () {
  "use strict";

  const SYNTHETIC_FRAME_TEXT = "A fresh camera frame, taken just now.";
  const DEFAULT_TOOL_SHRINK_CHARS = 220;
  const MAX_COMPLETED_ITEMS = 8;
  const MAX_UNRESOLVED_ITEMS = 5;

  function isRealUserTurn(message) {
    if (!message || message.role !== "user") return false;
    if (Array.isArray(message.content)) {
      const firstText = message.content.find((p) => p && p.type === "text");
      if (firstText && firstText.text === SYNTHETIC_FRAME_TEXT) return false;
    }
    return true;
  }

  function countFrames(messages) {
    let frames = 0;
    for (const message of messages || []) {
      if (!message || !Array.isArray(message.content)) continue;
      for (const part of message.content) {
        if (part && part.type === "image_url") frames += 1;
      }
    }
    return frames;
  }

  function pruneFrames(history, maxFrames) {
    const max = Math.max(0, Number.isFinite(maxFrames) ? maxFrames : 6);
    const frames = [];
    (history || []).forEach((message, index) => {
      if (!message || !Array.isArray(message.content)) return;
      message.content.forEach((part, at) => {
        if (part && part.type === "image_url") frames.push({ index: index, at: at });
      });
    });
    let removed = 0;
    while (frames.length > max) {
      const old = frames.shift();
      history[old.index].content[old.at] = { type: "text", text: "(older frame dropped)" };
      removed += 1;
    }
    return removed;
  }

  function estimateTokens(messages, overheadChars) {
    let chars = Math.max(0, Number(overheadChars) || 0);
    let images = 0;
    for (const message of messages || []) {
      if (!message) continue;
      if (typeof message.content === "string") {
        chars += message.content.length;
      } else if (Array.isArray(message.content)) {
        for (const part of message.content) {
          if (!part) continue;
          if (part.type === "text") chars += String(part.text || "").length;
          else if (part.type === "image_url") images += 1;
        }
      }
      if (Array.isArray(message.tool_calls)) {
        chars += JSON.stringify(message.tool_calls).length;
      }
    }
    return Math.ceil(chars / 3.5) + images * 1200;
  }

  function safeParseJson(text) {
    if (typeof text !== "string") return null;
    try {
      const parsed = JSON.parse(text);
      return parsed && typeof parsed === "object" ? parsed : null;
    } catch (_error) {
      return null;
    }
  }

  function classifyToolOutcome(toolName, parsed, rawArgs) {
    const name = String(toolName || "");
    const parsedArgs = typeof rawArgs === "string"
      ? safeParseJson(rawArgs)
      : (rawArgs && typeof rawArgs === "object" ? rawArgs : null);
    const isPhysTool = name === "move_arm" || name === "move_group" || name === "run_library_item";
    if (!parsed || typeof parsed !== "object") {
      const requestedExec = isPhysTool && Boolean(parsedArgs && parsedArgs.execute === true);
      return { ok: true, isExecution: requestedExec, label: name || "tool", effectStatus: "" };
    }
    const effectStatus = parsed.effect && typeof parsed.effect === "object"
      ? String(parsed.effect.status || "") : "";
    // A physical turn is strictly a move_arm/move_group/run_library_item(execute=true)
    // execution (not planning, not read-only localization/capture, and not a pre-motion `adjusted: true`).
    const isExecution = isPhysTool && parsed.adjusted !== true && (
      Boolean(parsedArgs && parsedArgs.execute === true)
      || Boolean(parsed.executed || parsed.grasp_missed || parsed.stopped || effectStatus)
    );
    const failed = parsed.ok === false
      || parsed.grasp_missed === true
      || (isExecution && effectStatus === "contradicted");
    return {
      ok: !failed,
      isExecution: isExecution,
      label: name || "tool",
      effectStatus: effectStatus,
    };
  }

  function defaultSummariseResult(result) {
    if (!result || typeof result !== "object") return "ok";
    if (result.ok === false) return "error: " + String(result.error || "failed").slice(0, 100);
    if (result.grasp_missed) return "grasp missed";
    if (result.executed) {
      const eff = result.effect && result.effect.status ? " (effect: " + result.effect.status + ")" : "";
      const pr = result.probe_result && result.probe_result.verdict
        ? " (probe" + (result.probe_result.probe_kind ? ":" + result.probe_result.probe_kind : "") + "=" + result.probe_result.verdict + ")" : "";
      return "executed" + eff + pr;
    }
    if (result.plan_id || result.duration_s) {
      return "planned" + (result.duration_s ? " " + Number(result.duration_s).toFixed(1) + "s" : "");
    }
    return "ok";
  }

  function createProgressState() {
    return {
      completed: [],
      unresolvedFailures: [],
    };
  }

  /**
   * Record one step into progressState.
   *
   * Critical invariant: whenever an attempt succeeds (ok === true), past
   * failures in `unresolvedFailures` are cleared so resolved retries never
   * carry forward into circuit breaking or look like an ongoing failure streak.
   */
  function recordProgressStep(progressState, entry) {
    if (!progressState || !entry) return;
    if (entry.ok) {
      progressState.unresolvedFailures = [];
      if (entry.milestone) {
        progressState.completed.push(String(entry.milestone).slice(0, 140));
        if (progressState.completed.length > MAX_COMPLETED_ITEMS) {
          progressState.completed.splice(0, progressState.completed.length - MAX_COMPLETED_ITEMS);
        }
      }
    } else if (entry.failure) {
      progressState.unresolvedFailures.push(String(entry.failure).slice(0, 140));
      if (progressState.unresolvedFailures.length > MAX_UNRESOLVED_ITEMS) {
        progressState.unresolvedFailures.splice(
          0,
          progressState.unresolvedFailures.length - MAX_UNRESOLVED_ITEMS
        );
      }
    }
  }

  function formatProgressNote(progressState, hadCompaction) {
    const parts = [];
    if (hadCompaction) {
      parts.push(
        "Earlier turns were compacted to fit the model context; continue from the latest messages and current frame."
      );
    }
    if (progressState && progressState.completed && progressState.completed.length) {
      parts.push("Completed earlier: " + progressState.completed.join("; ") + ".");
    }
    if (progressState && progressState.unresolvedFailures && progressState.unresolvedFailures.length) {
      parts.push(
        "Recent unresolved physical move failures since last successful move ("
        + progressState.unresolvedFailures.length + "): "
        + progressState.unresolvedFailures.join("; ") + "."
      );
    }
    return parts.join("\n");
  }

  // Group history[startIdx..] into atomic turn units so folding never splits
  // an assistant tool_calls message from its tool results or capture_view frame.
  function groupAtomicUnits(history, startIdx) {
    const units = [];
    let i = startIdx;
    while (i < history.length) {
      const msg = history[i];
      const start = i;
      i += 1;
      if (msg && msg.role === "assistant" && Array.isArray(msg.tool_calls) && msg.tool_calls.length) {
        while (i < history.length && history[i] && history[i].role === "tool") {
          i += 1;
        }
        while (i < history.length && history[i] && history[i].role === "user" && !isRealUserTurn(history[i])) {
          i += 1;
        }
      }
      units.push({ start: start, end: i });
    }
    return units;
  }

  function summariseUnitIntoProgress(history, start, end, progressState, summariseResult) {
    const callById = new Map();
    const summariser = typeof summariseResult === "function" ? summariseResult : defaultSummariseResult;
    let sawTool = false;
    for (let i = start; i < end; i += 1) {
      const msg = history[i];
      if (!msg) continue;
      if (msg.role === "assistant" && Array.isArray(msg.tool_calls)) {
        for (const call of msg.tool_calls) {
          if (call && call.id && call.function && call.function.name) {
            callById.set(call.id, {
              name: String(call.function.name),
              arguments: call.function.arguments,
            });
          }
        }
      } else if (msg.role === "tool") {
        sawTool = true;
        const callInfo = callById.get(msg.tool_call_id) || { name: "tool", arguments: null };
        const toolName = callInfo.name;
        const parsed = safeParseJson(msg.content);
        const outcome = classifyToolOutcome(toolName, parsed, callInfo.arguments);
        // Failure/success streak tracking applies strictly to physical turns
        // (move_arm(execute=true)); read-only & planning calls neither trigger
        // nor prematurely clear an active physical failure streak.
        if (!outcome.isExecution) continue;
        const text = parsed ? summariser(parsed) : String(msg.content || "").slice(0, 80);
        if (outcome.ok) {
          recordProgressStep(progressState, {
            ok: true,
            milestone: toolName + " -> " + text,
          });
        } else {
          recordProgressStep(progressState, {
            ok: false,
            failure: toolName + " -> " + text,
          });
        }
      }
    }
    if (!sawTool) {
      // Completed prior user task with no tools (or final assistant summary)
      for (let i = end - 1; i >= start; i -= 1) {
        const msg = history[i];
        if (msg && msg.role === "assistant" && typeof msg.content === "string" && msg.content.trim()) {
          recordProgressStep(progressState, {
            ok: true,
            milestone: "reply: " + msg.content.trim().slice(0, 90),
          });
          break;
        }
      }
    }
  }

  function shrinkOldToolResults(history, keepRecentUnits, summariseResult) {
    const units = groupAtomicUnits(history, 0);
    const cutoffUnit = Math.max(0, units.length - Math.max(1, keepRecentUnits));
    const cutoffIndex = cutoffUnit < units.length ? units[cutoffUnit].start : history.length;
    const summariser = typeof summariseResult === "function" ? summariseResult : defaultSummariseResult;
    let shrunk = 0;
    for (let i = 0; i < cutoffIndex; i += 1) {
      const msg = history[i];
      if (!msg || msg.role !== "tool" || typeof msg.content !== "string") continue;
      if (msg.content.length <= DEFAULT_TOOL_SHRINK_CHARS) continue;
      const parsed = safeParseJson(msg.content);
      if (!parsed || parsed.compacted) continue;
      const compact = {
        ok: parsed.ok !== false,
        compacted: true,
        summary: String(summariser(parsed) || "").slice(0, 140),
      };
      if (parsed.executed !== undefined) compact.executed = Boolean(parsed.executed);
      if (parsed.grasp_missed) compact.grasp_missed = true;
      if (parsed.effect && parsed.effect.status) compact.effect = { status: parsed.effect.status };
      if (parsed.grasp_summary && typeof parsed.grasp_summary === "object") {
        compact.grasp_summary = {
          latched_reason: parsed.grasp_summary.latched_reason || null,
          stiffness_nm_per_rad: parsed.grasp_summary.stiffness_nm_per_rad ?? null,
          suggested_profile: parsed.grasp_summary.suggested_profile || null,
        };
      }
      if (parsed.probe_result && typeof parsed.probe_result === "object") {
        compact.probe_result = {
          probe_kind: parsed.probe_result.probe_kind || null,
          verdict: parsed.probe_result.verdict || null,
        };
        if (parsed.probe_result.detached !== undefined) compact.probe_result.detached = Boolean(parsed.probe_result.detached);
        if (parsed.probe_result.closure_hint) compact.probe_result.closure_hint = parsed.probe_result.closure_hint;
        if (parsed.probe_result.contact_detected !== undefined) compact.probe_result.contact_detected = Boolean(parsed.probe_result.contact_detected);
        if (parsed.probe_result.estimated_payload_class) compact.probe_result.estimated_payload_class = parsed.probe_result.estimated_payload_class;
        if (parsed.probe_result.twist_tq6_peak_nm !== undefined) compact.probe_result.twist_tq6_peak_nm = parsed.probe_result.twist_tq6_peak_nm;
      }
      const encoded = JSON.stringify(compact);
      if (encoded.length < msg.content.length) {
        msg.content = encoded;
        shrunk += 1;
      }
    }
    return shrunk;
  }

  function historyHasSuccessfulPhysicalMove(history) {
    const callById = new Map();
    for (const msg of history || []) {
      if (!msg) continue;
      if (msg.role === "assistant") {
        if (Array.isArray(msg.tool_calls) && msg.tool_calls.length) {
          for (const call of msg.tool_calls) {
            if (call && call.id && call.function && call.function.name) {
              callById.set(call.id, {
                name: String(call.function.name),
                arguments: call.function.arguments,
              });
            }
          }
        } else if (typeof msg.content === "string" && msg.content.trim()) {
          // A completed assistant reply (no further tool calls) ends the prior attempt.
          return true;
        }
      } else if (msg.role === "tool") {
        const callInfo = callById.get(msg.tool_call_id) || { name: "tool", arguments: null };
        const parsed = safeParseJson(msg.content);
        const outcome = classifyToolOutcome(callInfo.name, parsed, callInfo.arguments);
        if (outcome.isExecution && outcome.ok) {
          return true;
        }
      }
    }
    return false;
  }

  function compactHistory(history, options) {
    const opts = options || {};
    const targetTokens = Math.max(1024, Number(opts.targetTokens) || 12000);
    const overheadChars = Math.max(0, Number(opts.overheadChars) || 0);
    const maxMessages = Math.max(16, Number(opts.maxMessages) || 200);
    const keepRecentFrames = Number.isFinite(opts.keepRecentFrames) ? opts.keepRecentFrames : 2;
    const keepRecentToolTurns = Number.isFinite(opts.keepRecentToolTurns) ? opts.keepRecentToolTurns : 4;
    const progressState = opts.progressState || createProgressState();
    const summariseResult = opts.summariseResult;

    const framesBefore = countFrames(history);
    let droppedMessages = 0;
    let shrunkTools = 0;
    let foldedUnits = 0;
    let highestTier = 0;

    function messageCost(message) {
      let c = 0;
      let img = 0;
      if (!message) return { chars: 0, images: 0 };
      if (typeof message.content === "string") {
        c += message.content.length;
      } else if (Array.isArray(message.content)) {
        for (const part of message.content) {
          if (!part) continue;
          if (part.type === "text") c += String(part.text || "").length;
          else if (part.type === "image_url") img += 1;
        }
      }
      if (Array.isArray(message.tool_calls)) {
        c += JSON.stringify(message.tool_calls).length;
      }
      return { chars: c, images: img };
    }

    function tallyAll() {
      let c = overheadChars;
      let img = 0;
      for (const message of history) {
        const cost = messageCost(message);
        c += cost.chars;
        img += cost.images;
      }
      return { chars: c, images: img };
    }

    function overBudget() {
      return estimateTokens(history, overheadChars) > targetTokens || history.length > maxMessages;
    }

    // Tier 1: Strip stale camera frames (newest 2 first, then newest 1 if still over).
    if (overBudget() && countFrames(history) > keepRecentFrames) {
      if (pruneFrames(history, keepRecentFrames) > 0) highestTier = 1;
    }
    if (overBudget() && countFrames(history) > 1) {
      if (pruneFrames(history, 1) > 0) highestTier = 1;
    }

    // Tier 2: Collapse verbose old tool payloads to concise 1-line summaries.
    if (overBudget()) {
      const s = shrinkOldToolResults(history, keepRecentToolTurns, summariseResult);
      if (s > 0) {
        shrunkTools += s;
        highestTier = 2;
      }
    }

    // Tier 3 & 4: Track running chars/images incrementally to avoid O(N^2) rescans.
    const budget = tallyAll();
    function overTrackedBudget() {
      return (Math.ceil(budget.chars / 3.5) + budget.images * 1200) > targetTokens
        || history.length > maxMessages;
    }
    function subtractSlice(start, count) {
      for (let i = start; i < start + count; i += 1) {
        const cost = messageCost(history[i]);
        budget.chars -= cost.chars;
        budget.images -= cost.images;
      }
    }

    // Tier 3: Drop whole completed earlier user tasks along isRealUserTurn boundaries.
    while (overTrackedBudget()) {
      const nextUser = history.findIndex((msg, idx) => idx > 0 && isRealUserTurn(msg));
      if (nextUser <= 0) break;
      summariseUnitIntoProgress(history, 0, nextUser, progressState, summariseResult);
      subtractSlice(0, nextUser);
      history.splice(0, nextUser);
      droppedMessages += nextUser;
      highestTier = 3;
    }

    // Tier 4: Intra-task sliding fold — pin history[0] (the active real user prompt)
    // and fold the oldest middle atomic tool units into the progress digest.
    if (overTrackedBudget() && history.length > 2) {
      const pinStart = isRealUserTurn(history[0]) ? 1 : 0;
      const units = groupAtomicUnits(history, pinStart);
      let unitIdx = 0;
      let removedSoFar = 0;
      while (overTrackedBudget() && (units.length - unitIdx) > 1) {
        const oldest = units[unitIdx];
        const start = oldest.start - removedSoFar;
        const count = oldest.end - oldest.start;
        summariseUnitIntoProgress(history, start, start + count, progressState, summariseResult);
        subtractSlice(start, count);
        history.splice(start, count);
        removedSoFar += count;
        droppedMessages += count;
        foldedUnits += 1;
        highestTier = 4;
        unitIdx += 1;
      }
    }

    // If any turn still remaining in live `history` (which comes strictly AFTER
    // any folded/dropped prefix) is a successful physical move (or completed task
    // reply), every folded physical failure before it is already resolved and
    // must not remain in `unresolvedFailures`. Read-only/planning calls in live
    // history do NOT clear unresolved physical failures.
    if (progressState.unresolvedFailures.length > 0 && historyHasSuccessfulPhysicalMove(history)) {
      progressState.unresolvedFailures = [];
    }

    const droppedFrames = framesBefore - countFrames(history);
    const changed = droppedMessages > 0 || droppedFrames > 0 || shrunkTools > 0;
    const contextNote = (droppedMessages > 0 || foldedUnits > 0)
      ? formatProgressNote(progressState, true)
      : formatProgressNote(progressState, false);

    return {
      changed: changed,
      droppedMessages: droppedMessages,
      droppedFrames: droppedFrames,
      shrunkTools: shrunkTools,
      foldedUnits: foldedUnits,
      tier: highestTier,
      contextNote: contextNote,
      progressState: progressState,
    };
  }

  const VALID_ROLES = new Set(["user", "assistant", "tool"]);
  const VALID_UI_KINDS = new Set(["user", "agent", "tool", "meta", "error", "reasoning"]);

  function cloneMessageWithoutDataFrames(message) {
    if (!message || typeof message !== "object" || !VALID_ROLES.has(message.role)) return null;
    const out = { role: message.role };
    if (typeof message.content === "string") {
      out.content = message.content;
    } else if (Array.isArray(message.content)) {
      const parts = [];
      for (const part of message.content) {
        if (!part || typeof part !== "object") continue;
        if (part.type === "text") {
          parts.push({ type: "text", text: String(part.text || "") });
        } else if (part.type === "image_url") {
          const url = part.image_url && typeof part.image_url.url === "string" ? part.image_url.url : "";
          if (!url || url.startsWith("data:")) {
            parts.push({ type: "text", text: "(camera frame omitted across refresh)" });
          } else {
            parts.push({ type: "image_url", image_url: { url: url } });
          }
        }
      }
      out.content = parts;
    } else {
      out.content = "";
    }
    if (message.role === "assistant" && Array.isArray(message.tool_calls) && message.tool_calls.length) {
      out.tool_calls = message.tool_calls
        .filter((c) => c && c.id && c.function && c.function.name)
        .map((c) => ({
          id: String(c.id),
          type: c.type || "function",
          function: {
            name: String(c.function.name),
            arguments: typeof c.function.arguments === "string"
              ? c.function.arguments
              : JSON.stringify(c.function.arguments || {}),
          },
        }));
      if (!out.tool_calls.length) delete out.tool_calls;
    }
    if (message.role === "tool") {
      if (!message.tool_call_id) return null;
      out.tool_call_id = String(message.tool_call_id);
      if (typeof out.content !== "string") out.content = JSON.stringify(out.content || "");
    }
    return out;
  }

  function repairDanglingToolCalls(messages, reason) {
    const errMsg = reason || "interrupted by page refresh";
    const out = [];
    let i = 0;
    while (i < messages.length) {
      const msg = messages[i];
      if (!msg) { i += 1; continue; }
      if (msg.role === "tool") {
        // Any role==="tool" reached here did not immediately follow its matching
        // assistant tool_calls message (those are consumed below), so it is orphaned.
        i += 1;
        continue;
      }
      out.push(msg);
      if (msg.role === "assistant" && Array.isArray(msg.tool_calls) && msg.tool_calls.length) {
        const expected = msg.tool_calls.map((c) => c.id);
        const answered = new Set();
        let j = i + 1;
        while (j < messages.length && messages[j] && messages[j].role === "tool") {
          const tid = messages[j].tool_call_id;
          if (expected.includes(tid) && !answered.has(tid)) {
            out.push(messages[j]);
            answered.add(tid);
          }
          j += 1;
        }
        for (const id of expected) {
          if (!answered.has(id)) {
            out.push({
              role: "tool",
              tool_call_id: id,
              content: JSON.stringify({ ok: false, error: errMsg }),
            });
          }
        }
        i = j;
        continue;
      }
      i += 1;
    }
    return out;
  }

  function serializeHistoryForStorage(history, options) {
    const opts = options || {};
    const maxBytes = Math.max(8192, Number(opts.maxBytes) || 350000);
    const maxMessages = Math.max(16, Number(opts.maxMessages) || 200);
    const cleaned = [];
    for (const msg of history || []) {
      const cloned = cloneMessageWithoutDataFrames(msg);
      if (cloned) cleaned.push(cloned);
    }
    const repaired = repairDanglingToolCalls(cleaned);

    // Never leave an orphaned tool/assistant message at index 0 before the first user turn.
    while (repaired.length && !isRealUserTurn(repaired[0])) {
      repaired.shift();
    }
    if (repaired.length <= maxMessages) {
      let approxBytes = 2;
      for (let i = 0; i < repaired.length; i += 1) {
        const m = repaired[i];
        approxBytes += 48 + (typeof m.content === "string" ? m.content.length : 256);
        if (m.tool_calls && m.tool_calls.length) approxBytes += m.tool_calls.length * 256;
        if (approxBytes * 2 > maxBytes) break;
      }
      if (approxBytes * 2 <= maxBytes) return repaired;
    }

    // Track per-message JSON byte sizes incrementally to avoid O(N^2) re-stringify.
    const msgSizes = repaired.map((m) => JSON.stringify(m).length);
    let totalBytes = 2; // "[]"
    for (let i = 0; i < msgSizes.length; i += 1) {
      totalBytes += msgSizes[i] + (i > 0 ? 1 : 0);
    }
    function dropRange(start, count) {
      for (let i = start; i < start + count; i += 1) {
        totalBytes -= msgSizes[i] + 1;
      }
      repaired.splice(start, count);
      msgSizes.splice(start, count);
    }

    // Trim oldest atomic units if over message cap or storage byte cap.
    while (repaired.length > maxMessages || totalBytes > maxBytes) {
      const nextUser = repaired.findIndex((msg, idx) => idx > 0 && isRealUserTurn(msg));
      if (nextUser > 0) {
        dropRange(0, nextUser);
        continue;
      }
      const units = groupAtomicUnits(repaired, isRealUserTurn(repaired[0]) ? 1 : 0);
      if (units.length <= 1) break;
      const drop = Math.max(1, units[0].end - units[0].start);
      dropRange(units[0].start, drop);
    }
    // Never leave an orphaned tool/assistant message at index 0 before the first user turn.
    while (repaired.length && !isRealUserTurn(repaired[0])) {
      repaired.shift();
    }
    return repaired;
  }

  function restoreHistoryFromStorage(rawHistory) {
    if (!Array.isArray(rawHistory)) return [];
    const cleaned = [];
    for (const msg of rawHistory) {
      const cloned = cloneMessageWithoutDataFrames(msg);
      if (cloned) cleaned.push(cloned);
    }
    const repaired = repairDanglingToolCalls(cleaned);
    while (repaired.length && !isRealUserTurn(repaired[0])) {
      repaired.shift();
    }
    return repaired;
  }

  const VALID_EXEC_MODES = new Set(["auto", "confirm", "dry"]);

  function sanitizeToolDetail(raw) {
    if (!raw || typeof raw !== "object") return null;
    const capJson = (val, maxLen) => {
      try {
        const s = typeof val === "string" ? val : JSON.stringify(val, null, 2);
        return s.length > maxLen ? s.slice(0, maxLen) + "\n…(truncated)" : s;
      } catch (_e) {
        return String(val || "").slice(0, maxLen);
      }
    };
    const out = {
      name: String(raw.name || "tool").slice(0, 64),
      argsText: capJson(raw.args !== undefined ? raw.args : (raw.argsText || "{}"), 2000),
      resultText: capJson(raw.result !== undefined ? raw.result : (raw.resultText || "{}"), 4000),
    };
    if (Number.isFinite(Number(raw.ms)) && Number(raw.ms) >= 0) {
      out.ms = Math.round(Number(raw.ms));
    }
    if (raw.bad === true) out.bad = true;
    if (typeof raw.planId === "string" && raw.planId) out.planId = raw.planId.slice(0, 64);
    return out;
  }

  function sanitizeUiLog(rawEntries, options) {
    const opts = options || {};
    const maxEntries = Math.max(10, Number(opts.maxEntries) || 200);
    const maxTextChars = Math.max(256, Number(opts.maxTextChars) || 12000);
    if (!Array.isArray(rawEntries)) return [];
    const out = [];
    const slice = rawEntries.length > maxEntries
      ? rawEntries.slice(rawEntries.length - maxEntries)
      : rawEntries;
    for (const item of slice) {
      if (!item || typeof item !== "object" || !VALID_UI_KINDS.has(item.kind)) continue;
      const entry = {
        kind: item.kind,
        text: String(item.text || "").slice(0, maxTextChars),
      };
      if (typeof item.timeIso === "string" && item.timeIso) entry.timeIso = item.timeIso;
      if (Number.isFinite(Number(item.turn)) && Number(item.turn) > 0) entry.turn = Math.floor(Number(item.turn));
      if (typeof item.execId === "string" && item.execId) entry.execId = item.execId;
      if (typeof item.defaultSkillName === "string" && item.defaultSkillName) {
        entry.defaultSkillName = item.defaultSkillName.slice(0, 80);
      }
      if (item.feedbackVerdict === "ok" || item.feedbackVerdict === "fail") {
        entry.feedbackVerdict = item.feedbackVerdict;
      }
      if (item.skillSaved === true) entry.skillSaved = true;
      if (item.retryable === true) entry.retryable = true;
      const td = sanitizeToolDetail(item.toolDetail);
      if (td) entry.toolDetail = td;
      out.push(entry);
    }
    return out;
  }

  function evaluateExecutionPolicy(toolName, args, mode) {
    const cleanMode = VALID_EXEC_MODES.has(mode) ? mode : "confirm";
    const name = String(toolName || "");
    const isPhysTool = name === "move_arm" || name === "move_group" || name === "run_library_item";
    const wantsExec = isPhysTool && Boolean(args && args.execute === true);
    if (!wantsExec) {
      return { action: "allow", isPhysical: false, mode: cleanMode };
    }
    if (cleanMode === "dry") {
      return { action: "dry_block", isPhysical: true, mode: cleanMode };
    }
    if (cleanMode === "confirm") {
      return { action: "confirm", isPhysical: true, mode: cleanMode };
    }
    return { action: "allow", isPhysical: true, mode: cleanMode };
  }

  function prepareRetryLastTurn(history, uiLog) {
    const srcHistory = Array.isArray(history) ? history.slice() : [];
    const srcUi = Array.isArray(uiLog) ? uiLog.slice() : [];
    let lastHistUser = -1;
    for (let i = srcHistory.length - 1; i >= 0; i -= 1) {
      if (isRealUserTurn(srcHistory[i])) {
        lastHistUser = i;
        break;
      }
    }
    if (lastHistUser < 0) {
      return { ok: false, history: srcHistory, uiLog: srcUi, promptText: "" };
    }
    const userMsg = srcHistory[lastHistUser];
    const promptText = typeof userMsg.content === "string"
      ? userMsg.content
      : (Array.isArray(userMsg.content)
        ? String((userMsg.content.find((p) => p && p.type === "text") || {}).text || "")
        : "");
    const newHistory = repairDanglingToolCalls(srcHistory.slice(0, lastHistUser + 1));

    let lastUiUser = -1;
    for (let i = srcUi.length - 1; i >= 0; i -= 1) {
      if (srcUi[i] && srcUi[i].kind === "user") {
        lastUiUser = i;
        break;
      }
    }
    const newUi = lastUiUser >= 0 ? srcUi.slice(0, lastUiUser + 1) : srcUi;
    return { ok: true, history: newHistory, uiLog: newUi, promptText: promptText };
  }

  function deriveSessionTitle(uiLog, fallback) {
    for (const item of uiLog || []) {
      if (item && item.kind === "user" && typeof item.text === "string" && item.text.trim()) {
        const clean = item.text.trim().replace(/\s+/g, " ");
        return clean.length > 44 ? clean.slice(0, 41) + "…" : clean;
      }
    }
    return String(fallback || "New session");
  }

  function upsertSessionIndex(index, meta, maxSessions) {
    const limit = Math.max(3, Number(maxSessions) || 15);
    const list = Array.isArray(index) ? index.filter((x) => x && x.sessionId && x.sessionId !== meta.sessionId) : [];
    const entry = {
      sessionId: String(meta.sessionId),
      title: String(meta.title || "New session").slice(0, 64),
      updatedAt: String(meta.updatedAt || new Date().toISOString()),
      turns: Math.max(0, Number(meta.turns) || 0),
    };
    list.unshift(entry);
    const kept = list.slice(0, limit);
    const evicted = list.slice(limit).map((x) => x.sessionId);
    return { index: kept, evicted: evicted };
  }

  function buildSessionExport(data) {
    const src = data || {};
    return {
      format: "rebot-agent-session",
      version: 1,
      exportedAt: new Date().toISOString(),
      sessionId: String(src.sessionId || ""),
      title: deriveSessionTitle(src.uiLog, src.sessionId),
      settings: src.settings || {},
      usage: src.usage || {},
      contextNote: String(src.contextNote || ""),
      progressState: src.progressState || createProgressState(),
      history: serializeHistoryForStorage(src.history || [], { maxBytes: 2000000, maxMessages: 500 }),
      uiLog: sanitizeUiLog(src.uiLog || [], { maxEntries: 500 }),
    };
  }

  const SLASH_COMMANDS = [
    { cmd: "/compact", desc: "Compact chat context now (strip stale frames & old tool output)" },
    { cmd: "/clear", desc: "Clear conversation and start a fresh session" },
    { cmd: "/retry", desc: "Retry the last user turn" },
    { cmd: "/auto", desc: "Execution mode: run physical arm moves automatically" },
    { cmd: "/confirm", desc: "Execution mode: ask for approval before physical moves" },
    { cmd: "/dry", desc: "Execution mode: dry-run lock (plan/preview only, never move arm)" },
    { cmd: "/think on", desc: "Enable model reasoning / thinking" },
    { cmd: "/think off", desc: "Disable model thinking for faster direct replies" },
    { cmd: "/run ", desc: "Replay a saved skill or task by name (e.g. /run Pick Red)" },
    { cmd: "/stop", desc: "Stop the active agent turn or arm motion" },
    { cmd: "/export", desc: "Download this session transcript & history as JSON" },
    { cmd: "/help", desc: "Show available chat commands" },
  ];

  function parseChatCommand(rawText) {
    const text = String(rawText || "").trim();
    if (!text.startsWith("/")) return null;
    const parts = text.split(/\s+/);
    const cmd = parts[0].toLowerCase();
    const arg = text.slice(parts[0].length).trim();
    switch (cmd) {
      case "/compact": return { type: "compact" };
      case "/clear":
      case "/new": return { type: "clear" };
      case "/retry": return { type: "retry" };
      case "/auto": return { type: "mode", mode: "auto" };
      case "/confirm": return { type: "mode", mode: "confirm" };
      case "/dry": return { type: "mode", mode: "dry" };
      case "/think": {
        const sub = arg.toLowerCase();
        if (sub === "off" || sub === "false" || sub === "0") return { type: "think", enabled: false };
        if (sub === "on" || sub === "true" || sub === "1") return { type: "think", enabled: true };
        return { type: "think", enabled: null };
      }
      case "/run": return { type: "run_library", query: arg };
      case "/stop": return { type: "stop" };
      case "/export": return { type: "export" };
      case "/help": return { type: "help" };
      default: return { type: "unknown", command: cmd };
    }
  }

  function matchLibrarySuggestions(query, skills, tasks, makeItem) {
    const items = [];
    for (const s of skills || []) {
      if (!query || String(s.name || "").toLowerCase().includes(query) || String(s.skill_id || "").toLowerCase().includes(query)) {
        const cnt = s.target_count ?? s.marker_count ?? 0;
        items.push(makeItem("skill", s.name, "skill · " + cnt + " marker(s)"));
      }
    }
    for (const t of tasks || []) {
      if (!query || String(t.name || "").toLowerCase().includes(query) || String(t.task_id || "").toLowerCase().includes(query)) {
        items.push(makeItem("task", t.name, "task · " + (t.mode || "seq")));
      }
    }
    return items.slice(0, 8);
  }

  function suggestChatCompletions(rawText, skills, tasks) {
    const text = String(rawText || "");
    const trimmed = text.trimStart();
    if (trimmed.startsWith("/") && !trimmed.includes("\n")) {
      const lower = trimmed.toLowerCase();
      if (lower.startsWith("/run ")) {
        return matchLibrarySuggestions(lower.slice(5).trim(), skills, tasks, (_kind, name, desc) => ({
          label: "/run " + name,
          insert: "/run " + name,
          desc: desc,
        }));
      }
      return SLASH_COMMANDS
        .filter((c) => c.cmd.toLowerCase().startsWith(lower))
        .slice(0, 8)
        .map((c) => ({ label: c.cmd, insert: c.cmd, desc: c.desc }));
    }
    const atMatch = text.match(/(^|\s)@([^\s@]*)$/);
    if (atMatch) {
      const q = atMatch[2].toLowerCase();
      const prefix = text.slice(0, text.length - atMatch[2].length - 1);
      return matchLibrarySuggestions(q, skills, tasks, (kind, name, desc) => ({
        label: "@" + name,
        insert: prefix + "run saved " + kind + " \"" + name + "\" ",
        desc: desc,
      }));
    }
    return [];
  }

  function computeContextUsage(history, options) {
    const opts = options || {};
    const list = Array.isArray(history) ? history : [];
    const ctxTokens = Number(opts.contextTokens) || 0;
    const fallbackCtx = Number(opts.fallbackContextTokens) || 24576;
    const contextLimit = ctxTokens > 0 ? ctxTokens : fallbackCtx;
    const reserveTokens = Number(opts.maxTokens) > 0 ? Number(opts.maxTokens) : 2048;
    const budgetTokens = Math.max(1024, contextLimit - reserveTokens - 256);
    const overheadChars = Math.max(0, Number(opts.overheadChars) || 0);
    const streamTokens = Math.ceil(Math.max(0, Number(opts.streamingChars) || 0) / 3.5);
    const pre = opts.precomputed && typeof opts.precomputed === "object" ? opts.precomputed : null;
    const estimatedTokens = list.length
      ? (pre && Number.isFinite(pre.estimatedTokens) ? pre.estimatedTokens : estimateTokens(list, overheadChars))
      : 0;
    const frameCount = pre && Number.isFinite(pre.frames) ? pre.frames : countFrames(list);
    const reportedTokens = (list.length && Number(opts.promptTokens) > 0)
      ? Math.round(Number(opts.promptTokens)) : 0;
    const anchor = opts.usageAnchor && typeof opts.usageAnchor === "object" ? opts.usageAnchor : null;
    const anchorTotal = (list.length && anchor && Number(anchor.totalTokens) > 0)
      ? Math.round(Number(anchor.totalTokens)) : 0;
    const anchorEst = (anchor && Number.isFinite(Number(anchor.estimatedAtAnchor)))
      ? Math.round(Number(anchor.estimatedAtAnchor)) : -1;

    let baseUsed = 0;
    let isAnchored = false;
    if (anchorTotal > 0 && anchorEst >= 0) {
      const delta = estimatedTokens - anchorEst;
      baseUsed = Math.max(estimatedTokens, Math.round(anchorTotal + delta));
      isAnchored = true;
    } else if (reportedTokens > 0) {
      baseUsed = Math.max(estimatedTokens, reportedTokens);
      isAnchored = true;
    } else {
      baseUsed = estimatedTokens;
    }
    const usedTokens = (list.length || streamTokens) ? (baseUsed + streamTokens) : 0;
    const rawPct = budgetTokens > 0 ? Math.min(100, (usedTokens / budgetTokens) * 100) : 0;
    const percent = Math.round(rawPct);
    const percentExact = Math.round(rawPct * 10) / 10;
    const level = rawPct >= 85 ? "high" : (rawPct >= 65 ? "warn" : "ok");
    return {
      usedTokens: usedTokens,
      estimatedTokens: estimatedTokens,
      reportedTokens: isAnchored ? (anchorTotal || reportedTokens) : 0,
      streamingTokens: streamTokens,
      budgetTokens: budgetTokens,
      contextLimit: contextLimit,
      reserveTokens: reserveTokens,
      isFallbackBudget: !(ctxTokens > 0),
      percent: percent,
      percentExact: percentExact,
      level: level,
      frames: frameCount,
      messages: list.length,
      compacted: Boolean(opts.hasCompaction),
    };
  }

  function revertConversation(history, uiLog, uiIndex, mode) {
    const srcHistory = Array.isArray(history) ? history.slice() : [];
    const srcUi = Array.isArray(uiLog) ? uiLog.slice() : [];
    const idx = Number(uiIndex);
    if (!Number.isInteger(idx) || idx < 0 || idx >= srcUi.length) {
      return {
        history: srcHistory,
        uiLog: srcUi,
        restoredPrompt: "",
        resetCompaction: false,
      };
    }
    const target = srcUi[idx];
    const uiUserIndices = [];
    for (let i = 0; i < srcUi.length; i += 1) {
      if (srcUi[i] && srcUi[i].kind === "user") uiUserIndices.push(i);
    }
    const histUserIndices = [];
    for (let i = 0; i < srcHistory.length; i += 1) {
      if (isRealUserTurn(srcHistory[i])) histUserIndices.push(i);
    }
    // Tail-align user turns so truncation on either history (compaction) or
    // uiLog (200-entry cap) maps UI turn r to the matching history turn.
    const turnOffset = uiUserIndices.length - histUserIndices.length;

    let newHistory = srcHistory;
    let newUi = srcUi;
    let restoredPrompt = "";
    let resetCompaction = false;

    if (mode === "rewind_before") {
      if (target && target.kind === "user") {
        restoredPrompt = String(target.text || "");
      }
      const r = uiUserIndices.filter((uIdx) => uIdx < idx).length;
      const hOrd = r - turnOffset;
      newUi = srcUi.slice(0, idx);
      if (hOrd <= 0) {
        newHistory = [];
        resetCompaction = true;
      } else if (hOrd < histUserIndices.length) {
        newHistory = srcHistory.slice(0, histUserIndices[hOrd]);
      }
    } else if (mode === "rewind_after") {
      newUi = srcUi.slice(0, idx + 1);
      const nextUiUser = uiUserIndices.find((uIdx) => uIdx > idx);
      if (nextUiUser !== undefined) {
        const r = uiUserIndices.indexOf(nextUiUser);
        const hOrd = r - turnOffset;
        if (hOrd <= 0) {
          newHistory = [];
          resetCompaction = true;
        } else if (hOrd < histUserIndices.length) {
          newHistory = srcHistory.slice(0, histUserIndices[hOrd]);
        }
      }
    } else if (mode === "drop_turn") {
      if (target && target.kind === "user") {
        const r = uiUserIndices.indexOf(idx);
        const nextUiUser = (r >= 0 && r + 1 < uiUserIndices.length)
          ? uiUserIndices[r + 1]
          : srcUi.length;
        newUi = srcUi.slice(0, idx).concat(srcUi.slice(nextUiUser));
        const hOrd = r - turnOffset;
        if (hOrd >= 0 && hOrd < histUserIndices.length) {
          const hStart = histUserIndices[hOrd];
          const hEnd = (hOrd + 1 < histUserIndices.length)
            ? histUserIndices[hOrd + 1]
            : srcHistory.length;
          newHistory = srcHistory.slice(0, hStart).concat(srcHistory.slice(hEnd));
          if (!newHistory.length) resetCompaction = true;
        }
      } else if (target && (target.kind === "error" || target.kind === "meta")) {
        newUi = srcUi.slice(0, idx).concat(srcUi.slice(idx + 1));
      }
    }

    newHistory = repairDanglingToolCalls(newHistory);
    while (newHistory.length && !isRealUserTurn(newHistory[0])) {
      newHistory.shift();
    }
    return {
      history: newHistory,
      uiLog: newUi,
      restoredPrompt: restoredPrompt,
      resetCompaction: resetCompaction,
    };
  }

  return {
    isRealUserTurn: isRealUserTurn,
    countFrames: countFrames,
    pruneFrames: pruneFrames,
    estimateTokens: estimateTokens,
    classifyToolOutcome: classifyToolOutcome,
    createProgressState: createProgressState,
    recordProgressStep: recordProgressStep,
    formatProgressNote: formatProgressNote,
    shrinkOldToolResults: shrinkOldToolResults,
    compactHistory: compactHistory,
    serializeHistoryForStorage: serializeHistoryForStorage,
    restoreHistoryFromStorage: restoreHistoryFromStorage,
    sanitizeUiLog: sanitizeUiLog,
    sanitizeToolDetail: sanitizeToolDetail,
    computeContextUsage: computeContextUsage,
    revertConversation: revertConversation,
    evaluateExecutionPolicy: evaluateExecutionPolicy,
    prepareRetryLastTurn: prepareRetryLastTurn,
    deriveSessionTitle: deriveSessionTitle,
    upsertSessionIndex: upsertSessionIndex,
    buildSessionExport: buildSessionExport,
    SLASH_COMMANDS: SLASH_COMMANDS,
    parseChatCommand: parseChatCommand,
    suggestChatCompletions: suggestChatCompletions,
  };
});
