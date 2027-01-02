/* Agent chat sidebar UI, session persistence, context meter, and SSE loop for /live.
 *
 * Keeps physical tool execution, AGENT_TOOLS schema, fail-closed policy gating,
 * and emergency stop handling in live.html while encapsulating chat DOM rendering,
 * session storage, autocomplete, steering queue, and /agent SSE streaming here.
 */
(function () {
  "use strict";

  // One id per page load, in the capture format (UTCstamp-hex6): captures,
  // sessions and plans share one scheme, so a trace can name a capture directly.
  function newSessionId() {
    const stamp = new Date().toISOString().replace(/[-:]/g, "").replace(/\.\d{3}Z$/, "Z");
    const bytes = crypto.getRandomValues(new Uint8Array(3));
    const hex = Array.from(bytes).map((b) => b.toString(16).padStart(2, "0")).join("");
    return stamp + "-" + hex;
  }

  function create(opts) {
    const $ = (sel) => document.querySelector(sel);
    const CHAT = opts.chatState;
    const LIB = opts.libState;
    const state = opts.state;
    const api = opts.api;
    const status = opts.status || function () {};
    const getAgentTools = opts.getAgentTools || (() => []);
    const systemPrompt = opts.systemPrompt || (() => "");
    const grabFramesAsync = opts.grabFramesAsync || (async () => []);
    const pruneFrames = opts.pruneFrames || function () {};
    const parseToolArgs = opts.parseToolArgs;
    const normalizeToolName = opts.normalizeToolName;
    const oneLine = opts.oneLine;
    const round3 = opts.round3;
    const cancelUnansweredTools = opts.cancelUnansweredTools;
    const runTool = opts.runTool;
    const runToolWithPolicy = opts.runToolWithPolicy;
    const renderAction = opts.renderAction || function () {};
    const fetchLibrary = opts.fetchLibrary || (async () => {});
    const saveExecutionAsSkill = opts.saveExecutionAsSkill;
    const onStopAgent = opts.onStopAgent || function () {};
    const onEmergencyStop = opts.onEmergencyStop || (async () => {});
    const onSlashRun = opts.onSlashRun;

    const chatLog = $("#chatLog");
    const chatText = $("#chatText");
    const chatSend = $("#chatSend");
    const chatModel = $("#chatModel");
    const chatNewBtn = $("#chatNewBtn");
    const execModeSelect = $("#execModeSelect");
    const thinkToggleBtn = $("#thinkToggleBtn");
    const chatSessionSelect = $("#chatSessionSelect");
    const chatExportBtn = $("#chatExportBtn");
    const chatCtxBar = $("#chatCtxBar");
    const chatCtxLabel = $("#chatCtxLabel");
    const chatCtxFill = $("#chatCtxFill");
    const chatCtxPill = $("#chatCtxPill");
    const chatCompactBtn = $("#chatCompactBtn");
    const chatSteerBar = $("#chatSteerBar");
    const chatSuggest = $("#chatSuggest");
    const chatQueueBtn = $("#chatQueueBtn");
    const frameLightbox = $("#frameLightbox");
    const frameLightboxImg = $("#frameLightboxImg");
    const frameLightboxCap = $("#frameLightboxCap");

    const CHAT_STORAGE_KEY = "rebot.chat.v1";            // legacy single-slot key (migrated on load)
    const CHAT_ACTIVE_SESSION_KEY = "rebot.active_session.v1";
    const CHAT_SESSIONS_INDEX_KEY = "rebot.sessions.index.v1";
    const CHAT_SESSION_PREFIX = "rebot.session.v1.";
    const CHAT_DRAFT_PREFIX = "rebot.draft.v1.";
    const HARNESS_PREFS_KEY = "rebot.harness.prefs.v1";
    const CHAT_CLEARED_SENTINEL = "__cleared__";

    function readDraft(sessionId) {
      if (!sessionId) return null;
      try { return localStorage.getItem(CHAT_DRAFT_PREFIX + sessionId); } catch (_err) { return null; }
    }
    let draftSaveTimer = 0;
    function saveDraftNow() {
      if (draftSaveTimer) {
        clearTimeout(draftSaveTimer);
        draftSaveTimer = 0;
      }
      if (!chatInitialized || chatRestoring || !chatText) return;
      const key = CHAT_DRAFT_PREFIX + CHAT.sessionId;
      const val = chatText.value.slice(0, 4000);
      try {
        if (val) localStorage.setItem(key, val);
        else localStorage.removeItem(key);
      } catch (_err) {}
    }
    function scheduleSaveDraft() {
      if (!chatInitialized || chatRestoring || !chatText) return;
      if (draftSaveTimer) clearTimeout(draftSaveTimer);
      draftSaveTimer = setTimeout(saveDraftNow, 200);
    }
    function clearDraft(sessionId) {
      if (draftSaveTimer && (!sessionId || sessionId === CHAT.sessionId)) {
        clearTimeout(draftSaveTimer);
        draftSaveTimer = 0;
      }
      if (!sessionId) return;
      try { localStorage.removeItem(CHAT_DRAFT_PREFIX + sessionId); } catch (_err) {}
    }

    let chatSaveTimer = null;
    let chatDirty = false;
    let chatRestoring = false;
    let chatRestoreFragment = null;
    let chatInitialized = false;
    let activePhaseSetter = null;

    function loadHarnessPrefs() {
      try {
        const raw = localStorage.getItem(HARNESS_PREFS_KEY);
        if (!raw) return;
        const p = JSON.parse(raw);
        if (p && (p.execMode === "auto" || p.execMode === "confirm" || p.execMode === "dry")) {
          CHAT.execMode = p.execMode;
        }
        if (p && typeof p.thinkingEnabled === "boolean") {
          CHAT.thinkingEnabled = p.thinkingEnabled;
        }
      } catch (_err) {}
    }

    function saveHarnessPrefs() {
      try {
        localStorage.setItem(HARNESS_PREFS_KEY, JSON.stringify({
          execMode: CHAT.execMode,
          thinkingEnabled: CHAT.thinkingEnabled,
        }));
      } catch (_err) {}
    }

    function renderHarnessControls() {
      if (execModeSelect) {
        execModeSelect.value = CHAT.execMode;
      }
      if (thinkToggleBtn) {
        thinkToggleBtn.textContent = CHAT.thinkingEnabled ? "Think: on" : "Think: off";
        thinkToggleBtn.classList.toggle("off", !CHAT.thinkingEnabled);
      }
    }

    function readSessionIndex() {
      try {
        const raw = localStorage.getItem(CHAT_SESSIONS_INDEX_KEY);
        const parsed = raw ? JSON.parse(raw) : [];
        return Array.isArray(parsed) ? parsed.filter((x) => x && x.sessionId) : [];
      } catch (_err) {
        return [];
      }
    }

    function writeSessionIndex(index) {
      try { localStorage.setItem(CHAT_SESSIONS_INDEX_KEY, JSON.stringify(index || [])); } catch (_err) {}
    }

    function renderSessionPicker(cachedIndex) {
      if (!chatSessionSelect) return;
      const ctx = window.RebotChatContext;
      const index = Array.isArray(cachedIndex) ? cachedIndex : readSessionIndex();
      const curTitle = (ctx && typeof ctx.deriveSessionTitle === "function")
        ? ctx.deriveSessionTitle(CHAT.uiLog, "Current session")
        : "Current session";
      const entries = [{ id: CHAT.sessionId, title: curTitle }];
      for (const item of index) {
        if (item.sessionId === CHAT.sessionId) continue;
        entries.push({ id: item.sessionId, title: item.title || item.sessionId });
      }
      const sig = entries.map((e) => e.id + ":" + e.title).join("|");
      if (chatSessionSelect.dataset.sig !== sig) {
        const frag = document.createDocumentFragment();
        for (const e of entries) {
          const opt = document.createElement("option");
          opt.value = e.id;
          opt.textContent = e.title;
          frag.appendChild(opt);
        }
        chatSessionSelect.replaceChildren(frag);
        chatSessionSelect.dataset.sig = sig;
      }
      chatSessionSelect.value = CHAT.sessionId;
      chatSessionSelect.disabled = CHAT.busy;
    }

    function evictOldestArchivedSession(keepSessionId) {
      const index = readSessionIndex();
      for (let i = index.length - 1; i >= 0; i -= 1) {
        const sid = index[i] && index[i].sessionId;
        if (!sid || sid === keepSessionId) continue;
        index.splice(i, 1);
        writeSessionIndex(index);
        try { localStorage.removeItem(CHAT_SESSION_PREFIX + sid); } catch (_e) {}
        clearDraft(sid);
        return true;
      }
      try {
        if (localStorage.getItem(CHAT_STORAGE_KEY)) {
          localStorage.removeItem(CHAT_STORAGE_KEY);
          return true;
        }
      } catch (_e) {}
      return false;
    }

    function saveChatNow(force) {
      if (!chatInitialized || chatRestoring) return;
      const hadTimer = Boolean(chatSaveTimer);
      if (chatSaveTimer) {
        clearTimeout(chatSaveTimer);
        chatSaveTimer = null;
      }
      saveDraftNow();
      if (!force && !chatDirty && !hadTimer) return;
      const ctx = window.RebotChatContext;
      const draftText = chatText ? chatText.value : "";
      // Never wipe an existing saved session from localStorage just because an
      // empty tab is unloading or hasn't received messages yet; only explicit Clear
      // (resetChatSession) marks the session cleared.
      if (!CHAT.history.length && !CHAT.uiLog.length && !draftText) {
        chatDirty = false;
        renderSessionPicker();
        return;
      }
      let updatedIndex = null;
      const writeSnapshot = (maxBytes, maxEntries) => {
        const payload = {
          version: 1,
          sessionId: CHAT.sessionId,
          history: ctx
            ? ctx.serializeHistoryForStorage(CHAT.history, { maxBytes: maxBytes, maxMessages: CHAT.hardMessageCap })
            : [],
          uiLog: ctx
            ? ctx.sanitizeUiLog(CHAT.uiLog, { maxEntries: maxEntries })
            : CHAT.uiLog.slice(-maxEntries),
          contextNote: CHAT.contextNote || "",
          progressState: CHAT.progressState || { completed: [], unresolvedFailures: [] },
          usageAnchor: CHAT.usageAnchor || null,
          draftText: draftText.slice(0, 4000),
        };
        const encoded = JSON.stringify(payload);
        const sessionKey = CHAT_SESSION_PREFIX + CHAT.sessionId;
        // Write single copy under session key + tiny pointer under active_session
        // (avoids doubling localStorage usage). On QuotaExceededError, evict the
        // oldest archived sessions first so the active session always persists.
        for (let attempt = 0; attempt < 16; attempt += 1) {
          try {
            localStorage.setItem(sessionKey, encoded);
            localStorage.setItem(CHAT_ACTIVE_SESSION_KEY, CHAT.sessionId);
            // Clean up legacy duplicate blob once migrated so quota stays free.
            try { localStorage.removeItem(CHAT_STORAGE_KEY); } catch (_e) {}
            break;
          } catch (err) {
            if (!evictOldestArchivedSession(CHAT.sessionId)) throw err;
          }
        }
        if (ctx && (CHAT.uiLog.length || CHAT.history.length)) {
          const turns = CHAT.uiLog.filter((e) => e && e.kind === "user").length;
          const upd = ctx.upsertSessionIndex(readSessionIndex(), {
            sessionId: CHAT.sessionId,
            title: ctx.deriveSessionTitle(CHAT.uiLog, CHAT.sessionId),
            updatedAt: new Date().toISOString(),
            turns: turns,
          }, 15);
          updatedIndex = upd.index;
          writeSessionIndex(upd.index);
          for (const oldId of upd.evicted) {
            if (oldId === CHAT.sessionId) continue;
            try { localStorage.removeItem(CHAT_SESSION_PREFIX + oldId); } catch (_e) {}
            clearDraft(oldId);
          }
        }
      };
      try {
        writeSnapshot(350000, 200);
        chatDirty = false;
      } catch (_quotaErr) {
        try {
          writeSnapshot(80000, 60);
          chatDirty = false;
        } catch (_err2) {}
      }
      renderSessionPicker(updatedIndex);
    }

    function scheduleSaveChat() {
      if (chatRestoring) return;
      chatDirty = true;
      if (CHAT.busy) return;
      if (chatSaveTimer) clearTimeout(chatSaveTimer);
      chatSaveTimer = setTimeout(saveChatNow, 150);
    }

    function openFrameLightbox(url, caption) {
      if (!frameLightbox || !frameLightboxImg) return;
      frameLightboxImg.src = url;
      if (frameLightboxCap) frameLightboxCap.textContent = caption || "";
      if (!frameLightbox.open) frameLightbox.showModal();
    }

    const MAX_RETAINED_FRAME_PREVIEWS = 8;
    function attachFramesPreview(line, frames) {
      if (!line || !Array.isArray(frames) || !frames.length) return;
      const body = line._bodyEl || line.querySelector(".text") || line;
      const det = document.createElement("details");
      det.className = "msg-frames";
      const sum = document.createElement("summary");
      sum.textContent = "Sent " + frames.length + " frame" + (frames.length === 1 ? "" : "s")
        + " (" + frames.map((f) => f.camera || "cam").join(" + ") + ")";
      const grid = document.createElement("div");
      grid.className = "msg-frames-grid";
      for (const f of frames) {
        if (!f || !f.url) continue;
        const card = document.createElement("div");
        card.className = "msg-frame-thumb";
        const img = document.createElement("img");
        img.loading = "lazy";
        img.decoding = "async";
        img.src = f.url;
        img.alt = (f.camera || "cam") + " frame";
        const cap = document.createElement("span");
        cap.textContent = (f.camera || "cam") + (f.width && f.height ? (" · " + f.width + "×" + f.height) : "");
        card.append(img, cap);
        card.addEventListener("click", (ev) => {
          ev.stopPropagation();
          openFrameLightbox(f.url, cap.textContent);
        });
        grid.appendChild(card);
      }
      det.append(sum, grid);
      body.appendChild(det);
      // Keep only the newest preview blocks' base64 images mounted in the DOM so
      // long sessions do not pin 100+ MB of detached full-res bitmaps.
      const allPreviews = chatLog ? chatLog.querySelectorAll("details.msg-frames:not([data-pruned])") : null;
      if (allPreviews && allPreviews.length > MAX_RETAINED_FRAME_PREVIEWS) {
        const excess = allPreviews.length - MAX_RETAINED_FRAME_PREVIEWS;
        for (let i = 0; i < excess; i += 1) {
          const oldDet = allPreviews[i];
          oldDet.dataset.pruned = "1";
          const oldGrid = oldDet.querySelector(".msg-frames-grid");
          if (oldGrid) oldGrid.remove();
          const oldSum = oldDet.querySelector("summary");
          if (oldSum) oldSum.textContent += " (evicted from preview cache)";
        }
      }
    }

    function attachToolDetail(line, detail) {
      if (!line || !detail) return;
      const existing = line.querySelector(".tool-detail");
      if (existing) existing.remove();
      const oldMs = line.querySelector(".tool-ms");
      if (oldMs) oldMs.remove();
      if (Number.isFinite(Number(detail.ms))) {
        const msEl = document.createElement("span");
        msEl.className = "tool-ms";
        msEl.textContent = Math.round(Number(detail.ms)) + " ms";
        line.appendChild(msEl);
      }
      const det = document.createElement("details");
      det.className = "tool-detail";
      const sum = document.createElement("summary");
      sum.textContent = "Inspect" + (detail.planId ? (" · id " + detail.planId) : "");
      const body = document.createElement("div");
      body.className = "tool-detail-body";
      const aLbl = document.createElement("div");
      aLbl.className = "tool-detail-lbl";
      aLbl.textContent = "Arguments" + (detail.planId ? (" · id " + detail.planId) : "");
      const aPre = document.createElement("pre");
      aPre.textContent = detail.argsText || "{}";
      const rLbl = document.createElement("div");
      rLbl.className = "tool-detail-lbl";
      rLbl.textContent = "Result";
      const rPre = document.createElement("pre");
      rPre.textContent = detail.resultText || "{}";
      body.append(aLbl, aPre, rLbl, rPre);
      det.append(sum, body);
      line.appendChild(det);
      line.classList.toggle("bad", Boolean(detail.bad));
    }

    function attachRetryAction(line) {
      if (!line || line.querySelector(".retry-btn")) return;
      const body = line._bodyEl || line.querySelector(".text") || line;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "retry-btn";
      btn.textContent = "↺ Retry";
      btn.title = "Retry from the last user message (/retry)";
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        retryLastTurn();
      });
      body.appendChild(btn);
    }

    function rebuildChatLogFromUiLog(entries) {
      chatRestoring = true;
      chatRestoreFragment = document.createDocumentFragment();
      try {
        CHAT.uiLog = [];
        chatLog.innerHTML = "";
        for (const entry of entries || []) {
          if (entry.kind === "reasoning") {
            pushReasoning(entry.text, entry.turn || 1, entry);
          } else {
            const line = pushChat(entry.kind, entry.text, entry);
            if (entry.kind === "tool" && entry.toolDetail) {
              attachToolDetail(line, entry.toolDetail);
            }
            if (entry.retryable) {
              attachRetryAction(line);
            }
            if (entry.kind === "agent" && (entry.execId || entry.feedbackVerdict || entry.defaultSkillName)) {
              addFeedback(line, entry.execId || "", entry.defaultSkillName || "", {
                verdict: entry.feedbackVerdict || "",
                skillSaved: Boolean(entry.skillSaved),
              });
            }
          }
        }
        chatLog.appendChild(chatRestoreFragment);
        chatLog.scrollTop = chatLog.scrollHeight;
      } finally {
        chatRestoreFragment = null;
        chatRestoring = false;
        updateSendButton();
      }
    }

    function hydrateSessionPayload(parsed) {
      if (!parsed || typeof parsed !== "object") return false;
      const ctx = window.RebotChatContext;
      if (typeof parsed.sessionId === "string" && parsed.sessionId.trim()) {
        CHAT.sessionId = parsed.sessionId.trim().slice(0, 64);
      }
      CHAT.history = ctx ? ctx.restoreHistoryFromStorage(parsed.history) : [];
      CHAT.promptTokens = 0;
      CHAT.usageAnchor = (parsed.usageAnchor && Number(parsed.usageAnchor.totalTokens) > 0)
        ? parsed.usageAnchor : null;
      CHAT.contextNote = typeof parsed.contextNote === "string" ? parsed.contextNote : "";
      if (parsed.progressState && typeof parsed.progressState === "object") {
        CHAT.progressState = {
          completed: Array.isArray(parsed.progressState.completed)
            ? parsed.progressState.completed.map((x) => String(x)).slice(-8) : [],
          unresolvedFailures: Array.isArray(parsed.progressState.unresolvedFailures)
            ? parsed.progressState.unresolvedFailures.map((x) => String(x)).slice(-5) : [],
        };
      } else {
        CHAT.progressState = ctx ? ctx.createProgressState() : { completed: [], unresolvedFailures: [] };
      }
      if (chatText) {
        const savedDraft = readDraft(CHAT.sessionId);
        chatText.value = savedDraft !== null
          ? savedDraft
          : (typeof parsed.draftText === "string" ? parsed.draftText : "");
      }
      const entries = ctx ? ctx.sanitizeUiLog(parsed.uiLog, { maxEntries: 200 }) : [];
      rebuildChatLogFromUiLog(entries);
      renderContextMeter();
      renderSessionPicker();
      return true;
    }

    function restoreChatState() {
      loadHarnessPrefs();
      renderHarnessControls();
      try {
        let activeId = "";
        try { activeId = localStorage.getItem(CHAT_ACTIVE_SESSION_KEY) || ""; } catch (_err) {}
        if (activeId === CHAT_CLEARED_SENTINEL) {
          renderContextMeter();
          renderSessionPicker();
          return;
        }
        const candidates = [];
        if (activeId) candidates.push(CHAT_SESSION_PREFIX + activeId);
        candidates.push(CHAT_STORAGE_KEY);
        const index = readSessionIndex();
        if (index.length && index[0].sessionId) {
          candidates.push(CHAT_SESSION_PREFIX + index[0].sessionId);
        }
        for (const key of candidates) {
          let raw = "";
          try { raw = localStorage.getItem(key) || ""; } catch (_err) { continue; }
          if (!raw) continue;
          let parsed = null;
          try { parsed = JSON.parse(raw); } catch (_err) { continue; }
          if (hydrateSessionPayload(parsed)) {
            try { localStorage.setItem(CHAT_ACTIVE_SESSION_KEY, CHAT.sessionId); } catch (_e) {}
            return;
          }
        }
        renderContextMeter();
        renderSessionPicker();
      } catch (err) {
        console.error("restoreChatState failed:", err);
      } finally {
        chatInitialized = true;
        updateSendButton();
      }
    }

    function switchChatSession(targetId) {
      if (CHAT.busy || !targetId || targetId === CHAT.sessionId) return;
      saveChatNow();
      let raw = "";
      try { raw = localStorage.getItem(CHAT_SESSION_PREFIX + targetId) || ""; } catch (_err) { return; }
      if (!raw) return;
      let parsed = null;
      try { parsed = JSON.parse(raw); } catch (_err) { return; }
      if (!hydrateSessionPayload(parsed)) return;
      try { localStorage.setItem(CHAT_ACTIVE_SESSION_KEY, CHAT.sessionId); } catch (_err) {}
      RebotTrace.init({ session: CHAT.sessionId, token: () => state.token });
      RebotTrace.trace("session_start", { page: location.pathname, switched: true });
      updateSendButton();
    }

    function exportCurrentSession() {
      if (!window.RebotChatContext) return;
      const overhead = systemPrompt().length + agentToolsChars();
      const usage = window.RebotChatContext.computeContextUsage(CHAT.history, {
        overheadChars: overhead,
        contextTokens: CHAT.contextTokens,
        maxTokens: CHAT.maxTokens,
        fallbackContextTokens: CHAT.fallbackContextTokens,
        promptTokens: CHAT.promptTokens,
        hasCompaction: Boolean(CHAT.contextNote),
      });
      const bundle = window.RebotChatContext.buildSessionExport({
        sessionId: CHAT.sessionId,
        history: CHAT.history,
        uiLog: CHAT.uiLog,
        contextNote: CHAT.contextNote,
        progressState: CHAT.progressState,
        settings: { execMode: CHAT.execMode, thinkingEnabled: CHAT.thinkingEnabled },
        usage: usage,
      });
      const blob = new Blob([JSON.stringify(bundle, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "rebot-session-" + CHAT.sessionId + ".json";
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      pushChat("meta", "exported session JSON (" + bundle.history.length + " messages)");
    }

    function manualCompactChat() {
      if (CHAT.busy || !CHAT.history.length || !window.RebotChatContext) return;
      const before = estimateTokens(CHAT.history);
      const target = Math.max(1024, Math.floor(before * 0.45));
      const changed = compactHistory(target, "manual_compact");
      if (!changed) {
        const dropped = window.RebotChatContext.pruneFrames(CHAT.history, 1);
        const shrunk = window.RebotChatContext.shrinkOldToolResults(CHAT.history, 2, summariseResult);
        if (dropped || shrunk) {
          CHAT.promptTokens = 0;
          CHAT.usageAnchor = null;
          pushChat("meta", "compacted context: stripped " + dropped + " frame(s), shrunk " + shrunk + " tool output(s)");
          saveChatNow();
          renderContextMeter();
        } else {
          pushChat("meta", "context is already minimal (" + before + " est. tok)");
        }
      }
    }

    async function retryLastTurn() {
      if (CHAT.busy || !CHAT.ready || !window.RebotChatContext) return;
      const res = window.RebotChatContext.prepareRetryLastTurn(CHAT.history, CHAT.uiLog);
      if (!res.ok) {
        pushChat("meta", "nothing to retry yet");
        return;
      }
      CHAT.history = res.history;
      CHAT.promptTokens = 0;
      CHAT.usageAnchor = null;
      rebuildChatLogFromUiLog(res.uiLog);
      renderContextMeter();
      saveChatNow();
      await runAgent();
    }

    function renderSteerQueue() {
      if (!chatSteerBar) return;
      if (!CHAT.steerQueue.length) {
        chatSteerBar.replaceChildren();
        return;
      }
      const frag = document.createDocumentFragment();
      CHAT.steerQueue.forEach((text, idx) => {
        const chip = document.createElement("span");
        chip.className = "steer-chip";
        const lbl = document.createElement("span");
        lbl.textContent = "Queued: " + text;
        lbl.title = text;
        const x = document.createElement("button");
        x.type = "button";
        x.textContent = "×";
        x.title = "Cancel queued message";
        x.addEventListener("click", () => {
          CHAT.steerQueue.splice(idx, 1);
          renderSteerQueue();
        });
        chip.append(lbl, x);
        frag.appendChild(chip);
      });
      chatSteerBar.replaceChildren(frag);
    }

    function queueSteeringMessage(raw) {
      const text = String(raw || "").trim();
      if (!text) return false;
      CHAT.steerQueue.push(text);
      renderSteerQueue();
      RebotTrace.trace("steer_queued", { text: text, depth: CHAT.steerQueue.length });
      return true;
    }

    async function drainSteerQueueIntoHistory() {
      if (!CHAT.steerQueue.length) return false;
      const merged = CHAT.steerQueue.splice(0, CHAT.steerQueue.length).join("\n");
      renderSteerQueue();
      const uLine = pushChat("user", merged);
      const content = [{ type: "text", text: merged }];
      const frames = await grabFramesAsync();
      frames.forEach((f) => content.push({ type: "image_url", image_url: { url: f.url } }));
      attachFramesPreview(uLine, frames);
      CHAT.history.push({ role: "user", content: content });
      RebotTrace.trace("steer_injected", { text: merged, cameras: frames.map((f) => f.camera) });
      renderContextMeter();
      scheduleSaveChat();
      return true;
    }

    function requestOperatorApproval(toolName, args, drySummary, signal) {
      return new Promise((resolve) => {
        const card = document.createElement("div");
        card.className = "msg approval";
        const head = document.createElement("div");
        head.className = "approval-head";
        head.textContent = "Approval required: " + toolName;
        const sum = document.createElement("div");
        sum.className = "approval-summary";
        sum.textContent = drySummary || JSON.stringify(args);
        const row = document.createElement("div");
        row.className = "approval-row";
        const noteIn = document.createElement("input");
        noteIn.type = "text";
        noteIn.placeholder = "optional rejection reason / guidance";
        const approveBtn = document.createElement("button");
        approveBtn.type = "button";
        approveBtn.className = "approve";
        approveBtn.textContent = "Approve & Move";
        const rejectBtn = document.createElement("button");
        rejectBtn.type = "button";
        rejectBtn.className = "reject";
        rejectBtn.textContent = "Reject";
        row.append(approveBtn, rejectBtn, noteIn);
        card.append(head, sum, row);
        chatLog.appendChild(card);
        chatLog.scrollTop = chatLog.scrollHeight;

        let settled = false;
        const finish = (approved, note) => {
          if (settled) return;
          settled = true;
          if (signal) signal.removeEventListener("abort", onAbort);
          approveBtn.disabled = true;
          rejectBtn.disabled = true;
          noteIn.disabled = true;
          head.textContent = approved
            ? ("✓ Approved: " + toolName)
            : ("✕ Declined: " + toolName + (note ? (" — " + note) : ""));
          resolve({ approved: approved, note: note || "" });
        };
        const onAbort = () => finish(false, "stopped by operator");
        if (signal) {
          if (signal.aborted) { onAbort(); return; }
          signal.addEventListener("abort", onAbort, { once: true });
        }
        approveBtn.addEventListener("click", () => finish(true, ""));
        rejectBtn.addEventListener("click", () => finish(false, noteIn.value.trim()));
        noteIn.addEventListener("keydown", (ev) => {
          if (ev.key === "Enter") { ev.preventDefault(); finish(false, noteIn.value.trim()); }
        });
        approveBtn.focus();
      });
    }

    function createPhaseTracker(line, initialLabel) {
      const started = performance.now();
      let phase = initialLabel || "Waiting for model…";
      let timer = null;
      let mounted = false;
      const render = () => {
        if (!line || !line.isConnected) {
          if (timer) { clearInterval(timer); timer = null; }
          return;
        }
        const elapsed = ((performance.now() - started) / 1000).toFixed(1);
        setChatText(line, phase + " (" + elapsed + "s)", mounted);
        mounted = true;
      };
      render();
      timer = setInterval(render, 250);
      return {
        set(nextPhase, immediate) {
          phase = nextPhase;
          if (immediate) render();
        },
        stop() {
          if (timer) { clearInterval(timer); timer = null; }
          if (line && line.isConnected) line.remove();
        },
      };
    }

    function applyConversationRevert(entry, mode) {
      if (CHAT.busy || !entry || !window.RebotChatContext) return;
      const idx = CHAT.uiLog.indexOf(entry);
      if (idx < 0) return;
      const res = window.RebotChatContext.revertConversation(CHAT.history, CHAT.uiLog, idx, mode);
      CHAT.history = res.history;
      CHAT.promptTokens = 0;
      CHAT.usageAnchor = null;
      if (res.resetCompaction) {
        CHAT.contextNote = "";
        CHAT.progressState = window.RebotChatContext.createProgressState();
      }
      rebuildChatLogFromUiLog(res.uiLog);
      if (res.restoredPrompt && chatText) {
        chatText.value = res.restoredPrompt;
        saveDraftNow();
        chatText.focus();
      }
      RebotTrace.trace("chat_revert", {
        mode: mode,
        remaining_messages: CHAT.history.length,
        remaining_ui: CHAT.uiLog.length,
      });
      if (!CHAT.history.length && !CHAT.uiLog.length) {
        try {
          localStorage.setItem(CHAT_ACTIVE_SESSION_KEY, CHAT_CLEARED_SENTINEL);
          localStorage.removeItem(CHAT_SESSION_PREFIX + CHAT.sessionId);
          localStorage.removeItem(CHAT_STORAGE_KEY);
        } catch (_e) {}
        const idx = readSessionIndex().filter((item) => item.sessionId !== CHAT.sessionId);
        writeSessionIndex(idx);
        renderSessionPicker();
        if (!res.restoredPrompt) clearDraft(CHAT.sessionId);
      } else {
        saveChatNow();
      }
      updateSendButton();
      renderContextMeter();
    }

    function resetChatSession() {
      if (CHAT.busy) return;
      clearDraft(CHAT.sessionId);
      CHAT.sessionId = newSessionId();
      CHAT.history = [];
      CHAT.uiLog = [];
      CHAT.steerQueue = [];
      CHAT.promptTokens = 0;
      CHAT.usageAnchor = null;
      CHAT.contextNote = "";
      CHAT.progressState = window.RebotChatContext
        ? window.RebotChatContext.createProgressState()
        : { completed: [], unresolvedFailures: [] };
      chatLog.innerHTML = "";
      if (chatText) chatText.value = "";
      renderSteerQueue();
      try {
        localStorage.setItem(CHAT_ACTIVE_SESSION_KEY, CHAT_CLEARED_SENTINEL);
        localStorage.removeItem(CHAT_STORAGE_KEY);
      } catch (_err) {}
      RebotTrace.init({ session: CHAT.sessionId, token: () => state.token });
      RebotTrace.trace("session_start", { page: location.pathname, reset: true });
      updateSendButton();
      renderContextMeter();
      renderSessionPicker();
      if (chatText) chatText.focus();
    }

    function formatTokenCount(n) {
      const num = Math.max(0, Math.round(Number(n) || 0));
      if (num >= 10000) return (num / 1000).toFixed(1) + "k";
      return num.toLocaleString();
    }

    let _ctxBaseCache = null;

    function renderContextMeter(streamingChars) {
      if (!chatCtxBar || !chatCtxLabel || !chatCtxFill || !window.RebotChatContext) return;
      const overhead = systemPrompt().length + agentToolsChars();
      const hist = CHAT.history;
      const lastMsg = hist.length ? hist[hist.length - 1] : null;
      let precomputed = null;
      if (streamingChars && _ctxBaseCache
          && _ctxBaseCache.hist === hist
          && _ctxBaseCache.len === hist.length
          && _ctxBaseCache.lastMsg === lastMsg
          && _ctxBaseCache.overhead === overhead) {
        precomputed = _ctxBaseCache.pre;
      }
      const usage = window.RebotChatContext.computeContextUsage(hist, {
        overheadChars: overhead,
        contextTokens: CHAT.contextTokens,
        maxTokens: CHAT.maxTokens,
        fallbackContextTokens: CHAT.fallbackContextTokens,
        promptTokens: CHAT.promptTokens,
        usageAnchor: CHAT.usageAnchor,
        streamingChars: streamingChars || 0,
        hasCompaction: Boolean(CHAT.contextNote),
        precomputed: precomputed,
      });
      if (!precomputed) {
        _ctxBaseCache = {
          hist: hist,
          len: hist.length,
          lastMsg: lastMsg,
          overhead: overhead,
          pre: { estimatedTokens: usage.estimatedTokens, frames: usage.frames },
        };
      }
      chatCtxBar.classList.toggle("warn", usage.level === "warn");
      chatCtxBar.classList.toggle("high", usage.level === "high");
      chatCtxFill.style.width = usage.percentExact + "%";
      const prefix = usage.reportedTokens > 0 ? "" : "~";
      const frameNote = usage.frames > 0
        ? " · " + usage.frames + " frame" + (usage.frames === 1 ? "" : "s")
        : "";
      const pctStr = (usage.percentExact > 0 && usage.percentExact < 10)
        ? usage.percentExact.toFixed(1) + "%"
        : usage.percent + "%";
      if (!chatCtxLabel._pctEl || !chatCtxLabel._pctEl.isConnected) {
        chatCtxLabel.innerHTML = "";
        const pctEl = document.createElement("span");
        pctEl.className = "chat-ctx-pct";
        const detail = document.createTextNode("");
        chatCtxLabel.append(pctEl, detail);
        chatCtxLabel._pctEl = pctEl;
        chatCtxLabel._detailNode = detail;
      }
      chatCtxLabel._pctEl.textContent = "Context " + pctStr;
      chatCtxLabel._detailNode.nodeValue = " · " + (usage.usedTokens ? prefix : "")
        + formatTokenCount(usage.usedTokens) + " / " + formatTokenCount(usage.budgetTokens)
        + " tok" + frameNote;
      if (chatCtxPill) chatCtxPill.hidden = !usage.compacted;
      if (chatCompactBtn) chatCompactBtn.disabled = CHAT.busy || !CHAT.history.length;
      chatCtxBar.title = "Prompt usage: " + usage.usedTokens + " / " + usage.budgetTokens
        + " tokens (" + pctStr + " of prompt budget; window " + usage.contextLimit
        + (usage.isFallbackBudget ? " fallback" : "") + ", output reserve " + usage.reserveTokens
        + (usage.reportedTokens ? (", last server usage " + usage.reportedTokens + " tok") : "")
        + "). Messages: " + usage.messages + ", frames: " + usage.frames
        + ". Auto-compacts at 85%.";
    }

    let _agentToolsChars = -1;
    function agentToolsChars() {
      if (_agentToolsChars < 0) _agentToolsChars = JSON.stringify(getAgentTools()).length;
      return _agentToolsChars;
    }

    function estimateTokens(messages) {
      if (!window.RebotChatContext) return 0;
      const overhead = systemPrompt().length + agentToolsChars();
      return window.RebotChatContext.estimateTokens(messages, overhead);
    }

    function compactHistory(targetTokens, reason) {
      if (!window.RebotChatContext) return { changed: false };
      const overhead = systemPrompt().length + agentToolsChars();
      const res = window.RebotChatContext.compactHistory(CHAT.history, {
        targetTokens: targetTokens,
        overheadChars: overhead,
        maxMessages: CHAT.hardMessageCap,
        keepRecentFrames: 2,
        keepRecentToolTurns: 4,
        progressState: CHAT.progressState,
        summariseResult: summariseResult,
      });
      if (res.changed) {
        CHAT.promptTokens = 0;
        CHAT.usageAnchor = null;
        RebotTrace.trace("compaction", {
          dropped_messages: res.droppedMessages,
          dropped_frames: res.droppedFrames,
          shrunk_tools: res.shrunkTools,
          folded_units: res.foldedUnits,
          tier: res.tier,
          reason: reason || "context_tokens",
        });
      }
      if (res.droppedMessages > 0 || res.foldedUnits > 0) {
        CHAT.contextNote = res.contextNote;
        pushChat("meta", "context compacted (tier " + res.tier + "): dropped "
          + res.droppedMessages + " message(s)"
          + (res.shrunkTools ? ", shrunk " + res.shrunkTools + " tool result(s)" : ""));
      }
      if (res.changed) {
        scheduleSaveChat();
        renderContextMeter();
      }
      return res.changed;
    }

    function prepareContext() {
      const ctxLimit = CHAT.contextTokens > 0 ? CHAT.contextTokens : CHAT.fallbackContextTokens;
      const reserve = CHAT.maxTokens > 0 ? CHAT.maxTokens : 2048;
      const promptBudget = Math.max(1024, ctxLimit - reserve - 256);
      const overhead = systemPrompt().length + agentToolsChars();
      const current = window.RebotChatContext
        ? window.RebotChatContext.computeContextUsage(CHAT.history, {
          overheadChars: overhead,
          contextTokens: CHAT.contextTokens,
          maxTokens: CHAT.maxTokens,
          fallbackContextTokens: CHAT.fallbackContextTokens,
          promptTokens: CHAT.promptTokens,
          usageAnchor: CHAT.usageAnchor,
        }).usedTokens
        : Math.max(estimateTokens(CHAT.history), CHAT.promptTokens || 0);
      if (current > promptBudget * 0.85 || CHAT.history.length > CHAT.hardMessageCap) {
        compactHistory(promptBudget * 0.65, "context_budget");
      }
    }

    // The one button is two controls: an up arrow that sends, a square that stops
    // the model and lets the next message through.
    const ICON_SEND = '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" '
      + 'stroke="currentColor" stroke-width="2.2" stroke-linecap="round" '
      + 'stroke-linejoin="round" aria-hidden="true"><path d="M12 19V5"/>'
      + '<path d="M6 11l6-6 6 6"/></svg>';
    const ICON_STOP = '<svg viewBox="0 0 24 24" width="16" height="16" fill="currentColor" '
      + 'aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="2"/></svg>';

    function attachMessageActions(line, entry) {
      if (!line || !entry) return;
      const kind = entry.kind;
      if (kind !== "user" && kind !== "agent" && kind !== "error" && kind !== "meta") return;
      const acts = document.createElement("span");
      acts.className = "msg-acts";
      if (kind === "user") {
        const rev = document.createElement("button");
        rev.type = "button";
        rev.textContent = "↺";
        rev.title = "Revert to before this message (moves prompt back to input)";
        rev.setAttribute("aria-label", "Revert to before this message");
        rev.addEventListener("click", () => applyConversationRevert(entry, "rewind_before"));
        const del = document.createElement("button");
        del.type = "button";
        del.className = "del";
        del.textContent = "×";
        del.title = "Remove this turn from conversation";
        del.setAttribute("aria-label", "Remove this turn");
        del.addEventListener("click", () => applyConversationRevert(entry, "drop_turn"));
        acts.append(rev, del);
      } else if (kind === "agent") {
        const rev = document.createElement("button");
        rev.type = "button";
        rev.textContent = "↺";
        rev.title = "Revert conversation to after this reply";
        rev.setAttribute("aria-label", "Revert conversation to after this reply");
        rev.addEventListener("click", () => applyConversationRevert(entry, "rewind_after"));
        acts.appendChild(rev);
      } else {
        const del = document.createElement("button");
        del.type = "button";
        del.className = "del";
        del.textContent = "×";
        del.title = "Dismiss message";
        del.setAttribute("aria-label", "Dismiss message");
        del.addEventListener("click", () => applyConversationRevert(entry, "drop_turn"));
        acts.appendChild(del);
      }
      line.appendChild(acts);
    }

    function pushChat(kind, text, restoredEntry) {
      const line = document.createElement("div");
      line.className = "msg " + kind;
      const when = document.createElement("time");
      const stamp = (restoredEntry && restoredEntry.timeIso) ? new Date(restoredEntry.timeIso) : new Date();
      const validDate = Number.isNaN(stamp.getTime()) ? new Date() : stamp;
      when.dateTime = validDate.toISOString();
      when.textContent = validDate.toLocaleTimeString([], { hour12: false });
      const body = document.createElement("span");
      body.className = "text";
      body.textContent = text;
      line._bodyEl = body;
      line.append(when, body);
      (chatRestoreFragment || chatLog).appendChild(line);
      if (!chatRestoring) chatLog.scrollTop = chatLog.scrollHeight;
      if (kind !== "thinking") {
        const entry = restoredEntry
          ? Object.assign({}, restoredEntry, { kind: kind, text: String(text || ""), timeIso: when.dateTime })
          : { kind: kind, text: String(text || ""), timeIso: when.dateTime };
        CHAT.uiLog.push(entry);
        if (CHAT.uiLog.length > 200) {
          const evicted = CHAT.uiLog.splice(0, CHAT.uiLog.length - 200);
          pruneEvictedChatNodes(evicted);
        }
        line._uiEntry = entry;
        attachMessageActions(line, entry);
        if (!chatRestoring) {
          scheduleSaveChat();
          updateSendButton();
        }
      }
      return line;
    }

    function pruneEvictedChatNodes(evicted) {
      if (!chatLog || !Array.isArray(evicted) || !evicted.length) return;
      const set = new Set(evicted);
      let node = chatLog.firstElementChild;
      while (node && set.size) {
        const next = node.nextElementSibling;
        if (node._uiEntry && set.has(node._uiEntry)) {
          set.delete(node._uiEntry);
          node.remove();
        }
        node = next;
      }
    }

    function removeChatLine(line) {
      if (!line) return;
      if (line._uiEntry) {
        const idx = CHAT.uiLog.indexOf(line._uiEntry);
        if (idx >= 0) {
          CHAT.uiLog.splice(idx, 1);
          scheduleSaveChat();
        }
        line._uiEntry = null;
      }
      line.remove();
    }

    // Thumbs up/down beside a task's final agent reply. "Good" records the verdict
    // at once; "Bad" offers an optional note first, so a failure can say what went
    // wrong while the engineer still remembers. One feedback event per task.
    function addFeedback(line, execId, defaultSkillName, restoredState) {
      if (!line || line.querySelector(".feedback")) return;
      if (line._uiEntry) {
        if (execId) line._uiEntry.execId = String(execId);
        if (defaultSkillName) line._uiEntry.defaultSkillName = String(defaultSkillName).slice(0, 80);
        scheduleSaveChat();
      }
      const body = line._bodyEl || line.querySelector(".text") || line;
      const row = document.createElement("div");
      row.className = "feedback";
      const good = document.createElement("button");
      good.type = "button";
      good.textContent = "Good";
      good.setAttribute("aria-label", "This reply was good");
      const bad = document.createElement("button");
      bad.type = "button";
      bad.textContent = "Bad";
      bad.setAttribute("aria-label", "This reply was bad");
      row.append(good, bad);
      if (execId) {
        const saveBtn = document.createElement("button");
        saveBtn.type = "button";
        saveBtn.className = "save-pill";
        if (restoredState && restoredState.skillSaved) {
          saveBtn.textContent = "Saved ✓";
          saveBtn.classList.add("saved");
          saveBtn.disabled = true;
        } else {
          saveBtn.textContent = "Save skill";
        }
        saveBtn.title = "Save execution " + execId + " to Library for replay & composition";
        saveBtn.addEventListener("click", () => {
          if (saveBtn.disabled || row.querySelector("input.save-name")) return;
          const input = document.createElement("input");
          input.type = "text";
          input.className = "save-name";
          input.value = String(defaultSkillName || "").slice(0, 60);
          input.placeholder = "skill name (Enter to save)";
          row.appendChild(input);
          const commit = async () => {
            const nm = input.value.trim();
            if (!nm) { input.remove(); return; }
            input.disabled = true;
            try {
              await saveExecutionAsSkill(execId, nm);
              saveBtn.textContent = "Saved ✓";
              saveBtn.classList.add("saved");
              saveBtn.disabled = true;
              if (line._uiEntry) {
                line._uiEntry.skillSaved = true;
                scheduleSaveChat();
              }
              input.remove();
            } catch (err) {
              input.disabled = false;
              pushChat("error", "save skill failed: " + err.message);
            }
          };
          input.addEventListener("keydown", (event) => {
            if (event.key === "Enter") { event.preventDefault(); commit(); }
            else if (event.key === "Escape") { input.remove(); }
          });
          input.focus();
          input.select();
        });
        row.appendChild(saveBtn);
      }
      body.appendChild(row);
      let settled = false;
      function applySettled(verdict, chosen) {
        settled = true;
        good.disabled = true;
        bad.disabled = true;
        chosen.classList.add("chosen");
        if (verdict === "fail") chosen.classList.add("bad");
      }
      if (restoredState && restoredState.verdict === "ok") {
        applySettled("ok", good);
      } else if (restoredState && restoredState.verdict === "fail") {
        applySettled("fail", bad);
      }
      function done(verdict, note, chosen) {
        if (settled) return;
        applySettled(verdict, chosen);
        const input = row.querySelector("input.feedback-note");
        if (input) input.remove();
        if (line._uiEntry) {
          line._uiEntry.feedbackVerdict = verdict;
          scheduleSaveChat();
        }
        RebotTrace.trace("feedback", note ? { verdict: verdict, note: note } : { verdict: verdict });
      }
      good.addEventListener("click", () => done("ok", "", good));
      bad.addEventListener("click", () => {
        if (row.querySelector("input.feedback-note")) return;
        const input = document.createElement("input");
        input.type = "text";
        input.className = "feedback-note";
        input.placeholder = "what went wrong? (optional, Enter to save)";
        input.setAttribute("aria-label", "Optional note about the bad reply");
        row.appendChild(input);
        const commit = () => done("fail", input.value.trim(), bad);
        input.addEventListener("change", commit);
        input.addEventListener("keydown", (event) => {
          if (event.key === "Enter") { event.preventDefault(); commit(); }
        });
        input.focus();
      });
    }

    // The model's chain of thought is kept out of the answer bubble and collapsed
    // by default: it is useful when a tool call looks wrong, but it is not what the
    // arm does. The endpoint has to return `reasoning_content`/`reasoning` for this
    // to have anything to show.
    function pushReasoning(text, turn, restoredEntry) {
      const line = document.createElement("div");
      line.className = "msg reasoning";
      const details = document.createElement("details");
      const summary = document.createElement("summary");
      const body = document.createElement("div");
      body.className = "text";
      details.append(summary, body);
      line.appendChild(details);
      line._summaryEl = summary;
      line._bodyEl = body;
      (chatRestoreFragment || chatLog).appendChild(line);
      const entry = restoredEntry
        ? Object.assign({}, restoredEntry, { kind: "reasoning", text: String(text || ""), turn: turn || 1 })
        : { kind: "reasoning", text: String(text || ""), turn: turn || 1 };
      CHAT.uiLog.push(entry);
      if (CHAT.uiLog.length > 200) pruneEvictedChatNodes(CHAT.uiLog.splice(0, CHAT.uiLog.length - 200));
      line._uiEntry = entry;
      if (text) updateReasoning(line, text, turn, chatRestoring);
      return line;
    }

    // The block grows while the model is thinking; the summary carries the size so
    // the transcript stays readable after it is collapsed.
    function updateReasoning(line, text, turn, skipScroll) {
      if (!line) return;
      const str = String(text || "");
      if (line._uiEntry) {
        line._uiEntry.text = str;
        if (turn) line._uiEntry.turn = turn;
        if (!CHAT.busy) scheduleSaveChat();
      }
      const wasNearBottom = !skipScroll
        && (chatLog.scrollTop + chatLog.clientHeight >= chatLog.scrollHeight - 40);
      const summary = line._summaryEl || line.querySelector("summary");
      const body = line._bodyEl || line.querySelector(".text");
      if (summary) {
        summary.textContent = "Reasoning · turn " + turn + " · " + str.length
          + " chars";
      }
      if (body) body.textContent = str;
      if (wasNearBottom) {
        chatLog.scrollTop = chatLog.scrollHeight;
      }
    }

    // A tool line is rewritten in place when its result arrives, so the timestamp
    // has to survive: only the text changes.
    function setChatText(line, text, skipScroll) {
      if (line && line._uiEntry) {
        line._uiEntry.text = String(text || "");
        if (!CHAT.busy) scheduleSaveChat();
      }
      const wasNearBottom = !skipScroll
        && (chatLog.scrollTop + chatLog.clientHeight >= chatLog.scrollHeight - 40);
      const body = line && (line._bodyEl || line.querySelector(".text"));
      if (body) body.textContent = text;
      else if (line) line.textContent = text;
      if (wasNearBottom) {
        chatLog.scrollTop = chatLog.scrollHeight;
      }
    }

    function updateSendButton() {
      const busy = CHAT.busy;
      const hasDraft = Boolean(chatText && chatText.value.trim());
      const nextIcon = busy ? "stop" : "send";
      chatSend.classList.toggle("stop", busy);
      if (chatSend.dataset.iconState !== nextIcon) {
        chatSend.innerHTML = busy ? ICON_STOP : ICON_SEND;
        chatSend.dataset.iconState = nextIcon;
      }
      chatSend.title = busy ? "Stop the agent" : "Send";
      chatSend.setAttribute("aria-label", chatSend.title);
      chatSend.disabled = busy ? !CHAT.ready : (!CHAT.ready || !hasDraft);
      // Keep chatText enabled while busy so operators can queue mid-run steering notes!
      chatText.disabled = !CHAT.ready;
      chatText.placeholder = busy
        ? "Queue a steering note for the next step… (Enter to queue)"
        : "Message agent, /command, or @skill";
      if (chatQueueBtn) {
        chatQueueBtn.hidden = !busy;
        chatQueueBtn.disabled = !busy || !hasDraft;
      }
      if (chatNewBtn) {
        const hasChat = Boolean(CHAT.history.length || CHAT.uiLog.length || hasDraft);
        chatNewBtn.disabled = busy || !hasChat;
      }
      if (chatCompactBtn) {
        chatCompactBtn.disabled = busy || !CHAT.history.length;
      }
      if (chatSessionSelect) {
        chatSessionSelect.disabled = busy;
      }
    }

    function setChatBusy(busy) {
      CHAT.busy = Boolean(busy);
      if (chatLog) chatLog.classList.toggle("busy", CHAT.busy);
      updateSendButton();
    }

    // The host owns whether there is a model at all; all this page shows is its name.
    let _lastAgentSig = "";
    function renderAgent() {
      const agent = state.health && state.health.agent;
      const ready = Boolean(agent && agent.configured);
      const label = ready ? String(agent.model || "model") : "no model: set REBOT_LLM_URL";
      const sig = (ready ? "1" : "0") + "|" + label + "|" + CHAT.contextTokens + "|" + CHAT.maxTokens;
      if (sig === _lastAgentSig) return;
      _lastAgentSig = sig;
      CHAT.ready = ready;
      chatModel.textContent = label;
      setChatBusy(CHAT.busy);
      renderContextMeter();
    }

    function summariseCall(name, args) {
      const keys = Object.keys(args || {}).slice(0, 4);
      const parts = keys.map((key) => {
        const value = args[key];
        return key + "=" + (typeof value === "number" ? round3(value) : oneLine(JSON.stringify(value), 24));
      });
      return name + "(" + parts.join(", ") + ")";
    }

    function summariseResult(result) {
      if (!result) return "no result";
      if (result.ok === false) return "error: " + oneLine(result.error || "failed", 160);
      if (result.executed === true) {
        if (result.effect && result.effect.status) {
          return "done, the arm moved · effect " + result.effect.status
            + (result.effect.reason ? " (" + result.effect.reason + ")" : "");
        }
        return "done, the arm moved";
      }
      if (result.found === true && Array.isArray(result.lower_third_uv)) {
        let text = "lower3rd (" + result.lower_third_uv.join(", ") + ")";
        if (Number.isFinite(result.object_height_mm)) text += " · h=" + result.object_height_mm + "mm";
        if (Number.isFinite(result.minor_width_mm)) text += " · w=" + result.minor_width_mm + "mm";
        if (Number.isFinite(result.grasp_yaw_deg)) text += " · yaw=" + result.grasp_yaw_deg + "°";
        if (result.ambiguous) text += " · ambiguous";
        return text;
      }
      if (result.found === false) return "no object found (" + (result.reason || "miss") + ")";
      if (Array.isArray(result.tip_m)) {
        let text = "tip [" + result.tip_m.join(", ") + "] m";
        if (result.inside_band === false) {
          text += ", outside band" + (result.reason ? " (" + result.reason + ")" : "");
          if (Number.isFinite(result.suggested_height_m)) {
            text += " · try h=" + result.suggested_height_m + " m";
          }
        }
        return text;
      }
      if (result.count !== undefined) return result.count + " queued";
      if (result.note) return oneLine(result.note, 100);
      return "ok";
    }

    function makeAgentError(message, meta) {
      const err = new Error(message || "the model stream failed");
      if (meta && typeof meta === "object") {
        err.retryable = Boolean(meta.retryable);
        err.reason = meta.reason || "";
        err.finishReason = meta.finish_reason || "";
      }
      return err;
    }

    async function postAgent(signal, onEvent, options) {
      const opts = options || {};
      prepareContext();
      const systemText = opts.retryNote
        ? systemPrompt() + "\n\n[Retry note: " + opts.retryNote + "]"
        : systemPrompt();
      const body = {
        messages: [{ role: "system", content: systemText }].concat(CHAT.history),
        tools: getAgentTools(),
        stream: true,
      };
      if (opts.disableThinking || !CHAT.thinkingEnabled) body.disable_thinking = true;
      if (opts.maxTokensBump) body.max_tokens_bump = true;
      const response = await api("/agent", {
        method: "POST",
        signal: signal,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!response.ok) {
        const data = await response.json().catch(() => ({}));
        throw makeAgentError((data && data.error) || ("the agent failed: " + response.status), data);
      }

      // A server that does not stream (or a proxy that buffered the response) is
      // still usable: the JSON path carries the same message, just all at once.
      const contentType = response.headers.get("Content-Type") || "";
      if (!contentType.includes("text/event-stream") || !response.body) {
        const data = await response.json().catch(() => ({}));
        if (!data.ok) throw makeAgentError(data.error || "the agent answered without JSON", data);
        return {
          message: data.message || {},
          finish_reason: data.finish_reason || "",
          complete: data.complete !== false,
          usage: data.usage || {},
        };
      }
      if (!window.RebotStream) throw new Error("the stream parser is not loaded");

      let final = null;
      await window.RebotStream.readResponse(response, (event) => {
        if (event.event === "reasoning" && event.data && event.data.text) {
          onEvent("reasoning", event.data.text);
        } else if (event.event === "content" && event.data && event.data.text) {
          onEvent("content", event.data.text);
        } else if (event.event === "done" && event.data && event.data.message) {
          final = event.data;
        } else if (event.event === "error") {
          throw makeAgentError((event.data && event.data.error) || "the model stream failed",
            event.data);
        }
      });
      if (!final) {
        throw makeAgentError("the model stream ended without a final message",
          { retryable: true, reason: "stream_incomplete" });
      }
      return {
        message: final.message,
        finish_reason: final.finish_reason || "",
        complete: final.complete !== false,
        usage: final.usage || {},
      };
    }

    function isAbort(error) {
      return Boolean(error) && (error.name === "AbortError"
        || /abort/i.test(String(error.message || "")));
    }

    function retryPlanFor(reason) {
      switch (reason) {
        case "length_in_reasoning":
        case "length_in_tool_call":
        case "repetition_loop":
          return {
            disableThinking: true,
            maxTokensBump: true,
            label: reason === "repetition_loop" ? "reasoning loop detected" : "hit output token limit",
            retryNote: "Your previous response was cut off before emitting a tool call or reply. "
              + "Respond directly without long reasoning: either emit the next tool call now or "
              + "give a concise 1-2 sentence reply.",
          };
        case "malformed_tool_call":
          return {
            disableThinking: true,
            maxTokensBump: false,
            label: "invalid tool call JSON",
            retryNote: "Your previous tool call had invalid JSON arguments. Emit a single valid "
              + "JSON object matching the tool schema.",
          };
        case "context_overflow":
          return {
            disableThinking: false,
            maxTokensBump: false,
            compact: true,
            label: "context window exceeded",
            retryNote: "Earlier turns were compacted to fit the context window. Continue from the "
              + "latest frame and messages.",
          };
        default:
          return {
            disableThinking: true,
            maxTokensBump: false,
            label: reason === "stream_incomplete" ? "stream ended early" : "empty model turn",
            retryNote: "Your previous turn produced no text or tool call. Either call the next tool "
              + "now or reply concisely to the user.",
          };
      }
    }

    const READ_ONLY_TOOLS = new Set(["rig", "pixel_to_arm", "arm_to_pixel", "triangulate_pixel"]);

    async function runAgent() {
      CHAT.abort = new AbortController();
      const signal = CHAT.abort.signal;
      setChatBusy(true);
      let phaseTracker = null;
      let consecutiveRetryTurns = 0;
      let consecutiveExecFailures = 0;
      let lastReadSig = "";
      let lastExecId = null;
      let step = 0;
      let trippedReason = "";
      const activePromptMsg = CHAT.history.slice().reverse().find((m) =>
        window.RebotChatContext ? window.RebotChatContext.isRealUserTurn(m) : (m && m.role === "user")
      );
      const activePromptText = activePromptMsg
        ? (typeof activePromptMsg.content === "string"
          ? activePromptMsg.content
          : (Array.isArray(activePromptMsg.content)
            ? ((activePromptMsg.content.find((p) => p && p.type === "text") || {}).text || "")
            : ""))
        : "";
      const MAX_STEP_RETRIES = 2;
      const MAX_CONSECUTIVE_RETRY_TURNS = 4;
      // Last-resort physical-execution backstop only: tracks consecutive failed
      // move_arm(execute=true) turns and resets to 0 on any successful physical move,
      // ignoring read-only/planning calls and never accumulating resolved failures.
      const MAX_CONSECUTIVE_EXEC_FAILURES = 8;
      try {
        for (step = 0; ; step += 1) {
          if (signal.aborted) break;
          let turn = null;
          let draft = null;
          let retryOpts = {};
          let turnHadRetry = false;
          for (let attempt = 0; attempt <= MAX_STEP_RETRIES; attempt += 1) {
            if (signal.aborted) break;
            draft = {
              reasoning: "",
              content: "",
              reasoningLine: null,
              contentLine: null,
              reasoningNode: null,
              reasoningRendered: 0,
              contentNode: null,
              contentRendered: "",
            };
            const streamStarted = performance.now();
            let streamedChars = 0;
            let lastMeterUpdate = 0;
            // Live phase & performance status indicator (elapsed time, reasoning/streaming tok/s).
            const tLine = pushChat("thinking",
              attempt > 0 ? "Retrying turn (concise mode)…" : "Waiting for model…");
            phaseTracker = createPhaseTracker(tLine,
              attempt > 0 ? "Retrying turn (concise mode)…" : "Waiting for model…");
            activePhaseSetter = (msg) => { if (phaseTracker) phaseTracker.set(msg, true); };
            let streamRaf = 0;
            let reasoningDirty = false;
            let contentDirty = false;
            const flushStream = () => {
              streamRaf = 0;
              const wasNearBottom = chatLog.scrollTop + chatLog.clientHeight >= chatLog.scrollHeight - 40;
              let touched = false;
              if (reasoningDirty) {
                reasoningDirty = false;
                if (!draft.reasoningLine) {
                  draft.reasoningLine = pushReasoning("", step + 1);
                  const body = draft.reasoningLine._bodyEl || draft.reasoningLine.querySelector(".text");
                  if (body) {
                    body.textContent = "";
                    draft.reasoningNode = document.createTextNode("");
                    body.appendChild(draft.reasoningNode);
                  }
                }
                if (draft.reasoningNode && draft.reasoning.length >= draft.reasoningRendered) {
                  const delta = draft.reasoning.slice(draft.reasoningRendered);
                  if (delta) draft.reasoningNode.appendData(delta);
                  draft.reasoningRendered = draft.reasoning.length;
                  if (draft.reasoningLine._uiEntry) {
                    draft.reasoningLine._uiEntry.text = draft.reasoning;
                    draft.reasoningLine._uiEntry.turn = step + 1;
                  }
                  const summary = draft.reasoningLine._summaryEl || draft.reasoningLine.querySelector("summary");
                  if (summary) summary.textContent = "Reasoning · turn " + (step + 1) + " · " + draft.reasoning.length + " chars";
                } else {
                  updateReasoning(draft.reasoningLine, draft.reasoning, step + 1, true);
                  draft.reasoningRendered = draft.reasoning.length;
                }
                touched = true;
              }
              if (contentDirty) {
                contentDirty = false;
                const trimmed = draft.content.trimStart();
                if (trimmed) {
                  if (!draft.contentLine) {
                    draft.contentLine = pushChat("agent", "");
                    const body = draft.contentLine._bodyEl || draft.contentLine.querySelector(".text");
                    if (body) {
                      body.textContent = "";
                      draft.contentNode = document.createTextNode("");
                      body.appendChild(draft.contentNode);
                    }
                  }
                  if (draft.contentNode && trimmed.startsWith(draft.contentRendered)) {
                    const delta = trimmed.slice(draft.contentRendered.length);
                    if (delta) draft.contentNode.appendData(delta);
                    draft.contentRendered = trimmed;
                    if (draft.contentLine._uiEntry) draft.contentLine._uiEntry.text = trimmed;
                  } else {
                    setChatText(draft.contentLine, trimmed, true);
                    draft.contentNode = null;
                    draft.contentRendered = trimmed;
                  }
                  touched = true;
                }
              }
              if (touched && wasNearBottom) {
                chatLog.scrollTop = chatLog.scrollHeight;
              }
            };
            const scheduleStreamFlush = () => {
              if (!streamRaf) streamRaf = requestAnimationFrame(flushStream);
            };
            try {
              turn = await postAgent(signal, (kind, text) => {
                streamedChars += String(text || "").length;
                const nowMs = performance.now();
                const dtSec = Math.max(0.1, (nowMs - streamStarted) / 1000);
                const approxTokSec = Math.round((streamedChars / 3.5) / dtSec);
                if (nowMs - lastMeterUpdate >= 180) {
                  lastMeterUpdate = nowMs;
                  renderContextMeter(streamedChars);
                }
                if (kind === "reasoning") {
                  draft.reasoning += text;
                  reasoningDirty = true;
                  scheduleStreamFlush();
                  if (phaseTracker) {
                    phaseTracker.set("Reasoning… " + draft.reasoning.length + " chars · ~" + approxTokSec + " tok/s");
                  }
                } else if (kind === "content") {
                  draft.content += text;
                  if (phaseTracker) {
                    phaseTracker.set("Streaming… ~" + approxTokSec + " tok/s");
                  }
                  // Do not render an empty/whitespace-only agent bubble while
                  // tokens after </think> are still just leading newlines.
                  if (draft.content.trim()) {
                    contentDirty = true;
                    scheduleStreamFlush();
                  }
                }
              }, retryOpts);
              if (streamRaf) { cancelAnimationFrame(streamRaf); streamRaf = 0; }
              flushStream();
            } catch (error) {
              if (streamRaf) { cancelAnimationFrame(streamRaf); streamRaf = 0; }
              if (phaseTracker) {
                phaseTracker.stop();
                phaseTracker = null;
              }
              activePhaseSetter = null;
              if (isAbort(error)) throw error;
              if (error && error.retryable && attempt < MAX_STEP_RETRIES
                  && consecutiveRetryTurns < MAX_CONSECUTIVE_RETRY_TURNS) {
                // Drop orphaned reasoning / partial bubbles from the failed attempt
                // so the chat never shows a dangling reasoning-only block.
                if (draft.reasoningLine) removeChatLine(draft.reasoningLine);
                if (draft.contentLine) removeChatLine(draft.contentLine);
                if (!turnHadRetry) {
                  consecutiveRetryTurns += 1;
                  turnHadRetry = true;
                }
                const plan = retryPlanFor(error.reason);
                RebotTrace.trace("turn_retry", {
                  step: step + 1, attempt: attempt + 1, reason: error.reason || "error",
                  disable_thinking: Boolean(plan.disableThinking),
                });
                if (plan.compact) {
                  const target = Math.max(1024, Math.floor((CHAT.promptTokens || 4096) * 0.5));
                  if (!compactHistory(target, "context_overflow")) throw error;
                }
                pushChat("meta", "retrying turn " + (step + 1) + " (" + plan.label + ")…");
                retryOpts = plan;
                continue;
              }
              // Even when retries are exhausted, drop an empty content bubble and
              // surface the clear error below.
              if (draft.contentLine && !draft.content.trim()) removeChatLine(draft.contentLine);
              throw error;
            }
            if (phaseTracker) {
              phaseTracker.stop();
              phaseTracker = null;
            }
            activePhaseSetter = null;
            // Check for a client-side truncated or malformed tool call before
            // accepting the turn; if retryable, loop cleanly without touching history.
            const msg = turn.message || {};
            const calls = Array.isArray(msg.tool_calls) ? msg.tool_calls : [];
            let badCall = "";
            for (const call of calls) {
              try {
                parseToolArgs(call.function && call.function.arguments);
              } catch (error) {
                badCall = error.message;
                break;
              }
            }
            const trimmedContent = String(msg.content || draft.content || "").trim();
            const clientRetryReason = badCall
              ? (turn.finish_reason === "length" ? "length_in_tool_call" : "malformed_tool_call")
              : (!trimmedContent && !calls.length)
                ? (turn.finish_reason === "length" ? "length_in_reasoning" : "empty_turn")
                : "";
            if (clientRetryReason && attempt < MAX_STEP_RETRIES
                && consecutiveRetryTurns < MAX_CONSECUTIVE_RETRY_TURNS) {
              if (draft.reasoningLine) removeChatLine(draft.reasoningLine);
              if (draft.contentLine) removeChatLine(draft.contentLine);
              if (!turnHadRetry) {
                consecutiveRetryTurns += 1;
                turnHadRetry = true;
              }
              const plan = retryPlanFor(clientRetryReason);
              RebotTrace.trace("turn_retry", {
                step: step + 1, attempt: attempt + 1, reason: clientRetryReason,
                disable_thinking: Boolean(plan.disableThinking),
              });
              pushChat("meta", "retrying turn " + (step + 1) + " (" + plan.label + ")…");
              retryOpts = plan;
              turn = null;
              continue;
            }
            if (badCall) {
              if (draft.contentLine && !trimmedContent) removeChatLine(draft.contentLine);
              pushChat("error", "the model's tool call was incomplete (" + badCall
                + "); nothing was run. Retry, or raise REBOT_LLM_MAX_TOKENS.");
              return;
            }
            if (!turnHadRetry) consecutiveRetryTurns = 0;
            break;
          }
          if (signal.aborted || !turn) break;
          const message = turn.message || {};
          if (turn.usage && Number.isFinite(Number(turn.usage.prompt_tokens))) {
            CHAT.promptTokens = Number(turn.usage.prompt_tokens);
            renderContextMeter();
          }
          const finalReasoning = message.reasoning || "";
          const finalContent = String(message.content || "").trim();
          // A provider that sends everything only in `done`, or a non-streamed
          // fallback, still gets a block; a streamed turn already rendered it.
          if (finalReasoning && finalReasoning !== draft.reasoning) {
            if (!draft.reasoningLine) draft.reasoningLine = pushReasoning("", step + 1);
            updateReasoning(draft.reasoningLine, finalReasoning, step + 1);
          }
          if (finalContent) {
            if (!draft.contentLine) draft.contentLine = pushChat("agent", "");
            setChatText(draft.contentLine, finalContent);
          } else if (draft.contentLine) {
            // Server stripped a recovered leaked tool call from content, or content
            // was whitespace-only: drop the empty/stale bubble cleanly.
            removeChatLine(draft.contentLine);
            draft.contentLine = null;
          }
          if (turn.finish_reason === "length") {
            RebotTrace.trace("turn_truncated", { finish_reason: turn.finish_reason });
            pushChat("error", "the model hit its output limit; the reply above may be cut "
              + "off. Raise REBOT_LLM_MAX_TOKENS, raise the endpoint's context window, or "
              + "ask for a shorter answer.");
          } else if (turn.complete === false) {
            RebotTrace.trace("turn_truncated", { finish_reason: turn.finish_reason,
                                                 complete: false });
            pushChat("error", "the model stream ended before it reported a finish; the "
              + "reply above may be incomplete.");
          }
          const rawCalls = Array.isArray(message.tool_calls) ? message.tool_calls : [];
          const contentText = message.content !== undefined ? finalContent : (finalContent || draft.content.trim());
          const assistant = { role: "assistant", content: contentText };
          if (rawCalls.length) {
            // Some backends (Ollama among them) omit the call id; a tool result
            // without one breaks stricter servers on the next turn.
            assistant.tool_calls = rawCalls.map((call, index) => {
              const fn = call.function || {};
              return {
                id: call.id || ("call_" + step + "_" + index),
                type: "function",
                function: {
                  name: normalizeToolName(fn.name),
                  arguments: typeof fn.arguments === "string"
                    ? fn.arguments : JSON.stringify(fn.arguments || {}),
                },
              };
            });
          }
          CHAT.history.push(assistant);
          if (turn.usage) {
            const pTok = Number(turn.usage.prompt_tokens) || 0;
            const cTok = Number(turn.usage.completion_tokens) || 0;
            const tTok = Number(turn.usage.total_tokens) || (pTok + cTok);
            if (pTok > 0) CHAT.promptTokens = pTok;
            if (tTok > 0) {
              CHAT.usageAnchor = {
                totalTokens: tTok,
                estimatedAtAnchor: estimateTokens(CHAT.history),
              };
            }
          }
          renderContextMeter();
          saveChatNow();
          if (!rawCalls.length) {
            addFeedback(draft.contentLine, lastExecId, activePromptText);
            // If the operator queued a steering/follow-up note while streaming, inject it and keep going!
            if (await drainSteerQueueIntoHistory()) {
              continue;
            }
            RebotTrace.trace("task_end", { final_text: contentText, turns: step + 1,
                                           exhausted: false });
            return;
          }

          let wantsFrame = false;
          for (const call of assistant.tool_calls) {
            if (signal.aborted) break;
            const toolName = normalizeToolName(call.function.name);
            let args = {};
            let argsError = "";
            try {
              args = parseToolArgs(call.function.arguments);
            } catch (error) {
              argsError = error.message;
            }
            const sig = READ_ONLY_TOOLS.has(toolName)
              ? toolName + "|" + JSON.stringify(args) : "";
            const isDuplicate = Boolean(sig && sig === lastReadSig && !argsError);
            if (!READ_ONLY_TOOLS.has(toolName)) lastReadSig = "";
            else if (!argsError) lastReadSig = sig;
            const line = pushChat("tool", summariseCall(toolName, args) + " ...");
            const toolStarted = performance.now();
            const tPhase = createPhaseTracker(
              pushChat("thinking", "Running " + toolName + "…"),
              "Running " + toolName + "…"
            );
            phaseTracker = tPhase;
            activePhaseSetter = (msg) => { if (phaseTracker) phaseTracker.set(msg); };
            let result;
            try {
              if (argsError) {
                result = { ok: false, error: argsError };
              } else if (isDuplicate) {
                result = {
                  ok: false,
                  error: "duplicate call: you already called " + toolName
                    + " with these exact arguments; use the previous result or change u, v, or height_m",
                };
              } else {
                result = await runTool(toolName, args);
              }
            } catch (error) {
              result = { ok: false, error: (error && error.message) || String(error) };
            } finally {
              tPhase.stop();
              phaseTracker = null;
              activePhaseSetter = null;
            }
            const toolMs = Math.round(performance.now() - toolStarted);
            setChatText(line, summariseCall(toolName, args)
              + " → " + summariseResult(result));
            line.classList.toggle("bad", result.ok === false);
            const detail = window.RebotChatContext
              ? window.RebotChatContext.sanitizeToolDetail({
                name: toolName,
                args: args,
                result: result,
                ms: toolMs,
                bad: result.ok === false,
                planId: (result && (result.plan_id || result.exec_id)) || "",
              })
              : null;
            if (detail) {
              if (line._uiEntry) {
                line._uiEntry.toolDetail = detail;
                scheduleSaveChat();
              }
              attachToolDetail(line, detail);
            }
            CHAT.history.push({ role: "tool", tool_call_id: call.id, content: JSON.stringify(result) });
            renderContextMeter();
            if (toolName === "capture_view" && result.ok) wantsFrame = true;
            // Track unresolved failures strictly for physical turns (move_arm(execute=true));
            // read-only/planning calls neither trigger nor prematurely clear a physical streak,
            // and any successful physical move resets both the counter and compacted failures.
            const outcome = window.RebotChatContext
              ? window.RebotChatContext.classifyToolOutcome(toolName, result, args)
              : {
                ok: result.ok !== false,
                isExecution: (toolName === "move_arm" || toolName === "move_group") && args && args.execute === true && result.adjusted !== true,
              };
            if (outcome.isExecution) {
              if (outcome.ok) {
                if (result && result.plan_id) lastExecId = result.plan_id;
                consecutiveExecFailures = 0;
                if (CHAT.progressState && CHAT.progressState.unresolvedFailures.length) {
                  CHAT.progressState.unresolvedFailures = [];
                  CHAT.contextNote = window.RebotChatContext
                    ? window.RebotChatContext.formatProgressNote(CHAT.progressState, Boolean(CHAT.contextNote))
                    : CHAT.contextNote;
                }
              } else {
                consecutiveExecFailures += 1;
              }
            }
          }
          if (signal.aborted) break;
          if (consecutiveExecFailures >= MAX_CONSECUTIVE_EXEC_FAILURES) {
            trippedReason = "stopped after " + consecutiveExecFailures + " consecutive physical move failures";
            break;
          }
          if (wantsFrame) {
            const frames = await grabFramesAsync();
            if (frames.length) {
              const content = [{ type: "text", text: "A fresh camera frame, taken just now." }];
              frames.forEach((f) => content.push({ type: "image_url", image_url: { url: f.url } }));
              CHAT.history.push({ role: "user", content: content });
              renderContextMeter();
              frames.forEach((f) => {
                RebotTrace.traceFrame("frame_delivered",
                  { camera: f.camera, width: f.width, height: f.height, reason: "capture_view" },
                  f.url);
              });
              const fLine = pushChat("meta", frames.length > 1
                ? "sent fresh Cam 1 + Cam 2 frames to the model"
                : "sent a fresh frame to the model");
              attachFramesPreview(fLine, frames);
            }
          }
          // Inject any operator steering messages queued while tools were executing.
          await drainSteerQueueIntoHistory();
        }
        if (signal.aborted) {
          cancelUnansweredTools();
          RebotTrace.trace("abort", {});
          const stopLine = pushChat("meta", "stopped");
          if (stopLine._uiEntry) stopLine._uiEntry.retryable = true;
          attachRetryAction(stopLine);
        } else if (trippedReason) {
          const last = CHAT.history.slice().reverse().find((m) => m.role === "assistant");
          RebotTrace.trace("task_end", { final_text: (last && last.content) || "",
                                         turns: step + 1, exhausted: true, reason: trippedReason });
          const agentLines = chatLog.querySelectorAll(".msg.agent");
          addFeedback(agentLines[agentLines.length - 1], lastExecId, activePromptText);
          const tripLine = pushChat("meta", trippedReason);
          if (tripLine._uiEntry) tripLine._uiEntry.retryable = true;
          attachRetryAction(tripLine);
        }
      } catch (error) {
        if (phaseTracker) {
          phaseTracker.stop();
          phaseTracker = null;
        }
        activePhaseSetter = null;
        if (isAbort(error)) {
          cancelUnansweredTools();
          RebotTrace.trace("abort", {});
          const stopLine = pushChat("meta", "stopped");
          if (stopLine._uiEntry) stopLine._uiEntry.retryable = true;
          attachRetryAction(stopLine);
        } else {
          RebotTrace.trace("stream_error", { error: String((error && error.message) || error) });
          const errLine = pushChat("error", String((error && error.message) || error));
          if (errLine._uiEntry) errLine._uiEntry.retryable = true;
          attachRetryAction(errLine);
        }
      } finally {
        if (phaseTracker) {
          phaseTracker.stop();
          phaseTracker = null;
        }
        activePhaseSetter = null;
        CHAT.abort = null;
        setChatBusy(false);
        pruneFrames();
        renderContextMeter();
        saveChatNow();
        chatText.focus();
      }
    }

    let suggestItems = [];
    let suggestActiveIdx = 0;

    function closeSuggest() {
      suggestItems = [];
      suggestActiveIdx = 0;
      if (chatSuggest) {
        chatSuggest.hidden = true;
        chatSuggest.innerHTML = "";
      }
    }

    function applySuggestion(item) {
      if (!item || !chatText) return;
      chatText.value = item.insert;
      closeSuggest();
      updateSendButton();
      saveDraftNow();
      chatText.focus();
    }

    function updateSuggestActive() {
      if (!chatSuggest) return;
      const kids = chatSuggest.children;
      for (let i = 0; i < kids.length; i += 1) {
        kids[i].classList.toggle("active", i === suggestActiveIdx);
      }
    }

    function renderSuggest() {
      if (!chatSuggest || !chatText || !window.RebotChatContext) return;
      const items = window.RebotChatContext.suggestChatCompletions(
        chatText.value,
        (typeof LIB !== "undefined" && LIB.skills) || [],
        (typeof LIB !== "undefined" && LIB.tasks) || []
      );
      suggestItems = items;
      if (!items.length) {
        closeSuggest();
        return;
      }
      suggestActiveIdx = Math.min(suggestActiveIdx, items.length - 1);
      const frag = document.createDocumentFragment();
      items.forEach((item, idx) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "chat-suggest-item" + (idx === suggestActiveIdx ? " active" : "");
        btn.setAttribute("role", "option");
        const left = document.createElement("span");
        left.textContent = item.label;
        const right = document.createElement("small");
        right.textContent = item.desc || "";
        btn.append(left, right);
        btn.addEventListener("mousedown", (ev) => {
          ev.preventDefault();
          applySuggestion(item);
        });
        frag.appendChild(btn);
      });
      chatSuggest.replaceChildren(frag);
      chatSuggest.hidden = false;
    }

    async function runSlashCommand(cmd) {
      if (!cmd) return false;
      if (CHAT.busy && (cmd.type === "compact" || cmd.type === "clear" || cmd.type === "retry" || cmd.type === "run_library")) {
        pushChat("meta", "cannot run " + (cmd.command || ("/" + cmd.type)) + " while the agent is busy (use /stop first)");
        return true;
      }
      switch (cmd.type) {
        case "compact":
          manualCompactChat();
          return true;
        case "clear":
          resetChatSession();
          return true;
        case "retry":
          await retryLastTurn();
          return true;
        case "stop":
          await onEmergencyStop("slash_stop");
          return true;
        case "mode":
          CHAT.execMode = cmd.mode;
          saveHarnessPrefs();
          renderHarnessControls();
          renderAction();
          pushChat("meta", "execution mode set to: " + cmd.mode);
          return true;
        case "think":
          CHAT.thinkingEnabled = cmd.enabled === null ? !CHAT.thinkingEnabled : Boolean(cmd.enabled);
          saveHarnessPrefs();
          renderHarnessControls();
          pushChat("meta", "model thinking: " + (CHAT.thinkingEnabled ? "on" : "off"));
          return true;
        case "export":
          exportCurrentSession();
          return true;
        case "help":
          pushChat("meta", (window.RebotChatContext ? window.RebotChatContext.SLASH_COMMANDS : [])
            .map((c) => c.cmd + " — " + c.desc).join("\n"));
          return true;
        case "run_library": {
          if (!cmd.query) {
            pushChat("meta", "usage: /run <saved skill or task name>");
            return true;
          }
          await fetchLibrary();
          const q = cmd.query.toLowerCase();
          const sk = (LIB.skills || []).find((s) => s.skill_id.toLowerCase() === q || s.name.toLowerCase() === q);
          const tk = !sk && (LIB.tasks || []).find((t) => t.task_id.toLowerCase() === q || t.name.toLowerCase() === q);
          if (!sk && !tk) {
            pushChat("error", "no saved skill or task matching '" + cmd.query + "'");
            return true;
          }
          const kind = sk ? "skill" : "task";
          const ref = sk ? sk.name : tk.name;
          const line = pushChat("tool", "/run " + kind + " '" + ref + "' ...");
          const t0 = performance.now();
          const res = await onSlashRun(kind, ref);
          setChatText(line, "/run " + kind + " '" + ref + "' → " + summariseResult(res));
          line.classList.toggle("bad", res && res.ok === false);
          if (window.RebotChatContext) {
            const detail = window.RebotChatContext.sanitizeToolDetail({
              name: "run_library_item",
              args: { kind: kind, id_or_name: ref, execute: true },
              result: res,
              ms: Math.round(performance.now() - t0),
              bad: res && res.ok === false,
            });
            if (line._uiEntry) { line._uiEntry.toolDetail = detail; scheduleSaveChat(); }
            attachToolDetail(line, detail);
          }
          return true;
        }
        default:
          pushChat("error", "unknown command " + cmd.command + " (try /help)");
          return true;
      }
    }

    async function sendChat() {
      const text = chatText.value.trim();
      if (!text) return;
      closeSuggest();
      const parsedCmd = window.RebotChatContext ? window.RebotChatContext.parseChatCommand(text) : null;
      if (parsedCmd) {
        chatText.value = "";
        clearDraft(CHAT.sessionId);
        updateSendButton();
        await runSlashCommand(parsedCmd);
        return;
      }
      if (CHAT.busy) {
        chatText.value = "";
        clearDraft(CHAT.sessionId);
        queueSteeringMessage(text);
        updateSendButton();
        return;
      }
      if (!CHAT.ready) return;
      const preAc = new AbortController();
      CHAT.abort = preAc;
      setChatBusy(true);
      chatText.value = "";
      clearDraft(CHAT.sessionId);
      updateSendButton();
      let launched = false;
      let userLine = null;
      let capLine = null;
      try {
        userLine = pushChat("user", text);
        capLine = pushChat("thinking", "Capturing frame(s)…");
        await new Promise((resolve) => requestAnimationFrame(resolve));
        if (preAc.signal.aborted) {
          if (capLine) capLine.remove();
          removeChatLine(userLine);
          return;
        }
        const content = [{ type: "text", text: text }];
        let frames = [];
        try {
          frames = await grabFramesAsync();
        } catch (err) {
          if (capLine) capLine.remove();
          removeChatLine(userLine);
          pushChat("error", "frame capture failed: " + ((err && err.message) || String(err)));
          return;
        }
        if (capLine) { capLine.remove(); capLine = null; }
        if (preAc.signal.aborted) {
          removeChatLine(userLine);
          return;
        }
        frames.forEach((f) => content.push({ type: "image_url", image_url: { url: f.url } }));
        attachFramesPreview(userLine, frames);
        const primary = frames[0] || null;
        RebotTrace.traceFrame("user_message",
          { text: text, cameras: frames.map((f) => f.camera),
            width: primary ? primary.width : null, height: primary ? primary.height : null },
          primary ? primary.url : null);
        CHAT.history.push({ role: "user", content: content });
        renderContextMeter();
        scheduleSaveChat();
        launched = true;
        await runAgent();
      } finally {
        if (capLine && capLine.isConnected) capLine.remove();
        if (!launched) {
          if (CHAT.abort === preAc) CHAT.abort = null;
          setChatBusy(false);
        }
      }
    }

    function init() {
      chatSend.addEventListener("click", () => {
        if (CHAT.busy) onStopAgent();
        else sendChat();
      });
      if (chatQueueBtn) {
        chatQueueBtn.addEventListener("click", () => {
          if (CHAT.busy) sendChat();
        });
      }
      if (chatNewBtn) {
        chatNewBtn.addEventListener("click", resetChatSession);
      }
      if (execModeSelect) {
        execModeSelect.addEventListener("change", () => {
          CHAT.execMode = execModeSelect.value;
          saveHarnessPrefs();
          renderHarnessControls();
          renderAction();
          pushChat("meta", "execution mode: " + CHAT.execMode);
        });
      }
      if (thinkToggleBtn) {
        thinkToggleBtn.addEventListener("click", () => {
          CHAT.thinkingEnabled = !CHAT.thinkingEnabled;
          saveHarnessPrefs();
          renderHarnessControls();
        });
      }
      if (chatSessionSelect) {
        chatSessionSelect.addEventListener("change", () => {
          switchChatSession(chatSessionSelect.value);
        });
      }
      if (chatExportBtn) {
        chatExportBtn.addEventListener("click", exportCurrentSession);
      }
      if (chatCompactBtn) {
        chatCompactBtn.addEventListener("click", manualCompactChat);
      }
      if (frameLightbox) {
        frameLightbox.addEventListener("click", (ev) => {
          if (ev.target !== frameLightbox) return;
          if (frameLightbox.open) frameLightbox.close();
        });
      }
      let suggestBlurTimer = 0;
      chatText.addEventListener("input", () => {
        if (suggestBlurTimer) { clearTimeout(suggestBlurTimer); suggestBlurTimer = 0; }
        updateSendButton();
        scheduleSaveDraft();
        renderSuggest();
      });
      chatText.addEventListener("focus", () => {
        if (suggestBlurTimer) { clearTimeout(suggestBlurTimer); suggestBlurTimer = 0; }
      });
      chatText.addEventListener("blur", () => {
        if (suggestBlurTimer) clearTimeout(suggestBlurTimer);
        suggestBlurTimer = setTimeout(() => { suggestBlurTimer = 0; closeSuggest(); }, 120);
      });

      chatText.addEventListener("keydown", (event) => {
        if (suggestItems.length && chatSuggest && !chatSuggest.hidden) {
          if (event.key === "ArrowDown") {
            event.preventDefault();
            suggestActiveIdx = (suggestActiveIdx + 1) % suggestItems.length;
            updateSuggestActive();
            return;
          }
          if (event.key === "ArrowUp") {
            event.preventDefault();
            suggestActiveIdx = (suggestActiveIdx - 1 + suggestItems.length) % suggestItems.length;
            updateSuggestActive();
            return;
          }
          if (event.key === "Tab") {
            event.preventDefault();
            applySuggestion(suggestItems[suggestActiveIdx]);
            return;
          }
          if (event.key === "Enter" && !event.shiftKey) {
            event.preventDefault();
            const chosen = suggestItems[suggestActiveIdx];
            if (chosen && chatText.value.trim().toLowerCase() !== chosen.insert.trim().toLowerCase()) {
              applySuggestion(chosen);
            } else {
              closeSuggest();
              sendChat();
            }
            return;
          }
          if (event.key === "Escape") {
            event.preventDefault();
            closeSuggest();
            return;
          }
        }
        if (event.key === "Enter" && !event.shiftKey) {
          event.preventDefault();
          sendChat();
        }
      });
    }

    return {
      init: init,
      pushChat: pushChat,
      renderAgent: renderAgent,
      renderContextMeter: renderContextMeter,
      invalidateToolsChars: function () { _agentToolsChars = -1; },
      requestOperatorApproval: requestOperatorApproval,
      setActivePhase: function (msg) { if (activePhaseSetter) activePhaseSetter(msg); },
      restoreChatState: restoreChatState,
      saveChatNow: saveChatNow,
      isAbort: isAbort,
    };
  }

  window.RebotLiveChat = {
    create: create,
    newSessionId: newSessionId,
  };
})();
