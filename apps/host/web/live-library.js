/* Saved Skills & Composed Task Library sidebar UI for /live.
 *
 * Manages library listing, task composer draft persistence, stage previews,
 * and CSS-driven Agent/Library tab switching while leaving physical execution
 * policy gating (replaySkill, runSavedTask, runLibraryWithPolicy) in live.html.
 */
(function () {
  "use strict";

  const LIB_DRAFT_STORAGE_KEY = "rebot.library.draft.v1";

  function create(opts) {
    const $ = (sel) => document.querySelector(sel);
    const LIB = opts.libState;
    const api = opts.api;
    const status = opts.status || function () {};
    const getMarkersOverlay = opts.getMarkersOverlay;
    const isTopDown = opts.isTopDown || (() => false);
    const setTopDownMode = opts.setTopDownMode || function () {};
    const getLastExecId = opts.getLastExecId || (() => null);
    const grabThumbAsync = opts.grabThumbAsync;
    const onRunSkill = opts.onRunSkill;
    const onRunTask = opts.onRunTask;
    const onEmergencyStop = opts.onEmergencyStop || function () {};

    const chatAside = $("#chat");
    const tabAgent = $("#tabAgent");
    const tabLib = $("#tabLibrary");
    const libRunStatus = $("#libRunStatus");
    const libRunText = $("#libRunText");
    const libStopBtn = $("#libStopBtn");
    const taskNameInput = $("#taskNameInput");
    const taskModeSelect = $("#taskModeSelect");
    const taskStopOnErr = $("#taskStopOnErr");
    const taskStepsList = $("#taskStepsList");
    const libCount = $("#libCount");
    const libSkillsList = $("#libSkillsList");
    const libTasksList = $("#libTasksList");
    const libRefreshBtn = $("#libRefreshBtn");
    const taskPreviewBtn = $("#taskPreviewBtn");
    const taskClearBtn = $("#taskClearBtn");
    const saveTaskBtn = $("#taskSaveBtn");
    const saveSkillFooter = $("#saveSkillFooter");
    let draftSaveTimer = 0;

    async function fetchLibrary() {
      try {
        const [sResp, tResp] = await Promise.all([api("/library/skills"), api("/library/tasks")]);
        const sData = sResp.ok ? await sResp.json() : { skills: [] };
        const tData = tResp.ok ? await tResp.json() : { tasks: [] };
        LIB.skills = Array.isArray(sData.skills) ? sData.skills : [];
        LIB.tasks = Array.isArray(tData.tasks) ? tData.tasks : [];
        renderLibrary();
      } catch (_err) {
        // Host offline or older server; keep empty state silently.
      }
    }

    async function saveExecutionAsSkill(execId, name, description) {
      const payload = { exec_id: execId, name: name, description: description || "" };
      const frame = grabThumbAsync ? (await grabThumbAsync()) : null;
      if (frame && frame.url) payload.thumbnail_b64 = frame.url;
      const resp = await api("/library/skills", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok || !data.ok) {
        throw new Error(data.error || ("save failed: " + resp.status));
      }
      status("saved skill '" + data.skill.name + "'", "good");
      await fetchLibrary();
      return data.skill;
    }

    function setLibRunStatus(text, kind, showStop) {
      if (!libRunStatus || !libRunText) return;
      if (!text) {
        libRunStatus.hidden = true;
        return;
      }
      libRunStatus.hidden = false;
      libRunStatus.className = "lib-status" + (kind ? " " + kind : "");
      libRunText.textContent = text;
      if (libStopBtn) libStopBtn.hidden = !showStop;
    }

    function previewTargetsOnStage(targets, options, defaultArm) {
      const markersOverlay = getMarkersOverlay();
      const apply = () => {
        markersOverlay.clear();
        if (options && options.tool_axis) {
          const wantTopDown = options.tool_axis === "x+";
          if (Boolean(isTopDown()) !== wantTopDown) {
            setTopDownMode(wantTopDown, true);
          }
        }
        for (const tgt of targets || []) {
          const tip = tgt.tip || tgt.point;
          if (!Array.isArray(tip) || tip.length !== 3) continue;
          const meta = Object.assign({}, tgt);
          if (!meta.arm && defaultArm) meta.arm = defaultArm;
          const placed = markersOverlay.addTip(tip, meta, Array.isArray(tgt.pixel) ? tgt.pixel : null);
          if (placed && placed.ok && Array.isArray(tgt.via)) {
            for (const vp of tgt.via) {
              if (Array.isArray(vp) && vp.length === 3) {
                markersOverlay.addViaTip(vp, null, meta.arm || undefined);
              }
            }
          }
        }
      };
      if (typeof markersOverlay.batch === "function") {
        markersOverlay.batch(apply);
      } else {
        apply();
        markersOverlay.redraw();
      }
      status("previewing " + markersOverlay.count + " saved target(s) on live view", "good");
    }

    function previewSkill(skill) {
      const spec = skill && skill.spec ? skill.spec : {};
      previewTargetsOnStage(spec.targets || [], spec.options || {}, skill && skill.arm_id);
    }

    function previewSteps(steps) {
      const byId = new Map(LIB.skills.map((s) => [s.skill_id, s]));
      const combined = [];
      let firstOpts = {};
      for (const step of steps || []) {
        const sk = byId.get(step.skill_id);
        if (!sk || !sk.spec) continue;
        if (!firstOpts.tool_axis && sk.spec.options) firstOpts = sk.spec.options;
        const rep = Math.max(1, Number(step.repeat) || 1);
        for (let r = 0; r < rep; r += 1) {
          for (const t of sk.spec.targets || []) {
            combined.push(sk.arm_id && !t.arm ? Object.assign({ arm: sk.arm_id }, t) : t);
          }
        }
      }
      previewTargetsOnStage(combined, firstOpts);
    }

    function saveLibraryDraft() {
      if (draftSaveTimer) {
        clearTimeout(draftSaveTimer);
        draftSaveTimer = 0;
      }
      const tab = (chatAside && chatAside.dataset.tab === "library") ? "library" : "agent";
      const payload = {
        version: 1,
        tab: tab,
        name: taskNameInput ? String(taskNameInput.value || "").slice(0, 120) : "",
        mode: taskModeSelect && taskModeSelect.value === "chained" ? "chained" : "sequential",
        stopOnError: taskStopOnErr ? Boolean(taskStopOnErr.checked) : true,
        draftSteps: (LIB.draftSteps || []).slice(0, 20).map((s) => ({
          skill_id: String(s.skill_id || ""),
          repeat: Math.max(1, Math.min(20, parseInt(s.repeat, 10) || 1)),
          on_fail: s.on_fail || "stop",
        })).filter((s) => s.skill_id),
      };
      try {
        localStorage.setItem(LIB_DRAFT_STORAGE_KEY, JSON.stringify(payload));
      } catch (_err) {}
    }

    function scheduleSaveLibraryDraft() {
      if (draftSaveTimer) clearTimeout(draftSaveTimer);
      draftSaveTimer = setTimeout(saveLibraryDraft, 200);
    }

    function restoreLibraryDraft() {
      let raw = "";
      try { raw = localStorage.getItem(LIB_DRAFT_STORAGE_KEY) || ""; } catch (_err) { return "agent"; }
      if (!raw) return "agent";
      let parsed = null;
      try { parsed = JSON.parse(raw); } catch (_err) { return "agent"; }
      if (!parsed || typeof parsed !== "object") return "agent";
      if (taskNameInput && typeof parsed.name === "string") taskNameInput.value = parsed.name;
      if (taskModeSelect && (parsed.mode === "sequential" || parsed.mode === "chained")) taskModeSelect.value = parsed.mode;
      if (taskStopOnErr && typeof parsed.stopOnError === "boolean") taskStopOnErr.checked = parsed.stopOnError;
      if (Array.isArray(parsed.draftSteps)) {
        LIB.draftSteps = parsed.draftSteps
          .filter((s) => s && typeof s.skill_id === "string" && s.skill_id)
          .slice(0, 20)
          .map((s) => ({
            skill_id: s.skill_id,
            repeat: Math.max(1, Math.min(20, parseInt(s.repeat, 10) || 1)),
            on_fail: s.on_fail || "stop",
          }));
      }
      return parsed.tab === "library" ? "library" : "agent";
    }

    function renderTaskComposer() {
      const box = taskStepsList;
      if (!box) return;
      if (!LIB.draftSteps.length) {
        const empty = document.createElement("div");
        empty.className = "lib-empty";
        empty.textContent = "Click '+ Task' on saved skills above to compose a multi-step task.";
        box.replaceChildren(empty);
        return;
      }
      const frag = document.createDocumentFragment();
      const byId = new Map(LIB.skills.map((s) => [s.skill_id, s]));
      LIB.draftSteps.forEach((step, idx) => {
        const sk = byId.get(step.skill_id);
        const row = document.createElement("div");
        row.className = "lib-step";
        const lbl = document.createElement("span");
        lbl.textContent = (idx + 1) + ". " + (sk ? sk.name : step.skill_id);
        const rep = document.createElement("input");
        rep.type = "number";
        rep.min = "1";
        rep.max = "20";
        rep.value = String(step.repeat || 1);
        rep.title = "Repeat count";
        rep.addEventListener("change", () => {
          step.repeat = Math.max(1, Math.min(20, parseInt(rep.value, 10) || 1));
          saveLibraryDraft();
        });
        const up = document.createElement("button");
        up.type = "button";
        up.textContent = "↑";
        up.disabled = idx === 0;
        up.addEventListener("click", () => {
          const tmp = LIB.draftSteps[idx - 1];
          LIB.draftSteps[idx - 1] = step;
          LIB.draftSteps[idx] = tmp;
          renderTaskComposer();
          saveLibraryDraft();
        });
        const dn = document.createElement("button");
        dn.type = "button";
        dn.textContent = "↓";
        dn.disabled = idx === LIB.draftSteps.length - 1;
        dn.addEventListener("click", () => {
          const tmp = LIB.draftSteps[idx + 1];
          LIB.draftSteps[idx + 1] = step;
          LIB.draftSteps[idx] = tmp;
          renderTaskComposer();
          saveLibraryDraft();
        });
        const rm = document.createElement("button");
        rm.type = "button";
        rm.textContent = "×";
        rm.addEventListener("click", () => {
          LIB.draftSteps.splice(idx, 1);
          renderTaskComposer();
          saveLibraryDraft();
        });
        row.append(lbl, rep, up, dn, rm);
        frag.appendChild(row);
      });
      box.replaceChildren(frag);
    }

    function renderLibrary() {
      const total = LIB.skills.length + LIB.tasks.length;
      if (libCount) libCount.textContent = total ? "(" + total + ")" : "";

      const sBox = libSkillsList;
      if (sBox) {
        if (!LIB.skills.length) {
          const empty = document.createElement("div");
          empty.className = "lib-empty";
          empty.textContent = "No saved skills yet. Run a move and click 'Save skill'.";
          sBox.replaceChildren(empty);
        } else {
          const frag = document.createDocumentFragment();
          for (const sk of LIB.skills) {
            const card = document.createElement("div");
            card.className = "lib-card";
            const top = document.createElement("div");
            top.className = "lib-card-top";
            if (sk.thumbnail_url) {
              const img = document.createElement("img");
              img.className = "lib-thumb";
              img.loading = "lazy";
              img.decoding = "async";
              img.src = sk.thumbnail_url;
              img.alt = sk.name;
              top.appendChild(img);
            }
            const info = document.createElement("div");
            info.className = "lib-info";
            const nm = document.createElement("div");
            nm.className = "lib-name";
            nm.textContent = sk.name;
            const meta = document.createElement("div");
            meta.className = "lib-meta";
            const pAxis = document.createElement("span");
            pAxis.className = "lib-pill";
            pAxis.textContent = (sk.tool_axis === "x+" ? "vert" : "horiz") + " · " + sk.target_count + " pt";
            meta.appendChild(pAxis);
            if (sk.run_count > 0) {
              const pRate = document.createElement("span");
              pRate.className = "lib-pill " + (sk.success_count === sk.run_count ? "good" : "");
              pRate.textContent = sk.success_count + "/" + sk.run_count;
              meta.appendChild(pRate);
            }
            if (sk.rig_match === false) {
              const pWarn = document.createElement("span");
              pWarn.className = "lib-pill warn";
              pWarn.textContent = "rig drifted";
              pWarn.title = "Saved under a different rig calibration; preview before running";
              meta.appendChild(pWarn);
            }
            info.append(nm, meta);
            top.appendChild(info);

            const acts = document.createElement("div");
            acts.className = "lib-actions";
            const bPrev = document.createElement("button");
            bPrev.type = "button";
            bPrev.textContent = "Preview";
            bPrev.addEventListener("click", () => previewSkill(sk));
            const bRun = document.createElement("button");
            bRun.type = "button";
            bRun.className = "primary";
            bRun.textContent = "Run";
            bRun.addEventListener("click", () => onRunSkill(sk).catch(() => {}));
            const bAdd = document.createElement("button");
            bAdd.type = "button";
            bAdd.textContent = "+ Task";
            bAdd.addEventListener("click", () => {
              LIB.draftSteps.push({ skill_id: sk.skill_id, repeat: 1, on_fail: "stop" });
              renderTaskComposer();
              saveLibraryDraft();
            });
            const bDel = document.createElement("button");
            bDel.type = "button";
            bDel.className = "danger";
            bDel.textContent = "×";
            bDel.title = "Delete skill";
            bDel.addEventListener("click", async () => {
              if (bDel.disabled) return;
              bDel.disabled = true;
              try {
                const r = await api("/library/skills/" + encodeURIComponent(sk.skill_id), { method: "DELETE" });
                if (!r.ok) throw new Error("delete failed: " + r.status);
                const beforeLen = LIB.draftSteps.length;
                LIB.draftSteps = LIB.draftSteps.filter((s) => s.skill_id !== sk.skill_id);
                if (LIB.draftSteps.length !== beforeLen) saveLibraryDraft();
                await fetchLibrary();
              } catch (err) {
                setLibRunStatus("Delete skill failed: " + (err && err.message || err), "bad", false);
                bDel.disabled = false;
              }
            });
            acts.append(bPrev, bRun, bAdd, bDel);
            card.append(top, acts);
            frag.appendChild(card);
          }
          sBox.replaceChildren(frag);
        }
      }

      renderTaskComposer();

      const tBox = libTasksList;
      if (tBox) {
        if (!LIB.tasks.length) {
          const empty = document.createElement("div");
          empty.className = "lib-empty";
          empty.textContent = "No composed tasks yet.";
          tBox.replaceChildren(empty);
        } else {
          const frag = document.createDocumentFragment();
          for (const tk of LIB.tasks) {
            const card = document.createElement("div");
            card.className = "lib-card";
            const nm = document.createElement("div");
            nm.className = "lib-name";
            nm.textContent = tk.name;
            const meta = document.createElement("div");
            meta.className = "lib-meta";
            const pMode = document.createElement("span");
            pMode.className = "lib-pill";
            pMode.textContent = tk.mode + " · " + (tk.steps || []).length + " step(s)";
            meta.appendChild(pMode);
            if (tk.run_count > 0) {
              const pRate = document.createElement("span");
              pRate.className = "lib-pill " + (tk.success_count === tk.run_count ? "good" : "");
              pRate.textContent = tk.success_count + "/" + tk.run_count;
              meta.appendChild(pRate);
            }
            const acts = document.createElement("div");
            acts.className = "lib-actions";
            const bPrev = document.createElement("button");
            bPrev.type = "button";
            bPrev.textContent = "Preview";
            bPrev.addEventListener("click", () => previewSteps(tk.steps || []));
            const bRun = document.createElement("button");
            bRun.type = "button";
            bRun.className = "primary";
            bRun.textContent = "Run task";
            bRun.addEventListener("click", () => onRunTask(tk).catch(() => {}));
            const bDel = document.createElement("button");
            bDel.type = "button";
            bDel.className = "danger";
            bDel.textContent = "×";
            bDel.title = "Delete task";
            bDel.addEventListener("click", async () => {
              if (bDel.disabled) return;
              bDel.disabled = true;
              try {
                const r = await api("/library/tasks/" + encodeURIComponent(tk.task_id), { method: "DELETE" });
                if (!r.ok) throw new Error("delete failed: " + r.status);
                await fetchLibrary();
              } catch (err) {
                setLibRunStatus("Delete task failed: " + (err && err.message || err), "bad", false);
                bDel.disabled = false;
              }
            });
            acts.append(bPrev, bRun, bDel);
            card.append(nm, meta, acts);
            frag.appendChild(card);
          }
          tBox.replaceChildren(frag);
        }
      }
    }

    function selectTab(which, skipSave) {
      const isLib = which === "library";
      if (chatAside) chatAside.dataset.tab = isLib ? "library" : "agent";
      if (tabAgent) {
        tabAgent.classList.toggle("on", !isLib);
        tabAgent.setAttribute("aria-selected", String(!isLib));
      }
      if (tabLib) {
        tabLib.classList.toggle("on", isLib);
        tabLib.setAttribute("aria-selected", String(isLib));
      }
      if (!skipSave) saveLibraryDraft();
      if (isLib) fetchLibrary();
    }

    function init() {
      if (tabAgent) tabAgent.addEventListener("click", () => selectTab("agent"));
      if (tabLib) tabLib.addEventListener("click", () => selectTab("library"));
      if (taskNameInput) taskNameInput.addEventListener("input", scheduleSaveLibraryDraft);
      if (taskModeSelect) taskModeSelect.addEventListener("change", saveLibraryDraft);
      if (taskStopOnErr) taskStopOnErr.addEventListener("change", saveLibraryDraft);
      if (libRefreshBtn) libRefreshBtn.addEventListener("click", () => fetchLibrary());
      if (libStopBtn) {
        libStopBtn.addEventListener("click", () => onEmergencyStop("lib_stop_btn"));
      }
      if (taskPreviewBtn) {
        taskPreviewBtn.addEventListener("click", () => previewSteps(LIB.draftSteps));
      }
      if (taskClearBtn) {
        taskClearBtn.addEventListener("click", () => {
          LIB.draftSteps = [];
          renderTaskComposer();
          saveLibraryDraft();
        });
      }
      if (saveTaskBtn) {
        saveTaskBtn.addEventListener("click", async () => {
          if (saveTaskBtn.disabled) return;
          const name = (taskNameInput && taskNameInput.value || "").trim();
          if (!name) { setLibRunStatus("Enter a task name first", "bad", false); return; }
          if (!LIB.draftSteps.length) { setLibRunStatus("Add at least one skill step first", "bad", false); return; }
          const mode = (taskModeSelect && taskModeSelect.value) || "sequential";
          const stopOnErr = Boolean(taskStopOnErr && taskStopOnErr.checked);
          saveTaskBtn.disabled = true;
          try {
            const resp = await api("/library/tasks", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ name: name, mode: mode, stop_on_error: stopOnErr, steps: LIB.draftSteps }),
            });
            const data = await resp.json().catch(() => ({}));
            if (!resp.ok || !data.ok) {
              setLibRunStatus(data.error || ("save task failed: " + resp.status), "bad", false);
              return;
            }
            if (taskNameInput) taskNameInput.value = "";
            LIB.draftSteps = [];
            saveLibraryDraft();
            setLibRunStatus("Saved task '" + data.task.name + "'", "good", false);
            await fetchLibrary();
          } catch (err) {
            setLibRunStatus("Save task failed: " + (err && err.message || err), "bad", false);
          } finally {
            saveTaskBtn.disabled = false;
          }
        });
      }
      if (saveSkillFooter) {
        saveSkillFooter.addEventListener("click", async () => {
          const execId = getLastExecId();
          if (!execId) return;
          const name = window.prompt("Name for this saved skill:", "Skill " + execId.slice(-6));
          if (!name || !name.trim()) return;
          try {
            await saveExecutionAsSkill(execId, name.trim());
            selectTab("library");
          } catch (err) {
            status("save skill failed: " + err.message, "bad");
          }
        });
      }
      window.addEventListener("pagehide", () => {
        if (draftSaveTimer) saveLibraryDraft();
      });
      const initialTab = restoreLibraryDraft();
      renderTaskComposer();
      selectTab(initialTab, true);
      if (initialTab !== "library") fetchLibrary();
    }

    return {
      fetchLibrary: fetchLibrary,
      saveExecutionAsSkill: saveExecutionAsSkill,
      setLibRunStatus: setLibRunStatus,
      previewTargetsOnStage: previewTargetsOnStage,
      previewSkill: previewSkill,
      previewSteps: previewSteps,
      saveLibraryDraft: saveLibraryDraft,
      renderTaskComposer: renderTaskComposer,
      renderLibrary: renderLibrary,
      selectTab: selectTab,
      init: init,
    };
  }

  window.RebotLiveLibrary = { create: create };
})();
