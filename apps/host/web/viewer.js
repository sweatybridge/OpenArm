/* Camera rig calibration modal (8-pose extrinsics sweep) for /live.
 *
 * Fitting the fixed camera is a ~90 s machine operation, so it gets its own
 * modal: one button, a state card, a two-step confirmed POST, and an in-place
 * progress readout while the arm moves. The E-Stop button stays permanently
 * mounted so 1 Hz progress polls never replace it mid-click.
 */
(function () {
  "use strict";

  const STYLE = `
  .rp-open{position:fixed;right:14px;bottom:14px;z-index:44;font:600 12.5px/1 system-ui,-apple-system,
    "Segoe UI",Roboto,sans-serif;padding:10px 13px;border-radius:10px;border:1px solid var(--line,#2b323c);
    background:rgba(16,20,26,.9);color:#cfd6e0;cursor:pointer;backdrop-filter:blur(6px);
    touch-action:manipulation;}
  .rp-open:hover{color:#fff;border-color:var(--accent,#4ea1ff);}
  .rp-dialog{border:0;padding:16px;background:transparent;color:var(--ink,#e8eaed);
    max-width:100vw;max-height:100vh;width:min(592px,calc(100vw - 32px));margin:auto;overflow:auto;}
  .rp-dialog::backdrop{background:rgba(6,9,13,.72);}
  .rp-card{box-sizing:border-box;width:100%;white-space:normal;
    background:#12171d;border:1px solid var(--line,#2b323c);border-radius:14px;padding:16px 18px;
    color:var(--ink,#e8eaed);font:13px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
    box-shadow:0 20px 60px rgba(0,0,0,.6);}
  .rp-card h2{font-size:15px;margin:0 0 2px;}
  .rp-card .rp-sub{color:var(--dim,#9aa4b2);font-size:12px;}
  .rp-card .rp-kv{display:grid;grid-template-columns:104px 1fr;gap:3px 10px;font-size:12.5px;margin:10px 0;}
  .rp-card .rp-kv span:nth-child(odd){color:var(--dim,#9aa4b2);}
  .rp-card .rp-row{display:flex;gap:8px;margin-top:10px;flex-wrap:wrap;align-items:center;}
  .rp-card button{box-sizing:border-box;font:inherit;font-size:12.5px;font-weight:600;padding:8px 12px;
    border-radius:9px;border:1px solid var(--line,#2b323c);background:var(--surface,#1b2027);
    color:var(--ink,#e8eaed);cursor:pointer;touch-action:manipulation;}
  .rp-card button.primary{background:var(--accent,#4ea1ff);border-color:var(--accent,#4ea1ff);color:#04121f;}
  .rp-card button.armed{background:var(--bad,#ff6b6b);border-color:var(--bad,#ff6b6b);color:#210404;}
  .rp-card button.estop{background:#7a141c;border-color:var(--bad,#ff6b6b);color:#fff;}
  .rp-card button:disabled{opacity:.45;cursor:default;}
  .rp-card .rp-bar{height:6px;border-radius:3px;background:var(--surface,#1b2027);overflow:hidden;margin:10px 0 6px;}
  .rp-card .rp-bar i{display:block;height:100%;background:var(--accent,#4ea1ff);width:0;transition:width .3s ease;}
  .rp-card .rp-good{color:var(--good,#45c98a);}
  .rp-card .rp-bad{color:var(--bad,#ff6b6b);}
  .rp-card .rp-warn{color:var(--warn,#f0b429);}
  .rp-card ul{margin:6px 0 0 18px;padding:0;}
  .rp-card table{width:100%;border-collapse:collapse;font-size:12px;margin-top:8px;}
  .rp-card th,.rp-card td{text-align:left;padding:3px 6px;border-bottom:1px solid #1f252d;}
  .rp-card th{color:var(--dim,#9aa4b2);font-weight:600;}
  .rp-card code{background:#0d1116;padding:1px 5px;border-radius:4px;font-size:11.5px;
    display:inline-block;word-break:break-all;}
  `;

  function styleOnce() {
    if (document.getElementById("tp-style")) return;
    const style = document.createElement("style");
    style.id = "tp-style";
    style.textContent = STYLE;
    document.head.appendChild(style);
  }

  function escapeHtml(text) {
    return String(text == null ? "" : text).replace(/[&<>"']/g, (character) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    }[character]));
  }

  async function sendEmergencyStop(getToken, onFeedback) {
    try {
      window.dispatchEvent(new CustomEvent("rebot:estop"));
    } catch (_err) {
      /* ignore */
    }
    try {
      const answer = await RebotApi.postJson("/stop", { arm: "all" }, getToken, { timeoutMs: 4000 });
      const data = (answer && answer.data) || {};
      if (!answer || !answer.ok || data.ok === false) {
        const msg = "E-STOP FAILED (" + (data.error || (answer ? ("HTTP " + answer.status) : "no response"))
          + ") — CUT POWER / USE PHYSICAL E-STOP!";
        if (onFeedback) onFeedback(false, msg);
        return false;
      }
      if (onFeedback) onFeedback(true, "emergency stop acknowledged (all arms)");
      return true;
    } catch (error) {
      const msg = "E-STOP FAILED (" + ((error && error.message) || String(error))
        + ") — CUT POWER / USE PHYSICAL E-STOP!";
      if (onFeedback) onFeedback(false, msg);
      return false;
    }
  }

  let cameraMode = "handheld";

  function setMode(value) {
    cameraMode = value === "fixed" ? "fixed" : "handheld";
    return cameraMode;
  }

  function getMode() {
    return cameraMode;
  }

  function timeoutOpts(ms) {
    return typeof AbortSignal !== "undefined" && typeof AbortSignal.timeout === "function"
      ? { signal: AbortSignal.timeout(ms) }
      : {};
  }

  function createRig(getToken) {
    styleOnce();

    const open = document.createElement("button");
    open.type = "button";
    open.className = "rp-open";
    open.textContent = "Rig";
    open.title = "Fit the fixed camera from the arm";
    open.addEventListener("click", launch);
    document.body.appendChild(open);

    const dialog = document.createElement("dialog");
    dialog.className = "rp-dialog";
    dialog.setAttribute("aria-label", "Camera rig calibration");

    const card = document.createElement("div");
    card.className = "rp-card";
    const bodyEl = document.createElement("div");
    const progWrap = document.createElement("div");
    progWrap.hidden = true;
    const progBar = document.createElement("div");
    progBar.className = "rp-bar";
    const progFill = document.createElement("i");
    progBar.appendChild(progFill);
    const progTextEl = document.createElement("div");
    progTextEl.className = "rp-sub";
    const progWarnEl = document.createElement("div");
    progWarnEl.className = "rp-sub";
    progWarnEl.textContent = "The arm is moving on its own; keep clear of the cell.";
    progWrap.append(progBar, progTextEl, progWarnEl);

    const resultEl = document.createElement("div");
    const footRow = document.createElement("div");
    footRow.className = "rp-row";

    // Mounted once and never wiped during 1 Hz polls so E-Stop clicks never drop.
    const estopButton = document.createElement("button");
    estopButton.className = "estop";
    estopButton.dataset.action = "estop";
    estopButton.type = "button";
    estopButton.title = "Emergency stop all connected arms";
    estopButton.textContent = "E-STOP ALL";

    const closeButton = document.createElement("button");
    closeButton.dataset.action = "close";
    closeButton.type = "button";
    closeButton.textContent = "Close";

    footRow.append(estopButton, closeButton);
    card.append(bodyEl, progWrap, resultEl, footRow);
    dialog.appendChild(card);
    document.body.appendChild(dialog);

    let status = null;
    let progress = null;
    let result = null;
    let running = false;
    let posting = false;
    let checkingArm = false;
    let refreshInFlight = false;
    let armedUntil = 0;
    let armTimer = 0;
    let startedAt = 0;
    let poll = null;
    let note = null;
    let armState = null;

    function disarm() {
      armedUntil = 0;
      if (armTimer) {
        clearTimeout(armTimer);
        armTimer = 0;
      }
    }

    function triggerRigEstop() {
      disarm();
      note = "sending emergency /stop to all arms…";
      render();
      sendEmergencyStop(getToken, (ok, msg) => {
        if (ok) {
          note = msg;
          if (status && status.error) status = Object.assign({}, status, { error: null });
        } else {
          note = null;
          status = Object.assign({}, status || {}, { error: msg });
        }
        render();
      });
    }

    estopButton.addEventListener("click", triggerRigEstop);
    closeButton.addEventListener("click", hide);
    dialog.addEventListener("close", disarm);
    dialog.addEventListener("click", (ev) => {
      if (ev.target === dialog && !running && !posting) hide();
    });
    dialog.addEventListener("cancel", (ev) => {
      if (running || posting) {
        ev.preventDefault();
        triggerRigEstop();
      } else {
        disarm();
      }
    });

    function elapsed() {
      if (!startedAt) return "";
      const seconds = Math.max(0, Math.round((Date.now() - startedAt) / 1000));
      return seconds >= 60 ? Math.floor(seconds / 60) + " min " + (seconds % 60) + " s"
        : seconds + " s";
    }

    async function load() {
      const answer = await RebotApi.getJson("/calibrate", getToken, timeoutOpts(4000));
      if (!answer.ok) {
        return { ok: false, error: (answer.data && answer.data.error)
          || ("status " + answer.status) };
      }
      return answer.data;
    }

    async function postJson(url, body) {
      return RebotApi.postJson(url, body, getToken);
    }

    async function checkArm() {
      const answer = await RebotApi.getJson("/pose", getToken, timeoutOpts(4000));
      const data = answer.data || {};
      if (!answer.ok) {
        armState = {
          ok: false,
          refused: answer.status !== 0 && !data.unreachable,
          error: data.error || ("the arm gateway answered " + answer.status),
        };
      } else {
        armState = { ok: true, q: (data.pose || {}).q || [] };
      }
      return armState;
    }

    function progressText() {
      if (!progress) return "starting…";
      const phase = progress.phase === "recording" ? "recording the sweep"
        : progress.phase === "extracting" ? "picking the frames"
        : progress.phase === "moving" ? "moving the arm"
        : progress.phase === "fitting" ? "fitting the rig"
        : "starting";
      const where = progress.pose > 0 && progress.of
        ? "pose " + progress.pose + " of " + progress.of + " · " : "";
      return where + phase + " · " + elapsed();
    }

    function updateProgressInPlace() {
      progWrap.hidden = !running;
      if (!running) return;
      const fraction = progress && progress.of ? Math.min(1, (progress.pose || 0) / progress.of) : 0;
      progFill.style.width = (fraction * 100).toFixed(0) + "%";
      progTextEl.textContent = progressText();
    }

    function detectionTable(data) {
      const detections = data.detections || [];
      if (!detections.length) return "";
      const held = (data.verification || {}).leave_one_out_px || [];
      const rows = ["<table><tr><th>pose</th><th>tip (px)</th><th>from model</th><th>held-out</th></tr>"];
      detections.forEach((item, index) => {
        const value = held[index];
        const flag = value != null && value > 3 ? ' class="rp-bad"' : "";
        rows.push("<tr><td>" + escapeHtml(item.pose) + "</td><td>" + Number(item.u).toFixed(0) + ", "
          + Number(item.v).toFixed(0) + "</td><td>" + Number(item.offset_px || 0).toFixed(0)
          + " px</td><td" + flag + ">" + (value == null ? "—" : Number(value).toFixed(1) + " px")
          + "</td></tr>");
      });
      rows.push("</table>");
      return rows.join("");
    }

    function resultHtml(data) {
      if (!data || data.ok === undefined) return "";
      const method = data.method || (data.rig || {}).method || "tip-sweep";
      if (data.ok) {
        const verification = data.verification || {};
        const predicted = verification.predicted_mm || {};
        const marker = data.marker || {};
        const lines = ['<div class="rp-good" style="font-weight:650">Rig written</div>', '<div class="rp-kv">'];
        lines.push("<span>Fingerprint</span><span>" + escapeHtml((data.rig || {}).fingerprint || "?") + "</span>");
        lines.push("<span>Camera</span><span>" + escapeHtml(data.camera || "?") + "</span>");
        if (method === "base-marker") {
          lines.push("<span>Source</span><span>base tag · "
            + (marker.side_px == null ? "?" : Number(marker.side_px).toFixed(0)) + " px across · "
            + (marker.grazing_deg == null ? "?" : Number(marker.grazing_deg).toFixed(0)) + " deg</span>");
          lines.push("<span>Tag fit</span><span>" + Number(verification.rms_px || 0).toFixed(2)
            + " px corner rms</span>");
        } else {
          const tipList = Array.isArray(data.tip_mm) ? data.tip_mm.map((v) => escapeHtml(v)).join(", ") : "";
          lines.push("<span>Tip</span><span>[" + tipList + "] mm in gripper_end</span>");
          lines.push("<span>Fit</span><span>" + Number(verification.rms_px || 0).toFixed(2) + " px rms"
            + (verification.worst_px == null ? "" : " · " + Number(verification.worst_px).toFixed(1)
              + " px worst held-out") + "</span>");
        }
        if (predicted.centre_mm != null) {
          lines.push("<span>Predicted</span><span>" + escapeHtml(predicted.centre_mm) + " mm at the centre · "
            + escapeHtml(predicted.corner_mm) + " mm at the corner</span>");
        }
        lines.push("</div>");
        if ((data.warnings || []).length) {
          lines.push('<div class="rp-sub rp-warn" style="margin-top:6px">'
            + data.warnings.map((warning) => escapeHtml(warning)).join(" · ") + "</div>");
        }
        lines.push('<div class="rp-sub">Taps now use this rig; nothing needs to be in the frame '
          + "but the target.</div>");
        return lines.join("");
      }

      const lines = ['<div class="rp-bad" style="font-weight:650">Not written</div>'];
      if (data.error) {
        lines.push('<div class="rp-bad" style="margin-top:2px">' + escapeHtml(data.error) + "</div>");
      }
      const verification = data.verification || {};
      if (verification.reasons && verification.reasons.length) {
        lines.push("<ul>" + verification.reasons.map((reason) => "<li>" + escapeHtml(reason) + "</li>").join("") + "</ul>");
      }
      lines.push(detectionTable(data));
      if (verification.reasons && verification.reasons.length) {
        lines.push('<div class="rp-sub" style="margin-top:8px">Nothing was written. '
          + (method === "base-marker"
            ? "Point the camera at the base tag, or run the 8-pose sweep."
            : "Re-run the sweep with the arm still and the tool tip clearly in view. If it "
              + "keeps refusing, that is the tip detector's limit, not the fit's.")
          + "</div>");
      }
      return lines.join("");
    }

    function render() {
      const info = status || {};
      const rig = info.rig;
      const rows = ['<h2>Camera rig &middot; fixed camera</h2>',
        '<div class="rp-sub">For single-frame fitting from the base tag (without moving the arm), '
        + "use <b>Fit rig</b> directly on the Cam 1 or Cam 2 corner badge. Use this card to run "
        + "an 8-pose arm sweep when you want a full multi-pose extrinsics fit. "
        + "<b>Handheld mode does not use this card</b> &mdash; there the base tag sets the camera "
        + "on every tap.</div>",
        '<div class="rp-kv">'];

      rows.push("<span>Arm</span><span>" + (info.execute
        ? (armState && !armState.ok
          ? (armState.refused
            ? 'will move, but <span class="rp-bad">the gateway refused /pose: '
            : 'will move, but <span class="rp-bad">not reachable: ')
            + escapeHtml(armState.error) + "</span>"
          : 'will move &middot; REBOT_EXECUTE=1 on the host and --allow-execute on the edge')
        : 'execution is off, so the sweep cannot run') + "</span>");
      rows.push("<span>Camera</span><span>" + (info.camera ? escapeHtml(info.camera)
        : "not configured (set REBOT_CAMERA)") + "</span>");
      rows.push("<span>Sweep</span><span>" + Number(info.sweep ? info.sweep.poses : 8)
        + " poses &middot; about "
        + (info.sweep && info.sweep.seconds ? Math.round(info.sweep.seconds) : 90)
        + " s of motion</span>");
      rows.push("<span>Current rig</span><span>" + (rig
        ? (rig.method === "base-marker"
          ? escapeHtml(rig.fingerprint || "?") + " · from the base tag"
          : escapeHtml(rig.fingerprint || "?") + " · " + Number(rig.poses || 0) + " poses · "
            + (rig.predicted_mm == null ? "?" : Number(rig.predicted_mm).toFixed(1)) + " mm predicted")
        : "none fitted yet") + "</span>");
      rows.push("</div>");
      if (info.error) rows.push('<div class="rp-bad">' + escapeHtml(info.error) + "</div>");
      if (note) rows.push('<div class="rp-sub rp-warn">' + escapeHtml(note) + "</div>");

      if (!running && cameraMode !== "fixed") {
        rows.push('<div class="rp-sub">The page is set to <b>handheld + base tag</b>: switch '
          + "it on the camera corner badge before fitting a rig for a bolted-down camera.</div>");
      }

      if (!running) {
        const hasMarker = Boolean(info.marker);
        const ready = info.execute && info.camera && hasMarker;
        let hint = "drives the 8-pose sweep seeded from the base marker";
        if (!info.camera) {
          hint = "no camera: set REBOT_CAMERA and restart capture";
        } else if (!info.execute) {
          hint = "execution is off: REBOT_EXECUTE=1 on the host, --allow-execute on the edge";
        } else if (!hasMarker) {
          hint = "no base marker configured; fit from the camera corner badge or configure a marker";
        }
        rows.push('<div class="rp-row"><button class="primary" data-action="run"'
          + (ready ? "" : " disabled") + ">Run the sweep from the base marker</button>"
          + '<span class="rp-sub rp-run-hint' + (ready ? "" : " rp-warn") + '">'
          + escapeHtml(hint) + "</span></div>");
      }

      bodyEl.innerHTML = rows.join("");
      const runButton = bodyEl.querySelector('[data-action="run"]');
      if (runButton) runButton.addEventListener("click", onRun);

      updateProgressInPlace();
      resultEl.innerHTML = resultHtml(result);
      closeButton.textContent = running ? "Hide" : "Close";
    }

    window.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && (running || posting)) {
        ev.preventDefault();
        ev.stopPropagation();
        triggerRigEstop();
      }
    }, true);

    async function refresh() {
      if (refreshInFlight) return;
      refreshInFlight = true;
      try {
        const next = await load();
        if (!next || !next.ok) return;
        status = next;
        progress = next.progress || progress;
        if (!next.running && running) {
          if (posting) return;
          running = false;
          clearInterval(poll);
          poll = null;
          render();
          return;
        }
        if (running) {
          // Update only progress bar + text in place so footer E-Stop stays untouched.
          updateProgressInPlace();
        } else {
          render();
        }
      } finally {
        refreshInFlight = false;
      }
    }

    async function onRun() {
      const hasMarker = Boolean(status && status.marker);
      if (!hasMarker || running || posting || checkingArm) return;
      if (Date.now() > armedUntil) {
        checkingArm = true;
        const btnBefore = bodyEl.querySelector('[data-action="run"]');
        if (btnBefore) btnBefore.disabled = true;
        let arm;
        try {
          arm = await checkArm();
        } finally {
          checkingArm = false;
        }
        if (!dialog.open) return;
        if (!arm.ok) {
          status = Object.assign({}, status, {
            error: (arm.refused ? "the arm gateway refused /pose: " : "the arm is not reachable: ")
              + arm.error,
          });
          render();
          return;
        }
        disarm();
        armedUntil = Date.now() + 15000;
        const current = bodyEl.querySelector('[data-action="run"]');
        if (!current) { disarm(); return; }
        current.disabled = false;
        current.classList.add("armed");
        current.textContent = "Confirm: move the arm";
        const hint = bodyEl.querySelector(".rp-run-hint");
        if (hint) {
          hint.textContent = "click again to start";
          hint.className = "rp-sub rp-run-hint";
        }
        armTimer = setTimeout(() => {
          armTimer = 0;
          if (Date.now() >= armedUntil && !running) {
            armedUntil = 0;
            render();
          }
        }, 15200);
        return;
      }

      disarm();
      running = true;
      posting = true;
      startedAt = Date.now();
      result = null;
      note = null;
      progress = { pose: 0, of: (status && status.sweep ? status.sweep.poses : 8), phase: "starting" };
      render();
      poll = setInterval(refresh, 1000);

      try {
        const answer = await postJson("/calibrate/extrinsics", { confirm: true });
        result = answer.data;
        if (answer.ok) {
          try {
            window.dispatchEvent(new CustomEvent("rebot:rig"));
          } catch (_err) {
            /* ignore */
          }
        }
      } catch (error) {
        result = { ok: false, error: error.message };
      } finally {
        running = false;
        posting = false;
        progress = null;
        clearInterval(poll);
        poll = null;
        const next = await load();
        if (next && next.ok) status = next;
        render();
      }
    }

    async function launch() {
      disarm();
      if (typeof dialog.showModal === "function") {
        if (!dialog.open) dialog.showModal();
      } else {
        dialog.open = true;
      }
      status = await load();
      result = null;
      render();
      if (status && status.running && !poll) {
        running = true;
        startedAt = Date.now();
        progress = status.progress || null;
        poll = setInterval(refresh, 1000);
        render();
      }
    }

    function hide() {
      disarm();
      if (typeof dialog.close === "function") {
        if (dialog.open) dialog.close();
      } else {
        dialog.open = false;
      }
    }

    if (new URLSearchParams(window.location.search).has("rig")) {
      Promise.resolve().then(launch);
    }

    return { open: launch, close: hide };
  }

  window.TapPlanner = { rig: createRig, setMode: setMode, getMode: getMode };
})();
