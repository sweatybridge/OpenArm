/* Tap a point in a video and plan the arm there.
 *
 * Shared by the phone page and the workstation viewer: both decode the same
 * stream, so both can grab the frame under the finger and post it. The module
 * owns the tap marker, the "planning" state and the result panel; the page only
 * supplies the <video> element, a stage to listen on, and the token.
 *
 *   const planner = TapPlanner.create({video, stage, token, onStatus});
 *   planner.enable();
 *
 * `onPose(T_base_cam, source)` is optional: it fires for every solved frame,
 * including a tap the arm refuses, so an overlay can follow a handheld camera.
 * `height()` is optional: the approach height the page's own control shows, in
 * metres above the worktop. It becomes `hover_m` on the plan; without it the
 * host's default applies. A page that drives taps itself keeps this planner
 * disabled and calls `plan()` (and `mark()`) from its gesture owner.
 *
 * Flow: tap -> canvas grab -> POST /capture -> POST /plan -> panel.
 * The panel's Execute button is a two-step confirm and only appears when the
 * server says execution is enabled (REBOT_EXECUTE=1).
 */
(function () {
  "use strict";

  const STYLE = `
  .tp-marker{position:fixed;width:40px;height:40px;margin:-20px 0 0 -20px;border:2px solid #f0b429;
    border-radius:50%;pointer-events:none;z-index:40;box-shadow:0 0 0 1px rgba(0,0,0,.55);}
  .tp-marker::before,.tp-marker::after{content:"";position:absolute;background:#f0b429;}
  .tp-marker::before{left:50%;top:-7px;width:2px;height:54px;margin-left:-1px;}
  .tp-marker::after{top:50%;left:-7px;height:2px;width:54px;margin-top:-1px;}
  .tp-panel{position:absolute;left:10px;right:10px;bottom:10px;z-index:45;
    background:rgba(16,20,26,.94);border:1px solid #2b323c;border-radius:12px;
    padding:10px 12px;color:#e8eaed;font:13px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
    box-shadow:0 8px 24px rgba(0,0,0,.45);}
  .tp-panel[hidden]{display:none;}
  .tp-panel .tp-title{font-weight:650;margin-bottom:2px;}
  .tp-panel .tp-meta{color:#9aa4b2;font-size:12px;}
  .tp-panel .tp-error{color:#ff6b6b;}
  .tp-panel .tp-row{display:flex;gap:8px;margin-top:8px;flex-wrap:wrap;}
  .tp-panel button{font:inherit;font-size:12.5px;font-weight:600;padding:8px 12px;border-radius:9px;
    border:1px solid #2b323c;background:#1b2027;color:#e8eaed;cursor:pointer;touch-action:manipulation;}
  .tp-panel button.primary{background:#4ea1ff;border-color:#4ea1ff;color:#04121f;}
  .tp-panel button.armed{background:#ff6b6b;border-color:#ff6b6b;color:#210404;}
  .tp-panel button.estop,.rp-card button.estop{background:#7a141c;border-color:#ff6b6b;color:#fff;}
  .tp-panel button:disabled{opacity:.45;cursor:default;}
  .tp-panel a{color:#4ea1ff;text-decoration:none;}
  .rp-open{position:fixed;right:14px;bottom:14px;z-index:44;font:600 12.5px/1 system-ui,-apple-system,
    "Segoe UI",Roboto,sans-serif;padding:10px 13px;border-radius:10px;border:1px solid #2b323c;
    background:rgba(16,20,26,.9);color:#cfd6e0;cursor:pointer;backdrop-filter:blur(6px);
    touch-action:manipulation;}
  .rp-open:hover{color:#fff;border-color:#4ea1ff;}
  .rp-overlay{position:fixed;left:0;top:0;right:0;bottom:0;z-index:60;background:rgba(6,9,13,.72);
    overflow:auto;padding:16px;}
  .rp-overlay[hidden]{display:none;}
  .rp-card{box-sizing:border-box;width:auto;max-width:560px;margin:6vh auto 24px;white-space:normal;
    background:#12171d;border:1px solid #2b323c;border-radius:14px;padding:16px 18px;color:#e8eaed;
    font:13px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
    box-shadow:0 20px 60px rgba(0,0,0,.6);}
  .rp-card h2{font-size:15px;margin:0 0 2px;}
  .rp-card .rp-sub{color:#9aa4b2;font-size:12px;}
  .rp-card .rp-kv{display:grid;grid-template-columns:104px 1fr;gap:3px 10px;font-size:12.5px;margin:10px 0;}
  .rp-card .rp-kv span:nth-child(odd){color:#9aa4b2;}
  .rp-card input{box-sizing:border-box;width:64px;font:inherit;font-size:12.5px;padding:5px 6px;
    border-radius:7px;border:1px solid #2b323c;background:#0d1116;color:#e8eaed;}
  .rp-card .rp-row{display:flex;gap:8px;margin-top:10px;flex-wrap:wrap;align-items:center;}
  .rp-card button{box-sizing:border-box;font:inherit;font-size:12.5px;font-weight:600;padding:8px 12px;
    border-radius:9px;border:1px solid #2b323c;background:#1b2027;color:#e8eaed;cursor:pointer;
    touch-action:manipulation;}
  .rp-card button.primary{background:#4ea1ff;border-color:#4ea1ff;color:#04121f;}
  .rp-card button.armed{background:#ff6b6b;border-color:#ff6b6b;color:#210404;}
  .rp-card button:disabled{opacity:.45;cursor:default;}
  .rp-card .rp-bar{height:6px;border-radius:3px;background:#1b2027;overflow:hidden;margin:10px 0 6px;}
  .rp-card .rp-bar i{display:block;height:100%;background:#4ea1ff;width:0;transition:width .3s ease;}
  .rp-card .rp-good{color:#45c98a;}
  .rp-card .rp-bad{color:#ff6b6b;}
  .rp-card .rp-warn{color:#f0b429;}
  .rp-card ul{margin:6px 0 0 18px;padding:0;}
  .rp-card table{width:100%;border-collapse:collapse;font-size:12px;margin-top:8px;}
  .rp-card th,.rp-card td{text-align:left;padding:3px 6px;border-bottom:1px solid #1f252d;}
  .rp-card th{color:#9aa4b2;font-weight:600;}
  .rp-card code{background:#0d1116;padding:1px 5px;border-radius:4px;font-size:11.5px;
    display:inline-block;word-break:break-all;}
  .rp-sep{height:1px;background:#1f252d;margin:14px 0 10px;}
  .rp-shot-wrap{position:relative;margin-top:8px;border-radius:8px;overflow:hidden;
    background:#0d1116;}
  .rp-shot{display:block;width:100%;height:auto;cursor:crosshair;}
  .rp-pin{position:absolute;width:20px;height:20px;margin:-10px 0 0 -10px;border:2px solid #f0b429;
    border-radius:50%;pointer-events:none;box-shadow:0 0 0 1px rgba(0,0,0,.6);}
  .rp-pin::before,.rp-pin::after{content:"";position:absolute;background:#f0b429;}
  .rp-pin::before{left:50%;top:-6px;width:2px;height:32px;margin-left:-1px;}
  .rp-pin::after{top:50%;left:-6px;height:2px;width:32px;margin-top:-1px;}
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
      const answer = await RebotApi.postJson("/stop", { arm: "all" }, getToken);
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

  /* --------------------------------------------------------------- the rig
   *
   * Fitting the camera is a two-minute machine operation with nobody at the
   * panel, so it gets its own overlay rather than a chip: one button, a state
   * card, one confirmed POST, and a progress line that keeps up with the arm.
   * The panel is created by `create()`, so both pages have it without knowing.
   */

  // How a tap becomes a point: "fixed" projects through the rig a sweep fitted;
  // "handheld" solves the camera from the base marker in the tapped frame. Both
  // end with the tool tip 4 cm above the tapped place. The page owns the choice
  // (a chip), because it applies to every tap, not to the rig card.
  let cameraMode = "handheld";

  function setMode(value) {
    cameraMode = value === "fixed" ? "fixed" : "handheld";
    return cameraMode;
  }

  function getMode() {
    return cameraMode;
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

    const overlay = document.createElement("div");
    overlay.className = "rp-overlay";
    overlay.hidden = true;
    document.body.appendChild(overlay);

    let status = null;
    let progress = null;
    let result = null;
    let running = false;
    let posting = false;
    let armedUntil = 0;
    let startedAt = 0;
    let poll = null;
    let note = null;          // message from the last sweep
    let armState = null;      // {ok, q} or {ok: false, error}: can the gateway see the arm?

    function elapsed() {
      if (!startedAt) return "";
      const seconds = Math.max(0, Math.round((Date.now() - startedAt) / 1000));
      return seconds >= 60 ? Math.floor(seconds / 60) + " min " + (seconds % 60) + " s"
        : seconds + " s";
    }

    async function load() {
      const answer = await RebotApi.getJson("/calibrate", getToken);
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
      const answer = await RebotApi.getJson("/pose", getToken);
      const data = answer.data || {};
      if (!answer.ok) {
        armState = {
          ok: false,
          // "Refused" and "unreachable" are different problems: a 404 is a
          // route that is not there, a network error is a host that is not.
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
      return escapeHtml(where + phase) + " · " + elapsed();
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
          lines.push("<span>Tip</span><span>[" + (data.tip_mm || []).join(", ") + "] mm in gripper_end</span>");
          lines.push("<span>Fit</span><span>" + Number(verification.rms_px || 0).toFixed(2) + " px rms"
            + (verification.worst_px == null ? "" : " · " + Number(verification.worst_px).toFixed(1)
              + " px worst held-out") + "</span>");
        }
        if (predicted.centre_mm != null) {
          lines.push("<span>Predicted</span><span>" + predicted.centre_mm + " mm at the centre · "
            + predicted.corner_mm + " mm at the corner</span>");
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
            ? "Point the camera at the base tag, or tap the tool tip and run the sweep."
            : "Re-run the sweep with the arm still and the tool tip clearly in view. If it "
              + "keeps refusing, that is the tip detector's limit, not the fit's.")
          + "</div>");
      }
      return lines.join("");
    }

    function detectionTable(data) {
      const detections = data.detections || [];
      if (!detections.length) return "";
      const held = (data.verification || {}).leave_one_out_px || [];
      const rows = ["<table><tr><th>pose</th><th>tip (px)</th><th>from model</th><th>held-out</th></tr>"];
      detections.forEach((item, index) => {
        const value = held[index];
        const flag = value != null && value > 3 ? ' class="rp-bad"' : "";
        rows.push("<tr><td>" + item.pose + "</td><td>" + Number(item.u).toFixed(0) + ", "
          + Number(item.v).toFixed(0) + "</td><td>" + Number(item.offset_px || 0).toFixed(0)
          + " px</td><td" + flag + ">" + (value == null ? "—" : Number(value).toFixed(1) + " px")
          + "</td></tr>");
      });
      rows.push("</table>");
      return rows.join("");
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
      rows.push("<span>Sweep</span><span>" + (info.sweep ? info.sweep.poses : 8)
        + " poses &middot; about "
        + (info.sweep && info.sweep.seconds ? Math.round(info.sweep.seconds) : 90)
        + " s of motion</span>");
      rows.push("<span>Current rig</span><span>" + (rig
        ? (rig.method === "base-marker"
          ? escapeHtml(rig.fingerprint || "?") + " · from the base tag"
          : escapeHtml(rig.fingerprint || "?") + " · " + (rig.poses || 0) + " poses · "
            + (rig.predicted_mm == null ? "?" : Number(rig.predicted_mm).toFixed(1)) + " mm predicted")
        : "none fitted yet") + "</span>");
      rows.push("</div>");
      if (info.error) rows.push('<div class="rp-bad">' + escapeHtml(info.error) + "</div>");
      if (note) rows.push('<div class="rp-sub rp-warn">' + escapeHtml(note) + "</div>");

      if (!running && cameraMode !== "fixed") {
        rows.push('<div class="rp-sub">The page is set to <b>handheld + base tag</b>: switch '
          + "it on the camera corner badge before fitting a rig for a bolted-down camera.</div>");
      }

      if (running) {
        const fraction = progress && progress.of ? Math.min(1, (progress.pose || 0) / progress.of) : 0;
        rows.push('<div class="rp-bar"><i style="width:' + (fraction * 100).toFixed(0) + '%"></i></div>');
        rows.push('<div class="rp-sub">' + progressText() + "</div>");
        rows.push('<div class="rp-sub">The arm is moving on its own; keep clear of the cell.</div>');
      } else {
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

      rows.push(resultHtml(result));
      rows.push('<div class="rp-row">'
        + '<button class="estop" data-action="estop" type="button" title="Emergency stop all connected arms">E-STOP ALL</button>'
        + '<button data-action="close" type="button">'
        + (running ? "Hide" : "Close") + "</button></div>");

      overlay.innerHTML = '<div class="rp-card">' + rows.join("") + "</div>";
      const runButton = overlay.querySelector('[data-action="run"]');
      if (runButton) runButton.addEventListener("click", onRun);
      const estopButton = overlay.querySelector('[data-action="estop"]');
      if (estopButton) {
        estopButton.addEventListener("click", () => {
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
        });
      }
      overlay.querySelector('[data-action="close"]').addEventListener("click", hide);
    }

    window.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && (running || posting)) {
        ev.preventDefault();
        ev.stopPropagation();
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
    }, true);

    async function refresh() {
      const next = await load();
      if (!next || !next.ok) return;
      status = next;
      progress = next.progress || progress;
      if (!next.running && running) {
        // A sweep this panel started is settled by its own POST; one it merely
        // adopted has to end here, or it would spin forever.
        if (posting) return;
        running = false;
        clearInterval(poll);
        poll = null;
      }
      render();
    }

    async function onRun() {
      const hasMarker = Boolean(status && status.marker);
      if (!hasMarker) return;
      const now = Date.now();
      if (now > armedUntil) {
        // Check the arm *before* arming: a gateway that cannot see the edge is
        // the usual reason a sweep goes nowhere, and it should be said now.
        const arm = await checkArm();
        if (!arm.ok) {
          status = Object.assign({}, status, {
            error: (arm.refused ? "the arm gateway refused /pose: " : "the arm is not reachable: ")
              + arm.error,
          });
          render();
          return;
        }
        armedUntil = now + 15000;
        // Re-query: the card may have been re-rendered while we waited, and an
        // event's `currentTarget` is null by then anyway.
        const current = overlay.querySelector('[data-action="run"]');
        if (!current) return;
        current.classList.add("armed");
        current.textContent = "Confirm: move the arm";
        const hint = overlay.querySelector(".rp-run-hint");
        if (hint) {
          hint.textContent = "click again to start";
          hint.className = "rp-sub rp-run-hint";
        }
        setTimeout(() => {
          if (Date.now() >= armedUntil && !running) render();
        }, 15200);
        return;
      }

      armedUntil = 0;
      running = true;
      posting = true;
      startedAt = Date.now();
      result = null;
      note = null;
      progress = { pose: 0, of: (status && status.sweep ? status.sweep.poses : 8), phase: "starting" };
      render();
      poll = setInterval(refresh, 1000);

      const body = { confirm: true };

      try {
        const answer = await postJson("/calibrate/extrinsics", body);
        result = answer.data;
        if (answer.ok) {
          // A new rig is live without a restart; the reach overlay can drop
          // its "tap once" state and use the fixed camera immediately.
          try {
            window.dispatchEvent(new CustomEvent("rebot:rig"));
          } catch (error) {
            /* older browsers without CustomEvent still get the rest */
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
      overlay.hidden = false;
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
      overlay.hidden = true;
    }

    // `?rig=1` opens it straight away: a bookmark on the workstation lands on
    // the one thing that has to be done before a tap means anything.
    if (new URLSearchParams(window.location.search).has("rig")) {
      Promise.resolve().then(launch);
    }

    return { open: launch, close: hide };
  }

  function create(options) {
    styleOnce();
    const video = options.video;
    const stage = options.stage;
    const status = options.onStatus || function () {};
    const token = options.token || (() => "");
    const heightAt = options.height || null;

    const marker = document.createElement("div");
    marker.className = "tp-marker";
    marker.hidden = true;
    document.body.appendChild(marker);

    const panel = document.createElement("div");
    panel.className = "tp-panel";
    panel.hidden = true;
    stage.appendChild(panel);

    let enabled = false;
    let busy = false;
    let point = null;
    let result = null;
    let resultStopGen = 0;
    let tapStopGen = 0;
    let armedUntil = 0;

    window.addEventListener("rebot:estop", () => {
      tapStopGen += 1;
      armedUntil = 0;
    });

    function onTapEstop() {
      tapStopGen += 1;
      armedUntil = 0;
      status("sending emergency /stop to all arms…", "bad");
      sendEmergencyStop(token, (ok, msg) => {
        status(msg, ok ? "warn" : "bad");
      });
    }

    window.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && busy) {
        ev.preventDefault();
        ev.stopPropagation();
        onTapEstop();
      }
    }, true);

    function placeMarker() {
      if (!point || !video.videoWidth) {
        marker.hidden = true;
        return;
      }
      const at = RebotVideo.viewportPoint(video, point.u, point.v);
      if (!at) {
        marker.hidden = true;
        return;
      }
      marker.style.left = at.x + "px";
      marker.style.top = at.y + "px";
      marker.hidden = false;
    }

    function hidePanel() {
      panel.hidden = true;
      panel.innerHTML = "";
      result = null;
    }

    function format(point) {
      return "[" + point.map((value) => (value >= 0 ? "+" : "") + value.toFixed(3)).join(" ") + "] m";
    }

    function withHeight(body) {
      // The page's control is the truth when it has one: an operator who moved
      // the badge expects the next tap to end there, not at the host's default.
      const hover = heightAt ? Number(heightAt()) : NaN;
      if (Number.isFinite(hover) && hover >= 0) body.hover_m = hover;
      if (typeof options.planOptions === "function") {
        const extra = options.planOptions();
        if (extra && typeof extra === "object") body.options = extra;
      }
      return body;
    }

    function showResult(data) {
      result = data;
      resultStopGen = tapStopGen;
      const summary = data.plan && data.plan.summary;
      const lines = [];
      if (summary) {
        lines.push('<div class="tp-title">Target ' + format(summary.target) + "</div>");
        lines.push('<div class="tp-meta">' + summary.waypoints + " waypoints · "
          + summary.duration_s.toFixed(1) + " s · worst IK "
          + (summary.worst_ik_m * 1000).toFixed(1) + " mm · peak "
          + summary.peak_tau.toFixed(1) + " N·m</div>");
      }
      const buttons = [];
      if (data.execute && data.plan && data.plan.id) {
        buttons.push('<button class="primary" data-action="execute">Move the arm</button>');
      }
      if (data.preview) {
        buttons.push('<a href="' + data.preview + '" target="_blank" rel="noreferrer">'
          + "<button type=\"button\">Annotated frame</button></a>");
      }
      buttons.push('<button class="estop" data-action="estop" type="button" title="Emergency stop all connected arms">E-STOP ALL</button>');
      buttons.push('<button data-action="dismiss">Dismiss</button>');
      panel.innerHTML = lines.join("") + '<div class="tp-row">' + buttons.join("") + "</div>";
      panel.hidden = false;

      panel.querySelectorAll("button[data-action]").forEach((button) => {
        if (button.dataset.action === "dismiss") button.addEventListener("click", hidePanel);
        if (button.dataset.action === "execute") button.addEventListener("click", () => onExecute(button));
        if (button.dataset.action === "estop") button.addEventListener("click", onTapEstop);
      });
    }

    function showError(message, preview) {
      panel.innerHTML = '<div class="tp-title tp-error">No plan</div>'
        + '<div class="tp-meta">' + escapeHtml(message) + "</div>"
        + '<div class="tp-row">'
        + (preview ? '<a href="' + preview + '" target="_blank" rel="noreferrer"><button type="button">Annotated frame</button></a>' : "")
        + '<button class="estop" data-action="estop" type="button" title="Emergency stop all connected arms">E-STOP ALL</button>'
        + '<button data-action="dismiss">Dismiss</button></div>';
      panel.hidden = false;
      panel.querySelector('[data-action="dismiss"]').addEventListener("click", hidePanel);
      panel.querySelector('[data-action="estop"]').addEventListener("click", onTapEstop);
    }

    function reportPose(data) {
      // A solved frame carries T_base_cam whether or not the arm can reach the
      // tap; handheld mode has no other way to know the camera pose.
      if (!data || !data.target || !Array.isArray(data.target.T_base_cam)) return;
      if (typeof options.onPose !== "function") return;
      try {
        options.onPose(data.target.T_base_cam, data.target.source);
      } catch (error) {
        /* the overlay is a hint; a failure here must not lose the plan */
      }
    }

    async function planAt(tapped) {
      if (busy) return;
      busy = true;
      panel.hidden = true;
      try {
        status("capturing the frame under the tap", "");
        const frame = await RebotVideo.grabBlob(video);

        const form = new FormData();
        const turn = options.turn ? Number(options.turn()) : NaN;
        form.append("meta", JSON.stringify({
          purpose: "plan",
          capturedAt: new Date().toISOString(),
          image_size: [frame.width, frame.height],
          tap: tapped,
          source: options.source || "tap",
          // The correction the frame needs to reach the calibration grid, so the
          // host does not have to guess the sign from the frame size. Unknown is
          // omitted, never 0: a declared 0 is a claim the host trusts.
          turns: Number.isFinite(turn) ? (((Math.round(turn) % 4) + 4) % 4) : undefined,
          settings: video.videoWidth ? {
            width: video.videoWidth, height: video.videoHeight,
          } : {},
        }));
        form.append("frame", frame.blob, "frame.jpg");

        const upload = await RebotApi.postForm("/capture", form, token);
        const saved = upload.data || {};
        if (!upload.ok) throw new Error(saved.error || ("upload failed: " + upload.status));
        status("capture " + saved.id + ", locating the target", "");

        const answer = await RebotApi.postJson("/plan",
          withHeight({ capture: saved.id, mode: cameraMode }), token);
        reportPose(answer.data);
        if (!answer.ok) {
          status(answer.data.error || "no plan", "bad");
          showError(answer.data.error || ("plan failed: " + answer.status), answer.data.preview);
          return;
        }
        const data = answer.data;
        status("plan ready: " + data.plan.summary.waypoints + " waypoints", "good");
        showResult(data);
        if (options.onResult) options.onResult(data);
      } catch (error) {
        status("tap failed: " + error.message, "bad");
        showError(error.message);
      } finally {
        busy = false;
      }
    }

    async function onExecute(button) {
      if (!result || !result.plan) return;
      if (resultStopGen !== tapStopGen) {
        status("aborted: emergency stop was triggered after planning; tap again to re-plan", "bad");
        showError("Emergency stop was triggered after this plan was generated; tap again to re-plan.");
        return;
      }
      const now = Date.now();
      if (now > armedUntil) {
        // Two steps on purpose: the second click is the one that moves steel.
        armedUntil = now + 5000;
        button.classList.add("armed");
        button.textContent = "Confirm: move now";
        setTimeout(() => {
          if (Date.now() >= armedUntil) {
            button.classList.remove("armed");
            button.textContent = "Move the arm";
          }
        }, 5200);
        return;
      }
      if (busy) return;
      armedUntil = 0;
      if (resultStopGen !== tapStopGen) {
        status("aborted before /execute: emergency stop was triggered", "bad");
        return;
      }
      busy = true;
      button.disabled = true;
      button.textContent = "Moving...";
      status("executing " + result.plan.id + " on the arm", "warn");
      try {
        const answer = await RebotApi.postJson("/execute", { id: result.plan.id }, token);
        if (!answer.ok) throw new Error(answer.data.error || ("execute failed: " + answer.status));
        status("arm finished: " + result.plan.id, "good");
        button.textContent = "Done";
        if (answer.data.log) {
          const logLine = document.createElement("div");
          logLine.className = "tp-meta";
          logLine.textContent = String(answer.data.log).split("\n").filter(Boolean).slice(-2).join(" · ");
          panel.appendChild(logLine);
        }
      } catch (error) {
        status("execute failed: " + error.message, "bad");
        button.disabled = false;
        button.textContent = "Move the arm";
        showError(error.message);
      } finally {
        busy = false;
      }
    }

    function onPointer(event) {
      if (!enabled || busy) return;
      const tapped = RebotVideo.videoPoint(video, event.clientX, event.clientY);
      if (!tapped) return;
      point = tapped;
      placeMarker();
      planAt(tapped);
    }

    stage.addEventListener("pointerdown", onPointer);
    window.addEventListener("resize", placeMarker);

    // Both pages get the rig panel from here: one button, one API, no page code.
    const rigPanel = createRig(options.token);

    return {
      enable() { enabled = true; },
      disable() { enabled = false; },
      clear() { point = null; marker.hidden = true; hidePanel(); },
      // A page that owns the gesture can still show where the tap landed.
      mark(tapped) {
        if (!tapped) return;
        point = tapped;
        placeMarker();
      },
      get point() { return point; },
      plan: planAt,
      rig: rigPanel,
    };
  }

  window.TapPlanner = { create: create, rig: createRig, setMode: setMode, getMode: getMode };
})();
