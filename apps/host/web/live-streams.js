/* Dual-camera WHEP stream controller, stream geometry pin, and annotated frame
 * capture helpers for the /live workstation page.
 *
 * Extracted from live.html so Cam 1 and Cam 2 share one parameterized WHEP
 * connect/disconnect path and one offscreen canvas scratch pool.
 */
(function () {
  "use strict";

  function create(opts) {
    const cams = {
      cam1: {
        key: "cam1",
        label: "Cam 1",
        whepPath: "/whep",
        video: opts.video1,
        hint: opts.hint1,
        hintStartHtml: opts.hint1StartHtml || "",
        connectBtn: opts.connect1Btn,
        fitBtn: opts.fitCam1Btn,
        overlay: opts.reachOverlay1,
        pc: null,
        sessionUrl: null,
      },
      cam2: {
        key: "cam2",
        label: "Cam 2",
        whepPath: "/whep2",
        video: opts.video2,
        hint: opts.hint2,
        hintStartHtml: opts.hint2StartHtml || "",
        connectBtn: opts.connect2Btn,
        fitBtn: opts.fitCam2Btn,
        overlay: opts.reachOverlay2,
        pc: null,
        sessionUrl: null,
      },
    };

    const connectBtn = opts.connectBtn;
    const getToken = opts.getToken || (() => "");
    const api = opts.api;
    const setState = opts.setState || function () {};
    const status = opts.status || function () {};
    const pushChat = opts.pushChat || function () {};
    const setCamMode = opts.setCamMode || function () {};
    const getCamMode = opts.getCamMode || (() => "fixed");
    const streamTurnFor = opts.streamTurnFor || (() => undefined);
    const getMarkersOverlay = opts.getMarkersOverlay || (() => null);
    const isMultiArm = opts.isMultiArm || (() => false);
    const normalizeArmId = opts.normalizeArmId || ((raw, fb) => String(raw || fb || "b601"));
    const armPrefixFor = opts.armPrefixFor || ((id) => String(id || "B").slice(0, 1).toUpperCase());
    const onRenderHost = opts.onRenderHost || function () {};
    const onRenderCamBadges = opts.onRenderCamBadges || function () {};
    const onRenderConnectButton = opts.onRenderConnectButton || function () {};
    const onRenderMarkersCam2 = opts.onRenderMarkersCam2 || function () {};
    const onApplyFusedMode = opts.onApplyFusedMode || function () {};

    function camOf(camKey) {
      return camKey === "cam2" ? cams.cam2 : cams.cam1;
    }

    function hasActivePeer() {
      return Boolean(cams.cam1.pc || cams.cam2.pc);
    }

    function activeConnectionState() {
      return (cams.cam1.pc && cams.cam1.pc.connectionState)
        || (cams.cam2.pc && cams.cam2.pc.connectionState)
        || "connecting";
    }

    /* -------------------------------------------------- stream geometry pin */

    // The stream geometry Cam 1 connected with. A proportional resize is safe,
    // while a quarter turn or crop refuses solves until reconnected.
    let streamPin = null;
    let lastTracedMismatch = "";
    let streamWarned = "";

    function pinStream() {
      const vid = cams.cam1.video;
      const width = Number(vid && vid.videoWidth) || 0;
      const height = Number(vid && vid.videoHeight) || 0;
      streamPin = width && height ? { width: width, height: height } : null;
      if (streamPin && window.RebotTrace) {
        window.RebotTrace.trace("stream_geometry", { width: width, height: height, event: "pin" });
      }
    }

    function streamMismatch() {
      if (!streamPin) return "";
      const vid = cams.cam1.video;
      const width = Number(vid && vid.videoWidth) || 0;
      const height = Number(vid && vid.videoHeight) || 0;
      if (!width || !height) return "the preview has no frame";
      if (width === streamPin.width && height === streamPin.height) return "";
      const shape = window.ReachGeometry
        ? window.ReachGeometry.shapeTurn([streamPin.width, streamPin.height], [width, height])
        : -1;
      if (shape === 0) {
        streamPin = { width: width, height: height };
        if (window.RebotTrace) {
          window.RebotTrace.trace("stream_geometry", { width: width, height: height, event: "repin" });
        }
        return "";
      }
      const problem = "the stream changed from " + streamPin.width + "x" + streamPin.height
        + " to " + width + "x" + height + " since it connected, and that is not a "
        + "proportional resize; disconnect and connect again, and refit the intrinsics "
        + "if the field of view changed";
      if (problem !== lastTracedMismatch) {
        lastTracedMismatch = problem;
        if (window.RebotTrace) {
          window.RebotTrace.trace("stream_geometry", {
            width: width, height: height, event: "mismatch",
          });
        }
      }
      return problem;
    }

    function checkStream() {
      const problem = streamMismatch();
      if (problem && problem !== streamWarned) {
        streamWarned = problem;
        status(problem, "warn");
        pushChat("error", problem);
      } else if (!problem && streamWarned) {
        streamWarned = "";
        status("the stream geometry is usable again", "good");
      }
      return problem;
    }

    if (cams.cam1.video) {
      cams.cam1.video.addEventListener("resize", checkStream);
      cams.cam1.video.addEventListener("loadedmetadata", () => {
        if (!cams.cam1.pc) return;
        pinStream();
        streamWarned = "";
        renderStreamHeader();
        onRenderCamBadges();
        if (cams.cam1.overlay && cams.cam1.overlay.ensureLoaded) cams.cam1.overlay.ensureLoaded().catch(() => {});
      });
    }
    if (cams.cam2.video) {
      cams.cam2.video.addEventListener("loadedmetadata", () => {
        if (!cams.cam2.pc) return;
        renderStreamHeader();
        onRenderCamBadges();
        onRenderMarkersCam2();
        if (cams.cam2.overlay && cams.cam2.overlay.ensureLoaded) cams.cam2.overlay.ensureLoaded().catch(() => {});
      });
    }
    window.addEventListener("orientationchange", checkStream);

    function renderStreamHeader() {
      const v1 = cams.cam1.video;
      const v2 = cams.cam2.video;
      const has1 = Boolean(v1 && v1.videoWidth && v1.videoHeight);
      const has2 = Boolean(v2 && v2.videoWidth && v2.videoHeight);
      if (has1 && has2) {
        setState("Cam 1 + Cam 2", "ok");
      } else if (has1) {
        setState("Cam 1 · " + v1.videoWidth + "x" + v1.videoHeight, "ok");
      } else if (has2) {
        setState("Cam 2 · " + v2.videoWidth + "x" + v2.videoHeight, "ok");
      } else if (hasActivePeer()) {
        const st = activeConnectionState();
        setState(st, st === "connected" ? "ok" : "wait");
      }
      onApplyFusedMode();
    }

    /* -------------------------------------------------- WHEP connections */

    async function deleteWhepSession(whepPath, url) {
      if (!url) return;
      const session = String(url).split("/").filter(Boolean).pop();
      if (!session) return;
      try {
        await window.RebotApi.request(whepPath + "/" + encodeURIComponent(session), {
          method: "DELETE",
        }, getToken);
      } catch (_err) { /* best effort */ }
    }

    async function disconnectCam(camKey) {
      const c = camOf(camKey);
      const connection = c.pc;
      const url = c.sessionUrl;
      c.pc = null;
      c.sessionUrl = null;
      if (c.video) c.video.srcObject = null;
      releaseScratch(c.key);
      if (c.hint) {
        c.hint.hidden = false;
        if (c.hintStartHtml) c.hint.innerHTML = c.hintStartHtml;
      }
      if (c.key === "cam1") {
        streamPin = null;
        streamWarned = "";
      }
      if (connection) {
        connection.ontrack = null;
        connection.onconnectionstatechange = null;
        try { connection.close(); } catch (_err) { /* already closed */ }
      }
      await deleteWhepSession(c.whepPath, url);
      if (c.connectBtn) c.connectBtn.textContent = "↻";
    }

    async function connectCam(camKey, silent) {
      const c = camOf(camKey);
      const other = c.key === "cam1" ? cams.cam2 : cams.cam1;
      if (c.pc) await disconnectCam(c.key);
      if (c.key === "cam1" && connectBtn) connectBtn.disabled = true;
      if (c.connectBtn) {
        c.connectBtn.disabled = true;
        c.connectBtn.textContent = "…";
      }
      if (c.key === "cam1" && !other.pc) setState("connecting", "wait");

      const connection = new RTCPeerConnection({ iceServers: [] });
      c.pc = connection;
      connection.addTransceiver("video", { direction: "recvonly" });
      connection.ontrack = (event) => {
        if (c.pc !== connection) return;
        if (c.video) {
          c.video.srcObject = event.streams[0];
          c.video.play().catch(() => {});
        }
        if (c.hint) c.hint.hidden = true;
      };
      connection.onconnectionstatechange = () => {
        if (c.pc !== connection) return;
        renderStreamHeader();
        onRenderCamBadges();
        onRenderConnectButton();
        if (connection.connectionState === "connected") {
          if (c.hint) c.hint.hidden = true;
        } else if (connection.connectionState === "failed" || connection.connectionState === "disconnected") {
          if (c.hint) {
            c.hint.hidden = false;
            if (c.key === "cam1") {
              c.hint.textContent = "media did not arrive - check UDP 8189 between the phone and this host";
            } else {
              c.hint.innerHTML = c.hintStartHtml;
            }
          }
        }
      };

      try {
        await connection.setLocalDescription(await connection.createOffer());
        await window.RebotApi.waitForIce(connection, 2500);
        if (c.pc !== connection) return;
        const response = await window.RebotApi.request(c.whepPath, {
          method: "POST",
          headers: { "Content-Type": "application/sdp" },
          body: connection.localDescription.sdp,
        }, getToken);
        const loc = response.headers.get("Location");
        if (c.pc !== connection) {
          if (loc) deleteWhepSession(c.whepPath, loc);
          return;
        }
        if (!response.ok) {
          throw new Error(c.whepPath.slice(1) + " " + response.status + ": "
            + (await response.text()).slice(0, 120));
        }
        c.sessionUrl = loc;
        const answerSdp = await response.text();
        if (c.pc !== connection) return;
        await connection.setRemoteDescription({ type: "answer", sdp: answerSdp });
        onRenderConnectButton();
      } catch (error) {
        if (c.pc === connection) {
          await disconnectCam(c.key);
          if (c.key === "cam1" && c.hint && !silent) {
            c.hint.hidden = false;
            c.hint.textContent = String(error.message || error);
          }
          if (c.key === "cam2") {
            if (c.hint) c.hint.hidden = false;
            if (!silent) status("Cam 2 offline (" + String(error.message || error) + ")", "warn");
          } else if (!other.pc && !silent) {
            setState("failed", "");
          }
        } else {
          connection.ontrack = null;
          connection.onconnectionstatechange = null;
          try { connection.close(); } catch (_err) {}
        }
      } finally {
        if (c.connectBtn) {
          c.connectBtn.disabled = false;
          c.connectBtn.textContent = "↻";
        }
        onRenderHost();
        renderStreamHeader();
        onRenderCamBadges();
      }
    }

    async function connect() {
      await Promise.allSettled([connectCam("cam1", true), connectCam("cam2", true)]);
      if (!hasActivePeer()) {
        setState("no camera publishing", "");
        status("neither Cam 1 nor Cam 2 is streaming yet — tap Start streaming on a phone", "warn");
      } else {
        renderStreamHeader();
      }
    }

    async function disconnect() {
      if (connectBtn) connectBtn.disabled = true;
      await Promise.allSettled([disconnectCam("cam1"), disconnectCam("cam2")]);
      setState("idle", "");
      onRenderHost();
      onApplyFusedMode();
      onRenderCamBadges();
    }

    /* -------------------------------------------------- offscreen capture */

    function drawFrameAnnotations(context, width, height, overlay, camTag) {
      const step = Math.max(width, height) >= 1400 ? 200 : 160;
      const fontPx = Math.max(14, Math.round(Math.min(width, height) / 55));
      const projector = overlay || cams.cam1.overlay;
      const isCam2 = camTag === "Cam 2";
      context.save();

      context.lineWidth = 1;
      context.strokeStyle = "rgba(255, 255, 255, 0.24)";
      context.beginPath();
      for (let u = step; u < width; u += step) {
        context.moveTo(u + 0.5, 0);
        context.lineTo(u + 0.5, height);
      }
      for (let v = step; v < height; v += step) {
        context.moveTo(0, v + 0.5);
        context.lineTo(width, v + 0.5);
      }
      context.stroke();

      context.font = "600 " + fontPx + "px ui-monospace, SFMono-Regular, Consolas, monospace";
      context.textBaseline = "middle";
      function labelPill(text, x, y, align) {
        const padX = Math.round(fontPx * 0.35);
        const boxH = Math.round(fontPx * 1.35);
        const textW = context.measureText(text).width;
        const boxW = textW + padX * 2;
        const left = align === "center" ? Math.max(2, Math.min(width - boxW - 2, x - boxW / 2))
          : Math.max(2, x);
        const top = Math.max(2, Math.min(height - boxH - 2, y - boxH / 2));
        context.fillStyle = "rgba(11, 13, 16, 0.72)";
        context.fillRect(left, top, boxW, boxH);
        context.fillStyle = "#e8eaed";
        context.textAlign = "left";
        context.fillText(text, left + padX, top + boxH / 2 + 0.5);
      }
      labelPill((camTag ? camTag + " · " : "") + "u\u2192 v\u2193", 4, Math.round(fontPx * 0.8), "left");
      for (let u = step; u < width - fontPx; u += step) {
        labelPill(String(u), u, Math.round(fontPx * 0.8), "center");
      }
      for (let v = step; v < height - fontPx; v += step) {
        labelPill(String(v), 4, v, "left");
      }

      const markersOverlay = getMarkersOverlay();
      const targets = markersOverlay && Array.isArray(markersOverlay.targets)
        ? markersOverlay.targets : [];
      const prefixed = Boolean(
        isMultiArm() || targets.some((t) => t && t.arm && t.arm !== "b601")
      );
      const armOrds = {};
      const radius = Math.max(12, Math.round(fontPx * 0.95));
      targets.forEach((target) => {
        const arm = normalizeArmId(target && target.arm, "b601");
        armOrds[arm] = (armOrds[arm] || 0) + 1;
        const armOrd = armOrds[arm];
        const lbl = prefixed ? (armPrefixFor(arm) + armOrd) : ("#" + armOrd);
        const viaPrefix = prefixed ? (armPrefixFor(arm) + armOrd) : String(armOrd);
        const projected = (projector && target && Array.isArray(target.tip))
          ? projector.projectPoint(target.tip) : null;
        const px = (projected && Number.isFinite(projected[0]) && Number.isFinite(projected[1]))
          ? projected : (!isCam2 && target && Array.isArray(target.pixel) ? target.pixel : null);
        if (!px || !Number.isFinite(px[0]) || !Number.isFinite(px[1])) return;
        const color = arm !== "b601"
          ? (armOrd % 2 === 1 ? "#c084fc" : "#38bdf8")
          : (armOrd % 2 === 1 ? "#f0b429" : "#45c98a");
        const cx = px[0], cy = px[1];
        context.strokeStyle = "rgba(0, 0, 0, 0.85)";
        context.lineWidth = 4;
        context.beginPath();
        context.moveTo(cx - radius - 5, cy); context.lineTo(cx + radius + 5, cy);
        context.moveTo(cx, cy - radius - 5); context.lineTo(cx, cy + radius + 5);
        context.stroke();
        context.strokeStyle = color;
        context.lineWidth = 2;
        context.beginPath();
        if (arm !== "b601") {
          context.rect(cx - radius, cy - radius, radius * 2, radius * 2);
        } else {
          context.arc(cx, cy, radius, 0, Math.PI * 2);
        }
        context.moveTo(cx - radius - 4, cy); context.lineTo(cx + radius + 4, cy);
        context.moveTo(cx, cy - radius - 4); context.lineTo(cx, cy + radius + 4);
        context.stroke();
        context.fillStyle = color;
        context.beginPath();
        context.arc(cx, cy, 3, 0, Math.PI * 2);
        context.fill();
        labelPill(lbl, cx + radius + 4, cy - radius, "left");

        const vias = target && Array.isArray(target.via) ? target.via : [];
        vias.forEach((viaTip, viaIndex) => {
          const viaPx = projector ? projector.projectPoint(viaTip) : null;
          if (!viaPx || !Number.isFinite(viaPx[0]) || !Number.isFinite(viaPx[1])) return;
          context.save();
          context.setLineDash([5, 4]);
          context.strokeStyle = arm !== "b601" ? "#a78bfa" : "#4ea1ff";
          context.lineWidth = 2;
          context.beginPath();
          context.arc(viaPx[0], viaPx[1], Math.round(radius * 0.75), 0, Math.PI * 2);
          context.stroke();
          context.restore();
          labelPill(viaPrefix + String.fromCharCode(97 + viaIndex),
            viaPx[0] + radius, viaPx[1] - radius * 0.7, "left");
        });
      });

      context.restore();
    }

    const smallFrameScratch = {};
    const frameScratch = {};
    const rawFrameScratch = {};

    function getScratch(map, key, width, height) {
      let entry = map[key];
      if (!entry) {
        const c = document.createElement("canvas");
        entry = { canvas: c, ctx: c.getContext("2d") };
        map[key] = entry;
      }
      if (entry.canvas.width !== width || entry.canvas.height !== height) {
        entry.canvas.width = width;
        entry.canvas.height = height;
      }
      return entry;
    }

    function releaseScratch(key) {
      for (const map of [smallFrameScratch, frameScratch, rawFrameScratch]) {
        const entry = map[key];
        if (entry && entry.canvas) {
          entry.canvas.width = 0;
          entry.canvas.height = 0;
          delete map[key];
        }
      }
    }

    async function canvasToJpegDataUrlAsync(canvas, quality) {
      const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", quality));
      if (!blob) return null;
      return new Promise((resolve, reject) => {
        const fr = new FileReader();
        fr.onload = () => resolve(String(fr.result || ""));
        fr.onerror = () => reject(fr.error || new Error("blob read failed"));
        fr.readAsDataURL(blob);
      });
    }

    function drawRawFrameCanvas(camKey) {
      const c = camOf(camKey);
      const vid = c.video;
      const width = vid && vid.videoWidth;
      const height = vid && vid.videoHeight;
      if (!width || !height) return null;
      const entry = getScratch(rawFrameScratch, c.key, width, height);
      entry.ctx.drawImage(vid, 0, 0, width, height);
      return { canvas: entry.canvas, width: width, height: height, camera: c.key };
    }

    function grabRawFrame(camKey) {
      const drawn = drawRawFrameCanvas(camKey);
      if (!drawn) return null;
      return { url: drawn.canvas.toDataURL("image/jpeg", 0.90), width: drawn.width, height: drawn.height, camera: drawn.camera };
    }

    async function grabRawFrameAsync(camKey) {
      const drawn = drawRawFrameCanvas(camKey);
      if (!drawn) return null;
      const url = await canvasToJpegDataUrlAsync(drawn.canvas, 0.90);
      if (!url) return null;
      return { url: url, width: drawn.width, height: drawn.height, camera: drawn.camera };
    }

    function drawSmallRawCanvas(camKey, maxDim) {
      const c = camOf(camKey);
      const vid = c.video;
      const vw = vid && vid.videoWidth;
      const vh = vid && vid.videoHeight;
      if (!vw || !vh) return null;
      const lim = Number(maxDim) || 640;
      const s = Math.min(1, lim / Math.max(vw, vh));
      const w = Math.max(16, Math.round(vw * s));
      const h = Math.max(16, Math.round(vh * s));
      const entry = getScratch(smallFrameScratch, c.key, w, h);
      entry.ctx.drawImage(vid, 0, 0, w, h);
      return { canvas: entry.canvas, width: w, height: h, camera: c.key };
    }

    function grabSmallRawFrame(camKey, maxDim) {
      const drawn = drawSmallRawCanvas(camKey, maxDim);
      if (!drawn) return null;
      return { url: drawn.canvas.toDataURL("image/jpeg", 0.78), width: drawn.width, height: drawn.height, camera: drawn.camera };
    }

    async function grabSmallRawFrameAsync(camKey, maxDim) {
      const drawn = drawSmallRawCanvas(camKey, maxDim);
      if (!drawn) return null;
      const url = await canvasToJpegDataUrlAsync(drawn.canvas, 0.78);
      if (!url) return null;
      return { url: url, width: drawn.width, height: drawn.height, camera: drawn.camera };
    }

    function drawAnnotatedFrameCanvas(camKey) {
      const c = camOf(camKey);
      const vid = c.video;
      const width = vid && vid.videoWidth;
      const height = vid && vid.videoHeight;
      if (!width || !height) return null;
      const entry = getScratch(frameScratch, c.key, width, height);
      entry.ctx.drawImage(vid, 0, 0, width, height);
      drawFrameAnnotations(entry.ctx, width, height, c.overlay, c.label);
      return { canvas: entry.canvas, width: width, height: height, camera: c.key };
    }

    function grabFrame(camKey) {
      const drawn = drawAnnotatedFrameCanvas(camKey);
      if (!drawn) return null;
      return { url: drawn.canvas.toDataURL("image/jpeg", 0.82), width: drawn.width, height: drawn.height, camera: drawn.camera };
    }

    async function grabFrameAsync(camKey) {
      const drawn = drawAnnotatedFrameCanvas(camKey);
      if (!drawn) return null;
      const url = await canvasToJpegDataUrlAsync(drawn.canvas, 0.82);
      if (!url) return null;
      return { url: url, width: drawn.width, height: drawn.height, camera: drawn.camera };
    }

    function grabFrames() {
      const out = [];
      const f1 = grabFrame("cam1");
      if (f1) out.push(f1);
      const f2 = grabFrame("cam2");
      if (f2) out.push(f2);
      return out;
    }

    async function grabFramesAsync() {
      const [f1, f2] = await Promise.all([grabFrameAsync("cam1"), grabFrameAsync("cam2")]);
      const out = [];
      if (f1) out.push(f1);
      if (f2) out.push(f2);
      return out;
    }

    async function fitCamRig(camKey) {
      const c = camOf(camKey);
      const btn = c.fitBtn;
      if (btn) {
        btn.disabled = true;
        btn.textContent = "Fitting…";
      }
      try {
        const payload = { camera: c.key };
        const raw = await grabRawFrameAsync(c.key);
        if (raw && raw.url) {
          payload.frame_b64 = raw.url;
          const t = streamTurnFor(c.key);
          if (Number.isFinite(Number(t))) payload.turn = t;
        }
        const resp = await api("/capture/pose", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const data = await resp.json().catch(() => ({}));
        if (!resp.ok || !data.ok || !data.written) {
          throw new Error(data.error
            || ((data.marker && data.marker.error) || ("could not solve " + c.label + " rig from base tag")));
        }
        if (window.RebotConfig) window.RebotConfig.invalidate();
        window.dispatchEvent(new CustomEvent("rebot:rig", { detail: { camera: c.key } }));
        setCamMode(c.key, "fixed", false);
        const rms = data.marker && Number.isFinite(Number(data.marker.rms_px))
          ? (" · rms " + Number(data.marker.rms_px).toFixed(2) + " px") : "";
        status(c.label + " fixed rig fitted from base tag" + rms, "good");
      } catch (err) {
        status("Fit " + c.label + " rig failed: " + err.message, "bad");
      } finally {
        if (btn) {
          btn.disabled = false;
          btn.textContent = "Fit rig";
        }
        onRenderCamBadges();
      }
    }

    return {
      connectCam: connectCam,
      disconnectCam: disconnectCam,
      connect: connect,
      disconnect: disconnect,
      hasActivePeer: hasActivePeer,
      activeConnectionState: activeConnectionState,
      getCamMode: getCamMode,
      pinStream: pinStream,
      streamMismatch: streamMismatch,
      checkStream: checkStream,
      renderStreamHeader: renderStreamHeader,
      fitCamRig: fitCamRig,
      grabRawFrame: grabRawFrame,
      grabRawFrameAsync: grabRawFrameAsync,
      grabSmallRawFrame: grabSmallRawFrame,
      grabSmallRawFrameAsync: grabSmallRawFrameAsync,
      grabFrame: grabFrame,
      grabFrameAsync: grabFrameAsync,
      grabFrames: grabFrames,
      grabFramesAsync: grabFramesAsync,
    };
  }

  window.RebotLiveStreams = { create: create };
})();
