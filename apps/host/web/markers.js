/* Numbered markers on the phone preview, and nothing else.
 *
 * A tap asks `locate.js` for the tool-tip position in the arm base frame, using
 * the camera pose the page already has (fixed rig or the base tag in that frame).
 * No frame is uploaded per marker. Each pin is drawn at the projection of its
 * base-frame tip target, not at the raw finger pixel; the reach overlay's live
 * pose reprojects the pins as the phone moves. The pins are DOM elements so they
 * stay crisp and can be numbered; the overlay canvas below them is untouched.
 *
 * The page owns what Start does. This module only answers: how many markers,
 * which targets, and is a locate still in flight? It also no longer listens for
 * pointerdown itself: the page routes a tap here from the height control, so a
 * tap and a tap-and-drag can be told apart. In via mode a tap attaches a
 * pass-through point to the last marker -- on the way to it, not after it.
 */
(function () {
  "use strict";

  const videoTools = (typeof window !== "undefined" && window.RebotVideo) || null;
  const MAX_MARKERS = 20;
  const MAX_PER_ARM = 10;
  const MAX_VIAS = 5;

  function normArmId(raw) {
    const s = String(raw || "").trim().toLowerCase();
    return s || "b601";
  }

  function armPrefix(armId) {
    const id = normArmId(armId);
    if (id === "b601") return "B";
    if (id === "so101") return "S";
    return id.slice(0, 1).toUpperCase();
  }

  function reverseTargets(targets) {
    if (!Array.isArray(targets) || !targets.length) return [];
    const n = targets.length;
    const out = [];
    for (let i = 0; i < n; i += 1) {
      const origIdx = n - 1 - i;
      const src = targets[origIdx];
      const copy = Object.assign({}, src);
      delete copy.via;
      if (i > 0) {
        // Leg from original marker (origIdx + 1) back to origIdx traverses
        // (origIdx + 1)'s incoming vias in reverse order.
        const prevOrig = targets[origIdx + 1];
        if (prevOrig && Array.isArray(prevOrig.via) && prevOrig.via.length) {
          copy.via = prevOrig.via.slice().reverse();
        }
      }
      out.push(copy);
    }
    return out;
  }

  function create(options) {
    const video = options.video;
    const stage = options.stage;
    const container = options.pins;
    const status = options.onStatus || function () {};
    const onChange = options.onChange || function () {};
    const onRender = options.onRender || function () {};
    const projectPoint = options.project || null;
    const heightAt = options.height || null;
    const locate = options.locate || null;
    const isMultiArmMode = typeof options.isMultiArm === "function"
      ? options.isMultiArm : function () { return false; };

    const markers = [];
    let activeArm = normArmId(options.defaultArm || "b601");
    let busy = false;
    let enabled = true;
    let calibrating = false;
    let viaMode = false;            // taps attach vias to the last marker
    let generation = 0;             // invalidates a locate that a clear overtook
    // Re-projection is driven by marker edits, resize, and handheld onPose updates (no 30 Hz polling).

    function markerArm(marker) {
      return normArmId((marker && (marker.arm || (marker.target && marker.target.arm))) || "b601");
    }

    function showArmPrefix() {
      if (isMultiArmMode()) return true;
      for (let i = 0; i < markers.length; i += 1) {
        if (markerArm(markers[i]) !== "b601") return true;
      }
      return false;
    }

    function perArmIndexOf(markerIdx) {
      const arm = markerArm(markers[markerIdx]);
      let k = 0;
      for (let i = 0; i <= markerIdx; i += 1) {
        if (markerArm(markers[i]) === arm) k += 1;
      }
      return k;
    }

    function countForArm(armId) {
      const arm = normArmId(armId);
      let n = 0;
      for (let i = 0; i < markers.length; i += 1) {
        if (markerArm(markers[i]) === arm) n += 1;
      }
      return n;
    }

    function lastMarkerIndexForArm(armId) {
      if (!armId) return markers.length - 1;
      const arm = normArmId(armId);
      for (let i = markers.length - 1; i >= 0; i -= 1) {
        if (markerArm(markers[i]) === arm) return i;
      }
      return -1;
    }

    function labelFor(armId, armOrdinal) {
      return showArmPrefix() ? (armPrefix(armId) + armOrdinal) : String(armOrdinal);
    }

    function pixelOf(entry, tip) {
      if (projectPoint) {
        try {
          const live = projectPoint(tip);
          if (live && Number.isFinite(live[0]) && Number.isFinite(live[1])) {
            return live;
          }
        } catch (error) {
          // Fall back to the capture's own projection/tap.
        }
      }
      if (entry.pixel && Number.isFinite(entry.pixel[0]) && Number.isFinite(entry.pixel[1])) {
        return entry.pixel;
      }
      return [entry.u, entry.v];
    }

    function projectedPixel(marker) {
      return pixelOf(marker, marker.target.tip);
    }

    function projectToScreen(frame, hostRect, u, v) {
      if (videoTools.screenPointWithRects && frame && hostRect) {
        return videoTools.screenPointWithRects(frame, hostRect, u, v);
      }
      return videoTools.screenPoint(video, stage, u, v);
    }

    const pinPool = [];
    let renderedCount = -1;

    function syncPinNode(el, className, x, y, label, title) {
      if (el.className !== className) el.className = className;
      const tr = "translate3d(" + x + "px," + y + "px,0)";
      if (el.style.transform !== tr) el.style.transform = tr;
      if (el.textContent !== label) el.textContent = label;
      if (title !== undefined && el.title !== title) el.title = title;
    }

    function render() {
      if (!container) return;
      const frame = videoTools.placement ? videoTools.placement(video) : null;
      const hostRect = (stage && stage.getBoundingClientRect) ? stage.getBoundingClientRect() : null;
      const prefixed = showArmPrefix();
      const armOrdinals = {};
      const specs = [];
      markers.forEach((marker) => {
        const arm = markerArm(marker);
        armOrdinals[arm] = (armOrdinals[arm] || 0) + 1;
        const armOrd = armOrdinals[arm];
        const pinLabel = prefixed ? (armPrefix(arm) + armOrd) : String(armOrd);
        const pixel = projectedPixel(marker);
        const point = projectToScreen(frame, hostRect, pixel[0], pixel[1]);
        if (!point) return;
        const act = (marker.target && marker.target.action)
          || (armOrd % 2 === 1 ? "grasp" : "release");
        const pinTone = (act === "grasp" || act === "press") ? "half"
          : (act === "release" ? "open" : "via");
        const armClass = arm !== "b601" ? (" arm-" + arm.replace(/[^a-z0-9_-]/g, "")) : "";
        const cls = "seq-pin " + pinTone + armClass
          + (arm === "b601" && marker.radius > 0.75 ? " far" : "")
          + (marker.adjusted ? " adjusted" : "");
        const defaultLabel = armOrd % 2 === 1 ? "close" : "open";
        const actLabel = (marker.target && marker.target.action) ? marker.target.action : defaultLabel;
        const yawNote = (marker.target && Number.isFinite(marker.target.yaw_deg))
          ? (" · yaw " + Math.round(marker.target.yaw_deg) + "°") : "";
        const title = pinLabel + " (" + arm + ") · " + actLabel + yawNote
          + (marker.adjusted ? " · adjusted to reachable point" : "");
        specs.push({ cls: cls, x: point.x, y: point.y, label: pinLabel, title: title });
        (marker.vias || []).forEach((via, viaIndex) => {
          const viaPixel = pixelOf(via, via.tip);
          const viaPoint = projectToScreen(frame, hostRect, viaPixel[0], viaPixel[1]);
          if (!viaPoint) return;
          const viaCode = String.fromCharCode(97 + viaIndex);
          specs.push({
            cls: "seq-pin via" + armClass,
            x: viaPoint.x,
            y: viaPoint.y,
            label: pinLabel + viaCode,
            title: "via " + viaCode + " to reach " + pinLabel + " (" + arm + ") · pass-through",
          });
        });
      });

      const count = specs.length;
      while (pinPool.length < count) pinPool.push(document.createElement("div"));
      for (let i = 0; i < count; i += 1) {
        const s = specs[i];
        syncPinNode(pinPool[i], s.cls, s.x, s.y, s.label, s.title);
      }
      if (count !== renderedCount) {
        const frag = document.createDocumentFragment();
        for (let i = 0; i < count; i += 1) frag.appendChild(pinPool[i]);
        container.replaceChildren(frag);
        renderedCount = count;
      }
      container.hidden = calibrating;
      container.classList.toggle("disabled", !enabled || busy);
      onRender(markers, !enabled || busy, calibrating);
    }

    function addTip(tip, meta, pixelHint) {
      if (!enabled) return { ok: false, error: "markers are off: switch the page to markers" };
      if (calibrating) return { ok: false, error: "calibration mode is on" };
      if (busy) return { ok: false, error: "a marker is still being located" };
      const arm = normArmId((meta && meta.arm) || activeArm);
      if (markers.length >= MAX_MARKERS || countForArm(arm) >= MAX_PER_ARM) {
        status(MAX_PER_ARM + " markers per arm is the limit; clear one first", "warn");
        return { ok: false, error: MAX_PER_ARM + " markers per arm is the limit" };
      }
      if (!Array.isArray(tip) || tip.length !== 3 || !tip.every((v) => Number.isFinite(Number(v)))) {
        return { ok: false, error: "tip must be finite [x, y, z]" };
      }
      const cleanTip = [Number(tip[0]), Number(tip[1]), Number(tip[2])];
      let px = Array.isArray(pixelHint) && pixelHint.length === 2 ? pixelHint.slice() : null;
      if (!px && projectPoint) {
        try {
          const p = projectPoint(cleanTip);
          if (p && Number.isFinite(p[0]) && Number.isFinite(p[1])) px = p;
        } catch (_err) { /* no projection in primary cam */ }
      }
      const target = { tip: cleanTip, arm: arm };
      if (px) target.pixel = px.slice();
      if (meta && typeof meta === "object") {
        if (meta.action) target.action = String(meta.action);
        if (Number.isFinite(Number(meta.yaw_deg))) target.yaw_deg = Number(meta.yaw_deg);
        if (typeof meta.yaw_symmetric === "boolean") target.yaw_symmetric = meta.yaw_symmetric;
        if (Number.isFinite(Number(meta.close_width_mm))) {
          target.close_width_mm = Number(meta.close_width_mm);
        }
        if (meta.twist_deg !== undefined && Number.isFinite(Number(meta.twist_deg))) {
          target.twist_deg = Number(meta.twist_deg);
        }
        if (meta.twist_step_deg !== undefined && Number.isFinite(Number(meta.twist_step_deg))) {
          target.twist_step_deg = Number(meta.twist_step_deg);
        }
        if (meta.twist_lift_mm !== undefined && Number.isFinite(Number(meta.twist_lift_mm))) {
          target.twist_lift_mm = Number(meta.twist_lift_mm);
        }
        if (meta.twist_open_width_mm !== undefined && Number.isFinite(Number(meta.twist_open_width_mm))) {
          target.twist_open_width_mm = Number(meta.twist_open_width_mm);
        }
        if (meta.twist_rewind_lift_mm !== undefined && Number.isFinite(Number(meta.twist_rewind_lift_mm))) {
          target.twist_rewind_lift_mm = Number(meta.twist_rewind_lift_mm);
        }
        if (meta.twist_probe_lift_mm !== undefined && Number.isFinite(Number(meta.twist_probe_lift_mm))) {
          target.twist_probe_lift_mm = Number(meta.twist_probe_lift_mm);
        }
        if (typeof meta.twist_release === "boolean") {
          target.twist_release = meta.twist_release;
        }
        if (meta.camera) target.camera = String(meta.camera);
      }
      const radius = Math.hypot(cleanTip[0], cleanTip[1]);
      markers.push({
        arm: arm,
        u: px ? px[0] : NaN,
        v: px ? px[1] : NaN,
        pixel: px,
        target: target,
        radius: radius,
      });
      const armOrd = countForArm(arm);
      const lbl = labelFor(arm, armOrd);
      const ptStr = cleanTip.map((v) => v.toFixed(3)).join(", ");
      const actNote = target.action
        ? (" · " + target.action)
        : (armOrd % 2 === 1 ? " · gripper will close" : " · gripper will open");
      status("marker " + lbl + " (" + arm + ") at tip [" + ptStr + "] m" + actNote,
        (target.action === "press" || (!target.action && armOrd % 2 === 1) || target.action === "grasp")
          ? "warn" : "good");
      render();
      onChange();
      return { ok: true, index: markers.length, arm: arm, armIndex: armOrd, label: lbl, marker: markers[markers.length - 1] };
    }

    function addViaTip(tip, pixelHint, armId) {
      if (!enabled) return { ok: false, error: "markers are off: switch the page to markers" };
      if (calibrating) return { ok: false, error: "calibration mode is on" };
      if (busy) return { ok: false, error: "a marker is still being located" };
      const ownerIdx = armId ? lastMarkerIndexForArm(armId) : lastMarkerIndexForArm(activeArm);
      const idx = ownerIdx >= 0 ? ownerIdx : (markers.length - 1);
      if (idx < 0) {
        return { ok: false, error: "place a marker first: vias attach to the last marker" };
      }
      const owner = markers[idx];
      const ownerArm = markerArm(owner);
      if ((owner.vias || []).length >= MAX_VIAS) {
        status(MAX_VIAS + " vias per marker is the limit", "warn");
        return { ok: false, error: MAX_VIAS + " vias per marker is the limit" };
      }
      if (!Array.isArray(tip) || tip.length !== 3 || !tip.every((v) => Number.isFinite(Number(v)))) {
        return { ok: false, error: "via tip must be finite [x, y, z]" };
      }
      const cleanTip = [Number(tip[0]), Number(tip[1]), Number(tip[2])];
      let px = Array.isArray(pixelHint) && pixelHint.length === 2 ? pixelHint.slice() : null;
      if (!px && projectPoint) {
        try {
          const p = projectPoint(cleanTip);
          if (p && Number.isFinite(p[0]) && Number.isFinite(p[1])) px = p;
        } catch (_err) { /* no projection in primary cam */ }
      }
      if (!owner.vias) owner.vias = [];
      owner.vias.push({ u: px ? px[0] : NaN, v: px ? px[1] : NaN, pixel: px, tip: cleanTip });
      owner.target.via = owner.vias.map((via) => via.tip);
      const armOrd = perArmIndexOf(idx);
      const lbl = labelFor(ownerArm, armOrd);
      const ptStr = cleanTip.map((v) => v.toFixed(3)).join(", ");
      status("via " + owner.vias.length + " to reach " + lbl + " (" + ownerArm + ") at tip [" + ptStr + "] m · pass-through", "good");
      render();
      onChange();
      return { ok: true, index: idx + 1, arm: ownerArm, armIndex: armOrd, label: lbl, via: owner.vias.length, marker: owner };
    }

    async function addAt(clientX, clientY, meta) {
      if (!enabled) return { ok: false, error: "markers are off: switch the page to markers" };
      if (calibrating) return { ok: false, error: "calibration mode is on" };
      if (busy) return { ok: false, error: "a marker is still being located" };
      if (!locate) {
        status("marker locate is not available in this page", "bad");
        return { ok: false, error: "this page has no locator" };
      }
      const arm = normArmId((meta && meta.arm) || activeArm);
      if (markers.length >= MAX_MARKERS || countForArm(arm) >= MAX_PER_ARM) {
        status(MAX_PER_ARM + " markers per arm is the limit; clear one first", "warn");
        return { ok: false, error: MAX_PER_ARM + " markers per arm is the limit" };
      }
      const tapped = videoTools.videoPoint(video, clientX, clientY);
      if (!tapped) return { ok: false, error: "that point is outside the video frame" };
      const tapHeight = typeof heightAt === "function" ? Number(heightAt()) : NaN;

      const current = generation;
      busy = true;
      render();
      onChange();
      try {
        const target = await locate(tapped, Number.isFinite(tapHeight) ? tapHeight : 0);
        if (current !== generation) return { ok: false, error: "the markers were cleared" };
        if (!target || !Array.isArray(target.tip) || target.tip.length !== 3) {
          throw new Error("the locator returned no [x, y, z] tip point");
        }
        target.arm = arm;
        if (meta && typeof meta === "object") {
          if (meta.action) target.action = String(meta.action);
          if (Number.isFinite(Number(meta.yaw_deg))) target.yaw_deg = Number(meta.yaw_deg);
          if (typeof meta.yaw_symmetric === "boolean") target.yaw_symmetric = meta.yaw_symmetric;
          if (Number.isFinite(Number(meta.close_width_mm))) {
            target.close_width_mm = Number(meta.close_width_mm);
          }
          if (meta.twist_deg !== undefined && Number.isFinite(Number(meta.twist_deg))) {
            target.twist_deg = Number(meta.twist_deg);
          }
          if (meta.twist_step_deg !== undefined && Number.isFinite(Number(meta.twist_step_deg))) {
            target.twist_step_deg = Number(meta.twist_step_deg);
          }
          if (meta.twist_lift_mm !== undefined && Number.isFinite(Number(meta.twist_lift_mm))) {
            target.twist_lift_mm = Number(meta.twist_lift_mm);
          }
          if (meta.twist_open_width_mm !== undefined && Number.isFinite(Number(meta.twist_open_width_mm))) {
            target.twist_open_width_mm = Number(meta.twist_open_width_mm);
          }
          if (meta.twist_rewind_lift_mm !== undefined && Number.isFinite(Number(meta.twist_rewind_lift_mm))) {
            target.twist_rewind_lift_mm = Number(meta.twist_rewind_lift_mm);
          }
          if (meta.twist_probe_lift_mm !== undefined && Number.isFinite(Number(meta.twist_probe_lift_mm))) {
            target.twist_probe_lift_mm = Number(meta.twist_probe_lift_mm);
          }
          if (typeof meta.twist_release === "boolean") {
            target.twist_release = meta.twist_release;
          }
        }
        const pixel = Array.isArray(target.pixel) ? target.pixel : [tapped.u, tapped.v];
        const radius = Math.hypot(Number(target.tip[0]), Number(target.tip[1]));
        markers.push({ arm: arm, u: tapped.u, v: tapped.v, pixel: pixel, target: target,
          radius: radius });
        const armOrd = countForArm(arm);
        const lbl = labelFor(arm, armOrd);
        const point = target.tip.map((value) => Number(value).toFixed(3)).join(", ");
        const heightText = Number.isFinite(tapHeight)
          ? " · " + Math.round(tapHeight * 1000) + " mm up" : "";
        const actNote = target.action
          ? (" · " + target.action)
          : (armOrd % 2 === 1 ? " · gripper will close" : " · gripper will open");
        status("marker " + lbl + " (" + arm + ") at tip [" + point + "] m" + heightText + actNote,
          (target.action === "press" || (!target.action && armOrd % 2 === 1) || target.action === "grasp")
            ? "warn" : "good");
        return { ok: true, index: markers.length, arm: arm, armIndex: armOrd, label: lbl, marker: markers[markers.length - 1] };
      } catch (error) {
        status("marker not added: " + error.message, "bad");
        return { ok: false, error: error.message };
      } finally {
        busy = false;
        render();
        onChange();
      }
    }

    async function addViaAt(clientX, clientY, armId) {
      if (!enabled) return { ok: false, error: "markers are off: switch the page to markers" };
      if (calibrating) return { ok: false, error: "calibration mode is on" };
      if (busy) return { ok: false, error: "a marker is still being located" };
      const ownerIdx = armId ? lastMarkerIndexForArm(armId) : lastMarkerIndexForArm(activeArm);
      const idx = ownerIdx >= 0 ? ownerIdx : (markers.length - 1);
      if (idx < 0) {
        return { ok: false, error: "place a marker first: vias attach to the last marker" };
      }
      if (!locate) {
        status("marker locate is not available in this page", "bad");
        return { ok: false, error: "this page has no locator" };
      }
      const owner = markers[idx];
      const ownerArm = markerArm(owner);
      if ((owner.vias || []).length >= MAX_VIAS) {
        status(MAX_VIAS + " vias per marker is the limit", "warn");
        return { ok: false, error: MAX_VIAS + " vias per marker is the limit" };
      }
      const tapped = videoTools.videoPoint(video, clientX, clientY);
      if (!tapped) return { ok: false, error: "that point is outside the video frame" };
      const tapHeight = typeof heightAt === "function" ? Number(heightAt()) : NaN;

      const current = generation;
      busy = true;
      render();
      onChange();
      try {
        const target = await locate(tapped, Number.isFinite(tapHeight) ? tapHeight : 0);
        if (current !== generation) return { ok: false, error: "the markers were cleared" };
        if (!target || !Array.isArray(target.tip) || target.tip.length !== 3) {
          throw new Error("the locator returned no [x, y, z] tip point");
        }
        const pixel = Array.isArray(target.pixel) ? target.pixel : [tapped.u, tapped.v];
        if (!owner.vias) owner.vias = [];
        owner.vias.push({ u: tapped.u, v: tapped.v, pixel: pixel, tip: target.tip });
        owner.target.via = owner.vias.map((via) => via.tip);
        const armOrd = perArmIndexOf(idx);
        const lbl = labelFor(ownerArm, armOrd);
        const point = target.tip.map((value) => Number(value).toFixed(3)).join(", ");
        const heightText = Number.isFinite(tapHeight)
          ? " · " + Math.round(tapHeight * 1000) + " mm up" : "";
        status("via " + owner.vias.length + " to reach " + lbl + " (" + ownerArm + ") at tip [" + point + "] m" + heightText + " · pass-through", "good");
        return { ok: true, index: idx + 1, arm: ownerArm, armIndex: armOrd, label: lbl, via: owner.vias.length, marker: owner };
      } catch (error) {
        status("via not added: " + error.message, "bad");
        return { ok: false, error: error.message };
      } finally {
        busy = false;
        render();
        onChange();
      }
    }

    video.addEventListener("loadedmetadata", render);
    video.addEventListener("resize", render);
    if (window.ResizeObserver) {
      new ResizeObserver(render).observe(video);
    } else {
      window.addEventListener("resize", render);
    }

    function updateTip(markerNumber, newTip, armId) {
      // Snap a 1-based marker (optionally scoped to `armId`) to a planner-verified reachable [x, y, z] tip.
      let idx = -1;
      const ord = Number(markerNumber);
      if (armId) {
        const targetArm = normArmId(armId);
        let seen = 0;
        for (let i = 0; i < markers.length; i += 1) {
          if (markerArm(markers[i]) === targetArm) {
            seen += 1;
            if (seen === ord) { idx = i; break; }
          }
        }
      } else {
        idx = ord - 1;
      }
      if (!Number.isInteger(idx) || idx < 0 || idx >= markers.length) {
        return { ok: false, error: "marker " + markerNumber + " does not exist" };
      }
      if (!Array.isArray(newTip) || newTip.length !== 3
          || !newTip.every((v) => Number.isFinite(Number(v)))) {
        return { ok: false, error: "adjusted tip must be finite [x, y, z]" };
      }
      const marker = markers[idx];
      const tip = [Number(newTip[0]), Number(newTip[1]), Number(newTip[2])];
      const previousTip = marker.target.tip.slice();
      if (!marker.original) {
        marker.original = {
          tip: previousTip,
          pixel: Array.isArray(marker.pixel) ? marker.pixel.slice() : null,
          u: marker.u,
          v: marker.v,
          radius: marker.radius,
        };
      }
      marker.target.tip = tip;
      marker.radius = Math.hypot(tip[0], tip[1]);
      const projected = projectPoint ? (function () {
        try {
          const px = projectPoint(tip);
          return (px && Number.isFinite(px[0]) && Number.isFinite(px[1])) ? px : null;
        } catch (_err) {
          return null;
        }
      })() : null;
      if (projected) {
        marker.pixel = projected;
        marker.target.pixel = projected;
        marker.u = projected[0];
        marker.v = projected[1];
      }
      marker.adjusted = true;
      render();
      onChange();
      return {
        ok: true,
        index: idx + 1,
        arm: markerArm(marker),
        previousTip: previousTip,
        tip: tip,
        pixel: projected || marker.pixel,
      };
    }

    function clearLast(armId) {
      if (busy) return false;
      if (!markers.length) return false;
      generation += 1;
      const targetArm = armId ? normArmId(armId) : "";
      for (let i = markers.length - 1; i >= 0; i -= 1) {
        if (targetArm && markerArm(markers[i]) !== targetArm) continue;
        if (markers[i].adjusted && markers[i].original) {
          const orig = markers[i].original;
          markers[i].target.tip = orig.tip.slice();
          markers[i].radius = orig.radius;
          if (orig.pixel) {
            markers[i].pixel = orig.pixel.slice();
            markers[i].target.pixel = orig.pixel.slice();
          }
          markers[i].u = orig.u;
          markers[i].v = orig.v;
          markers[i].adjusted = false;
          delete markers[i].original;
          render();
          onChange();
          return "adjustment on marker " + (i + 1);
        }
      }
      const idx = targetArm ? lastMarkerIndexForArm(targetArm) : (markers.length - 1);
      if (idx < 0) return false;
      const owner = markers[idx];
      const ownerArm = markerArm(owner);
      const armOrd = perArmIndexOf(idx);
      const lbl = labelFor(ownerArm, armOrd);
      let removed;
      if (owner.vias && owner.vias.length) {
        const viaIndex = owner.vias.length - 1;
        owner.vias.pop();
        if (owner.vias.length) owner.target.via = owner.vias.map((via) => via.tip);
        else delete owner.target.via;
        removed = "via " + String.fromCharCode(97 + viaIndex) + " of " + lbl;
      } else {
        markers.splice(idx, 1);
        removed = "marker " + lbl;
      }
      render();
      onChange();
      return removed;
    }

    function clear(armId) {
      generation += 1;
      if (armId) {
        const targetArm = normArmId(armId);
        for (let i = markers.length - 1; i >= 0; i -= 1) {
          if (markerArm(markers[i]) === targetArm) markers.splice(i, 1);
        }
      } else {
        markers.length = 0;
      }
      render();
      onChange();
    }

    function targetsForArm(armId) {
      const arm = normArmId(armId);
      return markers.filter((m) => markerArm(m) === arm).map((m) => m.target);
    }

    function markersByArm() {
      const grouped = {};
      markers.forEach((m) => {
        const arm = markerArm(m);
        if (!grouped[arm]) grouped[arm] = [];
        grouped[arm].push(m.target);
      });
      return grouped;
    }

    function armCounts() {
      const counts = {};
      markers.forEach((m) => {
        const arm = markerArm(m);
        counts[arm] = (counts[arm] || 0) + 1;
      });
      return counts;
    }

    return {
      addAt: addAt,
      addViaAt: addViaAt,
      addTip: addTip,
      addViaTip: addViaTip,
      updateTip: updateTip,
      clearLast: clearLast,
      clear: clear,
      targetsForArm: targetsForArm,
      markersByArm: markersByArm,
      armCounts: armCounts,
      setActiveArm: function (armId) {
        activeArm = normArmId(armId);
        render();
      },
      get activeArm() { return activeArm; },
      get activeArms() { return Object.keys(armCounts()); },
      setEnabled: function (value) {
        enabled = Boolean(value);
        render();
      },
      setCalibrating: function (value) {
        calibrating = Boolean(value);
        render();
      },
      setViaMode: function (value) {
        viaMode = Boolean(value);
      },
      redraw: function () { render(); },
      get count() { return markers.length; },
      get viaCount() {
        return markers.reduce((total, marker) => total + ((marker.vias || []).length), 0);
      },
      get viaMode() { return viaMode; },
      get targets() { return markers.map((marker) => marker.target); },
      get reversedTargets() { return reverseTargets(markers.map((marker) => marker.target)); },
      get busy() { return busy; },
    };
  }

  const api = {
    create: create,
    reverseTargets: reverseTargets,
    MAX_MARKERS: MAX_MARKERS,
    MAX_VIAS: MAX_VIAS,
  };
  if (typeof window !== "undefined") window.MarkerSequence = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})();
