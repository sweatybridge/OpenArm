/* Locate a tap in the arm frame, in the page.
 *
 * The phone already has the camera pose: a fitted rig from `/reach.json`, or the
 * base tag solved in `aruco.js`. This module turns that plus the calibration and
 * the worktop plane into the one thing the planner needs: the tool tip position
 * in the arm base frame. The capture server only enriches and validates it; no
 * frame has to make a round trip.
 */
(function () {
  "use strict";

  const G = (typeof window !== "undefined" && window.ReachGeometry)
    || (typeof require === "function" ? require("./geometry.js") : null);
  if (!G) throw new Error("reach geometry is not loaded");
  const makeCamera = G.makeCamera;
  const rayPlane = G.rayPlane;
  const scaleCalibration = G.scaleCalibration;
  const configStore = (typeof window !== "undefined" && window.RebotConfig) || null;
  const videoTools = (typeof window !== "undefined" && window.RebotVideo) || null;

  function normalizeMarkers(markerOrMarkers) {
    if (!markerOrMarkers) return [];
    if (Array.isArray(markerOrMarkers)) {
      return markerOrMarkers.filter((m) => m && Array.isArray(m.at));
    }
    return Array.isArray(markerOrMarkers.at) ? [markerOrMarkers] : [];
  }

  function cameraData(data, cameraKey) {
    if (!data) return null;
    if (cameraKey && data.cameras && data.cameras[cameraKey]) {
      return Object.assign({}, data, data.cameras[cameraKey]);
    }
    return data;
  }

  function prepareCameraAndPixel(calibration, u, v, videoWidth, videoHeight, turn) {
    const width = videoWidth || calibration.image_size[0];
    const heightPx = videoHeight || calibration.image_size[1];
    const applied = Number.isFinite(Number(turn))
      ? ((Math.round(Number(turn)) % 4) + 4) % 4
      : G.shapeTurn(calibration.image_size, [width, heightPx]);
    if (!(applied >= 0)) {
      // Neither the host nor the frame shape knows the turn: assuming 0 here
      // is a silent wrong target on a turned stream.
      throw new Error("the stream turn is unknown and the frame shape does not determine it");
    }
    let at;
    let camera;
    if (applied) {
      // Rotate the tap onto the upright video grid, then scale that grid onto
      // the calibration grid: a turned stream can also be resized, and K stays
      // on the grid it was fitted for. Rotating alone leaves the tap in video
      // pixels while K expects calibration pixels.
      const rotated = G.mapPixel(u, v, [width, heightPx], applied);
      const uprightW = applied % 2 ? heightPx : width;
      const uprightH = applied % 2 ? width : heightPx;
      at = [rotated[0] * calibration.image_size[0] / uprightW,
            rotated[1] * calibration.image_size[1] / uprightH];
      camera = makeCamera(calibration, calibration.image_size[0], calibration.image_size[1]);
    } else {
      at = [u, v];
      camera = makeCamera(calibration, width, heightPx);
    }
    return { at: at, camera: camera, applied: applied };
  }

  // `turn` is the correction (see geometry.js's shapeTurn / the host's
  // /reach.json `stream_turn`): the quarter turns to apply to the delivered
  // frame to reach the calibration grid. The tap is moved by the same number.
  function tipTarget(calibration, T, u, v, planeZ, tapHeight, videoWidth, videoHeight, turn) {
    const height = Number(tapHeight);
    if (!Number.isFinite(height)) throw new Error("the tap height is not a number");
    const prep = prepareCameraAndPixel(calibration, u, v, videoWidth, videoHeight, turn);

    // Direct intersection with the raised plane: the tip is the point under the
    // tapped pixel at that height, so its x/y move along the ray as the height
    // changes. This is not the same as lifting the worktop point vertically.
    const tip = rayPlane(prep.camera, T, prep.at[0], prep.at[1], Number(planeZ) + height).point;
    return { tip: tip, pixel: [u, v], tap: { u: u, v: v }, turn: prep.applied };
  }

  function triangulateTips(
    cal1, T1, u1, v1, w1, h1, turn1,
    cal2, T2, u2, v2, w2, h2, turn2,
    planeZ
  ) {
    if (typeof G.triangulateRays !== "function") {
      throw new Error("ray triangulation is not loaded");
    }
    const p1 = prepareCameraAndPixel(cal1, u1, v1, w1, h1, turn1);
    const p2 = prepareCameraAndPixel(cal2, u2, v2, w2, h2, turn2);
    const res = G.triangulateRays(p1.camera, T1, p1.at[0], p1.at[1],
      p2.camera, T2, p2.at[0], p2.at[1]);
    const pz = Number.isFinite(Number(planeZ)) ? Number(planeZ) : 0;
    return {
      tip: res.point,
      height_m: res.point[2] - pz,
      skew_m: res.skew_m,
      skew_mm: res.skew_mm,
      angle_deg: res.angle_deg,
      depth1_m: res.depth1_m,
      depth2_m: res.depth2_m,
      pixel1: [u1, v1],
      pixel2: [u2, v2],
    };
  }

  function rotateFrame(pixels, width, height, turns) {
    // Rotate the frame onto the calibration grid, clockwise, matching
    // mapPixel and the host's upright_frame (turn 1 = 90 deg CW). A handheld
    // phone delivers a quarter-turned frame; detecting on it against an
    // upright K is what made the handheld tag solve refuse turned streams.
    const steps = ((Math.round(turns) % 4) + 4) % 4;
    if (!steps) return { data: pixels, width: width, height: height };
    const odd = (steps % 2) === 1;
    const w = odd ? height : width;
    const h = odd ? width : height;
    const src = new Uint32Array(pixels.buffer, pixels.byteOffset, width * height);
    const dstBytes = new Uint8ClampedArray(width * height * 4);
    const dst = new Uint32Array(dstBytes.buffer);
    if (steps === 1) {
      // 90 deg CW: (x, y) -> (height - 1 - y, x)
      for (let y = 0; y < height; y += 1) {
        const rowOff = y * width;
        const dx = height - 1 - y;
        for (let x = 0; x < width; x += 1) {
          dst[x * w + dx] = src[rowOff + x];
        }
      }
    } else if (steps === 2) {
      // 180 deg: (x, y) -> (width - 1 - x, height - 1 - y)
      const n = width * height;
      for (let i = 0; i < n; i += 1) {
        dst[n - 1 - i] = src[i];
      }
    } else {
      // 270 deg CW (90 deg CCW): (x, y) -> (y, width - 1 - x)
      for (let y = 0; y < height; y += 1) {
        const rowOff = y * width;
        for (let x = 0; x < width; x += 1) {
          dst[(width - 1 - x) * w + y] = src[rowOff + x];
        }
      }
    }
    return { data: dstBytes, width: w, height: h };
  }

  let rotCanvas = null;
  let rotCtx = null;

  function grabRotatedImageData(video, turns) {
    const steps = ((Math.round(turns) % 4) + 4) % 4;
    if (!steps && videoTools) return videoTools.grabImageData(video);
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    if (!vw || !vh) throw new Error("the camera has no frame yet");
    const odd = (steps % 2) === 1;
    const w = odd ? vh : vw;
    const h = odd ? vw : vh;
    if (!rotCanvas) {
      rotCanvas = document.createElement("canvas");
      rotCtx = rotCanvas.getContext("2d", { willReadFrequently: true });
    }
    if (rotCanvas.width !== w || rotCanvas.height !== h) {
      rotCanvas.width = w;
      rotCanvas.height = h;
    }
    rotCtx.save();
    rotCtx.setTransform(1, 0, 0, 1, 0, 0);
    if (steps === 1) { rotCtx.translate(w, 0); rotCtx.rotate(Math.PI / 2); }
    else if (steps === 2) { rotCtx.translate(w, h); rotCtx.rotate(Math.PI); }
    else if (steps === 3) { rotCtx.translate(0, h); rotCtx.rotate(-Math.PI / 2); }
    rotCtx.drawImage(video, 0, 0, vw, vh);
    rotCtx.restore();
    return { data: rotCtx.getImageData(0, 0, w, h).data, width: w, height: h };
  }

  function solveTagDetailed(pixels, width, height, calibration, markerOrMarkers, planeZ, turn) {
    if (!window.ArucoPose) throw new Error("the browser ArUco detector is not loaded");
    const markers = normalizeMarkers(markerOrMarkers);
    if (!markers.length) throw new Error("no base tag is configured");
    let applied = Number.isFinite(Number(turn))
      ? ((Math.round(Number(turn)) % 4) + 4) % 4
      : G.shapeTurn(calibration.image_size, [width, height]);
    if (!(applied >= 0)) applied = 0;
    const frame = applied ? rotateFrame(pixels, width, height, applied)
      : { data: pixels, width: width, height: height };
    const allowedIds = markers.map((m) => Number(m.id || 0));
    const found = window.ArucoPose.detectFrame(frame.data, frame.width, frame.height, null, allowedIds);
    if (!found || !found.corners) {
      throw new Error("the base tag is not in the tapped frame");
    }
    const matched = markers.find((m) => Number(m.id || 0) === found.id) || markers[0];
    const scaled = scaleCalibration(calibration, frame.width, frame.height);
    let corners = found.corners;
    if (typeof window.ArucoPose.refineQuad === "function" && typeof window.ArucoPose.grayscale === "function") {
      const gray = window.ArucoPose.grayscale(frame.data, frame.width, frame.height);
      const refined = window.ArucoPose.refineQuad(gray, frame.width, frame.height, corners);
      if (refined) corners = refined;
    }
    const pose = window.ArucoPose.poseFromCorners(corners, scaled, matched, planeZ);
    if (!pose || !pose.T_base_cam) {
      throw new Error("the base tag pose could not be solved");
    }
    return {
      T_base_cam: pose.T_base_cam,
      id: found.id,
      mode: matched.mode || "vertical",
      rms: pose.rms,
    };
  }

  function solveTag(pixels, width, height, calibration, markerOrMarkers, planeZ, turn) {
    return solveTagDetailed(pixels, width, height, calibration, markerOrMarkers, planeZ, turn).T_base_cam;
  }

  function create(options) {
    const video = options.video;
    const token = options.token || (() => "");
    const mode = options.mode || (() => "handheld");
    const cameraKey = typeof options.cameraKey === "function"
      ? options.cameraKey
      : () => (options.cameraKey || "cam1");
    // The correction this page must apply: /reach.json's `stream_turn.turns`.
    // Left out, the frame shape decides.
    const turn = options.turn || (() => undefined);
    const livePose = typeof options.livePose === "function" ? options.livePose : null;
    const status = options.onStatus || function () {};

    async function locate(tap, tapHeight) {
      if (!configStore) throw new Error("the reach config loader is not loaded");
      const data = await configStore.load(token);
      const camKey = cameraKey();
      const cam = cameraData(data, camKey);
      const calibration = cam.calibration || data.calibration;
      // Prefer the host-measured turn (its sign is resolved from the tag);
      // fall back to the page's turn() and then the frame shape.
      const measured = cam.stream_turn && Number.isFinite(Number(cam.stream_turn.turns))
        ? ((Math.round(Number(cam.stream_turn.turns)) % 4) + 4) % 4
        : turn();
      let T = null;
      if (mode() === "fixed") {
        T = cam.T_base_cam;
        if (!T) throw new Error("fixed camera mode needs a fitted rig (" + camKey + ")");
      } else {
        const markers = normalizeMarkers(data.markers || cam.markers || data.marker);
        if (!markers.length) {
          throw new Error("handheld mode needs the base tag; fit a rig or switch camera mode");
        }
        status("locating the base tag in this frame", "");
        if (!videoTools) throw new Error("the video helpers are not loaded");
        let applied = Number.isFinite(Number(measured))
          ? ((Math.round(Number(measured)) % 4) + 4) % 4
          : G.shapeTurn(calibration.image_size, [video.videoWidth, video.videoHeight]);
        if (!(applied >= 0)) applied = 0;
        const frame = grabRotatedImageData(video, applied);
        try {
          T = solveTag(frame.data, frame.width, frame.height,
            calibration, markers, data.plane_z, 0);
        } catch (err) {
          const fallback = livePose ? livePose() : null;
          if (!fallback) throw err;
          T = fallback;
        }
      }
      return tipTarget(calibration, T, tap.u, tap.v, data.plane_z, tapHeight,
        video.videoWidth, video.videoHeight, measured);
    }

    return { locate: locate, get config() { return configStore ? configStore.get() : null; } };
  }

  if (typeof window !== "undefined") {
    window.BrowserLocate = {
      create: create,
      makeCamera: makeCamera,
      rayPlane: rayPlane,
      tipTarget: tipTarget,
      triangulateTips: triangulateTips,
      solveTag: solveTag,
      solveTagDetailed: solveTagDetailed,
      rotateFrame: rotateFrame,
      scaleCalibration: scaleCalibration,
      cameraData: cameraData,
    };
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = {
      makeCamera: makeCamera,
      rayPlane: rayPlane,
      tipTarget: tipTarget,
      triangulateTips: triangulateTips,
      scaleCalibration: scaleCalibration,
      cameraData: cameraData,
      normalizeMarkers: normalizeMarkers,
    };
  }
})();

