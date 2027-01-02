/* Video element -> pixel helpers shared by the phone and the workstation.
 *
 * The preview is letterboxed: the video is scaled to fit its CSS box and
 * centred, so a client coordinate is not the same as a camera pixel.
 */
(function () {
  "use strict";

  function placement(video) {
    const rect = video.getBoundingClientRect();
    const width = video.videoWidth;
    const height = video.videoHeight;
    if (!width || !height || !rect.width || !rect.height) return null;
    const scale = Math.min(rect.width / width, rect.height / height);
    return {
      rect: rect,
      width: width,
      height: height,
      scale: scale,
      offsetX: rect.left + (rect.width - width * scale) / 2,
      offsetY: rect.top + (rect.height - height * scale) / 2,
    };
  }

  function videoPoint(video, clientX, clientY) {
    const frame = placement(video);
    if (!frame) return null;
    const u = (clientX - frame.offsetX) / frame.scale;
    const v = (clientY - frame.offsetY) / frame.scale;
    if (u < 0 || v < 0 || u > frame.width || v > frame.height) return null;
    return { u: Math.round(u * 100) / 100, v: Math.round(v * 100) / 100 };
  }

  function viewportPoint(video, u, v) {
    const frame = placement(video);
    if (!frame) return null;
    return {
      x: frame.offsetX + u * frame.scale,
      y: frame.offsetY + v * frame.scale,
    };
  }

  function screenPointWithRects(frame, hostRect, u, v) {
    if (!frame || !hostRect) return null;
    return {
      x: frame.offsetX - hostRect.left + u * frame.scale,
      y: frame.offsetY - hostRect.top + v * frame.scale,
    };
  }

  function screenPoint(video, stage, u, v) {
    const frame = placement(video);
    if (!frame) return null;
    return screenPointWithRects(frame, stage.getBoundingClientRect(), u, v);
  }

  function drawFrame(video) {
    const width = video.videoWidth;
    const height = video.videoHeight;
    if (!width || !height) throw new Error("the camera has no frame yet");
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    canvas.getContext("2d").drawImage(video, 0, 0, width, height);
    return canvas;
  }

  let readbackCanvas = null;
  let readbackCtx = null;

  function grabImageData(video) {
    const width = video.videoWidth;
    const height = video.videoHeight;
    if (!width || !height) throw new Error("the camera has no frame yet");
    if (!readbackCanvas) {
      readbackCanvas = document.createElement("canvas");
      readbackCtx = readbackCanvas.getContext("2d", { willReadFrequently: true });
    }
    if (readbackCanvas.width !== width || readbackCanvas.height !== height) {
      readbackCanvas.width = width;
      readbackCanvas.height = height;
    }
    readbackCtx.drawImage(video, 0, 0, width, height);
    return {
      data: readbackCtx.getImageData(0, 0, width, height).data,
      width: width,
      height: height,
    };
  }

  async function grabBlob(video, type, quality) {
    let mime = type;
    let q = quality;
    if (typeof type === "number" && quality === undefined) {
      mime = "image/jpeg";
      q = type;
    }
    const canvas = drawFrame(video);
    const blob = await new Promise((resolve, reject) => {
      canvas.toBlob((value) => (value ? resolve(value) : reject(new Error("JPEG encode failed"))),
        mime || "image/jpeg", q === undefined ? 0.95 : q);
    });
    return { blob: blob, width: canvas.width, height: canvas.height };
  }

  const api = {
    placement: placement,
    videoPoint: videoPoint,
    viewportPoint: viewportPoint,
    screenPoint: screenPoint,
    screenPointWithRects: screenPointWithRects,
    drawFrame: drawFrame,
    grabImageData: grabImageData,
    grabBlob: grabBlob,
  };
  if (typeof window !== "undefined") window.RebotVideo = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})();
