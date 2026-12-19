#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Did the camera move? The tag used to answer that for free.

With a tag in the frame, stale extrinsics were impossible: the pose was measured
on the same pixels as the tap. A bolted-down camera gives that up, and a bracket
that gets knocked by a shoulder, a cable or a cleaning cloth biases every plan
afterwards with nothing in the log to show for it.

The witness is the replacement. At calibration time it stores the frame and a
grid of high-contrast patches; on every capture it tracks those patches and
measures how far the *background* moved. The arm is masked out of the patch
selection with the kinematic model, and it moves anyway, so what is left is the
scene behind it -- which only moves if the camera does.

Two things this catches that a timestamp cannot: a knock (a translation or a
rotation of the whole view) and a focus or zoom change (a scale in the
homography). It cannot catch a change in the lens itself; nothing can.

    drift_px  median residual of the tracked background, in pixels
    scale     the homography's scale; 1.00 is the lens it was fitted with
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

import calib as calib_mod
import rebot_ik

# The same capsule radii the manuals' collision probe uses
# (manuals/_build/under_cabinet_probe.py). Only used to mask the arm out of the
# feature selection, so 5-10 mm of slack is harmless.
LINK_RADII = rebot_ik.LINK_RADII


class WitnessError(Exception):
    """The reference frame is missing or cannot be compared with this capture."""


@dataclass
class Reference:
    """The frame the rig was fitted on, and the patches to track in it."""

    gray: np.ndarray
    points: np.ndarray
    image_size: tuple
    created: str = ""
    path: Path | None = None

    def to_dict(self):
        return {"points": [[float(u), float(v)] for u, v in self.points],
                "image_size": [int(v) for v in self.image_size],
                "created": self.created or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def arm_mask(image_size, rig, q, K, dist, padding=10):
    """A 0/255 mask that blanks the arm, from the same model the fit uses.

    The arm is in every calibration frame and it is the one thing in the scene
    that is *supposed* to move. Masking it keeps the witness patches on the
    worktop and the wall, where a shift means the camera moved.
    """
    width, height = int(image_size[0]), int(image_size[1])
    mask = np.full((height, width), 255, np.uint8)
    if rig is None or q is None:
        return mask
    try:
        _tool_pose, frames, links = rebot_ik.forward(np.asarray(q, dtype=float).reshape(6),
                                                    with_frames=True, with_links=True)
    except (ValueError, TypeError):
        return mask

    import extrinsics as ex

    T_cam_base = ex.invert(np.asarray(rig.T_base_cam, dtype=float))
    points = [np.asarray(p, dtype=float) for p, _z in frames]
    points.append(links[-1][:3, 3])
    projected = []
    for point in points:
        seen = ex.pixel(point, K, dist, T_cam_base)
        projected.append(seen)

    for index in range(1, len(points) - 1):
        start, end = projected[index], projected[index + 1]
        if start is None or end is None:
            continue
        depth = float(np.linalg.norm(points[index] - T_cam_base[:3, 3]))
        radius_px = LINK_RADII[min(index, len(LINK_RADII) - 1)] * float(K[0, 0]) / max(depth, 1e-3)
        thickness = int(max(6, 2.0 * radius_px + 2.0 * padding))
        # `cv2.line` leaves a square cap half a thickness past each endpoint, so
        # a capsule drawn with it is one radius too long at every joint. Round
        # caps make it the capsule the radii describe.
        cv2.line(mask, (int(round(start[0])), int(round(start[1]))),
                 (int(round(end[0])), int(round(end[1]))), 0, thickness)
        for point in (start, end):
            cv2.circle(mask, (int(round(point[0])), int(round(point[1]))),
                       max(3, thickness // 2), 0, -1)
    return mask


def select(gray, count=64, min_distance=28, mask=None, border=24):
    """High-contrast patches, away from the image edge and away from the arm."""
    usable = np.ones_like(gray, dtype=np.uint8) * 255
    if mask is not None:
        usable = cv2.bitwise_and(usable, mask)
    usable[:border, :] = 0
    usable[-border:, :] = 0
    usable[:, :border] = 0
    usable[:, -border:] = 0
    if int(np.count_nonzero(usable)) < 400:
        raise WitnessError("not enough usable scene to pick witness patches (is the arm filling "
                           "the frame?)")
    points = cv2.goodFeaturesToTrack(gray, maxCorners=int(count), qualityLevel=0.01,
                                     minDistance=int(min_distance), mask=usable,
                                     blockSize=7)
    if points is None or len(points) < 8:
        raise WitnessError("only %d witness features found; a textured background is needed"
                           % (0 if points is None else len(points)))
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    # Strongest first, so a reference built with a different cap is a prefix.
    return points


def build(image, rig=None, q=None, K=None, dist=None, count=64, border=24):
    """A reference from a calibration frame, with the arm kept out of it."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = None
    if rig is not None and q is not None and K is not None:
        mask = arm_mask(gray.shape[::-1], rig, q, K, dist)
    points = select(gray, count=count, mask=mask, border=border)
    return Reference(gray=gray.copy(), points=points,
                     image_size=(int(gray.shape[1]), int(gray.shape[0])),
                     created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))


def save(reference, image_path):
    image_path = Path(image_path)
    image_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(image_path), reference.gray, [cv2.IMWRITE_JPEG_QUALITY, 92])
    reference.path = image_path
    return image_path


def load(image_path, points, image_size=None):
    image_path = Path(image_path)
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise WitnessError("cannot read the witness frame %s" % image_path)
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(points) < 8:
        raise WitnessError("the witness frame has only %d patches" % len(points))
    if image_size and tuple(int(v) for v in image_size) != (gray.shape[1], gray.shape[0]):
        raise WitnessError("the witness frame is %dx%d but records %s"
                           % (gray.shape[1], gray.shape[0], image_size))
    return Reference(gray=gray, points=points,
                     image_size=(int(gray.shape[1]), int(gray.shape[0])),
                     path=image_path)


def _track_homography(reference: Reference, image, max_drift_px=2.0):
    """Track reference patches into `image` and fit a RANSAC homography once."""
    if image is None:
        raise WitnessError("no frame to check the mount against")
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ref_gray, ref_points = reference.gray, reference.points
    drift_limit = float(max_drift_px)
    grid_scale = 1.0
    if gray.shape != ref_gray.shape:
        ref_size = (int(ref_gray.shape[1]), int(ref_gray.shape[0]))
        new_size = (int(gray.shape[1]), int(gray.shape[0]))
        if not calib_mod.same_shape(ref_size, new_size):
            raise WitnessError("the capture is %dx%d but the witness frame is %dx%d: the aspect "
                               "changed, which is a crop, not a rescale"
                               % (new_size[0], new_size[1], ref_size[0], ref_size[1]))
        grid_scale = new_size[0] / float(ref_size[0])
        ref_gray = cv2.resize(ref_gray, new_size,
                              interpolation=(cv2.INTER_AREA if grid_scale < 1.0
                                             else cv2.INTER_LINEAR))
        ref_points = reference.points * grid_scale
        drift_limit = float(max_drift_px) * grid_scale

    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
    forward, status, _error = cv2.calcOpticalFlowPyrLK(
        ref_gray, gray, ref_points, None, winSize=(21, 21), maxLevel=3,
        criteria=criteria)
    if forward is None:
        raise WitnessError("optical flow failed")
    back, status_back, _error = cv2.calcOpticalFlowPyrLK(
        gray, ref_gray, forward, None, winSize=(21, 21), maxLevel=3, criteria=criteria)
    if back is None:
        raise WitnessError("optical flow failed on the way back")
    forward = forward.reshape(-1, 2)
    back = back.reshape(-1, 2)

    keep = ((status.reshape(-1) == 1) & (status_back.reshape(-1) == 1)
            & (np.linalg.norm(back - ref_points, axis=1) < 0.6 * grid_scale))
    source = ref_points[keep]
    target = forward[keep]
    if len(source) < 8:
        raise WitnessError("only %d of %d witness patches are still visible: the view changed "
                           "enough that the mount cannot be verified"
                           % (len(source), len(ref_points)))

    homography, inliers = cv2.findHomography(source.reshape(-1, 1, 2),
                                             target.reshape(-1, 1, 2), cv2.RANSAC, 2.0)
    if homography is None or inliers is None or int(inliers.sum()) < 8:
        raise WitnessError("the background does not match the witness frame: either the camera "
                           "moved a long way, or it is pointed somewhere else")

    inlier_mask = inliers.reshape(-1).astype(bool)
    src_in = source[inlier_mask]
    dst_in = target[inlier_mask]
    predicted = cv2.perspectiveTransform(
        src_in.reshape(-1, 1, 2), homography).reshape(-1, 2)
    # The homography's own residual is small for *any* consistent motion, so it
    # says nothing about drift. What matters is where the background went:
    # |H p - p|, the displacement of each patch from where it used to be.
    fit_error = np.linalg.norm(predicted - dst_in, axis=1)
    displacement = np.linalg.norm(predicted - src_in, axis=1)
    drift = float(np.median(displacement))
    scale = float(np.sqrt(abs(np.linalg.det(homography[:2, :2]))))

    reasons = []
    if drift > drift_limit:
        reasons.append("%.1f px of drift (limit %.1f)" % (drift, drift_limit))
    if abs(scale - 1.0) > 0.05:
        reasons.append("the field of view changed by %.0f%% (focus or zoom)"
                       % (100.0 * (scale - 1.0)))
    report = {
        "ok": not reasons,
        "drift_px": round(drift, 2),
        "max_px": round(float(np.max(displacement)), 2),
        "fit_px": round(float(np.median(fit_error)), 2),
        "scale": round(scale, 4),
        "grid_scale": round(grid_scale, 4),
        "inliers": int(inlier_mask.sum()),
        "patches": int(len(source)),
        "reference": str(reference.path) if reference.path else None,
        "reason": "; ".join(reasons) or None,
    }
    return report, ref_gray, grid_scale, src_in, dst_in, homography


def check(reference: Reference, image, max_drift_px=2.0):
    """How far the background moved since the reference, in pixels.

    Returns a dict rather than raising for a normal drift: the caller decides
    whether 1.2 px is a warning or a refusal. A *failed* comparison (nothing
    tracked, an aspect change) is an exception, because that is a setup error
    and not a measurement.

    A uniform rescale of the capture (WebRTC saving bandwidth) is not a setup
    error: the reference is regridded to the capture's size, the drift limit
    follows the grid, and the report carries `grid_scale`. The homography
    `scale` still measures a real field-of-view change (focus or zoom).
    """
    report, _ref_gray, _grid_scale, _src_in, _dst_in, _H = _track_homography(
        reference, image, max_drift_px=max_drift_px
    )
    return report


def millimetres_per_pixel(rig, K, point=(0.30, 0.0, 0.0)):
    """Rough pixel-to-millimetre at the work area, for the operator's message."""
    if rig is None:
        return None
    K = np.asarray(K, dtype=float)
    focal = float(np.mean([K[0, 0], K[1, 1]]))
    if focal <= 0:
        return None
    distance = float(np.linalg.norm(np.asarray(rig.T_base_cam, float)[:3, 3]
                                    - np.asarray(point, dtype=float)))
    return 1000.0 * distance / focal


def load_for(rig, base_dir):
    """The reference stored in a rig file, if it has one.

    No witness block is not an error -- the operator may have fitted without
    one. A witness block whose frame cannot be read *is* an error: the rig was
    fitted expecting the mount check, and running without it silently is exactly
    the failure this module exists to prevent.
    """
    if rig is None or not rig.witness:
        return None
    record = rig.witness
    image = record.get("image")
    if not image:
        raise WitnessError("the rig records a witness with no image")
    path = Path(image)
    if not path.is_absolute():
        path = Path(base_dir) / path
    return load(path, record.get("points") or [], record.get("image_size"))


def _extract_reference_edges(gray, mask=None, max_lines=24):
    """Extract strongest long straight edges from the reference frame (cyan dashed guides)."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
    edges = cv2.Canny(blurred, 50, 150)
    if mask is not None:
        edges = cv2.bitwise_and(edges, mask)
    min_len = max(30, int(0.08 * min(gray.shape[:2])))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=40,
                            minLineLength=min_len, maxLineGap=12)
    if lines is None:
        return []
    segs = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        length = float(np.hypot(x2 - x1, y2 - y1))
        segs.append((length, [int(x1), int(y1), int(x2), int(y2)]))
    segs.sort(key=lambda item: item[0], reverse=True)
    return [seg for _len, seg in segs[:max_lines]]


def _project_arm_outline(rig, K, dist, q=None):
    """Project the arm link chain into pixels (orange dashed guide, default folded zero)."""
    if rig is None or K is None:
        return []
    import extrinsics as ex

    q_vec = np.zeros(6, dtype=float) if q is None else np.asarray(q, dtype=float).reshape(-1)[:6]
    _tool_pose, frames, links = rebot_ik.forward(q_vec, with_frames=True, with_links=True)
    T_cam_base = ex.invert(np.asarray(rig.T_base_cam, dtype=float))
    pts_3d = [np.asarray(p, dtype=float) for p, _z in frames]
    pts_3d.append(links[-1][:3, 3])
    dist_vec = np.zeros(5, dtype=float) if dist is None else np.asarray(dist, dtype=float)
    outline = []
    for pt in pts_3d:
        uv = ex.pixel(pt, K, dist_vec, T_cam_base)
        if uv is not None:
            outline.append([round(float(uv[0]), 1), round(float(uv[1]), 1)])
    return outline


def alignment_guide(
    reference: Reference,
    image,
    rig=None,
    K=None,
    dist=None,
    q=None,
    max_drift_px: float = 2.0,
    aligned_mm: float = 3.0,
):
    """Compute guided camera realignment deltas, nudge instructions, and dashed overlays.

    Adapted from Yakamoz-27/rebot-b601-pingpong (`tools/cam_align.py` + `cam_arm_reference.py`).
    When `witness.check` reports a bumped camera, this tells the operator which way to
    nudge the bracket back until error drops below `aligned_mm` (default 3 mm).
    """
    report, ref_gray, grid_scale, src_in, dst_in, H = _track_homography(
        reference, image, max_drift_px=max_drift_px
    )
    delta = dst_in - src_in
    dx_px = float(np.median(delta[:, 0]))
    dy_px = float(np.median(delta[:, 1]))
    roll_deg = float(np.degrees(np.arctan2(H[1, 0], H[0, 0])))

    mm_per_px = millimetres_per_pixel(rig, K) if (rig is not None and K is not None) else None
    error_mm = round(float(report["drift_px"]) * mm_per_px / max(grid_scale, 1e-6), 2) if mm_per_px else None
    aligned = bool(report["ok"] and (error_mm is None or error_mm < aligned_mm))

    instructions = []
    if aligned:
        instructions.append(
            f"aligned ({error_mm:.1f} mm < {aligned_mm:.1f} mm)" if error_mm is not None else "aligned"
        )
    else:
        # If background moved right (+dx_px), camera turned left -> turn camera right.
        if abs(dx_px) >= 1.0:
            direction = "right" if dx_px > 0 else "left"
            instructions.append(f"turn camera {direction} ({abs(dx_px):.1f} px)")
        if abs(dy_px) >= 1.0:
            direction = "down" if dy_px > 0 else "up"
            instructions.append(f"tilt camera {direction} ({abs(dy_px):.1f} px)")
        # In image coords (+x right, +y down), roll_deg > 0 means scene rotated CW
        # (camera rolled CCW) -> rotate camera clockwise to restore alignment.
        if abs(roll_deg) >= 0.3:
            direction = "clockwise" if roll_deg > 0 else "counter-clockwise"
            instructions.append(f"rotate {direction} ({abs(roll_deg):.1f} deg)")
        if not instructions:
            instructions.append(f"adjust mount ({report['drift_px']:.1f} px drift)")

    mask = arm_mask(ref_gray.shape[::-1], rig, q, K, dist) if (rig is not None and K is not None and q is not None) else None
    return {
        **report,
        "aligned": aligned,
        "dx_px": round(dx_px, 2),
        "dy_px": round(dy_px, 2),
        "roll_deg": round(roll_deg, 2),
        "error_mm": error_mm,
        "instructions": instructions,
        "reference_edges": _extract_reference_edges(ref_gray, mask=mask),
        "arm_outline": _project_arm_outline(rig, K, dist, q=q),
    }


def _draw_dashed_line(img, p1, p2, color, thickness=1, dash=8, gap=6):
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    length = float(np.hypot(x2 - x1, y2 - y1))
    if length < 1.0:
        return
    ux, uy = (x2 - x1) / length, (y2 - y1) / length
    pos = 0.0
    while pos < length:
        end = min(pos + dash, length)
        a = (int(round(x1 + ux * pos)), int(round(y1 + uy * pos)))
        b = (int(round(x1 + ux * end)), int(round(y1 + uy * end)))
        cv2.line(img, a, b, color, thickness, cv2.LINE_AA)
        pos += dash + gap


def render_alignment_overlay(image, guide: dict):
    """Render cyan dashed reference edges, orange dashed arm outline, and status bar."""
    canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    for x1, y1, x2, y2 in guide.get("reference_edges") or []:
        _draw_dashed_line(canvas, (x1, y1), (x2, y2), (255, 255, 0), thickness=1)
    outline = guide.get("arm_outline") or []
    for a, b in zip(outline, outline[1:]):
        _draw_dashed_line(canvas, a, b, (0, 165, 255), thickness=2)
    color = (0, 200, 0) if guide.get("aligned") else (0, 140, 255)
    label = " | ".join(guide.get("instructions") or [])
    cv2.putText(canvas, label, (12, max(24, canvas.shape[0] - 14)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    return canvas
