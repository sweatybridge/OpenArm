"""Visual tip detection, frame orientation, and post-grasp verification, shared
by the capture server and the isolated workflow activity.

All functions here are pure functions of frames, joints, and camera/rig
calibration (OpenCV + numpy + b601_ik), so they run identically in capture,
workflow activities, and offline tests without importing aiohttp or Pinocchio.
"""
from __future__ import annotations

import numpy as np

import auto_calibrate
import calib as calib_mod
import b601_ik


# The B601 lime-green gripper housing sits halfway along link6 -> gripper_end
# (`TOOL_XYZ = [0, 0, 0.16621]`), with its visible green centroid laterally
# offset by -14 mm in link6 +x (which is -0.014 m in gripper_end +z, -0.0831 m
# in gripper_end +x). Calibrated against Issue #17 parked H1 and extended H3
# holds, cutting constant collar-to-tip bias from 13.7-15.0 mm to <1.5 mm.
_COLLAR_CENTER_FRAC = 0.50
_COLLAR_LOCAL_EE_M = np.array([-0.0831, 0.0, -0.014], dtype=float)
# Minimum detection confidence (1 - err/collar_gate) to report a green-collar
# tip; partially occluded blobs (score 0.27-0.36 in Issue #16) abstain as None.
_COLLAR_MIN_SCORE = 0.40


def _project_point(p3, K, dist, T_base_cam):
    """Project one 3D base-frame point into pixels, or None if behind camera."""
    import cv2

    R = np.asarray(T_base_cam[:3, :3], dtype=float)
    t = np.asarray(T_base_cam[:3, 3], dtype=float)
    pc = R.T @ (np.asarray(p3, dtype=float).reshape(3) - t)
    if float(pc[2]) <= 0.05:
        return None
    uv, _ = cv2.projectPoints(
        pc.reshape(1, 1, 3), np.zeros(3), np.zeros(3),
        np.asarray(K, dtype=float), np.asarray(dist, dtype=float).reshape(-1),
    )
    return uv.reshape(2)


def _arm_joint_pixels(q6, K, dist, T_base_cam):
    """Projected pixels for joints j1..j6, collar center, and gripper_end."""
    tool_T, frames = b601_ik.forward(np.asarray(q6, dtype=float).reshape(6), with_frames=True)
    pts3d = [p for p, _z in frames]  # j1..j6 origins in base frame
    ee3d = tool_T[:3, 3]
    collar3d = tool_T[:3, :3] @ _COLLAR_LOCAL_EE_M + ee3d
    joints_uv = [_project_point(p, K, dist, T_base_cam) for p in pts3d]
    ee_uv = _project_point(ee3d, K, dist, T_base_cam)
    collar_uv = _project_point(collar3d, K, dist, T_base_cam)
    return joints_uv, collar_uv, ee_uv


def _point_to_seg_dist(pts, a, b):
    """Per-point Euclidean distance from Nx2 `pts` to 2D segment a->b."""
    ab = b - a
    denom = float(ab @ ab)
    if denom <= 1e-12:
        return np.hypot(pts[:, 0] - a[0], pts[:, 1] - a[1])
    t = np.clip(((pts - a) @ ab) / denom, 0.0, 1.0)
    proj = a + t[:, None] * ab[None, :]
    return np.hypot(pts[:, 0] - proj[:, 0], pts[:, 1] - proj[:, 1])


def _arm_green_support(frame, q6, K, dist, T_base_cam, radius_px=70.0):
    """Count green pixels lying near the projected arm skeleton (j2..ee)."""
    mask = auto_calibrate.green_mask(frame)
    ys, xs = np.nonzero(mask)
    if len(xs) < 100:
        return 0
    # Subsample dense masks for fast orientation scoring.
    step = max(1, len(xs) // 4000)
    pts = np.stack([xs[::step], ys[::step]], axis=1).astype(float)
    joints_uv, _collar_uv, ee_uv = _arm_joint_pixels(q6, K, dist, T_base_cam)
    chain = [p for p in joints_uv[1:] + [ee_uv] if p is not None]
    if len(chain) < 2:
        return 0
    min_d = np.full(len(pts), np.inf, dtype=float)
    for a, b in zip(chain[:-1], chain[1:]):
        d = _point_to_seg_dist(pts, a, b)
        min_d = np.minimum(min_d, d)
    return int((min_d <= radius_px).sum()) * step


def orient_frame(frame, q6, K, dist, T_base_cam, calib_size, hint_turn=None):
    """Rotate a landscape/portrait-mismatched frame onto the calibration grid.

    Returns `(upright_frame, turns, grid_scale)` where `turns` is in `{0, 1, 3}`
    (quarter turns clockwise) and `grid_scale = upright_w / calib_w`. When the
    frame aspect is swapped vs `calib_size` and `hint_turn` is None, scores
    CW90 (`1`) vs CCW90 (`3`) by green-arm overlap with the projected skeleton.
    """
    import cv2

    if frame is None:
        return None, 0, 1.0
    fh, fw = int(frame.shape[0]), int(frame.shape[1])
    if not calib_size or len(calib_size) < 2 or calib_size[0] <= 0 or calib_size[1] <= 0:
        return frame, 0, 1.0
    cw, ch = int(calib_size[0]), int(calib_size[1])
    if calib_mod.turns_for_shapes((cw, ch), (fw, fh)) == 0:
        return frame, 0, float(fw) / float(cw)

    # Frame is rotated +/- 90 degrees relative to calibration grid.
    upright_size = (fh, fw)
    scale = float(fh) / float(cw)
    K_scaled = calib_mod.scale_K(np.asarray(K, dtype=float), (cw, ch), upright_size)

    def _rot(t):
        if t == 1:
            return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        if t == 3:
            return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return frame

    if hint_turn in (1, 3):
        return _rot(int(hint_turn)), int(hint_turn), scale

    c1 = _rot(1)
    c3 = _rot(3)
    s1 = _arm_green_support(c1, q6, K_scaled, dist, T_base_cam, radius_px=75.0 * scale)
    s3 = _arm_green_support(c3, q6, K_scaled, dist, T_base_cam, radius_px=75.0 * scale)
    chosen = 1 if s1 >= s3 else 3
    return (c1 if chosen == 1 else c3), chosen, scale


def _detect_tip_collar(frame, q6, K, dist, T_base_cam, scale=1.0):
    """Corridor-constrained green-collar detector for base-marker rigs (`t_tip ~ 0`).

    Isolates the green gripper housing along the `j6 -> ee` tool axis while
    excluding upstream link covers (`j2-j3`, `j3-j4`) that cause false positives
    when the arm folds. Maps the observed distal collar edge rigidly onto the
    black fingertips (`ee`), working uniformly in both horizontal and top-down
    orientations with zero systematic collar-to-tip bias.
    """
    import cv2

    joints_uv, p_collar_end, p_ee = _arm_joint_pixels(q6, K, dist, T_base_cam)
    p_j6 = joints_uv[5]
    if p_j6 is None or p_ee is None or p_collar_end is None:
        return None
    seg = p_ee - p_j6
    L = float(np.linalg.norm(seg))
    if L < 8.0 * float(scale):
        return None
    u_dir = seg / L
    v_dir = np.array([-u_dir[1], u_dir[0]], dtype=float)

    mask = auto_calibrate.green_mask(frame)
    area_scale = float(scale) * float(scale)
    min_blob = float(auto_calibrate.GREEN_MIN_BLOB_PX) * area_scale
    if int(mask.sum()) // 255 < auto_calibrate.MIN_GREEN_PX * area_scale:
        return None

    # Upstream link segments (j2-j3, j3-j4, j4-j5) for link-decal exclusion.
    # Including j4-j5 prevents the green wrist housing behind j6 from merging
    # into the collar blob in top-down x+ poses (Issue #14 #4 / #16 P2).
    upstream = []
    for a, b in (
        (joints_uv[1], joints_uv[2]),
        (joints_uv[2], joints_uv[3]),
        (joints_uv[3], joints_uv[4]),
    ):
        if a is not None and b is not None:
            upstream.append((a, b))

    perp_gate = max(65.0 * float(scale), 0.32 * L)
    along_min = 0.10 * L
    along_max = 0.88 * L
    collar_gate = max(65.0 * float(scale), 0.28 * L)
    collar_core = max(35.0 * float(scale), 0.18 * L)

    # Filter pixels into the gripper corridor before connected-component analysis
    # so a merged link+collar silhouette splits cleanly at the corridor boundary.
    h, w = mask.shape[:2]
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    pts = np.stack([xs, ys], axis=1).astype(float)
    rel = pts - p_j6
    along = rel @ u_dir
    perp = np.abs(rel @ v_dir)
    in_corr = (along >= along_min) & (along <= along_max) & (perp <= perp_gate)
    if not np.any(in_corr):
        return None

    c_pts = pts[in_corr]
    d_tool = _point_to_seg_dist(c_pts, p_j6, p_ee)
    d_collar = np.hypot(c_pts[:, 0] - p_collar_end[0], c_pts[:, 1] - p_collar_end[1])
    keep = np.ones(len(c_pts), dtype=bool)
    for a, b in upstream:
        d_up = _point_to_seg_dist(c_pts, a, b)
        # Drop pixels strictly closer to an upstream link unless inside collar core.
        keep &= (d_tool <= d_up + 1e-6) | (d_collar <= collar_core)
    if not np.any(keep):
        return None

    corr_mask = np.zeros((h, w), dtype=np.uint8)
    kept = c_pts[keep].astype(int)
    corr_mask[kept[:, 1], kept[:, 0]] = 255

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(corr_mask, 8)
    best = None  # (err_px, p_obs_collar, area)
    for idx in range(1, count):
        area = float(stats[idx, cv2.CC_STAT_AREA])
        if area < min_blob:
            continue
        p_obs = np.asarray(centroids[idx], dtype=float)
        err = float(np.linalg.norm(p_obs - p_collar_end))
        if err > collar_gate:
            continue
        if best is None or err < best[0]:
            best = (err, p_obs, area)

    if best is None:
        return None
    err, p_obs_collar, _area = best
    score = max(0.0, 1.0 - err / collar_gate)
    if score < _COLLAR_MIN_SCORE:
        return None
    # Rigid collar-to-fingertip projection: removes the constant green-housing
    # offset while preserving the exact 2D residual (sag, zero bias, camera drift).
    uv_tip = p_obs_collar + (p_ee - p_collar_end)
    return {"detector": "green-collar", "uv": [float(uv_tip[0]), float(uv_tip[1])], "score": float(score)}


def detect_tip(frame, q6, K, dist, T_base_cam, t_tip, scale=1.0):
    """The tip pixel: corridor-constrained green collar (base-marker rig) or
    calibrated green tip with fragment-cleaned retry. None, never a guess.

    A failed detection is `detected: null` (§5.3): the oracle reports what it
    saw, and a missing measurement is not a zero error.
    """
    import cv2

    t_tip_arr = np.asarray(t_tip, dtype=float).reshape(-1)
    # Base-marker rigs have tip_offset = [0, 0, 0] (projecting to the black
    # fingertips `ee`), while the green gripper housing sits along `j6 -> ee`.
    if float(np.linalg.norm(t_tip_arr)) < 1e-3:
        return _detect_tip_collar(frame, q6, K, dist, T_base_cam, scale=scale)

    options = auto_calibrate.DetectOptions()
    area_scale = float(scale) * float(scale)
    size = (int(frame.shape[1]), int(frame.shape[0]))
    try:
        found = auto_calibrate.detect_tip_green(frame, q6, K, dist, T_base_cam, t_tip,
                                                options, size, scale=scale)
        return {"detector": "green", "uv": [found.u, found.v], "score": found.score}
    except auto_calibrate.AutoError:
        pass
    mask = auto_calibrate.green_mask(frame)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, 8)
    clean = np.zeros_like(mask)
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] >= auto_calibrate.GREEN_MIN_BLOB_PX * area_scale:
            clean[labels == index] = 255
    if int(clean.sum()) // 255 < auto_calibrate.MIN_GREEN_PX * area_scale:
        return None
    try:
        found = auto_calibrate.detect_tip_green(frame, q6, K, dist, T_base_cam, t_tip,
                                                options, size, mask=clean, scale=scale)
    except auto_calibrate.AutoError:
        return None
    return {"detector": "green", "uv": [found.u, found.v], "score": found.score}


def verify_grasp(pre_frame, post_frame, pick_uv, radius_px=65.0, scale=1.0,
                 post_q6=None, K=None, dist=None, T_base_cam=None, place_uv=None):
    """Verify whether the target object left the pick zone (and, when `place_uv`
    is supplied on an unobstructed post-park frame, arrived at the place zone).

    Uses projected arm-skeleton occlusion gating (when `post_q6`, `K`, `dist`,
    `T_base_cam` are supplied) plus translation-invariant template matching
    (`TM_CCOEFF_NORMED` over a local ±55 px search window), aligned Lab color
    difference, and HSV histogram correlation around `pick_uv`. Tolerates a
    missed grasp nudging the object a few centimetres or casting an overhead
    arm shadow on the table while cleanly detecting object removal across
    arbitrary object colors. When `place_uv` is provided, also checks that an
    object appeared at `place_uv` so knocking an object off the table is not
    misclassified as a successful grasp/transfer.
    """
    import cv2

    if pre_frame is None or post_frame is None or pick_uv is None:
        return {"grasped": None, "confidence": "low", "reason": "missing_input"}
    if pre_frame.shape[:2] != post_frame.shape[:2]:
        post_frame = cv2.resize(post_frame, (pre_frame.shape[1], pre_frame.shape[0]),
                                interpolation=cv2.INTER_AREA)
    h, w = pre_frame.shape[:2]
    cx, cy = float(pick_uv[0]), float(pick_uv[1])
    r = max(20, int(round(float(radius_px) * float(scale))))
    # ±95 px search window (Issue #14 #2 / #16 P1): tolerates a 2-5 cm nudge
    # without misclassifying a shoved plush as a successful grasp departure.
    shift_r = max(16, int(round(95.0 * float(scale))))
    x0, x1 = max(0, int(round(cx)) - r), min(w, int(round(cx)) + r)
    y0, y1 = max(0, int(round(cy)) - r), min(h, int(round(cy)) + r)
    if (x1 - x0) < 20 or (y1 - y0) < 20:
        return {"grasped": None, "confidence": "low", "reason": "pick_uv_out_of_frame",
                "pick_uv": [round(cx, 1), round(cy, 1)]}

    def _arm_geom():
        if post_q6 is None or K is None or dist is None or T_base_cam is None:
            return None, None
        try:
            joints_uv, _collar_uv, ee_uv = _arm_joint_pixels(post_q6, K, dist, T_base_cam)
            chain = [p for p in joints_uv[1:] + [ee_uv] if p is not None]
            return (chain if len(chain) >= 2 else None), ee_uv
        except Exception:  # noqa: BLE001 - fall back to pixel checks if FK/proj fails
            return None, None

    arm_chain, post_ee_uv = _arm_geom()

    def _arm_dist_to(uv_pt):
        if arm_chain is None:
            return None
        p_arr = np.asarray([[float(uv_pt[0]), float(uv_pt[1])]], dtype=float)
        return min(
            float(_point_to_seg_dist(p_arr, a, b)[0])
            for a, b in zip(arm_chain[:-1], arm_chain[1:])
        )

    # Geometric arm-skeleton + lifted-gripper occlusion guard: black motor/wrist
    # housings are invisible to `green_mask`, and a grasped object hangs directly
    # around `post_ee_uv` during vertical lift. Abstain whenever the arm skeleton
    # covers `pick_uv` OR the lifted fingertips are still directly above `pick_uv`
    # (prevents mid-lift false POST /stop on the held object itself).
    occlude_gate = max(75.0, float(radius_px) + 15.0) * float(scale)
    min_arm_d = _arm_dist_to((cx, cy))
    if min_arm_d is not None and min_arm_d < occlude_gate:
        return {
            "grasped": None, "confidence": "low",
            "reason": "arm_occludes_pick_zone",
            "arm_dist_px": round(min_arm_d, 1),
            "pick_uv": [round(cx, 1), round(cy, 1)],
        }
    ee_hold_gate = max(115.0, float(radius_px) + 50.0) * float(scale)
    if post_ee_uv is not None:
        ee_pick_d = float(np.hypot(float(post_ee_uv[0]) - cx, float(post_ee_uv[1]) - cy))
        if ee_pick_d < ee_hold_gate:
            return {
                "grasped": None, "confidence": "low",
                "reason": "gripper_near_pick_zone",
                "ee_dist_px": round(ee_pick_d, 1),
                "pick_uv": [round(cx, 1), round(cy, 1)],
            }

    def _patch_metrics(ux, uy, allow_shift=True, exclude_ee_uv=None, exclude_place_uv=None):
        px0, px1 = max(0, int(round(ux)) - r), min(w, int(round(ux)) + r)
        py0, py1 = max(0, int(round(uy)) - r), min(h, int(round(uy)) + r)
        if (px1 - px0) < 20 or (py1 - py0) < 20:
            return None
        tpl = pre_frame[py0:py1, px0:px1]
        pre_arm = auto_calibrate.green_mask(tpl) > 0
        post_center = post_frame[py0:py1, px0:px1]
        post_arm = auto_calibrate.green_mask(post_center) > 0
        vfrac = float(np.mean((~pre_arm) & (~post_arm)))
        if vfrac < 0.35:
            return {"occluded": True, "valid_frac": vfrac}
        th, tw = tpl.shape[:2]
        eff_shift_r = shift_r
        d_pick_place = None
        if exclude_place_uv is not None:
            d_pick_place = float(np.hypot(
                float(exclude_place_uv[0]) - float(ux),
                float(exclude_place_uv[1]) - float(uy),
            ))
            # Issue #17 P0: cap the pick search window to <= 45% of pick->place
            # distance so a short (~10-15 cm) transfer cannot slide matchTemplate
            # onto the placed object sitting at place_uv.
            if d_pick_place > 1.0:
                eff_shift_r = min(eff_shift_r, max(0, int(round(0.45 * d_pick_place))))
        if allow_shift and eff_shift_r > 0:
            sx0, sx1 = max(0, px0 - eff_shift_r), min(w, px1 + eff_shift_r)
            sy0, sy1 = max(0, py0 - eff_shift_r), min(h, py1 + eff_shift_r)
            search = post_frame[sy0:sy1, sx0:sx1]
            res_tm = cv2.matchTemplate(search, tpl, cv2.TM_CCOEFF_NORMED)
            rh, rw = res_tm.shape[:2]
            need_mask = (exclude_ee_uv is not None) or (
                exclude_place_uv is not None and d_pick_place is not None and d_pick_place > 1.0
            )
            if need_mask:
                cand_cx = sx0 + np.arange(rw, dtype=float)[None, :] + 0.5 * tw
                cand_cy = sy0 + np.arange(rh, dtype=float)[:, None] + 0.5 * th
                d_pick = np.hypot(cand_cx - float(ux), cand_cy - float(uy))
                forbidden = np.zeros((rh, rw), dtype=bool)
                # Exclude candidate matches near the lifted fingertips `exclude_ee_uv`
                # so a held object hanging in the gripper can never masquerade as a
                # nudged miss on the table.
                if exclude_ee_uv is not None:
                    d_ee = np.hypot(cand_cx - float(exclude_ee_uv[0]),
                                    cand_cy - float(exclude_ee_uv[1]))
                    ee_excl_r = max(95.0, float(radius_px) + 30.0) * float(scale)
                    forbidden |= (d_ee < ee_excl_r) | (d_ee < d_pick)
                # Exclude candidate matches closer to `place_uv` than `pick_uv`
                # (or inside the place zone) so short transfers never self-match
                # at their destination.
                if exclude_place_uv is not None and d_pick_place is not None and d_pick_place > 1.0:
                    d_pl = np.hypot(cand_cx - float(exclude_place_uv[0]),
                                    cand_cy - float(exclude_place_uv[1]))
                    place_excl_r = min(float(r), 0.55 * d_pick_place)
                    forbidden |= (d_pl < place_excl_r) | (d_pl < d_pick)
                if np.all(forbidden):
                    return {"occluded": True, "valid_frac": 0.0}
                res_tm = np.where(forbidden, -2.0, res_tm).astype(np.float32)
            _, tm_m, _, max_loc = cv2.minMaxLoc(res_tm)
            tm_m = float(tm_m)
            bx0, by0 = sx0 + max_loc[0], sy0 + max_loc[1]
            best_patch = search[max_loc[1]:max_loc[1] + th, max_loc[0]:max_loc[0] + tw]
        else:
            bx0, by0 = px0, py0
            best_patch = post_center
            res_tm = cv2.matchTemplate(post_center, tpl, cv2.TM_CCOEFF_NORMED)
            tm_m = float(res_tm[0, 0])
        tpl_lab = cv2.cvtColor(tpl, cv2.COLOR_BGR2LAB).astype(np.float32)
        bp_lab = cv2.cvtColor(best_patch, cv2.COLOR_BGR2LAB).astype(np.float32)
        valid = (~pre_arm) & (auto_calibrate.green_mask(best_patch) == 0)
        if exclude_ee_uv is not None or (
            exclude_place_uv is not None and d_pick_place is not None and d_pick_place > 1.0
        ):
            yy, xx = np.ogrid[by0:by0 + th, bx0:bx0 + tw]
            if exclude_ee_uv is not None:
                # Also exclude pixels inside the held-object radius around ee_uv so
                # a corner of the lifted object cannot leak chromatic pixels into best_patch.
                ee_px_r = max(55.0, 0.85 * float(radius_px)) * float(scale)
                valid &= ((xx - float(exclude_ee_uv[0])) ** 2 + (yy - float(exclude_ee_uv[1])) ** 2) >= (ee_px_r ** 2)
            if exclude_place_uv is not None and d_pick_place is not None and d_pick_place > 1.0:
                # Exclude pixels inside the destination zone that are closer to
                # place_uv than pick_uv so the placed object cannot bleed color
                # into best_patch's chromatic histogram on short transfers.
                d2_pl = (xx - float(exclude_place_uv[0])) ** 2 + (yy - float(exclude_place_uv[1])) ** 2
                d2_pk = (xx - float(ux)) ** 2 + (yy - float(uy)) ** 2
                pl_px_r = max(55.0, 0.85 * float(radius_px)) * float(scale)
                valid &= ~((d2_pl < (pl_px_r ** 2)) & (d2_pl < d2_pk))
        if int(valid.sum()) < 64:
            return {"occluded": True, "valid_frac": float(np.mean(valid))}
        diff = tpl_lab[valid] - bp_lab[valid]
        de = np.sqrt(np.sum(diff * diff, axis=1))
        m_de = float(np.mean(de))
        chg = float(np.mean(de > 22.0))
        tpl_hsv = cv2.cvtColor(tpl, cv2.COLOR_BGR2HSV)
        bp_hsv = cv2.cvtColor(best_patch, cv2.COLOR_BGR2HSV)
        h1 = cv2.calcHist([tpl_hsv], [0, 1], None, [18, 16], [0, 180, 0, 256])
        h2 = cv2.calcHist([bp_hsv], [0, 1], None, [18, 16], [0, 180, 0, 256])
        cv2.normalize(h1, h1)
        cv2.normalize(h2, h2)
        hc = float(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL))
        # Chromatic foreground histogram (S >= 40, excluding green arm pixels):
        # prevents a large uniform neutral table background from masking the
        # disappearance of a colored object while keeping nudged/deformed
        # colored objects (like Task 1's red plush) near ~0.98. Require at least
        # 35% chromatic-area retention so a tiny leftover edge sliver (e.g. 2%)
        # does not normalize back up to 1.0 after the object has been lifted.
        fg_mask1 = ((tpl_hsv[:, :, 1] >= 40) & valid).astype(np.uint8) * 255
        fg_mask2 = ((bp_hsv[:, :, 1] >= 40) & valid).astype(np.uint8) * 255
        fg_frac1 = float(np.mean(fg_mask1 > 0))
        fg_frac2 = float(np.mean(fg_mask2 > 0))
        if fg_frac1 >= 0.05:
            fg_retention = fg_frac2 / max(fg_frac1, 1e-6)
            if fg_frac2 < 0.015 or fg_retention < 0.35:
                fg_hc = 0.0
            else:
                fh1 = cv2.calcHist([tpl_hsv], [0, 1], fg_mask1, [18, 16], [0, 180, 0, 256])
                fh2 = cv2.calcHist([bp_hsv], [0, 1], fg_mask2, [18, 16], [0, 180, 0, 256])
                cv2.normalize(fh1, fh1)
                cv2.normalize(fh2, fh2)
                fg_hc = float(cv2.compareHist(fh1, fh2, cv2.HISTCMP_CORREL)) * min(1.0, fg_retention / 0.50)
        else:
            fg_hc = None
        return {
            "occluded": False, "valid_frac": vfrac,
            "tm_max": tm_m, "mean_de": m_de, "changed_frac": chg, "hist_corr": hc,
            "fg_hist_corr": fg_hc,
        }

    pick_m = _patch_metrics(
        cx, cy, allow_shift=True, exclude_ee_uv=post_ee_uv, exclude_place_uv=place_uv,
    )
    if pick_m is None:
        return {"grasped": None, "confidence": "low", "reason": "pick_uv_out_of_frame",
                "pick_uv": [round(cx, 1), round(cy, 1)]}
    if pick_m["occluded"]:
        return {
            "grasped": None, "confidence": "low", "reason": "pick_zone_occluded",
            "valid_frac": round(pick_m["valid_frac"], 3), "pick_uv": [round(cx, 1), round(cy, 1)],
        }

    tm_max = pick_m["tm_max"]
    mean_de = pick_m["mean_de"]
    changed_frac = pick_m["changed_frac"]
    hist_corr = pick_m["hist_corr"]
    fg_hist_corr = pick_m.get("fg_hist_corr")
    valid_frac = pick_m["valid_frac"]

    # Effective histogram correlation uses the chromatic foreground channel
    # when the pre-pick object is colored (so a uniform neutral table never
    # hides object removal), while a 2-5 cm nudge keeps both full and chromatic
    # histograms >= 0.90 (Issue #16 Task 1: hist_corr = 0.989).
    eff_hist_corr = fg_hist_corr if fg_hist_corr is not None else hist_corr
    hist_departed = (eff_hist_corr < 0.85) or (tm_max < 0.45 and eff_hist_corr < 0.92)
    grasped = bool(tm_max < 0.72 and changed_frac >= 0.20 and mean_de >= 18.0 and hist_departed)
    # Shadow- and nudge-tolerant high-confidence miss bar: overhead arm shadows
    # or small nudges raise Lab `changed_frac` to 0.19-0.36 while gain-invariant
    # `tm_max` (>= 0.75) or HSV `eff_hist_corr` (>= 0.90) confirms the target
    # object never left the pick zone.
    if (grasped and tm_max < 0.62 and changed_frac >= 0.25 and eff_hist_corr < 0.80) or (
        (not grasped) and (
            (tm_max >= 0.80 and changed_frac <= 0.18)
            or (tm_max >= 0.75 and eff_hist_corr >= 0.72)
            or (eff_hist_corr >= 0.90)
        )
    ):
        confidence = "high"
    else:
        confidence = "medium"

    out = {
        "grasped": grasped,
        "confidence": confidence,
        "tm_max": round(tm_max, 4),
        "mean_de": round(mean_de, 2),
        "changed_frac": round(changed_frac, 3),
        "hist_corr": round(hist_corr, 4),
        "valid_frac": round(valid_frac, 3),
        "pick_uv": [round(cx, 1), round(cy, 1)],
    }
    if fg_hist_corr is not None:
        out["fg_hist_corr"] = round(fg_hist_corr, 4)

    # Place-zone arrival check (Issue #12): when `place_uv` is provided on a
    # clear post-park frame and the object left `pick_uv`, confirm something
    # actually appeared at `place_uv` so knocked-off-table / dropped transfers
    # are caught instead of returning a false-positive `grasped=True`.
    if place_uv is not None and grasped:
        px, py = float(place_uv[0]), float(place_uv[1])
        place_arm_d = _arm_dist_to((px, py))
        if place_arm_d is not None and place_arm_d < occlude_gate:
            out["place_arrived"] = None
            out["place_uv"] = [round(px, 1), round(py, 1)]
        else:
            place_m = _patch_metrics(px, py, allow_shift=False)
            if place_m is None or place_m["occluded"]:
                out["place_arrived"] = None
                out["place_uv"] = [round(px, 1), round(py, 1)]
            else:
                # Object arrived when the destination patch shows substantial
                # Lab color change relative to the unobstructed pre-pick frame.
                # Avoid relying on `tm_max` alone because low-texture table
                # surfaces have noisy TM_CCOEFF_NORMED (~0.55-0.65) even when empty.
                place_arrived = bool(
                    place_m["changed_frac"] >= 0.25 and place_m["mean_de"] >= 22.0
                )
                out["place_arrived"] = place_arrived
                out["place_tm_max"] = round(place_m["tm_max"], 4)
                out["place_mean_de"] = round(place_m["mean_de"], 2)
                out["place_changed_frac"] = round(place_m["changed_frac"], 3)
                out["place_uv"] = [round(px, 1), round(py, 1)]
                if not place_arrived:
                    out["pick_departed"] = True
                    out["grasped"] = False
                    out["reason"] = "object_missing_at_place"
                    out["confidence"] = (
                        "high" if (place_m["changed_frac"] < 0.20 and place_m["mean_de"] < 20.0)
                        else "medium"
                    )
    return out


def green_centroid(frame):
    """A geometry-free green centroid, for dry validation only.

    This exists so the durable chain can be exercised on a synthetic recording
    without a commissioned rig: it answers "where is the green cover in this
    frame", not "is the arm where the model predicts". The production detector
    above remains the only path used when `REBOT_WORKFLOW_DRY` is unset.
    """
    import cv2

    mask = auto_calibrate.green_mask(frame)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    best = None
    for index in range(1, count):
        area = stats[index, cv2.CC_STAT_AREA]
        if area < auto_calibrate.GREEN_MIN_BLOB_PX:
            continue
        if best is None or area > best[0]:
            best = (area, centroids[index])
    if best is None:
        return None
    return {"detector": "green-centroid", "uv": [float(best[1][0]), float(best[1][1])],
            "score": float(best[0])}


def _ray_plane_xy(pts_uv, K, dist, T_base_cam, plane_z):
    """Project Nx2 pixel coordinates onto horizontal plane `z = plane_z` in base frame."""
    import cv2

    pts = np.asarray(pts_uv, dtype=np.float64).reshape(-1, 1, 2)
    undist = cv2.undistortPoints(
        pts, np.asarray(K, dtype=np.float64), np.asarray(dist, dtype=np.float64).reshape(-1)
    ).reshape(-1, 2)
    rays_cam = np.concatenate([undist, np.ones((len(undist), 1), dtype=np.float64)], axis=1)
    R = np.asarray(T_base_cam[:3, :3], dtype=np.float64)
    cam_o = np.asarray(T_base_cam[:3, 3], dtype=np.float64).reshape(3)
    dirs = (R @ rays_cam.T).T
    valid = np.abs(dirs[:, 2]) > 1e-4
    if not np.any(valid):
        return np.empty((0, 2), dtype=np.float64)
    t = (float(plane_z) - cam_o[2]) / dirs[valid, 2]
    pos = t > 0.05
    if not np.any(pos):
        return np.empty((0, 2), dtype=np.float64)
    pts3 = cam_o[None, :] + t[pos, None] * dirs[valid][pos]
    return pts3[:, :2]


def _wrap_yaw_near(yaw_deg, ref_deg, period_deg=180.0):
    half = 0.5 * float(period_deg)
    delta = ((float(yaw_deg) - float(ref_deg) + half) % float(period_deg)) - half
    return float(ref_deg) + delta


def measure_object(
    frame,
    seed_uv,
    background=None,
    arm_mask=None,
    K=None,
    dist=None,
    T_base_cam=None,
    plane_z=0.0,
    height_m=0.0,
    search_radius_px=120,
    min_area_px=40,
):
    """Classical sub-pixel object geometry around a VLM seed pixel (u, v).

    Pure function of the image, optional empty-bench reference (gray or BGR),
    optional kinematic arm mask, and optional camera rig calibration. Uses
    two-tier segmentation (background difference -> local Lab border-ring
    contrast fallback) so colorless/pale objects work without hardcoded HSV
    ranges, and projects the contour onto the worktop plane when rig
    calibration is supplied to compute undistorted metric width, length, and
    base-frame grasp yaw.
    """
    import cv2

    if frame is None or frame.ndim < 2:
        return {"ok": False, "found": False, "reason": "no_frame"}
    fh, fw = int(frame.shape[0]), int(frame.shape[1])
    su, sv = float(seed_uv[0]), float(seed_uv[1])
    if not (0.0 <= su < fw and 0.0 <= sv < fh):
        return {"ok": False, "found": False, "reason": "seed_out_of_frame",
                "seed_uv": [round(su, 1), round(sv, 1)]}

    rad = max(32, int(round(search_radius_px)))
    x0 = max(0, int(round(su)) - rad)
    y0 = max(0, int(round(sv)) - rad)
    x1 = min(fw, int(round(su)) + rad + 1)
    y1 = min(fh, int(round(sv)) + rad + 1)
    rw, rh = x1 - x0, y1 - y0
    if rw < 16 or rh < 16:
        return {"ok": False, "found": False, "reason": "roi_too_small"}

    roi_bgr = frame[y0:y1, x0:x1]
    if roi_bgr.ndim == 2:
        roi_bgr = cv2.cvtColor(roi_bgr, cv2.COLOR_GRAY2BGR)
    roi_valid = np.ones((rh, rw), dtype=np.uint8) * 255
    if arm_mask is not None and arm_mask.shape[:2] == (fh, fw):
        roi_valid = (arm_mask[y0:y1, x0:x1] > 0).astype(np.uint8) * 255

    seed_lx, seed_ly = su - x0, sv - y0
    max_area = int(0.75 * rw * rh)

    def _pick_component(mask_bin):
        cleaned = cv2.bitwise_and(mask_bin, roi_valid)
        k3 = np.ones((3, 3), np.uint8)
        k5 = np.ones((5, 5), np.uint8)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, k3)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, k5)
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(cleaned, 8)
        if count <= 1:
            return None, None, None
        candidates = []
        max_dist = max(48.0, 0.45 * rad)
        for idx in range(1, count):
            bx, by, bw, bh, area = [int(v) for v in stats[idx]]
            if area < int(min_area_px) or area > max_area or bw < 4 or bh < 4:
                continue
            comp = (labels == idx).astype(np.uint8)
            contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not contours:
                continue
            cnt = max(contours, key=cv2.contourArea)
            c_area = float(cv2.contourArea(cnt))
            hull = cv2.convexHull(cnt)
            h_area = max(float(cv2.contourArea(hull)), 1.0)
            solidity = float(np.clip(c_area / h_area, 0.0, 1.0))
            if solidity < 0.25:
                continue
            cx, cy = float(centroids[idx][0]), float(centroids[idx][1])
            contains_seed = bool(
                0 <= int(round(seed_ly)) < rh
                and 0 <= int(round(seed_lx)) < rw
                and comp[int(round(seed_ly)), int(round(seed_lx))] > 0
            )
            # Distance from seed to closest contour point (0 if inside).
            if contains_seed:
                dist_px = 0.0
            else:
                d_val = cv2.pointPolygonTest(cnt, (float(seed_lx), float(seed_ly)), True)
                dist_px = max(0.0, -float(d_val))
            if dist_px > max_dist:
                continue
            prox = 1.0 / (1.0 + (dist_px / 25.0) ** 2)
            score = (2.0 if contains_seed else 1.0) * prox * solidity * (area ** 0.35)
            candidates.append({
                "idx": idx, "score": float(score), "area": float(area),
                "solidity": solidity, "cnt": cnt, "hull": hull, "comp": comp,
                "bbox_local": (bx, by, bw, bh), "centroid_local": (cx, cy),
                "dist_px": dist_px, "contains_seed": contains_seed,
            })
        if not candidates:
            return None, None, None
        candidates.sort(key=lambda c: c["score"], reverse=True)
        best = candidates[0]
        ambiguity = 0.0
        for other in candidates[1:]:
            if other["dist_px"] <= max(60.0, best["dist_px"] + 30.0):
                ambiguity = float(other["score"] / max(best["score"], 1e-9))
                break
        return best, ambiguity, len(candidates)

    best = None
    ambiguity = 0.0
    n_cand = 0
    method = None

    # Tier 1: Empty-bench / witness background difference (handles colorless/pale objects).
    if background is not None and background.ndim >= 2:
        bg_use = background
        if bg_use.shape[:2] != (fh, fw):
            bg_use = cv2.resize(bg_use, (fw, fh), interpolation=cv2.INTER_AREA)
        bg_roi = bg_use[y0:y1, x0:x1]
        if bg_roi.ndim == 3 and roi_bgr.ndim == 3:
            lab_cur = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
            lab_bg = cv2.cvtColor(bg_roi, cv2.COLOR_BGR2LAB).astype(np.float32)
            diff = np.linalg.norm(lab_cur - lab_bg, axis=2)
            thresh = max(18.0, float(np.percentile(diff[roi_valid > 0], 85)) * 0.6) if np.any(roi_valid > 0) else 18.0
        else:
            g_cur = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
            g_bg = (cv2.cvtColor(bg_roi, cv2.COLOR_BGR2GRAY) if bg_roi.ndim == 3 else bg_roi).astype(np.float32)
            diff = np.abs(g_cur - g_bg)
            thresh = max(20.0, float(np.percentile(diff[roi_valid > 0], 85)) * 0.6) if np.any(roi_valid > 0) else 20.0
        bg_mask = (diff >= thresh).astype(np.uint8) * 255
        best, ambiguity, n_cand = _pick_component(bg_mask)
        if best is not None:
            method = "background_diff"

    # Tier 2: Multi-modal CIE Lab border-ring contrast fallback (works without a
    # background frame and handles two-tone/patterned desk mats via K<=3 border
    # clusters so dark mat stripes never merge into the foreground object).
    if best is None:
        lab_roi = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        ring = np.zeros((rh, rw), dtype=bool)
        bw_ring = max(6, min(14, min(rh, rw) // 8))
        ring[:bw_ring, :] = True
        ring[-bw_ring:, :] = True
        ring[:, :bw_ring] = True
        ring[:, -bw_ring:] = True
        ring &= (roi_valid > 0)
        if int(np.count_nonzero(ring)) >= 20:
            bg_samples = lab_roi[ring].astype(np.float32)
            bg_med = np.median(bg_samples, axis=0)
            ring_spread = float(np.percentile(np.linalg.norm(bg_samples - bg_med[None, :], axis=1), 90))
            if len(bg_samples) >= 60 and ring_spread >= 14.0:
                # Two-tone / patterned surface: cluster the border ring into up
                # to 3 Lab modes and measure distance to the nearest mode.
                n_k = min(3, max(2, len(bg_samples) // 40))
                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
                _ret, _lbls, centers = cv2.kmeans(
                    bg_samples, n_k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
                de_map = np.min(
                    np.stack([np.linalg.norm(lab_roi - c[None, None, :], axis=2) for c in centers], axis=0),
                    axis=0,
                )
                ring_de = de_map[ring]
            else:
                de_map = np.linalg.norm(lab_roi - bg_med[None, None, :], axis=2)
                ring_de = de_map[ring]
            med_de = float(np.median(ring_de))
            mad_de = float(np.median(np.abs(ring_de - med_de))) * 1.4826
            thresh = max(14.0, med_de + 3.5 * max(mad_de, 2.5))
            local_mask = (de_map >= thresh).astype(np.uint8) * 255
            best, ambiguity, n_cand = _pick_component(local_mask)
            if best is not None:
                method = "local_contrast"

    if best is None:
        return {
            "ok": True,
            "found": False,
            "reason": "no_object_component_near_seed",
            "seed_uv": [round(su, 1), round(sv, 1)],
        }

    bx, by, bw, bh = best["bbox_local"]
    gx, gy = x0 + bx, y0 + by
    cx, cy = x0 + best["centroid_local"][0], y0 + best["centroid_local"][1]

    # Lower-third aim point on the actual foreground pixels (handles curved/L shapes).
    ys_l, xs_l = np.nonzero(best["comp"])
    lower_cut = by + 0.65 * bh
    lower_sel = ys_l >= lower_cut
    if int(np.count_nonzero(lower_sel)) >= 5:
        lt_u = float(x0 + np.median(xs_l[lower_sel]))
        lt_v = float(y0 + np.mean(ys_l[lower_sel]))
    else:
        lt_u = cx
        lt_v = float(gy + 0.75 * bh)

    border_clipped = bool(gx <= 1 or gy <= 1 or (gx + bw) >= fw - 2 or (gy + bh) >= fh - 2)
    rect = cv2.minAreaRect(best["cnt"])
    (_, _), (rw_px, rh_px), rect_ang = rect
    if rw_px < rh_px:
        major_px, minor_px = float(rh_px), float(rw_px)
        img_angle_deg = float(rect_ang) + 90.0
    else:
        major_px, minor_px = float(rw_px), float(rh_px)
        img_angle_deg = float(rect_ang)
    img_angle_deg = ((img_angle_deg + 90.0) % 180.0) - 90.0

    result = {
        "ok": True,
        "found": True,
        "method": method,
        "seed_uv": [round(su, 1), round(sv, 1)],
        "centroid_uv": [round(cx, 1), round(cy, 1)],
        "lower_third_uv": [round(lt_u, 1), round(lt_v, 1)],
        "bbox_uv": [int(gx), int(gy), int(bw), int(bh)],
        "area_px": int(round(best["area"])),
        "solidity": round(best["solidity"], 3),
        "border_clipped": border_clipped,
        "ambiguity_ratio": round(ambiguity, 3),
        "ambiguous": bool(ambiguity >= 0.65),
        "candidates": int(n_cand),
        "image_axis_deg": round(img_angle_deg, 1),
        "major_px": round(major_px, 1),
        "minor_px": round(minor_px, 1),
    }

    # Project the convex hull onto the worktop plane when rig calibration is supplied.
    if K is not None and dist is not None and T_base_cam is not None:
        hull_pts = best["hull"].reshape(-1, 2).astype(np.float64)
        hull_pts[:, 0] += float(x0)
        hull_pts[:, 1] += float(y0)
        target_z = float(plane_z) + float(height_m)
        xy = _ray_plane_xy(hull_pts, K, dist, T_base_cam, target_z)
        lt_xy = _ray_plane_xy(np.array([[lt_u, lt_v]], dtype=np.float64), K, dist, T_base_cam, target_z)
        if len(xy) >= 3:
            mean_xy = xy.mean(axis=0)
            # Minimum-area enclosing rectangle (rotating calipers) in base XY
            # minimizes the actual parallel-jaw span, avoiding the curved-vertex
            # density bias of vertex-weighted PCA on convex hulls.
            xy_mm = (xy * 1000.0).astype(np.float32).reshape(-1, 1, 2)
            rect_xy = cv2.minAreaRect(xy_mm)
            box_mm = cv2.boxPoints(rect_xy).astype(np.float64)
            e0 = box_mm[1] - box_mm[0]
            e1 = box_mm[2] - box_mm[1]
            len0 = float(np.linalg.norm(e0))
            len1 = float(np.linalg.norm(e1))
            if len0 >= len1 and len0 > 1e-6:
                major_mm, minor_mm = len0, len1
                v_major = e0 / len0
            elif len1 > 1e-6:
                major_mm, minor_mm = len1, len0
                v_major = e1 / len1
            else:
                centered = xy - mean_xy
                cov = (centered.T @ centered) / max(len(xy) - 1, 1)
                _evals, evecs = np.linalg.eigh(cov)
                v_major = evecs[:, 1]
                v_minor = evecs[:, 0]
                major_mm = float(np.ptp(centered @ v_major) * 1000.0)
                minor_mm = float(np.ptp(centered @ v_minor) * 1000.0)
            elongation = major_mm / max(minor_mm, 1.0)
            ref_xy = lt_xy[0] if len(lt_xy) else mean_xy
            radial_yaw_deg = float(np.degrees(np.arctan2(ref_xy[1], ref_xy[0])))
            axis_yaw_deg = float(np.degrees(np.arctan2(v_major[1], v_major[0])))

            # Oblique-camera height-parallax guard: when the camera sits at a
            # low elevation (< 50 deg), a tall 3D object's top pixels project
            # `H * cot(elev)` behind its base along the viewing ray, creating
            # fake elongation along `ray_yaw_deg`. When the full-hull major axis
            # aligns with the viewing ray on a low oblique camera, extract the
            # zero-parallax table-contact bottom edge (lowest pixel along image
            # +Z per cross-camera column) to recover the true ground orientation.
            cam_pos = np.asarray(T_base_cam, dtype=float)[:3, 3]
            obj_3d = np.array([float(ref_xy[0]), float(ref_xy[1]), float(target_z)], dtype=float)
            ray_vec = obj_3d - cam_pos
            horiz_dist = float(np.hypot(ray_vec[0], ray_vec[1]))
            cam_elev_deg = float(np.degrees(np.arctan2(-ray_vec[2], max(horiz_dist, 1e-6))))
            ray_yaw_deg = float(np.degrees(np.arctan2(ray_vec[1], ray_vec[0])))
            ray_diff_deg = abs(_wrap_yaw_near(axis_yaw_deg, ray_yaw_deg, 180.0) - ray_yaw_deg)
            parallax_corrected = False
            if cam_elev_deg < 50.0 and ray_diff_deg < 20.0 and elongation >= 1.15:
                uv_base = _project_point(obj_3d, K, dist, T_base_cam)
                uv_up = _project_point(obj_3d + np.array([0.0, 0.0, 0.05]), K, dist, T_base_cam)
                if uv_base is not None and uv_up is not None:
                    dz_uv = np.asarray(uv_up, float) - np.asarray(uv_base, float)
                    dz_norm = float(np.linalg.norm(dz_uv))
                    if dz_norm > 1.0:
                        dz_hat = dz_uv / dz_norm
                        dx_hat = np.array([-dz_hat[1], dz_hat[0]], dtype=float)
                        pts_uv = np.column_stack([xs_l + x0, ys_l + y0]).astype(np.float64)
                        h_proj = (pts_uv - uv_base[None, :]) @ dz_hat
                        c_proj = (pts_uv - uv_base[None, :]) @ dx_hat
                        bins = np.floor(c_proj / 2.0).astype(int)
                        contact_uv = []
                        for bn in np.unique(bins):
                            idx_b = np.where(bins == bn)[0]
                            contact_uv.append(pts_uv[idx_b[int(np.argmin(h_proj[idx_b]))]])
                        if len(contact_uv) >= 6:
                            c_uv_arr = np.asarray(contact_uv, dtype=np.float64)
                            c_xy_all = _ray_plane_xy(c_uv_arr, K, dist, T_base_cam, target_z)
                            if len(c_xy_all) >= 6:
                                lo_c, hi_c = np.percentile(c_proj, [10, 90])
                                c_proj_b = (c_uv_arr - uv_base[None, :]) @ dx_hat
                                mid_sel = (c_proj_b >= lo_c) & (c_proj_b <= hi_c)
                                c_fit = c_xy_all[mid_sel] if int(np.count_nonzero(mid_sel)) >= 5 else c_xy_all
                                c_cent = c_fit - c_fit.mean(axis=0)
                                _u, _s, vt = np.linalg.svd(c_cent, full_matrices=False)
                                v_contact = vt[0]
                                span_mm = float(np.ptp(c_xy_all @ v_contact) * 1000.0)
                                if span_mm >= 12.0:
                                    axis_yaw_deg = float(np.degrees(np.arctan2(v_contact[1], v_contact[0])))
                                    major_mm = span_mm
                                    # Keep minor_mm bounded by un-distorted cross-camera span
                                    minor_mm = min(minor_mm, span_mm)
                                    elongation = max(elongation, 1.25)
                                    parallax_corrected = True

            # B601 jaws open along local +/-Y (yaw_deg + 90 deg in base XY),
            # so aligning tool yaw with the object's major axis places the
            # parallel jaw faces along the long side and closes across minor_mm.
            elongated = bool(elongation >= 1.15 and major_mm >= 12.0)
            grasp_yaw_deg = (
                _wrap_yaw_near(axis_yaw_deg, radial_yaw_deg, 180.0)
                if elongated else radial_yaw_deg
            )
            max_jaw_mm = (
                (b601_ik.GRIPPER["motor7_open"] - b601_ik.GRIPPER["motor7_closed"])
                / b601_ik.GRIPPER["rad_per_mm"]
            )
            exceeds = False if parallax_corrected else bool(minor_mm > max_jaw_mm)
            # Target slightly tighter than measured minor width so compliance grips firmly;
            # the edge stall guard stops cleanly on contact. When oblique parallax
            # occluded the depth dimension, leave minor width & close width unset
            # rather than returning the un-occluded front-face span.
            suggested_close = (
                None if parallax_corrected
                else round(max(0.0, min(max_jaw_mm, minor_mm - 8.0)), 1)
            )
            result.update({
                "major_length_mm": round(major_mm, 1),
                "minor_width_mm": None if parallax_corrected else round(minor_mm, 1),
                "elongated": elongated,
                "axis_yaw_deg": round(_wrap_yaw_near(axis_yaw_deg, 0.0, 180.0), 1),
                "minor_axis_yaw_deg": round(_wrap_yaw_near(axis_yaw_deg + 90.0, 0.0, 180.0), 1),
                "radial_yaw_deg": round(radial_yaw_deg, 1),
                "grasp_yaw_deg": round(grasp_yaw_deg, 1),
                "camera_elevation_deg": round(cam_elev_deg, 1),
                "parallax_corrected": parallax_corrected,
                "suggested_close_width_mm": suggested_close,
                "exceeds_jaw_max": exceeds,
                "max_jaw_width_mm": round(max_jaw_mm, 1),
            })

    return result


def _project_points_batch(points_base, K, dist, T_base_cam):
    """Project an (N, 3) array of base-frame points into image pixels (N, 2) + depth (N,)."""
    pts = np.asarray(points_base, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return np.empty((0, 2), dtype=np.float64), np.empty((0,), dtype=np.float64)
    T_cb = np.linalg.inv(np.asarray(T_base_cam, dtype=np.float64))
    R = T_cb[:3, :3]
    t = T_cb[:3, 3]
    pc = pts @ R.T + t[None, :]
    z = pc[:, 2]
    safe_z = np.where(z > 1e-4, z, 1e-4)
    x = pc[:, 0] / safe_z
    y = pc[:, 1] / safe_z
    d = np.asarray(dist, dtype=np.float64).reshape(-1)
    k1 = float(d[0]) if len(d) > 0 else 0.0
    k2 = float(d[1]) if len(d) > 1 else 0.0
    p1 = float(d[2]) if len(d) > 2 else 0.0
    p2 = float(d[3]) if len(d) > 3 else 0.0
    k3 = float(d[4]) if len(d) > 4 else 0.0
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    K_arr = np.asarray(K, dtype=np.float64).reshape(3, 3)
    u = K_arr[0, 0] * xd + K_arr[0, 2]
    v = K_arr[1, 1] * yd + K_arr[1, 2]
    return np.column_stack([u, v]), z


def foreground_mask_bench(
    frame,
    *,
    background=None,
    arm_mask=None,
    K=None,
    dist=None,
    T_base_cam=None,
    plane_z=0.0,
    bounds=None,
):
    """Segment tabletop foreground objects (excluding robot arm) as uint8 0/255 mask.

    Uses empty-bench `background` difference when available; otherwise samples
    the projected worktop plane in CIE Lab and segments foreground by adaptive
    Mahalanobis/Euclidean Lab distance from the tabletop color distribution.
    """
    import cv2

    fh, fw = frame.shape[:2]
    # Convention matches witness.arm_mask & measure_object: 255 (>0) = usable scene,
    # 0 = robot arm blanked out.
    arm_bool = None
    if arm_mask is not None and arm_mask.shape[:2] == (fh, fw):
        arm_bool = arm_mask == 0

    mask = None
    method = "lab_table"
    if background is not None:
        bg = background
        if bg.shape[:2] != (fh, fw):
            bg = cv2.resize(bg, (fw, fh), interpolation=cv2.INTER_AREA)
        if bg.ndim == 3 and frame.ndim == 3:
            lab_f = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
            lab_b = cv2.cvtColor(bg, cv2.COLOR_BGR2LAB).astype(np.float32)
            diff = np.linalg.norm(lab_f - lab_b, axis=2)
            thresh = 16.0
        else:
            gf = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            gb = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY) if bg.ndim == 3 else bg
            diff = cv2.absdiff(gf, gb).astype(np.float32)
            thresh = 18.0
        valid = ~arm_bool if arm_bool is not None else np.ones((fh, fw), dtype=bool)
        if int(np.count_nonzero(valid)) > 100:
            med = float(np.median(diff[valid]))
            mad = float(np.median(np.abs(diff[valid] - med))) * 1.4826
            thresh = max(thresh, med + 4.0 * max(mad, 2.5))
        mask = (diff >= thresh).astype(np.uint8) * 255
        method = "background_diff"
    else:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
        b = bounds or {"x_min": -0.02, "x_max": 0.64, "y_min": -0.45, "y_max": 0.45}
        sample_lab = None
        sample_uv = None
        if K is not None and dist is not None and T_base_cam is not None:
            xs = np.linspace(float(b["x_min"]), float(b["x_max"]), 34)
            ys = np.linspace(float(b["y_min"]), float(b["y_max"]), 40)
            gx, gy = np.meshgrid(xs, ys)
            pts = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, float(plane_z))])
            # Exclude robot base footprint r < 0.09 m
            keep = np.hypot(pts[:, 0], pts[:, 1]) >= 0.09
            pts = pts[keep]
            uv, zc = _project_points_batch(pts, K, dist, T_base_cam)
            ui = np.round(uv[:, 0]).astype(int)
            vi = np.round(uv[:, 1]).astype(int)
            ok = (zc > 0.05) & (ui >= 0) & (ui < fw) & (vi >= 0) & (vi < fh)
            if arm_bool is not None:
                ok_idx = np.where(ok)[0]
                ok[ok_idx] = ~arm_bool[vi[ok_idx], ui[ok_idx]]
            if int(np.count_nonzero(ok)) >= 30:
                sample_lab = lab[vi[ok], ui[ok]].astype(np.float32)
                sample_uv = (vi[ok], ui[ok])
        if sample_lab is None:
            # Fallback: uniform subsample of frame.
            sample_lab = lab[::8, ::8].reshape(-1, 3).astype(np.float32)

        # Multi-modal tabletop model (handles two-tone/patterned desk mats + table
        # edges): cluster sampled worktop pixels into up to K=5 Lab modes and keep
        # large (>=6% area) low-chroma modes so small colorful objects are never
        # absorbed into the tabletop background.
        table_centers = []
        if len(sample_lab) >= 60:
            med0 = np.median(sample_lab, axis=0)
            spread = float(np.percentile(np.linalg.norm(sample_lab - med0[None, :], axis=1), 90))
            if spread >= 12.0:
                n_k = min(5, max(2, len(sample_lab) // 60))
                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.5)
                _ret, lbls, centers = cv2.kmeans(
                    sample_lab, n_k, None, criteria, 4, cv2.KMEANS_PP_CENTERS)
                lbls = lbls.ravel()
                min_cnt = max(15, int(0.06 * len(sample_lab)))
                for k_idx in range(n_k):
                    if int(np.sum(lbls == k_idx)) >= min_cnt:
                        c = centers[k_idx]
                        chroma = float(np.hypot(c[1] - 128.0, c[2] - 128.0))
                        if chroma < 30.0:
                            table_centers.append(c)
        if not table_centers:
            med0 = np.median(sample_lab, axis=0)
            d0 = np.linalg.norm(sample_lab - med0[None, :], axis=1)
            inliers = sample_lab[d0 <= np.percentile(d0, 70)]
            if len(inliers) < 15:
                inliers = sample_lab
            table_centers = [np.median(inliers, axis=0)]

        de_all = np.min(
            np.stack([np.linalg.norm(lab - c[None, None, :], axis=2) for c in table_centers], axis=0),
            axis=0,
        )
        # Boost chroma separation slightly so colored objects pop off neutral mats.
        de_ab = np.min(
            np.stack([np.hypot(lab[:, :, 1] - c[1], lab[:, :, 2] - c[2]) for c in table_centers], axis=0),
            axis=0,
        )
        score = np.maximum(de_all, de_ab * 1.45)

        if sample_uv is not None:
            samp_scores = score[sample_uv[0], sample_uv[1]]
        else:
            samp_scores = score[::8, ::8].ravel()
        inlier_scores = samp_scores[samp_scores <= np.percentile(samp_scores, 75)]
        if len(inlier_scores) < 15:
            inlier_scores = samp_scores
        med_d = float(np.median(inlier_scores))
        mad_d = float(np.median(np.abs(inlier_scores - med_d))) * 1.4826
        thresh = max(18.0, med_d + 4.0 * max(mad_d, 3.0))
        mask = (score >= thresh).astype(np.uint8) * 255
        method = "lab_table"

    if arm_bool is not None:
        mask[arm_bool] = 0
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    return mask, method


def measure_object_height_dual(
    frame1,
    seed_uv1,
    *,
    K1,
    dist1,
    T1,
    frame2,
    K2,
    dist2,
    T2,
    background1=None,
    background2=None,
    arm_mask1=None,
    arm_mask2=None,
    plane_z=0.0,
    z_max_m=0.28,
    voxel_m=0.004,
    search_radius_px=140,
    m1=None,
):
    """Resolve true 3D height, 3D footprint, and zero-parallax grasp point of one object
    seen in both Cam 1 and Cam 2 via local 3D visual-hull (silhouette) carving.
    """
    import math
    import cv2

    if frame1 is None or frame2 is None or K1 is None or K2 is None or T1 is None or T2 is None:
        return {"ok": False, "reason": "missing_dual_camera_inputs"}

    # Step 1: Isolate the target object silhouette in Cam 1 around seed_uv1.
    if m1 is None:
        m1 = measure_object(
            frame1,
            seed_uv1,
            background=background1,
            arm_mask=arm_mask1,
            K=K1,
            dist=dist1,
            T_base_cam=T1,
            plane_z=plane_z,
            height_m=0.0,
            search_radius_px=search_radius_px,
        )
    if not m1.get("found"):
        return {"ok": False, "reason": "object_not_found_in_cam1"}

    fh1, fw1 = frame1.shape[:2]
    fh2, fw2 = frame2.shape[:2]
    fg1_full, meth1 = foreground_mask_bench(
        frame1, background=background1, arm_mask=arm_mask1,
        K=K1, dist=dist1, T_base_cam=T1, plane_z=plane_z,
    )
    fg2_full, meth2 = foreground_mask_bench(
        frame2, background=background2, arm_mask=arm_mask2,
        K=K2, dist=dist2, T_base_cam=T2, plane_z=plane_z,
    )

    # Restrict Cam 1 mask to the connected component around m1's bbox/centroid so
    # adjacent objects cannot merge into this target's 3D hull.
    gx, gy, bw, bh = m1["bbox_uv"]
    pad = max(8, int(round(0.15 * max(bw, bh))))
    x0 = max(0, gx - pad)
    y0 = max(0, gy - pad)
    x1 = min(fw1, gx + bw + pad)
    y1 = min(fh1, gy + bh + pad)
    comp1 = np.zeros((fh1, fw1), dtype=np.uint8)
    roi_fg1 = fg1_full[y0:y1, x0:x1]
    if int(np.count_nonzero(roi_fg1)) >= 12:
        n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(roi_fg1, connectivity=8)
        cx_l = int(np.clip(round(m1["centroid_uv"][0] - x0), 0, max(0, x1 - x0 - 1)))
        cy_l = int(np.clip(round(m1["centroid_uv"][1] - y0), 0, max(0, y1 - y0 - 1)))
        picked = int(lbls[cy_l, cx_l]) if n_lbl > 1 else 0
        if picked == 0 and n_lbl > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            picked = int(np.argmax(areas)) + 1
        if picked > 0:
            comp1[y0:y1, x0:x1] = (lbls == picked).astype(np.uint8) * 255
    if int(np.count_nonzero(comp1)) < 12:
        # Fallback: use the bbox mask from measure_object directly.
        comp1[max(0, gy):min(fh1, gy + bh), max(0, gx):min(fw1, gx + bw)] = 255

    # Step 2: Determine tight XY bounds covering the object's Cam-1 frustum from z=plane_z..z_max.
    box_corners_uv = np.array([
        [gx, gy], [gx + bw, gy], [gx + bw, gy + bh], [gx, gy + bh],
        [m1["centroid_uv"][0], m1["centroid_uv"][1]],
    ], dtype=np.float64)
    xy_lo = _ray_plane_xy(box_corners_uv, K1, dist1, T1, float(plane_z))
    xy_hi = _ray_plane_xy(box_corners_uv, K1, dist1, T1, float(plane_z) + float(z_max_m))
    all_xy = np.vstack([a for a in (xy_lo, xy_hi) if len(a) > 0]) if (len(xy_lo) or len(xy_hi)) else np.empty((0, 2))
    if len(all_xy) < 2:
        return {"ok": False, "reason": "ray_projection_failed"}

    # Clamp local carving box to a sensible workbench region around the object.
    xmin = max(-0.15, float(np.min(all_xy[:, 0])) - 0.02)
    xmax = min(0.75, float(np.max(all_xy[:, 0])) + 0.02)
    ymin = max(-0.55, float(np.min(all_xy[:, 1])) - 0.02)
    ymax = min(0.55, float(np.max(all_xy[:, 1])) + 0.02)
    if xmax - xmin < 0.01 or ymax - ymin < 0.01:
        return {"ok": False, "reason": "empty_local_bounds"}

    # Keep voxel count bounded (~<= 120k) for <10 ms latency even for large objects.
    step = float(voxel_m)
    nx = max(8, min(55, int(math.ceil((xmax - xmin) / step)) + 1))
    ny = max(8, min(55, int(math.ceil((ymax - ymin) / step)) + 1))
    nz = max(12, min(65, int(math.ceil(float(z_max_m) / step)) + 1))
    xs = np.linspace(xmin, xmax, nx)
    ys = np.linspace(ymin, ymax, ny)
    zs = np.linspace(float(plane_z) + 0.004, float(plane_z) + float(z_max_m), nz)

    gx3, gy3, gz3 = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.column_stack([gx3.ravel(), gy3.ravel(), gz3.ravel()])

    # Project all candidate voxels into Cam 1 & Cam 2.
    uv1, zc1 = _project_points_batch(pts, K1, dist1, T1)
    u1i = np.round(uv1[:, 0]).astype(int)
    v1i = np.round(uv1[:, 1]).astype(int)
    in1 = (zc1 > 0.05) & (u1i >= 0) & (u1i < fw1) & (v1i >= 0) & (v1i < fh1)
    idx1 = np.where(in1)[0]
    if len(idx1) == 0:
        return {"ok": False, "reason": "no_voxels_in_cam1"}
    hit1 = comp1[v1i[idx1], u1i[idx1]] > 0
    idx1 = idx1[hit1]
    if len(idx1) == 0:
        return {"ok": False, "reason": "no_cam1_silhouette_voxels"}

    # Only project Cam-1-occupied voxels into Cam 2 (huge speedup!).
    pts_sub = pts[idx1]
    uv2, zc2 = _project_points_batch(pts_sub, K2, dist2, T2)
    u2i = np.round(uv2[:, 0]).astype(int)
    v2i = np.round(uv2[:, 1]).astype(int)
    in2 = (zc2 > 0.05) & (u2i >= 0) & (u2i < fw2) & (v2i >= 0) & (v2i < fh2)
    idx2 = np.where(in2)[0]
    if len(idx2) == 0:
        return {"ok": False, "reason": "not_visible_in_cam2"}
    hit2 = fg2_full[v2i[idx2], u2i[idx2]] > 0
    occ_pts = pts_sub[idx2[hit2]]

    # Exclude robot base cylinder (r < 0.065 m) if adjacent.
    if len(occ_pts):
        occ_pts = occ_pts[np.hypot(occ_pts[:, 0], occ_pts[:, 1]) >= 0.065]
    if len(occ_pts) < 6:
        return {"ok": False, "reason": "no_dual_silhouette_overlap"}

    # Reject stray outlier voxels via IQR / percentile trimming.
    z_rel = occ_pts[:, 2] - float(plane_z)
    top_h_m = float(np.percentile(z_rel, 98))
    bot_h_m = float(np.percentile(z_rel, 2))
    obj_height_mm = max(0.0, top_h_m * 1000.0)

    cx3 = float(np.median(occ_pts[:, 0]))
    cy3 = float(np.median(occ_pts[:, 1]))
    cz3 = float(np.mean(occ_pts[:, 2]))

    # True parallax-free horizontal footprint from the carved 3D voxels!
    xy_vox = occ_pts[:, :2]
    xy_mm = (xy_vox * 1000.0).astype(np.float32).reshape(-1, 1, 2)
    rect_xy = cv2.minAreaRect(xy_mm)
    box_mm = cv2.boxPoints(rect_xy).astype(np.float64)
    e0 = box_mm[1] - box_mm[0]
    e1 = box_mm[2] - box_mm[1]
    len0 = float(np.linalg.norm(e0))
    len1 = float(np.linalg.norm(e1))
    if len0 >= len1 and len0 > 1e-6:
        major_mm, minor_mm = len0, len1
        v_major = e0 / len0
    elif len1 > 1e-6:
        major_mm, minor_mm = len1, len0
        v_major = e1 / len1
    else:
        major_mm = minor_mm = float(voxel_m * 1000.0)
        v_major = np.array([1.0, 0.0], dtype=float)

    elongation = major_mm / max(minor_mm, 1.0)
    elongated = bool(elongation >= 1.15 and major_mm >= 12.0)
    radial_yaw_deg = float(np.degrees(np.arctan2(cy3, cx3)))
    axis_yaw_deg = float(np.degrees(np.arctan2(v_major[1], v_major[0])))
    grasp_yaw_deg = _wrap_yaw_near(axis_yaw_deg, radial_yaw_deg, 180.0) if elongated else radial_yaw_deg

    # Lower-third grasp height based on real measured 3D object height.
    grasp_h_m = round(float(np.clip(top_h_m * 0.35, 0.015, 0.14)), 4)
    grasp_tip = [round(cx3, 4), round(cy3, 4), round(float(plane_z) + grasp_h_m, 4)]

    max_jaw_mm = (
        (b601_ik.GRIPPER["motor7_open"] - b601_ik.GRIPPER["motor7_closed"])
        / b601_ik.GRIPPER["rad_per_mm"]
    )
    suggested_close = round(max(0.0, min(max_jaw_mm, minor_mm - 8.0)), 1)
    centroid_3d = [round(cx3, 4), round(cy3, 4), round(cz3, 4)]
    cam1_grasp_uv = _project_point(grasp_tip, K1, dist1, T1)
    cam2_grasp_uv = _project_point(grasp_tip, K2, dist2, T2)
    cam1_center_uv = _project_point(centroid_3d, K1, dist1, T1)
    cam2_center_uv = _project_point(centroid_3d, K2, dist2, T2)

    return {
        "ok": True,
        "method": "dual_visual_hull",
        "seg_methods": [meth1, meth2],
        "voxels": int(len(occ_pts)),
        "object_height_mm": round(obj_height_mm, 1),
        "bottom_height_mm": round(max(0.0, bot_h_m * 1000.0), 1),
        "top_z_m": round(float(plane_z) + top_h_m, 4),
        "base_center_m": [round(cx3, 4), round(cy3, 4), round(float(plane_z), 4)],
        "centroid_3d_m": centroid_3d,
        "suggested_grasp_height_m": grasp_h_m,
        "grasp_tip_3d_m": grasp_tip,
        "major_length_mm": round(major_mm, 1),
        "minor_width_mm": round(minor_mm, 1),
        "elongated": elongated,
        "grasp_yaw_deg": round(grasp_yaw_deg, 1),
        "suggested_close_width_mm": suggested_close,
        "exceeds_jaw_max": bool(minor_mm > max_jaw_mm),
        "cam1_grasp_uv": [round(float(cam1_grasp_uv[0]), 1), round(float(cam1_grasp_uv[1]), 1)] if cam1_grasp_uv is not None else None,
        "cam2_grasp_uv": [round(float(cam2_grasp_uv[0]), 1), round(float(cam2_grasp_uv[1]), 1)] if cam2_grasp_uv is not None else None,
        "cam1_center_uv": [round(float(cam1_center_uv[0]), 1), round(float(cam1_center_uv[1]), 1)] if cam1_center_uv is not None else None,
        "cam2_center_uv": [round(float(cam2_center_uv[0]), 1), round(float(cam2_center_uv[1]), 1)] if cam2_center_uv is not None else None,
    }


def _carve_object_surface_voxels(
    frame1,
    fg1,
    K1,
    dist1,
    T1,
    frame2,
    fg2,
    K2,
    dist2,
    T2,
    *,
    bbox_xy,
    top_z,
    plane_z=0.0,
    z_max_m=0.24,
    voxel_m=0.0025,
    max_axis_cells=72,
):
    """Carve a high-resolution (2-3 mm) true 3D visual hull inside one object's
    coarse bounding box and return exposed surface voxels with view-weighted RGB.

    Each surface voxel is packed as 7 uint8 bytes: [ix, iy, iz, face_mask, r, g, b],
    where face_mask bits 0..5 correspond to exposed (+X, -X, +Y, -Y, +Z, -Z) faces.
    """
    import base64 as _b64
    import math
    import cv2

    bx0, bx1, by0, by1 = bbox_xy
    pad_xy = 0.016
    x0 = max(-0.10, float(bx0) - pad_xy)
    x1 = min(0.70, float(bx1) + pad_xy)
    y0 = max(-0.50, float(by0) - pad_xy)
    y1 = min(0.50, float(by1) + pad_xy)
    z0 = float(plane_z) + 0.002
    z1 = min(float(plane_z) + float(z_max_m), max(z0 + 0.012, float(top_z) + 0.022))

    span_max = max(x1 - x0, y1 - y0, z1 - z0, 0.01)
    step = max(float(voxel_m), span_max / float(max(16, int(max_axis_cells))))
    fnx = max(4, min(int(max_axis_cells) + 2, int(math.ceil((x1 - x0) / step)) + 1))
    fny = max(4, min(int(max_axis_cells) + 2, int(math.ceil((y1 - y0) / step)) + 1))
    fnz = max(4, min(int(max_axis_cells) + 2, int(math.ceil((z1 - z0) / step)) + 1))

    xs = x0 + np.arange(fnx, dtype=np.float64) * step
    ys = y0 + np.arange(fny, dtype=np.float64) * step
    zs = z0 + np.arange(fnz, dtype=np.float64) * step

    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    base_clear = np.hypot(pts[:, 0], pts[:, 1]) >= 0.088

    fh1, fw1 = frame1.shape[:2]
    fh2, fw2 = frame2.shape[:2]
    uv1, zc1 = _project_points_batch(pts, K1, dist1, T1)
    u1i = np.round(uv1[:, 0]).astype(int)
    v1i = np.round(uv1[:, 1]).astype(int)
    ok1 = base_clear & (zc1 > 0.05) & (u1i >= 0) & (u1i < fw1) & (v1i >= 0) & (v1i < fh1)
    idx1 = np.where(ok1)[0]
    if len(idx1) == 0:
        return None
    idx1 = idx1[fg1[v1i[idx1], u1i[idx1]] > 0]
    if len(idx1) == 0:
        return None

    uv2, zc2 = _project_points_batch(pts[idx1], K2, dist2, T2)
    u2i = np.round(uv2[:, 0]).astype(int)
    v2i = np.round(uv2[:, 1]).astype(int)
    ok2 = (zc2 > 0.05) & (u2i >= 0) & (u2i < fw2) & (v2i >= 0) & (v2i < fh2)
    sub2 = np.where(ok2)[0]
    if len(sub2) == 0:
        return None
    hit2 = fg2[v2i[sub2], u2i[sub2]] > 0
    occ_flat = idx1[sub2[hit2]]
    if len(occ_flat) < 12:
        return None

    occ = np.zeros(fnx * fny * fnz, dtype=bool)
    occ[occ_flat] = True
    occ = occ.reshape((fnx, fny, fnz))

    # Keep columns supported near the table (with 3-voxel XY overhang margin so
    # curved tops/ears/handles stay intact while detached sky noise is removed).
    grounded_xy = np.any(occ[:, :, :min(4, fnz)], axis=2).astype(np.uint8)
    if not np.any(grounded_xy):
        return None
    support_xy = cv2.dilate(grounded_xy, np.ones((7, 7), np.uint8), iterations=1) > 0
    occ &= support_xy[:, :, None]

    # Drop isolated 1-voxel noise spikes via 6-neighbor count.
    occ_p = np.pad(occ, 1, mode="constant", constant_values=False)
    n_xp = occ_p[2:, 1:-1, 1:-1]
    n_xm = occ_p[:-2, 1:-1, 1:-1]
    n_yp = occ_p[1:-1, 2:, 1:-1]
    n_ym = occ_p[1:-1, :-2, 1:-1]
    n_zp = occ_p[1:-1, 1:-1, 2:]
    n_zm = occ_p[1:-1, 1:-1, :-2]
    nbrs = (n_xp.astype(np.uint8) + n_xm.astype(np.uint8) + n_yp.astype(np.uint8)
            + n_ym.astype(np.uint8) + n_zp.astype(np.uint8) + n_zm.astype(np.uint8))
    occ &= (nbrs >= 2)
    if int(np.count_nonzero(occ)) < 12:
        return None

    # Recompute exposed 6-neighbor face bitmask on cleaned 3D shell.
    occ_p = np.pad(occ, 1, mode="constant", constant_values=False)
    e_xp = occ & (~occ_p[2:, 1:-1, 1:-1])
    e_xm = occ & (~occ_p[:-2, 1:-1, 1:-1])
    e_yp = occ & (~occ_p[1:-1, 2:, 1:-1])
    e_ym = occ & (~occ_p[1:-1, :-2, 1:-1])
    e_zp = occ & (~occ_p[1:-1, 1:-1, 2:])
    e_zm = occ & (~occ_p[1:-1, 1:-1, :-2])
    e_zm[:, :, 0] = False  # don't emit underside faces flush against the table

    face_mask = (
        (e_xp.astype(np.uint8) * 1)
        | (e_xm.astype(np.uint8) * 2)
        | (e_yp.astype(np.uint8) * 4)
        | (e_ym.astype(np.uint8) * 8)
        | (e_zp.astype(np.uint8) * 16)
        | (e_zm.astype(np.uint8) * 32)
    )
    six, siy, siz = np.nonzero(face_mask > 0)
    if len(six) == 0:
        return None

    # Compute exact fine metrics for the object summary.
    oix, oiy, oiz = np.nonzero(occ)
    fine_cx = float(np.mean(xs[oix]))
    fine_cy = float(np.mean(ys[oiy]))
    fine_top_z = float(np.percentile(zs[oiz], 99)) + 0.5 * step
    fine_h_mm = max(0.0, (fine_top_z - float(plane_z)) * 1000.0)
    fine_span_x = float((int(np.max(oix)) - int(np.min(oix)) + 1) * step * 1000.0)
    fine_span_y = float((int(np.max(oiy)) - int(np.min(oiy)) + 1) * step * 1000.0)

    # View-normal weighted color sampling: voxels facing Cam 1 take Cam 1's color,
    # voxels facing Cam 2 take Cam 2's color, top faces blend both smoothly.
    s_pos = np.column_stack([xs[six], ys[siy], zs[siz]])
    fm = face_mask[six, siy, siz]
    nx_v = ((fm & 1) > 0).astype(np.float64) - ((fm & 2) > 0).astype(np.float64)
    ny_v = ((fm & 4) > 0).astype(np.float64) - ((fm & 8) > 0).astype(np.float64)
    nz_v = ((fm & 16) > 0).astype(np.float64) - ((fm & 32) > 0).astype(np.float64)
    n_vec = np.column_stack([nx_v, ny_v, nz_v])
    n_len = np.linalg.norm(n_vec, axis=1, keepdims=True)
    n_vec = np.where(n_len > 1e-6, n_vec / np.maximum(n_len, 1e-6), np.array([[0.0, 0.0, 1.0]]))

    c1_pos = np.asarray(T1[:3, 3], dtype=np.float64)
    c2_pos = np.asarray(T2[:3, 3], dtype=np.float64)
    d1 = c1_pos[None, :] - s_pos
    d1 /= np.maximum(np.linalg.norm(d1, axis=1, keepdims=True), 1e-6)
    d2 = c2_pos[None, :] - s_pos
    d2 /= np.maximum(np.linalg.norm(d2, axis=1, keepdims=True), 1e-6)
    w1 = np.clip(np.sum(n_vec * d1, axis=1), 0.08, 1.0) ** 2
    w2 = np.clip(np.sum(n_vec * d2, axis=1), 0.08, 1.0) ** 2
    wsum = w1 + w2
    w1 = (w1 / wsum)[:, None]
    w2 = (w2 / wsum)[:, None]

    suv1, _ = _project_points_batch(s_pos, K1, dist1, T1)
    suv2, _ = _project_points_batch(s_pos, K2, dist2, T2)
    su1 = np.clip(np.round(suv1[:, 0]).astype(int), 0, fw1 - 1)
    sv1 = np.clip(np.round(suv1[:, 1]).astype(int), 0, fh1 - 1)
    su2 = np.clip(np.round(suv2[:, 0]).astype(int), 0, fw2 - 1)
    sv2 = np.clip(np.round(suv2[:, 1]).astype(int), 0, fh2 - 1)
    bgr = np.clip(
        frame1[sv1, su1].astype(np.float64) * w1 + frame2[sv2, su2].astype(np.float64) * w2,
        0, 255,
    ).astype(np.uint8)

    packed = np.empty((len(six), 7), dtype=np.uint8)
    packed[:, 0] = six.astype(np.uint8)
    packed[:, 1] = siy.astype(np.uint8)
    packed[:, 2] = siz.astype(np.uint8)
    packed[:, 3] = fm
    packed[:, 4] = bgr[:, 2]
    packed[:, 5] = bgr[:, 1]
    packed[:, 6] = bgr[:, 0]

    mean_rgb = [int(round(float(bgr[:, 2].mean()))),
                int(round(float(bgr[:, 1].mean()))),
                int(round(float(bgr[:, 0].mean())))]

    return {
        "mesh": {
            "origin": [round(x0, 5), round(y0, 5), round(z0, 5)],
            "step": round(step, 5),
            "dims": [int(fnx), int(fny), int(fnz)],
            "count": int(len(six)),
            "voxels_b64": _b64.b64encode(packed.tobytes()).decode("ascii"),
        },
        "summary": {
            "base_xy_m": [round(fine_cx, 4), round(fine_cy, 4)],
            "top_z_m": round(fine_top_z, 4),
            "height_mm": round(fine_h_mm, 1),
            "footprint_mm": [round(fine_span_x, 1), round(fine_span_y, 1)],
            "rgb": mean_rgb,
            "voxels": int(np.count_nonzero(occ)),
            "voxel_mm": round(step * 1000.0, 2),
        },
    }


def reconstruct_heightfield_dual(
    frame1,
    *,
    K1,
    dist1,
    T1,
    frame2,
    K2,
    dist2,
    T2,
    background1=None,
    background2=None,
    arm_mask1=None,
    arm_mask2=None,
    plane_z=0.0,
    bounds=None,
    nx=64,
    ny=80,
    nz=30,
    z_max_m=0.24,
    refine_voxel_m=0.0025,
):
    """Full-workbench 3D Visual Hull heightfield from Cam 1 + Cam 2.

    Carves a vectorized 3D voxel grid over the reachable bench by intersecting
    both cameras' foreground silhouettes (with kinematic arm masking + robot
    base exclusion), returning a compact 2D height map (mm), top-surface RGB,
    and per-object 3D bounding/height summaries.
    """
    import base64 as _b64
    import cv2

    if frame1 is None or frame2 is None or K1 is None or K2 is None or T1 is None or T2 is None:
        return {"ok": False, "error": "both cameras with active poses are required"}

    b = bounds or {"x_min": -0.02, "x_max": 0.64, "y_min": -0.45, "y_max": 0.45}
    x_min, x_max = float(b["x_min"]), float(b["x_max"])
    y_min, y_max = float(b["y_min"]), float(b["y_max"])

    fg1, meth1 = foreground_mask_bench(
        frame1, background=background1, arm_mask=arm_mask1,
        K=K1, dist=dist1, T_base_cam=T1, plane_z=plane_z, bounds=b,
    )
    fg2, meth2 = foreground_mask_bench(
        frame2, background=background2, arm_mask=arm_mask2,
        K=K2, dist=dist2, T_base_cam=T2, plane_z=plane_z, bounds=b,
    )

    fh1, fw1 = frame1.shape[:2]
    fh2, fw2 = frame2.shape[:2]
    xs = np.linspace(x_min, x_max, int(nx))
    ys = np.linspace(y_min, y_max, int(ny))
    zs = np.linspace(float(plane_z) + 0.008, float(plane_z) + float(z_max_m), int(nz))

    # Build (nx, ny) columns and carve bottom-up with table-grounding continuity:
    # real bench objects rest on the worktop (occupied within the lowest 3 slices)
    # and rise contiguously (stop once >=2 consecutive Z slices are empty), which
    # eliminates mid-air phantom intersections from background walls/furniture.
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    xy_flat = np.column_stack([gx.ravel(), gy.ravel()])
    n_xy = len(xy_flat)
    # Exclude robot base cylinder (r < 0.09 m)
    active = np.hypot(xy_flat[:, 0], xy_flat[:, 1]) >= 0.09
    seen_any = np.zeros(n_xy, dtype=bool)
    gap = np.zeros(n_xy, dtype=np.uint8)

    occ_count = np.zeros(n_xy, dtype=np.uint16)
    max_z_mm = np.zeros(n_xy, dtype=np.uint16)
    top_rgb = np.zeros((n_xy, 3), dtype=np.uint8)

    for zi, z_val in enumerate(zs):
        act_idx = np.where(active)[0]
        if len(act_idx) == 0:
            break
        pts = np.column_stack([xy_flat[act_idx, 0], xy_flat[act_idx, 1], np.full(len(act_idx), float(z_val))])
        uv1, zc1 = _project_points_batch(pts, K1, dist1, T1)
        u1i = np.round(uv1[:, 0]).astype(int)
        v1i = np.round(uv1[:, 1]).astype(int)
        ok1 = (zc1 > 0.05) & (u1i >= 0) & (u1i < fw1) & (v1i >= 0) & (v1i < fh1)
        sub1 = np.where(ok1)[0]
        occ_idx = np.empty((0,), dtype=int)
        if len(sub1) > 0:
            sub1 = sub1[fg1[v1i[sub1], u1i[sub1]] > 0]
            if len(sub1) > 0:
                uv2, zc2 = _project_points_batch(pts[sub1], K2, dist2, T2)
                u2i = np.round(uv2[:, 0]).astype(int)
                v2i = np.round(uv2[:, 1]).astype(int)
                ok2 = (zc2 > 0.05) & (u2i >= 0) & (u2i < fw2) & (v2i >= 0) & (v2i < fh2)
                sub2 = np.where(ok2)[0]
                if len(sub2) > 0:
                    hit2 = fg2[v2i[sub2], u2i[sub2]] > 0
                    if np.any(hit2):
                        s2_hit = sub2[hit2]
                        s1_hit = sub1[s2_hit]
                        occ_idx = act_idx[s1_hit]
                        seen_any[occ_idx] = True
                        gap[occ_idx] = 0
                        occ_count[occ_idx] += 1
                        h_mm = int(round((float(z_val) - float(plane_z)) * 1000.0))
                        max_z_mm[occ_idx] = min(255, max(0, h_mm))
                        c1_bgr = frame1[v1i[s1_hit], u1i[s1_hit]].astype(np.int32)
                        c2_bgr = frame2[v2i[s2_hit], u2i[s2_hit]].astype(np.int32)
                        avg_bgr = ((c1_bgr + c2_bgr) // 2).astype(np.uint8)
                        top_rgb[occ_idx, 0] = avg_bgr[:, 2]
                        top_rgb[occ_idx, 1] = avg_bgr[:, 1]
                        top_rgb[occ_idx, 2] = avg_bgr[:, 0]

        hit_flag = np.zeros(n_xy, dtype=bool)
        if len(occ_idx) > 0:
            hit_flag[occ_idx] = True
        missed = active & (~hit_flag)
        if zi >= 2:
            # Columns with zero hits in the lowest 3 slices have no table support.
            active[missed & (~seen_any)] = False
        missed_started = missed & seen_any
        gap[missed_started] += 1
        active[missed_started & (gap >= 2)] = False

    # Require >= 2 occupied Z layers so stray 1-slice noise doesn't float.
    max_z_mm[occ_count < 2] = 0
    height_grid = max_z_mm.reshape(int(nx), int(ny)).astype(np.uint8)
    rgb_grid = top_rgb.reshape(int(nx), int(ny), 3)

    # Extract distinct 3D objects via 2D connected components on height_grid > 0.
    bin_obj = (height_grid > 0).astype(np.uint8) * 255
    bin_obj = cv2.morphologyEx(bin_obj, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    height_grid[bin_obj == 0] = 0
    n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(bin_obj, connectivity=8)

    dx_m = (x_max - x_min) / max(1, int(nx) - 1)
    dy_m = (y_max - y_min) / max(1, int(ny) - 1)
    raw_objs = []
    for lbl in range(1, n_lbl):
        area_cells = int(stats[lbl, cv2.CC_STAT_AREA])
        if area_cells < 5:
            continue
        ixs, iys = np.nonzero(lbls == lbl)
        hs = height_grid[ixs, iys].astype(float)
        top_mm = float(np.percentile(hs, 95))
        if top_mm < 10.0:
            continue
        cx = float(np.mean(xs[ixs]))
        cy = float(np.mean(ys[iys]))
        bx0, bx1 = float(np.min(xs[ixs])), float(np.max(xs[ixs]))
        by0, by1 = float(np.min(ys[iys])), float(np.max(ys[iys]))
        span_x_mm = float((int(np.max(ixs)) - int(np.min(ixs)) + 1) * dx_m * 1000.0)
        span_y_mm = float((int(np.max(iys)) - int(np.min(iys)) + 1) * dy_m * 1000.0)
        col = rgb_grid[ixs, iys].mean(axis=0)
        grasp_h_m = round(float(np.clip((top_mm * 0.001) * 0.35, 0.015, 0.14)), 4)
        raw_objs.append((
            area_cells,
            (bx0, bx1, by0, by1, float(plane_z) + top_mm * 0.001),
            {
                "id": 0,
                "base_xy_m": [round(cx, 4), round(cy, 4)],
                "top_z_m": round(float(plane_z) + top_mm * 0.001, 4),
                "height_mm": round(top_mm, 1),
                "footprint_mm": [round(span_x_mm, 1), round(span_y_mm, 1)],
                "grasp_height_m": grasp_h_m,
                "grasp_tip_m": [round(cx, 4), round(cy, 4), round(float(plane_z) + grasp_h_m, 4)],
                "rgb": [int(round(col[0])), int(round(col[1])), int(round(col[2]))],
                "cells": area_cells,
            },
        ))
    raw_objs.sort(key=lambda item: item[0], reverse=True)

    objects = []
    meshes = []
    do_refine = refine_voxel_m is not None and float(refine_voxel_m) > 0.0
    for idx, (_area, bbox5, obj) in enumerate(raw_objs[:12], start=1):
        obj["id"] = idx
        if do_refine and idx <= 8:
            refined = _carve_object_surface_voxels(
                frame1, fg1, K1, dist1, T1,
                frame2, fg2, K2, dist2, T2,
                bbox_xy=bbox5[:4],
                top_z=bbox5[4],
                plane_z=plane_z,
                z_max_m=z_max_m,
                voxel_m=float(refine_voxel_m),
            )
            if refined is not None:
                s = refined["summary"]
                obj.update(s)
                gh = round(float(np.clip((s["height_mm"] * 0.001) * 0.35, 0.015, 0.14)), 4)
                obj["grasp_height_m"] = gh
                obj["grasp_tip_m"] = [s["base_xy_m"][0], s["base_xy_m"][1], round(float(plane_z) + gh, 4)]
                m_doc = refined["mesh"]
                m_doc["id"] = idx
                meshes.append(m_doc)
        objects.append(obj)

    return {
        "ok": True,
        "method": "dual_visual_hull",
        "seg_methods": [meth1, meth2],
        "bounds": {"x_min": x_min, "x_max": x_max, "y_min": y_min, "y_max": y_max},
        "plane_z": float(plane_z),
        "nx": int(nx),
        "ny": int(ny),
        "z_max_mm": int(round(float(z_max_m) * 1000.0)),
        "height_mm_b64": _b64.b64encode(height_grid.tobytes()).decode("ascii"),
        "rgb_b64": _b64.b64encode(rgb_grid.tobytes()).decode("ascii"),
        "objects": objects,
        "meshes": meshes,
    }


def summarize_effect(grasp_verification):
    """Map a `verify_grasp` verdict into a compact closed-loop `effect` summary.

    Separates physical visual verification from motion attainment:
      - `supported`: visual evidence confirms the intended object change
      - `contradicted`: visual evidence contradicts the intended change
      - `unknown`: occluded, missing frames, or no visual check available
    """
    if not isinstance(grasp_verification, dict):
        return {
            "status": "unknown",
            "pick_departed": None,
            "place_arrived": None,
            "confidence": "low",
            "reason": "no_visual_check",
        }
    grasped = grasp_verification.get("grasped")
    place_arrived = grasp_verification.get("place_arrived")
    confidence = str(grasp_verification.get("confidence") or "low")
    raw_reason = grasp_verification.get("reason")
    if grasped is True:
        if place_arrived is True:
            return {
                "status": "supported",
                "pick_departed": True,
                "place_arrived": True,
                "confidence": confidence,
                "reason": "verified_pick_and_place",
            }
        return {
            "status": "supported" if confidence == "high" else "unknown",
            "pick_departed": True,
            "place_arrived": place_arrived,
            "confidence": confidence,
            "reason": "verified_pick_departure",
        }
    if grasped is False:
        return {
            "status": "contradicted",
            "pick_departed": bool(grasp_verification.get("pick_departed", False)),
            "place_arrived": place_arrived,
            "confidence": confidence,
            "reason": str(raw_reason or "object_still_at_pick"),
        }
    return {
        "status": "unknown",
        "pick_departed": None,
        "place_arrived": place_arrived,
        "confidence": confidence,
        "reason": str(raw_reason or "visual_evidence_occluded"),
    }
