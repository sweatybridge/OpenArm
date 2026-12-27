#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""12-DOF Huber-IRLS eye-to-hand tag solver with conditioning & held-out checks.

Adapted from Yakamoz-27/rebot-b601-pingpong (`tools/dm_eye_fit.py` and
`tools/dm_aruco_joint.py`). Pure NumPy + optional OpenCV (`SOLVEPNP_IPPE_SQUARE`),
no motor bus I/O, and strictly separates `fit` poses from held-out `val` poses.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

import extrinsics as ex


def tag_square_corners(side_m: float) -> np.ndarray:
    """Four coplanar square marker corners in tag frame (metres, clockwise)."""
    s = float(side_m)
    if not math.isfinite(s) or s <= 0.0:
        raise ex.ExtrinsicsError(f"tag side_m must be finite and > 0, got {side_m}")
    half = 0.5 * s
    return np.array(
        [[-half, half, 0.0], [half, half, 0.0], [half, -half, 0.0], [-half, -half, 0.0]],
        dtype=float,
    )


def nearest_rotation(M: np.ndarray) -> np.ndarray:
    """Project a 3x3 matrix onto SO(3) via SVD."""
    u, _, vt = np.linalg.svd(np.asarray(M, dtype=float))
    sign = 1.0 if float(np.linalg.det(u @ vt)) >= 0.0 else -1.0
    return u @ np.diag([1.0, 1.0, sign]) @ vt


def project_corners(T_cam_tag_batch: np.ndarray, obj_pts: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Project (N, 4, 3) tag corners through batch transforms `T_cam_tag` -> (N, 4, 2) pixels."""
    T = np.asarray(T_cam_tag_batch, dtype=float)
    xyz = obj_pts[None, :, :] @ T[:, :3, :3].transpose(0, 2, 1) + T[:, None, :3, 3]
    if not np.isfinite(xyz).all() or float(np.min(xyz[:, :, 2])) <= 1e-6:
        raise ex.ExtrinsicsError("projected tag corner lies behind the camera; check pose span and corner order")
    x = xyz[:, :, 0] / xyz[:, :, 2]
    y = xyz[:, :, 1] / xyz[:, :, 2]
    k1, k2, p1, p2, k3 = ex._coefficients(dist)
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    u = float(K[0, 0]) * xd + float(K[0, 2])
    v = float(K[1, 1]) * yd + float(K[1, 2])
    return np.stack([u, v], axis=-1)


def solve_marker_pose(obj_pts: np.ndarray, uv: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Solve `T_cam<-tag` via IPPE square + LM refinement with front-facing normal gate."""
    import cv2

    obj_arr = np.asarray(obj_pts, dtype=float)
    uv_arr = np.asarray(uv, dtype=float)
    K_arr = np.asarray(K, dtype=float)
    dist_arr = np.asarray(dist, dtype=float)
    if not (np.isfinite(obj_arr).all() and np.isfinite(uv_arr).all() and np.isfinite(K_arr).all() and np.isfinite(dist_arr).all()):
        raise ex.ExtrinsicsError("non-finite input to solve_marker_pose")
    _, rvecs, tvecs, _ = cv2.solvePnPGeneric(
        obj_arr,
        uv_arr,
        K_arr,
        dist_arr,
        flags=cv2.SOLVEPNP_IPPE_SQUARE,
    )
    options = []
    for r, t in zip(rvecs, tvecs):
        try:
            r, t = cv2.solvePnPRefineLM(obj_arr, uv_arr, K_arr, dist_arr, r, t)
        except cv2.error:
            continue
        R = ex.rodrigues(r.reshape(3))
        T = ex.transform(R, t.reshape(3))
        if np.isfinite(T).all() and float(T[2, 3]) > 0.0 and float(T[:3, 2] @ T[:3, 3]) < 0.0:
            try:
                err = float(np.linalg.norm(project_corners(T[None], obj_arr, K_arr, dist_arr)[0] - uv_arr))
            except ex.ExtrinsicsError:
                continue
            if math.isfinite(err):
                options.append((err, T))
    if not options:
        raise ex.ExtrinsicsError("no valid front-facing marker pose found; verify marker visibility and corner order")
    return min(options, key=lambda item: item[0])[1]


def _unpack_12(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    T_cam_base = ex.transform(ex.rodrigues(x[:3]), x[3:6])
    T_end_tag = ex.transform(ex.rodrigues(x[6:9]), x[9:12])
    return T_cam_base, T_end_tag


def _pack_12(T_cam_base: np.ndarray, T_end_tag: np.ndarray) -> np.ndarray:
    return np.r_[ex.log_so3(T_cam_base[:3, :3]), T_cam_base[:3, 3], ex.log_so3(T_end_tag[:3, :3]), T_end_tag[:3, 3]]


def _initial_eye_to_hand(G_base_end: np.ndarray, Z_cam_tag: np.ndarray) -> np.ndarray:
    """Initialize `(T_cam<-base, T_end<-tag)` using Park's AX=XB method (via OpenCV)."""
    import cv2

    H = np.linalg.inv(G_base_end)
    R, t = cv2.calibrateHandEye(
        H[:, :3, :3].copy(),
        H[:, :3, 3].copy(),
        Z_cam_tag[:, :3, :3].copy(),
        Z_cam_tag[:, :3, 3].copy(),
        method=cv2.CALIB_HAND_EYE_PARK,
    )
    if not np.isfinite(R).all() or not np.isfinite(t).all() or float(np.linalg.det(R)) < 0.99:
        raise ex.ExtrinsicsError("degenerate eye-to-hand initial solution; add more rotation and translation diversity")
    T_base_cam = ex.transform(R, t.reshape(3))
    mounts = H @ T_base_cam @ Z_cam_tag
    T_cam_base = ex.invert(T_base_cam)
    Q = nearest_rotation(mounts[:, :3, :3].mean(axis=0))
    return _pack_12(T_cam_base, ex.transform(Q, np.median(mounts[:, :3, 3], axis=0)))


@dataclass
class EyeToHandResult:
    T_base_cam: np.ndarray
    T_cam_base: np.ndarray
    T_end_tag: np.ndarray
    condition_number: float
    fit_rms_px: float
    fit_max_px: float
    val_rms_px: float | None
    val_max_px: float | None
    rot_spread_deg: list[float]
    pos_spread_mm: list[float]


def fit_eye_to_hand_tag(
    G_fit: np.ndarray,
    uv_fit: np.ndarray,
    side_m: float,
    K: np.ndarray,
    dist: np.ndarray,
    *,
    G_val: np.ndarray | None = None,
    uv_val: np.ndarray | None = None,
    x0: np.ndarray | None = None,
    max_cond: float = 1e4,
    max_iter: int = 60,
    min_rot_spread_deg: float = 3.0,
) -> EyeToHandResult:
    """Joint 12-DOF Huber-IRLS eye-to-hand refinement with conditioning and held-out checks.

    Only `G_fit` / `uv_fit` enter initialization and optimization. Held-out `G_val` / `uv_val`
    are evaluated strictly out-of-sample.
    """
    G_fit = np.asarray(G_fit, dtype=float)
    uv_fit = np.asarray(uv_fit, dtype=float)
    K = np.asarray(K, dtype=float)
    dist = np.asarray(dist, dtype=float)
    if G_fit.ndim != 3 or G_fit.shape[1:] != (4, 4) or len(G_fit) < 4:
        raise ex.ExtrinsicsError("need at least 4 fit poses of shape (N, 4, 4)")
    if uv_fit.shape != (len(G_fit), 4, 2):
        raise ex.ExtrinsicsError(f"uv_fit shape {uv_fit.shape} does not match expected {(len(G_fit), 4, 2)}")
    if not (np.isfinite(G_fit).all() and np.isfinite(uv_fit).all() and np.isfinite(K).all() and np.isfinite(dist).all()):
        raise ex.ExtrinsicsError("non-finite calibration inputs")
    if (G_val is None) != (uv_val is None):
        raise ex.ExtrinsicsError("G_val and uv_val must either both be provided or both be None")

    rot_spread, pos_spread = ex.pose_spread(G_fit)
    if len(rot_spread) >= 2 and float(rot_spread[1]) < float(min_rot_spread_deg):
        raise ex.ExtrinsicsError(
            f"insufficient multi-axis rotation diversity ({rot_spread.round(2).tolist()} deg); "
            "rotate across multiple wrist/shoulder axes"
        )

    obj_pts = tag_square_corners(side_m)
    if x0 is None:
        Z_fit = np.array([solve_marker_pose(obj_pts, uv, K, dist) for uv in uv_fit], dtype=float)
        x = _initial_eye_to_hand(G_fit, Z_fit)
    else:
        x = np.asarray(x0, dtype=float).reshape(-1).copy()
        if x.shape != (12,) or not np.isfinite(x).all():
            raise ex.ExtrinsicsError("x0 must be a finite length-12 parameter vector")

    def residual(vec: np.ndarray) -> np.ndarray:
        T_cb, T_et = _unpack_12(vec)
        T_ct = T_cb[None] @ G_fit @ T_et[None]
        return (project_corners(T_ct, obj_pts, K, dist) - uv_fit).ravel()

    def huber_cost(v: np.ndarray) -> float:
        a = np.abs(v)
        return float(np.where(a < 1.0, 0.5 * a * a, a - 0.5).sum())

    cond = float("inf")
    eye12 = 1e-6 * np.eye(12)
    for _ in range(max_iter):
        err = residual(x)
        J = np.column_stack([(residual(x + d) - residual(x - d)) / 2e-6 for d in eye12])
        w = 1.0 / np.sqrt(np.maximum(1.0, np.abs(err)))
        dx, _, rank, s = np.linalg.lstsq(w[:, None] * J, -w * err, rcond=None)
        cond = float(s[0] / s[-1]) if s.size == 12 and s[-1] > 0 else float("inf")
        if int(rank) != 12 or not math.isfinite(cond) or cond > float(max_cond):
            raise ex.ExtrinsicsError(
                f"ill-conditioned eye-to-hand Jacobian (rank={rank}, cond={cond:.1f} > {max_cond:.1f}); "
                "add poses at varied depths and orientations"
            )
        if float(np.max(np.abs(dx))) < 1e-9:
            break
        base_cost = huber_cost(err)
        accepted = False
        for step in 2.0 ** -np.arange(14):
            try:
                trial = residual(x + step * dx)
            except ex.ExtrinsicsError:
                continue
            if huber_cost(trial) < base_cost:
                x = x + step * dx
                accepted = True
                break
        if not accepted:
            break

    T_cb, T_et = _unpack_12(x)
    fit_err = np.linalg.norm(
        project_corners(T_cb[None] @ G_fit @ T_et[None], obj_pts, K, dist) - uv_fit,
        axis=-1,
    )
    val_rms = None
    val_max = None
    if G_val is not None and uv_val is not None and len(G_val) > 0:
        G_v = np.asarray(G_val, dtype=float)
        uv_v = np.asarray(uv_val, dtype=float)
        if G_v.ndim != 3 or G_v.shape[1:] != (4, 4) or uv_v.shape != (len(G_v), 4, 2):
            raise ex.ExtrinsicsError("held-out G_val/uv_val shapes do not match")
        if not (np.isfinite(G_v).all() and np.isfinite(uv_v).all()):
            raise ex.ExtrinsicsError("non-finite held-out validation inputs")
        v_err = np.linalg.norm(
            project_corners(T_cb[None] @ G_v @ T_et[None], obj_pts, K, dist) - uv_v,
            axis=-1,
        )
        val_rms = float(np.sqrt(np.mean(v_err ** 2)))
        val_max = float(np.max(v_err))
        if not (math.isfinite(val_rms) and math.isfinite(val_max)):
            raise ex.ExtrinsicsError("non-finite held-out reprojection error")
        if val_rms > 6.0 or val_max > 12.0:
            raise ex.ExtrinsicsError(
                f"held-out eye-to-hand reprojection too large (val_rms={val_rms:.2f} px, val_max={val_max:.2f} px)"
            )

    T_base_cam = ex.invert(T_cb)
    if not (np.all(np.isfinite(T_base_cam)) and np.all(np.isfinite(T_et))):
        raise ex.ExtrinsicsError("solved eye-to-hand transform contains non-finite values")
    cam_pos = T_base_cam[:3, 3]
    if float(cam_pos[2]) < 0.0:
        raise ex.ExtrinsicsError(
            f"solved camera position is below the base plane (z={float(cam_pos[2]):.3f} m)"
        )
    cam_dist = float(np.linalg.norm(cam_pos))
    if cam_dist > float(ex.MAX_CAMERA_M):
        raise ex.ExtrinsicsError(
            f"solved camera distance {cam_dist:.3f} m exceeds MAX_CAMERA_M ({ex.MAX_CAMERA_M} m)"
        )
    tip_dist = float(np.linalg.norm(T_et[:3, 3]))
    if tip_dist > float(ex.MAX_TIP_M):
        raise ex.ExtrinsicsError(
            f"solved end-to-tag offset {tip_dist:.3f} m exceeds MAX_TIP_M ({ex.MAX_TIP_M} m)"
        )

    fit_rms = float(np.sqrt(np.mean(fit_err ** 2)))
    fit_max = float(np.max(fit_err))
    if not (math.isfinite(fit_rms) and math.isfinite(fit_max)):
        raise ex.ExtrinsicsError("non-finite eye-to-hand fit reprojection error")

    return EyeToHandResult(
        T_base_cam=T_base_cam,
        T_cam_base=T_cb,
        T_end_tag=T_et,
        condition_number=round(cond, 3),
        fit_rms_px=round(fit_rms, 4),
        fit_max_px=round(fit_max, 4),
        val_rms_px=None if val_rms is None else round(val_rms, 4),
        val_max_px=None if val_max is None else round(val_max, 4),
        rot_spread_deg=[round(float(v), 2) for v in rot_spread],
        pos_spread_mm=[round(float(v), 2) for v in pos_spread],
    )
