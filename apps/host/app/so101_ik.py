#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pure-numpy kinematics, IK, trajectory planner, and inter-arm clearance for SO-101.

Chain transcribed directly from `examples/host/app/cad/SO101_Arm.urdf`
(sourced from `Hebbian-Robotics/so101`, rev `085102141021118480958f835227b46c9062af7f`,
MIT license).

Conventions:
- Lengths in metres, angles in radians, right-handed `base_link` frame.
- `q5` is length-5 in motor order: `[shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll]`.
- Motor 6 is the gripper (`closed = 0.0 rad`, `open = 1.5 rad`, URDF range `[-0.175, 1.745]`).
- `base_pose` places an arm's `base_link` in a shared world frame as `[x, y, z, roll, pitch, yaw]`.
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Iterable

import numpy as np

CAD_DIR = Path(__file__).resolve().parent / "cad"
SO101_URDF_PATH = CAD_DIR / "SO101_Arm.urdf"

JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)

# Stock SO-101 URDF joint transforms: (name, xyz, rpy, axis, (lower, upper))
JOINTS = (
    ("shoulder_pan",  (0.0388353, -8.97657e-09, 0.0624),  (3.14159, 4.18253e-17, -3.14159), (0.0, 0.0, 1.0), (-1.91986, 1.91986)),
    ("shoulder_lift", (-0.0303992, -0.0182778, -0.0542),  (-1.5708, -1.5708, 0.0),          (0.0, 0.0, 1.0), (-1.74533, 1.74533)),
    ("elbow_flex",    (-0.11257, -0.028, 1.73763e-16),    (-3.63608e-16, 8.74301e-16, 1.5708), (0.0, 0.0, 1.0), (-1.69, 1.69)),
    ("wrist_flex",    (-0.1349, 0.0052, 3.62355e-17),     (4.02456e-15, 8.67362e-16, -1.5708), (0.0, 0.0, 1.0), (-1.65806, 1.65806)),
    ("wrist_roll",    (5.55112e-17, -0.0611, 0.0181),     (1.5708, 0.0486795, 3.14159),     (0.0, 0.0, 1.0), (-2.74385, 2.84121)),
)

# Fixed joint `gripper_frame_joint` from `gripper_link` -> `gripper_frame_link`
TOOL_XYZ = (-0.0079, -0.000218121, -0.0981274)
TOOL_RPY = (0.0, 3.14159, 0.0)

LIMITS = np.asarray([j[4] for j in JOINTS], dtype=float)
GRIPPER = {
    "motor6_closed": 0.0,
    "motor6_open": 1.5,
    "lower": -0.174533,
    "upper": 1.74533,
}

# Approximate per-link capsule radii (m) for offline fallback inter-arm clearance
SO101_LINK_RADII = (0.045, 0.038, 0.032, 0.030, 0.028, 0.032)


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=float)


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float)


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def rpy_to_rot(rpy: Iterable[float]) -> np.ndarray:
    r, p, y = (float(v) for v in rpy)
    return _rot_z(y) @ _rot_y(p) @ _rot_x(r)


def make_transform(xyz: Iterable[float], rpy: Iterable[float]) -> np.ndarray:
    T = np.eye(4, dtype=float)
    T[:3, :3] = rpy_to_rot(rpy)
    T[:3, 3] = np.asarray(list(xyz), dtype=float)
    return T


def base_pose_matrix(base_pose: Iterable[float] | None) -> np.ndarray:
    """4x4 world-from-arm transform for `base_pose = [x, y, z, roll, pitch, yaw]`."""
    if not base_pose:
        return np.eye(4, dtype=float)
    vals = [float(v) for v in base_pose]
    if len(vals) != 6:
        raise ValueError(f"base_pose must have 6 floats [x,y,z,r,p,y], got {len(vals)}")
    return make_transform(vals[:3], vals[3:])


def transform_world_to_arm(point_world, base_pose) -> np.ndarray:
    T = base_pose_matrix(base_pose)
    R = T[:3, :3]
    t = T[:3, 3]
    return R.T @ (np.asarray(point_world, dtype=float) - t)


def transform_arm_to_world(point_arm, base_pose) -> np.ndarray:
    T = base_pose_matrix(base_pose)
    return T[:3, :3] @ np.asarray(point_arm, dtype=float) + T[:3, 3]


_FIXED_T = tuple(make_transform(j[1], j[2]) for j in JOINTS)
_TOOL_T = make_transform(TOOL_XYZ, TOOL_RPY)


def forward(q5, with_links: bool = False):
    """Forward kinematics for SO-101 (`gripper_frame_link` in `base_link` frame)."""
    q = np.asarray(q5, dtype=float)
    if q.shape != (5,):
        raise ValueError(f"SO-101 FK expects 5 joint angles, got shape {q.shape}")
    T = np.eye(4, dtype=float)
    origins = [np.zeros(3, dtype=float)]
    for i in range(5):
        T = T @ _FIXED_T[i]
        # Every SO-101 revolute joint rotates around local +Z.
        Rz = np.eye(4, dtype=float)
        Rz[:3, :3] = _rot_z(float(q[i]))
        T = T @ Rz
        origins.append(T[:3, 3].copy())
    T_tool = T @ _TOOL_T
    origins.append(T_tool[:3, 3].copy())
    if with_links:
        return T_tool, origins
    return T_tool


def _position_jacobian(q5: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    p0 = forward(q5)[:3, 3]
    J = np.zeros((3, 5), dtype=float)
    for j in range(5):
        qp = q5.copy()
        qp[j] += eps
        J[:, j] = (forward(qp)[:3, 3] - p0) / eps
    return J


def solve_ik(
    target_tip,
    q_seed=None,
    *,
    pos_tol: float = 0.003,
    max_iters: int = 120,
    damping: float = 0.03,
):
    """Damped-least-squares 5-DOF IK for SO-101 reaching `target_tip = [x, y, z]` (m).

    Returns `(q5, err_m, converged)`.
    """
    target = np.asarray(target_tip, dtype=float)
    if target.shape != (3,) or not np.all(np.isfinite(target)):
        raise ValueError("target_tip must be finite [x, y, z]")

    seeds = []
    if q_seed is not None:
        seeds.append(np.clip(np.asarray(q_seed, dtype=float)[:5], LIMITS[:, 0], LIMITS[:, 1]))
    # Aim shoulder_pan toward target xy as an analytical warm start.
    # Base shoulder_pan axis is inverted Z (rpy=[pi, 0, -pi]) so pan = -atan2(y, x).
    pan = float(np.clip(-math.atan2(target[1], max(target[0], 1e-4)), LIMITS[0, 0], LIMITS[0, 1]))
    seeds.extend([
        np.array([pan, -0.3, 0.6, 0.8, 0.0], dtype=float),
        np.array([pan, 0.3, -0.4, 0.6, 0.0], dtype=float),
        np.array([pan, -0.8, 1.0, 0.5, 0.0], dtype=float),
        np.zeros(5, dtype=float),
    ])

    best_q = seeds[0].copy()
    best_err = float("inf")

    for seed in seeds:
        q = np.clip(seed.copy(), LIMITS[:, 0], LIMITS[:, 1])
        for _ in range(max_iters):
            pos = forward(q)[:3, 3]
            err_vec = target - pos
            err = float(np.linalg.norm(err_vec))
            if err < best_err:
                best_err = err
                best_q = q.copy()
            if err <= pos_tol:
                return best_q, best_err, True
            J = _position_jacobian(q)
            JJt = J @ J.T + (damping ** 2) * np.eye(3)
            dq = J.T @ np.linalg.solve(JJt, err_vec)
            step_norm = float(np.linalg.norm(dq))
            if step_norm > 0.25:
                dq *= 0.25 / step_norm
            q = np.clip(q + dq, LIMITS[:, 0], LIMITS[:, 1])

    return best_q, best_err, best_err <= pos_tol


def _ease_cosine(u: float) -> float:
    return 0.5 * (1.0 - math.cos(math.pi * max(0.0, min(1.0, u))))


def _append_segment(waypoints: list[dict], q_from: np.ndarray, q_to: np.ndarray,
                    dur_s: float, hz: int) -> None:
    dur = max(0.04, float(dur_s))
    steps = max(2, int(round(dur * hz)))
    t_start = waypoints[-1]["t"] if waypoints else 0.0
    start_idx = 1 if waypoints else 0
    for k in range(start_idx, steps + 1):
        u = k / steps
        s = _ease_cosine(u)
        q = q_from + s * (q_to - q_from)
        waypoints.append({
            "t": round(t_start + u * dur, 6),
            "q": [round(float(v), 6) for v in q],
        })


def plan_so101_trajectory(
    start_q6,
    targets: list[dict],
    *,
    hz: int = 50,
    approach_m: float = 0.04,
    move_s: float = 1.5,
    hold_s: float = 0.4,
    gripper_mode: str = "none",
    no_return: bool = True,
    min_z: float = 0.01,
):
    """Plan a `rebot-joint-trajectory` JSON for SO-101 visiting `targets` (`[{tip: [x,y,z]}]`)."""
    q_cur = np.asarray(start_q6, dtype=float)
    if q_cur.shape == (5,):
        q_cur = np.append(q_cur, GRIPPER["motor6_open"])
    if q_cur.shape != (6,):
        raise ValueError(f"SO-101 start pose must have 5 or 6 angles, got {len(start_q6)}")

    waypoints: list[dict] = [{"t": 0.0, "q": [round(float(v), 6) for v in q_cur]}]
    hold_windows: list[dict] = []
    worst_ik_m = 0.0
    q_start = q_cur.copy()

    for idx, tgt in enumerate(targets, 1):
        tip = np.asarray(tgt["tip"], dtype=float)
        if tip[2] < min_z - 1e-4:
            raise ValueError(f"SO-101 target {idx} z={tip[2]:.3f} m is below min_z={min_z:.3f} m")

        # Approach slightly above the target if requested and reachable.
        if approach_m > 0.0:
            above = tip + np.array([0.0, 0.0, approach_m], dtype=float)
            q_above, err_a, ok_a = solve_ik(above, q_cur[:5])
            if ok_a:
                q_next = np.append(q_above, q_cur[5])
                seg_s = max(0.5, float(np.max(np.abs(q_next[:5] - q_cur[:5])) / 1.2), move_s * 0.6)
                _append_segment(waypoints, q_cur, q_next, seg_s, hz)
                q_cur = q_next
                worst_ik_m = max(worst_ik_m, err_a)

        q_goal, err_m, ok = solve_ik(tip, q_cur[:5])
        if not ok:
            raise ValueError(
                f"SO-101 IK failed for marker {idx} at {tip.tolist()} (residual {err_m * 1000:.1f} mm)"
            )
        worst_ik_m = max(worst_ik_m, err_m)
        q_next = np.append(q_goal, q_cur[5])
        seg_s = max(0.5, float(np.max(np.abs(q_next[:5] - q_cur[:5])) / 1.2), move_s * 0.5)
        _append_segment(waypoints, q_cur, q_next, seg_s, hz)
        q_cur = q_next

        # Optional gripper actuation.
        if gripper_mode == "alternate":
            want_grip = GRIPPER["motor6_closed"] if (idx % 2 == 1) else GRIPPER["motor6_open"]
            q_grip = q_cur.copy()
            q_grip[5] = want_grip
            _append_segment(waypoints, q_cur, q_grip, 0.6, hz)
            q_cur = q_grip
        elif gripper_mode == "close":
            q_grip = q_cur.copy()
            q_grip[5] = GRIPPER["motor6_closed"]
            _append_segment(waypoints, q_cur, q_grip, 0.6, hz)
            q_cur = q_grip
        elif gripper_mode == "open":
            q_grip = q_cur.copy()
            q_grip[5] = GRIPPER["motor6_open"]
            _append_segment(waypoints, q_cur, q_grip, 0.6, hz)
            q_cur = q_grip

        if hold_s > 0.0:
            t_in = waypoints[-1]["t"]
            _append_segment(waypoints, q_cur, q_cur, hold_s, hz)
            hold_windows.append({"marker": idx, "t_start": t_in, "t_end": waypoints[-1]["t"]})

    if not no_return:
        _append_segment(waypoints, q_cur, q_start, move_s, hz)

    limits_list = [[float(lo), float(hi)] for lo, hi in LIMITS] + [
        [float(GRIPPER["lower"]), float(GRIPPER["upper"])]
    ]
    start_tcp = forward(q_start[:5])[:3, 3].tolist()
    end_tcp = forward(q_cur[:5])[:3, 3].tolist()
    duration_s = waypoints[-1]["t"]
    traj = {
        "format": "rebot-joint-trajectory",
        "arm_kind": "so101",
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ids": [1, 2, 3, 4, 5, 6],
        "control_hz": int(hz),
        "limits": limits_list,
        "start_tcp": [round(v, 5) for v in start_tcp],
        "end_tcp": [round(v, 5) for v in end_tcp],
        "worst_ik_residual_m": round(worst_ik_m, 6),
        "duration_s": round(duration_s, 4),
        "hold_windows": hold_windows,
        "waypoints": waypoints,
    }
    return traj


def retime_trajectory(traj: dict, target_duration_s: float) -> dict:
    """Uniformly stretch a slower/faster trajectory's timestamps to `target_duration_s`
    (never speeds up a trajectory above its planned joint velocity)."""
    wps = traj.get("waypoints") or []
    if len(wps) < 2:
        return traj
    cur_dur = float(wps[-1]["t"])
    if cur_dur <= 1e-6 or target_duration_s <= cur_dur + 1e-6:
        return traj
    scale = target_duration_s / cur_dur
    out = dict(traj)
    new_wps = []
    for wp in wps:
        nw = dict(wp)
        nw["t"] = round(float(wp["t"]) * scale, 6)
        if "v" in nw and isinstance(nw["v"], list):
            nw["v"] = [round(float(x) / scale, 6) for x in nw["v"]]
        new_wps.append(nw)
    out["waypoints"] = new_wps
    out["duration_s"] = round(target_duration_s, 4)
    return out


def _seg_seg_dist(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> float:
    u = a1 - a0
    v = b1 - b0
    w = a0 - b0
    a = float(np.dot(u, u))
    b = float(np.dot(u, v))
    c = float(np.dot(v, v))
    d = float(np.dot(u, w))
    e = float(np.dot(v, w))
    D = a * c - b * b
    eps = 1e-10
    if D < eps:
        sc = 0.0
        tc = (e / c) if c > eps else 0.0
    else:
        sc = (b * e - c * d) / D
        tc = (a * e - b * d) / D
    sc = max(0.0, min(1.0, sc))
    # Re-project tc onto [0,1] given clamped sc
    tc = ((b * sc + e) / c) if c > eps else 0.0
    tc = max(0.0, min(1.0, tc))
    sc = ((b * tc - d) / a) if a > eps else 0.0
    sc = max(0.0, min(1.0, sc))
    diff = (a0 + sc * u) - (b0 + tc * v)
    return float(np.linalg.norm(diff))


def inter_arm_capsule_clearance(
    b601_q6,
    b601_base_pose,
    so101_q5,
    so101_base_pose,
) -> dict:
    """Pure-numpy fallback inter-arm clearance between B601 and SO-101 link capsules.

    Used when Postgres `rebot_kinematics` (`parry3d-f64`) is unavailable (file/offline mode).
    """
    import rebot_ik

    T_b = base_pose_matrix(b601_base_pose)
    T_s = base_pose_matrix(so101_base_pose)

    _, b_links = rebot_ik.forward(np.asarray(b601_q6[:6], dtype=float), with_links=True)
    _, s_links = forward(np.asarray(so101_q5[:5], dtype=float), with_links=True)

    b_origins = [np.zeros(3, dtype=float)] + [np.asarray(m[:3, 3], dtype=float) for m in b_links]
    b_pts = [T_b[:3, :3] @ p + T_b[:3, 3] for p in b_origins]
    s_pts = [T_s[:3, :3] @ np.asarray(p, dtype=float) + T_s[:3, 3] for p in s_links]

    b_radii = rebot_ik.LINK_RADII
    s_radii = SO101_LINK_RADII

    min_clr = float("inf")
    worst_pair = ("b601_link0", "so101_link0")
    for i in range(len(b_pts) - 1):
        rb = float(b_radii[min(i, len(b_radii) - 1)])
        for j in range(len(s_pts) - 1):
            rs = float(s_radii[min(j, len(s_radii) - 1)])
            dist = _seg_seg_dist(b_pts[i], b_pts[i + 1], s_pts[j], s_pts[j + 1])
            clr = dist - rb - rs
            if clr < min_clr:
                min_clr = clr
                worst_pair = (f"b601_seg{i}", f"so101_seg{j}")

    tip_dist = float(np.linalg.norm(b_pts[-1] - s_pts[-1]))
    return {
        "collision": min_clr <= 0.0,
        "min_clearance_m": round(min_clr, 6),
        "b601_link": worst_pair[0],
        "so101_link": worst_pair[1],
        "b601_tip_world": [round(float(v), 5) for v in b_pts[-1]],
        "so101_tip_world": [round(float(v), 5) for v in s_pts[-1]],
        "tip_distance_m": round(tip_dist, 6),
    }


def inter_arm_path_safe_fallback(
    b601_traj: dict,
    b601_base_pose,
    so101_traj: dict,
    so101_base_pose,
    *,
    min_clearance_m: float = 0.015,
    samples: int = 50,
) -> dict:
    """Time-synchronized fallback inter-arm clearance sweep (pure numpy)."""
    b_wps = b601_traj.get("waypoints") or []
    s_wps = so101_traj.get("waypoints") or []
    if not b_wps or not s_wps:
        raise ValueError("both trajectories must contain waypoints")

    def sample_at(wps, t):
        if t <= wps[0]["t"] or len(wps) == 1:
            return np.asarray(wps[0]["q"], dtype=float)
        if t >= wps[-1]["t"]:
            return np.asarray(wps[-1]["q"], dtype=float)
        for i in range(1, len(wps)):
            ta, tb = float(wps[i - 1]["t"]), float(wps[i]["t"])
            if t <= tb:
                alpha = max(0.0, min(1.0, (t - ta) / max(tb - ta, 1e-9)))
                qa = np.asarray(wps[i - 1]["q"], dtype=float)
                qb = np.asarray(wps[i]["q"], dtype=float)
                return qa + alpha * (qb - qa)
        return np.asarray(wps[-1]["q"], dtype=float)

    total_dur = max(float(b_wps[-1]["t"]), float(s_wps[-1]["t"]), 0.0)
    worst_clr = float("inf")
    worst_t = 0.0
    worst_b = ""
    worst_s = ""

    for i in range(samples):
        t = (i / max(samples - 1, 1)) * total_dur
        bq = sample_at(b_wps, t)
        sq = sample_at(s_wps, t)
        chk = inter_arm_capsule_clearance(bq[:6], b601_base_pose, sq[:5], so101_base_pose)
        if chk["min_clearance_m"] < worst_clr:
            worst_clr = chk["min_clearance_m"]
            worst_t = t
            worst_b = chk["b601_link"]
            worst_s = chk["so101_link"]

    return {
        "safe": worst_clr >= min_clearance_m,
        "min_clearance_m": round(worst_clr, 6),
        "required_clearance_m": float(min_clearance_m),
        "worst_t_s": round(worst_t, 4),
        "b601_link": worst_b,
        "so101_link": worst_s,
        "samples_checked": int(samples),
    }
