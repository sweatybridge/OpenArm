#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pure-numpy kinematics, IK, trajectory planner, and inter-arm clearance for SO-101.

Chain transcribed directly from `apps/host/lib/cad/SO101_Arm.urdf`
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
# Observed SO-101 FinRay jaw speed under default gripper_force=0.15 is ~0.55 rad/s,
# so a full 1.5 rad open/close stroke needs ~2.5 s to finish before advancing/holding.
GRIPPER_STROKE_S = 2.5
# Conservative mean arm joint speed (rad/s; cosine peak = pi/2 * 0.45 = 0.71 rad/s)
# so 5V STS3215 servos track smoothly without simultaneous stall current drooping the 5V rail.
MAX_ARM_MEAN_VEL_RAD_S = 0.45

# Bounded start-pose tolerance beyond stock URDF limits for unpowered mechanical
# park sag (e.g. shoulder_lift resting on its physical stop at -1.807 rad vs
# -1.745 rad URDF bound) or wider custom grippers (e.g. FinRay 0..1.99 rad).
# IK goals remain strictly inside stock LIMITS; larger start excursions fail closed.
START_PARK_SAG_MAX_RAD = 0.15
START_GRIPPER_MARGIN_RAD = 0.30

# Canonical folded resting pose for SO-101: strictly inside stock URDF LIMITS
# (just above the unpowered shoulder_lift mechanical rest stop at -1.81 rad),
# with horizontal wrist_roll (-pi/2) so jaw motion never presses into the table.
HOME_Q6 = (0.0, -1.74, 1.67, 1.35, -1.5708, 0.0)
# High-clearance retract-lift transit pose (j2..j5) used before folding home
# from an outstretched working pose (lifts TCP monotonically to z ~ +0.136 m
# without dipping toward the worktop or extending forward).
RETURN_LIFT_Q4 = (-0.80, 1.20, -0.20, -1.5708)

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


def _default_horizontal_wrist_roll(q_seed=None) -> float:
    """Pick ±pi/2 wrist_roll (vertical jaw hinge -> jaws open left-right) closest to q_seed."""
    if q_seed is not None and len(q_seed) >= 5 and math.isfinite(float(q_seed[4])):
        return -0.5 * math.pi if float(q_seed[4]) < 0.0 else 0.5 * math.pi
    return -0.5 * math.pi


def solve_ik(
    target_tip,
    q_seed=None,
    *,
    pos_tol: float = 0.003,
    max_iters: int = 120,
    damping: float = 0.03,
    approach_dir: str = "auto",
    wrist_roll_rad: float | None = None,
    orient_tol: float = 0.25,
    pitch_down_deg: float = 0.0,
):
    """Damped-least-squares 5-DOF IK for SO-101 reaching `target_tip = [x, y, z]` (m).

    - `approach_dir`:
      * `"auto"` (default): position-only 5-DOF IK.
      * `"horizontal"` / `"side"`: orient `tool +Z` horizontally outward from SO-101's base
        toward the target (`[ux, uy, 0]`) so the wrist stays low and clear below top-down B601,
        and default `wrist_roll_rad` to ±pi/2 so FinRay jaws open left-right around a vertical
        object instead of into the table.
      * `"top"` / `"vertical"`: orient `tool +Z` straight down (`[0, 0, -1]`).
    - `wrist_roll_rad`: optional fixed motor-5 roll angle (rad), held constant during arm IK.

    Returns `(q5, err_m, converged)`.
    """
    target = np.asarray(target_tip, dtype=float)
    if target.shape != (3,) or not np.all(np.isfinite(target)):
        raise ValueError("target_tip must be finite [x, y, z]")

    mode = str(approach_dir or "auto").strip().lower()
    if mode not in ("auto", "horizontal", "side", "top", "vertical"):
        raise ValueError(
            f"approach_dir must be auto, horizontal, side, top, or vertical (got {approach_dir!r})"
        )

    des_z = None
    if mode in ("horizontal", "side"):
        if (
            isinstance(pitch_down_deg, bool)
            or not math.isfinite(float(pitch_down_deg))
            or not (-45.0 <= float(pitch_down_deg) <= 60.0)
        ):
            raise ValueError(f"pitch_down_deg must be in [-45, 60] (got {pitch_down_deg!r})")
        pd = math.radians(float(pitch_down_deg))
        r_xy = math.hypot(float(target[0]), float(target[1]))
        if r_xy < 1e-4:
            des_z = np.array([math.cos(pd), 0.0, -math.sin(pd)], dtype=float)
        else:
            ux, uy = float(target[0]) / r_xy, float(target[1]) / r_xy
            des_z = np.array([ux * math.cos(pd), uy * math.cos(pd), -math.sin(pd)], dtype=float)
        if wrist_roll_rad is None:
            wrist_roll_rad = _default_horizontal_wrist_roll(q_seed)
    elif mode in ("top", "vertical"):
        des_z = np.array([0.0, 0.0, -1.0], dtype=float)

    locked_roll: float | None = None
    if wrist_roll_rad is not None:
        if not math.isfinite(float(wrist_roll_rad)):
            raise ValueError("wrist_roll_rad must be finite")
        locked_roll = float(np.clip(float(wrist_roll_rad), LIMITS[4, 0], LIMITS[4, 1]))

    # Aim shoulder_pan toward target xy as an analytical warm start.
    # Base shoulder_pan axis is inverted Z (rpy=[pi, 0, -pi]) so pan = -atan2(y, x).
    pan = float(np.clip(-math.atan2(target[1], max(target[0], 1e-4)), LIMITS[0, 0], LIMITS[0, 1]))
    wr0 = locked_roll if locked_roll is not None else 0.0

    seeds = []
    if q_seed is not None:
        s0 = np.clip(np.asarray(q_seed, dtype=float)[:5], LIMITS[:, 0], LIMITS[:, 1])
        if locked_roll is not None:
            s0[4] = locked_roll
        seeds.append(s0)
    if mode in ("horizontal", "side"):
        seeds.extend([
            np.array([pan, 0.85, 0.75, -1.60, wr0], dtype=float),
            np.array([pan, 0.65, 1.05, -1.65, wr0], dtype=float),
            np.array([pan, 0.90, 0.50, -1.40, wr0], dtype=float),
            np.array([pan, 0.45, 1.30, -1.65, wr0], dtype=float),
            np.array([pan, -0.3, 0.6, 0.8, wr0], dtype=float),
        ])
    else:
        seeds.extend([
            np.array([pan, -0.3, 0.6, 0.8, wr0], dtype=float),
            np.array([pan, 0.3, -0.4, 0.6, wr0], dtype=float),
            np.array([pan, -0.8, 1.0, 0.5, wr0], dtype=float),
            np.array([0.0, 0.0, 0.0, 0.0, wr0], dtype=float),
        ])

    n_dof = 4 if locked_roll is not None else 5
    orient_w = 0.08
    eps = 1e-5
    best_q = seeds[0].copy()
    best_err = float("inf")
    best_score = float("inf")
    best_ok = False

    for seed in seeds:
        q = np.clip(seed.copy(), LIMITS[:, 0], LIMITS[:, 1])
        if locked_roll is not None:
            q[4] = locked_roll
        for _ in range(max_iters):
            T = forward(q)
            ep = target - T[:3, 3]
            err = float(np.linalg.norm(ep))
            z_err = float(np.linalg.norm(des_z - T[:3, 2])) if des_z is not None else 0.0
            score = err + (0.04 * z_err if des_z is not None else 0.0)
            ok_now = (err <= pos_tol) and (des_z is None or z_err <= orient_tol)
            if (ok_now and not best_ok) or (ok_now == best_ok and score < best_score):
                best_ok = ok_now
                best_score = score
                best_err = err
                best_q = q.copy()
            if ok_now and (des_z is None or z_err <= 0.03):
                return best_q, best_err, True

            if des_z is None:
                J = np.zeros((3, n_dof), dtype=float)
                for j in range(n_dof):
                    qp = q.copy()
                    qp[j] += eps
                    J[:, j] = (forward(qp)[:3, 3] - T[:3, 3]) / eps
                err_vec = ep
            else:
                J = np.zeros((6, n_dof), dtype=float)
                for j in range(n_dof):
                    qp = q.copy()
                    qp[j] += eps
                    Tp = forward(qp)
                    J[:3, j] = (Tp[:3, 3] - T[:3, 3]) / eps
                    J[3:, j] = (Tp[:3, 2] - T[:3, 2]) * orient_w / eps
                err_vec = np.concatenate([ep, (des_z - T[:3, 2]) * orient_w])

            JtJ = J.T @ J + (damping ** 2) * np.eye(n_dof)
            dq_sub = np.linalg.solve(JtJ, J.T @ err_vec)
            step_norm = float(np.linalg.norm(dq_sub))
            if step_norm > 0.25:
                dq_sub *= 0.25 / step_norm
            q[:n_dof] = np.clip(q[:n_dof] + dq_sub, LIMITS[:n_dof, 0], LIMITS[:n_dof, 1])
            if locked_roll is not None:
                q[4] = locked_roll

    return best_q, best_err, best_ok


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


def _validate_start_q6(start_q6: Iterable[float]) -> tuple[np.ndarray, list[list[float]]]:
    """Validate SO-101 start pose (allowing bounded mechanical park sag) and return `(q6, limits)`."""
    q_cur = np.asarray(start_q6, dtype=float)
    if q_cur.shape == (5,):
        q_cur = np.append(q_cur, GRIPPER["motor6_open"])
    if q_cur.shape != (6,):
        raise ValueError(f"SO-101 start pose must have 5 or 6 angles, got {len(q_cur)}")
    if not np.all(np.isfinite(q_cur)):
        raise ValueError("SO-101 start pose contains non-finite joint angles")

    limits_list = [[float(lo), float(hi)] for lo, hi in LIMITS] + [
        [float(GRIPPER["lower"]), float(GRIPPER["upper"])]
    ]
    for j in range(6):
        lo, hi = limits_list[j]
        margin = START_GRIPPER_MARGIN_RAD if j == 5 else START_PARK_SAG_MAX_RAD
        val = float(q_cur[j])
        if val < lo - margin or val > hi + margin:
            raise ValueError(
                f"SO-101 start pose motor {j + 1} ({val:.4f} rad) outside "
                f"[{lo:.3f}, {hi:.3f}] by more than {margin:.2f} rad"
            )
        if val < lo:
            limits_list[j][0] = val
        elif val > hi:
            limits_list[j][1] = val
    return q_cur, limits_list


def _append_return_home(
    waypoints: list[dict],
    q_cur: np.ndarray,
    q_target: Iterable[float],
    move_s: float,
    gripper_s: float,
    hz: int,
) -> np.ndarray:
    """Append a collision-aware lift -> fold -> gripper-settle return-home sequence.

    - Clamps the arm & gripper target strictly inside stock URDF LIMITS so returning
      to a sagged unpowered start pose never drives servos into mechanical stops.
    - When outstretched (shoulder_lift > -1.0 rad and >0.35 rad from target), lifts
      monotonically to a high-clearance transit pose (`RETURN_LIFT_Q4`) first so the
      jaws never drag across tabletop objects.
    - Keeps gripper state unchanged while arm joints move, then settles motor 6 at
      `gripper_s` pacing once safely parked.
    """
    q_raw = np.asarray(list(q_target), dtype=float)
    if q_raw.shape == (5,):
        q_raw = np.append(q_raw, float(HOME_Q6[5]))
    if q_raw.shape != (6,) or not np.all(np.isfinite(q_raw)):
        raise ValueError("SO-101 return home target must be 5 or 6 finite joint angles")

    q_goal = q_raw.copy()
    q_goal[:5] = np.clip(q_goal[:5], LIMITS[:, 0], LIMITS[:, 1])
    q_goal[5] = float(np.clip(q_goal[5], GRIPPER["lower"], GRIPPER["upper"]))

    q_now = q_cur.copy()
    arm_delta = float(np.max(np.abs(q_goal[:5] - q_now[:5])))
    if arm_delta > 1e-3:
        if float(q_now[1]) > -1.0 and arm_delta > 0.35:
            q_lift = np.array(
                [float(np.clip(q_now[0], LIMITS[0, 0], LIMITS[0, 1])), *RETURN_LIFT_Q4, float(q_now[5])],
                dtype=float,
            )
            lift_delta = float(np.max(np.abs(q_lift[:5] - q_now[:5])))
            if lift_delta > 1e-3:
                lift_s = max(0.6, float(move_s) * 0.7, lift_delta / MAX_ARM_MEAN_VEL_RAD_S)
                _append_segment(waypoints, q_now, q_lift, lift_s, hz)
                q_now = q_lift

        q_arm = np.append(q_goal[:5], float(q_now[5]))
        fold_delta = float(np.max(np.abs(q_arm[:5] - q_now[:5])))
        if fold_delta > 1e-3:
            ret_s = max(float(move_s), fold_delta / MAX_ARM_MEAN_VEL_RAD_S)
            _append_segment(waypoints, q_now, q_arm, ret_s, hz)
            q_now = q_arm

    grip_delta = abs(float(q_goal[5]) - float(q_now[5]))
    if grip_delta > 1e-3:
        g_dur = max(0.5, float(gripper_s) * (grip_delta / 1.5))
        _append_segment(waypoints, q_now, q_goal, g_dur, hz)
        q_now = q_goal.copy()
    return q_now


_SO101_SELF_RADII = (0.032, 0.022, 0.020, 0.018, 0.016, 0.018)
_SO101_SELF_PAIRS = ((0, 3), (0, 4), (0, 5), (1, 5), (2, 5))
_SO101_BODY_RADIUS_M = 0.018
_SO101_DESCENT_TOL_M = 5e-4
# Physical folded HOME_Q6 rests at tip_z ≈ -0.0126 m; refuse any custom home pose
# that drives the gripper tip below this physical floor.
_SO101_HOME_MIN_TIP_Z_M = -0.016
_SO101_MAX_BODY_BELOW_DRAG_M = 0.025
_SO101_MAX_TIP_BELOW_DRAG_M = 0.040


def _validate_home_q6(q_target: Iterable[float], label: str = "home pose") -> np.ndarray:
    """Validate a caller-supplied SO-101 home pose against URDF bounds and physical tip floor."""
    q_home = np.asarray(list(q_target), dtype=float)
    if q_home.shape == (5,):
        q_home = np.append(q_home, float(HOME_Q6[5]))
    if q_home.shape != (6,) or not np.all(np.isfinite(q_home)):
        raise ValueError(f"SO-101 {label} must have 5 or 6 finite angles, got {q_target!r}")
    for j in range(5):
        lo, hi = float(LIMITS[j, 0]), float(LIMITS[j, 1])
        if q_home[j] < lo - 1e-6 or q_home[j] > hi + 1e-6:
            raise ValueError(
                f"SO-101 {label} motor {j + 1} ({q_home[j]:.4f} rad) outside URDF [{lo:.3f}, {hi:.3f}]"
            )
    if q_home[5] < GRIPPER["lower"] - 1e-6 or q_home[5] > GRIPPER["upper"] + 1e-6:
        raise ValueError(
            f"SO-101 {label} gripper ({q_home[5]:.4f} rad) outside [{GRIPPER['lower']:.3f}, {GRIPPER['upper']:.3f}]"
        )
    tip_z = float(forward(q_home[:5])[2, 3])
    if not math.isfinite(tip_z) or tip_z < _SO101_HOME_MIN_TIP_Z_M:
        raise ValueError(
            f"SO-101 {label} places gripper tip below physical worktop floor "
            f"({tip_z * 1000.0:.1f} mm < {_SO101_HOME_MIN_TIP_Z_M * 1000.0:.1f} mm)"
        )
    return q_home


def _validate_finite_range(val, name: str, lo: float, hi: float) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"SO-101 {name} ({val!r}) must be a finite number in [{lo}, {hi}]")
    fv = float(val)
    if not math.isfinite(fv) or not (lo <= fv <= hi):
        raise ValueError(f"SO-101 {name} ({val!r}) must be finite in [{lo}, {hi}]")
    return fv


def check_so101_waypoints_safe(
    waypoints: list[dict],
    *,
    tip_floor_z: float,
    require_exit_floor: bool = True,
    context: str = "trajectory",
) -> None:
    """Sweep emitted SO-101 waypoints for link-capsule worktop clearance and self-collision.

    Allows upward non-descending departure from a low start pose (e.g. folded `HOME_Q6`),
    while refusing any downward dip below the worktop/min_z floor, horizontal dragging
    with arm links below the worktop, or any self-collision.
    """
    if not waypoints:
        return
    prev_body_zs: list[float] | None = None
    prev_tip_z: float | None = None
    prev_body_xy: list[tuple[float, float]] | None = None
    prev_tip_xy: tuple[float, float] | None = None
    body_below_xy_drag = 0.0
    tip_below_xy_drag = 0.0
    for idx, wp in enumerate(waypoints):
        q5 = np.asarray(wp["q"][:5], dtype=float)
        if q5.shape != (5,) or not np.all(np.isfinite(q5)):
            raise ValueError(f"SO-101 {context} waypoint {idx} has non-finite joint angles")
        _, pts = forward(q5, with_links=True)
        for i, j in _SO101_SELF_PAIRS:
            d = _seg_seg_dist(pts[i], pts[i + 1], pts[j], pts[j + 1])
            clr = d - _SO101_SELF_RADII[i] - _SO101_SELF_RADII[j]
            if not math.isfinite(clr) or clr < 0.0:
                raise ValueError(
                    f"SO-101 {context} waypoint {idx} self-collision between links {i} and {j} "
                    f"(clearance {clr * 1000.0:.1f} mm)"
                )
        cur_body_zs = [float(pts[k][2]) - _SO101_BODY_RADIUS_M for k in range(2, 6)]
        body_z = min(cur_body_zs)
        tip_z = float(pts[6][2])
        cur_body_xy = [(float(pts[k][0]), float(pts[k][1])) for k in range(2, 6)]
        cur_tip_xy = (float(pts[6][0]), float(pts[6][1]))
        if not (
            all(math.isfinite(z) for z in cur_body_zs)
            and math.isfinite(tip_z)
            and math.isfinite(cur_tip_xy[0])
            and math.isfinite(cur_tip_xy[1])
        ):
            raise ValueError(f"SO-101 {context} waypoint {idx} produced non-finite link heights")
        if prev_body_zs is not None:
            for k, (cz, pz) in enumerate(zip(cur_body_zs, prev_body_zs)):
                if cz < 0.0 and cz < pz - _SO101_DESCENT_TOL_M:
                    raise ValueError(
                        f"SO-101 {context} waypoint {idx} dips arm link {k + 2} below worktop ({cz * 1000.0:.1f} mm)"
                    )
            if body_z < 0.0 and prev_body_xy is not None:
                step_xy = max(
                    math.hypot(cur_body_xy[k][0] - prev_body_xy[k][0], cur_body_xy[k][1] - prev_body_xy[k][1])
                    for k in range(len(cur_body_xy))
                )
                body_below_xy_drag += step_xy
                if body_below_xy_drag > _SO101_MAX_BODY_BELOW_DRAG_M:
                    raise ValueError(
                        f"SO-101 {context} waypoint {idx} drags arm body horizontally below worktop "
                        f"({body_below_xy_drag * 1000.0:.1f} mm > {_SO101_MAX_BODY_BELOW_DRAG_M * 1000.0:.1f} mm)"
                    )
        if prev_tip_z is not None and tip_z < tip_floor_z:
            if tip_z < prev_tip_z - _SO101_DESCENT_TOL_M:
                raise ValueError(
                    f"SO-101 {context} waypoint {idx} descends tip below worktop/min_z floor "
                    f"({tip_z * 1000.0:.1f} mm < {tip_floor_z * 1000.0:.1f} mm)"
                )
            if prev_tip_xy is not None:
                tip_below_xy_drag += math.hypot(
                    cur_tip_xy[0] - prev_tip_xy[0], cur_tip_xy[1] - prev_tip_xy[1]
                )
                if tip_below_xy_drag > _SO101_MAX_TIP_BELOW_DRAG_M:
                    raise ValueError(
                        f"SO-101 {context} waypoint {idx} drags tip horizontally below worktop/min_z floor "
                        f"({tip_below_xy_drag * 1000.0:.1f} mm > {_SO101_MAX_TIP_BELOW_DRAG_M * 1000.0:.1f} mm)"
                    )
        prev_body_zs = cur_body_zs
        prev_tip_z = tip_z
        prev_body_xy = cur_body_xy
        prev_tip_xy = cur_tip_xy
    if prev_body_zs is not None and min(prev_body_zs) < -_SO101_DESCENT_TOL_M:
        raise ValueError(
            f"SO-101 {context} ends with arm body below worktop ({min(prev_body_zs) * 1000.0:.1f} mm)"
        )
    if require_exit_floor and prev_tip_z is not None and prev_tip_z < tip_floor_z - _SO101_DESCENT_TOL_M:
        raise ValueError(
            f"SO-101 {context} ends with tip below worktop/min_z floor "
            f"({prev_tip_z * 1000.0:.1f} mm < {tip_floor_z * 1000.0:.1f} mm)"
        )


def plan_so101_home(
    start_q6: Iterable[float],
    *,
    home_q6: Iterable[float] = HOME_Q6,
    hz: int = 50,
    move_s: float = 1.5,
    gripper_s: float = GRIPPER_STROKE_S,
    start_delay_s: float = 0.0,
) -> dict:
    """Plan a safe lift-then-fold return-to-home trajectory for SO-101 from any start pose."""
    hz_val = int(round(_validate_finite_range(hz, "hz", 5.0, 200.0)))
    move_s = _validate_finite_range(move_s, "move_s", 0.2, 60.0)
    gripper_s = _validate_finite_range(gripper_s, "gripper_s", 0.2, 15.0)
    start_delay_s = _validate_finite_range(start_delay_s, "start_delay_s", 0.0, 120.0)
    q_cur, limits_list = _validate_start_q6(start_q6)
    q_home = _validate_home_q6(home_q6, label="home pose")

    q_start = q_cur.copy()
    waypoints: list[dict] = [{"t": 0.0, "q": [round(float(v), 6) for v in q_cur]}]
    q_cur = _append_return_home(waypoints, q_cur, q_home, move_s, gripper_s, hz_val)
    if len(waypoints) < 2:
        _append_segment(waypoints, q_cur, q_cur, 0.2, hz_val)

    start_tcp = forward(q_start[:5])[:3, 3].tolist()
    end_tcp = forward(q_cur[:5])[:3, 3].tolist()
    home_tip_floor = max(_SO101_HOME_MIN_TIP_Z_M, min(float(end_tcp[2]), 0.01) - 0.003)
    check_so101_waypoints_safe(waypoints, tip_floor_z=home_tip_floor, require_exit_floor=True, context="return-home")
    duration_s = waypoints[-1]["t"]
    traj = {
        "format": "rebot-joint-trajectory",
        "arm_kind": "so101",
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ids": [1, 2, 3, 4, 5, 6],
        "control_hz": hz_val,
        "limits": limits_list,
        "start_tcp": [round(v, 5) for v in start_tcp],
        "end_tcp": [round(v, 5) for v in end_tcp],
        "worst_ik_residual_m": 0.0,
        "duration_s": round(duration_s, 4),
        "hold_windows": [],
        "waypoints": waypoints,
    }
    if start_delay_s > 0.0:
        traj = prepend_dwell(traj, float(start_delay_s))
    return traj


def plan_so101_trajectory(
    start_q6,
    targets: list[dict],
    *,
    hz: int = 50,
    approach_m: float = 0.04,
    move_s: float = 1.5,
    hold_s: float = 0.4,
    gripper_mode: str = "none",
    no_return: bool = False,
    return_home_q: Iterable[float] | None = None,
    min_z: float = 0.01,
    approach_dir: str = "auto",
    wrist_roll_rad: float | None = None,
    start_delay_s: float = 0.0,
    gripper_s: float = GRIPPER_STROKE_S,
    pitch_down_deg: float = 0.0,
):
    """Plan a `rebot-joint-trajectory` JSON for SO-101 visiting `targets` (`[{tip: [x,y,z]}]`)."""
    if not targets:
        raise ValueError("SO-101 plan requires at least one target")
    hz_val = int(round(_validate_finite_range(hz, "hz", 5.0, 200.0)))
    approach_m = _validate_finite_range(approach_m, "approach_m", 0.0, 0.30)
    move_s = _validate_finite_range(move_s, "move_s", 0.2, 60.0)
    hold_s = _validate_finite_range(hold_s, "hold_s", 0.0, 60.0)
    min_z = _validate_finite_range(min_z, "min_z", 0.0, 0.50)
    gripper_s = _validate_finite_range(gripper_s, "gripper_s", 0.2, 15.0)
    start_delay_s = _validate_finite_range(start_delay_s, "start_delay_s", 0.0, 120.0)
    q_cur, limits_list = _validate_start_q6(start_q6)

    waypoints: list[dict] = [{"t": 0.0, "q": [round(float(v), 6) for v in q_cur]}]
    hold_windows: list[dict] = []
    worst_ik_m = 0.0
    q_start = q_cur.copy()

    def _grip_dur(target_g: float) -> float:
        delta = abs(float(target_g) - float(q_cur[5]))
        return max(0.5, float(gripper_s) * (delta / 1.5))

    # Match B601: if the sequence's first gripper action is a grasp or twist
    # (even after hover/transit staging waypoints), open the jaws at the start
    # pose before moving toward the workspace so closed jaws never bump the object.
    first_grip_action = ""
    for tgt in targets:
        act = str(tgt.get("action") or "").strip().lower()
        if act in ("grasp", "twist", "release"):
            first_grip_action = act
            break
    if first_grip_action in ("grasp", "twist") and abs(q_cur[5] - GRIPPER["motor6_open"]) > 1e-3:
        q_open = q_cur.copy()
        q_open[5] = GRIPPER["motor6_open"]
        _append_segment(waypoints, q_cur, q_open, _grip_dur(q_open[5]), hz_val)
        q_cur = q_open

    for idx, tgt in enumerate(targets, 1):
        tip = np.asarray(tgt["tip"], dtype=float)
        if tip.shape != (3,) or not np.all(np.isfinite(tip)):
            raise ValueError(f"SO-101 target {idx} tip must be finite [x, y, z]")
        if tip[2] < min_z - 1e-4:
            raise ValueError(f"SO-101 target {idx} z={tip[2]:.3f} m is below min_z={min_z:.3f} m")

        raw_action = tgt.get("action")
        action = str(raw_action).strip().lower() if raw_action not in (None, "") else ""
        tgt_dir = str(tgt.get("approach_dir") or approach_dir or "auto").strip().lower()
        tgt_roll = (
            float(tgt["wrist_roll_rad"])
            if tgt.get("wrist_roll_rad") is not None
            else wrist_roll_rad
        )
        tgt_approach_m = _validate_finite_range(
            tgt["approach_m"] if tgt.get("approach_m") is not None else approach_m,
            f"target {idx} approach_m", 0.0, 0.30,
        )
        tgt_hold_s = _validate_finite_range(
            tgt["hold_s"] if tgt.get("hold_s") is not None else hold_s,
            f"target {idx} hold_s", 0.0, 60.0,
        )
        tgt_pitch = (
            float(tgt["pitch_down_deg"])
            if tgt.get("pitch_down_deg") is not None
            else float(pitch_down_deg)
        )

        # Ensure jaws are open before approaching for grasp or twist.
        if action in ("grasp", "twist") and abs(q_cur[5] - GRIPPER["motor6_open"]) > 1e-3:
            q_open = q_cur.copy()
            q_open[5] = GRIPPER["motor6_open"]
            _append_segment(waypoints, q_cur, q_open, _grip_dur(q_open[5]), hz_val)
            q_cur = q_open

        # Pre-approach: pull back horizontally toward SO-101's base in side/horizontal
        # mode so the gripper never drops through top-down B601's workspace; otherwise
        # approach vertically from +Z above. Fails closed if pre-approach IK fails.
        if tgt_approach_m > 0.0 and action != "slide_to":
            if tgt_dir in ("horizontal", "side"):
                r_xy = math.hypot(float(tip[0]), float(tip[1]))
                if r_xy > 1e-4:
                    pre = tip - np.array([tip[0] / r_xy, tip[1] / r_xy, 0.0], dtype=float) * tgt_approach_m
                else:
                    pre = tip + np.array([0.0, 0.0, tgt_approach_m], dtype=float)
            else:
                pre = tip + np.array([0.0, 0.0, tgt_approach_m], dtype=float)
            if float(pre[2]) < min_z - 1e-4:
                raise ValueError(
                    f"SO-101 pre-approach for marker {idx} z={float(pre[2]):.3f} m is below min_z={min_z:.3f} m"
                )
            q_above, err_a, ok_a = solve_ik(
                pre, q_cur[:5], approach_dir=tgt_dir, wrist_roll_rad=tgt_roll,
                pitch_down_deg=tgt_pitch,
            )
            if not ok_a:
                raise ValueError(
                    f"SO-101 pre-approach IK failed for marker {idx} at {pre.tolist()} "
                    f"(approach_dir={tgt_dir}, residual {err_a * 1000:.1f} mm)"
                )
            q_next = np.append(q_above, q_cur[5])
            seg_s = max(
                0.5,
                float(np.max(np.abs(q_next[:5] - q_cur[:5])) / MAX_ARM_MEAN_VEL_RAD_S),
                move_s * 0.6,
            )
            _append_segment(waypoints, q_cur, q_next, seg_s, hz_val)
            q_cur = q_next
            worst_ik_m = max(worst_ik_m, err_a)

        q_goal, err_m, ok = solve_ik(
            tip, q_cur[:5], approach_dir=tgt_dir, wrist_roll_rad=tgt_roll,
            pitch_down_deg=tgt_pitch,
        )
        if not ok:
            raise ValueError(
                f"SO-101 IK failed for marker {idx} at {tip.tolist()} "
                f"(approach_dir={tgt_dir}, residual {err_m * 1000:.1f} mm)"
            )
        worst_ik_m = max(worst_ik_m, err_m)

        if action == "twist":
            twist_deg = float(tgt.get("twist_deg") if tgt.get("twist_deg") is not None else 360.0)
            step_deg = float(tgt.get("twist_step_deg") if tgt.get("twist_step_deg") is not None else 150.0)
            lift_mm = float(tgt.get("twist_lift_mm") if tgt.get("twist_lift_mm") is not None else 0.0)
            release = bool(True if tgt.get("twist_release") is None else tgt.get("twist_release"))
            if not math.isfinite(twist_deg) or not (5.0 <= abs(twist_deg) <= 1440.0):
                raise ValueError(f"SO-101 marker {idx}: |twist_deg| must be in [5, 1440]")
            if not math.isfinite(step_deg) or not (15.0 <= step_deg <= 240.0):
                raise ValueError(f"SO-101 marker {idx}: twist_step_deg must be in [15, 240]")
            if not math.isfinite(lift_mm) or not (-20.0 <= lift_mm <= 40.0):
                raise ValueError(f"SO-101 marker {idx}: twist_lift_mm must be in [-20, 40]")
            n_turns = max(1, int(math.ceil(abs(twist_deg) / step_deg)))
            step_rad = math.radians(twist_deg) / float(n_turns)
            j5_lo = float(LIMITS[4, 0]) + 0.05
            j5_hi = float(LIMITS[4, 1]) - 0.05
            j5_start = max(j5_lo, min(j5_hi, -0.5 * step_rad))
            j5_end = max(j5_lo, min(j5_hi, 0.5 * step_rad))
            q_next = np.append(q_goal, q_cur[5])
            q_next[4] = j5_start
            shifted_z0 = float(forward(q_next[:5])[2, 3])
            if not math.isfinite(shifted_z0) or shifted_z0 < min_z - 0.002:
                raise ValueError(
                    f"SO-101 marker {idx} pre-wound twist tip z={shifted_z0:.3f} m below min_z={min_z:.3f} m"
                )
            seg_s = max(
                0.5,
                float(np.max(np.abs(q_next[:5] - q_cur[:5])) / MAX_ARM_MEAN_VEL_RAD_S),
                move_s * 0.5,
            )
            _append_segment(waypoints, q_cur, q_next, seg_s, hz_val)
            q_cur = q_next
            t_in = waypoints[-1]["t"]
            lift_m = lift_mm * 0.001
            for k in range(n_turns):
                q_close = q_cur.copy()
                q_close[5] = GRIPPER["motor6_closed"]
                _append_segment(waypoints, q_cur, q_close, _grip_dur(q_close[5]), hz_val)
                q_cur = q_close
                _append_segment(waypoints, q_cur, q_cur, 0.35, hz_val)
                if abs(lift_m) < 1e-6:
                    q_tw = q_cur.copy()
                    q_tw[4] = j5_end
                else:
                    z_k1 = float(tip[2]) + lift_m * (float(k + 1) / float(n_turns))
                    if z_k1 < min_z - 1e-4:
                        raise ValueError(f"SO-101 marker {idx} twist z={z_k1:.3f} m below min_z={min_z:.3f} m")
                    q_k, err_k, ok_k = solve_ik(
                        [float(tip[0]), float(tip[1]), z_k1],
                        q_cur[:5],
                        approach_dir=tgt_dir,
                        wrist_roll_rad=tgt_roll,
                        pitch_down_deg=tgt_pitch,
                    )
                    if not ok_k:
                        raise ValueError(f"SO-101 IK failed on twist turn {k + 1}/{n_turns}")
                    worst_ik_m = max(worst_ik_m, err_k)
                    q_tw = np.append(q_k, q_cur[5])
                    q_tw[4] = j5_end
                shifted_zk = float(forward(q_tw[:5])[2, 3])
                if not math.isfinite(shifted_zk) or shifted_zk < min_z - 0.002:
                    raise ValueError(
                        f"SO-101 marker {idx} twist turn {k + 1}/{n_turns} shifted tip "
                        f"z={shifted_zk:.3f} m below min_z={min_z:.3f} m"
                    )
                d_arm4 = float(np.max(np.abs(q_tw[:4] - q_cur[:4])))
                d_j5 = abs(float(q_tw[4] - q_cur[4]))
                tw_s = max(0.8, d_arm4 / MAX_ARM_MEAN_VEL_RAD_S, d_j5 / 1.0)
                _append_segment(waypoints, q_cur, q_tw, tw_s, hz_val)
                q_cur = q_tw
                _append_segment(waypoints, q_cur, q_cur, 0.25, hz_val)
                if k + 1 < n_turns:
                    q_rel = q_cur.copy()
                    q_rel[5] = GRIPPER["motor6_open"]
                    _append_segment(waypoints, q_cur, q_rel, _grip_dur(q_rel[5]), hz_val)
                    q_cur = q_rel
                    q_rew = q_cur.copy()
                    q_rew[4] = j5_start
                    rew_s = max(0.6, float(abs(q_rew[4] - q_cur[4]) / 1.5))
                    _append_segment(waypoints, q_cur, q_rew, rew_s, hz_val)
                    q_cur = q_rew
                elif release:
                    q_rel = q_cur.copy()
                    q_rel[5] = GRIPPER["motor6_open"]
                    _append_segment(waypoints, q_cur, q_rel, _grip_dur(q_rel[5]), hz_val)
                    q_cur = q_rel
            hold_windows.append({"marker": idx, "t_start": t_in, "t_end": waypoints[-1]["t"]})
            continue

        q_next = np.append(q_goal, q_cur[5])
        seg_s = max(
            0.5,
            float(np.max(np.abs(q_next[:5] - q_cur[:5])) / MAX_ARM_MEAN_VEL_RAD_S),
            move_s * 0.5,
        )
        _append_segment(waypoints, q_cur, q_next, seg_s, hz_val)
        q_cur = q_next

        # Optional gripper actuation (per-marker action overrides gripper_mode).
        if action == "grasp":
            q_grip = q_cur.copy()
            q_grip[5] = GRIPPER["motor6_closed"]
            _append_segment(waypoints, q_cur, q_grip, _grip_dur(q_grip[5]), hz_val)
            q_cur = q_grip
        elif action == "release":
            q_grip = q_cur.copy()
            q_grip[5] = GRIPPER["motor6_open"]
            _append_segment(waypoints, q_cur, q_grip, _grip_dur(q_grip[5]), hz_val)
            q_cur = q_grip
        elif action in ("keep", "hover", "slide_to"):
            pass
        elif gripper_mode == "alternate":
            want_grip = GRIPPER["motor6_closed"] if (idx % 2 == 1) else GRIPPER["motor6_open"]
            q_grip = q_cur.copy()
            q_grip[5] = want_grip
            _append_segment(waypoints, q_cur, q_grip, _grip_dur(want_grip), hz_val)
            q_cur = q_grip
        elif gripper_mode == "close":
            q_grip = q_cur.copy()
            q_grip[5] = GRIPPER["motor6_closed"]
            _append_segment(waypoints, q_cur, q_grip, _grip_dur(q_grip[5]), hz_val)
            q_cur = q_grip
        elif gripper_mode == "open":
            q_grip = q_cur.copy()
            q_grip[5] = GRIPPER["motor6_open"]
            _append_segment(waypoints, q_cur, q_grip, _grip_dur(q_grip[5]), hz_val)
            q_cur = q_grip

        if tgt_hold_s > 0.0:
            t_in = waypoints[-1]["t"]
            _append_segment(waypoints, q_cur, q_cur, tgt_hold_s, hz_val)
            hold_windows.append({"marker": idx, "t_start": t_in, "t_end": waypoints[-1]["t"]})

    work_end_len = len(waypoints)
    check_so101_waypoints_safe(
        waypoints[:work_end_len],
        tip_floor_z=min_z - 0.002,
        require_exit_floor=True,
        context="working",
    )

    if not no_return:
        if return_home_q is not None:
            q_ret_target = _validate_home_q6(return_home_q, label="return_home_q")
        else:
            q_ret_target = q_start
        ret_start_idx = max(0, len(waypoints) - 1)
        q_cur = _append_return_home(waypoints, q_cur, q_ret_target, move_s, gripper_s, hz_val)
        z_ret_start = float(forward(waypoints[ret_start_idx]["q"][:5])[2, 3])
        z_ret_end = float(forward(q_cur[:5])[2, 3])
        ret_floor = max(_SO101_HOME_MIN_TIP_Z_M, min(min_z, z_ret_start, z_ret_end) - 0.003)
        check_so101_waypoints_safe(
            waypoints[ret_start_idx:],
            tip_floor_z=ret_floor,
            require_exit_floor=(return_home_q is not None),
            context="return",
        )

    start_tcp = forward(q_start[:5])[:3, 3].tolist()
    end_tcp = forward(q_cur[:5])[:3, 3].tolist()
    duration_s = waypoints[-1]["t"]
    traj = {
        "format": "rebot-joint-trajectory",
        "arm_kind": "so101",
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "ids": [1, 2, 3, 4, 5, 6],
        "control_hz": hz_val,
        "limits": limits_list,
        "start_tcp": [round(v, 5) for v in start_tcp],
        "end_tcp": [round(v, 5) for v in end_tcp],
        "worst_ik_residual_m": round(worst_ik_m, 6),
        "duration_s": round(duration_s, 4),
        "hold_windows": hold_windows,
        "waypoints": waypoints,
    }
    if start_delay_s > 0.0:
        traj = prepend_dwell(traj, float(start_delay_s))
    return traj


def prepend_dwell(traj: dict, delay_s: float) -> dict:
    """Prepend a stationary hold of `delay_s` seconds at `waypoints[0].q`, shifting all
    subsequent waypoint/hold timestamps forward without stretching motion speed."""
    if isinstance(delay_s, bool):
        raise ValueError(f"start_delay_s must be a finite number in [0, 120] (got {delay_s!r})")
    delay = float(delay_s)
    if not math.isfinite(delay) or not (0.0 <= delay <= 120.0):
        raise ValueError(f"start_delay_s must be finite in [0, 120] (got {delay_s!r})")
    if delay <= 1e-6:
        return traj
    wps = traj.get("waypoints") or []
    if not wps:
        return traj
    hz = max(1, int(traj.get("control_hz") or 50))
    steps = max(1, int(round(delay * hz)))
    w0 = wps[0]
    prefix = []
    for k in range(steps):
        item = {"t": round((k / steps) * delay, 6), "q": list(w0["q"])}
        if "v" in w0 and isinstance(w0["v"], list):
            item["v"] = [0.0 for _ in w0["v"]]
        if "tau" in w0 and isinstance(w0["tau"], list):
            item["tau"] = list(w0["tau"])
        prefix.append(item)
    shifted = []
    for wp in wps:
        nw = dict(wp)
        nw["t"] = round(float(wp["t"]) + delay, 6)
        shifted.append(nw)
    out = dict(traj)
    out["waypoints"] = prefix + shifted
    out["duration_s"] = round(float(out["waypoints"][-1]["t"]), 4)
    if isinstance(traj.get("hold_windows"), list):
        out["hold_windows"] = [
            {
                **hw,
                "t_start": round(float(hw["t_start"]) + delay, 6),
                "t_end": round(float(hw["t_end"]) + delay, 6),
            }
            for hw in traj["hold_windows"]
        ]
    if isinstance(traj.get("grasp_checks"), list):
        new_gc = []
        for gc in traj["grasp_checks"]:
            ng = dict(gc)
            for k in ("t_start", "t_end", "close_end_t"):
                if ng.get(k) is not None:
                    ng[k] = round(float(ng[k]) + delay, 6)
            new_gc.append(ng)
        out["grasp_checks"] = new_gc
    if isinstance(traj.get("capture"), dict):
        cap = dict(traj["capture"])
        if isinstance(cap.get("targets"), list):
            new_tgts = []
            for t_item in cap["targets"]:
                nt = dict(t_item)
                if nt.get("hold_t_start") is not None:
                    nt["hold_t_start"] = round(float(nt["hold_t_start"]) + delay, 6)
                if nt.get("hold_t_end") is not None:
                    nt["hold_t_end"] = round(float(nt["hold_t_end"]) + delay, 6)
                new_tgts.append(nt)
            cap["targets"] = new_tgts
        out["capture"] = cap
    return out


def insert_dwell_at_grasp(traj: dict, dwell_s: float) -> dict:
    """Insert a stationary hold of `dwell_s` seconds immediately after the first
    grasp marker's settled close window so a holding arm can clamp an object
    steady while a partner arm manipulates it (e.g., uncapping).

    All waypoints are exact duplicates of the already-validated settled grasp
    pose (zero motion, zero new IK/collision exposure), and subsequent
    timestamps (`waypoints`, `hold_windows`, `grasp_checks`, `capture.targets`)
    are shifted by `+dwell_s`.
    """
    if isinstance(dwell_s, bool):
        raise ValueError(f"grasp_hold_s must be a finite number in [0, 120] (got {dwell_s!r})")
    dwell = float(dwell_s)
    if not math.isfinite(dwell) or not (0.0 <= dwell <= 120.0):
        raise ValueError(f"grasp_hold_s must be finite in [0, 120] (got {dwell_s!r})")
    if dwell <= 1e-6:
        return traj
    wps = traj.get("waypoints") or []
    if len(wps) < 2:
        return traj

    # Locate the settled end of the first grasp hold (after motor-7 grasp_check).
    t_hold: float | None = None
    grasp_tgt_idx: int | None = None
    cap = traj.get("capture") if isinstance(traj.get("capture"), dict) else None
    if cap and isinstance(cap.get("targets"), list):
        for i, t_item in enumerate(cap["targets"]):
            act = str(t_item.get("action") or ("grasp" if (i % 2 == 0) else "release")).strip().lower()
            if act == "grasp" and t_item.get("hold_t_end") is not None:
                t_hold = float(t_item["hold_t_end"])
                grasp_tgt_idx = i
                break
    if t_hold is None and isinstance(traj.get("grasp_checks"), list) and traj["grasp_checks"]:
        gc0 = traj["grasp_checks"][0]
        if gc0.get("t_end") is not None:
            t_hold = float(gc0["t_end"])
    if t_hold is None:
        raise ValueError("grasp_hold_s requires a trajectory with a grasp hold window")

    # Find the waypoint right at t_hold.
    split_idx = min(range(len(wps)), key=lambda i: abs(float(wps[i]["t"]) - t_hold))
    anchor = wps[split_idx]
    t_anchor = float(anchor["t"])
    hz = max(1, int(traj.get("control_hz") or 50))
    steps = max(1, int(round(dwell * hz)))
    inserted = []
    for k in range(1, steps + 1):
        item = {"t": round(t_anchor + (k / steps) * dwell, 6), "q": list(anchor["q"])}
        if "v" in anchor and isinstance(anchor["v"], list):
            item["v"] = [0.0 for _ in anchor["v"]]
        if "tau" in anchor and isinstance(anchor["tau"], list):
            item["tau"] = list(anchor["tau"])
        inserted.append(item)

    before = [dict(wp) for wp in wps[: split_idx + 1]]
    after = []
    for wp in wps[split_idx + 1 :]:
        nw = dict(wp)
        nw["t"] = round(float(wp["t"]) + dwell, 6)
        after.append(nw)

    out = dict(traj)
    out["waypoints"] = before + inserted + after
    out["duration_s"] = round(float(out["waypoints"][-1]["t"]), 4)
    if isinstance(traj.get("hold_windows"), list):
        new_hw = []
        for hw in traj["hold_windows"]:
            nh = dict(hw)
            ts = float(nh["t_start"])
            te = float(nh["t_end"])
            if ts > t_anchor + 1e-6:
                nh["t_start"] = round(ts + dwell, 6)
                nh["t_end"] = round(te + dwell, 6)
            elif te >= t_anchor - 1e-3:
                nh["t_end"] = round(te + dwell, 6)
            new_hw.append(nh)
        out["hold_windows"] = new_hw
    if isinstance(traj.get("grasp_checks"), list):
        new_gc = []
        for gc in traj["grasp_checks"]:
            ng = dict(gc)
            if ng.get("t_start") is not None and float(ng["t_start"]) > t_anchor + 1e-6:
                for k in ("t_start", "t_end", "close_end_t"):
                    if ng.get(k) is not None:
                        ng[k] = round(float(ng[k]) + dwell, 6)
            new_gc.append(ng)
        out["grasp_checks"] = new_gc
    if cap is not None:
        new_cap = dict(cap)
        if isinstance(cap.get("targets"), list):
            new_tgts = []
            for i, t_item in enumerate(cap["targets"]):
                nt = dict(t_item)
                if grasp_tgt_idx is not None and i == grasp_tgt_idx:
                    if nt.get("hold_t_end") is not None:
                        nt["hold_t_end"] = round(float(nt["hold_t_end"]) + dwell, 6)
                elif nt.get("hold_t_start") is not None and float(nt["hold_t_start"]) > t_anchor + 1e-6:
                    nt["hold_t_start"] = round(float(nt["hold_t_start"]) + dwell, 6)
                    if nt.get("hold_t_end") is not None:
                        nt["hold_t_end"] = round(float(nt["hold_t_end"]) + dwell, 6)
                new_tgts.append(nt)
            new_cap["targets"] = new_tgts
        out["capture"] = new_cap
    return out


def retime_trajectory(traj: dict, target_duration_s: float) -> dict:
    """Uniformly stretch a slower/faster trajectory's timestamps to `target_duration_s`
    (never speeds up a trajectory above its planned joint velocity)."""
    if (
        isinstance(target_duration_s, bool)
        or not isinstance(target_duration_s, (int, float))
        or not math.isfinite(float(target_duration_s))
        or float(target_duration_s) <= 0.0
    ):
        raise ValueError(f"target_duration_s must be finite and > 0, got {target_duration_s!r}")
    target_dur = float(target_duration_s)
    wps = traj.get("waypoints") or []
    if len(wps) < 2:
        return traj
    cur_dur = float(wps[-1]["t"])
    if not math.isfinite(cur_dur):
        raise ValueError(f"trajectory duration must be finite, got {cur_dur!r}")
    if cur_dur <= 1e-6 or target_dur <= cur_dur + 1e-6:
        return traj
    scale = target_dur / cur_dur
    out = dict(traj)
    new_wps = []
    for wp in wps:
        nw = dict(wp)
        nw["t"] = round(float(wp["t"]) * scale, 6)
        if "v" in nw and isinstance(nw["v"], list):
            nw["v"] = [round(float(x) / scale, 6) for x in nw["v"]]
        new_wps.append(nw)
    out["waypoints"] = new_wps
    out["duration_s"] = round(target_dur, 4)
    if isinstance(out.get("grasp_checks"), list):
        new_gc = []
        for gc in out["grasp_checks"]:
            ng = dict(gc)
            for k in ("t_start", "t_end", "close_end_t"):
                if ng.get(k) is not None:
                    ng[k] = round(float(ng[k]) * scale, 6)
            new_gc.append(ng)
        out["grasp_checks"] = new_gc
    if isinstance(out.get("hold_windows"), list):
        new_hw = []
        for hw in out["hold_windows"]:
            nh = dict(hw)
            for k in ("t_start", "t_end"):
                if nh.get(k) is not None:
                    nh[k] = round(float(nh[k]) * scale, 6)
            new_hw.append(nh)
        out["hold_windows"] = new_hw
    if isinstance(out.get("capture"), dict):
        new_cap = dict(out["capture"])
        if isinstance(new_cap.get("targets"), list):
            new_tgts = []
            for t in new_cap["targets"]:
                nt = dict(t)
                for k in ("hold_t_start", "hold_t_end"):
                    if nt.get(k) is not None:
                        nt[k] = round(float(nt[k]) * scale, 6)
                new_tgts.append(nt)
            new_cap["targets"] = new_tgts
        out["capture"] = new_cap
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
    Validates finiteness of all inputs and fails closed (`collision=True`) on any non-finite
    distance or clearance.
    """
    import b601_ik

    bq = np.asarray(b601_q6, dtype=float).reshape(-1)
    sq = np.asarray(so101_q5, dtype=float).reshape(-1)
    if bq.size < 6 or not np.all(np.isfinite(bq[:6])):
        raise ValueError("b601_q6 must contain at least 6 finite joint angles")
    if sq.size < 5 or not np.all(np.isfinite(sq[:5])):
        raise ValueError("so101_q5 must contain at least 5 finite joint angles")

    T_b = base_pose_matrix(b601_base_pose)
    T_s = base_pose_matrix(so101_base_pose)
    if not (np.all(np.isfinite(T_b)) and np.all(np.isfinite(T_s))):
        raise ValueError("base poses must be finite")

    _, b_links = b601_ik.forward(bq[:6], with_links=True)
    _, s_links = forward(sq[:5], with_links=True)

    b_origins = [np.zeros(3, dtype=float)] + [np.asarray(m[:3, 3], dtype=float) for m in b_links]
    b_pts = [T_b[:3, :3] @ p + T_b[:3, 3] for p in b_origins]
    s_pts = [T_s[:3, :3] @ np.asarray(p, dtype=float) + T_s[:3, 3] for p in s_links]

    b_radii = b601_ik.LINK_RADII
    s_radii = SO101_LINK_RADII

    min_clr = float("inf")
    worst_pair = ("b601_link0", "so101_link0")
    non_finite = False
    for i in range(len(b_pts) - 1):
        rb = float(b_radii[min(i, len(b_radii) - 1)])
        for j in range(len(s_pts) - 1):
            rs = float(s_radii[min(j, len(s_radii) - 1)])
            dist = _seg_seg_dist(b_pts[i], b_pts[i + 1], s_pts[j], s_pts[j + 1])
            clr = dist - rb - rs
            if not (math.isfinite(dist) and math.isfinite(clr)):
                min_clr = float("-inf")
                worst_pair = (f"b601_seg{i}", f"so101_seg{j}")
                non_finite = True
                break
            if clr < min_clr:
                min_clr = clr
                worst_pair = (f"b601_seg{i}", f"so101_seg{j}")
        if non_finite:
            break

    tip_dist = float(np.linalg.norm(b_pts[-1] - s_pts[-1]))
    collision = (not math.isfinite(min_clr)) or (min_clr <= 0.0)
    return {
        "collision": collision,
        "min_clearance_m": round(min_clr, 6) if math.isfinite(min_clr) else float("-inf"),
        "b601_link": worst_pair[0],
        "so101_link": worst_pair[1],
        "b601_tip_world": [round(float(v), 5) for v in b_pts[-1]],
        "so101_tip_world": [round(float(v), 5) for v in s_pts[-1]],
        "tip_distance_m": round(tip_dist, 6) if math.isfinite(tip_dist) else float("inf"),
    }


def inter_arm_path_safe_fallback(
    b601_traj: dict,
    b601_base_pose,
    so101_traj: dict,
    so101_base_pose,
    *,
    min_clearance_m: float = 0.015,
    samples: int = 50,
    max_dt_s: float = 0.05,
    skew_band_s: float = 0.15,
) -> dict:
    """Time-synchronized fallback inter-arm clearance sweep (pure numpy).

    Enforces `dt <= max_dt_s` (default 0.05 s) and sweeps a bounded inter-arm
    clock skew band `|t_a - t_b| <= skew_band_s` (default 0.15 s), failing closed
    on any non-finite input or distance.
    """
    if (
        isinstance(min_clearance_m, bool)
        or not isinstance(min_clearance_m, (int, float))
        or not math.isfinite(float(min_clearance_m))
        or float(min_clearance_m) < 0.0
    ):
        raise ValueError(f"min_clearance_m must be finite and >= 0, got {min_clearance_m!r}")
    if isinstance(samples, bool) or int(samples) < 2:
        raise ValueError(f"samples must be >= 2, got {samples!r}")
    req_clr = float(min_clearance_m)

    b_wps = b601_traj.get("waypoints") or []
    s_wps = so101_traj.get("waypoints") or []
    if not b_wps or not s_wps:
        raise ValueError("both trajectories must contain waypoints")

    def _validate_wps(wps, n_dof, label):
        parsed = []
        prev_t = None
        for idx, wp in enumerate(wps):
            raw_t = wp["t"]
            if isinstance(raw_t, bool) or not isinstance(raw_t, (int, float)):
                raise ValueError(f"{label} waypoint {idx} has non-numeric timestamp")
            t_val = float(raw_t)
            q_arr = np.asarray(wp["q"], dtype=float).reshape(-1)
            if not math.isfinite(t_val) or t_val < 0.0:
                raise ValueError(f"{label} waypoint {idx} has invalid timestamp {raw_t!r}")
            if prev_t is not None and t_val < prev_t:
                raise ValueError(
                    f"{label} waypoint {idx} timestamp {t_val} precedes previous timestamp {prev_t}"
                )
            prev_t = t_val
            if q_arr.size < n_dof or not np.all(np.isfinite(q_arr[:n_dof])):
                raise ValueError(f"{label} waypoint {idx} has invalid or non-finite q")
            parsed.append((t_val, q_arr))
        return parsed

    b_parsed = _validate_wps(b_wps, 6, "b601")
    s_parsed = _validate_wps(s_wps, 5, "so101")

    def sample_at(parsed, t):
        if t <= parsed[0][0] or len(parsed) == 1:
            return parsed[0][1]
        if t >= parsed[-1][0]:
            return parsed[-1][1]
        for i in range(1, len(parsed)):
            ta, qa = parsed[i - 1]
            tb, qb = parsed[i]
            if t <= tb:
                alpha = max(0.0, min(1.0, (t - ta) / max(tb - ta, 1e-9)))
                return qa + alpha * (qb - qa)
        return parsed[-1][1]

    total_dur = max(b_parsed[-1][0], s_parsed[-1][0], 0.0)
    dt_cap = max(1e-3, float(max_dt_s))
    min_samples = max(2, int(math.ceil(total_dur / dt_cap)) + 1)
    n_samples = min(10_000, max(int(samples), min_samples))
    band = max(0.0, float(skew_band_s))
    skew_offsets = (-band, -0.5 * band, 0.0, 0.5 * band, band) if band > 1e-9 else (0.0,)

    worst_clr = float("inf")
    worst_t = 0.0
    worst_b = ""
    worst_s = ""
    pairs_checked = 0

    for i in range(n_samples):
        t_a = (i / max(n_samples - 1, 1)) * total_dur
        bq = sample_at(b_parsed, t_a)
        seen_tb: list[float] = []
        for dt in skew_offsets:
            t_b = max(0.0, min(total_dur, t_a + dt))
            if any(abs(t_b - prev) < 1e-9 for prev in seen_tb):
                continue
            seen_tb.append(t_b)
            sq = sample_at(s_parsed, t_b)
            chk = inter_arm_capsule_clearance(bq[:6], b601_base_pose, sq[:5], so101_base_pose)
            pairs_checked += 1
            clr = float(chk["min_clearance_m"])
            if not math.isfinite(clr):
                worst_clr = float("-inf")
                worst_t = t_a
                worst_b = chk["b601_link"]
                worst_s = chk["so101_link"]
            elif clr < worst_clr:
                worst_clr = clr
                worst_t = t_a
                worst_b = chk["b601_link"]
                worst_s = chk["so101_link"]

    safe = math.isfinite(worst_clr) and (worst_clr >= req_clr)
    return {
        "safe": safe,
        "min_clearance_m": round(worst_clr, 6) if math.isfinite(worst_clr) else float("-inf"),
        "required_clearance_m": req_clr,
        "worst_t_s": round(worst_t, 4),
        "b601_link": worst_b,
        "so101_link": worst_s,
        "samples_checked": int(n_samples),
        "pairs_checked": int(pairs_checked),
        "skew_band_s": band,
    }
