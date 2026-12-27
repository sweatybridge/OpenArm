#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Inverse kinematics for the reBot B601-RS, pure numpy.

The arm has six revolute joints and a *non-spherical* wrist (the last three axes
do not intersect: the joint origins are 104 mm and 60 mm apart), so there is no
tidy closed form. This module does forward kinematics exactly and solves IK with
damped least squares, respecting the URDF joint limits.

Chain transcribed from Seeed's URDF (no meshes needed, all six joints + the
fixed gripper frame):

    src/rebotarm_bringup/description/RS/urdf/ReBot_Arm_RS.urdf
    https://github.com/Seeed-Projects/reBotArmController_ROS2

Conventions
-----------
* Lengths in metres, angles in radians, right-handed, `base_link` frame.
* `q` is a length-6 vector in motor order: motor 1 -> joint1 ... motor 6 ->
  joint6. Motor 7 drives the gripper and is not part of this chain.
* FK returns the `gripper_end` link, i.e. the tool frame, not `link6`.

Why not Pinocchio: it has no armv6l/armv7l builds, and this robot needs a 6x6
solve, which numpy does instantly.

Gravity helpers (`gravity_torques`, `potential_energy`, `com_positions`)
-----------------------------------------------------------------------
`gravity_torques` is the model the gravity demo feeds to the motors; the other
two are diagnostics. It agrees with the potential-energy gradient to 4e-9 Nm.
On the reference arm a hold run at the top of a 10 cm lift measured 0.86 / 7.46
/ 1.85 Nm on joints 2-4 against 1.40 / 6.22 / 1.65 from this model - close
enough to be useful, not close enough to skip a per-pose scale.

One thing to get right before comparing: the MIT frame scales kp and torque by
the *motor model* (RS-06 on joints 1-3, RS-00 on 4-6), and sending rs-00
everywhere makes a kp * droop estimate ten times too small. The edge scripts
take `--model-spec` for this and default to that split. `torque_ff` in
`write_operation_frame` is where the model torque goes.
"""

import numpy as np

URDF_URL = ("https://github.com/Seeed-Projects/reBotArmController_ROS2/blob/main/"
            "src/rebotarm_bringup/description/RS/urdf/ReBot_Arm_RS.urdf")

# (name, origin xyz, origin rpy, axis, lower, upper) straight out of the URDF.
CHAIN = (
    ("joint1", (-0.00034283, -0.00098683, 0.075), (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), -2.80, 2.80),
    ("joint2", (0.020343, 0.027237, 0.07), (-1.5708, 0.0, 0.0), (0.0, 0.0, 1.0), 0.00, 3.14),
    ("joint3", (-0.236, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), 0.00, 3.14),
    ("joint4", (0.228, -0.072746, 0.0045), (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), -1.57, 1.57),
    ("joint5", (0.087, -0.048, -0.03075), (-1.5708, 0.0, 0.0), (0.0, 0.0, -1.0), -1.57, 1.57),
    ("joint6", (0.0365, 0.0, 0.048), (0.0, 1.5708, 0.0), (0.0, 0.0, -1.0), -3.14, 3.14),
)

# Fixed joint j_gripper_end: link6 -> gripper_end.
TOOL_XYZ = (0.0, 0.0, 0.16621)
TOOL_RPY = (3.1416, -1.5708, 0.0)

LIMITS = np.array([(lo, hi) for _n, _x, _r, _a, lo, hi in CHAIN])
JOINT_NAMES = [row[0] for row in CHAIN]
DOF = len(CHAIN)

GRAVITY = 9.80665

# Link inertials from the same URDF: (link, mass kg, centre of mass in that link
# frame). Used for gravity feedforward; the base does not move and is skipped.
# The two prismatic gripper fingers (0.0752 kg each, neutral q=0) live in
# FINGER_INERTIALS below: `gravity_torques(..., include_fingers=True)` includes
# them for exact parity with Pinocchio RNEA and `rebot_kinematics::gravity_urdf`.
LINK_INERTIALS = (
    ("link1", 0.4655, (0.00817652, 0.00122584, 0.03314197)),
    ("link2", 1.5520, (-0.11786481, -0.00342226, -0.02715519)),
    ("link3", 1.2520, (0.10342715, -0.06641379, -0.02710687)),
    ("link4", 0.4600, (0.04755445, -0.04411135, -0.03141119)),
    ("link5", 0.2012, (0.01144006, 0.00000479, 0.03804875)),
    ("link6", 0.1000, (0.00001802, 0.00000002, 0.00434806)),
    ("gripper_end", 0.6500, (-0.11275169, 0.00012844, -0.00000573)),
)

# Prismatic finger inertials from ReBot_Arm_RS.urdf at neutral q=0, attached to
# `gripper_end`: (link, mass kg, joint_origin_xyz, joint_origin_rpy, com_local).
FINGER_INERTIALS = (
    ("gripper_left", 0.0752, (-0.041939, -7.3385e-05, 0.0), (1.5708, -1.5708, 0.0),
     (-0.00218008703135955, 0.0187090355934181, 0.00932188568692145)),
    ("gripper_right", 0.0752, (-0.041939, 7.3385e-05, 0.0), (-1.5708, -1.5708, 0.0),
     (0.00218008703135955, -0.018709035593418, 0.00932188568692151)),
)

# Per-joint gravity torque scale (alpha >= 0) and motor-vs-model sign (s in {+1, -1}):
#   q_model = s * q_motor,   tau_ff = s * alpha * g(q_model)
# Applying `s` to both angle and torque preserves joint work under sign inversion.
TAU_SCALE = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
JOINT_DIRECTION = (1, 1, 1, 1, 1, 1)

# Per-link capsule radii for the worktop clearance gate (sweep.path_safe). Single
# source: sweep.RADII and witness.LINK_RADII alias this (were three copies).
LINK_RADII = (0.055, 0.055, 0.050, 0.045, 0.035, 0.030, 0.020)
CLEARANCE = 0.012          # m above the worktop for a link's outer surface
LINK_RADIUS_MAX = 0.85     # any link centre, for the interpolation check

# Gripper (motor 7) calibration. Single source: plan_to_target / plan_with_pinocchio
# alias MOTOR7_OPEN/CLOSED/GRIPPER_RAD_PER_MM from this (were three copies).
GRIPPER = {"motor7_open": 4.90, "motor7_closed": -0.015, "rad_per_mm": 0.0412}

# Motion tuning (traj/sweep speed policy + gates). Single source: traj.MAX_JOINT_STEP/
# LIMIT_TOL/RAMP_S/DEFAULT_HZ/CORNER_RADIUS_RAD/CHAIN_*_SAMPLES and sweep.DEFAULT_MIN_Z/
# PEAK_SPEED/MIN_CRUISE_SPEED/MIN_SECONDS/MAX_SECONDS/GRIPPER_PEAK_SPEED/SAG_LIMIT_RAD
# alias this. Matches the Rust cores' required motion config and the world.arm_config
# seed bit-for-bit. The chain sample counts stay floats here (group convention) and
# are coerced to ints at the use sites.
MOTION = {
    "default_min_z": 0.04, "sag_limit_rad": 0.15, "tau_sag_scale": 0.45,
    "vertical_sag_scale": 0.50,
    "limit_tol": 0.002, "max_joint_step": 0.5,
    "ramp_s": 0.25, "min_cruise_speed": 0.25, "min_seconds": 0.3, "max_seconds": 25.0,
    "peak_speed": 0.5, "gripper_peak_speed": 3.0,
    "default_hz": 50.0, "corner_radius_rad": 0.05,
    "chain_line_samples": 40.0, "chain_fillet_samples": 16.0,
}


def dynamics_key(gravity=None, link_inertials=None, tau_scale=None, joint_direction=None):
    """Canonical dynamics provenance key: invalidates sag maps on URDF/scale/sign change."""
    g = float(GRAVITY if gravity is None else gravity)
    inert = LINK_INERTIALS if link_inertials is None else link_inertials
    mass_sum = sum(float(row[1]) for row in inert)
    ts = TAU_SCALE if tau_scale is None else tau_scale
    jd = JOINT_DIRECTION if joint_direction is None else joint_direction
    ts_str = ",".join("%.4f" % float(v) for v in ts)
    jd_str = ",".join("%d" % int(v) for v in jd)
    return "v2:g=%.4f:m=%.4f:ts=%s:dir=%s" % (g, mass_sum, ts_str, jd_str)

# Hand-eye fit sanity gates (extrinsics.MIN_POSES/MAX_CAMERA_M/MAX_TIP_M alias this;
# matches calib.rs and the world.arm_config calibration group bit-for-bit).
CALIBRATION = {"min_poses": 6, "max_camera_m": 5.0, "max_tip_m": 0.20}

# Oracle attribution thresholds (oracle.PIXEL_ERROR_MM etc. alias this; matches
# oracle_attribute's required config arg and the world.arm_config oracle group
# bit-for-bit). CMD_TOL/HOLD_TIME_TOL stay in oracle.py (numeric epsilons).
ORACLE = {
    "pixel_error_mm": 10.0, "tip_error_mm": 8.0, "hold_error_rad": 0.030,
    "witness_drift_px": 2.0, "witness_scale_tol": 0.05, "sag_correlation": 0.8,
    "tip_vector_coherence": 0.8, "zero_bias_spread_rad": 0.005, "reach_fraction": 0.9,
    "placement_xy_mm": 10.0, "placement_z_tol_mm": 5.0, "ik_residual_mm": 10.0,
}

# Learning thresholds (identify.RIG_MAX_AGE_DAYS etc. alias this; matches
# rebot_fit_sag_map / accuracy_cell_update's required config arg and the
# world.arm_config learning group bit-for-bit). Arrays stay lists; the count
# gates stay ints.
LEARNING = {
    "rig_max_age_days": 30.0, "tag_growth_px": 2.0, "ewma_alpha": 0.3,
    "marker_min_usable": 3, "marker_spread_max_mm": 6.0, "holdout_max_px": 3.0,
    "tag_prior_depth": 0.01, "sag_min_holds": 30, "sag_huber_rad": 0.010,
    "sag_validate_max_mrad": 15.0, "sag_validate_ratio": 2.0,
    "sag_span_radius_m": 0.10, "sag_span_height_m": 0.05, "accuracy_min_n": 3,
    "accuracy_radius_edges": [0.10, 0.20, 0.30, 0.40, 0.50, 0.60],
    "accuracy_height_edges": [0.00, 0.10, 0.20, 0.30, 0.40], "accuracy_sectors": 8,
    "coverage_max_poses": 12, "coverage_hold_s": 2.0, "coverage_perturbations": 24,
    "coverage_max_reach_m": 0.75,
}
_LEARNING_INT_KEYS = ("marker_min_usable", "sag_min_holds", "accuracy_min_n",
                      "accuracy_sectors", "coverage_max_poses", "coverage_perturbations")
_LEARNING_ARRAY_KEYS = ("accuracy_radius_edges", "accuracy_height_edges")


def _learning_doc(src):
    """Coerce a learning group to the canonical doc shape (ints/floats/lists)."""
    out = {}
    for k, v in src.items():
        if k in _LEARNING_INT_KEYS:
            out[k] = int(v)
        elif k in _LEARNING_ARRAY_KEYS:
            out[k] = [float(x) for x in v]
        else:
            out[k] = float(v)
    return out


# --------------------------------------------------------------------------- #
# Small SO(3)/SE(3) helpers
# --------------------------------------------------------------------------- #
def rpy_to_matrix(rpy):
    """URDF fixed-axis roll/pitch/yaw (R = Rz(yaw) @ Ry(pitch) @ Rx(roll))."""
    roll, pitch, yaw = rpy
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def axis_angle(axis, angle):
    """Rodrigues rotation about a unit axis."""
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    t = 1.0 - c
    return np.array([
        [t * x * x + c,     t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c,     t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ])


def transform(rotation=None, translation=(0.0, 0.0, 0.0)):
    t = np.eye(4)
    if rotation is not None:
        t[:3, :3] = rotation
    t[:3, 3] = translation
    return t


def rotation_error(r_current, r_target):
    """Axis-angle of (R_target @ R_current^T), as a 3-vector (singularity-free at pi)."""
    r_err = np.asarray(r_target, dtype=float) @ np.asarray(r_current, dtype=float).T
    cos_angle = float(np.clip((np.trace(r_err) - 1.0) / 2.0, -1.0, 1.0))
    angle = float(np.arccos(cos_angle))
    if angle < 1e-9:
        return np.zeros(3)
    skew_vec = np.array([
        r_err[2, 1] - r_err[1, 2],
        r_err[0, 2] - r_err[2, 0],
        r_err[1, 0] - r_err[0, 1],
    ], dtype=float)
    if abs(np.pi - angle) < 1e-4 or float(np.linalg.norm(skew_vec)) < 1e-7:
        sym = 0.5 * (r_err + r_err.T)
        eigvals, eigvecs = np.linalg.eigh(sym)
        axis = eigvecs[:, int(np.argmax(eigvals))]
        axis_norm = float(np.linalg.norm(axis))
        axis = np.array([1.0, 0.0, 0.0], dtype=float) if axis_norm < 1e-12 else (axis / axis_norm)
        if float(skew_vec @ axis) < 0.0:
            axis = -axis
        return axis * angle
    return (skew_vec / (2.0 * np.sin(angle))) * angle


# --------------------------------------------------------------------------- #
# Kinematics
# --------------------------------------------------------------------------- #
def forward(q, with_frames=False, with_links=False):
    """Tool pose for joint vector `q`; optionally also the joint frames."""
    q = np.asarray(q, dtype=float)
    if q.shape != (DOF,):
        raise ValueError("expected %d joint angles, got %s" % (DOF, q.shape))

    t = np.eye(4)
    frames = []
    links = []
    for (name, xyz, rpy, axis, lo, hi), angle in zip(CHAIN, q):
        t = t @ transform(rpy_to_matrix(rpy), xyz)
        p = t[:3, 3].copy()
        z = t[:3, :3] @ np.asarray(axis, dtype=float)
        frames.append((p, z))
        t = t @ transform(axis_angle(axis, angle))
        links.append(t.copy())          # after joint i -> link i frame

    t = t @ transform(rpy_to_matrix(TOOL_RPY), TOOL_XYZ)
    links.append(t.copy())              # gripper_end

    if with_links and with_frames:
        return t, frames, links
    if with_links:
        return t, links
    return (t, frames) if with_frames else t


def com_positions(q, include_fingers=False):
    """World position of every moving link's centre of mass.

    When `include_fingers=True`, also appends the two prismatic gripper fingers
    at their neutral URDF pose (`gripper_left`, `gripper_right`), matching
    Pinocchio RNEA and `rebot_kinematics::ArmModel::gravity_urdf`.
    """
    _tool, links = forward(q, with_links=True)
    points = []
    for index, (_name, mass, com) in enumerate(LINK_INERTIALS):
        frame = links[index]
        p = frame[:3, :3] @ np.asarray(com, dtype=float) + frame[:3, 3]
        points.append((mass, p))
    if include_fingers:
        gripper_frame = links[-1]
        for _name, mass, j_xyz, j_rpy, com in FINGER_INERTIALS:
            finger_frame = gripper_frame @ transform(rpy_to_matrix(j_rpy), j_xyz)
            p = finger_frame[:3, :3] @ np.asarray(com, dtype=float) + finger_frame[:3, 3]
            points.append((mass, p))
    return points


def potential_energy(q, gravity=None, include_fingers=False):
    """Gravitational potential of the moving links (only its gradient matters)."""
    g = GRAVITY if gravity is None else gravity
    return sum(mass * g * p[2] for mass, p in com_positions(q, include_fingers=include_fingers))


def gravity_torques(q, gravity=None, include_fingers=False):
    """Joint torques needed to hold this pose against gravity.

    tau_g = dU/dq: the motor torque required to stay still, in the same sign
    convention as the joint angles (so it can be fed straight into the MIT
    frame's torque field).
    """
    gravity = GRAVITY if gravity is None else gravity
    _tool, frames = forward(q, with_frames=True)
    coms = com_positions(q, include_fingers=include_fingers)
    tau = np.zeros(DOF)
    for j, (p_j, z_j) in enumerate(frames):
        total = 0.0
        # Only links downstream of joint j can be moved by it; anything upstream
        # contributes nothing (and would otherwise add a spurious cross product).
        for index in range(j, len(coms)):
            mass, p_com = coms[index]
            force = np.array([0.0, 0.0, -mass * gravity])
            total += z_j @ np.cross(p_com - p_j, force)
        tau[j] = -total                   # -sum(...) == dU/dq
    return tau


def validate_joint_direction(directions):
    """Validate six per-joint direction signs (strictly +1 or -1)."""
    arr = list(directions)
    if len(arr) != DOF:
        raise ValueError("joint_direction must have %d entries, got %d" % (DOF, len(arr)))
    out = []
    for index, value in enumerate(arr):
        if isinstance(value, bool) or value not in (-1, 1):
            raise ValueError("joint_direction[%d] must be +1 or -1, got %r" % (index, value))
        out.append(int(value))
    return tuple(out)


def validate_tau_scale(scales):
    """Validate six per-joint gravity feedforward scale factors (finite and >= 0)."""
    arr = np.asarray(list(scales), dtype=float)
    if arr.shape != (DOF,):
        raise ValueError("tau_scale must have %d entries, got %s" % (DOF, arr.shape))
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError("tau_scale entries must be finite and >= 0, got %r" % (arr.tolist(),))
    return tuple(float(v) for v in arr)


def motor_gravity_torques(q_motor, gravity=None, tau_scale=None, joint_direction=None,
                          include_fingers=False):
    """Gravity feedforward in motor coordinates with work-preserving sign/scale:

        q_model = s * q_motor
        tau_ff  = s * alpha * g(q_model)
    """
    q_m = np.asarray(q_motor, dtype=float)
    if q_m.shape != (DOF,) or not np.all(np.isfinite(q_m)):
        raise ValueError("q_motor must be %d finite joint angles" % DOF)
    s = np.asarray(
        JOINT_DIRECTION if joint_direction is None else validate_joint_direction(joint_direction),
        dtype=float,
    )
    alpha = np.asarray(
        TAU_SCALE if tau_scale is None else validate_tau_scale(tau_scale),
        dtype=float,
    )
    q_model = s * q_m
    tau_model = gravity_torques(q_model, gravity=gravity, include_fingers=include_fingers)
    return s * alpha * tau_model


def jacobian(q):
    """Geometric Jacobian (6x6): rows 0-2 linear, 3-5 angular."""
    tool, frames = forward(q, with_frames=True)
    return _jacobian_from_frames(frames, tool[:3, 3])


def _jacobian_from_frames(frames, p_tool):
    j = np.zeros((6, DOF))
    for i, (p_i, z_i) in enumerate(frames):
        j[:3, i] = np.cross(z_i, p_tool - p_i)
        j[3:, i] = z_i
    return j


def pose(position, rotation=None):
    return transform(rotation, position)


def within_limits(q, margin=0.0):
    return bool(np.all(q >= LIMITS[:, 0] + margin) and np.all(q <= LIMITS[:, 1] - margin))


def ik(target, seed, tol_pos=1e-4, tol_rot=1e-3, max_iters=200, damping=0.02,
       max_step=0.15, rot_weight=0.5, margin=0.02, anchor=None):
    """Damped-least-squares IK.

    Returns (q, info) where info reports the residual and whether the solve
    converged. Never returns a solution outside the joint limits: the caller can
    trust the returned `q` or check `info["ok"]` first.

    `rot_weight` balances radians against metres; 0.5 means 1 rad of orientation
    error counts like 0.5 m of position error.
    """
    seed = np.asarray(seed, dtype=float)
    if seed.shape != (DOF,) or not np.all(np.isfinite(seed)):
        raise ValueError("expected %d finite joint angles for seed, got %s" % (DOF, seed.shape))
    target = np.asarray(target, dtype=float)
    if target.shape != (4, 4) or not np.all(np.isfinite(target)):
        raise ValueError("expected finite 4x4 target transform")
    seed = np.clip(seed, LIMITS[:, 0], LIMITS[:, 1])

    # The margin keeps the solution away from the stops, but it must never push
    # a joint that already sits inside the band: a joint resting at 0.005 rad
    # against a 0 rad limit would otherwise be forced to 0.02 and the solve
    # would chase an unreachable target.
    #
    # `anchor` is the pose the plan started from. Widening the band to include
    # it means a return leg can always get back to where it began, instead of
    # stalling a millimetre short because the margin cut the last few mrad off.
    low = np.minimum(LIMITS[:, 0] + margin, seed)
    high = np.maximum(LIMITS[:, 1] - margin, seed)
    if anchor is not None:
        anchor = np.asarray(anchor, dtype=float)
        if anchor.shape != (DOF,) or not np.all(np.isfinite(anchor)):
            raise ValueError("expected %d finite joint angles for anchor" % DOF)
        anchor = np.clip(anchor, LIMITS[:, 0], LIMITS[:, 1])
        low = np.minimum(low, anchor)
        high = np.maximum(high, anchor)

    q = seed.copy()
    target_p = target[:3, 3]
    target_r = target[:3, :3]

    err_norm = np.inf
    for iteration in range(max_iters):
        current, frames = forward(q, with_frames=True)
        pos_err = target_p - current[:3, 3]
        rot_err = rotation_error(current[:3, :3], target_r)
        err_vec = np.concatenate([pos_err, rot_weight * rot_err])
        err_norm = float(np.linalg.norm(pos_err) + rot_weight * np.linalg.norm(rot_err))

        if np.linalg.norm(pos_err) < tol_pos and np.linalg.norm(rot_err) < tol_rot:
            return q, {"ok": True, "iters": iteration, "pos_err": float(np.linalg.norm(pos_err)),
                       "rot_err": float(np.linalg.norm(rot_err))}

        j = _jacobian_from_frames(frames, current[:3, 3])
        # Weight the angular rows so the two blocks are comparable.
        jw = j.copy()
        jw[3:, :] *= rot_weight

        try:
            step = jw.T @ np.linalg.solve(jw @ jw.T + (damping ** 2) * np.eye(6), err_vec)
        except np.linalg.LinAlgError:
            return q, {"ok": False, "iters": iteration, "reason": "singular",
                       "pos_err": float(np.linalg.norm(pos_err)),
                       "rot_err": float(np.linalg.norm(rot_err))}

        largest = float(np.max(np.abs(step)))
        if largest > max_step:
            step *= max_step / largest

        previous = err_norm
        for _attempt in range(6):                 # back off if the step made it worse
            candidate = np.clip(q + step, low, high)
            trial = forward(candidate)
            trial_err = float(np.linalg.norm(target_p - trial[:3, 3])
                              + rot_weight * np.linalg.norm(rotation_error(trial[:3, :3], target_r)))
            if trial_err < previous or _attempt == 5:
                q = candidate
                break
            step *= 0.5

    current = forward(q)
    return q, {
        "ok": False,
        "iters": max_iters,
        "reason": "max iterations",
        "pos_err": float(np.linalg.norm(target_p - current[:3, 3])),
        "rot_err": float(np.linalg.norm(rotation_error(current[:3, :3], target_r))),
    }


# --------------------------------------------------------------------------- #
# Canonical arm config (world.arm_config). b601_ik is the single Python source
# for the physical-model constants; the table is the system of record in PG mode.
# `motion` tuning lives in traj/sweep and is a separate consolidation group.
# --------------------------------------------------------------------------- #
def default_config():
    """The physical-model config built from the current constants (file-mode default)."""
    return {
        "gravity": float(GRAVITY),
        "limits": [[float(lo), float(hi)] for lo, hi in LIMITS],
        "link_inertials": [[n, float(m), [float(c) for c in com]] for n, m, com in LINK_INERTIALS],
        "link_radii": [float(r) for r in LINK_RADII],
        "tool": {"xyz": [float(v) for v in TOOL_XYZ], "rpy": [float(v) for v in TOOL_RPY]},
        "gripper": {k: float(v) for k, v in GRIPPER.items()},
        "collision": {"clearance": float(CLEARANCE), "link_radius_max": float(LINK_RADIUS_MAX)},
        "motion": {k: float(v) for k, v in MOTION.items()},
        "calibration": {"min_poses": int(CALIBRATION["min_poses"]),
                        "max_camera_m": float(CALIBRATION["max_camera_m"]),
                        "max_tip_m": float(CALIBRATION["max_tip_m"])},
        "oracle": {k: float(v) for k, v in ORACLE.items()},
        "learning": _learning_doc(LEARNING),
    }


_ALLOWED_TOP_KEYS = frozenset({
    "gravity", "limits", "link_inertials", "link_radii", "tool", "gripper",
    "collision", "motion", "calibration", "oracle", "learning",
    "tau_scale", "joint_direction",
})
_ALLOWED_NESTED_KEYS = {
    "tool": frozenset({"xyz", "rpy"}),
    "gripper": frozenset(GRIPPER.keys()),
    "collision": frozenset({"clearance", "link_radius_max"}),
    "motion": frozenset(MOTION.keys()),
    "calibration": frozenset(CALIBRATION.keys()),
    "oracle": frozenset(ORACLE.keys()),
    "learning": frozenset(LEARNING.keys()),
}


def validate_config(cfg):
    """Strict schema and domain check for a `world.arm_config` document.

    Rejects unknown top-level or nested keys, non-finite numbers, inverted
    limits, invalid `joint_direction` (must be +1/-1), negative `tau_scale`,
    and invalid `link_radii`, `collision`, `link_inertials`, `gripper`, `motion`,
    `tool`, and `calibration` parameters.
    """
    if not isinstance(cfg, dict):
        raise ValueError("arm config must be a dict")
    unknown = set(cfg.keys()) - _ALLOWED_TOP_KEYS
    if unknown:
        raise ValueError("unknown arm config key(s): %s" % ", ".join(sorted(unknown)))
    for group, allowed in _ALLOWED_NESTED_KEYS.items():
        if group in cfg:
            sub = cfg[group]
            if not isinstance(sub, dict):
                raise ValueError("arm config '%s' must be a dict" % group)
            bad = set(sub.keys()) - allowed
            if bad:
                raise ValueError("unknown arm config %s key(s): %s" % (group, ", ".join(sorted(bad))))

    def _finite_float(val, label):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError("arm config %s must be a finite number" % label)
        f = float(val)
        if not np.isfinite(f):
            raise ValueError("arm config %s must be finite" % label)
        return f

    if "gravity" in cfg:
        g = _finite_float(cfg["gravity"], "gravity")
        if g < 0.0:
            raise ValueError("arm config gravity must be >= 0")
    if "limits" in cfg:
        lims = cfg["limits"]
        if not isinstance(lims, (list, tuple)) or len(lims) != DOF:
            raise ValueError("arm config limits must have %d pairs" % DOF)
        for j, pair in enumerate(lims):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError("arm config limits[%d] must be [lo, hi]" % j)
            lo = _finite_float(pair[0], "limits[%d][0]" % j)
            hi = _finite_float(pair[1], "limits[%d][1]" % j)
            if lo > hi:
                raise ValueError("arm config limits[%d] invalid: [%r, %r]" % (j, lo, hi))
    if "tau_scale" in cfg:
        validate_tau_scale(cfg["tau_scale"])
    if "joint_direction" in cfg:
        validate_joint_direction(cfg["joint_direction"])
    if "link_radii" in cfg:
        radii = cfg["link_radii"]
        if not isinstance(radii, (list, tuple)) or len(radii) != len(LINK_RADII):
            raise ValueError("arm config link_radii must have %d entries" % len(LINK_RADII))
        for idx, r in enumerate(radii):
            rv = _finite_float(r, "link_radii[%d]" % idx)
            if rv <= 0.0 or rv > 0.5:
                raise ValueError("arm config link_radii[%d] must be in (0, 0.5] m, got %r" % (idx, rv))
    if "collision" in cfg:
        col = cfg["collision"]
        if "clearance" in col:
            clr = _finite_float(col["clearance"], "collision.clearance")
            if clr < 0.0 or clr > 0.5:
                raise ValueError("arm config collision.clearance must be in [0, 0.5] m, got %r" % clr)
        if "link_radius_max" in col:
            lrm = _finite_float(col["link_radius_max"], "collision.link_radius_max")
            if lrm <= 0.0 or lrm > 3.0:
                raise ValueError("arm config collision.link_radius_max must be in (0, 3.0] m, got %r" % lrm)
    if "link_inertials" in cfg:
        inerts = cfg["link_inertials"]
        if not isinstance(inerts, (list, tuple)) or len(inerts) != len(LINK_INERTIALS):
            raise ValueError("arm config link_inertials must have %d entries" % len(LINK_INERTIALS))
        for idx, entry in enumerate(inerts):
            if not isinstance(entry, (list, tuple)) or len(entry) != 3:
                raise ValueError("arm config link_inertials[%d] must be [name, mass, [x,y,z]]" % idx)
            name, mass, com = entry
            if not isinstance(name, str) or not name.strip():
                raise ValueError("arm config link_inertials[%d] name must be a non-empty string" % idx)
            mv = _finite_float(mass, "link_inertials[%d].mass" % idx)
            if mv < 0.0 or mv > 50.0:
                raise ValueError("arm config link_inertials[%d].mass out of range [0, 50] kg" % idx)
            if not isinstance(com, (list, tuple)) or len(com) != 3:
                raise ValueError("arm config link_inertials[%d].com must have 3 coordinates" % idx)
            for c_i, cv in enumerate(com):
                _finite_float(cv, "link_inertials[%d].com[%d]" % (idx, c_i))
    if "tool" in cfg:
        tool = cfg["tool"]
        for key in ("xyz", "rpy"):
            if key in tool:
                vec = tool[key]
                if not isinstance(vec, (list, tuple)) or len(vec) != 3:
                    raise ValueError("arm config tool.%s must have 3 coordinates" % key)
                for c_i, cv in enumerate(vec):
                    _finite_float(cv, "tool.%s[%d]" % (key, c_i))
    if "gripper" in cfg:
        grip = cfg["gripper"]
        for k, v in grip.items():
            _finite_float(v, "gripper.%s" % k)
        if "rad_per_mm" in grip:
            rpm = _finite_float(grip["rad_per_mm"], "gripper.rad_per_mm")
            if rpm <= 0.0:
                raise ValueError("arm config gripper.rad_per_mm must be > 0, got %r" % rpm)
        if "motor7_open" in grip and "motor7_closed" in grip:
            if float(grip["motor7_open"]) <= float(grip["motor7_closed"]):
                raise ValueError("arm config gripper.motor7_open must be > motor7_closed")
    if "motion" in cfg:
        mot = cfg["motion"]
        pos_keys = (
            "peak_speed", "min_cruise_speed", "min_seconds", "max_seconds",
            "gripper_peak_speed", "default_hz", "max_joint_step", "ramp_s",
            "chain_line_samples", "chain_fillet_samples",
        )
        nonneg_keys = (
            "default_min_z", "sag_limit_rad", "tau_sag_scale", "vertical_sag_scale",
            "limit_tol", "corner_radius_rad",
        )
        for k, v in mot.items():
            fv = _finite_float(v, "motion.%s" % k)
            if k in pos_keys and fv <= 0.0:
                raise ValueError("arm config motion.%s must be > 0, got %r" % (k, fv))
            if k in nonneg_keys and fv < 0.0:
                raise ValueError("arm config motion.%s must be >= 0, got %r" % (k, fv))
        if "default_hz" in mot and not (5.0 <= float(mot["default_hz"]) <= 200.0):
            raise ValueError("arm config motion.default_hz must be in [5, 200]")
        if "max_joint_step" in mot and float(mot["max_joint_step"]) > 1.0:
            raise ValueError("arm config motion.max_joint_step must be <= 1.0 rad")
        if "min_seconds" in mot and "max_seconds" in mot:
            if float(mot["min_seconds"]) > float(mot["max_seconds"]):
                raise ValueError("arm config motion.min_seconds must be <= max_seconds")
    if "calibration" in cfg:
        cal = cfg["calibration"]
        if "min_poses" in cal:
            mp = _finite_float(cal["min_poses"], "calibration.min_poses")
            if mp < 4:
                raise ValueError("arm config calibration.min_poses must be >= 4")
        if "max_camera_m" in cal and _finite_float(cal["max_camera_m"], "calibration.max_camera_m") <= 0.0:
            raise ValueError("arm config calibration.max_camera_m must be > 0")
        if "max_tip_m" in cal and _finite_float(cal["max_tip_m"], "calibration.max_tip_m") <= 0.0:
            raise ValueError("arm config calibration.max_tip_m must be > 0")


def apply_config(cfg):
    """Override the physical-model + motion constants from a world.arm_config doc, and
    re-sync the modules that alias them (sweep/witness radii, planner gripper, traj/
    sweep motion). The seed is bit-identical to the defaults, so this is a no-op until
    the table is edited."""
    global LIMITS, LINK_INERTIALS, TOOL_XYZ, TOOL_RPY, GRAVITY, TAU_SCALE, JOINT_DIRECTION
    global LINK_RADII, CLEARANCE, LINK_RADIUS_MAX, GRIPPER, CHAIN, MOTION, CALIBRATION, ORACLE, LEARNING
    import sys
    validate_config(cfg)
    if "tau_scale" in cfg:
        TAU_SCALE = validate_tau_scale(cfg["tau_scale"])
    if "joint_direction" in cfg:
        JOINT_DIRECTION = validate_joint_direction(cfg["joint_direction"])
    if "limits" in cfg:
        LIMITS = np.asarray(cfg["limits"], dtype=float)
        CHAIN = tuple((n, x, r, a, float(lo), float(hi))
                      for (n, x, r, a, _lo, _hi), (lo, hi) in zip(CHAIN, cfg["limits"]))
    if "link_inertials" in cfg:
        LINK_INERTIALS = tuple((n, float(m), tuple(float(c) for c in com))
                               for n, m, com in cfg["link_inertials"])
    if "tool" in cfg:
        TOOL_XYZ = tuple(float(v) for v in cfg["tool"]["xyz"])
        TOOL_RPY = tuple(float(v) for v in cfg["tool"]["rpy"])
    if "gravity" in cfg:
        GRAVITY = float(cfg["gravity"])
    if "link_radii" in cfg:
        LINK_RADII = tuple(float(v) for v in cfg["link_radii"])
    if "collision" in cfg:
        CLEARANCE = float(cfg["collision"]["clearance"])
        LINK_RADIUS_MAX = float(cfg["collision"]["link_radius_max"])
    if "gripper" in cfg:
        GRIPPER = {k: float(v) for k, v in cfg["gripper"].items()}
    if "motion" in cfg:
        MOTION = {**MOTION, **{k: float(v) for k, v in cfg["motion"].items()}}
    if "calibration" in cfg:
        CALIBRATION = {"min_poses": int(cfg["calibration"]["min_poses"]),
                       "max_camera_m": float(cfg["calibration"]["max_camera_m"]),
                       "max_tip_m": float(cfg["calibration"]["max_tip_m"])}
    if "oracle" in cfg:
        ORACLE = {k: float(v) for k, v in cfg["oracle"].items()}
    if "learning" in cfg:
        LEARNING = _learning_doc(cfg["learning"])
    # Re-sync aliases bound at import time in already-loaded consumers.
    for name in ("sweep", "witness"):
        mod = sys.modules.get(name)
        if mod is not None:
            if hasattr(mod, "RADII"):
                mod.RADII = LINK_RADII
            if hasattr(mod, "LINK_RADII"):
                mod.LINK_RADII = LINK_RADII
            if hasattr(mod, "CLEARANCE"):
                mod.CLEARANCE = CLEARANCE
            if hasattr(mod, "LINK_RADIUS_MAX"):
                mod.LINK_RADIUS_MAX = LINK_RADIUS_MAX
    mod = sys.modules.get("plan_to_target")
    if mod is not None and hasattr(mod, "MOTOR7_OPEN"):
        mod.MOTOR7_OPEN = GRIPPER["motor7_open"]
        mod.MOTOR7_CLOSED = GRIPPER["motor7_closed"]
        mod.MOTOR7_HALF = (GRIPPER["motor7_open"] + GRIPPER["motor7_closed"]) / 2.0
        mod.GRIPPER_RAD_PER_MM = GRIPPER["rad_per_mm"]
        mod.GRIPPER_MAX_WIDTH_MM = (GRIPPER["motor7_open"] - GRIPPER["motor7_closed"]) / GRIPPER["rad_per_mm"]
        if hasattr(mod, "DEFAULT_MIN_Z"):
            mod.DEFAULT_MIN_Z = MOTION["default_min_z"]
    # Motion tuning aliases (traj/sweep). Their default-arg functions resolve these
    # globals at call time, so re-syncing here propagates a table edit.
    for name, keys in (
        ("traj", {"MAX_JOINT_STEP": "max_joint_step", "LIMIT_TOL": "limit_tol", "RAMP_S": "ramp_s",
                  "DEFAULT_HZ": "default_hz", "CORNER_RADIUS_RAD": "corner_radius_rad"}),
        ("sweep", {"DEFAULT_MIN_Z": "default_min_z", "PEAK_SPEED": "peak_speed",
                   "MIN_CRUISE_SPEED": "min_cruise_speed", "MIN_SECONDS": "min_seconds",
                   "MAX_SECONDS": "max_seconds", "GRIPPER_PEAK_SPEED": "gripper_peak_speed",
                   "SAG_LIMIT_RAD": "sag_limit_rad", "TAU_SAG_SCALE": "tau_sag_scale",
                   "VERTICAL_SAG_SCALE": "vertical_sag_scale"}),
    ):
        mod = sys.modules.get(name)
        if mod is not None:
            for attr, key in keys.items():
                if hasattr(mod, attr):
                    setattr(mod, attr, MOTION[key])
    # Chain sample counts are ints at the use sites (range densities).
    traj_mod = sys.modules.get("traj")
    if traj_mod is not None:
        if hasattr(traj_mod, "CHAIN_LINE_SAMPLES"):
            traj_mod.CHAIN_LINE_SAMPLES = int(MOTION["chain_line_samples"])
        if hasattr(traj_mod, "CHAIN_FILLET_SAMPLES"):
            traj_mod.CHAIN_FILLET_SAMPLES = int(MOTION["chain_fillet_samples"])
    ext = sys.modules.get("extrinsics")
    if ext is not None:
        if hasattr(ext, "MIN_POSES"):
            ext.MIN_POSES = CALIBRATION["min_poses"]
        if hasattr(ext, "MAX_CAMERA_M"):
            ext.MAX_CAMERA_M = CALIBRATION["max_camera_m"]
        if hasattr(ext, "MAX_TIP_M"):
            ext.MAX_TIP_M = CALIBRATION["max_tip_m"]
    orc = sys.modules.get("oracle")
    if orc is not None:
        for attr, key in (
            ("PIXEL_ERROR_MM", "pixel_error_mm"), ("TIP_ERROR_MM", "tip_error_mm"),
            ("HOLD_ERROR_RAD", "hold_error_rad"), ("WITNESS_DRIFT_PX", "witness_drift_px"),
            ("WITNESS_SCALE_TOL", "witness_scale_tol"), ("SAG_CORRELATION", "sag_correlation"),
            ("TIP_VECTOR_COHERENCE", "tip_vector_coherence"),
            ("ZERO_BIAS_SPREAD_RAD", "zero_bias_spread_rad"), ("REACH_FRACTION", "reach_fraction"),
            ("PLACEMENT_XY_MM", "placement_xy_mm"), ("PLACEMENT_Z_TOL_MM", "placement_z_tol_mm"),
            ("IK_RESIDUAL_MM", "ik_residual_mm"),
        ):
            if hasattr(orc, attr):
                setattr(orc, attr, ORACLE[key])
    ident = sys.modules.get("identify")
    if ident is not None:
        for attr, key in (
            ("RIG_MAX_AGE_DAYS", "rig_max_age_days"), ("TAG_GROWTH_PX", "tag_growth_px"),
            ("EWMA_ALPHA", "ewma_alpha"), ("MARKER_MIN_USABLE", "marker_min_usable"),
            ("MARKER_SPREAD_MAX_MM", "marker_spread_max_mm"), ("HOLDOUT_MAX_PX", "holdout_max_px"),
            ("TAG_PRIOR_DEPTH", "tag_prior_depth"), ("SAG_MIN_HOLDS", "sag_min_holds"),
            ("SAG_HUBER_RAD", "sag_huber_rad"), ("SAG_VALIDATE_MAX_MRAD", "sag_validate_max_mrad"),
            ("SAG_VALIDATE_RATIO", "sag_validate_ratio"), ("SAG_SPAN_RADIUS_M", "sag_span_radius_m"),
            ("SAG_SPAN_HEIGHT_M", "sag_span_height_m"), ("ACCURACY_MIN_N", "accuracy_min_n"),
            ("ACCURACY_SECTORS", "accuracy_sectors"), ("COVERAGE_MAX_POSES", "coverage_max_poses"),
            ("COVERAGE_HOLD_S", "coverage_hold_s"),
            ("COVERAGE_PERTURBATIONS", "coverage_perturbations"),
            ("COVERAGE_MAX_REACH_M", "coverage_max_reach_m"),
        ):
            if hasattr(ident, attr):
                setattr(ident, attr, LEARNING[key])
        if hasattr(ident, "ACCURACY_RADIUS_EDGES"):
            ident.ACCURACY_RADIUS_EDGES = tuple(LEARNING["accuracy_radius_edges"])
        if hasattr(ident, "ACCURACY_HEIGHT_EDGES"):
            ident.ACCURACY_HEIGHT_EDGES = tuple(LEARNING["accuracy_height_edges"])
