"""Shared options, Pinocchio FK/gravity helpers, orientation/staging, and twist/refusal utilities."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pinocchio as pin

from reBotArm_control_py.dynamics import compute_generalized_gravity

import b601_ik
import sweep
from sweep import DEFAULT_MIN_Z
import traj


MOTOR7_OPEN = b601_ik.GRIPPER["motor7_open"]
MOTOR7_CLOSED = b601_ik.GRIPPER["motor7_closed"]
# Via points per marker: intermediate tip points the trajectory passes through
# without stopping on the way to that marker (traj.chain_series).
MAX_VIAS = 5
# Halfway between open and closed: a reference angle kept in the sequence
# provenance. The odd-marker close itself defaults to grasp_q, not this.
MOTOR7_HALF = (MOTOR7_OPEN + MOTOR7_CLOSED) / 2.0
# Jaw travel <-> motor angle: the URDF does not model the pinion (it builds the
# fingers as prismatic joints). The reference docs' initial value is ~0.412
# rad/cm, linear from the measured closed stop. UNCALIBRATED -- measure once
# with a ruler before trusting millimetres on hardware
# (references/demo-validation-pi-zero.md).
GRIPPER_RAD_PER_MM = b601_ik.GRIPPER["rad_per_mm"]
GRIPPER_MAX_WIDTH_MM = (MOTOR7_OPEN - MOTOR7_CLOSED) / GRIPPER_RAD_PER_MM
TOOL_AXES = {
    "x+": (0, 1.0), "x-": (0, -1.0),
    "y+": (1, 1.0), "y-": (1, -1.0),
    "z+": (2, 1.0), "z-": (2, -1.0),
}


class PlanError(Exception):
    """The target cannot be planned; the message is meant for the operator."""


@dataclass
class Options:
    # Resolved at instantiation so a world.arm_config edit propagates (the
    # motion group's default_hz; a def-time default would freeze the import value).
    hz: float = field(default_factory=lambda: traj.DEFAULT_HZ)
    approach: float = 0.06
    approach_s: float = 3.0
    slide_s: float = 1.5
    grasp_q: float = 2.0
    # Jaw opening to close to, in mm, converted through GRIPPER_RAD_PER_MM.
    # When set it overrides grasp_q, the close angle shared by the pick and the
    # sequence's odd markers; None keeps that default.
    close_width_mm: float | None = None
    open_q: float = field(default_factory=lambda: MOTOR7_OPEN)
    grasp_s: float = 1.2
    hold_s: float = 0.6
    lift: float = 0.10
    lift_s: float = 1.5
    return_s: float = 3.0
    # Hover instead of pick: go to `hover_m` above the target and stop there (and
    # come back, because the board ends every move where it began). A tap that
    # only marks a place on the table wants this, not a grasp sequence.
    hover: bool = False
    hover_m: float = field(default_factory=lambda: sweep.DEFAULT_MIN_Z)
    # Where the tool tip sits below `gripper_end`, in metres. The planner aims the
    # *frame*; the tip is this far along the tool axis, so the flange has to be
    # lifted by it for the tip to reach the requested height. Fixed mode can take
    # this from the rig; handheld has only a typed number.
    tip_m: float = 0.0
    tool_axis: str = "current"
    entry: str = "auto"
    yaw: float = 0.0
    payload: float = 0.0
    # The lowest z the planner accepts for a target point. The default is the
    # default hover height: the tip must not sit closer to the table than a tap.
    min_z: float = field(default_factory=lambda: sweep.DEFAULT_MIN_Z)
    max_z: float = 0.95
    max_reach: float = 0.75
    no_return: bool = False
    unpark_j2: float = 0.0
    unpark_j3: float = 8.0
    unpark_s: float = 2.0
    ik_pos_tol: float = 0.002
    ik_angle_tol: float = 0.5
    urdf: str = ""
    quiet: bool = False
    extra: dict = field(default_factory=dict)
    # Sag compensation context (§7.3b): the gains the trajectory will be played
    # at, and where the keyed learned map lives. Empty calib_dir = model only.
    kp_spec: str = sweep.KP_DEFAULT
    calib_dir: str = ""


def _arm_joint_indices(model):
    """Resolve configuration (idx_q) and velocity/torque (idx_v) indices by URDF joint name."""
    idx_q, idx_v = [], []
    for name in b601_ik.JOINT_NAMES:
        jid = model.getJointId(name)
        if jid == 0 or jid >= model.njoints:
            raise PlanError("URDF model is missing expected arm joint %r" % (name,))
        joint = model.joints[jid]
        idx_q.append(int(joint.idx_q))
        idx_v.append(int(joint.idx_v))
    return idx_q, idx_v


def _pack_arm_q(model, q_arm, idx_q=None):
    """Populate a neutral Pinocchio configuration vector with six arm joint angles."""
    q = pin.neutral(model).copy()
    if idx_q is None:
        idx_q, _ = _arm_joint_indices(model)
    for k, q_idx in enumerate(idx_q):
        q[q_idx] = float(q_arm[k])
    return q


def _fk_with_data(model, data, frame_id, q):
    """Forward kinematics reusing a pre-allocated Pinocchio Data workspace."""
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    oMf = data.oMf[frame_id]
    return oMf.translation.copy(), oMf.rotation.copy(), oMf.homogeneous.copy()


def _gravity_with_data(model, dyn_data, q_motor_arm, idx_q, idx_v):
    """Generalized gravity in motor coordinates using a reusable dynamics Data workspace.

    Applies work-preserving per-joint direction `s` and scale `alpha`:
        q_model = s * q_motor,   tau_ff = s * alpha * g(q_model)
    """
    s = np.asarray(b601_ik.JOINT_DIRECTION, dtype=float)
    alpha = np.asarray(b601_ik.TAU_SCALE, dtype=float)
    q_model = _pack_arm_q(model, s * np.asarray(q_motor_arm, dtype=float), idx_q)
    gravity = compute_generalized_gravity(model=model, q=q_model, data=dyn_data)
    g_arm = np.array([float(gravity[v_idx]) for v_idx in idx_v], dtype=float)
    return s * alpha * g_arm


def compensate_waypoints(waypoints, options, model, n_arm, lower, upper, dyn_data=None,
                         vertical_entry=False):
    """The emission pass: command the sag offset on every waypoint (§7.3b).

    The controller has no integral term, so a loaded joint rests below its
    command; with gravity torque feedforward `tau` active, cold-start position
    compensation uses `TAU_SAG_SCALE` (or `VERTICAL_SAG_SCALE` on gravity-
    assisted vertical descents) plus any residual map fitted under the same
    `with_tau` and `dynamics_key`. Additive sag is C2-tapered to zero at the
    mechanical park fold (`park_sag_taper`) and C2-soft-clamped inside joint
    limits so neither parked holds nor joint-limit exits introduce errors or
    jerk spikes.
    """
    compensate = sweep.sag_compensator(options.kp_spec, options.calib_dir,
                                       with_tau=True, vertical_entry=vertical_entry)
    if dyn_data is None:
        dyn_data = model.createData()
    idx_q, idx_v = _arm_joint_indices(model)
    out = []
    for wp in waypoints:
        raw_q = np.asarray(wp["q"][:n_arm], dtype=float)
        aimed = compensate(raw_q)
        park_w = sweep.park_sag_taper(raw_q)
        tapered = raw_q + (aimed - raw_q) * park_w
        cmd = sweep.soft_clamp_sag(raw_q, tapered, lower[:n_arm], upper[:n_arm])
        tau_arm = _gravity_with_data(model, dyn_data, cmd, idx_q, idx_v)
        out.append(traj.waypoint(wp["t"], list(cmd) + [float(wp["q"][n_arm])],
                                 [float(v) for v in tau_arm] + [0.0]))
    return out


def rotz(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def roty(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rotx(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def marker_orientation(R0, axis, radial_yaw_deg, yaw_deg, delta):
    """Build marker orientation at pitch delta `delta`.

    For top-down (`x+`), apply radial pitch tilt in the arm's vertical plane
    first and then roll the wrist (`j6`) around `tool +X` by
    `-(yaw_deg - radial_yaw_deg)`, preserving full reachability and `j5 ~ 0`
    for any ±90 deg narrow-side jaw alignment.
    """
    if axis == "x+":
        R_radial = work_orientation(R0, axis, radial_yaw_deg)
        R_tilted = R_radial if abs(delta) < 1e-9 else (R_radial @ roty(delta))
        yaw_delta = yaw_deg - radial_yaw_deg
        return R_tilted if abs(yaw_delta) < 1e-9 else (R_tilted @ rotx(-yaw_delta))
    R_nom = work_orientation(R0, axis, yaw_deg)
    return R_nom if abs(delta) < 1e-9 else (R_nom @ roty(delta))


def pitch_deltas(axis):
    """Automatic pitch-delta candidates (degrees around tool +y) tried in order:
    nominal first (0 deg), then progressively wider pitch up to 30 deg downward
    for horizontal ('z-') or down to 60 deg for top-down ('x+')."""
    if axis == "z-":
        return (0.0, 10.0, 20.0, 30.0)
    if axis == "x+":
        return (0.0, -10.0, -20.0, -30.0)
    return (0.0,)


def nominal_pitch_deg(axis):
    return 90.0 if axis == "x+" else 0.0


def rotation_between(a, b):
    """Smallest rotation taking unit vector `a` onto unit vector `b`."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    cross = np.cross(a, b)
    sine = float(np.linalg.norm(cross))
    cosine = float(np.clip(a @ b, -1.0, 1.0))
    if sine < 1e-9:
        if cosine > 0:
            return np.eye(3)
        # 180 deg: any axis perpendicular to `a` works; -I is not a rotation.
        helper = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, helper)
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    axis = cross / sine
    skew = np.array([[0.0, -axis[2], axis[1]],
                     [axis[2], 0.0, -axis[0]],
                     [-axis[1], axis[0], 0.0]])
    angle = math.atan2(sine, cosine)
    return np.eye(3) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)


def work_orientation(R0, tool_axis, yaw_deg):
    """Rotate the start orientation so `tool_axis` points down, then yaw about base z."""
    if tool_axis == "current":
        return R0.copy()
    index, sign = TOOL_AXES[tool_axis]
    local = np.zeros(3)
    local[index] = sign
    approach = R0 @ local
    aligned = rotation_between(approach, np.array([0.0, 0.0, -1.0])) @ R0
    return rotz(yaw_deg) @ aligned


def validate_ik_tolerances(options: Options) -> None:
    """Enforce bounded positive IK tolerances (0 < ik_pos_tol <= 0.015 m, 0 < ik_angle_tol <= 5.0 deg)."""
    for name, val, hi, unit in (
        ("ik_pos_tol", options.ik_pos_tol, 0.015, "m"),
        ("ik_angle_tol", options.ik_angle_tol, 5.0, "deg"),
    ):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise PlanError("%s must be a finite number" % name)
        fv = float(val)
        if not math.isfinite(fv) or fv <= 0.0 or fv > hi:
            raise PlanError("%s must be finite in (0, %g] %s, got %r" % (name, hi, unit, val))


def blend_rotation(a, b, fraction):
    """Rotate from `a` towards `b` by `fraction` of the shortest arc (singularity-free at pi)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = a.T @ b
    angle = float(np.arccos(np.clip((np.trace(m) - 1.0) / 2.0, -1.0, 1.0)))
    if angle < 1e-9:
        return a.copy()
    skew_vec = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]], dtype=float)
    if abs(math.pi - angle) < 1e-4 or float(np.linalg.norm(skew_vec)) < 1e-7:
        sym = 0.5 * (m + m.T)
        eigvals, eigvecs = np.linalg.eigh(sym)
        axis = eigvecs[:, int(np.argmax(eigvals))]
        axis_norm = float(np.linalg.norm(axis))
        axis = np.array([1.0, 0.0, 0.0], dtype=float) if axis_norm < 1e-12 else (axis / axis_norm)
        if float(skew_vec @ axis) < 0.0:
            axis = -axis
    else:
        axis = skew_vec / (2.0 * math.sin(angle))
    skew = np.array([[0.0, -axis[2], axis[1]],
                     [axis[2], 0.0, -axis[0]],
                     [-axis[1], axis[0], 0.0]])
    step = angle * float(fraction)
    return a @ (np.eye(3) + math.sin(step) * skew + (1.0 - math.cos(step)) * (skew @ skew))


def stage_in_front(point, approach):
    """The staging point `approach` metres in front of a target: back along the
    horizontal base->target direction, at the target's own height. The gripper
    slides forward from here into the target instead of descending onto it.
    Shared by the single-tap pick and the odd markers of a sequence."""
    radius = float(np.linalg.norm(point[:2]))
    if radius <= approach:
        raise PlanError("target is %.3f m from the base axis, inside the %.0f mm approach "
                        "standoff: no room to stage in front of it"
                        % (radius, approach * 1000))
    return point - np.array([point[0], point[1], 0.0]) * (approach / radius)


def resolve_entry(entry, axis):
    """Resolve 'auto'/'front'/'vertical': top-down ('x+') defaults to vertical descend."""
    value = str(entry or "auto")
    if value == "auto":
        return "vertical" if axis == "x+" else "front"
    if value in ("front", "vertical"):
        return value
    raise PlanError("entry must be 'auto', 'front', or 'vertical', got %r" % (value,))


def stage_above(point, approach, max_z):
    """The staging point `approach` metres directly above a target for vertical descend."""
    staged = point + np.array([0.0, 0.0, float(approach)])
    if float(staged[2]) > float(max_z) + 1e-9:
        raise PlanError("vertical staging z %.3f m is above --max-z %.3f"
                        % (float(staged[2]), float(max_z)))
    return staged


MARKER_ACTIONS = ("grasp", "release", "press", "slide_to", "hover", "keep", "twist")

TWIST_DEFAULT_DEG = 360.0
TWIST_MIN_ABS_DEG = 5.0
TWIST_MAX_ABS_DEG = 1440.0
TWIST_DEFAULT_STEP_DEG = 150.0
TWIST_MIN_STEP_DEG = 15.0
TWIST_MAX_STEP_DEG = 180.0
TWIST_MIN_LIFT_MM = -20.0
TWIST_MAX_LIFT_MM = 40.0
TWIST_DEFAULT_REWIND_LIFT_MM = 30.0
TWIST_MAX_REWIND_LIFT_MM = 80.0
TWIST_MIN_OPEN_WIDTH_MM = 10.0
TWIST_MAX_OPEN_WIDTH_MM = 120.0
TWIST_MAX_PROBE_LIFT_MM = 35.0


def resolve_twist_params(target_meta, index_1based):
    """Validate and resolve twist parameters for a `twist` marker."""
    meta = target_meta if isinstance(target_meta, dict) else {}
    raw_deg = meta.get("twist_deg")
    if raw_deg is None:
        twist_deg = TWIST_DEFAULT_DEG
    else:
        if isinstance(raw_deg, bool) or not isinstance(raw_deg, (int, float)):
            raise PlanError("marker %d: twist_deg must be a finite number" % index_1based)
        twist_deg = float(raw_deg)
        if not math.isfinite(twist_deg) or not (TWIST_MIN_ABS_DEG <= abs(twist_deg) <= TWIST_MAX_ABS_DEG):
            raise PlanError("marker %d: |twist_deg| must be in [%.0f, %.0f] deg, got %r"
                            % (index_1based, TWIST_MIN_ABS_DEG, TWIST_MAX_ABS_DEG, raw_deg))

    raw_step = meta.get("twist_step_deg")
    if raw_step is None:
        step_deg = TWIST_DEFAULT_STEP_DEG
    else:
        if isinstance(raw_step, bool) or not isinstance(raw_step, (int, float)):
            raise PlanError("marker %d: twist_step_deg must be a finite number" % index_1based)
        step_deg = float(raw_step)
        if not math.isfinite(step_deg) or not (TWIST_MIN_STEP_DEG <= step_deg <= TWIST_MAX_STEP_DEG):
            raise PlanError("marker %d: twist_step_deg must be in [%.0f, %.0f] deg, got %r"
                            % (index_1based, TWIST_MIN_STEP_DEG, TWIST_MAX_STEP_DEG, raw_step))

    raw_lift = meta.get("twist_lift_mm")
    if raw_lift is None:
        lift_mm = 0.0
    else:
        if isinstance(raw_lift, bool) or not isinstance(raw_lift, (int, float)):
            raise PlanError("marker %d: twist_lift_mm must be a finite number" % index_1based)
        lift_mm = float(raw_lift)
        if not math.isfinite(lift_mm) or not (TWIST_MIN_LIFT_MM <= lift_mm <= TWIST_MAX_LIFT_MM):
            raise PlanError("marker %d: twist_lift_mm must be in [%.0f, %.0f] mm, got %r"
                            % (index_1based, TWIST_MIN_LIFT_MM, TWIST_MAX_LIFT_MM, raw_lift))

    raw_rlift = meta.get("twist_rewind_lift_mm")
    if raw_rlift is None:
        rewind_lift_mm = TWIST_DEFAULT_REWIND_LIFT_MM
    else:
        if isinstance(raw_rlift, bool) or not isinstance(raw_rlift, (int, float)):
            raise PlanError("marker %d: twist_rewind_lift_mm must be a finite number" % index_1based)
        rewind_lift_mm = float(raw_rlift)
        if not math.isfinite(rewind_lift_mm) or not (0.0 <= rewind_lift_mm <= TWIST_MAX_REWIND_LIFT_MM):
            raise PlanError("marker %d: twist_rewind_lift_mm must be in [0, %.0f] mm, got %r"
                            % (index_1based, TWIST_MAX_REWIND_LIFT_MM, raw_rlift))

    raw_ow = meta.get("twist_open_width_mm")
    if raw_ow is None:
        open_width_mm = None
    else:
        if isinstance(raw_ow, bool) or not isinstance(raw_ow, (int, float)):
            raise PlanError("marker %d: twist_open_width_mm must be a finite number" % index_1based)
        open_width_mm = float(raw_ow)
        if not math.isfinite(open_width_mm) or not (TWIST_MIN_OPEN_WIDTH_MM <= open_width_mm <= TWIST_MAX_OPEN_WIDTH_MM):
            raise PlanError("marker %d: twist_open_width_mm must be in [%.0f, %.0f] mm, got %r"
                            % (index_1based, TWIST_MIN_OPEN_WIDTH_MM, TWIST_MAX_OPEN_WIDTH_MM, raw_ow))

    raw_plift = meta.get("twist_probe_lift_mm")
    if raw_plift is None:
        probe_lift_mm = 0.0
    else:
        if isinstance(raw_plift, bool) or not isinstance(raw_plift, (int, float)):
            raise PlanError("marker %d: twist_probe_lift_mm must be a finite number" % index_1based)
        probe_lift_mm = float(raw_plift)
        if not math.isfinite(probe_lift_mm) or not (0.0 <= probe_lift_mm <= TWIST_MAX_PROBE_LIFT_MM):
            raise PlanError("marker %d: twist_probe_lift_mm must be in [0, %.0f] mm, got %r"
                            % (index_1based, TWIST_MAX_PROBE_LIFT_MM, raw_plift))

    raw_rel = meta.get("twist_release")
    if raw_rel is None:
        release = True
    elif isinstance(raw_rel, bool):
        release = raw_rel
    else:
        raise PlanError("marker %d: twist_release must be a boolean" % index_1based)

    n_turns = max(1, int(math.ceil(abs(twist_deg) / step_deg)))
    step_rad = math.radians(twist_deg) / float(n_turns)
    return {
        "twist_deg": twist_deg,
        "twist_step_deg": step_deg,
        "twist_lift_mm": lift_mm,
        "twist_rewind_lift_mm": rewind_lift_mm,
        "twist_open_width_mm": open_width_mm,
        "twist_probe_lift_mm": probe_lift_mm,
        "twist_release": release,
        "n_turns": n_turns,
        "step_rad": step_rad,
    }


def resolve_marker_action(raw_action, index_1based):
    """Resolve optional per-marker `action`; defaults to odd=grasp, even=release."""
    if raw_action is None or raw_action == "":
        return "grasp" if index_1based % 2 == 1 else "release"
    action = str(raw_action).strip().lower()
    if action not in MARKER_ACTIONS:
        raise PlanError("marker %d: action must be one of %s, got %r"
                        % (index_1based, ", ".join(MARKER_ACTIONS), raw_action))
    return action


def wrap_yaw_near(yaw_deg, ref_deg, period_deg=180.0):
    """Wrap `yaw_deg` modulo `period_deg` to the branch nearest `ref_deg`."""
    half = 0.5 * float(period_deg)
    delta = ((float(yaw_deg) - float(ref_deg) + half) % float(period_deg)) - half
    return float(ref_deg) + delta


def resolve_marker_yaw(target_meta, radial_yaw_deg, action, index_1based):
    """Resolve optional per-marker `yaw_deg` (with 180 deg parallel-jaw symmetry)."""
    raw_yaw = target_meta.get("yaw_deg") if isinstance(target_meta, dict) else None
    if raw_yaw is None:
        return radial_yaw_deg
    if isinstance(raw_yaw, bool) or not isinstance(raw_yaw, (int, float)):
        raise PlanError("marker %d: yaw_deg must be a finite number" % index_1based)
    yaw_val = float(raw_yaw)
    if not math.isfinite(yaw_val):
        raise PlanError("marker %d: yaw_deg must be finite" % index_1based)
    raw_sym = target_meta.get("yaw_symmetric") if isinstance(target_meta, dict) else None
    symmetric = (action in ("grasp", "release", "press")) if raw_sym is None else bool(raw_sym)
    return wrap_yaw_near(yaw_val, radial_yaw_deg, 180.0 if symmetric else 360.0)


def close_angle_for_width(width_mm, default, label="close_width_mm"):
    """Convert an optional jaw width in mm to a motor-7 angle."""
    if width_mm is None:
        return default
    if isinstance(width_mm, bool) or not isinstance(width_mm, (int, float)):
        raise PlanError("%s must be a number in mm" % label)
    width = float(width_mm)
    if not math.isfinite(width) or not 0.0 <= width <= GRIPPER_MAX_WIDTH_MM:
        raise PlanError("%s %.1f is outside the jaw stroke [0, %.1f] mm"
                        % (label, width, GRIPPER_MAX_WIDTH_MM))
    return MOTOR7_CLOSED + width * GRIPPER_RAD_PER_MM


def close_angle(options, default):
    """The motor-7 close target: `close_width_mm` converted through the pinion
    initial value when set, else the caller's angle default (grasp_q, shared
    by the pick and the sequence's odd markers)."""
    return close_angle_for_width(options.close_width_mm, default, "close_width_mm")


def posture(dump):
    """Validate a `rebot-edge dump` payload and split it into arm and gripper."""
    ids = [int(i) for i in dump["ids"]]
    q = [float(v) for v in dump["q"]]
    if ids[:6] != [1, 2, 3, 4, 5, 6]:
        raise PlanError("expected motor ids 1..6 first, got %s" % (ids,))
    if len(q) < 6:
        raise PlanError("expected at least 6 joint angles, got %d" % len(q))
    q_arm = np.array(q[:6], dtype=float)
    gripper = float(q[6]) if len(q) >= 7 else float(MOTOR7_CLOSED)
    if not np.all(np.isfinite(q_arm)) or not math.isfinite(gripper):
        raise PlanError("start pose contains non-finite joint angles")
    return q_arm, gripper


def clamp_start_pose_strict(q_start, lower, upper, *, max_excursion: float = 0.02):
    """Allow <= 20 mrad park sag outside limits; refuse larger encoder/zeroing faults."""
    q_arr = np.asarray(q_start, dtype=float).reshape(6)
    if not np.all(np.isfinite(q_arr)):
        raise PlanError("start pose contains non-finite joint angles")
    excursions = np.maximum(lower - q_arr, q_arr - upper)
    worst = float(np.max(excursions))
    if worst > max_excursion:
        j = int(np.argmax(excursions))
        raise PlanError(
            "start pose motor %d (%.4f rad) outside joint limits [%.3f, %.3f] by %.1f mrad (max %.0f mrad)"
            % (j + 1, q_arr[j], float(lower[j]), float(upper[j]), 1000.0 * worst, 1000.0 * max_excursion)
        )
    return np.clip(q_arr, lower, upper)


def validate_workspace_bounds(options):
    """Validate finite non-negative min_z <= max_z and positive max_reach."""
    min_z = float(options.min_z)
    max_z = float(options.max_z)
    max_reach = float(options.max_reach)
    if not math.isfinite(min_z) or min_z < 0.0:
        raise PlanError("min_z must be finite and >= 0, got %r" % (options.min_z,))
    if not math.isfinite(max_z) or max_z < min_z:
        raise PlanError("max_z must be finite and >= min_z (%.4f), got %r" % (min_z, options.max_z))
    if not math.isfinite(max_reach) or max_reach <= 0.0:
        raise PlanError("max_reach must be finite and > 0, got %r" % (options.max_reach,))
    return min_z, max_z, max_reach


def validate_target_meta(target):
    if target.get("format") != "rebot-target":
        raise PlanError("not a rebot-target file (found %r)" % (target.get("format"),))
    point = target.get("point")
    if not isinstance(point, list) or len(point) != 3:
        raise PlanError("target 'point' must be [x, y, z]")
    try:
        arr = np.array([float(v) for v in point], dtype=float)
    except (TypeError, ValueError) as error:
        raise PlanError("target 'point' must be numeric [x, y, z]") from error
    if not np.all(np.isfinite(arr)):
        raise PlanError("target 'point' contains non-finite coordinates")
    return arr


def target_hover(target, default):
    """The surface offset a CLI caller asked for; zero for a tip-point gateway target."""
    value = target.get("hover_m")
    if value is None:
        value = default
    try:
        hover = float(value)
    except (TypeError, ValueError) as error:
        raise PlanError("target 'hover_m' must be a number in metres") from error
    if not math.isfinite(hover) or hover < 0:
        raise PlanError("target 'hover_m' must be finite and >= 0")
    return hover


def target_tip_offset(target, default):
    """How far the flange sits above the tip, in metres."""
    value = target.get("tip_offset_m")
    if value is None:
        value = default
    try:
        offset = float(value)
    except (TypeError, ValueError) as error:
        raise PlanError("target 'tip_offset_m' must be a number in metres") from error
    if not math.isfinite(offset) or offset < 0:
        raise PlanError("target 'tip_offset_m' must be finite and >= 0")
    return offset


def inspect_frame(R0, p0):
    print("end-effector at the dumped pose: [%+.4f %+.4f %+.4f] m" % tuple(p0))
    print("orientation, per local axis:")
    for name, (index, sign) in TOOL_AXES.items():
        axis = R0 @ (np.eye(3)[index] * sign)
        angle = math.degrees(math.acos(max(-1.0, min(1.0, axis @ np.array([0.0, 0.0, -1.0])))))
        print("  %-3s -> [%+.3f %+.3f %+.3f] in base, %5.1f deg from straight down"
              % (name, axis[0], axis[1], axis[2], angle))
    print("\npick the axis that points at the table as --tool-axis, then replan")


INNER_HORIZONTAL_WARN_RADIUS_M = sweep.INNER_HORIZONTAL_WARN_RADIUS_M
INNER_HORIZONTAL_WARN_PITCH_DEG = sweep.INNER_HORIZONTAL_WARN_PITCH_DEG
_inner_horizontal_pitch_warning = sweep.inner_horizontal_pitch_warning


def _ik_refusal_advice(ik_to_fn, n_arm, tip_point, tip_offset_m, R0, requested_axis,
                       requested_yaw, approach, min_z, max_z, max_reach,
                       seed, fallback_seed, worst):
    """Self-verified IK refusal advice (mirrors rebot_kinematics::Planner::ik_refusal_advice)."""
    tip = np.asarray(tip_point, dtype=float)
    flange = tip + np.array([0.0, 0.0, float(tip_offset_m)])

    def _stage_for(tp, vertical):
        if float(approach) <= 1e-6:
            return None
        if vertical:
            if float(tp[2]) + float(approach) > float(max_z):
                return None
            return tp + np.array([0.0, 0.0, float(approach) + float(tip_offset_m)])
        rad = math.hypot(float(tp[0]), float(tp[1]))
        if rad <= float(approach):
            return None
        scale = (rad - float(approach)) / rad
        return np.array([float(tp[0]) * scale, float(tp[1]) * scale,
                         float(tp[2]) + float(tip_offset_m)])

    def _probe(place_p, stage_p, vertical, rot_m):
        saved_worst = dict(worst)
        try:
            try:
                tq = ik_to_fn(place_p, rot_m, seed, "advice")
            except PlanError:
                tq = ik_to_fn(place_p, rot_m, fallback_seed, "advice")
            if not sweep.pose_safe(tq[:n_arm]):
                return False
            if stage_p is not None:
                sseed = tq if vertical else seed
                try:
                    sq = ik_to_fn(stage_p, rot_m, sseed, "advice_stage")
                except PlanError:
                    sq = ik_to_fn(stage_p, rot_m, fallback_seed, "advice_stage")
                if not sweep.pose_safe(sq[:n_arm]):
                    return False
            return True
        except PlanError:
            return False
        finally:
            worst.clear()
            worst.update(saved_worst)

    # 1. Alternate tool axis (z- <-> x+)
    alt_axis = "z-" if requested_axis == "x+" else "x+"
    alt_vert = (alt_axis == "x+")
    alt_yaw = math.degrees(math.atan2(float(tip[1]), float(tip[0])))
    R_alt_nom = work_orientation(R0, alt_axis, alt_yaw)
    alt_stage = _stage_for(tip, alt_vert)
    for delta in pitch_deltas(alt_axis):
        R_try = R_alt_nom if abs(delta) < 1e-9 else (R_alt_nom @ roty(delta))
        if _probe(flange, alt_stage, alt_vert, R_try):
            desc = "vertical top-down" if alt_vert else "horizontal"
            return 'Verified alternative: try tool_axis="%s" (%s).' % (alt_axis, desc)

    # 2. Nearest reachable yaw
    req_vert = (requested_axis == "x+")
    req_stage = _stage_for(tip, req_vert)
    for offset in (15.0, -15.0, 30.0, -30.0, 45.0, -45.0, 60.0, -60.0,
                   90.0, -90.0, 120.0, -120.0, 150.0, -150.0, 180.0):
        cand_yaw = float(requested_yaw) + offset
        while cand_yaw > 180.0:
            cand_yaw -= 360.0
        while cand_yaw <= -180.0:
            cand_yaw += 360.0
        rounded_yaw = round(cand_yaw, 1)
        R_yaw = work_orientation(R0, requested_axis, rounded_yaw)
        if _probe(flange, req_stage, req_vert, R_yaw):
            return ('Verified alternative: try yaw=%.1f deg with tool_axis="%s".'
                    % (rounded_yaw, requested_axis))

    # 3. Closest verified reachable tip (radial pull-in / vertical lift)
    candidates = []
    for r_scale in (1.0, 0.90, 0.80, 0.70, 0.60):
        for dz in (0.0, 0.03, 0.06, 0.10):
            if abs(r_scale - 1.0) < 1e-9 and abs(dz) < 1e-9:
                continue
            rx = round(float(tip[0]) * r_scale, 3)
            ry = round(float(tip[1]) * r_scale, 3)
            rz = round(float(tip[2]) + dz, 3)
            rad = math.hypot(rx, ry)
            if rz < float(min_z) or rz > float(max_z) or rad > float(max_reach) or rad < 0.08:
                continue
            cand = np.array([rx, ry, rz])
            candidates.append((float(np.linalg.norm(cand - tip)), cand))
    candidates.sort(key=lambda item: item[0])
    for dist, cand in candidates:
        cand_flange = cand + np.array([0.0, 0.0, float(tip_offset_m)])
        cand_yaw = math.degrees(math.atan2(float(cand[1]), float(cand[0])))
        for axis in (requested_axis, alt_axis):
            vert = (axis == "x+")
            stg = _stage_for(cand, vert)
            R_cand = work_orientation(R0, axis, cand_yaw)
            if _probe(cand_flange, stg, vert, R_cand):
                return ('Closest verified reachable tip: [%.3f, %.3f, %.3f] m '
                        '(%.0f mm away, tool_axis="%s").'
                        % (cand[0], cand[1], cand[2], dist * 1000.0, axis))
    return None
