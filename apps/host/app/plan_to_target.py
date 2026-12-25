#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plan a phone-located target with Seeed's Pinocchio stack.

Two callers share this module:

* `main()` -- the CLI, inside the Pinocchio container or via compose:
  `docker compose run --rm planner python app/plan_to_target.py --joints ... --target ... --out ...`
* `planner_server.py` -- the long-running arm gateway the viewers talk to when
  someone taps the video. It calls `plan()` directly, so a tap and a shell
  command produce byte-identical trajectories.

The motion is deliberately simple and repeatable:

    start pose -> unpark (joint space) -> stage in front of the target -> slide in
    -> close -> lift -> back to the start pose -> open -> park

"In front" is on the base side of the target: the staging point sits
`--approach` metres closer to the base axis at the target's own height, and the
gripper slides forward horizontally into the grasp instead of descending onto it.

The orientation is the start pose's, rotated so the chosen tool axis points at
the table (`--tool-axis`, see `--inspect`), then yawed by `--yaw`. Holding the
start pose's orientation is the default because it is the one the arm is known
to reach from; a top-down grasp needs `--tool-axis z-` or whichever local axis
the URDF points out of the gripper.

The gateway sends `target.point` as the **tool tip** in the base frame, with
`hover_m` and `tip_m` zero and the physical offset in `target.tip_offset_m`. The
CLI keeps the surface-point convenience: its target is the locator's worktop
point, lifted by `hover_m` before the cartesian legs are built.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pinocchio as pin

from reBotArm_control_py.dynamics import compute_generalized_gravity
from reBotArm_control_py.kinematics.forward_kinematics import compute_fk
from reBotArm_control_py.kinematics.inverse_kinematics import (
    pos_rot_to_se3,
    solve_ik,
)
from reBotArm_control_py.kinematics.robot_model import (
    get_arm_joint_count,
    get_end_effector_frame_id,
    load_robot_model,
    pad_q_for_model,
)
from reBotArm_control_py.trajectory import IKParams

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep  # noqa: E402
import traj  # noqa: E402
from sweep import DEFAULT_MIN_Z  # noqa: E402  (single source; see sweep.py)
import b601_ik  # noqa: E402  (single source for the gripper calibration)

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


def blend_rotation(a, b, fraction):
    """Rotate from `a` towards `b` by `fraction` of the shortest arc."""
    m = a.T @ b
    angle = float(np.arccos(np.clip((np.trace(m) - 1.0) / 2.0, -1.0, 1.0)))
    if angle < 1e-9:
        return a.copy()
    axis = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]])
    axis = axis / (2.0 * math.sin(angle))
    skew = np.array([[0.0, -axis[2], axis[1]],
                     [axis[2], 0.0, -axis[0]],
                     [-axis[1], axis[0], 0.0]])
    step = angle * fraction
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
    gripper = q[6] if len(q) >= 7 else MOTOR7_CLOSED
    return np.array(q[:6], dtype=float), float(gripper)


def validate_target_meta(target):
    if target.get("format") != "rebot-target":
        raise PlanError("not a rebot-target file (found %r)" % (target.get("format"),))
    point = target.get("point")
    if not isinstance(point, list) or len(point) != 3:
        raise PlanError("target 'point' must be [x, y, z]")
    return np.array([float(v) for v in point])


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


def plan(dump, target, options: Options, log: Callable[[str], None] = print):
    """Build the trajectory payload for one target. Returns (payload, summary)."""
    model = load_robot_model(options.urdf or None)
    frame = get_end_effector_frame_id(model)
    n_arm = get_arm_joint_count(model, frame)
    if n_arm != 6:
        raise PlanError("expected 6 arm joints, model has %d" % n_arm)

    if options.payload > 0.0:
        tip = model.frames[frame]
        model.appendBodyToJoint(
            tip.parentJoint,
            pin.Inertia(options.payload, np.zeros(3), np.zeros((3, 3))),
            tip.placement,
        )

    q_start, gripper_start = posture(dump)
    idx_q, idx_v = _arm_joint_indices(model)
    # Dedicated reusable Pinocchio Data workspaces: keep kinematics/IK and
    # dynamics separate so cached placements never clobber each other.
    ik_data = model.createData()
    dyn_data = model.createData()
    lower = np.asarray([model.lowerPositionLimit[i] for i in idx_q], dtype=float)
    upper = np.asarray([model.upperPositionLimit[i] for i in idx_q], dtype=float)
    clamped = np.clip(q_start, lower, upper)
    if not np.allclose(clamped, q_start):
        log("  start pose  : clamped to the joint limits: %s -> %s"
            % (np.round(q_start, 4), np.round(clamped, 4)))
        q_start = clamped
    q = _pack_arm_q(model, q_start, idx_q)
    _, R0, T0 = _fk_with_data(model, ik_data, frame, q)
    p0 = T0[:3, 3].copy()
    p_start = p0.copy()

    point = validate_target_meta(target)
    # A gateway target is already the tip in arm space; a CLI target is the
    # surface point and asks for hover_m above it. Either way, the tip offset is
    # what lifts the flange for IK.
    hover_m = target_hover(target, options.hover_m)
    tip_offset_m = target_tip_offset(target, options.tip_m)
    is_tip = target.get("point_frame") == "tip"
    lift_m = 0.0 if is_tip or not options.hover else hover_m
    tip_point = point + np.array([0.0, 0.0, lift_m])
    flange_point = tip_point + np.array([0.0, 0.0, tip_offset_m])
    radius = float(np.linalg.norm(point[:2]))
    # Judge the tip: the min_z floor is a tip height. A pick plan has no hover,
    # so it keeps the old table clearance rather than the tap floor.
    judged = tip_point if options.hover else point
    floor = options.min_z if options.hover else min(options.min_z, 0.002)
    if judged[2] < floor - 1e-9:
        raise PlanError("target z %.4f is below the minimum %.4f: refusing to plan into "
                        "the table" % (judged[2], floor))
    if judged[2] > options.max_z:
        raise PlanError("target z %.3f is above --max-z %.3f" % (judged[2], options.max_z))
    if radius > options.max_reach:
        raise PlanError("target is %.3f m from the base axis, above --max-reach %.2f"
                        % (radius, options.max_reach))

    R_work = work_orientation(R0, options.tool_axis, options.yaw)
    ik_params = IKParams(max_iter=300, tolerance=1e-6, damping=1e-8, step_size=1.0)
    worst = {"residual": 0.0, "where": ""}

    def ik_to(place, rotation, seed, label):
        result = solve_ik(model, ik_data, frame,
                          pos_rot_to_se3(place, rotation), seed, ik_params,
                          controlled_joints=n_arm)
        solution = _pack_arm_q(model, result.q[:n_arm], idx_q) if result.q is not None else None

        # The solver's own success flag is stricter than the task needs: near a
        # reach boundary it can return a pose a fraction of a millimetre off and
        # still call it a failure. Judge the pose that was actually reached.
        position_error, angle_error = 1e9, 1e9
        if solution is not None:
            _, reached_rotation, reached = _fk_with_data(model, ik_data, frame, solution)
            position_error = float(np.linalg.norm(reached[:3, 3] - place))
            cosine = (np.trace(reached_rotation.T @ rotation) - 1.0) / 2.0
            angle_error = math.degrees(math.acos(max(-1.0, min(1.0, cosine))))

        accepted = (solution is not None
                    and (result.success
                         or (position_error <= options.ik_pos_tol
                             and angle_error <= options.ik_angle_tol)))
        if not accepted:
            raise PlanError(
                "IK failed at [%.3f %.3f %.3f] m (%s): %s; reached %.4f m / %.2f deg off. "
                "The target is probably out of reach from this pose: try a smaller --yaw, "
                "a larger --approach, or start from a pose closer to the workspace."
                % (place[0], place[1], place[2], label,
                   getattr(result, "message", "no solution") or "no solution",
                   position_error, angle_error))

        if position_error > worst["residual"]:
            worst["residual"] = position_error
            worst["where"] = label
        for index in range(n_arm):
            if solution[idx_q[index]] < lower[index] - traj.LIMIT_TOL or solution[idx_q[index]] > upper[index] + traj.LIMIT_TOL:
                raise PlanError("IK returned joint %d = %.3f rad at %s, outside its limits [%.3f, %.3f]"
                                % (index + 1, solution[idx_q[index]], label, lower[index], upper[index]))
        return solution

    period = 1.0 / options.hz
    waypoints = []
    state = {"t": 0.0}

    def append(q_model, gripper=None):
        if gripper is None:
            gripper = waypoints[-1]["q"][6] if waypoints else gripper_start
        q_arm = [float(q_model[i]) for i in idx_q]
        tau_arm = _gravity_with_data(model, dyn_data, q_arm, idx_q, idx_v)
        waypoints.append(traj.waypoint(
            state["t"], q_arm + [float(gripper)],
            [float(v) for v in tau_arm] + [0.0]))

    def joint_leg(base_q, delta, seconds, label):
        """Move in joint space, one stop at a time -- the peel from the guide.

        The parked pose rests on the j2/j3 lower stops, and a Cartesian IK that
        starts exactly on a stop often refuses to move at all. Lifting the elbow
        in joint space first is how plan_with_pinocchio.py gets off the stop.
        """
        base = np.array(base_q[:n_arm], dtype=float)
        count = max(1, int(round(seconds * options.hz)))
        for index in range(1, count + 1):
            state["t"] += period
            fraction = traj.ease_fraction(index / count, count / options.hz)
            target_q = base + np.array([delta.get(k, 0.0) for k in range(n_arm)]) * fraction
            append(pad_q_for_model(model, target_q, n_arm))
        if not options.quiet:
            log("  %-11s: %d waypoints" % (label, count))
        return pad_q_for_model(model, np.array(waypoints[-1]["q"][:n_arm], dtype=float), n_arm)

    def cartesian(start, end, rotation_from, rotation_to, seconds, blend_fraction, seed, label):
        count = max(1, int(round(seconds * options.hz)))
        for index in range(1, count + 1):
            state["t"] += period
            fraction = traj.ease_fraction(index / count, count / options.hz)
            place = start + (end - start) * fraction
            rotation = blend_rotation(rotation_from, rotation_to,
                                      min(1.0, fraction / max(1e-6, blend_fraction)))
            seed = ik_to(place, rotation, seed, "%s %d/%d" % (label, index, count))
            append(seed)
        return seed

    def gripper_leg(target_angle, seconds):
        current = waypoints[-1]["q"][6]
        # The jaw speed cap is a floor on the duration, mandatory for every
        # gripper leg: a fixed seconds with a big travel commands a speed the
        # jaw cannot follow.
        seconds = max(seconds, sweep.gripper_seconds(target_angle - current))
        count = max(1, int(round(seconds * options.hz)))
        for index in range(1, count + 1):
            state["t"] += period
            angle = current + (target_angle - current) * traj.ease_fraction(index / count, count / options.hz)
            waypoints.append(traj.waypoint(
                state["t"], waypoints[-1]["q"][:6] + [angle], waypoints[-1]["tau"]))

    def hold(seconds):
        count = max(1, int(round(seconds * options.hz)))
        for _ in range(count):
            state["t"] += period
            waypoints.append(traj.waypoint(state["t"], waypoints[-1]["q"], waypoints[-1]["tau"]))

    seed = q.copy()
    # Stage in front of the target and slide forward into the grasp at the
    # target's own height (see stage_in_front).
    pre = stage_in_front(point, options.approach)
    unpark = {1: math.radians(options.unpark_j2), 2: math.radians(options.unpark_j3)}
    unparked = any(abs(value) > 1e-9 for value in unpark.values())
    if unparked:
        seed = joint_leg(q.copy(), unpark, options.unpark_s, "unpark")
        _, R0, T_unparked = _fk_with_data(model, ik_data, frame, seed)
        p0 = T_unparked[:3, 3].copy()
        R_work = work_orientation(R0, options.tool_axis, options.yaw)

    if options.hover:
        # One leg out, a hold, and the way back. The tap meant "this place": the
        # arm visits it and stops, with no slide-in, grip or lift.
        #
        # Endpoint-first, exactly like a one-marker sequence: solve the hover
        # pose once, then interpolate joint space. The incremental Cartesian
        # approach this used to run slipped IK branches near the orientation
        # blend's end and stalled a few mm short mid-leg -- a 10 mm+ residual the
        # acceptance band then refused as "out of reach". Holding the start
        # orientation also forced a marginal wrist; point the tool down and yaw
        # toward the target instead, the free-yaw envelope the reach overlay
        # draws. A straight Cartesian line can leave the reachable annulus; the
        # capsule check still guards the worktop.
        hover_point = flange_point
        hover_axis = "z-" if options.tool_axis == "current" else options.tool_axis
        hover_yaw = (math.degrees(math.atan2(float(point[1]), float(point[0])))
                     if (options.tool_axis == "current"
                         or (hover_axis == "x+" and abs(float(options.yaw)) < 1e-9))
                     else options.yaw)
        effective_entry = resolve_entry(options.entry, hover_axis)
        R_hover_nom = work_orientation(R0, hover_axis, hover_yaw)
        start_seed = seed.copy()
        stage_place_opt = None
        if effective_entry == "vertical" and float(options.approach) > 1e-6:
            stage_point = stage_above(tip_point, options.approach, options.max_z)
            stage_place_opt = stage_point + np.array([0.0, 0.0, tip_offset_m])

        def _try_ik_pair(place, rot, primary_seed, fallback_seed, label):
            try:
                return ik_to(place, rot, primary_seed, label)
            except PlanError:
                return ik_to(place, rot, fallback_seed, label)

        target_q = stage_q = None
        chosen_pitch = nominal_pitch_deg(hover_axis)
        first_err = None
        for delta in pitch_deltas(hover_axis):
            R_try = R_hover_nom if abs(delta) < 1e-9 else (R_hover_nom @ roty(delta))
            prev_worst = dict(worst)
            try:
                tq = _try_ik_pair(hover_point, R_try, seed, start_seed, "hover")
                sq = (_try_ik_pair(stage_place_opt, R_try, tq, start_seed, "above")
                      if stage_place_opt is not None else None)
                target_q, stage_q = tq, sq
                chosen_pitch = nominal_pitch_deg(hover_axis) + delta
                break
            except PlanError as error:
                worst.clear()
                worst.update(prev_worst)
                if first_err is None:
                    first_err = error
        if target_q is None:
            advice = _ik_refusal_advice(
                ik_to, n_arm, tip_point, tip_offset_m, R0, hover_axis, hover_yaw,
                options.approach, options.min_z, options.max_z, options.max_reach,
                seed, start_seed, worst)
            if advice:
                raise PlanError("%s %s" % (first_err, advice))
            raise first_err
        report_axis, report_yaw, report_entry, report_pitch = (
            hover_axis, hover_yaw, effective_entry, chosen_pitch)
        current_q = np.array(waypoints[-1]["q"][:n_arm], dtype=float)
        if stage_q is not None:
            if not sweep.path_safe(current_q, stage_q[:n_arm]):
                raise PlanError("the leg above the tap dips within a link radius of the "
                                "worktop; tap a point further out or move the arm clear")
            seed = joint_leg(current_q,
                             {j: stage_q[j] - current_q[j] for j in range(n_arm)},
                             sweep.seconds_for(current_q, stage_q[:n_arm]), "above")
            q_above = np.array(waypoints[-1]["q"][:n_arm], dtype=float)
            if not sweep.path_safe(q_above, target_q[:n_arm]):
                raise PlanError("the vertical descent to the tap dips within a link radius "
                                "of the worktop; raise the target or move the arm clear")
            seed = joint_leg(q_above,
                             {j: target_q[j] - q_above[j] for j in range(n_arm)},
                             sweep.seconds_for(q_above, target_q[:n_arm]), "descend")
        else:
            if not sweep.path_safe(current_q, target_q[:n_arm]):
                raise PlanError("the leg to the tap dips within a link radius of the "
                                "worktop; tap a point further out or move the arm clear")
            seed = joint_leg(current_q,
                             {j: target_q[j] - current_q[j] for j in range(n_arm)},
                             sweep.seconds_for(current_q, target_q[:n_arm]), "hover")
        hold_start = state["t"]
        hold(options.hold_s)
        hold_end = state["t"]
        if stage_q is not None:
            q_at = np.array(waypoints[-1]["q"][:n_arm], dtype=float)
            if not sweep.path_safe(q_at, stage_q[:n_arm]):
                raise PlanError("the vertical retract from the tap dips within a link radius "
                                "of the worktop; move the arm clear and retry")
            seed = joint_leg(q_at,
                             {j: stage_q[j] - q_at[j] for j in range(n_arm)},
                             sweep.seconds_for(q_at, stage_q[:n_arm]), "retract")
        if not options.no_return:
            q_last = np.array(waypoints[-1]["q"][:n_arm], dtype=float)
            if not sweep.path_safe(q_last, start_seed[:n_arm]):
                raise PlanError("the return to the start pose dips within a link "
                                "radius of the worktop; move the arm clear and retry")
            joint_leg(q_last,
                      {j: start_seed[j] - q_last[j] for j in range(n_arm)},
                      sweep.seconds_for(q_last, start_seed[:n_arm]), "return")
    else:
        report_axis, report_yaw, report_entry, report_pitch = options.tool_axis, options.yaw, "front", 0.0
        # Both legs now run at the target's height, so both get the same
        # worktop capsule gate the hover branch uses -- a low horizontal slide
        # is a new way to dip a link into the table.
        q_stage = seed.copy()
        seed = cartesian(p0, pre, R0, R_work, options.approach_s, 0.4, seed, "approach")
        if not sweep.path_safe(q_stage[:n_arm], seed[:n_arm]):
            raise PlanError("the approach to the staging point dips within a link radius "
                            "of the worktop; move the arm clear and retry")
        q_pre = seed.copy()
        seed = cartesian(pre, point, R_work, R_work, options.slide_s, 1.0, seed, "slide")
        if not sweep.path_safe(q_pre[:n_arm], seed[:n_arm]):
            raise PlanError("the slide-in to the target dips within a link radius of the "
                            "worktop; raise the target or move the arm clear")
        grip_q = close_angle(options, options.grasp_q)
        gripper_leg(grip_q, options.grasp_s)
        hold_start = state["t"]
        hold(options.hold_s)
        hold_end = state["t"]
        seed = cartesian(point, point + np.array([0.0, 0.0, options.lift]),
                         R_work, R_work, options.lift_s, 1.0, seed, "lift")
        if not options.no_return:
            seed = cartesian(point + np.array([0.0, 0.0, options.lift]), p0,
                             R_work, R0, options.return_s, 0.4, seed, "return")
            gripper_leg(options.open_q, options.grasp_s)
            if unparked:
                joint_leg(np.array(waypoints[-1]["q"][:n_arm], dtype=float),
                          {k: -v for k, v in unpark.items()}, options.unpark_s, "park")

    provenance = {
        "capture": target.get("capture"),
        "frame": target.get("frame"),
        "target_source": target.get("source"),
        "target_point": [float(v) for v in point],
        # The gateway sends tip points with the surface point and the tap height
        # as provenance; the CLI sends a surface point directly.
        "point_frame": target.get("point_frame"),
        "tip_point": [float(v) for v in tip_point],
        "flange_point": [float(v) for v in flange_point] if options.hover else None,
        "surface_point": target.get("surface_point"),
        "tap_height_m": target.get("tap_height_m"),
        "tip_offset_m": tip_offset_m,
        "target_tag_reproj_px": (target.get("tag") or {}).get("reproj_px"),
        "calib_fingerprint": target.get("calib_fingerprint"),
        # A fixed camera: which rig, how good, and whether its mount still held
        # at capture time. The tag path has `target_tag_reproj_px` instead.
        "rig": target.get("rig"),
        "witness": target.get("witness"),
    }
    if options.hover:
        provenance["hover_m"] = 0.0 if is_tip else hover_m
        provenance["tip_m"] = tip_offset_m
    if options.hover and is_tip:
        tap_height = target.get("tap_height_m")
        tap_text = "" if tap_height is None else " at %.0f mm tap height" % (
            float(tap_height) * 1000)
        steps = ("tap target: move tip to [%.3f %.3f %.3f]%s%s"
                 % (point[0], point[1], point[2], tap_text,
                    "" if options.no_return else ", then return"))
    elif options.hover:
        steps = ("tap target: hover %.0f mm above [%.3f %.3f %.3f]%s"
                 % (hover_m * 1000, point[0], point[1], point[2],
                    "" if options.no_return else ", then return"))
    else:
        grip_text = ("grip %.2f rad" % grip_q if options.close_width_mm is None
                     else "grip %.1f mm (%.2f rad)" % (options.close_width_mm, grip_q))
        steps = ("tap target: stage %.0f mm in front of [%.3f %.3f %.3f], slide in, %s, "
                 "lift %.0f mm%s" % (options.approach * 1000, point[0], point[1], point[2],
                                     grip_text, options.lift * 1000,
                                     "" if options.no_return else ", return and open"))
    waypoints = compensate_waypoints(waypoints, options, model, n_arm, lower, upper,
                                     dyn_data=dyn_data,
                                     vertical_entry=(report_entry == "vertical"))
    payload = traj.build(
        waypoints, options.hz,
        [[float(lo), float(hi)] for lo, hi in zip(lower, upper)] + [[-0.1, 5.0]],
        steps,
        extra={
            "capture": provenance,
            "tool_axis": report_axis,
            "entry": report_entry,
            "pitch_deg": report_pitch,
            "yaw_deg": report_yaw,
            "dynamics": {
                "source": "reBotArm_control_py.compute_generalized_gravity (Pinocchio RNEA)",
                "tau": "gravity torque of the planned pose, per waypoint",
            },
        },
        hold_start=hold_start if hold_end > hold_start else None,
        hold_end=hold_end if hold_end > hold_start else None,
    )

    stats = traj.validate(payload)
    summary = {
        "start_tcp": [float(v) for v in p_start],
        "unpark_tcp": [float(v) for v in p0] if unparked else None,
        "target": [float(v) for v in tip_point],
        "flange_point": [float(v) for v in flange_point] if options.hover else None,
        "radius": radius,
        "hover_m": None if (not options.hover or is_tip) else hover_m,
        "tip_m": tip_offset_m if options.hover else None,
        "tap_height_m": target.get("tap_height_m"),
        "point_frame": target.get("point_frame"),
        "tool_axis": report_axis,
        "entry": report_entry,
        "pitch_deg": report_pitch,
        "yaw_deg": report_yaw,
        "waypoints": stats["waypoints"],
        "duration_s": stats["duration_s"],
        "worst_ik_m": worst["residual"],
        "worst_ik_at": worst["where"] or None,
        "peak_tau": stats["peak_tau"],
        "max_step_rad": stats["max_step_rad"],
        "unparked": unparked,
    }
    pitch_warn = _inner_horizontal_pitch_warning("target", radius, report_entry, report_pitch)
    if pitch_warn:
        summary["warnings"] = [pitch_warn]
    return payload, summary


def plan_sequence(dump, targets, options: Options, log: Callable[[str], None] = print):
    """Hover through a list of tapped points, in order, as one trajectory.

    This is the multi-marker form of the hover plan. The gateway sends already
    converted tip points with `hover_m`/`tip_m` zero and the physical flange
    offset in `tip_offset_m`, so `point` is the tip; the CLI may still pass a
    surface point and let the options lift it. The arm holds at each point while
    the gripper moves, and the pass finishes back at the pose it started from.
    The gripper starts fully open; it closes at odd-numbered markers (grasp_q,
    default 2.0 rad) and opens at even-numbered ones. Odd markers are grasped
    with the single-tap pick's geometry: stage `approach` metres in front (base
    side, at the marker's own height) and slide forward into it; even markers
    keep the direct visit. The motion is the same cosine-eased joint-space leg
    the single-tap plan uses, so the speeds and the edge's step checks are
    unchanged.

    A marker may carry `via`: up to MAX_VIAS tip points the arm passes through
    on the way TO that marker, without stopping -- from the previous marker, or
    from the start pose for marker 1. Vias do not count as markers: they never
    touch the odd/even gripper parity, get no hold and no gripper action, and
    they are solved in the destination marker's work orientation. The leg in
    becomes one continuous chain (traj.chain_series): straight joint-space
    segments with small tangent fillets at the vias, under one S-ramp
    trapezoid time law -- ramp up from the previous pose, cruise through every
    via without stopping, ramp down onto this marker's staging point (odd) or
    pose (even). The fillets pass within CORNER_RADIUS_RAD/2 of each via
    (below the arm's repeatability) and spread the direction change over
    ticks. The capsule gate sees the filleted path, and the chain is paced by
    the same speed policy as a plain leg.
    """
    if not isinstance(targets, (list, tuple)) or not targets:
        raise PlanError("a marker sequence needs at least one target")
    if len(targets) > 20:
        raise PlanError("a marker sequence is limited to 20 targets")

    model = load_robot_model(options.urdf or None)
    frame = get_end_effector_frame_id(model)
    n_arm = get_arm_joint_count(model, frame)
    if n_arm != 6:
        raise PlanError("expected 6 arm joints, model has %d" % n_arm)

    if options.payload > 0.0:
        tip = model.frames[frame]
        model.appendBodyToJoint(
            tip.parentJoint,
            pin.Inertia(options.payload, np.zeros(3), np.zeros((3, 3))),
            tip.placement,
        )

    q_start, gripper_start = posture(dump)
    idx_q, idx_v = _arm_joint_indices(model)
    ik_data = model.createData()
    dyn_data = model.createData()
    lower = np.asarray([model.lowerPositionLimit[i] for i in idx_q], dtype=float)
    upper = np.asarray([model.upperPositionLimit[i] for i in idx_q], dtype=float)
    q_start = np.clip(q_start, lower, upper)
    q = _pack_arm_q(model, q_start, idx_q)
    _, R0, T0 = _fk_with_data(model, ik_data, frame, q)
    p0 = T0[:3, 3].copy()
    p_start = p0.copy()

    # Validate everything before the first move: a bad marker halfway through a
    # sequence must not leave the arm somewhere unexpected.
    points = []
    hovers = []
    tip_offsets = []
    flange_points = []
    vias = []
    via_flange_points = []
    for index, target in enumerate(targets, start=1):
        point = validate_target_meta(target)
        hover_m = target_hover(target, options.hover_m)
        tip_offset_m = target_tip_offset(target, options.tip_m)
        is_tip = target.get("point_frame") == "tip"
        tip_point = point if is_tip else point + np.array([0.0, 0.0, hover_m])
        flange_point = tip_point + np.array([0.0, 0.0, tip_offset_m])
        radius = float(np.linalg.norm(point[:2]))
        if tip_point[2] < options.min_z - 1e-9:
            raise PlanError("marker %d: tip z %.4f is below the minimum %.4f"
                            % (index, tip_point[2], options.min_z))
        if tip_point[2] > options.max_z:
            raise PlanError("marker %d: tip z %.3f is above --max-z %.3f"
                            % (index, tip_point[2], options.max_z))
        if radius > options.max_reach:
            raise PlanError("marker %d: target is %.3f m from the base axis, above "
                            "--max-reach %.2f" % (index, radius, options.max_reach))
        # Via points follow the marker's own frame convention (tip for the
        # gateway, surface+hover for a CLI target) and face the same gates.
        via_raw = target.get("via")
        if via_raw is None:
            via_raw = []
        if not isinstance(via_raw, list) or len(via_raw) > MAX_VIAS:
            raise PlanError("marker %d: 'via' must be a list of at most %d [x, y, z] points"
                            % (index, MAX_VIAS))
        marker_vias = []
        marker_via_flanges = []
        for via_index, via in enumerate(via_raw, start=1):
            if not isinstance(via, (list, tuple)) or len(via) != 3:
                raise PlanError("marker %d via %d: must be [x, y, z]" % (index, via_index))
            try:
                via_point = np.array([float(value) for value in via])
            except (TypeError, ValueError) as error:
                raise PlanError("marker %d via %d: non-numeric point"
                                % (index, via_index)) from error
            if not np.all(np.isfinite(via_point)):
                raise PlanError("marker %d via %d: non-finite point" % (index, via_index))
            if not is_tip:
                via_point = via_point + np.array([0.0, 0.0, hover_m])
            if via_point[2] < options.min_z - 1e-9:
                raise PlanError("marker %d via %d: tip z %.4f is below the minimum %.4f"
                                % (index, via_index, via_point[2], options.min_z))
            if via_point[2] > options.max_z:
                raise PlanError("marker %d via %d: tip z %.3f is above --max-z %.3f"
                                % (index, via_index, via_point[2], options.max_z))
            if float(np.linalg.norm(via_point[:2])) > options.max_reach:
                raise PlanError("marker %d via %d: point is %.3f m from the base axis, "
                                "above --max-reach %.2f"
                                % (index, via_index,
                                   float(np.linalg.norm(via_point[:2])), options.max_reach))
            marker_vias.append(via_point)
            marker_via_flanges.append(via_point + np.array([0.0, 0.0, tip_offset_m]))
        points.append(tip_point)
        hovers.append(0.0 if is_tip else hover_m)
        tip_offsets.append(tip_offset_m)
        flange_points.append(flange_point)
        vias.append(marker_vias)
        via_flange_points.append(marker_via_flanges)

    # With `--tool-axis current` the single-tap plan holds the start
    # orientation, including its yaw. A marker sequence can do better: the
    # gripper yaw follows the marker's direction from the base, which is the
    # free-yaw envelope the reach overlay draws. `z-` is the reference arm's
    # down axis at the parked pose; an explicit axis is used as given.
    sequence_axis = "z-" if options.tool_axis == "current" else options.tool_axis
    effective_entry = resolve_entry(options.entry, sequence_axis)
    vertical_entry = effective_entry == "vertical"
    ik_params = IKParams(max_iter=300, tolerance=1e-6, damping=1e-8, step_size=1.0)
    worst = {"residual": 0.0, "where": ""}

    def ik_to(place, rotation, seed, label):
        result = solve_ik(model, ik_data, frame,
                          pos_rot_to_se3(place, rotation), seed, ik_params,
                          controlled_joints=n_arm)
        solution = _pack_arm_q(model, result.q[:n_arm], idx_q) if result.q is not None else None

        position_error, angle_error = 1e9, 1e9
        if solution is not None:
            _, reached_rotation, reached = _fk_with_data(model, ik_data, frame, solution)
            position_error = float(np.linalg.norm(reached[:3, 3] - place))
            cosine = (np.trace(reached_rotation.T @ rotation) - 1.0) / 2.0
            angle_error = math.degrees(math.acos(max(-1.0, min(1.0, cosine))))

        accepted = (solution is not None
                    and (result.success
                         or (position_error <= options.ik_pos_tol
                             and angle_error <= options.ik_angle_tol)))
        if not accepted:
            raise PlanError(
                "IK failed at [%.3f %.3f %.3f] m (%s): %s; reached %.4f m / %.2f deg off. "
                "The marker is probably out of reach from this pose."
                % (place[0], place[1], place[2], label,
                   getattr(result, "message", "no solution") or "no solution",
                   position_error, angle_error))

        if position_error > worst["residual"]:
            worst["residual"] = position_error
            worst["where"] = label
        for index in range(n_arm):
            if solution[idx_q[index]] < lower[index] - traj.LIMIT_TOL or solution[idx_q[index]] > upper[index] + traj.LIMIT_TOL:
                raise PlanError("IK returned joint %d = %.3f rad at %s, outside its limits [%.3f, %.3f]"
                                % (index + 1, solution[idx_q[index]], label, lower[index], upper[index]))
        return solution

    period = 1.0 / options.hz
    waypoints = []
    state = {"t": 0.0}

    def append(q_model, gripper):
        q_arm = [float(q_model[i]) for i in idx_q]
        tau_arm = _gravity_with_data(model, dyn_data, q_arm, idx_q, idx_v)
        waypoints.append(traj.waypoint(
            state["t"], q_arm + [float(gripper)],
            [float(v) for v in tau_arm] + [0.0]))

    def hold(seconds, gripper):
        count = max(1, int(round(seconds * options.hz)))
        for _ in range(count):
            state["t"] += period
            append(pad_q_for_model(model, np.array(waypoints[-1]["q"][:n_arm], dtype=float),
                                   n_arm), gripper)

    def gripper_leg(target, seconds):
        current = waypoints[-1]["q"][6]
        seconds = max(seconds, sweep.gripper_seconds(target - current))
        count = max(1, int(round(seconds * options.hz)))
        for index in range(1, count + 1):
            state["t"] += period
            angle = current + (target - current) * traj.ease_fraction(index / count, count / options.hz)
            waypoints.append(traj.waypoint(
                state["t"], waypoints[-1]["q"][:6] + [angle], waypoints[-1]["tau"]))

    def joint_leg(base_q, delta, seconds, label, gripper):
        base = np.array(base_q[:n_arm], dtype=float)
        count = max(1, int(round(seconds * options.hz)))
        for index in range(1, count + 1):
            state["t"] += period
            fraction = traj.ease_fraction(index / count, count / options.hz)
            target_q = base + np.array([delta.get(k, 0.0) for k in range(n_arm)]) * fraction
            append(pad_q_for_model(model, target_q, n_arm), gripper)
        if not options.quiet:
            log("  %-11s: %d waypoints" % (label, count))
        return pad_q_for_model(model, np.array(waypoints[-1]["q"][:n_arm], dtype=float), n_arm)

    def chain_leg(knots, into_marker, gripper):
        """Pass through the knots using C2 quintic-filleted continuous chains
        across gentle bends, splitting to a smooth C2 rest-to-rest ramp at
        corners where cruising through the fillet would exceed the jerk budget
        (Issue #16 P1). Every sub-chain still runs the capsule gate on its
        filleted curve."""
        sub_chains = traj.split_chain_knots(knots)
        if not sub_chains:
            return pad_q_for_model(model, np.array(waypoints[-1]["q"][:n_arm], dtype=float),
                                   n_arm)

        count = 0
        for sub in sub_chains:
            if not sweep.samples_safe(traj.chain_samples(sub)):
                raise PlanError(
                    "the via chain into marker %d dips within a link radius of the "
                    "worktop or folds j4 into the j2 casing; raise the via points or "
                    "move the arm clear" % into_marker)
            seconds = sweep.seconds_for_travel(traj.chain_travel(sub))
            for q_chain in traj.chain_series(sub, seconds, options.hz):
                state["t"] += period
                append(pad_q_for_model(model, q_chain, n_arm), gripper)
                count += 1
        if not options.quiet:
            log("  %-11s: %d waypoints" % ("via %d" % into_marker, count))
        return pad_q_for_model(model, np.array(waypoints[-1]["q"][:n_arm], dtype=float), n_arm)

    # The edge starts from the arm's current gripper angle, so a closed gripper
    # would jump open on the first waypoint. Hold still and ramp it open first.
    gripper_start = float(gripper_start)
    if abs(gripper_start - MOTOR7_OPEN) > 1e-6:
        state["t"] += period
        append(q.copy(), gripper_start)
        gripper_leg(MOTOR7_OPEN, max(0.8, options.hold_s))
    gripper = MOTOR7_OPEN

    seed = q.copy()
    unpark = {1: math.radians(options.unpark_j2), 2: math.radians(options.unpark_j3)}
    unparked = any(abs(value) > 1e-9 for value in unpark.values())
    if unparked:
        seed = joint_leg(q.copy(), unpark, options.unpark_s, "unpark", gripper)
        _, R0, _ = _fk_with_data(model, ik_data, frame, seed)
    start_seed = seed.copy()

    yaw_degrees = []
    pitch_degrees = []
    marker_actions = []
    marker_close_widths = []
    # Each marker's RAW IK solution, before the emission pass compensates sag.
    # The oracle compares FK(q_ik) against the requested flange point to measure
    # the solver's own residual, separately from the arm's hold error (§7.4).
    marker_q_ik = []
    # Each marker's via IK solutions, pre-compensation, in travel order.
    via_q_ik = [[] for _ in points]
    # Each marker's hold span on the plan's own clock. The oracle matches hold
    # windows to targets by these times -- exact, where joint proximity would
    # confuse a marker near the park pose with the start hold.
    marker_holds = []
    grasp_raw = []
    open_starts = []
    odd_close = close_angle(options, options.grasp_q)

    def _try_ik_pair(place_p, rot_m, primary_s, fallback_s, lbl):
        try:
            return ik_to(place_p, rot_m, primary_s, lbl)
        except PlanError:
            return ik_to(place_p, rot_m, fallback_s, lbl)

    for index, point in enumerate(points, start=1):
        place = flange_points[index - 1]
        target_meta = targets[index - 1] if isinstance(targets[index - 1], dict) else {}
        action = resolve_marker_action(target_meta.get("action"), index)
        marker_actions.append(action)
        raw_cw = target_meta.get("close_width_mm")
        marker_close_widths.append(None if raw_cw is None else float(raw_cw))
        marker_close = close_angle_for_width(
            raw_cw,
            MOTOR7_CLOSED if action == "press" else odd_close,
            "marker %d close_width_mm" % index,
        )
        radial_yaw_deg = math.degrees(math.atan2(float(point[1]), float(point[0])))
        yaw_deg = resolve_marker_yaw(target_meta, radial_yaw_deg, action, index)
        yaw_degrees.append(round(yaw_deg, 3))
        use_above = (action in ("press", "twist")) or (vertical_entry and action != "slide_to")
        use_front = (not vertical_entry) and (action == "grasp")
        needs_stage = use_above or use_front
        retract_above = use_above
        twist_cfg = resolve_twist_params(target_meta, index) if action == "twist" else None
        if twist_cfg is not None:
            twist_open_q = close_angle_for_width(
                twist_cfg["twist_open_width_mm"],
                MOTOR7_OPEN,
                "marker %d twist_open_width_mm" % index,
            )
            if twist_open_q <= marker_close + 0.15:
                raise PlanError(
                    "marker %d: twist_open_width_mm (%.3f rad) must be wider than close target (%.3f rad)"
                    % (index, twist_open_q, marker_close)
                )
        else:
            twist_open_q = MOTOR7_OPEN
        stage_place_opt = None
        stage_label = ""
        if use_above:
            try:
                stage_point = stage_above(point, options.approach, options.max_z)
            except PlanError as error:
                raise PlanError("marker %d: %s" % (index, error)) from error
            stage_place_opt = stage_point + np.array([0.0, 0.0, tip_offsets[index - 1]])
            stage_label = "above %d" % index
        elif use_front:
            try:
                stage_point = stage_in_front(point, options.approach)
            except PlanError as error:
                raise PlanError("marker %d: %s" % (index, error)) from error
            stage_place_opt = stage_point + np.array([0.0, 0.0, tip_offsets[index - 1]])
            stage_label = "stage %d" % index

        target = stage_q = arrival_q = None
        via_qs = []
        chosen_pitch = nominal_pitch_deg(sequence_axis)
        first_err = None
        for delta in pitch_deltas(sequence_axis):
            R_try = marker_orientation(R0, sequence_axis, radial_yaw_deg, yaw_deg, delta)
            prev_worst = dict(worst)
            try:
                tq = _try_ik_pair(place, R_try, seed, start_seed, "marker %d" % index)
                if not sweep.pose_safe(tq[:n_arm]):
                    raise PlanError(
                        "marker %d pose violates worktop clearance or folds j4 into the j2 casing "
                        "(j3 < 8 deg with negative j4); use vertical top-down entry or adjust target"
                        % index)
                if stage_place_opt is not None:
                    sseed = tq if use_above else seed
                    sq = _try_ik_pair(stage_place_opt, R_try, sseed, start_seed, stage_label)
                    if not sweep.pose_safe(sq[:n_arm]):
                        raise PlanError(
                            "%s pose violates worktop clearance or folds j4 into the j2 casing "
                            "(j3 < 8 deg with negative j4); use vertical top-down entry or adjust target"
                            % stage_label)
                    aq = sq
                else:
                    sq = None
                    aq = tq
                vqs = []
                vseed = seed
                for via_index, via_place in enumerate(via_flange_points[index - 1], start=1):
                    vlabel = "via %d.%d" % (index, via_index)
                    via_tip = vias[index - 1][via_index - 1]
                    via_yaw = math.degrees(math.atan2(float(via_tip[1]), float(via_tip[0])))
                    R_via_nom = work_orientation(R0, sequence_axis, via_yaw)
                    R_via = R_via_nom if abs(delta) < 1e-9 else (R_via_nom @ roty(delta))
                    vq = _try_ik_pair(via_place, R_via, vseed, start_seed, vlabel)
                    if not sweep.pose_safe(vq[:n_arm]):
                        raise PlanError(
                            "%s pose violates worktop clearance or folds j4 into the j2 casing; "
                            "raise the via point" % vlabel)
                    vqs.append(np.array(vq[:n_arm], dtype=float))
                    vseed = vq
                target, stage_q, arrival_q, via_qs = tq, sq, aq, vqs
                chosen_pitch = nominal_pitch_deg(sequence_axis) + delta
                break
            except PlanError as error:
                worst.clear()
                worst.update(prev_worst)
                if first_err is None:
                    first_err = error
        if target is None:
            advice = _ik_refusal_advice(
                ik_to, n_arm, point, tip_offsets[index - 1], R0, sequence_axis, yaw_deg,
                options.approach, options.min_z, options.max_z, options.max_reach,
                seed, start_seed, worst)
            if advice:
                raise PlanError("%s %s" % (first_err, advice))
            raise first_err
        pitch_degrees.append(chosen_pitch)
        chosen_R = marker_orientation(
            R0, sequence_axis, radial_yaw_deg, yaw_deg,
            chosen_pitch - nominal_pitch_deg(sequence_axis),
        )
        twist_j6_start = twist_j6_end = None
        if action == "twist":
            j6_lo = float(lower[5]) + 0.05
            j6_hi = float(upper[5]) - 0.05
            step_rad = twist_cfg["step_rad"]
            if abs(step_rad) > (j6_hi - j6_lo):
                raise PlanError("marker %d: twist step %.1f deg exceeds joint6 stroke"
                                % (index, math.degrees(abs(step_rad))))
            has_explicit_yaw = isinstance(target_meta, dict) and target_meta.get("yaw_deg") is not None
            if (has_explicit_yaw and twist_cfg["n_turns"] == 1
                    and j6_lo <= float(target[5]) <= j6_hi
                    and j6_lo <= float(target[5]) + step_rad <= j6_hi):
                twist_j6_start = float(target[5])
                twist_j6_end = float(target[5]) + step_rad
            else:
                twist_j6_start = max(j6_lo, min(j6_hi, -0.5 * step_rad))
                twist_j6_end = max(j6_lo, min(j6_hi, 0.5 * step_rad))
            target = np.array(target, dtype=float)
            target[5] = twist_j6_start
            if stage_q is not None:
                stage_q = np.array(stage_q, dtype=float)
                stage_q[5] = twist_j6_start
                arrival_q = stage_q
            else:
                arrival_q = target
            if not sweep.pose_safe(target[:n_arm]) or (stage_q is not None and not sweep.pose_safe(stage_q[:n_arm])):
                raise PlanError("marker %d pre-wound twist pose violates worktop clearance" % index)
        marker_q_ik.append([float(v) for v in target[:n_arm]])
        via_q_ik[index - 1] = [[float(v) for v in vq] for vq in via_qs]
        current_q = np.array(waypoints[-1]["q"][:n_arm], dtype=float)
        # The leg in, policy-paced exactly as on /move: the speed policy (peak
        # cap plus a cruise floor above stiction breakaway) sets the leg time.
        # approach_s belongs to the single-tap Cartesian approach; as a floor
        # here it stretched short legs into a sub-breakaway crawl. With vias,
        # one continuous chain replaces the plain joint leg; both get the
        # worktop capsule gate -- a low horizontal move is a way to dip a
        # link into the table.
        if via_qs:
            seed = chain_leg([current_q] + via_qs + [arrival_q[:n_arm]],
                             index, gripper)
        elif needs_stage:
            if not sweep.path_safe(current_q, stage_q[:n_arm]):
                raise PlanError(
                    "the leg to the staging point for marker %d dips within a link "
                    "radius of the worktop; space the markers further apart or move "
                    "the arm clear" % index)
            seed = joint_leg(
                current_q,
                {joint: stage_q[joint] - current_q[joint] for joint in range(n_arm)},
                sweep.seconds_for(current_q, stage_q[:n_arm]),
                ("above %d" if use_above else "stage %d") % index, gripper)
        else:
            if not sweep.path_safe(current_q, target[:n_arm]):
                raise PlanError(
                    "the leg to marker %d dips within a link radius of the worktop; "
                    "space the markers further apart or move the arm clear" % index)
            seed = joint_leg(
                current_q,
                {joint: target[joint] - current_q[joint] for joint in range(n_arm)},
                sweep.seconds_for(current_q, target[:n_arm]),
                "marker %d" % index, gripper)
        if action == "press":
            # Close the empty gripper cleanly ABOVE the target before descending.
            if abs(marker_close - gripper) > 1e-6:
                gripper_leg(marker_close, max(0.8, options.hold_s))
                gripper = marker_close
                hold(0.25, gripper)
        elif action in ("grasp", "twist"):
            # Ensure open jaws at the stage point before sliding/descending in
            # (e.g., if the previous marker was a closed-gripper press, or narrow
            # to twist_open_width_mm before descending beside a partner arm).
            stage_open_q = twist_open_q if action == "twist" else MOTOR7_OPEN
            if abs(stage_open_q - gripper) > 1e-6:
                if stage_open_q > gripper + 1e-6:
                    open_starts.append(float(state["t"]))
                gripper_leg(stage_open_q, max(0.8, options.hold_s))
                gripper = stage_open_q
                hold(0.25, gripper)
        if needs_stage:
            current_q = np.array(waypoints[-1]["q"][:n_arm], dtype=float)
            if not sweep.path_safe(current_q, target[:n_arm]):
                raise PlanError(
                    "the %s to marker %d dips within a link radius of the "
                    "worktop; raise the marker or move the arm clear"
                    % ("vertical descent" if use_above else "slide-in", index))
            seed = joint_leg(
                current_q,
                {joint: target[joint] - current_q[joint] for joint in range(n_arm)},
                sweep.seconds_for(current_q, target[:n_arm]),
                ("descend %d" if use_above else "slide %d") % index, gripper)
        hold_t0 = state["t"]
        if action == "press":
            hold(max(0.5, options.hold_s), gripper)
        elif action == "twist":
            n_turns = twist_cfg["n_turns"]
            lift_m = twist_cfg["twist_lift_mm"] * 0.001
            q_turn_start = np.array(waypoints[-1]["q"][:n_arm], dtype=float)
            for k in range(n_turns):
                if abs(lift_m) < 1e-6:
                    q_turn_end = q_turn_start.copy()
                    q_turn_end[5] = twist_j6_end
                else:
                    z_k1 = float(point[2]) + lift_m * (float(k + 1) / float(n_turns))
                    if z_k1 < options.min_z - 1e-4 or z_k1 > options.max_z + 1e-4:
                        raise PlanError(
                            "marker %d twist turn %d/%d z=%.3f m is outside [%.3f, %.3f] m"
                            % (index, k + 1, n_turns, z_k1, options.min_z, options.max_z))
                    place_k1 = np.array([float(point[0]), float(point[1]),
                                         z_k1 + float(tip_offsets[index - 1])], dtype=float)
                    seed_k = pad_q_for_model(model, q_turn_start, n_arm)
                    q_sol = _try_ik_pair(place_k1, chosen_R, seed_k, start_seed,
                                         "twist %d.%d" % (index, k + 1))
                    q_turn_end = np.array(q_sol[:n_arm], dtype=float)
                    q_turn_end[5] = twist_j6_end
                    if not sweep.pose_safe(q_turn_end):
                        raise PlanError("marker %d twist turn %d/%d violates worktop clearance"
                                        % (index, k + 1, n_turns))
                hold(0.25, gripper)
                if abs(marker_close - gripper) > 1e-6:
                    gripper_leg(marker_close, max(0.8, options.hold_s))
                    gripper = marker_close
                hold(0.50, gripper)
                if not sweep.path_safe(q_turn_start, q_turn_end):
                    raise PlanError("marker %d twist stroke %d/%d violates worktop clearance"
                                    % (index, k + 1, n_turns))
                seed = joint_leg(
                    q_turn_start,
                    {joint: q_turn_end[joint] - q_turn_start[joint] for joint in range(n_arm)},
                    sweep.seconds_for(q_turn_start, q_turn_end),
                    "twist %d.%d" % (index, k + 1), gripper)
                hold(0.25, gripper)
                if k + 1 < n_turns:
                    if abs(twist_open_q - gripper) > 1e-6:
                        if twist_open_q > gripper + 1e-6:
                            open_starts.append(float(state["t"]))
                        gripper_leg(twist_open_q, max(0.8, options.hold_s))
                        gripper = twist_open_q
                    hold(0.25, gripper)
                    q_rewind = q_turn_end.copy()
                    q_rewind[5] = twist_j6_start
                    rewind_lift_mm = twist_cfg["twist_rewind_lift_mm"]
                    if rewind_lift_mm > 1e-6:
                        z_curr = float(point[2]) + lift_m * (float(k + 1) / float(n_turns))
                        z_lift = z_curr + rewind_lift_mm * 0.001
                        if z_lift < options.min_z - 1e-4 or z_lift > options.max_z + 1e-4:
                            raise PlanError(
                                "marker %d twist rewind lift %d/%d z=%.3f m is outside [%.3f, %.3f] m"
                                % (index, k + 1, n_turns, z_lift, options.min_z, options.max_z))
                        lift_place = np.array([float(point[0]), float(point[1]),
                                               z_lift + float(tip_offsets[index - 1])], dtype=float)
                        q_lift_sol = _try_ik_pair(
                            lift_place, chosen_R,
                            pad_q_for_model(model, q_turn_end, n_arm),
                            start_seed,
                            "twist rewind lift %d.%d" % (index, k + 1),
                        )
                        q_lift_end = np.array(q_lift_sol[:n_arm], dtype=float)
                        q_lift_end[5] = twist_j6_end
                        q_lift_start = q_lift_end.copy()
                        q_lift_start[5] = twist_j6_start
                        if (not sweep.pose_safe(q_lift_end)
                                or not sweep.pose_safe(q_lift_start)
                                or not sweep.pose_safe(q_rewind)
                                or not sweep.path_safe(q_turn_end, q_lift_end)
                                or not sweep.path_safe(q_lift_end, q_lift_start)
                                or not sweep.path_safe(q_lift_start, q_rewind)):
                            raise PlanError("marker %d lifted twist rewind %d/%d violates worktop clearance"
                                            % (index, k + 1, n_turns))
                        seed = joint_leg(
                            q_turn_end,
                            {joint: q_lift_end[joint] - q_turn_end[joint] for joint in range(n_arm)},
                            sweep.seconds_for(q_turn_end, q_lift_end),
                            "rewind_lift %d.%d" % (index, k + 1), gripper)
                        seed = joint_leg(
                            q_lift_end,
                            {joint: q_lift_start[joint] - q_lift_end[joint] for joint in range(n_arm)},
                            sweep.seconds_for(q_lift_end, q_lift_start),
                            "rewind %d.%d" % (index, k + 1), gripper)
                        seed = joint_leg(
                            q_lift_start,
                            {joint: q_rewind[joint] - q_lift_start[joint] for joint in range(n_arm)},
                            sweep.seconds_for(q_lift_start, q_rewind),
                            "rewind_descend %d.%d" % (index, k + 1), gripper)
                    else:
                        if not sweep.pose_safe(q_rewind) or not sweep.path_safe(q_turn_end, q_rewind):
                            raise PlanError("marker %d twist rewind %d/%d violates worktop clearance"
                                            % (index, k + 1, n_turns))
                        seed = joint_leg(
                            q_turn_end,
                            {joint: q_rewind[joint] - q_turn_end[joint] for joint in range(n_arm)},
                            sweep.seconds_for(q_turn_end, q_rewind),
                            "rewind %d.%d" % (index, k + 1), gripper)
                    q_turn_start = q_rewind
                else:
                    probe_lift_mm = twist_cfg["twist_probe_lift_mm"]
                    if probe_lift_mm > 1e-6:
                        z_probe = float(point[2]) + lift_m + probe_lift_mm * 0.001
                        if z_probe < options.min_z - 1e-4 or z_probe > options.max_z + 1e-4:
                            raise PlanError(
                                "marker %d twist probe lift z=%.3f m is outside [%.3f, %.3f] m"
                                % (index, z_probe, options.min_z, options.max_z))
                        probe_place = np.array([float(point[0]), float(point[1]),
                                                z_probe + float(tip_offsets[index - 1])], dtype=float)
                        q_probe_sol = _try_ik_pair(
                            probe_place, chosen_R,
                            pad_q_for_model(model, q_turn_end, n_arm),
                            start_seed,
                            "twist probe %d" % index,
                        )
                        q_probe = np.array(q_probe_sol[:n_arm], dtype=float)
                        q_probe[5] = twist_j6_end
                        if not sweep.pose_safe(q_probe) or not sweep.path_safe(q_turn_end, q_probe):
                            raise PlanError("marker %d twist probe lift violates worktop clearance" % index)
                        seed = joint_leg(
                            q_turn_end,
                            {joint: q_probe[joint] - q_turn_end[joint] for joint in range(n_arm)},
                            max(0.8, sweep.seconds_for(q_turn_end, q_probe)),
                            "probe_lift %d" % index, gripper)
                        hold(0.40, gripper)
                    if twist_cfg["twist_release"]:
                        if abs(twist_open_q - gripper) > 1e-6:
                            if twist_open_q > gripper + 1e-6:
                                open_starts.append(float(state["t"]))
                            gripper_leg(twist_open_q, max(0.8, options.hold_s))
                            gripper = twist_open_q
                        hold(0.25, gripper)
        else:
            hold(0.25, gripper)
            if action == "grasp":
                next_gripper = marker_close
            elif action == "release":
                next_gripper = MOTOR7_OPEN
            else:
                next_gripper = gripper
            if abs(next_gripper - gripper) > 1e-6:
                if next_gripper > gripper + 1e-6:
                    open_starts.append(float(state["t"]))
                gripper_leg(next_gripper, max(0.8, options.hold_s))
                if action == "grasp" and next_gripper < gripper - 1e-6:
                    grasp_raw.append((index, float(state["t"]), float(next_gripper)))
            gripper = next_gripper
            # Hold 0.50 s after closing on a grasp so motor-7 kd/kp lag settles
            # while all arm joints are still stationary (v = 0) before retract.
            hold(0.50 if action == "grasp" else 0.25, gripper)
        marker_holds.append((hold_t0, state["t"]))
        if retract_above:
            current_q = np.array(waypoints[-1]["q"][:n_arm], dtype=float)
            if action == "twist":
                end_lift_m = (twist_cfg["twist_lift_mm"] + twist_cfg["twist_probe_lift_mm"]) * 0.001
                if end_lift_m > max(1e-6, options.approach - 0.02):
                    end_pt = np.array([float(point[0]), float(point[1]),
                                       float(point[2]) + end_lift_m], dtype=float)
                    ret_stage = stage_above(end_pt, options.approach, options.max_z)
                    ret_place = ret_stage + np.array([0.0, 0.0, tip_offsets[index - 1]])
                    ret_sol = _try_ik_pair(ret_place, chosen_R,
                                           pad_q_for_model(model, current_q, n_arm),
                                           start_seed, "retract %d" % index)
                    retract_target = np.array(ret_sol[:n_arm], dtype=float)
                    retract_target[5] = current_q[5]
                else:
                    retract_target = np.array(stage_q[:n_arm], dtype=float)
                    retract_target[5] = current_q[5]
                if not sweep.pose_safe(retract_target):
                    raise PlanError("the vertical retract pose from marker %d violates worktop clearance" % index)
            else:
                retract_target = np.array(stage_q[:n_arm], dtype=float)
            if not sweep.path_safe(current_q, retract_target):
                raise PlanError(
                    "the vertical retract from marker %d dips within a link radius of "
                    "the worktop; raise the marker or move the arm clear" % index)
            seed = joint_leg(
                current_q,
                {joint: retract_target[joint] - current_q[joint] for joint in range(n_arm)},
                sweep.seconds_for(current_q, retract_target),
                "retract %d" % index, gripper)

    # Return in joint space. When the sequence started parked (unparked=True),
    # return via the unparked staging pose (`start_seed`) before gently lowering
    # onto the physical J2/J3 zero stops so we never slam into the end-stops at
    # full cruise speed.
    q_last = np.array(waypoints[-1]["q"][:n_arm], dtype=float)
    q_home = np.array(q_start[:n_arm], dtype=float)
    q_unpark = np.array(start_seed[:n_arm], dtype=float)
    if unparked and float(np.max(np.abs(q_unpark - q_home))) > 1e-4 and sweep.path_safe(q_last, q_unpark):
        joint_leg(q_last, {index: q_unpark[index] - q_last[index] for index in range(n_arm)},
                  sweep.seconds_for(q_last, q_unpark), "return", gripper)
        park_s = max(1.0, sweep.seconds_for(q_unpark, q_home))
        joint_leg(q_unpark, {index: q_home[index] - q_unpark[index] for index in range(n_arm)},
                  park_s, "park", gripper)
    else:
        if not sweep.path_safe(q_last, q_home):
            raise PlanError("the return from marker %d to the start pose dips within a "
                            "link radius of the worktop; move the arm clear and retry"
                            % len(points))
        joint_leg(q_last, {index: q_home[index] - q_last[index] for index in range(n_arm)},
                  sweep.seconds_for(q_last, q_home), "return", gripper)

    close_text = ("close to %.2f rad" % odd_close if options.close_width_mm is None
                  else "close to %.1f mm" % options.close_width_mm)
    total_vias = sum(len(marker_vias) for marker_vias in vias)
    if vertical_entry:
        steps = ("%d markers: stage %.0f mm above, descend vertically, retract vertically; "
                 "gripper open, %s on odd, open on even; return"
                 % (len(points), options.approach * 1000, close_text))
    else:
        steps = ("%d markers: stage %.0f mm in front and slide in on odd, direct on even; "
                 "gripper open, %s on odd, open on even; return"
                 % (len(points), options.approach * 1000, close_text))
    if total_vias:
        steps += "; %d via points passed through without stopping" % total_vias
    provenance = {
        "sequence": True,
        # Defaults for a CLI surface target; the gateway sends tip points with
        # zero hover and a per-target tip offset.
        "hover_m": float(options.hover_m),
        "tip_m": float(options.tip_m),
        "targets": [
            {"point": [float(v) for v in point],
             "flange_point": [float(v) for v in flange_points[index]],
             "hover_m": float(hovers[index]),
             "tip_offset_m": float(tip_offsets[index]),
             "surface_point": targets[index].get("surface_point"),
             "tap_height_m": targets[index].get("tap_height_m"),
             "capture": targets[index].get("capture"),
             "source": targets[index].get("source"),
             "tap": targets[index].get("tap"),
             "action": marker_actions[index],
             "yaw_deg": yaw_degrees[index],
             "close_width_mm": marker_close_widths[index],
             # Via points travelled on the way to this marker: tip points,
             # flange points, and the raw IK solutions pre-compensation.
             "via": [[float(v) for v in via] for via in vias[index]],
             "via_flange_points": [[float(v) for v in via]
                                   for via in via_flange_points[index]],
             "via_q_ik": via_q_ik[index],
             # The raw IK solution at this marker, pre-compensation: the oracle
             # measures |FK(q_ik) - flange_point| as the solver's residual.
             "q_ik": marker_q_ik[index],
             # The marker's hold span on the plan clock: the oracle matches its
             # hold window to this target by time, exactly.
             "hold_t_start": marker_holds[index][0],
             "hold_t_end": marker_holds[index][1]}
            for index, point in enumerate(points)
        ],
        "tool_axis": sequence_axis,
        "entry": effective_entry,
        "yaw_deg": options.yaw,
        "marker_yaw_deg": yaw_degrees,
        "marker_pitch_deg": pitch_degrees,
        "marker_actions": marker_actions,
        "gripper": {"open": MOTOR7_OPEN, "half": MOTOR7_HALF,
                    "closed": MOTOR7_CLOSED, "odd_close": odd_close},
    }
    if total_vias:
        provenance["via_corner_radius_rad"] = traj.CORNER_RADIUS_RAD
    waypoints = compensate_waypoints(waypoints, options, model, n_arm, lower, upper,
                                     dyn_data=dyn_data,
                                     vertical_entry=vertical_entry)
    total_t = float(state["t"])
    grasp_checks = []
    for marker, close_end_t, target_q in grasp_raw:
        limit_t = next((t for t in open_starts if t > close_end_t + 1e-6), total_t)
        t_start = close_end_t + 0.30
        t_end = min(close_end_t + 0.50, limit_t - 0.10)
        if t_end < t_start + 0.08:
            t_start = max(close_end_t + 0.15, t_end - 0.20)
        if t_end > t_start + 0.04:
            grasp_checks.append({
                "marker": int(marker),
                "t_start": round(t_start, 3),
                "t_end": round(t_end, 3),
                "close_end_t": round(close_end_t, 3),
                "target_q": round(target_q, 4),
            })
    extra = {
        "capture": provenance,
        "tool_axis": sequence_axis,
        "entry": effective_entry,
        "yaw_deg": options.yaw,
        "marker_yaw_deg": yaw_degrees,
        "marker_pitch_deg": pitch_degrees,
        "dynamics": {
            "source": "reBotArm_control_py.compute_generalized_gravity (Pinocchio RNEA)",
            "tau": "gravity torque of the planned pose, per waypoint",
        },
    }
    if grasp_checks:
        extra["grasp_checks"] = grasp_checks
    payload = traj.build(
        waypoints, options.hz,
        [[float(lo), float(hi)] for lo, hi in zip(lower, upper)] + [[-0.1, 5.0]],
        steps,
        extra=extra,
    )
    stats = traj.validate(payload)
    radii = [float(np.linalg.norm(point[:2])) for point in points]
    summary = {
        "markers": len(points),
        "targets": [[float(v) for v in point] for point in points],
        "flange_points": [[float(v) for v in point] for point in flange_points],
        "q_ik": marker_q_ik,
        "via_counts": [len(marker_vias) for marker_vias in vias],
        "via_points": total_vias,
        "via_q_ik": via_q_ik,
        "radii": radii,
        "hover_m": float(options.hover_m),
        "hovers_m": [float(value) for value in hovers],
        "tap_heights_m": [target.get("tap_height_m") for target in targets],
        "tip_offsets_m": [float(value) for value in tip_offsets],
        "tip_m": (float(tip_offsets[0]) if tip_offsets
                  and all(abs(value - tip_offsets[0]) < 1e-9 for value in tip_offsets)
                  else None),
        "start_tcp": [float(v) for v in p_start],
        "waypoints": stats["waypoints"],
        "duration_s": stats["duration_s"],
        "worst_ik_m": worst["residual"],
        "worst_ik_at": worst["where"] or None,
        "peak_tau": stats["peak_tau"],
        "max_step_rad": stats["max_step_rad"],
        "unparked": unparked,
    }
    plan_warnings = []
    for idx, (r, p_deg) in enumerate(zip(radii, pitch_degrees), start=1):
        w = _inner_horizontal_pitch_warning("target %d" % idx, r, effective_entry, p_deg)
        if w:
            plan_warnings.append(w)
    if plan_warnings:
        summary["warnings"] = plan_warnings
    return payload, summary


def describe_sequence(summary):
    lines = ["Marker sequence: %d markers, gripper open -> close/odd -> open/even"
             % summary["markers"]]
    for index, (point, radius) in enumerate(zip(summary["targets"], summary["radii"]),
                                            start=1):
        tap_heights = summary.get("tap_heights_m") or []
        tap_height = tap_heights[index - 1] if index <= len(tap_heights) else None
        tip_offsets = summary.get("tip_offsets_m") or []
        tip_offset = tip_offsets[index - 1] if index <= len(tip_offsets) else None
        if tap_height is not None:
            height_text = "tap %.0f mm" % (float(tap_height) * 1000)
        elif abs(float(summary["hovers_m"][index - 1])) > 1e-9:
            height_text = "offset %.0f mm" % (summary["hovers_m"][index - 1] * 1000)
        else:
            height_text = ""
        tip_text = "" if tip_offset is None else ", tip +%.0f mm" % (float(tip_offset) * 1000)
        via_counts = summary.get("via_counts") or []
        via_count = via_counts[index - 1] if index <= len(via_counts) else 0
        via_text = "" if not via_count else ", %d via" % via_count
        lines.append("  marker %2d : [%+.4f %+.4f %+.4f] m (%.3f m from the base axis), "
                     "%s%s%s" % (index, point[0], point[1], point[2], radius,
                                 height_text, tip_text, via_text))
    lines += [
        "  waypoints  : %d over %.2f s" % (summary["waypoints"], summary["duration_s"]),
        "  worst IK   : %.4f m at %s" % (summary["worst_ik_m"],
                                          summary["worst_ik_at"] or "-"),
        "  peak |tau| : %.2f N.m" % summary["peak_tau"],
        "  max step   : %.3f rad" % summary["max_step_rad"],
    ]
    return "\n".join(lines)


def describe(summary):
    lines = ["Pinocchio plan for a tapped target",
             "  start tcp   : [%+.4f %+.4f %+.4f] m" % tuple(summary["start_tcp"])]
    if summary["unparked"]:
        lines.append("  unpark tcp  : [%+.4f %+.4f %+.4f] m" % tuple(summary["unpark_tcp"]))
    lines += [
        "  target      : [%+.4f %+.4f %+.4f] m (%.3f m from the base axis)"
        % (*summary["target"], summary["radius"]),
        "  orientation : %s%s" % (summary["tool_axis"],
                                  "" if summary["yaw_deg"] == 0 else
                                  ", yawed %+.0f deg" % summary["yaw_deg"]),
        "  waypoints   : %d over %.2f s" % (summary["waypoints"], summary["duration_s"]),
        "  worst IK    : %.4f m at %s" % (summary["worst_ik_m"], summary["worst_ik_at"] or "-"),
        "  peak |tau|  : %.2f N.m" % summary["peak_tau"],
        "  max step    : %.3f rad" % summary["max_step_rad"],
    ]
    if summary.get("flange_point") is not None:
        lines.append("  flange      : [%+.4f %+.4f %+.4f] m (tip offset %.0f mm)"
                     % (*summary["flange_point"], summary["tip_m"] * 1000))
    if summary.get("hover_m") is not None:
        lines.append("  hover       : %.0f mm above the target"
                     % (summary["hover_m"] * 1000))
    if summary.get("tap_height_m") is not None:
        lines.append("  tap height  : %.0f mm above the worktop"
                     % (summary["tap_height_m"] * 1000))
    return "\n".join(lines)


def add_arguments(parser):
    parser.add_argument("--joints", required=True, help="rebot-edge dump output")
    parser.add_argument("--target", default="", help="target.json from locate_target.py")
    parser.add_argument("--out", default="", help="trajectory JSON to write")
    parser.add_argument("--urdf", default="", help="override the URDF path")
    parser.add_argument("--hz", type=float, default=traj.DEFAULT_HZ,
                        help="waypoint stream rate, Hz (default %.0f)" % traj.DEFAULT_HZ)
    parser.add_argument("--approach", type=float, default=0.06,
                        help="standoff in front of the target (toward the base), m; "
                             "the gripper slides forward into the grasp at the target's height")
    parser.add_argument("--approach-s", type=float, default=3.0)
    parser.add_argument("--slide-s", type=float, default=1.5,
                        help="duration of the slide-in leg, s")
    parser.add_argument("--grasp-q", type=float, default=2.0,
                        help="motor 7 angle after closing, rad (6 cm is 2.46)")
    parser.add_argument("--close-width-mm", type=float, default=None,
                        help="jaw opening to close to, mm; overrides --grasp-q for the "
                             "pick and the sequence's odd markers (uncalibrated pinion "
                             "initial value)")
    parser.add_argument("--open-q", type=float, default=MOTOR7_OPEN)
    parser.add_argument("--grasp-s", type=float, default=1.2)
    parser.add_argument("--hold-s", type=float, default=0.6)
    parser.add_argument("--lift", type=float, default=0.10, help="lift height after closing, m")
    parser.add_argument("--lift-s", type=float, default=1.5)
    parser.add_argument("--return-s", type=float, default=3.0)
    parser.add_argument("--tool-axis", default="current", choices=sorted(TOOL_AXES) + ["current"],
                        help="local axis that should point at the table (see --inspect)")
    parser.add_argument("--yaw", type=float, default=0.0, help="rotation about base z, deg")
    parser.add_argument("--unpark-j2", type=float, default=0.0,
                        help="joint-space shoulder lift before the Cartesian move, deg")
    parser.add_argument("--unpark-j3", type=float, default=8.0,
                        help="joint-space elbow lift before the Cartesian move, deg "
                             "(the guide's peel; the parked pose sits on this stop)")
    parser.add_argument("--unpark-s", type=float, default=2.0)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--ik-pos-tol", type=float, default=0.002,
                        help="accept an IK result that lands within this distance, m "
                             "(the arm's own repeatability is ~23 mm)")
    parser.add_argument("--ik-angle-tol", type=float, default=0.5,
                        help="and within this orientation error, deg")
    parser.add_argument("--payload", type=float, default=0.0, help="held mass at the tool frame, kg")
    parser.add_argument("--min-z", type=float, default=None,
                        help="minimum target z, m (default: %.2f)" % DEFAULT_MIN_Z)
    parser.add_argument("--max-z", type=float, default=0.95)
    parser.add_argument("--max-reach", type=float, default=0.75)
    parser.add_argument("--no-return", action="store_true")
    parser.add_argument("--print-only", action="store_true")
    parser.add_argument("--inspect", action="store_true", help="print the tool axes and exit")


def options_from_args(args) -> Options:
    min_z = DEFAULT_MIN_Z if args.min_z is None else args.min_z
    return Options(
        hz=args.hz, approach=args.approach, approach_s=args.approach_s,
        slide_s=args.slide_s, grasp_q=args.grasp_q, open_q=args.open_q,
        close_width_mm=args.close_width_mm,
        grasp_s=args.grasp_s, hold_s=args.hold_s, lift=args.lift, lift_s=args.lift_s,
        return_s=args.return_s, tool_axis=args.tool_axis, yaw=args.yaw,
        payload=args.payload, min_z=min_z, max_z=args.max_z, max_reach=args.max_reach,
        no_return=args.no_return, unpark_j2=args.unpark_j2, unpark_j3=args.unpark_j3,
        unpark_s=args.unpark_s, ik_pos_tol=args.ik_pos_tol, ik_angle_tol=args.ik_angle_tol,
        urdf=args.urdf, quiet=args.quiet,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Plan to a tapped target.")
    add_arguments(parser)
    args = parser.parse_args(argv)

    if args.inspect:
        model = load_robot_model(args.urdf or None)
        frame = get_end_effector_frame_id(model)
        n_arm = get_arm_joint_count(model, frame)
        with open(args.joints, "r", encoding="utf-8") as handle:
            dump = json.load(handle)
        q_start, _ = posture(dump)
        lower = np.asarray(model.lowerPositionLimit[:n_arm], dtype=float)
        upper = np.asarray(model.upperPositionLimit[:n_arm], dtype=float)
        q = pad_q_for_model(model, np.clip(q_start, lower, upper), n_arm)
        _, R0, T0 = compute_fk(model, q)
        inspect_frame(R0, T0[:3, 3])
        return 0

    if not args.target:
        raise SystemExit("--target is required (tap in the viewer, or run locate_target.py)")

    with open(args.joints, "r", encoding="utf-8") as handle:
        dump = json.load(handle)
    with open(args.target, "r", encoding="utf-8") as handle:
        target = json.load(handle)

    try:
        payload, summary = plan(dump, target, options_from_args(args))
    except PlanError as error:
        raise SystemExit(str(error)) from error

    print(describe(summary))

    if args.print_only:
        print("  (--print-only: not written)")
        return 0
    if not args.out:
        raise SystemExit("--out is required to write the trajectory")

    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, separators=(",", ":"))
    print("  wrote       : %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
