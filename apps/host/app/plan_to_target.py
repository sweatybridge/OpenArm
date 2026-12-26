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
import sys
from pathlib import Path

import numpy as np

from reBotArm_control_py.kinematics.forward_kinematics import compute_fk
from reBotArm_control_py.kinematics.robot_model import (
    get_arm_joint_count,
    get_end_effector_frame_id,
    load_robot_model,
    pad_q_for_model,
)

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import traj  # noqa: E402
from pinocchio_plan import (  # noqa: E402, F401
    GRIPPER_MAX_WIDTH_MM,
    GRIPPER_RAD_PER_MM,
    INNER_HORIZONTAL_WARN_PITCH_DEG,
    INNER_HORIZONTAL_WARN_RADIUS_M,
    MARKER_ACTIONS,
    MAX_VIAS,
    MOTOR7_CLOSED,
    MOTOR7_HALF,
    MOTOR7_OPEN,
    Options,
    PlanError,
    TOOL_AXES,
    TWIST_DEFAULT_DEG,
    TWIST_DEFAULT_REWIND_LIFT_MM,
    TWIST_DEFAULT_STEP_DEG,
    TWIST_MAX_ABS_DEG,
    TWIST_MAX_LIFT_MM,
    TWIST_MAX_OPEN_WIDTH_MM,
    TWIST_MAX_PROBE_LIFT_MM,
    TWIST_MAX_REWIND_LIFT_MM,
    TWIST_MAX_STEP_DEG,
    TWIST_MIN_ABS_DEG,
    TWIST_MIN_LIFT_MM,
    TWIST_MIN_OPEN_WIDTH_MM,
    TWIST_MIN_STEP_DEG,
    _arm_joint_indices,
    _fk_with_data,
    _gravity_with_data,
    _ik_refusal_advice,
    _inner_horizontal_pitch_warning,
    _pack_arm_q,
    blend_rotation,
    close_angle,
    close_angle_for_width,
    compensate_waypoints,
    inspect_frame,
    marker_orientation,
    nominal_pitch_deg,
    pitch_deltas,
    plan,
    plan_sequence,
    posture,
    resolve_entry,
    resolve_marker_action,
    resolve_marker_yaw,
    resolve_twist_params,
    rotation_between,
    rotx,
    roty,
    rotz,
    stage_above,
    stage_in_front,
    target_hover,
    target_tip_offset,
    validate_target_meta,
    work_orientation,
    wrap_yaw_near,
)
from sweep import DEFAULT_MIN_Z  # noqa: E402, F401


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
