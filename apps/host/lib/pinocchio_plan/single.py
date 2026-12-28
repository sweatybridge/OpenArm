"""Single-target Pinocchio CLIK and trajectory builder."""
from __future__ import annotations

import math

import numpy as np
import pinocchio as pin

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

import sweep
import traj

from .common import (
    Options,
    PlanError,
    _arm_joint_indices,
    _fk_with_data,
    _gravity_with_data,
    _ik_refusal_advice,
    _inner_horizontal_pitch_warning,
    _pack_arm_q,
    blend_rotation,
    clamp_start_pose_strict,
    close_angle,
    compensate_waypoints,
    nominal_pitch_deg,
    pitch_deltas,
    posture,
    resolve_entry,
    roty,
    stage_above,
    stage_in_front,
    target_hover,
    target_tip_offset,
    validate_ik_tolerances,
    validate_target_meta,
    validate_workspace_bounds,
    work_orientation,
)


def plan(dump, target, options: Options, log: Callable[[str], None] = print):
    """Build the trajectory payload for one target. Returns (payload, summary)."""
    validate_ik_tolerances(options)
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
    clamped = clamp_start_pose_strict(q_start, lower, upper)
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
    # Honor the operator's min_z floor in both hover and pick modes (never clamp down to 2 mm).
    floor, max_z, max_reach = validate_workspace_bounds(options)
    judged = tip_point if options.hover else point
    if judged[2] < floor - 1e-9:
        raise PlanError("target z %.4f is below the minimum %.4f: refusing to plan into "
                        "the table" % (judged[2], floor))
    if judged[2] > max_z:
        raise PlanError("target z %.3f is above --max-z %.3f" % (judged[2], max_z))
    if not options.hover:
        lift_z = float(point[2]) + float(options.lift)
        if not math.isfinite(lift_z) or lift_z < floor - 1e-9 or lift_z > max_z + 1e-9:
            raise PlanError("lift target z %.4f is outside [%.4f, %.4f]"
                            % (lift_z, floor, max_z))
    if radius > max_reach:
        raise PlanError("target is %.3f m from the base axis, above --max-reach %.2f"
                        % (radius, max_reach))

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
        q_unpark = q_start.copy()
        for k, v in unpark.items():
            q_unpark[k] += v
        if not sweep.path_safe(q_start, q_unpark):
            raise PlanError("the unpark leg dips within a link radius of the worktop or self-collides")
        seed = joint_leg(q.copy(), unpark, options.unpark_s, "unpark")
        _, R0, T_unparked = _fk_with_data(model, ik_data, frame, seed)
        p0 = T_unparked[:3, 3].copy()
        R_work = work_orientation(R0, options.tool_axis, options.yaw)
    else:
        append(q.copy(), gripper_start)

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
        # Check the actual emitted Cartesian waypoints (not just endpoint chords)
        # on approach, slide, lift, return, and park legs.
        leg_start = max(0, len(waypoints) - 1)
        seed = cartesian(p0, pre, R0, R_work, options.approach_s, 0.4, seed, "approach")
        if not sweep.samples_safe(wp["q"][:n_arm] for wp in waypoints[leg_start:]):
            raise PlanError("the approach to the staging point dips within a link radius "
                            "of the worktop or self-collides; move the arm clear and retry")
        leg_start = max(0, len(waypoints) - 1)
        seed = cartesian(pre, point, R_work, R_work, options.slide_s, 1.0, seed, "slide")
        if not sweep.samples_safe(wp["q"][:n_arm] for wp in waypoints[leg_start:]):
            raise PlanError("the slide-in to the target dips within a link radius of the "
                            "worktop or self-collides; raise the target or move the arm clear")
        grip_q = close_angle(options, options.grasp_q)
        gripper_leg(grip_q, options.grasp_s)
        hold_start = state["t"]
        hold(options.hold_s)
        hold_end = state["t"]
        leg_start = max(0, len(waypoints) - 1)
        seed = cartesian(point, point + np.array([0.0, 0.0, options.lift]),
                         R_work, R_work, options.lift_s, 1.0, seed, "lift")
        if not sweep.samples_safe(wp["q"][:n_arm] for wp in waypoints[leg_start:]):
            raise PlanError("the vertical lift from the target dips within a link radius "
                            "of the worktop or self-collides; adjust lift height or retry")
        if not options.no_return:
            leg_start = max(0, len(waypoints) - 1)
            seed = cartesian(point + np.array([0.0, 0.0, options.lift]), p0,
                             R_work, R0, options.return_s, 0.4, seed, "return")
            if not sweep.samples_safe(wp["q"][:n_arm] for wp in waypoints[leg_start:]):
                raise PlanError("the return leg dips within a link radius of the worktop "
                                "or self-collides; move the arm clear and retry")
            gripper_leg(options.open_q, options.grasp_s)
            if unparked:
                leg_start = max(0, len(waypoints) - 1)
                joint_leg(np.array(waypoints[-1]["q"][:n_arm], dtype=float),
                          {k: -v for k, v in unpark.items()}, options.unpark_s, "park")
                if not sweep.samples_safe(wp["q"][:n_arm] for wp in waypoints[leg_start:]):
                    raise PlanError("the park leg dips within a link radius of the worktop "
                                    "or self-collides")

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
    if not sweep.samples_safe(wp["q"][:n_arm] for wp in waypoints):
        raise PlanError("sag-compensated trajectory violates worktop or self-collision clearance")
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
