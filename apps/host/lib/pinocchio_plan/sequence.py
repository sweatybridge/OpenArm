"""Multi-marker Pinocchio sequence planner (grasp/release/press/slide/twist/via)."""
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
    MAX_VIAS,
    MOTOR7_CLOSED,
    MOTOR7_HALF,
    MOTOR7_OPEN,
    Options,
    PlanError,
    _arm_joint_indices,
    _fk_with_data,
    _gravity_with_data,
    _ik_refusal_advice,
    _inner_horizontal_pitch_warning,
    _pack_arm_q,
    clamp_start_pose_strict,
    close_angle,
    close_angle_for_width,
    compensate_waypoints,
    marker_orientation,
    nominal_pitch_deg,
    pitch_deltas,
    posture,
    resolve_entry,
    resolve_marker_action,
    resolve_marker_yaw,
    resolve_twist_params,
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
    validate_ik_tolerances(options)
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
    q_start = clamp_start_pose_strict(q_start, lower, upper)
    min_z, max_z, max_reach = validate_workspace_bounds(options)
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
        if tip_point[2] < min_z - 1e-9:
            raise PlanError("marker %d: tip z %.4f is below the minimum %.4f"
                            % (index, tip_point[2], min_z))
        if tip_point[2] > max_z:
            raise PlanError("marker %d: tip z %.3f is above --max-z %.3f"
                            % (index, tip_point[2], max_z))
        if radius > max_reach:
            raise PlanError("marker %d: target is %.3f m from the base axis, above "
                            "--max-reach %.2f" % (index, radius, max_reach))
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
            if via_point[2] < min_z - 1e-9:
                raise PlanError("marker %d via %d: tip z %.4f is below the minimum %.4f"
                                % (index, via_index, via_point[2], min_z))
            if via_point[2] > max_z:
                raise PlanError("marker %d via %d: tip z %.3f is above --max-z %.3f"
                                % (index, via_index, via_point[2], max_z))
            if float(np.linalg.norm(via_point[:2])) > max_reach:
                raise PlanError("marker %d via %d: point is %.3f m from the base axis, "
                                "above --max-reach %.2f"
                                % (index, via_index,
                                   float(np.linalg.norm(via_point[:2])), max_reach))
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
        q_unpark = q_start.copy()
        for k, v in unpark.items():
            q_unpark[k] += v
        if not sweep.path_safe(q_start, q_unpark):
            raise PlanError("the unpark leg dips within a link radius of the worktop or self-collides")
        seed = joint_leg(q.copy(), unpark, options.unpark_s, "unpark", gripper)
        _, R0, _ = _fk_with_data(model, ik_data, frame, seed)
    elif not waypoints:
        append(q.copy(), gripper)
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
    if (unparked
            and float(np.max(np.abs(q_unpark - q_home))) > 1e-4
            and sweep.path_safe(q_last, q_unpark)
            and sweep.path_safe(q_unpark, q_home)):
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
    if not sweep.samples_safe(wp["q"][:n_arm] for wp in waypoints):
        raise PlanError("sag-compensated trajectory violates worktop or self-collision clearance")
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
