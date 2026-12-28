//! Single-target hover (`rebot_plan`) and multi-marker (`rebot_plan_sequence`) planners.

use pgrx::prelude::*;
use serde_json::{json, Value};

use crate::config::Config;

use super::clik::{PlanCtx, Planner};
use super::sag::{compensate, inner_horizontal_pitch_warning, kp_vector};
use super::traj::{
    build_payload, limits7, opt_b, opt_f, opt_nonneg_f, opt_s, read_posture, seconds_for,
};
use super::{
    arr3, close_angle, json_v3, marker_orientation, nominal_pitch_deg, pitch_deltas,
    resolve_entry, resolve_marker_action, resolve_marker_yaw, resolve_twist_params, roty,
    stage_above, stage_in_front, validate_duration, validate_hz, work_orientation, KP_DEFAULT,
    MAX_VIAS, V3,
};

// ── single-target hover plan (rebot_plan) ────────────────────────────────── //

#[pg_extern(immutable, parallel_safe)]
fn rebot_plan(
    urdf: &str,
    dump: pgrx::JsonB,
    target: pgrx::JsonB,
    options: pgrx::JsonB,
    snap: pgrx::JsonB,
    config: pgrx::JsonB,
) -> pgrx::JsonB {
    let cfg = Config::from_json(&config.0);
    let dump = dump.0;
    let target = target.0;
    let options = options.0;
    let snap = snap.0;
    let ctx = PlanCtx::new(urdf, cfg.clone());

    let (mut q_start, gripper_start) = read_posture(&dump, &cfg, false);
    for j in 0..6 {
        let [lo, hi] = cfg.limits[j];
        let exc = (lo - q_start[j]).max(q_start[j] - hi).max(0.0);
        if exc > 0.02 {
            panic!(
                "start pose motor {} ({:.4} rad) outside joint limits [{lo:.3}, {hi:.3}] by {:.1} mrad (max 20 mrad)",
                j + 1,
                q_start[j],
                exc * 1000.0
            );
        }
        q_start[j] = q_start[j].clamp(lo, hi);
    }
    let ee_start = ctx.pose(&q_start);
    let p_start = ee_start.translation.vector;
    let mut p0 = p_start;
    let mut r0 = *ee_start.rotation.to_rotation_matrix().matrix();

    if target.get("format").and_then(|v| v.as_str()) != Some("rebot-target") {
        panic!("not a rebot-target file");
    }
    let point = json_v3(&target["point"], "target.point");
    let hover_m = opt_nonneg_f(&target, "hover_m", opt_nonneg_f(&options, "hover_m", cfg.default_min_z));
    let tip_offset_m = opt_nonneg_f(&target, "tip_offset_m", opt_nonneg_f(&options, "tip_m", 0.0));
    let is_tip = target.get("point_frame").and_then(|v| v.as_str()) == Some("tip");
    let hover = opt_b(&options, "hover", true);
    let lift_m = if is_tip || !hover { 0.0 } else { hover_m };
    let tip_point = point + V3::new(0.0, 0.0, lift_m);
    let flange_point = tip_point + V3::new(0.0, 0.0, tip_offset_m);
    let radius = (point.x * point.x + point.y * point.y).sqrt();
    let min_z = opt_f(&options, "min_z", cfg.default_min_z);
    let max_z = opt_f(&options, "max_z", 0.95);
    let max_reach = opt_f(&options, "max_reach", 0.75);
    if !min_z.is_finite() || min_z < 0.0 {
        panic!("min_z must be finite and >= 0, got {min_z}");
    }
    if !max_z.is_finite() || max_z < min_z {
        panic!("max_z must be finite and >= min_z ({min_z}), got {max_z}");
    }
    if !max_reach.is_finite() || max_reach <= 0.0 {
        panic!("max_reach must be finite and > 0, got {max_reach}");
    }
    let judged = if hover { tip_point } else { point };
    let floor = min_z;
    if judged.z < floor - 1e-9 {
        panic!(
            "target z {:.4} is below the minimum {floor:.4}: refusing to plan into the table",
            judged.z
        );
    }
    if judged.z > max_z {
        panic!("target z {:.3} is above --max-z {max_z:.3}", judged.z);
    }
    if radius > max_reach {
        panic!(
            "target is {radius:.3} m from the base axis, above --max-reach {max_reach:.2}"
        );
    }

    let tool_axis = opt_s(&options, "tool_axis", "current").to_string();
    let entry_opt = opt_s(&options, "entry", "auto").to_string();
    let approach = opt_nonneg_f(&options, "approach", 0.06);
    let yaw = opt_f(&options, "yaw", 0.0);
    let hz = validate_hz(opt_f(&options, "hz", cfg.default_hz));
    let hold_s = validate_duration(opt_f(&options, "hold_s", 0.6), "hold_s");
    let no_return = opt_b(&options, "no_return", false);
    let unpark_j2 = opt_f(&options, "unpark_j2", 0.0);
    let unpark_j3 = opt_f(&options, "unpark_j3", 8.0);
    let unpark_s = validate_duration(opt_f(&options, "unpark_s", 2.0), "unpark_s");
    let ik_pos_tol = opt_f(&options, "ik_pos_tol", 0.002);
    let ik_angle_tol = opt_f(&options, "ik_angle_tol", 0.5);
    if !ik_pos_tol.is_finite() || ik_pos_tol <= 0.0 || ik_pos_tol > 0.015 {
        panic!("ik_pos_tol must be finite in (0, 0.015] m, got {ik_pos_tol}");
    }
    if !ik_angle_tol.is_finite() || ik_angle_tol <= 0.0 || ik_angle_tol > 5.0 {
        panic!("ik_angle_tol must be finite in (0, 5.0] deg, got {ik_angle_tol}");
    }
    let kp_spec = opt_s(&options, "kp_spec", KP_DEFAULT).to_string();
    let kp = kp_vector(&kp_spec);

    let mut unpark = [0.0; 6];
    unpark[1] = unpark_j2.to_radians();
    unpark[2] = unpark_j3.to_radians();
    let unparked = unpark.iter().any(|v| v.abs() > 1e-9);

    let mut pl = Planner::new(&ctx, hz, q_start, gripper_start, ik_pos_tol, ik_angle_tol);

    let mut seed = q_start;
    if unparked {
        let mut q_unpark = q_start;
        for j in 0..6 {
            q_unpark[j] += unpark[j];
        }
        if !ctx.path_safe(&q_start, &q_unpark) {
            panic!("the unpark leg violates worktop or self-collision clearance");
        }
        seed = pl.joint_leg(&q_start, &unpark, unpark_s, gripper_start);
        let ee = ctx.pose(&seed);
        p0 = ee.translation.vector;
        r0 = *ee.rotation.to_rotation_matrix().matrix();
    }

    let (report_axis, report_yaw, report_entry, report_pitch, hold_start, hold_end) = if hover {
        let hover_axis = if tool_axis == "current" {
            "z-".to_string()
        } else {
            tool_axis.clone()
        };
        let hover_yaw = if tool_axis == "current" || (hover_axis == "x+" && yaw.abs() < 1e-9) {
            point.y.atan2(point.x).to_degrees()
        } else {
            yaw
        };
        let effective_entry = resolve_entry(&entry_opt, &hover_axis);
        let r_hover_nom = work_orientation(&r0, &hover_axis, hover_yaw);
        let stage_place_opt = if effective_entry == "vertical" && approach > 1e-6 {
            let stage_point = stage_above(&tip_point, approach, max_z);
            Some(stage_point + V3::new(0.0, 0.0, tip_offset_m))
        } else {
            None
        };
        let mut solved: Option<([f64; 6], Option<[f64; 6]>, f64)> = None;
        let mut first_err: Option<String> = None;
        for &delta in pitch_deltas(&hover_axis) {
            let r_try = if delta.abs() < 1e-9 {
                r_hover_nom
            } else {
                r_hover_nom * roty(delta)
            };
            let prev_worst = pl.worst_residual;
            let prev_where = pl.worst_where.clone();
            match pl.try_ik_with_fallback(&flange_point, &r_try, &seed, &q_start, "hover") {
                Ok(tq) => {
                    if let Some(sp) = stage_place_opt {
                        match pl.try_ik_with_fallback(&sp, &r_try, &tq, &seed, "above") {
                            Ok(sq) => {
                                solved = Some((tq, Some(sq), nominal_pitch_deg(&hover_axis) + delta));
                                break;
                            }
                            Err(e) => {
                                pl.worst_residual = prev_worst;
                                pl.worst_where = prev_where;
                                if first_err.is_none() {
                                    first_err = Some(e);
                                }
                            }
                        }
                    } else {
                        solved = Some((tq, None, nominal_pitch_deg(&hover_axis) + delta));
                        break;
                    }
                }
                Err(e) => {
                    pl.worst_residual = prev_worst;
                    pl.worst_where = prev_where;
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        let (target_q, stage_q, chosen_pitch) = solved.unwrap_or_else(|| {
            let base = first_err.unwrap_or_else(|| "IK failed".to_string());
            if let Some(advice) = pl.ik_refusal_advice(
                &tip_point,
                tip_offset_m,
                &r0,
                &hover_axis,
                hover_yaw,
                approach,
                min_z,
                max_z,
                max_reach,
                &seed,
                &q_start,
            ) {
                panic!("{base} {advice}");
            }
            panic!("{base}");
        });
        let current_q = pl.last_q6();
        if let Some(sq) = stage_q {
            if !ctx.path_safe(&current_q, &sq) {
                panic!(
                    "the leg above the tap dips within a link radius of the worktop; tap a point further out or move the arm clear"
                );
            }
            let mut d = [0.0; 6];
            for j in 0..6 {
                d[j] = sq[j] - current_q[j];
            }
            pl.joint_leg(&current_q, &d, seconds_for(&current_q, &sq, &cfg), gripper_start);
            let q_above = pl.last_q6();
            if !ctx.path_safe(&q_above, &target_q) {
                panic!(
                    "the vertical descent to the tap dips within a link radius of the worktop; raise the target or move the arm clear"
                );
            }
            for j in 0..6 {
                d[j] = target_q[j] - q_above[j];
            }
            pl.joint_leg(&q_above, &d, seconds_for(&q_above, &target_q, &cfg), gripper_start);
        } else {
            if !ctx.path_safe(&current_q, &target_q) {
                panic!(
                    "the leg to the tap dips within a link radius of the worktop; tap a point further out or move the arm clear"
                );
            }
            let mut delta = [0.0; 6];
            for j in 0..6 {
                delta[j] = target_q[j] - current_q[j];
            }
            pl.joint_leg(
                &current_q,
                &delta,
                seconds_for(&current_q, &target_q, &cfg),
                gripper_start,
            );
        }
        let hs = pl.t;
        pl.hold(hold_s);
        let he = pl.t;
        if let Some(sq) = stage_q {
            let q_at = pl.last_q6();
            if !ctx.path_safe(&q_at, &sq) {
                panic!(
                    "the vertical retract from the tap dips within a link radius of the worktop; move the arm clear and retry"
                );
            }
            let mut d = [0.0; 6];
            for j in 0..6 {
                d[j] = sq[j] - q_at[j];
            }
            pl.joint_leg(&q_at, &d, seconds_for(&q_at, &sq, &cfg), gripper_start);
        }
        if !no_return {
            let q_last = pl.last_q6();
            if !ctx.path_safe(&q_last, &seed) {
                panic!(
                    "the return to the start pose dips within a link radius of the worktop; move the arm clear and retry"
                );
            }
            let mut d = [0.0; 6];
            for j in 0..6 {
                d[j] = seed[j] - q_last[j];
            }
            pl.joint_leg(
                &q_last,
                &d,
                seconds_for(&q_last, &seed, &cfg),
                gripper_start,
            );
        }
        (hover_axis, hover_yaw, effective_entry, chosen_pitch, hs, he)
    } else {
        panic!("rebot_plan currently implements the hover branch (the gateway tap path)");
    };

    let compensated = compensate(
        &ctx,
        &pl.waypoints,
        &snap,
        &kp_spec,
        &kp,
        report_entry == "vertical",
    );
    let comp_q6: Vec<[f64; 6]> = compensated
        .iter()
        .map(|w| [w.q[0], w.q[1], w.q[2], w.q[3], w.q[4], w.q[5]])
        .collect();
    if !ctx.samples_safe(&comp_q6) {
        panic!("sag-compensated trajectory violates worktop or self-collision clearance");
    }
    let steps = if is_tip {
        format!(
            "tap target: move tip to [{:.3} {:.3} {:.3}]{}",
            point.x,
            point.y,
            point.z,
            if no_return { "" } else { ", then return" }
        )
    } else {
        format!(
            "tap target: hover {:.0} mm above [{:.3} {:.3} {:.3}]{}",
            hover_m * 1000.0,
            point.x,
            point.y,
            point.z,
            if no_return { "" } else { ", then return" }
        )
    };

    let mut provenance = json!({
        "capture": target.get("capture").cloned().unwrap_or(Value::Null),
        "frame": target.get("frame").cloned().unwrap_or(Value::Null),
        "target_source": target.get("source").cloned().unwrap_or(Value::Null),
        "target_point": arr3(&point),
        "point_frame": target.get("point_frame").cloned().unwrap_or(Value::Null),
        "tip_point": arr3(&tip_point),
        "flange_point": arr3(&flange_point),
        "surface_point": target.get("surface_point").cloned().unwrap_or(Value::Null),
        "tap_height_m": target.get("tap_height_m").cloned().unwrap_or(Value::Null),
        "tip_offset_m": tip_offset_m,
        "hover_m": if is_tip { 0.0 } else { hover_m },
        "tip_m": tip_offset_m,
    });
    if let Value::Object(m) = &mut provenance {
        m.retain(|_, v| !v.is_null());
    }

    let extra = json!({
        "capture": provenance,
        "tool_axis": report_axis,
        "entry": report_entry,
        "pitch_deg": report_pitch,
        "yaw_deg": report_yaw,
        "dynamics": {
            "source": "rebot_plan (Rust CLIK + gravity port of reBotArm_control_py)",
            "tau": "gravity torque of the planned pose, per waypoint",
        },
    });
    let (payload, stats) = build_payload(
        &compensated,
        hz,
        &limits7(&cfg),
        &steps,
        extra,
        if hold_end > hold_start {
            Some(hold_start)
        } else {
            None
        },
        if hold_end > hold_start {
            Some(hold_end)
        } else {
            None
        },
        true,
        &cfg,
    );

    let mut summary = json!({
        "start_tcp": arr3(&p_start),
        "unpark_tcp": if unparked { arr3(&p0) } else { Value::Null },
        "target": arr3(&tip_point),
        "flange_point": arr3(&flange_point),
        "radius": radius,
        "hover_m": if is_tip { Value::Null } else { json!(hover_m) },
        "tip_m": tip_offset_m,
        "tap_height_m": target.get("tap_height_m").cloned().unwrap_or(Value::Null),
        "point_frame": target.get("point_frame").cloned().unwrap_or(Value::Null),
        "tool_axis": report_axis,
        "entry": report_entry,
        "pitch_deg": report_pitch,
        "yaw_deg": report_yaw,
        "waypoints": stats["waypoints"],
        "duration_s": stats["duration_s"],
        "worst_ik_m": pl.worst_residual,
        "worst_ik_at": if pl.worst_where.is_empty() { Value::Null } else { json!(pl.worst_where) },
        "peak_tau": stats["peak_tau"],
        "max_step_rad": stats["max_step_rad"],
        "unparked": unparked,
    });
    if let Some(w) = inner_horizontal_pitch_warning("target", radius, report_entry, report_pitch) {
        summary["warnings"] = json!([w]);
    }
    pgrx::JsonB(json!({ "payload": payload, "summary": summary }))
}

// ── multi-marker sequence plan (rebot_plan_sequence) ─────────────────────── //

#[pg_extern(immutable, parallel_safe)]
fn rebot_plan_sequence(
    urdf: &str,
    dump: pgrx::JsonB,
    targets: pgrx::JsonB,
    options: pgrx::JsonB,
    snap: pgrx::JsonB,
    config: pgrx::JsonB,
) -> pgrx::JsonB {
    let cfg = Config::from_json(&config.0);
    let dump = dump.0;
    let targets = targets.0;
    let options = options.0;
    let snap = snap.0;
    let tarr = targets
        .as_array()
        .unwrap_or_else(|| panic!("targets must be an array"));
    if tarr.is_empty() {
        panic!("a marker sequence needs at least one target");
    }
    if tarr.len() > 20 {
        panic!("a marker sequence is limited to 20 targets");
    }
    let ctx = PlanCtx::new(urdf, cfg.clone());

    let (mut q_start, gripper_start) = read_posture(&dump, &cfg, false);
    for j in 0..6 {
        let [lo, hi] = cfg.limits[j];
        let exc = (lo - q_start[j]).max(q_start[j] - hi).max(0.0);
        if exc > 0.02 {
            panic!(
                "start pose motor {} ({:.4} rad) outside joint limits [{lo:.3}, {hi:.3}] by {:.1} mrad (max 20 mrad)",
                j + 1,
                q_start[j],
                exc * 1000.0
            );
        }
        q_start[j] = q_start[j].clamp(lo, hi);
    }
    let ee_start = ctx.pose(&q_start);
    let p_start = ee_start.translation.vector;
    let mut r0 = *ee_start.rotation.to_rotation_matrix().matrix();

    let tool_axis = opt_s(&options, "tool_axis", "current").to_string();
    let entry_opt = opt_s(&options, "entry", "auto").to_string();
    let yaw = opt_f(&options, "yaw", 0.0);
    let approach = opt_nonneg_f(&options, "approach", 0.06);
    let hz = validate_hz(opt_f(&options, "hz", cfg.default_hz));
    let hold_s = validate_duration(opt_f(&options, "hold_s", 0.6), "hold_s");
    let grasp_q = opt_f(&options, "grasp_q", 2.0);
    let close_width_mm = options.get("close_width_mm").and_then(|v| v.as_f64());
    let unpark_j2 = opt_f(&options, "unpark_j2", 0.0);
    let unpark_j3 = opt_f(&options, "unpark_j3", 8.0);
    let unpark_s = validate_duration(opt_f(&options, "unpark_s", 2.0), "unpark_s");
    let ik_pos_tol = opt_f(&options, "ik_pos_tol", 0.002);
    let ik_angle_tol = opt_f(&options, "ik_angle_tol", 0.5);
    if !ik_pos_tol.is_finite() || ik_pos_tol <= 0.0 || ik_pos_tol > 0.015 {
        panic!("ik_pos_tol must be finite in (0, 0.015] m, got {ik_pos_tol}");
    }
    if !ik_angle_tol.is_finite() || ik_angle_tol <= 0.0 || ik_angle_tol > 5.0 {
        panic!("ik_angle_tol must be finite in (0, 5.0] deg, got {ik_angle_tol}");
    }
    let min_z = opt_f(&options, "min_z", cfg.default_min_z);
    let max_z = opt_f(&options, "max_z", 0.95);
    let max_reach = opt_f(&options, "max_reach", 0.75);
    if !min_z.is_finite() || min_z < 0.0 {
        panic!("min_z must be finite and >= 0, got {min_z}");
    }
    if !max_z.is_finite() || max_z < min_z {
        panic!("max_z must be finite and >= min_z ({min_z}), got {max_z}");
    }
    if !max_reach.is_finite() || max_reach <= 0.0 {
        panic!("max_reach must be finite and > 0, got {max_reach}");
    }
    let kp_spec = opt_s(&options, "kp_spec", KP_DEFAULT).to_string();
    let kp = kp_vector(&kp_spec);
    let sequence_axis = if tool_axis == "current" {
        "z-".to_string()
    } else {
        tool_axis.clone()
    };
    let effective_entry = resolve_entry(&entry_opt, &sequence_axis);
    let vertical_entry = effective_entry == "vertical";

    let mut points: Vec<V3> = Vec::with_capacity(tarr.len());
    let mut hovers: Vec<f64> = Vec::with_capacity(tarr.len());
    let mut tip_offsets: Vec<f64> = Vec::with_capacity(tarr.len());
    let mut flange_points: Vec<V3> = Vec::with_capacity(tarr.len());
    let mut vias: Vec<Vec<V3>> = Vec::with_capacity(tarr.len());
    let mut via_flange_points: Vec<Vec<V3>> = Vec::with_capacity(tarr.len());
    let opt_hover = opt_nonneg_f(&options, "hover_m", cfg.default_min_z);
    let opt_tip = opt_nonneg_f(&options, "tip_m", 0.0);

    for (i, target) in tarr.iter().enumerate() {
        if target.get("format").and_then(|v| v.as_str()) != Some("rebot-target") {
            panic!("marker {}: not a rebot-target file", i + 1);
        }
        let point = json_v3(&target["point"], &format!("marker {} point", i + 1));
        let hover_m = opt_nonneg_f(target, "hover_m", opt_hover);
        let tip_offset_m = opt_nonneg_f(target, "tip_offset_m", opt_tip);
        let is_tip = target.get("point_frame").and_then(|v| v.as_str()) == Some("tip");
        let tip_point = if is_tip {
            point
        } else {
            point + V3::new(0.0, 0.0, hover_m)
        };
        let flange_point = tip_point + V3::new(0.0, 0.0, tip_offset_m);
        let radius = (point.x * point.x + point.y * point.y).sqrt();
        if tip_point.z < min_z - 1e-9 {
            panic!(
                "marker {}: tip z {:.4} is below the minimum {min_z:.4}",
                i + 1,
                tip_point.z
            );
        }
        if tip_point.z > max_z {
            panic!(
                "marker {}: tip z {:.3} is above --max-z {max_z:.3}",
                i + 1,
                tip_point.z
            );
        }
        if radius > max_reach {
            panic!(
                "marker {}: target is {radius:.3} m from the base axis, above --max-reach {max_reach:.2}",
                i + 1
            );
        }
        let via_raw = match target.get("via") {
            None | Some(Value::Null) => Vec::new(),
            Some(v) => v
                .as_array()
                .unwrap_or_else(|| {
                    panic!(
                        "marker {}: 'via' must be a list of at most {MAX_VIAS} [x, y, z] points",
                        i + 1
                    )
                })
                .clone(),
        };
        if via_raw.len() > MAX_VIAS {
            panic!(
                "marker {}: 'via' must be a list of at most {MAX_VIAS} [x, y, z] points",
                i + 1
            );
        }
        let mut marker_vias: Vec<V3> = Vec::with_capacity(via_raw.len());
        let mut marker_via_flanges: Vec<V3> = Vec::with_capacity(via_raw.len());
        for (vi, via) in via_raw.iter().enumerate() {
            let via_index = vi + 1;
            let mut vp = json_v3(via, &format!("marker {} via {via_index}", i + 1));
            if !is_tip {
                vp += V3::new(0.0, 0.0, hover_m);
            }
            if vp.z < min_z - 1e-9 {
                panic!(
                    "marker {} via {via_index}: tip z {:.4} is below the minimum {min_z:.4}",
                    i + 1,
                    vp.z
                );
            }
            if vp.z > max_z {
                panic!(
                    "marker {} via {via_index}: tip z {:.3} is above --max-z {max_z:.3}",
                    i + 1,
                    vp.z
                );
            }
            let vr = (vp.x * vp.x + vp.y * vp.y).sqrt();
            if vr > max_reach {
                panic!(
                    "marker {} via {via_index}: point is {vr:.3} m from the base axis, above --max-reach {max_reach:.2}",
                    i + 1
                );
            }
            marker_vias.push(vp);
            marker_via_flanges.push(vp + V3::new(0.0, 0.0, tip_offset_m));
        }
        points.push(tip_point);
        hovers.push(if is_tip { 0.0 } else { hover_m });
        tip_offsets.push(tip_offset_m);
        flange_points.push(flange_point);
        vias.push(marker_vias);
        via_flange_points.push(marker_via_flanges);
    }

    let mut pl = Planner::new(&ctx, hz, q_start, gripper_start, ik_pos_tol, ik_angle_tol);

    let mut gripper = cfg.motor7_open;
    if (gripper_start - cfg.motor7_open).abs() > 1e-6 {
        pl.t += pl.period;
        pl.append(&q_start, gripper_start);
        pl.gripper_leg(cfg.motor7_open, 0.8_f64.max(hold_s));
    }

    let mut unpark = [0.0; 6];
    unpark[1] = unpark_j2.to_radians();
    unpark[2] = unpark_j3.to_radians();
    let unparked = unpark.iter().any(|v| v.abs() > 1e-9);
    let mut seed = q_start;
    if unparked {
        let mut q_unpark = q_start;
        for j in 0..6 {
            q_unpark[j] += unpark[j];
        }
        if !ctx.path_safe(&q_start, &q_unpark) {
            panic!("the unpark leg violates worktop or self-collision clearance");
        }
        seed = pl.joint_leg(&q_start, &unpark, unpark_s, gripper);
        let ee = ctx.pose(&seed);
        r0 = *ee.rotation.to_rotation_matrix().matrix();
    }
    let start_seed = seed;
    let odd_close = close_angle(&cfg, close_width_mm, grasp_q);

    let mut marker_q_ik: Vec<[f64; 6]> = Vec::with_capacity(points.len());
    let mut via_q_ik: Vec<Vec<[f64; 6]>> = vec![Vec::new(); points.len()];
    let mut marker_holds: Vec<(f64, f64)> = Vec::with_capacity(points.len());
    let mut grasp_raw: Vec<(usize, f64, f64)> = Vec::new();
    let mut open_starts: Vec<f64> = Vec::new();
    let mut yaw_degrees: Vec<f64> = Vec::with_capacity(points.len());
    let mut pitch_degrees: Vec<f64> = Vec::with_capacity(points.len());
    let mut marker_actions: Vec<&'static str> = Vec::with_capacity(points.len());
    let mut marker_close_widths: Vec<Option<f64>> = Vec::with_capacity(points.len());

    for (i, point) in points.iter().enumerate() {
        let index = i + 1;
        let place = flange_points[i];
        let action = resolve_marker_action(tarr[i].get("action"), index);
        marker_actions.push(action);
        let raw_cw: Option<f64> = match tarr[i].get("close_width_mm") {
            None | Some(Value::Null) => None,
            Some(v) => Some(v.as_f64().unwrap_or_else(|| {
                panic!("marker {index} close_width_mm must be a number in mm")
            })),
        };
        marker_close_widths.push(raw_cw);
        let marker_close = close_angle(
            &cfg,
            raw_cw,
            if action == "press" {
                cfg.motor7_closed
            } else {
                odd_close
            },
        );
        let radial_yaw_deg = point.y.atan2(point.x).to_degrees();
        let yaw_deg = resolve_marker_yaw(&tarr[i], radial_yaw_deg, action, index);
        yaw_degrees.push((yaw_deg * 1000.0).round_ties_even() / 1000.0);
        let label = format!("marker {index}");
        let use_above =
            matches!(action, "press" | "twist") || (vertical_entry && action != "slide_to");
        let use_front = !vertical_entry && action == "grasp";
        let needs_stage = use_above || use_front;
        let retract_above = use_above;
        let twist_cfg = if action == "twist" {
            Some(resolve_twist_params(&tarr[i], index))
        } else {
            None
        };
        let twist_open_q = if let Some(ref tc) = twist_cfg {
            let q_open = close_angle(&cfg, tc.twist_open_width_mm, cfg.motor7_open);
            if q_open <= marker_close + 0.15 {
                panic!(
                    "marker {index}: twist_open_width_mm ({q_open:.3} rad) must be wider than close target ({marker_close:.3} rad)"
                );
            }
            q_open
        } else {
            cfg.motor7_open
        };
        let stage_place_opt = if use_above {
            let stage_point = stage_above(point, approach, max_z);
            Some((stage_point + V3::new(0.0, 0.0, tip_offsets[i]), format!("above {index}")))
        } else if use_front {
            let radius = (point.x * point.x + point.y * point.y).sqrt();
            if radius <= approach {
                panic!(
                    "marker {index}: target is {radius:.3} m from the base axis, inside the {:.0} mm approach standoff: no room to stage in front of it",
                    approach * 1000.0
                );
            }
            let stage_point = stage_in_front(point, approach);
            Some((stage_point + V3::new(0.0, 0.0, tip_offsets[i]), format!("stage {index}")))
        } else {
            None
        };

        // Try nominal pitch first (0 deg delta); if target/stage/vias don't all
        // solve, automatically widen pitch (up to 30 deg for horizontal, down to
        // 60 deg for top-down) keeping the same orientation across the marker.
        let mut solved: Option<([f64; 6], [f64; 6], Vec<[f64; 6]>, f64)> = None;
        let mut first_err: Option<String> = None;
        for &delta in pitch_deltas(&sequence_axis) {
            let r_try = marker_orientation(&r0, &sequence_axis, radial_yaw_deg, yaw_deg, delta);
            let prev_worst = pl.worst_residual;
            let prev_where = pl.worst_where.clone();
            let attempt = (|| -> Result<([f64; 6], [f64; 6], Vec<[f64; 6]>), String> {
                let tq = pl.try_ik_with_fallback(&place, &r_try, &seed, &start_seed, &label)?;
                if !ctx.arm.pose_safe(&tq, &ctx.cfg) {
                    return Err(format!(
                        "marker {index} pose violates worktop clearance or folds j4 into the j2 casing (j3 < 8 deg with negative j4); use vertical top-down entry or adjust target"
                    ));
                }
                let aq = if let Some((ref sp, ref slabel)) = stage_place_opt {
                    let sseed = if use_above { &tq } else { &seed };
                    let sq = pl.try_ik_with_fallback(sp, &r_try, sseed, &start_seed, slabel)?;
                    if !ctx.arm.pose_safe(&sq, &ctx.cfg) {
                        return Err(format!(
                            "{slabel} pose violates worktop clearance or folds j4 into the j2 casing (j3 < 8 deg with negative j4); use vertical top-down entry or adjust target"
                        ));
                    }
                    sq
                } else {
                    tq
                };
                let mut vqs: Vec<[f64; 6]> = Vec::with_capacity(via_flange_points[i].len());
                let mut vseed = seed;
                for (vi, via_place) in via_flange_points[i].iter().enumerate() {
                    let vlabel = format!("via {index}.{}", vi + 1);
                    let via_tip = vias[i][vi];
                    let via_yaw = via_tip.y.atan2(via_tip.x).to_degrees();
                    let r_via_nom = work_orientation(&r0, &sequence_axis, via_yaw);
                    let r_via = if delta.abs() < 1e-9 {
                        r_via_nom
                    } else {
                        r_via_nom * roty(delta)
                    };
                    let vq = pl.try_ik_with_fallback(via_place, &r_via, &vseed, &start_seed, &vlabel)?;
                    if !ctx.arm.pose_safe(&vq, &ctx.cfg) {
                        return Err(format!(
                            "{vlabel} pose violates worktop clearance or folds j4 into the j2 casing; raise the via point"
                        ));
                    }
                    vqs.push(vq);
                    vseed = vq;
                }
                Ok((tq, aq, vqs))
            })();
            match attempt {
                Ok((tq, aq, vqs)) => {
                    solved = Some((tq, aq, vqs, nominal_pitch_deg(&sequence_axis) + delta));
                    break;
                }
                Err(e) => {
                    pl.worst_residual = prev_worst;
                    pl.worst_where = prev_where;
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        let (mut target_q, mut arrival_q, via_qs, chosen_pitch) = solved.unwrap_or_else(|| {
            let base = first_err.unwrap_or_else(|| "IK failed".to_string());
            if let Some(advice) = pl.ik_refusal_advice(
                point,
                tip_offsets[i],
                &r0,
                &sequence_axis,
                yaw_deg,
                approach,
                min_z,
                max_z,
                max_reach,
                &seed,
                &start_seed,
            ) {
                panic!("{base} {advice}");
            }
            panic!("{base}");
        });
        pitch_degrees.push(chosen_pitch);
        let chosen_r = marker_orientation(
            &r0,
            &sequence_axis,
            radial_yaw_deg,
            yaw_deg,
            chosen_pitch - nominal_pitch_deg(&sequence_axis),
        );
        let mut twist_j6_start = 0.0_f64;
        let mut twist_j6_end = 0.0_f64;
        if let Some(ref tc) = twist_cfg {
            let j6_lo = cfg.limits[5][0] + 0.05;
            let j6_hi = cfg.limits[5][1] - 0.05;
            if tc.step_rad.abs() > (j6_hi - j6_lo) {
                panic!(
                    "marker {index}: twist step {:.1} deg exceeds joint6 stroke",
                    tc.step_rad.abs().to_degrees()
                );
            }
            let has_explicit_yaw = matches!(tarr[i].get("yaw_deg"), Some(v) if !v.is_null());
            if has_explicit_yaw
                && tc.n_turns == 1
                && (j6_lo..=j6_hi).contains(&target_q[5])
                && (j6_lo..=j6_hi).contains(&(target_q[5] + tc.step_rad))
            {
                twist_j6_start = target_q[5];
                twist_j6_end = target_q[5] + tc.step_rad;
            } else {
                twist_j6_start = (-0.5 * tc.step_rad).clamp(j6_lo, j6_hi);
                twist_j6_end = (0.5 * tc.step_rad).clamp(j6_lo, j6_hi);
            }
            target_q[5] = twist_j6_start;
            arrival_q[5] = twist_j6_start;
            if !ctx.arm.pose_safe(&target_q, &ctx.cfg)
                || (needs_stage && !ctx.arm.pose_safe(&arrival_q, &ctx.cfg))
            {
                panic!("marker {index} pre-wound twist pose violates worktop clearance");
            }
        }
        marker_q_ik.push(target_q);
        via_q_ik[i] = via_qs.clone();
        let current_q = pl.last_q6();

        if !via_qs.is_empty() {
            let mut knots: Vec<[f64; 6]> = vec![current_q];
            knots.extend(via_qs.iter().copied());
            knots.push(arrival_q);
            seed = pl.chain_leg(&knots, index, gripper);
        } else if needs_stage {
            if !ctx.path_safe(&current_q, &arrival_q) {
                panic!(
                    "the leg to the staging point for marker {index} dips within a link radius of the worktop; space the markers further apart or move the arm clear"
                );
            }
            let mut d = [0.0; 6];
            for j in 0..6 {
                d[j] = arrival_q[j] - current_q[j];
            }
            seed = pl.joint_leg(
                &current_q,
                &d,
                seconds_for(&current_q, &arrival_q, &cfg),
                gripper,
            );
        } else {
            if !ctx.path_safe(&current_q, &target_q) {
                panic!(
                    "the leg to marker {index} dips within a link radius of the worktop; space the markers further apart or move the arm clear"
                );
            }
            let mut d = [0.0; 6];
            for j in 0..6 {
                d[j] = target_q[j] - current_q[j];
            }
            seed = pl.joint_leg(
                &current_q,
                &d,
                seconds_for(&current_q, &target_q, &cfg),
                gripper,
            );
        }
        if action == "press" {
            if (marker_close - gripper).abs() > 1e-6 {
                pl.gripper_leg(marker_close, 0.8_f64.max(hold_s));
                gripper = marker_close;
                pl.hold_g(0.25, gripper);
            }
        } else if matches!(action, "grasp" | "twist") {
            let stage_open_q = if action == "twist" {
                twist_open_q
            } else {
                cfg.motor7_open
            };
            if (stage_open_q - gripper).abs() > 1e-6 {
                if stage_open_q > gripper + 1e-6 {
                    open_starts.push(pl.t);
                }
                pl.gripper_leg(stage_open_q, 0.8_f64.max(hold_s));
                gripper = stage_open_q;
                pl.hold_g(0.25, gripper);
            }
        }
        if needs_stage {
            let current_q = pl.last_q6();
            if !ctx.path_safe(&current_q, &target_q) {
                panic!(
                    "the {} to marker {index} dips within a link radius of the worktop; raise the marker or move the arm clear",
                    if use_above { "vertical descent" } else { "slide-in" }
                );
            }
            let mut d = [0.0; 6];
            for j in 0..6 {
                d[j] = target_q[j] - current_q[j];
            }
            seed = pl.joint_leg(
                &current_q,
                &d,
                seconds_for(&current_q, &target_q, &cfg),
                gripper,
            );
        }
        let hold_t0 = pl.t;
        if action == "press" {
            pl.hold_g(0.5_f64.max(hold_s), gripper);
        } else if let Some(ref tc) = twist_cfg {
            let lift_m = tc.twist_lift_mm * 0.001;
            let mut q_turn_start = pl.last_q6();
            for k in 0..tc.n_turns {
                let q_turn_end = if lift_m.abs() < 1e-6 {
                    let mut q_e = q_turn_start;
                    q_e[5] = twist_j6_end;
                    q_e
                } else {
                    let z_k1 = point.z + lift_m * ((k + 1) as f64 / tc.n_turns as f64);
                    if z_k1 < min_z - 1e-4 || z_k1 > max_z + 1e-4 {
                        panic!(
                            "marker {index} twist turn {}/{} z={z_k1:.3} m is outside [{min_z:.3}, {max_z:.3}] m",
                            k + 1,
                            tc.n_turns
                        );
                    }
                    let place_k1 = V3::new(point.x, point.y, z_k1 + tip_offsets[i]);
                    let tlabel = format!("twist {index}.{}", k + 1);
                    let mut q_e = pl
                        .try_ik_with_fallback(&place_k1, &chosen_r, &q_turn_start, &start_seed, &tlabel)
                        .unwrap_or_else(|e| panic!("{e}"));
                    q_e[5] = twist_j6_end;
                    if !ctx.arm.pose_safe(&q_e, &ctx.cfg) {
                        panic!(
                            "marker {index} twist turn {}/{} violates worktop clearance",
                            k + 1,
                            tc.n_turns
                        );
                    }
                    q_e
                };
                pl.hold_g(0.25, gripper);
                if (marker_close - gripper).abs() > 1e-6 {
                    pl.gripper_leg(marker_close, 0.8_f64.max(hold_s));
                    gripper = marker_close;
                }
                pl.hold_g(0.50, gripper);
                if !ctx.path_safe(&q_turn_start, &q_turn_end) {
                    panic!(
                        "marker {index} twist stroke {}/{} violates worktop clearance",
                        k + 1,
                        tc.n_turns
                    );
                }
                let mut d = [0.0; 6];
                for j in 0..6 {
                    d[j] = q_turn_end[j] - q_turn_start[j];
                }
                seed = pl.joint_leg(
                    &q_turn_start,
                    &d,
                    seconds_for(&q_turn_start, &q_turn_end, &cfg),
                    gripper,
                );
                pl.hold_g(0.25, gripper);
                if k + 1 < tc.n_turns {
                    if (twist_open_q - gripper).abs() > 1e-6 {
                        if twist_open_q > gripper + 1e-6 {
                            open_starts.push(pl.t);
                        }
                        pl.gripper_leg(twist_open_q, 0.8_f64.max(hold_s));
                        gripper = twist_open_q;
                    }
                    pl.hold_g(0.25, gripper);
                    let mut q_rewind = q_turn_end;
                    q_rewind[5] = twist_j6_start;
                    if tc.twist_rewind_lift_mm > 1e-6 {
                        let z_curr = point.z + lift_m * ((k + 1) as f64 / tc.n_turns as f64);
                        let z_lift = z_curr + tc.twist_rewind_lift_mm * 0.001;
                        if z_lift < min_z - 1e-4 || z_lift > max_z + 1e-4 {
                            panic!(
                                "marker {index} twist rewind lift {}/{} z={z_lift:.3} m is outside [{min_z:.3}, {max_z:.3}] m",
                                k + 1,
                                tc.n_turns
                            );
                        }
                        let lift_place = V3::new(point.x, point.y, z_lift + tip_offsets[i]);
                        let llabel = format!("twist rewind lift {index}.{}", k + 1);
                        let mut q_lift_end = pl
                            .try_ik_with_fallback(
                                &lift_place,
                                &chosen_r,
                                &q_turn_end,
                                &start_seed,
                                &llabel,
                            )
                            .unwrap_or_else(|e| panic!("{e}"));
                        q_lift_end[5] = twist_j6_end;
                        let mut q_lift_start = q_lift_end;
                        q_lift_start[5] = twist_j6_start;
                        if !ctx.arm.pose_safe(&q_lift_end, &ctx.cfg)
                            || !ctx.arm.pose_safe(&q_lift_start, &ctx.cfg)
                            || !ctx.arm.pose_safe(&q_rewind, &ctx.cfg)
                            || !ctx.path_safe(&q_turn_end, &q_lift_end)
                            || !ctx.path_safe(&q_lift_end, &q_lift_start)
                            || !ctx.path_safe(&q_lift_start, &q_rewind)
                        {
                            panic!(
                                "marker {index} lifted twist rewind {}/{} violates worktop clearance",
                                k + 1,
                                tc.n_turns
                            );
                        }
                        let mut d_up = [0.0; 6];
                        let mut d_rw = [0.0; 6];
                        let mut d_dn = [0.0; 6];
                        for j in 0..6 {
                            d_up[j] = q_lift_end[j] - q_turn_end[j];
                            d_rw[j] = q_lift_start[j] - q_lift_end[j];
                            d_dn[j] = q_rewind[j] - q_lift_start[j];
                        }
                        pl.joint_leg(
                            &q_turn_end,
                            &d_up,
                            seconds_for(&q_turn_end, &q_lift_end, &cfg),
                            gripper,
                        );
                        pl.joint_leg(
                            &q_lift_end,
                            &d_rw,
                            seconds_for(&q_lift_end, &q_lift_start, &cfg),
                            gripper,
                        );
                        seed = pl.joint_leg(
                            &q_lift_start,
                            &d_dn,
                            seconds_for(&q_lift_start, &q_rewind, &cfg),
                            gripper,
                        );
                    } else {
                        if !ctx.arm.pose_safe(&q_rewind, &ctx.cfg)
                            || !ctx.path_safe(&q_turn_end, &q_rewind)
                        {
                            panic!(
                                "marker {index} twist rewind {}/{} violates worktop clearance",
                                k + 1,
                                tc.n_turns
                            );
                        }
                        let mut dr = [0.0; 6];
                        for j in 0..6 {
                            dr[j] = q_rewind[j] - q_turn_end[j];
                        }
                        seed = pl.joint_leg(
                            &q_turn_end,
                            &dr,
                            seconds_for(&q_turn_end, &q_rewind, &cfg),
                            gripper,
                        );
                    }
                    q_turn_start = q_rewind;
                } else {
                    if tc.twist_probe_lift_mm > 1e-6 {
                        let z_probe = point.z + lift_m + tc.twist_probe_lift_mm * 0.001;
                        if z_probe < min_z - 1e-4 || z_probe > max_z + 1e-4 {
                            panic!(
                                "marker {index} twist probe lift z={z_probe:.3} m is outside [{min_z:.3}, {max_z:.3}] m"
                            );
                        }
                        let probe_place = V3::new(point.x, point.y, z_probe + tip_offsets[i]);
                        let plabel = format!("twist probe {index}");
                        let mut q_probe = pl
                            .try_ik_with_fallback(
                                &probe_place,
                                &chosen_r,
                                &q_turn_end,
                                &start_seed,
                                &plabel,
                            )
                            .unwrap_or_else(|e| panic!("{e}"));
                        q_probe[5] = twist_j6_end;
                        if !ctx.arm.pose_safe(&q_probe, &ctx.cfg)
                            || !ctx.path_safe(&q_turn_end, &q_probe)
                        {
                            panic!(
                                "marker {index} twist probe lift violates worktop clearance"
                            );
                        }
                        let mut dp = [0.0; 6];
                        for j in 0..6 {
                            dp[j] = q_probe[j] - q_turn_end[j];
                        }
                        seed = pl.joint_leg(
                            &q_turn_end,
                            &dp,
                            0.8_f64.max(seconds_for(&q_turn_end, &q_probe, &cfg)),
                            gripper,
                        );
                        pl.hold_g(0.40, gripper);
                    }
                    if tc.twist_release {
                        if (twist_open_q - gripper).abs() > 1e-6 {
                            if twist_open_q > gripper + 1e-6 {
                                open_starts.push(pl.t);
                            }
                            pl.gripper_leg(twist_open_q, 0.8_f64.max(hold_s));
                            gripper = twist_open_q;
                        }
                        pl.hold_g(0.25, gripper);
                    }
                }
            }
        } else {
            pl.hold_g(0.25, gripper);
            let next_gripper = match action {
                "grasp" => marker_close,
                "release" => cfg.motor7_open,
                _ => gripper,
            };
            if (next_gripper - gripper).abs() > 1e-6 {
                if next_gripper > gripper + 1e-6 {
                    open_starts.push(pl.t);
                }
                pl.gripper_leg(next_gripper, 0.8_f64.max(hold_s));
                if action == "grasp" && next_gripper < gripper - 1e-6 {
                    grasp_raw.push((index, pl.t, next_gripper));
                }
            }
            gripper = next_gripper;
            // Hold 0.50 s after closing on a grasp so motor-7 kd/kp lag settles
            // while all arm joints are still stationary (v = 0) before retract.
            let post_hold = if action == "grasp" { 0.50 } else { 0.25 };
            pl.hold_g(post_hold, gripper);
        }
        marker_holds.push((hold_t0, pl.t));
        if retract_above {
            let current_q = pl.last_q6();
            let retract_target = if let Some(ref tc) = twist_cfg {
                let end_lift_m = (tc.twist_lift_mm + tc.twist_probe_lift_mm) * 0.001;
                let mut rt = if end_lift_m > (approach - 0.02).max(1e-6) {
                    let end_pt = V3::new(point.x, point.y, point.z + end_lift_m);
                    let ret_stage = stage_above(&end_pt, approach, max_z);
                    let ret_place = ret_stage + V3::new(0.0, 0.0, tip_offsets[i]);
                    let rlabel = format!("retract {index}");
                    pl.try_ik_with_fallback(&ret_place, &chosen_r, &current_q, &start_seed, &rlabel)
                        .unwrap_or_else(|e| panic!("{e}"))
                } else {
                    arrival_q
                };
                rt[5] = current_q[5];
                if !ctx.arm.pose_safe(&rt, &ctx.cfg) {
                    panic!("the vertical retract pose from marker {index} violates worktop clearance");
                }
                rt
            } else {
                arrival_q
            };
            if !ctx.path_safe(&current_q, &retract_target) {
                panic!(
                    "the vertical retract from marker {index} dips within a link radius of the worktop; raise the marker or move the arm clear"
                );
            }
            let mut d = [0.0; 6];
            for j in 0..6 {
                d[j] = retract_target[j] - current_q[j];
            }
            seed = pl.joint_leg(
                &current_q,
                &d,
                seconds_for(&current_q, &retract_target, &cfg),
                gripper,
            );
        }
    }

    let q_last = pl.last_q6();
    let unpark_span = (0..6)
        .map(|j| (start_seed[j] - q_start[j]).abs())
        .fold(0.0_f64, f64::max);
    if unparked
        && unpark_span > 1e-4
        && ctx.path_safe(&q_last, &start_seed)
        && ctx.path_safe(&start_seed, &q_start)
    {
        let mut d1 = [0.0; 6];
        let mut d2 = [0.0; 6];
        for j in 0..6 {
            d1[j] = start_seed[j] - q_last[j];
            d2[j] = q_start[j] - start_seed[j];
        }
        pl.joint_leg(&q_last, &d1, seconds_for(&q_last, &start_seed, &cfg), gripper);
        let park_s = 1.0_f64.max(seconds_for(&start_seed, &q_start, &cfg));
        pl.joint_leg(&start_seed, &d2, park_s, gripper);
    } else {
        if !ctx.path_safe(&q_last, &q_start) {
            panic!(
                "the return from marker {} to the start pose dips within a link radius of the worktop; move the arm clear and retry",
                points.len()
            );
        }
        let mut d = [0.0; 6];
        for j in 0..6 {
            d[j] = q_start[j] - q_last[j];
        }
        pl.joint_leg(&q_last, &d, seconds_for(&q_last, &q_start, &cfg), gripper);
    }

    let compensated = compensate(
        &ctx,
        &pl.waypoints,
        &snap,
        &kp_spec,
        &kp,
        vertical_entry,
    );
    let comp_q6: Vec<[f64; 6]> = compensated
        .iter()
        .map(|w| [w.q[0], w.q[1], w.q[2], w.q[3], w.q[4], w.q[5]])
        .collect();
    if !ctx.samples_safe(&comp_q6) {
        panic!("sag-compensated trajectory violates worktop or self-collision clearance");
    }
    let close_text = match close_width_mm {
        None => format!("close to {odd_close:.2} rad"),
        Some(w) => format!("close to {w:.1} mm"),
    };
    let total_vias: usize = vias.iter().map(|v| v.len()).sum();
    let mut steps = if vertical_entry {
        format!(
            "{} markers: stage {:.0} mm above, descend vertically, retract vertically; gripper open, {close_text} on odd, open on even; return",
            points.len(),
            approach * 1000.0
        )
    } else {
        format!(
            "{} markers: stage {:.0} mm in front and slide in on odd, direct on even; gripper open, {close_text} on odd, open on even; return",
            points.len(),
            approach * 1000.0
        )
    };
    if total_vias > 0 {
        steps += &format!("; {total_vias} via points passed through without stopping");
    }

    let targets_prov: Vec<Value> = points
        .iter()
        .enumerate()
        .map(|(i, point)| {
            json!({
                "point": arr3(point),
                "flange_point": arr3(&flange_points[i]),
                "hover_m": hovers[i],
                "tip_offset_m": tip_offsets[i],
                "surface_point": tarr[i].get("surface_point").cloned().unwrap_or(Value::Null),
                "tap_height_m": tarr[i].get("tap_height_m").cloned().unwrap_or(Value::Null),
                "capture": tarr[i].get("capture").cloned().unwrap_or(Value::Null),
                "source": tarr[i].get("source").cloned().unwrap_or(Value::Null),
                "tap": tarr[i].get("tap").cloned().unwrap_or(Value::Null),
                "action": marker_actions[i],
                "yaw_deg": yaw_degrees[i],
                "close_width_mm": marker_close_widths[i],
                "via": vias[i].iter().map(arr3).collect::<Vec<_>>(),
                "via_flange_points": via_flange_points[i].iter().map(arr3).collect::<Vec<_>>(),
                "via_q_ik": via_q_ik[i].iter().map(|q| q.to_vec()).collect::<Vec<_>>(),
                "q_ik": marker_q_ik[i].to_vec(),
                "hold_t_start": marker_holds[i].0,
                "hold_t_end": marker_holds[i].1,
            })
        })
        .collect();
    let mut provenance = json!({
        "sequence": true,
        "hover_m": opt_hover,
        "tip_m": opt_tip,
        "targets": targets_prov,
        "tool_axis": sequence_axis,
        "entry": effective_entry,
        "yaw_deg": yaw,
        "marker_yaw_deg": yaw_degrees,
        "marker_pitch_deg": pitch_degrees,
        "marker_actions": marker_actions,
        "gripper": {
            "open": cfg.motor7_open,
            "half": cfg.motor7_half(),
            "closed": cfg.motor7_closed,
            "odd_close": odd_close
        },
    });
    if total_vias > 0 {
        provenance["via_corner_radius_rad"] = json!(cfg.corner_radius_rad);
    }
    let total_t = pl.t;
    let mut grasp_checks: Vec<Value> = Vec::new();
    for (marker, close_end_t, target_q) in grasp_raw {
        let limit_t = open_starts
            .iter()
            .copied()
            .find(|&t| t > close_end_t + 1e-6)
            .unwrap_or(total_t);
        // Sample motor-7 compliance 0.30..0.50 s after the close ramp ends,
        // inside the stationary post-close hold BEFORE retract motion starts
        // (eliminates mid-motion abort jolts while kd/kp air lag has already
        // decayed to <= 0.003 rad / <= 0.05 Nm).
        let mut t_start = close_end_t + 0.30;
        let t_end = (close_end_t + 0.50).min(limit_t - 0.10);
        if t_end < t_start + 0.08 {
            t_start = (close_end_t + 0.15).max(t_end - 0.20);
        }
        if t_end > t_start + 0.04 {
            grasp_checks.push(json!({
                "marker": marker,
                "t_start": (t_start * 1000.0).round() / 1000.0,
                "t_end": (t_end * 1000.0).round() / 1000.0,
                "close_end_t": (close_end_t * 1000.0).round() / 1000.0,
                "target_q": (target_q * 10000.0).round() / 10000.0,
            }));
        }
    }

    let mut extra = json!({
        "capture": provenance,
        "tool_axis": sequence_axis,
        "entry": effective_entry,
        "yaw_deg": yaw,
        "marker_yaw_deg": yaw_degrees,
        "marker_pitch_deg": pitch_degrees,
        "dynamics": {
            "source": "rebot_plan_sequence (Rust CLIK + gravity port of reBotArm_control_py)",
            "tau": "gravity torque of the planned pose, per waypoint",
        },
    });
    if !grasp_checks.is_empty() {
        extra["grasp_checks"] = Value::Array(grasp_checks);
    }
    let (payload, stats) = build_payload(
        &compensated,
        hz,
        &limits7(&cfg),
        &steps,
        extra,
        None,
        None,
        true,
        &cfg,
    );

    let tip_m_summary = if !tip_offsets.is_empty()
        && tip_offsets
            .iter()
            .all(|v| (v - tip_offsets[0]).abs() < 1e-9)
    {
        json!(tip_offsets[0])
    } else {
        Value::Null
    };
    let radii: Vec<f64> = points
        .iter()
        .map(|p| (p.x * p.x + p.y * p.y).sqrt())
        .collect();
    let mut plan_warnings: Vec<String> = Vec::new();
    for (idx, (&r, &p_deg)) in radii.iter().zip(pitch_degrees.iter()).enumerate() {
        let label = format!("target {}", idx + 1);
        if let Some(w) = inner_horizontal_pitch_warning(&label, r, effective_entry, p_deg) {
            plan_warnings.push(w);
        }
    }
    let mut summary = json!({
        "markers": points.len(),
        "targets": points.iter().map(arr3).collect::<Vec<_>>(),
        "flange_points": flange_points.iter().map(arr3).collect::<Vec<_>>(),
        "q_ik": marker_q_ik.iter().map(|q| q.to_vec()).collect::<Vec<_>>(),
        "via_counts": vias.iter().map(|v| v.len()).collect::<Vec<_>>(),
        "via_points": total_vias,
        "via_q_ik": via_q_ik.iter().map(|qs| qs.iter().map(|q| q.to_vec()).collect::<Vec<_>>()).collect::<Vec<_>>(),
        "radii": radii,
        "hover_m": opt_hover,
        "hovers_m": hovers,
        "tap_heights_m": tarr.iter().map(|t| t.get("tap_height_m").cloned().unwrap_or(Value::Null)).collect::<Vec<_>>(),
        "tip_offsets_m": tip_offsets,
        "tip_m": tip_m_summary,
        "start_tcp": arr3(&p_start),
        "waypoints": stats["waypoints"],
        "duration_s": stats["duration_s"],
        "worst_ik_m": pl.worst_residual,
        "worst_ik_at": if pl.worst_where.is_empty() { Value::Null } else { json!(pl.worst_where) },
        "peak_tau": stats["peak_tau"],
        "max_step_rad": stats["max_step_rad"],
        "unparked": unparked,
    });
    if !plan_warnings.is_empty() {
        summary["warnings"] = json!(plan_warnings);
    }
    pgrx::JsonB(json!({ "payload": payload, "summary": summary }))
}
